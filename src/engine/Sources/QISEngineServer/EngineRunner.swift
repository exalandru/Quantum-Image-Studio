import Foundation
import MLX
import QISEngine

/// Owns the single resident model family and executes generation requests on the worker thread.
final class EngineRunner {
    private enum Resident {
        case krea2(root: String, pipeline: Krea2Pipeline)
        case ideogram4(root: String, pipeline: Ideogram4Pipeline)
        case h3image(root: String, textEncoder: String?, pipeline: H3ImagePipeline)
    }

    private var resident: Resident?
    private let writer: EventWriter

    init(writer: EventWriter) {
        self.writer = writer
    }

    func unload() {
        resident = nil
        Memory.clearCache()
    }

    func run(_ req: GenerateRequest, shouldCancel: @escaping () -> Bool) {
        let reqStart = CFAbsoluteTimeGetCurrent()
        let outURL = URL(fileURLWithPath: req.outPath)
        let partURL = URL(fileURLWithPath: req.outPath + ".part")

        Memory.peakMemory = 0

        let onEvent: (QISPipelineEvent) -> Void = { [writer] event in
            writer.emitPipelineEvent(id: req.id, event: event)
        }

        do {
            if shouldCancel() { throw QISCancelled() }

            switch req.family {
            case .krea2:
                let pipeline = acquireKrea2(root: req.weightsRoot)
                let (decoded, _) = try pipeline.generateWithMetrics(
                    prompt: req.prompt,
                    width: req.width,
                    height: req.height,
                    steps: req.steps,
                    seed: req.seed,
                    scheduler: req.sampler,
                    shouldCancel: shouldCancel,
                    onEvent: onEvent
                )
                if shouldCancel() { throw QISCancelled() }
                try writeKrea2PNG(decoded, to: partURL)

            case .ideogram4:
                let pipeline = acquireIdeogram4(root: req.weightsRoot)
                let (decoded, _) = try pipeline.generateWithMetrics(
                    prompt: req.prompt,
                    width: req.width,
                    height: req.height,
                    preset: req.preset,
                    seed: req.seed,
                    shouldCancel: shouldCancel,
                    onEvent: onEvent
                )
                if shouldCancel() { throw QISCancelled() }
                try writeKrea2PNG(decoded, to: partURL)

            case .h3image:
                let pipeline = acquireH3Image(root: req.weightsRoot, textEncoder: req.textEncoderPath)
                let (_, imageU8, _) = try pipeline.generateWithMetrics(
                    prompt: req.prompt,
                    width: req.width,
                    height: req.height,
                    minGenerationArea: req.minArea,
                    seed: req.seed,
                    shouldCancel: shouldCancel,
                    onEvent: onEvent
                )
                if shouldCancel() { throw QISCancelled() }
                try writeH3ImageUInt8PNG(imageU8, to: partURL, outputWidth: req.width, outputHeight: req.height)
            }

            if shouldCancel() {
                try? FileManager.default.removeItem(at: partURL)
                throw QISCancelled()
            }

            try atomicRename(from: partURL, to: outURL)

            let wallSeconds = CFAbsoluteTimeGetCurrent() - reqStart
            let peakMemoryGB = Double(Memory.peakMemory) / 1e9
            writer.emitDone(
                id: req.id,
                out: req.outPath,
                width: req.width,
                height: req.height,
                seed: req.seed,
                seconds: wallSeconds,
                peakMemoryGB: peakMemoryGB
            )
        } catch is QISCancelled {
            try? FileManager.default.removeItem(at: partURL)
            writer.emitCancelled(id: req.id)
        } catch let err as RequestValidationError {
            try? FileManager.default.removeItem(at: partURL)
            writer.emitError(id: req.id, code: err.code, message: err.message)
        } catch {
            try? FileManager.default.removeItem(at: partURL)
            logError("request \(req.id) failed: \(error)")
            writer.emitError(id: req.id, code: .internal, message: "\(error)")
        }
    }

    private func acquireKrea2(root: String) -> Krea2Pipeline {
        if case .krea2(let existingRoot, let pipeline) = resident, existingRoot == root {
            return pipeline
        }
        if resident != nil {
            resident = nil
            Memory.clearCache()
        }
        let paths = Krea2ModelPaths(snapshotRoot: URL(fileURLWithPath: root, isDirectory: true))
        let pipeline = Krea2Pipeline(paths: paths)
        resident = .krea2(root: root, pipeline: pipeline)
        return pipeline
    }

    private func acquireIdeogram4(root: String) -> Ideogram4Pipeline {
        if case .ideogram4(let existingRoot, let pipeline) = resident, existingRoot == root {
            return pipeline
        }
        if resident != nil {
            resident = nil
            Memory.clearCache()
        }
        let paths = Ideogram4ModelPaths(snapshotRoot: URL(fileURLWithPath: root, isDirectory: true))
        let pipeline = Ideogram4Pipeline(paths: paths)
        resident = .ideogram4(root: root, pipeline: pipeline)
        return pipeline
    }

    private func acquireH3Image(root: String, textEncoder: String?) -> H3ImagePipeline {
        if case .h3image(let existingRoot, let existingTE, let pipeline) = resident,
           existingRoot == root, existingTE == textEncoder
        {
            return pipeline
        }
        if resident != nil {
            resident = nil
            Memory.clearCache()
        }
        let teURL = textEncoder.map { URL(fileURLWithPath: $0, isDirectory: true) }
        let paths = H3ImageModelPaths(
            snapshotRoot: URL(fileURLWithPath: root, isDirectory: true),
            textEncoderDirectory: teURL
        )
        let pipeline = H3ImagePipeline(paths: paths, quantize8Bit: true)
        resident = .h3image(root: root, textEncoder: textEncoder, pipeline: pipeline)
        return pipeline
    }

    private func atomicRename(from partURL: URL, to outURL: URL) throws {
        if Darwin.rename(partURL.path, outURL.path) != 0 {
            let err = errno
            try? FileManager.default.removeItem(at: partURL)
            throw NSError(
                domain: NSPOSIXErrorDomain,
                code: Int(err),
                userInfo: [NSLocalizedDescriptionKey: "rename(\(partURL.path) -> \(outURL.path)) failed: \(String(cString: strerror(err)))"]
            )
        }
    }
}
