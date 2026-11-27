import Foundation
import MLX
import QISEngine

/// Owns the single resident model family and executes generation requests on the worker thread.
final class EngineRunner {
    private enum Resident {
        case krea2(root: String, pipeline: Krea2Pipeline)
        case ideogram4(root: String, pipeline: Ideogram4Pipeline)
        case h3image(root: String, textEncoder: String?, pipeline: H3ImagePipeline)
        case qwen21(root: String, pipeline: Qwen21Pipeline)
        case flux3(root: String, pipeline: Flux3Pipeline)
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
        let seeds = req.images.map(\.seed)
        var completed: [Int] = []
        var activePartURL: URL?

        Memory.peakMemory = 0

        let onEvent: (QISPipelineEvent) -> Void = { [writer] event in
            writer.emitPipelineEvent(id: req.id, event: event)
        }

        func finishImage(
            index: Int,
            seed: UInt64,
            seconds: Double,
            writeToPart: (URL) throws -> Void
        ) throws {
            let target = req.images[index]
            let outURL = URL(fileURLWithPath: target.outPath)
            let partURL = URL(fileURLWithPath: target.outPath + ".part")
            if shouldCancel() { throw QISCancelled() }
            activePartURL = partURL
            defer { activePartURL = nil }
            do {
                try writeToPart(partURL)
                if shouldCancel() {
                    try? FileManager.default.removeItem(at: partURL)
                    throw QISCancelled()
                }
                try atomicRename(from: partURL, to: outURL)
            } catch {
                try? FileManager.default.removeItem(at: partURL)
                throw error
            }
            completed.append(index)
            writer.emitImage(
                id: req.id,
                image: index,
                seed: seed,
                out: target.outPath,
                seconds: seconds
            )
        }

        do {
            if shouldCancel() { throw QISCancelled() }

            switch req.family {
            case .krea2:
                let pipeline = acquireKrea2(root: req.weightsRoot)
                try pipeline.generate(
                    prompt: req.prompt,
                    width: req.width,
                    height: req.height,
                    steps: req.steps,
                    seeds: seeds,
                    scheduler: req.sampler,
                    shouldCancel: shouldCancel,
                    onEvent: onEvent
                ) { index, seed, decoded, imageSeconds in
                    try finishImage(index: index, seed: seed, seconds: imageSeconds) { partURL in
                        try writeKrea2PNG(decoded, to: partURL)
                    }
                }

            case .ideogram4:
                let pipeline = acquireIdeogram4(root: req.weightsRoot)
                try pipeline.generate(
                    prompt: req.prompt,
                    width: req.width,
                    height: req.height,
                    preset: req.preset,
                    seeds: seeds,
                    shouldCancel: shouldCancel,
                    onEvent: onEvent
                ) { index, seed, decoded, imageSeconds in
                    try finishImage(index: index, seed: seed, seconds: imageSeconds) { partURL in
                        try writeKrea2PNG(decoded, to: partURL)
                    }
                }

            case .h3image:
                let pipeline = acquireH3Image(root: req.weightsRoot, textEncoder: req.textEncoderPath)
                try pipeline.generate(
                    prompt: req.prompt,
                    width: req.width,
                    height: req.height,
                    minGenerationArea: req.minArea,
                    seeds: seeds,
                    shouldCancel: shouldCancel,
                    onEvent: onEvent
                ) { index, seed, _, imageU8, imageSeconds in
                    try finishImage(index: index, seed: seed, seconds: imageSeconds) { partURL in
                        try writeH3ImageUInt8PNG(imageU8, to: partURL, outputWidth: req.width, outputHeight: req.height)
                    }
                }

            case .qwen21:
                let pipeline = acquireQwen21(root: req.weightsRoot)
                try pipeline.generate(
                    prompt: req.prompt,
                    negativePrompt: req.negativePrompt,
                    width: req.width,
                    height: req.height,
                    steps: req.steps,
                    guidance: req.guidance,
                    seeds: seeds,
                    shouldCancel: shouldCancel,
                    onEvent: onEvent
                ) { index, seed, decoded, imageSeconds in
                    try finishImage(index: index, seed: seed, seconds: imageSeconds) { partURL in
                        try writeQwen21PNG(decoded, to: partURL)
                    }
                }

            case .flux3:
                let pipeline = acquireFlux3(root: req.weightsRoot)
                try pipeline.generate(
                    prompt: req.prompt,
                    width: req.width,
                    height: req.height,
                    steps: req.steps,
                    seeds: seeds,
                    shouldCancel: shouldCancel,
                    onEvent: onEvent
                ) { index, seed, decoded, imageSeconds in
                    try finishImage(index: index, seed: seed, seconds: imageSeconds) { partURL in
                        try writeFlux3PNG(decoded, to: partURL)
                    }
                }
            }

            let wallSeconds = CFAbsoluteTimeGetCurrent() - reqStart
            let peakMemoryGB = Double(Memory.peakMemory) / 1e9
            writer.emitDone(
                id: req.id,
                width: req.width,
                height: req.height,
                seconds: wallSeconds,
                peakMemoryGB: peakMemoryGB
            )
        } catch is QISCancelled {
            if let partURL = activePartURL {
                try? FileManager.default.removeItem(at: partURL)
            }
            writer.emitCancelled(id: req.id, completed: completed)
        } catch let err as RequestValidationError {
            if let partURL = activePartURL {
                try? FileManager.default.removeItem(at: partURL)
            }
            writer.emitError(id: req.id, code: err.code, message: err.message, completed: completed)
        } catch {
            if let partURL = activePartURL {
                try? FileManager.default.removeItem(at: partURL)
            }
            logError("request \(req.id) failed: \(error)")
            writer.emitError(id: req.id, code: .internal, message: "\(error)", completed: completed)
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

    private func acquireQwen21(root: String) -> Qwen21Pipeline {
        if case .qwen21(let existingRoot, let pipeline) = resident, existingRoot == root {
            return pipeline
        }
        if resident != nil {
            resident = nil
            Memory.clearCache()
        }
        let paths = Qwen21ModelPaths(snapshotRoot: URL(fileURLWithPath: root, isDirectory: true))
        let pipeline = Qwen21Pipeline(paths: paths, quantize8Bit: true)
        resident = .qwen21(root: root, pipeline: pipeline)
        return pipeline
    }

    private func acquireFlux3(root: String) -> Flux3Pipeline {
        if case .flux3(let existingRoot, let pipeline) = resident, existingRoot == root {
            return pipeline
        }
        if resident != nil {
            resident = nil
            Memory.clearCache()
        }
        let paths = Flux3ModelPaths(snapshotRoot: URL(fileURLWithPath: root, isDirectory: true))
        let pipeline = Flux3Pipeline(paths: paths, quantize8Bit: true)
        resident = .flux3(root: root, pipeline: pipeline)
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
