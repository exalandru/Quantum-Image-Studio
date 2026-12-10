import Foundation
import Hub

/// `qis-engine --self-check`: proves a packaged engine finds the resources it needs at run time, without weights and without
/// touching the GPU. SwiftPM resource bundles (`swift-transformers_Hub.bundle`, `swift-crypto_Crypto.bundle`, ...) are found by the
/// generated `Bundle.module` accessor in `Bundle.main.resourceURL`, `Bundle(for:).resourceURL` or `Bundle.main.bundleURL`; a missing
/// one is a `fatalError` at first use (a tokenizer fallback, deep inside a generation), so the app build runs this and fails
/// instead.
public enum QISSelfCheck {
    /// The bundles the engine binary links (name of the `.bundle` directory).
    public static let resourceBundles = ["swift-transformers_Hub", "swift-crypto_Crypto"]

    /// Where the generated accessors look for `<name>.bundle`.
    public static func bundleSearchDirectories() -> [URL] {
        [Bundle.main.resourceURL, Bundle.main.bundleURL].compactMap { $0 }
    }

    /// Every problem found (empty = healthy). Each entry names the missing thing and where it was looked for.
    public static func run() -> [String] {
        var problems: [String] = []
        let dirs = bundleSearchDirectories()
        let fm = FileManager.default

        // 1. The resource bundles exist where `Bundle.module` looks.
        var hubFound = false
        for name in resourceBundles {
            if dirs.contains(where: { fm.fileExists(atPath: $0.appendingPathComponent(name + ".bundle").path) }) {
                if name == "swift-transformers_Hub" { hubFound = true }
            } else {
                problems.append("\(name).bundle not found in: \(dirs.map(\.path).joined(separator: ", "))")
            }
        }

        // 2. The Hub bundle holds the tokenizer fallbacks (used when a model's tokenizer_config.json names no class). Only
        //    touched once its bundle is known to exist: the generated accessor traps when it is missing.
        if hubFound {
            let sema = DispatchSemaphore(value: 0)
            let box = Box()
            Task.detached {
                for modelType in ["gpt2", "t5"] {
                    do {
                        let dir = fm.temporaryDirectory.appendingPathComponent("qis-selfcheck-\(UUID().uuidString)", isDirectory: true)
                        try fm.createDirectory(at: dir, withIntermediateDirectories: true)
                        defer { try? fm.removeItem(at: dir) }
                        try Data("{\"model_type\": \"\(modelType)\"}".utf8).write(to: dir.appendingPathComponent("config.json"))
                        try Data("{}".utf8).write(to: dir.appendingPathComponent("tokenizer.json"))
                        let config = LanguageModelConfigurationFromHub(modelFolder: dir)
                        if try await config.tokenizerConfig == nil {
                            box.problems.append("Hub bundle has no \(modelType) tokenizer fallback config")
                        }
                    } catch {
                        box.problems.append("Hub tokenizer fallback for \(modelType) failed: \(error)")
                    }
                }
                sema.signal()
            }
            sema.wait()
            problems.append(contentsOf: box.problems)
        }

        // 3. The rewrite prompt templates, in the places a packaged engine searches (QIS_REWRITE_PROMPTS_DIR, `<exe>/../Resources/rewrite`).
        //    The source-tree fallback (last candidate) is left out on purpose: it exists only on the build machine.
        let promptDirs = Array(RewritePrompts.candidatePromptDirectories().dropLast())
        for name in Set(RewriteTarget.allCases.map(\.templateName)).sorted() {
            let found = promptDirs.map { $0.appendingPathComponent(name + ".txt") }.first { fm.fileExists(atPath: $0.path) }
            guard let found else {
                problems.append("rewrite template \(name).txt not found in: \(promptDirs.map(\.path).joined(separator: ", "))")
                continue
            }
            if ((try? String(contentsOf: found, encoding: .utf8)) ?? "").trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                problems.append("rewrite template \(found.path) is empty or unreadable")
            }
        }

        // 4. The Metal library MLX loads at first use (checked by name only; nothing is loaded, the GPU is not touched).
        let exeDir = URL(fileURLWithPath: CommandLine.arguments[0]).resolvingSymlinksInPath().deletingLastPathComponent()
        let metallibCandidates = [
            ProcessInfo.processInfo.environment["QIS_MLX_METALLIB"].map { URL(fileURLWithPath: $0) },
            exeDir.appendingPathComponent("mlx.metallib"),
            exeDir.appendingPathComponent("default.metallib"),
        ].compactMap { $0 } + dirs.map { $0.appendingPathComponent("mlx-swift_Cmlx.bundle/Contents/Resources/default.metallib") }
        if !metallibCandidates.contains(where: { fm.fileExists(atPath: $0.path) }) {
            problems.append("no Metal library (mlx.metallib) found, looked in: \(metallibCandidates.map(\.path).joined(separator: ", "))")
        }

        // 5. LTX-2.5 (video family): the fitted live-preview map is compiled in (no resource file); it must be the 3 x 128 map.
        if PreviewMapData.a.count != 3 * 128 || PreviewMapData.b.count != 3 {
            problems.append("LTX-2.5 preview map has the wrong size (\(PreviewMapData.a.count) / \(PreviewMapData.b.count))")
        }
        return problems
    }

    private final class Box: @unchecked Sendable {
        var problems: [String] = []
    }
}
