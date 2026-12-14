import AppKit
import Foundation
import QISCore
import QISUI

/// `qis-verify --filter-shots`: a fake library for the content-filter mockup on a fresh data root. The pictures are the
/// mockup's own ordinary illustrations (`$QIS_VERIFY_MOCKUPS/img`, read only; the mockups are not in the repository); three of them (the mockup's `FLAG` = 3, 8, 14) are "flagged"
/// by a FAKE classifier seam: they are put through the same `Store.holdImage` the queue calls when the engine's verdict says
/// flagged, with their file in quarantine, so the views run the real code. No real explicit content anywhere.
@MainActor
enum FilterFixtures {
    static let flagged: Set<Int> = [3, 8, 14]

    struct Library {
        var project: Project
        var filenames: [String]            // by mockup index
        var generations: [Generation]
        var heldPositions: [Int: (generationID: String, position: Int)]
    }

    static var images: URL { RepoPaths.mockupsRoot.appendingPathComponent("img", isDirectory: true) }

    static func loadData() throws -> [[String: Any]] {
        let text = try String(contentsOf: images.appendingPathComponent("data.js"), encoding: .utf8)
        guard let a = text.firstIndex(of: "{"), let b = text.lastIndex(of: "}") else { throw NSError(domain: "verify", code: 1) }
        let obj = try JSONSerialization.jsonObject(with: Data(text[a...b].utf8)) as? [String: Any]
        return (obj?["gens"] as? [[String: Any]]) ?? []
    }

    static func build(app: AppModel) throws -> Library {
        let gens = try loadData()
        let paths = app.paths, store = app.store, fm = FileManager.default
        try fm.createDirectory(at: paths.imagesDir, withIntermediateDirectories: true)
        try fm.createDirectory(at: paths.quarantineDir, withIntermediateDirectories: true)
        let project = try store.createProject(title: "Synthwave")
        var names: [String] = [], made: [Generation] = [], held: [Int: (String, Int)] = [:]
        for (i, g) in gens.enumerated() {
            let file = (g["files"] as! [String])[0]
            let big = images.appendingPathComponent("\(file)_l.jpg"), plain = images.appendingPathComponent("\(file).jpg")
            let from = fm.fileExists(atPath: big.path) ? big : plain
            let filename = "\(UUID().uuidString.lowercased()).jpg"
            let w = (g["w"] as? Int) ?? 1024, h = (g["h"] as? Int) ?? 1024
            let seed = ((g["seeds"] as? [Any])?.first as? NSNumber)?.int64Value ?? Int64(i + 1)
            let t = (g["t"] as? Double) ?? Date().timeIntervalSince1970 - Double(100 - i)
            let gen = try store.appendGeneration(
                id: g["id"] as? String, projectID: project.id, prompt: (g["prompt"] as? String) ?? "", modelID: (g["model"] as? String) ?? "krea-2-turbo",
                n: 1, width: w, height: h, steps: (g["steps"] as? Int) ?? 8, params: GenerationParams(aspect: "16:9"), seeds: [seed], createdAt: t)
            _ = try store.transitionGeneration(id: gen.id, to: .running, now: t + 1)
            if flagged.contains(i) {
                // The fake classifier flagged it: the file waits in quarantine, the registry holds it, the library never sees it.
                try fm.copyItem(at: from, to: paths.quarantineURL(filename))
                store.holdImage(generationID: gen.id, position: 0, filename: filename, seed: seed, width: w, height: h, reason: .flagged)
                held[i] = (gen.id, 0)
            } else {
                try fm.copyItem(at: from, to: paths.imageURL(filename))
                _ = try? ThumbnailGenerator.generate(from: paths.imageURL(filename), to: paths.thumbnailURL(filename))
                _ = try store.addImage(generationID: gen.id, position: 0, filename: filename, seed: seed, width: w, height: h)
            }
            _ = try store.transitionGeneration(id: gen.id, to: .completed, now: t + (g["dur"] as? Double ?? 30))
            names.append(filename); made.append(gen)
        }
        return Library(project: project, filenames: names, generations: made, heldPositions: held)
    }
}
