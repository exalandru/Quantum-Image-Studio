import Foundation
import SQLite3

public enum ImporterError: Error, LocalizedError, Equatable {
    case sourceDatabaseMissing(String)
    case sqlite(code: Int32, message: String)

    public var errorDescription: String? {
        switch self {
        case .sourceDatabaseMissing(let path):
            return "QDS playground database not found at \(path)"
        case .sqlite(let code, let message):
            return "QDS SQLite read error (\(code)): \(message)"
        }
    }
}

public struct ImportReport: Codable, Equatable, Sendable {
    public var source: String
    public var projectsImported: Int
    public var projectsSkipped: Int
    public var generationsImported: Int
    public var generationsSkipped: Int
    public var imagesImported: Int
    public var imagesSkipped: Int
    public var interruptedCount: Int
    public var passwordsDropped: Int
    public var filesCopied: Int
    public var filesSkipped: Int
    public var thumbnailsCopied: Int
    public var thumbnailsSkipped: Int
    public var missingFiles: [String]
    public var unreferencedFiles: [String]

    public var isNoOp: Bool {
        projectsImported == 0
            && generationsImported == 0
            && imagesImported == 0
            && filesCopied == 0
    }
}

/// Imports QDS `playground/` data into a QIS `Store` without ever opening the original database.
/// Always copies `playground.db` + `-wal` + `-shm` to a temp directory first, then opens the copy read-only.
public enum Importer {
    public static let interruptedImportMessage = "Interrupted (imported from QDS)"

    public static func importFromQDS(
        sourceDirectory: URL,
        into store: Store,
        now: Double = Date().timeIntervalSince1970
    ) throws -> ImportReport {
        let fm = FileManager.default
        let originalDB = sourceDirectory.appendingPathComponent("playground.db", isDirectory: false)
        guard fm.fileExists(atPath: originalDB.path) else {
            throw ImporterError.sourceDatabaseMissing(originalDB.path)
        }

        // Copy playground.db together with -wal and -shm into an isolated temp dir before opening.
        let stageDir = fm.temporaryDirectory
            .appendingPathComponent("qis-qds-import-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: stageDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: stageDir) }

        for suffix in ["", "-wal", "-shm"] {
            let name = "playground.db\(suffix)"
            let src = sourceDirectory.appendingPathComponent(name, isDirectory: false)
            if fm.fileExists(atPath: src.path) {
                let dst = stageDir.appendingPathComponent(name, isDirectory: false)
                try fm.copyItem(at: src, to: dst)
            }
        }

        let stagedDBPath = stageDir.appendingPathComponent("playground.db", isDirectory: false).path
        var srcDB: OpaquePointer?
        let openRC = sqlite3_open_v2(stagedDBPath, &srcDB, SQLITE_OPEN_READONLY, nil)
        guard openRC == SQLITE_OK, let srcDB else {
            let msg = srcDB.flatMap { String(cString: sqlite3_errmsg($0)) } ?? "sqlite3_open_v2 failed"
            if let srcDB { sqlite3_close(srcDB) }
            throw ImporterError.sqlite(code: openRC, message: msg)
        }
        defer { sqlite3_close(srcDB) }

        let (projects, passwordsDropped) = try readSessions(from: srcDB)
        var (generations, interruptedCount) = try readGenerations(from: srcDB, importTime: now)
        var images = try readImages(from: srcDB)
        enrichImportedUpscales(generations: &generations, images: &images)
        enrichImportedRefinements(generations: &generations, images: images)

        // Ensure target directories exist before copying files.
        try store.paths.ensureDirectories()

        // Collect all referenced filenames from the source DB.
        var referencedFiles = Set<String>()
        for img in images {
            referencedFiles.insert(img.filename)
        }
        for gen in generations {
            if let ctx = gen.contextImage, !ctx.isEmpty {
                referencedFiles.insert(ctx)
            }
            if let refs = gen.params.referenceImages {
                for r in refs where !r.isEmpty {
                    referencedFiles.insert(r)
                }
            }
        }

        let sourceImagesDir = sourceDirectory.appendingPathComponent("images", isDirectory: true)
        let sourceThumbsDir = sourceDirectory.appendingPathComponent("thumbnails", isDirectory: true)

        var filesCopied = 0
        var filesSkipped = 0
        var thumbnailsCopied = 0
        var thumbnailsSkipped = 0
        var missingFiles: [String] = []

        for filename in referencedFiles.sorted() {
            let srcFile = sourceImagesDir.appendingPathComponent(filename, isDirectory: false)
            let dstFile = store.paths.imageURL(filename)

            if !fm.fileExists(atPath: srcFile.path) {
                missingFiles.append(filename)
            } else if fm.fileExists(atPath: dstFile.path) {
                filesSkipped += 1
            } else {
                try fm.copyItem(at: srcFile, to: dstFile)
                filesCopied += 1
            }

            let thumbName = "\(filename).webp"
            let srcThumb = sourceThumbsDir.appendingPathComponent(thumbName, isDirectory: false)
            if fm.fileExists(atPath: srcThumb.path) {
                let dstThumb = store.paths.legacyWebPThumbnailURL(filename)
                if fm.fileExists(atPath: dstThumb.path) {
                    thumbnailsSkipped += 1
                } else {
                    try fm.copyItem(at: srcThumb, to: dstThumb)
                    thumbnailsCopied += 1
                }
            }
        }

        var unreferencedFiles: [String] = []
        if let diskEntries = try? fm.contentsOfDirectory(atPath: sourceImagesDir.path) {
            for name in diskEntries.sorted() where !name.hasPrefix(".") {
                let full = sourceImagesDir.appendingPathComponent(name, isDirectory: false)
                var isDir: ObjCBool = false
                if fm.fileExists(atPath: full.path, isDirectory: &isDir), !isDir.boolValue,
                   !referencedFiles.contains(name) {
                    unreferencedFiles.append(name)
                }
            }
        }

        let counts = try store.importBatch(
            projects: projects,
            generations: generations,
            images: images,
            source: sourceDirectory.path,
            importedAt: now
        ) { projAdded, projSkipped, genAdded, genSkipped, imgAdded, imgSkipped in
            let summary = ImportReport(
                source: sourceDirectory.path,
                projectsImported: projAdded,
                projectsSkipped: projSkipped,
                generationsImported: genAdded,
                generationsSkipped: genSkipped,
                imagesImported: imgAdded,
                imagesSkipped: imgSkipped,
                interruptedCount: projAdded == 0 && genAdded == 0 ? 0 : interruptedCount,
                passwordsDropped: projAdded == 0 ? 0 : passwordsDropped,
                filesCopied: filesCopied,
                filesSkipped: filesSkipped,
                thumbnailsCopied: thumbnailsCopied,
                thumbnailsSkipped: thumbnailsSkipped,
                missingFiles: missingFiles,
                unreferencedFiles: unreferencedFiles
            )
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.sortedKeys]
            let data = try encoder.encode(summary)
            return String(data: data, encoding: .utf8) ?? "{}"
        }

        return ImportReport(
            source: sourceDirectory.path,
            projectsImported: counts.projAdded,
            projectsSkipped: counts.projSkipped,
            generationsImported: counts.genAdded,
            generationsSkipped: counts.genSkipped,
            imagesImported: counts.imgAdded,
            imagesSkipped: counts.imgSkipped,
            interruptedCount: counts.genAdded == 0 ? 0 : interruptedCount,
            passwordsDropped: counts.projAdded == 0 ? 0 : passwordsDropped,
            filesCopied: filesCopied,
            filesSkipped: filesSkipped,
            thumbnailsCopied: thumbnailsCopied,
            thumbnailsSkipped: thumbnailsSkipped,
            missingFiles: missingFiles,
            unreferencedFiles: unreferencedFiles
        )
    }

    // MARK: - Source DB Readers

    private static func tableColumns(of table: String, in db: OpaquePointer) throws -> Set<String> {
        var stmt: OpaquePointer?
        let rc = sqlite3_prepare_v2(db, "PRAGMA table_info(\(table));", -1, &stmt, nil)
        guard rc == SQLITE_OK, let stmt else {
            throw ImporterError.sqlite(code: rc, message: String(cString: sqlite3_errmsg(db)))
        }
        defer { sqlite3_finalize(stmt) }
        var cols = Set<String>()
        while sqlite3_step(stmt) == SQLITE_ROW {
            if let cStr = sqlite3_column_text(stmt, 1) {
                cols.insert(String(cString: cStr))
            }
        }
        return cols
    }

    private static func readSessions(from db: OpaquePointer) throws -> ([Project], Int) {
        let cols = try tableColumns(of: "sessions", in: db)
        let hasPassword = cols.contains("password")
        let sql = hasPassword
            ? "SELECT id, title, created_at, updated_at, password FROM sessions ORDER BY created_at ASC, rowid ASC;"
            : "SELECT id, title, created_at, updated_at, NULL FROM sessions ORDER BY created_at ASC, rowid ASC;"

        var stmt: OpaquePointer?
        let rc = sqlite3_prepare_v2(db, sql, -1, &stmt, nil)
        guard rc == SQLITE_OK, let stmt else {
            throw ImporterError.sqlite(code: rc, message: String(cString: sqlite3_errmsg(db)))
        }
        defer { sqlite3_finalize(stmt) }

        var projects: [Project] = []
        var passwordsDropped = 0
        while true {
            let stepRC = sqlite3_step(stmt)
            if stepRC == SQLITE_DONE { break }
            guard stepRC == SQLITE_ROW else {
                throw ImporterError.sqlite(code: stepRC, message: String(cString: sqlite3_errmsg(db)))
            }
            let id = readText(stmt, 0)
            let title = readOptionalText(stmt, 1)
            let createdAt = sqlite3_column_double(stmt, 2)
            let updatedAt = sqlite3_column_double(stmt, 3)
            if readOptionalText(stmt, 4) != nil {
                passwordsDropped += 1
            }
            projects.append(Project(id: id, title: title, createdAt: createdAt, updatedAt: updatedAt))
        }
        return (projects, passwordsDropped)
    }

    private static func readGenerations(
        from db: OpaquePointer,
        importTime: Double
    ) throws -> ([Generation], Int) {
        let cols = try tableColumns(of: "generations", in: db)
        let groupExpr = cols.contains("group_id") ? "group_id" : "NULL"
        let negExpr = cols.contains("negative_prompt") ? "negative_prompt" : "NULL"
        let rewExpr = cols.contains("rewritten_prompt") ? "rewritten_prompt" : "NULL"
        let rewErrExpr = cols.contains("rewrite_error") ? "rewrite_error" : "NULL"
        let ctxImagesExpr = cols.contains("context_images") ? "context_images" : "NULL"

        let sql = """
        SELECT
            id, session_id, \(groupExpr), prompt, \(negExpr),
            \(rewExpr), \(rewErrExpr), model, kind, n,
            width, height, steps, steps_from_preset, seeds,
            image_strength, context_image, status, error,
            created_at, started_at, finished_at, \(ctxImagesExpr)
        FROM generations
        ORDER BY created_at ASC, rowid ASC;
        """

        var stmt: OpaquePointer?
        let rc = sqlite3_prepare_v2(db, sql, -1, &stmt, nil)
        guard rc == SQLITE_OK, let stmt else {
            throw ImporterError.sqlite(code: rc, message: String(cString: sqlite3_errmsg(db)))
        }
        defer { sqlite3_finalize(stmt) }

        var generations: [Generation] = []
        var interruptedCount = 0

        while true {
            let stepRC = sqlite3_step(stmt)
            if stepRC == SQLITE_DONE { break }
            guard stepRC == SQLITE_ROW else {
                throw ImporterError.sqlite(code: stepRC, message: String(cString: sqlite3_errmsg(db)))
            }

            let id = readText(stmt, 0)
            let projectID = readText(stmt, 1)
            let rawGroupID = readOptionalText(stmt, 2)
            let groupID = (rawGroupID?.isEmpty == false) ? rawGroupID! : id
            let prompt = readText(stmt, 3)
            let negativePrompt = readOptionalText(stmt, 4)
            let rewrittenPrompt = readOptionalText(stmt, 5)
            let rewriteError = readOptionalText(stmt, 6)
            let modelID = readText(stmt, 7)
            let kind = readText(stmt, 8)
            let n = Int(sqlite3_column_int64(stmt, 9))
            let width = Int(sqlite3_column_int64(stmt, 10))
            let height = Int(sqlite3_column_int64(stmt, 11))
            let steps = Int(sqlite3_column_int64(stmt, 12))
            let stepsFromPreset = sqlite3_column_int64(stmt, 13) != 0
            let seedsText = readText(stmt, 14)
            let seeds = (try? JSONDecoder().decode([Int64].self, from: Data(seedsText.utf8))) ?? []
            let imageStrength = readOptionalDouble(stmt, 15)
            let contextImage = readOptionalText(stmt, 16)
            let rawStatus = readText(stmt, 17)
            var error = readOptionalText(stmt, 18)
            let createdAt = sqlite3_column_double(stmt, 19)
            let startedAt = readOptionalDouble(stmt, 20)
            var finishedAt = readOptionalDouble(stmt, 21)
            let contextImagesJSON = readOptionalText(stmt, 22)

            let status: GenerationStatus
            if rawStatus == "queued" || rawStatus == "running" {
                status = .failed
                error = Self.interruptedImportMessage
                finishedAt = finishedAt ?? importTime
                interruptedCount += 1
            } else if let parsed = GenerationStatus(rawValue: rawStatus) {
                status = parsed
            } else {
                status = .failed
                error = error ?? "Unknown QDS status '\(rawStatus)'"
            }

            var refList: [String] = []
            if let contextImagesJSON, !contextImagesJSON.isEmpty,
               let parsedRefs = try? JSONDecoder().decode([String].self, from: Data(contextImagesJSON.utf8)) {
                refList = parsedRefs.filter { !$0.isEmpty }
            }
            if refList.isEmpty, let ctx = contextImage, !ctx.isEmpty, kind != "upscale", kind != "img2img", imageStrength == nil {
                refList = [ctx]
            }

            let params = GenerationParams(
                imageStrength: imageStrength,
                stepsFromPreset: stepsFromPreset,
                referenceImages: refList.isEmpty ? nil : refList
            )

            generations.append(
                Generation(
                    id: id,
                    projectID: projectID,
                    groupID: groupID,
                    prompt: prompt,
                    negativePrompt: negativePrompt,
                    rewrittenPrompt: rewrittenPrompt,
                    rewriteError: rewriteError,
                    modelID: modelID,
                    kind: kind,
                    n: n,
                    width: width,
                    height: height,
                    steps: steps,
                    params: params,
                    seeds: seeds,
                    contextImage: contextImage,
                    status: status,
                    error: error,
                    createdAt: createdAt,
                    startedAt: startedAt,
                    finishedAt: finishedAt
                )
            )
        }

        return (generations, interruptedCount)
    }

    private static func readImages(from db: OpaquePointer) throws -> [StoredImage] {
        let sql = """
        SELECT generation_id, position, filename, seed
        FROM generation_images
        ORDER BY generation_id ASC, position ASC;
        """
        var stmt: OpaquePointer?
        let rc = sqlite3_prepare_v2(db, sql, -1, &stmt, nil)
        guard rc == SQLITE_OK, let stmt else {
            throw ImporterError.sqlite(code: rc, message: String(cString: sqlite3_errmsg(db)))
        }
        defer { sqlite3_finalize(stmt) }

        var images: [StoredImage] = []
        while true {
            let stepRC = sqlite3_step(stmt)
            if stepRC == SQLITE_DONE { break }
            guard stepRC == SQLITE_ROW else {
                throw ImporterError.sqlite(code: stepRC, message: String(cString: sqlite3_errmsg(db)))
            }
            images.append(
                StoredImage(
                    generationID: readText(stmt, 0),
                    position: Int(sqlite3_column_int64(stmt, 1)),
                    filename: readText(stmt, 2),
                    seed: sqlite3_column_int64(stmt, 3),
                    width: nil,
                    height: nil
                )
            )
        }
        return images
    }

    private static func enrichImportedUpscales(
        generations: inout [Generation],
        images: inout [StoredImage]
    ) {
        // Group non-upscale generations and their images by groupID so QDS upscales can be
        // linked to their source generation/image and carry explicit upscaleScale/upscaleModel params.
        var nonUpscaleByGroup: [String: [Generation]] = [:]
        for g in generations where g.kind != "upscale" {
            nonUpscaleByGroup[g.groupID, default: []].append(g)
        }
        var imagesByGenID: [String: [StoredImage]] = [:]
        for img in images {
            imagesByGenID[img.generationID, default: []].append(img)
        }

        var sourceFilenameByUpscaleGenID: [String: String] = [:]

        for idx in generations.indices where generations[idx].kind == "upscale" {
            let gen = generations[idx]
            let upscaler = Upscalers.entry(forAnyID: gen.modelID) ?? Upscalers.photo
            var params = gen.params
            params.upscaleModel = upscaler.id

            let candidates = nonUpscaleByGroup[gen.groupID] ?? []
            let seed = gen.seeds.first
            var matchedSourceGen: Generation?
            var matchedSourceFile: String?

            if let seed {
                for cand in candidates {
                    if let matchingImg = (imagesByGenID[cand.id] ?? []).first(where: { $0.seed == seed }) {
                        matchedSourceGen = cand
                        matchedSourceFile = matchingImg.filename
                        break
                    }
                }
            }
            if matchedSourceGen == nil, let firstCand = candidates.first {
                matchedSourceGen = firstCand
                matchedSourceFile = imagesByGenID[firstCand.id]?.first?.filename
            }

            if let srcGen = matchedSourceGen {
                params.sourceGenerationID = srcGen.id
                if srcGen.width > 0 {
                    let ratio = Int((Double(gen.width) / Double(srcGen.width)).rounded())
                    params.upscaleScale = Upscalers.supportedScales.contains(ratio) ? ratio : 4
                } else {
                    params.upscaleScale = 4
                }
            } else {
                params.upscaleScale = 4
            }
            if let srcFile = matchedSourceFile {
                params.sourceImageFilename = srcFile
                sourceFilenameByUpscaleGenID[gen.id] = srcFile
            }
            generations[idx].params = params
        }

        if !sourceFilenameByUpscaleGenID.isEmpty {
            for i in images.indices {
                if let srcFile = sourceFilenameByUpscaleGenID[images[i].generationID] {
                    images[i].sourceFilename = srcFile
                }
            }
        }
    }

    private static func enrichImportedRefinements(
        generations: inout [Generation],
        images: [StoredImage]
    ) {
        var nonUpscaleByGroup: [String: [Generation]] = [:]
        for g in generations where g.kind != "upscale" {
            nonUpscaleByGroup[g.groupID, default: []].append(g)
        }
        var imagesByGenID: [String: [StoredImage]] = [:]
        var imageByFilename: [String: StoredImage] = [:]
        for img in images {
            imagesByGenID[img.generationID, default: []].append(img)
            imageByFilename[img.filename] = img
        }

        for idx in generations.indices {
            let gen = generations[idx]
            let isQDSRefine = gen.kind == "img2img"
                || (gen.kind == "txt2img" && (gen.contextImage?.isEmpty == false) && gen.params.imageStrength != nil)
            guard isQDSRefine else { continue }

            var params = gen.params
            if params.imageStrength == nil {
                params.imageStrength = Catalogue.defaultRefineStrength
            }

            if params.sourceImageFilename == nil {
                if let ctx = gen.contextImage, !ctx.isEmpty, let directImg = imageByFilename[ctx] {
                    params.sourceImageFilename = directImg.filename
                    params.sourceGenerationID = directImg.generationID
                } else {
                    let candidates = (nonUpscaleByGroup[gen.groupID] ?? []).filter { $0.id != gen.id }
                    var matchedGen: Generation?
                    var matchedFile: String?
                    if let seed = gen.seeds.first {
                        for cand in candidates {
                            if let match = (imagesByGenID[cand.id] ?? []).first(where: { $0.seed == seed }) {
                                matchedGen = cand
                                matchedFile = match.filename
                                break
                            }
                        }
                    }
                    if let srcGen = matchedGen, let srcFile = matchedFile {
                        params.sourceGenerationID = srcGen.id
                        params.sourceImageFilename = srcFile
                    } else if let ctx = gen.contextImage, !ctx.isEmpty {
                        params.sourceImageFilename = ctx
                    }
                }
            }
            generations[idx].params = params
        }
    }

    private static func readText(_ stmt: OpaquePointer, _ index: Int32) -> String {
        guard let cStr = sqlite3_column_text(stmt, index) else { return "" }
        return String(cString: cStr)
    }

    private static func readOptionalText(_ stmt: OpaquePointer, _ index: Int32) -> String? {
        guard sqlite3_column_type(stmt, index) != SQLITE_NULL,
              let cStr = sqlite3_column_text(stmt, index) else {
            return nil
        }
        return String(cString: cStr)
    }

    private static func readOptionalDouble(_ stmt: OpaquePointer, _ index: Int32) -> Double? {
        guard sqlite3_column_type(stmt, index) != SQLITE_NULL else { return nil }
        return sqlite3_column_double(stmt, index)
    }
}
