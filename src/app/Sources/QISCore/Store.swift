import Foundation
import SQLite3

private let sqliteTransient = unsafeBitCast(-1, to: sqlite3_destructor_type.self)

public enum GenerationStatus: String, Codable, Equatable, Sendable, CaseIterable {
    case queued
    case running
    case completed
    case failed
    case cancelled

    public var isActive: Bool {
        self == .queued || self == .running
    }

    public var isTerminal: Bool {
        !isActive
    }

    /// Strict lifecycle transitions: `queued -> running|cancelled`, `running -> completed|failed|cancelled`.
    public func canTransition(to next: GenerationStatus) -> Bool {
        switch (self, next) {
        case (.queued, .running), (.queued, .cancelled):
            return true
        case (.running, .completed), (.running, .failed), (.running, .cancelled):
            return true
        default:
            return false
        }
    }
}

public struct GenerationParams: Codable, Equatable, Sendable {
    public var sampler: String?
    public var preset: String?
    public var variant: String?
    public var aspect: String?
    public var orientation: String?
    public var minArea: Int?
    public var guidance: Double?
    public var imageStrength: Double?
    public var stepsFromPreset: Bool?
    public var upscaleScale: Int?
    public var upscaleModel: String?
    public var sourceGenerationID: String?
    public var sourceImageFilename: String?
    /// Reference image filenames stored in the library (`images/`) for reference-image edits.
    public var referenceImages: [String]?
    /// Whether the user enabled Enhance (local prompt rewriter) for this generation.
    public var enhance: Bool?
    /// Video generations (`medium == .video`): frames per clip (`8k+1`), frames per second, sound on/off, and the first / last
    /// frame as library filenames in `images/` (the one context-image store; `ContextInputs`).
    public var frames: Int?
    public var fps: Int?
    public var audio: Bool?
    public var firstFrame: String?
    public var lastFrame: String?
    /// Video generations: the LTX decoder captured when the job was queued. `nil` (older jobs) reads as Fast.
    public var videoDecoder: LTXVideoDecoderPreference?

    /// The decoder the job uses: its captured choice, or Fast for a job queued before the choice existed.
    public var effectiveVideoDecoder: LTXVideoDecoderPreference { videoDecoder ?? .fast }

    enum CodingKeys: String, CodingKey {
        case sampler
        case preset
        case variant
        case aspect
        case orientation
        case minArea = "min_area"
        case guidance
        case imageStrength = "image_strength"
        case stepsFromPreset = "steps_from_preset"
        case upscaleScale = "upscale_scale"
        case upscaleModel = "upscale_model"
        case sourceGenerationID = "source_generation_id"
        case sourceImageFilename = "source_image_filename"
        case referenceImages = "reference_images"
        case enhance
        case frames
        case fps
        case audio
        case firstFrame = "first_frame"
        case lastFrame = "last_frame"
        case videoDecoder = "video_decoder"
    }

    public init(
        sampler: String? = nil,
        preset: String? = nil,
        variant: String? = nil,
        aspect: String? = nil,
        orientation: String? = nil,
        minArea: Int? = nil,
        guidance: Double? = nil,
        imageStrength: Double? = nil,
        stepsFromPreset: Bool? = nil,
        upscaleScale: Int? = nil,
        upscaleModel: String? = nil,
        sourceGenerationID: String? = nil,
        sourceImageFilename: String? = nil,
        referenceImages: [String]? = nil,
        enhance: Bool? = nil,
        frames: Int? = nil,
        fps: Int? = nil,
        audio: Bool? = nil,
        firstFrame: String? = nil,
        lastFrame: String? = nil,
        videoDecoder: LTXVideoDecoderPreference? = nil
    ) {
        self.sampler = sampler
        self.preset = preset
        self.variant = variant
        self.aspect = aspect
        self.orientation = orientation
        self.minArea = minArea
        self.guidance = guidance
        self.imageStrength = imageStrength
        self.stepsFromPreset = stepsFromPreset
        self.upscaleScale = upscaleScale
        self.upscaleModel = upscaleModel
        self.sourceGenerationID = sourceGenerationID
        self.sourceImageFilename = sourceImageFilename
        self.referenceImages = referenceImages
        self.enhance = enhance
        self.frames = frames
        self.fps = fps
        self.audio = audio
        self.firstFrame = firstFrame
        self.lastFrame = lastFrame
        self.videoDecoder = videoDecoder
    }
}

/// What a generation produces: PNG images or MP4 clips (`generations.medium`; rows from before video are `image`).
public enum GenerationMedium: String, Codable, Equatable, Sendable, CaseIterable {
    case image
    case video
}

public struct Project: Codable, Equatable, Sendable, Identifiable {
    public var id: String
    public var title: String?
    public var createdAt: Double
    public var updatedAt: Double

    public init(id: String, title: String?, createdAt: Double, updatedAt: Double) {
        self.id = id
        self.title = title
        self.createdAt = createdAt
        self.updatedAt = updatedAt
    }
}

public struct ProjectSummary: Codable, Equatable, Sendable, Identifiable {
    public var id: String { project.id }
    public var project: Project
    public var coverImage: String?
    public var generationCount: Int
    public var imageCount: Int
    public var isGenerating: Bool
    /// Clips of the project (`clips` rows); the toolbar and rail count images and clips.
    public var clipCount: Int
    /// Poster of the project's latest clip (`posters/<name>`): the rail's cover for a project that has no image yet.
    public var coverPoster: String?

    public init(
        project: Project,
        coverImage: String?,
        generationCount: Int,
        imageCount: Int,
        isGenerating: Bool,
        clipCount: Int = 0,
        coverPoster: String? = nil
    ) {
        self.project = project
        self.coverImage = coverImage
        self.generationCount = generationCount
        self.imageCount = imageCount
        self.isGenerating = isGenerating
        self.clipCount = clipCount
        self.coverPoster = coverPoster
    }
}

public struct StoredImage: Codable, Equatable, Sendable {
    public var generationID: String
    public var position: Int
    public var filename: String
    public var seed: Int64
    public var width: Int?
    public var height: Int?
    public var sourceFilename: String?
    /// ADR 0008: non-nil while the content filter hides this image. Never persisted: a hidden image has no row, its file waits in
    /// `Paths.quarantineDir` and `Store.held` carries it (`Store.holdImage`) until "Show anyway" (`Store.revealImage`).
    public var hold: HoldReason?

    public init(
        generationID: String,
        position: Int,
        filename: String,
        seed: Int64,
        width: Int? = nil,
        height: Int? = nil,
        sourceFilename: String? = nil,
        hold: HoldReason? = nil
    ) {
        self.generationID = generationID
        self.position = position
        self.filename = filename
        self.seed = seed
        self.width = width
        self.height = height
        self.sourceFilename = sourceFilename
        self.hold = hold
    }
}

/// One MP4 of a video generation (`clips` row): `clips/<filename>` plus its poster frame `posters/<posterFilename>`.
public struct StoredClip: Codable, Equatable, Sendable {
    public var generationID: String
    public var position: Int
    public var filename: String
    public var posterFilename: String?
    public var seed: Int64
    public var width: Int?
    public var height: Int?
    public var frames: Int?
    public var fps: Int?
    /// Seconds (`frames / fps`).
    public var duration: Double?
    public var hasAudio: Bool
    /// ADR 0008: as `StoredImage.hold`; a held clip's MP4 and poster are in quarantine, not in `clips/` / `posters/`.
    public var hold: HoldReason?

    public init(
        generationID: String,
        position: Int,
        filename: String,
        posterFilename: String? = nil,
        seed: Int64,
        width: Int? = nil,
        height: Int? = nil,
        frames: Int? = nil,
        fps: Int? = nil,
        duration: Double? = nil,
        hasAudio: Bool = false,
        hold: HoldReason? = nil
    ) {
        self.generationID = generationID
        self.position = position
        self.filename = filename
        self.posterFilename = posterFilename
        self.seed = seed
        self.width = width
        self.height = height
        self.frames = frames
        self.fps = fps
        self.duration = duration
        self.hasAudio = hasAudio
        self.hold = hold
    }
}

/// One picture or clip of the library for a picker: `Store.libraryItems`.
public struct LibraryItem: Equatable, Sendable, Identifiable {
    public enum Kind: String, Sendable { case image, clip }

    public var kind: Kind
    public var generationID: String
    public var projectID: String
    public var position: Int
    /// `images/<filename>` or `clips/<filename>`.
    public var filename: String
    /// Thumbnail (images) or poster frame (clips; nil when the clip has none).
    public var previewURL: URL?
    public var fileURL: URL
    public var seed: Int64
    public var width: Int?
    public var height: Int?
    /// Seconds; clips only.
    public var duration: Double?
    public var hasAudio: Bool
    public var prompt: String
    public var createdAt: Double

    public var id: String { "\(kind.rawValue):\(generationID):\(position)" }
}

public struct Generation: Codable, Equatable, Sendable, Identifiable {
    public var id: String
    public var projectID: String
    public var groupID: String
    public var prompt: String
    public var negativePrompt: String?
    public var rewrittenPrompt: String?
    public var rewriteError: String?
    public var modelID: String
    public var kind: String
    public var n: Int
    public var width: Int
    public var height: Int
    public var steps: Int
    public var params: GenerationParams
    public var seeds: [Int64]
    public var contextImage: String?
    public var status: GenerationStatus
    public var error: String?
    public var createdAt: Double
    public var startedAt: Double?
    public var finishedAt: Double?
    public var images: [StoredImage]
    /// Image or video (`generations.medium`).
    public var medium: GenerationMedium
    /// The clips of a video generation (empty for images).
    public var clips: [StoredClip]
    /// Krea 2 styles applied to this generation, in order (the `styles` JSON column); empty for every other generation.
    public var styles: [AppliedStyle]

    /// True when this generation is an image-to-image refinement (native or imported from QDS).
    public var isRefinement: Bool {
        if kind == "img2img" { return true }
        if kind == "txt2img",
           let ctx = contextImage, !ctx.isEmpty,
           params.imageStrength != nil {
            return true
        }
        return false
    }

    /// The source image filename for a refinement, if any.
    public var refineSourceFilename: String? {
        guard isRefinement else { return nil }
        if let src = params.sourceImageFilename, !src.isEmpty {
            return src
        }
        if let ctx = contextImage, !ctx.isEmpty {
            return ctx
        }
        return nil
    }

    /// Reference image filenames for reference-image editing (native or imported QDS edits).
    public var referenceImageFilenames: [String] {
        guard !isRefinement, kind != "upscale", medium == .image else { return [] }
        if let refs = params.referenceImages, !refs.isEmpty {
            return refs.filter { !$0.isEmpty }
        }
        if let ctx = contextImage, !ctx.isEmpty {
            return [ctx]
        }
        return []
    }

    /// True when this generation was conditioned on one or more reference images (not img2img/upscale).
    public var isReferenceEdit: Bool {
        !referenceImageFilenames.isEmpty
    }

    public init(
        id: String,
        projectID: String,
        groupID: String,
        prompt: String,
        negativePrompt: String? = nil,
        rewrittenPrompt: String? = nil,
        rewriteError: String? = nil,
        modelID: String,
        kind: String,
        n: Int,
        width: Int,
        height: Int,
        steps: Int,
        params: GenerationParams = GenerationParams(),
        seeds: [Int64],
        contextImage: String? = nil,
        status: GenerationStatus = .queued,
        error: String? = nil,
        createdAt: Double,
        startedAt: Double? = nil,
        finishedAt: Double? = nil,
        images: [StoredImage] = [],
        styles: [AppliedStyle] = [],
        medium: GenerationMedium = .image,
        clips: [StoredClip] = []
    ) {
        self.id = id
        self.projectID = projectID
        self.groupID = groupID
        self.prompt = prompt
        self.negativePrompt = negativePrompt
        self.rewrittenPrompt = rewrittenPrompt
        self.rewriteError = rewriteError
        self.modelID = modelID
        self.kind = kind
        self.n = n
        self.width = width
        self.height = height
        self.steps = steps
        self.params = params
        self.seeds = seeds
        self.contextImage = contextImage
        self.status = status
        self.error = error
        self.createdAt = createdAt
        self.startedAt = startedAt
        self.finishedAt = finishedAt
        self.images = images
        self.styles = styles
        self.medium = medium
        self.clips = clips
    }
}

public struct GenerationGroup: Codable, Equatable, Sendable, Identifiable {
    public var id: String { groupID }
    public var groupID: String
    public var generations: [Generation]

    public init(groupID: String, generations: [Generation]) {
        self.groupID = groupID
        self.generations = generations
    }
}

public struct ImportRecord: Codable, Equatable, Sendable, Identifiable {
    public var id: Int64
    public var source: String
    public var importedAt: Double
    public var countsJSON: String

    public init(id: Int64, source: String, importedAt: Double, countsJSON: String) {
        self.id = id
        self.source = source
        self.importedAt = importedAt
        self.countsJSON = countsJSON
    }
}

public enum StoreError: Error, LocalizedError, Equatable {
    case sqlite(code: Int32, message: String)
    case projectNotFound(String)
    case generationNotFound(String)
    case groupNotInProject(groupID: String, projectID: String)
    case invalidStatusTransition(from: GenerationStatus, to: GenerationStatus)
    case corruptedData(String)
    /// The library was written by a newer build (`user_version` above `Store.latestSchemaVersion`): not opened.
    case newerSchema(found: Int32, known: Int32)

    /// The sentence the user reads when the library is refused for being newer.
    public static let newerSchemaMessage = "This library was last opened by a newer version of Quantum Image Studio. Update the app to open it."

    public var errorDescription: String? {
        switch self {
        case .sqlite(let code, let message):
            return "SQLite error (\(code)): \(message)"
        case .projectNotFound(let id):
            return "Project not found: \(id)"
        case .generationNotFound(let id):
            return "Generation not found: \(id)"
        case .groupNotInProject(let groupID, let projectID):
            return "Group '\(groupID)' does not belong to project '\(projectID)'"
        case .invalidStatusTransition(let from, let to):
            return "Forbidden generation status transition: \(from.rawValue) -> \(to.rawValue)"
        case .corruptedData(let msg):
            return "Corrupted store data: \(msg)"
        case .newerSchema:
            return Self.newerSchemaMessage
        }
    }
}

/// Durable SQLite store for Quantum Image Studio (WAL, foreign keys on, schema-versioned migrations).
public final class Store: @unchecked Sendable {
    public static let titleLimit = 80
    /// The failure message of a queued `upscale` row found in an older library: QIS no longer runs that job.
    public static let upscaleMovedErrorMessage = "Upscaling moved to Quantum Upscaler"

    public struct Migration: Sendable {
        public let version: Int32
        public let sql: String
    }

    public static let migrations: [Migration] = [
        Migration(
            version: 1,
            sql: """
            CREATE TABLE IF NOT EXISTS projects (
                id TEXT PRIMARY KEY,
                title TEXT,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS generations (
                id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                group_id TEXT NOT NULL,
                prompt TEXT NOT NULL,
                negative_prompt TEXT,
                rewritten_prompt TEXT,
                rewrite_error TEXT,
                model_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                n INTEGER NOT NULL,
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                steps INTEGER NOT NULL,
                params TEXT NOT NULL,
                seeds TEXT NOT NULL,
                context_image TEXT,
                status TEXT NOT NULL CHECK (status IN ('queued','running','completed','failed','cancelled')),
                error TEXT,
                created_at REAL NOT NULL,
                started_at REAL,
                finished_at REAL
            );

            CREATE INDEX IF NOT EXISTS generations_by_project
                ON generations (project_id, created_at);
            CREATE INDEX IF NOT EXISTS generations_by_group
                ON generations (group_id, created_at);

            CREATE TABLE IF NOT EXISTS images (
                generation_id TEXT NOT NULL REFERENCES generations(id) ON DELETE CASCADE,
                position INTEGER NOT NULL,
                filename TEXT NOT NULL,
                seed INTEGER NOT NULL,
                width INTEGER,
                height INTEGER,
                PRIMARY KEY (generation_id, position)
            );

            CREATE INDEX IF NOT EXISTS images_by_filename
                ON images (filename);

            CREATE TABLE IF NOT EXISTS imports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source TEXT NOT NULL,
                imported_at REAL NOT NULL,
                counts TEXT NOT NULL
            );
            """
        ),
        Migration(
            version: 2,
            sql: """
            ALTER TABLE images ADD COLUMN source_filename TEXT;
            CREATE INDEX IF NOT EXISTS images_by_source
                ON images (source_filename);
            """
        ),
        Migration(
            version: 3,
            sql: """
            ALTER TABLE generations ADD COLUMN styles TEXT;
            """
        ),
        // Video: a generation is an image or a clip batch (`medium`, default `image`: every existing row stays an image). Video
        // parameters (frames, fps, audio, first / last frame) live in the existing `params` JSON; the MP4s are `clips` rows.
        Migration(
            version: 4,
            sql: """
            ALTER TABLE generations ADD COLUMN medium TEXT NOT NULL DEFAULT 'image';

            CREATE TABLE IF NOT EXISTS clips (
                generation_id TEXT NOT NULL REFERENCES generations(id) ON DELETE CASCADE,
                position INTEGER NOT NULL,
                filename TEXT NOT NULL,
                poster_filename TEXT,
                seed INTEGER NOT NULL,
                width INTEGER,
                height INTEGER,
                frames INTEGER,
                fps INTEGER,
                duration REAL,
                has_audio INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (generation_id, position)
            );

            CREATE INDEX IF NOT EXISTS clips_by_filename
                ON clips (filename);
            """
        ),
    ]

    public static var latestSchemaVersion: Int32 {
        migrations.last?.version ?? 0
    }

    public let paths: Paths
    /// Outputs the content filter hides (ADR 0008): in memory, merged into every read of a generation, never in the database.
    public let held = HeldOutputs()
    private let lock = NSLock()
    private var db: OpaquePointer?

    public init(paths: Paths) throws {
        self.paths = paths
        try paths.ensureDirectories()

        var handle: OpaquePointer?
        let flags = SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX
        let rc = sqlite3_open_v2(paths.databaseURL.path, &handle, flags, nil)
        guard rc == SQLITE_OK, let handle else {
            let msg = handle.flatMap { String(cString: sqlite3_errmsg($0)) } ?? "sqlite3_open_v2 failed"
            if let handle { sqlite3_close(handle) }
            throw StoreError.sqlite(code: rc, message: msg)
        }
        self.db = handle

        do {
            // A library written by a newer build is refused before anything is written to it (no pragma, no migration).
            let found = try readUserVersion()
            if found > Self.latestSchemaVersion { throw StoreError.newerSchema(found: found, known: Self.latestSchemaVersion) }
            try exec("PRAGMA foreign_keys = ON;")
            try exec("PRAGMA journal_mode = WAL;")
            try exec("PRAGMA busy_timeout = 5000;")
            try runMigrations()
        } catch {
            sqlite3_close(handle)
            self.db = nil
            throw error
        }
    }

    deinit {
        if let db {
            sqlite3_close(db)
        }
    }

    public func close() {
        lock.lock()
        defer { lock.unlock() }
        if let handle = db {
            sqlite3_close(handle)
            db = nil
        }
    }

    public func schemaVersion() throws -> Int32 {
        try withLock {
            try readUserVersion()
        }
    }

    public func journalMode() throws -> String {
        try withLock {
            let stmt = try prepare("PRAGMA journal_mode;")
            defer { sqlite3_finalize(stmt) }
            guard sqlite3_step(stmt) == SQLITE_ROW, let cStr = sqlite3_column_text(stmt, 0) else {
                return ""
            }
            return String(cString: cStr)
        }
    }

    // MARK: - Projects CRUD

    @discardableResult
    public func createProject(
        id: String? = nil,
        title: String? = nil,
        createdAt: Double? = nil,
        updatedAt: Double? = nil
    ) throws -> Project {
        let now = Date().timeIntervalSince1970
        let pid = id ?? Self.makeID()
        let cleaned = Self.cleanTitle(title)
        let cAt = createdAt ?? now
        let uAt = updatedAt ?? cAt

        return try withLock {
            try inTransaction {
                let stmt = try prepare(
                    "INSERT INTO projects (id, title, created_at, updated_at) VALUES (?, ?, ?, ?);"
                )
                defer { sqlite3_finalize(stmt) }
                bindText(stmt, 1, pid)
                bindOptionalText(stmt, 2, cleaned)
                sqlite3_bind_double(stmt, 3, cAt)
                sqlite3_bind_double(stmt, 4, uAt)
                try stepDone(stmt)
            }
            return Project(id: pid, title: cleaned, createdAt: cAt, updatedAt: uAt)
        }
    }

    public func getProject(id: String) throws -> Project? {
        try withLock {
            try fetchProject(id: id)
        }
    }

    @discardableResult
    public func renameProject(id: String, title: String?, now: Double = Date().timeIntervalSince1970) throws -> Project? {
        let cleaned = Self.cleanTitle(title)
        return try withLock {
            try inTransaction {
                let stmt = try prepare("UPDATE projects SET title = ?, updated_at = ? WHERE id = ?;")
                defer { sqlite3_finalize(stmt) }
                bindOptionalText(stmt, 1, cleaned)
                sqlite3_bind_double(stmt, 2, now)
                bindText(stmt, 3, id)
                try stepDone(stmt)
                if sqlite3_changes(db) == 0 {
                    return nil
                }
                return try fetchProject(id: id)
            }
        }
    }

    public func listProjects() throws -> [ProjectSummary] {
        try withLock {
            let sql = """
            SELECT
                p.id,
                p.title,
                p.created_at,
                p.updated_at,
                (
                    SELECT i.filename
                    FROM images i
                    JOIN generations g ON g.id = i.generation_id
                    WHERE g.project_id = p.id
                    ORDER BY g.created_at DESC, g.rowid DESC, i.position DESC
                    LIMIT 1
                ) AS cover_image,
                (SELECT COUNT(*) FROM generations g WHERE g.project_id = p.id) AS gen_count,
                (
                    SELECT COUNT(*)
                    FROM images i
                    JOIN generations g ON g.id = i.generation_id
                    WHERE g.project_id = p.id
                ) AS img_count,
                EXISTS (
                    SELECT 1 FROM generations g
                    WHERE g.project_id = p.id AND g.status IN ('queued', 'running')
                ) AS is_generating,
                (
                    SELECT COUNT(*)
                    FROM clips c
                    JOIN generations g ON g.id = c.generation_id
                    WHERE g.project_id = p.id
                ) AS clip_count,
                (
                    SELECT c.poster_filename
                    FROM clips c
                    JOIN generations g ON g.id = c.generation_id
                    WHERE g.project_id = p.id AND c.poster_filename IS NOT NULL
                    ORDER BY g.created_at DESC, g.rowid DESC, c.position DESC
                    LIMIT 1
                ) AS cover_poster
            FROM projects p
            ORDER BY p.updated_at DESC, p.rowid DESC;
            """
            let stmt = try prepare(sql)
            defer { sqlite3_finalize(stmt) }

            var results: [ProjectSummary] = []
            while true {
                let rc = sqlite3_step(stmt)
                if rc == SQLITE_DONE { break }
                guard rc == SQLITE_ROW else { throw lastError(rc) }
                let project = Project(
                    id: columnText(stmt, 0),
                    title: columnOptionalText(stmt, 1),
                    createdAt: sqlite3_column_double(stmt, 2),
                    updatedAt: sqlite3_column_double(stmt, 3)
                )
                results.append(
                    ProjectSummary(
                        project: project,
                        coverImage: columnOptionalText(stmt, 4),
                        generationCount: Int(sqlite3_column_int64(stmt, 5)),
                        imageCount: Int(sqlite3_column_int64(stmt, 6)),
                        isGenerating: sqlite3_column_int64(stmt, 7) != 0,
                        clipCount: Int(sqlite3_column_int64(stmt, 8)),
                        coverPoster: columnOptionalText(stmt, 9)
                    )
                )
            }
            return results
        }
    }

    /// Deletes a project, cascades generations and images, and removes their files in `images/` and `thumbnails/`.
    /// Returns `true` iff a project row was deleted.
    @discardableResult
    public func deleteProject(id: String) throws -> Bool {
        let heldIDs = held.generationIDs
        let (deleted, filesToUnlink, clipsToUnlink): (Bool, [String], [StoredClip]) = try withLock {
            try inTransaction {
                guard try fetchProject(id: id) != nil else { return (false, [], []) }
                let candidates = try filenamesForProject(id: id)
                let clips = try clipsOfProject(id: id)
                let stmt = try prepare("DELETE FROM projects WHERE id = ?;")
                defer { sqlite3_finalize(stmt) }
                bindText(stmt, 1, id)
                try stepDone(stmt)
                let unreferenced = try filterUnreferenced(candidates)
                return (true, unreferenced, clips)
            }
        }
        if deleted {
            unlinkFiles(filesToUnlink)
            unlinkClips(clipsToUnlink)
            pruneHeldOrphans(among: heldIDs)
        }
        return deleted
    }

    // MARK: - Generations

    @discardableResult
    public func appendGeneration(
        id: String? = nil,
        projectID: String,
        groupID: String? = nil,
        prompt: String,
        negativePrompt: String? = nil,
        rewrittenPrompt: String? = nil,
        rewriteError: String? = nil,
        modelID: String,
        kind: String = "txt2img",
        n: Int = 1,
        width: Int,
        height: Int,
        steps: Int,
        params: GenerationParams = GenerationParams(),
        seeds: [Int64],
        contextImage: String? = nil,
        styles: [AppliedStyle] = [],
        medium: GenerationMedium = .image,
        createdAt: Double = Date().timeIntervalSince1970
    ) throws -> Generation {
        let genID = id ?? Self.makeID()
        let resolvedGroupID = groupID ?? genID
        let paramsJSON = try encodeJSON(params)
        let seedsJSON = try encodeJSON(seeds)
        let stylesJSON: String? = styles.isEmpty ? nil : try encodeJSON(styles)

        return try withLock {
            try inTransaction {
                guard let project = try fetchProject(id: projectID) else {
                    throw StoreError.projectNotFound(projectID)
                }
                if let explicitGroup = groupID {
                    let checkStmt = try prepare(
                        "SELECT 1 FROM generations WHERE project_id = ? AND group_id = ? LIMIT 1;"
                    )
                    defer { sqlite3_finalize(checkStmt) }
                    bindText(checkStmt, 1, projectID)
                    bindText(checkStmt, 2, explicitGroup)
                    if sqlite3_step(checkStmt) != SQLITE_ROW {
                        throw StoreError.groupNotInProject(groupID: explicitGroup, projectID: projectID)
                    }
                }

                let stmt = try prepare(
                    """
                    INSERT INTO generations (
                        id, project_id, group_id, prompt, negative_prompt,
                        rewritten_prompt, rewrite_error, model_id, kind, n,
                        width, height, steps, params, seeds, context_image,
                        status, error, created_at, started_at, finished_at, styles, medium
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'queued', NULL, ?, NULL, NULL, ?, ?);
                    """
                )
                defer { sqlite3_finalize(stmt) }
                bindText(stmt, 1, genID)
                bindText(stmt, 2, projectID)
                bindText(stmt, 3, resolvedGroupID)
                bindText(stmt, 4, prompt)
                bindOptionalText(stmt, 5, negativePrompt)
                bindOptionalText(stmt, 6, rewrittenPrompt)
                bindOptionalText(stmt, 7, rewriteError)
                bindText(stmt, 8, modelID)
                bindText(stmt, 9, kind)
                sqlite3_bind_int64(stmt, 10, Int64(n))
                sqlite3_bind_int64(stmt, 11, Int64(width))
                sqlite3_bind_int64(stmt, 12, Int64(height))
                sqlite3_bind_int64(stmt, 13, Int64(steps))
                bindText(stmt, 14, paramsJSON)
                bindText(stmt, 15, seedsJSON)
                bindOptionalText(stmt, 16, contextImage)
                sqlite3_bind_double(stmt, 17, createdAt)
                bindOptionalText(stmt, 18, stylesJSON)
                bindText(stmt, 19, medium.rawValue)
                try stepDone(stmt)

                if project.title == nil {
                    let autoTitle = Self.cleanTitle(prompt)
                    let upd = try prepare("UPDATE projects SET title = ?, updated_at = ? WHERE id = ?;")
                    defer { sqlite3_finalize(upd) }
                    bindOptionalText(upd, 1, autoTitle)
                    sqlite3_bind_double(upd, 2, createdAt)
                    bindText(upd, 3, projectID)
                    try stepDone(upd)
                } else {
                    let upd = try prepare("UPDATE projects SET updated_at = ? WHERE id = ?;")
                    defer { sqlite3_finalize(upd) }
                    sqlite3_bind_double(upd, 1, createdAt)
                    bindText(upd, 2, projectID)
                    try stepDone(upd)
                }

                guard let inserted = try fetchGeneration(id: genID) else {
                    throw StoreError.generationNotFound(genID)
                }
                return inserted
            }
        }
    }

    public func getGeneration(id: String) throws -> Generation? {
        try withLock {
            try fetchGeneration(id: id)
        }
    }

    /// Lists all `queued` generations in FIFO order (`created_at ASC, rowid ASC`).
    public func listQueuedGenerations() throws -> [Generation] {
        try withLock {
            let stmt = try prepare(
                """
                SELECT
                    id, project_id, group_id, prompt, negative_prompt,
                    rewritten_prompt, rewrite_error, model_id, kind, n,
                    width, height, steps, params, seeds, context_image,
                    status, error, created_at, started_at, finished_at, styles, medium
                FROM generations
                WHERE status = 'queued'
                ORDER BY created_at ASC, rowid ASC;
                """
            )
            defer { sqlite3_finalize(stmt) }
            var results: [Generation] = []
            while true {
                let rc = sqlite3_step(stmt)
                if rc == SQLITE_DONE { break }
                guard rc == SQLITE_ROW else { throw lastError(rc) }
                // One unreadable row is skipped, never deleted or rewritten; the others still load.
                if let gen = try? decodeGenerationRow(stmt) { results.append(gen) }
            }
            let imagesByGen = try fetchImages(forGenerationIDs: results.map(\.id))
            let clipsByGen = try fetchClips(forGenerationIDs: results.map(\.id))
            for i in results.indices {
                results[i].images = imagesByGen[results[i].id] ?? []
                results[i].clips = clipsByGen[results[i].id] ?? []
            }
            return results
        }
    }

    /// Returns the oldest `queued` generation in FIFO order, or `nil` if the queue is empty.
    public func nextQueuedGeneration() throws -> Generation? {
        try withLock {
            let stmt = try prepare(
                """
                SELECT
                    id, project_id, group_id, prompt, negative_prompt,
                    rewritten_prompt, rewrite_error, model_id, kind, n,
                    width, height, steps, params, seeds, context_image,
                    status, error, created_at, started_at, finished_at, styles, medium
                FROM generations
                WHERE status = 'queued'
                ORDER BY created_at ASC, rowid ASC;
                """
            )
            defer { sqlite3_finalize(stmt) }
            // The oldest queued row this version can read; an unreadable one stays in the table, untouched.
            var found: Generation?
            while found == nil {
                let rc = sqlite3_step(stmt)
                if rc == SQLITE_DONE { return nil }
                guard rc == SQLITE_ROW else { throw lastError(rc) }
                found = try? decodeGenerationRow(stmt)
            }
            guard var gen = found else { return nil }
            gen.images = try fetchImages(forGenerationIDs: [gen.id])[gen.id] ?? []
            gen.clips = try fetchClips(forGenerationIDs: [gen.id])[gen.id] ?? []
            return gen
        }
    }

    /// Lists all `running` and `queued` generations (running first, then queued in FIFO order).
    public func listActiveGenerations() throws -> [Generation] {
        try withLock {
            let stmt = try prepare(
                """
                SELECT
                    id, project_id, group_id, prompt, negative_prompt,
                    rewritten_prompt, rewrite_error, model_id, kind, n,
                    width, height, steps, params, seeds, context_image,
                    status, error, created_at, started_at, finished_at, styles, medium
                FROM generations
                WHERE status IN ('running', 'queued')
                ORDER BY CASE WHEN status = 'running' THEN 0 ELSE 1 END, created_at ASC, rowid ASC;
                """
            )
            defer { sqlite3_finalize(stmt) }
            var results: [Generation] = []
            while true {
                let rc = sqlite3_step(stmt)
                if rc == SQLITE_DONE { break }
                guard rc == SQLITE_ROW else { throw lastError(rc) }
                // One unreadable row is skipped, never deleted or rewritten; the others still load.
                if let gen = try? decodeGenerationRow(stmt) { results.append(gen) }
            }
            let imagesByGen = try fetchImages(forGenerationIDs: results.map(\.id))
            let clipsByGen = try fetchClips(forGenerationIDs: results.map(\.id))
            for i in results.indices {
                results[i].images = imagesByGen[results[i].id] ?? []
                results[i].clips = clipsByGen[results[i].id] ?? []
            }
            return results
        }
    }

    /// Moves a `queued` generation one position earlier in the FIFO queue. Returns `true` if moved.
    @discardableResult
    public func moveQueuedGenerationUp(id: String) throws -> Bool {
        try withLock {
            try inTransaction {
                let stmt = try prepare(
                    "SELECT id, created_at FROM generations WHERE status = 'queued' ORDER BY created_at ASC, rowid ASC;"
                )
                defer { sqlite3_finalize(stmt) }
                var rows: [(id: String, createdAt: Double)] = []
                while true {
                    let rc = sqlite3_step(stmt)
                    if rc == SQLITE_DONE { break }
                    guard rc == SQLITE_ROW else { throw lastError(rc) }
                    rows.append((columnText(stmt, 0), sqlite3_column_double(stmt, 1)))
                }
                guard let idx = rows.firstIndex(where: { $0.id == id }), idx > 0 else {
                    return false
                }
                let prev = rows[idx - 1]
                let newCreatedAt: Double
                if idx >= 2 {
                    let beforePrev = rows[idx - 2]
                    if beforePrev.createdAt < prev.createdAt {
                        newCreatedAt = (beforePrev.createdAt + prev.createdAt) / 2.0
                    } else {
                        newCreatedAt = prev.createdAt - 0.001
                    }
                } else {
                    newCreatedAt = prev.createdAt - 1.0
                }
                let upd = try prepare("UPDATE generations SET created_at = ? WHERE id = ? AND status = 'queued';")
                defer { sqlite3_finalize(upd) }
                sqlite3_bind_double(upd, 1, newCreatedAt)
                bindText(upd, 2, id)
                try stepDone(upd)
                return sqlite3_changes(db) > 0
            }
        }
    }

    /// Returns project IDs whose title or any contained generation prompt matches `query` (case-insensitive substring).
    public func projectIDsMatching(query: String) throws -> Set<String> {
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return [] }
        let escaped = trimmed
            .replacingOccurrences(of: "\\", with: "\\\\")
            .replacingOccurrences(of: "%", with: "\\%")
            .replacingOccurrences(of: "_", with: "\\_")
        let pattern = "%\(escaped)%"
        return try withLock {
            let sql = """
            SELECT id FROM projects
            WHERE lower(COALESCE(title, '')) LIKE lower(?) ESCAPE '\\'
            UNION
            SELECT DISTINCT project_id FROM generations
            WHERE lower(prompt) LIKE lower(?) ESCAPE '\\';
            """
            let stmt = try prepare(sql)
            defer { sqlite3_finalize(stmt) }
            bindText(stmt, 1, pattern)
            bindText(stmt, 2, pattern)
            var ids = Set<String>()
            while true {
                let rc = sqlite3_step(stmt)
                if rc == SQLITE_DONE { break }
                guard rc == SQLITE_ROW else { throw lastError(rc) }
                ids.insert(columnText(stmt, 0))
            }
            return ids
        }
    }

    /// Updates the `seeds` JSON array for a generation.
    @discardableResult
    public func updateGenerationSeeds(id: String, seeds: [Int64]) throws -> Generation {
        let seedsJSON = try encodeJSON(seeds)
        return try withLock {
            try inTransaction {
                let stmt = try prepare("UPDATE generations SET seeds = ? WHERE id = ?;")
                defer { sqlite3_finalize(stmt) }
                bindText(stmt, 1, seedsJSON)
                bindText(stmt, 2, id)
                try stepDone(stmt)
                guard let updated = try fetchGeneration(id: id) else {
                    throw StoreError.generationNotFound(id)
                }
                return updated
            }
        }
    }

    /// Persists the rewritten prompt or rewrite error on a generation row.
    @discardableResult
    public func updateGenerationRewrite(
        id: String,
        rewrittenPrompt: String?,
        rewriteError: String?
    ) throws -> Generation {
        try withLock {
            try inTransaction {
                let stmt = try prepare("UPDATE generations SET rewritten_prompt = ?, rewrite_error = ? WHERE id = ?;")
                defer { sqlite3_finalize(stmt) }
                bindOptionalText(stmt, 1, rewrittenPrompt)
                bindOptionalText(stmt, 2, rewriteError)
                bindText(stmt, 3, id)
                try stepDone(stmt)
                guard let updated = try fetchGeneration(id: id) else {
                    throw StoreError.generationNotFound(id)
                }
                return updated
            }
        }
    }

    /// Strict status transition: `queued -> running -> completed|failed|cancelled` only.
    /// Any other transition throws `StoreError.invalidStatusTransition`.
    @discardableResult
    public func transitionGeneration(
        id: String,
        to nextStatus: GenerationStatus,
        error: String? = nil,
        now: Double = Date().timeIntervalSince1970
    ) throws -> Generation {
        try withLock {
            try inTransaction {
                guard let current = try fetchGeneration(id: id) else {
                    throw StoreError.generationNotFound(id)
                }
                guard current.status.canTransition(to: nextStatus) else {
                    throw StoreError.invalidStatusTransition(from: current.status, to: nextStatus)
                }

                switch nextStatus {
                case .running:
                    let stmt = try prepare(
                        "UPDATE generations SET status = 'running', started_at = ? WHERE id = ?;"
                    )
                    defer { sqlite3_finalize(stmt) }
                    sqlite3_bind_double(stmt, 1, now)
                    bindText(stmt, 2, id)
                    try stepDone(stmt)

                case .completed, .failed, .cancelled:
                    let stmt = try prepare(
                        "UPDATE generations SET status = ?, error = ?, finished_at = ? WHERE id = ?;"
                    )
                    defer { sqlite3_finalize(stmt) }
                    bindText(stmt, 1, nextStatus.rawValue)
                    bindOptionalText(stmt, 2, error)
                    sqlite3_bind_double(stmt, 3, now)
                    bindText(stmt, 4, id)
                    try stepDone(stmt)

                    let updProj = try prepare("UPDATE projects SET updated_at = ? WHERE id = ?;")
                    defer { sqlite3_finalize(updProj) }
                    sqlite3_bind_double(updProj, 1, now)
                    bindText(updProj, 2, current.projectID)
                    try stepDone(updProj)

                case .queued:
                    throw StoreError.invalidStatusTransition(from: current.status, to: nextStatus)
                }

                guard let updated = try fetchGeneration(id: id) else {
                    throw StoreError.generationNotFound(id)
                }
                return updated
            }
        }
    }

    /// What `restoreInterruptedQueue` found: `waiting` jobs are `queued` again, `legacyFailed` upscale jobs were failed.
    public struct QueueRestoration: Equatable, Sendable {
        public var waiting: Int
        public var legacyFailed: Int
    }

    /// Brings the queue back after the app stopped: a `running` generation becomes `queued` again at the head of the queue, its
    /// partial results (image and clip rows, their files and thumbnails) discarded; `queued` generations keep their order; nothing is
    /// failed for the sole reason of the relaunch. An `upscale` job (a kind QIS no longer runs) is failed with
    /// `"Upscaling moved to Quantum Upscaler"`.
    @discardableResult
    public func restoreInterruptedQueue(now: Double = Date().timeIntervalSince1970) throws -> QueueRestoration {
        let (result, imageFiles, clips): (QueueRestoration, [String], [StoredClip]) = try withLock {
            try inTransaction {
                let legacy = try prepare(
                    """
                    UPDATE generations SET status = 'failed', error = ?, finished_at = ?
                    WHERE status IN ('queued', 'running') AND kind = 'upscale';
                    """
                )
                defer { sqlite3_finalize(legacy) }
                bindText(legacy, 1, Self.upscaleMovedErrorMessage)
                sqlite3_bind_double(legacy, 2, now)
                try stepDone(legacy)
                let legacyFailed = Int(sqlite3_changes(db))

                let list = try prepare("SELECT id FROM generations WHERE status = 'running' ORDER BY created_at ASC, rowid ASC;")
                defer { sqlite3_finalize(list) }
                var runningIDs: [String] = []
                while true {
                    let rc = sqlite3_step(list)
                    if rc == SQLITE_DONE { break }
                    guard rc == SQLITE_ROW else { throw lastError(rc) }
                    runningIDs.append(columnText(list, 0))
                }

                var candidates: [String] = []
                var discardedClips: [StoredClip] = []
                for id in runningIDs {
                    guard let gen = try fetchGeneration(id: id) else { continue }
                    candidates += gen.images.map(\.filename)
                    discardedClips += gen.clips
                    for table in ["images", "clips"] {
                        let del = try prepare("DELETE FROM \(table) WHERE generation_id = ?;")
                        defer { sqlite3_finalize(del) }
                        bindText(del, 1, id)
                        try stepDone(del)
                    }
                    let upd = try prepare(
                        "UPDATE generations SET status = 'queued', error = NULL, started_at = NULL, finished_at = NULL WHERE id = ?;"
                    )
                    defer { sqlite3_finalize(upd) }
                    bindText(upd, 1, id)
                    try stepDone(upd)
                }

                // The restored jobs go before every job that waited (a reorder can have moved a waiting job ahead of the running one).
                if !runningIDs.isEmpty {
                    let minStmt = try prepare(
                        "SELECT MIN(created_at) FROM generations WHERE status = 'queued' AND id NOT IN (\(runningIDs.map { _ in "?" }.joined(separator: ",")));"
                    )
                    defer { sqlite3_finalize(minStmt) }
                    for (i, id) in runningIDs.enumerated() { bindText(minStmt, Int32(i + 1), id) }
                    if sqlite3_step(minStmt) == SQLITE_ROW, sqlite3_column_type(minStmt, 0) != SQLITE_NULL {
                        let earliestWaiting = sqlite3_column_double(minStmt, 0)
                        for (i, id) in runningIDs.enumerated() {
                            let own = try fetchGeneration(id: id)?.createdAt ?? earliestWaiting
                            guard own >= earliestWaiting else { continue }
                            let move = try prepare("UPDATE generations SET created_at = ? WHERE id = ?;")
                            defer { sqlite3_finalize(move) }
                            sqlite3_bind_double(move, 1, earliestWaiting - 1.0 + Double(i) * 0.001)
                            bindText(move, 2, id)
                            try stepDone(move)
                        }
                    }
                }

                let count = try prepare("SELECT COUNT(*) FROM generations WHERE status = 'queued';")
                defer { sqlite3_finalize(count) }
                guard sqlite3_step(count) == SQLITE_ROW else { throw lastError(SQLITE_ERROR) }
                let waiting = Int(sqlite3_column_int64(count, 0))
                return (QueueRestoration(waiting: waiting, legacyFailed: legacyFailed), try filterUnreferenced(candidates), discardedClips)
            }
        }
        unlinkFiles(imageFiles)
        unlinkClips(clips)
        return result
    }

    /// Lists generations of a project grouped by `group_id` in creation order.
    public func listGenerationGroups(projectID: String) throws -> [GenerationGroup] {
        try listGenerationGroupsReport(projectID: projectID).groups
    }

    /// The readable generations of a project grouped by `group_id`, and how many rows of the project this version could not read
    /// (an unknown status, damaged params / seeds / styles JSON). Those rows are skipped: never deleted, never rewritten.
    public func listGenerationGroupsReport(projectID: String) throws -> (groups: [GenerationGroup], unreadable: Int) {
        try withLock {
            let stmt = try prepare(
                """
                SELECT
                    id, project_id, group_id, prompt, negative_prompt,
                    rewritten_prompt, rewrite_error, model_id, kind, n,
                    width, height, steps, params, seeds, context_image,
                    status, error, created_at, started_at, finished_at, styles, medium
                FROM generations
                WHERE project_id = ?
                ORDER BY created_at ASC, rowid ASC;
                """
            )
            defer { sqlite3_finalize(stmt) }
            bindText(stmt, 1, projectID)

            var generations: [Generation] = []
            var unreadable = 0
            while true {
                let rc = sqlite3_step(stmt)
                if rc == SQLITE_DONE { break }
                guard rc == SQLITE_ROW else { throw lastError(rc) }
                if let gen = try? decodeGenerationRow(stmt) { generations.append(gen) } else { unreadable += 1 }
            }

            let imagesByGen = try fetchImages(forGenerationIDs: generations.map(\.id))
            let clipsByGen = try fetchClips(forGenerationIDs: generations.map(\.id))
            var groupOrder: [String] = []
            var grouped: [String: [Generation]] = [:]

            for var gen in generations {
                gen.images = imagesByGen[gen.id] ?? []
                gen.clips = clipsByGen[gen.id] ?? []
                if grouped[gen.groupID] == nil {
                    groupOrder.append(gen.groupID)
                    grouped[gen.groupID] = [gen]
                } else {
                    grouped[gen.groupID]?.append(gen)
                }
            }

            let groups = groupOrder.map { gid in
                GenerationGroup(groupID: gid, generations: grouped[gid] ?? [])
            }
            return (groups, unreadable)
        }
    }

    /// Deletes a generation, cascades its images (and any derived upscales referencing them),
    /// and removes their files in `images/` and `thumbnails/`.
    @discardableResult
    public func deleteGeneration(id: String, now: Double = Date().timeIntervalSince1970) throws -> Bool {
        let (deleted, filesToUnlink, clipsToUnlink): (Bool, [String], [StoredClip]) = try withLock {
            try inTransaction {
                guard let gen = try fetchGeneration(id: id) else { return (false, [], []) }
                let rootFilenames = gen.images.map(\.filename)
                let derived = try collectDerivedCascade(forFilenames: rootFilenames)

                var candidates = rootFilenames + derived.filenames
                if let ctx = gen.contextImage { candidates.append(ctx) }
                candidates += [gen.params.firstFrame, gen.params.lastFrame].compactMap { $0 }
                if gen.medium == .video { candidates += gen.params.referenceImages ?? [] }     // SkyReels R2V reference images

                try deleteDerivedRows(derived)

                let stmt = try prepare("DELETE FROM generations WHERE id = ?;")
                defer { sqlite3_finalize(stmt) }
                bindText(stmt, 1, id)
                try stepDone(stmt)

                let upd = try prepare("UPDATE projects SET updated_at = ? WHERE id = ?;")
                defer { sqlite3_finalize(upd) }
                sqlite3_bind_double(upd, 1, now)
                bindText(upd, 2, gen.projectID)
                try stepDone(upd)

                return (true, try filterUnreferenced(candidates), gen.clips)
            }
        }
        if deleted {
            unlinkFiles(filesToUnlink)
            unlinkClips(clipsToUnlink)
            held.discardAll(generationID: id, paths: paths)
        }
        return deleted
    }

    // MARK: - Clips

    /// Records one finished clip of a video generation (`clips` row; the MP4 and its poster are already on disk).
    @discardableResult
    public func addClip(
        generationID: String,
        position: Int,
        filename: String,
        posterFilename: String? = nil,
        seed: Int64,
        width: Int? = nil,
        height: Int? = nil,
        frames: Int? = nil,
        fps: Int? = nil,
        duration: Double? = nil,
        hasAudio: Bool = false,
        now: Double = Date().timeIntervalSince1970
    ) throws -> StoredClip {
        try withLock {
            try inTransaction {
                guard let gen = try fetchGeneration(id: generationID) else {
                    throw StoreError.generationNotFound(generationID)
                }
                let stmt = try prepare(
                    """
                    INSERT OR REPLACE INTO clips (generation_id, position, filename, poster_filename, seed, width, height,
                                                  frames, fps, duration, has_audio)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """
                )
                defer { sqlite3_finalize(stmt) }
                bindText(stmt, 1, generationID)
                sqlite3_bind_int64(stmt, 2, Int64(position))
                bindText(stmt, 3, filename)
                bindOptionalText(stmt, 4, posterFilename)
                sqlite3_bind_int64(stmt, 5, seed)
                bindOptionalInt(stmt, 6, width)
                bindOptionalInt(stmt, 7, height)
                bindOptionalInt(stmt, 8, frames)
                bindOptionalInt(stmt, 9, fps)
                bindOptionalDouble(stmt, 10, duration)
                sqlite3_bind_int64(stmt, 11, hasAudio ? 1 : 0)
                try stepDone(stmt)

                let upd = try prepare("UPDATE projects SET updated_at = ? WHERE id = ?;")
                defer { sqlite3_finalize(upd) }
                sqlite3_bind_double(upd, 1, now)
                bindText(upd, 2, gen.projectID)
                try stepDone(upd)

                return StoredClip(
                    generationID: generationID, position: position, filename: filename, posterFilename: posterFilename,
                    seed: seed, width: width, height: height, frames: frames, fps: fps, duration: duration, hasAudio: hasAudio
                )
            }
        }
    }

    /// Deletes one clip by `(generationID, position)` and its MP4 and poster files; an emptied video generation goes with it.
    @discardableResult
    public func deleteClip(generationID: String, position: Int, now: Double = Date().timeIntervalSince1970) throws -> Bool {
        if held.discardClip(generationID: generationID, position: position, paths: paths) { return true }
        let removed: StoredClip? = try withLock {
            try inTransaction {
                guard let gen = try fetchGeneration(id: generationID),
                      let clip = gen.clips.first(where: { $0.position == position })
                else { return nil }
                let del = try prepare("DELETE FROM clips WHERE generation_id = ? AND position = ?;")
                defer { sqlite3_finalize(del) }
                bindText(del, 1, generationID)
                sqlite3_bind_int64(del, 2, Int64(position))
                try stepDone(del)
                if gen.clips.count == 1 && gen.status.isTerminal {
                    let delGen = try prepare("DELETE FROM generations WHERE id = ?;")
                    defer { sqlite3_finalize(delGen) }
                    bindText(delGen, 1, generationID)
                    try stepDone(delGen)
                }
                let upd = try prepare("UPDATE projects SET updated_at = ? WHERE id = ?;")
                defer { sqlite3_finalize(upd) }
                sqlite3_bind_double(upd, 1, now)
                bindText(upd, 2, gen.projectID)
                try stepDone(upd)
                return clip
            }
        }
        if let removed { unlinkClips([removed]) }
        return removed != nil
    }

    /// Images and clips of one project (`projectID`) or of every project (`nil`), newest first: the reference picker's Library
    /// tab and a gallery filtered to one medium. `kinds` limits the result; `search` is a case-insensitive prompt substring.
    public func libraryItems(
        projectID: String? = nil,
        kinds: Set<LibraryItem.Kind> = [.image, .clip],
        search: String? = nil
    ) throws -> [LibraryItem] {
        try withLock {
            var clauses = ["1 = 1"]
            var binds: [String] = []
            if let projectID { clauses.append("g.project_id = ?"); binds.append(projectID) }
            if let q = search?.trimmingCharacters(in: .whitespacesAndNewlines), !q.isEmpty {
                let escaped = q.replacingOccurrences(of: "\\", with: "\\\\")
                    .replacingOccurrences(of: "%", with: "\\%").replacingOccurrences(of: "_", with: "\\_")
                clauses.append("lower(g.prompt) LIKE lower(?) ESCAPE '\\'")
                binds.append("%\(escaped)%")
            }
            let whereSQL = clauses.joined(separator: " AND ")
            var parts: [String] = []
            if kinds.contains(.image) {
                parts.append("""
                SELECT 'image' AS kind, g.id, g.project_id, i.position, i.filename, NULL AS poster, i.seed, i.width, i.height,
                       NULL AS duration, 0 AS has_audio, g.prompt, g.created_at, g.rowid AS grow
                FROM images i JOIN generations g ON g.id = i.generation_id
                WHERE \(whereSQL)
                """)
            }
            if kinds.contains(.clip) {
                parts.append("""
                SELECT 'clip' AS kind, g.id, g.project_id, c.position, c.filename, c.poster_filename, c.seed, c.width, c.height,
                       c.duration, c.has_audio, g.prompt, g.created_at, g.rowid AS grow
                FROM clips c JOIN generations g ON g.id = c.generation_id
                WHERE \(whereSQL)
                """)
            }
            guard !parts.isEmpty else { return [] }
            let sql = parts.joined(separator: "\nUNION ALL\n") + "\nORDER BY created_at DESC, grow DESC, position DESC;"
            let stmt = try prepare(sql)
            defer { sqlite3_finalize(stmt) }
            var idx: Int32 = 1
            for _ in parts { for b in binds { bindText(stmt, idx, b); idx += 1 } }
            var items: [LibraryItem] = []
            while true {
                let rc = sqlite3_step(stmt)
                if rc == SQLITE_DONE { break }
                guard rc == SQLITE_ROW else { throw lastError(rc) }
                let kind: LibraryItem.Kind = columnText(stmt, 0) == "clip" ? .clip : .image
                let filename = columnText(stmt, 4)
                let poster = columnOptionalText(stmt, 5)
                items.append(LibraryItem(
                    kind: kind,
                    generationID: columnText(stmt, 1),
                    projectID: columnText(stmt, 2),
                    position: Int(sqlite3_column_int64(stmt, 3)),
                    filename: filename,
                    previewURL: kind == .clip
                        ? poster.map { paths.posterURL($0) }
                        : paths.thumbnailURL(filename),
                    fileURL: kind == .clip ? paths.clipURL(filename) : paths.imageURL(filename),
                    seed: sqlite3_column_int64(stmt, 6),
                    width: columnOptionalInt(stmt, 7),
                    height: columnOptionalInt(stmt, 8),
                    duration: columnOptionalDouble(stmt, 9),
                    hasAudio: sqlite3_column_int64(stmt, 10) != 0,
                    prompt: columnText(stmt, 11),
                    createdAt: sqlite3_column_double(stmt, 12)
                ))
            }
            return items
        }
    }

    // MARK: - Images

    @discardableResult
    public func addImage(
        generationID: String,
        position: Int,
        filename: String,
        seed: Int64,
        width: Int? = nil,
        height: Int? = nil,
        sourceFilename: String? = nil,
        now: Double = Date().timeIntervalSince1970
    ) throws -> StoredImage {
        try withLock {
            try inTransaction {
                guard let gen = try fetchGeneration(id: generationID) else {
                    throw StoreError.generationNotFound(generationID)
                }
                let stmt = try prepare(
                    """
                    INSERT INTO images (generation_id, position, filename, seed, width, height, source_filename)
                    VALUES (?, ?, ?, ?, ?, ?, ?);
                    """
                )
                defer { sqlite3_finalize(stmt) }
                bindText(stmt, 1, generationID)
                sqlite3_bind_int64(stmt, 2, Int64(position))
                bindText(stmt, 3, filename)
                sqlite3_bind_int64(stmt, 4, seed)
                bindOptionalInt(stmt, 5, width)
                bindOptionalInt(stmt, 6, height)
                bindOptionalText(stmt, 7, sourceFilename)
                try stepDone(stmt)

                let upd = try prepare("UPDATE projects SET updated_at = ? WHERE id = ?;")
                defer { sqlite3_finalize(upd) }
                sqlite3_bind_double(upd, 1, now)
                bindText(upd, 2, gen.projectID)
                try stepDone(upd)

                return StoredImage(
                    generationID: generationID,
                    position: position,
                    filename: filename,
                    seed: seed,
                    width: width,
                    height: height,
                    sourceFilename: sourceFilename
                )
            }
        }
    }

    /// Deletes one image by `(generationID, position)`, cascades any derived images referencing it,
    /// and removes their files in `images/` and `thumbnails/`.
    @discardableResult
    public func deleteImage(
        generationID: String,
        position: Int,
        now: Double = Date().timeIntervalSince1970
    ) throws -> Bool {
        if held.discardImage(generationID: generationID, position: position, paths: paths) { return true }
        let (deleted, filesToUnlink): (Bool, [String]) = try withLock {
            try inTransaction {
                let find = try prepare(
                    """
                    SELECT i.filename, g.project_id, g.kind
                    FROM images i
                    JOIN generations g ON g.id = i.generation_id
                    WHERE i.generation_id = ? AND i.position = ?;
                    """
                )
                defer { sqlite3_finalize(find) }
                bindText(find, 1, generationID)
                sqlite3_bind_int64(find, 2, Int64(position))
                guard sqlite3_step(find) == SQLITE_ROW else { return (false, []) }
                let filename = columnText(find, 0)
                let projectID = columnText(find, 1)
                let kind = columnText(find, 2)

                let derived = try collectDerivedCascade(forFilenames: [filename])
                try deleteDerivedRows(derived)

                let del = try prepare("DELETE FROM images WHERE generation_id = ? AND position = ?;")
                defer { sqlite3_finalize(del) }
                bindText(del, 1, generationID)
                sqlite3_bind_int64(del, 2, Int64(position))
                try stepDone(del)

                if kind == "upscale" {
                    try deleteEmptyUpscaleGeneration(id: generationID)
                }

                let upd = try prepare("UPDATE projects SET updated_at = ? WHERE id = ?;")
                defer { sqlite3_finalize(upd) }
                sqlite3_bind_double(upd, 1, now)
                bindText(upd, 2, projectID)
                try stepDone(upd)

                return (true, try filterUnreferenced([filename] + derived.filenames))
            }
        }
        if deleted {
            unlinkFiles(filesToUnlink)
        }
        return deleted
    }

    /// Deletes one image by `filename`, cascades any derived images referencing it,
    /// and removes their files in `images/` and `thumbnails/`.
    @discardableResult
    public func deleteImage(filename: String, now: Double = Date().timeIntervalSince1970) throws -> Bool {
        if held.discardImage(filename: filename, paths: paths) { return true }
        let (deleted, filesToUnlink): (Bool, [String]) = try withLock {
            try inTransaction {
                let find = try prepare(
                    """
                    SELECT g.project_id, i.generation_id, g.kind
                    FROM images i
                    JOIN generations g ON g.id = i.generation_id
                    WHERE i.filename = ?
                    LIMIT 1;
                    """
                )
                defer { sqlite3_finalize(find) }
                bindText(find, 1, filename)
                guard sqlite3_step(find) == SQLITE_ROW else { return (false, []) }
                let projectID = columnText(find, 0)
                let generationID = columnText(find, 1)
                let kind = columnText(find, 2)

                let derived = try collectDerivedCascade(forFilenames: [filename])
                try deleteDerivedRows(derived)

                let del = try prepare("DELETE FROM images WHERE filename = ?;")
                defer { sqlite3_finalize(del) }
                bindText(del, 1, filename)
                try stepDone(del)

                if kind == "upscale" {
                    try deleteEmptyUpscaleGeneration(id: generationID)
                }

                let upd = try prepare("UPDATE projects SET updated_at = ? WHERE id = ?;")
                defer { sqlite3_finalize(upd) }
                sqlite3_bind_double(upd, 1, now)
                bindText(upd, 2, projectID)
                try stepDone(upd)

                return (true, try filterUnreferenced([filename] + derived.filenames))
            }
        }
        if deleted {
            unlinkFiles(filesToUnlink)
        }
        return deleted
    }

    // MARK: - Imports & Batch Insert Support

    public func listImports() throws -> [ImportRecord] {
        try withLock {
            let stmt = try prepare("SELECT id, source, imported_at, counts FROM imports ORDER BY id ASC;")
            defer { sqlite3_finalize(stmt) }
            var out: [ImportRecord] = []
            while true {
                let rc = sqlite3_step(stmt)
                if rc == SQLITE_DONE { break }
                guard rc == SQLITE_ROW else { throw lastError(rc) }
                out.append(
                    ImportRecord(
                        id: sqlite3_column_int64(stmt, 0),
                        source: columnText(stmt, 1),
                        importedAt: sqlite3_column_double(stmt, 2),
                        countsJSON: columnText(stmt, 3)
                    )
                )
            }
            return out
        }
    }

    /// Atomically imports projects, generations, and images (skipping rows whose PK already exists)
    /// and records an audit row in `imports`.
    internal func importBatch(
        projects: [Project],
        generations: [Generation],
        images: [StoredImage],
        source: String,
        importedAt: Double,
        countsJSONBuilder: (_ projAdded: Int, _ projSkipped: Int, _ genAdded: Int, _ genSkipped: Int, _ imgAdded: Int, _ imgSkipped: Int) throws -> String
    ) throws -> (projAdded: Int, projSkipped: Int, genAdded: Int, genSkipped: Int, imgAdded: Int, imgSkipped: Int) {
        try withLock {
            try inTransaction {
                var projAdded = 0
                var projSkipped = 0
                var genAdded = 0
                var genSkipped = 0
                var imgAdded = 0
                var imgSkipped = 0

                let projStmt = try prepare(
                    "INSERT OR IGNORE INTO projects (id, title, created_at, updated_at) VALUES (?, ?, ?, ?);"
                )
                defer { sqlite3_finalize(projStmt) }
                for p in projects {
                    sqlite3_reset(projStmt)
                    sqlite3_clear_bindings(projStmt)
                    bindText(projStmt, 1, p.id)
                    bindOptionalText(projStmt, 2, p.title)
                    sqlite3_bind_double(projStmt, 3, p.createdAt)
                    sqlite3_bind_double(projStmt, 4, p.updatedAt)
                    try stepDone(projStmt)
                    if sqlite3_changes(db) > 0 { projAdded += 1 } else { projSkipped += 1 }
                }

                let genStmt = try prepare(
                    """
                    INSERT OR IGNORE INTO generations (
                        id, project_id, group_id, prompt, negative_prompt,
                        rewritten_prompt, rewrite_error, model_id, kind, n,
                        width, height, steps, params, seeds, context_image,
                        status, error, created_at, started_at, finished_at, styles
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """
                )
                defer { sqlite3_finalize(genStmt) }
                for g in generations {
                    sqlite3_reset(genStmt)
                    sqlite3_clear_bindings(genStmt)
                    let paramsJSON = try encodeJSON(g.params)
                    let seedsJSON = try encodeJSON(g.seeds)
                    bindText(genStmt, 1, g.id)
                    bindText(genStmt, 2, g.projectID)
                    bindText(genStmt, 3, g.groupID)
                    bindText(genStmt, 4, g.prompt)
                    bindOptionalText(genStmt, 5, g.negativePrompt)
                    bindOptionalText(genStmt, 6, g.rewrittenPrompt)
                    bindOptionalText(genStmt, 7, g.rewriteError)
                    bindText(genStmt, 8, g.modelID)
                    bindText(genStmt, 9, g.kind)
                    sqlite3_bind_int64(genStmt, 10, Int64(g.n))
                    sqlite3_bind_int64(genStmt, 11, Int64(g.width))
                    sqlite3_bind_int64(genStmt, 12, Int64(g.height))
                    sqlite3_bind_int64(genStmt, 13, Int64(g.steps))
                    bindText(genStmt, 14, paramsJSON)
                    bindText(genStmt, 15, seedsJSON)
                    bindOptionalText(genStmt, 16, g.contextImage)
                    bindText(genStmt, 17, g.status.rawValue)
                    bindOptionalText(genStmt, 18, g.error)
                    sqlite3_bind_double(genStmt, 19, g.createdAt)
                    bindOptionalDouble(genStmt, 20, g.startedAt)
                    bindOptionalDouble(genStmt, 21, g.finishedAt)
                    bindOptionalText(genStmt, 22, g.styles.isEmpty ? nil : try encodeJSON(g.styles))
                    try stepDone(genStmt)
                    if sqlite3_changes(db) > 0 { genAdded += 1 } else { genSkipped += 1 }
                }

                let imgStmt = try prepare(
                    """
                    INSERT OR IGNORE INTO images (generation_id, position, filename, seed, width, height, source_filename)
                    VALUES (?, ?, ?, ?, ?, ?, ?);
                    """
                )
                defer { sqlite3_finalize(imgStmt) }
                for img in images {
                    sqlite3_reset(imgStmt)
                    sqlite3_clear_bindings(imgStmt)
                    bindText(imgStmt, 1, img.generationID)
                    sqlite3_bind_int64(imgStmt, 2, Int64(img.position))
                    bindText(imgStmt, 3, img.filename)
                    sqlite3_bind_int64(imgStmt, 4, img.seed)
                    bindOptionalInt(imgStmt, 5, img.width)
                    bindOptionalInt(imgStmt, 6, img.height)
                    bindOptionalText(imgStmt, 7, img.sourceFilename)
                    try stepDone(imgStmt)
                    if sqlite3_changes(db) > 0 { imgAdded += 1 } else { imgSkipped += 1 }
                }

                let countsJSON = try countsJSONBuilder(
                    projAdded, projSkipped, genAdded, genSkipped, imgAdded, imgSkipped
                )
                let impStmt = try prepare(
                    "INSERT INTO imports (source, imported_at, counts) VALUES (?, ?, ?);"
                )
                defer { sqlite3_finalize(impStmt) }
                bindText(impStmt, 1, source)
                sqlite3_bind_double(impStmt, 2, importedAt)
                bindText(impStmt, 3, countsJSON)
                try stepDone(impStmt)

                return (projAdded, projSkipped, genAdded, genSkipped, imgAdded, imgSkipped)
            }
        }
    }

    // MARK: - Query Helpers (for tests & callers)

    public func statusBreakdownByModelAndKind() throws -> [ModelKindStatusCount] {
        try withLock {
            let stmt = try prepare(
                """
                SELECT model_id, kind, status, COUNT(*)
                FROM generations
                GROUP BY model_id, kind, status
                ORDER BY model_id ASC, kind ASC, status ASC;
                """
            )
            defer { sqlite3_finalize(stmt) }
            var out: [ModelKindStatusCount] = []
            while true {
                let rc = sqlite3_step(stmt)
                if rc == SQLITE_DONE { break }
                guard rc == SQLITE_ROW else { throw lastError(rc) }
                out.append(
                    ModelKindStatusCount(
                        modelID: columnText(stmt, 0),
                        kind: columnText(stmt, 1),
                        status: columnText(stmt, 2),
                        count: Int(sqlite3_column_int64(stmt, 3))
                    )
                )
            }
            return out
        }
    }

    // MARK: - Internals

    private func withLock<T>(_ body: () throws -> T) throws -> T {
        lock.lock()
        defer { lock.unlock() }
        return try body()
    }

    private func inTransaction<T>(_ body: () throws -> T) throws -> T {
        try exec("BEGIN IMMEDIATE;")
        do {
            let result = try body()
            try exec("COMMIT;")
            return result
        } catch {
            try? exec("ROLLBACK;")
            throw error
        }
    }

    private func runMigrations() throws {
        var current = try readUserVersion()
        for migration in Self.migrations where migration.version > current {
            try inTransaction {
                try exec(migration.sql)
                try exec("PRAGMA user_version = \(migration.version);")
            }
            current = migration.version
        }
    }

    private func readUserVersion() throws -> Int32 {
        let stmt = try prepare("PRAGMA user_version;")
        defer { sqlite3_finalize(stmt) }
        guard sqlite3_step(stmt) == SQLITE_ROW else {
            return 0
        }
        return sqlite3_column_int(stmt, 0)
    }

    private func fetchProject(id: String) throws -> Project? {
        let stmt = try prepare("SELECT id, title, created_at, updated_at FROM projects WHERE id = ?;")
        defer { sqlite3_finalize(stmt) }
        bindText(stmt, 1, id)
        let rc = sqlite3_step(stmt)
        if rc == SQLITE_DONE { return nil }
        guard rc == SQLITE_ROW else { throw lastError(rc) }
        return Project(
            id: columnText(stmt, 0),
            title: columnOptionalText(stmt, 1),
            createdAt: sqlite3_column_double(stmt, 2),
            updatedAt: sqlite3_column_double(stmt, 3)
        )
    }

    private func fetchGeneration(id: String) throws -> Generation? {
        let stmt = try prepare(
            """
            SELECT
                id, project_id, group_id, prompt, negative_prompt,
                rewritten_prompt, rewrite_error, model_id, kind, n,
                width, height, steps, params, seeds, context_image,
                status, error, created_at, started_at, finished_at, styles, medium
            FROM generations
            WHERE id = ?;
            """
        )
        defer { sqlite3_finalize(stmt) }
        bindText(stmt, 1, id)
        let rc = sqlite3_step(stmt)
        if rc == SQLITE_DONE { return nil }
        guard rc == SQLITE_ROW else { throw lastError(rc) }
        var gen = try decodeGenerationRow(stmt)
        gen.images = try fetchImages(forGenerationIDs: [gen.id])[gen.id] ?? []
        gen.clips = try fetchClips(forGenerationIDs: [gen.id])[gen.id] ?? []
        return gen
    }

    private func decodeGenerationRow(_ stmt: OpaquePointer) throws -> Generation {
        let id = columnText(stmt, 0)
        let paramsText = columnText(stmt, 13)
        let seedsText = columnText(stmt, 14)
        let statusText = columnText(stmt, 16)

        guard let status = GenerationStatus(rawValue: statusText) else {
            throw StoreError.corruptedData("Unknown status '\(statusText)' for generation \(id)")
        }
        let params: GenerationParams
        do {
            params = try JSONDecoder().decode(GenerationParams.self, from: Data(paramsText.utf8))
        } catch {
            throw StoreError.corruptedData("Invalid params JSON for generation \(id): \(error)")
        }
        let seeds: [Int64]
        do {
            seeds = try JSONDecoder().decode([Int64].self, from: Data(seedsText.utf8))
        } catch {
            throw StoreError.corruptedData("Invalid seeds JSON for generation \(id): \(error)")
        }

        let styles: [AppliedStyle]
        if let stylesText = columnOptionalText(stmt, 21), !stylesText.isEmpty {
            do {
                styles = try JSONDecoder().decode([AppliedStyle].self, from: Data(stylesText.utf8))
            } catch {
                throw StoreError.corruptedData("Invalid styles JSON for generation \(id): \(error)")
            }
        } else {
            styles = []
        }

        return Generation(
            id: id,
            projectID: columnText(stmt, 1),
            groupID: columnText(stmt, 2),
            prompt: columnText(stmt, 3),
            negativePrompt: columnOptionalText(stmt, 4),
            rewrittenPrompt: columnOptionalText(stmt, 5),
            rewriteError: columnOptionalText(stmt, 6),
            modelID: columnText(stmt, 7),
            kind: columnText(stmt, 8),
            n: Int(sqlite3_column_int64(stmt, 9)),
            width: Int(sqlite3_column_int64(stmt, 10)),
            height: Int(sqlite3_column_int64(stmt, 11)),
            steps: Int(sqlite3_column_int64(stmt, 12)),
            params: params,
            seeds: seeds,
            contextImage: columnOptionalText(stmt, 15),
            status: status,
            error: columnOptionalText(stmt, 17),
            createdAt: sqlite3_column_double(stmt, 18),
            startedAt: columnOptionalDouble(stmt, 19),
            finishedAt: columnOptionalDouble(stmt, 20),
            images: [],
            styles: styles,
            medium: GenerationMedium(rawValue: columnText(stmt, 22)) ?? .image
        )
    }

    private func fetchClips(forGenerationIDs ids: [String]) throws -> [String: [StoredClip]] {
        guard !ids.isEmpty else { return [:] }
        let placeholders = Array(repeating: "?", count: ids.count).joined(separator: ",")
        let stmt = try prepare(
            """
            SELECT generation_id, position, filename, poster_filename, seed, width, height, frames, fps, duration, has_audio
            FROM clips
            WHERE generation_id IN (\(placeholders))
            ORDER BY generation_id ASC, position ASC;
            """
        )
        defer { sqlite3_finalize(stmt) }
        for (idx, id) in ids.enumerated() {
            bindText(stmt, Int32(idx + 1), id)
        }
        var grouped: [String: [StoredClip]] = [:]
        while true {
            let rc = sqlite3_step(stmt)
            if rc == SQLITE_DONE { break }
            guard rc == SQLITE_ROW else { throw lastError(rc) }
            let clip = StoredClip(
                generationID: columnText(stmt, 0),
                position: Int(sqlite3_column_int64(stmt, 1)),
                filename: columnText(stmt, 2),
                posterFilename: columnOptionalText(stmt, 3),
                seed: sqlite3_column_int64(stmt, 4),
                width: columnOptionalInt(stmt, 5),
                height: columnOptionalInt(stmt, 6),
                frames: columnOptionalInt(stmt, 7),
                fps: columnOptionalInt(stmt, 8),
                duration: columnOptionalDouble(stmt, 9),
                hasAudio: sqlite3_column_int64(stmt, 10) != 0
            )
            grouped[clip.generationID, default: []].append(clip)
        }
        return held.mergeClips(into: grouped, forGenerationIDs: ids)
    }

    private func clipsOfProject(id: String) throws -> [StoredClip] {
        let stmt = try prepare(
            "SELECT id FROM generations WHERE project_id = ?;"
        )
        defer { sqlite3_finalize(stmt) }
        bindText(stmt, 1, id)
        var ids: [String] = []
        while sqlite3_step(stmt) == SQLITE_ROW { ids.append(columnText(stmt, 0)) }
        return try fetchClips(forGenerationIDs: ids).values.flatMap { $0 }
    }

    private func unlinkClips(_ clips: [StoredClip]) {
        let fm = FileManager.default
        for clip in clips {
            try? fm.removeItem(at: paths.clipURL(clip.filename))
            if let poster = clip.posterFilename { try? fm.removeItem(at: paths.posterURL(poster)) }
        }
    }

    private func fetchImages(forGenerationIDs ids: [String]) throws -> [String: [StoredImage]] {
        guard !ids.isEmpty else { return [:] }
        let placeholders = Array(repeating: "?", count: ids.count).joined(separator: ",")
        let stmt = try prepare(
            """
            SELECT generation_id, position, filename, seed, width, height, source_filename
            FROM images
            WHERE generation_id IN (\(placeholders))
            ORDER BY generation_id ASC, position ASC;
            """
        )
        defer { sqlite3_finalize(stmt) }
        for (idx, id) in ids.enumerated() {
            bindText(stmt, Int32(idx + 1), id)
        }
        var grouped: [String: [StoredImage]] = [:]
        while true {
            let rc = sqlite3_step(stmt)
            if rc == SQLITE_DONE { break }
            guard rc == SQLITE_ROW else { throw lastError(rc) }
            let img = StoredImage(
                generationID: columnText(stmt, 0),
                position: Int(sqlite3_column_int64(stmt, 1)),
                filename: columnText(stmt, 2),
                seed: sqlite3_column_int64(stmt, 3),
                width: columnOptionalInt(stmt, 4),
                height: columnOptionalInt(stmt, 5),
                sourceFilename: columnOptionalText(stmt, 6)
            )
            grouped[img.generationID, default: []].append(img)
        }
        return held.mergeImages(into: grouped, forGenerationIDs: ids)
    }

    private struct DerivedCascade {
        var filenames: [String]
        var upscaleGenerationIDs: [String]
    }

    /// Transitively finds all derived images (`images.source_filename`) and derived upscale generations
    /// (`generations.kind = 'upscale'` with `context_image` in the deleted set) attached to `rootFilenames`.
    private func collectDerivedCascade(forFilenames rootFilenames: [String]) throws -> DerivedCascade {
        var seenFiles = Set(rootFilenames)
        var frontier = rootFilenames
        var derivedFiles: [String] = []
        var derivedUpscaleGenIDs = Set<String>()

        let bySourceStmt = try prepare(
            """
            SELECT i.filename, i.generation_id, g.kind
            FROM images i
            JOIN generations g ON g.id = i.generation_id
            WHERE i.source_filename = ?;
            """
        )
        defer { sqlite3_finalize(bySourceStmt) }

        let upscaleByCtxStmt = try prepare(
            "SELECT id FROM generations WHERE kind = 'upscale' AND context_image = ?;"
        )
        defer { sqlite3_finalize(upscaleByCtxStmt) }

        let imagesOfGenStmt = try prepare(
            "SELECT filename FROM images WHERE generation_id = ?;"
        )
        defer { sqlite3_finalize(imagesOfGenStmt) }

        while !frontier.isEmpty {
            let batch = frontier
            frontier.removeAll()

            for fname in batch {
                sqlite3_reset(bySourceStmt)
                sqlite3_clear_bindings(bySourceStmt)
                bindText(bySourceStmt, 1, fname)
                while sqlite3_step(bySourceStmt) == SQLITE_ROW {
                    let childFile = columnText(bySourceStmt, 0)
                    let childGenID = columnText(bySourceStmt, 1)
                    let childKind = columnText(bySourceStmt, 2)
                    if childKind == "upscale" {
                        derivedUpscaleGenIDs.insert(childGenID)
                    }
                    if seenFiles.insert(childFile).inserted {
                        derivedFiles.append(childFile)
                        frontier.append(childFile)
                    }
                }

                sqlite3_reset(upscaleByCtxStmt)
                sqlite3_clear_bindings(upscaleByCtxStmt)
                bindText(upscaleByCtxStmt, 1, fname)
                while sqlite3_step(upscaleByCtxStmt) == SQLITE_ROW {
                    let upGenID = columnText(upscaleByCtxStmt, 0)
                    if derivedUpscaleGenIDs.insert(upGenID).inserted {
                        sqlite3_reset(imagesOfGenStmt)
                        sqlite3_clear_bindings(imagesOfGenStmt)
                        bindText(imagesOfGenStmt, 1, upGenID)
                        while sqlite3_step(imagesOfGenStmt) == SQLITE_ROW {
                            let childFile = columnText(imagesOfGenStmt, 0)
                            if seenFiles.insert(childFile).inserted {
                                derivedFiles.append(childFile)
                                frontier.append(childFile)
                            }
                        }
                    }
                }
            }
        }

        return DerivedCascade(
            filenames: derivedFiles,
            upscaleGenerationIDs: Array(derivedUpscaleGenIDs)
        )
    }

    private func deleteDerivedRows(_ derived: DerivedCascade) throws {
        if !derived.upscaleGenerationIDs.isEmpty {
            let delGen = try prepare("DELETE FROM generations WHERE id = ?;")
            defer { sqlite3_finalize(delGen) }
            for gid in derived.upscaleGenerationIDs {
                sqlite3_reset(delGen)
                sqlite3_clear_bindings(delGen)
                bindText(delGen, 1, gid)
                try stepDone(delGen)
            }
        }
        if !derived.filenames.isEmpty {
            let delImg = try prepare("DELETE FROM images WHERE filename = ?;")
            defer { sqlite3_finalize(delImg) }
            for fname in derived.filenames {
                sqlite3_reset(delImg)
                sqlite3_clear_bindings(delImg)
                bindText(delImg, 1, fname)
                try stepDone(delImg)
            }
        }
    }

    private func deleteEmptyUpscaleGeneration(id: String) throws {
        let countStmt = try prepare("SELECT COUNT(*) FROM images WHERE generation_id = ?;")
        defer { sqlite3_finalize(countStmt) }
        bindText(countStmt, 1, id)
        if sqlite3_step(countStmt) == SQLITE_ROW, sqlite3_column_int64(countStmt, 0) == 0 {
            let delGen = try prepare("DELETE FROM generations WHERE id = ? AND kind = 'upscale';")
            defer { sqlite3_finalize(delGen) }
            bindText(delGen, 1, id)
            try stepDone(delGen)
        }
    }

    private func filenamesForProject(id: String) throws -> [String] {
        var names: [String] = []
        let imgStmt = try prepare(
            """
            SELECT filename FROM images
            WHERE generation_id IN (SELECT id FROM generations WHERE project_id = ?);
            """
        )
        defer { sqlite3_finalize(imgStmt) }
        bindText(imgStmt, 1, id)
        while sqlite3_step(imgStmt) == SQLITE_ROW {
            names.append(columnText(imgStmt, 0))
        }

        let ctxStmt = try prepare(
            "SELECT context_image, params FROM generations WHERE project_id = ?;"
        )
        defer { sqlite3_finalize(ctxStmt) }
        bindText(ctxStmt, 1, id)
        while sqlite3_step(ctxStmt) == SQLITE_ROW {
            if let ctx = columnOptionalText(ctxStmt, 0), !ctx.isEmpty {
                names.append(ctx)
            }
            if let paramsJSON = columnOptionalText(ctxStmt, 1),
               let p = try? JSONDecoder().decode(GenerationParams.self, from: Data(paramsJSON.utf8)),
               let refs = p.referenceImages {
                names.append(contentsOf: refs.filter { !$0.isEmpty })
            }
            if let paramsJSON = columnOptionalText(ctxStmt, 1),
               let p = try? JSONDecoder().decode(GenerationParams.self, from: Data(paramsJSON.utf8)) {
                names.append(contentsOf: [p.firstFrame, p.lastFrame].compactMap { $0 }.filter { !$0.isEmpty })
            }
        }
        return names
    }

    private func filterUnreferenced(_ candidates: [String]) throws -> [String] {
        var unique = Array(Set(candidates))
        var unreferenced: [String] = []
        // Collect all reference_images filenames still referenced by surviving generations.
        var survivingRefs = Set<String>()
        let refStmt = try prepare(
            "SELECT params FROM generations WHERE params LIKE '%reference_images%' OR params LIKE '%first_frame%' OR params LIKE '%last_frame%';"
        )
        defer { sqlite3_finalize(refStmt) }
        while sqlite3_step(refStmt) == SQLITE_ROW {
            if let json = columnOptionalText(refStmt, 0),
               let p = try? JSONDecoder().decode(GenerationParams.self, from: Data(json.utf8)),
               let refs = p.referenceImages {
                survivingRefs.formUnion(refs)
            }
            if let json = columnOptionalText(refStmt, 0),
               let p = try? JSONDecoder().decode(GenerationParams.self, from: Data(json.utf8)) {
                survivingRefs.formUnion([p.firstFrame, p.lastFrame].compactMap { $0 })
            }
        }

        let stmt = try prepare(
            """
            SELECT 1 FROM images WHERE filename = ?
            UNION ALL
            SELECT 1 FROM generations WHERE context_image = ?
            LIMIT 1;
            """
        )
        defer { sqlite3_finalize(stmt) }
        unique.sort()
        for name in unique {
            if survivingRefs.contains(name) { continue }
            sqlite3_reset(stmt)
            sqlite3_clear_bindings(stmt)
            bindText(stmt, 1, name)
            bindText(stmt, 2, name)
            if sqlite3_step(stmt) == SQLITE_DONE {
                unreferenced.append(name)
            }
        }
        return unreferenced
    }

    private func unlinkFiles(_ filenames: [String]) {
        let fm = FileManager.default
        for name in filenames {
            try? fm.removeItem(at: paths.imageURL(name))
            try? fm.removeItem(at: paths.thumbnailURL(name))
            try? fm.removeItem(at: paths.legacyWebPThumbnailURL(name))
        }
    }

    private func exec(_ sql: String) throws {
        var errMsg: UnsafeMutablePointer<CChar>?
        let rc = sqlite3_exec(db, sql, nil, nil, &errMsg)
        if rc != SQLITE_OK {
            let msg = errMsg.map { String(cString: $0) } ?? String(cString: sqlite3_errmsg(db))
            if let errMsg { sqlite3_free(errMsg) }
            throw StoreError.sqlite(code: rc, message: msg)
        }
    }

    private func prepare(_ sql: String) throws -> OpaquePointer {
        var stmt: OpaquePointer?
        let rc = sqlite3_prepare_v2(db, sql, -1, &stmt, nil)
        guard rc == SQLITE_OK, let stmt else {
            throw lastError(rc)
        }
        return stmt
    }

    private func stepDone(_ stmt: OpaquePointer) throws {
        let rc = sqlite3_step(stmt)
        guard rc == SQLITE_DONE else {
            throw lastError(rc)
        }
    }

    private func lastError(_ code: Int32) -> StoreError {
        let msg = db.flatMap { String(cString: sqlite3_errmsg($0)) } ?? "SQLite error"
        return .sqlite(code: code, message: msg)
    }

    private func bindText(_ stmt: OpaquePointer, _ index: Int32, _ value: String) {
        sqlite3_bind_text(stmt, index, value, -1, sqliteTransient)
    }

    private func bindOptionalText(_ stmt: OpaquePointer, _ index: Int32, _ value: String?) {
        if let value {
            sqlite3_bind_text(stmt, index, value, -1, sqliteTransient)
        } else {
            sqlite3_bind_null(stmt, index)
        }
    }

    private func bindOptionalInt(_ stmt: OpaquePointer, _ index: Int32, _ value: Int?) {
        if let value {
            sqlite3_bind_int64(stmt, index, Int64(value))
        } else {
            sqlite3_bind_null(stmt, index)
        }
    }

    private func bindOptionalDouble(_ stmt: OpaquePointer, _ index: Int32, _ value: Double?) {
        if let value {
            sqlite3_bind_double(stmt, index, value)
        } else {
            sqlite3_bind_null(stmt, index)
        }
    }

    private func columnText(_ stmt: OpaquePointer, _ index: Int32) -> String {
        guard let cStr = sqlite3_column_text(stmt, index) else { return "" }
        return String(cString: cStr)
    }

    private func columnOptionalText(_ stmt: OpaquePointer, _ index: Int32) -> String? {
        guard sqlite3_column_type(stmt, index) != SQLITE_NULL,
              let cStr = sqlite3_column_text(stmt, index) else {
            return nil
        }
        return String(cString: cStr)
    }

    private func columnOptionalInt(_ stmt: OpaquePointer, _ index: Int32) -> Int? {
        guard sqlite3_column_type(stmt, index) != SQLITE_NULL else { return nil }
        return Int(sqlite3_column_int64(stmt, index))
    }

    private func columnOptionalDouble(_ stmt: OpaquePointer, _ index: Int32) -> Double? {
        guard sqlite3_column_type(stmt, index) != SQLITE_NULL else { return nil }
        return sqlite3_column_double(stmt, index)
    }

    private func encodeJSON<T: Encodable>(_ value: T) throws -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let data = try encoder.encode(value)
        guard let text = String(data: data, encoding: .utf8) else {
            throw StoreError.corruptedData("UTF-8 encoding failed")
        }
        return text
    }

    private static func makeID() -> String {
        UUID().uuidString.replacingOccurrences(of: "-", with: "").lowercased()
    }

    private static func cleanTitle(_ title: String?) -> String? {
        guard let trimmed = title?.trimmingCharacters(in: .whitespacesAndNewlines),
              !trimmed.isEmpty else {
            return nil
        }
        if trimmed.count <= titleLimit {
            return trimmed
        }
        return String(trimmed.prefix(titleLimit))
    }
}

public struct ModelKindStatusCount: Codable, Equatable, Sendable {
    public var modelID: String
    public var kind: String
    public var status: String
    public var count: Int

    public init(modelID: String, kind: String, status: String, count: Int) {
        self.modelID = modelID
        self.kind = kind
        self.status = status
        self.count = count
    }
}
