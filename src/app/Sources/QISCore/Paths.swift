import Foundation

/// Filesystem locations for Quantum Image Studio (`com.exalandru.qis`).
/// Every path is injectable for isolated testing; never touches `com.exalandru.qds`.
public struct Paths: Sendable, Equatable {
    public var root: URL
    public var databaseURL: URL
    public var imagesDir: URL
    public var thumbnailsDir: URL
    /// Video clips (`clips/<uuid>.mp4`) and their poster frames (`posters/<uuid>.jpg`).
    public var clipsDir: URL
    public var postersDir: URL
    public var logsDir: URL
    public var settingsURL: URL

    public init(
        root: URL,
        databaseURL: URL? = nil,
        imagesDir: URL? = nil,
        thumbnailsDir: URL? = nil,
        clipsDir: URL? = nil,
        postersDir: URL? = nil,
        logsDir: URL? = nil,
        settingsURL: URL? = nil
    ) {
        self.root = root
        self.databaseURL = databaseURL ?? root.appendingPathComponent("qis.db", isDirectory: false)
        self.imagesDir = imagesDir ?? root.appendingPathComponent("images", isDirectory: true)
        self.thumbnailsDir = thumbnailsDir ?? root.appendingPathComponent("thumbnails", isDirectory: true)
        self.clipsDir = clipsDir ?? root.appendingPathComponent("clips", isDirectory: true)
        self.postersDir = postersDir ?? root.appendingPathComponent("posters", isDirectory: true)
        self.logsDir = logsDir ?? root.appendingPathComponent("logs", isDirectory: true)
        self.settingsURL = settingsURL ?? root.appendingPathComponent("settings.json", isDirectory: false)
    }

    public static func standard(
        homeDirectory: URL = FileManager.default.homeDirectoryForCurrentUser,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Paths {
        if let override = environment["QIS_DATA_ROOT"]?.trimmingCharacters(in: .whitespacesAndNewlines),
           !override.isEmpty {
            return Paths(root: URL(fileURLWithPath: override, isDirectory: true))
        }
        let root = homeDirectory
            .appendingPathComponent("Library/Application Support/com.exalandru.qis", isDirectory: true)
        return Paths(root: root)
    }

    /// Native ImageIO thumbnail format written by QIS (JPEG, longest edge 512 px matching QDS `THUMBNAIL_EDGE`).
    public static let thumbnailExtension = "jpg"

    public func imageURL(_ filename: String) -> URL {
        imagesDir.appendingPathComponent(filename, isDirectory: false)
    }

    public func clipURL(_ filename: String) -> URL {
        clipsDir.appendingPathComponent(filename, isDirectory: false)
    }

    public func posterURL(_ filename: String) -> URL {
        postersDir.appendingPathComponent(filename, isDirectory: false)
    }

    public func thumbnailURL(_ filename: String) -> URL {
        thumbnailsDir.appendingPathComponent("\(filename).\(Self.thumbnailExtension)", isDirectory: false)
    }

    /// Legacy QDS `.webp` thumbnail location (preserved for imported QDS thumbnails and cleaned on delete).
    public func legacyWebPThumbnailURL(_ filename: String) -> URL {
        thumbnailsDir.appendingPathComponent("\(filename).webp", isDirectory: false)
    }

    public var engineLogURL: URL {
        logsDir.appendingPathComponent("engine.log", isDirectory: false)
    }

    /// Creates `root`, `images/`, `thumbnails/`, `clips/`, `posters/`, `logs/`, and parent directories of `databaseURL` and `settingsURL`.
    public func ensureDirectories() throws {
        let fm = FileManager.default
        let dirs = [
            root,
            imagesDir,
            thumbnailsDir,
            clipsDir,
            postersDir,
            logsDir,
            databaseURL.deletingLastPathComponent(),
            settingsURL.deletingLastPathComponent(),
        ]
        for dir in dirs {
            try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        }
    }
}
