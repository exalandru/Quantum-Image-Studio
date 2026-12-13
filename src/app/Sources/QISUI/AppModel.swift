import AppKit
import Foundation
import QISCore
import QuantumModels
import QuantumSafety
import QuantumStore
import QuantumUpdates
import SwiftUI

/// Small in-memory thumbnail cache for project covers and feed tiles.
@MainActor
enum ImageCache {
    private static var thumbs: [String: NSImage] = [:]
    private static var full: [String: NSImage] = [:]

    /// ADR 0008: a file waiting in quarantine (hidden by the content filter) is never loaded as a picture: views get its 40 px blurred
    /// stand-in, for the thumbnail and for the full image alike. Once revealed, the file is in `images/` and loads as usual.
    private static var heldStandIns: [String: NSImage] = [:]
    private static func heldStandIn(for filename: String, paths: Paths) -> NSImage? {
        let url = paths.quarantineURL(filename)
        guard FileManager.default.fileExists(atPath: url.path) else { heldStandIns[url.path] = nil; return nil }
        if let hit = heldStandIns[url.path] { return hit }
        guard let cg = HeldBlur.standIn(of: url) else { return nil }
        let img = NSImage(cgImage: cg, size: NSSize(width: cg.width, height: cg.height))
        heldStandIns[url.path] = img
        return img
    }

    /// A clip's poster in quarantine: same rule.
    static func heldPoster(named name: String?, paths: Paths) -> NSImage? {
        guard let name else { return nil }
        return heldStandIn(for: name, paths: paths)
    }

    static func forgetHeld(_ filenames: [String], paths: Paths) {
        for n in filenames { heldStandIns[paths.quarantineURL(n).path] = nil }
    }

    static func thumbnail(for filename: String, paths: Paths) -> NSImage? {
        if let held = heldStandIn(for: filename, paths: paths) { return held }
        let jpg = paths.thumbnailURL(filename)
        if let img = load(url: jpg, into: &thumbs, limit: 400) {
            return img
        }
        let webp = paths.legacyWebPThumbnailURL(filename)
        if let img = load(url: webp, into: &thumbs, limit: 400) {
            return img
        }
        let orig = paths.imageURL(filename)
        return load(url: orig, into: &thumbs, limit: 400)
    }

    static func fullImage(for filename: String, paths: Paths) -> NSImage? {
        if let held = heldStandIn(for: filename, paths: paths) { return held }
        return load(url: paths.imageURL(filename), into: &full, limit: 16)
    }

    private static func load(url: URL, into cache: inout [String: NSImage], limit: Int) -> NSImage? {
        if let hit = cache[url.path] {
            return hit
        }
        guard FileManager.default.fileExists(atPath: url.path),
              let img = NSImage(contentsOf: url)
        else {
            return nil
        }
        if cache.count >= limit {
            cache.removeAll()
        }
        cache[url.path] = img
        return img
    }
}

public enum WorkspaceTab: String, CaseIterable, Hashable {
    case prompts = "Prompts"
    case gallery = "Gallery"
    case lightTable = "Light Table"
}

/// What the composer makes: PNG images or MP4 clips (the Image | Video selector).
public enum ComposerMedium: String, CaseIterable, Hashable, Sendable {
    case image
    case video

    public var label: String { self == .image ? "Image" : "Video" }
    public var symbol: String { self == .image ? "photo" : "video" }
    public var tooltip: String { self == .image ? "Make images (⌘1)" : "Make clips (⌘2)" }
}

public enum VideoFrameSlot: String, CaseIterable, Sendable {
    case first, last
    public var label: String { self == .first ? "First frame" : "Last frame" }
}

public enum RefPickerTab: String, CaseIterable, Hashable, Sendable { case library, file }
public enum RefPickerScope: String, CaseIterable, Hashable, Sendable {
    case thisProject, allProjects
    public var label: String { self == .thisProject ? "This project" : "All projects" }
}

public enum ComposerOrientation: String, CaseIterable, Hashable, Sendable {
    case landscape = "landscape"
    case portrait = "portrait"

    public var label: String {
        switch self {
        case .landscape: return "Landscape"
        case .portrait: return "Portrait"
        }
    }
}

public enum EngineUIState: Equatable {
    case stopped
    case loading(modelLabel: String)
    case ready(modelLabel: String?)
    case generating(modelLabel: String)
}

@MainActor
@Observable
public final class AppModel {
    public static let shared = AppModel()

    public let paths: Paths
    public let store: Store
    public let engine: EngineHost
    public let queue: GenerationQueue
    /// The shared model store: the Models sheet's controller, job leases, the warm engine's leases.
    public let modelSource: ModelSource
    /// The Models sheet's controller (rows, installs, removal, licences).
    public var models: AppModels { modelSource.models }

    // Persisted settings
    public var settings: QISCore.Settings

    // Developer setting: the custom rewriter (UserDefaults keys on `CustomRewriterFolder`). The toggle on +
    // a folder makes Enhance use it instead of the store Stylus 4B; the folder is remembered while the toggle is off.
    public var customRewriterEnabled: Bool {
        didSet { UserDefaults.standard.set(customRewriterEnabled, forKey: CustomRewriterFolder.enabledKey) }
    }
    public var customRewriterFolder: String? {
        didSet {
            if let customRewriterFolder {
                UserDefaults.standard.set(customRewriterFolder, forKey: CustomRewriterFolder.folderKey)
            } else {
                UserDefaults.standard.removeObject(forKey: CustomRewriterFolder.folderKey)
            }
        }
    }

    // Navigation & rail
    public var projects: [ProjectSummary] = []
    public var selectedProjectID: String?
    public var searchQuery: String = "" {
        didSet { updateSearchFilter() }
    }
    public var matchingProjectIDs: Set<String>? = nil
    public var sidebarCollapsed: Bool = false
    /// Expanded sidebar width; follows the resize handle live, persisted by `commitSidebarWidth()`.
    public var sidebarWidth: CGFloat = CGFloat(QISCore.Settings.defaultSidebarWidth)
    var searchFocusToken: Int = 0
    public var activeTab: WorkspaceTab = .prompts

    // Current project feed
    public var groups: [GenerationGroup] = []
    /// Rows of the selected project this version could not read (skipped, left in the library untouched).
    public var unreadableItemCount: Int = 0
    var scrollToBottomToken: Int = 0

    // Light Table state (view-local per project; resets on project switch)
    public var lightTableHeldFrameID: String? = nil
    public var lightTableZoomed: Bool = false

    // Active queue
    public var activeGenerations: [Generation] = []
    public var progress: QueueProgress?
    public var queuePaused: Bool = false

    // Engine & weights status
    public var engineState: EngineUIState = .stopped
    public var loadedModelID: String?
    /// The Models sheet (QuantumModels) is open; the row a composer action asked for is `models.focus`.
    public var showModels: Bool = false
    /// The quiet "Update available" item of the status bar (QuantumUpdates: daily, background, silent offline).
    public let updates = UpdateNotifier.standard(app: .qis)

    // Composer state
    public var prompt: String = "" {
        didSet {
            if promptError && !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                promptError = false
            }
        }
    }
    public var negativePrompt: String = ""
    public var guidance: Double = 1.0
    public var composerInitImageFilename: String? = nil
    public var composerInitStrength: Double = Catalogue.defaultRefineStrength
    public var composerInitSourceGenerationID: String? = nil
    /// Reference images attached in the composer Context row (stored as filenames in `paths.imagesDir`).
    public var composerReferenceFilenames: [String] = []
    public var forceHoverTileFilename: String? = nil
    /// Screenshots only (`qis-verify`): scrolls the Prompts feed to this entry (a generation group id).
    public var forceScrollGroupID: String? = nil
    public var forceExpandEnhancedPromptGroupID: String? = nil
    /// The empty prompt is outlined after Generate was pressed without one (cleared once the prompt has text).
    var promptError: Bool = false
    public var selectedModelID: String = "krea-2-turbo"

    // Video in the composer (the Image | Video selector). The prompt text is shared by both media (`prompt`).
    public var composerMedium: ComposerMedium = .image
    public var videoComposer = VideoComposerState()
    /// The first frame came from "Turn to video" (the chip says `First frame · from image`, the hint asks what moves).
    public var videoFirstFromImage: Bool = false
    public var videoSeedRandom: Bool = true
    public var videoSeedText: String = ""
    /// The reference picker (Add image): Library | From file.
    public var showRefPicker: Bool = false
    public var refPickerTab: RefPickerTab = .library
    public var refPickerScope: RefPickerScope = .thisProject
    public var refPickerSearch: String = "" {
        didSet { if oldValue != refPickerSearch { reloadRefPicker() } }
    }
    public var refPickerItems: [QISCore.LibraryItem] = []
    /// `LibraryItem.id` in pick order.
    public var refPickerSelection: [String] = []
    /// For a picked clip: which of its frames is taken.
    public var refPickerClipFrame: VideoFrameSlot = .last
    /// Gallery filter (All | Images | Clips).
    public var galleryFilter: GalleryMediumFilter = .all
    var clipPendingDelete: ProjectGroupClip?
    /// The Light Table's player and the tiles' hover scrubber (one of each for the window).
    public let player = PlayerController()
    public let scrub = HoverScrubber()
    /// Screenshots only (`qis-verify`): forces the hover chrome of one clip tile.
    public var forceHoverClipID: String?
    public var aspect: String = "Auto" {
        didSet { persistComposerSettings() }
    }
    public var orientation: ComposerOrientation = .landscape {
        didSet { persistComposerSettings() }
    }
    public var resolutionMP: Double = 1.0 {
        didSet { persistComposerSettings() }
    }
    public var steps: Int = 8
    public var sampler: String = "er_sde"
    public var preset: String = "V4_6_TURBO_12"
    public var animaVariant: String = "aesthetic"
    public var fibo2Variant: String = "dev"
    public var seedRandom: Bool = true
    public var seedText: String = ""
    public var imageCount: Int = 1
    public var composerEnhance: Bool = false {
        didSet { persistComposerSettings() }
    }
    /// Krea 2 styles applied in the composer, in order (persisted with the other composer settings).
    public var composerStyles: [AppliedStyle] = [] {
        didSet { persistComposerSettings() }
    }
    private var suppressComposerPersistence: Bool = true

    // Popovers & overlays
    public var showModelMenu: Bool = false
    public var showStylePopover: Bool = false
    /// The styles download waits for the running download of another model.
    var stylesQueued: Bool = false
    /// One-line reason the styles download could not start (offline); the header shows it with Retry.
    var stylesNotice: String?
    @ObservationIgnored var stylesDrainTask: Task<Void, Never>?
    /// Screenshots only (`qis-verify --styles-shots`): shows the styles download state and a ready base model without a real
    /// download. Always nil in the app.
    public var previewStylesState: StylesInstallState?
    public var previewBaseModelReady: Bool = false
    public var showSettingsPopover: Bool = false
    public var showQueuePopover: Bool = false
    /// The open "Quantum Upscaler is not installed" popover (nil when closed).
    public var upscalerOffer: UpscalerOffer?
    /// What the Upscale control asks of the desktop; `qis-verify` and the tests replace it.
    @ObservationIgnored public var suiteLauncher: SuiteAppLauncher = WorkspaceSuiteLauncher()
    public var toast: String?
    /// Set when the library could not be opened at launch: the app runs on an empty temporary library and the main window
    /// shows this message in an alert instead of crashing.
    public var launchError: String?
    private var toastTask: Task<Void, Never>?

    // Settings window import report
    var lastImportReport: String?
    var lastImportError: String?

    // Delete confirmation
    var projectPendingDelete: ProjectSummary?
    var imagePendingDelete: ProjectGroupImage?

    private var progressObserverToken: UUID?
    private var generationObserverToken: UUID?

    public static let aspectOptions = ["Auto", "1:1", "4:3", "3:2", "16:9", "21:9"]
    public static let resolutionOptions: [Double] = [0.25, 1.0, 2.0, 4.0]

    /// Opens the library at `paths`; when that fails, opens an empty one in a temporary folder and returns the reason so the UI
    /// can show it (the user's library is left untouched).
    static func openStoreOrFallback(paths: Paths) -> (store: Store, error: String?) {
        do {
            return (try Store(paths: paths), nil)
        } catch {
            let reason: String
            if let storeError = error as? QISCore.StoreError, case .newerSchema = storeError {
                reason = QISCore.StoreError.newerSchemaMessage
            } else {
                reason = "Could not open the library at \(paths.databaseURL.path): \(error)."
            }
            let message = "\(reason) Quantum Image Studio is running on an empty temporary library; nothing you create now is kept."
            let tmp = FileManager.default.temporaryDirectory
                .appendingPathComponent("qis-fallback-\(UUID().uuidString)", isDirectory: true)
            do {
                return (try Store(paths: Paths(root: tmp)), message)
            } catch {
                fatalError("Could not open any library (\(message)) nor a temporary one: \(error)")
            }
        }
    }

    public init(paths: Paths = Paths.standard(), modelSource: ModelSource? = nil) {
        self.paths = paths
        let modelSource = modelSource ?? ModelSource.standard()
        self.modelSource = modelSource
        let loadedSettings = (try? QISCore.Settings.load(from: paths.settingsURL)) ?? QISCore.Settings()
        self.settings = loadedSettings
        self.customRewriterEnabled = UserDefaults.standard.bool(forKey: CustomRewriterFolder.enabledKey)
        self.customRewriterFolder = UserDefaults.standard.string(forKey: CustomRewriterFolder.folderKey)
        self.sidebarWidth = CGFloat(QISCore.Settings.clampedSidebarWidth(
            loadedSettings.sidebarWidth ?? QISCore.Settings.defaultSidebarWidth
        ))

        let opened = Self.openStoreOrFallback(paths: paths)
        self.store = opened.store
        opened.store.purgeQuarantine()   // hidden outputs of a previous session are gone (ADR 0008)
        self.launchError = opened.error

        let engineURL = Self.resolveEngineURL()
        var engineConfig = EngineHost.Config(
            executable: engineURL,
            logURL: paths.engineLogURL,
            idleSeconds: Double(loadedSettings.engineIdleSeconds)
        )
        engineConfig.idleCheckInterval = 5.0
        self.engine = EngineHost(config: engineConfig)
        self.queue = GenerationQueue(store: store, engine: engine, models: modelSource, paths: paths)
        self.queuePaused = queue.isPaused

        let settingsURL = paths.settingsURL
        self.engine.idleSecondsProvider = {
            let s = (try? QISCore.Settings.load(from: settingsURL)) ?? QISCore.Settings()
            return Double(s.engineIdleSeconds)
        }

        // The engine's exit ends the warm leases (I5); removing a model it holds warm unloads it first.
        modelSource.bind(engine: engine)

        // The developer's custom rewriter folder (Settings → "Use custom rewriter"): the queue builds its job
        // from it when the toggle is on; no store lease is involved.
        queue.customRewriter = {
            let defaults = UserDefaults.standard
            guard defaults.bool(forKey: CustomRewriterFolder.enabledKey),
                  let path = defaults.string(forKey: CustomRewriterFolder.folderKey),
                  !path.isEmpty
            else { return nil }
            do {
                return .success(try CustomRewriterFolder.engineWeights(folder: URL(fileURLWithPath: path)))
            } catch let error as CustomRewriterFolderError {
                return .failure(error)
            } catch {
                return .failure(.notAFolder(path))
            }
        }
        self.engine.onStop = { [weak self] _ in
            Task { @MainActor in
                self?.syncEngineState()
            }
        }
        modelSource.setQueuedJobCounter { [weak self] ids in self?.queuedJobCount(readingStoreModels: ids) ?? 0 }

        // First-launch automatic QDS import when qis.db is empty and QDS playground data exists.
        var initialToast: String?
        if let existing = try? store.listProjects(), existing.isEmpty {
            let qdsDir = Self.defaultQDSPlaygroundDirectory()
            let qdsDB = qdsDir.appendingPathComponent("playground.db", isDirectory: false)
            if FileManager.default.fileExists(atPath: qdsDB.path) {
                if let report = try? Importer.importFromQDS(sourceDirectory: qdsDir, into: store) {
                    initialToast = Self.formatImportToast(report)
                }
            }
        }

        // Jobs left by the previous run wait again, the queue paused.
        if let restored = try? queue.start(), restored.waiting > 0 {
            refreshQueue()
            initialToast = initialToast ?? "Queue restored from the last session · paused"
        }

        self.progressObserverToken = queue.addProgressObserver { [weak self] prog in
            Task { @MainActor in
                self?.handleProgress(prog)
            }
        }
        self.generationObserverToken = queue.addGenerationObserver { [weak self] gen in
            Task { @MainActor in
                self?.handleGenerationUpdate(gen)
            }
        }

        // Restore persisted composer settings
        if let savedAspect = loadedSettings.composerAspect {
            if Self.aspectOptions.contains(savedAspect) {
                self.aspect = savedAspect
            } else if savedAspect == "9:16" {
                self.aspect = "16:9"
                self.orientation = .portrait
            } else if savedAspect == "2:3" {
                self.aspect = "3:2"
                self.orientation = .portrait
            }
        }
        if let savedOrient = loadedSettings.composerOrientation,
           let parsed = ComposerOrientation(rawValue: savedOrient) {
            self.orientation = parsed
        }
        if let savedMP = loadedSettings.composerResolutionMP,
           Self.resolutionOptions.contains(savedMP) {
            self.resolutionMP = savedMP
        }
        if let savedVariant = loadedSettings.composerAnimaVariant,
           ["aesthetic", "turbo"].contains(savedVariant) {
            self.animaVariant = savedVariant
        }
        if let savedFibo2 = loadedSettings.composerFibo2Variant,
           ["dev", "turbo"].contains(savedFibo2) {
            self.fibo2Variant = savedFibo2
        }
        self.composerEnhance = loadedSettings.composerEnhance
        self.composerStyles = KreaStyleCatalogue.bundled.sanitized(loadedSettings.composerStyles)
        self.suppressComposerPersistence = false

        syncComposerDefaults(for: selectedModelID)
        refreshAll()
        // Opens the store and fetches the catalogue once per launch (models published since the last launch, e.g. the
        // Krea styles, are otherwise unknown until the Models sheet opens).
        // The Portal or another app changed the store: the rows reload by themselves (AppModels.observeStore); what QIS derives
        // from the store beyond them (the installed LTX files) follows.
        modelSource.models.onExternalChange = { [weak self] in await self?.refreshInstalledFiles() }
        Task { await modelSource.start() }
        watchContentFilterInstall()
        if let first = projects.first {
            selectedProjectID = first.id
            activeTab = rememberedWorkspace(for: first.id)
            loadSelectedProjectFeed()
        }
        if let initialToast {
            showToast(initialToast, duration: 4.5)
        }
    }

    // MARK: - Resolution helpers

    static func resolveEngineURL() -> URL {
        if let bundled = Bundle.main.executableURL?
            .deletingLastPathComponent()
            .appendingPathComponent("qis-engine"),
           FileManager.default.isExecutableFile(atPath: bundled.path) {
            return bundled
        }
        // Development runs (`swift run`) can point at a built engine with `QIS_ENGINE_PATH`.
        if let override = ProcessInfo.processInfo.environment["QIS_ENGINE_PATH"], !override.isEmpty,
           FileManager.default.isExecutableFile(atPath: override) {
            return URL(fileURLWithPath: override)
        }
        return Bundle.main.executableURL?
            .deletingLastPathComponent()
            .appendingPathComponent("qis-engine")
            ?? URL(fileURLWithPath: "qis-engine")
    }

    static func defaultQDSPlaygroundDirectory() -> URL {
        // `QIS_QDS_PLAYGROUND_DIR` redirects (or, pointed at an empty folder, disables) the QDS import;
        // used by screenshots and tests so a developer's real QDS library is never pulled in.
        if let override = ProcessInfo.processInfo.environment["QIS_QDS_PLAYGROUND_DIR"], !override.isEmpty {
            return URL(fileURLWithPath: override, isDirectory: true)
        }
        return FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support/com.exalandru.qds/playground", isDirectory: true)
    }

    static func formatImportToast(_ report: ImportReport) -> String {
        "Imported \(report.projectsImported) projects, \(report.generationsImported) prompts, \(report.imagesImported) images from QDS"
    }

    // MARK: - Lifecycle

    /// The answer for `applicationShouldTerminate`. Outputs the content filter holds are discarded at quit, so with at least one the
    /// user is asked first (Quit / Cancel); then the download question of the model store, as before. `ask` is the alert (a test
    /// passes its answer). Cancelling the first question changes nothing, so the download alert comes second.
    public func terminateReply(ask: (@MainActor (QuitPrompt) -> Bool)? = nil) -> NSApplication.TerminateReply {
        let running = activeGenerations.filter { $0.status == .running || $0.status == .queued }.count
        if let prompt = QuitGuard.prompt(runningJobs: running, heldCount: store.held.count) {
            guard (ask ?? Self.heldQuitAlert)(prompt) else { return .terminateCancel }
        }
        return models.terminateReply()
    }

    private static let heldQuitAlert: @MainActor (QuitPrompt) -> Bool = { prompt in
        let a = NSAlert()
        a.alertStyle = .warning
        a.messageText = prompt.message
        a.informativeText = prompt.detail
        a.addButton(withTitle: "Quit")
        a.addButton(withTitle: "Cancel")
        return a.runModal() == .alertFirstButtonReturn
    }

    public func shutdownOnQuit() {
        store.purgeQuarantine()   // hidden outputs were only kept for this session (ADR 0008)
        models.cancel()
        engine.stop(reason: .requested)
    }

    func refreshAll() {
        refreshProjects()
        refreshQueue()
        refreshWeightsAndDisk()
        syncEngineState()
    }

    func refreshProjects() {
        projects = (try? store.listProjects()) ?? []
        if let sel = selectedProjectID, !projects.contains(where: { $0.id == sel }) {
            selectedProjectID = projects.first?.id
        }
        updateSearchFilter()
        loadSelectedProjectFeed()
    }

    func refreshQueue() {
        activeGenerations = (try? store.listActiveGenerations()) ?? []
        queuePaused = queue.isPaused
    }

    /// Re-reads the store (installs, catalogue cache) for the Models rows and the composer's installed state.
    /// Re-reads projects, the feed and the queue from the store (rows written outside the queue: `qis-verify`'s fixtures).
    public func reloadFromStore() {
        refreshProjects()
        refreshQueue()
    }

    public func refreshWeightsAndDisk() {
        Task {
            await modelSource.reload()
            await refreshInstalledFiles()
        }
    }

    /// The installed LTX-2.5 files: the composer's Decoder row offers Quality only when its file is there.
    public func refreshInstalledFiles() async {
        if let need = ModelNeed.generation(VideoCatalogue.defaultModel, variant: nil) {
            ltxInstalledFiles = await modelSource.installedFilePaths(for: need)
        }
    }

    /// The installed LTX-2.5 model's files (nil: not installed or unreadable). Read by `videoDecoderAvailable`.
    public var ltxInstalledFiles: Set<String>?

    func syncEngineState() {
        let runningJob = activeGenerations.first(where: { $0.status == .running })
        if let prog = progress, let runningJob {
            let label = Catalogue.resolveForHistory(modelID: runningJob.modelID).label
            if prog.loadingComponent != nil {
                engineState = .loading(modelLabel: label)
            } else {
                engineState = .generating(modelLabel: label)
            }
            if let fam = engine.loadedFamily {
                loadedModelID = Self.availableModel(forFamily: fam)?.id
            }
            return
        }

        if engine.isRunning {
            let fam = engine.loadedFamily
            let model = fam.flatMap { f in Self.availableModel(forFamily: f) }
            loadedModelID = model?.id
            engineState = .ready(modelLabel: model?.label)
        } else {
            loadedModelID = nil
            engineState = .stopped
        }
    }

    /// The runnable model of an engine family (image catalogue first, then the video catalogue).
    static func availableModel(forFamily family: String) -> ModelEntry? {
        Catalogue.models.first(where: { $0.family.rawValue == family && $0.status == .available })
            ?? VideoCatalogue.models.first(where: { $0.family.rawValue == family })
    }

    // MARK: - Queue Callbacks

    private func handleProgress(_ prog: QueueProgress?) {
        progress = prog
        syncEngineState()
    }

    private func handleGenerationUpdate(_ gen: Generation) {
        refreshProjects()
        refreshQueue()
        syncEngineState()
        if gen.projectID == selectedProjectID {
            scrollToBottomToken += 1
            // If the user is viewing a pending frame for this generation in the Light Table
            // and a new image just landed, switch to the newly arrived image immediately.
            if let held = lightTableHeldFrameID,
               held.hasPrefix("pending:\(gen.id):"),
               let latest = gen.images.last?.filename ?? gen.clips.last?.filename {
                lightTableHeldFrameID = latest
            }
        }
    }

    // MARK: - Projects, Workspaces & Search

    public var selectedProject: ProjectSummary? {
        guard let id = selectedProjectID else { return nil }
        return projects.first(where: { $0.id == id })
    }

    public var filteredProjects: [ProjectSummary] {
        guard let ids = matchingProjectIDs else { return projects }
        return projects.filter { ids.contains($0.id) }
    }

    private func updateSearchFilter() {
        let q = searchQuery.trimmingCharacters(in: .whitespacesAndNewlines)
        if q.isEmpty {
            matchingProjectIDs = nil
        } else {
            matchingProjectIDs = (try? store.projectIDsMatching(query: q)) ?? []
        }
    }

    func rememberedWorkspace(for projectID: String) -> WorkspaceTab {
        guard let raw = settings.projectWorkspaces[projectID],
              let tab = WorkspaceTab(rawValue: raw)
        else {
            return .prompts
        }
        return tab
    }

    public func setWorkspaceTab(_ tab: WorkspaceTab) {
        activeTab = tab
        if let projectID = selectedProjectID, settings.projectWorkspaces[projectID] != tab.rawValue {
            settings.projectWorkspaces[projectID] = tab.rawValue
            try? settings.save(to: paths.settingsURL)
        }
    }

    public func selectProject(_ id: String) {
        selectedProjectID = id
        activeTab = rememberedWorkspace(for: id)
        lightTableHeldFrameID = nil
        lightTableZoomed = false
        loadSelectedProjectFeed()
        scrollToBottomToken += 1
    }

    func loadSelectedProjectFeed() {
        guard let id = selectedProjectID else {
            groups = []
            unreadableItemCount = 0
            return
        }
        let report = try? store.listGenerationGroupsReport(projectID: id)
        groups = report?.groups ?? []
        unreadableItemCount = report?.unreadable ?? 0
    }

    @discardableResult
    public func createNewProject(title: String? = nil) -> Project? {
        guard let proj = try? store.createProject(title: title) else { return nil }
        refreshProjects()
        selectedProjectID = proj.id
        activeTab = rememberedWorkspace(for: proj.id)
        lightTableHeldFrameID = nil
        lightTableZoomed = false
        loadSelectedProjectFeed()
        return proj
    }

    func renameProject(id: String, to newTitle: String) {
        let trimmed = newTitle.trimmingCharacters(in: .whitespacesAndNewlines)
        _ = try? store.renameProject(id: id, title: trimmed.isEmpty ? nil : trimmed)
        refreshProjects()
    }

    func confirmDeleteProject(_ summary: ProjectSummary) {
        projectPendingDelete = summary
    }

    public func performDeleteProject(_ summary: ProjectSummary) {
        projectPendingDelete = nil
        _ = try? store.deleteProject(id: summary.id)
        if settings.projectWorkspaces.removeValue(forKey: summary.id) != nil {
            try? settings.save(to: paths.settingsURL)
        }
        refreshProjects()
        refreshQueue()
        if let sel = selectedProjectID {
            activeTab = rememberedWorkspace(for: sel)
            lightTableHeldFrameID = nil
            lightTableZoomed = false
        }
    }

    public func toggleSidebar() {
        withAnimation(.easeInOut(duration: 0.2)) {
            sidebarCollapsed.toggle()
        }
    }

    /// Live resize from the sidebar handle (clamped; not persisted until `commitSidebarWidth()`).
    public func resizeSidebar(to width: CGFloat) {
        sidebarWidth = CGFloat(QISCore.Settings.clampedSidebarWidth(Double(width)))
    }

    /// Persists the current sidebar width (end of a drag, or a reset).
    public func commitSidebarWidth() {
        let width = Double(sidebarWidth)
        guard settings.sidebarWidth != width else { return }
        settings.sidebarWidth = width
        try? settings.save(to: paths.settingsURL)
    }

    public func resetSidebarWidth() {
        resizeSidebar(to: CGFloat(QISCore.Settings.defaultSidebarWidth))
        commitSidebarWidth()
    }

    public func focusSearch() {
        if sidebarCollapsed {
            withAnimation(.easeInOut(duration: 0.2)) {
                sidebarCollapsed = false
            }
        }
        searchFocusToken += 1
    }

    // MARK: - Gallery & Light Table projections

    public var projectGroups: [ProjectGroup] {
        ProjectGroups.groups(from: groups)
    }

    public var galleryTiles: [GalleryTile] {
        ProjectGroups.galleryTiles(from: projectGroups, newestFirst: true, filter: galleryFilter)
    }

    /// `All · N | Images · N | Clips · N`.
    public var galleryCounts: (all: Int, images: Int, clips: Int) {
        ProjectGroups.mediumCounts(from: projectGroups)
    }

    public var lightTableFrames: [LightTableFrame] {
        ProjectGroups.lightTableFrames(from: projectGroups, newestFirst: true)
    }

    public var currentLightTableIndex: Int? {
        ProjectGroups.resolveLightTableIndex(frames: lightTableFrames, heldID: lightTableHeldFrameID)
    }

    public var currentLightTableFrame: LightTableFrame? {
        let frames = lightTableFrames
        guard let idx = ProjectGroups.resolveLightTableIndex(frames: frames, heldID: lightTableHeldFrameID),
              frames.indices.contains(idx)
        else {
            return nil
        }
        return frames[idx]
    }

    public func openLightTable(filename: String) {
        lightTableHeldFrameID = filename
        lightTableZoomed = false
        setWorkspaceTab(.lightTable)
    }

    public func selectLightTableFrame(id: String) {
        lightTableHeldFrameID = id
        lightTableZoomed = false
    }

    public func stepLightTable(_ delta: Int) {
        let frames = lightTableFrames
        guard let idx = ProjectGroups.resolveLightTableIndex(frames: frames, heldID: lightTableHeldFrameID) else {
            return
        }
        let target = idx + delta
        guard frames.indices.contains(target) else { return }
        lightTableHeldFrameID = frames[target].id
        lightTableZoomed = false
    }

    public func toggleLightTableZoom() {
        lightTableZoomed.toggle()
    }

    // MARK: - Catalogue & Composer

    /// Models listed in the picker: available first, then planned ("Coming soon"). Retired models are excluded.
    var pickerModels: [ModelEntry] {
        let available = Catalogue.models.filter { $0.status == .available }
        let planned = Catalogue.models.filter { $0.status == .planned }
        return available + planned
    }

    var selectedModel: ModelEntry {
        Catalogue.model(id: selectedModelID)
            ?? Catalogue.models.first(where: { $0.status == .available })!
    }

    enum ModelInstallState: Equatable {
        case loaded
        case onDisk
        case notDownloaded
        case comingSoon
    }

    func installState(for model: ModelEntry) -> ModelInstallState {
        if model.status == .planned {
            return .comingSoon
        }
        if loadedModelID == model.id && engine.isRunning {
            return .loaded
        }
        if previewBaseModelReady && model.id == composerModel.id { return .onDisk }
        if let need = modelNeed(for: model), modelSource.isInstalled(need) {
            return .onDisk
        }
        return .notDownloaded
    }

    /// The bits of the precision installed for `model` (8, 6 or 4); nil when it is not installed.
    func installedBits(for model: ModelEntry) -> Int? {
        guard let need = modelNeed(for: model), let v = modelSource.installedVariant(for: need) else { return nil }
        switch v {
        case .q8: return 8
        case .q6: return 6
        case .q4: return 4
        default: return nil
        }
    }

    func modelPickerLabel(for model: ModelEntry) -> String {
        if let bits = installedBits(for: model) {
            return "\(model.label) · \(bits) bits"
        }
        return model.label
    }

    func modelDescription(_ model: ModelEntry) -> String {
        var parts: [String] = []
        switch model.family {
        case .krea2:
            parts.append("\(model.capabilities.defaultSteps) steps")
            parts.append("image-to-image from one image")
            if let maxD = model.capabilities.sizeRules.maxDimension {
                parts.append("max \(maxD) px")
            }
        case .qwen21:
            parts.append("\(model.capabilities.defaultSteps) steps")
            parts.append("edits with reference images")
            parts.append("negative prompt + guidance")
        case .flux3:
            parts.append("\(model.capabilities.defaultSteps) steps")
            parts.append("edits with reference images")
            parts.append("fast distilled")
        case .ideogram46:
            parts.append("\(model.capabilities.defaultSteps) steps")
            parts.append("edits with reference images")
            parts.append("typography & layout")
        case .h3image:
            parts.append("6 steps")
            parts.append("up to 8192 px")
            parts.append("high-res native")
        case .anima:
            parts.append("Aesthetic 30 / Turbo 10 steps")
            parts.append("image-to-image from one image")
            if let maxD = model.capabilities.sizeRules.maxDimension {
                parts.append("max \(maxD) px")
            }
        case .fibo2:
            parts.append("Dev 50 / Turbo 4 steps")
            parts.append("edits with reference images")
            parts.append("structured VGL captions")
        case .moss:
            parts.append("\(model.capabilities.defaultSteps) steps")
            parts.append("renders English and Chinese text")
            parts.append("negative prompt + guidance")
        case .ltx25:
            let spec = VideoCatalogue.ltx25Spec
            parts.append("Text, first and last frame")
            parts.append("with sound")
            parts.append("\(spec.denoiseSteps) + \(spec.refineSteps) steps")
            if let t = LTXEstimate.seconds(width: 768, height: 512, frames: spec.frames(seconds: 5)) {
                parts.append("\(VideoFmt.estimate(t)) for 5 s at 768×512 (est.)")
            }
        case .wan22:
            if let spec = VideoCatalogue.spec(for: model) {
                parts.append(spec.maxReferences > 0 ? "1 to \(spec.maxReferences) reference images" : (spec.requiresFirstFrame ? "Needs a first image" : "Text or a first image"))
                parts.append("no sound")
                parts.append(spec.stepsNote)
            }
        default:
            if model.capabilities.defaultSteps > 1 {
                parts.append("\(model.capabilities.defaultSteps) steps")
            }
            if let maxD = model.capabilities.sizeRules.maxDimension {
                parts.append("max \(maxD) px")
            }
            if model.status == .planned {
                parts.append("planned for next phase")
            }
        }
        return parts.joined(separator: " · ")
    }

    public func selectModel(_ id: String) {
        guard let model = Catalogue.model(id: id), model.status == .available else { return }
        selectedModelID = id
        syncComposerDefaults(for: id)
        showModelMenu = false
    }

    private func persistComposerSettings() {
        guard !suppressComposerPersistence else { return }
        settings.composerAspect = aspect
        settings.composerOrientation = orientation.rawValue
        settings.composerResolutionMP = resolutionMP
        settings.composerAnimaVariant = animaVariant
        settings.composerFibo2Variant = fibo2Variant
        settings.composerEnhance = composerEnhance
        settings.composerStyles = composerStyles
        try? settings.save(to: paths.settingsURL)
    }

    // MARK: - Krea 2 styles

    public var styleCatalogue: KreaStyleCatalogue { KreaStyleCatalogue.bundled }

    /// The Style button shows for models that take style LoRAs (Krea 2 Turbo).
    public var supportsStyles: Bool { selectedModel.family == .krea2 }

    /// The composer's styles that count for a job (weight above 0), in order; empty for a model without styles.
    public var effectiveComposerStyles: [AppliedStyle] {
        supportsStyles ? styleCatalogue.effective(composerStyles) : []
    }

    public func appliedStyle(_ id: String) -> AppliedStyle? { composerStyles.first { $0.modelId == id } }

    /// Click on a card: applies the style at its default weight, or removes it.
    public func toggleStyle(_ id: String) {
        guard let style = styleCatalogue.style(id) else { return }
        if let idx = composerStyles.firstIndex(where: { $0.modelId == id }) {
            composerStyles.remove(at: idx)
        } else {
            composerStyles.append(AppliedStyle(modelId: id, weight: KreaStyleCatalogue.clampedWeight(style.defaultWeight)))
        }
    }

    public func setStyleWeight(_ id: String, _ weight: Double) {
        guard let idx = composerStyles.firstIndex(where: { $0.modelId == id }) else { return }
        composerStyles[idx].weight = KreaStyleCatalogue.clampedWeight((weight * 20).rounded() / 20)
    }

    public func removeStyle(_ id: String) { composerStyles.removeAll { $0.modelId == id } }
    public func clearStyles() { composerStyles = [] }

    // MARK: Installing the styles (one store model, `krea-2-styles`, through the Models sheet's controller)

    /// Where the `krea-2-styles` model stands in the shared store.
    public enum StylesInstallState: Equatable, Sendable {
        case installed
        /// Download in progress, 0…1.
        case downloading(Double)
        /// Waiting for the running download of another model to finish (the store installs one row at a time).
        case waiting
        /// One-line reason; the header offers Retry.
        case failed(String)
        case notInstalled

        /// True while the files are on their way (Generate waits).
        public var isBusy: Bool {
            switch self { case .downloading, .waiting: return true; default: return false }
        }
    }

    /// The Models row of the styles model.
    var stylesRow: ModelRow? { models.rows.first { $0.modelIds.contains(KreaStyleCatalogue.storeModelId) } }

    public var stylesState: StylesInstallState {
        if let preview = previewStylesState { return preview }
        guard let row = stylesRow else { return .notInstalled }
        if row.installedVariant != nil { return .installed }
        switch models.activities[row.id] {
        case .downloading(let p)?: return .downloading(p.fraction)
        case .issue(let issue)?: return .failed(Self.stylesIssueText(issue))
        case .paused?, nil: break   // a paused download is offered in the Models sheet (Resume)
        }
        if let x = models.externalDownloads[row.id] { return .downloading(x.fraction) }   // another app is downloading it
        if stylesQueued { return .waiting }
        if let note = stylesNotice { return .failed(note) }
        return .notInstalled
    }

    static func stylesIssueText(_ issue: RowIssue) -> String {
        switch issue {
        case .notEnoughSpace(_, _, let volume): return "Not enough space on \(volume)"
        case .notInCatalogue: return "Not in the model catalogue yet"
        case .noCommonVariant: return "No installable variant"
        case .failed(let message): return message.split(separator: "\n").first.map(String.init) ?? message
        }
    }

    public var stylesInstalled: Bool { stylesState == .installed }

    /// Starts the download of the styles model through the same controller the Models sheet row uses (`AppModels.get`): space
    /// check, licence step, install. No-op when installed or already on its way. While another row downloads, it waits its turn.
    /// Retry from the popover: a failure may come from a stale catalogue (styles published after it was fetched), so the
    /// catalogue is fetched again first.
    public func retryStyles() {
        stylesNotice = nil
        if let row = stylesRow { models.dismissIssue(row.id) }
        Task { [weak self] in
            guard let self else { return }
            await self.modelSource.refreshCatalogue()
            self.installStyles()
        }
    }

    public func installStyles() {
        guard let row = stylesRow, row.installedVariant == nil else { return }
        if case .downloading? = models.activities[row.id] { return }
        stylesNotice = nil
        if models.isInstalling {
            stylesQueued = true
            drainStylesInstall()
            return
        }
        startStylesInstall(row: row)
    }

    private func startStylesInstall(row: ModelRow) {
        guard models.canDownload else {
            stylesNotice = "No connection to the model catalogue"
            return
        }
        models.dismissIssue(row.id)
        models.get(row.id)
        // A click-through licence this Mac has not accepted yet: the request shows in the Models sheet (the app's one
        // acceptance flow); `showLicenseIfNeeded()` opens it from the composer.
        Task { [weak self] in
            try? await Task.sleep(nanoseconds: 300_000_000)
            self?.showLicenseIfNeeded()
        }
    }

    /// After the running download, starts the styles download.
    private func drainStylesInstall() {
        guard stylesDrainTask == nil else { return }
        stylesDrainTask = Task { [weak self] in
            if let self {
                await self.models.waitForInstall()
                self.stylesQueued = false
                if let row = self.stylesRow, row.installedVariant == nil { self.startStylesInstall(row: row) }
            }
            self?.stylesDrainTask = nil
        }
    }

    /// The Models controller asked for a licence acceptance while the sheet is closed (the styles' first download): the sheet
    /// opens on that row, where the existing acceptance step is shown.
    public func showLicenseIfNeeded() {
        guard let req = models.licenseRequest, !showModels else { return }
        showStylePopover = false
        openModels(focus: ModelsFocus(target: req.modelId, reason: "The styles need their licence accepted before they download."))
    }

    /// The styles model is needed (a style counts for the job) and its files are not on disk.
    var missingStyles: Bool { !effectiveComposerStyles.isEmpty && stylesState != .installed }

    /// Krea is ready but the styles are still downloading: Generate reads "Waiting for styles…" and is disabled (no queued job
    /// without its files).
    public var isWaitingForStyle: Bool {
        installState(for: selectedModel) != .notDownloaded && missingStyles && stylesState.isBusy
    }

    /// Krea is ready but the styles are not installed and not on their way (never started, failed, declined): Generate becomes
    /// "Download styles" and starts the download.
    public var needsStyleDownload: Bool {
        installState(for: selectedModel) != .notDownloaded && missingStyles && !stylesState.isBusy
    }

    /// `2.1 GB` of the styles model from the catalogue (the published size until the catalogue is known).
    public var stylesSizeLabel: String {
        guard let bytes = modelSource.models.catalogue?.models.first(where: { $0.modelId == KreaStyleCatalogue.storeModelId })?
            .variants["native"].flatMap({ $0.totalBytes ?? $0.estimatedBytes }), bytes > 0 else { return "2.1 GB" }
        return Self.formatStyleBytes(bytes)
    }

    static func formatStyleBytes(_ bytes: Int64) -> String {
        let mb = Double(bytes) / 1_000_000
        return mb >= 1000 ? String(format: "%.1f GB", mb / 1000) : "\(Int(mb.rounded())) MB"
    }

    /// Whether Enhance applies to the composer as it stands: not to an Ideogram 4.6 edit (reference images attached), which
    /// the model reads as written.
    public var enhanceAppliesToComposer: Bool {
        composerMedium == .video || Catalogue.enhanceApplies(to: selectedModel, hasReferences: !composerReferenceFilenames.isEmpty)
    }

    public var isEnhanceEffectiveOn: Bool {
        composerEnhance && enhanceAppliesToComposer
    }

    public var enhanceToggleTooltip: String {
        if composerEnhance && !enhanceAppliesToComposer {
            return "Enhance is off while reference images are attached: \(selectedModel.label) takes an edit as you wrote it"
        }
        if composerMedium == .video {
            return Self.videoEnhanceTooltip
        }
        return "Enhance: rewrite the prompt with the local rewriter before generating"
    }

    /// The Enhance tooltip of the Video composer (the LTX-2.5 prompt style: one detailed audio-visual caption).
    public static let videoEnhanceTooltip = "Enhance: rewrite the prompt as a detailed video caption with the local rewriter before generating"

    public func toggleEnhance() {
        if composerEnhance {
            composerEnhance = false
        } else {
            if !rewriterInstalled {
                openModelsForRewriter()
            } else {
                composerEnhance = true
            }
        }
    }

    public var selectedVariant: String {
        switch selectedModel.family {
        case .fibo2: return fibo2Variant
        default: return animaVariant
        }
    }

    public func setSelectedVariant(_ variant: String) {
        switch selectedModel.family {
        case .fibo2: setFibo2Variant(variant)
        default: setAnimaVariant(variant)
        }
    }

    public func setAnimaVariant(_ variant: String) {
        let normalized = (variant == "turbo") ? "turbo" : "aesthetic"
        animaVariant = normalized
        if selectedModel.family == .anima {
            steps = Self.defaultStepsForAnimaVariant(normalized)
            guidance = Self.defaultGuidanceForAnimaVariant(normalized)
        }
        persistComposerSettings()
    }

    public func setFibo2Variant(_ variant: String) {
        let normalized = (variant == "turbo") ? "turbo" : "dev"
        fibo2Variant = normalized
        if selectedModel.family == .fibo2 {
            steps = Self.defaultStepsForFibo2Variant(normalized)
            guidance = Self.defaultGuidanceForFibo2Variant(normalized)
        }
        persistComposerSettings()
    }

    public static func defaultStepsForAnimaVariant(_ variant: String) -> Int {
        variant == "turbo" ? 10 : 30
    }

    public static func defaultGuidanceForAnimaVariant(_ variant: String) -> Double {
        variant == "turbo" ? 1.0 : 4.5
    }

    public static func defaultStepsForFibo2Variant(_ variant: String) -> Int {
        variant == "turbo" ? 4 : 50
    }

    public static func defaultGuidanceForFibo2Variant(_ variant: String) -> Double {
        variant == "turbo" ? 1.0 : 5.0
    }

    public func variantDisplayName(_ raw: String) -> String {
        switch raw {
        case "aesthetic": return "Aesthetic"
        case "dev": return "Dev"
        case "turbo": return "Turbo"
        default: return raw.capitalized
        }
    }

    public var isOrientationEnabled: Bool {
        aspect != "Auto" && aspect != "1:1"
    }

    public func displayAspectLabel(_ raw: String, orientation: ComposerOrientation? = nil) -> String {
        Self.displayAspectLabel(raw, orientation: orientation ?? self.orientation)
    }

    public static func displayAspectLabel(_ raw: String, orientation: ComposerOrientation) -> String {
        guard raw != "Auto", raw != "1:1", orientation == .portrait else { return raw }
        let parts = raw.split(separator: ":")
        guard parts.count == 2 else { return raw }
        return "\(parts[1]):\(parts[0])"
    }

    private func syncComposerDefaults(for modelID: String) {
        guard let model = Catalogue.model(id: modelID) else { return }
        if model.family == .anima {
            steps = Self.defaultStepsForAnimaVariant(animaVariant)
            guidance = Self.defaultGuidanceForAnimaVariant(animaVariant)
        } else if model.family == .fibo2 {
            steps = Self.defaultStepsForFibo2Variant(fibo2Variant)
            guidance = Self.defaultGuidanceForFibo2Variant(fibo2Variant)
        } else {
            steps = model.capabilities.defaultSteps
            guidance = model.capabilities.defaultGuidance ?? 1.0
        }
        sampler = model.capabilities.defaultSampler ?? "er_sde"
        preset = model.capabilities.defaultPreset ?? "V4_6_TURBO_12"
        if !model.capabilities.supportsNegativePrompt {
            negativePrompt = ""
        }
    }

    public func resolvedSize(for model: ModelEntry? = nil) -> (width: Int, height: Int, capped: Bool) {
        Self.resolveSize(
            model: model ?? selectedModel,
            aspect: aspect,
            orientation: orientation,
            resolutionMP: resolutionMP
        )
    }

    public static func resolveSize(
        model: ModelEntry,
        aspect: String,
        orientation: ComposerOrientation,
        resolutionMP: Double
    ) -> (width: Int, height: Int, capped: Bool) {
        let rules = model.capabilities.sizeRules
        if aspect == "Auto" {
            return (rules.defaultWidth, rules.defaultHeight, false)
        }

        let parts = aspect.split(separator: ":").compactMap { Double($0) }
        var a = parts.count == 2 ? parts[0] : 1.0
        var b = parts.count == 2 ? parts[1] : 1.0
        if orientation == .portrait && a != b {
            swap(&a, &b)
        }

        let targetPixels: Double
        switch resolutionMP {
        case 0.25: targetPixels = 512.0 * 512.0
        case 1.0: targetPixels = 1024.0 * 1024.0
        case 2.0: targetPixels = 1920.0 * 1080.0
        default: targetPixels = 2048.0 * 2048.0
        }

        var w = sqrt(targetPixels * a / b)
        var h = w * b / a
        var capped = false

        if let maxDim = rules.maxDimension, max(w, h) > Double(maxDim) {
            let k = Double(maxDim) / max(w, h)
            w *= k
            h *= k
            capped = true
        }
        if min(w, h) < Double(rules.minDimension) {
            let k = Double(rules.minDimension) / max(1.0, min(w, h))
            w *= k
            h *= k
            if let maxDim = rules.maxDimension, max(w, h) > Double(maxDim) {
                w = min(w, Double(maxDim))
                h = min(h, Double(maxDim))
                capped = true
            }
        }

        let mult = max(1, rules.multiple)
        var iw = Int((w / Double(mult)).rounded()) * mult
        var ih = Int((h / Double(mult)).rounded()) * mult
        if let maxDim = rules.maxDimension {
            let maxMult = (maxDim / mult) * mult
            iw = min(iw, maxMult)
            ih = min(ih, maxMult)
        }
        let minMult = ((rules.minDimension + mult - 1) / mult) * mult
        iw = max(iw, minMult)
        ih = max(ih, minMult)
        return (iw, ih, capped)
    }

    public var composerSettingsSummary: String {
        let sz = resolvedSize()
        let m = selectedModel
        let aspectLabel = displayAspectLabel(aspect)
        let detail: String
        switch m.family {
        case .ideogram46:
            detail = presetDisplayName(preset)
        case .h3image:
            detail = "\(m.capabilities.defaultSteps) steps"
        case .anima:
            detail = "\(variantDisplayName(animaVariant)) · \(steps) steps"
        case .fibo2:
            detail = "\(variantDisplayName(fibo2Variant)) · \(steps) steps"
        default:
            detail = "\(steps) steps"
        }
        return "\(aspectLabel) · \(sz.width)×\(sz.height) · \(detail)"
    }

    /// The toast for a retired model: the replacement note when the model was replaced, else the plain retirement text.
    static func retiredModelToast(_ model: ModelEntry) -> String {
        if let note = Catalogue.replacementNote(forModelID: model.id) {
            return "\(note) — choose an available model in the composer"
        }
        return "\(model.label) is retired — choose an available model in the composer"
    }

    func presetDisplayName(_ raw: String) -> String {
        switch raw {
        case "V4_TURBO_12": return "Turbo (12)"
        case "V4_DEFAULT_20": return "Default (20)"
        case "V4_QUALITY_48": return "Quality (48)"
        case "V4_6_TURBO_12": return "Turbo (12)"
        default: return raw
        }
    }

    public var effectiveStepsForSelectedModel: Int {
        switch selectedModel.family {
        case .ideogram46, .h3image:
            return selectedModel.capabilities.defaultSteps
        default:
            return steps
        }
    }

    public var contextRowHint: String {
        if composerMedium == .video { return videoContextRowHint }
        if let blocker = imageBlocker { return blocker }
        let model = selectedModel
        let count = composerReferenceFilenames.count
        guard count == 0 else { return Catalogue.referenceImageHint(for: model, count: count) }
        // Empty: how to add one, then what the model takes (mockup `References` row).
        switch Catalogue.referenceImageBehavior(for: model) {
        case .edit(let maxImages): return "Drop, paste or pick from the library · \(model.label) takes up to \(maxImages) pictures"
        case .imageToImage: return "Drop, paste or pick from the library · \(model.label) takes one reference"
        case .unsupported: return "\(model.label) takes no reference image"
        }
    }

    public var isReferenceChipExcessOrIgnored: (Int) -> Bool {
        let behavior = Catalogue.referenceImageBehavior(for: selectedModel)
        return { index in
            switch behavior {
            case .edit(let maxImages):
                return index >= maxImages
            case .imageToImage:
                return index > 0
            case .unsupported:
                return true
            }
        }
    }

    public func addReferenceImage(filename: String) {
        guard !store.held.hasImage(filename: filename) else { return }   // hidden: nothing in the library to use
        guard !filename.isEmpty else { return }
        composerReferenceFilenames.append(filename)
        if selectedModel.capabilities.supportsImageToImage && composerReferenceFilenames.count == 1 {
            composerInitImageFilename = filename
        }
        showToast("Added as reference (\(composerReferenceFilenames.count))")
    }

    public func removeReferenceImage(at index: Int) {
        guard composerReferenceFilenames.indices.contains(index) else { return }
        composerReferenceFilenames.remove(at: index)
        if composerReferenceFilenames.isEmpty {
            clearComposerInitImage()
        } else if selectedModel.capabilities.supportsImageToImage {
            composerInitImageFilename = composerReferenceFilenames.first
        }
    }

    public func clearComposerReferences() {
        composerReferenceFilenames.removeAll()
        clearComposerInitImage()
    }

    /// Copies external image URL(s) into the library (`paths.imagesDir`) as PNGs and attaches them to the Context row.
    @discardableResult
    public func importReferenceImages(from urls: [URL]) -> [String] {
        var added: [String] = []
        let fm = FileManager.default
        try? fm.createDirectory(at: paths.imagesDir, withIntermediateDirectories: true)
        for url in urls {
            if composerMedium == .video {
                // A video's frames are content-addressed context inputs (the same picture twice keeps one file).
                if let filename = try? ContextInputs.importImage(at: url, in: paths) { added.append(filename) }
                continue
            }
            guard let nsImg = NSImage(contentsOf: url),
                  let filename = saveImageToLibraryAsPNG(nsImg) else {
                continue
            }
            composerReferenceFilenames.append(filename)
            added.append(filename)
        }
        if composerMedium == .video {
            placeVideoFrames(added)
            return added
        }
        if !added.isEmpty {
            if selectedModel.capabilities.supportsImageToImage {
                composerInitImageFilename = composerReferenceFilenames.first
            }
            showToast(added.count == 1 ? "Added reference image" : "Added \(added.count) reference images")
        }
        return added
    }

    /// Pastes an image from the system clipboard into the Context row, returning true if an image was handled.
    @discardableResult
    public func pasteReferenceImageFromPasteboard() -> Bool {
        let pb = NSPasteboard.general
        if let urls = pb.readObjects(forClasses: [NSURL.self], options: [.urlReadingFileURLsOnly: true]) as? [URL] {
            let imageURLs = urls.filter { url in
                let ext = url.pathExtension.lowercased()
                return ["png", "jpg", "jpeg", "webp", "tiff", "heic", "bmp"].contains(ext)
            }
            if !imageURLs.isEmpty {
                return !importReferenceImages(from: imageURLs).isEmpty
            }
        }
        if composerMedium == .video, let nsImg = NSImage(pasteboard: pb),
           let tiff = nsImg.tiffRepresentation, let rep = NSBitmapImageRep(data: tiff),
           let png = rep.representation(using: .png, properties: [:]),
           let filename = try? ContextInputs.store(png: png, in: paths) {
            placeVideoFrames([filename])
            return true
        }
        if composerMedium == .video { return false }
        if let nsImg = NSImage(pasteboard: pb),
           let filename = saveImageToLibraryAsPNG(nsImg) {
            composerReferenceFilenames.append(filename)
            if selectedModel.capabilities.supportsImageToImage {
                composerInitImageFilename = composerReferenceFilenames.first
            }
            showToast("Pasted reference image")
            return true
        }
        return false
    }

    private func saveImageToLibraryAsPNG(_ image: NSImage) -> String? {
        guard let tiff = image.tiffRepresentation,
              let rep = NSBitmapImageRep(data: tiff),
              let pngData = rep.representation(using: .png, properties: [:]) else {
            return nil
        }
        let filename = "ref-\(UUID().uuidString.lowercased()).png"
        let dst = paths.imageURL(filename)
        do {
            try FileManager.default.createDirectory(at: paths.imagesDir, withIntermediateDirectories: true)
            try pngData.write(to: dst, options: .atomic)
            return filename
        } catch {
            return nil
        }
    }

    /// The Generate label states only the next step ("Get …", "Waiting for styles…", "Download styles") or "Generate".
    /// Problems never replace it: they show in the context row (`contextRowHint`) and disable the button.
    public var generateButtonTitle: String {
        if composerMedium == .video { return videoGenerateButtonTitle }
        let state = installState(for: selectedModel)
        if state == .notDownloaded {
            return "Get \(selectedModel.label)…"
        }
        if isWaitingForStyle {
            return "Waiting for styles…"
        }
        if needsStyleDownload {
            return "Download styles"
        }
        return "Generate"
    }

    /// What stops the image request as the composer stands (too many reference images for the model); nil = ready.
    /// A missing prompt is not one: Generate stays enabled and a click outlines the field.
    var imageBlocker: String? {
        guard case .edit(let maxImages) = Catalogue.referenceImageBehavior(for: selectedModel),
              composerReferenceFilenames.count > maxImages else { return nil }
        return "Max \(maxImages) reference images"
    }

    /// Generate is disabled while a problem stands or styles are still arriving. "Get …" stays clickable (it opens Models).
    var imageGenerateDisabled: Bool {
        if isWaitingForStyle { return true }
        if installState(for: selectedModel) == .notDownloaded { return false }
        return imageBlocker != nil
    }

    func adjustImageCount(_ delta: Int) {
        imageCount = max(1, min(16, imageCount + delta))
    }

    public func submitGenerate() {
        if composerMedium == .video {
            submitVideoGenerate()
            return
        }
        let model = selectedModel
        let state = installState(for: model)
        if state == .notDownloaded {
            openModels(forMissing: model)
            return
        }
        if isWaitingForStyle { return }
        if needsStyleDownload {
            installStyles()
            return
        }

        // Problems: the button is disabled and the context row carries the note; a click that gets here still says so.
        if let blocker = imageBlocker {
            showToast(blocker)
            return
        }

        let behavior = Catalogue.referenceImageBehavior(for: model)
        let trimmed = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty {
            promptError = true
            showToast("Write a prompt first")
            return
        }

        promptError = false

        // If Enhance is on, prompt to install the rewriter component first if it is not yet on disk.
        if isEnhanceEffectiveOn && !rewriterInstalled && !InputGuard.isRefused(trimmed) {
            openModelsForRewriter(requestedBy: "Enhance")
            return
        }

        let projectID: String
        if let sel = selectedProjectID {
            projectID = sel
        } else if let created = createNewProject() {
            projectID = created.id
        } else {
            showToast("Could not create project")
            return
        }

        let sz = resolvedSize(for: model)
        var seeds: [Int64] = []
        if !seedRandom, let parsed = Int64(seedText.trimmingCharacters(in: .whitespacesAndNewlines)), parsed >= 0 {
            seeds = (0..<imageCount).map { parsed &+ Int64($0) }
        }

        var params = GenerationParams()
        params.aspect = aspect
        params.orientation = orientation.rawValue
        params.enhance = isEnhanceEffectiveOn
        switch model.family {
        case .krea2:
            params.sampler = sampler
        case .ideogram46:
            params.preset = preset
        case .h3image:
            params.minArea = model.capabilities.defaultMinArea
        case .qwen21:
            params.guidance = guidance
        case .anima:
            params.variant = animaVariant
            params.guidance = guidance
        case .fibo2:
            params.variant = fibo2Variant
            params.guidance = guidance
        default:
            break
        }

        let trimmedNeg = negativePrompt.trimmingCharacters(in: .whitespacesAndNewlines)
        let negOut: String? = (model.capabilities.supportsNegativePrompt && !trimmedNeg.isEmpty) ? trimmedNeg : nil

        let activeInitFile: String? = model.capabilities.supportsImageToImage
            ? (composerReferenceFilenames.first ?? composerInitImageFilename)
            : nil
        let kind: String
        let contextImage: String?
        if case .edit = behavior, !composerReferenceFilenames.isEmpty {
            kind = "edit"
            contextImage = composerReferenceFilenames.first
            params.referenceImages = composerReferenceFilenames
        } else if let initFile = activeInitFile, !initFile.isEmpty {
            kind = "img2img"
            contextImage = initFile
            params.imageStrength = composerInitStrength
            params.sourceImageFilename = initFile
            params.sourceGenerationID = composerInitSourceGenerationID
        } else {
            kind = "txt2img"
            contextImage = nil
        }

        let genID = UUID().uuidString.lowercased()
        let gen = Generation(
            id: genID,
            projectID: projectID,
            groupID: genID,
            prompt: trimmed,
            negativePrompt: negOut,
            modelID: model.id,
            kind: kind,
            n: imageCount,
            width: sz.width,
            height: sz.height,
            steps: effectiveStepsForSelectedModel,
            params: params,
            seeds: seeds,
            contextImage: contextImage,
            createdAt: Date().timeIntervalSince1970,
            styles: effectiveComposerStyles
        )

        guard contentFilterPreflightAllows(model: model) else { return }
        do {
            _ = try queue.enqueue(gen)
            refreshProjects()
            refreshQueue()
            scrollToBottomToken += 1
            let waitingCount = activeGenerations.filter { $0.status == .queued }.count
            if waitingCount > 0 {
                showToast("Added to queue · \(waitingCount) waiting")
            }
        } catch {
            showToast("Could not enqueue: \(error.localizedDescription)")
        }
    }

    // MARK: - Old upscaled images

    /// The generation an image came from: the source of an image upscaled by an older version, else its own.
    public func sourceGeneration(for item: ProjectGroupImage) -> Generation {
        if item.generation.kind == "upscale" {
            if let srcID = item.generation.params.sourceGenerationID,
               let found = try? store.getGeneration(id: srcID) {
                return found
            }
            return item.root
        }
        return item.generation
    }

    /// The Upscale tag of an image upscaled by an older version (`×4 · Photo`); nil for any other generation.
    public func upscaleBadgeText(for generation: Generation) -> String? {
        guard generation.kind == "upscale" else { return nil }
        let scale = generation.params.upscaleScale ?? 4
        let modelID = generation.params.upscaleModel ?? generation.modelID
        return LegacyUpscale.tagLabel(scale: scale, modelID: modelID)
    }

    // MARK: - Upscale in Quantum Upscaler

    /// "Upscale in Quantum Upscaler" on an image: opens its file in Quantum Upscaler, or offers to install it.
    public func upscaleInQuantumUpscaler(image item: ProjectGroupImage, controlID: String, anchor: CGRect?) {
        guard item.storedImage.hold == nil else { return }
        handOffToUpscaler(
            file: paths.imageURL(item.storedImage.filename), missing: "Image file not found on disk",
            controlID: controlID, anchor: anchor)
    }

    /// "Upscale in Quantum Upscaler" on a clip: opens its `.mp4` in Quantum Upscaler, or offers to install it.
    public func upscaleInQuantumUpscaler(clip item: ProjectGroupClip, controlID: String, anchor: CGRect?) {
        handOffToUpscaler(file: clipURL(item), missing: "Clip file not found on disk", controlID: controlID, anchor: anchor)
    }

    /// Reads what is installed now (never cached) and acts on `UpscalerHandoff.decide`.
    private func handOffToUpscaler(file: URL, missing: String, controlID: String, anchor: CGRect?) {
        let handoff = UpscalerHandoff.decide(
            upscalerInstalled: suiteLauncher.isInstalled(bundleId: UpscalerApps.upscalerBundleId),
            portalInstalled: suiteLauncher.isInstalled(bundleId: UpscalerApps.portalBundleId))
        switch handoff {
        case .openInUpscaler:
            guard FileManager.default.fileExists(atPath: file.path) else { showToast(missing); return }
            suiteLauncher.open(file: file, inAppWithBundleId: UpscalerApps.upscalerBundleId)
        case .offerPortal, .offerDownload:
            showModelMenu = false
            showSettingsPopover = false
            showQueuePopover = false
            showStylePopover = false
            upscalerOffer = UpscalerOffer(handoff: handoff, controlID: controlID, anchor: anchor)
        }
    }

    public func closeUpscalerOffer() { upscalerOffer = nil }

    /// The popover's primary button: opens Quantum Portal or Quantum Upscaler's download page, and closes the popover.
    public func confirmUpscalerOffer() {
        guard let offer = upscalerOffer else { return }
        upscalerOffer = nil
        switch offer.handoff {
        case .offerPortal: suiteLauncher.openApp(bundleId: UpscalerApps.portalBundleId)
        case .offerDownload: suiteLauncher.openWebPage(SuiteApp.qu.website)
        case .openInUpscaler: break
        }
    }

    // MARK: - Feed, Gallery & Light Table actions

    public func reusePrompt(_ text: String) {
        prompt = text
        showToast("Prompt copied to composer")
    }

    public func reuseSettings(from generation: Generation) {
        if generation.medium == .video {
            reuseVideoSettings(from: generation)
            return
        }
        composerMedium = .image
        let resolvedModel = Catalogue.resolveForHistory(modelID: generation.modelID)
        if resolvedModel.status == .retired {
            showToast(Self.retiredModelToast(resolvedModel), duration: 3.5)
            return
        }
        if resolvedModel.status == .planned {
            showToast("\(resolvedModel.label) is not available yet — choose an available model in the composer", duration: 3.5)
            return
        }

        prompt = generation.prompt
        selectedModelID = resolvedModel.id
        if resolvedModel.family == .anima {
            let restoredVariant = generation.params.variant
                ?? (generation.modelID == "anima-turbo" ? "turbo" : "aesthetic")
            animaVariant = restoredVariant
        } else if resolvedModel.family == .fibo2 {
            let restoredVariant = generation.params.variant
                ?? ((generation.modelID == "fibo-2-turbo" || generation.modelID == "fibo2-edit-turbo") ? "turbo" : "dev")
            fibo2Variant = restoredVariant
        }
        syncComposerDefaults(for: resolvedModel.id)
        if let s = generation.params.sampler { sampler = s }
        if let p = generation.params.preset { preset = p }
        if let g = generation.params.guidance { guidance = g }
        if resolvedModel.capabilities.supportsNegativePrompt {
            negativePrompt = generation.negativePrompt ?? ""
        }
        let restoredEnhance = generation.params.enhance
            ?? (generation.rewrittenPrompt != nil || generation.rewriteError != nil)
        composerEnhance = restoredEnhance
        // Styles come back with the settings (the prompt does not get their triggers: it is the user's text).
        if resolvedModel.family == .krea2 { composerStyles = styleCatalogue.sanitized(generation.styles) }
        if generation.steps > 0 { steps = generation.steps }
        imageCount = max(1, min(16, generation.n))

        let derived = Self.deriveAspectAndOrientation(
            width: generation.width,
            height: generation.height,
            storedAspect: generation.params.aspect,
            storedOrientation: generation.params.orientation
        )
        aspect = derived.aspect
        orientation = derived.orientation

        let area = Double(generation.width * generation.height)
        if area <= 512 * 512 * 1.3 {
            resolutionMP = 0.25
        } else if area <= 1024 * 1024 * 1.4 {
            resolutionMP = 1.0
        } else if area <= 1920 * 1080 * 1.4 {
            resolutionMP = 2.0
        } else {
            resolutionMP = 4.0
        }

        if generation.isReferenceEdit {
            composerReferenceFilenames = generation.referenceImageFilenames
            clearComposerInitImage()
        } else if generation.isRefinement,
                  resolvedModel.capabilities.supportsImageToImage,
                  let srcFile = generation.refineSourceFilename {
            composerReferenceFilenames = [srcFile]
            composerInitImageFilename = srcFile
            composerInitStrength = generation.params.imageStrength ?? Catalogue.defaultRefineStrength
            composerInitSourceGenerationID = generation.params.sourceGenerationID
        } else {
            clearComposerReferences()
        }
        showToast("Settings loaded into composer")
    }

    public func clearComposerInitImage() {
        composerInitImageFilename = nil
        composerInitStrength = Catalogue.defaultRefineStrength
        composerInitSourceGenerationID = nil
    }

    /// True iff Refine (image-to-image) should be shown for `item`.
    public func canRefine(_ item: ProjectGroupImage) -> Bool {
        guard item.generation.kind != "upscale", item.storedImage.hold == nil else { return false }
        return Catalogue.supportsImageToImage(modelID: item.generation.modelID)
    }

    /// Queues a new image-to-image refinement entry in the same project using `item`'s settings
    /// plus `init` strength 0.4 and a new seed. Opens the install sheet first if the model is not installed.
    @discardableResult
    public func refine(item: ProjectGroupImage) -> Generation? {
        guard canRefine(item) else { return nil }
        let sourceGen = item.generation
        let resolvedModel = Catalogue.resolveForHistory(modelID: sourceGen.modelID)
        if installState(for: resolvedModel) == .notDownloaded {
            openModels(forMissing: resolvedModel)
            return nil
        }

        let promptText = (sourceGen.prompt.isEmpty ? item.root.prompt : sourceGen.prompt)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !promptText.isEmpty else {
            showToast("Cannot refine an image with an empty prompt")
            return nil
        }

        var params = sourceGen.params
        if resolvedModel.family == .anima && params.variant == nil {
            params.variant = (sourceGen.modelID == "anima-turbo") ? "turbo" : "aesthetic"
        }
        params.imageStrength = Catalogue.defaultRefineStrength
        params.sourceGenerationID = sourceGen.id
        params.sourceImageFilename = item.storedImage.filename

        let genID = UUID().uuidString.lowercased()
        let stepsToUse = sourceGen.steps > 0 ? sourceGen.steps : resolvedModel.capabilities.defaultSteps
        let gen = Generation(
            id: genID,
            projectID: sourceGen.projectID,
            groupID: genID,
            prompt: promptText,
            negativePrompt: resolvedModel.capabilities.supportsNegativePrompt ? sourceGen.negativePrompt : nil,
            modelID: resolvedModel.id,
            kind: "img2img",
            n: 1,
            width: item.width,
            height: item.height,
            steps: stepsToUse,
            params: params,
            seeds: [],
            contextImage: item.storedImage.filename,
            createdAt: Date().timeIntervalSince1970,
            styles: sourceGen.styles
        )

        guard contentFilterPreflightAllows(model: resolvedModel) else { return nil }
        do {
            let queued = try queue.enqueue(gen)
            refreshProjects()
            refreshQueue()
            scrollToBottomToken += 1
            if activeTab == .lightTable && sourceGen.projectID == selectedProjectID {
                lightTableHeldFrameID = "pending:\(queued.id):1"
                lightTableZoomed = false
            }
            showToast("Refinement queued")
            return queued
        } catch {
            showToast("Could not enqueue refinement: \(error.localizedDescription)")
            return nil
        }
    }

    public func revealRefinedSource(filename: String) {
        let hasFrame = lightTableFrames.contains { frame in
            if case .image(let img) = frame {
                return img.storedImage.filename == filename
            }
            return false
        }
        if hasFrame {
            openLightTable(filename: filename)
        } else if FileManager.default.fileExists(atPath: paths.imageURL(filename).path) {
            showInFinder(filename: filename)
        } else {
            showToast("Source image not found")
        }
    }

    public static func deriveAspectAndOrientation(
        width: Int,
        height: Int,
        storedAspect: String?,
        storedOrientation: String?
    ) -> (aspect: String, orientation: ComposerOrientation) {
        if let saved = storedAspect, Self.aspectOptions.contains(saved) {
            let orient = storedOrientation.flatMap { ComposerOrientation(rawValue: $0) }
                ?? (width < height ? .portrait : .landscape)
            return (saved, orient)
        }
        let orient: ComposerOrientation = width < height ? .portrait : .landscape
        let longSide = Double(max(1, max(width, height)))
        let shortSide = Double(max(1, min(width, height)))
        let landscapeRatio = longSide / shortSide
        let numericAspects = ["1:1", "4:3", "3:2", "16:9", "21:9"]
        let best = numericAspects.min(by: {
            abs(Self.aspectRatio($0) - landscapeRatio) < abs(Self.aspectRatio($1) - landscapeRatio)
        }) ?? "1:1"
        return (best, orient)
    }

    @discardableResult
    public func vary(from generation: Generation, rootPrompt: String? = nil) -> Generation? {
        let resolvedModel = Catalogue.resolveForHistory(modelID: generation.modelID)
        if resolvedModel.status == .retired {
            showToast(Self.retiredModelToast(resolvedModel), duration: 3.5)
            return nil
        }
        if resolvedModel.status == .planned {
            showToast("\(resolvedModel.label) is not available yet — choose an available model in the composer", duration: 3.5)
            return nil
        }
        if installState(for: resolvedModel) == .notDownloaded {
            showToast("\(resolvedModel.label) is not downloaded yet", duration: 3.0)
            return nil
        }

        let promptText = (rootPrompt ?? generation.prompt).trimmingCharacters(in: .whitespacesAndNewlines)
        guard !promptText.isEmpty else {
            showToast("Cannot vary an image with an empty prompt")
            return nil
        }

        let genID = UUID().uuidString.lowercased()
        let stepsToUse = generation.steps > 0 ? generation.steps : resolvedModel.capabilities.defaultSteps
        let gen = Generation(
            id: genID,
            projectID: generation.projectID,
            groupID: generation.groupID,
            prompt: promptText,
            modelID: resolvedModel.id,
            kind: "txt2img",
            n: 1,
            width: generation.width,
            height: generation.height,
            steps: stepsToUse,
            params: generation.params,
            seeds: [],
            createdAt: Date().timeIntervalSince1970,
            styles: generation.styles
        )

        guard contentFilterPreflightAllows(model: resolvedModel) else { return nil }
        do {
            let queued = try queue.enqueue(gen)
            refreshProjects()
            refreshQueue()
            if activeTab == .lightTable && generation.projectID == selectedProjectID {
                lightTableHeldFrameID = "pending:\(queued.id):1"
                lightTableZoomed = false
            }
            showToast("Variation queued")
            return queued
        } catch {
            showToast("Could not enqueue variation: \(error.localizedDescription)")
            return nil
        }
    }

    public func showInFinder(filename: String) {
        guard !store.held.hasImage(filename: filename) else { return }
        let url = paths.imageURL(filename)
        if FileManager.default.fileExists(atPath: url.path) {
            NSWorkspace.shared.activateFileViewerSelecting([url])
        } else {
            showToast("Image file not found on disk")
        }
    }

    public func copyImageToClipboard(filename: String) {
        guard !store.held.hasImage(filename: filename) else { return }
        let url = paths.imageURL(filename)
        guard let nsImg = ImageCache.fullImage(for: filename, paths: paths)
            ?? ImageCache.thumbnail(for: filename, paths: paths)
        else {
            showToast("Could not load image to copy")
            return
        }
        let pb = NSPasteboard.general
        pb.clearContents()
        pb.writeObjects([nsImg, url as NSURL])
        showToast("Image copied")
    }

    public func confirmDeleteImage(_ item: ProjectGroupImage) {
        imagePendingDelete = item
    }

    public func performDeleteImage(_ item: ProjectGroupImage) {
        imagePendingDelete = nil
        let filename = item.storedImage.filename
        let framesBefore = lightTableFrames
        let oldIdx = framesBefore.firstIndex(where: { $0.id == filename })

        _ = try? store.deleteImage(filename: filename)
        refreshProjects()
        refreshQueue()

        if lightTableHeldFrameID == filename {
            let framesAfter = lightTableFrames
            if let oldIdx, !framesAfter.isEmpty {
                let nextIdx = min(oldIdx, framesAfter.count - 1)
                lightTableHeldFrameID = framesAfter[nextIdx].id
            } else {
                lightTableHeldFrameID = nil
            }
            lightTableZoomed = false
        }
        showToast("Image deleted")
    }

    // MARK: - Content filter (ADR 0008)

    /// "Show anyway" on an image: it moves into the library (file, thumbnail, row) and is shown like any output.
    public func revealHeld(image item: ProjectGroupImage) {
        do {
            _ = try store.revealImage(generationID: item.storedImage.generationID, position: item.storedImage.position)
            refreshProjects()
            refreshQueue()
            showToast("Image shown and saved")
        } catch {
            showToast(error.localizedDescription, duration: 3.5)
        }
    }

    /// "Show anyway" on a clip.
    func revealHeld(clip item: ProjectGroupClip) {
        do {
            _ = try store.revealClip(generationID: item.storedClip.generationID, position: item.storedClip.position)
            refreshProjects()
            refreshQueue()
            showToast("Clip shown and saved")
        } catch {
            showToast(error.localizedDescription, duration: 3.5)
        }
    }

    /// "Retry check": asks the filter again about every hidden output it could not judge.
    public func retryContentFilterCheck() {
        Task { @MainActor in
            let r = await queue.recheckHeld()
            refreshProjects()
            refreshQueue()
            if r.notInstalled { showToast("The content filter is not installed", duration: 3.5) }
            else if let e = r.engineError, r.checked == 0 { showToast("The content filter could not check: \(e)", duration: 4) }
            else if r.checked > 0 { showToast(r.passed > 0 ? "Checked: \(r.passed) shown" : "Checked") }
        }
    }

    /// Re-checks hidden outputs the moment the filter's model shows up as installed (an Install from the tile, the Models sheet).
    func watchContentFilterInstall() {
        withObservationTracking {
            _ = modelSource.installedVariant(for: .contentFilter)
        } onChange: { [weak self] in
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.contentFilterRowChanged()
                self.watchContentFilterInstall()
            }
        }
    }

    private func contentFilterRowChanged() {
        guard modelSource.isInstalled(.contentFilter), !store.uncheckedHeld().isEmpty else { return }
        retryContentFilterCheck()
    }

    /// Pre-flight (QIS-16): false, with the sentence and the Models sheet on the filter, when `model` requires the content filter and
    /// the filter is not installed. Called before every enqueue; nothing is queued when it returns false.
    func contentFilterPreflightAllows(model: ModelEntry) -> Bool {
        let decision = FilterPreflight.decide(
            modelID: model.id, family: model.family, filter: modelSource.availability(of: .contentFilter),
            bypass: queue.contentFilterBypass)
        guard decision == .installFilterFirst else { return true }
        showToast(FilterPreflight.sentence, duration: 4)
        installContentFilter()
        return false
    }

    /// The same check for jobs already waiting (a restored queue): true when none of them is blocked.
    func queuedJobsPassContentFilterPreflight() -> Bool {
        let queued = (try? store.listQueuedGenerations()) ?? []
        for gen in queued {
            let model = Catalogue.resolveForHistory(modelID: gen.modelID)
            if !contentFilterPreflightAllows(model: model) { return false }
        }
        return true
    }

    /// The tile's "Install" for a missing filter: the Models sheet on `content-filter-freepik`.
    public func installContentFilter() {
        openModels(focus: focus(for: .contentFilter, requestedBy: "The content filter"))
    }

    /// Settings → Content filter. Saved at once, so a job that starts next reads it.
    public var contentFilterEnabled: Bool {
        get { settings.contentFilterEnabled }
        set { settings.contentFilterEnabled = newValue; saveSettings() }
    }

    private static func aspectRatio(_ text: String) -> Double {
        let p = text.split(separator: ":").compactMap { Double($0) }
        guard p.count == 2, p[1] > 0 else { return 1.0 }
        return p[0] / p[1]
    }

    func deleteGroup(_ group: GenerationGroup) {
        for gen in group.generations {
            if gen.status.isActive {
                try? queue.cancel(id: gen.id)
            }
            _ = try? store.deleteGeneration(id: gen.id)
        }
        refreshProjects()
        refreshQueue()
    }

    public func cancelGeneration(id: String) {
        try? queue.cancel(id: id)
        refreshQueue()
        refreshProjects()
    }

    func moveQueuedJobUp(id: String) {
        _ = try? store.moveQueuedGenerationUp(id: id)
        refreshQueue()
    }

    public func togglePause() {
        do {
            if queuePaused {
                // A restored queue starts here: a waiting job whose model needs a missing filter keeps the queue paused.
                guard queuedJobsPassContentFilterPreflight() else { return }
                try queue.resume()
            } else {
                try queue.pause()
            }
            queuePaused = queue.isPaused
        } catch {
            showToast("Queue error: \(error.localizedDescription)")
        }
    }

    // MARK: - Models (the shared store and its sheet)

    /// The store models a composer action needs for `model` (Fibo 2: the dev or the edit-turbo model of the current variant).
    func modelNeed(for model: ModelEntry) -> ModelNeed? {
        let variant: String? = model.family == .fibo2 ? fibo2Variant : nil
        return ModelNeed.generation(model, variant: variant)
    }

    /// Opens the Models sheet. `focus` names the row a composer action needs, and why (the sheet's reason banner).
    public func openModels(focus: ModelsFocus? = nil) {
        models.focus = focus
        if let focus { models.applyFocus(focus) }
        showModels = true
        Task { await modelSource.refreshCatalogue() }
    }

    public func closeModels() {
        showModels = false
        models.focus = nil
    }

    /// "<Family> needs <model>." for a model the sheet should offer.
    private func focus(for need: ModelNeed, requestedBy label: String) -> ModelsFocus {
        let rowTitle = modelSource.row(for: need)?.title ?? need.title
        return ModelsFocus(target: need.focusTarget, reason: "\(label) needs \(rowTitle).")
    }

    /// Opens the Models sheet on the model `model` is missing.
    public func openModels(forMissing model: ModelEntry) {
        guard let need = modelNeed(for: model) else { openModels(); return }
        openModels(focus: focus(for: need, requestedBy: model.label))
    }

    /// Opens the Models sheet on the Stylus rewriter (Enhance).
    public func openModelsForRewriter(requestedBy label: String = "Enhance") {
        openModels(focus: focus(for: .rewriter, requestedBy: label))
    }

    public var rewriterInstalled: Bool {
        (customRewriterEnabled && !(customRewriterFolder ?? "").isEmpty) || modelSource.isInstalled(.rewriter)
    }

    /// Picks the custom rewriter folder (Settings → "Use custom rewriter"); the chosen folder is remembered.
    public func chooseCustomRewriterFolder() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = false
        panel.prompt = "Choose"
        panel.message = "Choose an MLX model folder for the Enhance rewriter"
        if panel.runModal() == .OK, let url = panel.url {
            customRewriterFolder = url.path
        }
    }

    /// Forgets the custom rewriter folder (the toggle keeps its state).
    public func clearCustomRewriterFolder() {
        customRewriterFolder = nil
    }

    /// The custom rewriter folder's validation error for the Settings UI; nil when it is off, unset or usable.
    public var customRewriterFolderError: String? {
        guard customRewriterEnabled, let path = customRewriterFolder, !path.isEmpty else { return nil }
        do {
            _ = try CustomRewriterFolder.engineWeights(folder: URL(fileURLWithPath: path))
            return nil
        } catch {
            return error.localizedDescription
        }
    }

    /// The download in progress, for the status bar (shown while the sheet is closed).
    var activeDownload: (row: ModelRow, progress: DownloadProgress)? {
        for row in models.rows {
            if case .downloading(let p)? = models.activities[row.id] { return (row, p) }
        }
        return nil
    }

    /// Free space on the store's volume, in GB (status bar).
    var freeDiskGB: Int { Int(models.effectiveFreeBytes / 1_000_000_000) }

    /// Queued or running jobs that read any of the store models (the remove dialog says how many will ask again).
    func queuedJobCount(readingStoreModels ids: [String]) -> Int {
        activeGenerations.filter { gen in
            if gen.kind == "upscale" { return false }
            guard let model = Catalogue.model(id: gen.modelID) ?? VideoCatalogue.model(id: gen.modelID),
                  let need = ModelNeed.generation(model, variant: gen.params.variant) else { return false }
            return !Set(need.modelIds).isDisjoint(with: ids)
        }.count
    }

    // MARK: - Settings & Import

    func saveSettings() {
        do {
            try settings.save(to: paths.settingsURL)
            refreshWeightsAndDisk()
        } catch {
            showToast("Failed to save settings: \(error.localizedDescription)")
        }
    }

    func runQDSImport(from directory: URL? = nil) {
        let src = directory ?? Self.defaultQDSPlaygroundDirectory()
        lastImportError = nil
        do {
            let report = try Importer.importFromQDS(sourceDirectory: src, into: store)
            if report.isNoOp {
                lastImportReport = "Already up to date (\(report.projectsSkipped) projects, \(report.generationsSkipped) prompts, \(report.imagesSkipped) images already present)."
            } else {
                lastImportReport = "Imported \(report.projectsImported) projects, \(report.generationsImported) prompts, \(report.imagesImported) images (\(report.filesCopied) files copied)."
            }
            refreshAll()
            if selectedProjectID == nil, let first = projects.first {
                selectedProjectID = first.id
                loadSelectedProjectFeed()
            }
            showToast(Self.formatImportToast(report), duration: 4.0)
        } catch {
            lastImportError = error.localizedDescription
        }
    }

    // MARK: - Toast & Formatting

    private static let createdDateFormatter: DateFormatter = {
        let df = DateFormatter()
        df.dateFormat = "yyyy-MM-dd HH:mm"
        return df
    }()

    static func formatTimestamp(_ timestamp: Double) -> String {
        createdDateFormatter.string(from: Date(timeIntervalSince1970: timestamp))
    }

    func showToast(_ message: String, duration: Double = 2.0) {
        toast = message
        toastTask?.cancel()
        toastTask = Task { [weak self] in
            try? await Task.sleep(nanoseconds: UInt64(duration * 1_000_000_000))
            if !Task.isCancelled {
                self?.toast = nil
            }
        }
    }

    static func formatDuration(_ seconds: Double) -> String {
        let s = max(0, Int(seconds.rounded()))
        if s >= 60 {
            return "\(s / 60) min \(String(format: "%02d", s % 60))"
        }
        return "\(s) s"
    }

    static func formatAge(since timestamp: Double, now: Double = Date().timeIntervalSince1970) -> String {
        let days = (now - timestamp) / 86400.0
        if days < 1 {
            return "today"
        }
        return "\(Int(days.rounded())) d ago"
    }
}
