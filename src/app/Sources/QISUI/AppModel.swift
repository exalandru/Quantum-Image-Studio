import AppKit
import Foundation
import QISCore
import SwiftUI

/// Small in-memory thumbnail cache for project covers and feed tiles.
@MainActor
enum ImageCache {
    private static var thumbs: [String: NSImage] = [:]
    private static var full: [String: NSImage] = [:]

    static func thumbnail(for filename: String, paths: Paths) -> NSImage? {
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
        load(url: paths.imageURL(filename), into: &full, limit: 16)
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
    public let downloader: WeightsDownloader
    /// The Hugging Face access token's home (Keychain by default). Shared with every downloader this model creates.
    public let tokens: TokenStore
    public let installer: ModelInstaller
    public let rewriterInstaller: RewriterInstaller

    // Persisted settings
    public var settings: QISCore.Settings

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
    var weightsByModelID: [String: ResolvedWeights] = [:]
    public var sourceCachePresentByModelID: [String: Bool] = [:]
    public var upscalerInstalledByID: [String: Bool] = [:]
    public var upscalerInstalledBytesByID: [String: Int64] = [:]
    public var upscalerInstallProgressByID: [String: Double] = [:]
    public var upscalerInstallErrorByID: [String: String] = [:]
    private var upscalerInstallTasks: [String: Task<Void, Never>] = [:]
    private var upscalerDownloaders: [String: any WeightsDownloading] = [:]
    public var upscalerDownloaderFactory: () -> any WeightsDownloading = { WeightsDownloader() }
    public var upscalerPendingRemove: (entry: UpscalerEntry, bytes: Int64)?
    public var rewriterInstalled: Bool = false
    public var rewriterInstalledBytes: Int64 = 0
    var freeDiskGB: Int = 0

    // Download & install state
    public var installSheetModel: ModelEntry?
    public var installSheetReplacingBits: Int?
    public var installProgress: InstallProgress?
    public var installError: String?

    // Hugging Face access (licence-gated models)
    /// Whether the token store holds a token (refreshed by `refreshTokenState()`, never read per render).
    public private(set) var tokenIsSet: Bool = false
    /// What the last probe said about the saved token (Settings tag): `.unchecked` until a probe ran.
    public var tokenAccess: AccessState = .unchecked
    /// The Settings field's draft while the user changes the token (`nil`: not editing).
    public var tokenDraft: String? = nil
    /// Install sheet: result of the last access probe of the sheet's model.
    public var accessState: AccessState = .unchecked
    /// Install sheet: the gate (repository) the last non-ok probe stopped at.
    public var accessGate: Gate?
    /// Install sheet: the token field's content.
    public var tokenField: String = ""
    /// Install sheet: outline the token field (an install was attempted without a token).
    public var tokenOutlined: Bool = false
    /// Where `HFAccess` probes (tests point this at a stub) and with which session configuration.
    public var accessBaseURL: URL = URL(string: "https://huggingface.co")!
    public var accessSessionConfiguration: URLSessionConfiguration = .ephemeral
    private var installTask: Task<Void, Never>?
    var modelPendingRemove: (model: ModelEntry, bits: Int, bytes: Int64)?
    public var originalWeightsPendingDelete: (model: ModelEntry, plan: OriginalWeightsPlan)?

    // Rewriter component install & removal state
    public enum RewriterPendingAction: Equatable {
        case enableEnhance
        case submitIdeogramGenerate
    }
    public var showRewriterInstallSheet: Bool = false
    public var rewriterInstallProgress: RewriterInstallProgress?
    public var rewriterInstallError: String?
    private var rewriterInstallTask: Task<Void, Never>?
    private var rewriterPendingAction: RewriterPendingAction?
    var confirmRemoveRewriterAlert: Bool = false

    // Composer state
    public var prompt: String = "" {
        didSet {
            if promptError && !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                promptError = false
                generateErrorLabel = nil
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
    public var forceExpandEnhancedPromptGroupID: String? = nil
    public var forceOpenRowMenuModelID: String? = nil
    var promptError: Bool = false
    var generateErrorLabel: String?
    public var selectedModelID: String = "krea-2-turbo"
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
    public var preset: String = "V4_DEFAULT_20"
    public var animaVariant: String = "aesthetic"
    public var fibo2Variant: String = "dev"
    public var seedRandom: Bool = true
    public var seedText: String = ""
    public var imageCount: Int = 1
    public var composerEnhance: Bool = false {
        didSet { persistComposerSettings() }
    }
    private var suppressComposerPersistence: Bool = true

    // Popovers & overlays
    public var showModelMenu: Bool = false
    public var showSettingsPopover: Bool = false
    public var showQueuePopover: Bool = false
    public var upscaleTarget: ProjectGroupImage? = nil
    public var upscaleAnchor: CGRect? = nil
    public var upscaleScale: Int = 4
    public var upscaleModel: UpscalerID = .photo
    public var toast: String?
    private var toastTask: Task<Void, Never>?
    private var errorLabelTask: Task<Void, Never>?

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

    public init(paths: Paths = Paths.standard(), tokens: TokenStore = KeychainTokenStore(), downloader: WeightsDownloader? = nil) {
        self.paths = paths
        self.tokens = tokens
        self.upscalerDownloaderFactory = { WeightsDownloader(tokenStore: tokens) }
        let loadedSettings = (try? QISCore.Settings.load(from: paths.settingsURL)) ?? QISCore.Settings()
        self.settings = loadedSettings
        self.sidebarWidth = CGFloat(QISCore.Settings.clampedSidebarWidth(
            loadedSettings.sidebarWidth ?? QISCore.Settings.defaultSidebarWidth
        ))

        do {
            self.store = try Store(paths: paths)
        } catch {
            fatalError("Failed to open QIS store at \(paths.databaseURL.path): \(error)")
        }

        let engineURL = Self.resolveEngineURL()
        var engineConfig = EngineHost.Config(
            executable: engineURL,
            logURL: paths.engineLogURL,
            idleSeconds: Double(loadedSettings.engineIdleSeconds)
        )
        engineConfig.idleCheckInterval = 5.0
        self.engine = EngineHost(config: engineConfig)
        self.queue = GenerationQueue(store: store, engine: engine, paths: paths)
        let sharedDownloader = downloader ?? WeightsDownloader(tokenStore: tokens)
        self.downloader = sharedDownloader
        self.installer = ModelInstaller(engine: engine, downloader: sharedDownloader)
        self.rewriterInstaller = RewriterInstaller(downloader: WeightsDownloader(tokenStore: tokens))
        self.queuePaused = queue.isPaused

        let settingsURL = paths.settingsURL
        self.engine.idleSecondsProvider = {
            let s = (try? QISCore.Settings.load(from: settingsURL)) ?? QISCore.Settings()
            return Double(s.engineIdleSeconds)
        }

        self.engine.onStop = { [weak self] _ in
            Task { @MainActor in
                self?.syncEngineState()
            }
        }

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

        // Mark interrupted generations before starting the queue.
        _ = try? queue.start(markInterrupted: true)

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
        self.suppressComposerPersistence = false

        syncComposerDefaults(for: selectedModelID)
        refreshAll()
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

    public func shutdownOnQuit() {
        installTask?.cancel()
        installer.cancel()
        rewriterInstallTask?.cancel()
        rewriterInstaller.cancel()
        for task in upscalerInstallTasks.values {
            task.cancel()
        }
        upscalerInstallTasks.removeAll()
        for dl in upscalerDownloaders.values {
            dl.cancel()
        }
        upscalerDownloaders.removeAll()
        downloader.cancel()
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

    public func refreshWeightsAndDisk() {
        var map: [String: ResolvedWeights] = [:]
        var cacheMap: [String: Bool] = [:]
        for model in Catalogue.models where model.status != .retired {
            map[model.id] = WeightsResolver.resolve(model: model, settings: settings)
            cacheMap[model.id] = SourceCacheCleaner.hasOriginalWeights(for: model, settings: settings)
        }
        weightsByModelID = map
        sourceCachePresentByModelID = cacheMap
        var upMap: [String: Bool] = [:]
        var upBytesMap: [String: Int64] = [:]
        for upscaler in Upscalers.all {
            let installed = Upscalers.isInstalled(upscaler, in: settings.modelsDirectoryURL)
            upMap[upscaler.id] = installed
            upBytesMap[upscaler.id] = installed ? Upscalers.installedSizeBytes(upscaler, in: settings.modelsDirectoryURL) : 0
        }
        upscalerInstalledByID = upMap
        upscalerInstalledBytesByID = upBytesMap
        rewriterInstalled = Rewriter.isInstalled(in: settings.modelsDirectoryURL)
        rewriterInstalledBytes = rewriterInstalled ? Rewriter.installedSizeBytes(in: settings.modelsDirectoryURL) : 0
        freeDiskGB = Int(SystemHardware.freeDiskBytes(at: settings.modelsDirectoryURL) / 1_000_000_000)
    }

    private static func freeDiskSpaceGB(at url: URL) -> Int {
        let target = FileManager.default.fileExists(atPath: url.path) ? url : url.deletingLastPathComponent()
        guard let values = try? target.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]),
              let bytes = values.volumeAvailableCapacityForImportantUsage
        else {
            return 0
        }
        return Int(bytes / 1_000_000_000)
    }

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
                loadedModelID = Catalogue.models.first(where: { $0.family.rawValue == fam && $0.status == .available })?.id
            }
            return
        }

        if engine.isRunning {
            let fam = engine.loadedFamily
            let model = fam.flatMap { f in Catalogue.models.first(where: { $0.family.rawValue == f && $0.status == .available }) }
            loadedModelID = model?.id
            engineState = .ready(modelLabel: model?.label)
        } else {
            loadedModelID = nil
            engineState = .stopped
        }
    }

    // MARK: - Queue Callbacks

    private func handleProgress(_ prog: QueueProgress?) {
        progress = prog
        syncEngineState()
    }

    private func handleGenerationUpdate(_ gen: Generation) {
        refreshProjects()
        refreshQueue()
        if gen.kind == "upscale" {
            refreshWeightsAndDisk()
        }
        syncEngineState()
        if gen.projectID == selectedProjectID {
            scrollToBottomToken += 1
            // If the user is viewing a pending frame for this generation in the Light Table
            // and a new image just landed, switch to the newly arrived image immediately.
            if let held = lightTableHeldFrameID,
               held.hasPrefix("pending:\(gen.id):"),
               let latest = gen.images.last {
                lightTableHeldFrameID = latest.filename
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
            return
        }
        groups = (try? store.listGenerationGroups(projectID: id)) ?? []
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
        ProjectGroups.galleryTiles(from: projectGroups, newestFirst: true)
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
        case needsUpdate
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
        if let resolved = weightsByModelID[model.id] {
            if resolved.allFilesPresent {
                return .onDisk
            }
            if resolved.needsUpdate {
                return .needsUpdate
            }
        }
        return .notDownloaded
    }

    func installedBits(for model: ModelEntry) -> Int? {
        weightsByModelID[model.id]?.installedBits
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
        case .ideogram4:
            parts.append("presets 12 / 20 / 48 steps")
            if let maxD = model.capabilities.sizeRules.maxDimension {
                parts.append("max \(maxD) px")
            }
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
        try? settings.save(to: paths.settingsURL)
    }

    public var isEnhanceLockedForSelectedModel: Bool {
        selectedModel.family == .ideogram4
    }

    public var isEnhanceEffectiveOn: Bool {
        isEnhanceLockedForSelectedModel || composerEnhance
    }

    public var enhanceToggleTooltip: String {
        if isEnhanceLockedForSelectedModel {
            return "Ideogram 4 needs a structured caption — Enhance writes it"
        }
        return "Enhance the prompt with the local rewriter before generating"
    }

    public func toggleEnhance() {
        if isEnhanceLockedForSelectedModel {
            return
        }
        if composerEnhance {
            composerEnhance = false
        } else {
            refreshWeightsAndDisk()
            if !rewriterInstalled {
                openRewriterInstallSheet(pendingAction: .enableEnhance)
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
        preset = model.capabilities.defaultPreset ?? "V4_DEFAULT_20"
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
        case .ideogram4:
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

    func presetDisplayName(_ raw: String) -> String {
        switch raw {
        case "V4_TURBO_12": return "Turbo (12)"
        case "V4_DEFAULT_20": return "Default (20)"
        case "V4_QUALITY_48": return "Quality (48)"
        default: return raw
        }
    }

    public var effectiveStepsForSelectedModel: Int {
        switch selectedModel.family {
        case .ideogram4:
            switch preset {
            case "V4_TURBO_12": return 12
            case "V4_QUALITY_48": return 48
            default: return 20
            }
        case .h3image:
            return selectedModel.capabilities.defaultSteps
        default:
            return steps
        }
    }

    public var contextRowHint: String {
        Catalogue.referenceImageHint(for: selectedModel, count: composerReferenceFilenames.count)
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
            guard let nsImg = NSImage(contentsOf: url),
                  let filename = saveImageToLibraryAsPNG(nsImg) else {
                continue
            }
            composerReferenceFilenames.append(filename)
            added.append(filename)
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

    public var generateButtonTitle: String {
        if let err = generateErrorLabel {
            return err
        }
        let state = installState(for: selectedModel)
        if state == .needsUpdate {
            if installProgress?.modelID == selectedModel.id {
                return "Updating…"
            }
            return "Update \(selectedModel.label)…"
        }
        if state == .notDownloaded {
            if installProgress?.modelID == selectedModel.id {
                return "Installing…"
            }
            return "Download \(selectedModel.label)…"
        }
        if !composerReferenceFilenames.isEmpty {
            switch Catalogue.referenceImageBehavior(for: selectedModel) {
            case .edit(let maxImages) where composerReferenceFilenames.count > maxImages:
                return "Max \(maxImages) reference images"
            case .unsupported:
                return "Ignores reference images"
            default:
                break
            }
        }
        return "Generate"
    }

    func adjustImageCount(_ delta: Int) {
        imageCount = max(1, min(16, imageCount + delta))
    }

    public func submitGenerate() {
        let model = selectedModel
        let state = installState(for: model)
        if state == .needsUpdate {
            openInstallSheet(for: model, replacingBits: installedBits(for: model))
            return
        }
        if state == .notDownloaded {
            openInstallSheet(for: model)
            return
        }

        let behavior = Catalogue.referenceImageBehavior(for: model)
        if case .edit(let maxImages) = behavior, composerReferenceFilenames.count > maxImages {
            generateErrorLabel = "Max \(maxImages) reference images"
            errorLabelTask?.cancel()
            errorLabelTask = Task { [weak self] in
                try? await Task.sleep(nanoseconds: 1_800_000_000)
                if !Task.isCancelled {
                    self?.generateErrorLabel = nil
                }
            }
            return
        }

        let trimmed = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty {
            promptError = true
            generateErrorLabel = "Write a prompt first"
            errorLabelTask?.cancel()
            errorLabelTask = Task { [weak self] in
                try? await Task.sleep(nanoseconds: 1_800_000_000)
                if !Task.isCancelled {
                    self?.generateErrorLabel = nil
                }
            }
            return
        }

        promptError = false
        generateErrorLabel = nil

        // If Enhance is needed (explicitly on, or required for non-JSON Ideogram 4 prompt),
        // prompt to install the rewriter component first if it is not yet on disk.
        let ideogramNeedsRewrite = model.family == .ideogram4 && !IdeogramCaptionHelper.isValidCaptionJSON(trimmed)
        let wantsEnhance = ideogramNeedsRewrite || (model.family != .ideogram4 && composerEnhance)
        if wantsEnhance {
            refreshWeightsAndDisk()
            if !rewriterInstalled {
                openRewriterInstallSheet(pendingAction: ideogramNeedsRewrite ? .submitIdeogramGenerate : .enableEnhance)
                return
            }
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
        case .ideogram4:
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
            createdAt: Date().timeIntervalSince1970
        )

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

    // MARK: - Upscale popover & submission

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

    public func upscaleBadgeText(for generation: Generation) -> String? {
        guard generation.kind == "upscale" else { return nil }
        let scale = generation.params.upscaleScale ?? 4
        let modelID = generation.params.upscaleModel ?? generation.modelID
        return Upscalers.tagLabel(scale: scale, modelID: modelID)
    }

    public func upscaleValidationError(for item: ProjectGroupImage) -> String? {
        Upscalers.validateInputSize(width: item.width, height: item.height)
    }

    public func openUpscalePopover(for item: ProjectGroupImage, anchor: CGRect? = nil) {
        showModelMenu = false
        showSettingsPopover = false
        showQueuePopover = false
        refreshWeightsAndDisk()
        let srcGen = sourceGeneration(for: item)
        upscaleModel = Upscalers.initialModel(
            forSourceModelID: srcGen.modelID,
            rememberedByKind: settings.upscaleModelByKind
        )
        if let savedScale = settings.upscaleScale, Upscalers.supportedScales.contains(savedScale) {
            upscaleScale = savedScale
        } else {
            upscaleScale = 4
        }
        upscaleTarget = item
        upscaleAnchor = anchor
    }

    public func closeUpscalePopover() {
        upscaleTarget = nil
        upscaleAnchor = nil
    }

    public func setUpscaleModel(_ model: UpscalerID) {
        upscaleModel = model
        if let target = upscaleTarget {
            let srcGen = sourceGeneration(for: target)
            let kind = Upscalers.sourceKind(forSourceModelID: srcGen.modelID)
            settings.upscaleModelByKind[kind] = model.rawValue
            try? settings.save(to: paths.settingsURL)
        }
    }

    public func setUpscaleScale(_ scale: Int) {
        guard Upscalers.supportedScales.contains(scale) else { return }
        upscaleScale = scale
        settings.upscaleScale = scale
        try? settings.save(to: paths.settingsURL)
    }

    @discardableResult
    public func submitUpscale(
        for item: ProjectGroupImage,
        scale: Int,
        model: UpscalerID
    ) -> Generation? {
        if let err = Upscalers.validateInputSize(width: item.width, height: item.height) {
            showToast(err, duration: 4.0)
            return nil
        }

        let srcGen = sourceGeneration(for: item)
        let sourceKind = Upscalers.sourceKind(forSourceModelID: srcGen.modelID)
        settings.upscaleModelByKind[sourceKind] = model.rawValue
        settings.upscaleScale = scale
        try? settings.save(to: paths.settingsURL)

        closeUpscalePopover()

        let entry = Upscalers.entry(for: model)
        let genID = UUID().uuidString.lowercased()
        let params = GenerationParams(
            upscaleScale: scale,
            upscaleModel: model.rawValue,
            sourceGenerationID: srcGen.id,
            sourceImageFilename: item.storedImage.filename
        )
        let gen = Generation(
            id: genID,
            projectID: item.generation.projectID,
            groupID: item.root.groupID,
            prompt: item.root.prompt,
            modelID: entry.qdsKey,
            kind: "upscale",
            n: 1,
            width: item.width * scale,
            height: item.height * scale,
            steps: 0,
            params: params,
            seeds: [item.storedImage.seed],
            contextImage: item.storedImage.filename,
            createdAt: Date().timeIntervalSince1970
        )

        do {
            let queued = try queue.enqueue(gen)
            refreshProjects()
            refreshQueue()
            if activeTab == .lightTable && item.generation.projectID == selectedProjectID {
                lightTableHeldFrameID = "pending:\(queued.id):1"
                lightTableZoomed = false
            }
            showToast("Upscale ×\(scale) queued")
            return queued
        } catch {
            showToast("Could not enqueue upscale: \(error.localizedDescription)")
            return nil
        }
    }

    // MARK: - Feed, Gallery & Light Table actions

    public func reusePrompt(_ text: String) {
        prompt = text
        showToast("Prompt copied to composer")
    }

    public func reuseSettings(from generation: Generation) {
        let resolvedModel = Catalogue.resolveForHistory(modelID: generation.modelID)
        if resolvedModel.status == .retired {
            showToast("\(resolvedModel.label) is retired — choose an available model in the composer", duration: 3.5)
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
        if resolvedModel.family != .ideogram4 {
            let restoredEnhance = generation.params.enhance
                ?? (generation.rewrittenPrompt != nil || generation.rewriteError != nil)
            composerEnhance = restoredEnhance
        }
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
        guard item.generation.kind != "upscale" else { return false }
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
            openInstallSheet(for: resolvedModel)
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
            createdAt: Date().timeIntervalSince1970
        )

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
            showToast("\(resolvedModel.label) is retired — choose an available model in the composer", duration: 3.5)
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
            createdAt: Date().timeIntervalSince1970
        )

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
        let url = paths.imageURL(filename)
        if FileManager.default.fileExists(atPath: url.path) {
            NSWorkspace.shared.activateFileViewerSelecting([url])
        } else {
            showToast("Image file not found on disk")
        }
    }

    public func copyImageToClipboard(filename: String) {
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
                try queue.resume()
            } else {
                try queue.pause()
            }
            queuePaused = queue.isPaused
        } catch {
            showToast("Queue error: \(error.localizedDescription)")
        }
    }

    // MARK: - Model Installation & Removal

    public func openInstallSheet(for model: ModelEntry, replacingBits: Int? = nil) {
        showModelMenu = false
        showSettingsPopover = false
        showQueuePopover = false
        installError = nil
        resetInstallAccess()
        refreshTokenState()
        installSheetReplacingBits = replacingBits
        installSheetModel = model
    }

    public func closeInstallSheet() {
        installSheetModel = nil
        installSheetReplacingBits = nil
        installError = nil
        resetInstallAccess()
    }

    private func resetInstallAccess() {
        accessState = .unchecked
        accessGate = nil
        tokenField = ""
        tokenOutlined = false
    }

    // MARK: - Hugging Face access token

    /// Re-reads whether the token store holds a token (call when the UI that shows it appears).
    public func refreshTokenState() {
        tokenIsSet = tokens.read().map { !$0.isEmpty } ?? false
    }

    /// Saves a token to the store; an empty (or whitespace-only) one clears it. Returns false when the store refused it.
    @discardableResult
    public func saveToken(_ raw: String) -> Bool {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        var ok = true
        if trimmed.isEmpty {
            tokens.clear()
        } else {
            ok = tokens.write(trimmed)
        }
        refreshTokenState()
        tokenAccess = .unchecked
        if accessState == .noToken || accessState == .tokenInvalid || accessState == .ok { accessState = .unchecked }
        return ok
    }

    /// Install sheet "Check access": saves a typed token, then probes every gate of the sheet's model (nothing is downloaded).
    public func checkAccess() async {
        guard let model = installSheetModel, !model.gates.isEmpty else { return }
        _ = await probeGates(of: model)
    }

    /// Saves the typed token, probes the model's gates in order and records the outcome. True: every gate resolves.
    private func probeGates(of model: ModelEntry) async -> Bool {
        if !tokenField.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            if saveToken(tokenField) { tokenField = "" } else { accessState = .unexpected(status: 0, host: "Keychain"); return false }
        }
        guard let token = downloader.resolveToken() else {
            accessState = .noToken
            accessGate = model.gates.first
            tokenOutlined = true
            return false
        }
        tokenOutlined = false
        accessState = .checking
        accessGate = nil
        let result = await HFAccess.checkAll(
            gates: model.gates, token: token, baseURL: accessBaseURL, sessionConfiguration: accessSessionConfiguration
        )
        accessState = result.state
        accessGate = result.gate
        if result.state == .ok {
            tokenAccess = .ok
        } else if result.state == .tokenInvalid {
            tokenAccess = .tokenInvalid
        }
        return result.state == .ok
    }

    /// Resolves once the running install task (if any) finished; for tests.
    func waitForInstall() async {
        await installTask?.value
    }

    public func hideInstallSheetToBackground() {
        installSheetModel = nil
    }

    public func startInstall(model: ModelEntry, bits: Int, replacingBits: Int? = nil) {
        guard installTask == nil else {
            showToast("Another installation is already running")
            return
        }
        installError = nil
        let currentSettings = settings
        installTask = Task { [weak self] in
            guard let self else { return }
            // Licence-gated models: prove access first. Nothing is downloaded unless every gate resolves.
            if !model.gates.isEmpty {
                guard await self.probeGates(of: model) else {
                    self.installTask = nil
                    return
                }
            }
            do {
                let info = try await installer.install(
                    model: model,
                    bits: bits,
                    settings: currentSettings,
                    replacingBits: replacingBits
                ) { prog in
                    Task { @MainActor in
                        self.installProgress = prog
                    }
                }
                self.installProgress = nil
                self.installTask = nil
                if self.installSheetModel?.id == model.id {
                    self.installSheetModel = nil
                    self.installSheetReplacingBits = nil
                }
                self.refreshWeightsAndDisk()
                self.showToast("\(model.label) (\(info.bits) bits) installed", duration: 3.0)
            } catch ModelInstallError.cancelled {
                self.installProgress = nil
                self.installTask = nil
                self.refreshWeightsAndDisk()
                self.showToast("Installation cancelled")
            } catch {
                self.installProgress = nil
                self.installTask = nil
                self.installError = error.localizedDescription
                self.refreshWeightsAndDisk()
                self.showToast(error.localizedDescription, duration: 4.0)
            }
        }
    }

    public func cancelInstall() {
        installer.cancel()
        installTask?.cancel()
    }

    // MARK: - Rewriter Component Installation & Removal

    public func openRewriterInstallSheet(pendingAction: RewriterPendingAction? = nil) {
        showModelMenu = false
        showSettingsPopover = false
        showQueuePopover = false
        rewriterInstallError = nil
        rewriterPendingAction = pendingAction
        showRewriterInstallSheet = true
    }

    public func closeRewriterInstallSheet() {
        showRewriterInstallSheet = false
        rewriterInstallError = nil
        rewriterPendingAction = nil
    }

    public func startRewriterInstall() {
        guard rewriterInstallTask == nil else {
            showToast("Rewriter installation is already running")
            return
        }
        rewriterInstallError = nil
        let currentSettings = settings
        let pending = rewriterPendingAction
        rewriterInstallTask = Task { [weak self] in
            guard let self else { return }
            do {
                _ = try await rewriterInstaller.install(settings: currentSettings) { prog in
                    Task { @MainActor in
                        self.rewriterInstallProgress = prog
                    }
                }
                self.rewriterInstallProgress = nil
                self.rewriterInstallTask = nil
                self.showRewriterInstallSheet = false
                self.rewriterPendingAction = nil
                self.refreshWeightsAndDisk()
                self.showToast("Gemma 4 E4B installed", duration: 3.0)
                switch pending {
                case .enableEnhance:
                    self.composerEnhance = true
                case .submitIdeogramGenerate:
                    self.submitGenerate()
                case .none:
                    break
                }
            } catch RewriterInstallError.cancelled {
                self.rewriterInstallProgress = nil
                self.rewriterInstallTask = nil
                self.refreshWeightsAndDisk()
                self.showToast("Rewriter installation cancelled")
            } catch {
                self.rewriterInstallProgress = nil
                self.rewriterInstallTask = nil
                self.rewriterInstallError = error.localizedDescription
                self.refreshWeightsAndDisk()
                self.showToast(error.localizedDescription, duration: 4.0)
            }
        }
    }

    public func cancelRewriterInstall() {
        rewriterInstaller.cancel()
        rewriterInstallTask?.cancel()
    }

    public func confirmRemoveRewriter() {
        refreshWeightsAndDisk()
        guard rewriterInstalled else { return }
        confirmRemoveRewriterAlert = true
    }

    public func performRemoveRewriter() {
        confirmRemoveRewriterAlert = false
        Task { @MainActor in
            if engine.isRunning && !engine.isBusy {
                try? await engine.unload()
                syncEngineState()
            }
            let bytesBefore = Rewriter.installedSizeBytes(in: settings.modelsDirectoryURL)
            do {
                try Rewriter.remove(in: settings.modelsDirectoryURL)
                composerEnhance = false
                refreshWeightsAndDisk()
                let gb = String(format: "%.1f GB", Double(bytesBefore) / 1_000_000_000.0)
                showToast("Removed Gemma 4 E4B · \(gb) freed", duration: 3.0)
            } catch {
                showToast("Could not remove Gemma 4 E4B: \(error.localizedDescription)", duration: 4.0)
            }
        }
    }

    public func confirmRemoveModel(_ model: ModelEntry) {
        guard let installed = weightsByModelID[model.id]?.installed else { return }
        showModelMenu = false
        modelPendingRemove = (model: model, bits: installed.bits, bytes: installed.totalBytes)
    }

    public func performRemoveModel(_ item: (model: ModelEntry, bits: Int, bytes: Int64)) {
        modelPendingRemove = nil
        Task { @MainActor in
            if loadedModelID == item.model.id && engine.isRunning {
                try? await engine.unload()
                syncEngineState()
            }
            do {
                let freed = try WeightsResolver.removeInstalled(model: item.model, modelsDirectory: settings.modelsDirectoryURL)
                refreshWeightsAndDisk()
                let gb = String(format: "%.1f GB", Double(freed) / 1_000_000_000.0)
                showToast("Removed \(item.model.label) · \(gb) freed", duration: 3.0)
            } catch {
                showToast("Could not remove \(item.model.label): \(error.localizedDescription)", duration: 4.0)
            }
        }
    }

    // MARK: - Delete Original Weights (Source Cache)

    public func canDeleteOriginalWeights(for model: ModelEntry) -> Bool {
        let isInstalled = weightsByModelID[model.id]?.isInstalled == true
        let hasCache = sourceCachePresentByModelID[model.id] == true
        return SourceCacheCleaner.canShowDeleteMenuItem(isInstalled: isInstalled, hasSourceCacheRepos: hasCache)
    }

    public func confirmDeleteOriginalWeights(_ model: ModelEntry) {
        showModelMenu = false
        guard let cacheURL = settings.sourceCacheDirectoryURL else {
            showToast("No source cache directory configured", duration: 3.0)
            return
        }
        do {
            let plan = try SourceCacheCleaner.planDeletion(for: model, in: cacheURL)
            guard plan.hasReposToDelete else {
                refreshWeightsAndDisk()
                return
            }
            originalWeightsPendingDelete = (model: model, plan: plan)
        } catch {
            showToast(error.localizedDescription, duration: 4.5)
        }
    }

    public func performDeleteOriginalWeights(_ item: (model: ModelEntry, plan: OriginalWeightsPlan)) {
        originalWeightsPendingDelete = nil
        guard let cacheURL = settings.sourceCacheDirectoryURL else { return }
        do {
            let result = try SourceCacheCleaner.deleteOriginalWeights(for: item.model, in: cacheURL)
            refreshWeightsAndDisk()
            let freedText = Self.formatByteSize(result.freedBytes)
            showToast("Deleted original weights for \(item.model.label) · \(freedText) freed", duration: 3.5)
        } catch {
            refreshWeightsAndDisk()
            showToast("Could not delete original weights: \(error.localizedDescription)", duration: 4.5)
        }
    }

    public static func formatByteSize(_ bytes: Int64) -> String {
        if bytes >= 1_000_000_000 {
            return InstallModelSheet.formatGB(bytes)
        }
        if bytes >= 1_000_000 {
            return Upscalers.formatMB(bytes)
        }
        if bytes >= 1_000 {
            return "\(Int((Double(bytes) / 1_000.0).rounded())) KB"
        }
        return "\(bytes) B"
    }

    public static func formatRepoList(_ repoIDs: [String]) -> String {
        switch repoIDs.count {
        case 0: return ""
        case 1: return repoIDs[0]
        case 2: return "\(repoIDs[0]) and \(repoIDs[1])"
        default: return repoIDs.dropLast().joined(separator: ", ") + ", and " + repoIDs.last!
        }
    }

    // MARK: - Upscaler Management (Settings)

    public func upscalerSettingsState(for entry: UpscalerEntry) -> UpscalerSettingsState {
        let installed = upscalerInstalledByID[entry.id] ?? false
        let bytes = upscalerInstalledBytesByID[entry.id] ?? 0
        let rawProgress = upscalerInstallProgressByID[entry.id]
        let isInstalling = rawProgress != nil
        let fraction: Double? = rawProgress.flatMap { $0 >= 0 ? $0 : nil }
        return UpscalerSettingsState(
            entry: entry,
            isInstalled: installed,
            installedBytes: bytes,
            isInstalling: isInstalling,
            progressFraction: fraction
        )
    }

    public func startUpscalerInstall(_ entry: UpscalerEntry) {
        guard upscalerInstallTasks[entry.id] == nil else { return }
        upscalerInstallErrorByID.removeValue(forKey: entry.id)
        upscalerInstallProgressByID[entry.id] = -1.0

        let currentSettings = settings
        let dl = upscalerDownloaderFactory()
        upscalerDownloaders[entry.id] = dl

        upscalerInstallTasks[entry.id] = Task { [weak self] in
            guard let self else { return }
            do {
                _ = try await Upscalers.ensureInstalled(entry, settings: currentSettings, downloader: dl) { prog in
                    let total = prog.totalBytes ?? entry.sizeBytes
                    let frac: Double = total > 0
                        ? min(1.0, max(0.0, Double(prog.bytesDownloaded) / Double(total)))
                        : -1.0
                    Task { @MainActor in
                        if self.upscalerInstallProgressByID[entry.id] != nil {
                            self.upscalerInstallProgressByID[entry.id] = frac
                        }
                    }
                }
                self.upscalerInstallProgressByID.removeValue(forKey: entry.id)
                self.upscalerInstallTasks.removeValue(forKey: entry.id)
                self.upscalerDownloaders.removeValue(forKey: entry.id)
                self.refreshWeightsAndDisk()
                self.showToast("\(entry.label) upscaler installed", duration: 3.0)
            } catch WeightsDownloadError.cancelled {
                self.upscalerInstallProgressByID.removeValue(forKey: entry.id)
                self.upscalerInstallTasks.removeValue(forKey: entry.id)
                self.upscalerDownloaders.removeValue(forKey: entry.id)
                self.refreshWeightsAndDisk()
                self.showToast("\(entry.label) upscaler download cancelled")
            } catch is CancellationError {
                self.upscalerInstallProgressByID.removeValue(forKey: entry.id)
                self.upscalerInstallTasks.removeValue(forKey: entry.id)
                self.upscalerDownloaders.removeValue(forKey: entry.id)
                self.refreshWeightsAndDisk()
            } catch {
                self.upscalerInstallProgressByID.removeValue(forKey: entry.id)
                self.upscalerInstallTasks.removeValue(forKey: entry.id)
                self.upscalerDownloaders.removeValue(forKey: entry.id)
                self.upscalerInstallErrorByID[entry.id] = error.localizedDescription
                self.refreshWeightsAndDisk()
                self.showToast("Could not install \(entry.label) upscaler: \(error.localizedDescription)", duration: 4.0)
            }
        }
    }

    public func cancelUpscalerInstall(_ entry: UpscalerEntry) {
        upscalerDownloaders[entry.id]?.cancel()
        upscalerInstallTasks[entry.id]?.cancel()
    }

    public func confirmRemoveUpscaler(_ entry: UpscalerEntry) {
        refreshWeightsAndDisk()
        guard upscalerInstalledByID[entry.id] == true else { return }
        let bytes = upscalerInstalledBytesByID[entry.id] ?? entry.sizeBytes
        upscalerPendingRemove = (entry: entry, bytes: bytes)
    }

    public func performRemoveUpscaler(_ item: (entry: UpscalerEntry, bytes: Int64)) {
        upscalerPendingRemove = nil
        do {
            let freed = try Upscalers.remove(item.entry, in: settings.modelsDirectoryURL)
            refreshWeightsAndDisk()
            let mb = Upscalers.formatMB(freed > 0 ? freed : item.bytes)
            showToast("Removed \(item.entry.label) upscaler · \(mb) freed", duration: 3.0)
        } catch {
            refreshWeightsAndDisk()
            showToast("Could not remove \(item.entry.label) upscaler: \(error.localizedDescription)", duration: 4.0)
        }
    }

    public func chooseModelsDirectoryAndSave() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.canCreateDirectories = true
        panel.allowsMultipleSelection = false
        panel.directoryURL = settings.modelsDirectoryURL
        if panel.runModal() == .OK, let url = panel.url {
            settings.modelsDirectory = url.path
            saveSettings()
        }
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
