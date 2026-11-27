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

struct ViewerItem: Identifiable, Equatable {
    let id: String
    let filename: String
    let seed: Int64
    let width: Int
    let height: Int
    let modelID: String
    let prompt: String
}

enum WorkspaceTab: String, CaseIterable, Hashable {
    case prompts = "Prompts"
}

enum EngineUIState: Equatable {
    case stopped
    case loading(modelLabel: String)
    case ready(modelLabel: String?)
    case generating(modelLabel: String)
}

@MainActor
@Observable
final class AppModel {
    static let shared = AppModel()

    let paths: Paths
    let store: Store
    let engine: EngineHost
    let queue: GenerationQueue
    let downloader: WeightsDownloader

    // Persisted settings
    var settings: QISCore.Settings

    // Navigation & rail
    var projects: [ProjectSummary] = []
    var selectedProjectID: String?
    var searchQuery: String = "" {
        didSet { updateSearchFilter() }
    }
    var matchingProjectIDs: Set<String>? = nil
    var sidebarCollapsed: Bool = false
    var searchFocusToken: Int = 0
    var activeTab: WorkspaceTab = .prompts

    // Current project feed
    var groups: [GenerationGroup] = []
    var scrollToBottomToken: Int = 0

    // Active queue
    var activeGenerations: [Generation] = []
    var progress: QueueProgress?
    var queuePaused: Bool = false

    // Engine & weights status
    var engineState: EngineUIState = .stopped
    var loadedModelID: String?
    var weightsByModelID: [String: ResolvedWeights] = [:]
    var freeDiskGB: Int = 0

    // Download state
    var downloadProgress: WeightsDownloadProgress?
    var downloadError: String?
    private var downloadTask: Task<Void, Never>?

    // Composer state
    var prompt: String = "" {
        didSet {
            if promptError && !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                promptError = false
                generateErrorLabel = nil
            }
        }
    }
    var promptError: Bool = false
    var generateErrorLabel: String?
    var selectedModelID: String = "krea-2-turbo"
    var aspect: String = "1:1"
    var resolutionMP: Double = 1.0
    var steps: Int = 8
    var sampler: String = "er_sde"
    var preset: String = "V4_DEFAULT_20"
    var seedRandom: Bool = true
    var seedText: String = ""
    var imageCount: Int = 1

    // Popovers & overlays
    var showModelMenu: Bool = false
    var showSettingsPopover: Bool = false
    var showQueuePopover: Bool = false
    var toast: String?
    private var toastTask: Task<Void, Never>?
    private var errorLabelTask: Task<Void, Never>?

    // Simple full-window viewer (until Light Table in P3-B)
    var viewerItems: [ViewerItem] = []
    var viewerIndex: Int?

    // Settings window import report
    var lastImportReport: String?
    var lastImportError: String?

    // Delete confirmation
    var projectPendingDelete: ProjectSummary?

    private var progressObserverToken: UUID?
    private var generationObserverToken: UUID?

    static let aspectOptions = ["1:1", "4:3", "3:2", "16:9", "21:9", "9:16", "2:3"]
    static let resolutionOptions: [Double] = [0.25, 1.0, 2.0, 4.0]

    init(paths: Paths = Paths.standard()) {
        self.paths = paths
        let loadedSettings = (try? QISCore.Settings.load(from: paths.settingsURL)) ?? QISCore.Settings()
        self.settings = loadedSettings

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
        self.downloader = WeightsDownloader()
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

        syncComposerDefaults(for: selectedModelID)
        refreshAll()
        if let first = projects.first {
            selectedProjectID = first.id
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
        let devCandidates = [
            "$QUANTUM_DEV_DATA/Projects/Quantum-Diffusion-Server/src/engine/.build/release/qis-engine",
            "$QUANTUM_DEV_DATA/Projects/Quantum-Diffusion-Server/src/engine/.build/out/Products/Release/qis-engine",
            "$QUANTUM_DEV_DATA/Projects/Quantum-Diffusion-Server/src/engine/.build/arm64-apple-macosx/release/qis-engine",
        ]
        for path in devCandidates where FileManager.default.isExecutableFile(atPath: path) {
            return URL(fileURLWithPath: path)
        }
        return Bundle.main.executableURL?
            .deletingLastPathComponent()
            .appendingPathComponent("qis-engine")
            ?? URL(fileURLWithPath: devCandidates[0])
    }

    static func defaultQDSPlaygroundDirectory() -> URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support/com.exalandru.qds/playground", isDirectory: true)
    }

    static func formatImportToast(_ report: ImportReport) -> String {
        "Imported \(report.projectsImported) projects, \(report.generationsImported) prompts, \(report.imagesImported) images from QDS"
    }

    // MARK: - Lifecycle

    func shutdownOnQuit() {
        downloadTask?.cancel()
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

    func refreshWeightsAndDisk() {
        var map: [String: ResolvedWeights] = [:]
        for model in Catalogue.models where model.status != .retired {
            map[model.id] = WeightsResolver.resolve(model: model, settings: settings)
        }
        weightsByModelID = map
        freeDiskGB = Self.freeDiskSpaceGB(at: paths.root)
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
        syncEngineState()
        if gen.projectID == selectedProjectID {
            scrollToBottomToken += 1
        }
    }

    // MARK: - Projects & Search

    var selectedProject: ProjectSummary? {
        guard let id = selectedProjectID else { return nil }
        return projects.first(where: { $0.id == id })
    }

    var filteredProjects: [ProjectSummary] {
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

    func selectProject(_ id: String) {
        selectedProjectID = id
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
    func createNewProject(title: String? = nil) -> Project? {
        guard let proj = try? store.createProject(title: title) else { return nil }
        refreshProjects()
        selectedProjectID = proj.id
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

    func performDeleteProject(_ summary: ProjectSummary) {
        projectPendingDelete = nil
        _ = try? store.deleteProject(id: summary.id)
        refreshProjects()
        refreshQueue()
    }

    func toggleSidebar() {
        withAnimation(.easeInOut(duration: 0.2)) {
            sidebarCollapsed.toggle()
        }
    }

    func focusSearch() {
        if sidebarCollapsed {
            withAnimation(.easeInOut(duration: 0.2)) {
                sidebarCollapsed = false
            }
        }
        searchFocusToken += 1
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
        if let resolved = weightsByModelID[model.id], resolved.allFilesPresent {
            return .onDisk
        }
        return .notDownloaded
    }

    func modelDescription(_ model: ModelEntry) -> String {
        var parts: [String] = []
        switch model.family {
        case .krea2:
            parts.append("\(model.capabilities.defaultSteps) steps")
            if let maxD = model.capabilities.sizeRules.maxDimension {
                parts.append("max \(maxD) px")
            }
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

    func selectModel(_ id: String) {
        guard let model = Catalogue.model(id: id), model.status == .available else { return }
        selectedModelID = id
        syncComposerDefaults(for: id)
        showModelMenu = false
    }

    private func syncComposerDefaults(for modelID: String) {
        guard let model = Catalogue.model(id: modelID) else { return }
        steps = model.capabilities.defaultSteps
        sampler = model.capabilities.defaultSampler ?? "er_sde"
        preset = model.capabilities.defaultPreset ?? "V4_DEFAULT_20"
    }

    func resolvedSize(for model: ModelEntry? = nil) -> (width: Int, height: Int, capped: Bool) {
        let m = model ?? selectedModel
        let parts = aspect.split(separator: ":").compactMap { Double($0) }
        let a = parts.count == 2 ? parts[0] : 1.0
        let b = parts.count == 2 ? parts[1] : 1.0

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

        let rules = m.capabilities.sizeRules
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
        }

        let mult = max(1, rules.multiple)
        var iw = Int((w / Double(mult)).rounded()) * mult
        var ih = Int((h / Double(mult)).rounded()) * mult
        if let maxDim = rules.maxDimension {
            iw = min(iw, (maxDim / mult) * mult)
            ih = min(ih, (maxDim / mult) * mult)
        }
        iw = max(iw, rules.minDimension)
        ih = max(ih, rules.minDimension)
        return (iw, ih, capped)
    }

    var composerSettingsSummary: String {
        let sz = resolvedSize()
        let m = selectedModel
        let detail: String
        switch m.family {
        case .ideogram4:
            detail = presetDisplayName(preset)
        case .h3image:
            detail = "\(m.capabilities.defaultSteps) steps"
        default:
            detail = "\(steps) steps"
        }
        return "\(aspect) · \(sz.width)×\(sz.height) · \(detail)"
    }

    func presetDisplayName(_ raw: String) -> String {
        switch raw {
        case "V4_TURBO_12": return "Turbo (12)"
        case "V4_DEFAULT_20": return "Default (20)"
        case "V4_QUALITY_48": return "Quality (48)"
        default: return raw
        }
    }

    var effectiveStepsForSelectedModel: Int {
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

    var generateButtonTitle: String {
        if let err = generateErrorLabel {
            return err
        }
        if installState(for: selectedModel) == .notDownloaded {
            if downloadProgress?.modelID == selectedModel.id {
                return "Downloading…"
            }
            return "Download \(selectedModel.label)…"
        }
        return "Generate"
    }

    func adjustImageCount(_ delta: Int) {
        imageCount = max(1, min(16, imageCount + delta))
    }

    func submitGenerate() {
        let model = selectedModel
        if installState(for: model) == .notDownloaded {
            startDownload(for: model)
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
        switch model.family {
        case .krea2:
            params.sampler = sampler
        case .ideogram4:
            params.preset = preset
        case .h3image:
            params.minArea = model.capabilities.defaultMinArea
        default:
            break
        }

        let genID = UUID().uuidString.lowercased()
        let gen = Generation(
            id: genID,
            projectID: projectID,
            groupID: genID,
            prompt: trimmed,
            modelID: model.id,
            kind: "txt2img",
            n: imageCount,
            width: sz.width,
            height: sz.height,
            steps: effectiveStepsForSelectedModel,
            params: params,
            seeds: seeds,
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

    // MARK: - Feed actions

    func reusePrompt(_ text: String) {
        prompt = text
        showToast("Prompt copied to composer")
    }

    func reuseSettings(from generation: Generation) {
        prompt = generation.prompt
        if let model = Catalogue.model(id: generation.modelID), model.status == .available {
            selectedModelID = model.id
            syncComposerDefaults(for: model.id)
        }
        if let s = generation.params.sampler { sampler = s }
        if let p = generation.params.preset { preset = p }
        if generation.steps > 0 { steps = generation.steps }
        imageCount = max(1, min(16, generation.n))
        // Pick closest aspect and MP
        let ratio = Double(generation.width) / Double(max(1, generation.height))
        if let bestAspect = Self.aspectOptions.min(by: { abs(Self.aspectRatio($0) - ratio) < abs(Self.aspectRatio($1) - ratio) }) {
            aspect = bestAspect
        }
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
        showToast("Settings loaded into composer")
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

    func cancelGeneration(id: String) {
        try? queue.cancel(id: id)
        refreshQueue()
        refreshProjects()
    }

    func moveQueuedJobUp(id: String) {
        _ = try? store.moveQueuedGenerationUp(id: id)
        refreshQueue()
    }

    func togglePause() {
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

    // MARK: - Downloads

    func startDownload(for model: ModelEntry) {
        guard downloadTask == nil else {
            showToast("A download is already running")
            return
        }
        downloadError = nil
        let currentSettings = settings
        downloadTask = Task { [weak self] in
            guard let self else { return }
            do {
                _ = try await downloader.downloadMissingFiles(for: model, settings: currentSettings) { prog in
                    Task { @MainActor in
                        self.downloadProgress = prog
                    }
                }
                self.downloadProgress = nil
                self.downloadTask = nil
                self.refreshWeightsAndDisk()
                self.showToast("\(model.label) downloaded")
            } catch {
                self.downloadProgress = nil
                self.downloadTask = nil
                self.downloadError = error.localizedDescription
                self.showToast(error.localizedDescription, duration: 4.0)
            }
        }
    }

    func cancelDownload() {
        downloader.cancel()
        downloadTask?.cancel()
        downloadTask = nil
        downloadProgress = nil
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

    // MARK: - Simple Full-Window Viewer

    func openViewer(items: [ViewerItem], index: Int) {
        guard !items.isEmpty else { return }
        viewerItems = items
        viewerIndex = max(0, min(items.count - 1, index))
    }

    func closeViewer() {
        viewerIndex = nil
    }

    func stepViewer(_ delta: Int) {
        guard let idx = viewerIndex, !viewerItems.isEmpty else { return }
        viewerIndex = (idx + delta + viewerItems.count) % viewerItems.count
    }

    // MARK: - Toast & Formatting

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
