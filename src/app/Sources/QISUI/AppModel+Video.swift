import AppKit
import Foundation
import QISCore
import QuantumSafety
import SwiftUI
import UniformTypeIdentifiers

// Video in the composer, the feed, the Light Table and the reference picker (brief C3b). The state lives on `AppModel`
// (stored properties are declared there); the core owns the request (`VideoComposerState`) and the library (`Store.libraryItems`).

extension AppModel {
    // MARK: - Medium

    /// The model the composer's picker, settings and Generate work with: the image model or the video model.
    var composerModel: ModelEntry {
        composerMedium == .video ? videoComposer.model : selectedModel
    }

    /// Models of the selected medium: images (as before) or the video models (LTX-2.5 only).
    var composerPickerModels: [ModelEntry] {
        composerMedium == .video ? VideoCatalogue.models : pickerModels
    }

    /// A row of the model menu: an image model (as before) or the video model.
    func selectComposerModel(_ id: String) {
        if composerMedium == .video {
            guard let m = VideoCatalogue.model(id: id) else { return }
            videoComposer.select(model: m.id)
            showModelMenu = false
        } else {
            selectModel(id)
        }
    }

    var composerMenuTitle: String { composerMedium == .video ? "Video models" : "Image models" }

    /// Switches the composer's medium (⌘1 / ⌘2 and the selector). The prompt stays; menus close.
    public func setComposerMedium(_ medium: ComposerMedium) {
        guard composerMedium != medium else { return }
        composerMedium = medium
        showModelMenu = false
        showSettingsPopover = false
        showStylePopover = false
        showRefPicker = false
        promptError = false
    }

    var composerPlaceholder: String {
        switch composerMedium {
        case .image: return "Describe the image…"
        case .video:
            if videoComposer.spec.maxReferences > 0 { return videoComposer.references.isEmpty ? "Describe the scene…" : "What does the subject do?" }
            return videoComposer.firstFrame == nil ? "Describe the scene…" : "What happens next?"
        }
    }

    /// The selected video model takes reference images (SkyReels R2V) instead of a first / last frame.
    var videoTakesReferences: Bool { composerMedium == .video && videoComposer.spec.maxReferences > 0 }

    var contextRowTitle: String { composerMedium == .video && !videoTakesReferences ? "Context" : "References" }

    var addImageHelp: String {
        if videoTakesReferences { return "Add reference images, 1 to \(videoComposer.spec.maxReferences): the subject to keep (library, file, drag & drop or paste ⌘V)" }
        return composerMedium == .video ? "Add a first or last frame (library, file, drag & drop or paste ⌘V)" : "Add reference image (or drag & drop / paste ⌘V)"
    }

    /// The settings button's text.
    var composerSettingsLabel: String {
        if composerMedium == .video { return videoComposer.summary }
        // The mockup's row reads `16:9 · 1920×1072`: the step count shows only when it is not the model's own default
        // (and the variant / preset models keep their detail: it changes what they make).
        let m = selectedModel
        switch m.family {
        case .ideogram46, .anima, .fibo2:
            return composerSettingsSummary
        default:
            guard steps == m.capabilities.defaultSteps || m.family == .h3image else { return composerSettingsSummary }
            let sz = resolvedSize()
            return "\(displayAspectLabel(aspect)) · \(sz.width)×\(sz.height)"
        }
    }

    var composerSettingsHelp: String {
        composerMedium == .video ? "Aspect, size, duration, sound, seed" : "Size, steps, seed"
    }

    // The stepper: images 1…16, clips 1…8.
    var composerCount: Int { composerMedium == .video ? videoComposer.clipCount : imageCount }
    var composerCountMax: Int { composerMedium == .video ? videoComposer.spec.maxClips : 16 }

    func adjustComposerCount(_ delta: Int) {
        if composerMedium == .video {
            videoComposer.clipCount = max(1, min(videoComposer.spec.maxClips, videoComposer.clipCount + delta))
        } else {
            adjustImageCount(delta)
        }
    }

    var composerCountHelp: String {
        let n = composerCount
        let unit = composerMedium == .video ? "clip" : "image"
        return "\(n) \(unit)\(n == 1 ? "" : "s") per prompt (one seed each)"
    }

    /// The model is in the catalogue but not published yet (LTX-2.5 before its first release): the picker says so.
    func isModelNotPublished(_ model: ModelEntry) -> Bool {
        guard let need = modelNeed(for: model) else { return false }
        if case .notPublished = modelSource.availability(of: need) { return true }
        return false
    }

    // MARK: - Video settings

    func resetVideoSettings() {
        let keepPrompt = videoComposer
        videoComposer = VideoComposerState(firstFrame: keepPrompt.firstFrame, lastFrame: keepPrompt.lastFrame, references: keepPrompt.references)
        videoComposer.select(model: keepPrompt.modelID)
        videoSeedRandom = true
        videoSeedText = ""
    }

    /// `~1 min 45` for one clip, from the measured stages (shown with `~`, "est.").
    var videoEstimateText: String {
        guard let e = videoComposer.estimateSeconds else { return "Estimate · none for this model" }
        return "Estimate for one clip · \(VideoFmt.estimate(e)) (est., from the measured stages, 8 bits)"
    }

    // MARK: - Context row (first and last frame)

    /// The frame slots of the selected model: first only for Wan 2.2 (no last frame), first and last for LTX.
    var videoFrameSlots: [VideoFrameSlot] {
        if videoTakesReferences { return [] }
        return VideoFrameSlot.allCases.filter { $0 == .first || videoComposer.spec.supportsLastFrame }
    }

    func videoFrame(_ slot: VideoFrameSlot) -> String? {
        slot == .first ? videoComposer.firstFrame : videoComposer.lastFrame
    }

    func setVideoFrame(_ slot: VideoFrameSlot, filename: String?) {
        switch slot {
        case .first:
            videoComposer.firstFrame = filename
            videoFirstFromImage = false
        case .last:
            videoComposer.lastFrame = filename
        }
    }

    func removeVideoFrame(_ slot: VideoFrameSlot) {
        setVideoFrame(slot, filename: nil)
    }

    /// Chip label: `First frame · from image` after Turn to video.
    func videoChipLabel(_ slot: VideoFrameSlot) -> String {
        slot == .first && videoFirstFromImage ? "First frame · from image" : slot.label
    }

    func removeVideoReference(at index: Int) {
        guard videoComposer.references.indices.contains(index) else { return }
        videoComposer.references.remove(at: index)
    }

    /// `Mode · First frame` / `Mode · First + last frame`; nil when no frame is attached (text to video). Reference images: `Mode · 2 references`.
    var videoModeTag: String? {
        if videoTakesReferences {
            let n = videoComposer.references.count
            return n == 0 ? nil : "Mode · \(n) reference\(n == 1 ? "" : "s")"
        }
        switch (videoComposer.firstFrame != nil, videoComposer.lastFrame != nil) {
        case (false, false): return nil
        case (false, true): return "Mode · Last frame"
        case (true, false): return "Mode · First frame"
        case (true, true): return "Mode · First + last frame"
        }
    }

    var videoContextRowHint: String {
        if videoTakesReferences {
            let n = videoComposer.references.count, max = videoComposer.spec.maxReferences
            if let blocker = videoBlocker, blocker.code != .missingReferences { return blocker.message }
            return n == 0 ? VideoCatalogue.referenceHint : "\(n) of \(max) · the subject to keep — not a first frame"
        }
        if let blocker = videoBlocker, blocker.code != .lastWithoutFirst { return blocker.message }   // the frame hints below already say it
        let label = videoComposer.spec.label
        if !videoComposer.spec.supportsLastFrame {
            let spec = videoComposer.spec
            return videoComposer.firstFrame == nil ? spec.hintWithoutFrame : (videoFirstFromImage ? "From the image · say what moves" : spec.hintWithFrame)
        }
        switch (videoComposer.firstFrame != nil, videoComposer.lastFrame != nil) {
        case (false, false):
            return "Drop, paste or pick from the library · \(label) can open on a first frame and end on a last frame"
        case (false, true):
            return "A last frame needs a first frame"
        case (true, false):
            return videoFirstFromImage ? "From the image · say what moves" : "\(label) opens on this frame"
        case (true, true):
            return "\(label) opens on the first frame and ends on the last"
        }
    }

    var videoContextHintIsWarning: Bool {
        if videoTakesReferences { return videoBlocker.map { $0.code != .missingReferences && $0.code != .missingPrompt } ?? false }
        return videoBlocker != nil || (videoComposer.firstFrame == nil && videoComposer.lastFrame != nil)
    }

    /// What stops the clip request as the composer stands (the typed prompt and the Enhance state included); nil = ready.
    var videoBlocker: VideoProblem? {
        var request = videoComposer
        request.prompt = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        request.enhance = composerEnhance
        return request.blocker
    }

    /// Puts pictures into the frame slots in order: the empty slots first (first, then last), then the occupied ones.
    /// A third picture is ignored (toast).
    func placeVideoFrames(_ filenames: [String]) {
        guard !filenames.isEmpty else { return }
        if videoTakesReferences {
            let room = videoComposer.spec.maxReferences - videoComposer.references.count
            let take = Array(filenames.filter { !videoComposer.references.contains($0) }.prefix(Swift.max(0, room)))
            videoComposer.references += take
            if take.count < filenames.count {
                showToast("\(videoComposer.spec.label) takes up to \(videoComposer.spec.maxReferences) reference images — extra pictures were ignored", duration: 3.0)
            } else {
                showToast("Added as reference image\(take.count == 1 ? "" : "s")")
            }
            return
        }
        var order: [VideoFrameSlot] = []
        for slot in videoFrameSlots where videoFrame(slot) == nil { order.append(slot) }
        for slot in videoFrameSlots where videoFrame(slot) != nil { order.append(slot) }
        var placed: [VideoFrameSlot] = []
        for (i, file) in filenames.enumerated() where i < order.count {
            setVideoFrame(order[i], filename: file)
            placed.append(order[i])
        }
        if filenames.count > order.count {
            let what = videoComposer.spec.supportsLastFrame ? "a first and a last frame" : "a first frame"
            showToast("\(videoComposer.spec.label) takes \(what) — extra pictures were ignored", duration: 3.0)
        } else if placed.count == 1 {
            showToast("Added as \(placed[0].label.lowercased())")
        } else {
            showToast("Added the first and last frame")
        }
    }

    /// Whether the installed LTX-2.5 has the decoder's file. Before the installed files are known (nil) the choice stays open.
    func videoDecoderAvailable(_ decoder: LTXVideoDecoderPreference) -> Bool {
        guard let files = ltxInstalledFiles else { return true }
        return VideoCatalogue.videoDecoderField(decoder, weightFiles: files) != nil
    }

    // MARK: - Generate (video)

    var videoGenerateButtonTitle: String {
        let model = videoComposer.model
        if installState(for: model) == .notDownloaded { return "Get \(model.label)…" }
        return "Generate"
    }

    func submitVideoGenerate() {
        let model = videoComposer.model
        if installState(for: model) == .notDownloaded {
            openModels(forMissing: model)
            return
        }
        var request = videoComposer
        request.prompt = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        request.enhance = composerEnhance
        request.seed = nil
        if !videoSeedRandom, let parsed = Int64(videoSeedText.trimmingCharacters(in: .whitespacesAndNewlines)), parsed >= 0 {
            request.seed = parsed
        }
        if let problem = request.problems.first {
            // Problems never replace the Generate label: the button is disabled and the context row carries the note.
            if problem.code == .missingPrompt {
                promptError = true
                showToast("Write a prompt first")
            } else {
                showToast(problem.message)
            }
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
        if request.enhance && !rewriterInstalled && !InputGuard.isRefused(request.prompt) {
            openModelsForRewriter(requestedBy: "Enhance")
            return
        }
        if request.spec.engineFamily == .ltx25 && !videoDecoderAvailable(request.decoder) {
            showToast("\(request.decoder.label) decoder needs the LTX-2.5 update in Models")
            return
        }
        promptError = false
        guard contentFilterPreflightAllows(model: model) else { return }
        do {
            let gen = try request.makeGeneration(projectID: projectID)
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

    // MARK: - Turn to video, Reuse, frames

    /// "Turn to video": the composer switches to Video with the default video model, the image as the first frame, its prompt
    /// prefilled. Nothing is queued until Generate. The user's duration, size, sound, decoder and clip count carry over.
    public func turnToVideo(item: ProjectGroupImage) {
        guard item.storedImage.hold == nil else { return }
        let from = VideoComposerState.turnToVideo(from: item.generation, image: item.storedImage)
        var state = from
        state.sizeIndex = videoComposer.sizeIndex
        state.durationSeconds = videoComposer.durationSeconds
        state.sound = videoComposer.sound
        state.clipCount = videoComposer.clipCount
        state.decoder = videoComposer.decoder
        videoComposer = state
        videoFirstFromImage = true
        prompt = from.prompt.isEmpty ? item.root.prompt : from.prompt
        closePopovers()
        composerMedium = .video
        showToast("Turn to video · first frame and prompt taken from the image", duration: 3.0)
    }

    func closePopovers() {
        showModelMenu = false
        showSettingsPopover = false
        showQueuePopover = false
        showStylePopover = false
        showRefPicker = false
    }

    func reuseVideoSettings(from generation: Generation) {
        guard let state = VideoComposerState.reusing(settingsOf: generation) else { return }
        videoComposer = state
        composerEnhance = state.enhance
        videoFirstFromImage = false
        videoSeedRandom = true
        prompt = state.prompt
        composerMedium = .video
        showToast("Settings loaded into composer")
    }

    /// "Reuse prompt" on a clip: the prompt, in the Video composer.
    func reuseClipPrompt(_ text: String) {
        composerMedium = .video
        reusePrompt(text)
    }

    func clipURL(_ clip: ProjectGroupClip) -> URL { paths.clipURL(clip.storedClip.filename) }

    func posterURL(_ clip: ProjectGroupClip) -> URL? {
        clip.storedClip.posterFilename.map { paths.posterURL($0) }
    }

    /// An input picture of a video (first / last frame): its file in `images/`.
    func inputURL(_ filename: String) -> URL { paths.imageURL(filename) }

    /// "Last frame → first frame": the clip's last frame becomes the first frame of a new clip.
    func useLastFrameAsFirst(_ clip: ProjectGroupClip) {
        Task { @MainActor in await setLastFrameAsFirst(clip) }
    }

    func setLastFrameAsFirst(_ clip: ProjectGroupClip) async {
        do {
            let file = try await ContextInputs.frame(of: clip.storedClip, in: paths)
            setVideoFrame(.first, filename: file)
            composerMedium = .video
            closePopovers()
            showToast("Last frame is now the first frame")
        } catch {
            showToast("Could not read the last frame: \(error.localizedDescription)", duration: 3.5)
        }
    }

    /// "Frame as reference": a frame of the clip (the playhead, the hover position, else the last frame) joins the image
    /// References; the composer switches to Image.
    func useClipFrameAsReference(_ clip: ProjectGroupClip, at seconds: Double? = nil) {
        Task { @MainActor in await addClipFrameAsReference(clip, at: seconds) }
    }

    func addClipFrameAsReference(_ clip: ProjectGroupClip, at seconds: Double? = nil) async {
        do {
            let file = try await ContextInputs.frame(of: clip.storedClip, at: seconds, in: paths)
            composerMedium = .image
            addReferenceImage(filename: file)
        } catch {
            showToast("Could not read a frame: \(error.localizedDescription)", duration: 3.5)
        }
    }

    func showInFinder(clip: ProjectGroupClip) {
        let url = clipURL(clip)
        if FileManager.default.fileExists(atPath: url.path) {
            NSWorkspace.shared.activateFileViewerSelecting([url])
        } else {
            showToast("Clip file not found on disk")
        }
    }

    func confirmDeleteClip(_ clip: ProjectGroupClip) { clipPendingDelete = clip }

    func performDeleteClip(_ clip: ProjectGroupClip) {
        clipPendingDelete = nil
        let framesBefore = lightTableFrames
        let oldIdx = framesBefore.firstIndex(where: { $0.id == clip.id })
        if player.clipID == clip.id { player.unload() }
        _ = try? store.deleteClip(generationID: clip.storedClip.generationID, position: clip.storedClip.position)
        refreshProjects()
        refreshQueue()
        if lightTableHeldFrameID == clip.id {
            let framesAfter = lightTableFrames
            if let oldIdx, !framesAfter.isEmpty {
                lightTableHeldFrameID = framesAfter[min(oldIdx, framesAfter.count - 1)].id
            } else {
                lightTableHeldFrameID = nil
            }
        }
        showToast("Clip deleted")
    }

    /// Loads the Light Table's clip into the player (a no-op when it already is the loaded one).
    func loadPlayer(for clip: ProjectGroupClip) {
        player.load(
            clipID: clip.id, url: clipURL(clip), duration: clip.seconds,
            fps: Double(clip.storedClip.fps ?? clip.generation.params.fps ?? 24), hasAudio: clip.storedClip.hasAudio
        )
    }

    // MARK: - Reference picker (Add image)

    public func openRefPicker() {
        closePopovers()
        refPickerTab = .library
        refPickerSearch = ""
        refPickerSelection = []
        reloadRefPicker()
        showRefPicker = true
    }

    public func closeRefPicker() {
        showRefPicker = false
        refPickerSelection = []
    }

    func reloadRefPicker() {
        let project = refPickerScope == .thisProject ? selectedProjectID : nil
        refPickerItems = (try? store.libraryItems(projectID: project, kinds: [.image, .clip], search: refPickerSearch)) ?? []
        let ids = Set(refPickerItems.map(\.id))
        refPickerSelection.removeAll { !ids.contains($0) }
    }

    func setRefPickerScope(_ scope: RefPickerScope) {
        guard refPickerScope != scope else { return }
        refPickerScope = scope
        reloadRefPicker()
    }

    public func toggleRefPick(_ id: String) {
        if let i = refPickerSelection.firstIndex(of: id) {
            refPickerSelection.remove(at: i)
        } else {
            refPickerSelection.append(id)
        }
    }

    /// 1-based number of a picked item (pick order), nil when not picked.
    func refPickNumber(_ id: String) -> Int? {
        refPickerSelection.firstIndex(of: id).map { $0 + 1 }
    }

    var refPickerHasClip: Bool {
        refPickerItems.contains { $0.kind == .clip && refPickerSelection.contains($0.id) }
    }

    var refPickerAddTitle: String {
        let n = refPickerSelection.count
        return n == 0 ? "Add" : "Add \(n) image\(n == 1 ? "" : "s")"
    }

    var refPickerFootnote: String {
        videoTakesReferences ? "Images and clip frames of the library are the subject to keep" : composerMedium == .video
            ? "Images and clips of the library can open or end a clip"
            : "Images and clip frames of the library can guide an image"
    }

    /// Adds the picked items: images as they are, a clip as its first or last frame (as chosen). Image medium → References;
    /// Video → First / Last frame.
    func confirmRefPicker() {
        let picked = refPickerSelection.compactMap { id in refPickerItems.first { $0.id == id } }
        guard !picked.isEmpty else { return }
        let frame = refPickerClipFrame
        closeRefPicker()
        Task { @MainActor in await addPickedLibraryItems(picked, clipFrame: frame) }
    }

    func addPickedLibraryItems(_ picked: [QISCore.LibraryItem], clipFrame frame: VideoFrameSlot) async {
        var files: [String] = []
        for item in picked {
            switch item.kind {
            case .image:
                files.append(item.filename)
            case .clip:
                let stored = StoredClip(generationID: item.generationID, position: item.position, filename: item.filename, seed: item.seed)
                do {
                    files.append(try await ContextInputs.frame(of: stored, at: frame == .first ? 0 : nil, in: paths))
                } catch {
                    showToast("Could not read a frame of the clip: \(error.localizedDescription)", duration: 3.5)
                }
            }
        }
        if composerMedium == .video {
            placeVideoFrames(files)
        } else {
            for f in files { addReferenceImage(filename: f) }
        }
    }

    /// "Choose files…" of the picker's From file tab: images from disk as references (Image) or frames (Video).
    func chooseImageFiles() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = true
        panel.allowedContentTypes = [.png, .jpeg, .webP, .tiff, .heic]
        panel.prompt = "Add"
        if panel.runModal() == .OK {
            importReferenceImages(from: panel.urls)
            closeRefPicker()
        }
    }

    // MARK: - Counts

    /// `6 images · 3 clips` for the toolbar tag and the rail row (a zero part is left out).
    static func mediaCountsLabel(images: Int, clips: Int) -> String {
        let i = "\(images) image\(images == 1 ? "" : "s")"
        let c = "\(clips) clip\(clips == 1 ? "" : "s")"
        if clips == 0 { return i }
        if images == 0 { return c }
        return "\(i) · \(c)"
    }

    // MARK: - Queue rows

    /// `clip from an image · 768×432 · 5 s` for a waiting clip job.
    func queueClipDescription(_ job: Generation) -> String {
        let what: String
        switch job.kind {
        case "img2vid": what = "clip from an image"
        case "flf2vid": what = "clip from two frames"
        case "ref2vid": what = "clip from reference images"
        default: what = "clip from text"
        }
        let fps = Double(max(1, job.params.fps ?? 24))
        let seconds = Double(job.params.frames ?? 0) / fps
        return "\(what) · \(job.width)×\(job.height) · \(Int(seconds.rounded())) s"
    }
}
