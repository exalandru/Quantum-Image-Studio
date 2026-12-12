import AppKit
import QISCore
import SwiftUI
import UniformTypeIdentifiers

struct ComposerView: View {
    @Bindable var app: AppModel
    /// The Light Table's one-row composer: medium pair, model, Style and settings as icons, one-line prompt, Generate.
    var compact: Bool = false
    @State private var isDropTargeted = false
    @State private var pasteMonitor: Any?

    private var model: ModelEntry { app.composerModel }
    private var isVideo: Bool { app.composerMedium == .video }

    /// The Context / References row shows in the full composer, and in the compact one only while something is attached.
    private var showsContextRow: Bool {
        guard compact else { return true }
        return isVideo ? app.videoComposer.firstFrame != nil || app.videoComposer.lastFrame != nil || !app.videoComposer.references.isEmpty : !app.composerReferenceFilenames.isEmpty
    }

    var body: some View {
        VStack(alignment: .leading, spacing: Theme.s1 + 2) {
            if showsContextRow {
                // Above the prompt panel: the reference picker opens from this row and has to draw over it.
                contextRow.zIndex(app.showRefPicker ? 5 : 0)
            }

            HStack(alignment: .top, spacing: Theme.s2) {
                MediumSelector(app: app, compact: compact)

            VStack(alignment: .leading, spacing: Theme.s2) {
                // Prompt input
                // A growing TextField, not a TextEditor: NSTextView draws a legacy scroller track when the
                // system shows scroll bars always (mouse attached), and SwiftUI cannot hide it.
                if !compact {
                TextField("", text: $app.prompt, prompt: Text(app.composerPlaceholder).foregroundStyle(Theme.faint), axis: .vertical)
                    .textFieldStyle(.plain)
                    .font(Theme.fontMD())
                    .foregroundStyle(Theme.text)
                    .lineLimit(3...8)
                    .padding(.horizontal, Theme.s1)
                    .padding(.vertical, Theme.s1)
                    .frame(minHeight: 66, alignment: .topLeading)
                    .accessibilityIdentifier("composer.prompt")
                .overlay(
                    RoundedRectangle(cornerRadius: Theme.radius)
                        .stroke(app.promptError ? Theme.down : .clear, lineWidth: 1)
                )
                }

                // Controls row
                HStack(spacing: Theme.s2) {
                    // Model picker button + upward menu
                    Button {
                        app.showModelMenu.toggle()
                        app.showSettingsPopover = false
                        app.showQueuePopover = false
                        app.showStylePopover = false
                    } label: {
                        HStack(spacing: Theme.s2) {
                            ModelDot(color: Theme.modelColor(for: model.family))
                            Text(app.modelPickerLabel(for: model))
                                .font(Theme.fontSM())
                                .foregroundStyle(Theme.text)
                                .lineLimit(1)
                            Spacer(minLength: Theme.s1)
                            Image(systemName: "chevron.down")
                                .font(.system(size: Theme.iconSm, weight: .regular))
                                .foregroundStyle(Theme.muted)
                        }
                        .padding(.horizontal, 12)
                        .frame(minWidth: compact ? 150 : 168)
                        .frame(height: Theme.controlH)
                        .background(RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.sunken))
                        .overlay(RoundedRectangle(cornerRadius: Theme.radius).stroke(Theme.line, lineWidth: 1))
                    }
                    .buttonStyle(.qisPlain)
                    .accessibilityIdentifier("composer.modelPicker")
                    .trackControlFrame("composer.modelPicker")
                    .overlay(alignment: .bottomLeading) {
                        if app.showModelMenu {
                            ModelPickerMenu(app: app)
                                .offset(y: -(Theme.controlH + 8))
                                .zIndex(25)
                        }
                    }

                    // Style button right beside the model picker (Krea 2 Turbo only) + upward popover
                    if app.supportsStyles && !isVideo {
                        StyleButton(app: app, compact: compact)
                    }

                    // Generation settings button + upward popover
                    Button {
                        app.showSettingsPopover.toggle()
                        app.showModelMenu = false
                        app.showQueuePopover = false
                        app.showStylePopover = false
                    } label: {
                        HStack(spacing: Theme.s1) {
                            Image(systemName: "slider.horizontal.3")
                                .font(.system(size: Theme.icon, weight: .regular))
                                .foregroundStyle(Theme.muted)
                            if !compact {
                                Text(app.composerSettingsLabel)
                                    .font(Theme.fontSM())
                                    .foregroundStyle(Theme.text)
                                    .lineLimit(1)
                            }
                        }
                    }
                    .buttonStyle(QISButtonStyle(kind: .normal, size: .l, iconOnly: compact))
                    .accessibilityIdentifier("composer.settings")
                    .trackControlFrame("composer.settings")
                    .help(compact ? app.composerSettingsLabel : app.composerSettingsHelp)
                    .overlay(alignment: .bottomLeading) {
                        if app.showSettingsPopover {
                            Group {
                                if isVideo {
                                    VideoSettingsPopover(app: app)
                                } else {
                                    GenerationSettingsPopover(app: app)
                                }
                            }
                            .offset(y: -(Theme.controlH + 8))
                            .zIndex(25)
                        }
                    }

                    if compact {
                        TextField("", text: $app.prompt, prompt: Text(app.composerPlaceholder).foregroundStyle(Theme.faint))
                            .textFieldStyle(.plain)
                            .font(Theme.fontSM())
                            .foregroundStyle(Theme.text)
                            .padding(.horizontal, Theme.s2)
                            .frame(height: Theme.controlH)
                            .background(RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.sunken))
                            .overlay(
                                RoundedRectangle(cornerRadius: Theme.radius)
                                    .stroke(app.promptError ? Theme.down : Theme.line, lineWidth: 1)
                            )
                            .accessibilityIdentifier("composer.prompt")
                            .frame(maxWidth: .infinity)
                    }

                    if !compact { Spacer(minLength: Theme.s1) }

                    // Stepper (images 1...16, clips 1...8), number only: the unit is in the tooltip. Height 32 pt.
                    if !compact {
                    HStack(spacing: 0) {
                        Button {
                            app.adjustComposerCount(-1)
                        } label: {
                            Image(systemName: "minus")
                                .font(.system(size: Theme.icon, weight: .regular))
                                .foregroundStyle(app.composerCount > 1 ? Theme.muted : Theme.faint)
                                .frame(width: Theme.controlH, height: Theme.controlH)
                        }
                        .buttonStyle(.qisPlain)
                        .disabled(app.composerCount <= 1)
                        .accessibilityIdentifier("composer.stepperMinus")

                        Text("\(app.composerCount)")
                            .font(Theme.fontSM())
                            .foregroundStyle(Theme.text)
                            .monospacedDigit()
                            .frame(minWidth: 22)
                            .help(app.composerCountHelp)
                            .accessibilityIdentifier("composer.stepperValue")

                        Button {
                            app.adjustComposerCount(1)
                        } label: {
                            Image(systemName: "plus")
                                .font(.system(size: Theme.icon, weight: .regular))
                                .foregroundStyle(app.composerCount < app.composerCountMax ? Theme.muted : Theme.faint)
                                .frame(width: Theme.controlH, height: Theme.controlH)
                        }
                        .buttonStyle(.qisPlain)
                        .disabled(app.composerCount >= app.composerCountMax)
                        .accessibilityIdentifier("composer.stepperPlus")
                    }
                    .frame(height: Theme.controlH)
                    .background(RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.sunken))
                    .overlay(RoundedRectangle(cornerRadius: Theme.radius).stroke(Theme.line, lineWidth: 1))
                    .accessibilityElement(children: .contain)
                    .accessibilityIdentifier("composer.stepper")
                    .trackControlFrame("composer.stepper")
                    .help(app.composerCountHelp)
                    }

                    // Enhance toggle (per mockup, right before Generate; Video runs the same rewrite
                    // phase (LTX-2.5 prompt style), so the button is enabled for both media.
                    if !compact {
                    Button {
                        app.toggleEnhance()
                    } label: {
                        Image(systemName: "sparkles")
                            .font(.system(size: Theme.icon, weight: .regular))
                    }
                    .buttonStyle(QISButtonStyle(kind: app.isEnhanceEffectiveOn ? .on : .normal, size: .l, iconOnly: true))
                    .fixedSize(horizontal: true, vertical: false)
                    .accessibilityIdentifier("composer.enhance")
                    .trackControlFrame("composer.enhance")
                    .help(app.enhanceToggleTooltip)
                    .accessibilityLabel("Enhance")
                    }

                    // Generate button: never shows a problem; it is disabled while one stands and the context row carries the note
                    Button {
                        app.submitGenerate()
                    } label: {
                        HStack(spacing: Theme.s1) {
                            Text(app.generateButtonTitle)
                                .lineLimit(1)
                            if showsReturnBadge {
                                KbdBadge(text: "⌘↩", dark: true)
                            }
                        }
                        .padding(.horizontal, 2)
                    }
                    .buttonStyle(QISButtonStyle(kind: .primary, size: .l))
                    .fixedSize(horizontal: true, vertical: false)
                    .disabled(isVideo ? app.videoBlocker != nil : app.imageGenerateDisabled)
                    .accessibilityIdentifier("composer.generate")
                    .trackControlFrame("composer.generate")
                }
            }
            }
            .padding(Theme.s2 + 2)
            // Border lives in the background, not an overlay: the model menu and settings popover
            // are drawn inside this panel and open upward over it, so an overlay stroke would
            // cut across them.
            .background {
                ZStack {
                    RoundedRectangle(cornerRadius: Theme.radiusXl)
                        .fill(Theme.panel.opacity(0.92))
                        .shadow(color: .black.opacity(0.75), radius: 32, y: 14)
                    RoundedRectangle(cornerRadius: Theme.radiusXl)
                        .stroke(isDropTargeted ? Theme.accent : Theme.line, lineWidth: isDropTargeted ? 2 : 1)
                }
            }
        }
        .frame(maxWidth: compact ? 780 : 960)
        .onDrop(of: [.fileURL, .image], isTargeted: $isDropTargeted) { providers in
            handleDrop(providers: providers)
        }
        .onAppear { installPasteMonitor() }
        .onDisappear { removePasteMonitor() }
    }

    private var contextRow: some View {
        let behavior = Catalogue.referenceImageBehavior(for: app.selectedModel)
        let isExcess = app.isReferenceChipExcessOrIgnored
        return HStack(spacing: Theme.s2) {
            HeaderLabel(text: app.contextRowTitle)

            if isVideo {
                if let mode = app.videoModeTag {
                    Tag(text: mode, style: .acc)
                        .layoutPriority(2)
                        .accessibilityIdentifier("composer.modeTag")
                }
                ForEach(Array(app.videoComposer.references.enumerated()), id: \.offset) { idx, filename in
                    ReferenceChipView(
                        filename: filename,
                        label: "Reference \(idx + 1)",
                        isWarn: false,
                        paths: app.paths,
                        onRemove: { app.removeVideoReference(at: idx) }
                    )
                    .layoutPriority(2)
                    .accessibilityIdentifier("composer.videoRefChip.\(idx)")
                    .trackControlFrame("composer.videoRefChip.\(idx)")
                }
                ForEach(app.videoFrameSlots, id: \.self) { slot in
                    if let file = app.videoFrame(slot) {
                        ReferenceChipView(
                            filename: file,
                            label: app.videoChipLabel(slot),
                            isWarn: slot == .last && app.videoComposer.firstFrame == nil,
                            paths: app.paths,
                            onRemove: { app.removeVideoFrame(slot) }
                        )
                        .layoutPriority(2)
                        .accessibilityIdentifier("composer.frameChip.\(slot.rawValue)")
                        .trackControlFrame("composer.frameChip.\(slot.rawValue)")
                    }
                }
            } else if !app.composerReferenceFilenames.isEmpty {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: Theme.s1) {
                        ForEach(Array(app.composerReferenceFilenames.enumerated()), id: \.offset) { idx, filename in
                            ReferenceChipView(
                                filename: filename,
                                label: chipLabel(index: idx, behavior: behavior),
                                isWarn: isExcess(idx),
                                paths: app.paths,
                                onRemove: { app.removeReferenceImage(at: idx) }
                            )
                            .accessibilityIdentifier("composer.refChip.\(idx)")
                            .trackControlFrame("composer.refChip.\(idx)")
                        }
                    }
                }
                .fixedSize(horizontal: false, vertical: true)
                .frame(maxWidth: 420, alignment: .leading)
            }

            Button {
                if app.showRefPicker { app.closeRefPicker() } else { app.openRefPicker() }
            } label: {
                HStack(spacing: Theme.s1) {
                    Image(systemName: "photo.badge.plus")
                        .font(.system(size: Theme.icon, weight: .regular))
                    Text("Add image")
                }
            }
            .buttonStyle(QISButtonStyle(kind: .normal, size: .l))
            .accessibilityIdentifier("composer.addImage")
            .trackControlFrame("composer.addImage")
            .help(app.addImageHelp)

            Spacer(minLength: Theme.s1)

            Text(app.contextRowHint)
                .font(Theme.fontXS())
                .foregroundStyle(hintColor(behavior: behavior))
                .lineLimit(1)
                .truncationMode(.tail)
                .accessibilityIdentifier("composer.contextHint")
        }
        .padding(.horizontal, Theme.s2)
        .padding(.vertical, 8)
        .frame(minHeight: 50)
        .background(
            RoundedRectangle(cornerRadius: Theme.radiusLg)
                .fill(Theme.panel.opacity(0.86))
                .shadow(color: .black.opacity(0.55), radius: 20, y: 8)
        )
        .overlay(
            RoundedRectangle(cornerRadius: Theme.radiusLg)
                .stroke(isDropTargeted ? Theme.accent : Theme.line, lineWidth: isDropTargeted ? 2 : 1)
        )
        .overlay(alignment: .bottomLeading) {
            if app.showRefPicker {
                // Opens upward over the feed, 8 pt above the row (the row is 50 pt high).
                RefPickerView(app: app)
                    .offset(y: -(50 + 8))
                    .zIndex(30)
            }
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("composer.contextRow")
        .trackControlFrame("composer.contextRow")
    }

    /// ⌘↩ hint on Generate while Generate means "Generate" (not a download, a wait or a problem).
    private var showsReturnBadge: Bool {
        if app.installState(for: model) == .notDownloaded { return false }
        if isVideo { return app.videoBlocker == nil }
        return !app.imageGenerateDisabled && !app.needsStyleDownload
    }

    private func chipLabel(index: Int, behavior: ReferenceImageBehavior) -> String {
        switch behavior {
        case .edit:
            return "Picture \(index + 1)"
        case .imageToImage:
            return index == 0 ? "Source image" : "Ignored"
        case .unsupported:
            return "Image \(index + 1)"
        }
    }

    private func hintColor(behavior: ReferenceImageBehavior) -> Color {
        if isVideo { return app.videoContextHintIsWarning ? Theme.warn : Theme.faint }
        if app.imageBlocker != nil { return Theme.warn }
        guard !app.composerReferenceFilenames.isEmpty else { return Theme.faint }
        switch behavior {
        case .edit(let maxImages):
            return app.composerReferenceFilenames.count > maxImages ? Theme.warn : Theme.muted
        case .imageToImage:
            return app.composerReferenceFilenames.count > 1 ? Theme.warn : Theme.muted
        case .unsupported:
            return Theme.warn
        }
    }

    private func handleDrop(providers: [NSItemProvider]) -> Bool {
        var accepted = false
        for provider in providers {
            if provider.hasItemConformingToTypeIdentifier(UTType.fileURL.identifier) {
                accepted = true
                provider.loadItem(forTypeIdentifier: UTType.fileURL.identifier, options: nil) { item, _ in
                    let url: URL?
                    if let data = item as? Data {
                        url = URL(dataRepresentation: data, relativeTo: nil)
                    } else if let direct = item as? URL {
                        url = direct
                    } else {
                        url = nil
                    }
                    if let url {
                        Task { @MainActor in
                            app.importReferenceImages(from: [url])
                            if app.showRefPicker { app.closeRefPicker() }
                        }
                    }
                }
            }
        }
        return accepted
    }

    private func installPasteMonitor() {
        removePasteMonitor()
        pasteMonitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { event in
            if event.modifierFlags.contains(.command),
               event.charactersIgnoringModifiers?.lowercased() == "v" {
                let pb = NSPasteboard.general
                // Only intercept ⌘V when the pasteboard carries an image (not plain text).
                let hasText = pb.string(forType: .string)?.isEmpty == false
                if !hasText, app.pasteReferenceImageFromPasteboard() {
                    return nil
                }
            }
            return event
        }
    }

    private func removePasteMonitor() {
        if let monitor = pasteMonitor {
            NSEvent.removeMonitor(monitor)
            pasteMonitor = nil
        }
    }
}

private struct ReferenceChipView: View {
    let filename: String
    let label: String
    let isWarn: Bool
    let paths: Paths
    let onRemove: () -> Void
    @State private var hover = false

    var body: some View {
        HStack(spacing: Theme.s1 + 2) {
            if let nsImg = ImageCache.thumbnail(for: filename, paths: paths) {
                Image(nsImage: nsImg)
                    .resizable()
                    .scaledToFill()
                    .frame(width: 26, height: 26)
                    .clipShape(RoundedRectangle(cornerRadius: 6))
            } else {
                RoundedRectangle(cornerRadius: 6)
                    .fill(Theme.bg)
                    .frame(width: 26, height: 26)
            }
            Text(label)
                .font(Theme.fontXS())
                .foregroundStyle(Theme.muted)
                .lineLimit(1)
            Button(action: onRemove) {
                Image(systemName: "xmark")
                    .font(.system(size: Theme.iconSm - 2, weight: .medium))
                    .foregroundStyle(hover ? Theme.text : Theme.faint)
                    .frame(width: 24, height: 24)
                    .background(RoundedRectangle(cornerRadius: 6).fill(hover ? Theme.raised : .clear))
            }
            .buttonStyle(.qisPlain)
            .opacity(hover ? 1.0 : 0.7)
            .help("Remove")
        }
        .padding(.leading, 3)
        .padding(.trailing, 4)
        .frame(height: Theme.controlH)
        .background(RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.sunken))
        .overlay(
            RoundedRectangle(cornerRadius: Theme.radius)
                .stroke(isWarn ? Theme.warn.opacity(0.55) : Theme.line, lineWidth: 1)
        )
        .onHover { hover = $0 }
    }
}

private struct ModelPickerMenu: View {
    @Bindable var app: AppModel

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            HeaderLabel(text: app.composerMenuTitle)
                .padding(.horizontal, Theme.s2)
                .padding(.top, 6)
                .padding(.bottom, 4)
                .accessibilityIdentifier("composer.menuTitle")
            ForEach(app.composerPickerModels) { entry in
                let bits = app.installedBits(for: entry)
                ModelMenuRow(
                    entry: entry,
                    state: app.installState(for: entry),
                    notPublished: app.isModelNotPublished(entry),
                    installedBits: bits,
                    description: app.modelDescription(entry),
                    isSelected: entry.id == app.composerModel.id,
                    onSelect: {
                        app.selectComposerModel(entry.id)
                    },
                    onInstall: {
                        app.showModelMenu = false
                        app.openModels(forMissing: entry)
                    }
                )
            }
            Rectangle().fill(Theme.line).frame(height: 1).padding(.vertical, 4)
            Button {
                app.showModelMenu = false
                app.openModels()
            } label: {
                HStack {
                    Text("Manage models…")
                        .font(Theme.fontSM())
                        .foregroundStyle(Theme.muted)
                    Spacer()
                    KbdBadge(text: "⌘⇧M")
                }
                .padding(.horizontal, Theme.s2)
                .frame(height: Theme.controlH)
                .contentShape(Rectangle())
            }
            .buttonStyle(.qisPlain)
            .accessibilityIdentifier("composer.manageModels")
        }
        .padding(Theme.s1)
        .frame(width: 420)
        .background(
            RoundedRectangle(cornerRadius: Theme.radiusLg)
                .fill(Theme.raised)
                .shadow(color: .black.opacity(0.75), radius: 28, y: 12)
        )
        .overlay(
            RoundedRectangle(cornerRadius: Theme.radiusLg)
                .stroke(Theme.line, lineWidth: 1)
        )
    }
}

private struct ModelMenuRow: View {
    let entry: ModelEntry
    let state: AppModel.ModelInstallState
    /// Listed but not in the model catalogue yet (LTX-2.5 before its release).
    var notPublished: Bool = false
    let installedBits: Int?
    let description: String
    let isSelected: Bool
    let onSelect: () -> Void
    let onInstall: () -> Void
    @State private var hover = false

    private var isSelectable: Bool {
        entry.status == .available
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: Theme.s2) {
                ModelDot(color: Theme.modelColor(for: entry.family))
                Text(entry.label)
                    .font(Theme.fontSM(.medium))
                    .foregroundStyle(isSelectable ? Theme.text : Theme.faint)
                Spacer(minLength: Theme.s1)
                stateTag
            }
            Group {
                if ContentFilterPolicy.isRequired(modelID: entry.id, family: entry.family) {
                    // ADR 0008 Am. 3: the licence requires the filter; the Settings switch cannot turn it off (mockup: "content filter always on").
                    Text(description) + Text("  ·  ") + Text(Image(systemName: "eye.slash")) + Text(" content filter always on")
                } else {
                    Text(description)
                }
            }
            .font(Theme.fontXS())
            .foregroundStyle(Theme.faint)
            .padding(.leading, 18)
            .lineLimit(2)
            .fixedSize(horizontal: false, vertical: true)
            .accessibilityIdentifier("model.menu.description")
        }
        .padding(.horizontal, Theme.s2)
        .padding(.vertical, 8)
        .background(
            RoundedRectangle(cornerRadius: Theme.radius)
                .fill(isSelected ? Theme.accentTint : (hover && isSelectable ? Theme.hoverOnRaised : .clear))
        )
        .contentShape(RoundedRectangle(cornerRadius: Theme.radius))
        .opacity(isSelectable ? 1.0 : 0.65)
        .onHover { hover = $0 }
        .pointerCursor(isSelectable)
        .onTapGesture {
            if isSelectable {
                onSelect()
            }
        }
        .contextMenu {
            if installedBits == nil, entry.status == .available {
                Button("Get…") { onInstall() }
            }
        }
    }

    @ViewBuilder
    private var stateTag: some View {
        switch state {
        case .loaded:
            Tag(text: installedBits.map { "Loaded · \($0) bits" } ?? "Loaded", style: .live)
        case .onDisk:
            Tag(text: installedBits.map { "On disk · \($0) bits" } ?? "On disk", style: .plain)
        case .notDownloaded:
            Tag(text: notPublished ? "Not available yet" : "Not downloaded", style: .warn)
        case .comingSoon:
            Tag(text: "Coming soon", style: .plain)
        }
    }
}

private struct GenerationSettingsPopover: View {
    @Bindable var app: AppModel

    private var model: ModelEntry { app.selectedModel }
    private var resolved: (width: Int, height: Int, capped: Bool) { app.resolvedSize() }

    private func resolutionLabel(_ mp: Double) -> String {
        if mp < 1.0 { return "512" }
        return "\(Int(mp)) MP"
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            // Aspect
            settingRow("Aspect") {
                SegmentedPill(
                    options: AppModel.aspectOptions,
                    label: { app.displayAspectLabel($0) },
                    selection: $app.aspect,
                    compact: true
                )
            }

            if app.aspect == "Auto" {
                settingRow("") {
                    Text("Auto keeps \(model.label)'s default size")
                        .font(Theme.fontXS())
                        .foregroundStyle(Theme.warn)
                }
            }

            // Orientation (disabled for Auto and 1:1)
            settingRow("Orientation") {
                SegmentedPill(
                    options: ComposerOrientation.allCases,
                    label: { $0.label },
                    selection: $app.orientation,
                    compact: true,
                    disabled: !app.isOrientationEnabled
                )
            }

            // Resolution + resolved size tag
            settingRow("Resolution") {
                HStack(spacing: Theme.s2) {
                    SegmentedPill(
                        options: AppModel.resolutionOptions,
                        label: resolutionLabel,
                        selection: $app.resolutionMP,
                        compact: true
                    )
                    Tag(text: "\(resolved.width)×\(resolved.height)", mono: true)
                }
            }

            if (resolved.capped || model.family == .anima),
               let maxD = model.capabilities.sizeRules.maxDimension {
                settingRow("") {
                    Text("\(model.label) is capped at \(maxD) px per side")
                        .font(Theme.fontXS())
                        .foregroundStyle(Theme.warn)
                }
            }

            // Steps (only when model supports configurable steps)
            if let minS = model.capabilities.stepsMin,
               let maxS = model.capabilities.stepsMax,
               minS < maxS {
                settingRow("Steps") {
                    HStack(spacing: Theme.s2) {
                        Slider(
                            value: Binding(
                                get: { Double(app.steps) },
                                set: { app.steps = Int($0.rounded()) }
                            ),
                            in: Double(minS)...Double(maxS),
                            step: 1
                        )
                        .tint(Theme.accent)
                        Text("\(app.steps)")
                            .font(Theme.mono)
                            .foregroundStyle(Theme.muted)
                            .frame(width: 36, alignment: .trailing)
                    }
                    .frame(height: Theme.controlH)
                }
            }

            // Sampler (only when model supports multiple samplers)
            if model.capabilities.samplers.count > 1 {
                settingRow("Sampler") {
                    SegmentedPill(
                        options: model.capabilities.samplers,
                        label: { $0 },
                        selection: $app.sampler,
                        compact: true
                    )
                }
            }

            // Preset (only when the model has a choice of more than one)
            if model.capabilities.presets.count > 1 {
                settingRow("Preset") {
                    SegmentedPill(
                        options: model.capabilities.presets,
                        label: { app.presetDisplayName($0) },
                        selection: $app.preset,
                        compact: true
                    )
                }
            }

            // Variant (Anima: Aesthetic / Turbo; Fibo 2.0: Dev / Turbo)
            if !model.capabilities.variants.isEmpty {
                settingRow("Variant") {
                    SegmentedPill(
                        options: model.capabilities.variants,
                        label: { app.variantDisplayName($0) },
                        selection: Binding(
                            get: { app.selectedVariant },
                            set: { app.setSelectedVariant($0) }
                        ),
                        compact: true
                    )
                }
            }

            // Guidance (Qwen-Image 2.1)
            if model.capabilities.supportsGuidance {
                let minG = model.capabilities.guidanceMin ?? 0.0
                let maxG = model.capabilities.guidanceMax ?? 10.0
                settingRow("Guidance") {
                    HStack(spacing: Theme.s2) {
                        Slider(value: $app.guidance, in: minG...maxG, step: 0.5)
                            .tint(Theme.accent)
                        Text(String(format: "%.1f", app.guidance))
                            .font(Theme.mono)
                            .foregroundStyle(Theme.muted)
                            .frame(width: 36, alignment: .trailing)
                    }
                    .frame(height: Theme.controlH)
                }
            }

            // Negative prompt (Qwen-Image 2.1)
            if model.capabilities.supportsNegativePrompt {
                settingRow("Negative") {
                    TextField("what to avoid…", text: $app.negativePrompt)
                        .textFieldStyle(.plain)
                        .font(Theme.fontSM())
                        .foregroundStyle(Theme.text)
                        .padding(.horizontal, 2)
                        .frame(height: Theme.controlH)
                        .background(RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.sunken))
                        .overlay(RoundedRectangle(cornerRadius: Theme.radius).stroke(Theme.line, lineWidth: 1))
                }
            }

            // Seed with Random switch
            settingRow("Seed") {
                HStack(spacing: Theme.s2) {
                    QISSwitch(isOn: $app.seedRandom)
                    Text("Random")
                        .font(Theme.fontXS())
                        .foregroundStyle(Theme.faint)
                    TextField("new seed for each image", text: $app.seedText)
                        .textFieldStyle(.plain)
                        .font(Theme.mono)
                        .foregroundStyle(Theme.text)
                        .disabled(app.seedRandom)
                        .padding(.horizontal, 2)
                        .frame(height: Theme.controlH)
                        .background(RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.sunken))
                        .overlay(RoundedRectangle(cornerRadius: Theme.radius).stroke(Theme.line, lineWidth: 1))
                        .opacity(app.seedRandom ? 0.45 : 1.0)
                }
            }
        }
        .padding(Theme.s3)
        .frame(width: 440)
        .background(
            RoundedRectangle(cornerRadius: Theme.radiusLg)
                .fill(Theme.raised)
                .shadow(color: .black.opacity(0.75), radius: 28, y: 12)
        )
        .overlay(
            RoundedRectangle(cornerRadius: Theme.radiusLg)
                .stroke(Theme.line, lineWidth: 1)
        )
    }

    private func settingRow<Content: View>(_ label: String, @ViewBuilder content: () -> Content) -> some View {
        HStack(alignment: .center, spacing: Theme.s2) {
            Text(label)
                .font(Theme.fontSM())
                .foregroundStyle(Theme.muted)
                .frame(width: 80, alignment: .leading)
            content()
            Spacer(minLength: 0)
        }
    }
}


// MARK: - Medium selector (Image | Video)

/// The 72 pt column at the left of the prompt (icon over label, ⌘1 / ⌘2); in the Light Table's compact composer a 32 pt
/// icon-only segmented pair with the labels in tooltips.
private struct MediumSelector: View {
    @Bindable var app: AppModel
    let compact: Bool

    var body: some View {
        if compact {
            HStack(spacing: 2) {
                ForEach(ComposerMedium.allCases, id: \.self) { medium in
                    let on = app.composerMedium == medium
                    Button {
                        app.setComposerMedium(medium)
                    } label: {
                        Image(systemName: medium.symbol)
                            .font(.system(size: Theme.iconSm, weight: .regular))
                            .foregroundStyle(on ? Theme.accent : Theme.faint)
                            .frame(width: 30, height: Theme.controlH - 4)
                            .background(
                                RoundedRectangle(cornerRadius: 6)
                                    .fill(on ? Theme.raised : .clear)
                                    .shadow(color: on ? .black.opacity(0.4) : .clear, radius: 1, y: 1)
                            )
                            .contentShape(Rectangle())
                    }
                    .buttonStyle(.qisPlain)
                    .help(medium.tooltip)
                    .accessibilityLabel(medium.label)
                    .accessibilityIdentifier("composer.medium.\(medium.rawValue)")
                }
            }
            .padding(2)
            .frame(height: Theme.controlH)
            .background(RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.sunken))
            .overlay(RoundedRectangle(cornerRadius: Theme.radius).stroke(Theme.line, lineWidth: 1))
            .trackControlFrame("composer.mediumPair")
        } else {
            VStack(spacing: 4) {
                ForEach(ComposerMedium.allCases, id: \.self) { medium in
                    let on = app.composerMedium == medium
                    Button {
                        app.setComposerMedium(medium)
                    } label: {
                        VStack(spacing: 4) {
                            Image(systemName: medium.symbol)
                                .font(.system(size: Theme.icon, weight: .regular))
                                .foregroundStyle(on ? Theme.accent : Theme.faint)
                            Text(medium.label)
                                .font(Theme.fontXS(on ? .semibold : .regular))
                                .foregroundStyle(on ? Theme.text : Theme.faint)
                        }
                        .frame(width: 72)
                        .frame(maxHeight: .infinity)
                        .background(RoundedRectangle(cornerRadius: Theme.radius).fill(on ? Theme.raised : .clear))
                        .overlay(RoundedRectangle(cornerRadius: Theme.radius).stroke(on ? Theme.line : .clear, lineWidth: 1))
                        .contentShape(RoundedRectangle(cornerRadius: Theme.radius))
                    }
                    .buttonStyle(.qisPlain)
                    .help(medium.tooltip)
                    .accessibilityIdentifier("composer.medium.\(medium.rawValue)")
                    .trackControlFrame("composer.medium.\(medium.rawValue)")
                }
            }
            .frame(width: 72, height: 108)
            .accessibilityElement(children: .contain)
            .accessibilityIdentifier("composer.mediumSelector")
        }
    }
}

// MARK: - Video settings popover (QFM's: aspect, resolution, duration with frames, sound, seed)

private struct VideoSettingsPopover: View {
    @Bindable var app: AppModel

    private var c: VideoComposerState { app.videoComposer }

    var body: some View {
        let spec = c.spec
        VStack(alignment: .leading, spacing: 14) {
            row("Aspect") {
                SegmentedPill(options: VideoAspect.allCases, label: { $0.rawValue }, selection: $app.videoComposer.aspect, compact: true)
            }
            row("Resolution") {
                VStack(alignment: .leading, spacing: Theme.s1) {
                    HStack(spacing: Theme.s2) {
                        SegmentedPill(
                            options: Array(spec.sizes.indices), label: { spec.sizes[$0].label },
                            selection: $app.videoComposer.sizeIndex, compact: true
                        )
                        Tag(text: "\(c.canvas.width)×\(c.canvas.height)", mono: true)
                    }
                    if !c.sizePreset.note.isEmpty {
                        Text(c.sizePreset.note).font(Theme.fontXS()).foregroundStyle(Theme.warn)
                    }
                }
            }
            row("Duration") {
                VStack(alignment: .leading, spacing: Theme.s1) {
                    HStack(spacing: Theme.s2) {
                        SegmentedPill(
                            options: spec.durations.sorted(), label: { "\($0) s" },
                            selection: $app.videoComposer.durationSeconds, compact: true
                        )
                        Tag(text: "\(String(format: "%.2f", c.seconds)) s · \(c.frames) frames", mono: true)
                    }
                    Text("Frame count on the model’s \(spec.grid.step)k + \(spec.grid.offset) grid.")
                        .font(Theme.fontXS()).foregroundStyle(Theme.muted)
                }
            }
            row("Frame rate") {
                HStack(spacing: Theme.s2) {
                    Tag(text: "\(spec.fps) fps", mono: true)
                    Text("fixed for this model").font(Theme.fontXS()).foregroundStyle(Theme.faint)
                }
            }
            if spec.supportsSound {
                row("Sound") {
                    HStack(spacing: Theme.s2) {
                        QISSwitch(isOn: $app.videoComposer.sound)
                        Text(c.sound ? "Generate sound with the clip" : "Silent clip")
                            .font(Theme.fontXS()).foregroundStyle(Theme.faint)
                    }
                }
            }
            if c.model.family == .ltx25 {
                row("Decoder") {
                    VStack(alignment: .leading, spacing: Theme.s1) {
                        SegmentedPill(
                            options: LTXVideoDecoderPreference.allCases, label: { $0.label },
                            selection: $app.videoComposer.decoder, compact: true,
                            isDisabled: { !app.videoDecoderAvailable($0) }
                        )
                        Text(c.decoder == .quality
                             ? "Diffusion decoder: sharper and steadier, about +15 s per 5 s at 768p"
                             : "Conv decoder")
                            .font(Theme.fontXS()).foregroundStyle(Theme.muted)
                        if !app.videoDecoderAvailable(.quality) {
                            Text("Needs the LTX-2.5 update in Models").font(Theme.fontXS()).foregroundStyle(Theme.warn)
                        }
                    }
                }
            }
            row("Seed") {
                HStack(spacing: Theme.s2) {
                    QISSwitch(isOn: $app.videoSeedRandom)
                    Text("Random").font(Theme.fontXS()).foregroundStyle(Theme.faint)
                    TextField("new seed for each clip", text: $app.videoSeedText)
                        .textFieldStyle(.plain)
                        .font(Theme.mono)
                        .foregroundStyle(Theme.text)
                        .disabled(app.videoSeedRandom)
                        .padding(.horizontal, 2)
                        .frame(height: Theme.controlH)
                        .background(RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.sunken))
                        .overlay(RoundedRectangle(cornerRadius: Theme.radius).stroke(Theme.line, lineWidth: 1))
                        .opacity(app.videoSeedRandom ? 0.45 : 1.0)
                }
            }
            Text(spec.refineSteps > 0 ? "Fixed schedule: \(spec.denoiseSteps) + \(spec.refineSteps) steps, no guidance." : "\(spec.stepsNote).")
                .font(Theme.fontXS()).foregroundStyle(Theme.faint)
            Rectangle().fill(Theme.line).frame(height: 1)
            HStack {
                Text(app.videoEstimateText).font(Theme.fontXS()).foregroundStyle(Theme.faint).lineLimit(2)
                Spacer(minLength: Theme.s2)
                Button {
                    app.resetVideoSettings()
                } label: {
                    Text("Reset to defaults")
                }
                .buttonStyle(QISButtonStyle(kind: .normal, size: .s))
                .accessibilityIdentifier("composer.videoSettings.reset")
            }
        }
        .padding(Theme.s3)
        .frame(width: 520)
        .background(
            RoundedRectangle(cornerRadius: Theme.radiusLg)
                .fill(Theme.raised)
                .shadow(color: .black.opacity(0.75), radius: 28, y: 12)
        )
        .overlay(RoundedRectangle(cornerRadius: Theme.radiusLg).stroke(Theme.line, lineWidth: 1))
        .accessibilityIdentifier("composer.videoSettings")
    }

    private func row<Content: View>(_ label: String, @ViewBuilder content: () -> Content) -> some View {
        HStack(alignment: .center, spacing: Theme.s2) {
            Text(label)
                .font(Theme.fontSM())
                .foregroundStyle(Theme.muted)
                .frame(width: 96, alignment: .leading)
            content()
            Spacer(minLength: 0)
        }
    }
}
