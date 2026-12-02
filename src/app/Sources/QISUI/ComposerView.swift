import AppKit
import QISCore
import SwiftUI
import UniformTypeIdentifiers

struct ComposerView: View {
    @Bindable var app: AppModel
    @State private var isDropTargeted = false
    @State private var pasteMonitor: Any?

    private var model: ModelEntry { app.selectedModel }

    var body: some View {
        VStack(alignment: .leading, spacing: Theme.s1 + 2) {
            contextRow

            VStack(alignment: .leading, spacing: Theme.s2) {
                // Prompt input
                // A growing TextField, not a TextEditor: NSTextView draws a legacy scroller track when the
                // system shows scroll bars always (mouse attached), and SwiftUI cannot hide it.
                TextField("", text: $app.prompt, prompt: Text("Describe the image…").foregroundStyle(Theme.faint), axis: .vertical)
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

                // Controls row
                HStack(spacing: Theme.s2) {
                    // Model picker button + upward menu
                    Button {
                        app.showModelMenu.toggle()
                        app.showSettingsPopover = false
                        app.showQueuePopover = false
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
                        .frame(minWidth: 168)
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

                    // Generation settings button + upward popover
                    Button {
                        app.showSettingsPopover.toggle()
                        app.showModelMenu = false
                        app.showQueuePopover = false
                    } label: {
                        HStack(spacing: Theme.s1) {
                            Image(systemName: "slider.horizontal.3")
                                .font(.system(size: Theme.icon, weight: .regular))
                                .foregroundStyle(Theme.muted)
                            Text(app.composerSettingsSummary)
                                .font(Theme.fontSM())
                                .foregroundStyle(Theme.text)
                                .lineLimit(1)
                        }
                    }
                    .buttonStyle(QISButtonStyle(kind: .normal, size: .l))
                    .accessibilityIdentifier("composer.settings")
                    .trackControlFrame("composer.settings")
                    .help("Size, steps, seed")
                    .overlay(alignment: .bottomLeading) {
                        if app.showSettingsPopover {
                            GenerationSettingsPopover(app: app)
                                .offset(y: -(Theme.controlH + 8))
                                .zIndex(25)
                        }
                    }

                    Spacer(minLength: Theme.s1)

                    // "N images" stepper (1...16), height 32 pt
                    HStack(spacing: 0) {
                        Button {
                            app.adjustImageCount(-1)
                        } label: {
                            Image(systemName: "minus")
                                .font(.system(size: Theme.icon, weight: .regular))
                                .foregroundStyle(app.imageCount > 1 ? Theme.muted : Theme.faint)
                                .frame(width: Theme.controlH, height: Theme.controlH)
                        }
                        .buttonStyle(.qisPlain)
                        .disabled(app.imageCount <= 1)
                        .accessibilityIdentifier("composer.stepperMinus")

                        Text("\(app.imageCount) image\(app.imageCount == 1 ? "" : "s")")
                            .font(Theme.fontSM())
                            .foregroundStyle(Theme.text)
                            .frame(minWidth: 64)

                        Button {
                            app.adjustImageCount(1)
                        } label: {
                            Image(systemName: "plus")
                                .font(.system(size: Theme.icon, weight: .regular))
                                .foregroundStyle(app.imageCount < 16 ? Theme.muted : Theme.faint)
                                .frame(width: Theme.controlH, height: Theme.controlH)
                        }
                        .buttonStyle(.qisPlain)
                        .disabled(app.imageCount >= 16)
                        .accessibilityIdentifier("composer.stepperPlus")
                    }
                    .frame(height: Theme.controlH)
                    .background(RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.sunken))
                    .overlay(RoundedRectangle(cornerRadius: Theme.radius).stroke(Theme.line, lineWidth: 1))
                    .accessibilityElement(children: .contain)
                    .accessibilityIdentifier("composer.stepper")
                    .trackControlFrame("composer.stepper")
                    .help("Images per prompt (1–16)")

                    // Enhance toggle (per mockup, right before Generate; locked on for Ideogram 4)
                    Button {
                        app.toggleEnhance()
                    } label: {
                        HStack(spacing: Theme.s1) {
                            Image(systemName: "sparkles")
                                .font(.system(size: Theme.icon, weight: .regular))
                            Text("Enhance")
                                .lineLimit(1)
                            if app.isEnhanceLockedForSelectedModel {
                                Image(systemName: "lock.fill")
                                    .font(.system(size: 11, weight: .regular))
                                    .opacity(0.85)
                            }
                        }
                    }
                    .buttonStyle(QISButtonStyle(kind: app.isEnhanceEffectiveOn ? .on : .normal, size: .l))
                    .fixedSize(horizontal: true, vertical: false)
                    .accessibilityIdentifier("composer.enhance")
                    .trackControlFrame("composer.enhance")
                    .help(app.enhanceToggleTooltip)

                    // Generate button (never disabled; states what is missing)
                    Button {
                        app.submitGenerate()
                    } label: {
                        HStack(spacing: Theme.s1) {
                            Text(app.generateButtonTitle)
                                .lineLimit(1)
                            if app.generateErrorLabel == nil
                                && app.installState(for: model) != .notDownloaded
                                && app.installState(for: model) != .needsUpdate
                                && !(Catalogue.referenceImageBehavior(for: model) == .unsupported && !app.composerReferenceFilenames.isEmpty) {
                                KbdBadge(text: "⌘↩", dark: true)
                            }
                        }
                        .frame(minWidth: 120)
                    }
                    .buttonStyle(QISButtonStyle(kind: .primary, size: .l))
                    .fixedSize(horizontal: true, vertical: false)
                    .accessibilityIdentifier("composer.generate")
                    .trackControlFrame("composer.generate")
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
        .frame(maxWidth: 880)
        .onDrop(of: [.fileURL, .image], isTargeted: $isDropTargeted) { providers in
            handleDrop(providers: providers)
        }
        .onAppear { installPasteMonitor() }
        .onDisappear { removePasteMonitor() }
    }

    private var contextRow: some View {
        let behavior = Catalogue.referenceImageBehavior(for: model)
        let isExcess = app.isReferenceChipExcessOrIgnored
        return HStack(spacing: Theme.s2) {
            HeaderLabel(text: "Context")

            if !app.composerReferenceFilenames.isEmpty {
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
                openReferenceImagePicker()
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
            .help("Add reference image (or drag & drop / paste ⌘V)")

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
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("composer.contextRow")
        .trackControlFrame("composer.contextRow")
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

    private func openReferenceImagePicker() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = true
        panel.allowedContentTypes = [.png, .jpeg, .webP, .tiff, .heic]
        panel.prompt = "Add"
        if panel.runModal() == .OK {
            app.importReferenceImages(from: panel.urls)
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
            ForEach(app.pickerModels) { entry in
                let bits = app.installedBits(for: entry)
                ModelMenuRow(
                    entry: entry,
                    state: app.installState(for: entry),
                    installedBits: bits,
                    canDeleteOriginalWeights: app.canDeleteOriginalWeights(for: entry),
                    forceMenuOpen: app.forceOpenRowMenuModelID == entry.id,
                    description: app.modelDescription(entry),
                    isSelected: entry.id == app.selectedModelID,
                    onSelect: {
                        app.selectModel(entry.id)
                    },
                    onChangePrecision: {
                        app.openInstallSheet(for: entry, replacingBits: bits)
                    },
                    onDeleteOriginalWeights: {
                        app.confirmDeleteOriginalWeights(entry)
                    },
                    onRemove: {
                        app.confirmRemoveModel(entry)
                    },
                    onInstall: {
                        app.openInstallSheet(for: entry)
                    }
                )
                .zIndex(app.forceOpenRowMenuModelID == entry.id ? 10 : 0)
            }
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
    let installedBits: Int?
    let canDeleteOriginalWeights: Bool
    let forceMenuOpen: Bool
    let description: String
    let isSelected: Bool
    let onSelect: () -> Void
    let onChangePrecision: () -> Void
    let onDeleteOriginalWeights: () -> Void
    let onRemove: () -> Void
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
                if installedBits != nil {
                    Menu {
                        Button("Change precision…") {
                            onChangePrecision()
                        }
                        Divider()
                        if canDeleteOriginalWeights {
                            Button("Delete original weights…", role: .destructive) {
                                onDeleteOriginalWeights()
                            }
                        }
                        Button("Remove", role: .destructive) {
                            onRemove()
                        }
                    } label: {
                        Image(systemName: "ellipsis")
                            .font(.system(size: Theme.iconSm, weight: .regular))
                            .foregroundStyle(Theme.muted)
                            .frame(width: Theme.tagH, height: Theme.tagH)
                            .contentShape(Rectangle())
                    }
                    .menuStyle(.borderlessButton)
                    .menuIndicator(.hidden)
                    .fixedSize()
                    .pointerCursor()
                    .help("Model options")
                    .overlay(alignment: .topTrailing) {
                        if forceMenuOpen {
                            VStack(alignment: .leading, spacing: 2) {
                                Text("Change precision…")
                                    .font(Theme.fontSM())
                                    .foregroundStyle(Theme.text)
                                    .padding(.horizontal, 10)
                                    .padding(.vertical, 5)
                                    .frame(maxWidth: .infinity, alignment: .leading)
                                Divider()
                                    .overlay(Theme.line)
                                    .padding(.vertical, 2)
                                if canDeleteOriginalWeights {
                                    Text("Delete original weights…")
                                        .font(Theme.fontSM())
                                        .foregroundStyle(Theme.down)
                                        .padding(.horizontal, 10)
                                        .padding(.vertical, 5)
                                        .frame(maxWidth: .infinity, alignment: .leading)
                                        .background(RoundedRectangle(cornerRadius: 6).fill(Theme.downTint))
                                }
                                Text("Remove")
                                    .font(Theme.fontSM())
                                    .foregroundStyle(Theme.down)
                                    .padding(.horizontal, 10)
                                    .padding(.vertical, 5)
                                    .frame(maxWidth: .infinity, alignment: .leading)
                            }
                            .padding(5)
                            .frame(width: 210)
                            .background(
                                RoundedRectangle(cornerRadius: Theme.radius)
                                    .fill(Theme.panel)
                                    .shadow(color: .black.opacity(0.8), radius: 18, y: 8)
                            )
                            .overlay(
                                RoundedRectangle(cornerRadius: Theme.radius)
                                    .stroke(Theme.line, lineWidth: 1)
                            )
                            .offset(x: 214, y: -4)
                        }
                    }
                }
            }
            Text(description)
                .font(Theme.fontXS())
                .foregroundStyle(Theme.faint)
                .padding(.leading, 18)
                .lineLimit(1)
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
            if installedBits != nil {
                Button("Change precision…") { onChangePrecision() }
                Divider()
                if canDeleteOriginalWeights {
                    Button("Delete original weights…", role: .destructive) { onDeleteOriginalWeights() }
                }
                Button("Remove", role: .destructive) { onRemove() }
            } else if entry.status == .available {
                Button("Install…") { onInstall() }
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
        case .needsUpdate:
            Tag(text: "Needs update", style: .warn)
        case .notDownloaded:
            Tag(text: "Not downloaded", style: .warn)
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

            // Ideogram 4 preset
            if !model.capabilities.presets.isEmpty {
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
                        .padding(.horizontal, Theme.s2)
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
                        .padding(.horizontal, Theme.s2)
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
