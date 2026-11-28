import QISCore
import SwiftUI

struct ComposerView: View {
    @Bindable var app: AppModel

    private var model: ModelEntry { app.selectedModel }

    var body: some View {
        VStack(alignment: .leading, spacing: Theme.s2) {
            if let initFile = app.composerInitImageFilename, model.capabilities.supportsImageToImage {
                HStack(spacing: Theme.s2) {
                    HStack(spacing: Theme.s1) {
                        if let nsImg = ImageCache.thumbnail(for: initFile, paths: app.paths) {
                            Image(nsImage: nsImg)
                                .resizable()
                                .scaledToFill()
                                .frame(width: 22, height: 22)
                                .clipShape(RoundedRectangle(cornerRadius: 4))
                        } else {
                            RoundedRectangle(cornerRadius: 4)
                                .fill(Theme.bg)
                                .frame(width: 22, height: 22)
                        }
                        Text("Refining")
                            .font(Theme.fontSM(.medium))
                            .foregroundStyle(Theme.text)
                        Text(String(format: "strength %.2g", app.composerInitStrength))
                            .font(Theme.mono)
                            .foregroundStyle(Theme.muted)
                        Button {
                            app.clearComposerInitImage()
                        } label: {
                            Image(systemName: "xmark")
                                .font(.system(size: Theme.iconSm - 2, weight: .medium))
                                .foregroundStyle(Theme.muted)
                                .frame(width: 20, height: 20)
                        }
                        .buttonStyle(.plain)
                        .help("Clear source image")
                        .accessibilityIdentifier("composer.initChip.clear")
                    }
                    .padding(.leading, 5)
                    .padding(.trailing, 6)
                    .frame(height: Theme.controlH)
                    .background(RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.sunken))
                    .overlay(RoundedRectangle(cornerRadius: Theme.radius).stroke(Theme.line, lineWidth: 1))
                    .accessibilityIdentifier("composer.initChip")
                    Spacer()
                }
            }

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
                    .frame(minWidth: 200)
                    .frame(height: Theme.controlH)
                    .background(RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.sunken))
                    .overlay(RoundedRectangle(cornerRadius: Theme.radius).stroke(Theme.line, lineWidth: 1))
                }
                .buttonStyle(.plain)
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
                    .buttonStyle(.plain)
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
                    .buttonStyle(.plain)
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

                // Generate button (never disabled; states what is missing)
                Button {
                    app.submitGenerate()
                } label: {
                    HStack(spacing: Theme.s1) {
                        Text(app.generateButtonTitle)
                        if app.generateErrorLabel == nil
                            && app.installState(for: model) != .notDownloaded {
                            KbdBadge(text: "⌘↩", dark: true)
                        }
                    }
                    .frame(minWidth: 132)
                }
                .buttonStyle(QISButtonStyle(kind: .primary, size: .l))
                .accessibilityIdentifier("composer.generate")
                .trackControlFrame("composer.generate")
            }
        }
        .padding(Theme.s2 + 2)
        .frame(maxWidth: 880)
        .background(
            RoundedRectangle(cornerRadius: Theme.radiusXl)
                .fill(Theme.panel.opacity(0.92))
                .shadow(color: .black.opacity(0.75), radius: 32, y: 14)
        )
        .overlay(
            RoundedRectangle(cornerRadius: Theme.radiusXl)
                .stroke(Theme.line, lineWidth: 1)
        )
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
                    description: app.modelDescription(entry),
                    isSelected: entry.id == app.selectedModelID,
                    onSelect: {
                        app.selectModel(entry.id)
                    },
                    onChangePrecision: {
                        app.openInstallSheet(for: entry, replacingBits: bits)
                    },
                    onRemove: {
                        app.confirmRemoveModel(entry)
                    },
                    onInstall: {
                        app.openInstallSheet(for: entry)
                    }
                )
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
    let description: String
    let isSelected: Bool
    let onSelect: () -> Void
    let onChangePrecision: () -> Void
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
                    .help("Model options")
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
                .fill(isSelected ? Theme.accentTint : (hover && isSelectable ? Theme.fieldset : .clear))
        )
        .contentShape(RoundedRectangle(cornerRadius: Theme.radius))
        .opacity(isSelectable ? 1.0 : 0.65)
        .onHover { hover = $0 }
        .onTapGesture {
            if isSelectable {
                onSelect()
            }
        }
        .contextMenu {
            if installedBits != nil {
                Button("Change precision…") { onChangePrecision() }
                Divider()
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

            // Anima variant (Aesthetic / Turbo)
            if !model.capabilities.variants.isEmpty {
                settingRow("Variant") {
                    SegmentedPill(
                        options: model.capabilities.variants,
                        label: { app.variantDisplayName($0) },
                        selection: Binding(
                            get: { app.animaVariant },
                            set: { app.setAnimaVariant($0) }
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
