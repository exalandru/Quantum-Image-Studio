import AppKit
import QISCore
import SwiftUI

/// Install model sheet implementing `.hermes/mockups/qis-install-model.html` (states A–E)
/// and the `UI-DIRECTION.md` size system (32 pt L buttons, 22 pt tags, 6/10/16/24 spacing, 8/12 radii).
struct InstallModelSheet: View {
    @Bindable var app: AppModel
    let model: ModelEntry

    @State private var selectedBits: Int = 8

    private var ramGB: Double {
        SystemHardware.physicalMemoryGB()
    }

    private var recommendation: InstallRecommendation {
        InstallRecommendation.evaluate(
            model: model,
            footprints: app.installer.footprints,
            physicalMemoryGB: ramGB
        )
    }

    private var isInstallingThisModel: Bool {
        if let prog = app.installProgress, prog.modelID == model.id {
            switch prog.phase {
            case .checkingDisk, .downloading, .waitingForGPU, .converting, .verifying, .cleaningUp:
                return true
            case .completed, .cancelled, .failed:
                return false
            }
        }
        return false
    }

    private var diskCheck: InstallDiskCheck {
        InstallDiskCheck.evaluate(
            model: model,
            bits: selectedBits,
            settings: app.settings,
            footprints: app.installer.footprints
        )
    }

    var body: some View {
        ZStack(alignment: .top) {
            // Dimmed blurred backdrop matching mockup `.dim`
            Color(hex: 0x05070a, opacity: 0.62)
                .ignoresSafeArea()
                .onTapGesture {
                    if !isInstallingThisModel {
                        app.closeInstallSheet()
                    }
                }

            // Sheet card (560 pt wide, top offset 52 pt)
            VStack(alignment: .leading, spacing: 0) {
                headerRow

                if isInstallingThisModel, let prog = app.installProgress {
                    progressSection(prog)
                } else if !recommendation.fits {
                    doesNotFitNote
                } else {
                    precisionSection
                    diskSection
                    if recommendation.isFourBitFallback && selectedBits == 4 {
                        fourBitWarningNote
                    }
                    if !diskCheck.hasEnoughSpace {
                        notEnoughDiskNote
                    } else {
                        infoNote
                    }
                    if !model.gates.isEmpty {
                        gateNote
                    }
                    if let err = app.installError {
                        errorNote(err)
                    }
                }

                footerRow
            }
            .padding(Theme.s4)
            .frame(width: 560)
            .background(
                RoundedRectangle(cornerRadius: Theme.radiusLg)
                    .fill(Theme.panel)
                    .shadow(color: .black.opacity(0.75), radius: 32, y: 12)
            )
            .overlay(
                RoundedRectangle(cornerRadius: Theme.radiusLg)
                    .stroke(Theme.line, lineWidth: 1)
            )
            .padding(.top, Theme.toolbarH)
        }
        .onAppear {
            syncInitialSelection()
        }
        .onChange(of: model.id) { _, _ in
            syncInitialSelection()
        }
    }

    private func syncInitialSelection() {
        if let prog = app.installProgress, prog.modelID == model.id {
            selectedBits = prog.bits
        } else if let rec = recommendation.recommendedBits {
            selectedBits = rec
        } else if let first = model.allowedPrecisions.first {
            selectedBits = first
        }
    }

    // MARK: - Header

    private var headerRow: some View {
        HStack(alignment: .center, spacing: Theme.s3) {
            ZStack {
                RoundedRectangle(cornerRadius: Theme.radius)
                    .fill(Theme.modelColor(for: model.family))
                    .frame(width: 40, height: 40)
                Text(Theme.modelInitial(for: model.family))
                    .font(.system(size: 16, weight: .bold))
                    .foregroundStyle(Theme.bg)
            }

            VStack(alignment: .leading, spacing: 2) {
                Text(
                    app.installState(for: model) == .needsUpdate
                        ? "Update \(model.label)"
                        : (app.installSheetReplacingBits != nil ? "Change precision · \(model.label)" : "Install \(model.label)")
                )
                    .font(.system(size: 17, weight: .semibold))
                    .foregroundStyle(Theme.text)
                if !model.subtitle.isEmpty {
                    Text(model.subtitle)
                        .font(Theme.fontSM())
                        .foregroundStyle(Theme.muted)
                        .lineLimit(2)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)

            Tag(
                text: diskCheck.fromSourceCache
                    ? "Local cache"
                    : "\(Self.formatGB(model.downloadSizeBytes)) to download",
                style: diskCheck.fromSourceCache ? .live : .plain,
                mono: true
            )
            .trackControlFrame("install.headerTag")
        }
        .padding(.bottom, Theme.s3)
    }

    // MARK: - Precision Choices (States A, B, D)

    private var precisionSection: some View {
        VStack(alignment: .leading, spacing: Theme.s1) {
            HeaderLabel(text: "Precision")

            VStack(spacing: Theme.s2) {
                ForEach(recommendation.options) { opt in
                    precisionRow(opt)
                }
            }

            whyLine
                .padding(.top, Theme.s2)
        }
    }

    private func precisionRow(_ opt: PrecisionOption) -> some View {
        let isSelected = opt.fits && selectedBits == opt.bits
        return HStack(alignment: .top, spacing: Theme.s2) {
            // Radio dot
            ZStack {
                Circle()
                    .strokeBorder(
                        isSelected ? Theme.accent : Theme.muted,
                        lineWidth: isSelected ? 5 : 1.5
                    )
                    .frame(width: 16, height: 16)
            }
            .padding(.top, 2)

            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: Theme.s1) {
                    Text("\(opt.bits) bits")
                        .font(Theme.fontMD(.semibold))
                        .foregroundStyle(Theme.text)

                    if opt.isRecommended {
                        Tag(text: "Recommended for this Mac", style: .live)
                    } else if !opt.fits {
                        Tag(text: "Too heavy for this Mac", style: .warn)
                    } else if opt.isFallbackQualityWarning {
                        Tag(text: "Quality may degrade", style: .down)
                    }
                }

                Text(precisionDescription(opt.bits))
                    .font(Theme.fontSM())
                    .foregroundStyle(Theme.muted)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .frame(maxWidth: .infinity, alignment: .leading)

            VStack(alignment: .trailing, spacing: 2) {
                Text("\(opt.footprint.measured ? "" : "~")\(Self.formatGB(opt.footprint.convertedBytes)) on disk")
                Text("\(opt.footprint.measured ? "" : "~")\(Self.formatPeakGB(opt.footprint.peakMemoryGB)) while generating")
            }
            .font(Theme.mono)
            .foregroundStyle(Theme.muted)
            .fixedSize()
        }
        .padding(.horizontal, Theme.s3)
        .padding(.vertical, Theme.s2)
        .background(
            RoundedRectangle(cornerRadius: Theme.radius)
                .fill(isSelected ? Theme.accentTint : Theme.sunken)
        )
        .overlay(
            RoundedRectangle(cornerRadius: Theme.radius)
                .stroke(isSelected ? Theme.accentLine : Theme.line, lineWidth: 1)
        )
        .opacity(opt.fits ? 1.0 : 0.55)
        .contentShape(RoundedRectangle(cornerRadius: Theme.radius))
        .pointerCursor(opt.fits)
        .onTapGesture {
            if opt.fits {
                selectedBits = opt.bits
            }
        }
    }

    private func precisionDescription(_ bits: Int) -> String {
        switch bits {
        case 8:
            return "Closest to the original. Best choice when memory allows it."
        case 6:
            return "Smaller and a little faster to load; differences are hard to see."
        case 4:
            return "Only offered because 6 bits does not fit. Expect softer detail and more artefacts."
        default:
            return ""
        }
    }

    private var whyLine: some View {
        let ramInt = Int(ramGB.rounded())
        let message: String
        if let rec = recommendation.recommendedBits {
            if rec == 8 {
                message = "This Mac has \(ramInt) GB of memory: 8 bits fits with room to spare for your other apps."
            } else if rec == 6 {
                message = "This Mac has \(ramInt) GB of memory: 8 bits is too heavy, so 6 bits is recommended."
            } else {
                message = "This Mac has \(ramInt) GB of memory: neither 8 nor 6 bits fits."
            }
        } else {
            message = "This Mac has \(ramInt) GB of memory."
        }
        return Text(message)
            .font(Theme.fontSM())
            .foregroundStyle(Theme.muted)
    }

    // MARK: - Disk Section (States A, B, D)

    private var diskSection: some View {
        VStack(alignment: .leading, spacing: Theme.s1) {
            HeaderLabel(text: "Disk · \(diskCheck.volumeName) (QIS models folder) · \(Self.formatGB(diskCheck.freeBytes)) free")

            VStack(spacing: 4) {
                diskRow(
                    label: diskCheck.fromSourceCache
                        ? "Download (using read-only local cache)"
                        : "Download (official weights, deleted after conversion)",
                    value: diskCheck.fromSourceCache ? "0 GB" : Self.formatGB(diskCheck.downloadBytes)
                )
                diskRow(
                    label: "Converted model, kept",
                    value: Self.formatGB(diskCheck.convertedBytes)
                )

                Divider()
                    .overlay(Theme.line)
                    .padding(.vertical, 2)

                diskRow(
                    label: "Needed during installation",
                    value: Self.formatGB(diskCheck.neededDuringInstallBytes),
                    emphasize: true
                )
                diskRow(
                    label: "Used once installed",
                    value: Self.formatGB(diskCheck.usedOnceInstalledBytes)
                )
            }
            .padding(.horizontal, Theme.s3)
            .padding(.vertical, Theme.s2)
            .background(
                RoundedRectangle(cornerRadius: Theme.radius)
                    .stroke(Theme.lineSoft, lineWidth: 1)
            )
        }
        .padding(.top, Theme.s3)
    }

    private func diskRow(label: String, value: String, emphasize: Bool = false) -> some View {
        HStack {
            Text(label)
                .font(Theme.fontSM(emphasize ? .medium : .regular))
                .foregroundStyle(emphasize ? Theme.text : Theme.muted)
            Spacer()
            Text(value)
                .font(Theme.mono)
                .foregroundStyle(emphasize ? Theme.text : Theme.muted)
        }
    }

    // MARK: - Progress Section (State C)

    private func progressSection(_ prog: InstallProgress) -> some View {
        VStack(alignment: .leading, spacing: Theme.s2) {
            HeaderLabel(text: "Installing · \(prog.bits) bits")

            VStack(spacing: Theme.s2) {
                // Step 1: Download
                stepRow(
                    state: prog.downloadDone ? .done : (prog.phase == .downloading ? .running : .todo),
                    title: prog.fromSourceCache ? "Using local source cache" : "Download official weights",
                    subtitle: nil,
                    rightText: prog.fromSourceCache
                        ? "cached"
                        : "\(Self.formatGB(prog.bytesDownloaded)) / \(Self.formatGB(prog.downloadTotalBytes))"
                )

                // Step 2: Convert
                let convState: StepVisualState = prog.convertDone
                    ? .done
                    : ((prog.phase == .converting || prog.phase == .waitingForGPU) ? .running : .todo)
                stepRow(
                    state: convState,
                    title: "Convert to \(prog.bits) bits",
                    subtitle: convertSubtitle(prog),
                    rightText: convertRightText(prog)
                )

                // Step 3: Verify & delete originals
                let verState: StepVisualState = prog.verifyDone
                    ? .done
                    : ((prog.phase == .verifying || prog.phase == .cleaningUp) ? .running : .todo)
                stepRow(
                    state: verState,
                    title: prog.fromSourceCache
                        ? "Verify converted files"
                        : "Check and delete the downloaded originals",
                    subtitle: nil,
                    rightText: prog.fromSourceCache
                        ? (prog.verifyDone ? "verified" : "")
                        : "\(Self.formatGB(prog.freedBytes)) freed"
                )
            }

            // Progress bar (6 pt tall)
            GeometryReader { geo in
                ZStack(alignment: .leading) {
                    RoundedRectangle(cornerRadius: 3)
                        .fill(Theme.sunken)
                    RoundedRectangle(cornerRadius: 3)
                        .fill(Theme.accent)
                        .frame(width: max(4, geo.size.width * prog.overallFraction))
                }
            }
            .frame(height: 6)
            .padding(.top, Theme.s1)

            Text("You can close this sheet and keep working: progress stays in the status bar. Generating with another model meanwhile is fine.")
                .font(Theme.fontSM())
                .foregroundStyle(Theme.muted)
                .padding(.top, Theme.s1)
        }
    }

    private enum StepVisualState { case todo, running, done }

    private func stepRow(state: StepVisualState, title: String, subtitle: String?, rightText: String) -> some View {
        HStack(alignment: .top, spacing: Theme.s2) {
            Group {
                switch state {
                case .done:
                    Circle()
                        .fill(Theme.live)
                        .frame(width: 16, height: 16)
                case .running:
                    QISSpinner()
                        .frame(width: 16, height: 16)
                case .todo:
                    Circle()
                        .strokeBorder(Theme.faint, lineWidth: 1.5)
                        .frame(width: 16, height: 16)
                }
            }
            .padding(.top, 2)

            VStack(alignment: .leading, spacing: 2) {
                Text(title)
                    .font(Theme.fontSM())
                    .foregroundStyle(state == .todo ? Theme.faint : Theme.text)
                if let subtitle, !subtitle.isEmpty {
                    Text(subtitle)
                        .font(Theme.fontXS())
                        .foregroundStyle(Theme.muted)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)

            if !rightText.isEmpty {
                Text(rightText)
                    .font(Theme.mono)
                    .foregroundStyle(Theme.muted)
            }
        }
    }

    private func convertSubtitle(_ prog: InstallProgress) -> String? {
        if prog.phase == .waitingForGPU {
            return "Waiting for current generation to finish…"
        }
        guard !prog.convertComponentProgress.isEmpty else {
            if let comp = prog.convertComponent, prog.convertTensors > 0 {
                return "\(comp.replacingOccurrences(of: "_", with: " ")) \(prog.convertTensor) / \(prog.convertTensors) tensors"
            }
            return nil
        }
        let order = ["text_encoder", "transformer", "unconditional_transformer", "vae", "tokenizer"]
        let parts = order.compactMap { key -> String? in
            guard let pair = prog.convertComponentProgress[key] else { return nil }
            let label = key.replacingOccurrences(of: "_", with: " ")
            return "\(label) \(pair.done) / \(pair.total)"
        }
        return parts.isEmpty ? nil : parts.joined(separator: " · ") + " tensors"
    }

    private func convertRightText(_ prog: InstallProgress) -> String {
        if prog.convertDone { return "done" }
        if let eta = prog.etaSeconds, eta >= 1 {
            if eta >= 60 {
                return "~\(Int((eta / 60.0).rounded())) min left"
            }
            return "~\(Int(eta.rounded())) s left"
        }
        if prog.convertBytesWritten > 0 {
            return Self.formatGB(prog.convertBytesWritten)
        }
        return ""
    }

    // MARK: - Notes (Warn / Down / Info)

    private var fourBitWarningNote: some View {
        let sixPeak = app.installer.footprints.footprint(modelID: model.id, bits: 6)?.peakMemoryGB ?? 0
        let ramInt = Int(ramGB.rounded())
        return noteBanner(
            symbol: "exclamationmark.triangle",
            tint: Theme.warnTint,
            foreground: Color(hex: 0xfde68a),
            // The peak alone can be below the RAM: what must fit is the peak plus the margin macOS and the
            // user's other apps need (`FootprintTable.defaultHeadroomGB`), so say both.
            boldPrefix: "6 bits needs ~\(Self.formatPeakGB(sixPeak)) while generating, plus \(Int(app.installer.footprints.headroomGB)) GB kept free for macOS and your other apps; this Mac has \(ramInt) GB. ",
            rest: "It would swap heavily and may be stopped by macOS. 4 bits fits, at a cost in quality. You can switch to 6 or 8 bits later on a bigger Mac — the download starts again."
        )
    }

    private var notEnoughDiskNote: some View {
        let needed = Self.formatGB(diskCheck.neededDuringInstallBytes)
        let free = Self.formatGB(diskCheck.freeBytes)
        let short = Self.formatGB(diskCheck.shortfallBytes)
        var altDetail = ""
        if selectedBits == 8, let sixOpt = recommendation.options.first(where: { $0.bits == 6 && $0.fits }) {
            let sixCheck = InstallDiskCheck.evaluate(
                model: model,
                bits: sixOpt.bits,
                settings: app.settings,
                footprints: app.installer.footprints
            )
            if sixCheck.hasEnoughSpace {
                altDetail = ", or pick 6 bits (\(Self.formatGB(sixCheck.neededDuringInstallBytes)) needed — fits)."
            } else {
                altDetail = ", or pick 6 bits (\(Self.formatGB(sixCheck.neededDuringInstallBytes)) needed — still \(Self.formatGB(sixCheck.shortfallBytes)) short)."
            }
        } else {
            altDetail = "."
        }
        return noteBanner(
            symbol: "internaldrive",
            tint: Theme.downTint,
            foreground: Color(hex: 0xfecaca),
            boldPrefix: "Not enough space on \(diskCheck.volumeName): \(needed) needed, \(free) free. ",
            rest: "Free \(short), choose another models folder in Settings\(altDetail)"
        )
    }

    private var doesNotFitNote: some View {
        let lowBits = recommendation.lowestAllowedBits ?? 4
        let lowPeak = recommendation.lowestAllowedFootprint.map {
            "\($0.measured ? "" : "~")\(Self.formatPeakGB($0.peakMemoryGB))"
        } ?? "more memory"
        let ramInt = Int(ramGB.rounded())
        let minMac = recommendation.minimumMacMemoryGB ?? 48
        return noteBanner(
            symbol: "exclamationmark.triangle",
            tint: Theme.downTint,
            foreground: Color(hex: 0xfecaca),
            boldPrefix: "\(model.label) does not fit this Mac. ",
            rest: "Even in \(lowBits) bits it needs \(lowPeak) while generating; this Mac has \(ramInt) GB. It needs a Mac with at least \(minMac) GB of memory."
        )
    }

    private var infoNote: some View {
        noteBanner(
            symbol: "info.circle",
            tint: Theme.accentTint,
            foreground: Color(hex: 0xcfe8ff),
            boldPrefix: "",
            rest: "QIS converts the official weights on this Mac, once. Nothing is uploaded. Converting takes a few minutes and little memory."
        )
    }

    private func errorNote(_ message: String) -> some View {
        noteBanner(
            symbol: "exclamationmark.triangle",
            tint: Theme.downTint,
            foreground: Color(hex: 0xfecaca),
            boldPrefix: "Installation failed: ",
            rest: message
        )
    }

    private func noteBanner(
        symbol: String,
        tint: Color,
        foreground: Color,
        boldPrefix: String,
        rest: String
    ) -> some View {
        HStack(alignment: .top, spacing: Theme.s2) {
            Image(systemName: symbol)
                .font(.system(size: Theme.icon, weight: .regular))
                .foregroundStyle(foreground)
                .frame(width: Theme.icon, height: Theme.icon)
                .padding(.top, 1)

            (Text(boldPrefix).fontWeight(.semibold) + Text(rest))
                .font(Theme.fontSM())
                .foregroundStyle(foreground)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(.horizontal, Theme.s3)
        .padding(.vertical, Theme.s2)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: Theme.radius).fill(tint))
        .padding(.top, Theme.s3)
    }

    // MARK: - Licence gate (gated models)

    /// The gated repository the note talks about: the one the last probe stopped at, else the first.
    private var activeGate: Gate? {
        app.accessGate ?? model.gates.first
    }

    private var gateVendor: String {
        model.licenceName.replacingOccurrences(of: " Community", with: "")
    }

    /// Says what to do, takes the token, and checks a weight file of every gated repository before anything downloads.
    @ViewBuilder private var gateNote: some View {
        if let gate = activeGate {
            let state = app.accessState
            let ok = state == .ok
            let tint: Color = ok ? Theme.live : (state == .checking || state == .unchecked ? Theme.warn : Theme.down)
            VStack(alignment: .leading, spacing: Theme.s2) {
                HStack(alignment: .top, spacing: Theme.s2) {
                    Image(systemName: ok ? "checkmark.seal" : "key")
                        .font(.system(size: Theme.icon, weight: .regular))
                        .foregroundStyle(tint)
                        .frame(width: Theme.icon, height: Theme.icon)
                        .padding(.top, 1)

                    VStack(alignment: .leading, spacing: 4) {
                        gateMessage(state: state, gate: gate)
                        if !ok {
                            ForEach(model.gates.count > 1 && state != .unchecked && state != .noToken ? [gate] : model.gates, id: \.repoID) { g in
                                Button {
                                    NSWorkspace.shared.open(g.modelPage)
                                } label: {
                                    Text(model.gates.count > 1 ? "Open the model page · \(g.repoID)" : "Open the model page")
                                        .font(Theme.fontXS())
                                        .foregroundStyle(Theme.accent)
                                        .underline()
                                }
                                .buttonStyle(.qisPlain)
                                .help(g.modelPage.absoluteString)
                            }
                        }
                        if state == .noToken {
                            Text("Paste your Hugging Face access token first: \(model.label) is licence-gated.")
                                .foregroundStyle(Theme.down)
                        }
                    }
                    .font(Theme.fontSM())
                    .foregroundStyle(Theme.text)
                    .fixedSize(horizontal: false, vertical: true)
                    Spacer(minLength: 0)
                }

                if !ok {
                    HStack(spacing: Theme.s2) {
                        SecureField(
                            app.tokenIsSet ? "hf_… (a token is in the Keychain)" : "hf_…",
                            text: $app.tokenField
                        )
                        .textFieldStyle(.plain)
                        .font(Theme.mono)
                        .foregroundStyle(Theme.text)
                        .padding(.horizontal, Theme.s2)
                        .frame(height: 32)
                        .background(RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.sunken))
                        .overlay(
                            RoundedRectangle(cornerRadius: Theme.radius)
                                .stroke(app.tokenOutlined ? Theme.down : Theme.line, lineWidth: 1)
                        )
                        .onSubmit { Task { await app.checkAccess() } }
                        .accessibilityIdentifier("install.tokenField")
                        .trackControlFrame("install.tokenField")

                        Button {
                            Task { await app.checkAccess() }
                        } label: {
                            Text(state == .checking ? "Checking…" : "Check access")
                                .lineLimit(1)
                                .fixedSize()
                        }
                        .buttonStyle(QISButtonStyle(kind: .normal, size: .l))
                        .disabled(state == .checking)
                        .accessibilityIdentifier("install.checkAccess")
                        .trackControlFrame("install.checkAccess")
                    }
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(Theme.s3)
            .background(RoundedRectangle(cornerRadius: Theme.radiusLg).fill(tint.opacity(0.16)))
            .overlay(
                RoundedRectangle(cornerRadius: Theme.radiusLg)
                    .stroke(app.tokenOutlined ? Theme.down : Color.clear, lineWidth: 1)
            )
            .padding(.top, Theme.s3)
        }
    }

    private func gateMessage(state: AccessState, gate: Gate) -> Text {
        switch state {
        case .ok:
            return Text("Access confirmed. ").fontWeight(.semibold)
                + Text("This token can download the \(model.label) weights.")
        case .checking:
            return Text("Checking access…").fontWeight(.semibold)
        case .licenceNotAccepted:
            return Text("Licence not accepted for \(gate.repoID) (403). ").fontWeight(.semibold)
                + Text("The token is valid, but the licence has not been accepted on that model page yet. Accept it, then check again.")
        case .tokenInvalid:
            return Text("The token was not accepted (401). ").fontWeight(.semibold)
                + Text("Hugging Face does not know it. Paste a valid access token (read) and check again.")
        case .network(let message):
            return Text("Could not reach Hugging Face. ").fontWeight(.semibold)
                + Text("\(message) Check the connection, then check again.")
        case .unexpected(let status, let host):
            return Text("Unexpected answer (\(status)) from \(host) for \(gate.repoID). ").fontWeight(.semibold)
                + Text("Try again in a moment.")
        case .unchecked, .noToken:
            let repos = model.gates.count > 1 ? "Open each model page" : "Open the model page"
            return Text("\(gateVendor) asks every user to accept its licence before downloading.\n").fontWeight(.semibold)
                + Text("1. \(repos) and accept the licence with your Hugging Face account. "
                       + "2. Paste an access token (read) below; it is kept in the macOS Keychain.")
        }
    }

    // MARK: - Footer Actions

    private var footerRow: some View {
        HStack(spacing: Theme.s2) {
            if !model.licenceName.isEmpty {
                HStack(spacing: 4) {
                    Text("Licence: \(model.licenceName)")
                        .font(Theme.fontXS())
                        .foregroundStyle(Theme.faint)
                    if let urlStr = model.licenceURL, let url = URL(string: urlStr) {
                        Text("·")
                            .font(Theme.fontXS())
                            .foregroundStyle(Theme.faint)
                        Button("read") {
                            NSWorkspace.shared.open(url)
                        }
                        .buttonStyle(.qisPlain)
                        .font(Theme.fontXS())
                        .foregroundStyle(Theme.accent)
                    }
                }
            }

            Spacer(minLength: Theme.s2)

            if isInstallingThisModel {
                Button {
                    app.cancelInstall()
                } label: {
                    Text("Cancel installation")
                        .lineLimit(1)
                        .fixedSize()
                }
                .buttonStyle(QISButtonStyle(kind: .danger, size: .l))
                .accessibilityIdentifier("install.cancel")
                .trackControlFrame("install.cancel")

                Button {
                    app.hideInstallSheetToBackground()
                } label: {
                    Text("Continue in background")
                        .lineLimit(1)
                        .fixedSize()
                }
                .buttonStyle(QISButtonStyle(kind: .normal, size: .l))
                .accessibilityIdentifier("install.background")
                .trackControlFrame("install.background")
            } else if !recommendation.fits {
                Button("Close") {
                    app.closeInstallSheet()
                }
                .buttonStyle(QISButtonStyle(kind: .normal, size: .l))
                .accessibilityIdentifier("install.close")
                .trackControlFrame("install.close")
            } else if !diskCheck.hasEnoughSpace {
                Button("Cancel") {
                    app.closeInstallSheet()
                }
                .buttonStyle(QISButtonStyle(kind: .normal, size: .l))
                .accessibilityIdentifier("install.cancel")
                .trackControlFrame("install.cancel")

                Button("Choose another folder…") {
                    app.chooseModelsDirectoryAndSave()
                }
                .buttonStyle(QISButtonStyle(kind: .primary, size: .l))
                .accessibilityIdentifier("install.chooseFolder")
                .trackControlFrame("install.chooseFolder")
            } else {
                Button("Cancel") {
                    app.closeInstallSheet()
                }
                .buttonStyle(QISButtonStyle(kind: .normal, size: .l))
                .accessibilityIdentifier("install.cancel")
                .trackControlFrame("install.cancel")

                Button("Install · \(selectedBits) bits") {
                    app.startInstall(
                        model: model,
                        bits: selectedBits,
                        replacingBits: app.installSheetReplacingBits
                    )
                }
                .buttonStyle(QISButtonStyle(kind: .primary, size: .l))
                .accessibilityIdentifier("install.confirm")
                .trackControlFrame("install.confirm")
            }
        }
        .padding(.top, Theme.s4)
    }

    // MARK: - Formatting

    static func formatGB(_ bytes: Int64) -> String {
        let gb = Double(bytes) / 1_000_000_000.0
        if gb >= 100 {
            return String(format: "%.0f GB", gb)
        }
        return String(format: "%.1f GB", gb)
    }

    static func formatPeakGB(_ gb: Double) -> String {
        if gb >= 10 {
            return String(format: "%.0f GB", gb.rounded())
        }
        return String(format: "%.1f GB", gb)
    }
}
