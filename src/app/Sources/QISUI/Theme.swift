import AppKit
import QISCore
import SwiftUI

extension Color {
    init(hex: UInt32, opacity: Double = 1) {
        self.init(
            .sRGB,
            red: Double((hex >> 16) & 0xff) / 255,
            green: Double((hex >> 8) & 0xff) / 255,
            blue: Double(hex & 0xff) / 255,
            opacity: opacity
        )
    }
}

/// Lightweight runtime registry used by `qis-verify` to record exact rendered frames.
@MainActor
public final class ControlFrameRegistry {
    public static let shared = ControlFrameRegistry()
    public var frames: [String: CGRect] = [:]
    /// Controls whose position is read when asked (`controlFrame`), for those that scroll.
    var probes: [String: FrameProbe] = [:]

    /// Where a probed control is in the window now; nil when it is not on screen.
    public func controlFrame(_ id: String) -> CGRect? { probes[id]?.windowFrame }
}

extension View {
    func trackControlFrame(_ id: String) -> some View {
        background(
            GeometryReader { geo in
                Color.clear
                    .onAppear {
                        ControlFrameRegistry.shared.frames[id] = geo.frame(in: .global)
                    }
                    .onChange(of: geo.size) { _, _ in
                        ControlFrameRegistry.shared.frames[id] = geo.frame(in: .global)
                    }
            }
        )
    }
}

extension View {
    /// Pointing-hand cursor over a clickable control (the mockups' `cursor: pointer`).
    @ViewBuilder
    func pointerCursor(_ enabled: Bool = true) -> some View {
        if #available(macOS 15.0, *) {
            pointerStyle(enabled ? .link : nil)
        } else {
            onContinuousHover { phase in
                guard enabled else { return }
                switch phase {
                case .active: NSCursor.pointingHand.set()
                case .ended: NSCursor.arrow.set()
                }
            }
        }
    }

    /// Left-right resize cursor (sidebar resize handle).
    @ViewBuilder
    func horizontalResizeCursor() -> some View {
        if #available(macOS 15.0, *) {
            pointerStyle(.columnResize)
        } else {
            onContinuousHover { phase in
                switch phase {
                case .active: NSCursor.resizeLeftRight.set()
                case .ended: NSCursor.arrow.set()
                }
            }
        }
    }
}

/// `.plain` with the pointing-hand cursor: every bare clickable control in QIS uses this, never `.plain`.
struct QISPlainButtonStyle: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        QISPlainButtonBody(configuration: configuration)
    }
}

private struct QISPlainButtonBody: View {
    let configuration: ButtonStyle.Configuration
    @Environment(\.isEnabled) private var isEnabled

    var body: some View {
        configuration.label
            .opacity(configuration.isPressed ? 0.75 : 1.0)
            .pointerCursor(isEnabled)
    }
}

extension ButtonStyle where Self == QISPlainButtonStyle {
    static var qisPlain: QISPlainButtonStyle { QISPlainButtonStyle() }
}

/// Design tokens ported directly from `.hermes/mockups/qis-main.html` `:root` and `UI-DIRECTION.md`.
enum Theme {
    // Surfaces & lines
    static let bg = Color(hex: 0x0d1117)
    static let panel = Color(hex: 0x151b24)
    static let raised = Color(hex: 0x1c242f)
    static let sunken = Color(hex: 0x10151c)
    static let line = Color(hex: 0x232c3a)
    static let lineSoft = Color(hex: 0x1a212b)
    static let fieldset = Color(hex: 0x1b2330)
    /// Row hover on `raised` surfaces (menus, popovers): `fieldset` is darker than `raised` there.
    static let hoverOnRaised = Color(hex: 0x2a3546)

    // Text
    static let text = Color(hex: 0xe8edf5)
    static let muted = Color(hex: 0x93a1b5)
    static let faint = Color(hex: 0x5f6d80)

    // Semantic colours
    static let accent = Color(hex: 0x5eb8ff)
    static let accentLine = Color(hex: 0x1d6fb8)
    static let live = Color(hex: 0x4ade80)
    static let warn = Color(hex: 0xfbbf24)
    static let down = Color(hex: 0xf87171)

    // Tints
    static let liveTint = Color(hex: 0x4ade80, opacity: 0.15)
    static let warnTint = Color(hex: 0xfacc15, opacity: 0.15)
    static let downTint = Color(hex: 0xf87171, opacity: 0.15)
    static let accentTint = Color(hex: 0x5eb8ff, opacity: 0.16)

    // Model colours
    static let modelQwen = Color(hex: 0xa78bfa)
    static let modelKrea = Color(hex: 0x5eb8ff)
    static let modelFlux = Color(hex: 0x34d399)
    static let modelAnima = Color(hex: 0xf472b6)
    static let modelEsr = Color(hex: 0x4ade80)
    static let modelIdeogram = Color(hex: 0xc084fc)
    static let modelH3 = Color(hex: 0xfb923c)

    // Spacing scale (strictly 6 / 10 / 16 / 24 / 36)
    static let s1: CGFloat = 6
    static let s2: CGFloat = 10
    static let s3: CGFloat = 16
    static let s4: CGFloat = 24
    static let s5: CGFloat = 36

    // Radii (strictly 8 / 12 / 18)
    static let radius: CGFloat = 8
    static let radiusLg: CGFloat = 12
    static let radiusXl: CGFloat = 18

    // Control & chrome heights (contract from UI-DIRECTION.md)
    static let controlH: CGFloat = 32
    static let controlSm: CGFloat = 28
    static let icon: CGFloat = 18
    static let iconSm: CGFloat = 14
    static let tagH: CGFloat = 22
    static let toolbarH: CGFloat = 52
    static let statusH: CGFloat = 30
    static let projectRowH: CGFloat = 56
    static let railWCollapsed: CGFloat = 80

    // Typography
    static func fontXS(_ w: Font.Weight = .regular) -> Font { .system(size: 12, weight: w) }
    static func fontSM(_ w: Font.Weight = .regular) -> Font { .system(size: 13, weight: w) }
    static func fontMD(_ w: Font.Weight = .regular) -> Font { .system(size: 14, weight: w) }
    static let mono = Font.system(size: 12, design: .monospaced)
    static let kbdMono = Font.system(size: 11, design: .monospaced)

    static func modelColor(for family: ModelFamily) -> Color {
        switch family {
        case .krea2: return modelKrea
        case .ideogram46: return modelIdeogram
        case .h3image: return modelH3
        case .qwen21, .qwen: return modelQwen
        case .flux3: return modelFlux
        case .anima: return modelAnima
        case .fibo2: return Color(red: 0.90, green: 0.48, blue: 0.24)
        case .moss: return Color(red: 0.36, green: 0.78, blue: 0.56)
        case .realesrgan: return modelEsr
        case .ltx25: return Color(red: 0.42, green: 0.55, blue: 0.95)
        case .wan22: return Color(red: 0.29, green: 0.87, blue: 0.50)     // the accepted mockup's `--m-ti2v` #4ade80
        case .sd35, .unknown: return muted
        }
    }

    static func modelInitial(for family: ModelFamily) -> String {
        switch family {
        case .krea2: return "K"
        case .ideogram46: return "I"
        case .h3image: return "H"
        case .qwen21, .qwen: return "Q"
        case .flux3: return "F"
        case .anima: return "A"
        case .fibo2: return "B"
        case .moss: return "M"
        case .realesrgan: return "R"
        case .ltx25: return "L"
        case .wan22: return "W"
        case .sd35, .unknown: return "M"
        }
    }

    static func modelColor(forModelID id: String) -> Color {
        // the mockup gives the A14B row its own accent (`--m-a14b` #a78bfa) next to TI2V-5B's green
        if id == VideoCatalogue.wanI2VStoreModelID { return Color(red: 0.655, green: 0.545, blue: 0.98) }
        if id == VideoCatalogue.skyreelsR2VStoreModelID { return Color(red: 0.98, green: 0.62, blue: 0.25) }     // SkyReels: its own accent, next to the Wan green and violet
        return modelColor(for: Catalogue.resolveForHistory(modelID: id).family)
    }
}

// MARK: - Reusable Controls (strictly L = 32 pt, S = 28 pt, Tag = 22 pt)

enum TagStyle { case plain, live, warn, down, acc }

struct Tag: View {
    let text: String
    var style: TagStyle = .plain
    var mono = false
    var dotColor: Color? = nil
    var systemImage: String? = nil

    var body: some View {
        HStack(spacing: Theme.s1) {
            if let dotColor {
                ModelDot(color: dotColor)
            }
            if let systemImage {
                Image(systemName: systemImage)
                    .font(.system(size: 11, weight: .regular))
                    .foregroundStyle(fg)
            }
            Text(text)
                .font(mono ? Theme.mono : Theme.fontXS())
                .foregroundStyle(fg)
                .lineLimit(1)
        }
        .padding(.horizontal, 9)
        .frame(height: Theme.tagH)
        .background(Capsule().fill(bg))
        .fixedSize()
    }

    private var fg: Color {
        switch style {
        case .plain: return Theme.muted
        case .live: return Theme.live
        case .warn: return Theme.warn
        case .down: return Theme.down
        case .acc: return Theme.accent
        }
    }

    private var bg: Color {
        switch style {
        case .plain: return Theme.raised
        case .live: return Theme.liveTint
        case .warn: return Theme.warnTint
        case .down: return Theme.downTint
        case .acc: return Theme.accentTint
        }
    }
}

struct ModelDot: View {
    let color: Color
    var body: some View {
        RoundedRectangle(cornerRadius: 2)
            .fill(color)
            .frame(width: 8, height: 8)
    }
}

struct HeaderLabel: View {
    let text: String
    var body: some View {
        Text(text.uppercased())
            .font(.system(size: 12, weight: .semibold))
            .tracking(0.96)
            .foregroundStyle(Theme.faint)
            .lineLimit(1)
    }
}

struct KbdBadge: View {
    let text: String
    var dark = false
    var body: some View {
        Text(text)
            .font(Theme.kbdMono)
            .foregroundStyle(dark ? Color(hex: 0x06121f, opacity: 0.65) : Theme.faint)
            .padding(.horizontal, 5)
            .padding(.vertical, 1)
            .overlay(
                RoundedRectangle(cornerRadius: 5)
                    .stroke(dark ? Color(hex: 0x06121f, opacity: 0.25) : Theme.line, lineWidth: 1)
            )
    }
}

struct QISButtonStyle: ButtonStyle {
    enum Kind { case normal, primary, on, danger }
    enum Size { case l, s }

    var kind: Kind = .normal
    var size: Size = .l
    var iconOnly: Bool = false
    var fill: Bool = false
    var leading: Bool = false

    func makeBody(configuration: Configuration) -> some View {
        QISButtonBody(
            configuration: configuration,
            kind: kind,
            size: size,
            iconOnly: iconOnly,
            fill: fill,
            leading: leading
        )
    }
}

private struct QISButtonBody: View {
    let configuration: ButtonStyle.Configuration
    let kind: QISButtonStyle.Kind
    let size: QISButtonStyle.Size
    let iconOnly: Bool
    let fill: Bool
    let leading: Bool
    @State private var hover = false
    @Environment(\.isEnabled) private var isEnabled

    private var height: CGFloat { size == .l ? Theme.controlH : Theme.controlSm }
    private var hPad: CGFloat {
        if iconOnly { return 0 }
        return size == .l ? 14 : Theme.s2
    }

    var body: some View {
        configuration.label
            .font(size == .l ? Theme.fontSM(kind == .primary ? .semibold : .regular) : Theme.fontXS())
            .foregroundStyle(fg)
            .padding(.horizontal, hPad)
            .frame(width: iconOnly ? height : nil, height: height)
            .frame(maxWidth: fill ? .infinity : nil, alignment: leading ? .leading : .center)
            .background(RoundedRectangle(cornerRadius: Theme.radius).fill(bg))
            .overlay(
                RoundedRectangle(cornerRadius: Theme.radius)
                    .stroke(border, lineWidth: kind == .primary ? 0 : 1)
            )
            .contentShape(RoundedRectangle(cornerRadius: Theme.radius))
            .onHover { hover = $0 }
            .pointerCursor(isEnabled)
    }

    private var fg: Color {
        switch kind {
        case .primary: return Color(hex: 0x06121f)
        case .on: return Theme.accent
        case .danger: return (hover || configuration.isPressed) ? Color(hex: 0x1a0606) : Theme.down
        case .normal: return Theme.text
        }
    }

    private var bg: Color {
        switch kind {
        case .primary:
            if configuration.isPressed { return Theme.accent.opacity(0.85) }
            return hover ? Theme.accent.opacity(0.92) : Theme.accent
        case .on:
            return hover ? Theme.accentTint.opacity(1.2) : Theme.accentTint
        case .danger:
            return (hover || configuration.isPressed) ? Theme.down : Theme.sunken
        case .normal:
            return (hover || configuration.isPressed) ? Theme.raised : Theme.sunken
        }
    }

    private var border: Color {
        switch kind {
        case .primary: return Theme.accent
        case .on: return Theme.accentLine
        case .danger: return Theme.down.opacity(0.35)
        case .normal: return Theme.line
        }
    }
}

/// `film.fill.badge.plus` is not an SF Symbol on any macOS (the mockup draws it as its own sprite symbol): this is that drawing, a
/// film frame with a plus, stroked like the other line icons.
struct FilmBadgePlusGlyph: View {
    var size: CGFloat = Theme.iconSm

    var body: some View {
        Canvas { ctx, canvas in
            let k = canvas.width / 16
            var path = Path()
            path.addRoundedRect(in: CGRect(x: 1.5 * k, y: 3 * k, width: 9 * k, height: 10 * k), cornerSize: CGSize(width: 1.5 * k, height: 1.5 * k))
            for x in [3.8, 8.2] {
                path.move(to: CGPoint(x: x * k, y: 3 * k))
                path.addLine(to: CGPoint(x: x * k, y: 13 * k))
            }
            path.move(to: CGPoint(x: 13 * k, y: 7 * k))
            path.addLine(to: CGPoint(x: 13 * k, y: 12 * k))
            path.move(to: CGPoint(x: 10.5 * k, y: 9.5 * k))
            path.addLine(to: CGPoint(x: 15.5 * k, y: 9.5 * k))
            ctx.stroke(path, with: .foreground, style: StrokeStyle(lineWidth: 1.5 * k, lineCap: .round, lineJoin: .round))
        }
        .frame(width: size, height: size)
    }
}

/// An SF Symbol by name, or the drawn glyph for the names SF Symbols lacks.
struct SymbolImage: View {
    let name: String
    var size: CGFloat = Theme.iconSm

    var body: some View {
        if name == "film.fill.badge.plus" {
            FilmBadgePlusGlyph(size: size + 2)
        } else {
            Image(systemName: name).font(.system(size: size, weight: .regular))
        }
    }
}

/// Overlay icon button for hover actions on cards/tiles (S = 28×28) or stage nav/zoom (L = 32×32).
struct OverlayIconButton: View {
    let symbol: String
    var help: String
    var size: QISButtonStyle.Size = .s
    var danger: Bool = false
    var active: Bool = false
    var disabled: Bool = false
    let action: () -> Void
    @State private var hover = false

    private var dim: CGFloat { size == .l ? Theme.controlH : Theme.controlSm }
    private var iconSize: CGFloat { size == .l ? Theme.icon : Theme.iconSm }

    var body: some View {
        Button(action: action) {
            SymbolImage(name: symbol, size: iconSize)
                .foregroundStyle(fg)
                .frame(width: dim, height: dim)
                .background(
                    RoundedRectangle(cornerRadius: Theme.radius)
                        .fill(bg)
                )
                .overlay(
                    RoundedRectangle(cornerRadius: Theme.radius)
                        .stroke(active ? Theme.accentLine : .clear, lineWidth: active ? 1 : 0)
                )
        }
        .buttonStyle(.qisPlain)
        .disabled(disabled)
        .opacity(disabled ? 0.35 : 1.0)
        .onHover { hover = $0 }
        .help(help)
    }

    private var fg: Color {
        if danger && hover && !disabled { return Color(hex: 0x1a0606) }
        if active { return Theme.accent }
        return Theme.text
    }

    private var bg: Color {
        if danger && hover && !disabled { return Theme.down }
        if active { return Theme.accentTint }
        if hover && !disabled { return Theme.raised }
        return Theme.bg.opacity(0.78)
    }
}

struct QISSwitch: View {
    @Binding var isOn: Bool
    var body: some View {
        Button {
            isOn.toggle()
        } label: {
            ZStack(alignment: isOn ? .trailing : .leading) {
                Capsule()
                    .fill(isOn ? Theme.accentLine : Theme.line)
                    .frame(width: 34, height: 20)
                Circle()
                    .fill(isOn ? Color.white : Theme.muted)
                    .frame(width: 14, height: 14)
                    .padding(3)
            }
            .animation(.easeOut(duration: 0.15), value: isOn)
        }
        .buttonStyle(.qisPlain)
        .accessibilityAddTraits(.isButton)
    }
}

struct SegmentedPill<T: Hashable>: View {
    let options: [T]
    let label: (T) -> String
    @Binding var selection: T
    var compact: Bool = false
    var disabled: Bool = false
    /// Options that cannot be picked right now (dimmed; the caller says why).
    var isDisabled: (T) -> Bool = { _ in false }

    var body: some View {
        HStack(spacing: 0) {
            ForEach(options, id: \.self) { option in
                Button {
                    selection = option
                } label: {
                    Text(label(option))
                        .font(Theme.fontSM())
                        .lineLimit(1)
                        .foregroundStyle(selection == option ? Theme.text : Theme.muted)
                        .opacity(isDisabled(option) ? 0.4 : 1.0)
                        .padding(.horizontal, compact ? 9 : 12)
                        .frame(maxHeight: .infinity)
                        .background(
                            RoundedRectangle(cornerRadius: 6)
                                .fill(selection == option ? Theme.raised : .clear)
                                .shadow(color: selection == option ? .black.opacity(0.4) : .clear, radius: 1, y: 1)
                        )
                }
                .buttonStyle(.qisPlain)
                .disabled(disabled || isDisabled(option))
            }
        }
        .padding(2)
        .frame(height: Theme.controlH)
        .background(RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.sunken))
        .overlay(RoundedRectangle(cornerRadius: Theme.radius).stroke(Theme.line, lineWidth: 1))
        .opacity(disabled ? 0.4 : 1.0)
        .fixedSize()
    }
}

struct QISSpinner: View {
    @State private var angle: Double = 0
    var body: some View {
        Circle()
            .trim(from: 0.15, to: 1.0)
            .stroke(Theme.accent, style: StrokeStyle(lineWidth: 2, lineCap: .round))
            .frame(width: 12, height: 12)
            .rotationEffect(.degrees(angle))
            .onAppear {
                withAnimation(.linear(duration: 0.8).repeatForever(autoreverses: false)) {
                    angle = 360
                }
            }
    }
}

/// Wrapping layout for tag rows.
struct FlowTags<Content: View>: View {
    var spacing: CGFloat = Theme.s1
    @ViewBuilder let content: () -> Content
    var body: some View {
        QISWrapLayout(spacing: spacing) { content() }
    }
}

private struct QISWrapLayout: Layout {
    var spacing: CGFloat = 6

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        arrange(width: proposal.width ?? 600, subviews: subviews).size
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        let layout = arrange(width: bounds.width, subviews: subviews)
        for (i, frame) in layout.frames.enumerated() {
            subviews[i].place(
                at: CGPoint(x: bounds.minX + frame.minX, y: bounds.minY + frame.minY),
                proposal: .init(frame.size)
            )
        }
    }

    private func arrange(width: CGFloat, subviews: Subviews) -> (size: CGSize, frames: [CGRect]) {
        var x: CGFloat = 0
        var y: CGFloat = 0
        var rowH: CGFloat = 0
        var frames: [CGRect] = []
        for s in subviews {
            var sz = s.sizeThatFits(.init(width: width, height: nil))
            sz.width = min(sz.width, width)
            if x > 0 && x + sz.width > width {
                x = 0
                y += rowH + spacing
                rowH = 0
            }
            frames.append(CGRect(x: x, y: y, width: sz.width, height: sz.height))
            x += sz.width + spacing
            rowH = max(rowH, sz.height)
        }
        return (CGSize(width: width, height: y + rowH), frames)
    }
}
