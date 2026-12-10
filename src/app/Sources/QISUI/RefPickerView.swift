import QISCore
import SwiftUI

/// The reference picker of `Add image` (both media): Library | From file. Library = the project's (or every project's) images and
/// clips as a 6-column grid, prompt search, multi-select numbered in pick order; a picked clip offers First / Last frame.
struct RefPickerView: View {
    @Bindable var app: AppModel

    private let columns = Array(repeating: GridItem(.fixed(96), spacing: 6), count: 6)

    var body: some View {
        VStack(alignment: .leading, spacing: Theme.s2) {
            header
            if app.refPickerTab == .library {
                libraryGrid
            } else {
                dropZone
            }
            footer
        }
        .padding(Theme.s3 - 4)
        .frame(width: 6 * 96 + 5 * 6 + 2 * (Theme.s3 - 4))
        .background(
            RoundedRectangle(cornerRadius: Theme.radiusLg)
                .fill(Theme.raised)
                .shadow(color: .black.opacity(0.75), radius: 28, y: 12)
        )
        .overlay(RoundedRectangle(cornerRadius: Theme.radiusLg).stroke(Theme.line, lineWidth: 1))
        .fixedSize(horizontal: false, vertical: true)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("refpicker")
        .trackControlFrame("refpicker")
    }

    // MARK: Header: tabs, scope, search

    private var header: some View {
        HStack(spacing: Theme.s2) {
            SegmentedPill(
                options: RefPickerTab.allCases,
                label: { $0 == .library ? "Library" : "From file" },
                selection: $app.refPickerTab
            )
            .accessibilityIdentifier("refpicker.tabs")

            Spacer(minLength: Theme.s1)

            if app.refPickerTab == .library {
                SegmentedPill(
                    options: RefPickerScope.allCases,
                    label: { $0.label },
                    selection: Binding(get: { app.refPickerScope }, set: { app.setRefPickerScope($0) })
                )
                .accessibilityIdentifier("refpicker.scope")

                HStack(spacing: Theme.s1) {
                    Image(systemName: "magnifyingglass")
                        .font(.system(size: Theme.iconSm, weight: .regular))
                        .foregroundStyle(Theme.faint)
                    TextField("", text: $app.refPickerSearch, prompt: Text("Search prompts").foregroundStyle(Theme.faint))
                        .textFieldStyle(.plain)
                        .font(Theme.fontSM())
                        .foregroundStyle(Theme.text)
                        .accessibilityIdentifier("refpicker.search")
                }
                .padding(.horizontal, Theme.s2)
                .frame(width: 170, height: Theme.controlH)
                .background(RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.sunken))
                .overlay(RoundedRectangle(cornerRadius: Theme.radius).stroke(Theme.line, lineWidth: 1))
            }
        }
    }

    // MARK: Library

    @ViewBuilder
    private var libraryGrid: some View {
        if app.refPickerItems.isEmpty {
            Text(app.refPickerSearch.isEmpty ? "Nothing in the library yet" : "Nothing matches “\(app.refPickerSearch)”")
                .font(Theme.fontSM())
                .foregroundStyle(Theme.faint)
                .frame(maxWidth: .infinity, minHeight: 96)
        } else {
            // Up to three rows show; more scroll. The height is explicit: the picker opens in an overlay that proposes a small height.
            let rows = (app.refPickerItems.count + 5) / 6
            ScrollView {
                LazyVGrid(columns: columns, alignment: .leading, spacing: 6) {
                    ForEach(app.refPickerItems) { item in
                        RefPickerCell(app: app, item: item)
                    }
                }
            }
            .frame(height: CGFloat(min(3, rows)) * 96 + CGFloat(max(0, min(3, rows) - 1)) * 6)
            .scrollIndicators(.never)
            .accessibilityIdentifier("refpicker.grid")
        }
    }

    // MARK: From file

    private var dropZone: some View {
        VStack(spacing: Theme.s2) {
            Image(systemName: "photo.badge.plus")
                .font(.system(size: 28, weight: .regular))
                .foregroundStyle(Theme.faint)
            Text("Drop images here, paste (⌘V) or")
                .font(Theme.fontSM())
                .foregroundStyle(Theme.muted)
            Button {
                app.chooseImageFiles()
            } label: {
                Text("Choose files…")
            }
            .buttonStyle(QISButtonStyle(kind: .normal, size: .l))
            .accessibilityIdentifier("refpicker.choose")
        }
        .frame(maxWidth: .infinity)
        .frame(height: 3 * 96 + 2 * 6)
        .background(RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.sunken.opacity(0.6)))
        .overlay(
            RoundedRectangle(cornerRadius: Theme.radius)
                .stroke(Theme.line, style: StrokeStyle(lineWidth: 1, dash: [6, 4]))
        )
        .accessibilityIdentifier("refpicker.dropzone")
    }

    // MARK: Footer

    private var footer: some View {
        HStack(spacing: Theme.s2) {
            if app.refPickerTab == .library && app.refPickerHasClip {
                Text("From a clip use its")
                    .font(Theme.fontXS())
                    .foregroundStyle(Theme.faint)
                SegmentedPill(
                    options: VideoFrameSlot.allCases,
                    label: { $0.label },
                    selection: $app.refPickerClipFrame,
                    compact: true
                )
                .accessibilityIdentifier("refpicker.clipFrame")
            } else {
                Text(app.refPickerFootnote)
                    .font(Theme.fontXS())
                    .foregroundStyle(Theme.faint)
                    .lineLimit(1)
            }
            Spacer(minLength: Theme.s1)
            Button {
                app.closeRefPicker()
            } label: {
                Text("Cancel")
            }
            .buttonStyle(QISButtonStyle(kind: .normal, size: .l))
            .accessibilityIdentifier("refpicker.cancel")

            if app.refPickerTab == .library {
                Button {
                    app.confirmRefPicker()
                } label: {
                    Text(app.refPickerAddTitle)
                }
                .buttonStyle(QISButtonStyle(kind: .primary, size: .l))
                .disabled(app.refPickerSelection.isEmpty)
                .opacity(app.refPickerSelection.isEmpty ? 0.5 : 1)
                .accessibilityIdentifier("refpicker.add")
            }
        }
    }
}

/// One cell of the grid: the picture (a clip's poster), the pick number, the clip's duration tag.
private struct RefPickerCell: View {
    @Bindable var app: AppModel
    let item: QISCore.LibraryItem

    var body: some View {
        let number = app.refPickNumber(item.id)
        ZStack {
            Theme.sunken
            FillImage(image: PosterCache.shared.image(at: item.previewURL, maxEdge: 240) ?? PosterCache.shared.image(at: item.fileURL, maxEdge: 240))
        }
        .frame(width: 96, height: 96)
        .clipShape(RoundedRectangle(cornerRadius: Theme.radius))
        .overlay(alignment: .topLeading) {
            if let number {
                Text("\(number)")
                    .font(Theme.fontXS(.semibold))
                    .foregroundStyle(Color(hex: 0x06121f))
                    .frame(width: 18, height: 18)
                    .background(Circle().fill(Theme.accent))
                    .padding(6)
            }
        }
        .overlay(alignment: .bottom) {
            if item.kind == .clip {
                PictureTag(text: VideoFmt.clipDuration(item.duration ?? 0), symbol: "video")
                    .padding(.bottom, 6)
            }
        }
        .overlay(
            RoundedRectangle(cornerRadius: Theme.radius)
                .stroke(number != nil ? Theme.accent : .clear, lineWidth: 2)
        )
        .contentShape(RoundedRectangle(cornerRadius: Theme.radius))
        .onTapGesture { app.toggleRefPick(item.id) }
        .pointerCursor()
        .help(item.prompt)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(item.kind == .clip ? "Clip: \(item.prompt)" : "Image: \(item.prompt)")
        .accessibilityIdentifier("refpicker.cell.\(item.id)")
    }
}
