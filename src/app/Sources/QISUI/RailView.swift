import QISCore
import SwiftUI

struct RailView: View {
    @Bindable var app: AppModel
    @FocusState private var searchFocused: Bool
    @State private var renamingProjectID: String?
    @State private var renameDraft: String = ""

    var body: some View {
        VStack(spacing: 0) {
            // Top 52 pt row where native traffic lights live
            Color.clear
                .frame(height: Theme.toolbarH)
                .background(TitleBarDoubleClick())

            if app.sidebarCollapsed {
                collapsedBody
            } else {
                expandedBody
            }
        }
        .background(Theme.panel)
        .onChange(of: app.searchFocusToken) { _, _ in
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.05) {
                searchFocused = true
            }
        }
    }

    private var expandedBody: some View {
        VStack(spacing: 0) {
            // Header row: PROJECTS + "+"
            HStack(spacing: Theme.s2) {
                HeaderLabel(text: "Projects")
                Spacer(minLength: 0)
                Button {
                    app.createNewProject()
                } label: {
                    Image(systemName: "plus")
                        .font(.system(size: Theme.icon, weight: .regular))
                }
                .buttonStyle(QISButtonStyle(kind: .normal, size: .l, iconOnly: true))
                .accessibilityIdentifier("rail.newProject")
                .help("New project (⌘N)")
            }
            .padding(.horizontal, Theme.s3)
            .frame(height: 44)

            // Search field (32 pt)
            HStack(spacing: Theme.s1) {
                Image(systemName: "magnifyingglass")
                    .font(.system(size: Theme.icon, weight: .regular))
                    .foregroundStyle(Theme.faint)

                TextField("Search projects", text: $app.searchQuery)
                    .textFieldStyle(.plain)
                    .font(Theme.fontSM())
                    .foregroundStyle(Theme.text)
                    .focused($searchFocused)
                    .accessibilityIdentifier("rail.search")

                if app.searchQuery.isEmpty {
                    KbdBadge(text: "⌘F")
                } else {
                    Button {
                        app.searchQuery = ""
                    } label: {
                        Image(systemName: "xmark.circle.fill")
                            .font(.system(size: Theme.iconSm))
                            .foregroundStyle(Theme.faint)
                    }
                    .buttonStyle(.qisPlain)
                    .help("Clear search")
                }
            }
            .padding(.horizontal, Theme.s2)
            .frame(height: Theme.controlH)
            .background(RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.sunken))
            .overlay(
                RoundedRectangle(cornerRadius: Theme.radius)
                    .stroke(searchFocused ? Theme.accentLine : Theme.line, lineWidth: 1)
            )
            .trackControlFrame("rail.searchField")
            .padding(.horizontal, Theme.s3)
            .padding(.bottom, Theme.s3)

            // Project list
            ScrollView {
                LazyVStack(spacing: 2) {
                    if app.filteredProjects.isEmpty {
                        let q = app.searchQuery.trimmingCharacters(in: .whitespacesAndNewlines)
                        Text(q.isEmpty ? "No projects yet" : "No project matches “\(q)”")
                            .font(Theme.fontSM())
                            .foregroundStyle(Theme.faint)
                            .multilineTextAlignment(.center)
                            .padding(Theme.s3)
                            .frame(maxWidth: .infinity)
                    } else {
                        ForEach(app.filteredProjects) { summary in
                            ProjectRowView(
                                app: app,
                                summary: summary,
                                isSelected: app.selectedProjectID == summary.id,
                                isRenaming: renamingProjectID == summary.id,
                                renameDraft: $renameDraft,
                                onStartRename: {
                                    renamingProjectID = summary.id
                                    renameDraft = summary.project.title ?? ""
                                },
                                onCommitRename: {
                                    app.renameProject(id: summary.id, to: renameDraft)
                                    renamingProjectID = nil
                                },
                                onCancelRename: {
                                    renamingProjectID = nil
                                }
                            )
                        }
                    }
                }
                .padding(.horizontal, Theme.s2)
                .padding(.bottom, Theme.s3)
            }
        }
    }

    private var collapsedBody: some View {
        VStack(spacing: Theme.s2) {
            Button {
                app.createNewProject()
            } label: {
                Image(systemName: "plus")
                    .font(.system(size: Theme.icon, weight: .regular))
            }
            .buttonStyle(QISButtonStyle(kind: .normal, size: .l, iconOnly: true))
            .help("New project (⌘N)")

            Button {
                app.focusSearch()
            } label: {
                Image(systemName: "magnifyingglass")
                    .font(.system(size: Theme.icon, weight: .regular))
            }
            .buttonStyle(QISButtonStyle(kind: .normal, size: .l, iconOnly: true))
            .help("Search projects (⌘F)")

            ScrollView {
                LazyVStack(spacing: Theme.s1) {
                    ForEach(app.filteredProjects) { summary in
                        CollapsedProjectRow(
                            app: app,
                            summary: summary,
                            isSelected: app.selectedProjectID == summary.id
                        )
                    }
                }
                .padding(.horizontal, Theme.s2)
                .padding(.bottom, Theme.s3)
            }
            .padding(.top, Theme.s1)
        }
    }
}

private struct ProjectRowView: View {
    @Bindable var app: AppModel
    let summary: ProjectSummary
    let isSelected: Bool
    let isRenaming: Bool
    @Binding var renameDraft: String
    let onStartRename: () -> Void
    let onCommitRename: () -> Void
    let onCancelRename: () -> Void

    @State private var hover = false
    @FocusState private var renameFocused: Bool

    private var titleText: String {
        let raw = summary.project.title?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        return raw.isEmpty ? "Untitled project" : raw
    }

    var body: some View {
        ZStack(alignment: .trailing) {
            HStack(spacing: Theme.s2) {
                ProjectCoverView(
                    filename: summary.coverImage,
                    posterFilename: summary.coverPoster,
                    paths: app.paths,
                    showRunningDot: false
                )

                VStack(alignment: .leading, spacing: 2) {
                    if isRenaming {
                        TextField("Project name", text: $renameDraft)
                            .textFieldStyle(.plain)
                            .font(Theme.fontSM(.medium))
                            .foregroundStyle(Theme.text)
                            .padding(.horizontal, 6)
                            .padding(.vertical, 3)
                            .background(RoundedRectangle(cornerRadius: 6).fill(Theme.sunken))
                            .overlay(RoundedRectangle(cornerRadius: 6).stroke(Theme.accentLine, lineWidth: 1))
                            .focused($renameFocused)
                            .onSubmit { onCommitRename() }
                            .onExitCommand { onCancelRename() }
                            .onAppear { renameFocused = true }
                    } else {
                        highlightedTitle(titleText, query: app.searchQuery)
                            .font(Theme.fontSM(.medium))
                            .lineLimit(1)
                            .truncationMode(.tail)
                    }

                    HStack(spacing: Theme.s1) {
                        if summary.isGenerating {
                            Circle()
                                .fill(Theme.accent)
                                .frame(width: 8, height: 8)
                                .shadow(color: Theme.accent.opacity(0.6), radius: 3)
                        }
                        let ageText = summary.generationCount > 0
                            ? AppModel.formatAge(since: summary.project.updatedAt)
                            : "empty"
                        Text("\(AppModel.mediaCountsLabel(images: summary.imageCount, clips: summary.clipCount)) · \(ageText)")
                            .font(Theme.fontXS())
                            .foregroundStyle(Theme.faint)
                            .lineLimit(1)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .padding(.horizontal, 8)
            .frame(height: Theme.projectRowH)
            .background(
                RoundedRectangle(cornerRadius: Theme.radius)
                    .fill(isSelected || hover ? Theme.raised : .clear)
            )
            .overlay(
                RoundedRectangle(cornerRadius: Theme.radius)
                    .stroke(isSelected ? Theme.accentLine : .clear, lineWidth: 1)
            )
            .contentShape(RoundedRectangle(cornerRadius: Theme.radius))
            .pointerCursor(!isRenaming)
            .onTapGesture {
                if !isRenaming {
                    app.selectProject(summary.id)
                }
            }

            if hover && !isRenaming {
                HStack(spacing: 4) {
                    OverlayIconButton(symbol: "pencil", help: "Rename") {
                        onStartRename()
                    }
                    OverlayIconButton(symbol: "trash", help: "Delete project", danger: true) {
                        app.confirmDeleteProject(summary)
                    }
                }
                .padding(.trailing, 8)
            }
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("rail.projectRow")
        .trackControlFrame("rail.projectRow")
        .onHover { hover = $0 }
    }

    private func highlightedTitle(_ text: String, query: String) -> Text {
        let q = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !q.isEmpty, let range = text.range(of: q, options: .caseInsensitive) else {
            return Text(text).foregroundColor(Theme.text)
        }
        var attr = AttributedString(text)
        attr.foregroundColor = Theme.text
        if let attrRange = Range(range, in: attr) {
            attr[attrRange].foregroundColor = Theme.accent
            attr[attrRange].backgroundColor = Theme.accentTint
        }
        return Text(attr)
    }
}

private struct CollapsedProjectRow: View {
    @Bindable var app: AppModel
    let summary: ProjectSummary
    let isSelected: Bool
    @State private var hover = false

    var body: some View {
        ProjectCoverView(
            filename: summary.coverImage,
            posterFilename: summary.coverPoster,
            paths: app.paths,
            showRunningDot: summary.isGenerating
        )
        .frame(width: Theme.projectRowH, height: Theme.projectRowH)
        .background(
            RoundedRectangle(cornerRadius: Theme.radius)
                .fill(isSelected || hover ? Theme.raised : .clear)
        )
        .overlay(
            RoundedRectangle(cornerRadius: Theme.radius)
                .stroke(isSelected ? Theme.accentLine : .clear, lineWidth: 1)
        )
        .contentShape(RoundedRectangle(cornerRadius: Theme.radius))
        .onHover { hover = $0 }
        .pointerCursor()
        .onTapGesture { app.selectProject(summary.id) }
        .help(summary.project.title ?? "Untitled project")
    }
}

struct ProjectCoverView: View {
    let filename: String?
    /// Poster of the latest clip: the cover of a project that has no image.
    var posterFilename: String?
    let paths: Paths
    let showRunningDot: Bool

    var body: some View {
        ZStack(alignment: .topTrailing) {
            Group {
                if let filename, let nsImg = ImageCache.thumbnail(for: filename, paths: paths) {
                    Image(nsImage: nsImg)
                        .resizable()
                        .scaledToFill()
                } else if filename == nil, let posterFilename,
                          let nsImg = PosterCache.shared.image(at: paths.posterURL(posterFilename), maxEdge: 120) {
                    Image(nsImage: nsImg)
                        .resizable()
                        .scaledToFill()
                } else {
                    ZStack {
                        Theme.sunken
                        Image(systemName: "photo.on.rectangle")
                            .font(.system(size: Theme.icon))
                            .foregroundStyle(Theme.faint)
                    }
                }
            }
            .frame(width: 40, height: 40)
            .clipShape(RoundedRectangle(cornerRadius: Theme.radius))

            if showRunningDot {
                Circle()
                    .fill(Theme.accent)
                    .frame(width: 8, height: 8)
                    .overlay(Circle().stroke(Theme.panel, lineWidth: 1.5))
                    .offset(x: 3, y: -3)
            }
        }
    }
}
