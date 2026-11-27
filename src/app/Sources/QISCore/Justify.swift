import Foundation

/// Anything with a known aspect ratio (`width / height`) can be laid out in justified rows.
public protocol Justifiable {
    /// `width / height`. Must be finite and positive.
    var aspect: Double { get }
}

/// One row produced by `justifyRows`.
public struct JustifiedRow<T>: Equatable where T: Equatable {
    public var items: [T]
    /// The height every item in this row is drawn at, in points.
    public var height: Double
    /// Whether the row was scaled to span `containerWidth`.
    public var justified: Bool

    public init(items: [T], height: Double, justified: Bool) {
        self.items = items
        self.height = height
        self.justified = justified
    }
}

public struct JustifyOptions: Equatable, Sendable {
    /// Content width available to the row, in points, gaps included.
    public var containerWidth: Double
    /// The height rows aim for.
    public var targetHeight: Double
    /// Horizontal space between two items in a row, in points.
    public var gap: Double
    /// How far a row may stretch past `targetHeight` before it is clamped.
    public var maxHeightRatio: Double

    public init(
        containerWidth: Double,
        targetHeight: Double,
        gap: Double,
        maxHeightRatio: Double = 1.5
    ) {
        self.containerWidth = containerWidth
        self.targetHeight = targetHeight
        self.gap = gap
        self.maxHeightRatio = maxHeightRatio
    }
}

/// Pure justified-rows layout ported directly from QDS `src/dashboard/src/playground/justify.ts`.
public enum Justify {
    private static func safeAspect(_ aspect: Double) -> Double {
        (aspect.isFinite && aspect > 0) ? aspect : 1.0
    }

    private static func rowHeight(aspects: [Double], width: Double, gap: Double) -> Double {
        let total = aspects.reduce(0.0, +)
        if total <= 0 { return 0 }
        return (width - gap * Double(aspects.count - 1)) / total
    }

    public static func justifyRows<T: Justifiable>(
        _ items: [T],
        options: JustifyOptions
    ) -> [JustifiedRow<T>] where T: Equatable {
        guard !items.isEmpty, options.containerWidth > 0, options.targetHeight > 0 else {
            return []
        }

        let containerWidth = options.containerWidth
        let targetHeight = options.targetHeight
        let gap = options.gap

        var rows: [JustifiedRow<T>] = []
        var current: [(item: T, aspect: Double)] = []

        for item in items {
            let aspect = safeAspect(item.aspect)
            let candidate = current + [(item, aspect)]
            let height = rowHeight(
                aspects: candidate.map(\.aspect),
                width: containerWidth,
                gap: gap
            )

            if height > targetHeight {
                current = candidate
                continue
            }

            let without = current.isEmpty
                ? Double.infinity
                : rowHeight(aspects: current.map(\.aspect), width: containerWidth, gap: gap)

            if abs(height - targetHeight) <= abs(without - targetHeight) {
                rows.append(JustifiedRow(items: candidate.map(\.item), height: height, justified: true))
                current = []
            } else {
                rows.append(JustifiedRow(items: current.map(\.item), height: without, justified: true))
                current = [(item, aspect)]
            }
        }

        if !current.isEmpty {
            rows.append(JustifiedRow(items: current.map(\.item), height: targetHeight, justified: false))
        }

        let ceiling = targetHeight * options.maxHeightRatio
        return rows.map { row in
            if row.height > ceiling {
                return JustifiedRow(items: row.items, height: ceiling, justified: false)
            }
            return row
        }
    }

    /// `"1440x800"` -> `1.8`, or `nil` when the string is not two positive integers.
    public static func aspectRatioOf(_ size: String) -> Double? {
        let parts = size.split(separator: "x", omittingEmptySubsequences: false)
        guard parts.count == 2 else { return nil }
        guard parts[0].allSatisfy(\.isASCII), parts[0].allSatisfy(\.isNumber), !parts[0].isEmpty,
              parts[1].allSatisfy(\.isASCII), parts[1].allSatisfy(\.isNumber), !parts[1].isEmpty,
              let width = Double(parts[0]), let height = Double(parts[1]),
              width > 0, height > 0
        else {
            return nil
        }
        return width / height
    }
}
