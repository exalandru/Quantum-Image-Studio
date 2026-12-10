import Foundation
import MLX

/// A resident generation model that owns components beyond what its own deinit frees (LTX keeps components in an `LTXResidency`).
public protocol ResidentReleasable: AnyObject {
    func releaseResidentComponents()
}

/// The residency rule of the engine: **one generation family is resident at a time**. Asking for a model of another family (image or
/// video) -- or of the same family with other weights -- releases the previous one first (`Memory.clearCache()`), and every change is
/// announced to the host as a `resident` event (`model`: name of what is resident or nil, `reason`).
///
/// The slot knows nothing about pipelines: it holds an opaque object keyed by `(family, key)`, so the rule is testable with fake
/// objects and no weights. Memory-pressure and `unload` release through `release(reason:)`.
public final class FamilyResidency {
    public enum Reason: String, Sendable {
        case load
        case unload
        case modelChange = "model_change"
        case memoryPressure = "memory_pressure"
    }

    public struct Entry {
        public let family: String
        public let key: String
        public let model: String
        public let object: AnyObject
    }

    public private(set) var entry: Entry?
    /// Called with the new `model` (nil = nothing resident) and the reason, on the thread that changed the residency.
    public var onResident: ((_ model: String?, _ reason: Reason) -> Void)?
    /// Returns freed buffers to the system after a release (replaceable in tests).
    public var clearCache: () -> Void = { Memory.clearCache() }

    public init() {}

    /// Name of what is resident (`ltx25-q8`), nil when nothing is.
    public var model: String? { entry?.model }

    /// The resident object when `(family, key)` is what is resident; otherwise everything resident is released first
    /// (reason `model_change`, announced) and `build()` makes the new one. With `keep == false` the new object is returned but not
    /// kept (it is freed with its last reference): the official bf16 LTX snapshot works that way.
    public func acquire<T: AnyObject>(family: String, key: String, model: String, keep: Bool = true, build: () throws -> T) rethrows -> T {
        if let e = entry, e.family == family, e.key == key, let object = e.object as? T { return object }
        _ = release(reason: .modelChange)
        let object = try build()
        if keep { entry = Entry(family: family, key: key, model: model, object: object) }
        return object
    }

    /// Drops the resident model. Announces `model: nil` when something was resident (unless `announce` is false). Returns whether
    /// something was resident.
    @discardableResult
    public func release(reason: Reason, announce: Bool = true) -> Bool {
        guard let e = entry else { return false }
        entry = nil
        (e.object as? ResidentReleasable)?.releaseResidentComponents()
        clearCache()
        if announce { onResident?(nil, reason) }
        return true
    }

    /// After a request: announces `load` when a model is resident that was not the one resident before the request.
    public func announceLoaded(before: String?) {
        guard let now = model, now != before else { return }
        onResident?(now, .load)
    }
}
