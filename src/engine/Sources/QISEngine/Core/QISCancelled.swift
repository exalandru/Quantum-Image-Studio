import Foundation

/// Thrown by QISEngine pipelines when a cooperative cancellation callback returns `true`.
public struct QISCancelled: Error, Sendable, Equatable, CustomStringConvertible {
    public init() {}
    public var description: String { "generation cancelled" }
}

/// Model component names emitted by pipeline lifecycle callbacks.
public enum QISComponent: String, Sendable, Equatable {
    case textEncoder = "text_encoder"
    case transformer = "transformer"
    case vae = "vae"
}

/// Generation stage names emitted by pipeline lifecycle callbacks.
public enum QISStage: String, Sendable, Equatable {
    case encode = "encode"
    case denoise = "denoise"
    case decode = "decode"
}

/// Lifecycle and progress events emitted by QISEngine pipelines.
public enum QISPipelineEvent: Sendable, Equatable {
    case loading(component: QISComponent)
    case loaded(component: QISComponent, seconds: Double)
    case stage(QISStage)
    case step(image: Int, step: Int, steps: Int, seconds: Double)
}
