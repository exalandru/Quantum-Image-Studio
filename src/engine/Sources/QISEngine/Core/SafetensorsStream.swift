import CryptoKit
import Foundation
import MLX

/// Safetensors dtype tags supported by `SafetensorsReader` and `SafetensorsStreamingWriter`.
public enum SafetensorsDType: String, Sendable, Equatable {
    case bf16 = "BF16"
    case f16 = "F16"
    case f32 = "F32"
    case f64 = "F64"
    case u8 = "U8"
    case i8 = "I8"
    case u16 = "U16"
    case i16 = "I16"
    case u32 = "U32"
    case i32 = "I32"
    case u64 = "U64"
    case i64 = "I64"
    case bool = "BOOL"
    case f8E4M3 = "F8_E4M3"

    public var mlxDType: DType {
        switch self {
        case .bf16: return .bfloat16
        case .f16: return .float16
        case .f32: return .float32
        case .f64: return .float64
        case .u8, .f8E4M3: return .uint8
        case .i8: return .int8
        case .u16: return .uint16
        case .i16: return .int16
        case .u32: return .uint32
        case .i32: return .int32
        case .u64: return .uint64
        case .i64: return .int64
        case .bool: return .bool
        }
    }

    public var byteSize: Int {
        switch self {
        case .u8, .i8, .bool, .f8E4M3: return 1
        case .bf16, .f16, .u16, .i16: return 2
        case .f32, .u32, .i32: return 4
        case .f64, .u64, .i64: return 8
        }
    }

    public var isFP8: Bool {
        self == .f8E4M3
    }

    public static func from(mlxDType: DType) throws -> SafetensorsDType {
        switch mlxDType {
        case .bfloat16: return .bf16
        case .float16: return .f16
        case .float32: return .f32
        case .float64: return .f64
        case .uint8: return .u8
        case .int8: return .i8
        case .uint16: return .u16
        case .int16: return .i16
        case .uint32: return .u32
        case .int32: return .i32
        case .uint64: return .u64
        case .int64: return .i64
        case .bool: return .bool
        default:
            throw SafetensorsStreamError.unsupportedDType("\(mlxDType)")
        }
    }
}

public enum SafetensorsStreamError: Error, CustomStringConvertible {
    case invalidHeader(URL, String)
    case unsupportedDType(String)
    case missingTensor(String, URL)
    case truncatedRead(String, expected: Int, got: Int)
    case plannedTensorMismatch(name: String, detail: String)
    case ioError(String)

    public var description: String {
        switch self {
        case .invalidHeader(let url, let reason):
            return "invalid safetensors header in \(url.path): \(reason)"
        case .unsupportedDType(let dt):
            return "unsupported safetensors dtype: \(dt)"
        case .missingTensor(let name, let url):
            return "tensor '\(name)' not found in \(url.path)"
        case .truncatedRead(let name, let expected, let got):
            return "truncated read for tensor '\(name)': expected \(expected) bytes, got \(got)"
        case .plannedTensorMismatch(let name, let detail):
            return "planned tensor mismatch for '\(name)': \(detail)"
        case .ioError(let msg):
            return "safetensors I/O error: \(msg)"
        }
    }
}

/// Metadata for a single tensor in a safetensors header.
public struct SafetensorsTensorInfo: Sendable, Equatable {
    public let name: String
    public let dtype: SafetensorsDType
    public let shape: [Int]
    public let dataOffsetStart: UInt64
    public let dataOffsetEnd: UInt64

    public var byteCount: Int {
        Int(dataOffsetEnd - dataOffsetStart)
    }
}

/// Streaming single-tensor reader for `.safetensors` files.
///
/// Parses only the JSON header at initialization and reads one tensor's exact byte range on demand,
/// keeping memory proportional to a single tensor rather than the entire shard.
public final class SafetensorsReader {
    public let url: URL
    public let tensors: [String: SafetensorsTensorInfo]
    public let orderedTensorNames: [String]
    public let metadata: [String: String]
    /// Size of the file in bytes (read once at open).
    public let fileSize: UInt64

    private let dataStartOffset: UInt64
    private let handle: FileHandle

    /// Byte offset of the first tensor byte (after the length word and the JSON header).
    public var dataOffset: UInt64 { dataStartOffset }

    /// Names of the tensors whose promised byte range lies (partly) beyond the end of the file (a truncated download), sorted.
    public var tensorsBeyondEndOfFile: [String] {
        tensors.values.filter { dataStartOffset + $0.dataOffsetEnd > fileSize }.map(\.name).sorted()
    }

    public init(url: URL) throws {
        self.url = url
        let handle = try FileHandle(forReadingFrom: url)
        self.handle = handle

        guard let lenData = try handle.read(upToCount: 8), lenData.count == 8 else {
            throw SafetensorsStreamError.invalidHeader(url, "file shorter than 8-byte header length")
        }
        let headerLen = lenData.withUnsafeBytes { ptr in
            ptr.loadUnaligned(as: UInt64.self).littleEndian
        }
        guard headerLen > 0, headerLen <= 256 * 1024 * 1024 else {
            throw SafetensorsStreamError.invalidHeader(url, "implausible header length \(headerLen)")
        }
        guard let headerData = try handle.read(upToCount: Int(headerLen)), headerData.count == Int(headerLen) else {
            throw SafetensorsStreamError.invalidHeader(url, "truncated JSON header")
        }
        guard let rawObj = try JSONSerialization.jsonObject(with: headerData) as? [String: Any] else {
            throw SafetensorsStreamError.invalidHeader(url, "header is not a JSON object")
        }

        var meta: [String: String] = [:]
        var parsed: [String: SafetensorsTensorInfo] = [:]
        parsed.reserveCapacity(rawObj.count)

        for (key, value) in rawObj {
            if key == "__metadata__" {
                if let dict = value as? [String: Any] {
                    for (mk, mv) in dict {
                        if let s = mv as? String {
                            meta[mk] = s
                        }
                    }
                }
                continue
            }
            guard let info = value as? [String: Any],
                  let dtypeStr = info["dtype"] as? String,
                  let shapeNums = info["shape"] as? [NSNumber],
                  let offsets = info["data_offsets"] as? [NSNumber],
                  offsets.count == 2
            else {
                throw SafetensorsStreamError.invalidHeader(url, "malformed entry for '\(key)'")
            }
            guard let dtype = SafetensorsDType(rawValue: dtypeStr) else {
                throw SafetensorsStreamError.unsupportedDType(dtypeStr)
            }
            let shape = shapeNums.map(\.intValue)
            let start = offsets[0].uint64Value
            let end = offsets[1].uint64Value
            guard end >= start else {
                throw SafetensorsStreamError.invalidHeader(url, "invalid offsets [\(start), \(end)] for '\(key)'")
            }
            let elemCount = shape.reduce(1, *)
            let expectedBytes = elemCount * dtype.byteSize
            guard Int(end - start) == expectedBytes else {
                throw SafetensorsStreamError.invalidHeader(
                    url,
                    "byte count mismatch for '\(key)': offsets span \(end - start), shape \(shape) × \(dtype.rawValue) needs \(expectedBytes)"
                )
            }
            parsed[key] = SafetensorsTensorInfo(
                name: key,
                dtype: dtype,
                shape: shape,
                dataOffsetStart: start,
                dataOffsetEnd: end
            )
        }

        self.dataStartOffset = 8 + headerLen
        self.fileSize = (try? handle.seekToEnd()) ?? 0
        self.metadata = meta
        self.tensors = parsed
        self.orderedTensorNames = parsed.values
            .sorted { $0.dataOffsetStart < $1.dataOffsetStart }
            .map(\.name)
    }

    deinit {
        try? handle.close()
    }

    /// Reads one tensor's raw bytes from disk and wraps them in an `MLXArray`.
    /// Note: `F8_E4M3` tensors are returned as `uint8` `MLXArray` (ready for `MLX.fromFP8`).
    public func readTensor(_ name: String) throws -> MLXArray {
        guard let info = tensors[name] else {
            throw SafetensorsStreamError.missingTensor(name, url)
        }
        let byteCount = info.byteCount
        if byteCount == 0 {
            return MLXArray(Data(), info.shape, dtype: info.dtype.mlxDType)
        }
        try handle.seek(toOffset: dataStartOffset + info.dataOffsetStart)
        guard let data = try handle.read(upToCount: byteCount), data.count == byteCount else {
            throw SafetensorsStreamError.truncatedRead(name, expected: byteCount, got: 0)
        }
        return MLXArray(data, info.shape, dtype: info.dtype.mlxDType)
    }
}

/// Planned entry in an output safetensors shard.
public struct PlannedOutputTensor: Sendable, Equatable {
    public let name: String
    public let dtype: SafetensorsDType
    public let shape: [Int]

    public init(name: String, dtype: SafetensorsDType, shape: [Int]) {
        self.name = name
        self.dtype = dtype
        self.shape = shape
    }

    public var byteCount: Int64 {
        let elems = shape.reduce(Int64(1)) { $0 * Int64($1) }
        return elems * Int64(dtype.byteSize)
    }
}

/// Completed shard file metadata produced by `SafetensorsStreamingWriter`.
public struct WrittenShardInfo: Sendable, Equatable {
    public let filename: String
    public let url: URL
    public let bytes: Int64
    public let sha256: String
    public let tensorNames: [String]
}

/// Single-pass streaming writer for one safetensors file whose tensor layout is known upfront.
///
/// Writes `[8-byte headerLen][JSON header]` first, then streams each tensor's raw bytes directly to
/// disk in order while computing SHA-256 incrementally. Never holds more than one tensor in RAM.
public final class SafetensorsSingleShardWriter {
    public let url: URL
    public let filename: String

    private let planned: [PlannedOutputTensor]
    private var nextIndex: Int = 0
    private let handle: FileHandle
    private var hasher = SHA256()
    public private(set) var bytesWritten: Int64 = 0

    public init(
        url: URL,
        plannedTensors: [PlannedOutputTensor],
        metadata: [String: String] = [:]
    ) throws {
        self.url = url
        self.filename = url.lastPathComponent
        self.planned = plannedTensors

        let parent = url.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true)
        FileManager.default.createFile(atPath: url.path, contents: nil)
        let handle = try FileHandle(forWritingTo: url)
        self.handle = handle

        // Build deterministic JSON header with exact byte offsets.
        var headerDict: [String: Any] = [:]
        if !metadata.isEmpty {
            headerDict["__metadata__"] = metadata
        }
        var offset: Int64 = 0
        for entry in plannedTensors {
            let start = offset
            let end = offset + entry.byteCount
            headerDict[entry.name] = [
                "dtype": entry.dtype.rawValue,
                "shape": entry.shape,
                "data_offsets": [start, end],
            ] as [String: Any]
            offset = end
        }

        var headerJSON = try JSONSerialization.data(withJSONObject: headerDict, options: [.sortedKeys])
        // Pad JSON header with spaces to 8-byte alignment (standard safetensors convention).
        let rem = headerJSON.count % 8
        if rem != 0 {
            headerJSON.append(contentsOf: repeatElement(UInt8(0x20), count: 8 - rem))
        }

        var lenLE = UInt64(headerJSON.count).littleEndian
        let lenData = Data(bytes: &lenLE, count: 8)
        try writeChunk(lenData)
        try writeChunk(headerJSON)
    }

    /// Appends the next planned tensor's raw bytes to the shard and updates SHA-256.
    public func append(name: String, array: MLXArray) throws {
        guard nextIndex < planned.count else {
            throw SafetensorsStreamError.plannedTensorMismatch(
                name: name,
                detail: "more tensors appended than planned (\(planned.count))"
            )
        }
        let expected = planned[nextIndex]
        guard expected.name == name else {
            throw SafetensorsStreamError.plannedTensorMismatch(
                name: name,
                detail: "expected tensor '\(expected.name)' at index \(nextIndex)"
            )
        }
        let actualDType = try SafetensorsDType.from(mlxDType: array.dtype)
        guard actualDType == expected.dtype else {
            throw SafetensorsStreamError.plannedTensorMismatch(
                name: name,
                detail: "expected dtype \(expected.dtype.rawValue), got \(actualDType.rawValue)"
            )
        }
        guard array.shape == expected.shape else {
            throw SafetensorsStreamError.plannedTensorMismatch(
                name: name,
                detail: "expected shape \(expected.shape), got \(array.shape)"
            )
        }

        let arrData = array.asData(access: .noCopyIfContiguous)
        let raw = arrData.data
        guard Int64(raw.count) == expected.byteCount else {
            throw SafetensorsStreamError.plannedTensorMismatch(
                name: name,
                detail: "expected \(expected.byteCount) bytes, got \(raw.count)"
            )
        }

        try writeChunk(raw)
        nextIndex += 1
    }

    /// Finalizes the shard, verifies all planned tensors were written, closes the handle, and returns
    /// its final size and SHA-256 digest.
    public func finalize() throws -> WrittenShardInfo {
        guard nextIndex == planned.count else {
            throw SafetensorsStreamError.plannedTensorMismatch(
                name: planned[nextIndex].name,
                detail: "finalized early: wrote \(nextIndex) of \(planned.count) planned tensors"
            )
        }
        try handle.close()
        let digest = hasher.finalize()
        let hex = digest.map { String(format: "%02x", $0) }.joined()
        return WrittenShardInfo(
            filename: filename,
            url: url,
            bytes: bytesWritten,
            sha256: hex,
            tensorNames: planned.map(\.name)
        )
    }

    private func writeChunk(_ data: Data) throws {
        if data.isEmpty { return }
        hasher.update(data: data)
        // Write in bounded chunks (16 MB) to keep Foundation FileHandle happy on large tensors.
        let chunkSize = 16 * 1024 * 1024
        var offset = 0
        while offset < data.count {
            let end = min(offset + chunkSize, data.count)
            try handle.write(contentsOf: data[offset ..< end])
            offset = end
        }
        bytesWritten += Int64(data.count)
    }
}

/// Partitions a sequence of logical tensor groups (e.g. a quantized triplet `[weight, scales, biases]`
/// kept together in the same shard) into shards of at most `maxShardBytes`.
public func partitionIntoShards(
    groups: [[PlannedOutputTensor]],
    maxShardBytes: Int64
) -> [[PlannedOutputTensor]] {
    guard !groups.isEmpty else { return [] }
    var shards: [[PlannedOutputTensor]] = []
    var current: [PlannedOutputTensor] = []
    var currentBytes: Int64 = 0

    for group in groups {
        let groupBytes = group.reduce(Int64(0)) { $0 + $1.byteCount }
        if !current.isEmpty && currentBytes + groupBytes > maxShardBytes {
            shards.append(current)
            current = []
            currentBytes = 0
        }
        current.append(contentsOf: group)
        currentBytes += groupBytes
    }
    if !current.isEmpty {
        shards.append(current)
    }
    return shards
}

/// Computes SHA-256 of a file on disk streaming in 4 MB chunks.
public func sha256OfFile(at url: URL) throws -> (bytes: Int64, sha256: String) {
    let handle = try FileHandle(forReadingFrom: url)
    defer { try? handle.close() }
    var hasher = SHA256()
    var total: Int64 = 0
    let chunkSize = 4 * 1024 * 1024
    while true {
        guard let chunk = try handle.read(upToCount: chunkSize), !chunk.isEmpty else {
            break
        }
        hasher.update(data: chunk)
        total += Int64(chunk.count)
    }
    let hex = hasher.finalize().map { String(format: "%02x", $0) }.joined()
    return (total, hex)
}

/// Copies a file streaming in 4 MB chunks while computing its SHA-256 and byte count.
public func copyFileWithSHA256(
    from src: URL,
    to dst: URL,
    shouldCancel: (() -> Bool)? = nil
) throws -> (bytes: Int64, sha256: String) {
    let parent = dst.deletingLastPathComponent()
    try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true)
    let reader = try FileHandle(forReadingFrom: src)
    defer { try? reader.close() }
    FileManager.default.createFile(atPath: dst.path, contents: nil)
    let writer = try FileHandle(forWritingTo: dst)
    defer { try? writer.close() }

    var hasher = SHA256()
    var total: Int64 = 0
    let chunkSize = 4 * 1024 * 1024
    while true {
        if shouldCancel?() == true { throw QISCancelled() }
        guard let chunk = try reader.read(upToCount: chunkSize), !chunk.isEmpty else {
            break
        }
        hasher.update(data: chunk)
        try writer.write(contentsOf: chunk)
        total += Int64(chunk.count)
    }
    let hex = hasher.finalize().map { String(format: "%02x", $0) }.joined()
    return (total, hex)
}
