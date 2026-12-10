import AVFoundation
import CoreVideo
import Foundation

/// H.264 (BT.709) + optional AAC 48 kHz stereo MP4 via AVAssetWriter. No ffmpeg.
public enum MP4Writer {
    public static func write(
        url: URL, rgb: [UInt8], frames: Int, width: Int, height: Int, fps: Int,
        audio: [Float]? = nil, audioRate: Int = 48000
    ) throws {
        try? FileManager.default.removeItem(at: url)
        let writer = try AVAssetWriter(outputURL: url, fileType: .mp4)
        let colorProps: [String: Any] = [
            AVVideoColorPrimariesKey: AVVideoColorPrimaries_ITU_R_709_2,
            AVVideoTransferFunctionKey: AVVideoTransferFunction_ITU_R_709_2,
            AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_709_2,
        ]
        let vSettings: [String: Any] = [
            AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: width, AVVideoHeightKey: height,
            AVVideoColorPropertiesKey: colorProps,
            AVVideoCompressionPropertiesKey: [AVVideoAverageBitRateKey: 12_000_000, AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel,
                                              AVVideoMaxKeyFrameIntervalKey: fps * 2],
        ]
        let vIn = AVAssetWriterInput(mediaType: .video, outputSettings: vSettings)
        vIn.expectsMediaDataInRealTime = false
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(
            assetWriterInput: vIn,
            sourcePixelBufferAttributes: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
                                          kCVPixelBufferWidthKey as String: width, kCVPixelBufferHeightKey as String: height])
        writer.add(vIn)
        var aIn: AVAssetWriterInput?
        if audio != nil {
            let aSettings: [String: Any] = [AVFormatIDKey: kAudioFormatMPEG4AAC, AVSampleRateKey: audioRate, AVNumberOfChannelsKey: 2,
                                            AVEncoderBitRateKey: 192_000]
            let a = AVAssetWriterInput(mediaType: .audio, outputSettings: aSettings)
            a.expectsMediaDataInRealTime = false
            writer.add(a)
            aIn = a
        }
        guard writer.startWriting() else { throw LTXError.message("AVAssetWriter: \(writer.error?.localizedDescription ?? "?")") }
        writer.startSession(atSourceTime: .zero)

        // audio buffer source: interleaved float32 stereo -> CMSampleBuffers of 1024 frames
        var aPos = 0
        let aFrames = (audio?.count ?? 0) / 2
        var asbd = AudioStreamBasicDescription(
            mSampleRate: Double(audioRate), mFormatID: kAudioFormatLinearPCM,
            mFormatFlags: kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked, mBytesPerPacket: 8, mFramesPerPacket: 1,
            mBytesPerFrame: 8, mChannelsPerFrame: 2, mBitsPerChannel: 32, mReserved: 0)
        var fmt: CMAudioFormatDescription?
        CMAudioFormatDescriptionCreate(allocator: nil, asbd: &asbd, layoutSize: 0, layout: nil, magicCookieSize: 0, magicCookie: nil, extensions: nil, formatDescriptionOut: &fmt)
        func nextAudio() -> CMSampleBuffer? {
            guard let audio, aPos < aFrames, let fmt else { return nil }
            let n = min(1024, aFrames - aPos)
            var block: CMBlockBuffer?
            let bytes = n * 8
            CMBlockBufferCreateWithMemoryBlock(allocator: nil, memoryBlock: nil, blockLength: bytes, blockAllocator: nil, customBlockSource: nil, offsetToData: 0, dataLength: bytes, flags: 0, blockBufferOut: &block)
            audio.withUnsafeBufferPointer { p in
                CMBlockBufferReplaceDataBytes(with: UnsafeRawPointer(p.baseAddress! + aPos * 2), blockBuffer: block!, offsetIntoDestination: 0, dataLength: bytes)
            }
            var sb: CMSampleBuffer?
            CMAudioSampleBufferCreateReadyWithPacketDescriptions(
                allocator: nil, dataBuffer: block!, formatDescription: fmt, sampleCount: n,
                presentationTimeStamp: CMTime(value: CMTimeValue(aPos), timescale: CMTimeScale(audioRate)),
                packetDescriptions: nil, sampleBufferOut: &sb)
            aPos += n
            return sb
        }

        var fIdx = 0
        let queue = DispatchQueue(label: "qis.ltx25.mp4")
        let group = DispatchGroup()
        group.enter()
        var failure: Error?
        var vDone = false, aDone = aIn == nil
        func finishIfDone() {
            if vDone && aDone { group.leave() }
        }
        func pump() {
            while vIn.isReadyForMoreMediaData && !vDone {
                if fIdx >= frames { vIn.markAsFinished(); vDone = true; finishIfDone(); break }
                guard let pool = adaptor.pixelBufferPool else { failure = LTXError.message("no pixel buffer pool"); vDone = true; aDone = true; group.leave(); return }
                var pb: CVPixelBuffer?
                CVPixelBufferPoolCreatePixelBuffer(nil, pool, &pb)
                guard let buf = pb else { failure = LTXError.message("pixel buffer"); vDone = true; aDone = true; group.leave(); return }
                CVPixelBufferLockBaseAddress(buf, [])
                let base = CVPixelBufferGetBaseAddress(buf)!.assumingMemoryBound(to: UInt8.self)
                let stride = CVPixelBufferGetBytesPerRow(buf)
                rgb.withUnsafeBufferPointer { src in
                    let off = fIdx * width * height * 3
                    for y in 0 ..< height {
                        let row = base + y * stride
                        let s = src.baseAddress! + off + y * width * 3
                        for x in 0 ..< width {
                            row[x * 4 + 0] = s[x * 3 + 2]; row[x * 4 + 1] = s[x * 3 + 1]; row[x * 4 + 2] = s[x * 3 + 0]; row[x * 4 + 3] = 255
                        }
                    }
                }
                CVPixelBufferUnlockBaseAddress(buf, [])
                if !adaptor.append(buf, withPresentationTime: CMTime(value: CMTimeValue(fIdx), timescale: CMTimeScale(fps))) {
                    failure = writer.error ?? LTXError.message("append video failed"); vDone = true; aDone = true; group.leave(); return
                }
                fIdx += 1
            }
        }
        vIn.requestMediaDataWhenReady(on: queue) { pump() }
        if let aIn {
            aIn.requestMediaDataWhenReady(on: queue) {
                while aIn.isReadyForMoreMediaData && !aDone {
                    if let sb = nextAudio() { _ = aIn.append(sb) } else { aIn.markAsFinished(); aDone = true; finishIfDone(); break }
                }
            }
        }
        group.wait()
        if let failure { throw failure }
        let sem = DispatchSemaphore(value: 0)
        writer.finishWriting { sem.signal() }
        sem.wait()
        if writer.status != .completed { throw writer.error ?? LTXError.message("finishWriting failed (status \(writer.status.rawValue))") }
    }
}
