import MLX
import XCTest
@testable import QISEngine

/// DiT pieces against the official fp32 goldens (`dit/`): real weights of blocks 0 and 47, small shape
/// (5x6x10 video latent = 300 tokens, 34 audio tokens). fp32 compute on bf16-resident weights.
final class LTXDiTParityTests: XCTestCase {
    static var dit: LTXDiT?
    static var ditBF16: LTXDiT?

    override class func setUp() { TestSupport.configureMetalLib() }

    func g(_ k: String) throws -> MLXArray { try LTXTestSupport.golden("dit/\(k)") }

    func makeDiT(_ dtype: DType) throws -> LTXDiT {
        let url = try LTXTestPaths.require(LTXTestPaths.transformer)
        let store = try LTXWeights.load(url: url, prefix: "model.diffusion_model.", keep: {
            let k = $0.dropFirst("model.diffusion_model.".count)
            if k.hasPrefix("transformer_blocks.") { return k.hasPrefix("transformer_blocks.0.") || k.hasPrefix("transformer_blocks.47.") }
            return !k.contains("_embeddings_connector.")
        })
        return try LTXDiT(store: store, computeDtype: dtype, blockIndices: [0, 47])
    }

    func modalities(sigma: Float) throws -> (LTXModality, LTXModality) {
        let vl = try g("in_video_latent")  // (1, 128, 5, 6, 10)
        let al = try g("in_audio_latent")  // (1, 8, 34, 16)
        let vTokens = vl.transposed(0, 2, 3, 4, 1).reshaped(1, 300, 128)
        let aTokens = al.transposed(0, 2, 1, 3).reshaped(1, 34, 128)
        let cv = try g("in_ctx_video").expandedDimensions(axis: 0)
        let ca = try g("in_ctx_audio").expandedDimensions(axis: 0)
        let v = LTXModality(
            latent: vTokens, sigma: sigma, timesteps: TokenTimesteps(values: MLXArray([sigma])), context: cv,
            mids: LTXRoPE.videoMids(frames: 5, height: 6, width: 10, fps: 24), keyframeTokens: 60)
        let a = LTXModality(
            latent: aTokens, sigma: sigma, timesteps: TokenTimesteps(values: MLXArray([sigma])), context: ca,
            mids: LTXRoPE.audioMids(tokens: 34))
        return (v, a)
    }

    func testPatchifyAndPositions() throws {
        let (v, a) = try modalities(sigma: 0.725)
        parity("video patchify", v.latent[0], try g("video_tokens_in"), rel: 0, abs: 0)
        parity("audio patchify", a.latent[0], try g("audio_tokens_in"), rel: 0, abs: 0)
        func mids(_ pos: MLXArray, dim: Int) -> MLXArray { (pos[0, dim, 0..., 0] + pos[0, dim, 0..., 1]) / 2.0 }
        let vp = try g("video_positions")  // (1, 3, N, 2)
        for d in 0 ..< 3 {
            parity("video mids axis \(d)", MLXArray(v.mids[d]), mids(vp, dim: d), rel: 0, abs: 0)
        }
        parity("audio mids", MLXArray(a.mids[0]), mids(try g("audio_positions"), dim: 0), rel: 0, abs: 0)
    }

    func testFrequencyTablesBitPattern() throws {
        // the host-built tables must reproduce the reference's fp32 bit pattern
        for (dim, n) in [(4096, 3), (2048, 1)] {
            let want = try g("freq_grid_\(dim)_\(n)")
            let got = MLXArray(LTXRoPE.freqGrid(theta: 10000, posDims: n, innerDim: dim))
            let (m, _) = parity("rope freq grid dim \(dim) x\(n)", got, want, rel: 0, abs: 0)
            XCTAssertEqual(m, 0)
        }
        let want = try g("freq_grid_conn_4096_1")
        parity("connector freq grid", MLXArray(LTXRoPE.freqGrid(theta: 10000, posDims: 1, innerDim: 4096)), want, rel: 0, abs: 0)
        let table = try g("timestep_freq_table")
        let (tm, _) = parity("timestep frequency table (bit pattern)", MLXArray(TimestepSinusoid.frequencies()), table, rel: 0, abs: 0)
        XCTAssertEqual(tm, 0)
        let got = TimestepSinusoid.embed(MLXArray([725.0 as Float]))[0]
        parity("timestep sinusoid (t=725)", got, try g("timestep_sinusoid_725"), rel: 2e-6, abs: 5e-6)
    }

    func testPreparation() throws {
        let dit = try Self.dit ?? makeDiT(.float32)
        Self.dit = dit
        for (tag, sigma) in [("s725", Float(0.725)), ("s1000", Float(1.0))] {
            let (v, a) = try modalities(sigma: sigma)
            let (va, aa) = dit.prepareBoth(video: v, audio: a)
            parity("[\(tag)] video patchify_proj", va.x[0], try g("\(tag)_v_x0"), rel: 1e-6)
            parity("[\(tag)] audio patchify_proj", aa.x[0], try g("\(tag)_a_x0"), rel: 1e-6)
            parity("[\(tag)] video adaln modulation", va.modulation[0], try g("\(tag)_v_modulation"), rel: 5e-6)
            parity("[\(tag)] video embedded ts", va.embedded[0], try g("\(tag)_v_embedded_ts"), rel: 5e-6)
            parity("[\(tag)] audio adaln modulation", aa.modulation[0], try g("\(tag)_a_modulation"), rel: 5e-6)
            parity("[\(tag)] video prompt ts", va.promptTs[0], try g("\(tag)_v_prompt_ts"), rel: 5e-6)
            parity("[\(tag)] audio prompt ts", aa.promptTs[0], try g("\(tag)_a_prompt_ts"), rel: 5e-6)
            parity("[\(tag)] video cross scale/shift ts", va.crossScaleShift[0], try g("\(tag)_v_cross_ss_ts"), rel: 5e-6)
            parity("[\(tag)] video cross gate ts", va.crossGate[0], try g("\(tag)_v_cross_gate_ts"), rel: 5e-6)
            parity("[\(tag)] audio cross scale/shift ts", aa.crossScaleShift[0], try g("\(tag)_a_cross_ss_ts"), rel: 5e-6)
            parity("[\(tag)] audio cross gate ts", aa.crossGate[0], try g("\(tag)_a_cross_gate_ts"), rel: 5e-6)
            if tag == "s725" {
                parity("video rope cos", va.pe.0, try g("v_pe_cos"), rel: 1e-6, abs: 1e-5)
                parity("video rope sin", va.pe.1, try g("v_pe_sin"), rel: 1e-6, abs: 1e-5)
                parity("audio rope cos", aa.pe.0, try g("a_pe_cos"), rel: 1e-6, abs: 1e-5)
                parity("audio rope sin", aa.pe.1, try g("a_pe_sin"), rel: 1e-6, abs: 1e-5)
                parity("video cross rope cos", va.crossPE.0, try g("v_cross_pe_cos"), rel: 1e-6, abs: 1e-5)
                parity("video cross rope sin", va.crossPE.1, try g("v_cross_pe_sin"), rel: 1e-6, abs: 1e-5)
                parity("audio cross rope cos", aa.crossPE.0, try g("a_cross_pe_cos"), rel: 1e-6, abs: 1e-5)
            }
        }
    }

    /// Each block is fed the golden INPUT of that block; the output and the residual delta (out - in) are compared.
    func testBlocksWithResidualDelta() throws {
        let dit = try Self.dit ?? makeDiT(.float32)
        Self.dit = dit
        let tag = "s725"
        let (v, a) = try modalities(sigma: 0.725)
        let (va0, aa0) = dit.prepareBoth(video: v, audio: a)
        for (bi, block) in dit.blocks.enumerated() {
            var va = va0, aa = aa0
            let vin = try g("\(tag)_blk\(bi)_v_in"), ain = try g("\(tag)_blk\(bi)_a_in")
            va.x = vin.expandedDimensions(axis: 0)
            aa.x = ain.expandedDimensions(axis: 0)
            block(video: &va, audio: &aa)
            let vout = try g("\(tag)_blk\(bi)_v_out"), aout = try g("\(tag)_blk\(bi)_a_out")
            parity("block \(bi == 0 ? 0 : 47) video out", va.x[0], vout, rel: 1e-5)
            parity("block \(bi == 0 ? 0 : 47) audio out", aa.x[0], aout, rel: 1e-5)
            parity("block \(bi == 0 ? 0 : 47) video residual delta", va.x[0] - vin, vout - vin, rel: 1e-4)
            parity("block \(bi == 0 ? 0 : 47) audio residual delta", aa.x[0] - ain, aout - ain, rel: 1e-4)
        }
    }

    func testVelocityHead() throws {
        let dit = try Self.dit ?? makeDiT(.float32)
        Self.dit = dit
        for (tag, sigma) in [("s725", Float(0.725)), ("s1000", Float(1.0))] {
            let (v, a) = try modalities(sigma: sigma)
            let vel = dit.velocity(video: v, audio: a)
            parity("[\(tag)] video velocity (blocks 0+47)", vel.video[0], try g("\(tag)_v_velocity"), rel: 1e-5)
            parity("[\(tag)] audio velocity (blocks 0+47)", vel.audio[0], try g("\(tag)_a_velocity"), rel: 1e-5)
        }
    }
}
