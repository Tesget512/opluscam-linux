// Adreno 730 Multi-Frame HDR+ Pyramid Builder (`burst_pyramid.wgsl`).
//
// Three compute modes selected by `params.mode`:
//   mode == 0: Unpack RAW10 -> 2x2 Bayer cell exposure-normalized log-green L0 (W/2 x H/2)
//              for exposure-invariant burst alignment (including -2EV highlight brackets).
//   mode == 1: 2x2 box downsample float32 plane -> next pyramid level (L0->L1->L2->L3->L4).
//   mode == 2: Packed linear HDR RGB (f16x4) -> 2x2 log-luminance L0 (W/2 x H/2)
//              feeding the multi-scale Exposure Fusion / Local Tone Mapping illumination pyramid.

struct BurstPyrUniforms {
    mode: u32,
    src_w: u32,
    src_h: u32,
    src_stride: u32,
    dst_w: u32,
    dst_h: u32,
    bayer_order: u32,
    _pad0: u32,
    black_level: f32,
    inv_white_span: f32,
    inv_exp_ratio: f32,
    _pad1: f32,
}

@group(0) @binding(0) var<uniform> params: BurstPyrUniforms;
@group(0) @binding(1) var<storage, read> src_u32: array<u32>;
@group(0) @binding(2) var<storage, read> src_f32: array<f32>;
@group(0) @binding(3) var<storage, read_write> dst_f32: array<f32>;

fn read_u8(byte_offset: u32) -> u32 {
    let word = src_u32[byte_offset >> 2u];
    let shift = (byte_offset & 3u) * 8u;
    return (word >> shift) & 0xffu;
}

fn read_raw10_dn(x: u32, y: u32) -> f32 {
    let cx = min(x, params.src_w - 1u);
    let cy = min(y, params.src_h - 1u);
    let group = cx >> 2u;
    let lane = cx & 3u;
    let base = cy * params.src_stride + group * 5u;
    let msb = read_u8(base + lane);
    let lsb_byte = read_u8(base + 4u);
    let lsb = (lsb_byte >> (lane * 2u)) & 3u;
    return f32((msb << 2u) | lsb);
}

fn unpack_hdr_luma(x: u32, y: u32) -> f32 {
    let cx = min(x, params.src_w - 1u);
    let cy = min(y, params.src_h - 1u);
    let base = (cy * params.src_w + cx) * 2u;
    let rg = unpack2x16float(src_u32[base]);
    let bc = unpack2x16float(src_u32[base + 1u]);
    return max(0.0, 0.2126 * rg.x + 0.7152 * rg.y + 0.0722 * bc.x);
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.dst_w || gid.y >= params.dst_h) {
        return;
    }
    let out_idx = gid.y * params.dst_w + gid.x;

    if (params.mode == 0u) {
        let x0 = gid.x * 2u;
        let y0 = gid.y * 2u;
        var g1: f32;
        var g2: f32;
        if (params.bayer_order == 0u || params.bayer_order == 3u) {
            // RGGB or BGGR: greens at (1,0) and (0,1)
            g1 = read_raw10_dn(x0 + 1u, y0);
            g2 = read_raw10_dn(x0, y0 + 1u);
        } else {
            // GRBG or GBRG: greens at (0,0) and (1,1)
            g1 = read_raw10_dn(x0, y0);
            g2 = read_raw10_dn(x0 + 1u, y0 + 1u);
        }
        let g_lin = max(0.0, (0.5 * (g1 + g2) - params.black_level) * params.inv_white_span)
            * params.inv_exp_ratio;
        dst_f32[out_idx] = log2(1.0 + g_lin * 256.0);
    } else if (params.mode == 1u) {
        let sx = min(gid.x * 2u, params.src_w - 1u);
        let sy = min(gid.y * 2u, params.src_h - 1u);
        let sx1 = min(sx + 1u, params.src_w - 1u);
        let sy1 = min(sy + 1u, params.src_h - 1u);
        let v00 = src_f32[sy * params.src_w + sx];
        let v10 = src_f32[sy * params.src_w + sx1];
        let v01 = src_f32[sy1 * params.src_w + sx];
        let v11 = src_f32[sy1 * params.src_w + sx1];
        dst_f32[out_idx] = 0.25 * (v00 + v10 + v01 + v11);
    } else {
        let sx = gid.x * 2u;
        let sy = gid.y * 2u;
        let y_avg = 0.25 * (
            unpack_hdr_luma(sx, sy)
            + unpack_hdr_luma(sx + 1u, sy)
            + unpack_hdr_luma(sx, sy + 1u)
            + unpack_hdr_luma(sx + 1u, sy + 1u)
        );
        dst_f32[out_idx] = log2(y_avg + 0.002);
    }
}
