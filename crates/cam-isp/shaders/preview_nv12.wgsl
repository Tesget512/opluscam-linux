// High-FPS Anti-Aliased RAW10 -> BT.709 NV12 GPU-ISP compute shader
// targeting Qualcomm Iris VPU20 (720p60 / 1080p60 / 4K30 / 4K60 / 21:9).
//
// Adaptive dual-regime anti-aliasing (0 B LDS, 0 barriers -> full Adreno 730 occupancy):
//   - At <= 1080p / 21:9 (`dst_width < 2560`): samples true per-pixel 2x2 bilinearly
//     pre-filtered Bayer quads for all 8 luma pixels in each 4x2 tile and averages
//     them cleanly for 4:2:0 UV chroma — zero stair-stepping, zero moire shimmer.
//   - At 4K30/4K60 (`dst_width >= 2560`): samples ONE 2x2 bilinear Bayer neighborhood
//     per 2x2 block (2.5 u32 loads/px -> locked 4K60!) and reconstructs crisp,
//     checkerboard-free 2D per-pixel Y from the exact 4-corner green surface!
//
// Also gathers lightweight 3A/AWB/CAF stats on binding 4 when `(flags & 16) == 0`
// so Qualcomm IPE-style single-ISP dual-tap recording needs only ONE RAW10 pass!

struct PreviewUniforms {
    src_width: u32,
    src_height: u32,
    src_stride: u32,
    bayer_order: u32,
    dst_width: u32,
    dst_height: u32,
    rotation_cw: u32,
    mirror_x: u32,
    undistort_mode: u32,
    flags: u32, // bit2=video_pipeline, bit3=quad_bayer, bit4=skip_stats
    color_filter: u32,
    _pad0: u32,
    black_level: f32,
    inv_white_span: f32,
    digital_zoom: f32,
    lsc_attenuation: f32,
    dist_fx_fy_cx_cy: vec4<f32>,
    dist_cal_frect_k1: vec4<f32>,
    dist_k2_af_roi: vec4<f32>, // [k2, af_u, af_v, digital_gain]
    wb_gains: vec4<f32>,       // [wb_r, wb_g, wb_b, sharpen_video]
    ccm_row0: vec4<f32>,       // [m00, m01, m02, eis_u]
    ccm_row1: vec4<f32>,       // [m10, m11, m12, eis_v]
    ccm_row2: vec4<f32>,       // [m20, m21, m22, white_level]
    nv12_layout: vec4<u32>,    // [stride_words, y_rows, 0, 0]
    tuning_params: vec4<f32>,  // [hdr_preview_strength, luma_nr, chroma_nr, eis_roll_rad]
}

struct PreviewStats {
    histogram: array<atomic<u32>, 256>,
    zones: array<atomic<u32>, 768>,
    sum_r: atomic<u32>,
    sum_g: atomic<u32>,
    sum_b: atomic<u32>,
    sum_luma_post: atomic<u32>,
    sample_count: atomic<u32>,
    clipped_count: atomic<u32>,
    sharpness_accum: atomic<u32>,
    sharpness_luma: atomic<u32>,
}

struct BayerSample {
    quad: vec4<f32>,
    raw_brightest: f32,
}

struct BayerBlockSample {
    quad: vec4<f32>,
    raw_brightest: f32,
    g_corners: vec4<f32>, // (g00, g10, g01, g11) normalized linear green
    t_frac: vec2<f32>,    // (tx, ty) in [0, 1]
}

struct BlockEval {
    rgb: vec3<f32>,
    linear_rgb: vec3<f32>,
    q0: vec4<f32>,
    raw_brightest: f32,
    sx: u32,
    sy: u32,
    in_bounds: bool,
}

const ZONES_X: u32 = 16u;
const ZONES_Y: u32 = 12u;
const TONE_RANGE: f32 = 4.0;
const TONE_BIT_BASE: u32 = 0x39000000u;
const TONE_BIT_SHIFT: u32 = 16u;
const CLIP_RAMP: f32 = 120.0;

@group(0) @binding(0) var<uniform> params: PreviewUniforms;
@group(0) @binding(1) var<storage, read> raw_bytes: array<u32>;
@group(0) @binding(2) var<storage, read> lsc_grid: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> out_nv12: array<u32>;
@group(0) @binding(4) var<storage, read_write> stats: PreviewStats;
@group(0) @binding(5) var<storage, read> tone_lut: array<u32>;

fn read_u8(byte_offset: u32) -> u32 {
    let word = raw_bytes[byte_offset >> 2u];
    let shift = (byte_offset & 3u) * 8u;
    return (word >> shift) & 0xffu;
}

fn read_raw10_dn(x: u32, y: u32) -> f32 {
    let cx = min(x, params.src_width - 1u);
    let cy = min(y, params.src_height - 1u);
    let group = cx >> 2u;
    let lane = cx & 3u;
    let base = cy * params.src_stride + group * 5u;
    let msb = read_u8(base + lane);
    let lsb_byte = read_u8(base + 4u);
    let lsb = (lsb_byte >> (lane * 2u)) & 3u;
    return f32((msb << 2u) | lsb);
}

fn read_raw10_pair_dn(bx_even: u32, y: u32) -> vec2<f32> {
    let cx = min(bx_even, max(params.src_width, 2u) - 2u);
    let cy = min(y, params.src_height - 1u);
    let group = cx >> 2u;
    let lane = cx & 3u;
    let base = cy * params.src_stride + group * 5u;
    let widx = base >> 2u;
    let off = base & 3u;
    let w0 = raw_bytes[widx];
    let w1 = raw_bytes[widx + 1u];
    let sh = off * 8u;
    let hi_sh = (32u - sh) & 31u;
    let msbs = select((w0 >> sh) | (w1 << hi_sh), w0, off == 0u);
    let lsb_byte = (w1 >> sh) & 0xffu;
    let m0 = (msbs >> (lane * 8u)) & 0xffu;
    let m1 = (msbs >> ((lane + 1u) * 8u)) & 0xffu;
    let l0 = (lsb_byte >> (lane * 2u)) & 3u;
    let l1 = (lsb_byte >> ((lane + 1u) * 2u)) & 3u;
    return vec2<f32>(f32((m0 << 2u) | l0), f32((m1 << 2u) | l1));
}

fn reorder_bayer_quad(p00: f32, p10: f32, p01: f32, p11: f32) -> vec4<f32> {
    if (params.bayer_order == 0u) {
        return vec4<f32>(p00, p10, p01, p11);
    } else if (params.bayer_order == 1u) {
        return vec4<f32>(p10, p00, p11, p01);
    } else if (params.bayer_order == 2u) {
        return vec4<f32>(p01, p00, p11, p10);
    } else {
        return vec4<f32>(p11, p10, p01, p00);
    }
}

fn read_raw10_two_pairs_dn(bx0: u32, bx1: u32, y: u32) -> vec4<f32> {
    let max_even = max(params.src_width, 2u) - 2u;
    let c0 = min(bx0, max_even);
    let c1 = min(bx1, max_even);
    if (c1 == c0) {
        let p = read_raw10_pair_dn(c0, y);
        return vec4<f32>(p.x, p.y, p.x, p.y);
    }
    if ((c0 & 2u) == 0u && c1 == c0 + 2u) {
        let cy = min(y, params.src_height - 1u);
        let base = cy * params.src_stride + (c0 >> 2u) * 5u;
        let widx = base >> 2u;
        let off = base & 3u;
        let w0 = raw_bytes[widx];
        let w1 = raw_bytes[widx + 1u];
        let sh = off * 8u;
        let hi_sh = (32u - sh) & 31u;
        let msbs = select((w0 >> sh) | (w1 << hi_sh), w0, off == 0u);
        let lsb_byte = (w1 >> sh) & 0xffu;
        let m0 = msbs & 0xffu;
        let m1 = (msbs >> 8u) & 0xffu;
        let m2 = (msbs >> 16u) & 0xffu;
        let m3 = (msbs >> 24u) & 0xffu;
        let l0 = lsb_byte & 3u;
        let l1 = (lsb_byte >> 2u) & 3u;
        let l2 = (lsb_byte >> 4u) & 3u;
        let l3 = (lsb_byte >> 6u) & 3u;
        return vec4<f32>(
            f32((m0 << 2u) | l0),
            f32((m1 << 2u) | l1),
            f32((m2 << 2u) | l2),
            f32((m3 << 2u) | l3)
        );
    }
    let a = read_raw10_pair_dn(c0, y);
    let b = read_raw10_pair_dn(c1, y);
    return vec4<f32>(a.x, a.y, b.x, b.y);
}

fn sample_lsc(u: f32, v: f32) -> vec3<f32> {
    let gx = clamp(u * 16.0, 0.0, 16.0);
    let gy = clamp(v * 12.0, 0.0, 12.0);
    let x0 = u32(floor(gx));
    let y0 = u32(floor(gy));
    let x1 = min(x0 + 1u, 16u);
    let y1 = min(y0 + 1u, 12u);
    let fx = gx - f32(x0);
    let fy = gy - f32(y0);

    let c00 = lsc_grid[y0 * 17u + x0].rgb;
    let c10 = lsc_grid[y0 * 17u + x1].rgb;
    let c01 = lsc_grid[y1 * 17u + x0].rgb;
    let c11 = lsc_grid[y1 * 17u + x1].rgb;
    let raw_gain = mix(mix(c00, c10, fx), mix(c01, c11, fx), fy);
    return mix(vec3<f32>(1.0), raw_gain, params.lsc_attenuation);
}

fn sample_bayer_quad_dn(x: u32, y: u32) -> vec4<f32> {
    if ((params.flags & 8u) != 0u) {
        let qx = min(x & 0xfffffffcu, max(params.src_width, 4u) - 4u);
        let qy = min(y & 0xfffffffcu, max(params.src_height, 4u) - 4u);
        let p00 = 0.5 * (read_raw10_dn(qx, qy) + read_raw10_dn(qx + 1u, qy + 1u));
        let p10 = 0.5 * (read_raw10_dn(qx + 2u, qy) + read_raw10_dn(qx + 3u, qy + 1u));
        let p01 = 0.5 * (read_raw10_dn(qx, qy + 2u) + read_raw10_dn(qx + 1u, qy + 3u));
        let p11 = 0.5 * (read_raw10_dn(qx + 2u, qy + 2u) + read_raw10_dn(qx + 3u, qy + 3u));
        return reorder_bayer_quad(p00, p10, p01, p11);
    }
    let bx = min(x & 0xfffffffeu, max(params.src_width, 2u) - 2u);
    let by = min(y & 0xfffffffeu, max(params.src_height, 2u) - 2u);
    let row0 = read_raw10_pair_dn(bx, by);
    let row1 = read_raw10_pair_dn(bx, by + 1u);
    return reorder_bayer_quad(row0.x, row0.y, row1.x, row1.y);
}

fn sample_bayer_bilinear_dn(uvc: vec2<f32>) -> BayerSample {
    if ((params.flags & 8u) != 0u) {
        let qw = max(params.src_width >> 2u, 1u);
        let qh = max(params.src_height >> 2u, 1u);
        let qfx = clamp(uvc.x * f32(qw) - 0.5, 0.0, f32(qw - 1u));
        let qfy = clamp(uvc.y * f32(qh) - 0.5, 0.0, f32(qh - 1u));
        let qx0 = u32(floor(qfx));
        let qy0 = u32(floor(qfy));
        let qx1 = min(qx0 + 1u, qw - 1u);
        let qy1 = min(qy0 + 1u, qh - 1u);
        let tx = qfx - f32(qx0);
        let ty = qfy - f32(qy0);
        let q00 = sample_bayer_quad_dn(qx0 << 2u, qy0 << 2u);
        let q10 = sample_bayer_quad_dn(qx1 << 2u, qy0 << 2u);
        let q01 = sample_bayer_quad_dn(qx0 << 2u, qy1 << 2u);
        let q11 = sample_bayer_quad_dn(qx1 << 2u, qy1 << 2u);
        let q_mix = mix(mix(q00, q10, tx), mix(q01, q11, tx), ty);
        let q_near = select(
            select(q00, q10, tx >= 0.5),
            select(q01, q11, tx >= 0.5),
            ty >= 0.5
        );
        let raw_peak = max(max(q_near.x, q_near.y), max(q_near.z, q_near.w));
        return BayerSample(q_mix, raw_peak);
    }

    let qw = max(params.src_width >> 1u, 1u);
    let qh = max(params.src_height >> 1u, 1u);
    let qfx = clamp(uvc.x * f32(qw) - 0.5, 0.0, f32(qw - 1u));
    let qfy = clamp(uvc.y * f32(qh) - 0.5, 0.0, f32(qh - 1u));
    let qx0 = u32(floor(qfx));
    let qy0 = u32(floor(qfy));
    let qx1 = min(qx0 + 1u, qw - 1u);
    let qy1 = min(qy0 + 1u, qh - 1u);
    let tx = qfx - f32(qx0);
    let ty = qfy - f32(qy0);

    let bx0 = qx0 << 1u;
    let bx1 = qx1 << 1u;
    let by0 = qy0 << 1u;
    let by1 = qy1 << 1u;

    let r0 = read_raw10_two_pairs_dn(bx0, bx1, by0);
    let r1 = read_raw10_two_pairs_dn(bx0, bx1, by0 + 1u);
    let top0 = mix(r0.xy, r0.zw, tx);
    let top1 = mix(r1.xy, r1.zw, tx);

    var row0_b = top0;
    var row1_b = top1;
    let nt0 = select(r0.xy, r0.zw, tx >= 0.5);
    let nt1 = select(r1.xy, r1.zw, tx >= 0.5);
    var raw_peak = max(max(nt0.x, nt0.y), max(nt1.x, nt1.y));

    if (by1 != by0) {
        let r2 = read_raw10_two_pairs_dn(bx0, bx1, by1);
        let r3 = read_raw10_two_pairs_dn(bx0, bx1, by1 + 1u);
        let bot0 = mix(r2.xy, r2.zw, tx);
        let bot1 = mix(r3.xy, r3.zw, tx);
        row0_b = mix(top0, bot0, ty);
        row1_b = mix(top1, bot1, ty);
        if (ty >= 0.5) {
            let np0 = select(r2.xy, r2.zw, tx >= 0.5);
            let np1 = select(r3.xy, r3.zw, tx >= 0.5);
            raw_peak = max(max(np0.x, np0.y), max(np1.x, np1.y));
        }
    }

    let q_mix = reorder_bayer_quad(row0_b.x, row0_b.y, row1_b.x, row1_b.y);
    return BayerSample(q_mix, raw_peak);
}

// Samples a 2x2 bilinear Bayer neighborhood AND returns the 4 corner green values
// `(g00, g10, g01, g11)` so 4K60 mode reconstructs true 2D per-pixel Y with zero extra loads.
fn sample_bayer_bilinear_block_dn(uvc: vec2<f32>) -> BayerBlockSample {
    if ((params.flags & 8u) != 0u) {
        let qw = max(params.src_width >> 2u, 1u);
        let qh = max(params.src_height >> 2u, 1u);
        let qfx = clamp(uvc.x * f32(qw) - 0.5, 0.0, f32(qw - 1u));
        let qfy = clamp(uvc.y * f32(qh) - 0.5, 0.0, f32(qh - 1u));
        let qx0 = u32(floor(qfx));
        let qy0 = u32(floor(qfy));
        let qx1 = min(qx0 + 1u, qw - 1u);
        let qy1 = min(qy0 + 1u, qh - 1u);
        let tx = qfx - f32(qx0);
        let ty = qfy - f32(qy0);
        let q00 = sample_bayer_quad_dn(qx0 << 2u, qy0 << 2u);
        let q10 = sample_bayer_quad_dn(qx1 << 2u, qy0 << 2u);
        let q01 = sample_bayer_quad_dn(qx0 << 2u, qy1 << 2u);
        let q11 = sample_bayer_quad_dn(qx1 << 2u, qy1 << 2u);
        let q_mix = mix(mix(q00, q10, tx), mix(q01, q11, tx), ty);
        let q_near = select(
            select(q00, q10, tx >= 0.5),
            select(q01, q11, tx >= 0.5),
            ty >= 0.5
        );
        let raw_peak = max(max(q_near.x, q_near.y), max(q_near.z, q_near.w));
        let g00 = max(0.5 * (q00.y + q00.z) - params.black_level, 0.0) * params.inv_white_span;
        let g10 = max(0.5 * (q10.y + q10.z) - params.black_level, 0.0) * params.inv_white_span;
        let g01 = max(0.5 * (q01.y + q01.z) - params.black_level, 0.0) * params.inv_white_span;
        let g11 = max(0.5 * (q11.y + q11.z) - params.black_level, 0.0) * params.inv_white_span;
        return BayerBlockSample(q_mix, raw_peak, vec4<f32>(g00, g10, g01, g11), vec2<f32>(tx, ty));
    }

    let qw = max(params.src_width >> 1u, 1u);
    let qh = max(params.src_height >> 1u, 1u);
    let qfx = clamp(uvc.x * f32(qw) - 0.5, 0.0, f32(qw - 1u));
    let qfy = clamp(uvc.y * f32(qh) - 0.5, 0.0, f32(qh - 1u));
    let qx0 = u32(floor(qfx));
    let qy0 = u32(floor(qfy));
    let qx1 = min(qx0 + 1u, qw - 1u);
    let qy1 = min(qy0 + 1u, qh - 1u);
    let tx = qfx - f32(qx0);
    let ty = qfy - f32(qy0);

    let bx0 = qx0 << 1u;
    let bx1 = qx1 << 1u;
    let by0 = qy0 << 1u;
    let by1 = qy1 << 1u;

    let r0 = read_raw10_two_pairs_dn(bx0, bx1, by0);
    let r1 = read_raw10_two_pairs_dn(bx0, bx1, by0 + 1u);
    let is_rggb_bggr = params.bayer_order == 0u || params.bayer_order == 3u;
    let g00_dn = select(0.5 * (r0.x + r1.y), 0.5 * (r0.y + r1.x), is_rggb_bggr);
    let g10_dn = select(0.5 * (r0.z + r1.w), 0.5 * (r0.w + r1.z), is_rggb_bggr);

    let top0 = mix(r0.xy, r0.zw, tx);
    let top1 = mix(r1.xy, r1.zw, tx);
    var row0_b = top0;
    var row1_b = top1;
    var g01_dn = g00_dn;
    var g11_dn = g10_dn;
    let nt0 = select(r0.xy, r0.zw, tx >= 0.5);
    let nt1 = select(r1.xy, r1.zw, tx >= 0.5);
    var raw_peak = max(max(nt0.x, nt0.y), max(nt1.x, nt1.y));

    if (by1 != by0) {
        let r2 = read_raw10_two_pairs_dn(bx0, bx1, by1);
        let r3 = read_raw10_two_pairs_dn(bx0, bx1, by1 + 1u);
        g01_dn = select(0.5 * (r2.x + r3.y), 0.5 * (r2.y + r3.x), is_rggb_bggr);
        g11_dn = select(0.5 * (r2.z + r3.w), 0.5 * (r2.w + r3.z), is_rggb_bggr);
        let bot0 = mix(r2.xy, r2.zw, tx);
        let bot1 = mix(r3.xy, r3.zw, tx);
        row0_b = mix(top0, bot0, ty);
        row1_b = mix(top1, bot1, ty);
        if (ty >= 0.5) {
            let np0 = select(r2.xy, r2.zw, tx >= 0.5);
            let np1 = select(r3.xy, r3.zw, tx >= 0.5);
            raw_peak = max(max(np0.x, np0.y), max(np1.x, np1.y));
        }
    }

    let q_mix = reorder_bayer_quad(row0_b.x, row0_b.y, row1_b.x, row1_b.y);
    let g_c = max(
        vec4<f32>(g00_dn, g10_dn, g01_dn, g11_dn) - vec4<f32>(params.black_level),
        vec4<f32>(0.0)
    ) * params.inv_white_span;
    return BayerBlockSample(q_mix, raw_peak, g_c, vec2<f32>(tx, ty));
}

fn lift_rgb(v: vec3<f32>, digital: f32) -> vec3<f32> {
    let p = max(v, vec3<f32>(0.0));
    return (p * digital) / (vec3<f32>(1.0) + (digital - 1.0) * p);
}

fn movie_hdr_factor(lin_y: f32) -> f32 {
    let dark_anchor = smoothstep(0.015, 0.075, lin_y);
    let movie_lift = 1.0 + 0.08 * dark_anchor / (1.0 + lin_y * (6.0 + 14.0 * lin_y));
    let movie_knee = 1.0 / (1.0 + 0.16 * max(lin_y - 0.72, 0.0));
    return movie_lift * movie_knee;
}

fn tone_lookup_f(v: f32) -> f32 {
    let vc = clamp(v, 0.0, TONE_RANGE);
    let bits = bitcast<u32>(vc);
    let idx = select(0u, min((bits - TONE_BIT_BASE) >> TONE_BIT_SHIFT, 1920u), bits > TONE_BIT_BASE);
    let w = tone_lut[idx >> 2u];
    return f32((w >> ((idx & 3u) * 8u)) & 0xffu) * (1.0 / 255.0);
}

fn apply_oplus_vibrance(rgb: vec3<f32>, strength: f32) -> vec3<f32> {
    let luma = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let cmax = max(max(rgb.r, rgb.g), rgb.b);
    let cmin = min(min(rgb.r, rgb.g), rgb.b);
    let sat = (cmax - cmin) / max(cmax, 1e-4);
    let cb = -0.1146 * rgb.r - 0.3854 * rgb.g + 0.5000 * rgb.b;
    let cr = 0.5000 * rgb.r - 0.4542 * rgb.g - 0.0458 * rgb.b;
    let d_cb = (cb + 0.075) / 0.065;
    let d_cr = (cr - 0.095) / 0.075;
    let d2 = d_cb * d_cb + d_cr * d_cr;
    let skin_w = 1.0 / (1.0 + 0.5 * d2 + 0.125 * d2 * d2);
    let luma_w = smoothstep(0.06, 0.22, luma) * (1.0 - smoothstep(0.84, 0.98, luma));
    let boost = 1.0 + strength * (1.0 - sat * 0.65) * (1.0 - skin_w * 0.70) * luma_w;
    return clamp(mix(vec3<f32>(luma), rgb, boost), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn apply_color_filter(rgb_in: vec3<f32>, du_orig: f32, dv_orig: f32) -> vec3<f32> {
    let f = params.color_filter;
    if (f == 0u) {
        return rgb_in;
    }
    let luma = dot(rgb_in, vec3<f32>(0.2126, 0.7152, 0.0722));
    if (f == 1u) {
        let sat = mix(vec3<f32>(luma), rgb_in, 1.24);
        return clamp((sat - 0.5) * 1.08 + 0.5, vec3<f32>(0.0), vec3<f32>(1.0));
    } else if (f == 2u) {
        let c = clamp((rgb_in - 0.5) * 1.14 + 0.5, vec3<f32>(0.0), vec3<f32>(1.0));
        let warm = vec3<f32>(c.r * 1.05, c.g * 1.01, c.b * 0.92 + 0.02);
        let d2 = dot(vec2<f32>(du_orig - 0.5, dv_orig - 0.5), vec2<f32>(du_orig - 0.5, dv_orig - 0.5));
        let vig = clamp(1.0 - d2 * 0.65, 0.72, 1.0);
        return clamp(warm * vig, vec3<f32>(0.0), vec3<f32>(1.0));
    } else if (f == 3u) {
        let bw = clamp((luma - 0.48) * 1.42 + 0.5, 0.0, 1.0);
        return vec3<f32>(bw, bw, bw);
    } else if (f == 4u) {
        let c = clamp((rgb_in - 0.5) * 1.18 + 0.5, vec3<f32>(0.0), vec3<f32>(1.0));
        return clamp(vec3<f32>(c.r * 0.85, c.g * 0.98, c.b * 1.20), vec3<f32>(0.0), vec3<f32>(1.0));
    } else if (f == 5u) {
        let c = clamp((rgb_in - 0.5) * 1.18 + 0.5, vec3<f32>(0.0), vec3<f32>(1.0));
        return clamp(vec3<f32>(c.r * 1.18, c.g * 1.04, c.b * 0.78), vec3<f32>(0.0), vec3<f32>(1.0));
    } else if (f == 6u) {
        let c = clamp((rgb_in - 0.5) * 1.38 + 0.5, vec3<f32>(0.0), vec3<f32>(1.0));
        return mix(vec3<f32>(luma), c, 1.25);
    } else {
        let warm = vec3<f32>(rgb_in.r * 1.03, rgb_in.g * 1.01, rgb_in.b * 0.97);
        let d2 = dot(vec2<f32>(du_orig - 0.5, dv_orig - 0.5), vec2<f32>(du_orig - 0.5, dv_orig - 0.5));
        let vig = clamp(1.0 - d2 * 0.45, 0.80, 1.0);
        return clamp(warm * vig, vec3<f32>(0.0), vec3<f32>(1.0));
    }
}

fn map_sensor_uv(px_f: f32, py_f: f32, crop_x: f32, crop_y: f32) -> vec3<f32> {
    let du_orig = px_f / f32(params.dst_width);
    let dv_orig = py_f / f32(params.dst_height);

    var du = 0.5 + (du_orig - 0.5) * crop_x;
    let dv = 0.5 + (dv_orig - 0.5) * crop_y;
    if (params.mirror_x != 0u) {
        du = 1.0 - du;
    }

    var su = du;
    var sv = dv;
    if (params.rotation_cw == 90u) {
        su = dv;
        sv = 1.0 - du;
    } else if (params.rotation_cw == 180u) {
        su = 1.0 - du;
        sv = 1.0 - dv;
    } else if (params.rotation_cw == 270u) {
        su = 1.0 - dv;
        sv = du;
    }

    let roll = params.tuning_params.w;
    var su_r = su;
    var sv_r = sv;
    if (abs(roll) > 1e-4) {
        let aspect_s = f32(params.src_width) / max(f32(params.src_height), 1.0);
        let dx_s = (su - 0.5) * aspect_s;
        let dy_s = sv - 0.5;
        let cr = cos(roll);
        let sr = sin(roll);
        su_r = (dx_s * cr - dy_s * sr) / aspect_s + 0.5;
        sv_r = dx_s * sr + dy_s * cr + 0.5;
    }

    let zoom = max(params.digital_zoom, 1.0);
    let eis_off = vec2<f32>(params.ccm_row0.w, params.ccm_row1.w);
    var uv = vec2<f32>((su_r - 0.5) / zoom + 0.5, (sv_r - 0.5) / zoom + 0.5) + eis_off;
    var fisheye_mask = 1.0;

    if (params.undistort_mode == 1u) {
        let cal_w = max(params.dist_cal_frect_k1.x, 1.0);
        let cal_h = max(params.dist_cal_frect_k1.y, 1.0);
        let f_rect = max(params.dist_cal_frect_k1.z, 100.0);
        let k1 = params.dist_cal_frect_k1.w;
        let k2 = params.dist_k2_af_roi.x;
        let x_rect = ((su_r - 0.5) / zoom) * cal_w;
        let y_rect = ((sv_r - 0.5) / zoom) * cal_h;
        let r_rect = length(vec2<f32>(x_rect, y_rect));
        let theta = atan2(r_rect, f_rect);
        let t2 = theta * theta;
        let theta_d = theta * (1.0 + k1 * t2 + k2 * t2 * t2);
        var scale = 1.0 / f_rect;
        if (r_rect > 1e-4) {
            scale = theta_d / r_rect;
        }
        uv = vec2<f32>(
            (params.dist_fx_fy_cx_cy.z + x_rect * scale * params.dist_fx_fy_cx_cy.x) / cal_w,
            (params.dist_fx_fy_cx_cy.w + y_rect * scale * params.dist_fx_fy_cx_cy.y) / cal_h
        ) + eis_off;
    } else if (params.undistort_mode == 2u) {
        let aspect_v = f32(params.dst_height) / max(f32(params.dst_width), 1.0);
        let radial = length(vec2<f32>(du_orig - 0.5, (dv_orig - 0.5) * aspect_v));
        let limit = min(0.47, 0.47 * aspect_v);
        let t = clamp((radial - (limit - 0.012)) / 0.018, 0.0, 1.0);
        fisheye_mask = 1.0 - t * t * (3.0 - 2.0 * t);
    }
    return vec3<f32>(uv.x, uv.y, fisheye_mask);
}

fn anscombe_5tap_denoise(
    center_lin: vec3<f32>,
    nb0: vec3<f32>,
    nb1: vec3<f32>,
    nb2: vec3<f32>,
    nb3: vec3<f32>,
    eff_gain: f32,
) -> vec3<f32> {
    let wb = params.wb_gains.rgb;
    let cs = sqrt(max(center_lin * wb, vec3<f32>(0.0)));
    let cy = 0.25 * cs.r + 0.50 * cs.g + 0.25 * cs.b;
    let cco = 0.50 * (cs.r - cs.b);
    let ccg = 0.50 * cs.g - 0.25 * (cs.r + cs.b);

    let n_std = 0.012 * sqrt(min(eff_gain, 96.0));
    let luma_nr = clamp(params.tuning_params.y, 0.0, 1.0);
    let chroma_nr = clamp(params.tuning_params.z, 0.0, 1.0);
    let sig_y = max(n_std * (0.65 + 1.10 * luma_nr), 0.010);
    let sig_c = max(n_std * (2.20 + 3.20 * chroma_nr), 0.030);
    let inv_sy2 = 0.5 / (sig_y * sig_y);
    let inv_sc2 = 0.5 / (sig_c * sig_c);

    // Unrolled 4-neighbor Anscombe bilateral accumulation (zero local array indexing on Turnip).
    let s0 = sqrt(max(nb0 * wb, vec3<f32>(0.0)));
    let y0 = 0.25 * s0.r + 0.50 * s0.g + 0.25 * s0.b;
    let d0 = (y0 - cy) * (y0 - cy);
    let wy0 = 0.85 * exp(-d0 * inv_sy2);
    let wc0 = 0.95 * exp(-d0 * inv_sc2);

    let s1 = sqrt(max(nb1 * wb, vec3<f32>(0.0)));
    let y1 = 0.25 * s1.r + 0.50 * s1.g + 0.25 * s1.b;
    let d1 = (y1 - cy) * (y1 - cy);
    let wy1 = 0.85 * exp(-d1 * inv_sy2);
    let wc1 = 0.95 * exp(-d1 * inv_sc2);

    let s2 = sqrt(max(nb2 * wb, vec3<f32>(0.0)));
    let y2 = 0.25 * s2.r + 0.50 * s2.g + 0.25 * s2.b;
    let d2 = (y2 - cy) * (y2 - cy);
    let wy2 = 0.85 * exp(-d2 * inv_sy2);
    let wc2 = 0.95 * exp(-d2 * inv_sc2);

    let s3 = sqrt(max(nb3 * wb, vec3<f32>(0.0)));
    let y3 = 0.25 * s3.r + 0.50 * s3.g + 0.25 * s3.b;
    let d3 = (y3 - cy) * (y3 - cy);
    let wy3 = 0.85 * exp(-d3 * inv_sy2);
    let wc3 = 0.95 * exp(-d3 * inv_sc2);

    let wy_tot = 1.0 + wy0 + wy1 + wy2 + wy3;
    let wc_tot = 1.0 + wc0 + wc1 + wc2 + wc3;
    let fy = (cy + y0 * wy0 + y1 * wy1 + y2 * wy2 + y3 * wy3) / wy_tot;
    let fco = (cco
        + 0.50 * (s0.r - s0.b) * wc0
        + 0.50 * (s1.r - s1.b) * wc1
        + 0.50 * (s2.r - s2.b) * wc2
        + 0.50 * (s3.r - s3.b) * wc3) / wc_tot;
    let fcg = (ccg
        + (0.50 * s0.g - 0.25 * (s0.r + s0.b)) * wc0
        + (0.50 * s1.g - 0.25 * (s1.r + s1.b)) * wc1
        + (0.50 * s2.g - 0.25 * (s2.r + s2.b)) * wc2
        + (0.50 * s3.g - 0.25 * (s3.r + s3.b)) * wc3) / wc_tot;
    let fs = max(vec3<f32>(fy + fco - fcg, fy + fcg, fy - fco - fcg), vec3<f32>(0.0));
    return (fs * fs) / max(wb, vec3<f32>(0.01));
}

// Evaluates ONE 2x2 output block from a bilinearly pre-filtered Bayer quad `q0` -> LSC ->
// AWB -> fast rational Movie-HDR -> highlight rolloff -> CCM -> SRAM Tone LUT -> filter.
fn eval_block_from_quad(
    q0: vec4<f32>,
    raw_brightest: f32,
    sx: u32,
    sy: u32,
    in_bounds: bool,
    fisheye_mask: f32,
    du_orig: f32,
    dv_orig: f32,
    lsc: vec3<f32>,
) -> BlockEval {
    let brightest = max(max(q0.x, q0.y), max(q0.z, q0.w));
    let white_lvl = max(params.ccm_row2.w, 950.0);
    let knee = white_lvl - CLIP_RAMP;

    var linear_rgb = max(
        vec3<f32>(q0.x, 0.5 * (q0.y + q0.z), q0.w) - vec3<f32>(params.black_level),
        vec3<f32>(0.0)
    ) * params.inv_white_span * lsc;
    if (!in_bounds) {
        linear_rgb = vec3<f32>(0.0);
    }

    let digital = max(params.dist_k2_af_roi.w, 1.0);
    let iso_gain = max(f32(params._pad0) * (1.0 / 256.0), 1.0);
    let eff_gain = iso_gain * digital;

    // Real-time 5-tap edge-preserving Anscombe YCoCg bilateral denoise for clean HEVC video.
    var clean_linear = linear_rgb;
    if (eff_gain > 2.2 && in_bounds) {
        let sx_m = select(0u, sx - 2u, sx >= 2u);
        let sx_p = min(sx + 2u, params.src_width - 1u);
        let sy_m = select(0u, sy - 2u, sy >= 2u);
        let sy_p = min(sy + 2u, params.src_height - 1u);
        let q_l = sample_bayer_quad_dn(sx_m, sy);
        let q_r = sample_bayer_quad_dn(sx_p, sy);
        let q_t = sample_bayer_quad_dn(sx, sy_m);
        let q_b = sample_bayer_quad_dn(sx, sy_p);
        let nb0 = max(vec3<f32>(0.0), (vec3<f32>(q_l.x, 0.5 * (q_l.y + q_l.z), q_l.w) - vec3<f32>(params.black_level)) * params.inv_white_span * lsc);
        let nb1 = max(vec3<f32>(0.0), (vec3<f32>(q_r.x, 0.5 * (q_r.y + q_r.z), q_r.w) - vec3<f32>(params.black_level)) * params.inv_white_span * lsc);
        let nb2 = max(vec3<f32>(0.0), (vec3<f32>(q_t.x, 0.5 * (q_t.y + q_t.z), q_t.w) - vec3<f32>(params.black_level)) * params.inv_white_span * lsc);
        let nb3 = max(vec3<f32>(0.0), (vec3<f32>(q_b.x, 0.5 * (q_b.y + q_b.z), q_b.w) - vec3<f32>(params.black_level)) * params.inv_white_span * lsc);
        clean_linear = anscombe_5tap_denoise(linear_rgb, nb0, nb1, nb2, nb3, eff_gain);
    }

    var rgb = lift_rgb(clean_linear * params.wb_gains.rgb, digital);

    if (brightest > knee && in_bounds) {
        let clipping = clamp((brightest - knee) / CLIP_RAMP, 0.0, 1.0);
        let cr = q0.x >= knee;
        let cg = q0.y >= knee || q0.z >= knee;
        let cb = q0.w >= knee;
        var held = 0.0;
        if (!cr) { held = max(held, rgb.r); }
        if (!cg) { held = max(held, rgb.g); }
        if (!cb) { held = max(held, rgb.b); }
        if (cr) { rgb.r = max(rgb.r, held); }
        if (cg) { rgb.g = max(rgb.g, held); }
        if (cb) { rgb.b = max(rgb.b, held); }
        let strongest = max(max(rgb.r, rgb.g), rgb.b);
        let weakest = min(min(rgb.r, rgb.g), rgb.b);
        let grey = clamp((weakest / max(strongest, 1e-6) - 0.2) / 0.2, 0.0, 1.0);
        let white = clipping * grey * grey * (3.0 - 2.0 * grey);
        rgb = rgb + (vec3<f32>(TONE_RANGE) - rgb) * white;
    }

    if (in_bounds) {
        let lin_y = max(dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-4);
        rgb = rgb * movie_hdr_factor(lin_y);
    }

    rgb = vec3<f32>(
        dot(rgb, params.ccm_row0.rgb),
        dot(rgb, params.ccm_row1.rgb),
        dot(rgb, params.ccm_row2.rgb)
    );
    let mapped = apply_oplus_vibrance(
        vec3<f32>(tone_lookup_f(rgb.r), tone_lookup_f(rgb.g), tone_lookup_f(rgb.b)),
        0.09
    );
    var out_rgb = apply_color_filter(mapped, du_orig, dv_orig) * fisheye_mask;

    // Low-light shadow chroma stabilization (HEVC-friendly temporal noise suppression).
    let chroma_nr = clamp(params.tuning_params.z, 0.0, 1.0);
    if (in_bounds) {
        let out_luma = dot(out_rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        if (eff_gain > 2.4 && out_luma < 0.28) {
            let gain_t = clamp((log2(eff_gain) - 1.2) / 4.2, 0.0, 1.0);
            let floor_sat = 1.0 - 0.62 * chroma_nr * gain_t;
            let damp = mix(floor_sat, 1.0, out_luma / 0.28);
            out_rgb = mix(vec3<f32>(out_luma), out_rgb, damp);
        }
    }

    return BlockEval(out_rgb, linear_rgb, q0, raw_brightest, sx, sy, in_bounds);
}

fn eval_subpixel_y(
    q: vec4<f32>,
    in_b: bool,
    mask: f32,
    lsc: vec3<f32>,
    ccm_y: vec3<f32>,
    digital: f32,
) -> f32 {
    if (!in_b) {
        return 0.0;
    }
    let lin = max(
        vec3<f32>(q.x, 0.5 * (q.y + q.z), q.w) - vec3<f32>(params.black_level),
        vec3<f32>(0.0)
    ) * params.inv_white_span * lsc;
    let p = lift_rgb(lin * params.wb_gains.rgb, digital);
    let ly0 = max(dot(p, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-4);
    let ccm_luma = max(dot(p, ccm_y) * movie_hdr_factor(ly0), 0.0);
    return tone_lookup_f(ccm_luma) * mask;
}

fn luma_to_y_u32(y_norm: f32) -> u32 {
    return u32(clamp(round(16.0 + 219.0 * clamp(y_norm, 0.0, 1.0)), 16.0, 235.0));
}

fn rgb_to_u(rgb: vec3<f32>) -> u32 {
    let u = 128.0 - 25.664 * rgb.r - 86.336 * rgb.g + 112.0 * rgb.b;
    return u32(clamp(round(u), 16.0, 240.0));
}

fn rgb_to_v(rgb: vec3<f32>) -> u32 {
    let v = 128.0 + 112.0 * rgb.r - 101.730 * rgb.g - 10.270 * rgb.b;
    return u32(clamp(round(v), 16.0, 240.0));
}

@compute @workgroup_size(16, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    // Zero LDS, zero barriers -> full Adreno 730 wave occupancy for locked 4K60!
    let tiles_x = params.dst_width >> 2u;
    let tiles_y = params.dst_height >> 1u;
    if (gid.x >= tiles_x || gid.y >= tiles_y) {
        return;
    }

    var up_w = f32(params.src_width);
    var up_h = f32(params.src_height);
    if (params.rotation_cw == 90u || params.rotation_cw == 270u) {
        up_w = f32(params.src_height);
        up_h = f32(params.src_width);
    }
    let src_aspect = up_w / max(up_h, 1.0);
    let dst_aspect = f32(params.dst_width) / max(f32(params.dst_height), 1.0);
    var crop_x = 1.0;
    var crop_y = 1.0;
    if (dst_aspect > src_aspect) {
        crop_y = src_aspect / dst_aspect;
    } else {
        crop_x = dst_aspect / src_aspect;
    }

    let x0 = gid.x << 2u;
    let y0 = gid.y << 1u;
    let inv_dw = 1.0 / f32(params.dst_width);
    let inv_dh = 1.0 / f32(params.dst_height);
    let du_orig_l = (f32(x0) + 1.0) * inv_dw;
    let du_orig_r = (f32(x0) + 3.0) * inv_dw;
    let dv_orig = (f32(y0) + 1.0) * inv_dh;

    var uv_base = vec2<f32>(0.0);
    var duv_x = vec2<f32>(0.0);
    var duv_y = vec2<f32>(0.0);
    var uv_l = vec2<f32>(0.0);
    var uv_r = vec2<f32>(0.0);
    var mask_l = 1.0;
    var mask_r = 1.0;

    if (params.undistort_mode == 0u) {
        let mirror_s = select(1.0, -1.0, params.mirror_x != 0u);
        let du_p0 = (f32(x0) + 0.5) * inv_dw;
        let dv_p0 = (f32(y0) + 0.5) * inv_dh;
        var du0 = 0.5 + (du_p0 - 0.5) * crop_x;
        let dv0 = 0.5 + (dv_p0 - 0.5) * crop_y;
        if (params.mirror_x != 0u) {
            du0 = 1.0 - du0;
        }
        let du_step = inv_dw * crop_x * mirror_s;
        let dv_step = inv_dh * crop_y;

        var su0 = du0;
        var sv0 = dv0;
        var dsu_x = du_step;
        var dsv_x = 0.0;
        var dsu_y = 0.0;
        var dsv_y = dv_step;
        if (params.rotation_cw == 90u) {
            su0 = dv0;
            sv0 = 1.0 - du0;
            dsu_x = 0.0;
            dsv_x = -du_step;
            dsu_y = dv_step;
            dsv_y = 0.0;
        } else if (params.rotation_cw == 180u) {
            su0 = 1.0 - du0;
            sv0 = 1.0 - dv0;
            dsu_x = -du_step;
            dsv_x = 0.0;
            dsu_y = 0.0;
            dsv_y = -dv_step;
        } else if (params.rotation_cw == 270u) {
            su0 = 1.0 - dv0;
            sv0 = du0;
            dsu_x = 0.0;
            dsv_x = du_step;
            dsu_y = -dv_step;
            dsv_y = 0.0;
        }

        let roll = params.tuning_params.w;
        var su_r = su0;
        var sv_r = sv0;
        var dsu_rx = dsu_x;
        var dsv_rx = dsv_x;
        var dsu_ry = dsu_y;
        var dsv_ry = dsv_y;
        if (abs(roll) > 1e-4) {
            let aspect_s = f32(params.src_width) / max(f32(params.src_height), 1.0);
            let inv_aspect_s = 1.0 / aspect_s;
            let cr = cos(roll);
            let sr = sin(roll);
            let dx_s = (su0 - 0.5) * aspect_s;
            let dy_s = sv0 - 0.5;
            su_r = (dx_s * cr - dy_s * sr) * inv_aspect_s + 0.5;
            sv_r = dx_s * sr + dy_s * cr + 0.5;
            dsu_rx = (dsu_x * aspect_s * cr - dsv_x * sr) * inv_aspect_s;
            dsv_rx = dsu_x * aspect_s * sr + dsv_x * cr;
            dsu_ry = (dsu_y * aspect_s * cr - dsv_y * sr) * inv_aspect_s;
            dsv_ry = dsu_y * aspect_s * sr + dsv_y * cr;
        }

        let inv_zoom = 1.0 / max(params.digital_zoom, 1.0);
        let eis_off = vec2<f32>(params.ccm_row0.w, params.ccm_row1.w);
        uv_base = vec2<f32>((su_r - 0.5) * inv_zoom + 0.5, (sv_r - 0.5) * inv_zoom + 0.5) + eis_off;
        duv_x = vec2<f32>(dsu_rx * inv_zoom, dsv_rx * inv_zoom);
        duv_y = vec2<f32>(dsu_ry * inv_zoom, dsv_ry * inv_zoom);
        uv_l = uv_base + 0.5 * duv_x + 0.5 * duv_y;
        uv_r = uv_l + 2.0 * duv_x;
    } else {
        let ml = map_sensor_uv(f32(x0) + 1.0, f32(y0) + 1.0, crop_x, crop_y);
        let mr = map_sensor_uv(f32(x0) + 3.0, f32(y0) + 1.0, crop_x, crop_y);
        uv_l = ml.xy;
        uv_r = mr.xy;
        mask_l = ml.z;
        mask_r = mr.z;
    }

    // Sample the smooth 17x13 LSC grid ONCE per 4x2 tile.
    let tile_uv = clamp(0.5 * (uv_l + uv_r), vec2<f32>(0.0), vec2<f32>(1.0));
    let tile_lsc = sample_lsc(tile_uv.x, tile_uv.y);

    let in_l = uv_l.x >= 0.0 && uv_l.x <= 1.0 && uv_l.y >= 0.0 && uv_l.y <= 1.0;
    let in_r = uv_r.x >= 0.0 && uv_r.x <= 1.0 && uv_r.y >= 0.0 && uv_r.y <= 1.0;
    let uvc_l = clamp(uv_l, vec2<f32>(0.0), vec2<f32>(1.0));
    let uvc_r = clamp(uv_r, vec2<f32>(0.0), vec2<f32>(1.0));
    let max_sx = f32(max(params.src_width, 1u) - 1u);
    let max_sy = f32(max(params.src_height, 1u) - 1u);
    let sx_l = u32(uvc_l.x * max_sx);
    let sy_l = u32(uvc_l.y * max_sy);
    let sx_r = u32(uvc_r.x * max_sx);
    let sy_r = u32(uvc_r.y * max_sy);

    let sharp_v = clamp(params.wb_gains.w, 0.0, 0.8);
    let iso_gain_nv = max(f32(params._pad0) * (1.0 / 256.0), 1.0);
    let digital_nv = max(params.dist_k2_af_roi.w, 1.0);
    let eff_gain_nv = iso_gain_nv * digital_nv;
    let iso_detail_gate = 1.0 / (1.0 + 0.28 * max(eff_gain_nv - 2.0, 0.0));

    var bl: BlockEval;
    var br: BlockEval;
    var y00_f = 0.0;
    var y10_f = 0.0;
    var y01_f = 0.0;
    var y11_f = 0.0;
    var y20_f = 0.0;
    var y30_f = 0.0;
    var y21_f = 0.0;
    var y31_f = 0.0;

    if (params.dst_width >= 2560u) {
        // 4K30/4K60 fast anti-aliased path (1 2x2-bilinear quad neighborhood per 2x2 block):
        // reconstructs true 2D per-pixel Y from the exact 4-corner green surface (zero checkerboard!).
        let bsl = sample_bayer_bilinear_block_dn(uvc_l);
        let bsr = sample_bayer_bilinear_block_dn(uvc_r);
        bl = eval_block_from_quad(bsl.quad, bsl.raw_brightest, sx_l, sy_l, in_l, mask_l, du_orig_l, dv_orig, tile_lsc);
        br = eval_block_from_quad(bsr.quad, bsr.raw_brightest, sx_r, sy_r, in_r, mask_r, du_orig_r, dv_orig, tile_lsc);

        let yl = dot(bl.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        let yr = dot(br.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        let dh_raw = yr - yl;
        let dh_sharp = clamp(
            sign(dh_raw) * max(abs(dh_raw) - 0.012, 0.0) * sharp_v * 0.35 * iso_detail_gate,
            -0.10,
            0.10
        );
        let yl_s = clamp(yl - dh_sharp, 0.0, 1.0);
        let yr_s = clamp(yr + dh_sharp, 0.0, 1.0);
        let mod_k = (0.75 + 0.35 * sharp_v) * iso_detail_gate;
        let mirror_s = select(1.0, -1.0, params.mirror_x != 0u);

        let ltx = bsl.t_frac.x;
        let lty = bsl.t_frac.y;
        let lxm = clamp(ltx - 0.25 * mirror_s, 0.0, 1.0);
        let lxp = clamp(ltx + 0.25 * mirror_s, 0.0, 1.0);
        let lym = clamp(lty - 0.25, 0.0, 1.0);
        let lyp = clamp(lty + 0.25, 0.0, 1.0);
        let lgc = mix(mix(bsl.g_corners.x, bsl.g_corners.y, ltx), mix(bsl.g_corners.z, bsl.g_corners.w, ltx), lty);
        let lsc_g = max(sqrt(max(lgc, 0.001)), 0.05);
        let l00 = mix(mix(bsl.g_corners.x, bsl.g_corners.y, lxm), mix(bsl.g_corners.z, bsl.g_corners.w, lxm), lym);
        let l10 = mix(mix(bsl.g_corners.x, bsl.g_corners.y, lxp), mix(bsl.g_corners.z, bsl.g_corners.w, lxp), lym);
        let l01 = mix(mix(bsl.g_corners.x, bsl.g_corners.y, lxm), mix(bsl.g_corners.z, bsl.g_corners.w, lxm), lyp);
        let l11 = mix(mix(bsl.g_corners.x, bsl.g_corners.y, lxp), mix(bsl.g_corners.z, bsl.g_corners.w, lxp), lyp);
        y00_f = yl_s + clamp((sqrt(max(l00, 0.0)) - sqrt(max(lgc, 0.0))) / lsc_g, -0.35, 0.35) * mod_k * yl_s;
        y10_f = yl_s + clamp((sqrt(max(l10, 0.0)) - sqrt(max(lgc, 0.0))) / lsc_g, -0.35, 0.35) * mod_k * yl_s;
        y01_f = yl_s + clamp((sqrt(max(l01, 0.0)) - sqrt(max(lgc, 0.0))) / lsc_g, -0.35, 0.35) * mod_k * yl_s;
        y11_f = yl_s + clamp((sqrt(max(l11, 0.0)) - sqrt(max(lgc, 0.0))) / lsc_g, -0.35, 0.35) * mod_k * yl_s;

        let rtx = bsr.t_frac.x;
        let rty = bsr.t_frac.y;
        let rxm = clamp(rtx - 0.25 * mirror_s, 0.0, 1.0);
        let rxp = clamp(rtx + 0.25 * mirror_s, 0.0, 1.0);
        let rym = clamp(rty - 0.25, 0.0, 1.0);
        let ryp = clamp(rty + 0.25, 0.0, 1.0);
        let rgc = mix(mix(bsr.g_corners.x, bsr.g_corners.y, rtx), mix(bsr.g_corners.z, bsr.g_corners.w, rtx), rty);
        let rsc_g = max(sqrt(max(rgc, 0.001)), 0.05);
        let r00 = mix(mix(bsr.g_corners.x, bsr.g_corners.y, rxm), mix(bsr.g_corners.z, bsr.g_corners.w, rxm), rym);
        let r10 = mix(mix(bsr.g_corners.x, bsr.g_corners.y, rxp), mix(bsr.g_corners.z, bsr.g_corners.w, rxp), rym);
        let r01 = mix(mix(bsr.g_corners.x, bsr.g_corners.y, rxm), mix(bsr.g_corners.z, bsr.g_corners.w, rxm), ryp);
        let r11 = mix(mix(bsr.g_corners.x, bsr.g_corners.y, rxp), mix(bsr.g_corners.z, bsr.g_corners.w, rxp), ryp);
        y20_f = yr_s + clamp((sqrt(max(r00, 0.0)) - sqrt(max(rgc, 0.0))) / rsc_g, -0.35, 0.35) * mod_k * yr_s;
        y30_f = yr_s + clamp((sqrt(max(r10, 0.0)) - sqrt(max(rgc, 0.0))) / rsc_g, -0.35, 0.35) * mod_k * yr_s;
        y21_f = yr_s + clamp((sqrt(max(r01, 0.0)) - sqrt(max(rgc, 0.0))) / rsc_g, -0.35, 0.35) * mod_k * yr_s;
        y31_f = yr_s + clamp((sqrt(max(r11, 0.0)) - sqrt(max(rgc, 0.0))) / rsc_g, -0.35, 0.35) * mod_k * yr_s;
    } else {
        // <= 1080p / 21:9 true per-pixel 2x2 bilinear anti-aliased path:
        // eliminates diagonal stair-stepping and moire shimmer completely at 60fps!
        var uv00 = uv_base;
        var uv10 = uv_base + duv_x;
        var uv01 = uv_base + duv_y;
        var uv11 = uv_base + duv_x + duv_y;
        var uv20 = uv_base + 2.0 * duv_x;
        var uv30 = uv_base + 3.0 * duv_x;
        var uv21 = uv_base + 2.0 * duv_x + duv_y;
        var uv31 = uv_base + 3.0 * duv_x + duv_y;
        var m00 = 1.0;
        var m10 = 1.0;
        var m01 = 1.0;
        var m11 = 1.0;
        var m20 = 1.0;
        var m30 = 1.0;
        var m21 = 1.0;
        var m31 = 1.0;
        if (params.undistort_mode != 0u) {
            let p00_m = map_sensor_uv(f32(x0) + 0.5, f32(y0) + 0.5, crop_x, crop_y);
            let p10_m = map_sensor_uv(f32(x0) + 1.5, f32(y0) + 0.5, crop_x, crop_y);
            let p01_m = map_sensor_uv(f32(x0) + 0.5, f32(y0) + 1.5, crop_x, crop_y);
            let p11_m = map_sensor_uv(f32(x0) + 1.5, f32(y0) + 1.5, crop_x, crop_y);
            let p20_m = map_sensor_uv(f32(x0) + 2.5, f32(y0) + 0.5, crop_x, crop_y);
            let p30_m = map_sensor_uv(f32(x0) + 3.5, f32(y0) + 0.5, crop_x, crop_y);
            let p21_m = map_sensor_uv(f32(x0) + 2.5, f32(y0) + 1.5, crop_x, crop_y);
            let p31_m = map_sensor_uv(f32(x0) + 3.5, f32(y0) + 1.5, crop_x, crop_y);
            uv00 = p00_m.xy; m00 = p00_m.z;
            uv10 = p10_m.xy; m10 = p10_m.z;
            uv01 = p01_m.xy; m01 = p01_m.z;
            uv11 = p11_m.xy; m11 = p11_m.z;
            uv20 = p20_m.xy; m20 = p20_m.z;
            uv30 = p30_m.xy; m30 = p30_m.z;
            uv21 = p21_m.xy; m21 = p21_m.z;
            uv31 = p31_m.xy; m31 = p31_m.z;
        }

        let i00 = uv00.x >= 0.0 && uv00.x <= 1.0 && uv00.y >= 0.0 && uv00.y <= 1.0;
        let i10 = uv10.x >= 0.0 && uv10.x <= 1.0 && uv10.y >= 0.0 && uv10.y <= 1.0;
        let i01 = uv01.x >= 0.0 && uv01.x <= 1.0 && uv01.y >= 0.0 && uv01.y <= 1.0;
        let i11 = uv11.x >= 0.0 && uv11.x <= 1.0 && uv11.y >= 0.0 && uv11.y <= 1.0;
        let i20 = uv20.x >= 0.0 && uv20.x <= 1.0 && uv20.y >= 0.0 && uv20.y <= 1.0;
        let i30 = uv30.x >= 0.0 && uv30.x <= 1.0 && uv30.y >= 0.0 && uv30.y <= 1.0;
        let i21 = uv21.x >= 0.0 && uv21.x <= 1.0 && uv21.y >= 0.0 && uv21.y <= 1.0;
        let i31 = uv31.x >= 0.0 && uv31.x <= 1.0 && uv31.y >= 0.0 && uv31.y <= 1.0;

        let s00 = sample_bayer_bilinear_dn(clamp(uv00, vec2<f32>(0.0), vec2<f32>(1.0)));
        let s10 = sample_bayer_bilinear_dn(clamp(uv10, vec2<f32>(0.0), vec2<f32>(1.0)));
        let s01 = sample_bayer_bilinear_dn(clamp(uv01, vec2<f32>(0.0), vec2<f32>(1.0)));
        let s11 = sample_bayer_bilinear_dn(clamp(uv11, vec2<f32>(0.0), vec2<f32>(1.0)));
        let s20 = sample_bayer_bilinear_dn(clamp(uv20, vec2<f32>(0.0), vec2<f32>(1.0)));
        let s30 = sample_bayer_bilinear_dn(clamp(uv30, vec2<f32>(0.0), vec2<f32>(1.0)));
        let s21 = sample_bayer_bilinear_dn(clamp(uv21, vec2<f32>(0.0), vec2<f32>(1.0)));
        let s31 = sample_bayer_bilinear_dn(clamp(uv31, vec2<f32>(0.0), vec2<f32>(1.0)));

        let q_l_avg = 0.25 * (s00.quad + s10.quad + s01.quad + s11.quad);
        let q_r_avg = 0.25 * (s20.quad + s30.quad + s21.quad + s31.quad);
        bl = eval_block_from_quad(q_l_avg, s00.raw_brightest, sx_l, sy_l, in_l, mask_l, du_orig_l, dv_orig, tile_lsc);
        br = eval_block_from_quad(q_r_avg, s20.raw_brightest, sx_r, sy_r, in_r, mask_r, du_orig_r, dv_orig, tile_lsc);

        let lw = vec3<f32>(0.2126, 0.7152, 0.0722);
        let ccm_y = vec3<f32>(
            lw.x * params.ccm_row0.x + lw.y * params.ccm_row1.x + lw.z * params.ccm_row2.x,
            lw.x * params.ccm_row0.y + lw.y * params.ccm_row1.y + lw.z * params.ccm_row2.y,
            lw.x * params.ccm_row0.z + lw.y * params.ccm_row1.z + lw.z * params.ccm_row2.z
        );
        let raw00 = eval_subpixel_y(s00.quad, i00, m00, tile_lsc, ccm_y, digital_nv);
        let raw10 = eval_subpixel_y(s10.quad, i10, m10, tile_lsc, ccm_y, digital_nv);
        let raw01 = eval_subpixel_y(s01.quad, i01, m01, tile_lsc, ccm_y, digital_nv);
        let raw11 = eval_subpixel_y(s11.quad, i11, m11, tile_lsc, ccm_y, digital_nv);
        let raw20 = eval_subpixel_y(s20.quad, i20, m20, tile_lsc, ccm_y, digital_nv);
        let raw30 = eval_subpixel_y(s30.quad, i30, m30, tile_lsc, ccm_y, digital_nv);
        let raw21 = eval_subpixel_y(s21.quad, i21, m21, tile_lsc, ccm_y, digital_nv);
        let raw31 = eval_subpixel_y(s31.quad, i31, m31, tile_lsc, ccm_y, digital_nv);

        // Anchor each 2x2 block's mean Y to bl.rgb / br.rgb so color filters & highlight rolloff match 1:1.
        let yl_blk = dot(bl.rgb, lw);
        let yr_blk = dot(br.rgb, lw);
        let avg_l = 0.25 * (raw00 + raw10 + raw01 + raw11);
        let avg_r = 0.25 * (raw20 + raw30 + raw21 + raw31);
        let scale_l = select(1.0, clamp(yl_blk / max(avg_l, 0.015), 0.35, 1.85), params.color_filter != 0u);
        let scale_r = select(1.0, clamp(yr_blk / max(avg_r, 0.015), 0.35, 1.85), params.color_filter != 0u);
        let sharp_k = sharp_v * 0.38 * iso_detail_gate;

        let dl00 = (raw00 - avg_l);
        let dl10 = (raw10 - avg_l);
        let dl01 = (raw01 - avg_l);
        let dl11 = (raw11 - avg_l);
        y00_f = raw00 * scale_l + clamp(sign(dl00) * max(abs(dl00) - 0.010, 0.0) * sharp_k, -0.09, 0.09);
        y10_f = raw10 * scale_l + clamp(sign(dl10) * max(abs(dl10) - 0.010, 0.0) * sharp_k, -0.09, 0.09);
        y01_f = raw01 * scale_l + clamp(sign(dl01) * max(abs(dl01) - 0.010, 0.0) * sharp_k, -0.09, 0.09);
        y11_f = raw11 * scale_l + clamp(sign(dl11) * max(abs(dl11) - 0.010, 0.0) * sharp_k, -0.09, 0.09);

        let dr20 = (raw20 - avg_r);
        let dr30 = (raw30 - avg_r);
        let dr21 = (raw21 - avg_r);
        let dr31 = (raw31 - avg_r);
        y20_f = raw20 * scale_r + clamp(sign(dr20) * max(abs(dr20) - 0.010, 0.0) * sharp_k, -0.09, 0.09);
        y30_f = raw30 * scale_r + clamp(sign(dr30) * max(abs(dr30) - 0.010, 0.0) * sharp_k, -0.09, 0.09);
        y21_f = raw21 * scale_r + clamp(sign(dr21) * max(abs(dr21) - 0.010, 0.0) * sharp_k, -0.09, 0.09);
        y31_f = raw31 * scale_r + clamp(sign(dr31) * max(abs(dr31) - 0.010, 0.0) * sharp_k, -0.09, 0.09);
    }

    // Optional lightweight 3A/AWB/CAF stats during single-ISP dual-tap recording
    // (16x16 pixel stride at <=1080p, 64x32 pixel stride at 4K -> ~4,080 samples, zero contention).
    let x_mask = select(3u, 15u, params.dst_width >= 2560u);
    let y_mask = select(7u, 15u, params.dst_width >= 2560u);
    if ((params.flags & 16u) == 0u
        && (gid.x & x_mask) == 0u
        && (gid.y & y_mask) == 0u
        && bl.in_bounds) {
        let raw_bright_norm = clamp(
            (bl.raw_brightest - params.black_level) * params.inv_white_span,
            0.0,
            1.0
        );
        let hbin = min(u32(raw_bright_norm * 255.0), 255u);
        atomicAdd(&stats.histogram[hbin], 1u);

        let post_rgb = lift_rgb(bl.linear_rgb * params.wb_gains.rgb, digital_nv);
        let post_luma = clamp(dot(post_rgb, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0, TONE_RANGE);
        atomicAdd(&stats.sum_luma_post, u32(post_luma * 1024.0));
        atomicAdd(&stats.sum_r, u32(clamp(bl.linear_rgb.r, 0.0, 1.0) * 1024.0));
        atomicAdd(&stats.sum_g, u32(clamp(bl.linear_rgb.g, 0.0, 1.0) * 1024.0));
        atomicAdd(&stats.sum_b, u32(clamp(bl.linear_rgb.b, 0.0, 1.0) * 1024.0));
        atomicAdd(&stats.sample_count, 1u);

        let white_lvl = max(params.ccm_row2.w, 950.0);
        if (bl.raw_brightest >= white_lvl - 20.0) {
            atomicAdd(&stats.clipped_count, 1u);
        } else {
            let zx = min(x0 * ZONES_X / max(params.dst_width, 1u), ZONES_X - 1u);
            let zy = min(y0 * ZONES_Y / max(params.dst_height, 1u), ZONES_Y - 1u);
            let zbase = (zy * ZONES_X + zx) * 4u;
            atomicAdd(&stats.zones[zbase + 0u], u32(clamp(bl.linear_rgb.r, 0.0, 1.0) * 16384.0));
            atomicAdd(&stats.zones[zbase + 1u], u32(clamp(bl.linear_rgb.g, 0.0, 1.0) * 16384.0));
            atomicAdd(&stats.zones[zbase + 2u], u32(clamp(bl.linear_rgb.b, 0.0, 1.0) * 16384.0));
            atomicAdd(&stats.zones[zbase + 3u], 1u);
        }

        let du_c = (f32(x0) + 1.0) / f32(params.dst_width);
        let dv_c = (f32(y0) + 1.0) / f32(params.dst_height);
        let af_u = params.dist_k2_af_roi.y;
        let af_v = params.dist_k2_af_roi.z;
        if (abs(du_c - af_u) < 0.16 && abs(dv_c - af_v) < 0.16) {
            let sx_m = select(0u, bl.sx - 2u, bl.sx >= 2u);
            let sx_p = min(bl.sx + 2u, params.src_width - 1u);
            let sy_m = select(0u, bl.sy - 2u, bl.sy >= 2u);
            let sy_p = min(bl.sy + 2u, params.src_height - 1u);
            let ql = sample_bayer_quad_dn(sx_m, bl.sy);
            let qr = sample_bayer_quad_dn(sx_p, bl.sy);
            let qt = sample_bayer_quad_dn(bl.sx, sy_m);
            let qb = sample_bayer_quad_dn(bl.sx, sy_p);
            let g0 = max(0.5 * (bl.q0.y + bl.q0.z) - params.black_level, 0.0) * params.inv_white_span;
            let gl_v = max(0.5 * (ql.y + ql.z) - params.black_level, 0.0) * params.inv_white_span;
            let gr_v = max(0.5 * (qr.y + qr.z) - params.black_level, 0.0) * params.inv_white_span;
            let gt_v = max(0.5 * (qt.y + qt.z) - params.black_level, 0.0) * params.inv_white_span;
            let gb_v = max(0.5 * (qb.y + qb.z) - params.black_level, 0.0) * params.inv_white_span;
            let gx_v = abs(gr_v - gl_v);
            let gy_v = abs(gb_v - gt_v);
            let lap = abs(4.0 * g0 - gl_v - gr_v - gt_v - gb_v) * 0.5;
            let raw_e = max(0.0, (gx_v + gy_v + lap) - 0.008);
            let energy = min(raw_e * raw_e * 65536.0 + raw_e * 2048.0, 65535.0);
            atomicAdd(&stats.sharpness_accum, u32(energy));
            atomicAdd(&stats.sharpness_luma, u32(g0 * 4096.0 + 1.0));
        }
    }

    let y00 = luma_to_y_u32(y00_f);
    let y10 = luma_to_y_u32(y10_f);
    let y20 = luma_to_y_u32(y20_f);
    let y30 = luma_to_y_u32(y30_f);
    let y01 = luma_to_y_u32(y01_f);
    let y11 = luma_to_y_u32(y11_f);
    let y21 = luma_to_y_u32(y21_f);
    let y31 = luma_to_y_u32(y31_f);

    let row0_word = y00 | (y10 << 8u) | (y20 << 16u) | (y30 << 24u);
    let row1_word = y01 | (y11 << 8u) | (y21 << 16u) | (y31 << 24u);

    let stride_words = select(tiles_x, params.nv12_layout.x, params.nv12_layout.x >= tiles_x);
    let y_rows = select(
        params.dst_height,
        params.nv12_layout.y,
        params.nv12_layout.y >= params.dst_height
    );

    out_nv12[y0 * stride_words + gid.x] = row0_word;
    out_nv12[(y0 + 1u) * stride_words + gid.x] = row1_word;

    // Edge-preserving horizontal chroma blend in low light prevents HEVC color shimmer.
    let dh_blk = dot(br.rgb - bl.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let chroma_nr = clamp(params.tuning_params.z, 0.0, 1.0);
    let flat_w = select(0.0, 0.25 * chroma_nr, abs(dh_blk) < 0.06);
    let rgb_l_uv = mix(bl.rgb, br.rgb, flat_w);
    let rgb_r_uv = mix(br.rgb, bl.rgb, flat_w);

    let uv_word = rgb_to_u(rgb_l_uv)
        | (rgb_to_v(rgb_l_uv) << 8u)
        | (rgb_to_u(rgb_r_uv) << 16u)
        | (rgb_to_v(rgb_r_uv) << 24u);

    let y_words = y_rows * stride_words;
    out_nv12[y_words + gid.y * stride_words + gid.x] = uv_word;
}
