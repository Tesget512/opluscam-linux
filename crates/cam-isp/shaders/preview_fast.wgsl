// Ultra-fast smartphone-grade GPU-ISP viewfinder compute shader (Batch A Overhaul).
// Key Adreno 730 optimizations:
//   1. Coalesced landscape-oriented workgroup dispatch + bank-conflict-free 16x17
//      shared-memory tile transpose when `rotation_cw == 90 || 270`, eliminating
//      5 KB-strided RAW10 cache thrashing on portrait viewfinders.
//   2. Area/bilinearly pre-filtered 2x2 Bayer-quad fetch (`read_raw10_two_pairs_dn`
//      unpacks 4 MIPI RAW10 pixels in 2 u32 loads when 4-px aligned) eliminating
//      stair-step aliasing and moire while cutting shot-noise variance by ~2x,
//      paired with workgroup-shared `tile_rgb[256]` 3x3 Anscombe denoise + cored USM.
//   3. Workgroup-shared 3A stats reduction (~16x fewer global atomics at 1080p).
//   4. 3-DOF EIS (pitch/yaw UV + roll rotation) + Kannala-Brandt ultrawide
//      undistortion + Photo Auto-HDR / Video Movie-HDR tone curves.

struct PreviewUniforms {
    src_width: u32,
    src_height: u32,
    src_stride: u32,
    bayer_order: u32,
    dst_width: u32,
    dst_height: u32,
    rotation_cw: u32,
    mirror_x: u32,
    undistort_mode: u32, // 0=off, 1=Kannala-Brandt rectilinear, 2=circular fisheye mask
    flags: u32,          // bit0=focus_peaking, bit1=zebra, bit2=video_pipeline, bit3=quad_bayer, bit4=skip_stats
    color_filter: u32,   // ColorFilter::shader_index()
    _pad0: u32,
    black_level: f32,
    inv_white_span: f32,
    digital_zoom: f32,
    lsc_attenuation: f32,
    dist_fx_fy_cx_cy: vec4<f32>,
    dist_cal_frect_k1: vec4<f32>,
    dist_k2_af_roi: vec4<f32>, // [k2, af_u, af_v, digital_gain]
    wb_gains: vec4<f32>,       // [wb_r, wb_g, wb_b, sharpen_strength]
    ccm_row0: vec4<f32>,       // [m00, m01, m02, eis_u]
    ccm_row1: vec4<f32>,       // [m10, m11, m12, eis_v]
    ccm_row2: vec4<f32>,       // [m20, m21, m22, white_level]
    nv12_layout: vec4<u32>,    // [stride_words, y_rows, preview_stride_words, 0]
    tuning_params: vec4<f32>,  // [hdr_preview_strength, luma_nr, chroma_nr, eis_roll_rad]
}

struct PreviewStats {
    histogram: array<atomic<u32>, 256>,
    // 16x12 zones, 4 u32s per zone: [sum_r_q14, sum_g_q14, sum_b_q14, count]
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

const ZONES_X: u32 = 16u;
const ZONES_Y: u32 = 12u;
const TONE_RANGE: f32 = 4.0;
const TONE_BIT_BASE: u32 = 0x39000000u;
const TONE_BIT_SHIFT: u32 = 16u;
const CLIP_RAMP: f32 = 120.0;

@group(0) @binding(0) var<uniform> params: PreviewUniforms;
@group(0) @binding(1) var<storage, read> raw_bytes: array<u32>;
@group(0) @binding(2) var<storage, read> lsc_grid: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> out_rgba8: array<u32>;
@group(0) @binding(4) var<storage, read_write> stats: PreviewStats;
@group(0) @binding(5) var<storage, read> tone_lut: array<u32>;

// Shared tile buffers:
// - tile_rgb: 16x16 linear post-AWB/HDR RGB (.rgb) + green luma (.w) in on-chip LDS
//   for zero-extra-RAW-load 3x3 Anscombe YCoCg bilateral denoise + cored sharpening
// - tile_out: 16x17 padded RGBA8 tile for bank-conflict-free coalesced 90/270 transpose
var<workgroup> tile_rgb: array<vec4<f32>, 256>;
var<workgroup> tile_out: array<u32, 272>;
var<workgroup> wg_sum_r: atomic<u32>;
var<workgroup> wg_sum_g: atomic<u32>;
var<workgroup> wg_sum_b: atomic<u32>;
var<workgroup> wg_sum_luma: atomic<u32>;
var<workgroup> wg_cnt: atomic<u32>;
var<workgroup> wg_clip: atomic<u32>;
var<workgroup> wg_sharp: atomic<u32>;
var<workgroup> wg_sluma: atomic<u32>;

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

// Reads an even-aligned pair of adjacent MIPI RAW10 pixels `(bx_even, bx_even+1)`
// from the same 5-byte group using only 2 u32 storage loads instead of 4.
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

fn reorder_bayer_quad(p00: f32, p10: f32, p01: f32, p11: f32) -> vec4<f32> {
    if (params.bayer_order == 0u) {
        return vec4<f32>(p00, p10, p01, p11); // R, G1, G2, B
    } else if (params.bayer_order == 1u) {
        return vec4<f32>(p10, p00, p11, p01);
    } else if (params.bayer_order == 2u) {
        return vec4<f32>(p01, p00, p11, p10);
    } else {
        return vec4<f32>(p11, p10, p01, p00);
    }
}

// Reads two even-aligned adjacent Bayer pairs `(bx0, bx0+1)` and `(bx1, bx1+1)` on row `y`.
// When `bx0` is 4-pixel-aligned and `bx1 == bx0 + 2`, unpacks all 4 MIPI RAW10 pixels
// from ONE 5-byte group using only 2 u32 storage loads.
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

// Area/bilinearly pre-filtered 2x2 Bayer-quad sampler in linear sensor DN space.
// Eliminates nearest-quad stair-stepping, Nyquist aliasing, and moire while cutting
// sensor shot-noise variance by ~2x before denoising and tone mapping. Also returns
// the un-averaged nearest raw quad peak DN so AE clip stats remain physically exact.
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

fn lift_rgb(v: vec3<f32>, digital: f32) -> vec3<f32> {
    let p = max(v, vec3<f32>(0.0));
    return (p * digital) / (vec3<f32>(1.0) + (digital - 1.0) * p);
}

fn tone_lookup_f(v: f32) -> f32 {
    let vc = clamp(v, 0.0, TONE_RANGE);
    let bits = bitcast<u32>(vc);
    let idx = select(0u, min((bits - TONE_BIT_BASE) >> TONE_BIT_SHIFT, 1920u), bits > TONE_BIT_BASE);
    let w = tone_lut[idx >> 2u];
    return f32((w >> ((idx & 3u) * 8u)) & 0xffu) * (1.0 / 255.0);
}

fn apply_tone_lut(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(tone_lookup_f(rgb.r), tone_lookup_f(rgb.g), tone_lookup_f(rgb.b));
}

// OPLUS / Qualcomm sce11-inspired skin-protected vibrance: boosts muted non-skin colors
// cleanly after tone mapping while protecting deep shadows and natural human skin tones.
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

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    // Initialize workgroup-local 3A accumulators (packed tone_lut stays hot in L1/UCHE).
    let lidx = lid.y * 16u + lid.x;
    if (lidx == 0u) {
        atomicStore(&wg_sum_r, 0u);
        atomicStore(&wg_sum_g, 0u);
        atomicStore(&wg_sum_b, 0u);
        atomicStore(&wg_sum_luma, 0u);
        atomicStore(&wg_cnt, 0u);
        atomicStore(&wg_clip, 0u);
        atomicStore(&wg_sharp, 0u);
        atomicStore(&wg_sluma, 0u);
    }
    workgroupBarrier();

    // For 90/270-degree portrait rotation, dispatch is transposed so `lid.x` sweeps
    // horizontally along sensor scanlines (100% coalesced RAW10 storage reads!).
    let is_rot90 = params.rotation_cw == 90u || params.rotation_cw == 270u;
    let px = select(wg_id.x * 16u + lid.x, wg_id.y * 16u + lid.y, is_rot90);
    let py = select(wg_id.y * 16u + lid.y, wg_id.x * 16u + lid.x, is_rot90);
    let valid = px < params.dst_width && py < params.dst_height;

    var rgb = vec3<f32>(0.0);
    var du_orig = 0.5;
    var dv_orig = 0.5;
    var fisheye_mask = 1.0;
    var in_bounds = false;
    var sx = 0u;
    var sy = 0u;
    var q0 = vec4<f32>(0.0);
    var tile_g = 0.0;

    if (valid) {
        du_orig = (f32(px) + 0.5) / f32(params.dst_width);
        dv_orig = (f32(py) + 0.5) / f32(params.dst_height);

        var up_w = f32(params.src_width);
        var up_h = f32(params.src_height);
        if (is_rot90) {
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

        // Optional 3-DOF EIS roll rotation around sensor center before zoom/translation.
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

        in_bounds = uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0;
        let uvc = clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0));
        sx = u32(uvc.x * f32(max(params.src_width, 1u) - 1u));
        sy = u32(uvc.y * f32(max(params.src_height, 1u) - 1u));

        // 2x2 bilinearly pre-filtered Bayer-quad fetch in linear sensor space
        // (eliminates aliasing & diagonal stair-stepping; un-averaged peak kept for AE clip).
        let bs = sample_bayer_bilinear_dn(uvc);
        q0 = bs.quad;
        let raw_brightest = bs.raw_brightest;
        let brightest = max(max(q0.x, q0.y), max(q0.z, q0.w));
        let white_lvl = max(params.ccm_row2.w, 950.0);
        let knee = white_lvl - CLIP_RAMP;

        let lsc = sample_lsc(uvc.x, uvc.y);
        var linear_rgb = max(
            vec3<f32>(q0.x, 0.5 * (q0.y + q0.z), q0.w) - vec3<f32>(params.black_level),
            vec3<f32>(0.0)
        ) * params.inv_white_span * lsc;
        if (!in_bounds) {
            linear_rgb = vec3<f32>(0.0);
        }
        tile_g = select(0.0, linear_rgb.g, in_bounds);

        // Workgroup-reduced 3A stats (1 sample/WG at >=262k px, 4/WG on tiny test frames).
        let is_large = params.dst_width * params.dst_height >= 262144u;
        let take_sample = select(
            (lid.x & 7u) == 0u && (lid.y & 7u) == 0u,
            lid.x == 8u && lid.y == 8u,
            is_large
        );
        let digital = max(params.dist_k2_af_roi.w, 1.0);
        if ((params.flags & 16u) == 0u && take_sample && in_bounds) {
            let raw_bright_norm = clamp(
                (raw_brightest - params.black_level) * params.inv_white_span,
                0.0,
                1.0
            );
            let hbin = min(u32(raw_bright_norm * 255.0), 255u);
            atomicAdd(&stats.histogram[hbin], 1u);

            let post_rgb = lift_rgb(linear_rgb * params.wb_gains.rgb, digital);
            let post_luma = clamp(dot(post_rgb, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0, TONE_RANGE);
            atomicAdd(&wg_sum_luma, u32(post_luma * 1024.0));
            atomicAdd(&wg_sum_r, u32(clamp(linear_rgb.r, 0.0, 1.0) * 1024.0));
            atomicAdd(&wg_sum_g, u32(clamp(linear_rgb.g, 0.0, 1.0) * 1024.0));
            atomicAdd(&wg_sum_b, u32(clamp(linear_rgb.b, 0.0, 1.0) * 1024.0));
            atomicAdd(&wg_cnt, 1u);

            if (raw_brightest >= white_lvl - 20.0) {
                atomicAdd(&wg_clip, 1u);
            } else {
                let zx = min(px * ZONES_X / max(params.dst_width, 1u), ZONES_X - 1u);
                let zy = min(py * ZONES_Y / max(params.dst_height, 1u), ZONES_Y - 1u);
                let zbase = (zy * ZONES_X + zx) * 4u;
                atomicAdd(&stats.zones[zbase + 0u], u32(clamp(linear_rgb.r, 0.0, 1.0) * 16384.0));
                atomicAdd(&stats.zones[zbase + 1u], u32(clamp(linear_rgb.g, 0.0, 1.0) * 16384.0));
                atomicAdd(&stats.zones[zbase + 2u], u32(clamp(linear_rgb.b, 0.0, 1.0) * 16384.0));
                atomicAdd(&stats.zones[zbase + 3u], 1u);
            }

            let af_u = params.dist_k2_af_roi.y;
            let af_v = params.dist_k2_af_roi.z;
            if (abs(du_orig - af_u) < 0.18 && abs(dv_orig - af_v) < 0.18) {
                // Noise-resistant 2x2-smoothed green gradient at stride +/-4px with gain-scaled
                // coring so ISO 6400 sensor shot noise NEVER masquerades as optical focus sharpness.
                let sx_m4 = select(0u, sx - 4u, sx >= 4u);
                let sx_m2 = select(0u, sx - 2u, sx >= 2u);
                let sx_p2 = min(sx + 2u, params.src_width - 1u);
                let sx_p4 = min(sx + 4u, params.src_width - 1u);
                let sy_m4 = select(0u, sy - 4u, sy >= 4u);
                let sy_m2 = select(0u, sy - 2u, sy >= 2u);
                let sy_p2 = min(sy + 2u, params.src_height - 1u);
                let sy_p4 = min(sy + 4u, params.src_height - 1u);

                let q_r1 = sample_bayer_quad_dn(sx_p2, sy);
                let q_b1 = sample_bayer_quad_dn(sx, sy_p2);
                let q_l2 = sample_bayer_quad_dn(sx_m4, sy);
                let q_l1 = sample_bayer_quad_dn(sx_m2, sy);
                let q_r2 = sample_bayer_quad_dn(sx_p4, sy);
                let q_t2 = sample_bayer_quad_dn(sx, sy_m4);
                let q_t1 = sample_bayer_quad_dn(sx, sy_m2);
                let q_b2 = sample_bayer_quad_dn(sx, sy_p4);

                let g0 = (max(0.5 * (q0.y + q0.z) - params.black_level, 0.0)
                    + max(0.5 * (q_r1.y + q_r1.z) - params.black_level, 0.0)
                    + max(0.5 * (q_b1.y + q_b1.z) - params.black_level, 0.0))
                    * (params.inv_white_span * 0.333333);
                let gl = (max(0.5 * (q_l2.y + q_l2.z) - params.black_level, 0.0)
                    + max(0.5 * (q_l1.y + q_l1.z) - params.black_level, 0.0))
                    * (params.inv_white_span * 0.5);
                let gr = (max(0.5 * (q_r1.y + q_r1.z) - params.black_level, 0.0)
                    + max(0.5 * (q_r2.y + q_r2.z) - params.black_level, 0.0))
                    * (params.inv_white_span * 0.5);
                let gt = (max(0.5 * (q_t2.y + q_t2.z) - params.black_level, 0.0)
                    + max(0.5 * (q_t1.y + q_t1.z) - params.black_level, 0.0))
                    * (params.inv_white_span * 0.5);
                let gb = (max(0.5 * (q_b1.y + q_b1.z) - params.black_level, 0.0)
                    + max(0.5 * (q_b2.y + q_b2.z) - params.black_level, 0.0))
                    * (params.inv_white_span * 0.5);

                let gx_v = abs(gr - gl);
                let gy_v = abs(gb - gt);
                let lap = abs(4.0 * g0 - gl - gr - gt - gb) * 0.5;
                // Luminance-aware Poisson shot-noise coring: scales with sqrt(g0 * iso)
                // so real dim-room optical edges survive at ISO 6400 instead of zeroing out.
                let iso_g = clamp(max(f32(params._pad0) * (1.0 / 256.0), f32(params.nv12_layout.w) * 0.01), 1.0, 64.0);
                let noise_floor = 0.0025
                    + 0.0038 * sqrt(max(g0, 0.004) * iso_g)
                    + 0.0008 * sqrt(iso_g);
                let raw_e = max(0.0, (gx_v + gy_v + lap) - noise_floor);
                let energy = min(raw_e * raw_e * 65536.0 + raw_e * 2048.0, 65535.0);
                atomicAdd(&wg_sharp, u32(energy));
                atomicAdd(&wg_sluma, u32(g0 * 4096.0 + 48.0));
            }
        }

        // Apply AWB + nonlinear 3-stage digital shadow lift.
        rgb = lift_rgb(linear_rgb * params.wb_gains.rgb, digital);

        // Highlight saturation rolloff (smoothly desaturates clipped lamps/windows to white).
        if (brightest > knee && in_bounds) {
            let clipping = clamp((brightest - knee) / CLIP_RAMP, 0.0, 1.0);
            let strongest = max(max(rgb.r, rgb.g), rgb.b);
            let weakest = min(min(rgb.r, rgb.g), rgb.b);
            let grey = clamp((weakest / max(strongest, 1e-6) - 0.2) / 0.2, 0.0, 1.0);
            let white = clipping * grey * grey * (3.0 - 2.0 * grey);
            rgb = rgb + (vec3<f32>(TONE_RANGE) - rgb) * white;
        }

        let is_video = (params.flags & 4u) != 0u;
        let hdr_k = clamp(params.tuning_params.x, 0.0, 1.0);
        if (!is_video && hdr_k > 0.01 && in_bounds) {
            let lin_y = max(dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-4);
            // Anchor deep blacks firmly while lifting mid-shadows & rolling off highlights
            // to match the calibrated still HDR+ tone curve 1:1.
            let dark_anchor = smoothstep(0.015, 0.075, lin_y);
            let shadow_lift = 1.0 + hdr_k * 0.22 * dark_anchor / (1.0 + lin_y * (6.0 + 14.0 * lin_y));
            let hi_comp = 1.0 / (1.0 + hdr_k * 0.30 * max(lin_y - 0.60, 0.0));
            rgb = rgb * (shadow_lift * hi_comp);
        } else if (is_video && in_bounds) {
            let lin_y = max(dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-4);
            let dark_anchor = smoothstep(0.015, 0.075, lin_y);
            let movie_lift = 1.0 + 0.08 * dark_anchor / (1.0 + lin_y * (6.0 + 14.0 * lin_y));
            let movie_knee = 1.0 / (1.0 + 0.16 * max(lin_y - 0.72, 0.0));
            rgb = rgb * (movie_lift * movie_knee);
        }
    }

    // Publish per-pixel linear post-AWB/HDR RGB + green luma into on-chip LDS
    // for zero-extra-RAW-load 3x3 Anscombe bilateral denoise & cored sharpening.
    tile_rgb[lid.y * 16u + lid.x] = vec4<f32>(max(rgb, vec3<f32>(0.0)), tile_g);
    workgroupBarrier();

    // Flush reduced workgroup 3A stats once per 16x16 tile (16x fewer global atomics!).
    if (lid.x == 0u && lid.y == 0u) {
        let cnt = atomicLoad(&wg_cnt);
        if (cnt > 0u) {
            atomicAdd(&stats.sum_r, atomicLoad(&wg_sum_r));
            atomicAdd(&stats.sum_g, atomicLoad(&wg_sum_g));
            atomicAdd(&stats.sum_b, atomicLoad(&wg_sum_b));
            atomicAdd(&stats.sum_luma_post, atomicLoad(&wg_sum_luma));
            atomicAdd(&stats.sample_count, cnt);
            let clip = atomicLoad(&wg_clip);
            if (clip > 0u) {
                atomicAdd(&stats.clipped_count, clip);
            }
            let sh = atomicLoad(&wg_sharp);
            let sl = atomicLoad(&wg_sluma);
            if (sl > 0u) {
                atomicAdd(&stats.sharpness_accum, sh);
                atomicAdd(&stats.sharpness_luma, sl);
            }
        }
    }

    var packed_rgba = 255u << 24u;
    if (valid) {
        let is_video = (params.flags & 4u) != 0u;
        let digital = max(params.dist_k2_af_roi.w, 1.0);
        let iso_gain = max(f32(params._pad0) * (1.0 / 256.0), 1.0);
        let eff_gain = iso_gain * digital;
        let dim_x = select(params.dst_width, params.dst_height, is_rot90);
        let dim_y = select(params.dst_height, params.dst_width, is_rot90);
        let max_lx = min(15u, dim_x - 1u - wg_id.x * 16u);
        let max_ly = min(15u, dim_y - 1u - wg_id.y * 16u);
        let lx_m = select(0u, lid.x - 1u, lid.x > 0u);
        let lx_p = min(lid.x + 1u, max_lx);
        let ly_m = select(0u, lid.y - 1u, lid.y > 0u);
        let ly_p = min(lid.y + 1u, max_ly);

        // On-chip 3x3 Anscombe-domain YCoCg bilateral denoiser (ZERO extra global loads!).
        // Eliminates raw Bayer salt-and-pepper grain & color blotches in real-time viewfinder.
        let luma_nr = clamp(params.tuning_params.y, 0.0, 1.0);
        let chroma_nr = clamp(params.tuning_params.z, 0.0, 1.0);
        if (eff_gain > 1.6 && (luma_nr > 0.03 || chroma_nr > 0.03) && in_bounds) {
            let cs = sqrt(max(rgb, vec3<f32>(0.0)));
            let cy = 0.25 * cs.r + 0.50 * cs.g + 0.25 * cs.b;
            let cco = 0.50 * (cs.r - cs.b);
            let ccg = 0.50 * cs.g - 0.25 * (cs.r + cs.b);

            let dark_t = 1.0 - smoothstep(0.06, 0.34, cy);
            let n_std = 0.0125 * sqrt(min(eff_gain, 128.0));
            let sig_y = max(n_std * (0.58 + 1.10 * luma_nr) * (1.0 + 0.45 * dark_t), 0.008);
            let sig_c = max(n_std * (2.15 + 3.40 * chroma_nr) * (1.0 + 0.95 * dark_t), 0.026);
            let sig_cc = max(sig_c * 1.40, 0.040);
            let inv_sy2 = 0.5 / (sig_y * sig_y);
            let inv_sc2 = 0.5 / (sig_c * sig_c);
            let inv_scc2 = 0.5 / (sig_cc * sig_cc);

            var sy_acc = cy;
            var wy_acc = 1.0;
            var sco_acc = cco;
            var scg_acc = ccg;
            var wc_acc = 1.0;

            for (var oy: u32 = 0u; oy < 3u; oy = oy + 1u) {
                let ly_cur = select(select(ly_m, lid.y, oy == 1u), ly_p, oy == 2u);
                let row_off = ly_cur * 16u;
                for (var ox: u32 = 0u; ox < 3u; ox = ox + 1u) {
                    if (ox == 1u && oy == 1u) {
                        continue;
                    }
                    let lx_cur = select(select(lx_m, lid.x, ox == 1u), lx_p, ox == 2u);
                    let spatial_w = select(0.55, 0.85, ox == 1u || oy == 1u);
                    let nr = tile_rgb[row_off + lx_cur].rgb;
                    let ns = sqrt(max(nr, vec3<f32>(0.0)));
                    let ny = 0.25 * ns.r + 0.50 * ns.g + 0.25 * ns.b;
                    let nco = 0.50 * (ns.r - ns.b);
                    let ncg = 0.50 * ns.g - 0.25 * (ns.r + ns.b);
                    let dy = ny - cy;
                    let dy2 = dy * dy;
                    let dco = nco - cco;
                    let dcg = ncg - ccg;
                    let dc2 = dco * dco + dcg * dcg;
                    let wy = spatial_w * exp(-dy2 * inv_sy2);
                    let wc = spatial_w * exp(-dy2 * inv_sc2 - dc2 * inv_scc2);
                    sy_acc = sy_acc + ny * wy;
                    wy_acc = wy_acc + wy;
                    sco_acc = sco_acc + nco * wc;
                    scg_acc = scg_acc + ncg * wc;
                    wc_acc = wc_acc + wc;
                }
            }
            let fy = sy_acc / wy_acc;
            let fco = sco_acc / wc_acc;
            let fcg = scg_acc / wc_acc;
            let fs = max(vec3<f32>(fy + fco - fcg, fy + fcg, fy - fco - fcg), vec3<f32>(0.0));
            rgb = fs * fs;
        }

        // Gain-adaptive cored unsharp masking (crisp optical edges in daylight, zero grain boost at high ISO).
        let sharp_k = params.wb_gains.w;
        if (sharp_k > 0.01 && in_bounds) {
            let l_l = tile_rgb[lid.y * 16u + lx_m].w;
            let l_r = tile_rgb[lid.y * 16u + lx_p].w;
            let l_t = tile_rgb[ly_m * 16u + lid.x].w;
            let l_b = tile_rgb[ly_p * 16u + lid.x].w;
            let l_avg = 0.25 * (l_l + l_r + l_t + l_b);
            let raw_d = (tile_g - l_avg) / max(tile_g + 0.025, 0.025);
            let coring = 0.008 + 0.014 * sqrt(min(eff_gain, 96.0));
            let cored = sign(raw_d) * max(abs(raw_d) - coring, 0.0);
            let iso_taper = 1.0 / (1.0 + 0.16 * max(eff_gain - 2.5, 0.0));
            let dark_gate = smoothstep(0.018, 0.08, tile_g);
            let scale_k = select(1.0, 0.85, is_video) * iso_taper * dark_gate;
            let boost = clamp(cored * sharp_k * scale_k, -0.14, 0.20);
            rgb = max(rgb * (1.0 + boost), vec3<f32>(0.0));
        }

        // Sensor CCT-interpolated 3x3 CCM * Color Look matrix -> 14-point Filmic Tone LUT.
        rgb = vec3<f32>(
            dot(rgb, params.ccm_row0.rgb),
            dot(rgb, params.ccm_row1.rgb),
            dot(rgb, params.ccm_row2.rgb)
        );
        let toned = apply_oplus_vibrance(apply_tone_lut(rgb), select(0.16, 0.10, is_video));
        var out_rgb = apply_color_filter(toned, du_orig, dv_orig) * fisheye_mask;

        // Low-light shadow chroma stabilization keyed to actual sensor eff_gain (not just digital_gain!).
        if ((eff_gain > 2.2 || is_video) && in_bounds) {
            let out_luma = dot(out_rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
            let thresh = select(0.26, 0.28, is_video);
            if (out_luma < thresh) {
                let gain_t = clamp((log2(max(eff_gain, 1.0)) - 1.0) / 4.2, 0.0, 1.0);
                let floor_sat = 1.0 - 0.62 * chroma_nr * max(gain_t, select(0.0, 0.22, is_video));
                let damp = mix(floor_sat, 1.0, out_luma / thresh);
                out_rgb = mix(vec3<f32>(out_luma), out_rgb, damp);
            }
        }

        // Pro-mode Focus Peaking (Realme Yellow #FFC800 highlight on high local RAW gradient).
        if ((params.flags & 1u) != 0u && in_bounds) {
            let l_r = tile_rgb[lid.y * 16u + lx_p].w;
            let l_b = tile_rgb[ly_p * 16u + lid.x].w;
            let edge = abs(l_r - tile_g) + abs(l_b - tile_g);
            if (edge > 0.075) {
                out_rgb = mix(out_rgb, vec3<f32>(1.0, 0.78, 0.0), 0.78);
            }
        }

        // Pro-mode Zebra highlight warning.
        if ((params.flags & 2u) != 0u) {
            let luma = dot(out_rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
            if (luma > 0.96 && (((px + py) >> 2u) & 1u) == 0u) {
                out_rgb = vec3<f32>(1.0, 0.2, 0.2);
            }
        }

        let r8 = u32(clamp(out_rgb.r, 0.0, 1.0) * 255.0 + 0.5);
        let g8 = u32(clamp(out_rgb.g, 0.0, 1.0) * 255.0 + 0.5);
        let b8 = u32(clamp(out_rgb.b, 0.0, 1.0) * 255.0 + 0.5);
        packed_rgba = r8 | (g8 << 8u) | (b8 << 16u) | (255u << 24u);
    }

    let out_stride = select(
        params.dst_width,
        params.nv12_layout.z,
        params.nv12_layout.z >= params.dst_width
    );
    tile_out[lid.y * 17u + lid.x] = packed_rgba;
    workgroupBarrier();

    if (is_rot90) {
        // Coalesced transposed writeback: `lid.x` sweeps horizontally along portrait `out_px`!
        let out_px = wg_id.y * 16u + lid.x;
        let out_py = wg_id.x * 16u + lid.y;
        if (out_px < params.dst_width && out_py < params.dst_height) {
            out_rgba8[out_py * out_stride + out_px] = tile_out[lid.x * 17u + lid.y];
        }
    } else if (valid) {
        out_rgba8[py * out_stride + px] = packed_rgba;
    }
}
