// High-FPS Per-Pixel 2x2-Bilinear Anti-Aliased RAW10 -> RGBA8 Video Viewfinder
// compute shader targeting Qualcomm Adreno 730 (Turnip) for locked 60fps 1080x1920
// and 30fps 1440x2560 (4K30) unrecording video preview (0 B LDS, 0 barriers!).
//
// Key Adreno 730 optimizations:
//   1. `@workgroup_size(8, 8, 1)` = 64 threads = 1 exact Adreno 730 wavefront:
//      on 90/270-degree portrait rotation, `lid.x` sweeps contiguous landscape RAW10
//      scanlines AND `lid.y` writes 16 contiguous RGBA8 pixels (64 B cache line)
//      per output row — coalesced reads AND writes with ZERO LDS and ZERO barriers.
//   2. Per-pixel 2x2 bilinear Bayer-quad pre-filtering (`read_raw10_two_pairs_dn`
//      unpacks 4 MIPI RAW10 pixels in 2 u32 loads when 4-px aligned) eliminates
//      2x2 blockiness, diagonal stair-step jaggies, and moire while cutting shot
//      noise variance by ~2x before tone mapping.
//   3. Hoisted affine UV stepping + 1 shared LSC fetch per 2x2 block + register-only
//      4-pixel Anscombe YCoCg chroma stabilization (zero extra global reads, zero
//      dynamic local array indexing, zero SFU `exp()` calls).
//   4. Branchless packed 1921-entry BT.709 tone LUT (1,924 B, 100% hot in L1/UCHE).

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
    color_filter: u32,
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

fn map_video_uv(px_f: f32, py_f: f32, crop_x: f32, crop_y: f32) -> vec3<f32> {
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

fn quad_to_linear_rgb(q: vec4<f32>, lsc: vec3<f32>, in_b: bool) -> vec3<f32> {
    if (!in_b) {
        return vec3<f32>(0.0);
    }
    return max(
        vec3<f32>(q.x, 0.5 * (q.y + q.z), q.w) - vec3<f32>(params.black_level),
        vec3<f32>(0.0)
    ) * params.inv_white_span * lsc;
}

fn finish_video_rgb(
    lin_rgb: vec3<f32>,
    brightest: f32,
    in_b: bool,
    mask: f32,
    du_orig: f32,
    dv_orig: f32,
    digital: f32,
    eff_gain: f32,
    knee: f32,
    chroma_nr: f32,
) -> vec3<f32> {
    var rgb = lift_rgb(lin_rgb * params.wb_gains.rgb, digital);
    if (brightest > knee && in_b) {
        let clipping = clamp((brightest - knee) / CLIP_RAMP, 0.0, 1.0);
        let strongest = max(max(rgb.r, rgb.g), rgb.b);
        let weakest = min(min(rgb.r, rgb.g), rgb.b);
        let grey = clamp((weakest / max(strongest, 1e-6) - 0.2) / 0.2, 0.0, 1.0);
        let white = clipping * grey * grey * (3.0 - 2.0 * grey);
        rgb = rgb + (vec3<f32>(TONE_RANGE) - rgb) * white;
    }

    // Fast rational Movie-HDR shadow detail lift & highlight knee (zero SFU exp()).
    if (in_b) {
        let lin_y = max(dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-4);
        let dark_anchor = smoothstep(0.015, 0.075, lin_y);
        let movie_lift = 1.0 + 0.08 * dark_anchor / (1.0 + lin_y * (6.0 + 14.0 * lin_y));
        let movie_knee = 1.0 / (1.0 + 0.16 * max(lin_y - 0.72, 0.0));
        rgb = rgb * (movie_lift * movie_knee);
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
    var out_rgb = apply_color_filter(mapped, du_orig, dv_orig) * mask;

    if (in_b && eff_gain > 2.4) {
        let out_luma = dot(out_rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        if (out_luma < 0.28) {
            let gain_t = clamp((log2(eff_gain) - 1.2) / 4.2, 0.0, 1.0);
            let floor_sat = 1.0 - 0.62 * chroma_nr * gain_t;
            let damp = mix(floor_sat, 1.0, out_luma / 0.28);
            out_rgb = mix(vec3<f32>(out_luma), out_rgb, damp);
        }
    }
    return out_rgb;
}

fn anscombe_blend_pixel(
    self_lin: vec3<f32>,
    nb_a: vec3<f32>,
    nb_b: vec3<f32>,
    nb_c: vec3<f32>,
    inv_sy2: f32,
    inv_sc2: f32,
) -> vec3<f32> {
    let wb = params.wb_gains.rgb;
    let cs = sqrt(max(self_lin * wb, vec3<f32>(0.0)));
    let cy = 0.25 * cs.r + 0.50 * cs.g + 0.25 * cs.b;
    let cco = 0.50 * (cs.r - cs.b);
    let ccg = 0.50 * cs.g - 0.25 * (cs.r + cs.b);

    let sa = sqrt(max(nb_a * wb, vec3<f32>(0.0)));
    let ya = 0.25 * sa.r + 0.50 * sa.g + 0.25 * sa.b;
    let coa = 0.50 * (sa.r - sa.b);
    let cga = 0.50 * sa.g - 0.25 * (sa.r + sa.b);
    let da2 = (ya - cy) * (ya - cy);
    let wya = 0.75 / (1.0 + da2 * inv_sy2);
    let wca = 0.90 / (1.0 + da2 * inv_sc2);

    let sb = sqrt(max(nb_b * wb, vec3<f32>(0.0)));
    let yb = 0.25 * sb.r + 0.50 * sb.g + 0.25 * sb.b;
    let cob = 0.50 * (sb.r - sb.b);
    let cgb = 0.50 * sb.g - 0.25 * (sb.r + sb.b);
    let db2 = (yb - cy) * (yb - cy);
    let wyb = 0.75 / (1.0 + db2 * inv_sy2);
    let wcb = 0.90 / (1.0 + db2 * inv_sc2);

    let sc = sqrt(max(nb_c * wb, vec3<f32>(0.0)));
    let yc = 0.25 * sc.r + 0.50 * sc.g + 0.25 * sc.b;
    let coc = 0.50 * (sc.r - sc.b);
    let cgc = 0.50 * sc.g - 0.25 * (sc.r + sc.b);
    let dc2 = (yc - cy) * (yc - cy);
    let wyc = 0.55 / (1.0 + dc2 * inv_sy2);
    let wcc = 0.75 / (1.0 + dc2 * inv_sc2);

    let fy = (cy + ya * wya + yb * wyb + yc * wyc) / (1.0 + wya + wyb + wyc);
    let fco = (cco + coa * wca + cob * wcb + coc * wcc) / (1.0 + wca + wcb + wcc);
    let fcg = (ccg + cga * wca + cgb * wcb + cgc * wcc) / (1.0 + wca + wcb + wcc);
    let fs = max(vec3<f32>(fy + fco - fcg, fy + fcg, fy - fco - fcg), vec3<f32>(0.0));
    return (fs * fs) / max(wb, vec3<f32>(0.01));
}

fn pack_rgba_u32(rgb: vec3<f32>) -> u32 {
    let r8 = u32(clamp(rgb.r, 0.0, 1.0) * 255.0 + 0.5);
    let g8 = u32(clamp(rgb.g, 0.0, 1.0) * 255.0 + 0.5);
    let b8 = u32(clamp(rgb.b, 0.0, 1.0) * 255.0 + 0.5);
    return r8 | (g8 << 8u) | (b8 << 16u) | (255u << 24u);
}

@compute @workgroup_size(8, 8, 1)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    // Coalesced 2x2-block dispatch (0 B LDS, 0 barriers):
    // When rotated 90/270 deg, swap X/Y so `lid.x` (8 threads) sweeps horizontally along
    // landscape RAW10 scanlines AND `lid.y` (8 threads) writes 16 contiguous RGBA8 pixels
    // (64-byte full cache line) along each portrait output row inside the same 64-thread wave!
    let is_rot90 = params.rotation_cw == 90u || params.rotation_cw == 270u;
    let bx = select(wg_id.x * 8u + lid.x, wg_id.y * 8u + lid.y, is_rot90);
    let by = select(wg_id.y * 8u + lid.y, wg_id.x * 8u + lid.x, is_rot90);
    let px0 = bx << 1u;
    let py0 = by << 1u;
    if (px0 >= params.dst_width || py0 >= params.dst_height) {
        return;
    }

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

    let inv_dw = 1.0 / f32(params.dst_width);
    let inv_dh = 1.0 / f32(params.dst_height);
    let du_orig0 = (f32(px0) + 0.5) * inv_dw;
    let du_orig1 = (f32(px0) + 1.5) * inv_dw;
    let dv_orig0 = (f32(py0) + 0.5) * inv_dh;
    let dv_orig1 = (f32(py0) + 1.5) * inv_dh;

    var uv00 = vec2<f32>(0.0);
    var uv10 = vec2<f32>(0.0);
    var uv01 = vec2<f32>(0.0);
    var uv11 = vec2<f32>(0.0);
    var m00 = 1.0;
    var m10 = 1.0;
    var m01 = 1.0;
    var m11 = 1.0;

    if (params.undistort_mode == 0u) {
        // Hoisted exact affine UV mapping for all 4 sub-pixels (computes sin/cos ONCE per 2x2!).
        let mirror_s = select(1.0, -1.0, params.mirror_x != 0u);
        var du0 = 0.5 + (du_orig0 - 0.5) * crop_x;
        let dv0 = 0.5 + (dv_orig0 - 0.5) * crop_y;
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
        uv00 = vec2<f32>((su_r - 0.5) * inv_zoom + 0.5, (sv_r - 0.5) * inv_zoom + 0.5) + eis_off;
        let duv_x = vec2<f32>(dsu_rx * inv_zoom, dsv_rx * inv_zoom);
        let duv_y = vec2<f32>(dsu_ry * inv_zoom, dsv_ry * inv_zoom);
        uv10 = uv00 + duv_x;
        uv01 = uv00 + duv_y;
        uv11 = uv00 + duv_x + duv_y;
    } else {
        let p00_m = map_video_uv(f32(px0) + 0.5, f32(py0) + 0.5, crop_x, crop_y);
        let p10_m = map_video_uv(f32(px0) + 1.5, f32(py0) + 0.5, crop_x, crop_y);
        let p01_m = map_video_uv(f32(px0) + 0.5, f32(py0) + 1.5, crop_x, crop_y);
        let p11_m = map_video_uv(f32(px0) + 1.5, f32(py0) + 1.5, crop_x, crop_y);
        uv00 = p00_m.xy;
        uv10 = p10_m.xy;
        uv01 = p01_m.xy;
        uv11 = p11_m.xy;
        m00 = p00_m.z;
        m10 = p10_m.z;
        m01 = p01_m.z;
        m11 = p11_m.z;
    }

    let in00 = uv00.x >= 0.0 && uv00.x <= 1.0 && uv00.y >= 0.0 && uv00.y <= 1.0;
    let in10 = uv10.x >= 0.0 && uv10.x <= 1.0 && uv10.y >= 0.0 && uv10.y <= 1.0;
    let in01 = uv01.x >= 0.0 && uv01.x <= 1.0 && uv01.y >= 0.0 && uv01.y <= 1.0;
    let in11 = uv11.x >= 0.0 && uv11.x <= 1.0 && uv11.y >= 0.0 && uv11.y <= 1.0;
    let uvc00 = clamp(uv00, vec2<f32>(0.0), vec2<f32>(1.0));
    let uvc10 = clamp(uv10, vec2<f32>(0.0), vec2<f32>(1.0));
    let uvc01 = clamp(uv01, vec2<f32>(0.0), vec2<f32>(1.0));
    let uvc11 = clamp(uv11, vec2<f32>(0.0), vec2<f32>(1.0));

    // Smooth 17x13 LSC grid evaluated ONCE per 2x2 block.
    let uvc_c = 0.25 * (uvc00 + uvc10 + uvc01 + uvc11);
    let lsc = sample_lsc(uvc_c.x, uvc_c.y);

    // True per-pixel 2x2 bilinear Bayer pre-filtering across all 4 output pixels!
    let bs00 = sample_bayer_bilinear_dn(uvc00);
    let bs10 = sample_bayer_bilinear_dn(uvc10);
    let bs01 = sample_bayer_bilinear_dn(uvc01);
    let bs11 = sample_bayer_bilinear_dn(uvc11);

    let q00 = bs00.quad;
    let q10 = bs10.quad;
    let q01 = bs01.quad;
    let q11 = bs11.quad;

    var lin00 = quad_to_linear_rgb(q00, lsc, in00);
    var lin10 = quad_to_linear_rgb(q10, lsc, in10);
    var lin01 = quad_to_linear_rgb(q01, lsc, in01);
    var lin11 = quad_to_linear_rgb(q11, lsc, in11);

    let white_lvl = max(params.ccm_row2.w, 950.0);
    let knee = white_lvl - CLIP_RAMP;
    let digital = max(params.dist_k2_af_roi.w, 1.0);
    let iso_gain = max(f32(params._pad0) * (1.0 / 256.0), 1.0);
    let eff_gain = iso_gain * digital;

    // Sparse direct 3A/AWB/CAF stats (~2,040 samples at 1080x1920, zero LDS atomics).
    let stats_mask = select(3u, 15u, params.dst_width * params.dst_height >= 262144u);
    let take_sample = (bx & stats_mask) == 0u && (by & stats_mask) == 0u;
    if ((params.flags & 16u) == 0u && take_sample && in00) {
        let raw_brightest = bs00.raw_brightest;
        let raw_bright_norm = clamp(
            (raw_brightest - params.black_level) * params.inv_white_span,
            0.0,
            1.0
        );
        let hbin = min(u32(raw_bright_norm * 255.0), 255u);
        atomicAdd(&stats.histogram[hbin], 1u);

        let post_rgb = lift_rgb(lin00 * params.wb_gains.rgb, digital);
        let post_luma = clamp(dot(post_rgb, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0, TONE_RANGE);
        atomicAdd(&stats.sum_luma_post, u32(post_luma * 1024.0));
        atomicAdd(&stats.sum_r, u32(clamp(lin00.r, 0.0, 1.0) * 1024.0));
        atomicAdd(&stats.sum_g, u32(clamp(lin00.g, 0.0, 1.0) * 1024.0));
        atomicAdd(&stats.sum_b, u32(clamp(lin00.b, 0.0, 1.0) * 1024.0));
        atomicAdd(&stats.sample_count, 1u);

        if (raw_brightest >= white_lvl - 20.0) {
            atomicAdd(&stats.clipped_count, 1u);
        } else {
            let zx = min(px0 * ZONES_X / max(params.dst_width, 1u), ZONES_X - 1u);
            let zy = min(py0 * ZONES_Y / max(params.dst_height, 1u), ZONES_Y - 1u);
            let zbase = (zy * ZONES_X + zx) * 4u;
            atomicAdd(&stats.zones[zbase + 0u], u32(clamp(lin00.r, 0.0, 1.0) * 16384.0));
            atomicAdd(&stats.zones[zbase + 1u], u32(clamp(lin00.g, 0.0, 1.0) * 16384.0));
            atomicAdd(&stats.zones[zbase + 2u], u32(clamp(lin00.b, 0.0, 1.0) * 16384.0));
            atomicAdd(&stats.zones[zbase + 3u], 1u);
        }

        let af_u = params.dist_k2_af_roi.y;
        let af_v = params.dist_k2_af_roi.z;
        if (abs(du_orig0 - af_u) < 0.16 && abs(dv_orig0 - af_v) < 0.16) {
            let sx = u32(uvc00.x * f32(max(params.src_width, 1u) - 1u));
            let sy = u32(uvc00.y * f32(max(params.src_height, 1u) - 1u));
            let sx_m = select(0u, sx - 2u, sx >= 2u);
            let sx_p = min(sx + 2u, params.src_width - 1u);
            let sy_m = select(0u, sy - 2u, sy >= 2u);
            let sy_p = min(sy + 2u, params.src_height - 1u);
            let ql = sample_bayer_quad_dn(sx_m, sy);
            let qr = sample_bayer_quad_dn(sx_p, sy);
            let qt = sample_bayer_quad_dn(sx, sy_m);
            let qb = sample_bayer_quad_dn(sx, sy_p);
            let g0 = max(0.5 * (q00.y + q00.z) - params.black_level, 0.0) * params.inv_white_span;
            let gl = max(0.5 * (ql.y + ql.z) - params.black_level, 0.0) * params.inv_white_span;
            let gr = max(0.5 * (qr.y + qr.z) - params.black_level, 0.0) * params.inv_white_span;
            let gt = max(0.5 * (qt.y + qt.z) - params.black_level, 0.0) * params.inv_white_span;
            let gb = max(0.5 * (qb.y + qb.z) - params.black_level, 0.0) * params.inv_white_span;
            let gx_v = abs(gr - gl);
            let gy_v = abs(gb - gt);
            let lap = abs(4.0 * g0 - gl - gr - gt - gb) * 0.5;
            let raw_e = max(0.0, (gx_v + gy_v + lap) - 0.008);
            let energy = min(raw_e * raw_e * 65536.0 + raw_e * 2048.0, 65535.0);
            atomicAdd(&stats.sharpness_accum, u32(energy));
            atomicAdd(&stats.sharpness_luma, u32(g0 * 4096.0 + 1.0));
        }
    }

    // Zero-extra-load register-only Anscombe YCoCg intra-block denoiser at high ISO
    // (2x2 bilinear pre-filtering already cut shot noise std by ~28% before this stage!).
    let luma_nr = clamp(params.tuning_params.y, 0.0, 1.0);
    let chroma_nr = clamp(params.tuning_params.z, 0.0, 1.0);
    if (eff_gain > 2.2 && in00 && in10 && in01 && in11) {
        let n_std = 0.0115 * sqrt(min(eff_gain, 96.0));
        let sig_y = max(n_std * (0.60 + 1.05 * luma_nr), 0.010);
        let sig_c = max(n_std * (2.20 + 3.20 * chroma_nr), 0.030);
        let inv_sy2 = 0.5 / (sig_y * sig_y);
        let inv_sc2 = 0.5 / (sig_c * sig_c);
        let d00 = anscombe_blend_pixel(lin00, lin10, lin01, lin11, inv_sy2, inv_sc2);
        let d10 = anscombe_blend_pixel(lin10, lin00, lin11, lin01, inv_sy2, inv_sc2);
        let d01 = anscombe_blend_pixel(lin01, lin11, lin00, lin10, inv_sy2, inv_sc2);
        let d11 = anscombe_blend_pixel(lin11, lin01, lin10, lin00, inv_sy2, inv_sc2);
        lin00 = d00;
        lin10 = d10;
        lin01 = d01;
        lin11 = d11;
    }

    let br00 = max(max(q00.x, q00.y), max(q00.z, q00.w));
    let br10 = max(max(q10.x, q10.y), max(q10.z, q10.w));
    let br01 = max(max(q01.x, q01.y), max(q01.z, q01.w));
    let br11 = max(max(q11.x, q11.y), max(q11.z, q11.w));

    var c00 = finish_video_rgb(lin00, br00, in00, m00, du_orig0, dv_orig0, digital, eff_gain, knee, chroma_nr);
    var c10 = finish_video_rgb(lin10, br10, in10, m10, du_orig1, dv_orig0, digital, eff_gain, knee, chroma_nr);
    var c01 = finish_video_rgb(lin01, br01, in01, m01, du_orig0, dv_orig1, digital, eff_gain, knee, chroma_nr);
    var c11 = finish_video_rgb(lin11, br11, in11, m11, du_orig1, dv_orig1, digital, eff_gain, knee, chroma_nr);

    // Subtle cored isotropic intra-block micro-sharpening on true anti-aliased optical edges.
    let luma_w = vec3<f32>(0.2126, 0.7152, 0.0722);
    let y00 = dot(c00, luma_w);
    let y10 = dot(c10, luma_w);
    let y01 = dot(c01, luma_w);
    let y11 = dot(c11, luma_w);
    let sharp_v = clamp(params.wb_gains.w, 0.0, 0.8);
    let iso_detail_gate = 1.0 / (1.0 + 0.25 * max(eff_gain - 2.0, 0.0));
    if (sharp_v > 0.02 && in00 && in10 && in01 && in11) {
        let y_avg = 0.25 * (y00 + y10 + y01 + y11);
        let k_s = sharp_v * 0.42 * iso_detail_gate;
        let d00 = y00 - y_avg;
        let d10 = y10 - y_avg;
        let d01 = y01 - y_avg;
        let d11 = y11 - y_avg;
        let s00 = clamp(sign(d00) * max(abs(d00) - 0.010, 0.0) * k_s, -0.09, 0.09);
        let s10 = clamp(sign(d10) * max(abs(d10) - 0.010, 0.0) * k_s, -0.09, 0.09);
        let s01 = clamp(sign(d01) * max(abs(d01) - 0.010, 0.0) * k_s, -0.09, 0.09);
        let s11 = clamp(sign(d11) * max(abs(d11) - 0.010, 0.0) * k_s, -0.09, 0.09);
        c00 = clamp(c00 + vec3<f32>(s00), vec3<f32>(0.0), vec3<f32>(1.0));
        c10 = clamp(c10 + vec3<f32>(s10), vec3<f32>(0.0), vec3<f32>(1.0));
        c01 = clamp(c01 + vec3<f32>(s01), vec3<f32>(0.0), vec3<f32>(1.0));
        c11 = clamp(c11 + vec3<f32>(s11), vec3<f32>(0.0), vec3<f32>(1.0));
    }

    if ((params.flags & 1u) != 0u && in00) {
        let edge = abs(y10 - y00) + abs(y01 - y00) + abs(y11 - y10) + abs(y11 - y01);
        if (edge > 0.24) {
            let ylw = vec3<f32>(1.0, 0.78, 0.0);
            c00 = mix(c00, ylw, 0.78);
            c10 = mix(c10, ylw, 0.78);
            c01 = mix(c01, ylw, 0.78);
            c11 = mix(c11, ylw, 0.78);
        }
    }
    if ((params.flags & 2u) != 0u && (((px0 + py0) >> 2u) & 1u) == 0u) {
        let red = vec3<f32>(1.0, 0.2, 0.2);
        if (y00 > 0.96) { c00 = red; }
        if (y10 > 0.96) { c10 = red; }
        if (y01 > 0.96) { c01 = red; }
        if (y11 > 0.96) { c11 = red; }
    }

    let p00 = pack_rgba_u32(c00);
    let p10 = pack_rgba_u32(c10);
    let p01 = pack_rgba_u32(c01);
    let p11 = pack_rgba_u32(c11);

    let out_stride = select(
        params.dst_width,
        params.nv12_layout.z,
        params.nv12_layout.z >= params.dst_width
    );
    let r0 = py0 * out_stride;
    out_rgba8[r0 + px0] = p00;
    if (px0 + 1u < params.dst_width) {
        out_rgba8[r0 + px0 + 1u] = p10;
    }
    if (py0 + 1u < params.dst_height) {
        let r1 = (py0 + 1u) * out_stride;
        out_rgba8[r1 + px0] = p01;
        if (px0 + 1u < params.dst_width) {
            out_rgba8[r1 + px0 + 1u] = p11;
        }
    }
}
