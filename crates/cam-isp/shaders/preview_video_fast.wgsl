// Ultra-fast 2x2-Block-Deduplicated RAW10 -> RGBA8 Video Viewfinder compute shader
// targeting Qualcomm Adreno 730 (Turnip) for locked 60fps unrecording 1080x1920 / 21:9
// idle video preview (0 B LDS, 0 workgroupBarrier() -> maximum Turnip wave occupancy!).
//
// Key Adreno 730 optimizations:
//   1. 1 thread per 2x2 output block (4x fewer RAW10 fetches, 4x fewer LSC/AWB/CCM/LUT
//      evaluations), reconstructing crisp 4-pixel luma via zipper-free diagonal Green-pair
//      micro-detail (zero extra RAW10 reads!).
//   2. `@workgroup_size(8, 8, 1)` = 64 threads = 1 exact Adreno 730 wavefront:
//      on 90/270-degree portrait rotation, `lid.x` (8 threads) reads contiguous landscape
//      RAW10 scanlines AND `lid.y` (8 threads) writes 8x2 = 16 contiguous RGBA8 pixels
//      (64 bytes = 1 full cache line) per output row — coalesced reads AND writes with
//      ZERO shared memory (`0 B` LDS) and ZERO barriers!
//   3. Branchless packed 1921-entry BT.709 tone LUT (1,924 B total, 100% hot in L1/UCHE).
//   4. Fast rational Movie-HDR shadow lift (zero SFU `exp()` calls) + sparse 3A/AWB/CAF stats.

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
    let bx = min(x & 0xfffffffeu, max(params.src_width, 2u) - 2u);
    let by = min(y & 0xfffffffeu, max(params.src_height, 2u) - 2u);
    let row0 = read_raw10_pair_dn(bx, by);
    let row1 = read_raw10_pair_dn(bx, by + 1u);
    let p00 = row0.x;
    let p10 = row0.y;
    let p01 = row1.x;
    let p11 = row1.y;

    if (params.bayer_order == 0u) {
        return vec4<f32>(p00, p10, p01, p11); // R, G1(top-right), G2(bot-left), B
    } else if (params.bayer_order == 1u) {
        return vec4<f32>(p10, p00, p11, p01);
    } else if (params.bayer_order == 2u) {
        return vec4<f32>(p01, p00, p11, p10);
    } else {
        return vec4<f32>(p11, p10, p01, p00);
    }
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

    let du_orig = (f32(px0) + 1.0) / f32(params.dst_width);
    let dv_orig = (f32(py0) + 1.0) / f32(params.dst_height);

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

    let in_bounds = uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0;
    let uvc = clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0));
    let sx = u32(uvc.x * f32(max(params.src_width, 1u) - 1u));
    let sy = u32(uvc.y * f32(max(params.src_height, 1u) - 1u));

    let q0 = sample_bayer_quad_dn(sx, sy);
    let brightest = max(max(q0.x, q0.y), max(q0.z, q0.w));
    let white_lvl = max(params.ccm_row2.w, 950.0);
    let knee = white_lvl - CLIP_RAMP;

    let g1 = max(q0.y - params.black_level, 0.0);
    let g2 = max(q0.z - params.black_level, 0.0);
    let dg_raw = (g1 - g2) / max(g1 + g2 + 28.0, 28.0);
    let dg_detail = clamp(sign(dg_raw) * max(abs(dg_raw) - 0.01, 0.0), -0.14, 0.14);

    let lsc = sample_lsc(uvc.x, uvc.y);
    var linear_rgb = max(
        vec3<f32>(q0.x, 0.5 * (q0.y + q0.z), q0.w) - vec3<f32>(params.black_level),
        vec3<f32>(0.0)
    ) * params.inv_white_span * lsc;
    if (!in_bounds) {
        linear_rgb = vec3<f32>(0.0);
    }

    // Sparse direct 3A/AWB/CAF stats (~2,040 samples at 1080x1920, zero LDS atomics).
    let stats_mask = select(3u, 15u, params.dst_width * params.dst_height >= 262144u);
    let take_sample = (bx & stats_mask) == 0u && (by & stats_mask) == 0u;
    let digital = max(params.dist_k2_af_roi.w, 1.0);
    let iso_gain = max(f32(params._pad0) * (1.0 / 256.0), 1.0);
    let eff_gain = iso_gain * digital;
    if ((params.flags & 16u) == 0u && take_sample && in_bounds) {
        let raw_bright_norm = clamp(
            (brightest - params.black_level) * params.inv_white_span,
            0.0,
            1.0
        );
        let hbin = min(u32(raw_bright_norm * 255.0), 255u);
        atomicAdd(&stats.histogram[hbin], 1u);

        let post_rgb = lift_rgb(linear_rgb * params.wb_gains.rgb, digital);
        let post_luma = clamp(dot(post_rgb, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0, TONE_RANGE);
        atomicAdd(&stats.sum_luma_post, u32(post_luma * 1024.0));
        atomicAdd(&stats.sum_r, u32(clamp(linear_rgb.r, 0.0, 1.0) * 1024.0));
        atomicAdd(&stats.sum_g, u32(clamp(linear_rgb.g, 0.0, 1.0) * 1024.0));
        atomicAdd(&stats.sum_b, u32(clamp(linear_rgb.b, 0.0, 1.0) * 1024.0));
        atomicAdd(&stats.sample_count, 1u);

        if (brightest >= white_lvl - 20.0) {
            atomicAdd(&stats.clipped_count, 1u);
        } else {
            let zx = min(px0 * ZONES_X / max(params.dst_width, 1u), ZONES_X - 1u);
            let zy = min(py0 * ZONES_Y / max(params.dst_height, 1u), ZONES_Y - 1u);
            let zbase = (zy * ZONES_X + zx) * 4u;
            atomicAdd(&stats.zones[zbase + 0u], u32(clamp(linear_rgb.r, 0.0, 1.0) * 16384.0));
            atomicAdd(&stats.zones[zbase + 1u], u32(clamp(linear_rgb.g, 0.0, 1.0) * 16384.0));
            atomicAdd(&stats.zones[zbase + 2u], u32(clamp(linear_rgb.b, 0.0, 1.0) * 16384.0));
            atomicAdd(&stats.zones[zbase + 3u], 1u);
        }

        let af_u = params.dist_k2_af_roi.y;
        let af_v = params.dist_k2_af_roi.z;
        if (abs(du_orig - af_u) < 0.16 && abs(dv_orig - af_v) < 0.16) {
            let sx_m = select(0u, sx - 2u, sx >= 2u);
            let sx_p = min(sx + 2u, params.src_width - 1u);
            let sy_m = select(0u, sy - 2u, sy >= 2u);
            let sy_p = min(sy + 2u, params.src_height - 1u);
            let ql = sample_bayer_quad_dn(sx_m, sy);
            let qr = sample_bayer_quad_dn(sx_p, sy);
            let qt = sample_bayer_quad_dn(sx, sy_m);
            let qb = sample_bayer_quad_dn(sx, sy_p);
            let g0 = max(0.5 * (q0.y + q0.z) - params.black_level, 0.0) * params.inv_white_span;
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

    // Real-time 5-tap edge-preserving Anscombe YCoCg bilateral denoise for indoor/high-ISO video.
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

        let cs = sqrt(max(linear_rgb * params.wb_gains.rgb, vec3<f32>(0.0)));
        let cy = 0.25 * cs.r + 0.50 * cs.g + 0.25 * cs.b;
        let cco = 0.50 * (cs.r - cs.b);
        let ccg = 0.50 * cs.g - 0.25 * (cs.r + cs.b);

        let n_std = 0.014 * sqrt(min(eff_gain, 96.0));
        let luma_nr = clamp(params.tuning_params.y, 0.0, 1.0);
        let chroma_nr = clamp(params.tuning_params.z, 0.0, 1.0);
        let sig_y = max(n_std * (0.65 + 1.15 * luma_nr), 0.010);
        let sig_c = max(n_std * (2.20 + 3.20 * chroma_nr), 0.030);
        let inv_sy2 = 0.5 / (sig_y * sig_y);
        let inv_sc2 = 0.5 / (sig_c * sig_c);

        var sy_acc = cy;
        var wy_acc = 1.0;
        var sco_acc = cco;
        var scg_acc = ccg;
        var wc_acc = 1.0;

        let nbs = array<vec3<f32>, 4>(nb0, nb1, nb2, nb3);
        for (var ni: u32 = 0u; ni < 4u; ni = ni + 1u) {
            let ns = sqrt(max(nbs[ni] * params.wb_gains.rgb, vec3<f32>(0.0)));
            let ny = 0.25 * ns.r + 0.50 * ns.g + 0.25 * ns.b;
            let nco = 0.50 * (ns.r - ns.b);
            let ncg = 0.50 * ns.g - 0.25 * (ns.r + ns.b);
            let dy = ny - cy;
            let dy2 = dy * dy;
            let wy = 0.85 * exp(-dy2 * inv_sy2);
            let wc = 0.95 * exp(-dy2 * inv_sc2);
            sy_acc = sy_acc + ny * wy;
            wy_acc = wy_acc + wy;
            sco_acc = sco_acc + nco * wc;
            scg_acc = scg_acc + ncg * wc;
            wc_acc = wc_acc + wc;
        }
        let fy = sy_acc / wy_acc;
        let fco = sco_acc / wc_acc;
        let fcg = scg_acc / wc_acc;
        let fs = max(vec3<f32>(fy + fco - fcg, fy + fcg, fy - fco - fcg), vec3<f32>(0.0));
        clean_linear = (fs * fs) / max(params.wb_gains.rgb, vec3<f32>(0.01));
    }

    var rgb = lift_rgb(clean_linear * params.wb_gains.rgb, digital);
    if (brightest > knee && in_bounds) {
        let clipping = clamp((brightest - knee) / CLIP_RAMP, 0.0, 1.0);
        let strongest = max(max(rgb.r, rgb.g), rgb.b);
        let weakest = min(min(rgb.r, rgb.g), rgb.b);
        let grey = clamp((weakest / max(strongest, 1e-6) - 0.2) / 0.2, 0.0, 1.0);
        let white = clipping * grey * grey * (3.0 - 2.0 * grey);
        rgb = rgb + (vec3<f32>(TONE_RANGE) - rgb) * white;
    }

    // Fast rational Movie-HDR shadow detail lift & highlight knee (zero SFU exp()).
    if (in_bounds) {
        let lin_y = max(dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-4);
        let dark_anchor = smoothstep(0.012, 0.065, lin_y);
        let movie_lift = 1.0 + 0.08 * dark_anchor / (1.0 + lin_y * (5.5 + 12.5 * lin_y));
        let movie_knee = 1.0 / (1.0 + 0.12 * max(lin_y - 0.78, 0.0));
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
    var out_rgb = apply_color_filter(mapped, du_orig, dv_orig) * fisheye_mask;

    var blk_luma = 0.0;
    let chroma_nr = clamp(params.tuning_params.z, 0.0, 1.0);
    if (in_bounds) {
        let out_luma = dot(out_rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        if (eff_gain > 2.4 && out_luma < 0.28) {
            let gain_t = clamp((log2(eff_gain) - 1.2) / 4.2, 0.0, 1.0);
            let floor_sat = 1.0 - 0.62 * chroma_nr * gain_t;
            let damp = mix(floor_sat, 1.0, out_luma / 0.28);
            out_rgb = mix(vec3<f32>(out_luma), out_rgb, damp);
        }
        blk_luma = out_luma;
    }

    // Reconstruct crisp 4-pixel luma from diagonal Green-pair detail, smoothly attenuated at high ISO.
    let sharp_v = clamp(params.wb_gains.w, 0.0, 0.8);
    let iso_detail_gate = 1.0 / (1.0 + 0.28 * max(eff_gain - 2.0, 0.0));
    let diag_sign = select(-1.0, 1.0, params.bayer_order == 0u || params.bayer_order == 3u);
    let s_d = dg_detail * (0.45 + 0.55 * sharp_v) * iso_detail_gate * diag_sign * blk_luma;

    var c00 = clamp(out_rgb - vec3<f32>(s_d), vec3<f32>(0.0), vec3<f32>(1.0));
    var c10 = clamp(out_rgb + vec3<f32>(s_d), vec3<f32>(0.0), vec3<f32>(1.0));
    var c01 = clamp(out_rgb + vec3<f32>(s_d), vec3<f32>(0.0), vec3<f32>(1.0));
    var c11 = clamp(out_rgb - vec3<f32>(s_d), vec3<f32>(0.0), vec3<f32>(1.0));

    if ((params.flags & 1u) != 0u && in_bounds && abs(dg_detail) > 0.07) {
        let ylw = vec3<f32>(1.0, 0.78, 0.0);
        c00 = mix(c00, ylw, 0.78);
        c10 = mix(c10, ylw, 0.78);
        c01 = mix(c01, ylw, 0.78);
        c11 = mix(c11, ylw, 0.78);
    }
    if ((params.flags & 2u) != 0u && blk_luma > 0.96 && (((px0 + py0) >> 2u) & 1u) == 0u) {
        let red = vec3<f32>(1.0, 0.2, 0.2);
        c00 = red;
        c10 = red;
        c01 = red;
        c11 = red;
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
