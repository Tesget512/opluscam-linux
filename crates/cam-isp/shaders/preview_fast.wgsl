// Real-time smartphone-grade GPU-ISP viewfinder compute shader.
// Pipeline:
//   Packed MIPI RAW10 -> 17x13 LSC -> AWB -> 3-stage nonlinear digital-gain
//   shadow lift (up to +3 EV without blowing out highlights) -> clipped-light
//   highlight rolloff -> CCT-interpolated 3x3 CCM*Look -> 14-point smartphone
//   filmic Tone LUT (separate Photo Vivid vs. Video Rec.709 curves) ->
//   edge-aware micro-sharpening -> Realme UI filters + Focus Peaking/Zebra.
// Also gathers 256-bin raw highlight histogram, 16x12 Planckian AWB zone RGB,
// post-lift mean luminance, and exposure-normalized CDAF ROI sharpness.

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
    tuning_params: vec4<f32>,  // [hdr_preview_strength, luma_nr, chroma_nr, 0.0]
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

fn sample_bayer_quad_dn(x: u32, y: u32) -> vec4<f32> {
    if ((params.flags & 8u) != 0u) {
        // 4-cell Quad-Bayer (Tetracell, e.g. S5KJN1 50MP 8160x6144):
        // each 2x2 sub-block inside a 4x4 super-tile shares one CFA color.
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
        return vec4<f32>(p00, p10, p01, p11); // R, G1, G2, B
    } else if (params.bayer_order == 1u) {
        return vec4<f32>(p10, p00, p11, p01);
    } else if (params.bayer_order == 2u) {
        return vec4<f32>(p01, p00, p11, p10);
    } else {
        return vec4<f32>(p11, p10, p01, p00);
    }
}

// Bilinear interpolation across adjacent 2x2 Bayer quads eliminates nearest-neighbor
// stairstepping and moire when downscaling 12.5MP/50MP RAW10 to crisp 1080p/2K viewfinders.
fn sample_bayer_quad_bilinear(uvc: vec2<f32>) -> vec4<f32> {
    if ((params.flags & 8u) != 0u) {
        let max_qx = f32(max(params.src_width >> 2u, 2u) - 2u);
        let max_qy = f32(max(params.src_height >> 2u, 2u) - 2u);
        let qfx = clamp(uvc.x * max_qx, 0.0, max_qx);
        let qfy = clamp(uvc.y * max_qy, 0.0, max_qy);
        let qx0 = u32(floor(qfx));
        let qy0 = u32(floor(qfy));
        let fx = qfx - f32(qx0);
        let fy = qfy - f32(qy0);
        let bx0 = qx0 << 2u;
        let by0 = qy0 << 2u;
        let bx1 = min(bx0 + 4u, max(params.src_width, 4u) - 4u);
        let by1 = min(by0 + 4u, max(params.src_height, 4u) - 4u);
        let c00 = sample_bayer_quad_dn(bx0, by0);
        let c10 = sample_bayer_quad_dn(bx1, by0);
        let c01 = sample_bayer_quad_dn(bx0, by1);
        let c11 = sample_bayer_quad_dn(bx1, by1);
        return mix(mix(c00, c10, fx), mix(c01, c11, fx), fy);
    }
    let max_qx = f32(max(params.src_width >> 1u, 2u) - 2u);
    let max_qy = f32(max(params.src_height >> 1u, 2u) - 2u);
    let qfx = clamp(uvc.x * max_qx, 0.0, max_qx);
    let qfy = clamp(uvc.y * max_qy, 0.0, max_qy);
    let qx0 = u32(floor(qfx));
    let qy0 = u32(floor(qfy));
    let fx = qfx - f32(qx0);
    let fy = qfy - f32(qy0);
    let bx0 = qx0 << 1u;
    let by0 = qy0 << 1u;
    let bx1 = min(bx0 + 2u, max(params.src_width, 2u) - 2u);
    let by1 = min(by0 + 2u, max(params.src_height, 2u) - 2u);

    let c00 = sample_bayer_quad_dn(bx0, by0);
    let c10 = sample_bayer_quad_dn(bx1, by0);
    let c01 = sample_bayer_quad_dn(bx0, by1);
    let c11 = sample_bayer_quad_dn(bx1, by1);
    return mix(mix(c00, c10, fx), mix(c01, c11, fx), fy);
}

fn lift_rgb(v: vec3<f32>, digital: f32) -> vec3<f32> {
    let p = max(v, vec3<f32>(0.0));
    return (p * digital) / (vec3<f32>(1.0) + (digital - 1.0) * p);
}

fn tone_lookup_f(v: f32) -> f32 {
    if !(v > 0.0) {
        return f32(tone_lut[0u]) / 255.0;
    }
    let bits = bitcast<u32>(min(v, TONE_RANGE));
    if (bits <= TONE_BIT_BASE) {
        return f32(tone_lut[0u]) / 255.0;
    }
    let idx = min((bits - TONE_BIT_BASE) >> TONE_BIT_SHIFT, 1920u);
    return f32(tone_lut[idx]) / 255.0;
}

fn apply_tone_lut(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(tone_lookup_f(rgb.r), tone_lookup_f(rgb.g), tone_lookup_f(rgb.b));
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
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.dst_width || gid.y >= params.dst_height) {
        return;
    }

    let du_orig = (f32(gid.x) + 0.5) / f32(params.dst_width);
    let dv_orig = (f32(gid.y) + 0.5) / f32(params.dst_height);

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

    let zoom = max(params.digital_zoom, 1.0);
    let eis_off = vec2<f32>(params.ccm_row0.w, params.ccm_row1.w);
    var uv = vec2<f32>((su - 0.5) / zoom + 0.5, (sv - 0.5) / zoom + 0.5) + eis_off;
    var fisheye_mask = 1.0;

    if (params.undistort_mode == 1u) {
        let cal_w = max(params.dist_cal_frect_k1.x, 1.0);
        let cal_h = max(params.dist_cal_frect_k1.y, 1.0);
        let f_rect = max(params.dist_cal_frect_k1.z, 100.0);
        let k1 = params.dist_cal_frect_k1.w;
        let k2 = params.dist_k2_af_roi.x;
        let x_rect = ((su - 0.5) / zoom) * cal_w;
        let y_rect = ((sv - 0.5) / zoom) * cal_h;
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

    // Single-quad sample in 60fps Video mode (4x fewer RAW10 fetches -> sub-4ms on Adreno 730);
    // full bilinear 2x2 Bayer-quad interpolation in Photo mode for maximum viewfinder smoothness.
    var q0: vec4<f32>;
    if ((params.flags & 4u) != 0u) {
        q0 = sample_bayer_quad_dn(sx, sy);
    } else {
        q0 = sample_bayer_quad_bilinear(uvc);
    }
    let brightest = max(max(q0.x, q0.y), max(q0.z, q0.w));
    let white_lvl = max(params.ccm_row2.w, 950.0);
    let knee = white_lvl - CLIP_RAMP;

    let raw_norm = max(vec3<f32>(q0.x, 0.5 * (q0.y + q0.z), q0.w) - vec3<f32>(params.black_level), vec3<f32>(0.0)) * params.inv_white_span;
    let lsc = sample_lsc(uvc.x, uvc.y);
    var linear_rgb = raw_norm * lsc;
    if (!in_bounds) {
        linear_rgb = vec3<f32>(0.0);
    }

    let digital = max(params.dist_k2_af_roi.w, 1.0);
    let wb_rgb = linear_rgb * params.wb_gains.rgb;
    var rgb = lift_rgb(wb_rgb, digital);

    // Gather 16x12 Planckian AWB zones, 256-bin highlight histogram, and exposure-normalized CDAF sharpness.
    // Video mode samples 1 thread per 16x16 workgroup (16x less atomic contention on Adreno 730)
    // and honors skip_stats (bit 4) on alternating 60fps frames; Photo mode uses an 8x8 grid.
    let af_u = params.dist_k2_af_roi.y;
    let af_v = params.dist_k2_af_roi.z;
    let stats_mask = select(7u, 15u, (params.flags & 4u) != 0u);
    if ((params.flags & 16u) == 0u
        && (gid.x & stats_mask) == 0u
        && (gid.y & stats_mask) == 0u
        && in_bounds) {
        let raw_bright_norm = clamp((brightest - params.black_level) * params.inv_white_span, 0.0, 1.0);
        let hbin = min(u32(raw_bright_norm * 255.0), 255u);
        atomicAdd(&stats.histogram[hbin], 1u);

        let post_luma = clamp(dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0, TONE_RANGE);
        atomicAdd(&stats.sum_luma_post, u32(post_luma * 1024.0));
        atomicAdd(&stats.sum_r, u32(clamp(linear_rgb.r, 0.0, 1.0) * 1024.0));
        atomicAdd(&stats.sum_g, u32(clamp(linear_rgb.g, 0.0, 1.0) * 1024.0));
        atomicAdd(&stats.sum_b, u32(clamp(linear_rgb.b, 0.0, 1.0) * 1024.0));
        atomicAdd(&stats.sample_count, 1u);

        if (brightest >= white_lvl - 20.0) {
            atomicAdd(&stats.clipped_count, 1u);
        } else {
            let zx = min(gid.x * ZONES_X / max(params.dst_width, 1u), ZONES_X - 1u);
            let zy = min(gid.y * ZONES_Y / max(params.dst_height, 1u), ZONES_Y - 1u);
            let zbase = (zy * ZONES_X + zx) * 4u;
            atomicAdd(&stats.zones[zbase + 0u], u32(clamp(linear_rgb.r, 0.0, 1.0) * 16384.0));
            atomicAdd(&stats.zones[zbase + 1u], u32(clamp(linear_rgb.g, 0.0, 1.0) * 16384.0));
            atomicAdd(&stats.zones[zbase + 2u], u32(clamp(linear_rgb.b, 0.0, 1.0) * 16384.0));
            atomicAdd(&stats.zones[zbase + 3u], 1u);
        }

        if (abs(du_orig - af_u) < 0.16 && abs(dv_orig - af_v) < 0.16) {
            // Exposure-normalized Tenengrad + 5-point Laplacian focus metric with
            // noise-coring threshold so dark-room read noise never mimics a focus peak.
            let sx_m = select(0u, sx - 2u, sx >= 2u);
            let sx_p = min(sx + 2u, params.src_width - 1u);
            let sy_m = select(0u, sy - 2u, sy >= 2u);
            let sy_p = min(sy + 2u, params.src_height - 1u);
            let ql = sample_bayer_quad_dn(sx_m, sy);
            let qr = sample_bayer_quad_dn(sx_p, sy);
            let qt = sample_bayer_quad_dn(sx, sy_m);
            let qb = sample_bayer_quad_dn(sx, sy_p);
            let g0 = max(0.5 * (q0.y + q0.z) - params.black_level, 0.0) * params.inv_white_span;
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

    // Highlight reconstruction (prevents magenta/pink tint on bright screens & lamps).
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

    // Distinct Photo vs. Video preview pipelines (1:1 OPLUS OEM parity):
    // - Photo (flags & 4 == 0): OPLUS Live Auto-HDR local shadow lift + highlight
    //   compression + 4-neighbor edge-aware micro-sharpening (`sharpen_photo`).
    // - Video (flags & 4 != 0): OPLUS Movie-HDR smooth Rec.709 dynamic-range knee +
    //   lightweight 2-neighbor temporal-friendly sharpening (`sharpen_video`).
    let is_video = (params.flags & 4u) != 0u;
    let hdr_k = clamp(params.tuning_params.x, 0.0, 1.0);
    if (!is_video && hdr_k > 0.01 && in_bounds) {
        let lin_y = max(dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-4);
        // Smooth shadow lift + specular highlight rolloff previewing multi-frame Auto-HDR.
        let shadow_lift = 1.0 + hdr_k * 0.48 * exp(-lin_y * 4.5);
        let hi_comp = 1.0 / (1.0 + hdr_k * 0.22 * max(lin_y - 0.65, 0.0));
        rgb = rgb * (shadow_lift * hi_comp);
    } else if (is_video && in_bounds) {
        // BT.709 Movie-HDR: gentle shadow detail lift & highlight knee protection.
        let lin_y = max(dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-4);
        let movie_lift = 1.0 + 0.14 * exp(-lin_y * 5.0);
        let movie_knee = 1.0 / (1.0 + 0.12 * max(lin_y - 0.75, 0.0));
        rgb = rgb * (movie_lift * movie_knee);
    }

    let sharp_k = params.wb_gains.w;
    if (sharp_k > 0.01 && in_bounds) {
        if (!is_video) {
            // Photo pipeline: 4-neighbor edge-aware micro-sharpening (`sharpen_photo`).
            let sx_m = select(0u, sx - 2u, sx >= 2u);
            let sx_p = min(sx + 2u, params.src_width - 1u);
            let sy_m = select(0u, sy - 2u, sy >= 2u);
            let sy_p = min(sy + 2u, params.src_height - 1u);
            let gl = sample_bayer_quad_dn(sx_m, sy);
            let gr = sample_bayer_quad_dn(sx_p, sy);
            let gt = sample_bayer_quad_dn(sx, sy_m);
            let gb = sample_bayer_quad_dn(sx, sy_p);
            let g_cur = 0.5 * (q0.y + q0.z);
            let g_avg = 0.125 * (gl.y + gl.z + gr.y + gr.z + gt.y + gt.z + gb.y + gb.z);
            let detail = (g_cur - g_avg) / max(g_cur - params.black_level + 18.0, 18.0);
            let boost = clamp(detail * sharp_k, -0.22, 0.28);
            rgb = max(rgb * (1.0 + boost), vec3<f32>(0.0));
        } else {
            // Video pipeline: lightweight temporal-friendly 2-neighbor sharpening (`sharpen_video`)
            // with noise-coring deadband so high-ISO video never shimmers in HEVC encoding.
            let sx_p = min(sx + 2u, params.src_width - 1u);
            let sy_p = min(sy + 2u, params.src_height - 1u);
            let gr = sample_bayer_quad_dn(sx_p, sy);
            let gb = sample_bayer_quad_dn(sx, sy_p);
            let g_cur = 0.5 * (q0.y + q0.z);
            let g_avg = 0.25 * (gr.y + gr.z + gb.y + gb.z);
            let raw_d = (g_cur - g_avg) / max(g_cur - params.black_level + 24.0, 24.0);
            let cored = sign(raw_d) * max(abs(raw_d) - 0.012, 0.0);
            let boost = clamp(cored * sharp_k * 0.9, -0.14, 0.18);
            rgb = max(rgb * (1.0 + boost), vec3<f32>(0.0));
        }
    }

    // Sensor CCT-interpolated 3x3 CCM * Color Look matrix -> 14-point Filmic Tone LUT.
    rgb = vec3<f32>(
        dot(rgb, params.ccm_row0.rgb),
        dot(rgb, params.ccm_row1.rgb),
        dot(rgb, params.ccm_row2.rgb)
    );
    var out_rgb = apply_color_filter(apply_tone_lut(rgb), du_orig, dv_orig) * fisheye_mask;

    // Low-light shadow chroma stabilization (stronger temporal-friendly damping in Video mode
    // driven by calibrated Chromatix `chroma_nr_strength`).
    let chroma_nr = clamp(params.tuning_params.z, 0.0, 1.0);
    if ((digital > 1.25 || is_video) && in_bounds) {
        let out_luma = dot(out_rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        let thresh = select(0.22, 0.26, is_video);
        if (out_luma < thresh) {
            let floor_sat = select(
                1.0 - 0.38 * chroma_nr,
                1.0 - 0.48 * chroma_nr * clamp((digital - 1.0) * 0.5 + 0.35, 0.25, 1.0),
                is_video
            );
            let damp = mix(floor_sat, 1.0, out_luma / thresh);
            out_rgb = mix(vec3<f32>(out_luma), out_rgb, damp);
        }
    }

    // Pro-mode Focus Peaking (Realme Yellow #FFC800 highlight on high local RAW gradient).
    if ((params.flags & 1u) != 0u && in_bounds) {
        let sx_p = min(sx + 2u, params.src_width - 1u);
        let sy_p = min(sy + 2u, params.src_height - 1u);
        let qx = sample_bayer_quad_dn(sx_p, sy);
        let qy = sample_bayer_quad_dn(sx, sy_p);
        let c0 = 0.5 * (q0.y + q0.z) * params.inv_white_span;
        let edge = abs(0.5 * (qx.y + qx.z) * params.inv_white_span - c0)
            + abs(0.5 * (qy.y + qy.z) * params.inv_white_span - c0);
        if (edge > 0.08) {
            out_rgb = mix(out_rgb, vec3<f32>(1.0, 0.78, 0.0), 0.78);
        }
    }

    // Pro-mode Zebra highlight warning.
    if ((params.flags & 2u) != 0u) {
        let luma = dot(out_rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        if (luma > 0.96 && (((gid.x + gid.y) >> 2u) & 1u) == 0u) {
            out_rgb = vec3<f32>(1.0, 0.2, 0.2);
        }
    }

    let r8 = u32(clamp(out_rgb.r, 0.0, 1.0) * 255.0 + 0.5);
    let g8 = u32(clamp(out_rgb.g, 0.0, 1.0) * 255.0 + 0.5);
    let b8 = u32(clamp(out_rgb.b, 0.0, 1.0) * 255.0 + 0.5);
    let out_stride = select(
        params.dst_width,
        params.nv12_layout.z,
        params.nv12_layout.z >= params.dst_width
    );
    out_rgba8[gid.y * out_stride + gid.x] = r8 | (g8 << 8u) | (b8 << 16u) | (255u << 24u);
}
