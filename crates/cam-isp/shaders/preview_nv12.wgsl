// High-FPS 2x2-Quad-Deduplicated RAW10 -> BT.709 NV12 GPU-ISP compute shader
// targeting Qualcomm Iris VPU20 (720p60 / 1080p60 / 4K30 / 4K60 / 21:9).
//
// Processes each 4x2 output tile as TWO 2x2 blocks (4x fewer RAW10 storage
// loads and 4x fewer CCM/LUT evaluations than per-pixel evaluation), while
// preserving crisp per-pixel 4K/1080p luma detail via zipper-free diagonal
// Green-pair micro-detail + temporal-friendly `sharpen_video` + BT.709
// Movie-HDR shadow/highlight dynamic range compression + edge-preserving
// low-light chroma stabilization.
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

struct BlockEval {
    rgb: vec3<f32>,
    linear_rgb: vec3<f32>,
    q0: vec4<f32>,
    brightest: f32,
    dg_detail: f32,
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
        return vec4<f32>(p10, p00, p11, p01); // R, G1(top-left), G2(bot-right), B
    } else if (params.bayer_order == 2u) {
        return vec4<f32>(p01, p00, p11, p10); // R, G1(top-left), G2(bot-right), B
    } else {
        return vec4<f32>(p11, p10, p01, p00); // R, G1(top-right), G2(bot-left), B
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

// Evaluates ONE 2x2 output block from a pre-fetched Bayer quad `q0` -> LSC -> AWB ->
// fast rational Movie-HDR -> highlight rolloff -> CCM -> SRAM Tone LUT -> filter.
fn eval_block_from_quad(
    q0: vec4<f32>,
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

    let g1 = max(q0.y - params.black_level, 0.0);
    let g2 = max(q0.z - params.black_level, 0.0);
    // Pure diagonal Green-pair spatial detail (zero chroma crosstalk -> zero Bayer zipper!).
    let dg_raw = (g1 - g2) / max(g1 + g2 + 28.0, 28.0);
    let dg_detail = clamp(sign(dg_raw) * max(abs(dg_raw) - 0.01, 0.0), -0.14, 0.14);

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

    // Fast rational BT.709 Movie-HDR shadow detail lift & highlight knee (zero SFU exp()).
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

    return BlockEval(out_rgb, linear_rgb, q0, brightest, dg_detail, sx, sy, in_bounds);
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

    var uv_l = vec2<f32>(0.0);
    var uv_r = vec2<f32>(0.0);
    var mask_l = 1.0;
    var mask_r = 1.0;

    if (params.undistort_mode == 0u) {
        // Hoisted affine UV mapping: compute ONCE per 4x2 tile (zero redundant trig/divs!).
        let mirror_s = select(1.0, -1.0, params.mirror_x != 0u);
        var du_l = 0.5 + (du_orig_l - 0.5) * crop_x;
        let dv_c = 0.5 + (dv_orig - 0.5) * crop_y;
        if (params.mirror_x != 0u) {
            du_l = 1.0 - du_l;
        }
        let ddu = 2.0 * inv_dw * crop_x * mirror_s;

        var su_l = du_l;
        var sv_l = dv_c;
        var dsu = ddu;
        var dsv = 0.0;
        if (params.rotation_cw == 90u) {
            su_l = dv_c;
            sv_l = 1.0 - du_l;
            dsu = 0.0;
            dsv = -ddu;
        } else if (params.rotation_cw == 180u) {
            su_l = 1.0 - du_l;
            sv_l = 1.0 - dv_c;
            dsu = -ddu;
            dsv = 0.0;
        } else if (params.rotation_cw == 270u) {
            su_l = 1.0 - dv_c;
            sv_l = du_l;
            dsu = 0.0;
            dsv = ddu;
        }

        let roll = params.tuning_params.w;
        var su_r_l = su_l;
        var sv_r_l = sv_l;
        var dsu_r = dsu;
        var dsv_r = dsv;
        if (abs(roll) > 1e-4) {
            let aspect_s = f32(params.src_width) / max(f32(params.src_height), 1.0);
            let inv_aspect_s = 1.0 / aspect_s;
            let cr = cos(roll);
            let sr = sin(roll);
            let dx_s = (su_l - 0.5) * aspect_s;
            let dy_s = sv_l - 0.5;
            su_r_l = (dx_s * cr - dy_s * sr) * inv_aspect_s + 0.5;
            sv_r_l = dx_s * sr + dy_s * cr + 0.5;
            let ddx_s = dsu * aspect_s;
            let ddy_s = dsv;
            dsu_r = (ddx_s * cr - ddy_s * sr) * inv_aspect_s;
            dsv_r = ddx_s * sr + ddy_s * cr;
        }

        let inv_zoom = 1.0 / max(params.digital_zoom, 1.0);
        let eis_off = vec2<f32>(params.ccm_row0.w, params.ccm_row1.w);
        uv_l = vec2<f32>((su_r_l - 0.5) * inv_zoom + 0.5, (sv_r_l - 0.5) * inv_zoom + 0.5) + eis_off;
        uv_r = uv_l + vec2<f32>(dsu_r * inv_zoom, dsv_r * inv_zoom);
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

    let q_l = sample_bayer_quad_dn(sx_l, sy_l);
    let q_r = sample_bayer_quad_dn(sx_r, sy_r);

    let bl = eval_block_from_quad(q_l, sx_l, sy_l, in_l, mask_l, du_orig_l, dv_orig, tile_lsc);
    let br = eval_block_from_quad(q_r, sx_r, sy_r, in_r, mask_r, du_orig_r, dv_orig, tile_lsc);

    // Optional lightweight 3A/AWB/CAF stats during single-ISP dual-tap recording
    // (16x16 pixel stride at <=1080p, 64x32 pixel stride at 4K -> ~4,080 samples, zero contention).
    let x_mask = select(3u, 15u, params.dst_width >= 2560u);
    let y_mask = select(7u, 15u, params.dst_width >= 2560u);
    if ((params.flags & 16u) == 0u
        && (gid.x & x_mask) == 0u
        && (gid.y & y_mask) == 0u
        && bl.in_bounds) {
        let raw_bright_norm = clamp(
            (bl.brightest - params.black_level) * params.inv_white_span,
            0.0,
            1.0
        );
        let hbin = min(u32(raw_bright_norm * 255.0), 255u);
        atomicAdd(&stats.histogram[hbin], 1u);

        let digital = max(params.dist_k2_af_roi.w, 1.0);
        let post_rgb = lift_rgb(bl.linear_rgb * params.wb_gains.rgb, digital);
        let post_luma = clamp(dot(post_rgb, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0, TONE_RANGE);
        atomicAdd(&stats.sum_luma_post, u32(post_luma * 1024.0));
        atomicAdd(&stats.sum_r, u32(clamp(bl.linear_rgb.r, 0.0, 1.0) * 1024.0));
        atomicAdd(&stats.sum_g, u32(clamp(bl.linear_rgb.g, 0.0, 1.0) * 1024.0));
        atomicAdd(&stats.sum_b, u32(clamp(bl.linear_rgb.b, 0.0, 1.0) * 1024.0));
        atomicAdd(&stats.sample_count, 1u);

        let white_lvl = max(params.ccm_row2.w, 950.0);
        if (bl.brightest >= white_lvl - 20.0) {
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

    // Reconstruct crisp per-pixel 4K/1080p Y detail with temporal-friendly `sharpen_video`
    // and zero Bayer zipper: horizontal edge ramp + diagonal Green-pair micro-detail.
    let yl = dot(bl.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let yr = dot(br.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let sharp_v = clamp(params.wb_gains.w, 0.0, 0.8);
    let iso_gain_nv = max(f32(params._pad0) * (1.0 / 256.0), 1.0);
    let eff_gain_nv = iso_gain_nv * max(params.dist_k2_af_roi.w, 1.0);
    let iso_detail_gate = 1.0 / (1.0 + 0.28 * max(eff_gain_nv - 2.0, 0.0));
    let dh_raw = yr - yl;
    let dh_sharp = clamp(
        sign(dh_raw) * max(abs(dh_raw) - 0.012, 0.0) * sharp_v * 0.45 * iso_detail_gate,
        -0.12,
        0.12
    );
    let yl_s = clamp(yl - dh_sharp, 0.0, 1.0);
    let yr_s = clamp(yr + dh_sharp, 0.0, 1.0);
    let dl = bl.dg_detail * (0.45 + 0.55 * sharp_v) * iso_detail_gate * yl_s;
    let dr = br.dg_detail * (0.45 + 0.55 * sharp_v) * iso_detail_gate * yr_s;

    // Align diagonal Green-pair sign with sensor Bayer layout (RGGB/BGGR vs GRBG/GBRG).
    let diag_sign = select(-1.0, 1.0, params.bayer_order == 0u || params.bayer_order == 3u);
    let s_l = dl * diag_sign;
    let s_r = dr * diag_sign;

    let y00 = luma_to_y_u32(yl_s - 0.15 * dh_raw - s_l);
    let y10 = luma_to_y_u32(yl_s + 0.15 * dh_raw + s_l);
    let y20 = luma_to_y_u32(yr_s - 0.15 * dh_raw - s_r);
    let y30 = luma_to_y_u32(yr_s + 0.15 * dh_raw + s_r);

    let y01 = luma_to_y_u32(yl_s - 0.15 * dh_raw + s_l);
    let y11 = luma_to_y_u32(yl_s + 0.15 * dh_raw - s_l);
    let y21 = luma_to_y_u32(yr_s - 0.15 * dh_raw + s_r);
    let y31 = luma_to_y_u32(yr_s + 0.15 * dh_raw - s_r);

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
    let chroma_nr = clamp(params.tuning_params.z, 0.0, 1.0);
    let flat_w = select(0.0, 0.25 * chroma_nr, abs(dh_raw) < 0.06);
    let rgb_l_uv = mix(bl.rgb, br.rgb, flat_w);
    let rgb_r_uv = mix(br.rgb, bl.rgb, flat_w);

    let uv_word = rgb_to_u(rgb_l_uv)
        | (rgb_to_v(rgb_l_uv) << 8u)
        | (rgb_to_u(rgb_r_uv) << 16u)
        | (rgb_to_v(rgb_r_uv) << 24u);

    let y_words = y_rows * stride_words;
    out_nv12[y_words + gid.y * stride_words + gid.x] = uv_word;
}
