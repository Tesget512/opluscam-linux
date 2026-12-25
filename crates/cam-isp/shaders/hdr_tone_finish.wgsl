// Adreno 730 Multi-Scale Exposure Fusion, Joint Bilateral Denoise & Stock Color Finish (`hdr_tone_finish.wgsl`).
//
// Final computational photography stage inspired by Google HDR+ / OPPO HyperHDR:
//   1. Kannala-Brandt 150-deg undistortion / zoom / aspect crop / portrait rotation mapping.
//   2. Anscombe (sqrt-domain) YCoCg 9-tap edge-preserving joint bilateral chroma denoise +
//      confidence-adaptive luma denoise (wipes out indoor color blotches, adapts to moving ghosts).
//   3. Multi-scale Gaussian pyramid Exposure Fusion / Local Tone Mapping (L2 mid + L4 coarse
//      illumination envelope, black-anchored deep OLED shadows + HDR highlight pull-back).
//   4. Workgroup-shared `tile_luma[256]` noise-adaptive CAS micro-sharpening.
//   5. 1921-entry stock Chromatix `gamma15` + OPLUS `s_curve_lut` -> OPLUS `sce11`
//      skin-protected vibrance -> ColorFilter -> coalesced bank-conflict-free RGBA8 output.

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
    flags: u32,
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
    ccm_row0: vec4<f32>,       // [m00, m01, m02, mid_w]
    ccm_row1: vec4<f32>,       // [m10, m11, m12, mid_h]
    ccm_row2: vec4<f32>,       // [m20, m21, m22, coarse_w]
    nv12_layout: vec4<u32>,    // [coarse_h, frame_count, preview_stride_words, 0]
    tuning_params: vec4<f32>,  // [hdr_strength, luma_nr, chroma_nr, analogue_gain]
}

const TONE_RANGE: f32 = 4.0;
const TONE_BIT_BASE: u32 = 0x39000000u;
const TONE_BIT_SHIFT: u32 = 16u;

@group(0) @binding(0) var<uniform> params: PreviewUniforms;
@group(0) @binding(1) var<storage, read> hdr_rgb: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> pyr_mid: array<f32>;
@group(0) @binding(3) var<storage, read> pyr_coarse: array<f32>;
@group(0) @binding(4) var<storage, read> tone_lut: array<u32>;
@group(0) @binding(5) var<storage, read_write> out_rgba8: array<u32>;

var<workgroup> tile_luma: array<f32, 256>;
var<workgroup> tile_out: array<u32, 272>;

fn read_hdr_pixel(ix: i32, iy: i32) -> vec4<f32> {
    let cx = u32(clamp(ix, 0, i32(params.src_width) - 1));
    let cy = u32(clamp(iy, 0, i32(params.src_height) - 1));
    let packed = hdr_rgb[cy * params.src_width + cx];
    let rg = unpack2x16float(packed.x);
    let bc = unpack2x16float(packed.y);
    return vec4<f32>(max(rg.x, 0.0), max(rg.y, 0.0), max(bc.x, 0.0), bc.y);
}

fn sample_pyr_mid(u: f32, v: f32) -> f32 {
    let pw = max(u32(params.ccm_row0.w), 1u);
    let ph = max(u32(params.ccm_row1.w), 1u);
    let gx = clamp(u * f32(pw) - 0.5, 0.0, f32(pw - 1u));
    let gy = clamp(v * f32(ph) - 0.5, 0.0, f32(ph - 1u));
    let x0 = u32(floor(gx));
    let y0 = u32(floor(gy));
    let x1 = min(x0 + 1u, pw - 1u);
    let y1 = min(y0 + 1u, ph - 1u);
    let fx = gx - f32(x0);
    let fy = gy - f32(y0);
    let c00 = pyr_mid[y0 * pw + x0];
    let c10 = pyr_mid[y0 * pw + x1];
    let c01 = pyr_mid[y1 * pw + x0];
    let c11 = pyr_mid[y1 * pw + x1];
    return mix(mix(c00, c10, fx), mix(c01, c11, fx), fy);
}

fn sample_pyr_coarse(u: f32, v: f32) -> f32 {
    let pw = max(u32(params.ccm_row2.w), 1u);
    let ph = max(params.nv12_layout.x, 1u);
    let gx = clamp(u * f32(pw) - 0.5, 0.0, f32(pw - 1u));
    let gy = clamp(v * f32(ph) - 0.5, 0.0, f32(ph - 1u));
    let x0 = u32(floor(gx));
    let y0 = u32(floor(gy));
    let x1 = min(x0 + 1u, pw - 1u);
    let y1 = min(y0 + 1u, ph - 1u);
    let fx = gx - f32(x0);
    let fy = gy - f32(y0);
    let c00 = pyr_coarse[y0 * pw + x0];
    let c10 = pyr_coarse[y0 * pw + x1];
    let c01 = pyr_coarse[y1 * pw + x0];
    let c11 = pyr_coarse[y1 * pw + x1];
    return mix(mix(c00, c10, fx), mix(c01, c11, fx), fy);
}

fn rgb_to_sqrt_ycocg(rgb: vec3<f32>) -> vec3<f32> {
    let s = sqrt(max(rgb, vec3<f32>(0.0)));
    let y = 0.25 * s.r + 0.50 * s.g + 0.25 * s.b;
    let co = 0.50 * (s.r - s.b);
    let cg = 0.50 * s.g - 0.25 * (s.r + s.b);
    return vec3<f32>(y, co, cg);
}

fn sqrt_ycocg_to_rgb(yc: vec3<f32>) -> vec3<f32> {
    let s = max(vec3<f32>(
        yc.x + yc.y - yc.z,
        yc.x + yc.z,
        yc.x - yc.y - yc.z
    ), vec3<f32>(0.0));
    return s * s;
}

fn far_chroma_tap(ix: i32, iy: i32, c_y: f32, inv_sig_c2: f32) -> vec3<f32> {
    let nb = read_hdr_pixel(ix, iy).rgb;
    let n_yc = rgb_to_sqrt_ycocg(nb);
    let dy = n_yc.x - c_y;
    let wc = 0.45 * exp(-(dy * dy) * inv_sig_c2);
    return vec3<f32>(n_yc.y * wc, n_yc.z * wc, wc);
}

// 9-tap Anscombe-domain YCoCg joint bilateral chroma + confidence-adaptive luma denoise.
fn denoise_hdr_bilateral(ix: i32, iy: i32) -> vec3<f32> {
    let center4 = read_hdr_pixel(ix, iy);
    let conf = max(center4.w, 1.0);
    let c_yc = rgb_to_sqrt_ycocg(center4.rgb);

    let iso_gain = max(params.tuning_params.w, 1.0);
    let iso_scale = clamp(sqrt(iso_gain) * 0.55, 0.55, 2.4);
    let stack_inv = clamp(1.4 / sqrt(conf), 0.45, 1.4);

    let chroma_nr = clamp(params.tuning_params.z, 0.0, 1.0);
    let luma_nr = clamp(params.tuning_params.y, 0.0, 1.0);
    // Wider edge-preserving chroma sigma removes dark blotches without bleeding across edges.
    let sig_c = max(0.035 + 0.075 * chroma_nr * iso_scale * stack_inv, 0.025);
    let inv_sig_c2 = 0.5 / (sig_c * sig_c);
    // Tight luma sigma protects fine foliage/hair; activates mainly on high ISO or low-confidence moving ghosts.
    let ghost_boost = select(0.55, 1.15, conf < 1.8);
    let sig_y = max(0.010 + 0.024 * luma_nr * iso_scale * ghost_boost, 0.008);
    let inv_sig_y2 = 0.5 / (sig_y * sig_y);
    let do_luma = luma_nr > 0.05 && (iso_gain > 1.8 || conf < 2.2);

    var sum_y = c_yc.x;
    var w_y = 1.0;
    var sum_co = c_yc.y;
    var sum_cg = c_yc.z;
    var w_c = 1.0;

    for (var oy: i32 = -1; oy <= 1; oy = oy + 1) {
        for (var ox: i32 = -1; ox <= 1; ox = ox + 1) {
            if (ox == 0 && oy == 0) {
                continue;
            }
            let sp = select(0.85, 0.60, ox != 0 && oy != 0);
            let nb = read_hdr_pixel(ix + ox, iy + oy).rgb;
            let n_yc = rgb_to_sqrt_ycocg(nb);
            let dy = n_yc.x - c_yc.x;
            let dy2 = dy * dy;

            let wc = sp * exp(-dy2 * inv_sig_c2);
            sum_co = sum_co + n_yc.y * wc;
            sum_cg = sum_cg + n_yc.z * wc;
            w_c = w_c + wc;

            if (do_luma) {
                let wy = sp * 0.45 * exp(-dy2 * inv_sig_y2);
                sum_y = sum_y + n_yc.x * wy;
                w_y = w_y + wy;
            }
        }
    }

    // Extra 4-tap radius-2 chroma smoothing for smooth bokeh/shadow walls.
    if (chroma_nr > 0.15) {
        let f0 = far_chroma_tap(ix - 2, iy, c_yc.x, inv_sig_c2);
        let f1 = far_chroma_tap(ix + 2, iy, c_yc.x, inv_sig_c2);
        let f2 = far_chroma_tap(ix, iy - 2, c_yc.x, inv_sig_c2);
        let f3 = far_chroma_tap(ix, iy + 2, c_yc.x, inv_sig_c2);
        let fsum = f0 + f1 + f2 + f3;
        sum_co = sum_co + fsum.x;
        sum_cg = sum_cg + fsum.y;
        w_c = w_c + fsum.z;
    }

    return sqrt_ycocg_to_rgb(vec3<f32>(sum_y / w_y, sum_co / w_c, sum_cg / w_c));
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
    let is_rot90 = params.rotation_cw == 90u || params.rotation_cw == 270u;
    let px = select(wg_id.x * 16u + lid.x, wg_id.y * 16u + lid.y, is_rot90);
    let py = select(wg_id.y * 16u + lid.y, wg_id.x * 16u + lid.x, is_rot90);
    let valid = px < params.dst_width && py < params.dst_height;

    var rgb = vec3<f32>(0.0);
    var du_orig = 0.5;
    var dv_orig = 0.5;
    var fisheye_mask = 1.0;
    var in_bounds = false;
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

        let zoom = max(params.digital_zoom, 1.0);
        var uv = vec2<f32>((su - 0.5) / zoom + 0.5, (sv - 0.5) / zoom + 0.5);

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
            );
        } else if (params.undistort_mode == 2u) {
            let aspect_v = f32(params.dst_height) / max(f32(params.dst_width), 1.0);
            let radial = length(vec2<f32>(du_orig - 0.5, (dv_orig - 0.5) * aspect_v));
            let limit = min(0.47, 0.47 * aspect_v);
            let t = clamp((radial - (limit - 0.012)) / 0.018, 0.0, 1.0);
            fisheye_mask = 1.0 - t * t * (3.0 - 2.0 * t);
        }

        in_bounds = uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0;
        if (in_bounds) {
            let sx = i32(clamp(floor(uv.x * f32(params.src_width)), 0.0, f32(params.src_width - 1u)));
            let sy = i32(clamp(floor(uv.y * f32(params.src_height)), 0.0, f32(params.src_height - 1u)));

            rgb = denoise_hdr_bilateral(sx, sy);

            // Multi-scale Exposure Fusion / Local Tone Mapping (L2 mid + L4 coarse envelope).
            let hdr = clamp(params.tuning_params.x, 0.0, 1.0);
            if (hdr > 0.01) {
                let y_lin = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
                let log_y = log2(max(y_lin, 0.0) + 0.002);
                let base_mid = sample_pyr_mid(uv.x, uv.y);
                let base_coarse = sample_pyr_coarse(uv.x, uv.y);
                let base = 0.40 * base_mid + 0.60 * base_coarse;
                let detail = log_y - base;

                // Anchor true OLED blacks (< ~4% linear reflectance) so shadows never turn foggy grey.
                let black_anchor = smoothstep(-7.8, -4.4, base);
                let shadow_def = max(-1.10 - base, 0.0);
                let lift_ev = min(shadow_def * (0.28 + 0.34 * hdr), 1.35 * hdr) * black_anchor;
                // Smoothly pull back >1.0 HDR sky/lamp highlights back into printable tone range.
                let hi_excess = max(base + 0.42, 0.0);
                let pull_ev = hi_excess * (0.38 + 0.30 * hdr);

                let mapped_base = base + lift_ev - pull_ev;
                let detail_boost = 1.0 + 0.10 * hdr;
                let target_log_y = mapped_base + clamp(detail * detail_boost, -2.5, 2.5);
                let gain = clamp(exp2(target_log_y - log_y), 0.22, 3.8);
                rgb = rgb * gain;
            }
            tile_g = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        }
    }

    tile_luma[lid.y * 16u + lid.x] = tile_g;
    workgroupBarrier();

    var packed_rgba = 0xff000000u;
    if (valid) {
        let sharp_str = params.wb_gains.w;
        if (sharp_str > 0.02 && in_bounds) {
            let dim_x = select(params.dst_width, params.dst_height, is_rot90);
            let dim_y = select(params.dst_height, params.dst_width, is_rot90);
            let max_lx = min(15u, dim_x - 1u - wg_id.x * 16u);
            let max_ly = min(15u, dim_y - 1u - wg_id.y * 16u);
            let lx_m = select(lid.x - 1u, 0u, lid.x == 0u);
            let lx_p = min(lid.x + 1u, max_lx);
            let ly_m = select(lid.y - 1u, 0u, lid.y == 0u);
            let ly_p = min(lid.y + 1u, max_ly);

            let l_l = tile_luma[lid.y * 16u + lx_m];
            let l_r = tile_luma[lid.y * 16u + lx_p];
            let l_t = tile_luma[ly_m * 16u + lid.x];
            let l_b = tile_luma[ly_p * 16u + lid.x];
            let avg_n = 0.25 * (l_l + l_r + l_t + l_b);
            let diff = tile_g - avg_n;
            let coring = 0.003 + params.tuning_params.y * 0.005;
            if (abs(diff) > coring) {
                let dark_gate = smoothstep(0.014, 0.075, tile_g);
                let boost = clamp(diff * sharp_str * 1.25 * dark_gate, -0.16, 0.16);
                let scale = clamp(1.0 + boost / max(tile_g, 0.02), 0.72, 1.34);
                rgb = rgb * scale;
            }
        }

        let toned = apply_oplus_vibrance(apply_tone_lut(rgb), 0.14);
        let out_rgb = apply_color_filter(toned, du_orig, dv_orig) * fisheye_mask;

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
        let out_px = wg_id.y * 16u + lid.x;
        let out_py = wg_id.x * 16u + lid.y;
        if (out_px < params.dst_width && out_py < params.dst_height) {
            out_rgba8[out_py * out_stride + out_px] = tile_out[lid.x * 17u + lid.y];
        }
    } else if (valid) {
        out_rgba8[py * out_stride + px] = packed_rgba;
    }
}
