// Single-pass real-time viewfinder & video GPU-ISP compute shader.
// Reads packed MIPI RAW10 directly at aspect-preserving upright coordinates
// (rotation, mirror, digital zoom, factory-calibrated 150-deg Kannala-Brandt
// equidistant -> rectilinear undistortion, circular fisheye mask), debayers
// 2x2 quad, applies 17x13 LSC, AWB, 3x3 CCM, filmic tone + sRGB, Realme UI
// color filters, focus peaking, zebra highlights, and accumulates AE/AWB/CDAF stats.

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
    flags: u32,          // bit0=focus_peaking, bit1=zebra
    color_filter: u32,   // ColorFilter::shader_index()
    _pad0: u32,
    black_level: f32,
    inv_white_span: f32,
    digital_zoom: f32,
    lsc_attenuation: f32,
    dist_fx_fy_cx_cy: vec4<f32>,
    dist_cal_frect_k1: vec4<f32>,
    dist_k2_af_roi: vec4<f32>,
    wb_gains: vec4<f32>,
    ccm_row0: vec4<f32>,
    ccm_row1: vec4<f32>,
    ccm_row2: vec4<f32>,
}

struct PreviewStats {
    histogram: array<atomic<u32>, 256>,
    sum_r: atomic<u32>,
    sum_g: atomic<u32>,
    sum_b: atomic<u32>,
    sample_count: atomic<u32>,
    clipped_count: atomic<u32>,
    sharpness_accum: atomic<u32>,
}

@group(0) @binding(0) var<uniform> params: PreviewUniforms;
@group(0) @binding(1) var<storage, read> raw_bytes: array<u32>;
@group(0) @binding(2) var<storage, read> lsc_grid: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> out_rgba8: array<u32>;
@group(0) @binding(4) var<storage, read_write> stats: PreviewStats;

fn read_u8(byte_offset: u32) -> u32 {
    let word = raw_bytes[byte_offset >> 2u];
    let shift = (byte_offset & 3u) * 8u;
    return (word >> shift) & 0xffu;
}

fn read_raw10(x: u32, y: u32) -> f32 {
    let cx = min(x, params.src_width - 1u);
    let cy = min(y, params.src_height - 1u);
    let group = cx >> 2u;
    let lane = cx & 3u;
    let base = cy * params.src_stride + group * 5u;
    let msb = read_u8(base + lane);
    let lsb_byte = read_u8(base + 4u);
    let lsb = (lsb_byte >> (lane * 2u)) & 3u;
    let dn = f32((msb << 2u) | lsb);
    return max(0.0, (dn - params.black_level) * params.inv_white_span);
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

fn sample_bayer_quad(x: u32, y: u32) -> vec3<f32> {
    let bx = min(x & 0xfffffffeu, max(params.src_width, 2u) - 2u);
    let by = min(y & 0xfffffffeu, max(params.src_height, 2u) - 2u);
    let p00 = read_raw10(bx, by);
    let p10 = read_raw10(bx + 1u, by);
    let p01 = read_raw10(bx, by + 1u);
    let p11 = read_raw10(bx + 1u, by + 1u);

    if (params.bayer_order == 0u) {
        return vec3<f32>(p00, 0.5 * (p10 + p01), p11);
    } else if (params.bayer_order == 1u) {
        return vec3<f32>(p10, 0.5 * (p00 + p11), p01);
    } else if (params.bayer_order == 2u) {
        return vec3<f32>(p01, 0.5 * (p00 + p11), p10);
    } else {
        return vec3<f32>(p11, 0.5 * (p10 + p01), p00);
    }
}

fn filmic_srgb(x: vec3<f32>) -> vec3<f32> {
    let v = max(x, vec3<f32>(0.0));
    let mapped = (v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14);
    return pow(clamp(mapped, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
}

fn apply_color_filter(rgb_in: vec3<f32>, du_orig: f32, dv_orig: f32) -> vec3<f32> {
    let f = params.color_filter;
    if (f == 0u) {
        return rgb_in;
    }
    let luma = dot(rgb_in, vec3<f32>(0.2126, 0.7152, 0.0722));
    if (f == 1u) {
        // AI Vivid: punchy saturation & subtle S-curve contrast
        let sat = mix(vec3<f32>(luma), rgb_in, 1.22);
        return clamp((sat - 0.5) * 1.08 + 0.5, vec3<f32>(0.0), vec3<f32>(1.0));
    } else if (f == 2u) {
        // Street Film: warm highlights, deep shadows, subtle lens vignette
        let c = clamp((rgb_in - 0.5) * 1.14 + 0.5, vec3<f32>(0.0), vec3<f32>(1.0));
        let warm = vec3<f32>(c.r * 1.05, c.g * 1.01, c.b * 0.92 + 0.02);
        let d2 = dot(vec2<f32>(du_orig - 0.5, dv_orig - 0.5), vec2<f32>(du_orig - 0.5, dv_orig - 0.5));
        let vig = clamp(1.0 - d2 * 0.65, 0.72, 1.0);
        return clamp(warm * vig, vec3<f32>(0.0), vec3<f32>(1.0));
    } else if (f == 3u) {
        // High-Contrast Street B&W
        let bw = clamp((luma - 0.48) * 1.42 + 0.5, 0.0, 1.0);
        return vec3<f32>(bw, bw, bw);
    } else if (f == 4u) {
        // Microscope Cool Blue
        let c = clamp((rgb_in - 0.5) * 1.18 + 0.5, vec3<f32>(0.0), vec3<f32>(1.0));
        return clamp(vec3<f32>(c.r * 0.85, c.g * 0.98, c.b * 1.20), vec3<f32>(0.0), vec3<f32>(1.0));
    } else if (f == 5u) {
        // Microscope Warm Gold
        let c = clamp((rgb_in - 0.5) * 1.18 + 0.5, vec3<f32>(0.0), vec3<f32>(1.0));
        return clamp(vec3<f32>(c.r * 1.18, c.g * 1.04, c.b * 0.78), vec3<f32>(0.0), vec3<f32>(1.0));
    } else if (f == 6u) {
        // Microscope High Contrast
        let c = clamp((rgb_in - 0.5) * 1.38 + 0.5, vec3<f32>(0.0), vec3<f32>(1.0));
        return mix(vec3<f32>(luma), c, 1.25);
    } else {
        // Portrait Soft Vignette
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

    // Aspect-preserving center crop so 16:9 / 1:1 / 21:9 outputs never stretch a 4:3 sensor.
    var up_w = f32(params.src_width);
    var up_h = f32(params.src_height);
    if (params.rotation_cw == 90u || params.rotation_cw == 270u) {
        up_w = f32(params.src_height);
        up_h = f32(params.src_width);
    }
    let src_aspect = up_w / max(up_h, 1.0);
    let dst_aspect = f32(params.dst_width) / f32(max(params.dst_height, 1u));
    var crop_x = 1.0;
    var crop_y = 1.0;
    if (dst_aspect > src_aspect * 1.001) {
        crop_y = src_aspect / dst_aspect;
    } else if (dst_aspect < src_aspect * 0.999) {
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
    var uv = (vec2<f32>(su, sv) - vec2<f32>(0.5)) / zoom + vec2<f32>(0.5);
    var fisheye_mask = 1.0;

    if (params.undistort_mode == 1u) {
        // True Kannala-Brandt equidistant fisheye -> rectilinear pinhole inverse projection.
        let cal_w = max(params.dist_cal_frect_k1.x, 1.0);
        let cal_h = max(params.dist_cal_frect_k1.y, 1.0);
        let f_rect = max(params.dist_cal_frect_k1.z, 100.0);
        let k1 = params.dist_cal_frect_k1.w;
        let k2 = params.dist_k2_af_roi.x;
        let fx = params.dist_fx_fy_cx_cy.x;
        let fy = params.dist_fx_fy_cx_cy.y;
        let cx = params.dist_fx_fy_cx_cy.z;
        let cy = params.dist_fx_fy_cx_cy.w;

        let x_rect = ((su - 0.5) / zoom) * cal_w;
        let y_rect = ((sv - 0.5) / zoom) * cal_h;
        let r_rect = length(vec2<f32>(x_rect, y_rect));
        let theta = atan2(r_rect, f_rect);
        let t2 = theta * theta;
        let theta_d = theta * (1.0 + k1 * t2 + k2 * t2 * t2);
        var scale = 1.0 / f_rect;
        if (r_rect > 0.0001) {
            scale = theta_d / r_rect;
        }
        let px = cx + x_rect * scale * fx;
        let py = cy + y_rect * scale * fy;
        uv = vec2<f32>(px / cal_w, py / cal_h);
    } else if (params.undistort_mode == 2u) {
        let aspect_v = f32(params.dst_height) / f32(max(params.dst_width, 1u));
        let radial = length(vec2<f32>(du_orig - 0.5, (dv_orig - 0.5) * aspect_v));
        let limit = min(0.47, 0.47 * aspect_v);
        fisheye_mask = 1.0 - smoothstep(limit - 0.012, limit + 0.006, radial);
    }

    let in_bounds = uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0;
    let uvc = clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0));

    let sx = u32(uvc.x * f32(max(params.src_width, 1u) - 1u));
    let sy = u32(uvc.y * f32(max(params.src_height, 1u) - 1u));

    var linear_rgb = sample_bayer_quad(sx, sy) * sample_lsc(uvc.x, uvc.y);
    if (!in_bounds) {
        linear_rgb = vec3<f32>(0.0);
    }

    // Subsampled AE/AWB/CDAF stats with tap-to-focus ROI tracking.
    let af_u = params.dist_k2_af_roi.y;
    let af_v = params.dist_k2_af_roi.z;
    if ((gid.x & 3u) == 0u && (gid.y & 3u) == 0u) {
        let luma = clamp(dot(linear_rgb, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0, 1.0);
        let bin = min(u32(luma * 255.0), 255u);
        atomicAdd(&stats.histogram[bin], 1u);
        atomicAdd(&stats.sum_r, u32(clamp(linear_rgb.r, 0.0, 1.0) * 1024.0));
        atomicAdd(&stats.sum_g, u32(clamp(linear_rgb.g, 0.0, 1.0) * 1024.0));
        atomicAdd(&stats.sum_b, u32(clamp(linear_rgb.b, 0.0, 1.0) * 1024.0));
        atomicAdd(&stats.sample_count, 1u);
        if (max(linear_rgb.r, max(linear_rgb.g, linear_rgb.b)) > 0.98) {
            atomicAdd(&stats.clipped_count, 1u);
        }
        if (abs(du_orig - af_u) < 0.18 && abs(dv_orig - af_v) < 0.18) {
            let sx_p = min(sx + 2u, params.src_width - 1u);
            let sy_p = min(sy + 2u, params.src_height - 1u);
            let gx = abs(read_raw10(sx_p, sy) - read_raw10(sx, sy));
            let gy = abs(read_raw10(sx, sy_p) - read_raw10(sx, sy));
            atomicAdd(&stats.sharpness_accum, u32((gx + gy) * 1024.0));
        }
    }

    var rgb = linear_rgb * params.wb_gains.rgb;
    rgb = vec3<f32>(
        dot(rgb, params.ccm_row0.rgb),
        dot(rgb, params.ccm_row1.rgb),
        dot(rgb, params.ccm_row2.rgb)
    );
    var out_rgb = apply_color_filter(filmic_srgb(rgb), du_orig, dv_orig) * fisheye_mask;

    // Pro-mode Focus Peaking (Realme Yellow #FFC800 highlight on high local RAW gradient).
    if ((params.flags & 1u) != 0u && in_bounds) {
        let sx_p = min(sx + 2u, params.src_width - 1u);
        let sy_p = min(sy + 2u, params.src_height - 1u);
        let c0 = read_raw10(sx, sy);
        let edge = abs(read_raw10(sx_p, sy) - c0) + abs(read_raw10(sx, sy_p) - c0);
        if (edge > 0.11) {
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

    let r8 = u32(clamp(out_rgb.r, 0.0, 1.0) * 255.0);
    let g8 = u32(clamp(out_rgb.g, 0.0, 1.0) * 255.0);
    let b8 = u32(clamp(out_rgb.b, 0.0, 1.0) * 255.0);
    out_rgba8[gid.y * params.dst_width + gid.x] = r8 | (g8 << 8u) | (b8 << 16u) | (255u << 24u);
}
