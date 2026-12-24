// Direct single-pass RAW10 -> BT.709 NV12 GPU-ISP compute shader for high-FPS
// Iris VPU20 hardware video recording (720p60 / 1080p60 / 4K30 / 4K60 / 21:9).
// Each invocation processes a 4x2 pixel tile and performs 32-bit aligned writes to
// the tight Y plane and interleaved UV plane with zero CPU conversion overhead.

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
    dist_k2_af_roi: vec4<f32>,
    wb_gains: vec4<f32>,
    ccm_row0: vec4<f32>,
    ccm_row1: vec4<f32>,
    ccm_row2: vec4<f32>,
}

@group(0) @binding(0) var<uniform> params: PreviewUniforms;
@group(0) @binding(1) var<storage, read> raw_bytes: array<u32>;
@group(0) @binding(2) var<storage, read> lsc_grid: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> out_nv12: array<u32>;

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
        let sat = mix(vec3<f32>(luma), rgb_in, 1.22);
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

fn eval_srgb(px: u32, py: u32) -> vec3<f32> {
    let du_orig = (f32(px) + 0.5) / f32(params.dst_width);
    let dv_orig = (f32(py) + 0.5) / f32(params.dst_height);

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
    var uv = vec2<f32>((su - 0.5) / zoom + 0.5, (sv - 0.5) / zoom + 0.5);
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
        );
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

    var linear_rgb = sample_bayer_quad(sx, sy) * sample_lsc(uvc.x, uvc.y);
    if (!in_bounds) {
        linear_rgb = vec3<f32>(0.0);
    }

    var rgb = linear_rgb * params.wb_gains.rgb;
    rgb = vec3<f32>(
        dot(rgb, params.ccm_row0.rgb),
        dot(rgb, params.ccm_row1.rgb),
        dot(rgb, params.ccm_row2.rgb)
    );
    return apply_color_filter(filmic_srgb(rgb), du_orig, dv_orig) * fisheye_mask;
}

fn rgb_to_y(rgb: vec3<f32>) -> u32 {
    let y = 16.0 + 46.742 * rgb.r + 157.243 * rgb.g + 15.874 * rgb.b;
    return u32(clamp(round(y), 16.0, 235.0));
}

fn rgb_to_u(rgb: vec3<f32>) -> u32 {
    let u = 128.0 - 25.664 * rgb.r - 86.336 * rgb.g + 112.0 * rgb.b;
    return u32(clamp(round(u), 16.0, 240.0));
}

fn rgb_to_v(rgb: vec3<f32>) -> u32 {
    let v = 128.0 + 112.0 * rgb.r - 101.730 * rgb.g - 10.270 * rgb.b;
    return u32(clamp(round(v), 16.0, 240.0));
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tiles_x = params.dst_width >> 2u;
    let tiles_y = params.dst_height >> 1u;
    if (gid.x >= tiles_x || gid.y >= tiles_y) {
        return;
    }

    let x0 = gid.x << 2u;
    let y0 = gid.y << 1u;

    let c00 = eval_srgb(x0, y0);
    let c10 = eval_srgb(x0 + 1u, y0);
    let c20 = eval_srgb(x0 + 2u, y0);
    let c30 = eval_srgb(x0 + 3u, y0);

    let c01 = eval_srgb(x0, y0 + 1u);
    let c11 = eval_srgb(x0 + 1u, y0 + 1u);
    let c21 = eval_srgb(x0 + 2u, y0 + 1u);
    let c31 = eval_srgb(x0 + 3u, y0 + 1u);

    let row0_word = rgb_to_y(c00)
        | (rgb_to_y(c10) << 8u)
        | (rgb_to_y(c20) << 16u)
        | (rgb_to_y(c30) << 24u);
    let row1_word = rgb_to_y(c01)
        | (rgb_to_y(c11) << 8u)
        | (rgb_to_y(c21) << 16u)
        | (rgb_to_y(c31) << 24u);

    out_nv12[y0 * tiles_x + gid.x] = row0_word;
    out_nv12[(y0 + 1u) * tiles_x + gid.x] = row1_word;

    let avg0 = 0.25 * (c00 + c10 + c01 + c11);
    let avg1 = 0.25 * (c20 + c30 + c21 + c31);
    let uv_word = rgb_to_u(avg0)
        | (rgb_to_v(avg0) << 8u)
        | (rgb_to_u(avg1) << 16u)
        | (rgb_to_v(avg1) << 24u);

    let y_words = params.dst_height * tiles_x;
    out_nv12[y_words + gid.y * tiles_x + gid.x] = uv_word;
}
