// Adreno 730 Full-Res 5x5 Malvar-He-Cutler Demosaic on Float32 Merged HDR Bayer (`hdr_demosaic_rgb.wgsl`).
//
// Reads the 32-bit float HDR Bayer mosaic (`accum[i] = vec2(weighted_sum, weight_sum)`)
// produced by `burst_merge.wgsl`, preserving full HDR linear radiance `[0.0 .. 4.0+]`
// without 10-bit quantization, applies 17x13 Chromatix LSC + AWB + highlight recovery
// + 3x3 Chromatix CCM, and outputs packed RGBA16F (`vec2<u32>`: `(r, g)` and `(b, conf)`).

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
    ccm_row0: vec4<f32>,       // [m00, m01, m02, eis_u]
    ccm_row1: vec4<f32>,       // [m10, m11, m12, eis_v]
    ccm_row2: vec4<f32>,       // [m20, m21, m22, white_level]
    nv12_layout: vec4<u32>,
    tuning_params: vec4<f32>,  // [hdr_strength, luma_nr, chroma_nr, eis_roll_rad]
}

@group(0) @binding(0) var<uniform> params: PreviewUniforms;
@group(0) @binding(1) var<storage, read> accum: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> lsc_grid: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> hdr_rgb: array<vec2<u32>>;

fn read_hdr_bayer_raw(ix: i32, iy: i32) -> f32 {
    let cx = u32(clamp(ix, 0, i32(params.src_width) - 1));
    let cy = u32(clamp(iy, 0, i32(params.src_height) - 1));
    let a = accum[cy * params.src_width + cx];
    return max(0.0, a.x / max(a.y, 1e-4));
}

// Bayer-domain Bad-Pixel / Hot-Pixel Correction (BPC): eliminates isolated high-ISO
// hot pixels and white sparkles before 5x5 Malvar demosaic without softening real edges.
fn read_hdr_bayer(ix: i32, iy: i32) -> f32 {
    let c = read_hdr_bayer_raw(ix, iy);
    let n0 = read_hdr_bayer_raw(ix - 2, iy);
    let n1 = read_hdr_bayer_raw(ix + 2, iy);
    let n2 = read_hdr_bayer_raw(ix, iy - 2);
    let n3 = read_hdr_bayer_raw(ix, iy + 2);
    let nb_max = max(max(n0, n1), max(n2, n3));
    let nb_min = min(min(n0, n1), min(n2, n3));
    let nb_mid = 0.5 * (nb_max + nb_min);
    if (c > nb_max * 1.45 + 0.035 || c < nb_min * 0.50 - 0.020) {
        return nb_mid;
    }
    return c;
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

fn demosaic_hdr_malvar(sx: u32, sy: u32) -> vec3<f32> {
    if ((params.flags & 8u) != 0u) {
        let qx = i32(min(sx & 0xfffffffcu, max(params.src_width, 4u) - 4u));
        let qy = i32(min(sy & 0xfffffffcu, max(params.src_height, 4u) - 4u));
        let p00 = 0.5 * (read_hdr_bayer(qx, qy) + read_hdr_bayer(qx + 1, qy + 1));
        let p10 = 0.5 * (read_hdr_bayer(qx + 2, qy) + read_hdr_bayer(qx + 3, qy + 1));
        let p01 = 0.5 * (read_hdr_bayer(qx, qy + 2) + read_hdr_bayer(qx + 1, qy + 3));
        let p11 = 0.5 * (read_hdr_bayer(qx + 2, qy + 2) + read_hdr_bayer(qx + 3, qy + 3));
        var q = vec4<f32>(p00, p10, p01, p11);
        if (params.bayer_order == 1u) {
            q = vec4<f32>(p10, p00, p11, p01);
        } else if (params.bayer_order == 2u) {
            q = vec4<f32>(p01, p00, p11, p10);
        } else if (params.bayer_order == 3u) {
            q = vec4<f32>(p11, p10, p01, p00);
        }
        return max(vec3<f32>(q.x, 0.5 * (q.y + q.z), q.w), vec3<f32>(0.0));
    }

    let ix = i32(sx);
    let iy = i32(sy);
    let c = read_hdr_bayer(ix, iy);
    let l = read_hdr_bayer(ix - 1, iy);
    let r = read_hdr_bayer(ix + 1, iy);
    let t = read_hdr_bayer(ix, iy - 1);
    let b = read_hdr_bayer(ix, iy + 1);

    let l2 = read_hdr_bayer(ix - 2, iy);
    let r2 = read_hdr_bayer(ix + 2, iy);
    let t2 = read_hdr_bayer(ix, iy - 2);
    let b2 = read_hdr_bayer(ix, iy + 2);

    let tl = read_hdr_bayer(ix - 1, iy - 1);
    let tr = read_hdr_bayer(ix + 1, iy - 1);
    let bl = read_hdr_bayer(ix - 1, iy + 1);
    let br = read_hdr_bayer(ix + 1, iy + 1);

    let across = l + r;
    let down = t + b;
    let far_across = l2 + r2;
    let far_down = t2 + b2;
    let diag = tl + tr + bl + br;

    let rx = select(0u, 1u, params.bayer_order == 1u || params.bayer_order == 3u);
    let ry = select(0u, 1u, params.bayer_order == 2u || params.bayer_order == 3u);
    let px = sx & 1u;
    let py = sy & 1u;

    var rgb = vec3<f32>(0.0);
    if (px == rx && py == ry) {
        let g = (4.0 * c + 2.0 * (across + down) - (far_across + far_down)) * 0.125;
        let bv = (6.0 * c + 2.0 * diag - 1.5 * (far_across + far_down)) * 0.125;
        rgb = vec3<f32>(c, g, bv);
    } else if (px != rx && py != ry) {
        let g = (4.0 * c + 2.0 * (across + down) - (far_across + far_down)) * 0.125;
        let rv = (6.0 * c + 2.0 * diag - 1.5 * (far_across + far_down)) * 0.125;
        rgb = vec3<f32>(rv, g, c);
    } else {
        let by_row = (5.0 * c + 4.0 * across - diag - far_across + 0.5 * far_down) * 0.125;
        let by_col = (5.0 * c + 4.0 * down - diag - far_down + 0.5 * far_across) * 0.125;
        if (py == ry) {
            rgb = vec3<f32>(by_row, c, by_col);
        } else {
            rgb = vec3<f32>(by_col, c, by_row);
        }
    }
    return max(rgb, vec3<f32>(0.0));
}

// HDR-preserving shadow lift: boosts shadows by `digital` while keeping highlights > 1.0 unclipped.
fn lift_hdr_rgb(v: vec3<f32>, digital: f32) -> vec3<f32> {
    let p = max(v, vec3<f32>(0.0));
    if (digital <= 1.005) {
        return p;
    }
    let knee = 0.85;
    let lifted = (p * digital) / (vec3<f32>(1.0) + (digital - 1.0) * min(p, vec3<f32>(knee)) / knee);
    // Above 1.0, preserve natural HDR radiance slope so short-bracket highlights remain distinct.
    return max(lifted, p);
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.src_width || gid.y >= params.src_height) {
        return;
    }
    let idx = gid.y * params.src_width + gid.x;
    let u = (f32(gid.x) + 0.5) / f32(params.src_width);
    let v = (f32(gid.y) + 0.5) / f32(params.src_height);

    let raw_rgb = demosaic_hdr_malvar(gid.x, gid.y);
    let lsc = sample_lsc(u, v);
    let digital = max(params.dist_k2_af_roi.w, 1.0);
    var rgb = lift_hdr_rgb(raw_rgb * lsc * params.wb_gains.rgb, digital);

    // Gentle desaturation only on unrescued hard-clipped highlights (weight < 0.25 & radiance > 0.94).
    let conf = accum[idx].y;
    let peak = max(max(rgb.r, rgb.g), rgb.b);
    if (conf < 0.35 && peak > 0.92) {
        let clip_t = clamp((peak - 0.92) / 0.14, 0.0, 1.0);
        let luma = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        rgb = mix(rgb, vec3<f32>(max(luma, peak)), clip_t * 0.65);
    }

    // 3x3 Chromatix CCM -> linear sRGB/HDR space `[0.0 .. 4.0]`.
    let ccm_rgb = clamp(
        vec3<f32>(
            dot(rgb, params.ccm_row0.rgb),
            dot(rgb, params.ccm_row1.rgb),
            dot(rgb, params.ccm_row2.rgb)
        ),
        vec3<f32>(0.0),
        vec3<f32>(4.5)
    );

    let eff_conf = clamp(conf, 0.0, 16.0);
    hdr_rgb[idx] = vec2<u32>(
        pack2x16float(vec2<f32>(ccm_rgb.r, ccm_rgb.g)),
        pack2x16float(vec2<f32>(ccm_rgb.b, eff_conf))
    );
}
