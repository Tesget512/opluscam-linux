// Single-pass real-time viewfinder GPU-ISP compute shader.
// Reads packed MIPI RAW10 directly at upright preview coordinates (rotation, mirror,
// digital zoom, 150-degree Kannala-Brandt undistortion), debayers 2x2 quad, applies
// 17x13 LSC, AWB, 3x3 CCM, filmic tone + sRGB, and accumulates AE/AWB/CDAF stats.

struct PreviewUniforms {
    src_width: u32,
    src_height: u32,
    src_stride: u32,
    bayer_order: u32,
    dst_width: u32,
    dst_height: u32,
    rotation_cw: u32,
    mirror_x: u32,
    undistort_enable: u32,
    flags: u32, // bit0=focus_peaking, bit1=zebra
    black_level: f32,
    inv_white_span: f32,
    digital_zoom: f32,
    k1: f32,
    k2: f32,
    lsc_attenuation: f32,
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
        // RGGB
        return vec3<f32>(p00, 0.5 * (p10 + p01), p11);
    } else if (params.bayer_order == 1u) {
        // GRBG
        return vec3<f32>(p10, 0.5 * (p00 + p11), p01);
    } else if (params.bayer_order == 2u) {
        // GBRG
        return vec3<f32>(p01, 0.5 * (p00 + p11), p10);
    } else {
        // BGGR
        return vec3<f32>(p11, 0.5 * (p10 + p01), p00);
    }
}

fn filmic_srgb(x: vec3<f32>) -> vec3<f32> {
    let v = max(x, vec3<f32>(0.0));
    let mapped = (v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14);
    return pow(clamp(mapped, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.dst_width || gid.y >= params.dst_height) {
        return;
    }

    var du = (f32(gid.x) + 0.5) / f32(params.dst_width);
    let dv = (f32(gid.y) + 0.5) / f32(params.dst_height);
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
    var centered = (vec2<f32>(su, sv) - vec2<f32>(0.5)) / zoom;
    if (params.undistort_enable != 0u) {
        let r = length(centered);
        let r2 = r * r;
        let factor = 1.0 + params.k1 * r2 + params.k2 * r2 * r2;
        centered = centered * factor;
    }
    let uv = clamp(centered + vec2<f32>(0.5), vec2<f32>(0.0), vec2<f32>(1.0));

    let sx = u32(uv.x * f32(max(params.src_width, 1u) - 1u));
    let sy = u32(uv.y * f32(max(params.src_height, 1u) - 1u));

    let linear_rgb = sample_bayer_quad(sx, sy) * sample_lsc(uv.x, uv.y);

    // Subsampled AE/AWB/CDAF stats (1/16 of preview pixels -> low atomic contention).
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
        if (du > 0.3 && du < 0.7 && dv > 0.3 && dv < 0.7) {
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
    var out_rgb = filmic_srgb(rgb);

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
