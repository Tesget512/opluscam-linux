// Pass 1: Unpack packed MIPI RAW10 -> black level -> 17x13 LSC -> bilinear demosaic
// and accumulate 256-bin histogram + RGB mean + center Tenengrad sharpness stats.

struct Pass1Uniforms {
    width: u32,
    height: u32,
    stride: u32,
    bayer_order: u32,
    black_level: f32,
    inv_white_span: f32,
    lsc_attenuation: f32,
    _pad: u32,
}

struct StatsBuffer {
    histogram: array<atomic<u32>, 256>,
    sum_r: atomic<u32>,
    sum_g: atomic<u32>,
    sum_b: atomic<u32>,
    sample_count: atomic<u32>,
    sharpness_accum: atomic<u32>,
}

@group(0) @binding(0) var<uniform> params: Pass1Uniforms;
@group(0) @binding(1) var<storage, read> raw_bytes: array<u32>;
@group(0) @binding(2) var<storage, read> lsc_grid: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> linear_rgba: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> stats: StatsBuffer;

fn read_u8(byte_offset: u32) -> u32 {
    let word = raw_bytes[byte_offset >> 2u];
    let shift = (byte_offset & 3u) * 8u;
    return (word >> shift) & 0xffu;
}

fn read_raw10(x: u32, y: u32) -> f32 {
    let cx = min(x, params.width - 1u);
    let cy = min(y, params.height - 1u);
    let group = cx >> 2u;
    let lane = cx & 3u;
    let base = cy * params.stride + group * 5u;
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

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let x = gid.x;
    let y = gid.y;
    let xm = select(x - 1u, 0u, x == 0u);
    let xp = min(x + 1u, params.width - 1u);
    let ym = select(y - 1u, 0u, y == 0u);
    let yp = min(y + 1u, params.height - 1u);

    let c = read_raw10(x, y);
    let h_avg = 0.5 * (read_raw10(xm, y) + read_raw10(xp, y));
    let v_avg = 0.5 * (read_raw10(x, ym) + read_raw10(x, yp));
    let cross_avg = 0.5 * (h_avg + v_avg);
    let diag_avg = 0.25 * (
        read_raw10(xm, ym) + read_raw10(xp, ym) +
        read_raw10(xm, yp) + read_raw10(xp, yp)
    );

    let rx = select(0u, 1u, params.bayer_order == 1u || params.bayer_order == 3u);
    let ry = select(0u, 1u, params.bayer_order == 2u || params.bayer_order == 3u);
    let px = x & 1u;
    let py = y & 1u;

    var rgb = vec3<f32>(0.0);
    if (px == rx && py == ry) {
        rgb = vec3<f32>(c, cross_avg, diag_avg);
    } else if (px != rx && py != ry) {
        rgb = vec3<f32>(diag_avg, cross_avg, c);
    } else if (py == ry) {
        rgb = vec3<f32>(h_avg, c, v_avg);
    } else {
        rgb = vec3<f32>(v_avg, c, h_avg);
    }

    let u = f32(x) / f32(max(params.width - 1u, 1u));
    let v = f32(y) / f32(max(params.height - 1u, 1u));
    rgb = rgb * sample_lsc(u, v);

    linear_rgba[y * params.width + x] = vec4<f32>(rgb, 1.0);

    // Subsample statistics (every 4x4 block) to keep atomic contention low.
    if ((x & 3u) == 0u && (y & 3u) == 0u) {
        let luma = clamp(dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0, 1.0);
        let bin = min(u32(luma * 255.0), 255u);
        atomicAdd(&stats.histogram[bin], 1u);
        atomicAdd(&stats.sum_r, u32(clamp(rgb.r, 0.0, 1.0) * 1024.0));
        atomicAdd(&stats.sum_g, u32(clamp(rgb.g, 0.0, 1.0) * 1024.0));
        atomicAdd(&stats.sum_b, u32(clamp(rgb.b, 0.0, 1.0) * 1024.0));
        atomicAdd(&stats.sample_count, 1u);
        if (u > 0.3 && u < 0.7 && v > 0.3 && v < 0.7) {
            let gx = abs(read_raw10(xp, y) - read_raw10(xm, y));
            let gy = abs(read_raw10(x, yp) - read_raw10(x, ym));
            atomicAdd(&stats.sharpness_accum, u32((gx + gy) * 1024.0));
        }
    }
}
