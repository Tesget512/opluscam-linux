// Adreno 730 Bayer-Domain Exposure-Weighted Wiener & HDR Highlight Merge (`burst_merge.wgsl`).
//
// Accumulates N aligned RAW10 frames into a 32-bit float HDR Bayer mosaic (`accum[i] = vec2(sum, weight)`)
// with:
//   - 3x3 spatial median regularization on tile shift vectors (eliminates outlier dark-tile jumps)
//   - Shot + read noise variance model calibrated to sensor analogue gain
//   - 4th-order Wiener / Cauchy ghost rejection (`1 / (1 + z^4)`) eliminating moving-subject ghosts
//   - Seamless short-bracket (-2EV) HDR highlight rescue preserving linear radiance up to 4.0+

struct MergeUniforms {
    width: u32,
    height: u32,
    stride: u32,
    bayer_order: u32,
    tiles_x: u32,
    tiles_y: u32,
    is_ref: u32,
    is_quad_bayer: u32,
    black_level: f32,
    inv_white_span: f32,
    white_level: f32,
    exp_ratio: f32,
    read_sigma: f32,
    shot_k: f32,
    robust_scale: f32,
    _pad0: f32,
}

@group(0) @binding(0) var<uniform> params: MergeUniforms;
@group(0) @binding(1) var<storage, read> cur_raw: array<u32>;
@group(0) @binding(2) var<storage, read> ref_raw: array<u32>;
@group(0) @binding(3) var<storage, read> tile_shifts: array<vec4<i32>>;
@group(0) @binding(4) var<storage, read_write> accum: array<vec2<f32>>;

fn read_u8_cur(byte_offset: u32) -> u32 {
    let word = cur_raw[byte_offset >> 2u];
    let shift = (byte_offset & 3u) * 8u;
    return (word >> shift) & 0xffu;
}

fn read_u8_ref(byte_offset: u32) -> u32 {
    let word = ref_raw[byte_offset >> 2u];
    let shift = (byte_offset & 3u) * 8u;
    return (word >> shift) & 0xffu;
}

fn read_dn_cur(x: u32, y: u32) -> f32 {
    let cx = min(x, params.width - 1u);
    let cy = min(y, params.height - 1u);
    let group = cx >> 2u;
    let lane = cx & 3u;
    let base = cy * params.stride + group * 5u;
    let msb = read_u8_cur(base + lane);
    let lsb_byte = read_u8_cur(base + 4u);
    let lsb = (lsb_byte >> (lane * 2u)) & 3u;
    return f32((msb << 2u) | lsb);
}

fn read_dn_ref(x: u32, y: u32) -> f32 {
    let cx = min(x, params.width - 1u);
    let cy = min(y, params.height - 1u);
    let group = cx >> 2u;
    let lane = cx & 3u;
    let base = cy * params.stride + group * 5u;
    let msb = read_u8_ref(base + lane);
    let lsb_byte = read_u8_ref(base + 4u);
    let lsb = (lsb_byte >> (lane * 2u)) & 3u;
    return f32((msb << 2u) | lsb);
}

fn median5(a: i32, b: i32, c: i32, d: i32, e: i32) -> i32 {
    var v = array<i32, 5>(a, b, c, d, e);
    for (var i = 0u; i < 4u; i = i + 1u) {
        for (var j = i + 1u; j < 5u; j = j + 1u) {
            if (v[j] < v[i]) {
                let tmp = v[i];
                v[i] = v[j];
                v[j] = tmp;
            }
        }
    }
    return v[2];
}

// 5-tap cross median regularization over neighboring alignment tiles.
fn regularized_tile_shift(tx: u32, ty: u32) -> vec2<i32> {
    let tx_m = select(tx - 1u, 0u, tx == 0u);
    let tx_p = min(tx + 1u, params.tiles_x - 1u);
    let ty_m = select(ty - 1u, 0u, ty == 0u);
    let ty_p = min(ty + 1u, params.tiles_y - 1u);

    let s_c = tile_shifts[ty * params.tiles_x + tx].xy;
    let s_l = tile_shifts[ty * params.tiles_x + tx_m].xy;
    let s_r = tile_shifts[ty * params.tiles_x + tx_p].xy;
    let s_t = tile_shifts[ty_m * params.tiles_x + tx].xy;
    let s_b = tile_shifts[ty_p * params.tiles_x + tx].xy;
    return vec2<i32>(
        median5(s_c.x, s_l.x, s_r.x, s_t.x, s_b.x),
        median5(s_c.y, s_l.y, s_r.y, s_t.y, s_b.y)
    );
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let idx = gid.y * params.width + gid.x;
    let clip_dn = params.white_level - 10.0;

    if (params.is_ref != 0u) {
        let dn = read_dn_cur(gid.x, gid.y);
        let rad = max(0.0, (dn - params.black_level) * params.inv_white_span);
        // Clipped reference pixels get low initial weight so unsaturated -2EV brackets seamlessly take over.
        let w = select(1.0, 0.06, dn >= clip_dn);
        accum[idx] = vec2<f32>(rad * w, w);
        return;
    }

    let cell_x = gid.x >> 1u;
    let cell_y = gid.y >> 1u;
    let tx = min(cell_x >> 4u, params.tiles_x - 1u);
    let ty = min(cell_y >> 4u, params.tiles_y - 1u);
    let shift_cell = regularized_tile_shift(tx, ty);

    // Bayer-preserving pixel shift (even integer for 2x2 Bayer, multiple of 4 for Quad-Bayer).
    var dx_px = shift_cell.x * 2;
    var dy_px = shift_cell.y * 2;
    if (params.is_quad_bayer != 0u) {
        dx_px = (dx_px / 4) * 4;
        dy_px = (dy_px / 4) * 4;
    }

    let sx_i = i32(gid.x) + dx_px;
    let sy_i = i32(gid.y) + dy_px;
    if (sx_i < 0 || sy_i < 0 || sx_i >= i32(params.width) || sy_i >= i32(params.height)) {
        return;
    }
    let sx = u32(sx_i);
    let sy = u32(sy_i);

    let ref_dn = read_dn_ref(gid.x, gid.y);
    let alt_dn = read_dn_cur(sx, sy);
    let inv_exp = 1.0 / max(params.exp_ratio, 0.02);

    let ref_lin = max(0.0, (ref_dn - params.black_level) * params.inv_white_span);
    let alt_lin = max(0.0, (alt_dn - params.black_level) * params.inv_white_span);
    let alt_rad = min(alt_lin * inv_exp, 4.0);

    // Compute 2x2 Bayer cell average difference for robust, color-channel-invariant ghost rejection.
    let rx0 = gid.x & 0xfffffffeu;
    let ry0 = gid.y & 0xfffffffeu;
    let ax0 = sx & 0xfffffffeu;
    let ay0 = sy & 0xfffffffeu;

    let ref_c00 = max(0.0, (read_dn_ref(rx0, ry0) - params.black_level) * params.inv_white_span);
    let ref_c10 = max(0.0, (read_dn_ref(rx0 + 1u, ry0) - params.black_level) * params.inv_white_span);
    let ref_c01 = max(0.0, (read_dn_ref(rx0, ry0 + 1u) - params.black_level) * params.inv_white_span);
    let ref_c11 = max(0.0, (read_dn_ref(rx0 + 1u, ry0 + 1u) - params.black_level) * params.inv_white_span);
    let ref_cell_mean = 0.25 * (ref_c00 + ref_c10 + ref_c01 + ref_c11);

    let alt_c00 = max(0.0, (read_dn_cur(ax0, ay0) - params.black_level) * params.inv_white_span);
    let alt_c10 = max(0.0, (read_dn_cur(ax0 + 1u, ay0) - params.black_level) * params.inv_white_span);
    let alt_c01 = max(0.0, (read_dn_cur(ax0, ay0 + 1u) - params.black_level) * params.inv_white_span);
    let alt_c11 = max(0.0, (read_dn_cur(ax0 + 1u, ay0 + 1u) - params.black_level) * params.inv_white_span);
    let alt_cell_mean = 0.25 * (alt_c00 + alt_c10 + alt_c01 + alt_c11) * inv_exp;

    let ref_clipped = ref_dn >= clip_dn;
    let alt_clipped = alt_dn >= clip_dn;

    // Physical sensor shot + read noise standard deviation.
    let sigma = sqrt(params.read_sigma * params.read_sigma + params.shot_k * max(ref_cell_mean, 0.005));
    let diff = abs(alt_cell_mean - ref_cell_mean);
    let z = diff / max(sigma * params.robust_scale, 0.012);
    let z2 = z * z;
    let ghost_w = 1.0 / (1.0 + z2 * z2);

    var w: f32 = 0.0;
    if (ref_clipped && !alt_clipped && params.exp_ratio < 0.90) {
        // Short-exposure HDR bracket rescuing saturated highlights (linear radiance > 1.0 up to 4.0).
        w = 4.5 / (1.0 + 0.12 * z2);
    } else if (!alt_clipped) {
        // Exposure-variance-weighted temporal stacking: full weight for matching brackets,
        // reduced weight for short brackets in shadows (avoiding raising shadow noise).
        let shadow_guard = select(1.0, smoothstep(0.18, 0.55, ref_cell_mean), params.exp_ratio < 0.70);
        w = clamp(params.exp_ratio, 0.15, 1.25) * ghost_w * shadow_guard;
    } else if (ref_clipped && params.exp_ratio < 0.90) {
        // Even shortest bracket clipped: keep bounded peak.
        w = 0.25;
    }

    if (w > 0.0005) {
        let prev = accum[idx];
        accum[idx] = vec2<f32>(prev.x + alt_rad * w, prev.y + w);
    }
}
