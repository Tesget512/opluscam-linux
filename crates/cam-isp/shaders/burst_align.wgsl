// Adreno 730 Coarse-to-Fine Local Tile Block-Matching Alignment (`burst_align.wgsl`).
//
// Inspired by Google HDR+ (Hasinoff et al.) & BurstPhoto:
// Aligns 16x16 Bayer-cell tiles (32x32 full-res pixels) hierarchically across
// L3 (256x192, +/-64 full-res px search) -> L2 -> L1 -> L0 (2px Bayer-exact alignment)
// using exposure-invariant zero-mean L1 matching so -2EV brackets align accurately.

struct AlignUniforms {
    plane_w: u32,
    plane_h: u32,
    tiles_x: u32,
    tiles_y: u32,
    tile_size: u32,
    search_rad: i32,
    has_prev: u32,
    sample_step: u32,
}

@group(0) @binding(0) var<uniform> params: AlignUniforms;
@group(0) @binding(1) var<storage, read> ref_plane: array<f32>;
@group(0) @binding(2) var<storage, read> alt_plane: array<f32>;
@group(0) @binding(3) var<storage, read> prev_shifts: array<vec4<i32>>;
@group(0) @binding(4) var<storage, read_write> out_shifts: array<vec4<i32>>;

fn sample_ref(x: i32, y: i32) -> f32 {
    let cx = u32(clamp(x, 0, i32(params.plane_w) - 1));
    let cy = u32(clamp(y, 0, i32(params.plane_h) - 1));
    return ref_plane[cy * params.plane_w + cx];
}

fn sample_alt(x: i32, y: i32) -> f32 {
    let cx = u32(clamp(x, 0, i32(params.plane_w) - 1));
    let cy = u32(clamp(y, 0, i32(params.plane_h) - 1));
    return alt_plane[cy * params.plane_w + cx];
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.tiles_x || gid.y >= params.tiles_y) {
        return;
    }
    let tidx = gid.y * params.tiles_x + gid.x;

    var base_dx: i32 = 0;
    var base_dy: i32 = 0;
    if (params.has_prev != 0u) {
        let prev = prev_shifts[tidx];
        base_dx = prev.x * 2;
        base_dy = prev.y * 2;
    }

    // Pad small coarse tiles so every level matches at least a 6x6 patch.
    let ts = i32(params.tile_size);
    let pad = max((6 - ts) / 2, 0);
    let x0 = i32(gid.x) * ts - pad;
    let y0 = i32(gid.y) * ts - pad;
    let x1 = i32(gid.x + 1u) * ts + pad;
    let y1 = i32(gid.y + 1u) * ts + pad;
    let step = i32(max(params.sample_step, 1u));

    // Precompute reference patch mean once.
    var ref_sum: f32 = 0.0;
    var count: f32 = 0.0;
    for (var y = y0; y < y1; y = y + step) {
        for (var x = x0; x < x1; x = x + step) {
            ref_sum = ref_sum + sample_ref(x, y);
            count = count + 1.0;
        }
    }
    let inv_count = 1.0 / max(count, 1.0);
    let ref_mean = ref_sum * inv_count;

    var best_cost: f32 = 1e30;
    var best_dx: i32 = base_dx;
    var best_dy: i32 = base_dy;
    let rad = params.search_rad;

    for (var oy = -rad; oy <= rad; oy = oy + 1) {
        for (var ox = -rad; ox <= rad; ox = ox + 1) {
            let dx = base_dx + ox;
            let dy = base_dy + oy;

            var alt_sum: f32 = 0.0;
            for (var y = y0; y < y1; y = y + step) {
                for (var x = x0; x < x1; x = x + step) {
                    alt_sum = alt_sum + sample_alt(x + dx, y + dy);
                }
            }
            let alt_mean = alt_sum * inv_count;
            let mean_delta = ref_mean - alt_mean;

            var sad: f32 = 0.0;
            for (var y = y0; y < y1; y = y + step) {
                for (var x = x0; x < x1; x = x + step) {
                    let r = sample_ref(x, y);
                    let a = sample_alt(x + dx, y + dy);
                    sad = sad + abs((r - a) - mean_delta);
                }
            }
            // Small quadratic regularization prefers stationary zero shift on flat walls/skies.
            let reg = 0.0025 * f32(ox * ox + oy * oy);
            let cost = sad * inv_count + reg;
            if (cost < best_cost) {
                best_cost = cost;
                best_dx = dx;
                best_dy = dy;
            }
        }
    }

    out_shifts[tidx] = vec4<i32>(best_dx, best_dy, i32(best_cost * 256.0), 1);
}
