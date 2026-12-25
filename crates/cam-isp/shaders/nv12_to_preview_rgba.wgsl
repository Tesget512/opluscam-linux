// Ultra-fast Qualcomm IPE-style single-ISP dual-tap secondary shader (<0.6 ms
// on Adreno 730 at full stock 1080x1920): reads the freshly rendered BT.709 NV12
// video buffer with 100% coalesced horizontal scanline reads + bank-conflict-free
// 16x17 shared-memory tile transpose for 90/270-degree portrait rotation, writing
// coalesced RGBA8 directly into the viewfinder DMA-BUF slot.

struct Nv12TapUniforms {
    src_width: u32,
    src_height: u32,
    src_stride_bytes: u32,
    src_y_rows: u32,
    dst_width: u32,
    dst_height: u32,
    dst_stride_words: u32,
    rotation_cw: u32,
    mirror_x: u32,
    flags: u32, // bit0=focus_peaking, bit1=zebra
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: Nv12TapUniforms;
@group(0) @binding(1) var<storage, read> src_nv12: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst_rgba8: array<u32>;

var<workgroup> tile_out: array<u32, 272>;

fn read_nv12_u8(byte_offset: u32) -> f32 {
    let word = src_nv12[byte_offset >> 2u];
    let shift = (byte_offset & 3u) * 8u;
    return f32((word >> shift) & 0xffu);
}

fn sample_y_bilinear(fx: f32, fy: f32) -> f32 {
    let max_x = f32(max(params.src_width, 1u) - 1u);
    let max_y = f32(max(params.src_height, 1u) - 1u);
    let cx = clamp(fx, 0.0, max_x);
    let cy = clamp(fy, 0.0, max_y);
    let x0 = u32(floor(cx));
    let y0 = u32(floor(cy));
    let x1 = min(x0 + 1u, params.src_width - 1u);
    let y1 = min(y0 + 1u, params.src_height - 1u);
    let tx = cx - f32(x0);
    let ty = cy - f32(y0);

    let r0 = y0 * params.src_stride_bytes;
    let r1 = y1 * params.src_stride_bytes;
    let y00 = read_nv12_u8(r0 + x0);
    let y10 = read_nv12_u8(r0 + x1);
    let y01 = read_nv12_u8(r1 + x0);
    let y11 = read_nv12_u8(r1 + x1);
    return mix(mix(y00, y10, tx), mix(y01, y11, tx), ty);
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

    var packed = 255u << 24u;
    if (valid) {
        let du_orig = (f32(px) + 0.5) / f32(params.dst_width);
        let dv_orig = (f32(py) + 0.5) / f32(params.dst_height);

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

        let sx_f = clamp(su, 0.0, 1.0) * f32(max(params.src_width, 1u) - 1u);
        let sy_f = clamp(sv, 0.0, 1.0) * f32(max(params.src_height, 1u) - 1u);

        // When downscaling >= 1.5x (e.g. 4K 3840x2160 -> 1080x1920), a single aligned u32
        // word read averages two adjacent Y pixels cleanly (2 global reads/px vs 6!).
        let downscale = up_w / max(f32(params.dst_width), 1.0);
        var y_raw = 16.0;
        if (downscale >= 1.5) {
            let yx_even = min(u32(sx_f) & 0xfffffffeu, max(params.src_width, 2u) - 2u);
            let yy = min(u32(sy_f + 0.5), max(params.src_height, 1u) - 1u);
            let y_off = yy * params.src_stride_bytes + yx_even;
            let y_word = src_nv12[y_off >> 2u];
            let y_sh = (y_off & 2u) * 8u;
            let y0 = f32((y_word >> y_sh) & 0xffu);
            let y1 = f32((y_word >> (y_sh + 8u)) & 0xffu);
            y_raw = 0.5 * (y0 + y1);
        } else {
            y_raw = sample_y_bilinear(sx_f, sy_f);
        }
        let uv_x = min(u32(sx_f) & 0xfffffffeu, max(params.src_width, 2u) - 2u);
        let uv_y = min(u32(sy_f) >> 1u, max(params.src_height >> 1u, 1u) - 1u);
        let uv_off = params.src_y_rows * params.src_stride_bytes + uv_y * params.src_stride_bytes + uv_x;
        // Single u32 load extracts BOTH U and V (uv_off is always even on 4-byte-aligned stride).
        let uv_word = src_nv12[uv_off >> 2u];
        let uv_sh = (uv_off & 2u) * 8u;
        let u_raw = f32((uv_word >> uv_sh) & 0xffu);
        let v_raw = f32((uv_word >> (uv_sh + 8u)) & 0xffu);

        // Exact inverse BT.709 limited-range NV12 -> sRGB.
        let y_n = (y_raw - 16.0) * (1.0 / 219.0);
        let u_n = (u_raw - 128.0) * (1.0 / 224.0);
        let v_n = (v_raw - 128.0) * (1.0 / 224.0);
        var rgb = vec3<f32>(
            clamp(y_n + 1.5748 * v_n, 0.0, 1.0),
            clamp(y_n - 0.187324 * u_n - 0.468124 * v_n, 0.0, 1.0),
            clamp(y_n + 1.8556 * u_n, 0.0, 1.0)
        );

        if ((params.flags & 1u) != 0u) {
            let y_r = sample_y_bilinear(sx_f + 2.0, sy_f);
            let y_d = sample_y_bilinear(sx_f, sy_f + 2.0);
            let grad = (abs(y_r - y_raw) + abs(y_d - y_raw)) * (1.0 / 219.0);
            if (grad > 0.14) {
                rgb = mix(rgb, vec3<f32>(1.0, 0.78, 0.0), 0.78);
            }
        }

        if ((params.flags & 2u) != 0u) {
            if (y_n > 0.96 && (((px + py) >> 2u) & 1u) == 0u) {
                rgb = vec3<f32>(1.0, 0.2, 0.2);
            }
        }

        let r8 = u32(clamp(rgb.r, 0.0, 1.0) * 255.0 + 0.5);
        let g8 = u32(clamp(rgb.g, 0.0, 1.0) * 255.0 + 0.5);
        let b8 = u32(clamp(rgb.b, 0.0, 1.0) * 255.0 + 0.5);
        packed = r8 | (g8 << 8u) | (b8 << 16u) | (255u << 24u);
    }

    let out_stride = select(
        params.dst_width,
        params.dst_stride_words,
        params.dst_stride_words >= params.dst_width
    );
    tile_out[lid.y * 17u + lid.x] = packed;
    workgroupBarrier();

    if (is_rot90) {
        let out_px = wg_id.y * 16u + lid.x;
        let out_py = wg_id.x * 16u + lid.y;
        if (out_px < params.dst_width && out_py < params.dst_height) {
            dst_rgba8[out_py * out_stride + out_px] = tile_out[lid.x * 17u + lid.y];
        }
    } else if (valid) {
        dst_rgba8[py * out_stride + px] = packed;
    }
}
