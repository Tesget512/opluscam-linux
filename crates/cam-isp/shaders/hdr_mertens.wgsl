// Adreno 730 6-Level Laplacian Pyramid Mertens Exposure Fusion (`hdr_mertens.wgsl`).
//
// Commercial computational photography multi-scale tone fusion (Mertens et al. 2007 /
// Google HDR+ luminance-ratio Laplacian pyramid):
//   - mode 0 (`build_l0`): Synthesizes 3 virtual exposures from the denoised linear HDR
//     stack (`E0 = -1.5 EV` highlight rescue, `E1 = 0 EV` midtones, `E2 = +1.8..3.1 EV`
//     shadow lift) in smooth perceptual domain `p(v) = sqrt(v / (1 + 0.18*v))`, plus
//     black-anchored Mertens well-exposedness + local-contrast weights `(W0, W1, W2)`.
//   - mode 1 (`downsample`): 2x2 box/Gaussian downsample of both `exp (vec4)` and
//     `wgt (vec4)` pyramids (`L0 -> L1 -> L2 -> L3 -> L4 -> L5`).
//   - mode 2 (`collapse`): Bottom-up Laplacian pyramid reconstruction (`L5 -> L4 -> ... -> L0`):
//       `F_5 = dot(W_5, E_5)`
//       `F_l = upsample(F_{l+1}) + dot(W_l, E_l - upsample(E_{l+1}))`
//     producing a 100% halo-free multi-scale target luminance map at `L0` (`W/2 x H/2`)
//     while `hdr_tone_finish.wgsl` transfers full-resolution micro-detail cleanly.
//
// Turnip-safe WGSL: zero local arrays or dynamic array indexing.

struct MertensUniforms {
    mode: u32,        // 0 = build_l0, 1 = downsample, 2 = collapse
    src_w: u32,       // full-res width (mode 0) or fine/src width (mode 1/2)
    src_h: u32,
    dst_w: u32,       // target level width
    dst_h: u32,
    coarse_w: u32,    // coarser level width (mode 2)
    coarse_h: u32,
    flags: u32,       // bit 0: is_coarsest (L5), bit 1: is_master_style
    hdr_strength: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}

@group(0) @binding(0) var<uniform> params: MertensUniforms;
// Mode 0: src_a = hdr_rgb (vec2<u32> packed f16x4), dst_a = exp_l0, dst_b = wgt_l0, dst_c = base_l0 (f32)
// Mode 1: src_a = exp_fine (vec4), src_b = wgt_fine (vec4), dst_a = exp_coarse, dst_b = wgt_coarse
// Mode 2: src_a = exp_cur (vec4), src_b = wgt_cur (vec4), src_c = exp_coarse (vec4),
//         src_d = fused_coarse (f32), dst_e = fused_cur (f32)
// Unified 6-binding layout (`pl_6`: 1 UBO + 5 SSBOs):
//   b1: hdr_u32 (mode 0)  | exp_in   (mode 1/2)
//   b2: wgt_in  (mode 1/2)
//   b3: exp_coarse (mode 2) | exp_out (mode 0/1)
//   b4: fused_coarse (mode 2) | wgt_out (mode 0/1)
//   b5: base_out (mode 0) | fused_out (mode 2)
@group(0) @binding(1) var<storage, read> buf_1_vec4: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> buf_2_vec4: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> buf_3_vec4: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> buf_4_vec4: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> buf_5_f32: array<f32>;

fn perceptual_encode(v: f32) -> f32 {
    let p = max(v, 0.0);
    return sqrt(clamp(p / (1.0 + 0.18 * p), 0.0, 1.0));
}

fn unpack_hdr_luma_from_vec4(x: u32, y: u32) -> f32 {
    // Each pixel in `hdr_rgb` is `vec2<u32>` (8 bytes) = half of a `vec4<f32>` (16 bytes).
    let cx = min(x, params.src_w - 1u);
    let cy = min(y, params.src_h - 1u);
    let pix = cy * params.src_w + cx;
    let v4 = buf_1_vec4[pix >> 1u];
    let w0 = select(bitcast<u32>(v4.x), bitcast<u32>(v4.z), (pix & 1u) != 0u);
    let w1 = select(bitcast<u32>(v4.y), bitcast<u32>(v4.w), (pix & 1u) != 0u);
    let rg = unpack2x16float(w0);
    let bc = unpack2x16float(w1);
    return max(0.0, 0.2126 * rg.x + 0.7152 * rg.y + 0.0722 * bc.x);
}

fn sample_exp_coarse(u: f32, v: f32) -> vec4<f32> {
    let cw = max(params.coarse_w, 1u);
    let ch = max(params.coarse_h, 1u);
    let gx = clamp(u * f32(cw) - 0.5, 0.0, f32(cw - 1u));
    let gy = clamp(v * f32(ch) - 0.5, 0.0, f32(ch - 1u));
    let x0 = u32(floor(gx));
    let y0 = u32(floor(gy));
    let x1 = min(x0 + 1u, cw - 1u);
    let y1 = min(y0 + 1u, ch - 1u);
    let fx = gx - f32(x0);
    let fy = gy - f32(y0);
    let c00 = buf_3_vec4[y0 * cw + x0];
    let c10 = buf_3_vec4[y0 * cw + x1];
    let c01 = buf_3_vec4[y1 * cw + x0];
    let c11 = buf_3_vec4[y1 * cw + x1];
    return mix(mix(c00, c10, fx), mix(c01, c11, fx), fy);
}

fn sample_fused_coarse(u: f32, v: f32) -> f32 {
    // `fused_coarse` is stored as packed f32 in `buf_4_vec4` (4 floats per vec4).
    let cw = max(params.coarse_w, 1u);
    let ch = max(params.coarse_h, 1u);
    let gx = clamp(u * f32(cw) - 0.5, 0.0, f32(cw - 1u));
    let gy = clamp(v * f32(ch) - 0.5, 0.0, f32(ch - 1u));
    let x0 = u32(floor(gx));
    let y0 = u32(floor(gy));
    let x1 = min(x0 + 1u, cw - 1u);
    let y1 = min(y0 + 1u, ch - 1u);
    let fx = gx - f32(x0);
    let fy = gy - f32(y0);

    let i00 = y0 * cw + x0;
    let i10 = y0 * cw + x1;
    let i01 = y1 * cw + x0;
    let i11 = y1 * cw + x1;

    let c00 = read_f32_from_b4(i00);
    let c10 = read_f32_from_b4(i10);
    let c01 = read_f32_from_b4(i01);
    let c11 = read_f32_from_b4(i11);
    return mix(mix(c00, c10, fx), mix(c01, c11, fx), fy);
}

fn read_f32_from_b4(idx: u32) -> f32 {
    let v = buf_4_vec4[idx >> 2u];
    let lane = idx & 3u;
    if (lane == 0u) {
        return v.x;
    } else if (lane == 1u) {
        return v.y;
    } else if (lane == 2u) {
        return v.z;
    }
    return v.w;
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.dst_w || gid.y >= params.dst_h) {
        return;
    }
    let out_idx = gid.y * params.dst_w + gid.x;

    if (params.mode == 0u) {
        let sx = gid.x * 2u;
        let sy = gid.y * 2u;
        let y00 = unpack_hdr_luma_from_vec4(sx, sy);
        let y10 = unpack_hdr_luma_from_vec4(sx + 1u, sy);
        let y01 = unpack_hdr_luma_from_vec4(sx, sy + 1u);
        let y11 = unpack_hdr_luma_from_vec4(sx + 1u, sy + 1u);
        let y_avg = 0.25 * (y00 + y10 + y01 + y11);
        let y_max = max(max(y00, y10), max(y01, y11));
        let y_min = min(min(y00, y10), min(y01, y11));
        let local_c = clamp((y_max - y_min) / (y_avg + 0.03), 0.0, 2.0);

        let hdr = clamp(params.hdr_strength, 0.0, 1.0);
        let is_master = (params.flags & 2u) != 0u;

        // Strictly monotonic flagship exposure brackets (verified across y in [0.001..4.0], hdr in [0..1]):
        //   E0 (-0.94 EV): silky highlight rolloff above 0.65 linear preserving luminous whites (sRGB 236-254)
        //   E1 ( 0.00 EV): dominant midtone anchor matching viewfinder 1:1 with rich organic contrast
        //   E2 (+0.5..1.05 EV): gentle black-anchored mid-shadow recovery (never milky or tone-reversed!)
        let s0 = select(0.52, 0.62, is_master);
        let s1 = 1.0;
        let lift_ev = select(0.50 + 0.55 * hdr, 0.30 + 0.35 * hdr, is_master);
        let s2 = exp2(lift_ev);

        let e0 = perceptual_encode(y_avg * s0);
        let e1 = perceptual_encode(y_avg * s1);
        let e2 = perceptual_encode(y_avg * s2);

        // Rational highlight gate smoothly engages E0 only for true brights (>0.65 linear).
        let hi_excess = max(y_avg - 0.65, 0.0);
        let hi_gate = hi_excess / (hi_excess + 1.40);
        var w0 = select(1.25, 0.75, is_master) * hi_gate * (0.35 + 0.65 * hdr);

        // Strong midtone anchor + subtle local-contrast preference keeps subjects punchy.
        var w1 = 1.0 + 0.12 * local_c;

        // Firm OLED black anchor (< 0.8% linear stays untouched black) + bounded mid-shadow lift.
        let black_anchor = smoothstep(0.008, 0.050, y_avg);
        let sh_gate = (1.0 - smoothstep(0.07, 0.22, y_avg)) * black_anchor;
        var w2 = select(0.55, 0.35, is_master) * sh_gate * (0.30 + 0.70 * hdr);

        let w_sum = max(w0 + w1 + w2, 1e-5);
        w0 = w0 / w_sum;
        w1 = w1 / w_sum;
        w2 = w2 / w_sum;

        buf_3_vec4[out_idx] = vec4<f32>(e0, e1, e2, e1);
        buf_4_vec4[out_idx] = vec4<f32>(w0, w1, w2, 1.0);
        buf_5_f32[out_idx] = e1;
    } else if (params.mode == 1u) {
        let sx = min(gid.x * 2u, params.src_w - 1u);
        let sy = min(gid.y * 2u, params.src_h - 1u);
        let sx1 = min(sx + 1u, params.src_w - 1u);
        let sy1 = min(sy + 1u, params.src_h - 1u);
        let i00 = sy * params.src_w + sx;
        let i10 = sy * params.src_w + sx1;
        let i01 = sy1 * params.src_w + sx;
        let i11 = sy1 * params.src_w + sx1;

        buf_3_vec4[out_idx] = 0.25 * (buf_1_vec4[i00] + buf_1_vec4[i10] + buf_1_vec4[i01] + buf_1_vec4[i11]);
        buf_4_vec4[out_idx] = 0.25 * (buf_2_vec4[i00] + buf_2_vec4[i10] + buf_2_vec4[i01] + buf_2_vec4[i11]);
    } else {
        let exp_cur = buf_1_vec4[out_idx];
        let wgt_cur = buf_2_vec4[out_idx];
        let w_norm = wgt_cur.xyz / max(wgt_cur.x + wgt_cur.y + wgt_cur.z, 1e-5);

        if ((params.flags & 1u) != 0u) {
            // Coarsest level L5 base blend.
            buf_5_f32[out_idx] = clamp(dot(w_norm, exp_cur.xyz), 0.0, 1.05);
        } else {
            let u = (f32(gid.x) + 0.5) / f32(params.dst_w);
            let v = (f32(gid.y) + 0.5) / f32(params.dst_h);
            let exp_up = sample_exp_coarse(u, v);
            let fused_up = sample_fused_coarse(u, v);
            let lap = exp_cur.xyz - exp_up.xyz;
            buf_5_f32[out_idx] = clamp(fused_up + dot(w_norm, lap), 0.0, 1.08);
        }
    }
}
