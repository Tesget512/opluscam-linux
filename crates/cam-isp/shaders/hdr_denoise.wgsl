// Adreno 730 Multi-Scale À-Trous Edge-Preserving Anscombe YCoCg Wavelet Denoise (`hdr_denoise.wgsl`).
//
// Dispatched 3 times in ping-pong fashion (`step = 1, 2, 4` -> effective 17x17 receptive field!)
// on the packed RGBA16F linear HDR image produced by `hdr_demosaic_rgb.wgsl`:
//   - Pass 1 (`step = 1`): eliminates fine 1-2px shot/read grain & residual Bayer noise.
//   - Pass 2 (`step = 2`): suppresses 3-6px medium grain & chroma speckles.
//   - Pass 3 (`step = 4`): wipes out 8-16px high-ISO green/purple shadow chroma blotches
//     while preserving razor-sharp luma edges (text, fabric, architecture).
//
// Turnip-safe WGSL: zero local arrays or dynamic indexing; uses pure nested constant loops.

struct DenoiseUniforms {
    width: u32,
    height: u32,
    step_px: u32,
    _pad0: u32,
    eff_gain: f32,      // analogue_gain * digital_gain
    luma_nr: f32,       // [0..1]
    chroma_nr: f32,     // [0..1]
    luma_pass_scale: f32,
    chroma_pass_scale: f32,
    _pad1: f32,
    _pad2: f32,
    _pad3: f32,
}

@group(0) @binding(0) var<uniform> params: DenoiseUniforms;
@group(0) @binding(1) var<storage, read> src_hdr: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> _unused: array<f32>;
@group(0) @binding(3) var<storage, read_write> dst_hdr: array<vec2<u32>>;

fn read_hdr(ix: i32, iy: i32) -> vec4<f32> {
    let cx = u32(clamp(ix, 0, i32(params.width) - 1));
    let cy = u32(clamp(iy, 0, i32(params.height) - 1));
    let packed = src_hdr[cy * params.width + cx];
    let rg = unpack2x16float(packed.x);
    let bc = unpack2x16float(packed.y);
    return vec4<f32>(max(rg.x, 0.0), max(rg.y, 0.0), max(bc.x, 0.0), bc.y);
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

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let idx = gid.y * params.width + gid.x;
    let ix = i32(gid.x);
    let iy = i32(gid.y);
    let center4 = read_hdr(ix, iy);
    let conf = max(center4.w, 1.0);

    // Daylight low-ISO fast bypass: keep 100% razor-sharp native sensor texture at ISO 100-220.
    let eff_gain = max(params.eff_gain, 1.0);
    if (eff_gain < 2.2 && params.step_px > 1u) {
        dst_hdr[idx] = src_hdr[idx];
        return;
    }

    let c_yc = rgb_to_sqrt_ycocg(center4.rgb);

    // Physical Anscombe-domain noise std calibrated to IMX766 quad-binned FWC & temporal stack `conf`.
    // Luma uses true 1/sqrt(conf) variance reduction so fine optical texture (wood grain, fabric,
    // hair, wall cracks) stays crisp instead of turning into watercolor; Chroma retains wide
    // multi-scale edge-preserving smoothing to eliminate high-ISO purple/green shadow blotches.
    let eff_capped = min(eff_gain, 128.0);
    let luma_std = 0.0068 * sqrt(eff_capped / conf);
    let chroma_std = 0.0125 * sqrt(eff_capped / sqrt(conf));
    let ghost_boost = select(1.0, 1.45, conf < 1.6);

    let dark_t = 1.0 - smoothstep(0.05, 0.30, c_yc.x);
    let dark_boost_y = 1.0 + 0.30 * dark_t;
    let dark_boost_c = 1.0 + 1.05 * dark_t;

    let luma_nr = clamp(params.luma_nr, 0.0, 1.0);
    let chroma_nr = clamp(params.chroma_nr, 0.0, 1.0);

    let sig_y = max(
        luma_std * (0.45 + 0.85 * luma_nr) * params.luma_pass_scale * ghost_boost * dark_boost_y,
        0.0035
    );
    let inv_sig_y2 = 0.5 / (sig_y * sig_y);

    // Wider edge-stopping chroma sigma wipes out coarse high-ISO color blotches without bleeding across edges.
    let sig_c = max(chroma_std * (1.85 + 3.20 * chroma_nr) * params.chroma_pass_scale * dark_boost_c, 0.020);
    let inv_sig_c2 = 0.5 / (sig_c * sig_c);
    // Chroma similarity term stops color bleeding across hue boundaries of similar luminance.
    let sig_cc = max(sig_c * 1.45, 0.036);
    let inv_sig_cc2 = 0.5 / (sig_cc * sig_cc);

    let do_luma = luma_nr > 0.03 && params.luma_pass_scale > 0.01 && (eff_gain > 2.2 || conf < 1.8);
    let step_i = i32(max(params.step_px, 1u));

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
            // 3x3 Gaussian B3-spline spatial kernel: 0.50 axial, 0.25 diagonal (normalized to center=1.0).
            let sp = select(0.55, 0.32, ox != 0 && oy != 0);
            let nb = read_hdr(ix + ox * step_i, iy + oy * step_i).rgb;
            let n_yc = rgb_to_sqrt_ycocg(nb);

            let dy = n_yc.x - c_yc.x;
            let dy2 = dy * dy;
            let dco = n_yc.y - c_yc.y;
            let dcg = n_yc.z - c_yc.z;
            let dc2 = dco * dco + dcg * dcg;

            let wc = sp * exp(-dy2 * inv_sig_c2 - dc2 * inv_sig_cc2);
            sum_co = sum_co + n_yc.y * wc;
            sum_cg = sum_cg + n_yc.z * wc;
            w_c = w_c + wc;

            if (do_luma) {
                let wy = sp * params.luma_pass_scale * exp(-dy2 * inv_sig_y2);
                sum_y = sum_y + n_yc.x * wy;
                w_y = w_y + wy;
            }
        }
    }

    let y_out = mix(c_yc.x, sum_y / w_y, 0.82);
    let out_rgb = clamp(
        sqrt_ycocg_to_rgb(vec3<f32>(y_out, sum_co / w_c, sum_cg / w_c)),
        vec3<f32>(0.0),
        vec3<f32>(4.5)
    );

    dst_hdr[idx] = vec2<u32>(
        pack2x16float(vec2<f32>(out_rgb.r, out_rgb.g)),
        pack2x16float(vec2<f32>(out_rgb.b, center4.w))
    );
}
