// Pass 2: 150-degree Kannala-Brandt undistortion / digital zoom -> AWB -> 3x3 CCM
// -> filmic tone -> optional 3D LUT -> focus peaking / zebra -> rotation -> RGBA8 output.

struct Pass2Uniforms {
    src_width: u32,
    src_height: u32,
    dst_width: u32,
    dst_height: u32,
    rotation_cw: u32,
    mirror_x: u32,
    undistort_enable: u32,
    flags: u32, // bit0=focus_peaking, bit1=zebra, bit2=enable_lut
    digital_zoom: f32,
    k1: f32,
    k2: f32,
    lut_size: u32,
    wb_gains: vec4<f32>,
    ccm_row0: vec4<f32>,
    ccm_row1: vec4<f32>,
    ccm_row2: vec4<f32>,
}

@group(0) @binding(0) var<uniform> params: Pass2Uniforms;
@group(0) @binding(1) var<storage, read> linear_rgba: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> lut_3d: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> out_rgba8: array<u32>;

fn sample_linear(u: f32, v: f32) -> vec3<f32> {
    let fx = clamp(u, 0.0, 1.0) * f32(params.src_width - 1u);
    let fy = clamp(v, 0.0, 1.0) * f32(params.src_height - 1u);
    let x0 = u32(floor(fx));
    let y0 = u32(floor(fy));
    let x1 = min(x0 + 1u, params.src_width - 1u);
    let y1 = min(y0 + 1u, params.src_height - 1u);
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);

    let c00 = linear_rgba[y0 * params.src_width + x0].rgb;
    let c10 = linear_rgba[y0 * params.src_width + x1].rgb;
    let c01 = linear_rgba[y1 * params.src_width + x0].rgb;
    let c11 = linear_rgba[y1 * params.src_width + x1].rgb;
    return mix(mix(c00, c10, tx), mix(c01, c11, tx), ty);
}

fn filmic_srgb(x: vec3<f32>) -> vec3<f32> {
    let v = max(x, vec3<f32>(0.0));
    let mapped = (v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14);
    return pow(clamp(mapped, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
}

fn sample_lut3d(rgb: vec3<f32>) -> vec3<f32> {
    let sz = params.lut_size;
    if (sz < 2u) {
        return rgb;
    }
    let scale = f32(sz - 1u);
    let p = clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)) * scale;
    let r0 = min(u32(floor(p.r)), sz - 1u);
    let g0 = min(u32(floor(p.g)), sz - 1u);
    let b0 = min(u32(floor(p.b)), sz - 1u);
    let r1 = min(r0 + 1u, sz - 1u);
    let g1 = min(g0 + 1u, sz - 1u);
    let b1 = min(b0 + 1u, sz - 1u);
    let f = p - vec3<f32>(f32(r0), f32(g0), f32(b0));

    let c000 = lut_3d[r0 + sz * (g0 + sz * b0)].rgb;
    let c100 = lut_3d[r1 + sz * (g0 + sz * b0)].rgb;
    let c010 = lut_3d[r0 + sz * (g1 + sz * b0)].rgb;
    let c110 = lut_3d[r1 + sz * (g1 + sz * b0)].rgb;
    let c001 = lut_3d[r0 + sz * (g0 + sz * b1)].rgb;
    let c101 = lut_3d[r1 + sz * (g0 + sz * b1)].rgb;
    let c011 = lut_3d[r0 + sz * (g1 + sz * b1)].rgb;
    let c111 = lut_3d[r1 + sz * (g1 + sz * b1)].rgb;

    let c00 = mix(c000, c100, f.r);
    let c10 = mix(c010, c110, f.r);
    let c01 = mix(c001, c101, f.r);
    let c11 = mix(c011, c111, f.r);
    return mix(mix(c00, c10, f.g), mix(c01, c11, f.g), f.b);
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

    // Inverse-map destination upright coordinates back into sensor UV space.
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
    let uv = centered + vec2<f32>(0.5);

    var rgb = sample_linear(uv.x, uv.y) * params.wb_gains.rgb;
    rgb = vec3<f32>(
        dot(rgb, params.ccm_row0.rgb),
        dot(rgb, params.ccm_row1.rgb),
        dot(rgb, params.ccm_row2.rgb)
    );
    var out_rgb = filmic_srgb(rgb);

    if ((params.flags & 4u) != 0u) {
        out_rgb = sample_lut3d(out_rgb);
    }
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
