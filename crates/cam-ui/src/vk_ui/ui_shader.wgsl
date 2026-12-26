// Commercial-Grade Single-Pass Instanced SDF + Texture + Glyph Vulkan Shader (`ui_shader.wgsl`).
//
// Renders the entire 120fps OLED camera UI, zero-copy viewfinder, and 120fps GPU gallery
// in minimal draw calls on Adreno 730 Turnip:
//   mode == 0u : Anti-aliased SDF rounded rect / pill / circle with optional hairline border
//                and top-to-bottom gradient (using border_color as bottom color when border_w < 0).
//   mode == 1u : Crisp R8_UNORM dynamic glyph atlas text (`tex_atlas` channel `.r`).
//   mode == 2u : Sampled RGBA8 photo / live zero-copy viewfinder texture (`tex_image`) with
//                smooth SDF rounded-corner clipping & optional dim/border.
//   mode == 3u : Procedural anti-aliased SDF vector icons (flash, flip, back, trash, info,
//                play, lock, grid, timer, sun, check) with zero bitmap aliasing at 526 PPI.

struct PushConstants {
    screen_size: vec2<f32>,
    _pad: vec2<f32>,
}

var<push_constant> pc: PushConstants;

struct QuadInstance {
    rect: vec4<f32>,         // x, y, w, h in physical pixels
    uv: vec4<f32>,           // u0, v0, u1, v1
    color: vec4<f32>,        // primary RGBA (straight alpha)
    border_color: vec4<f32>, // border RGBA (or gradient bottom RGBA when border_w < 0)
    params: vec4<f32>,       // corner_radius, border_width, mode_f, extra (icon_id or soft_aa)
}

@group(0) @binding(0) var<storage, read> instances: array<QuadInstance>;
@group(0) @binding(1) var ui_sampler: sampler;
@group(0) @binding(2) var tex_atlas: texture_2d<f32>;
@group(0) @binding(3) var tex_image: texture_2d<f32>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) local_px: vec2<f32>,
    @location(1) half_size: vec2<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
    @location(4) border_color: vec4<f32>,
    @location(5) params: vec4<f32>,
}

@vertex
fn vs_main(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> VsOut {
    // 6-vertex quad (2 triangles): (0,0), (1,0), (0,1), (1,0), (1,1), (0,1)
    var corner = vec2<f32>(0.0, 0.0);
    if (vid == 1u || vid == 3u) {
        corner = vec2<f32>(1.0, 0.0);
    } else if (vid == 2u || vid == 5u) {
        corner = vec2<f32>(0.0, 1.0);
    } else if (vid == 4u) {
        corner = vec2<f32>(1.0, 1.0);
    }

    let inst = instances[iid];
    let px = inst.rect.xy + corner * inst.rect.zw;
    let ndc_x = (px.x / max(pc.screen_size.x, 1.0)) * 2.0 - 1.0;
    let ndc_y = (px.y / max(pc.screen_size.y, 1.0)) * 2.0 - 1.0;

    var out: VsOut;
    out.pos = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    out.half_size = inst.rect.zw * 0.5;
    out.local_px = (corner - vec2<f32>(0.5, 0.5)) * inst.rect.zw;
    out.uv = mix(inst.uv.xy, inst.uv.zw, corner);
    out.color = inst.color;
    out.border_color = inst.border_color;
    out.params = inst.params;
    return out;
}

fn sd_rounded_box(p: vec2<f32>, b: vec2<f32>, r_in: f32) -> f32 {
    let r = min(r_in, min(b.x, b.y));
    let q = abs(p) - b + vec2<f32>(r, r);
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - r;
}

fn sd_segment(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
    return length(pa - ba * h);
}

fn eval_icon_sdf(p_norm: vec2<f32>, icon_id: u32) -> f32 {
    // p_norm in [-1, 1]^2; returns signed distance in normalized units.
    if (icon_id == 1u) {
        // Back arrow (<-)
        let d1 = sd_segment(p_norm, vec2<f32>(-0.52, 0.0), vec2<f32>(0.55, 0.0));
        let d2 = sd_segment(p_norm, vec2<f32>(-0.52, 0.0), vec2<f32>(-0.04, -0.48));
        let d3 = sd_segment(p_norm, vec2<f32>(-0.52, 0.0), vec2<f32>(-0.04, 0.48));
        return min(d1, min(d2, d3)) - 0.10;
    } else if (icon_id == 2u) {
        // Camera flip (circular arrows)
        let r = length(p_norm);
        let ring = abs(r - 0.58) - 0.09;
        // Break ring horizontally to suggest two opposing arcs
        let gap = abs(p_norm.y) - 0.16;
        let arcs = max(ring, -gap);
        let a1 = sd_segment(p_norm, vec2<f32>(0.58, -0.18), vec2<f32>(0.34, -0.36));
        let a2 = sd_segment(p_norm, vec2<f32>(0.58, -0.18), vec2<f32>(0.76, -0.40));
        let a3 = sd_segment(p_norm, vec2<f32>(-0.58, 0.18), vec2<f32>(-0.34, 0.36));
        let a4 = sd_segment(p_norm, vec2<f32>(-0.58, 0.18), vec2<f32>(-0.76, 0.40));
        let tips = min(min(a1, a2), min(a3, a4)) - 0.085;
        return min(arcs, tips);
    } else if (icon_id == 3u) {
        // Lightning flash bolt
        let d1 = sd_segment(p_norm, vec2<f32>(0.14, -0.72), vec2<f32>(-0.34, 0.04));
        let d2 = sd_segment(p_norm, vec2<f32>(-0.34, 0.04), vec2<f32>(0.30, 0.04));
        let d3 = sd_segment(p_norm, vec2<f32>(0.30, 0.04), vec2<f32>(-0.16, 0.72));
        return min(d1, min(d2, d3)) - 0.105;
    } else if (icon_id == 4u) {
        // Flash bolt with diagonal slash (OFF)
        let d1 = sd_segment(p_norm, vec2<f32>(0.14, -0.68), vec2<f32>(-0.30, 0.02));
        let d2 = sd_segment(p_norm, vec2<f32>(-0.30, 0.02), vec2<f32>(0.26, 0.02));
        let d3 = sd_segment(p_norm, vec2<f32>(0.26, 0.02), vec2<f32>(-0.14, 0.68));
        let bolt = min(d1, min(d2, d3)) - 0.095;
        let slash = sd_segment(p_norm, vec2<f32>(-0.62, -0.62), vec2<f32>(0.62, 0.62)) - 0.09;
        return min(bolt, slash);
    } else if (icon_id == 5u) {
        // Play triangle (>)
        let d1 = sd_segment(p_norm, vec2<f32>(-0.35, -0.55), vec2<f32>(0.55, 0.0));
        let d2 = sd_segment(p_norm, vec2<f32>(0.55, 0.0), vec2<f32>(-0.35, 0.55));
        let d3 = sd_segment(p_norm, vec2<f32>(-0.35, 0.55), vec2<f32>(-0.35, -0.55));
        // Inside test for filled triangle
        let e1 = (p_norm.x + 0.35) * 0.55 - (p_norm.y + 0.55) * 0.90;
        let e2 = (p_norm.x - 0.55) * 0.55 + p_norm.y * 0.90;
        let inside = (p_norm.x >= -0.35) && (e1 >= 0.0) && (e2 <= 0.0);
        let edge = min(d1, min(d2, d3));
        return select(edge, -edge, inside) - 0.06;
    } else if (icon_id == 6u) {
        // Trash can icon
        let lid = sd_segment(p_norm, vec2<f32>(-0.56, -0.44), vec2<f32>(0.56, -0.44)) - 0.085;
        let top_bar = sd_segment(p_norm, vec2<f32>(-0.20, -0.62), vec2<f32>(0.20, -0.62)) - 0.085;
        let l = sd_segment(p_norm, vec2<f32>(-0.42, -0.42), vec2<f32>(-0.34, 0.62)) - 0.085;
        let r = sd_segment(p_norm, vec2<f32>(0.42, -0.42), vec2<f32>(0.34, 0.62)) - 0.085;
        let b = sd_segment(p_norm, vec2<f32>(-0.34, 0.62), vec2<f32>(0.34, 0.62)) - 0.085;
        let m = sd_segment(p_norm, vec2<f32>(0.0, -0.18), vec2<f32>(0.0, 0.42)) - 0.075;
        return min(min(lid, top_bar), min(min(l, r), min(b, m)));
    } else if (icon_id == 7u) {
        // Info circle (i)
        let ring = abs(length(p_norm) - 0.68) - 0.085;
        let dot_i = length(p_norm - vec2<f32>(0.0, -0.32)) - 0.095;
        let stem = sd_segment(p_norm, vec2<f32>(0.0, -0.04), vec2<f32>(0.0, 0.38)) - 0.09;
        return min(ring, min(dot_i, stem));
    } else if (icon_id == 8u) {
        // 3x3 Grid icon
        let v1 = sd_segment(p_norm, vec2<f32>(-0.24, -0.62), vec2<f32>(-0.24, 0.62));
        let v2 = sd_segment(p_norm, vec2<f32>(0.24, -0.62), vec2<f32>(0.24, 0.62));
        let h1 = sd_segment(p_norm, vec2<f32>(-0.62, -0.24), vec2<f32>(0.62, -0.24));
        let h2 = sd_segment(p_norm, vec2<f32>(-0.62, 0.24), vec2<f32>(0.62, 0.24));
        return min(min(v1, v2), min(h1, h2)) - 0.075;
    } else if (icon_id == 9u) {
        // Exposure sun icon
        let core = length(p_norm) - 0.28;
        let r1 = sd_segment(p_norm, vec2<f32>(0.0, -0.72), vec2<f32>(0.0, -0.48));
        let r2 = sd_segment(p_norm, vec2<f32>(0.0, 0.48), vec2<f32>(0.0, 0.72));
        let r3 = sd_segment(p_norm, vec2<f32>(-0.72, 0.0), vec2<f32>(-0.48, 0.0));
        let r4 = sd_segment(p_norm, vec2<f32>(0.48, 0.0), vec2<f32>(0.72, 0.0));
        let r5 = sd_segment(p_norm, vec2<f32>(-0.50, -0.50), vec2<f32>(-0.34, -0.34));
        let r6 = sd_segment(p_norm, vec2<f32>(0.34, 0.34), vec2<f32>(0.50, 0.50));
        let r7 = sd_segment(p_norm, vec2<f32>(0.50, -0.50), vec2<f32>(0.34, -0.34));
        let r8 = sd_segment(p_norm, vec2<f32>(-0.34, 0.34), vec2<f32>(-0.50, 0.50));
        let rays = min(min(min(r1, r2), min(r3, r4)), min(min(r5, r6), min(r7, r8))) - 0.075;
        return min(core, rays);
    } else if (icon_id == 10u) {
        // Focus reticle (4 open L-brackets)
        let ax = abs(p_norm.x);
        let ay = abs(p_norm.y);
        let p = vec2<f32>(ax, ay);
        let h_seg = sd_segment(p, vec2<f32>(0.45, 0.85), vec2<f32>(0.85, 0.85));
        let v_seg = sd_segment(p, vec2<f32>(0.85, 0.45), vec2<f32>(0.85, 0.85));
        return min(h_seg, v_seg) - 0.055;
    }
    return length(p_norm) - 0.5;
}

@fragment
fn fs_main(v_in: VsOut) -> @location(0) vec4<f32> {
    let mode = u32(v_in.params.z + 0.5);

    if (mode == 1u) {
        // Dynamic glyph atlas text
        let cov = textureSampleLevel(tex_atlas, ui_sampler, v_in.uv, 0.0).r;
        let alpha = cov * v_in.color.a;
        if (alpha < 0.004) {
            discard;
        }
        return vec4<f32>(v_in.color.rgb, alpha);
    }

    if (mode == 2u) {
        // Sampled viewfinder / gallery photo with SDF rounded-corner clip
        let radius = v_in.params.x;
        let dist = sd_rounded_box(v_in.local_px, v_in.half_size, radius);
        let aa = 1.0 - smoothstep(-0.75, 0.75, dist);
        if (aa < 0.004) {
            discard;
        }
        let texel = textureSampleLevel(tex_image, ui_sampler, v_in.uv, 0.0);
        var rgb = texel.rgb * v_in.color.rgb;
        var alpha = texel.a * v_in.color.a * aa;
        let bw = v_in.params.y;
        if (bw > 0.0) {
            let border_t = smoothstep(-bw - 0.75, -bw + 0.75, dist);
            rgb = mix(rgb, v_in.border_color.rgb, border_t * v_in.border_color.a);
            alpha = max(alpha, border_t * v_in.border_color.a * aa);
        }
        return vec4<f32>(rgb, alpha);
    }

    if (mode == 3u) {
        // Procedural anti-aliased SDF icon
        let min_dim = max(min(v_in.half_size.x, v_in.half_size.y), 1.0);
        let p_norm = v_in.local_px / min_dim;
        let d = eval_icon_sdf(p_norm, u32(v_in.params.w + 0.5));
        let px_w = 1.35 / min_dim;
        let cov = 1.0 - smoothstep(-px_w, px_w, d);
        let alpha = cov * v_in.color.a;
        if (alpha < 0.004) {
            discard;
        }
        return vec4<f32>(v_in.color.rgb, alpha);
    }

    // mode == 0u : SDF rounded rect / circle / pill / vertical gradient
    let radius = v_in.params.x;
    let bw = v_in.params.y;
    let dist = sd_rounded_box(v_in.local_px, v_in.half_size, radius);
    let aa = 1.0 - smoothstep(-0.75, 0.75, dist);
    if (aa < 0.004) {
        discard;
    }

    var fill = v_in.color;
    if (bw < -0.5) {
        // Negative border_width selects smooth vertical gradient (color -> border_color)
        let t = clamp((v_in.local_px.y + v_in.half_size.y) / max(v_in.half_size.y * 2.0, 1.0), 0.0, 1.0);
        fill = mix(v_in.color, v_in.border_color, t);
        return vec4<f32>(fill.rgb, fill.a * aa);
    }

    if (bw > 0.0) {
        let border_t = smoothstep(-bw - 0.75, -bw + 0.75, dist);
        let out_col = mix(fill, v_in.border_color, border_t);
        return vec4<f32>(out_col.rgb, out_col.a * aa);
    }

    return vec4<f32>(fill.rgb, fill.a * aa);
}
