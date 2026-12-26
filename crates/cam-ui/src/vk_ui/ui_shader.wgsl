// Commercial-Grade Single-Pass Instanced SDF + Texture + Glyph Vulkan Shader (`ui_shader.wgsl`).
//
// Renders the entire 120fps OLED camera UI, zero-copy viewfinder, and 120fps GPU gallery
// in minimal draw calls on Adreno 730 Turnip:
//   mode == 0u : Anti-aliased SDF rounded rect / pill / circle with optional hairline border,
//                vertical gradient (border_w in (-1.5, -0.5)), or horizontal gradient (border_w <= -1.5).
//   mode == 1u : Crisp R8_UNORM dynamic glyph atlas text (`tex_atlas` channel `.r`).
//   mode == 2u : Sampled RGBA8 photo / live zero-copy viewfinder texture (`tex_image`) with
//                smooth SDF rounded-corner clipping & optional dim/border.
//   mode == 3u : Procedural anti-aliased SDF vector icons (1..=13: back chevron, camera flip,
//                flash on, flash off with cutout slash, play, trash, info, 3x3 grid frame,
//                exposure sun, rangefinder focus reticle, stopwatch timer, telemetry sliders,
//                empty gallery frame) with zero bitmap aliasing at 526 PPI.
//   mode == 4u : Smooth Gaussian-like SDF soft drop shadow / ambient elevation glow.
//   mode == 5u : Flagship frosted glassmorphism pill / circle with subtle top sheen & specular rim.

struct PushConstants {
    screen_size: vec2<f32>,
    _pad: vec2<f32>,
}

var<push_constant> pc: PushConstants;

struct QuadInstance {
    rect: vec4<f32>,         // x, y, w, h in physical pixels
    uv: vec4<f32>,           // u0, v0, u1, v1
    color: vec4<f32>,        // primary RGBA (straight alpha)
    border_color: vec4<f32>, // border RGBA (or gradient end RGBA when border_w < 0)
    params: vec4<f32>,       // corner_radius, border_width / blur, mode_f, extra (icon_id)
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

fn sd_triangle(p: vec2<f32>, p0: vec2<f32>, p1: vec2<f32>, p2: vec2<f32>) -> f32 {
    let e0 = p1 - p0;
    let e1 = p2 - p1;
    let e2 = p0 - p2;
    let v0 = p - p0;
    let v1 = p - p1;
    let v2 = p - p2;
    let pq0 = v0 - e0 * clamp(dot(v0, e0) / max(dot(e0, e0), 1e-6), 0.0, 1.0);
    let pq1 = v1 - e1 * clamp(dot(v1, e1) / max(dot(e1, e1), 1e-6), 0.0, 1.0);
    let pq2 = v2 - e2 * clamp(dot(v2, e2) / max(dot(e2, e2), 1e-6), 0.0, 1.0);
    let s = sign(e0.x * e2.y - e0.y * e2.x);
    let d0 = vec2<f32>(dot(pq0, pq0), s * (v0.x * e0.y - v0.y * e0.x));
    let d1 = vec2<f32>(dot(pq1, pq1), s * (v1.x * e1.y - v1.y * e1.x));
    let d2 = vec2<f32>(dot(pq2, pq2), s * (v2.x * e2.y - v2.y * e2.x));
    let d = min(min(d0, d1), d2);
    return -sqrt(d.x) * sign(d.y);
}

fn eval_icon_sdf(p_norm: vec2<f32>, icon_id: u32) -> f32 {
    // p_norm in [-1, 1]^2; returns signed distance in normalized units.
    if (icon_id == 1u) {
        // Sleek optical Back chevron (<)
        let d1 = sd_segment(p_norm, vec2<f32>(-0.24, 0.0), vec2<f32>(0.24, -0.48));
        let d2 = sd_segment(p_norm, vec2<f32>(-0.24, 0.0), vec2<f32>(0.24, 0.48));
        return min(d1, d2) - 0.082;
    } else if (icon_id == 2u) {
        // Refined Camera Flip (opposing circular arcs + delicate chevron arrowheads)
        let r = length(p_norm);
        let ring = abs(r - 0.56) - 0.068;
        let arcs = max(ring, 0.19 - abs(p_norm.y));
        let a1 = sd_segment(p_norm, vec2<f32>(0.53, -0.19), vec2<f32>(0.29, -0.22));
        let a2 = sd_segment(p_norm, vec2<f32>(0.53, -0.19), vec2<f32>(0.57, -0.43));
        let a3 = sd_segment(p_norm, vec2<f32>(-0.53, 0.19), vec2<f32>(-0.29, 0.22));
        let a4 = sd_segment(p_norm, vec2<f32>(-0.53, 0.19), vec2<f32>(-0.57, 0.43));
        let tips = min(min(a1, a2), min(a3, a4)) - 0.064;
        return min(arcs, tips);
    } else if (icon_id == 3u) {
        // Sculpted tapered lightning flash bolt (ON / Auto / Torch)
        let t1 = sd_triangle(
            p_norm,
            vec2<f32>(0.14, -0.76),
            vec2<f32>(-0.44, 0.06),
            vec2<f32>(0.05, 0.06),
        );
        let t2 = sd_triangle(
            p_norm,
            vec2<f32>(-0.05, -0.06),
            vec2<f32>(0.44, -0.06),
            vec2<f32>(-0.14, 0.76),
        );
        return min(t1, t2) - 0.024;
    } else if (icon_id == 4u) {
        // Sculpted flash bolt with clean negative-space cutout + crisp diagonal slash (OFF)
        let t1 = sd_triangle(
            p_norm,
            vec2<f32>(0.14, -0.74),
            vec2<f32>(-0.42, 0.06),
            vec2<f32>(0.05, 0.06),
        );
        let t2 = sd_triangle(
            p_norm,
            vec2<f32>(-0.05, -0.06),
            vec2<f32>(0.42, -0.06),
            vec2<f32>(-0.14, 0.74),
        );
        let bolt = min(t1, t2) - 0.022;
        let slash_seg = sd_segment(p_norm, vec2<f32>(-0.64, -0.64), vec2<f32>(0.64, 0.64));
        let bolt_cut = max(bolt, -(slash_seg - 0.165));
        let slash = slash_seg - 0.062;
        return min(bolt_cut, slash);
    } else if (icon_id == 5u) {
        // Rounded equilateral Play triangle (>)
        return sd_triangle(
            p_norm,
            vec2<f32>(-0.34, -0.52),
            vec2<f32>(0.56, 0.0),
            vec2<f32>(-0.34, 0.52),
        ) - 0.072;
    } else if (icon_id == 6u) {
        // Minimalist refined Trash can icon
        let lid = sd_segment(p_norm, vec2<f32>(-0.54, -0.42), vec2<f32>(0.54, -0.42)) - 0.064;
        let top_bar = sd_segment(p_norm, vec2<f32>(-0.18, -0.60), vec2<f32>(0.18, -0.60)) - 0.062;
        let h_l = sd_segment(p_norm, vec2<f32>(-0.18, -0.60), vec2<f32>(-0.22, -0.42)) - 0.056;
        let h_r = sd_segment(p_norm, vec2<f32>(0.18, -0.60), vec2<f32>(0.22, -0.42)) - 0.056;
        let l = sd_segment(p_norm, vec2<f32>(-0.40, -0.40), vec2<f32>(-0.32, 0.60)) - 0.062;
        let r = sd_segment(p_norm, vec2<f32>(0.40, -0.40), vec2<f32>(0.32, 0.60)) - 0.062;
        let b = sd_segment(p_norm, vec2<f32>(-0.32, 0.60), vec2<f32>(0.32, 0.60)) - 0.062;
        let m1 = sd_segment(p_norm, vec2<f32>(-0.13, -0.16), vec2<f32>(-0.11, 0.38)) - 0.052;
        let m2 = sd_segment(p_norm, vec2<f32>(0.13, -0.16), vec2<f32>(0.11, 0.38)) - 0.052;
        let head = min(min(lid, top_bar), min(h_l, h_r));
        let body = min(min(l, r), min(b, min(m1, m2)));
        return min(head, body);
    } else if (icon_id == 7u) {
        // Balanced thin-stroke Info circle (i)
        let ring = abs(length(p_norm) - 0.68) - 0.064;
        let dot_i = length(p_norm - vec2<f32>(0.0, -0.32)) - 0.078;
        let stem = sd_segment(p_norm, vec2<f32>(0.0, -0.06), vec2<f32>(0.0, 0.38)) - 0.066;
        return min(ring, min(dot_i, stem));
    } else if (icon_id == 8u) {
        // Framed 3x3 Viewfinder Composition Grid (crisp camera frame, not a # hashtag)
        let frame = abs(sd_rounded_box(p_norm, vec2<f32>(0.64, 0.64), 0.14)) - 0.056;
        let v1 = sd_segment(p_norm, vec2<f32>(-0.21, -0.60), vec2<f32>(-0.21, 0.60)) - 0.044;
        let v2 = sd_segment(p_norm, vec2<f32>(0.21, -0.60), vec2<f32>(0.21, 0.60)) - 0.044;
        let h1 = sd_segment(p_norm, vec2<f32>(-0.60, -0.21), vec2<f32>(0.60, -0.21)) - 0.044;
        let h2 = sd_segment(p_norm, vec2<f32>(-0.60, 0.21), vec2<f32>(0.60, 0.21)) - 0.044;
        return min(frame, min(min(v1, v2), min(h1, h2)));
    } else if (icon_id == 9u) {
        // Precision Exposure Sun icon
        let core = length(p_norm) - 0.25;
        let r1 = sd_segment(p_norm, vec2<f32>(0.0, -0.68), vec2<f32>(0.0, -0.46));
        let r2 = sd_segment(p_norm, vec2<f32>(0.0, 0.46), vec2<f32>(0.0, 0.68));
        let r3 = sd_segment(p_norm, vec2<f32>(-0.68, 0.0), vec2<f32>(-0.46, 0.0));
        let r4 = sd_segment(p_norm, vec2<f32>(0.46, 0.0), vec2<f32>(0.68, 0.0));
        let r5 = sd_segment(p_norm, vec2<f32>(-0.48, -0.48), vec2<f32>(-0.33, -0.33));
        let r6 = sd_segment(p_norm, vec2<f32>(0.33, 0.33), vec2<f32>(0.48, 0.48));
        let r7 = sd_segment(p_norm, vec2<f32>(0.48, -0.48), vec2<f32>(0.33, -0.33));
        let r8 = sd_segment(p_norm, vec2<f32>(-0.33, 0.33), vec2<f32>(-0.48, 0.48));
        let rays = min(min(min(r1, r2), min(r3, r4)), min(min(r5, r6), min(r7, r8))) - 0.056;
        return min(core, rays);
    } else if (icon_id == 10u) {
        // Hasselblad / Leica optical rangefinder focus reticle (4 thin L-brackets + side ticks)
        let p = vec2<f32>(abs(p_norm.x), abs(p_norm.y));
        let h_seg = sd_segment(p, vec2<f32>(0.54, 0.88), vec2<f32>(0.88, 0.88));
        let v_seg = sd_segment(p, vec2<f32>(0.88, 0.54), vec2<f32>(0.88, 0.88));
        let t_top = sd_segment(p, vec2<f32>(0.0, 0.78), vec2<f32>(0.0, 0.88));
        let t_side = sd_segment(p, vec2<f32>(0.78, 0.0), vec2<f32>(0.88, 0.0));
        let brackets = min(h_seg, v_seg) - 0.036;
        let ticks = min(t_top, t_side) - 0.030;
        return min(brackets, ticks);
    } else if (icon_id == 11u) {
        // Stopwatch Timer icon
        let dial_c = p_norm - vec2<f32>(0.0, 0.12);
        let ring = abs(length(dial_c) - 0.54) - 0.062;
        let crown = sd_segment(p_norm, vec2<f32>(-0.18, -0.64), vec2<f32>(0.18, -0.64)) - 0.058;
        let stem = sd_segment(p_norm, vec2<f32>(0.0, -0.64), vec2<f32>(0.0, -0.44)) - 0.054;
        let hand = sd_segment(dial_c, vec2<f32>(0.0, 0.0), vec2<f32>(0.24, -0.24)) - 0.058;
        let hub = length(dial_c) - 0.072;
        return min(min(ring, min(crown, stem)), min(hand, hub));
    } else if (icon_id == 12u) {
        // Minimalist Telemetry / Sliders icon (replaces raw "HUD" text pill)
        let l1 = sd_segment(p_norm, vec2<f32>(-0.60, -0.42), vec2<f32>(0.60, -0.42)) - 0.048;
        let l2 = sd_segment(p_norm, vec2<f32>(-0.60, 0.0), vec2<f32>(0.60, 0.0)) - 0.048;
        let l3 = sd_segment(p_norm, vec2<f32>(-0.60, 0.42), vec2<f32>(0.60, 0.42)) - 0.048;
        let k1 = length(p_norm - vec2<f32>(-0.20, -0.42)) - 0.125;
        let k2 = length(p_norm - vec2<f32>(0.24, 0.0)) - 0.125;
        let k3 = length(p_norm - vec2<f32>(-0.06, 0.42)) - 0.125;
        let tracks = min(l1, min(l2, l3));
        let knobs = min(k1, min(k2, k3));
        return min(tracks, knobs);
    } else if (icon_id == 13u) {
        // Minimalist Empty Gallery Photo Frame icon
        let frame = abs(sd_rounded_box(p_norm, vec2<f32>(0.64, 0.54), 0.14)) - 0.056;
        let m1 = sd_segment(p_norm, vec2<f32>(-0.50, 0.40), vec2<f32>(-0.10, -0.02)) - 0.052;
        let m2 = sd_segment(p_norm, vec2<f32>(-0.10, -0.02), vec2<f32>(0.14, 0.22)) - 0.052;
        let m3 = sd_segment(p_norm, vec2<f32>(0.14, 0.22), vec2<f32>(0.34, 0.04)) - 0.052;
        let m4 = sd_segment(p_norm, vec2<f32>(0.34, 0.04), vec2<f32>(0.52, 0.34)) - 0.052;
        let sun = length(p_norm - vec2<f32>(0.26, -0.22)) - 0.088;
        return min(frame, min(min(m1, m2), min(min(m3, m4), sun)));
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
        let px_w = 1.25 / min_dim;
        let cov = 1.0 - smoothstep(-px_w, px_w, d);
        let alpha = cov * v_in.color.a;
        if (alpha < 0.004) {
            discard;
        }
        return vec4<f32>(v_in.color.rgb, alpha);
    }

    if (mode == 4u) {
        // Smooth SDF soft drop shadow / ambient glow (quad pre-expanded by 1.5 * blur)
        let blur = max(v_in.params.y, 1.0);
        let inner_half = max(v_in.half_size - vec2<f32>(blur * 1.5), vec2<f32>(1.0));
        let dist = sd_rounded_box(v_in.local_px, inner_half, v_in.params.x);
        let s = 1.0 - smoothstep(-blur * 0.25, blur * 1.45, dist);
        let alpha = s * s * v_in.color.a;
        if (alpha < 0.004) {
            discard;
        }
        return vec4<f32>(v_in.color.rgb, alpha);
    }

    if (mode == 5u) {
        // Flagship frosted glassmorphism pill / circle with top sheen & directional specular rim
        let radius = v_in.params.x;
        let bw = max(v_in.params.y, 0.0);
        let dist = sd_rounded_box(v_in.local_px, v_in.half_size, radius);
        let aa = 1.0 - smoothstep(-0.75, 0.75, dist);
        if (aa < 0.004) {
            discard;
        }
        let y_norm = clamp(
            (v_in.local_px.y + v_in.half_size.y) / max(v_in.half_size.y * 2.0, 1.0),
            0.0,
            1.0,
        );
        let top_sheen = (1.0 - y_norm) * (1.0 - y_norm) * 0.055;
        var out_col = vec4<f32>(
            min(v_in.color.rgb + vec3<f32>(top_sheen), vec3<f32>(1.0)),
            v_in.color.a,
        );
        if (bw > 0.0) {
            let border_t = smoothstep(-bw - 0.75, -bw + 0.75, dist);
            let rim_boost = mix(1.38, 0.64, y_norm);
            let rim_a = clamp(v_in.border_color.a * rim_boost, 0.0, 1.0);
            let blend = border_t * rim_a;
            let rgb = mix(out_col.rgb, v_in.border_color.rgb, blend);
            let a = out_col.a + (1.0 - out_col.a) * blend;
            out_col = vec4<f32>(rgb, a);
        }
        return vec4<f32>(out_col.rgb, out_col.a * aa);
    }

    // mode == 0u : SDF rounded rect / circle / pill / vertical or horizontal gradient
    let radius = v_in.params.x;
    let bw = v_in.params.y;
    let dist = sd_rounded_box(v_in.local_px, v_in.half_size, radius);
    let aa = 1.0 - smoothstep(-0.75, 0.75, dist);
    if (aa < 0.004) {
        discard;
    }

    var fill = v_in.color;
    if (bw <= -1.5) {
        // Horizontal gradient (left color -> right border_color)
        let t = clamp(
            (v_in.local_px.x + v_in.half_size.x) / max(v_in.half_size.x * 2.0, 1.0),
            0.0,
            1.0,
        );
        fill = mix(v_in.color, v_in.border_color, t);
        return vec4<f32>(fill.rgb, fill.a * aa);
    }
    if (bw < -0.5) {
        // Vertical gradient (top color -> bottom border_color)
        let t = clamp(
            (v_in.local_px.y + v_in.half_size.y) / max(v_in.half_size.y * 2.0, 1.0),
            0.0,
            1.0,
        );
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
