use crate::{align_up, IspConfig, IspError, IspOutput, Nv12Frame};
use cam_core::{
    lift_digital, reconstruct_clipped_rgb, BayerOrder, FrameStats, RawFrame, ToneCurveLut,
};

/// Computes upright preview dimensions scaled to fit within `max_edge`, aligned
/// to `(width_align, height_align)` (e.g. `(128, 32)` for Qualcomm Iris VPU20).
pub fn preview_dimensions_aligned(
    src_w: u32,
    src_h: u32,
    rotation_cw: u32,
    max_edge: u32,
    width_align: u32,
    height_align: u32,
) -> (u32, u32) {
    let wa = width_align.max(2);
    let ha = height_align.max(2);
    let rot = rotation_cw % 360;
    let (up_w, up_h) = if rot == 90 || rot == 270 {
        (src_h, src_w)
    } else {
        (src_w, src_h)
    };
    let max_dim = up_w.max(up_h).max(1);
    let cap = max_edge.max(wa.max(ha));
    let (dw, dh) = if max_dim <= cap {
        (up_w, up_h)
    } else {
        let scale = cap as f64 / max_dim as f64;
        (
            ((up_w as f64 * scale).round() as u32).max(wa),
            ((up_h as f64 * scale).round() as u32).max(ha),
        )
    };
    let aw = ((dw / wa) * wa).max(wa);
    let ah = ((dh / ha) * ha).max(ha);
    (aw, ah)
}

/// Computes upright even preview dimensions scaled to fit within `max_edge`.
pub fn preview_dimensions(src_w: u32, src_h: u32, rotation_cw: u32, max_edge: u32) -> (u32, u32) {
    preview_dimensions_aligned(src_w, src_h, rotation_cw, max_edge, 2, 2)
}

#[inline]
fn read_raw10_packed(raw: &RawFrame, x: usize, y: usize, black: f32, inv_span: f32) -> f32 {
    let cx = x.min(raw.width as usize - 1);
    let cy = y.min(raw.height as usize - 1);
    let group = cx >> 2;
    let lane = cx & 3;
    let base = cy * raw.stride + group * 5;
    if base + 4 >= raw.data.len() {
        return 0.0;
    }
    let msb = raw.data[base + lane] as u32;
    let lsb = ((raw.data[base + 4] as u32) >> (lane * 2)) & 3;
    let dn = ((msb << 2) | lsb) as f32;
    ((dn - black) * inv_span).max(0.0)
}

/// Fast single-pass downscaled CPU preview matching `preview_fast.wgsl`.
/// Directly samples packed MIPI RAW10 at upright preview resolution without
/// allocating a full-resolution linear RGB buffer.
pub fn process_preview(
    raw: &RawFrame,
    cfg: &IspConfig,
    max_edge: u32,
) -> Result<IspOutput, IspError> {
    let (dst_w_u32, dst_h_u32) =
        preview_dimensions(raw.width, raw.height, cfg.rotation_cw, max_edge);
    process_preview_exact(raw, cfg, dst_w_u32, dst_h_u32)
}

/// Fast single-pass CPU preview at explicit `(dst_w_u32, dst_h_u32)` dimensions.
pub fn process_preview_exact(
    raw: &RawFrame,
    cfg: &IspConfig,
    dst_w_u32: u32,
    dst_h_u32: u32,
) -> Result<IspOutput, IspError> {
    let dst_w = dst_w_u32 as usize;
    let dst_h = dst_h_u32 as usize;
    let src_w = raw.width as usize;
    let src_h = raw.height as usize;
    let rot = cfg.rotation_cw % 360;
    let zoom = cfg.digital_zoom.max(1.0);
    let black = raw.black_level as f32;
    let inv_span = 1.0 / (raw.white_level.saturating_sub(raw.black_level).max(1) as f32);

    let mut rgba8 = vec![0u8; dst_w * dst_h * 4];
    let mut stats = FrameStats::default();
    let mut sum_r = 0.0_f64;
    let mut sum_g = 0.0_f64;
    let mut sum_b = 0.0_f64;
    let mut clipped = 0u64;
    let mut samples = 0u64;
    let mut sharpness_sum = 0.0_f64;
    let mut sharpness_count = 0u64;

    let (up_w, up_h) = if rot == 90 || rot == 270 {
        (src_h as f32, src_w as f32)
    } else {
        (src_w as f32, src_h as f32)
    };
    let src_aspect = up_w / up_h.max(1.0);
    let dst_aspect = dst_w as f32 / (dst_h.max(1) as f32);
    let (crop_x, crop_y) = if dst_aspect > src_aspect * 1.001 {
        (1.0_f32, src_aspect / dst_aspect)
    } else if dst_aspect < src_aspect * 0.999 {
        (dst_aspect / src_aspect, 1.0_f32)
    } else {
        (1.0_f32, 1.0_f32)
    };

    let tone_lut = if cfg.is_video_pipeline {
        ToneCurveLut::video()
    } else {
        ToneCurveLut::photo()
    };
    let digital = cfg.digital_gain.clamp(1.0, 8.0);
    let white_lvl = raw.white_level as f32;
    let knee_norm = ((white_lvl - 120.0 - black) * inv_span).max(0.5);

    for dy in 0..dst_h {
        let dv_orig = (dy as f32 + 0.5) / dst_h as f32;
        let dv = 0.5 + (dv_orig - 0.5) * crop_y;
        for dx in 0..dst_w {
            let du_orig = (dx as f32 + 0.5) / dst_w as f32;
            let mut du = 0.5 + (du_orig - 0.5) * crop_x;
            if cfg.mirror_x {
                du = 1.0 - du;
            }
            let (su, sv) = match rot {
                90 => (dv, 1.0 - du),
                180 => (1.0 - du, 1.0 - dv),
                270 => (1.0 - dv, du),
                _ => (du, dv),
            };
            let mut fisheye_mask = 1.0_f32;
            let (u_raw, v_raw) = if let Some(dist) = &cfg.undistort {
                let cal_w = dist.calib_width.max(1.0);
                let cal_h = dist.calib_height.max(1.0);
                let f_rect = dist.rectilinear_focal_px.max(100.0);
                let x_rect = ((su - 0.5) / zoom) * cal_w;
                let y_rect = ((sv - 0.5) / zoom) * cal_h;
                let r_rect = x_rect.hypot(y_rect);
                let theta = r_rect.atan2(f_rect);
                let t2 = theta * theta;
                let theta_d = theta * (1.0 + dist.k1 * t2 + dist.k2 * t2 * t2);
                let scale = if r_rect > 1e-4 {
                    theta_d / r_rect
                } else {
                    1.0 / f_rect
                };
                (
                    (dist.cx + x_rect * scale * dist.fx) / cal_w,
                    (dist.cy + y_rect * scale * dist.fy) / cal_h,
                )
            } else {
                if cfg.circular_fisheye_mask {
                    let aspect_v = dst_h as f32 / (dst_w.max(1) as f32);
                    let radial = (du_orig - 0.5).hypot((dv_orig - 0.5) * aspect_v);
                    let limit = (0.47_f32).min(0.47 * aspect_v);
                    let t = ((radial - (limit - 0.012)) / 0.018).clamp(0.0, 1.0);
                    fisheye_mask = 1.0 - t * t * (3.0 - 2.0 * t);
                }
                ((su - 0.5) / zoom + 0.5, (sv - 0.5) / zoom + 0.5)
            };
            let in_bounds = (0.0..=1.0).contains(&u_raw) && (0.0..=1.0).contains(&v_raw);
            let u = u_raw.clamp(0.0, 1.0);
            let v = v_raw.clamp(0.0, 1.0);
            let (sx, sy, p00, p10, p01, p11) = if cfg.is_quad_bayer && src_w >= 4 && src_h >= 4 {
                let qx = ((u * src_w.saturating_sub(1) as f32) as usize)
                    .min(src_w.saturating_sub(4))
                    & !3;
                let qy = ((v * src_h.saturating_sub(1) as f32) as usize)
                    .min(src_h.saturating_sub(4))
                    & !3;
                let b00 = 0.5
                    * (read_raw10_packed(raw, qx, qy, black, inv_span)
                        + read_raw10_packed(raw, qx + 1, qy + 1, black, inv_span));
                let b10 = 0.5
                    * (read_raw10_packed(raw, qx + 2, qy, black, inv_span)
                        + read_raw10_packed(raw, qx + 3, qy + 1, black, inv_span));
                let b01 = 0.5
                    * (read_raw10_packed(raw, qx, qy + 2, black, inv_span)
                        + read_raw10_packed(raw, qx + 1, qy + 3, black, inv_span));
                let b11 = 0.5
                    * (read_raw10_packed(raw, qx + 2, qy + 2, black, inv_span)
                        + read_raw10_packed(raw, qx + 3, qy + 3, black, inv_span));
                (qx, qy, b00, b10, b01, b11)
            } else {
                let bx = ((u * src_w.saturating_sub(1) as f32) as usize)
                    .min(src_w.saturating_sub(2))
                    & !1;
                let by = ((v * src_h.saturating_sub(1) as f32) as usize)
                    .min(src_h.saturating_sub(2))
                    & !1;
                (
                    bx,
                    by,
                    read_raw10_packed(raw, bx, by, black, inv_span),
                    read_raw10_packed(raw, bx + 1, by, black, inv_span),
                    read_raw10_packed(raw, bx, by + 1, black, inv_span),
                    read_raw10_packed(raw, bx + 1, by + 1, black, inv_span),
                )
            };
            let mut linear_rgb = if in_bounds {
                let mut rgb = match raw.bayer {
                    BayerOrder::Rggb => [p00, 0.5 * (p10 + p01), p11],
                    BayerOrder::Grbg => [p10, 0.5 * (p00 + p11), p01],
                    BayerOrder::Gbrg => [p01, 0.5 * (p00 + p11), p10],
                    BayerOrder::Bggr => [p11, 0.5 * (p10 + p01), p00],
                };
                let lsc = cfg.lsc.sample(u, v, cfg.lsc_attenuation);
                rgb[0] *= lsc[0];
                rgb[1] *= lsc[1];
                rgb[2] *= lsc[2];
                rgb
            } else {
                [0.0, 0.0, 0.0]
            };
            let _ = &mut linear_rgb;

            if (dx & 3) == 0 && (dy & 3) == 0 {
                let luma =
                    (0.2126 * linear_rgb[0] + 0.7152 * linear_rgb[1] + 0.0722 * linear_rgb[2])
                        .clamp(0.0, 1.0);
                let bin = ((luma * 255.0).round() as usize).min(255);
                stats.histogram[bin] = stats.histogram[bin].saturating_add(1);
                sum_r += linear_rgb[0] as f64;
                sum_g += linear_rgb[1] as f64;
                sum_b += linear_rgb[2] as f64;
                if linear_rgb[0].max(linear_rgb[1]).max(linear_rgb[2]) > 0.98 {
                    clipped += 1;
                }
                samples += 1;
                if (du_orig - cfg.focus_roi.0).abs() < 0.18
                    && (dv_orig - cfg.focus_roi.1).abs() < 0.18
                {
                    let gx =
                        (read_raw10_packed(raw, sx + 2, sy, black, inv_span) - p00).abs() as f64;
                    let gy =
                        (read_raw10_packed(raw, sx, sy + 2, black, inv_span) - p00).abs() as f64;
                    sharpness_sum += gx + gy;
                    sharpness_count += 1;
                }
            }

            let wb_pre = [
                linear_rgb[0] * cfg.wb_gains.r,
                linear_rgb[1] * cfg.wb_gains.g,
                linear_rgb[2] * cfg.wb_gains.b,
            ];
            let mut wb = [
                lift_digital(wb_pre[0], digital),
                lift_digital(wb_pre[1], digital),
                lift_digital(wb_pre[2], digital),
            ];
            let brightest = p00.max(p10).max(p01).max(p11);
            if brightest > knee_norm && in_bounds {
                let clipping =
                    ((brightest - knee_norm) / (1.0 - knee_norm).max(0.05)).clamp(0.0, 1.0);
                wb = reconstruct_clipped_rgb(
                    wb,
                    [
                        p00 >= knee_norm,
                        p10 >= knee_norm || p01 >= knee_norm,
                        p11 >= knee_norm,
                    ],
                    clipping,
                );
            }
            let mut ccm_rgb = [0.0_f32; 3];
            for row in 0..3 {
                ccm_rgb[row] =
                    wb[0] * cfg.ccm[row][0] + wb[1] * cfg.ccm[row][1] + wb[2] * cfg.ccm[row][2];
            }
            let mapped = tone_lut.map_rgb(ccm_rgb);
            let mut srgb = [
                (mapped[0] as f32 / 255.0) * fisheye_mask,
                (mapped[1] as f32 / 255.0) * fisheye_mask,
                (mapped[2] as f32 / 255.0) * fisheye_mask,
            ];
            if let Some(lut) = &cfg.lut_3d {
                srgb = lut.sample(srgb);
            }
            if cfg.zebra_highlights {
                let luma = 0.2126 * srgb[0] + 0.7152 * srgb[1] + 0.0722 * srgb[2];
                if luma > 0.96 && (((dx + dy) >> 2) & 1) == 0 {
                    srgb = [1.0, 0.2, 0.2];
                }
            }
            let base = (dy * dst_w + dx) * 4;
            rgba8[base] = (srgb[0].clamp(0.0, 1.0) * 255.0).round() as u8;
            rgba8[base + 1] = (srgb[1].clamp(0.0, 1.0) * 255.0).round() as u8;
            rgba8[base + 2] = (srgb[2].clamp(0.0, 1.0) * 255.0).round() as u8;
            rgba8[base + 3] = 255;
        }
    }

    if samples > 0 {
        let inv_n = 1.0 / samples as f64;
        stats.mean_r = (sum_r * inv_n) as f32;
        stats.mean_g = (sum_g * inv_n) as f32;
        stats.mean_b = (sum_b * inv_n) as f32;
        stats.mean_luma = 0.2126 * stats.mean_r + 0.7152 * stats.mean_g + 0.0722 * stats.mean_b;
        stats.clipped_fraction = (clipped as f64 * inv_n) as f32;
        stats.compute_p96_from_histogram();
    }
    if sharpness_count > 0 {
        stats.sharpness = (sharpness_sum / sharpness_count as f64) * 1000.0;
    }

    let nv12 = if cfg.emit_nv12 {
        Some(rgba8_to_nv12_bt709(
            &rgba8,
            dst_w_u32,
            dst_h_u32,
            cfg.nv12_width_align,
            cfg.nv12_height_align,
        ))
    } else {
        None
    };

    Ok(IspOutput {
        width: dst_w_u32,
        height: dst_h_u32,
        rgba8,
        stats,
        nv12,
    })
}

/// Bit-accurate CPU reference implementation of the dual-pass GPU-ISP pipeline.
/// Serves both as a fallback on compositors/GPUs without Vulkan DMA-BUF support
/// and as the offline regression oracle for host unit tests.
pub fn process_frame(raw: &RawFrame, cfg: &IspConfig) -> Result<IspOutput, IspError> {
    let unpacked = raw.unpack_u16()?;
    let w = raw.width as usize;
    let h = raw.height as usize;
    let black = raw.black_level as f32;
    let inv_span = 1.0 / (raw.white_level.saturating_sub(raw.black_level).max(1) as f32);

    let read_norm = |x: usize, y: usize| -> f32 {
        let dn = unpacked[y * w + x] as f32;
        ((dn - black) * inv_span).max(0.0)
    };

    // Pass 1: Bilinear demosaic + 17x13 LSC + 3A/CDAF stats.
    let mut linear = vec![[0.0_f32; 3]; w * h];
    let (rx, ry) = raw.bayer.red_offset();
    let mut stats = FrameStats::default();
    let mut sum_r = 0.0_f64;
    let mut sum_g = 0.0_f64;
    let mut sum_b = 0.0_f64;
    let mut clipped = 0u64;
    let mut samples = 0u64;
    let mut sharpness_sum = 0.0_f64;
    let mut sharpness_count = 0u64;

    for y in 0..h {
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(h - 1);
        let v = y as f32 / (h.saturating_sub(1).max(1)) as f32;
        for x in 0..w {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            let u = x as f32 / (w.saturating_sub(1).max(1)) as f32;

            let c = read_norm(x, y);
            let h_avg = 0.5 * (read_norm(xm, y) + read_norm(xp, y));
            let v_avg = 0.5 * (read_norm(x, ym) + read_norm(x, yp));
            let cross = 0.5 * (h_avg + v_avg);
            let diag = 0.25
                * (read_norm(xm, ym) + read_norm(xp, ym) + read_norm(xm, yp) + read_norm(xp, yp));

            let px = x & 1;
            let py = y & 1;
            let mut rgb = if px == rx && py == ry {
                [c, cross, diag]
            } else if px != rx && py != ry {
                [diag, cross, c]
            } else if py == ry {
                [h_avg, c, v_avg]
            } else {
                [v_avg, c, h_avg]
            };

            let lsc = cfg.lsc.sample(u, v, cfg.lsc_attenuation);
            rgb[0] *= lsc[0];
            rgb[1] *= lsc[1];
            rgb[2] *= lsc[2];
            linear[y * w + x] = rgb;

            let luma = (0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]).clamp(0.0, 1.0);
            let bin = ((luma * 255.0).round() as usize).min(255);
            stats.histogram[bin] = stats.histogram[bin].saturating_add(1);
            sum_r += rgb[0] as f64;
            sum_g += rgb[1] as f64;
            sum_b += rgb[2] as f64;
            if unpacked[y * w + x] >= raw.white_level.saturating_sub(4) {
                clipped += 1;
            }
            samples += 1;

            if u > 0.3 && u < 0.7 && v > 0.3 && v < 0.7 {
                let gx = (read_norm(xp, y) - read_norm(xm, y)).abs() as f64;
                let gy = (read_norm(x, yp) - read_norm(x, ym)).abs() as f64;
                sharpness_sum += gx * gx + gy * gy;
                sharpness_count += 1;
            }
        }
    }

    if samples > 0 {
        let inv_n = 1.0 / samples as f64;
        stats.mean_r = (sum_r * inv_n) as f32;
        stats.mean_g = (sum_g * inv_n) as f32;
        stats.mean_b = (sum_b * inv_n) as f32;
        stats.mean_luma = 0.2126 * stats.mean_r + 0.7152 * stats.mean_g + 0.0722 * stats.mean_b;
        stats.clipped_fraction = (clipped as f64 * inv_n) as f32;
        stats.compute_p96_from_histogram();
    }
    if sharpness_count > 0 {
        stats.sharpness = (sharpness_sum / sharpness_count as f64) * 1000.0;
    }

    // Pass 2: Geometry warp, WB, CCM, filmic tone, 3D LUT, overlays, rotation.
    let rot = cfg.rotation_cw % 360;
    let (dst_w, dst_h) = if rot == 90 || rot == 270 {
        (h, w)
    } else {
        (w, h)
    };
    let mut rgba8 = vec![0u8; dst_w * dst_h * 4];
    let zoom = cfg.digital_zoom.max(1.0);

    let sample_linear = |u: f32, v: f32| -> [f32; 3] {
        let fx = u.clamp(0.0, 1.0) * (w.saturating_sub(1)) as f32;
        let fy = v.clamp(0.0, 1.0) * (h.saturating_sub(1)) as f32;
        let x0 = fx.floor() as usize;
        let y0 = fy.floor() as usize;
        let x1 = (x0 + 1).min(w - 1);
        let y1 = (y0 + 1).min(h - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;

        let c00 = linear[y0 * w + x0];
        let c10 = linear[y0 * w + x1];
        let c01 = linear[y1 * w + x0];
        let c11 = linear[y1 * w + x1];
        let mut out = [0.0; 3];
        for i in 0..3 {
            let top = c00[i] + (c10[i] - c00[i]) * tx;
            let bot = c01[i] + (c11[i] - c01[i]) * tx;
            out[i] = top + (bot - top) * ty;
        }
        out
    };

    let tone_lut = if cfg.is_video_pipeline {
        ToneCurveLut::video()
    } else {
        ToneCurveLut::photo()
    };
    let digital = cfg.digital_gain.clamp(1.0, 8.0);

    for dy in 0..dst_h {
        let dv_orig = (dy as f32 + 0.5) / dst_h as f32;
        for dx in 0..dst_w {
            let du_orig = (dx as f32 + 0.5) / dst_w as f32;
            let du = if cfg.mirror_x { 1.0 - du_orig } else { du_orig };
            let (su, sv) = match rot {
                90 => (dv_orig, 1.0 - du),
                180 => (1.0 - du, 1.0 - dv_orig),
                270 => (1.0 - dv_orig, du),
                _ => (du, dv_orig),
            };
            let mut fisheye_mask = 1.0_f32;
            let (u_raw, v_raw) = if let Some(dist) = &cfg.undistort {
                let cal_w = dist.calib_width.max(1.0);
                let cal_h = dist.calib_height.max(1.0);
                let f_rect = dist.rectilinear_focal_px.max(100.0);
                let x_rect = ((su - 0.5) / zoom) * cal_w;
                let y_rect = ((sv - 0.5) / zoom) * cal_h;
                let r_rect = x_rect.hypot(y_rect);
                let theta = r_rect.atan2(f_rect);
                let t2 = theta * theta;
                let theta_d = theta * (1.0 + dist.k1 * t2 + dist.k2 * t2 * t2);
                let scale = if r_rect > 1e-4 {
                    theta_d / r_rect
                } else {
                    1.0 / f_rect
                };
                (
                    (dist.cx + x_rect * scale * dist.fx) / cal_w,
                    (dist.cy + y_rect * scale * dist.fy) / cal_h,
                )
            } else {
                if cfg.circular_fisheye_mask {
                    let aspect_v = dst_h as f32 / (dst_w.max(1) as f32);
                    let radial = (du_orig - 0.5).hypot((dv_orig - 0.5) * aspect_v);
                    let limit = (0.47_f32).min(0.47 * aspect_v);
                    let t = ((radial - (limit - 0.012)) / 0.018).clamp(0.0, 1.0);
                    fisheye_mask = 1.0 - t * t * (3.0 - 2.0 * t);
                }
                ((su - 0.5) / zoom + 0.5, (sv - 0.5) / zoom + 0.5)
            };
            let in_bounds = (0.0..=1.0).contains(&u_raw) && (0.0..=1.0).contains(&v_raw);
            let sampled = if in_bounds {
                sample_linear(u_raw, v_raw)
            } else {
                [0.0, 0.0, 0.0]
            };
            let wb = [
                lift_digital(sampled[0] * cfg.wb_gains.r, digital),
                lift_digital(sampled[1] * cfg.wb_gains.g, digital),
                lift_digital(sampled[2] * cfg.wb_gains.b, digital),
            ];
            let mut ccm_rgb = [0.0_f32; 3];
            for row in 0..3 {
                ccm_rgb[row] =
                    wb[0] * cfg.ccm[row][0] + wb[1] * cfg.ccm[row][1] + wb[2] * cfg.ccm[row][2];
            }
            let mapped = tone_lut.map_rgb(ccm_rgb);
            let mut srgb = [
                (mapped[0] as f32 / 255.0) * fisheye_mask,
                (mapped[1] as f32 / 255.0) * fisheye_mask,
                (mapped[2] as f32 / 255.0) * fisheye_mask,
            ];
            if let Some(lut) = &cfg.lut_3d {
                srgb = lut.sample(srgb);
            }
            if cfg.zebra_highlights {
                let luma = 0.2126 * srgb[0] + 0.7152 * srgb[1] + 0.0722 * srgb[2];
                if luma > 0.96 && (((dx + dy) >> 2) & 1) == 0 {
                    srgb = [1.0, 0.2, 0.2];
                }
            }
            let base = (dy * dst_w + dx) * 4;
            rgba8[base] = (srgb[0].clamp(0.0, 1.0) * 255.0).round() as u8;
            rgba8[base + 1] = (srgb[1].clamp(0.0, 1.0) * 255.0).round() as u8;
            rgba8[base + 2] = (srgb[2].clamp(0.0, 1.0) * 255.0).round() as u8;
            rgba8[base + 3] = 255;
        }
    }

    if cfg.focus_peaking && dst_w >= 3 && dst_h >= 3 {
        apply_focus_peaking(&mut rgba8, dst_w, dst_h);
    }

    let nv12 = if cfg.emit_nv12 {
        Some(rgba8_to_nv12_bt709(
            &rgba8,
            dst_w as u32,
            dst_h as u32,
            cfg.nv12_width_align,
            cfg.nv12_height_align,
        ))
    } else {
        None
    };

    Ok(IspOutput {
        width: dst_w as u32,
        height: dst_h as u32,
        rgba8,
        stats,
        nv12,
    })
}

fn apply_focus_peaking(rgba8: &mut [u8], w: usize, h: usize) {
    let (chunks, _) = rgba8.as_chunks::<4>();
    let luma: Vec<f32> = chunks
        .iter()
        .map(|px| (0.2126 * px[0] as f32 + 0.7152 * px[1] as f32 + 0.0722 * px[2] as f32) / 255.0)
        .collect();
    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let gx = (luma[y * w + (x + 1)] - luma[y * w + (x - 1)]).abs();
            let gy = (luma[(y + 1) * w + x] - luma[(y - 1) * w + x]).abs();
            if gx + gy > 0.42 {
                let base = (y * w + x) * 4;
                rgba8[base] = 255;
                rgba8[base + 1] = 210;
                rgba8[base + 2] = 0;
            }
        }
    }
}

/// Converts RGBA8 to 128x32-aligned BT.709 NV12 for Qualcomm Iris VPU20.
pub fn rgba8_to_nv12_bt709(
    rgba8: &[u8],
    width: u32,
    height: u32,
    width_align: u32,
    height_align: u32,
) -> Nv12Frame {
    let aligned_w = align_up(width, width_align);
    let aligned_h = align_up(height, height_align);
    let aw = aligned_w as usize;
    let ah = aligned_h as usize;
    let w = width as usize;
    let h = height as usize;

    let y_size = aw * ah;
    let uv_size = aw * (ah / 2);
    let mut data = vec![0u8; y_size + uv_size];
    data[y_size..].fill(128);

    // Fast fixed-point BT.709 (studio swing Y: 16..235, UV: 16..240)
    // ~10x faster than floating-point round/clamp and auto-vectorizes cleanly on ARM64 NEON.
    for y in 0..h {
        let row_src = &rgba8[y * w * 4..(y + 1) * w * 4];
        let row_dst = &mut data[y * aw..y * aw + w];
        for (dst_px, px) in row_dst.iter_mut().zip(row_src.as_chunks::<4>().0) {
            let r = px[0] as i32;
            let g = px[1] as i32;
            let b = px[2] as i32;
            let luma = ((47 * r + 157 * g + 16 * b + 128) >> 8) + 16;
            *dst_px = luma.clamp(16, 235) as u8;
        }
    }

    for y in (0..h).step_by(2) {
        let y2 = (y + 1).min(h - 1);
        let r0 = &rgba8[y * w * 4..(y + 1) * w * 4];
        let r1 = &rgba8[y2 * w * 4..(y2 + 1) * w * 4];
        let uv_row = &mut data[y_size + (y / 2) * aw..y_size + (y / 2) * aw + w];
        for x in (0..w).step_by(2) {
            let x2 = (x + 1).min(w - 1);
            let p0 = x * 4;
            let p1 = x2 * 4;
            let r = (r0[p0] as i32 + r0[p1] as i32 + r1[p0] as i32 + r1[p1] as i32 + 2) >> 2;
            let g =
                (r0[p0 + 1] as i32 + r0[p1 + 1] as i32 + r1[p0 + 1] as i32 + r1[p1 + 1] as i32 + 2)
                    >> 2;
            let b =
                (r0[p0 + 2] as i32 + r0[p1 + 2] as i32 + r1[p0 + 2] as i32 + r1[p1 + 2] as i32 + 2)
                    >> 2;
            let u = ((-26 * r - 87 * g + 112 * b + 128) >> 8) + 128;
            let v = ((112 * r - 102 * g - 10 * b + 128) >> 8) + 128;
            uv_row[x] = u.clamp(16, 240) as u8;
            uv_row[x + 1] = v.clamp(16, 240) as u8;
        }
    }

    Nv12Frame {
        visible_width: width,
        visible_height: height,
        aligned_width: aligned_w,
        aligned_height: aligned_h,
        data,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cam_backend::{CameraBackend, CaptureControls, MockReplayBackend, MockSceneConfig};
    use cam_core::{CameraRole, DeviceProfile, Lut3d};

    #[test]
    fn cpu_isp_renders_rotated_preview_nv12_and_detects_focus_peak() {
        let toml_text = include_str!("../../../configs/profiles/realme-gt2-pro-ferrari.toml");
        let profile = DeviceProfile::from_toml_str(toml_text).unwrap();
        let mut backend = MockReplayBackend::from_profile(
            &profile,
            MockSceneConfig {
                true_focus_position: 500,
                burst_shifts: vec![(0, 0)],
                noise_amplitude: 0,
            },
        );
        let cam = backend.select_camera(CameraRole::RearMain).unwrap().clone();
        backend.start_stream(64, 48).unwrap();

        let cfg = IspConfig {
            rotation_cw: cam.upright_rotation_cw(),
            emit_nv12: true,
            lut_3d: Some(Lut3d::identity(4)),
            ..Default::default()
        };

        // Out-of-focus frame vs in-focus frame
        backend
            .apply_controls(&CaptureControls {
                focus_position: Some(100),
                ..Default::default()
            })
            .unwrap();
        let blurry = process_frame(&backend.next_frame().unwrap(), &cfg).unwrap();

        backend
            .apply_controls(&CaptureControls {
                focus_position: Some(500),
                ..Default::default()
            })
            .unwrap();
        let sharp = process_frame(&backend.next_frame().unwrap(), &cfg).unwrap();

        assert_eq!(sharp.width, 48);
        assert_eq!(sharp.height, 64);
        assert_eq!(sharp.rgba8.len(), 48 * 64 * 4);
        assert!(sharp.stats.sharpness > blurry.stats.sharpness * 3.0);

        let nv12 = sharp.nv12.expect("NV12 requested");
        assert_eq!(nv12.aligned_width, 128);
        assert_eq!(nv12.aligned_height, 64);
        assert_eq!(nv12.data.len(), 128 * 64 * 3 / 2);
    }
}
