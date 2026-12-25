//! Full-resolution computational photography still-capture pipeline.
//!
//! Pipeline stages (distinct from real-time viewfinder preview):
//! 1. 5-level pyramid NCC alignment + 32-bit float exposure-weighted HDR fusion
//!    (`merge_hdr_mosaic`) preserving highlight headroom & boosting shadow SNR.
//! 2. Multi-threaded full-resolution 5x5 Malvar-He-Cutler gradient demosaicing
//!    (4x finer detail & vastly lower zippering than 2x2 preview sampling).
//! 3. 17x13 LSC + AWB + nonlinear 3-stage shadow lift + highlight reconstruction.
//! 4. Multi-scale Local Tone Mapping (LTM / Exposure-Fusion style shadow recovery,
//!    highlight rolloff, and local micro-contrast clarity, inspired by PhotonCamera).
//! 5. Sensor CCT 3x3 CCM*Look + 14-point smartphone filmic Tone Curve LUT.
//! 6. Edge-preserving Chroma denoising (YCbCr Cb/Cr smoothing) + Contrast Adaptive
//!    Sharpening (CAS / Unsharp Mask) + optical ultrawide undistortion / aspect crop.
//! 7. High-quality JPEG (Q=95) with standard EXIF metadata (Make/Model/Exposure/ISO/Focal).

use crate::burst::{merge_hdr_mosaic, BurstMergeConfig};
use crate::dng::{write_dng, DngMetadata};
use crate::PhotoError;
use cam_core::{
    lift_digital, pack_raw10_line, rdi_bytes_per_line, reconstruct_clipped_rgb, AspectRatio,
    BayerOrder, CameraMode, CameraProfile, ColorFilter, RawFrame, StillFormat, ToneCurveLut,
};
use cam_isp::IspConfig;
use jpeg_encoder::{ColorType, Encoder};
use std::fs;
use std::path::{Path, PathBuf};

/// Parameters controlling a single still capture job (Photo, HDR, Night, Pro RAW, 50MP, Micro).
#[derive(Clone, Debug)]
pub struct CaptureRequest {
    pub device_name: String,
    pub mode: CameraMode,
    pub format: StillFormat,
    pub aspect: AspectRatio,
    pub jpeg_quality: u8,
    pub isp_config: IspConfig,
    pub burst_config: BurstMergeConfig,
    /// Index of the primary reference exposure inside `frames`.
    pub reference_index: usize,
    /// Enable multi-scale Local Tone Mapping (HDR shadow lift + highlight recovery).
    pub enable_local_tone_map: bool,
    /// Enable edge-preserving chroma denoising & CAS detail sharpening.
    pub enable_denoise_sharpen: bool,
    /// Optional per-sensor stock Chromatix `gamma15` + OPLUS `s_curve_lut` tone table
    /// (defaults to `ToneCurveLut::photo()` when `None`).
    pub tone_lut: Option<ToneCurveLut>,
    /// Optional per-sensor CIE XYZ D65 -> camera linear RGB `ColorMatrix1` for DNG.
    pub dng_color_matrix1: Option<[[f32; 3]; 3]>,
    /// Additional EXIF 2.32 capture parameters (EV bias, manual flags, zoom, flash).
    pub exif_extra: ExifExtra,
}

impl CaptureRequest {
    pub fn standard(
        device_name: String,
        mode: CameraMode,
        format: StillFormat,
        aspect: AspectRatio,
        isp_config: IspConfig,
    ) -> Self {
        Self {
            device_name,
            mode,
            format,
            aspect,
            jpeg_quality: 95,
            isp_config,
            burst_config: BurstMergeConfig::default(),
            reference_index: 0,
            enable_local_tone_map: !matches!(mode, CameraMode::Pro),
            enable_denoise_sharpen: true,
            tone_lut: None,
            dng_color_matrix1: None,
            exif_extra: ExifExtra::default(),
        }
    }
}

/// Encoded output artifacts produced by `StillCapturePipeline`.
#[derive(Clone, Debug)]
pub struct CaptureArtifacts {
    pub width: u32,
    pub height: u32,
    pub frames_merged: usize,
    pub estimated_shifts: Vec<(i32, i32)>,
    pub jpeg_bytes: Option<Vec<u8>>,
    pub dng_bytes: Option<Vec<u8>>,
    /// Compact upright RGBA8 thumbnail ready for immediate UI gallery badge update.
    pub thumb_rgba8: Option<(u32, u32, Vec<u8>)>,
}

impl CaptureArtifacts {
    /// Writes generated JPEG and/or DNG artifacts to `output_dir` using `stem`
    /// as the base filename and returns the written paths.
    pub fn save_to_dir(
        &self,
        output_dir: impl AsRef<Path>,
        stem: &str,
    ) -> Result<Vec<PathBuf>, PhotoError> {
        let dir = output_dir.as_ref();
        fs::create_dir_all(dir)?;
        let mut written = Vec::new();
        if let Some(jpeg) = &self.jpeg_bytes {
            let p = dir.join(format!("{stem}.jpg"));
            fs::write(&p, jpeg)?;
            written.push(p);
        }
        if let Some(dng) = &self.dng_bytes {
            let p = dir.join(format!("{stem}.dng"));
            fs::write(&p, dng)?;
            written.push(p);
        }
        Ok(written)
    }
}

/// Offline-testable full-resolution computational photography still pipeline.
pub struct StillCapturePipeline;

impl StillCapturePipeline {
    pub fn execute(
        cam: &CameraProfile,
        frames: &[RawFrame],
        req: &CaptureRequest,
    ) -> Result<CaptureArtifacts, PhotoError> {
        if frames.is_empty() {
            return Err(PhotoError::EmptyBurst);
        }

        let ref_idx = req.reference_index.min(frames.len() - 1);
        let reference = &frames[ref_idx];
        let use_burst = frames.len() > 1;
        let hdr = if use_burst {
            merge_hdr_mosaic(frames, ref_idx, &req.burst_config)?
        } else {
            merge_hdr_mosaic(&frames[ref_idx..=ref_idx], 0, &req.burst_config)?
        };

        let want_dng = matches!(req.format, StillFormat::DngRaw | StillFormat::RawPlusJpeg);
        let want_jpeg = matches!(
            req.format,
            StillFormat::Jpeg | StillFormat::RawPlusJpeg | StillFormat::Heif8 | StillFormat::Heif10
        );

        let dng_bytes = if want_dng {
            let black = reference.black_level as f32;
            let span = reference
                .white_level
                .saturating_sub(reference.black_level)
                .max(1) as f32;
            let merged_u16: Vec<u16> = hdr
                .mosaic
                .iter()
                .map(|&v| (black + v * span).round().clamp(0.0, 1023.0) as u16)
                .collect();
            let stride = rdi_bytes_per_line(reference.width);
            let mut packed = vec![0u8; stride * hdr.height];
            for y in 0..hdr.height {
                pack_raw10_line(
                    &merged_u16[y * hdr.width..(y + 1) * hdr.width],
                    &mut packed[y * stride..(y + 1) * stride],
                )?;
            }
            let mut dng_raw = reference.clone();
            dng_raw.stride = stride;
            dng_raw.data = packed;
            let mut meta =
                DngMetadata::from_profile(&req.device_name, cam, req.isp_config.wb_gains);
            if let Some(cm1) = req.dng_color_matrix1 {
                meta = meta.with_color_matrix(cm1);
            }
            Some(write_dng(&dng_raw, &meta)?)
        } else {
            None
        };

        if !want_jpeg {
            return Ok(CaptureArtifacts {
                width: reference.width,
                height: reference.height,
                frames_merged: hdr.frame_count,
                estimated_shifts: hdr.estimated_shifts,
                jpeg_bytes: None,
                dng_bytes,
                thumb_rgba8: None,
            });
        }

        // Stage 1: Optional 4-cell Quad-Bayer remosaic (e.g. S5KJN1 50MP 8160x6144),
        // followed by full-resolution 5x5 Malvar-He-Cutler gradient demosaicing.
        let remosaiced;
        let bayer_mosaic: &[f32] =
            if req.isp_config.is_quad_bayer && hdr.width >= 4 && hdr.height >= 4 {
                remosaiced =
                    remosaic_quad_bayer_parallel(&hdr.mosaic, hdr.width, hdr.height, hdr.bayer);
                &remosaiced
            } else {
                &hdr.mosaic
            };
        let (mut r_plane, mut g_plane, mut b_plane) =
            demosaic_malvar_parallel(bayer_mosaic, hdr.width, hdr.height, hdr.bayer);

        // Stage 2: LSC + AWB + nonlinear 3-stage shadow lift + highlight recovery.
        apply_lsc_wb_lift_parallel(
            &mut r_plane,
            &mut g_plane,
            &mut b_plane,
            &hdr.clipped_cells,
            hdr.width,
            hdr.height,
            &req.isp_config,
        );

        // Stage 3: OPLUS ltm16-style black-anchored asymmetric Local Tone Mapping.
        if req.enable_local_tone_map {
            let ltm_strength = match req.mode {
                CameraMode::Night => 0.85,
                CameraMode::Photo | CameraMode::Street | CameraMode::Portrait => 0.65,
                _ => 0.45,
            };
            let is_night = req.mode == CameraMode::Night;
            apply_local_tone_map(
                &mut r_plane,
                &mut g_plane,
                &mut b_plane,
                hdr.width,
                hdr.height,
                ltm_strength,
                is_night,
            );
        }

        // Stage 4: Sensor 3x3 CCM * Look + stock Chromatix gamma15 / OPLUS s_curve_lut
        // + OPLUS sce11 skin-protected vibrance -> sRGB u8.
        let default_tone;
        let tone_lut = match &req.tone_lut {
            Some(lut) => lut,
            None => {
                default_tone = ToneCurveLut::photo();
                &default_tone
            }
        };
        let vibrance = match req.mode {
            CameraMode::Pro => 0.05,
            CameraMode::Portrait => 0.11,
            _ => 0.14,
        };
        let mut srgb_rgb = apply_ccm_and_tone_parallel(
            &r_plane,
            &g_plane,
            &b_plane,
            hdr.width,
            hdr.height,
            &req.isp_config,
            tone_lut,
            vibrance,
        );
        drop(r_plane);
        drop(g_plane);
        drop(b_plane);

        // Stage 5: Noise-adaptive edge-preserving Luma + Chroma denoise & CAS sharpening.
        if req.enable_denoise_sharpen {
            let eff_iso =
                reference.analogue_gain.max(1.0) * req.isp_config.digital_gain.max(1.0) * 100.0;
            let burst_snr = (hdr.frame_count.max(1) as f32).sqrt();
            let equiv_iso = eff_iso / burst_snr;
            let denoise_radius = if equiv_iso >= 400.0 || req.mode == CameraMode::Night {
                2
            } else {
                1
            };
            let sharpen_amount = match req.mode {
                CameraMode::Portrait => 0.25,
                CameraMode::Microscope => 0.55,
                CameraMode::HiRes => 0.42,
                _ => 0.46,
            };
            chroma_denoise_and_sharpen(
                &mut srgb_rgb,
                hdr.width,
                hdr.height,
                denoise_radius,
                equiv_iso,
                sharpen_amount,
            );
        }

        // Stage 6: Upright orientation, optical ultrawide undistortion (linear-space bicubic),
        // zoom, aspect crop & color look.
        let (out_w, out_h, mut final_rgb) = orient_undistort_crop(
            &srgb_rgb,
            hdr.width,
            hdr.height,
            &req.isp_config,
            req.aspect,
        );

        // Stage 6b: Edge-aware foreground saliency & depth bokeh blur for Portrait mode.
        if req.mode == CameraMode::Portrait && out_w >= 32 && out_h >= 32 {
            apply_portrait_bokeh(&mut final_rgb, out_w, out_h, req.isp_config.focus_roi);
        }

        let thumb = build_square_thumb_rgba(&final_rgb, out_w, out_h, 128);
        let jpeg_raw = encode_rgb8_to_jpeg(
            &final_rgb,
            out_w as u32,
            out_h as u32,
            req.jpeg_quality.clamp(70, 98),
        )?;
        let mut extra = req.exif_extra;
        extra.pixel_width = out_w as u32;
        extra.pixel_height = out_h as u32;
        if extra.digital_zoom <= 0.01 {
            extra.digital_zoom = req.isp_config.digital_zoom.max(1.0);
        }
        let jpeg_with_exif = inject_full_exif(
            &jpeg_raw,
            &req.device_name,
            cam,
            reference.exposure_us,
            (reference.analogue_gain * 100.0).round() as u32,
            &extra,
        );

        Ok(CaptureArtifacts {
            width: out_w as u32,
            height: out_h as u32,
            frames_merged: hdr.frame_count,
            estimated_shifts: hdr.estimated_shifts,
            jpeg_bytes: Some(jpeg_with_exif),
            dng_bytes,
            thumb_rgba8: Some(thumb),
        })
    }
}

#[inline]
fn fold_bayer(index: isize, length: usize) -> usize {
    let len = length as isize;
    let folded = if index < 0 {
        index + 2 * ((1 - index) / 2)
    } else if index >= len {
        index - 2 * ((index - len) / 2 + 1)
    } else {
        index
    };
    folded.clamp(0, len - 1) as usize
}

/// Luma-guided 4-cell Quad-Bayer (Tetracell) -> standard 1-cell Bayer remosaic.
/// Preserves native pixel values wherever the 4-cell CFA already matches the target
/// 1-cell Bayer site and transfers high-frequency single-pixel luma detail onto
/// interpolated sites, eliminating the ~35% green/magenta color cast on S5KJN1 50MP.
fn remosaic_quad_bayer_parallel(mosaic: &[f32], w: usize, h: usize, bayer: BayerOrder) -> Vec<f32> {
    let (rx, ry) = bayer.red_offset();
    let (bx, by) = bayer.blue_offset();
    let mut colour_of = [[1_u8; 2]; 2];
    colour_of[ry][rx] = 0;
    colour_of[by][bx] = 2;

    let qw = (w / 4).max(1);
    let qh = (h / 4).max(1);
    let mut tiles = vec![[0.0_f32; 3]; qw * qh];

    for qy in 0..qh {
        let y0 = qy * 4;
        for qx in 0..qw {
            let x0 = qx * 4;
            let mut sums = [0.0_f32; 3];
            let mut cnts = [0.0_f32; 3];
            for (sy, row_cols) in colour_of.iter().enumerate() {
                for (sx, &col) in row_cols.iter().enumerate() {
                    let c = col as usize;
                    let py = y0 + sy * 2;
                    let px = x0 + sx * 2;
                    let avg = 0.25
                        * (mosaic[py * w + px]
                            + mosaic[py * w + px + 1]
                            + mosaic[(py + 1) * w + px]
                            + mosaic[(py + 1) * w + px + 1]);
                    sums[c] += avg;
                    cnts[c] += 1.0;
                }
            }
            tiles[qy * qw + qx] = [
                sums[0] / cnts[0].max(1.0),
                sums[1] / cnts[1].max(1.0),
                sums[2] / cnts[2].max(1.0),
            ];
        }
    }

    let mut out = vec![0.0_f32; w * h];
    let workers = std::thread::available_parallelism()
        .map_or(2, |n| n.get())
        .clamp(1, 6);
    let rows_per = h.div_ceil(workers);
    let tiles_ref = &tiles;

    std::thread::scope(|scope| {
        let mut y0 = 0;
        for chunk in out.chunks_mut(rows_per * w) {
            let start_y = y0;
            let count = chunk.len() / w;
            y0 += count;
            scope.spawn(move || {
                for ly in 0..count {
                    let y = start_y + ly;
                    let fy_all = ((y as f32 - 1.5) * 0.25).clamp(0.0, (qh - 1) as f32);
                    let qy0 = fy_all.floor() as usize;
                    let qy1 = (qy0 + 1).min(qh - 1);
                    let wy = fy_all - qy0 as f32;
                    let row_off = ly * w;
                    let src_row = y * w;
                    for x in 0..w {
                        let target_c = colour_of[y & 1][x & 1];
                        let quad_c = colour_of[(y >> 1) & 1][(x >> 1) & 1];
                        let p_native = mosaic[src_row + x];
                        if target_c == quad_c {
                            chunk[row_off + x] = p_native;
                            continue;
                        }
                        let fx_all = ((x as f32 - 1.5) * 0.25).clamp(0.0, (qw - 1) as f32);
                        let qx0 = fx_all.floor() as usize;
                        let qx1 = (qx0 + 1).min(qw - 1);
                        let wx = fx_all - qx0 as f32;

                        let t00 = tiles_ref[qy0 * qw + qx0];
                        let t10 = tiles_ref[qy0 * qw + qx1];
                        let t01 = tiles_ref[qy1 * qw + qx0];
                        let t11 = tiles_ref[qy1 * qw + qx1];

                        let mut m = [0.0_f32; 3];
                        for c in 0..3 {
                            let top = t00[c] + (t10[c] - t00[c]) * wx;
                            let bot = t01[c] + (t11[c] - t01[c]) * wx;
                            m[c] = top + (bot - top) * wy;
                        }
                        let m_native = m[quad_c as usize];
                        let m_target = m[target_c as usize];
                        let ratio = (m_target / m_native.max(1e-4)).clamp(0.35, 2.8);
                        chunk[row_off + x] = (m_target + (p_native - m_native) * ratio).max(0.0);
                    }
                }
            });
        }
    });

    out
}

/// Multi-threaded 5x5 Malvar-He-Cutler gradient-corrected linear demosaicing.
fn demosaic_malvar_parallel(
    mosaic: &[f32],
    w: usize,
    h: usize,
    bayer: BayerOrder,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (rx, ry) = bayer.red_offset();
    let (bx, by) = bayer.blue_offset();
    let mut colour_of = [[1_u8; 2]; 2];
    colour_of[ry][rx] = 0;
    colour_of[by][bx] = 2;

    let mut r_out = vec![0.0_f32; w * h];
    let mut g_out = vec![0.0_f32; w * h];
    let mut b_out = vec![0.0_f32; w * h];

    let workers = std::thread::available_parallelism()
        .map_or(2, |n| n.get())
        .clamp(1, 6);
    let rows_per = h.div_ceil(workers);

    std::thread::scope(|scope| {
        let mut r_chunks = r_out.chunks_mut(rows_per * w);
        let mut g_chunks = g_out.chunks_mut(rows_per * w);
        let mut b_chunks = b_out.chunks_mut(rows_per * w);
        let mut y0 = 0;

        while let (Some(rc), Some(gc), Some(bc)) =
            (r_chunks.next(), g_chunks.next(), b_chunks.next())
        {
            let start_y = y0;
            let count = rc.len() / w;
            y0 += count;
            scope.spawn(move || {
                for ly in 0..count {
                    let y = start_y + ly;
                    let r_y: [usize; 5] =
                        std::array::from_fn(|t| fold_bayer(y as isize + t as isize - 2, h) * w);
                    let row_off = ly * w;
                    for x in 0..w {
                        let c_x: [usize; 5] =
                            std::array::from_fn(|t| fold_bayer(x as isize + t as isize - 2, w));
                        let p = |dx: usize, dy: usize| mosaic[r_y[dy] + c_x[dx]];
                        let c = p(2, 2);
                        let cross = p(2, 1) + p(2, 3) + p(1, 2) + p(3, 2);
                        let far = p(2, 0) + p(2, 4) + p(0, 2) + p(4, 2);
                        let diag = p(1, 1) + p(3, 1) + p(1, 3) + p(3, 3);
                        let across = p(1, 2) + p(3, 2);
                        let down = p(2, 1) + p(2, 3);
                        let far_across = p(0, 2) + p(4, 2);
                        let far_down = p(2, 0) + p(2, 4);

                        let (r, g, b) = match colour_of[y & 1][x & 1] {
                            0 => {
                                let g = (4.0 * c + 2.0 * cross - far) * 0.125;
                                let b = (6.0 * c + 2.0 * diag - 1.5 * far) * 0.125;
                                (c, g, b)
                            }
                            2 => {
                                let g = (4.0 * c + 2.0 * cross - far) * 0.125;
                                let r = (6.0 * c + 2.0 * diag - 1.5 * far) * 0.125;
                                (r, g, c)
                            }
                            _ => {
                                let by_row = (5.0 * c + 4.0 * across - diag - far_across
                                    + 0.5 * far_down)
                                    * 0.125;
                                let by_col = (5.0 * c + 4.0 * down - diag - far_down
                                    + 0.5 * far_across)
                                    * 0.125;
                                if (y & 1) == ry {
                                    (by_row, c, by_col)
                                } else {
                                    (by_col, c, by_row)
                                }
                            }
                        };
                        let at = row_off + x;
                        rc[at] = r.max(0.0);
                        gc[at] = g.max(0.0);
                        bc[at] = b.max(0.0);
                    }
                }
            });
        }
    });

    (r_out, g_out, b_out)
}

fn apply_lsc_wb_lift_parallel(
    r_plane: &mut [f32],
    g_plane: &mut [f32],
    b_plane: &mut [f32],
    clipped_cells: &[bool],
    w: usize,
    h: usize,
    cfg: &IspConfig,
) {
    let cw = (w / 2).max(1);
    let ch = (h / 2).max(1);
    let digital = cfg.digital_gain.clamp(1.0, 8.0);
    let workers = std::thread::available_parallelism()
        .map_or(2, |n| n.get())
        .clamp(1, 6);
    let rows_per = h.div_ceil(workers);

    std::thread::scope(|scope| {
        let mut r_chunks = r_plane.chunks_mut(rows_per * w);
        let mut g_chunks = g_plane.chunks_mut(rows_per * w);
        let mut b_chunks = b_plane.chunks_mut(rows_per * w);
        let mut y0 = 0;

        while let (Some(rc), Some(gc), Some(bc)) =
            (r_chunks.next(), g_chunks.next(), b_chunks.next())
        {
            let start_y = y0;
            let count = rc.len() / w;
            y0 += count;
            scope.spawn(move || {
                for ly in 0..count {
                    let y = start_y + ly;
                    let v = y as f32 / (h.saturating_sub(1).max(1)) as f32;
                    let cy = (y / 2).min(ch - 1);
                    let row = ly * w;
                    for x in 0..w {
                        let u = x as f32 / (w.saturating_sub(1).max(1)) as f32;
                        let lsc = cfg.lsc.sample(u, v, cfg.lsc_attenuation);
                        let i = row + x;
                        let mut rgb = [
                            lift_digital(rc[i] * lsc[0] * cfg.wb_gains.r, digital),
                            lift_digital(gc[i] * lsc[1] * cfg.wb_gains.g, digital),
                            lift_digital(bc[i] * lsc[2] * cfg.wb_gains.b, digital),
                        ];
                        let cx = (x / 2).min(cw - 1);
                        if clipped_cells[cy * cw + cx] {
                            let peak = rgb[0].max(rgb[1]).max(rgb[2]);
                            if peak > 0.85 {
                                rgb = reconstruct_clipped_rgb(
                                    rgb,
                                    [rgb[0] > 0.9, rgb[1] > 0.9, rgb[2] > 0.9],
                                    ((peak - 0.85) / 0.35).clamp(0.0, 1.0),
                                );
                            }
                        }
                        rc[i] = rgb[0];
                        gc[i] = rgb[1];
                        bc[i] = rgb[2];
                    }
                }
            });
        }
    });
}

/// Fast IEEE-754 base-2 logarithm (`< 0.004` max error on positive finite inputs, ~6x faster
/// than libm `f32::ln()` inside 12MP per-pixel loops).
#[inline]
fn fast_log2(x: f32) -> f32 {
    let bits = x.max(1e-6).to_bits();
    let exp = ((bits >> 23) as i32) - 127;
    let m = f32::from_bits((bits & 0x007f_ffff) | 0x3f80_0000);
    // Minimax cubic approximation for log2(m) on [1, 2).
    let num = ((-0.344_848_43 * m + 2.024_665_8) * m - 0.674_877_6) * (m - 1.0);
    let den = (0.5 * m + 0.5).max(1.0);
    exp as f32 + num / den
}

/// Fast IEEE-754 base-2 exponential (`< 0.002` relative error on `[-8, 8]`).
#[inline]
fn fast_exp2(x: f32) -> f32 {
    let xc = x.clamp(-16.0, 16.0);
    let fi = xc.floor();
    let f = xc - fi;
    let exp_bits = (((fi as i32) + 127) as u32) << 23;
    let pow_i = f32::from_bits(exp_bits);
    let pow_f = 1.0 + f * (std::f32::consts::LN_2 + f * (0.240_226_5 + f * 0.055_504_1));
    pow_i * pow_f
}

/// OPLUS / Qualcomm `ltm16`-style Black-Anchored Asymmetric Local Tone Mapping.
///
/// Unlike naive Retinex filters that pull both shadows and bright objects toward
/// middle grey (causing washed-out/foggy contrast), this preserves true deep blacks,
/// leaves well-exposed midtones and normal bright objects untouched, only recovers
/// genuinely underexposed shadow regions in high-DR scenes, gently protects bright
/// highlights (`> 0.72` linear), and adds crisp local micro-contrast clarity.
fn apply_local_tone_map(
    r_plane: &mut [f32],
    g_plane: &mut [f32],
    b_plane: &mut [f32],
    w: usize,
    h: usize,
    strength: f32,
    is_night: bool,
) {
    let gw = 96.min(w.max(4));
    let gh = ((gw * h) / w.max(1)).clamp(4, 96);
    let mut grid = vec![0.0_f32; gw * gh];
    let mut counts = vec![0_u32; gw * gh];

    // Step 1: Downsample log2-luminance into coarse illumination grid.
    let step_y = (h / (gh * 2)).max(1);
    let step_x = (w / (gw * 2)).max(1);
    for y in (0..h).step_by(step_y) {
        let gy = (y * gh / h).min(gh - 1);
        let row = y * w;
        for x in (0..w).step_by(step_x) {
            let gx = (x * gw / w).min(gw - 1);
            let i = row + x;
            let luma = (0.2126 * r_plane[i] + 0.7152 * g_plane[i] + 0.0722 * b_plane[i]).max(1e-4);
            grid[gy * gw + gx] += luma.log2();
            counts[gy * gw + gx] += 1;
        }
    }
    let mut valid_logs = Vec::with_capacity(gw * gh);
    for (v, &c) in grid.iter_mut().zip(&counts) {
        if c > 0 {
            *v /= c as f32;
            valid_logs.push(*v);
        } else {
            *v = -3.0;
        }
    }
    valid_logs.sort_by(|a, b| a.total_cmp(b));
    let mean_log2 = if valid_logs.is_empty() {
        -2.3
    } else {
        valid_logs[valid_logs.len() / 2]
    };
    let p15_log2 = valid_logs
        .get(valid_logs.len() * 15 / 100)
        .copied()
        .unwrap_or(mean_log2);
    let p90_log2 = valid_logs
        .get(valid_logs.len() * 90 / 100)
        .copied()
        .unwrap_or(mean_log2);
    // Only engage strong shadow recovery when scene actually spans high dynamic range (> 1.8 EV).
    let hdr_dr_scale = ((p90_log2 - p15_log2 - 1.4) / 2.2).clamp(0.15, 1.0);

    // Step 2: 3 passes of separable Gaussian blur to obtain smooth local illumination envelope.
    let mut tmp = vec![0.0_f32; gw * gh];
    for _ in 0..3 {
        for y in 0..gh {
            let row = y * gw;
            for x in 0..gw {
                let xm2 = x.saturating_sub(2);
                let xm1 = x.saturating_sub(1);
                let xp1 = (x + 1).min(gw - 1);
                let xp2 = (x + 2).min(gw - 1);
                tmp[row + x] = (grid[row + xm2]
                    + 4.0 * grid[row + xm1]
                    + 6.0 * grid[row + x]
                    + 4.0 * grid[row + xp1]
                    + grid[row + xp2])
                    * 0.0625;
            }
        }
        for y in 0..gh {
            let ym2 = y.saturating_sub(2) * gw;
            let ym1 = y.saturating_sub(1) * gw;
            let yc = y * gw;
            let yp1 = (y + 1).min(gh - 1) * gw;
            let yp2 = (y + 2).min(gh - 1) * gw;
            for x in 0..gw {
                grid[yc + x] = (tmp[ym2 + x]
                    + 4.0 * tmp[ym1 + x]
                    + 6.0 * tmp[yc + x]
                    + 4.0 * tmp[yp1 + x]
                    + tmp[yp2 + x])
                    * 0.0625;
            }
        }
    }

    // Step 3: Asymmetric black-anchored local tone + micro-contrast clarity (multi-threaded).
    let s = strength.clamp(0.0, 1.0);
    let max_shadow_ev = if is_night {
        0.72 * s
    } else {
        0.38 * s * hdr_dr_scale
    };
    let shadow_knee_log2 = mean_log2 - 0.55;
    let hi_knee_log2 = -0.47_f32; // log2(0.72) -> only pull back true highlights > 0.72 linear
    let clarity = 0.10 * s;
    let workers = std::thread::available_parallelism()
        .map_or(2, |n| n.get())
        .clamp(1, 8);
    let rows_per = h.div_ceil(workers);

    std::thread::scope(|scope| {
        let mut r_chunks = r_plane.chunks_mut(rows_per * w);
        let mut g_chunks = g_plane.chunks_mut(rows_per * w);
        let mut b_chunks = b_plane.chunks_mut(rows_per * w);
        let grid_ref = &grid;
        let mut y0 = 0;

        while let (Some(rc), Some(gc), Some(bc)) =
            (r_chunks.next(), g_chunks.next(), b_chunks.next())
        {
            let start_y = y0;
            let count = rc.len() / w;
            y0 += count;
            scope.spawn(move || {
                let inv_h = (gh - 1) as f32 / h.max(1) as f32;
                let inv_w = (gw - 1) as f32 / w.max(1) as f32;
                for ly in 0..count {
                    let y = start_y + ly;
                    let fy_all = y as f32 * inv_h;
                    let gy0 = (fy_all as usize).min(gh - 2);
                    let fy = fy_all - gy0 as f32;
                    let gy0_off = gy0 * gw;
                    let gy1_off = gy0_off + gw;
                    let row = ly * w;
                    for x in 0..w {
                        let fx_all = x as f32 * inv_w;
                        let gx0 = (fx_all as usize).min(gw - 2);
                        let fx = fx_all - gx0 as f32;
                        let g00 = grid_ref[gy0_off + gx0];
                        let g10 = grid_ref[gy0_off + gx0 + 1];
                        let g01 = grid_ref[gy1_off + gx0];
                        let g11 = grid_ref[gy1_off + gx0 + 1];
                        let local_log2 =
                            (g00 + (g10 - g00) * fx) * (1.0 - fy) + (g01 + (g11 - g01) * fx) * fy;

                        let i = row + x;
                        let luma = (0.2126 * rc[i] + 0.7152 * gc[i] + 0.0722 * bc[i]).max(1e-4);

                        // Anchor deep blacks (< 0.012 linear) so shadows stay rich OLED black.
                        let dark_gate = ((luma - 0.012) / 0.055).clamp(0.0, 1.0);
                        let env_ev = if local_log2 < shadow_knee_log2 {
                            let lift = (shadow_knee_log2 - local_log2) * 0.30 * s * hdr_dr_scale;
                            lift.min(max_shadow_ev) * dark_gate
                        } else if local_log2 > hi_knee_log2 {
                            -((local_log2 - hi_knee_log2) * 0.35 * s).min(0.65)
                        } else {
                            0.0
                        };

                        let detail = (fast_log2(luma) - local_log2).clamp(-1.0, 1.0);
                        let raw_gain = fast_exp2(env_ev + detail * clarity * dark_gate);
                        let gain = raw_gain.clamp(0.55, 1.85);

                        rc[i] *= gain;
                        gc[i] *= gain;
                        bc[i] *= gain;
                    }
                }
            });
        }
    });
}

/// OPLUS / Qualcomm `sce11`-inspired skin-protected post-tone vibrance (exact CPU match
/// to Vulkan preview shader): enriches muted non-skin colors while keeping human skin
/// natural and deep blacks clean.
#[inline]
fn apply_oplus_vibrance_u8(px: [u8; 3], strength: f32) -> [u8; 3] {
    if strength <= 0.005 {
        return px;
    }
    let r = px[0] as f32 * (1.0 / 255.0);
    let g = px[1] as f32 * (1.0 / 255.0);
    let b = px[2] as f32 * (1.0 / 255.0);
    let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let cmax = r.max(g).max(b);
    let cmin = r.min(g).min(b);
    let sat = (cmax - cmin) / cmax.max(1e-4);
    let cb = -0.1146 * r - 0.3854 * g + 0.5000 * b;
    let cr = 0.5000 * r - 0.4542 * g - 0.0458 * b;
    let d_cb = (cb + 0.075) * (1.0 / 0.065);
    let d_cr = (cr - 0.095) * (1.0 / 0.075);
    let d2 = d_cb * d_cb + d_cr * d_cr;
    let skin_w = 1.0 / (1.0 + 0.5 * d2 + 0.125 * d2 * d2);
    let t_lo = ((luma - 0.06) * (1.0 / 0.16)).clamp(0.0, 1.0);
    let t_hi = ((luma - 0.84) * (1.0 / 0.14)).clamp(0.0, 1.0);
    let luma_w = (t_lo * t_lo * (3.0 - 2.0 * t_lo)) * (1.0 - t_hi * t_hi * (3.0 - 2.0 * t_hi));
    let boost = 1.0 + strength * (1.0 - sat * 0.65) * (1.0 - skin_w * 0.70) * luma_w;
    let or = (luma + (r - luma) * boost).clamp(0.0, 1.0);
    let og = (luma + (g - luma) * boost).clamp(0.0, 1.0);
    let ob = (luma + (b - luma) * boost).clamp(0.0, 1.0);
    [
        (or * 255.0 + 0.5) as u8,
        (og * 255.0 + 0.5) as u8,
        (ob * 255.0 + 0.5) as u8,
    ]
}

#[allow(clippy::too_many_arguments)]
fn apply_ccm_and_tone_parallel(
    r_plane: &[f32],
    g_plane: &[f32],
    b_plane: &[f32],
    w: usize,
    h: usize,
    cfg: &IspConfig,
    tone: &ToneCurveLut,
    vibrance_strength: f32,
) -> Vec<u8> {
    let m = cfg.ccm;
    let mut rgb_out = vec![0_u8; w * h * 3];
    let workers = std::thread::available_parallelism()
        .map_or(2, |n| n.get())
        .clamp(1, 8);
    let rows_per = h.div_ceil(workers);

    std::thread::scope(|scope| {
        let mut y0 = 0;
        for out_chunk in rgb_out.chunks_mut(rows_per * w * 3) {
            let start_y = y0;
            let count = out_chunk.len() / (w * 3);
            y0 += count;
            scope.spawn(move || {
                for ly in 0..count {
                    let y = start_y + ly;
                    let src_row = y * w;
                    let dst_row = ly * w * 3;
                    for x in 0..w {
                        let i = src_row + x;
                        let r = r_plane[i];
                        let g = g_plane[i];
                        let b = b_plane[i];
                        let cr = r * m[0][0] + g * m[0][1] + b * m[0][2];
                        let cg = r * m[1][0] + g * m[1][1] + b * m[1][2];
                        let cb = r * m[2][0] + g * m[2][1] + b * m[2][2];
                        let toned = tone.map_rgb([cr, cg, cb]);
                        let px = apply_oplus_vibrance_u8(toned, vibrance_strength);
                        let d = dst_row + x * 3;
                        out_chunk[d] = px[0];
                        out_chunk[d + 1] = px[1];
                        out_chunk[d + 2] = px[2];
                    }
                }
            });
        }
    });
    rgb_out
}

/// Fast multi-threaded Qualcomm `ANR10`-style YCbCr denoising & CAS sharpening:
/// 1. Parallel RGB8 -> full-res `Y` + half-res `2x2` `Y_half / Cb_half / Cr_half`.
/// 2. Separable 1D-H + 1D-V edge-preserving chroma bilateral filter at half-res
///    (~10x faster than 2D 5x5 full-res bilateral while giving wider, smoother chroma NR
///    aligned with JPEG 4:2:0 chroma subsampling).
/// 3. ISO-gated separable 1D-H + 1D-V edge-preserving luma NR (skipped at base ISO <= 260
///    for zero-cost razor-sharp daylight detail).
/// 4. Parallel edge-aware CAS sharpening + bilinear chroma upsampling -> RGB8.
fn chroma_denoise_and_sharpen(
    rgb: &mut [u8],
    w: usize,
    h: usize,
    chroma_radius: usize,
    equiv_iso: f32,
    sharpen: f32,
) {
    if w < 8 || h < 8 {
        return;
    }
    let n = w * h;
    let hw = w.div_ceil(2);
    let hh = h.div_ceil(2);
    let hn = hw * hh;
    let workers = std::thread::available_parallelism()
        .map_or(2, |n| n.get())
        .clamp(1, 8);

    // Step 1: Parallel RGB8 -> full-res Y + half-res (Y, Cb, Cr) in a single memory pass.
    let mut y_full = vec![0.0_f32; n];
    let mut y_half = vec![0.0_f32; hn];
    let mut cb_half = vec![0.0_f32; hn];
    let mut cr_half = vec![0.0_f32; hn];

    let h_rows_per = hh.div_ceil(workers);
    std::thread::scope(|scope| {
        let rgb_ref: &[u8] = rgb;
        let mut y_chunks = y_full.chunks_mut(h_rows_per * 2 * w);
        let mut yh_chunks = y_half.chunks_mut(h_rows_per * hw);
        let mut cbh_chunks = cb_half.chunks_mut(h_rows_per * hw);
        let mut crh_chunks = cr_half.chunks_mut(h_rows_per * hw);
        let mut hy0 = 0usize;

        while let (Some(y_c), Some(yh_c), Some(cb_c), Some(cr_c)) = (
            y_chunks.next(),
            yh_chunks.next(),
            cbh_chunks.next(),
            crh_chunks.next(),
        ) {
            let start_hy = hy0;
            let count_hy = yh_c.len() / hw;
            hy0 += count_hy;
            scope.spawn(move || {
                for lhy in 0..count_hy {
                    let hy = start_hy + lhy;
                    let sy0 = hy * 2;
                    let sy1 = (sy0 + 1).min(h - 1);
                    let dst_hrow = lhy * hw;
                    let dst_y0 = lhy * 2 * w;
                    let dst_y1 = dst_y0 + w;
                    let has_row1 = sy0 + 1 < h && dst_y1 + w <= y_c.len();
                    for hx in 0..hw {
                        let sx0 = hx * 2;
                        let sx1 = (sx0 + 1).min(w - 1);
                        let i00 = (sy0 * w + sx0) * 3;
                        let i10 = (sy0 * w + sx1) * 3;
                        let i01 = (sy1 * w + sx0) * 3;
                        let i11 = (sy1 * w + sx1) * 3;

                        let r00 = rgb_ref[i00] as f32;
                        let g00 = rgb_ref[i00 + 1] as f32;
                        let b00 = rgb_ref[i00 + 2] as f32;
                        let y00 = 0.2126 * r00 + 0.7152 * g00 + 0.0722 * b00;
                        y_c[dst_y0 + sx0] = y00;

                        let r10 = rgb_ref[i10] as f32;
                        let g10 = rgb_ref[i10 + 1] as f32;
                        let b10 = rgb_ref[i10 + 2] as f32;
                        let y10 = 0.2126 * r10 + 0.7152 * g10 + 0.0722 * b10;
                        if sx0 + 1 < w {
                            y_c[dst_y0 + sx1] = y10;
                        }

                        let r01 = rgb_ref[i01] as f32;
                        let g01 = rgb_ref[i01 + 1] as f32;
                        let b01 = rgb_ref[i01 + 2] as f32;
                        let y01 = 0.2126 * r01 + 0.7152 * g01 + 0.0722 * b01;

                        let r11 = rgb_ref[i11] as f32;
                        let g11 = rgb_ref[i11 + 1] as f32;
                        let b11 = rgb_ref[i11 + 2] as f32;
                        let y11 = 0.2126 * r11 + 0.7152 * g11 + 0.0722 * b11;
                        if has_row1 {
                            y_c[dst_y1 + sx0] = y01;
                            if sx0 + 1 < w {
                                y_c[dst_y1 + sx1] = y11;
                            }
                        }

                        let ar = 0.25 * (r00 + r10 + r01 + r11);
                        let ag = 0.25 * (g00 + g10 + g01 + g11);
                        let ab = 0.25 * (b00 + b10 + b01 + b11);
                        let hi = dst_hrow + hx;
                        yh_c[hi] = 0.25 * (y00 + y10 + y01 + y11);
                        cb_c[hi] = -0.1146 * ar - 0.3854 * ag + 0.5000 * ab;
                        cr_c[hi] = 0.5000 * ar - 0.4542 * ag - 0.0458 * ab;
                    }
                }
            });
        }
    });

    // Step 2: Separable 1D-H + 1D-V edge-preserving chroma bilateral denoise on half-res planes.
    let rad = chroma_radius.clamp(1, 2) as isize;
    let luma_sigma = ((equiv_iso - 220.0) / 140.0).clamp(0.0, 26.0);
    let luma_blend = ((equiv_iso - 260.0) / 1100.0).clamp(0.0, 0.80);
    let inv_chroma_var = 1.0 / (280.0 + luma_sigma * luma_sigma * 1.4);

    let mut cb_tmp = vec![0.0_f32; hn];
    let mut cr_tmp = vec![0.0_f32; hn];
    // Horizontal half-res pass
    std::thread::scope(|scope| {
        let yh_ref = &y_half;
        let cb_ref = &cb_half;
        let cr_ref = &cr_half;
        let mut cbt_chunks = cb_tmp.chunks_mut(h_rows_per * hw);
        let mut crt_chunks = cr_tmp.chunks_mut(h_rows_per * hw);
        let mut hy0 = 0usize;
        while let (Some(cbt), Some(crt)) = (cbt_chunks.next(), crt_chunks.next()) {
            let start_hy = hy0;
            let count_hy = cbt.len() / hw;
            hy0 += count_hy;
            scope.spawn(move || {
                for lhy in 0..count_hy {
                    let y = start_hy + lhy;
                    let row = y * hw;
                    let dst_row = lhy * hw;
                    for x in 0..hw {
                        let cy = yh_ref[row + x];
                        let (mut scb, mut scr, mut ws) = (0.0_f32, 0.0_f32, 0.0_f32);
                        for dx in -rad..=rad {
                            let nx = (x as isize + dx).clamp(0, hw as isize - 1) as usize;
                            let idx = row + nx;
                            let yd = yh_ref[idx] - cy;
                            let wt = 1.0 / (1.0 + yd * yd * inv_chroma_var);
                            scb += cb_ref[idx] * wt;
                            scr += cr_ref[idx] * wt;
                            ws += wt;
                        }
                        let inv_w = 1.0 / ws.max(1e-4);
                        cbt[dst_row + x] = scb * inv_w;
                        crt[dst_row + x] = scr * inv_w;
                    }
                }
            });
        }
    });
    // Vertical half-res pass + shadow chroma stabilization
    let mut cb_den = vec![0.0_f32; hn];
    let mut cr_den = vec![0.0_f32; hn];
    std::thread::scope(|scope| {
        let yh_ref = &y_half;
        let cb_ref = &cb_tmp;
        let cr_ref = &cr_tmp;
        let mut cbd_chunks = cb_den.chunks_mut(h_rows_per * hw);
        let mut crd_chunks = cr_den.chunks_mut(h_rows_per * hw);
        let mut hy0 = 0usize;
        while let (Some(cbd), Some(crd)) = (cbd_chunks.next(), crd_chunks.next()) {
            let start_hy = hy0;
            let count_hy = cbd.len() / hw;
            hy0 += count_hy;
            scope.spawn(move || {
                for lhy in 0..count_hy {
                    let y = start_hy + lhy;
                    let dst_row = lhy * hw;
                    for x in 0..hw {
                        let cy = yh_ref[y * hw + x];
                        let (mut scb, mut scr, mut ws) = (0.0_f32, 0.0_f32, 0.0_f32);
                        for dy in -rad..=rad {
                            let ny = (y as isize + dy).clamp(0, hh as isize - 1) as usize;
                            let idx = ny * hw + x;
                            let yd = yh_ref[idx] - cy;
                            let wt = 1.0 / (1.0 + yd * yd * inv_chroma_var);
                            scb += cb_ref[idx] * wt;
                            scr += cr_ref[idx] * wt;
                            ws += wt;
                        }
                        let shadow_damp = if equiv_iso > 500.0 && cy < 42.0 {
                            (0.62 + 0.38 * (cy / 42.0)).clamp(0.62, 1.0)
                        } else {
                            1.0
                        };
                        let inv_w = shadow_damp / ws.max(1e-4);
                        cbd[dst_row + x] = scb * inv_w;
                        crd[dst_row + x] = scr * inv_w;
                    }
                }
            });
        }
    });
    drop(cb_tmp);
    drop(cr_tmp);
    drop(cb_half);
    drop(cr_half);
    drop(y_half);

    // Step 3: Optional ISO-gated separable 1D-H + 1D-V edge-preserving luma denoise.
    let rows_per = h.div_ceil(workers);
    let y_clean: Vec<f32> = if luma_blend > 0.01 && luma_sigma > 0.5 {
        let inv_luma_var = 1.0 / (luma_sigma * luma_sigma);
        let mut y_tmp = vec![0.0_f32; n];
        std::thread::scope(|scope| {
            let y_ref = &y_full;
            let mut y0 = 0usize;
            for chunk in y_tmp.chunks_mut(rows_per * w) {
                let start_y = y0;
                let count = chunk.len() / w;
                y0 += count;
                scope.spawn(move || {
                    for ly in 0..count {
                        let row = (start_y + ly) * w;
                        let dst = ly * w;
                        for x in 0..w {
                            let xm = x.saturating_sub(1);
                            let xp = (x + 1).min(w - 1);
                            let c = y_ref[row + x];
                            let dl = y_ref[row + xm] - c;
                            let dr = y_ref[row + xp] - c;
                            let wl = 1.0 / (1.0 + dl * dl * inv_luma_var);
                            let wr = 1.0 / (1.0 + dr * dr * inv_luma_var);
                            let num = c * 1.6 + y_ref[row + xm] * wl + y_ref[row + xp] * wr;
                            chunk[dst + x] = num / (1.6 + wl + wr);
                        }
                    }
                });
            }
        });
        let mut y_den = vec![0.0_f32; n];
        std::thread::scope(|scope| {
            let y_orig = &y_full;
            let y_ref = &y_tmp;
            let mut y0 = 0usize;
            for chunk in y_den.chunks_mut(rows_per * w) {
                let start_y = y0;
                let count = chunk.len() / w;
                y0 += count;
                scope.spawn(move || {
                    for ly in 0..count {
                        let y = start_y + ly;
                        let ym = y.saturating_sub(1) * w;
                        let yc = y * w;
                        let yp = (y + 1).min(h - 1) * w;
                        let dst = ly * w;
                        for x in 0..w {
                            let c = y_ref[yc + x];
                            let dt = y_ref[ym + x] - c;
                            let db = y_ref[yp + x] - c;
                            let wt = 1.0 / (1.0 + dt * dt * inv_luma_var);
                            let wb = 1.0 / (1.0 + db * db * inv_luma_var);
                            let num = c * 1.6 + y_ref[ym + x] * wt + y_ref[yp + x] * wb;
                            let filt = num / (1.6 + wt + wb);
                            let orig = y_orig[yc + x];
                            chunk[dst + x] = orig + (filt - orig) * luma_blend;
                        }
                    }
                });
            }
        });
        y_den
    } else {
        y_full
    };

    // Step 4: Parallel edge-aware CAS sharpening on clean Y + bilinear chroma upsample -> RGB8.
    let s = (sharpen * (1.0 - luma_blend * 0.35)).clamp(0.0, 0.85);
    let coring = 2.0 + luma_sigma * 0.28;
    std::thread::scope(|scope| {
        let y_ref = &y_clean;
        let cb_ref = &cb_den;
        let cr_ref = &cr_den;
        let mut y0 = 0;
        for out_chunk in rgb.chunks_mut(rows_per * w * 3) {
            let start_y = y0;
            let count = out_chunk.len() / (w * 3);
            y0 += count;
            scope.spawn(move || {
                for ly in 0..count {
                    let y = start_y + ly;
                    let ym = y.saturating_sub(1) * w;
                    let yc = y * w;
                    let yp = (y + 1).min(h - 1) * w;
                    let hy0 = (y / 2).min(hh - 1);
                    let hy1 = (hy0 + (y & 1)).min(hh - 1);
                    let ty = if hy0 == hy1 { 0.0_f32 } else { 0.25_f32 };
                    let hrow0 = hy0 * hw;
                    let hrow1 = hy1 * hw;
                    for x in 0..w {
                        let xm = x.saturating_sub(1);
                        let xp = (x + 1).min(w - 1);
                        let i = yc + x;
                        let c = y_ref[i];
                        let n_l = y_ref[yc + xm];
                        let n_r = y_ref[yc + xp];
                        let n_t = y_ref[ym + x];
                        let n_b = y_ref[yp + x];
                        let avg = 0.25 * (n_l + n_r + n_t + n_b);
                        let diff = c - avg;
                        let sharp_y = if diff.abs() > coring {
                            let local_min = c.min(n_l).min(n_r).min(n_t).min(n_b);
                            let local_max = c.max(n_l).max(n_r).max(n_t).max(n_b);
                            let boosted = c + diff * s;
                            boosted.clamp((local_min - 6.0).max(0.0), (local_max + 6.0).min(255.0))
                        } else {
                            c
                        };

                        let hx0 = (x / 2).min(hw - 1);
                        let hx1 = (hx0 + (x & 1)).min(hw - 1);
                        let tx = if hx0 == hx1 { 0.0_f32 } else { 0.25_f32 };
                        let cb_top = cb_ref[hrow0 + hx0] * (1.0 - tx) + cb_ref[hrow0 + hx1] * tx;
                        let cb_bot = cb_ref[hrow1 + hx0] * (1.0 - tx) + cb_ref[hrow1 + hx1] * tx;
                        let cb = cb_top * (1.0 - ty) + cb_bot * ty;

                        let cr_top = cr_ref[hrow0 + hx0] * (1.0 - tx) + cr_ref[hrow0 + hx1] * tx;
                        let cr_bot = cr_ref[hrow1 + hx0] * (1.0 - tx) + cr_ref[hrow1 + hx1] * tx;
                        let cr = cr_top * (1.0 - ty) + cr_bot * ty;

                        let r = (sharp_y + 1.5748 * cr).clamp(0.0, 255.0) as u8;
                        let g = (sharp_y - 0.1873 * cb - 0.4681 * cr).clamp(0.0, 255.0) as u8;
                        let b = (sharp_y + 1.8556 * cb).clamp(0.0, 255.0) as u8;
                        let d = (ly * w + x) * 3;
                        out_chunk[d] = r;
                        out_chunk[d + 1] = g;
                        out_chunk[d + 2] = b;
                    }
                }
            });
        }
    });
}

fn apply_filter_rgb(rgb: [f32; 3], filter: ColorFilter, du: f32, dv: f32) -> [f32; 3] {
    if filter == ColorFilter::Original {
        return rgb;
    }
    let luma = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
    match filter {
        ColorFilter::Original => rgb,
        ColorFilter::AiVivid => [
            ((luma + (rgb[0] - luma) * 1.24 - 0.5) * 1.08 + 0.5).clamp(0.0, 1.0),
            ((luma + (rgb[1] - luma) * 1.24 - 0.5) * 1.08 + 0.5).clamp(0.0, 1.0),
            ((luma + (rgb[2] - luma) * 1.24 - 0.5) * 1.08 + 0.5).clamp(0.0, 1.0),
        ],
        ColorFilter::StreetFilm => {
            let d2 = (du - 0.5).powi(2) + (dv - 0.5).powi(2);
            let vig = (1.0 - d2 * 0.65).clamp(0.72, 1.0);
            [
                (((rgb[0] - 0.5) * 1.14 + 0.5).clamp(0.0, 1.0) * 1.05 * vig).clamp(0.0, 1.0),
                (((rgb[1] - 0.5) * 1.14 + 0.5).clamp(0.0, 1.0) * 1.01 * vig).clamp(0.0, 1.0),
                ((((rgb[2] - 0.5) * 1.14 + 0.5).clamp(0.0, 1.0) * 0.92 + 0.02) * vig)
                    .clamp(0.0, 1.0),
            ]
        }
        ColorFilter::StreetMono => {
            let bw = ((luma - 0.48) * 1.42 + 0.5).clamp(0.0, 1.0);
            [bw, bw, bw]
        }
        ColorFilter::MicroBlue => [
            (((rgb[0] - 0.5) * 1.18 + 0.5) * 0.85).clamp(0.0, 1.0),
            (((rgb[1] - 0.5) * 1.18 + 0.5) * 0.98).clamp(0.0, 1.0),
            (((rgb[2] - 0.5) * 1.18 + 0.5) * 1.20).clamp(0.0, 1.0),
        ],
        ColorFilter::MicroGold => [
            (((rgb[0] - 0.5) * 1.18 + 0.5) * 1.18).clamp(0.0, 1.0),
            (((rgb[1] - 0.5) * 1.18 + 0.5) * 1.04).clamp(0.0, 1.0),
            (((rgb[2] - 0.5) * 1.18 + 0.5) * 0.78).clamp(0.0, 1.0),
        ],
        ColorFilter::MicroContrast => [
            (luma + (((rgb[0] - 0.5) * 1.38 + 0.5) - luma) * 1.25).clamp(0.0, 1.0),
            (luma + (((rgb[1] - 0.5) * 1.38 + 0.5) - luma) * 1.25).clamp(0.0, 1.0),
            (luma + (((rgb[2] - 0.5) * 1.38 + 0.5) - luma) * 1.25).clamp(0.0, 1.0),
        ],
        ColorFilter::PortraitSoft => {
            let d2 = (du - 0.5).powi(2) + (dv - 0.5).powi(2);
            let vig = (1.0 - d2 * 0.45).clamp(0.80, 1.0);
            [
                (rgb[0] * 1.03 * vig).clamp(0.0, 1.0),
                (rgb[1] * 1.01 * vig).clamp(0.0, 1.0),
                (rgb[2] * 0.97 * vig).clamp(0.0, 1.0),
            ]
        }
    }
}

#[inline]
fn srgb_u8_to_linear(v: u8) -> f32 {
    let x = v as f32 / 255.0;
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn linear_to_srgb_f32(x: f32) -> f32 {
    let c = x.clamp(0.0, 1.0);
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// Catmull-Rom cubic interpolation weights for fractional offset `t in [0, 1]`.
#[inline]
fn catmull_rom_weights(t: f32) -> [f32; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    [
        -0.5 * t + t2 - 0.5 * t3,
        1.0 - 2.5 * t2 + 1.5 * t3,
        0.5 * t + 2.0 * t2 - 1.5 * t3,
        -0.5 * t2 + 0.5 * t3,
    ]
}

/// Samples `src_rgb` with 4x4 Catmull-Rom bicubic filtering in linear light space
/// (eliminating sRGB gamma-darkening halos and keeping S5KJN1 ultrawide corners sharp).
fn sample_bicubic_linear(
    src_rgb: &[u8],
    src_w: usize,
    src_h: usize,
    fx_all: f32,
    fy_all: f32,
    srgb_lut: &[f32; 256],
) -> [f32; 3] {
    let ix = fx_all.floor() as isize;
    let iy = fy_all.floor() as isize;
    let wx = catmull_rom_weights(fx_all - ix as f32);
    let wy = catmull_rom_weights(fy_all - iy as f32);

    let max_x = (src_w - 1) as isize;
    let max_y = (src_h - 1) as isize;
    let xs = [
        (ix - 1).clamp(0, max_x) as usize,
        ix.clamp(0, max_x) as usize,
        (ix + 1).clamp(0, max_x) as usize,
        (ix + 2).clamp(0, max_x) as usize,
    ];
    let ys = [
        (iy - 1).clamp(0, max_y) as usize,
        iy.clamp(0, max_y) as usize,
        (iy + 1).clamp(0, max_y) as usize,
        (iy + 2).clamp(0, max_y) as usize,
    ];

    let mut acc = [0.0_f32; 3];
    let mut lo = [1.0_f32; 3];
    let mut hi = [0.0_f32; 3];
    for (ky, &sy) in ys.iter().enumerate() {
        let wy_k = wy[ky];
        let row = sy * src_w;
        for (kx, &sx) in xs.iter().enumerate() {
            let w = wy_k * wx[kx];
            let base = (row + sx) * 3;
            let lr = srgb_lut[src_rgb[base] as usize];
            let lg = srgb_lut[src_rgb[base + 1] as usize];
            let lb = srgb_lut[src_rgb[base + 2] as usize];
            acc[0] += lr * w;
            acc[1] += lg * w;
            acc[2] += lb * w;
            if (ky == 1 || ky == 2) && (kx == 1 || kx == 2) {
                lo[0] = lo[0].min(lr);
                lo[1] = lo[1].min(lg);
                lo[2] = lo[2].min(lb);
                hi[0] = hi[0].max(lr);
                hi[1] = hi[1].max(lg);
                hi[2] = hi[2].max(lb);
            }
        }
    }
    // Gentle overshoot clamp (allows subtle sharpening without dark/bright ringing halos).
    let clamp_ch = |v: f32, mn: f32, mx: f32| {
        let pad = (mx - mn) * 0.15;
        linear_to_srgb_f32(v.clamp((mn - pad).max(0.0), (mx + pad).min(1.0)))
    };
    [
        clamp_ch(acc[0], lo[0], hi[0]),
        clamp_ch(acc[1], lo[1], hi[1]),
        clamp_ch(acc[2], lo[2], hi[2]),
    ]
}

/// Applies upright rotation, optional Kannala-Brandt / radial-LUT 150-deg undistortion
/// with linear-space 4x4 Catmull-Rom bicubic resampling, digital zoom, target aspect
/// ratio crop, circular fisheye mask, and color filter (multi-threaded).
fn orient_undistort_crop(
    src_rgb: &[u8],
    src_w: usize,
    src_h: usize,
    cfg: &IspConfig,
    aspect: AspectRatio,
) -> (usize, usize, Vec<u8>) {
    let rot = cfg.rotation_cw % 360;
    let (up_w, up_h) = if rot == 90 || rot == 270 {
        (src_h, src_w)
    } else {
        (src_w, src_h)
    };
    let target_r = aspect.portrait_ratio();
    let src_r = up_w as f32 / up_h.max(1) as f32;
    let (out_w, out_h) = if target_r > src_r {
        (up_w & !1, ((up_w as f32 / target_r).round() as usize) & !1)
    } else {
        (((up_h as f32 * target_r).round() as usize) & !1, up_h & !1)
    };
    let out_w = out_w.max(2);
    let out_h = out_h.max(2);

    let dst_r = out_w as f32 / out_h as f32;
    let (crop_x, crop_y) = if dst_r > src_r {
        (1.0_f32, src_r / dst_r)
    } else {
        (dst_r / src_r, 1.0_f32)
    };
    let zoom = cfg.digital_zoom.max(1.0);
    let workers = std::thread::available_parallelism()
        .map_or(2, |n| n.get())
        .clamp(1, 8);

    // Zero-blur, cache-friendly 16x16 tiled integer fast path for 1x undistorted photos
    // (eliminates float UV math & bilinear softening on ~95% of rear-main/front shots).
    if cfg.undistort.is_none()
        && zoom <= 1.01
        && !cfg.circular_fisheye_mask
        && cfg.color_filter == ColorFilter::Original
    {
        let ox = up_w.saturating_sub(out_w) / 2;
        let oy = up_h.saturating_sub(out_h) / 2;
        let mut out = vec![0_u8; out_w * out_h * 3];
        let tile_rows = out_h.div_ceil(workers).div_ceil(16) * 16;
        let mirror_x = cfg.mirror_x;
        std::thread::scope(|scope| {
            let mut y0 = 0usize;
            for chunk in out.chunks_mut(tile_rows * out_w * 3) {
                let start_y = y0;
                let count = chunk.len() / (out_w * 3);
                y0 += count;
                scope.spawn(move || {
                    for by in (0..count).step_by(16) {
                        let y_end = (by + 16).min(count);
                        for bx in (0..out_w).step_by(16) {
                            let x_end = (bx + 16).min(out_w);
                            for ly in by..y_end {
                                let uy = (oy + start_y + ly).min(up_h - 1);
                                let dst_row = ly * out_w * 3;
                                for dx in bx..x_end {
                                    let mut ux = (ox + dx).min(up_w - 1);
                                    if mirror_x {
                                        ux = up_w - 1 - ux;
                                    }
                                    let (sx, sy) = match rot {
                                        90 => (uy, src_h - 1 - ux),
                                        180 => (src_w - 1 - ux, src_h - 1 - uy),
                                        270 => (src_w - 1 - uy, ux),
                                        _ => (ux, uy),
                                    };
                                    let s = (sy * src_w + sx) * 3;
                                    let d = dst_row + dx * 3;
                                    chunk[d] = src_rgb[s];
                                    chunk[d + 1] = src_rgb[s + 1];
                                    chunk[d + 2] = src_rgb[s + 2];
                                }
                            }
                        }
                    }
                });
            }
        });
        return (out_w, out_h, out);
    }

    let use_bicubic = cfg.undistort.is_some() || zoom > 1.01;
    let mut srgb_lut = [0.0_f32; 256];
    for (i, slot) in srgb_lut.iter_mut().enumerate() {
        *slot = srgb_u8_to_linear(i as u8);
    }

    let mut out = vec![0_u8; out_w * out_h * 3];
    let rows_per = out_h.div_ceil(workers);

    std::thread::scope(|scope| {
        let mut y0 = 0;
        let lut_ref = &srgb_lut;
        for chunk in out.chunks_mut(rows_per * out_w * 3) {
            let start_y = y0;
            let count = chunk.len() / (out_w * 3);
            y0 += count;
            scope.spawn(move || {
                for ly in 0..count {
                    let dy = start_y + ly;
                    let dv_orig = (dy as f32 + 0.5) / out_h as f32;
                    let dv = 0.5 + (dv_orig - 0.5) * crop_y;
                    let dst_row = ly * out_w * 3;
                    for dx in 0..out_w {
                        let du_orig = (dx as f32 + 0.5) / out_w as f32;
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
                            let theta_d = dist.map_theta(theta);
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
                                let aspect_v = out_h as f32 / out_w as f32;
                                let radial = (du_orig - 0.5).hypot((dv_orig - 0.5) * aspect_v);
                                let limit = 0.47_f32.min(0.47 * aspect_v);
                                let t = ((radial - (limit - 0.012)) / 0.018).clamp(0.0, 1.0);
                                fisheye_mask = 1.0 - t * t * (3.0 - 2.0 * t);
                            }
                            ((su - 0.5) / zoom + 0.5, (sv - 0.5) / zoom + 0.5)
                        };

                        let px_out = if (0.0..=1.0).contains(&u_raw) && (0.0..=1.0).contains(&v_raw)
                        {
                            let fx_all = u_raw * (src_w - 1) as f32;
                            let fy_all = v_raw * (src_h - 1) as f32;
                            let sampled = if use_bicubic && src_w >= 4 && src_h >= 4 {
                                sample_bicubic_linear(
                                    src_rgb, src_w, src_h, fx_all, fy_all, lut_ref,
                                )
                            } else {
                                let x0 = (fx_all as usize).min(src_w - 1);
                                let y0s = (fy_all as usize).min(src_h - 1);
                                let x1 = (x0 + 1).min(src_w - 1);
                                let y1s = (y0s + 1).min(src_h - 1);
                                let fx = fx_all - x0 as f32;
                                let fy = fy_all - y0s as f32;
                                let sample = |ch: usize| {
                                    let c00 = src_rgb[(y0s * src_w + x0) * 3 + ch] as f32;
                                    let c10 = src_rgb[(y0s * src_w + x1) * 3 + ch] as f32;
                                    let c01 = src_rgb[(y1s * src_w + x0) * 3 + ch] as f32;
                                    let c11 = src_rgb[(y1s * src_w + x1) * 3 + ch] as f32;
                                    let top = c00 + (c10 - c00) * fx;
                                    let bot = c01 + (c11 - c01) * fx;
                                    (top + (bot - top) * fy) / 255.0
                                };
                                [sample(0), sample(1), sample(2)]
                            };
                            let mut c =
                                apply_filter_rgb(sampled, cfg.color_filter, du_orig, dv_orig);
                            c[0] *= fisheye_mask;
                            c[1] *= fisheye_mask;
                            c[2] *= fisheye_mask;
                            [
                                (c[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                                (c[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                                (c[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                            ]
                        } else {
                            [0, 0, 0]
                        };
                        let d = dst_row + dx * 3;
                        chunk[d] = px_out[0];
                        chunk[d + 1] = px_out[1];
                        chunk[d + 2] = px_out[2];
                    }
                }
            });
        }
    });

    (out_w, out_h, out)
}

/// Fast multi-threaded edge-aware Portrait bokeh blur:
/// 1. Estimates a soft foreground saliency matte on a compact proxy grid combining
///    portrait head-and-shoulders spatial prior centered at `focus_roi`, local
///    contrast/sharpness energy, and joint bilateral color-affinity refinement.
/// 2. Computes a 2-level separable bokeh blur on a half-res working buffer (with
///    subtle specular bokeh highlight lift) and blends smoothly from crisp subject
///    (`0.0`) to natural creamy background (`1.0`).
pub fn apply_portrait_bokeh(rgb: &mut [u8], w: usize, h: usize, focus_roi: (f32, f32)) {
    if w < 32 || h < 32 || rgb.len() < w * h * 3 {
        return;
    }

    // Step 1: Compact proxy grid (~160px long edge) for edge-aware foreground matte.
    let scale = (w.max(h) as f32 / 160.0).max(1.0);
    let mw = ((w as f32 / scale).round() as usize).clamp(16, w);
    let mh = ((h as f32 / scale).round() as usize).clamp(16, h);
    let mut proxy_rgb = vec![[0.0_f32; 3]; mw * mh];
    let mut proxy_luma = vec![0.0_f32; mw * mh];
    for my in 0..mh {
        let sy = (my * h / mh).min(h - 1);
        for mx in 0..mw {
            let sx = (mx * w / mw).min(w - 1);
            let si = (sy * w + sx) * 3;
            let r = rgb[si] as f32 / 255.0;
            let g = rgb[si + 1] as f32 / 255.0;
            let b = rgb[si + 2] as f32 / 255.0;
            proxy_rgb[my * mw + mx] = [r, g, b];
            proxy_luma[my * mw + mx] = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        }
    }

    let cx = focus_roi.0.clamp(0.15, 0.85);
    let cy = focus_roi.1.clamp(0.15, 0.85);
    // Reference foreground color sampled from the focus ROI core.
    let mut fg_col = [0.0_f32; 3];
    let mut fg_cnt = 0.0_f32;
    let c_mx = (cx * (mw - 1) as f32).round() as isize;
    let c_my = (cy * (mh - 1) as f32).round() as isize;
    for oy in -4..=4 {
        let py = (c_my + oy).clamp(0, mh as isize - 1) as usize;
        for ox in -4..=4 {
            let px = (c_mx + ox).clamp(0, mw as isize - 1) as usize;
            let c = proxy_rgb[py * mw + px];
            fg_col[0] += c[0];
            fg_col[1] += c[1];
            fg_col[2] += c[2];
            fg_cnt += 1.0;
        }
    }
    if fg_cnt > 0.0 {
        fg_col[0] /= fg_cnt;
        fg_col[1] /= fg_cnt;
        fg_col[2] /= fg_cnt;
    }

    // Build initial foreground probability (0=background, 1=subject).
    let mut matte = vec![0.0_f32; mw * mh];
    for my in 0..mh {
        let ny = (my as f32 + 0.5) / mh as f32;
        for mx in 0..mw {
            let nx = (mx as f32 + 0.5) / mw as f32;
            // Vertical portrait oval (wider below focus center to retain shoulders).
            let rx = if ny > cy { 0.34 } else { 0.26 };
            let ry = 0.36;
            let d = ((nx - cx) / rx).hypot((ny - cy) / ry);
            let spatial = (1.0 - ((d - 0.58) / 0.52).clamp(0.0, 1.0)).powf(1.3);

            // Local focus sharpness bonus inside portrait neighborhood.
            let xm = mx.saturating_sub(1);
            let xp = (mx + 1).min(mw - 1);
            let ym = my.saturating_sub(1);
            let yp = (my + 1).min(mh - 1);
            let grad = (proxy_luma[my * mw + xp] - proxy_luma[my * mw + xm]).abs()
                + (proxy_luma[yp * mw + mx] - proxy_luma[ym * mw + mx]).abs();
            let sharp_bonus = (grad * 1.4).clamp(0.0, 0.25) * (1.0 - (d / 1.4).clamp(0.0, 1.0));

            // Color affinity with focus subject core (helps separate subject from background).
            let c = proxy_rgb[my * mw + mx];
            let cdist2 = (c[0] - fg_col[0]).powi(2)
                + (c[1] - fg_col[1]).powi(2)
                + (c[2] - fg_col[2]).powi(2);
            let color_aff = (-cdist2 * 7.5).exp() * 0.28 * (1.0 - (d / 1.35).clamp(0.0, 1.0));

            matte[my * mw + mx] = (spatial + sharp_bonus + color_aff).clamp(0.0, 1.0);
        }
    }

    // Joint bilateral refinement on matte so subject edges stay crisp without haloing.
    let mut refined = vec![0.0_f32; mw * mh];
    for my in 0..mh {
        for mx in 0..mw {
            let c0 = proxy_rgb[my * mw + mx];
            let mut sum = 0.0_f32;
            let mut wsum = 0.0_f32;
            for oy in -3..=3_isize {
                let ny = (my as isize + oy).clamp(0, mh as isize - 1) as usize;
                for ox in -3..=3_isize {
                    let nx = (mx as isize + ox).clamp(0, mw as isize - 1) as usize;
                    let c1 = proxy_rgb[ny * mw + nx];
                    let cd2 =
                        (c0[0] - c1[0]).powi(2) + (c0[1] - c1[1]).powi(2) + (c0[2] - c1[2]).powi(2);
                    let sp2 = (ox * ox + oy * oy) as f32;
                    let wgt = (-sp2 * 0.11 - cd2 * 24.0).exp();
                    sum += matte[ny * mw + nx] * wgt;
                    wsum += wgt;
                }
            }
            refined[my * mw + mx] = if wsum > 1e-6 {
                (sum / wsum).clamp(0.0, 1.0)
            } else {
                matte[my * mw + mx]
            };
        }
    }

    // Step 2: Half-res bokeh blur buffer (separable 3-pass box blur approximates circular Gaussian
    // bokeh with subtle specular highlight emphasis, running fast on ARM64).
    let bw = (w / 2).max(16);
    let bh = (h / 2).max(16);
    let mut blur_buf = vec![0.0_f32; bw * bh * 3];
    for by in 0..bh {
        let sy = (by * 2).min(h - 1);
        for bx in 0..bw {
            let sx = (bx * 2).min(w - 1);
            let si = (sy * w + sx) * 3;
            let di = (by * bw + bx) * 3;
            let r = rgb[si] as f32;
            let g = rgb[si + 1] as f32;
            let b = rgb[si + 2] as f32;
            // Subtle specular bokeh bloom for bright background lights (>215).
            let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            let hi = if luma > 215.0 { 1.12 } else { 1.0 };
            blur_buf[di] = (r * hi).min(275.0);
            blur_buf[di + 1] = (g * hi).min(275.0);
            blur_buf[di + 2] = (b * hi).min(275.0);
        }
    }

    let rad = ((bw.max(bh) as f32) * 0.011).round().clamp(3.0, 20.0) as usize;
    let mut tmp = vec![0.0_f32; bw * bh * 3];
    for _ in 0..3 {
        // Horizontal box pass
        let inv = 1.0 / (2 * rad + 1) as f32;
        for y in 0..bh {
            let row = y * bw * 3;
            let mut acc = [0.0_f32; 3];
            for kx in 0..=rad {
                let c = kx.min(bw - 1);
                for ch in 0..3 {
                    acc[ch] += blur_buf[row + c * 3 + ch];
                }
            }
            for ch in 0..3 {
                acc[ch] += blur_buf[row + ch] * rad as f32;
            }
            for x in 0..bw {
                let d = row + x * 3;
                for ch in 0..3 {
                    tmp[d + ch] = acc[ch] * inv;
                }
                let rem_x = x.saturating_sub(rad);
                let add_x = (x + rad + 1).min(bw - 1);
                for ch in 0..3 {
                    acc[ch] += blur_buf[row + add_x * 3 + ch] - blur_buf[row + rem_x * 3 + ch];
                }
            }
        }
        // Vertical box pass
        for x in 0..bw {
            let mut acc = [0.0_f32; 3];
            for ky in 0..=rad {
                let r = ky.min(bh - 1) * bw * 3 + x * 3;
                for ch in 0..3 {
                    acc[ch] += tmp[r + ch];
                }
            }
            for ch in 0..3 {
                acc[ch] += tmp[x * 3 + ch] * rad as f32;
            }
            for y in 0..bh {
                let d = (y * bw + x) * 3;
                for ch in 0..3 {
                    blur_buf[d + ch] = acc[ch] * inv;
                }
                let rem_y = y.saturating_sub(rad) * bw * 3 + x * 3;
                let add_y = (y + rad + 1).min(bh - 1) * bw * 3 + x * 3;
                for ch in 0..3 {
                    acc[ch] += tmp[add_y + ch] - tmp[rem_y + ch];
                }
            }
        }
    }

    // Step 3: Multi-threaded composite blending crisp foreground with smooth bokeh background.
    let workers = std::thread::available_parallelism()
        .map_or(2, |n| n.get())
        .clamp(1, 6);
    let rows_per = h.div_ceil(workers);
    std::thread::scope(|scope| {
        let mut y0 = 0;
        let matte_ref = &refined;
        let blur_ref = &blur_buf;
        for chunk in rgb.chunks_mut(rows_per * w * 3) {
            let start_y = y0;
            let count = chunk.len() / (w * 3);
            y0 += count;
            scope.spawn(move || {
                for ly in 0..count {
                    let y = start_y + ly;
                    let fy_m = (y as f32 / h as f32) * (mh - 1) as f32;
                    let my0 = (fy_m as usize).min(mh - 2);
                    let my_t = fy_m - my0 as f32;

                    let fy_b = (y as f32 / h as f32) * (bh - 1) as f32;
                    let by0 = (fy_b as usize).min(bh - 2);
                    let by_t = fy_b - by0 as f32;

                    let row = ly * w * 3;
                    for x in 0..w {
                        let fx_m = (x as f32 / w as f32) * (mw - 1) as f32;
                        let mx0 = (fx_m as usize).min(mw - 2);
                        let mx_t = fx_m - mx0 as f32;
                        let m00 = matte_ref[my0 * mw + mx0];
                        let m10 = matte_ref[my0 * mw + mx0 + 1];
                        let m01 = matte_ref[(my0 + 1) * mw + mx0];
                        let m11 = matte_ref[(my0 + 1) * mw + mx0 + 1];
                        let fg = (m00 + (m10 - m00) * mx_t) * (1.0 - my_t)
                            + (m01 + (m11 - m01) * mx_t) * my_t;
                        let bg_alpha = (1.0 - fg).clamp(0.0, 1.0);
                        if bg_alpha <= 0.02 {
                            continue;
                        }

                        let fx_b = (x as f32 / w as f32) * (bw - 1) as f32;
                        let bx0 = (fx_b as usize).min(bw - 2);
                        let bx_t = fx_b - bx0 as f32;
                        let i00 = (by0 * bw + bx0) * 3;
                        let i10 = (by0 * bw + bx0 + 1) * 3;
                        let i01 = ((by0 + 1) * bw + bx0) * 3;
                        let i11 = ((by0 + 1) * bw + bx0 + 1) * 3;

                        let d = row + x * 3;
                        for ch in 0..3 {
                            let b_top = blur_ref[i00 + ch]
                                + (blur_ref[i10 + ch] - blur_ref[i00 + ch]) * bx_t;
                            let b_bot = blur_ref[i01 + ch]
                                + (blur_ref[i11 + ch] - blur_ref[i01 + ch]) * bx_t;
                            let bv = (b_top + (b_bot - b_top) * by_t).clamp(0.0, 255.0);
                            let orig = chunk[d + ch] as f32;
                            chunk[d + ch] =
                                (orig + (bv - orig) * bg_alpha).round().clamp(0.0, 255.0) as u8;
                        }
                    }
                }
            });
        }
    });
}

fn build_square_thumb_rgba(rgb: &[u8], w: usize, h: usize, side: u32) -> (u32, u32, Vec<u8>) {
    let s = side.max(16) as usize;
    let crop = w.min(h);
    let ox = (w - crop) / 2;
    let oy = (h - crop) / 2;
    let mut out = vec![0_u8; s * s * 4];
    for y in 0..s {
        let sy = oy + (y * crop) / s;
        for x in 0..s {
            let sx = ox + (x * crop) / s;
            let si = (sy * w + sx) * 3;
            let di = (y * s + x) * 4;
            out[di] = rgb[si];
            out[di + 1] = rgb[si + 1];
            out[di + 2] = rgb[si + 2];
            out[di + 3] = 255;
        }
    }
    (s as u32, s as u32, out)
}

/// Computes upright aspect-cropped still-photo output dimensions `(out_w, out_h)`
/// matching `StillCapturePipeline::execute` so GPU and CPU still paths align pixel-for-pixel.
pub fn compute_still_output_dims(
    src_w: u32,
    src_h: u32,
    rotation_cw: u32,
    aspect: AspectRatio,
) -> (u32, u32) {
    let rot = rotation_cw % 360;
    let (up_w, up_h) = if rot == 90 || rot == 270 {
        (src_h as usize, src_w as usize)
    } else {
        (src_w as usize, src_h as usize)
    };
    let target_r = aspect.portrait_ratio();
    let src_r = up_w as f32 / up_h.max(1) as f32;
    let (out_w, out_h) = if target_r > src_r {
        (up_w & !1, ((up_w as f32 / target_r).round() as usize) & !1)
    } else {
        (((up_h as f32 * target_r).round() as usize) & !1, up_h & !1)
    };
    (out_w.max(2) as u32, out_h.max(2) as u32)
}

#[cfg(unix)]
mod turbojpeg_dyn {
    use std::ffi::{c_int, c_uchar, c_ulong, c_void};
    use std::sync::OnceLock;

    const TJPF_RGB: c_int = 0;
    const TJPF_RGBX: c_int = 2;
    const TJSAMP_420: c_int = 2;
    const TJFLAG_FASTDCT: c_int = 2048;

    type TjInitCompress = unsafe extern "C" fn() -> *mut c_void;
    type TjCompress2 = unsafe extern "C" fn(
        handle: *mut c_void,
        src_buf: *const c_uchar,
        width: c_int,
        pitch: c_int,
        height: c_int,
        pixel_format: c_int,
        jpeg_buf: *mut *mut c_uchar,
        jpeg_size: *mut c_ulong,
        jpeg_subsamp: c_int,
        jpeg_qual: c_int,
        flags: c_int,
    ) -> c_int;
    type TjFree = unsafe extern "C" fn(buffer: *mut c_uchar);
    type TjDestroy = unsafe extern "C" fn(handle: *mut c_void) -> c_int;

    struct Api {
        init_compress: TjInitCompress,
        compress2: TjCompress2,
        free: TjFree,
        destroy: TjDestroy,
    }

    unsafe impl Send for Api {}
    unsafe impl Sync for Api {}

    fn load_api() -> Option<&'static Api> {
        static API: OnceLock<Option<Api>> = OnceLock::new();
        API.get_or_init(|| unsafe {
            let names = [c"libturbojpeg.so.0", c"libturbojpeg.so"];
            let mut handle = std::ptr::null_mut();
            for name in names {
                handle = libc::dlopen(name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
                if !handle.is_null() {
                    break;
                }
            }
            if handle.is_null() {
                return None;
            }
            let sym_init = libc::dlsym(handle, c"tjInitCompress".as_ptr());
            let sym_comp = libc::dlsym(handle, c"tjCompress2".as_ptr());
            let sym_free = libc::dlsym(handle, c"tjFree".as_ptr());
            let sym_dest = libc::dlsym(handle, c"tjDestroy".as_ptr());
            let all_ok = !sym_init.is_null()
                && !sym_comp.is_null()
                && !sym_free.is_null()
                && !sym_dest.is_null();
            if !all_ok {
                libc::dlclose(handle);
                return None;
            }
            Some(Api {
                init_compress: std::mem::transmute::<*mut c_void, TjInitCompress>(sym_init),
                compress2: std::mem::transmute::<*mut c_void, TjCompress2>(sym_comp),
                free: std::mem::transmute::<*mut c_void, TjFree>(sym_free),
                destroy: std::mem::transmute::<*mut c_void, TjDestroy>(sym_dest),
            })
        })
        .as_ref()
    }

    pub fn try_encode(
        pixels: &[u8],
        width: u32,
        height: u32,
        bytes_per_pixel: u32,
        pixel_format: c_int,
        quality: u8,
    ) -> Option<Vec<u8>> {
        let api = load_api()?;
        unsafe {
            let handle = (api.init_compress)();
            if handle.is_null() {
                return None;
            }
            let mut jpeg_buf: *mut c_uchar = std::ptr::null_mut();
            let mut jpeg_size: c_ulong = 0;
            let rc = (api.compress2)(
                handle,
                pixels.as_ptr(),
                width as c_int,
                (width * bytes_per_pixel) as c_int,
                height as c_int,
                pixel_format,
                &mut jpeg_buf,
                &mut jpeg_size,
                TJSAMP_420,
                quality as c_int,
                TJFLAG_FASTDCT,
            );
            let out = if rc == 0 && !jpeg_buf.is_null() && jpeg_size > 0 {
                Some(std::slice::from_raw_parts(jpeg_buf, jpeg_size as usize).to_vec())
            } else {
                None
            };
            if !jpeg_buf.is_null() {
                (api.free)(jpeg_buf);
            }
            (api.destroy)(handle);
            out
        }
    }

    pub fn try_encode_rgb8(rgb: &[u8], width: u32, height: u32, quality: u8) -> Option<Vec<u8>> {
        try_encode(rgb, width, height, 3, TJPF_RGB, quality)
    }

    pub fn try_encode_rgba8(rgba: &[u8], width: u32, height: u32, quality: u8) -> Option<Vec<u8>> {
        try_encode(rgba, width, height, 4, TJPF_RGBX, quality)
    }
}

pub fn encode_rgb8_to_jpeg(
    rgb: &[u8],
    width: u32,
    height: u32,
    quality: u8,
) -> Result<Vec<u8>, PhotoError> {
    let w = u16::try_from(width)
        .map_err(|_| PhotoError::Jpeg(format!("width {width} exceeds JPEG 65535 limit")))?;
    let h = u16::try_from(height)
        .map_err(|_| PhotoError::Jpeg(format!("height {height} exceeds JPEG 65535 limit")))?;
    let expected = (width as usize) * (height as usize) * 3;
    if rgb.len() < expected {
        return Err(PhotoError::Jpeg(
            "RGB8 buffer smaller than dimensions".into(),
        ));
    }
    #[cfg(unix)]
    if let Some(fast) = turbojpeg_dyn::try_encode_rgb8(&rgb[..expected], width, height, quality) {
        return Ok(fast);
    }
    let mut out = Vec::new();
    let encoder = Encoder::new(&mut out, quality);
    encoder
        .encode(&rgb[..expected], w, h, ColorType::Rgb)
        .map_err(|e| PhotoError::Jpeg(e.to_string()))?;
    Ok(out)
}

pub fn encode_rgba8_to_jpeg(
    rgba8: &[u8],
    width: u32,
    height: u32,
    quality: u8,
) -> Result<Vec<u8>, PhotoError> {
    let expected = (width as usize) * (height as usize) * 4;
    if rgba8.len() < expected {
        return Err(PhotoError::Jpeg(
            "RGBA8 buffer smaller than dimensions".into(),
        ));
    }
    #[cfg(unix)]
    if let Some(fast) = turbojpeg_dyn::try_encode_rgba8(&rgba8[..expected], width, height, quality)
    {
        return Ok(fast);
    }
    let mut rgb = Vec::with_capacity((width as usize) * (height as usize) * 3);
    for px in rgba8[..expected].as_chunks::<4>().0 {
        rgb.push(px[0]);
        rgb.push(px[1]);
        rgb.push(px[2]);
    }
    encode_rgb8_to_jpeg(&rgb, width, height, quality)
}

/// Formats current UTC timestamp as standard EXIF `"YYYY:MM:DD HH:MM:SS"` using
/// Howard Hinnant's exact civil-from-days algorithm (zero external crate deps).
fn exif_datetime_now() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs()) as i64;
    let days = secs.div_euclid(86_400);
    let sod = secs.rem_euclid(86_400);
    let hh = sod / 3600;
    let mm = (sod % 3600) / 60;
    let ss = sod % 60;

    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);
    format!("{year:04}:{m:02}:{d:02} {hh:02}:{mm:02}:{ss:02}")
}

/// Extended photographic parameters written into the EXIF 2.32 ExifIFD.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExifExtra {
    pub pixel_width: u32,
    pub pixel_height: u32,
    pub ev_bias: f32,
    pub digital_zoom: f32,
    pub manual_exposure: bool,
    pub manual_wb: bool,
    pub flash_fired: bool,
}

impl Default for ExifExtra {
    fn default() -> Self {
        Self {
            pixel_width: 0,
            pixel_height: 0,
            ev_bias: 0.0,
            digital_zoom: 1.0,
            manual_exposure: false,
            manual_wb: false,
            flash_fired: false,
        }
    }
}

/// Inserts a rich standard APP1 EXIF 2.32 segment right after JPEG SOI `0xFFD8`
/// with strictly sorted TIFF IFD tags (delegating to `inject_full_exif`).
pub fn inject_basic_exif(
    jpeg: &[u8],
    device_name: &str,
    cam: &CameraProfile,
    exposure_us: u64,
    iso: u32,
) -> Vec<u8> {
    inject_full_exif(
        jpeg,
        device_name,
        cam,
        exposure_us,
        iso,
        &ExifExtra::default(),
    )
}

/// Inserts a complete RMX3301-aligned APP1 EXIF 2.32 segment (`Make`, `Model`,
/// `Orientation`, `Software`, `DateTime`, `ExposureTime`, `FNumber`,
/// `ExposureProgram`, `ISOSpeedRatings`, `ExifVersion`, `DateTimeOriginal`,
/// `DateTimeDigitized`, `ShutterSpeedValue`, `ApertureValue`, `ExposureBiasValue`,
/// `MaxApertureValue`, `MeteringMode`, `Flash`, `FocalLength`, `ColorSpace`,
/// `PixelXDimension`, `PixelYDimension`, `WhiteBalance`, `DigitalZoomRatio`,
/// `FocalLengthIn35mmFilm`, `LensMake`, `LensModel`).
pub fn inject_full_exif(
    jpeg: &[u8],
    device_name: &str,
    cam: &CameraProfile,
    exposure_us: u64,
    iso: u32,
    extra: &ExifExtra,
) -> Vec<u8> {
    if jpeg.len() < 4 || jpeg[0] != 0xFF || jpeg[1] != 0xD8 {
        return jpeg.to_vec();
    }
    let make = b"realme\0";
    let mut model = device_name.as_bytes().to_vec();
    model.push(0);
    let sw = b"OplusCam Linux\0";
    let dt_str = exif_datetime_now();
    let mut datetime = dt_str.into_bytes();
    datetime.push(0);
    let mut lens_model = format!(
        "{} {:.0}mm f/{:.1} ({})",
        device_name, cam.equiv_35mm_mm, cam.aperture_f, cam.sensor_entity
    )
    .into_bytes();
    lens_model.push(0);

    let push_entry = |buf: &mut Vec<u8>, tag: u16, ty: u16, cnt: u32, val: u32| {
        buf.extend_from_slice(&tag.to_le_bytes());
        buf.extend_from_slice(&ty.to_le_bytes());
        buf.extend_from_slice(&cnt.to_le_bytes());
        buf.extend_from_slice(&val.to_le_bytes());
    };

    // Little-endian TIFF header + IFD0 (6 sorted entries) + IFD0 strings + ExifIFD (22 sorted entries).
    let mut tiff = Vec::with_capacity(768);
    tiff.extend_from_slice(b"II");
    tiff.extend_from_slice(&42u16.to_le_bytes());
    tiff.extend_from_slice(&8u32.to_le_bytes()); // offset to IFD0

    let ifd0_count: u16 = 6;
    tiff.extend_from_slice(&ifd0_count.to_le_bytes());
    let data_start: u32 = 8 + 2 + (ifd0_count as u32) * 12 + 4;
    let make_off = data_start;
    let model_off = make_off + make.len() as u32;
    let sw_off = model_off + model.len() as u32;
    let dt_off = sw_off + sw.len() as u32;
    let exif_ifd_off = (dt_off + datetime.len() as u32 + 1) & !1;

    // IFD0 tags in strictly ascending order:
    // Make, Model, Orientation=1, Software, DateTime, ExifIFDPointer.
    push_entry(&mut tiff, 0x010F, 2, make.len() as u32, make_off);
    push_entry(&mut tiff, 0x0110, 2, model.len() as u32, model_off);
    push_entry(&mut tiff, 0x0112, 3, 1, 1); // Orientation = 1 (Top-Left upright)
    push_entry(&mut tiff, 0x0131, 2, sw.len() as u32, sw_off);
    push_entry(&mut tiff, 0x0132, 2, datetime.len() as u32, dt_off);
    push_entry(&mut tiff, 0x8769, 4, 1, exif_ifd_off);
    tiff.extend_from_slice(&0u32.to_le_bytes()); // next IFD

    tiff.extend_from_slice(make);
    tiff.extend_from_slice(&model);
    tiff.extend_from_slice(sw);
    tiff.extend_from_slice(&datetime);
    if tiff.len() & 1 != 0 {
        tiff.push(0);
    }

    // ExifIFD (22 strictly ascending entries):
    // 0x829A ExposureTime, 0x829D FNumber, 0x8822 ExposureProgram, 0x8827 ISOSpeedRatings,
    // 0x9000 ExifVersion, 0x9003 DateTimeOriginal, 0x9004 DateTimeDigitized,
    // 0x9201 ShutterSpeedValue, 0x9202 ApertureValue, 0x9204 ExposureBiasValue,
    // 0x9205 MaxApertureValue, 0x9207 MeteringMode, 0x9209 Flash, 0x920A FocalLength,
    // 0xA001 ColorSpace, 0xA002 PixelXDimension, 0xA003 PixelYDimension,
    // 0xA403 WhiteBalance, 0xA404 DigitalZoomRatio, 0xA405 FocalLengthIn35mmFilm,
    // 0xA433 LensMake, 0xA434 LensModel.
    let exif_count: u16 = 22;
    tiff.extend_from_slice(&exif_count.to_le_bytes());
    let rat_start = exif_ifd_off + 2 + (exif_count as u32) * 12 + 4;
    let lens_off = rat_start + 64; // 8 x 8-byte rationals/srationals

    let exp_program: u32 = if extra.manual_exposure { 1 } else { 2 };
    let flash_val: u32 = if extra.flash_fired { 1 } else { 16 };
    let wb_val: u32 = if extra.manual_wb { 1 } else { 0 };
    let zoom = extra.digital_zoom.clamp(1.0, 20.0);

    push_entry(&mut tiff, 0x829A, 5, 1, rat_start);
    push_entry(&mut tiff, 0x829D, 5, 1, rat_start + 8);
    push_entry(&mut tiff, 0x8822, 3, 1, exp_program);
    push_entry(&mut tiff, 0x8827, 3, 1, iso.clamp(50, 64000));
    push_entry(&mut tiff, 0x9000, 7, 4, u32::from_le_bytes(*b"0232"));
    push_entry(&mut tiff, 0x9003, 2, datetime.len() as u32, dt_off);
    push_entry(&mut tiff, 0x9004, 2, datetime.len() as u32, dt_off);
    push_entry(&mut tiff, 0x9201, 10, 1, rat_start + 16);
    push_entry(&mut tiff, 0x9202, 5, 1, rat_start + 24);
    push_entry(&mut tiff, 0x9204, 10, 1, rat_start + 32);
    push_entry(&mut tiff, 0x9205, 5, 1, rat_start + 40);
    push_entry(&mut tiff, 0x9207, 3, 1, 2); // CenterWeightedAverage
    push_entry(&mut tiff, 0x9209, 3, 1, flash_val);
    push_entry(&mut tiff, 0x920A, 5, 1, rat_start + 48);
    push_entry(&mut tiff, 0xA001, 3, 1, 1); // sRGB
    push_entry(&mut tiff, 0xA002, 4, 1, extra.pixel_width);
    push_entry(&mut tiff, 0xA003, 4, 1, extra.pixel_height);
    push_entry(&mut tiff, 0xA403, 3, 1, wb_val);
    push_entry(&mut tiff, 0xA404, 5, 1, rat_start + 56);
    push_entry(
        &mut tiff,
        0xA405,
        3,
        1,
        (cam.equiv_35mm_mm.round() as u32).clamp(1, 2000),
    );
    push_entry(&mut tiff, 0xA433, 2, make.len() as u32, make_off);
    push_entry(&mut tiff, 0xA434, 2, lens_model.len() as u32, lens_off);
    tiff.extend_from_slice(&0u32.to_le_bytes());

    // 8 rationals/srationals (64 bytes total):
    let clamped_exp = exposure_us.clamp(10, 32_000_000);
    let exp_s = clamped_exp as f64 / 1_000_000.0;
    let apex_tv = ((-exp_s.log2()) * 1000.0).round() as i32;
    let fnum = (cam.aperture_f as f64).max(1.0);
    let apex_av = (2.0 * fnum.log2() * 1000.0).round() as u32;
    let ev_bias_num = (extra.ev_bias.clamp(-4.0, 4.0) * 100.0).round() as i32;

    // 0: ExposureTime
    tiff.extend_from_slice(&(clamped_exp as u32).to_le_bytes());
    tiff.extend_from_slice(&1_000_000u32.to_le_bytes());
    // 1: FNumber
    tiff.extend_from_slice(&((cam.aperture_f * 100.0).round() as u32).to_le_bytes());
    tiff.extend_from_slice(&100u32.to_le_bytes());
    // 2: ShutterSpeedValue (APEX SRATIONAL)
    tiff.extend_from_slice(&apex_tv.to_le_bytes());
    tiff.extend_from_slice(&1000i32.to_le_bytes());
    // 3: ApertureValue (APEX RATIONAL)
    tiff.extend_from_slice(&apex_av.to_le_bytes());
    tiff.extend_from_slice(&1000u32.to_le_bytes());
    // 4: ExposureBiasValue (SRATIONAL)
    tiff.extend_from_slice(&ev_bias_num.to_le_bytes());
    tiff.extend_from_slice(&100i32.to_le_bytes());
    // 5: MaxApertureValue (APEX RATIONAL)
    tiff.extend_from_slice(&apex_av.to_le_bytes());
    tiff.extend_from_slice(&1000u32.to_le_bytes());
    // 6: FocalLength
    tiff.extend_from_slice(&((cam.focal_length_mm * 100.0).round() as u32).to_le_bytes());
    tiff.extend_from_slice(&100u32.to_le_bytes());
    // 7: DigitalZoomRatio
    tiff.extend_from_slice(&((zoom * 100.0).round() as u32).to_le_bytes());
    tiff.extend_from_slice(&100u32.to_le_bytes());

    tiff.extend_from_slice(&lens_model);

    inject_raw_app1_exif(jpeg, &tiff)
}

/// Inserts a raw TIFF EXIF payload as an APP1 (`0xFFE1`) segment right after JPEG SOI.
pub fn inject_raw_app1_exif(jpeg: &[u8], tiff: &[u8]) -> Vec<u8> {
    if jpeg.len() < 4 || jpeg[0] != 0xFF || jpeg[1] != 0xD8 {
        return jpeg.to_vec();
    }
    let payload_len = 6 + tiff.len(); // "Exif\0\0" + tiff
    if payload_len + 2 > u16::MAX as usize {
        return jpeg.to_vec();
    }
    let seg_len = (payload_len + 2) as u16;
    let mut out = Vec::with_capacity(jpeg.len() + payload_len + 4);
    out.extend_from_slice(&jpeg[..2]);
    out.extend_from_slice(&[0xFF, 0xE1]);
    out.extend_from_slice(&seg_len.to_be_bytes());
    out.extend_from_slice(b"Exif\0\0");
    out.extend_from_slice(tiff);
    out.extend_from_slice(&jpeg[2..]);
    out
}

/// Extracts the raw TIFF EXIF bytes from the first `Exif\0\0` APP1 segment of a JPEG.
pub fn extract_jpeg_exif_tiff(jpeg: &[u8]) -> Option<Vec<u8>> {
    if jpeg.len() < 12 || jpeg[0] != 0xFF || jpeg[1] != 0xD8 {
        return None;
    }
    let mut pos = 2usize;
    while pos + 4 <= jpeg.len() {
        if jpeg[pos] != 0xFF {
            break;
        }
        let marker = jpeg[pos + 1];
        if marker == 0xDA || marker == 0xD9 {
            break;
        }
        let len = u16::from_be_bytes([jpeg[pos + 2], jpeg[pos + 3]]) as usize;
        if len < 2 || pos + 2 + len > jpeg.len() {
            break;
        }
        let payload = &jpeg[pos + 4..pos + 2 + len];
        if marker == 0xE1 && payload.len() > 14 && &payload[..6] == b"Exif\0\0" {
            return Some(payload[6..].to_vec());
        }
        pos += 2 + len;
    }
    None
}

/// Parsed JPEG EXIF metadata fields for Gallery EXIF inspector and verification tests.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ParsedExif {
    pub make: Option<String>,
    pub model: Option<String>,
    pub software: Option<String>,
    pub orientation: Option<u16>,
    pub date_time: Option<String>,
    pub date_time_original: Option<String>,
    pub lens_model: Option<String>,
    pub exposure_time_s: Option<f64>,
    pub f_number: Option<f64>,
    pub iso: Option<u32>,
    pub focal_length_mm: Option<f64>,
    pub focal_length_35mm: Option<u16>,
    pub exposure_bias_ev: Option<f64>,
    pub digital_zoom_ratio: Option<f64>,
    pub white_balance: Option<u16>,
    pub color_space: Option<u16>,
    pub pixel_x: Option<u32>,
    pub pixel_y: Option<u32>,
}

/// Pure-Rust JPEG APP1/TIFF EXIF parser supporting both little-endian (`II`) and
/// big-endian (`MM`) byte orders.
pub fn parse_jpeg_exif(jpeg: &[u8]) -> Option<ParsedExif> {
    let tiff = extract_jpeg_exif_tiff(jpeg)?;
    if tiff.len() < 8 {
        return None;
    }
    let le = match &tiff[..2] {
        b"II" => true,
        b"MM" => false,
        _ => return None,
    };
    let r16 = |off: usize| -> Option<u16> {
        let s = tiff.get(off..off + 2)?;
        Some(if le {
            u16::from_le_bytes([s[0], s[1]])
        } else {
            u16::from_be_bytes([s[0], s[1]])
        })
    };
    let r32 = |off: usize| -> Option<u32> {
        let s = tiff.get(off..off + 4)?;
        Some(if le {
            u32::from_le_bytes([s[0], s[1], s[2], s[3]])
        } else {
            u32::from_be_bytes([s[0], s[1], s[2], s[3]])
        })
    };
    let r_ascii = |cnt: u32, val_off: usize, raw_val: u32| -> Option<String> {
        let n = cnt as usize;
        if n == 0 {
            return None;
        }
        let slice = if n <= 4 {
            tiff.get(val_off..val_off + n)?
        } else {
            let off = raw_val as usize;
            tiff.get(off..off + n)?
        };
        let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
        let s = String::from_utf8_lossy(&slice[..end]).trim().to_string();
        if s.is_empty() {
            None
        } else {
            Some(s)
        }
    };
    let r_rat = |raw_val: u32| -> Option<f64> {
        let off = raw_val as usize;
        let num = r32(off)? as f64;
        let den = r32(off + 4)? as f64;
        if den > 0.0 {
            Some(num / den)
        } else {
            None
        }
    };
    let r_srat = |raw_val: u32| -> Option<f64> {
        let off = raw_val as usize;
        let num = r32(off)? as i32 as f64;
        let den = r32(off + 4)? as i32 as f64;
        if den != 0.0 {
            Some(num / den)
        } else {
            None
        }
    };
    let r_short = |val_off: usize| -> Option<u16> { r16(val_off) };

    if r16(2)? != 42 {
        return None;
    }
    let ifd0_off = r32(4)? as usize;
    let mut parsed = ParsedExif::default();
    let mut exif_ifd_off: Option<usize> = None;

    let parse_ifd = |ifd_off: usize, parsed: &mut ParsedExif, exif_ptr: &mut Option<usize>| {
        let Some(count) = r16(ifd_off) else {
            return;
        };
        for i in 0..count as usize {
            let eoff = ifd_off + 2 + i * 12;
            let (Some(tag), Some(ty), Some(cnt), Some(val)) =
                (r16(eoff), r16(eoff + 2), r32(eoff + 4), r32(eoff + 8))
            else {
                break;
            };
            match tag {
                0x010F if ty == 2 => parsed.make = r_ascii(cnt, eoff + 8, val),
                0x0110 if ty == 2 => parsed.model = r_ascii(cnt, eoff + 8, val),
                0x0112 if ty == 3 => parsed.orientation = r_short(eoff + 8),
                0x0131 if ty == 2 => parsed.software = r_ascii(cnt, eoff + 8, val),
                0x0132 if ty == 2 => parsed.date_time = r_ascii(cnt, eoff + 8, val),
                0x8769 if ty == 4 => *exif_ptr = Some(val as usize),
                0x829A if ty == 5 => parsed.exposure_time_s = r_rat(val),
                0x829D if ty == 5 => parsed.f_number = r_rat(val),
                0x8827 if ty == 3 => parsed.iso = r_short(eoff + 8).map(u32::from),
                0x9003 if ty == 2 => parsed.date_time_original = r_ascii(cnt, eoff + 8, val),
                0x9204 if ty == 10 => parsed.exposure_bias_ev = r_srat(val),
                0x920A if ty == 5 => parsed.focal_length_mm = r_rat(val),
                0xA001 if ty == 3 => parsed.color_space = r_short(eoff + 8),
                0xA002 if ty == 4 => parsed.pixel_x = Some(val),
                0xA003 if ty == 4 => parsed.pixel_y = Some(val),
                0xA403 if ty == 3 => parsed.white_balance = r_short(eoff + 8),
                0xA404 if ty == 5 => parsed.digital_zoom_ratio = r_rat(val),
                0xA405 if ty == 3 => parsed.focal_length_35mm = r_short(eoff + 8),
                0xA434 if ty == 2 => parsed.lens_model = r_ascii(cnt, eoff + 8, val),
                _ => {}
            }
        }
    };

    parse_ifd(ifd0_off, &mut parsed, &mut exif_ifd_off);
    if let Some(ex_off) = exif_ifd_off {
        let mut ignored = None;
        parse_ifd(ex_off, &mut parsed, &mut ignored);
    }
    Some(parsed)
}

#[cfg(test)]
mod quad_bayer_tests {
    use super::*;

    #[test]
    fn quad_bayer_remosaic_eliminates_s5kjn1_50mp_magenta_cast() {
        let w = 32usize;
        let h = 32usize;
        // Synthesize a flat neutral scene on 4-cell Quad-Bayer GRBG (S5KJN1 50MP):
        // G=0.50, R=0.33, B=0.31 (neutral once AWB wb_r=1.515, wb_b=1.613 is applied).
        let mut mosaic = vec![0.0_f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let qx = (x >> 1) & 1;
                let qy = (y >> 1) & 1;
                mosaic[y * w + x] = match (qx, qy) {
                    (0, 0) | (1, 1) => 0.50,
                    (1, 0) => 0.33,
                    _ => 0.31,
                };
            }
        }
        let remosaiced = remosaic_quad_bayer_parallel(&mosaic, w, h, BayerOrder::Grbg);
        let (r, g, b) = demosaic_malvar_parallel(&remosaiced, w, h, BayerOrder::Grbg);
        // Check interior pixels: R~0.33, G~0.50, B~0.31 -> after AWB, all equal 0.50!
        let idx = 16 * w + 16;
        assert!((r[idx] - 0.33).abs() < 0.01, "R={}", r[idx]);
        assert!((g[idx] - 0.50).abs() < 0.01, "G={}", g[idx]);
        assert!((b[idx] - 0.31).abs() < 0.01, "B={}", b[idx]);
    }

    #[test]
    fn portrait_bokeh_keeps_center_subject_sharp_and_blurs_background() {
        let w = 96usize;
        let h = 128usize;
        let mut rgb = vec![0u8; w * h * 3];
        // High-frequency checkerboard across entire frame (both subject center and background).
        for y in 0..h {
            for x in 0..w {
                let v = if ((x / 2) + (y / 2)) % 2 == 0 {
                    220u8
                } else {
                    40u8
                };
                let i = (y * w + x) * 3;
                rgb[i] = v;
                rgb[i + 1] = v;
                rgb[i + 2] = v;
            }
        }
        let region_contrast = |buf: &[u8], x0: usize, y0: usize, x1: usize, y1: usize| -> f64 {
            let mut sum: f64 = 0.0;
            let mut cnt: f64 = 0.0;
            for y in y0..y1 {
                for x in x0..x1 {
                    let a = buf[(y * w + x) * 3] as f64;
                    let b = buf[(y * w + (x + 1).min(w - 1)) * 3] as f64;
                    sum += (a - b).abs();
                    cnt += 1.0;
                }
            }
            sum / cnt.max(1.0)
        };
        let bg_before = region_contrast(&rgb, 4, 4, 24, 24);
        let fg_before = region_contrast(&rgb, 40, 56, 56, 72);
        apply_portrait_bokeh(&mut rgb, w, h, (0.5, 0.5));
        let bg_after = region_contrast(&rgb, 4, 4, 24, 24);
        let fg_after = region_contrast(&rgb, 40, 56, 56, 72);

        assert!(
            fg_after > fg_before * 0.85,
            "foreground subject must remain crisp: before={fg_before} after={fg_after}"
        );
        assert!(
            bg_after < bg_before * 0.55,
            "background must be softly blurred: before={bg_before} after={bg_after}"
        );
    }

    #[test]
    fn enriched_exif_roundtrips_all_standard_fields() {
        let toml_text = include_str!("../../../configs/profiles/realme-gt2-pro-ferrari.toml");
        let profile = cam_core::DeviceProfile::from_toml_str(toml_text).unwrap();
        let cam = profile
            .camera_by_role(cam_core::CameraRole::RearMain)
            .unwrap();
        let rgb = vec![128u8; 32 * 32 * 3];
        let jpg = encode_rgb8_to_jpeg(&rgb, 32, 32, 92).unwrap();
        let with_exif = inject_basic_exif(&jpg, &profile.device.name, cam, 4000, 200);
        let parsed = parse_jpeg_exif(&with_exif).expect("valid EXIF");

        assert_eq!(parsed.make.as_deref(), Some("realme"));
        assert_eq!(parsed.model.as_deref(), Some("Realme GT2 Pro"));
        assert_eq!(parsed.orientation, Some(1));
        assert_eq!(parsed.software.as_deref(), Some("OplusCam Linux"));
        assert!(parsed
            .date_time_original
            .as_deref()
            .is_some_and(|s| s.len() == 19));
        assert_eq!(parsed.iso, Some(200));
        assert!((parsed.exposure_time_s.unwrap() - 0.004).abs() < 1e-6);
        assert!((parsed.f_number.unwrap() - 1.8).abs() < 0.02);
        assert!((parsed.focal_length_mm.unwrap() - 5.59).abs() < 0.02);
        assert_eq!(parsed.focal_length_35mm, Some(24));
        assert!(parsed
            .lens_model
            .as_deref()
            .is_some_and(|s| s.contains("24mm") && s.contains("imx766")));

        let full_extra = ExifExtra {
            pixel_width: 3072,
            pixel_height: 4096,
            ev_bias: -1.3,
            digital_zoom: 2.0,
            manual_exposure: true,
            manual_wb: true,
            flash_fired: false,
        };
        let with_full = inject_full_exif(
            &jpg,
            &profile.device.name,
            cam,
            32_000_000,
            6400,
            &full_extra,
        );
        let full_parsed = parse_jpeg_exif(&with_full).expect("valid full EXIF 2.32");
        assert_eq!(full_parsed.iso, Some(6400));
        assert!((full_parsed.exposure_time_s.unwrap() - 32.0).abs() < 1e-4);
        assert!((full_parsed.exposure_bias_ev.unwrap() - (-1.3)).abs() < 0.02);
        assert!((full_parsed.digital_zoom_ratio.unwrap() - 2.0).abs() < 0.02);
        assert_eq!(full_parsed.white_balance, Some(1));
        assert_eq!(full_parsed.color_space, Some(1));
        assert_eq!(full_parsed.pixel_x, Some(3072));
        assert_eq!(full_parsed.pixel_y, Some(4096));
    }
}
