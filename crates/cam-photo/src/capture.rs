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
            let meta = DngMetadata::from_profile(&req.device_name, cam, req.isp_config.wb_gains);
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

        // Stage 3: Multi-scale Local Tone Mapping (Exposure Fusion style shadow/highlight clarity).
        if req.enable_local_tone_map {
            let ltm_strength = match req.mode {
                CameraMode::Night => 0.85,
                CameraMode::Photo | CameraMode::Street | CameraMode::Portrait => 0.65,
                _ => 0.45,
            };
            apply_local_tone_map(
                &mut r_plane,
                &mut g_plane,
                &mut b_plane,
                hdr.width,
                hdr.height,
                ltm_strength,
            );
        }

        // Stage 4: Sensor 3x3 CCM * Look + 14-point smartphone filmic Tone LUT -> sRGB u8.
        let mut srgb_rgb = apply_ccm_and_tone_parallel(
            &r_plane,
            &g_plane,
            &b_plane,
            hdr.width,
            hdr.height,
            &req.isp_config,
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

        // Stage 6: Upright orientation, optical ultrawide undistortion, zoom, aspect crop & color look.
        let (out_w, out_h, final_rgb) = orient_undistort_crop(
            &srgb_rgb,
            hdr.width,
            hdr.height,
            &req.isp_config,
            req.aspect,
        );

        let thumb = build_square_thumb_rgba(&final_rgb, out_w, out_h, 128);
        let jpeg_raw = encode_rgb8_to_jpeg(
            &final_rgb,
            out_w as u32,
            out_h as u32,
            req.jpeg_quality.clamp(70, 98),
        )?;
        let jpeg_with_exif = inject_basic_exif(
            &jpeg_raw,
            &req.device_name,
            cam,
            reference.exposure_us,
            (reference.analogue_gain * 100.0).round() as u32,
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

/// Multi-scale Local Tone Mapping (Exposure Fusion inspired shadow lifting,
/// highlight compression, and local clarity enhancement).
/// Computes a smooth low-frequency log-luminance illumination grid (`~96x72`),
/// then lifts deep shadows and softly tames bright highlights (like laptop screens
/// or windows) while preserving crisp local micro-contrast.
fn apply_local_tone_map(
    r_plane: &mut [f32],
    g_plane: &mut [f32],
    b_plane: &mut [f32],
    w: usize,
    h: usize,
    strength: f32,
) {
    let gw = 96.min(w.max(4));
    let gh = ((gw * h) / w.max(1)).clamp(4, 96);
    let mut grid = vec![0.0_f32; gw * gh];
    let mut counts = vec![0_u32; gw * gh];

    // Step 1: Downsample log-luminance into coarse illumination grid.
    let step_y = (h / (gh * 2)).max(1);
    let step_x = (w / (gw * 2)).max(1);
    for y in (0..h).step_by(step_y) {
        let gy = (y * gh / h).min(gh - 1);
        let row = y * w;
        for x in (0..w).step_by(step_x) {
            let gx = (x * gw / w).min(gw - 1);
            let i = row + x;
            let luma = (0.2126 * r_plane[i] + 0.7152 * g_plane[i] + 0.0722 * b_plane[i]).max(1e-4);
            grid[gy * gw + gx] += luma.ln();
            counts[gy * gw + gx] += 1;
        }
    }
    let mut global_log_sum = 0.0_f64;
    let mut global_cells = 0_u64;
    for (v, &c) in grid.iter_mut().zip(&counts) {
        if c > 0 {
            *v /= c as f32;
            global_log_sum += *v as f64;
            global_cells += 1;
        } else {
            *v = (-2.0_f32).ln();
        }
    }
    let mean_log = if global_cells > 0 {
        (global_log_sum / global_cells as f64) as f32
    } else {
        -1.6
    };

    // Step 2: 3 passes of separable Gaussian blur to obtain smooth local illumination envelope.
    let mut tmp = vec![0.0_f32; gw * gh];
    for _ in 0..3 {
        // Horizontal 5-tap [1, 4, 6, 4, 1] / 16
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
        // Vertical 5-tap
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

    // Step 3: Apply per-pixel adaptive local gain (lifts shadowed walls, pulls back bright screens,
    // preserves local detail ratio).
    let target_log = (-1.45_f32).max(mean_log); // ~0.23 linear midtone
    let s = strength.clamp(0.0, 1.0);
    let workers = std::thread::available_parallelism()
        .map_or(2, |n| n.get())
        .clamp(1, 6);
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
                for ly in 0..count {
                    let y = start_y + ly;
                    let fy_all = (y as f32 / (h.max(1) as f32)) * (gh - 1) as f32;
                    let gy0 = (fy_all as usize).min(gh - 2);
                    let fy = fy_all - gy0 as f32;
                    let row = ly * w;
                    for x in 0..w {
                        let fx_all = (x as f32 / (w.max(1) as f32)) * (gw - 1) as f32;
                        let gx0 = (fx_all as usize).min(gw - 2);
                        let fx = fx_all - gx0 as f32;
                        let g00 = grid_ref[gy0 * gw + gx0];
                        let g10 = grid_ref[gy0 * gw + gx0 + 1];
                        let g01 = grid_ref[(gy0 + 1) * gw + gx0];
                        let g11 = grid_ref[(gy0 + 1) * gw + gx0 + 1];
                        let local_log =
                            (g00 + (g10 - g00) * fx) * (1.0 - fy) + (g01 + (g11 - g01) * fx) * fy;

                        let i = row + x;
                        let luma = (0.2126 * rc[i] + 0.7152 * gc[i] + 0.0722 * bc[i]).max(1e-4);
                        // Compress coarse dynamic range toward midtone while keeping local detail crisp.
                        let env_delta = (target_log - local_log) * (0.42 * s);
                        // Prevent noise explosion in pitch-black corners (<0.004 linear).
                        let dark_gate = ((luma - 0.002) / 0.015).clamp(0.0, 1.0);
                        let log_gain = (env_delta * dark_gate).clamp(-0.65, 0.95);
                        // Subtle local micro-contrast boost (+8% around local envelope).
                        let detail = (luma.ln() - local_log).clamp(-1.0, 1.0);
                        let gain = (log_gain + detail * 0.09 * s).exp().clamp(0.45, 2.55);

                        rc[i] *= gain;
                        gc[i] *= gain;
                        bc[i] *= gain;
                    }
                }
            });
        }
    });
}

fn apply_ccm_and_tone_parallel(
    r_plane: &[f32],
    g_plane: &[f32],
    b_plane: &[f32],
    w: usize,
    h: usize,
    cfg: &IspConfig,
) -> Vec<u8> {
    let tone = ToneCurveLut::photo();
    let m = cfg.ccm;
    let mut rgb_out = vec![0_u8; w * h * 3];
    let workers = std::thread::available_parallelism()
        .map_or(2, |n| n.get())
        .clamp(1, 6);
    let rows_per = h.div_ceil(workers);

    std::thread::scope(|scope| {
        let mut y0 = 0;
        for out_chunk in rgb_out.chunks_mut(rows_per * w * 3) {
            let start_y = y0;
            let count = out_chunk.len() / (w * 3);
            y0 += count;
            let tone_ref = &tone;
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
                        let px = tone_ref.map_rgb([cr, cg, cb]);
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

/// Edge-preserving YCbCr Luma + Chroma bilateral denoising (eliminates high-ISO
/// grain and shadow color blotches) + noise-adaptive Contrast Adaptive Sharpening.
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
    let mut y_ch = vec![0.0_f32; n];
    let mut cb_ch = vec![0.0_f32; n];
    let mut cr_ch = vec![0.0_f32; n];

    for i in 0..n {
        let r = rgb[i * 3] as f32;
        let g = rgb[i * 3 + 1] as f32;
        let b = rgb[i * 3 + 2] as f32;
        y_ch[i] = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        cb_ch[i] = -0.1146 * r - 0.3854 * g + 0.5000 * b;
        cr_ch[i] = 0.5000 * r - 0.4542 * g - 0.0458 * b;
    }

    let rad = chroma_radius.clamp(1, 2) as isize;
    let luma_sigma = ((equiv_iso - 220.0) / 140.0).clamp(0.0, 26.0);
    let luma_blend = ((equiv_iso - 260.0) / 1100.0).clamp(0.0, 0.82);
    let inv_luma_var = if luma_sigma > 0.5 {
        1.0 / (luma_sigma * luma_sigma)
    } else {
        0.0
    };
    let inv_chroma_var = 1.0 / (320.0 + luma_sigma * luma_sigma * 1.4);

    let mut y_den = vec![0.0_f32; n];
    let mut cb_den = vec![0.0_f32; n];
    let mut cr_den = vec![0.0_f32; n];
    let workers = std::thread::available_parallelism()
        .map_or(2, |n| n.get())
        .clamp(1, 6);
    let rows_per = h.div_ceil(workers);

    std::thread::scope(|scope| {
        let mut y_chunks = y_den.chunks_mut(rows_per * w);
        let mut cb_chunks = cb_den.chunks_mut(rows_per * w);
        let mut cr_chunks = cr_den.chunks_mut(rows_per * w);
        let y_ref = &y_ch;
        let cb_ref = &cb_ch;
        let cr_ref = &cr_ch;
        let mut y0 = 0;

        while let (Some(yc_out), Some(cbc), Some(crc)) =
            (y_chunks.next(), cb_chunks.next(), cr_chunks.next())
        {
            let start_y = y0;
            let count = cbc.len() / w;
            y0 += count;
            scope.spawn(move || {
                for ly in 0..count {
                    let y = start_y + ly;
                    for x in 0..w {
                        let center_y = y_ref[y * w + x];
                        let mut sum_cb = 0.0_f32;
                        let mut sum_cr = 0.0_f32;
                        let mut w_sum = 0.0_f32;
                        let mut sum_y = 0.0_f32;
                        let mut wy_sum = 0.0_f32;
                        for dy in -rad..=rad {
                            let ny = (y as isize + dy).clamp(0, h as isize - 1) as usize;
                            for dx in -rad..=rad {
                                let nx = (x as isize + dx).clamp(0, w as isize - 1) as usize;
                                let idx = ny * w + nx;
                                let ny_val = y_ref[idx];
                                let yd = ny_val - center_y;
                                let yd2 = yd * yd;
                                let wt = 1.0 / (1.0 + yd2 * inv_chroma_var);
                                sum_cb += cb_ref[idx] * wt;
                                sum_cr += cr_ref[idx] * wt;
                                w_sum += wt;
                                if luma_blend > 0.01 && dy.abs() <= 1 && dx.abs() <= 1 {
                                    let spatial = if dx == 0 && dy == 0 {
                                        1.6
                                    } else if dx == 0 || dy == 0 {
                                        1.0
                                    } else {
                                        0.7
                                    };
                                    let wy = spatial / (1.0 + yd2 * inv_luma_var);
                                    sum_y += ny_val * wy;
                                    wy_sum += wy;
                                }
                            }
                        }
                        let dst = ly * w + x;
                        let clean_y = if luma_blend > 0.01 && wy_sum > 1e-4 {
                            center_y * (1.0 - luma_blend) + (sum_y / wy_sum) * luma_blend
                        } else {
                            center_y
                        };
                        yc_out[dst] = clean_y;
                        // Gentle shadow chroma damping eliminates dark purple/green blotches.
                        let shadow_damp = if equiv_iso > 500.0 && clean_y < 42.0 {
                            (0.62 + 0.38 * (clean_y / 42.0)).clamp(0.62, 1.0)
                        } else {
                            1.0
                        };
                        cbc[dst] = (sum_cb / w_sum.max(1e-4)) * shadow_damp;
                        crc[dst] = (sum_cr / w_sum.max(1e-4)) * shadow_damp;
                    }
                }
            });
        }
    });

    // Edge-aware CAS unsharp mask on denoised Y + reconstruct crisp RGB.
    let s = (sharpen * (1.0 - luma_blend * 0.35)).clamp(0.0, 0.8);
    let coring = 2.2 + luma_sigma * 0.28;
    std::thread::scope(|scope| {
        let y_ref = &y_den;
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
                        // Noise-adaptive coring suppresses sharpening flat shadow areas.
                        let sharp_y = if diff.abs() > coring {
                            let local_min = c.min(n_l).min(n_r).min(n_t).min(n_b);
                            let local_max = c.max(n_l).max(n_r).max(n_t).max(n_b);
                            let boosted = c + diff * s;
                            boosted.clamp((local_min - 6.0).max(0.0), (local_max + 6.0).min(255.0))
                        } else {
                            c
                        };

                        let cb = cb_ref[i];
                        let cr = cr_ref[i];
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

/// Applies upright rotation, optional Kannala-Brandt 150-deg undistortion, digital
/// zoom, target aspect ratio crop, circular fisheye mask, and color filter with
/// bilinear interpolation (multi-threaded).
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

    let mut out = vec![0_u8; out_w * out_h * 3];
    let workers = std::thread::available_parallelism()
        .map_or(2, |n| n.get())
        .clamp(1, 6);
    let rows_per = out_h.div_ceil(workers);

    std::thread::scope(|scope| {
        let mut y0 = 0;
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
                            let mut c = apply_filter_rgb(
                                [sample(0), sample(1), sample(2)],
                                cfg.color_filter,
                                du_orig,
                                dv_orig,
                            );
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
    let mut rgb = Vec::with_capacity((width as usize) * (height as usize) * 3);
    for px in rgba8[..expected].as_chunks::<4>().0 {
        rgb.push(px[0]);
        rgb.push(px[1]);
        rgb.push(px[2]);
    }
    encode_rgb8_to_jpeg(&rgb, width, height, quality)
}

/// Inserts a standard APP1 EXIF segment (Make, Model, Software, ExposureTime,
/// FNumber, ISOSpeedRatings, FocalLength) right after JPEG SOI `0xFFD8`.
fn inject_basic_exif(
    jpeg: &[u8],
    device_name: &str,
    cam: &CameraProfile,
    exposure_us: u64,
    iso: u32,
) -> Vec<u8> {
    if jpeg.len() < 4 || jpeg[0] != 0xFF || jpeg[1] != 0xD8 {
        return jpeg.to_vec();
    }
    let make = b"realme\0";
    let mut model = device_name.as_bytes().to_vec();
    model.push(0);
    let sw = b"OplusCam Linux\0";

    // Build little-endian TIFF header + IFD0 (4 tags) + ExifIFD (4 tags).
    let mut tiff = Vec::with_capacity(256);
    tiff.extend_from_slice(b"II");
    tiff.extend_from_slice(&42u16.to_le_bytes());
    tiff.extend_from_slice(&8u32.to_le_bytes()); // offset to IFD0

    // IFD0: 4 entries (Make, Model, Software, ExifIFDPointer) -> 2 + 4*12 + 4 = 54 bytes -> ends at 62
    let ifd0_count: u16 = 4;
    tiff.extend_from_slice(&ifd0_count.to_le_bytes());
    let data_start: u32 = 8 + 2 + 4 * 12 + 4; // 62
    let make_off = data_start;
    let model_off = make_off + make.len() as u32;
    let sw_off = model_off + model.len() as u32;
    let exif_ifd_off = (sw_off + sw.len() as u32 + 1) & !1;

    let push_entry = |buf: &mut Vec<u8>, tag: u16, ty: u16, cnt: u32, val: u32| {
        buf.extend_from_slice(&tag.to_le_bytes());
        buf.extend_from_slice(&ty.to_le_bytes());
        buf.extend_from_slice(&cnt.to_le_bytes());
        buf.extend_from_slice(&val.to_le_bytes());
    };
    push_entry(&mut tiff, 0x010F, 2, make.len() as u32, make_off);
    push_entry(&mut tiff, 0x0110, 2, model.len() as u32, model_off);
    push_entry(&mut tiff, 0x0131, 2, sw.len() as u32, sw_off);
    push_entry(&mut tiff, 0x8769, 4, 1, exif_ifd_off);
    tiff.extend_from_slice(&0u32.to_le_bytes()); // next IFD

    tiff.extend_from_slice(make);
    tiff.extend_from_slice(&model);
    tiff.extend_from_slice(sw);
    if tiff.len() & 1 != 0 {
        tiff.push(0);
    }

    // ExifIFD: ExposureTime (0x829A), FNumber (0x829D), ISO (0x8827), FocalLength (0x920A)
    let exif_count: u16 = 4;
    tiff.extend_from_slice(&exif_count.to_le_bytes());
    let rat_start = exif_ifd_off + 2 + 4 * 12 + 4;
    push_entry(&mut tiff, 0x829A, 5, 1, rat_start);
    push_entry(&mut tiff, 0x829D, 5, 1, rat_start + 8);
    push_entry(&mut tiff, 0x8827, 3, 1, iso.clamp(50, 64000));
    push_entry(&mut tiff, 0x920A, 5, 1, rat_start + 16);
    tiff.extend_from_slice(&0u32.to_le_bytes());

    // Rationals: exposure_us / 1_000_000, f_number * 100 / 100, focal_mm * 100 / 100
    tiff.extend_from_slice(&(exposure_us.clamp(10, 10_000_000) as u32).to_le_bytes());
    tiff.extend_from_slice(&1_000_000u32.to_le_bytes());
    tiff.extend_from_slice(&((cam.aperture_f * 100.0).round() as u32).to_le_bytes());
    tiff.extend_from_slice(&100u32.to_le_bytes());
    tiff.extend_from_slice(&((cam.focal_length_mm * 100.0).round() as u32).to_le_bytes());
    tiff.extend_from_slice(&100u32.to_le_bytes());

    let payload_len = 6 + tiff.len(); // "Exif\0\0" + tiff
    let seg_len = (payload_len + 2) as u16;
    let mut out = Vec::with_capacity(jpeg.len() + payload_len + 4);
    out.extend_from_slice(&jpeg[..2]);
    out.extend_from_slice(&[0xFF, 0xE1]);
    out.extend_from_slice(&seg_len.to_be_bytes());
    out.extend_from_slice(b"Exif\0\0");
    out.extend_from_slice(&tiff);
    out.extend_from_slice(&jpeg[2..]);
    out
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
}
