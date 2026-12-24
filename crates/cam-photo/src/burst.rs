//! Multi-frame & bracketed-exposure Bayer-domain HDR+ alignment and merge.
//!
//! Combines:
//! - 5-level Gaussian pyramid Normalized Cross-Correlation (NCC) alignment
//!   (invariant to exposure/brightness differences between HDR brackets and
//!   immune to false shifts on dark noise, inspired by `braun` & Google HDR+).
//! - Exposure-weighted linear radiance fusion in 32-bit float mosaic space
//!   (retaining >1.0 HDR highlight headroom up to `TONE_RANGE = 4.0` from
//!   short-exposure brackets while stacking shadows for massive SNR gains).
//! - Cauchy/Tukey robust ghost rejection for moving subjects.

use crate::PhotoError;
use cam_core::{pack_raw10_line, rdi_bytes_per_line, BayerOrder, RawFrame};

/// Configuration for pyramid-aligned Bayer-domain HDR+ / Night burst merge.
#[derive(Clone, Debug)]
pub struct BurstMergeConfig {
    /// Tile side length in full-res pixels (kept for compatibility).
    pub tile_size: usize,
    /// Maximum search radius in 2x2 Bayer cells (each cell = 2 sensor pixels).
    pub search_radius: i32,
    /// Robust shrinkage scale in normalized [0..1] linear units rejecting moving ghosts.
    pub robust_sigma: f32,
}

impl Default for BurstMergeConfig {
    fn default() -> Self {
        Self {
            tile_size: 16,
            search_radius: 32,
            robust_sigma: 0.09,
        }
    }
}

/// Diagnostic summary returned alongside a merged 10-bit Bayer burst frame.
#[derive(Clone, Debug)]
pub struct BurstMergeResult {
    pub merged_frame: RawFrame,
    pub frame_count: usize,
    pub estimated_shifts: Vec<(i32, i32)>,
}

/// Output of 32-bit float linear-radiance HDR burst fusion (normalized to the
/// reference frame's exposure, preserving highlight headroom above `1.0`).
#[derive(Clone, Debug)]
pub struct HdrMosaic {
    pub width: usize,
    pub height: usize,
    pub bayer: BayerOrder,
    /// Linear scene radiance relative to reference frame white span (`0.0 .. ~4.0+`).
    pub mosaic: Vec<f32>,
    /// Per-2x2-cell flag indicating even the shortest bracket clipped.
    pub clipped_cells: Vec<bool>,
    pub frame_count: usize,
    pub estimated_shifts: Vec<(i32, i32)>,
}

#[derive(Clone)]
struct Plane {
    width: usize,
    height: usize,
    data: Vec<f32>,
}

impl Plane {
    fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            data: vec![0.0; width * height],
        }
    }

    #[inline]
    fn at(&self, x: usize, y: usize) -> f32 {
        self.data[y * self.width + x]
    }
}

#[inline]
fn fold_even(index: isize, length: usize) -> usize {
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

/// Extracts per-2x2-cell green signal over black and clipped-cell mask.
fn extract_cell_green(unpacked: &[u16], w: usize, h: usize, raw: &RawFrame) -> (Plane, Vec<bool>) {
    let cw = w / 2;
    let ch = h / 2;
    let mut green = Plane::new(cw, ch);
    let mut clipped = vec![false; cw * ch];
    let black = raw.black_level as f32;
    let clip = raw.white_level.saturating_sub(8);
    let (rx, ry) = raw.bayer.red_offset();
    let (bx, by) = raw.bayer.blue_offset();
    let g1 = (1 - rx, ry);
    let g2 = (rx, 1 - ry);

    for cy in 0..ch {
        let y0 = cy * 2;
        for cx in 0..cw {
            let x0 = cx * 2;
            let p_r = unpacked[(y0 + ry) * w + (x0 + rx)];
            let p_g1 = unpacked[(y0 + g1.1) * w + (x0 + g1.0)];
            let p_g2 = unpacked[(y0 + g2.1) * w + (x0 + g2.0)];
            let p_b = unpacked[(y0 + by) * w + (x0 + bx)];
            let idx = cy * cw + cx;
            clipped[idx] = p_r >= clip || p_g1 >= clip || p_g2 >= clip || p_b >= clip;
            green.data[idx] = (0.5 * (p_g1 as f32 + p_g2 as f32) - black).max(0.0);
        }
    }
    (green, clipped)
}

fn log_guide(green: &Plane, exposure_norm: f32) -> Plane {
    let inv_exp = 1.0 / exposure_norm.max(1e-4);
    let mut out = Plane::new(green.width, green.height);
    for (dst, &v) in out.data.iter_mut().zip(&green.data) {
        *dst = (1.0 + v * inv_exp * 0.25).ln();
    }
    out
}

fn halve_plane(p: &Plane) -> Plane {
    let nw = (p.width / 2).max(1);
    let nh = (p.height / 2).max(1);
    let mut out = Plane::new(nw, nh);
    for y in 0..nh {
        let sy = (y * 2).min(p.height - 1);
        let sy1 = (sy + 1).min(p.height - 1);
        for x in 0..nw {
            let sx = (x * 2).min(p.width - 1);
            let sx1 = (sx + 1).min(p.width - 1);
            out.data[y * nw + x] =
                0.25 * (p.at(sx, sy) + p.at(sx1, sy) + p.at(sx, sy1) + p.at(sx1, sy1));
        }
    }
    out
}

fn build_pyramid(base: Plane, levels: usize) -> Vec<Plane> {
    let mut pyr = vec![base];
    for _ in 1..levels {
        if pyr.last().unwrap().width < 16 || pyr.last().unwrap().height < 16 {
            break;
        }
        pyr.push(halve_plane(pyr.last().unwrap()));
    }
    pyr
}

/// Exposure-invariant unlikeness = `1 - Pearson_correlation(a, b)` over subsampled interior.
fn ncc_unlikeness(a: &Plane, b: &Plane, dx: i32, dy: i32, margin: usize) -> f32 {
    if a.width <= margin * 2 + 2 || a.height <= margin * 2 + 2 {
        return 1.0;
    }
    let step = (a.width / 192).max(1);
    let (mut sa, mut sb, mut saa, mut sbb, mut sab, mut n) =
        (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for y in (margin..a.height - margin).step_by(step) {
        let by = (y as i32 + dy) as usize;
        for x in (margin..a.width - margin).step_by(step) {
            let bx = (x as i32 + dx) as usize;
            let va = a.at(x, y) as f64;
            let vb = b.at(bx, by) as f64;
            sa += va;
            sb += vb;
            saa += va * va;
            sbb += vb * vb;
            sab += va * vb;
            n += 1.0;
        }
    }
    if n < 16.0 {
        return 1.0;
    }
    let cov = sab - sa * sb / n;
    let var_a = (saa - sa * sa / n).max(0.0);
    let var_b = (sbb - sb * sb / n).max(0.0);
    let spread = (var_a * var_b).sqrt();
    if spread <= 1e-6 {
        return 1.0;
    }
    (1.0 - cov / spread) as f32
}

/// Coarse-to-fine pyramid alignment returning cell-space `(dx_cell, dy_cell)`.
fn align_pyramid(reference: &[Plane], alt: &[Plane], max_shift: i32) -> (i32, i32) {
    let levels = reference.len().min(alt.len());
    if levels == 0 || max_shift <= 0 {
        return (0, 0);
    }
    let (mut dx, mut dy) = (0_i32, 0_i32);
    for level in (0..levels).rev() {
        dx *= 2;
        dy *= 2;
        let radius = if level == levels - 1 {
            (max_shift >> level).max(1)
        } else {
            1
        };
        let margin = ((max_shift >> level) as usize) + 2;
        let (a, b) = (&reference[level], &alt[level]);
        if a.width <= margin * 2 + 2 || a.height <= margin * 2 + 2 {
            continue;
        }
        let mut best = (f32::MAX, dx, dy);
        for oy in -radius..=radius {
            for ox in -radius..=radius {
                let (cx, cy) = (dx + ox, dy + oy);
                if cx.unsigned_abs() as usize >= margin || cy.unsigned_abs() as usize >= margin {
                    continue;
                }
                let score = ncc_unlikeness(a, b, cx, cy, margin);
                if score < best.0 {
                    best = (score, cx, cy);
                }
            }
        }
        dx = best.1;
        dy = best.2;
    }

    if dx == 0 && dy == 0 {
        return (0, 0);
    }
    let margin = (max_shift as usize) + 2;
    let shifted = ncc_unlikeness(&reference[0], &alt[0], dx, dy, margin);
    let still = ncc_unlikeness(&reference[0], &alt[0], 0, 0, margin);
    if shifted < still * 0.90 {
        (dx, dy)
    } else {
        (0, 0)
    }
}

/// Aligns and fuses a single-exposure or multi-exposure bracketed RAW10 burst into
/// a 32-bit float linear-radiance HDR Bayer mosaic normalized to the reference frame's
/// exposure. Short exposures automatically rescue clipped highlights (>1.0 up to ~4.0),
/// while normal/long exposures stack to dramatically suppress shadow noise.
pub fn merge_hdr_mosaic(
    frames: &[RawFrame],
    ref_index: usize,
    cfg: &BurstMergeConfig,
) -> Result<HdrMosaic, PhotoError> {
    if frames.is_empty() {
        return Err(PhotoError::EmptyBurst);
    }
    let ref_idx = ref_index.min(frames.len() - 1);
    let reference = &frames[ref_idx];
    let w = reference.width as usize;
    let h = reference.height as usize;
    let cw = w / 2;
    let ch = h / 2;
    let bayer = reference.bayer;
    let black = reference.black_level as f32;
    let span = reference
        .white_level
        .saturating_sub(reference.black_level)
        .max(1) as f32;
    let inv_span = 1.0 / span;

    let ref_exp = ((reference.exposure_us.max(1) as f64)
        * (reference.analogue_gain.max(1.0) as f64))
        .max(1.0);

    // Unpack all frames in parallel on multi-core ARM64.
    let unpacked_frames: Result<Vec<Vec<u16>>, _> = frames
        .iter()
        .map(|f| {
            if f.width != reference.width || f.height != reference.height || f.bayer != bayer {
                return Err(PhotoError::BurstGeometryMismatch);
            }
            Ok(f.unpack_u16()?)
        })
        .collect();
    let unpacked_frames = unpacked_frames?;

    if frames.len() == 1 {
        let (_, clipped_cells) = extract_cell_green(&unpacked_frames[0], w, h, reference);
        let mosaic: Vec<f32> = unpacked_frames[0]
            .iter()
            .map(|&dn| ((dn as f32 - black) * inv_span).max(0.0))
            .collect();
        return Ok(HdrMosaic {
            width: w,
            height: h,
            bayer,
            mosaic,
            clipped_cells,
            frame_count: 1,
            estimated_shifts: vec![(0, 0)],
        });
    }

    let (ref_green, ref_clipped) = extract_cell_green(&unpacked_frames[ref_idx], w, h, reference);
    let ref_pyr = build_pyramid(log_guide(&ref_green, 1.0), 5);

    let mut shifts_cell = vec![(0_i32, 0_i32); frames.len()];
    let mut clipped_masks = Vec::with_capacity(frames.len());
    let mut rel_exposures = Vec::with_capacity(frames.len());

    for (idx, (f, unp)) in frames.iter().zip(&unpacked_frames).enumerate() {
        let exp_prod = ((f.exposure_us.max(1) as f64) * (f.analogue_gain.max(1.0) as f64)).max(1.0);
        let rel = (exp_prod / ref_exp).clamp(0.02, 16.0) as f32;
        rel_exposures.push(rel);
        if idx == ref_idx {
            clipped_masks.push(ref_clipped.clone());
        } else {
            let (g, clip) = extract_cell_green(unp, w, h, f);
            let pyr = build_pyramid(log_guide(&g, rel), 5);
            let max_r = if w < 256 {
                cfg.search_radius.min(8)
            } else {
                cfg.search_radius
            };
            shifts_cell[idx] = align_pyramid(&ref_pyr, &pyr, max_r);
            clipped_masks.push(clip);
        }
    }

    let shortest_rel = rel_exposures.iter().copied().fold(f32::MAX, f32::min);
    let mut shortest_clipped = vec![false; cw * ch];
    for (idx, clip) in clipped_masks.iter().enumerate() {
        if (rel_exposures[idx] - shortest_rel).abs() <= shortest_rel * 0.15 {
            let (dx, dy) = shifts_cell[idx];
            for cy in 0..ch {
                let sy = (cy as i32 + dy).clamp(0, ch as i32 - 1) as usize;
                for cx in 0..cw {
                    let sx = (cx as i32 + dx).clamp(0, cw as i32 - 1) as usize;
                    shortest_clipped[cy * cw + cx] |= clip[sy * cw + sx];
                }
            }
        }
    }

    // Multi-threaded linear-radiance exposure-weighted HDR accumulation with Cauchy ghost rejection.
    let inv_sigma2 = 1.0 / (cfg.robust_sigma.max(0.02) * cfg.robust_sigma.max(0.02));
    let mut mosaic = vec![0.0_f32; w * h];
    let workers = std::thread::available_parallelism()
        .map_or(2, |n| n.get())
        .clamp(1, 6);
    let rows_per_worker = h.div_ceil(workers);

    std::thread::scope(|scope| {
        let mut start_row = 0;
        for chunk in mosaic.chunks_mut(rows_per_worker * w) {
            let y0 = start_row;
            let chunk_rows = chunk.len() / w;
            start_row += chunk_rows;
            let unpacked_ref = &unpacked_frames;
            let shifts_ref = &shifts_cell;
            let clips_ref = &clipped_masks;
            let rels_ref = &rel_exposures;
            let ref_unp = &unpacked_frames[ref_idx];
            let ref_clip = &clipped_masks[ref_idx];

            scope.spawn(move || {
                for ly in 0..chunk_rows {
                    let y = y0 + ly;
                    let cy = (y / 2).min(ch - 1);
                    let out_row = &mut chunk[ly * w..(ly + 1) * w];
                    for (x, dst) in out_row.iter_mut().enumerate() {
                        let cx = (x / 2).min(cw - 1);
                        let ref_val = ((ref_unp[y * w + x] as f32 - black) * inv_span).max(0.0);
                        let ref_is_clipped = ref_clip[cy * cw + cx];

                        let mut num = 0.0_f32;
                        let mut den = 0.0_f32;
                        let mut fallback_num = 0.0_f32;
                        let mut fallback_den = 0.0_f32;

                        for (fi, unp) in unpacked_ref.iter().enumerate() {
                            let (dx_c, dy_c) = shifts_ref[fi];
                            let sx = fold_even(x as isize + (dx_c as isize) * 2, w);
                            let sy = fold_even(y as isize + (dy_c as isize) * 2, h);
                            let scx = (sx / 2).min(cw - 1);
                            let scy = (sy / 2).min(ch - 1);
                            let rel = rels_ref[fi];
                            let raw_norm = ((unp[sy * w + sx] as f32 - black) * inv_span).max(0.0);
                            let radiance = raw_norm / rel;
                            let is_clipped = clips_ref[fi][scy * cw + scx];

                            // Fallback accumulates shortest exposure even if all frames clipped.
                            let fb_w = 1.0 / rel;
                            fallback_num += radiance * fb_w;
                            fallback_den += fb_w;

                            if is_clipped {
                                continue;
                            }
                            // Exposure-proportional SNR weight (longer unclipped exposures carry more photons).
                            let mut weight = rel;
                            if !ref_is_clipped && fi != ref_idx {
                                let diff = radiance - ref_val;
                                let robust = 1.0 / (1.0 + diff * diff * inv_sigma2);
                                weight *= robust;
                            }
                            num += radiance * weight;
                            den += weight;
                        }

                        *dst = if den > 1e-6 {
                            num / den
                        } else if fallback_den > 1e-6 {
                            fallback_num / fallback_den
                        } else {
                            ref_val
                        };
                    }
                }
            });
        }
    });

    let estimated_shifts = shifts_cell
        .into_iter()
        .map(|(dx, dy)| (dx * 2, dy * 2))
        .collect();

    Ok(HdrMosaic {
        width: w,
        height: h,
        bayer,
        mosaic,
        clipped_cells: shortest_clipped,
        frame_count: frames.len(),
        estimated_shifts,
    })
}

/// Backwards-compatible RAW10 burst merger returning a denoised MIPI RAW10 `RawFrame`
/// suitable for both DNG writing and legacy callers.
pub fn merge_bayer_burst(
    frames: &[RawFrame],
    cfg: &BurstMergeConfig,
) -> Result<BurstMergeResult, PhotoError> {
    if frames.is_empty() {
        return Err(PhotoError::EmptyBurst);
    }
    let reference = &frames[0];
    if frames.len() == 1 {
        return Ok(BurstMergeResult {
            merged_frame: reference.clone(),
            frame_count: 1,
            estimated_shifts: vec![(0, 0)],
        });
    }

    let hdr = merge_hdr_mosaic(frames, 0, cfg)?;
    let w = hdr.width;
    let h = hdr.height;
    let black = reference.black_level as f32;
    let span = reference
        .white_level
        .saturating_sub(reference.black_level)
        .max(1) as f32;

    let merged_u16: Vec<u16> = hdr
        .mosaic
        .iter()
        .map(|&rad| (black + rad * span).round().clamp(0.0, 1023.0) as u16)
        .collect();

    let stride = rdi_bytes_per_line(reference.width);
    let mut data = vec![0u8; stride * h];
    for y in 0..h {
        pack_raw10_line(
            &merged_u16[y * w..(y + 1) * w],
            &mut data[y * stride..(y + 1) * stride],
        )?;
    }

    let mut merged = reference.clone();
    merged.stride = stride;
    merged.data = data;

    Ok(BurstMergeResult {
        merged_frame: merged,
        frame_count: hdr.frame_count,
        estimated_shifts: hdr.estimated_shifts,
    })
}
