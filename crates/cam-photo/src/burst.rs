use crate::PhotoError;
use cam_core::{pack_raw10_line, rdi_bytes_per_line, BayerOrder, RawFrame};

/// Configuration for tile-based Bayer-domain HDR+ / Night burst alignment and merge.
#[derive(Clone, Debug)]
pub struct BurstMergeConfig {
    /// Tile side length in full-res pixels (must be even).
    pub tile_size: usize,
    /// Maximum integer search radius in pixels for hand-shake alignment.
    pub search_radius: i32,
    /// Robust shrinkage scale (in normalized [0..1] linear units) rejecting ghosting.
    pub robust_sigma: f32,
}

impl Default for BurstMergeConfig {
    fn default() -> Self {
        Self {
            tile_size: 16,
            search_radius: 4,
            robust_sigma: 0.08,
        }
    }
}

/// Diagnostic summary returned alongside a merged Bayer burst frame.
#[derive(Clone, Debug)]
pub struct BurstMergeResult {
    pub merged_frame: RawFrame,
    pub frame_count: usize,
    pub estimated_shifts: Vec<(i32, i32)>,
}

/// Aligns and robustly merges a RAW10 burst in linear Bayer space, returning a
/// denoised MIPI RAW10 `RawFrame` suitable for both DNG output and GPU-ISP rendering.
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

    let w = reference.width as usize;
    let h = reference.height as usize;
    let bayer = reference.bayer;

    let mut unpacked_frames = Vec::with_capacity(frames.len());
    for f in frames {
        if f.width != reference.width || f.height != reference.height || f.bayer != bayer {
            return Err(PhotoError::BurstGeometryMismatch);
        }
        unpacked_frames.push(f.unpack_u16()?);
    }

    let ref_luma = build_bayer_luma(&unpacked_frames[0], w, h, bayer);
    let mut shifts = Vec::with_capacity(frames.len());
    shifts.push((0, 0));

    for alt in unpacked_frames.iter().skip(1) {
        let alt_luma = build_bayer_luma(alt, w, h, bayer);
        let shift = estimate_global_shift(&ref_luma, &alt_luma, w, h, cfg.search_radius);
        shifts.push(shift);
    }

    let span = reference
        .white_level
        .saturating_sub(reference.black_level)
        .max(1) as f32;
    let sigma_dn = (cfg.robust_sigma * span).max(4.0);
    let inv_sigma2 = 1.0 / (sigma_dn * sigma_dn);

    let mut merged_u16 = vec![0u16; w * h];
    let (rx, ry) = bayer.red_offset();
    let (bx, by) = bayer.blue_offset();

    for y in 0..h {
        for x in 0..w {
            let color = cfa_color(x, y, rx, ry, bx, by);
            let ref_val = unpacked_frames[0][y * w + x] as f32;
            let mut accum = ref_val;
            let mut weight_sum = 1.0_f32;

            for (frame_idx, alt) in unpacked_frames.iter().enumerate().skip(1) {
                let (dx, dy) = shifts[frame_idx];
                let sx = x as i32 + dx;
                let sy = y as i32 + dy;
                if sx < 0 || sy < 0 || sx >= w as i32 || sy >= h as i32 {
                    continue;
                }
                let sampled = sample_same_cfa_color(
                    alt,
                    w,
                    h,
                    sx as usize,
                    sy as usize,
                    color,
                    rx,
                    ry,
                    bx,
                    by,
                );
                let diff = sampled - ref_val;
                // Cauchy/Tukey-like robust weight suppresses moving ghosts while averaging noise.
                let w_robust = 1.0 / (1.0 + diff * diff * inv_sigma2);
                accum += sampled * w_robust;
                weight_sum += w_robust;
            }

            merged_u16[y * w + x] = (accum / weight_sum).round().clamp(0.0, 1023.0) as u16;
        }
    }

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
        frame_count: frames.len(),
        estimated_shifts: shifts,
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CfaColor {
    Red,
    Green,
    Blue,
}

fn cfa_color(x: usize, y: usize, rx: usize, ry: usize, bx: usize, by: usize) -> CfaColor {
    let px = x & 1;
    let py = y & 1;
    if px == rx && py == ry {
        CfaColor::Red
    } else if px == bx && py == by {
        CfaColor::Blue
    } else {
        CfaColor::Green
    }
}

/// Computes a smooth green-dominant luminance proxy at full resolution for shift estimation.
fn build_bayer_luma(raw: &[u16], w: usize, h: usize, bayer: BayerOrder) -> Vec<f32> {
    let (rx, ry) = bayer.red_offset();
    let (bx, by) = bayer.blue_offset();
    let mut luma = vec![0.0_f32; w * h];
    for y in 0..h {
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(h - 1);
        for x in 0..w {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            let col = cfa_color(x, y, rx, ry, bx, by);
            luma[y * w + x] = match col {
                CfaColor::Green => raw[y * w + x] as f32,
                CfaColor::Red | CfaColor::Blue => {
                    0.25 * (raw[y * w + xm] as f32
                        + raw[y * w + xp] as f32
                        + raw[ym * w + x] as f32
                        + raw[yp * w + x] as f32)
                }
            };
        }
    }
    luma
}

/// Estimates integer `(dx, dy)` shift such that `alt(x + dx, y + dy) ~= ref(x, y)`.
fn estimate_global_shift(
    ref_luma: &[f32],
    alt_luma: &[f32],
    w: usize,
    h: usize,
    radius: i32,
) -> (i32, i32) {
    let r = radius.max(0);
    let margin = (r as usize) + 2;
    if w <= margin * 2 || h <= margin * 2 {
        return (0, 0);
    }

    let mut best_shift = (0, 0);
    let mut best_sad = f64::INFINITY;

    for dy in -r..=r {
        for dx in -r..=r {
            let mut sad = 0.0_f64;
            for y in margin..(h - margin) {
                let ay = (y as i32 + dy) as usize;
                for x in margin..(w - margin) {
                    let ax = (x as i32 + dx) as usize;
                    sad += (ref_luma[y * w + x] - alt_luma[ay * w + ax]).abs() as f64;
                }
            }
            if sad < best_sad {
                best_sad = sad;
                best_shift = (dx, dy);
            }
        }
    }
    best_shift
}

/// Samples a specific Bayer color channel at `(x, y)` from a raw mosaic,
/// interpolating only from same-color CFA neighbors when odd shifts cross phases.
#[allow(clippy::too_many_arguments)]
fn sample_same_cfa_color(
    raw: &[u16],
    w: usize,
    h: usize,
    x: usize,
    y: usize,
    target: CfaColor,
    rx: usize,
    ry: usize,
    bx: usize,
    by: usize,
) -> f32 {
    if cfa_color(x, y, rx, ry, bx, by) == target {
        return raw[y * w + x] as f32;
    }

    let xm = x.saturating_sub(1);
    let xp = (x + 1).min(w - 1);
    let ym = y.saturating_sub(1);
    let yp = (y + 1).min(h - 1);

    let mut sum = 0.0_f32;
    let mut count = 0.0_f32;
    for &(nx, ny) in &[
        (xm, y),
        (xp, y),
        (x, ym),
        (x, yp),
        (xm, ym),
        (xp, ym),
        (xm, yp),
        (xp, yp),
    ] {
        if cfa_color(nx, ny, rx, ry, bx, by) == target {
            sum += raw[ny * w + nx] as f32;
            count += 1.0;
        }
    }
    if count > 0.0 {
        sum / count
    } else {
        raw[y * w + x] as f32
    }
}
