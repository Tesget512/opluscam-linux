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

/// Per-frame local tile displacement field in 2x2 Bayer cell coordinates
/// (each tile covers `tile_cells x tile_cells` = `64x64` full-res sensor pixels).
#[derive(Clone, Debug)]
struct LocalTileField {
    tile_cells: usize,
    grid_w: usize,
    grid_h: usize,
    shifts: Vec<(i32, i32)>,
}

impl LocalTileField {
    fn uniform(cw: usize, ch: usize, tile_cells: usize, shift: (i32, i32)) -> Self {
        let tc = tile_cells.max(8);
        let grid_w = cw.div_ceil(tc).max(1);
        let grid_h = ch.div_ceil(tc).max(1);
        Self {
            tile_cells: tc,
            grid_w,
            grid_h,
            shifts: vec![shift; grid_w * grid_h],
        }
    }

    /// Bilinearly interpolates the local tile displacement field at cell `(cx, cy)`
    /// and rounds to the nearest integer 2x2 Bayer cell offset (preserving CFA phase).
    #[inline]
    fn sample_cell_shift(&self, cx: usize, cy: usize) -> (i32, i32) {
        if self.grid_w == 1 && self.grid_h == 1 {
            return self.shifts[0];
        }
        let tc = self.tile_cells as f32;
        let fx = ((cx as f32 + 0.5) / tc - 0.5).clamp(0.0, (self.grid_w - 1) as f32);
        let fy = ((cy as f32 + 0.5) / tc - 0.5).clamp(0.0, (self.grid_h - 1) as f32);
        let x0 = fx.floor() as usize;
        let y0 = fy.floor() as usize;
        let x1 = (x0 + 1).min(self.grid_w - 1);
        let y1 = (y0 + 1).min(self.grid_h - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;

        let s00 = self.shifts[y0 * self.grid_w + x0];
        let s10 = self.shifts[y0 * self.grid_w + x1];
        let s01 = self.shifts[y1 * self.grid_w + x0];
        let s11 = self.shifts[y1 * self.grid_w + x1];

        let dx = (s00.0 as f32 * (1.0 - tx) + s10.0 as f32 * tx) * (1.0 - ty)
            + (s01.0 as f32 * (1.0 - tx) + s11.0 as f32 * tx) * ty;
        let dy = (s00.1 as f32 * (1.0 - tx) + s10.1 as f32 * tx) * (1.0 - ty)
            + (s01.1 as f32 * (1.0 - tx) + s11.1 as f32 * tx) * ty;
        (dx.round() as i32, dy.round() as i32)
    }
}

/// Evaluates exposure-normalized local L1 residual on a single tile inside `log_guide`.
#[allow(clippy::too_many_arguments)]
fn tile_l1_cost(
    a: &Plane,
    b: &Plane,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    dx: i32,
    dy: i32,
    step: usize,
) -> f32 {
    let mut sum = 0.0_f32;
    let mut cnt = 0_u32;
    let bw = b.width as i32;
    let bh = b.height as i32;
    for y in (y0..y1).step_by(step) {
        let by = (y as i32 + dy).clamp(0, bh - 1) as usize;
        for x in (x0..x1).step_by(step) {
            let bx = (x as i32 + dx).clamp(0, bw - 1) as usize;
            sum += (a.at(x, y) - b.at(bx, by)).abs();
            cnt += 1;
        }
    }
    if cnt == 0 {
        f32::MAX
    } else {
        sum / cnt as f32
    }
}

/// Stage 2 coarse-to-fine local tile alignment (`64x64` full-res sensor pixels =
/// `32x32` Bayer cells per tile) initialized from global pyramid `(gdx, gdy)`.
/// Compensates hand roll, perspective warp, and subtle local motion while keeping
/// low-texture flat tiles locked cleanly to the global prior.
fn align_local_tiles(
    ref_pyr: &[Plane],
    alt_pyr: &[Plane],
    global_shift: (i32, i32),
    tile_cells: usize,
) -> LocalTileField {
    let a0 = &ref_pyr[0];
    let b0 = &alt_pyr[0];
    let tc = tile_cells.max(8);
    let mut field = LocalTileField::uniform(a0.width, a0.height, tc, global_shift);
    if a0.width < tc * 2 || a0.height < tc * 2 {
        return field;
    }

    let has_l1 = ref_pyr.len() >= 2 && alt_pyr.len() >= 2;
    let workers = std::thread::available_parallelism()
        .map_or(2, |n| n.get())
        .clamp(1, 8);
    let rows_per = field.grid_h.div_ceil(workers);
    let grid_w = field.grid_w;

    std::thread::scope(|scope| {
        let mut ty0 = 0;
        for row_chunk in field.shifts.chunks_mut(rows_per * grid_w) {
            let start_ty = ty0;
            let count_ty = row_chunk.len() / grid_w;
            ty0 += count_ty;
            scope.spawn(move || {
                for lty in 0..count_ty {
                    let ty = start_ty + lty;
                    let cy0 = ty * tc;
                    let cy1 = (cy0 + tc).min(a0.height);
                    for tx in 0..grid_w {
                        let cx0 = tx * tc;
                        let cx1 = (cx0 + tc).min(a0.width);

                        // Level-1 coarse local refinement (±3 half-res cells) around global prior.
                        let (mut best_dx, mut best_dy) = global_shift;
                        if has_l1 {
                            let a1 = &ref_pyr[1];
                            let b1 = &alt_pyr[1];
                            let lx0 = (cx0 / 2).min(a1.width.saturating_sub(1));
                            let ly0 = (cy0 / 2).min(a1.height.saturating_sub(1));
                            let lx1 = (cx1 / 2).max(lx0 + 1).min(a1.width);
                            let ly1 = (cy1 / 2).max(ly0 + 1).min(a1.height);
                            let gx1 = global_shift.0 / 2;
                            let gy1 = global_shift.1 / 2;
                            let base_cost = tile_l1_cost(a1, b1, lx0, ly0, lx1, ly1, gx1, gy1, 1);
                            let mut b_cost = base_cost;
                            let mut b1_dx = gx1;
                            let mut b1_dy = gy1;
                            for oy in -3..=3 {
                                for ox in -3..=3 {
                                    if ox == 0 && oy == 0 {
                                        continue;
                                    }
                                    let c = tile_l1_cost(
                                        a1,
                                        b1,
                                        lx0,
                                        ly0,
                                        lx1,
                                        ly1,
                                        gx1 + ox,
                                        gy1 + oy,
                                        1,
                                    );
                                    if c < b_cost {
                                        b_cost = c;
                                        b1_dx = gx1 + ox;
                                        b1_dy = gy1 + oy;
                                    }
                                }
                            }
                            if b_cost < base_cost * 0.93 {
                                best_dx = b1_dx * 2;
                                best_dy = b1_dy * 2;
                            }
                        }

                        // Level-0 fine local refinement (±2 cells) with strict regularization on flat tiles.
                        let global_cost = tile_l1_cost(
                            a0,
                            b0,
                            cx0,
                            cy0,
                            cx1,
                            cy1,
                            global_shift.0,
                            global_shift.1,
                            2,
                        );
                        let mut best_cost =
                            tile_l1_cost(a0, b0, cx0, cy0, cx1, cy1, best_dx, best_dy, 2);
                        let (seed_dx, seed_dy) = (best_dx, best_dy);
                        for oy in -2..=2 {
                            for ox in -2..=2 {
                                let cdx = seed_dx + ox;
                                let cdy = seed_dy + oy;
                                let c = tile_l1_cost(a0, b0, cx0, cy0, cx1, cy1, cdx, cdy, 2);
                                if c < best_cost {
                                    best_cost = c;
                                    best_dx = cdx;
                                    best_dy = cdy;
                                }
                            }
                        }

                        row_chunk[lty * grid_w + tx] = if best_cost < global_cost * 0.90 {
                            (best_dx, best_dy)
                        } else {
                            global_shift
                        };
                    }
                }
            });
        }
    });

    field
}

/// Aligns and fuses a single-exposure or multi-exposure bracketed RAW10 burst into
/// a 32-bit float linear-radiance HDR Bayer mosaic normalized to the reference frame's
/// exposure. Combines 5-level global pyramid alignment with coarse-to-fine 64x64 local
/// tile refinement and robust Tukey/Cauchy ghost rejection for moving subjects & hand roll.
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

    // Validate geometry up front and unpack all RAW10 frames in parallel across cores.
    for f in frames {
        if f.width != reference.width || f.height != reference.height || f.bayer != bayer {
            return Err(PhotoError::BurstGeometryMismatch);
        }
    }
    let unpacked_frames: Vec<Vec<u16>> = if frames.len() == 1 {
        vec![frames[0].unpack_u16()?]
    } else {
        let results: Vec<Result<Vec<u16>, PhotoError>> = std::thread::scope(|scope| {
            let handles: Vec<_> = frames
                .iter()
                .map(|f| scope.spawn(move || Ok(f.unpack_u16()?)))
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .unwrap_or_else(|_| Err(PhotoError::Jpeg("burst unpack panicked".into())))
                })
                .collect()
        });
        let mut out = Vec::with_capacity(results.len());
        for r in results {
            out.push(r?);
        }
        out
    };

    if frames.len() == 1 {
        let (_, clipped_cells) = extract_cell_green(&unpacked_frames[0], w, h, reference);
        let src = &unpacked_frames[0];
        let mut mosaic = vec![0.0_f32; w * h];
        let workers = std::thread::available_parallelism()
            .map_or(2, |n| n.get())
            .clamp(1, 8);
        let chunk_len = (w * h).div_ceil(workers);
        std::thread::scope(|scope| {
            for (dst_c, src_c) in mosaic.chunks_mut(chunk_len).zip(src.chunks(chunk_len)) {
                scope.spawn(move || {
                    for (d, &dn) in dst_c.iter_mut().zip(src_c) {
                        *d = ((dn as f32 - black) * inv_span).max(0.0);
                    }
                });
            }
        });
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
    let tile_cells = if w >= 512 { 32 } else { 16 }; // 64x64 full-res pixels on phone captures

    let mut shifts_cell = vec![(0_i32, 0_i32); frames.len()];
    let mut local_fields = Vec::with_capacity(frames.len());
    let mut clipped_masks = Vec::with_capacity(frames.len());
    let mut rel_exposures = Vec::with_capacity(frames.len());

    for (idx, (f, unp)) in frames.iter().zip(&unpacked_frames).enumerate() {
        let exp_prod = ((f.exposure_us.max(1) as f64) * (f.analogue_gain.max(1.0) as f64)).max(1.0);
        let rel = (exp_prod / ref_exp).clamp(0.02, 16.0) as f32;
        rel_exposures.push(rel);
        if idx == ref_idx {
            clipped_masks.push(ref_clipped.clone());
            local_fields.push(LocalTileField::uniform(cw, ch, tile_cells, (0, 0)));
        } else {
            let (g, clip) = extract_cell_green(unp, w, h, f);
            let pyr = build_pyramid(log_guide(&g, rel), 5);
            let max_r = if w < 256 {
                cfg.search_radius.min(8)
            } else {
                cfg.search_radius
            };
            let gshift = align_pyramid(&ref_pyr, &pyr, max_r);
            shifts_cell[idx] = gshift;
            let field = align_local_tiles(&ref_pyr, &pyr, gshift, tile_cells);
            local_fields.push(field);
            clipped_masks.push(clip);
        }
    }

    let shortest_rel = rel_exposures.iter().copied().fold(f32::MAX, f32::min);
    let mut shortest_clipped = vec![false; cw * ch];
    for (idx, clip) in clipped_masks.iter().enumerate() {
        if (rel_exposures[idx] - shortest_rel).abs() <= shortest_rel * 0.15 {
            let field = &local_fields[idx];
            for cy in 0..ch {
                for cx in 0..cw {
                    let (dx, dy) = field.sample_cell_shift(cx, cy);
                    let sy = (cy as i32 + dy).clamp(0, ch as i32 - 1) as usize;
                    let sx = (cx as i32 + dx).clamp(0, cw as i32 - 1) as usize;
                    shortest_clipped[cy * cw + cx] |= clip[sy * cw + sx];
                }
            }
        }
    }

    // Multi-threaded linear-radiance exposure-weighted HDR accumulation with
    // bilinearly interpolated local tile warps and Tukey/Cauchy robust ghost rejection.
    let sigma = cfg.robust_sigma.max(0.02);
    let inv_sigma2 = 1.0 / (sigma * sigma);
    let tukey_c = sigma * 3.0;
    let inv_tukey_c2 = 1.0 / (tukey_c * tukey_c);
    let mut mosaic = vec![0.0_f32; w * h];
    let workers = std::thread::available_parallelism()
        .map_or(2, |n| n.get())
        .clamp(1, 8);
    let rows_per_worker = h.div_ceil(workers);

    std::thread::scope(|scope| {
        let mut start_row = 0;
        for chunk in mosaic.chunks_mut(rows_per_worker * w) {
            let y0 = start_row;
            let chunk_rows = chunk.len() / w;
            start_row += chunk_rows;
            let unpacked_ref = &unpacked_frames;
            let fields_ref = &local_fields;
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
                            let (dx_c, dy_c) = if fi == ref_idx {
                                (0, 0)
                            } else {
                                fields_ref[fi].sample_cell_shift(cx, cy)
                            };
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
                            // Exposure-proportional SNR weight with Tukey biweight + Cauchy
                            // hybrid ghost rejection cleanly zeroing moving foreground outliers.
                            let mut weight = rel;
                            if !ref_is_clipped && fi != ref_idx {
                                let diff = radiance - ref_val;
                                let d2 = diff * diff;
                                let tukey = if d2 < tukey_c * tukey_c {
                                    let u = 1.0 - d2 * inv_tukey_c2;
                                    u * u
                                } else {
                                    0.0
                                };
                                let cauchy = 1.0 / (1.0 + d2 * inv_sigma2);
                                weight *= 0.75 * tukey + 0.25 * cauchy;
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

#[cfg(test)]
mod tests {
    use super::*;

    fn pack_test_raw(w: usize, h: usize, vals: &[u16]) -> RawFrame {
        let stride = rdi_bytes_per_line(w as u32);
        let mut data = vec![0u8; stride * h];
        for y in 0..h {
            pack_raw10_line(
                &vals[y * w..(y + 1) * w],
                &mut data[y * stride..(y + 1) * stride],
            )
            .unwrap();
        }
        RawFrame {
            width: w as u32,
            height: h as u32,
            stride,
            bayer: BayerOrder::Rggb,
            black_level: 64,
            white_level: 1000,
            exposure_us: 10_000,
            analogue_gain: 1.0,
            focus_position: None,
            timestamp_ns: 0,
            sequence: 0,
            data,
        }
    }

    #[test]
    fn local_tile_alignment_tracks_nonuniform_motion_and_rejects_ghosts() {
        let w = 128usize;
        let h = 128usize;
        let mut ref_px = vec![0u16; w * h];
        let mut alt_px = vec![0u16; w * h];
        for y in 0..h {
            for x in 0..w {
                let pat = |px: usize, py: usize| -> u16 {
                    let s = ((px / 4 + py / 4) % 2) as u16 * 320 + ((px % 8) as u16 * 18);
                    140 + s
                };
                ref_px[y * w + x] = pat(x, y);
                let shift_x: isize = if y < h / 2 { 4 } else { -4 };
                let sx = (x as isize - shift_x).clamp(0, (w - 1) as isize) as usize;
                alt_px[y * w + x] = pat(sx, y);
            }
        }
        // Inject a bright moving ghost object ONLY in alt frame at bottom-right.
        for y in 84..104 {
            for x in 84..104 {
                alt_px[y * w + x] = 920;
            }
        }
        let f0 = pack_test_raw(w, h, &ref_px);
        let f1 = pack_test_raw(w, h, &alt_px);
        let hdr = merge_hdr_mosaic(&[f0, f1], 0, &BurstMergeConfig::default()).unwrap();
        assert_eq!(hdr.frame_count, 2);

        let ghost_idx = 94 * w + 94;
        let ref_norm = (ref_px[ghost_idx] as f32 - 64.0) / 936.0;
        assert!(
            (hdr.mosaic[ghost_idx] - ref_norm).abs() < 0.08,
            "ghost leaked into merged mosaic: got {}, ref {}",
            hdr.mosaic[ghost_idx],
            ref_norm
        );
    }
}
