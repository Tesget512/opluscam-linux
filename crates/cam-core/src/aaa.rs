use crate::calibration::{apply_color_look, SensorCalibration};
use crate::profile::FocusProfile;

/// 16x12 metering & AWB grid dimensions (matching GPU-ISP statistics buffer).
pub const STAT_ZONES_X: usize = 16;
pub const STAT_ZONES_Y: usize = 12;
pub const STAT_ZONES_TOTAL: usize = STAT_ZONES_X * STAT_ZONES_Y;

/// Maximum nonlinear digital gain lift applied after sensor exposure & analogue
/// gain saturate (`8.0x = +3 EV` shadow lift without clipping light sources).
pub const MAX_DIGITAL_GAIN: f32 = 8.0;

/// Per-frame GPU/CPU ISP statistics (16x12 AE/AWB grid, 256-bin luminance
/// histogram, 96th-percentile highlight meter, and normalized CDAF sharpness).
#[derive(Clone, Debug)]
pub struct FrameStats {
    pub histogram: [u32; 256],
    pub mean_r: f32,
    pub mean_g: f32,
    pub mean_b: f32,
    /// Post-WB, post-digital-lift mean linear luminance.
    pub mean_luma: f32,
    /// 96th percentile of raw brightest channel in `[0..1]` for highlight protection.
    pub p96_luma: f32,
    pub clipped_fraction: f32,
    /// Exposure-normalized contrast sharpness inside the active AF ROI.
    pub sharpness: f64,
    /// Optional 16x12 per-zone linear unclipped RGB means for Planckian AWB.
    pub zone_rgb: Vec<[f32; 3]>,
    pub zone_counts: Vec<u32>,
}

impl Default for FrameStats {
    fn default() -> Self {
        Self {
            histogram: [0; 256],
            mean_r: 0.0,
            mean_g: 0.0,
            mean_b: 0.0,
            mean_luma: 0.0,
            p96_luma: 0.0,
            clipped_fraction: 0.0,
            sharpness: 0.0,
            zone_rgb: Vec::new(),
            zone_counts: Vec::new(),
        }
    }
}

impl FrameStats {
    /// Computes the 96th percentile luminance from `self.histogram`.
    pub fn compute_p96_from_histogram(&mut self) {
        let total: u64 = self.histogram.iter().map(|&c| c as u64).sum();
        if total == 0 {
            self.p96_luma = self.mean_luma;
            return;
        }
        let thresh = ((total as f64) * 0.96).ceil() as u64;
        let mut acc = 0u64;
        for (bin, &count) in self.histogram.iter().enumerate() {
            acc += count as u64;
            if acc >= thresh {
                self.p96_luma = (bin as f32 + 1.0) / 256.0;
                return;
            }
        }
        self.p96_luma = 1.0;
    }
}

/// RGB white-balance multipliers normalized to `g = 1.0`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AwbGains {
    pub r: f32,
    pub g: f32,
    pub b: f32,
}

impl Default for AwbGains {
    fn default() -> Self {
        Self {
            r: 1.85,
            g: 1.0,
            b: 1.55,
        }
    }
}

impl AwbGains {
    /// Grey-world white balance estimate with conservative clamping.
    pub fn from_stats(stats: &FrameStats) -> Self {
        if stats.mean_r < 1e-4 || stats.mean_g < 1e-4 || stats.mean_b < 1e-4 {
            return Self::default();
        }
        Self {
            r: (stats.mean_g / stats.mean_r).clamp(0.85, 3.2),
            g: 1.0,
            b: (stats.mean_g / stats.mean_b).clamp(0.85, 3.2),
        }
    }

    /// Approximates RGB multipliers for a manual color temperature in Kelvin
    /// (`2000 K .. 10000 K`) relative to D55 daylight (`5500 K`).
    pub fn from_kelvin(kelvin: u32) -> Self {
        let k = (kelvin.clamp(2000, 10000) as f32) / 5500.0;
        let r = (1.85 * k.powf(0.65)).clamp(0.9, 3.2);
        let b = (1.55 * (1.0 / k).powf(0.75)).clamp(0.9, 3.2);
        Self { r, g: 1.0, b }
    }
}

/// Planckian-locus 16x12 zone Auto White Balance controller outputting smooth
/// RGB gains, correlated color temperature, look-folded 3x3 CCM, and 17x13 LSC.
#[derive(Clone, Debug)]
pub struct AwbController {
    pub gains: AwbGains,
    pub measured_ct: f32,
    pub shown_ct: f32,
    pub ccm: [[f32; 3]; 3],
    pub calibration: SensorCalibration,
}

impl AwbController {
    pub fn new(calibration: SensorCalibration) -> Self {
        let ct = 5200.0;
        let (rg, bg) = calibration.locus_at(ct);
        let ccm = apply_color_look(calibration.ccm_at(ct), 1.08, -2.5);
        Self {
            gains: AwbGains {
                r: (1.0 / rg.max(0.1)).clamp(0.9, 3.4),
                g: 1.0,
                b: (1.0 / bg.max(0.1)).clamp(0.9, 3.4),
            },
            measured_ct: ct,
            shown_ct: ct,
            ccm,
            calibration,
        }
    }

    /// Updates AWB gains and CCT-interpolated CCM from 16x12 zone stats (or global fallback).
    /// `smooth_speed` is slower in video mode (`0.10`) to prevent color pumping and
    /// faster in photo mode (`0.22`).
    pub fn update(&mut self, stats: &FrameStats, is_video: bool) {
        const LOCUS_BAND: f32 = 0.08;
        const ZONE_FLOOR: f32 = 4.0 / 1023.0;
        const SHOWN_CT_TARGET: f32 = 5500.0;
        const KEEP_WARM: f32 = 0.42;

        let speed = if is_video { 0.10_f32 } else { 0.22_f32 };
        let mut sum = [0.0_f64; 3];
        let mut fallback = [0.0_f64; 3];

        if !stats.zone_rgb.is_empty() && stats.zone_rgb.len() == stats.zone_counts.len() {
            for (rgb, &cnt) in stats.zone_rgb.iter().zip(&stats.zone_counts) {
                if cnt == 0 || rgb[1] < ZONE_FLOOR {
                    continue;
                }
                let rg = rgb[0] / rgb[1];
                let bg = rgb[2] / rgb[1];
                let weight = cnt as f64;
                fallback[0] += rgb[0] as f64 * weight;
                fallback[1] += rgb[1] as f64 * weight;
                fallback[2] += rgb[2] as f64 * weight;
                let near_locus = self
                    .calibration
                    .project_locus(rg, bg)
                    .is_none_or(|(_, d)| d <= LOCUS_BAND);
                if near_locus {
                    sum[0] += rgb[0] as f64 * weight;
                    sum[1] += rgb[1] as f64 * weight;
                    sum[2] += rgb[2] as f64 * weight;
                }
            }
        } else if stats.mean_g > 1e-4 {
            sum = [
                stats.mean_r as f64,
                stats.mean_g as f64,
                stats.mean_b as f64,
            ];
        }

        if sum[1] <= 0.0 {
            sum = fallback;
        }
        if sum[1] <= 1e-6 {
            return;
        }
        let rg = (sum[0] / sum[1]) as f32;
        let bg = (sum[2] / sum[1]) as f32;
        if !rg.is_finite() || !bg.is_finite() || rg <= 0.05 || bg <= 0.05 {
            return;
        }

        if let Some((light_ct, _)) = self.calibration.project_locus(rg, bg) {
            let mired = 1e6 / self.measured_ct;
            let next_mired = mired + (1e6 / light_ct - mired) * speed;
            self.measured_ct = (1e6 / next_mired).clamp(2200.0, 9500.0);
            self.shown_ct = if self.measured_ct >= SHOWN_CT_TARGET {
                self.measured_ct
            } else {
                let from = 1e6 / self.measured_ct;
                let to = 1e6 / SHOWN_CT_TARGET;
                1e6 / (from + (to - from) * KEEP_WARM)
            };
            let (lrg, lbg) = self.calibration.locus_at(self.shown_ct);
            self.gains = AwbGains {
                r: (1.0 / lrg.max(0.1)).clamp(0.85, 3.4),
                g: 1.0,
                b: (1.0 / lbg.max(0.1)).clamp(0.85, 3.4),
            };
            let sat = if is_video { 1.04 } else { 1.10 };
            self.ccm = apply_color_look(self.calibration.ccm_at(self.shown_ct), sat, -2.5);
        } else {
            let tr = (1.0 / rg).clamp(0.85, 3.2);
            let tb = (1.0 / bg).clamp(0.85, 3.2);
            self.gains.r = (self.gains.r.ln() + (tr.ln() - self.gains.r.ln()) * speed).exp();
            self.gains.b = (self.gains.b.ln() + (tb.ln() - self.gains.b.ln()) * speed).exp();
        }
    }

    pub fn ccm_for_kelvin(&self, kelvin: u32, is_video: bool) -> [[f32; 3]; 3] {
        let sat = if is_video { 1.04 } else { 1.10 };
        apply_color_look(self.calibration.ccm_at(kelvin as f32), sat, -2.5)
    }
}

/// Three-stage damped Auto-Exposure controller:
/// 1. Sensor exposure time (`min_exposure_us ..= max_exposure_us`),
/// 2. Sensor analogue gain (`1.0 ..= max_analogue_gain`),
/// 3. Nonlinear shadow-lifting digital gain (`1.0 ..= MAX_DIGITAL_GAIN`, +3 EV)
///    so bright indoor rooms and low-light scenes stay crisp and well-exposed while
///    preserving specular highlights and screens.
#[derive(Clone, Debug)]
pub struct AeState {
    pub exposure_us: u64,
    pub analogue_gain: f32,
    pub digital_gain: f32,
    pub min_exposure_us: u64,
    pub max_exposure_us: u64,
    pub max_analogue_gain: f32,
    pub max_digital_gain: f32,
    pub target_luma: f32,
    pub video_mode: bool,
    settle_countdown: u8,
}

impl AeState {
    pub fn new(max_analogue_gain: f32) -> Self {
        Self {
            exposure_us: 16_000,
            analogue_gain: 2.0,
            digital_gain: 1.0,
            min_exposure_us: 100,
            max_exposure_us: 33_333,
            max_analogue_gain: max_analogue_gain.max(1.0),
            max_digital_gain: MAX_DIGITAL_GAIN,
            target_luma: 0.22,
            video_mode: false,
            settle_countdown: 0,
        }
    }

    /// Configures AE pacing and shutter ceiling differently for Photo vs. Video pipelines.
    pub fn configure_pipeline(&mut self, is_video: bool, target_fps: u32) {
        self.video_mode = is_video;
        if is_video {
            self.max_exposure_us = if target_fps >= 50 { 16_500 } else { 33_000 };
            self.target_luma = 0.21;
            self.max_digital_gain = 6.0;
        } else {
            // Allow up to 1/15s handheld OIS exposure in dim rooms so real photons replace high ISO.
            self.max_exposure_us = 66_000;
            self.target_luma = 0.23;
            self.max_digital_gain = MAX_DIGITAL_GAIN;
        }
        self.exposure_us = self.exposure_us.min(self.max_exposure_us);
        self.digital_gain = self.digital_gain.min(self.max_digital_gain);
    }

    /// Configures extended optical exposure ceiling for handheld multi-frame Night mode.
    pub fn configure_night_mode(&mut self) {
        self.video_mode = false;
        self.max_exposure_us = 125_000;
        self.target_luma = 0.25;
        self.max_digital_gain = MAX_DIGITAL_GAIN;
    }

    /// On-sensor exposure product (`exposure_us * analogue_gain`).
    pub fn on_sensor_exposure(&self) -> f64 {
        (self.exposure_us as f64) * (self.analogue_gain as f64)
    }

    /// Total effective exposure (`exposure_us * analogue_gain * digital_gain`).
    pub fn total_exposure(&self) -> f64 {
        self.on_sensor_exposure() * (self.digital_gain as f64)
    }

    /// Splits a desired total exposure product into `(exposure_us, analogue_gain, digital_gain)`.
    pub fn split_total(&self, total: f64) -> (u64, f32, f32) {
        let min_tot = self.min_exposure_us as f64;
        let max_sensor = (self.max_exposure_us as f64) * (self.max_analogue_gain as f64);
        let max_tot = max_sensor * (self.max_digital_gain as f64);
        let clamped = total.clamp(min_tot, max_tot);

        if clamped <= self.max_exposure_us as f64 {
            (clamped.round() as u64, 1.0, 1.0)
        } else if clamped <= max_sensor {
            let gain = (clamped / self.max_exposure_us as f64)
                .clamp(1.0, self.max_analogue_gain as f64) as f32;
            (self.max_exposure_us, gain, 1.0)
        } else {
            let digital = (clamped / max_sensor).clamp(1.0, self.max_digital_gain as f64) as f32;
            (self.max_exposure_us, self.max_analogue_gain, digital)
        }
    }

    /// Updates `(exposure_us, analogue_gain)` and `self.digital_gain` from frame
    /// statistics and EV bias. Uses 96th-percentile highlight guard instead of a
    /// brittle 5%-clipped clamp so a bright laptop screen does not crush an entire room.
    pub fn update(&mut self, stats: &FrameStats, ev_bias: f32) -> (u64, f32) {
        if self.settle_countdown > 0 {
            self.settle_countdown -= 1;
            return (self.exposure_us, self.analogue_gain);
        }

        let desired_target = (self.target_luma * 2.0_f32.powf(ev_bias)).clamp(0.05, 0.58);
        let measured = stats.mean_luma.max(0.002);
        let by_mean = desired_target / measured;

        // Soft highlight protection using 96th percentile: only pull back when a broad
        // bright region approaches sensor saturation, never crush dark rooms for a small lamp.
        let p96 = if stats.p96_luma > 0.0 {
            stats.p96_luma
        } else {
            (measured * 2.2).min(1.0)
        };
        let highlight_cap = if ev_bias > 0.1 { 0.97 } else { 0.92 };
        let by_highlights = if stats.clipped_fraction > 0.18 {
            (highlight_cap / p96.max(0.05)).min(0.85)
        } else if stats.clipped_fraction > 0.08 && by_mean > 1.0 {
            (highlight_cap / p96.max(0.05)).max(1.0)
        } else {
            4.0
        };

        let wanted = by_mean.min(by_highlights);
        let dead_band = if self.video_mode { 1.10 } else { 1.07 };
        if wanted < dead_band && wanted > 1.0 / dead_band {
            return (self.exposure_us, self.analogue_gain);
        }

        let max_step = if self.video_mode { 1.32_f32 } else { 1.65_f32 };
        let factor = wanted.sqrt().clamp(1.0 / max_step, max_step);
        let prev_sensor = (self.exposure_us, self.analogue_gain);
        let (exp, gain, digital) = self.split_total(self.total_exposure() * (factor as f64));
        self.exposure_us = exp;
        self.analogue_gain = gain;
        self.digital_gain = digital;

        // Wait 1 settle frame whenever sensor registers changed to prevent oscillation.
        if (exp as i64 - prev_sensor.0 as i64).abs() > 80 || (gain - prev_sensor.1).abs() > 0.05 {
            self.settle_countdown = 1;
        }
        (self.exposure_us, self.analogue_gain)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FocusPhase {
    Idle,
    CoarseSweep,
    FineSweep,
    Locked,
}

/// Two-stage Contrast-Detection Autofocus (CDAF) + Continuous Autofocus (CAF)
/// controller for VCM lenses (`AK7375`/`AK7377`, `0..1023`), respecting frame
/// settling and automatically re-focusing when scene content changes.
#[derive(Clone, Debug)]
pub struct CdafController {
    profile: FocusProfile,
    phase: FocusPhase,
    current_pos: u32,
    best_pos: u32,
    best_sharpness: f64,
    locked_sharpness: f64,
    locked_luma: f32,
    scene_change_frames: u32,
    sweep_end: u32,
    step: u32,
    settle_remaining: u32,
}

impl CdafController {
    pub fn new(profile: FocusProfile) -> Self {
        let start = profile
            .default_position
            .clamp(profile.min_position, profile.max_position);
        Self {
            profile,
            phase: FocusPhase::Idle,
            current_pos: start,
            best_pos: start,
            best_sharpness: -1.0,
            locked_sharpness: 0.0,
            locked_luma: 0.0,
            scene_change_frames: 0,
            sweep_end: start,
            step: 1,
            settle_remaining: 0,
        }
    }

    pub fn phase(&self) -> FocusPhase {
        self.phase
    }

    pub fn current_position(&self) -> u32 {
        self.current_pos
    }

    /// Triggers a full coarse-then-fine autofocus sweep and returns the initial
    /// VCM position to command.
    pub fn trigger(&mut self) -> u32 {
        self.trigger_range(self.profile.min_position, self.profile.max_position)
    }

    /// Triggers a close-focus macro sweep in the upper half of VCM travel
    /// (`560..=max_position` on AK7375/AK7377, ~5-12 cm focusing distance).
    pub fn trigger_macro(&mut self) -> u32 {
        let mid = self.profile.min_position
            + ((self
                .profile
                .max_position
                .saturating_sub(self.profile.min_position))
                * 55)
                / 100;
        self.trigger_range(mid, self.profile.max_position)
    }

    /// Triggers a coarse-then-fine autofocus sweep bounded to `[start, end]`.
    pub fn trigger_range(&mut self, start: u32, end: u32) -> u32 {
        let lo = start.clamp(self.profile.min_position, self.profile.max_position);
        let hi = end.clamp(lo, self.profile.max_position);
        self.phase = FocusPhase::CoarseSweep;
        self.current_pos = lo;
        self.best_pos = lo;
        self.best_sharpness = -1.0;
        self.scene_change_frames = 0;
        self.sweep_end = hi;
        self.step = self.profile.coarse_step.max(1);
        self.settle_remaining = self.profile.settle_frames;
        self.current_pos
    }

    /// Continuous Autofocus (CAF) observer: when focus is `Locked` and the scene
    /// sharpness or brightness shifts significantly for several consecutive frames,
    /// triggers a smooth refocus sweep.
    pub fn observe_caf(&mut self, luma: f32, sharpness: f64, is_macro: bool) -> Option<u32> {
        if self.phase != FocusPhase::Locked {
            return None;
        }
        if self.locked_sharpness <= 1e-4 {
            self.locked_sharpness = sharpness.max(1e-3);
            self.locked_luma = luma;
            return None;
        }
        let sharp_drop =
            sharpness < self.locked_sharpness * 0.68 || sharpness > self.locked_sharpness * 1.55;
        let luma_shift = (luma - self.locked_luma).abs() > 0.12;
        if sharp_drop || luma_shift {
            self.scene_change_frames += 1;
            if self.scene_change_frames >= 8 {
                self.scene_change_frames = 0;
                return Some(if is_macro {
                    self.trigger_macro()
                } else {
                    self.trigger()
                });
            }
        } else {
            self.scene_change_frames = 0;
        }
        None
    }

    /// Feeds one frame's sharpness score. Returns `Some(new_vcm_position)` when
    /// the VCM should be moved, or `None` while waiting to settle / when locked.
    pub fn step_frame(&mut self, sharpness: f64) -> Option<u32> {
        if matches!(self.phase, FocusPhase::Idle | FocusPhase::Locked) {
            return None;
        }
        if self.settle_remaining > 0 {
            self.settle_remaining -= 1;
            return None;
        }
        if sharpness > self.best_sharpness {
            self.best_sharpness = sharpness;
            self.best_pos = self.current_pos;
        }

        if self.current_pos + self.step <= self.sweep_end {
            self.current_pos += self.step;
            self.settle_remaining = self.profile.settle_frames;
            return Some(self.current_pos);
        }

        match self.phase {
            FocusPhase::CoarseSweep => {
                let half_window = self.profile.coarse_step;
                let fine_start = self
                    .best_pos
                    .saturating_sub(half_window)
                    .max(self.profile.min_position);
                let fine_end = (self.best_pos + half_window).min(self.profile.max_position);
                self.phase = FocusPhase::FineSweep;
                self.current_pos = fine_start;
                self.sweep_end = fine_end;
                self.step = self.profile.fine_step.max(1);
                self.best_sharpness = -1.0;
                self.settle_remaining = self.profile.settle_frames;
                Some(self.current_pos)
            }
            FocusPhase::FineSweep => {
                self.phase = FocusPhase::Locked;
                self.current_pos = self.best_pos;
                self.locked_sharpness = self.best_sharpness.max(0.0);
                self.scene_change_frames = 0;
                Some(self.best_pos)
            }
            FocusPhase::Idle | FocusPhase::Locked => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ae_converges_toward_target_luma_and_engages_digital_lift_in_low_light() {
        let mut ae = AeState::new(16.0);
        let dark = FrameStats {
            mean_luma: 0.02,
            p96_luma: 0.08,
            ..Default::default()
        };
        for _ in 0..20 {
            ae.update(&dark, 0.0);
        }
        assert_eq!(ae.exposure_us, ae.max_exposure_us);
        assert!(ae.analogue_gain >= 15.9);
        assert!(ae.digital_gain > 1.5, "low-light digital lift must engage");
    }

    #[test]
    fn cdaf_finds_true_focus_peak_within_fine_step() {
        let profile = FocusProfile {
            min_position: 0,
            max_position: 1023,
            default_position: 320,
            coarse_step: 80,
            fine_step: 16,
            settle_frames: 1,
        };
        let mut af = CdafController::new(profile);
        let true_peak = 468.0_f64;
        let mut pos = af.trigger();

        for _ in 0..200 {
            let dist = (pos as f64) - true_peak;
            let sharpness = 1000.0 / (1.0 + (dist / 35.0).powi(2));
            if let Some(next) = af.step_frame(sharpness) {
                pos = next;
            }
            if af.phase() == FocusPhase::Locked {
                break;
            }
        }
        assert_eq!(af.phase(), FocusPhase::Locked);
        assert!((pos as i32 - true_peak as i32).abs() <= 16);
    }
}
