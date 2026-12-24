use crate::profile::FocusProfile;

/// Per-frame GPU/CPU ISP statistics (16x12 AE/AWB grid, 256-bin luminance
/// histogram, and contrast-AF Tenengrad/Sobel sharpness metric).
#[derive(Clone, Debug)]
pub struct FrameStats {
    pub histogram: [u32; 256],
    pub mean_r: f32,
    pub mean_g: f32,
    pub mean_b: f32,
    pub mean_luma: f32,
    pub clipped_fraction: f32,
    pub sharpness: f64,
}

impl Default for FrameStats {
    fn default() -> Self {
        Self {
            histogram: [0; 256],
            mean_r: 0.0,
            mean_g: 0.0,
            mean_b: 0.0,
            mean_luma: 0.0,
            clipped_fraction: 0.0,
            sharpness: 0.0,
        }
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
            r: 1.0,
            g: 1.0,
            b: 1.0,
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
            r: (stats.mean_g / stats.mean_r).clamp(0.8, 3.2),
            g: 1.0,
            b: (stats.mean_g / stats.mean_b).clamp(0.8, 3.2),
        }
    }

    /// Approximates RGB multipliers for a manual color temperature in Kelvin
    /// (`2000 K .. 10000 K`) relative to D55 daylight (`5500 K`).
    pub fn from_kelvin(kelvin: u32) -> Self {
        let k = (kelvin.clamp(2000, 10000) as f32) / 5500.0;
        let r = k.powf(0.65).clamp(0.65, 2.6);
        let b = (1.0 / k).powf(0.75).clamp(0.65, 2.6);
        Self { r, g: 1.0, b }
    }
}

/// Smooth damped Auto-Exposure controller with exposure-before-gain priority
/// and highlight protection.
#[derive(Clone, Debug)]
pub struct AeState {
    pub exposure_us: u64,
    pub analogue_gain: f32,
    pub min_exposure_us: u64,
    pub max_exposure_us: u64,
    pub max_analogue_gain: f32,
    pub target_luma: f32,
}

impl AeState {
    pub fn new(max_analogue_gain: f32) -> Self {
        Self {
            exposure_us: 10_000,
            analogue_gain: 1.0,
            min_exposure_us: 100,
            max_exposure_us: 33_333,
            max_analogue_gain: max_analogue_gain.max(1.0),
            target_luma: 0.18,
        }
    }

    /// Updates `(exposure_us, analogue_gain)` from frame statistics and EV bias.
    pub fn update(&mut self, stats: &FrameStats, ev_bias: f32) -> (u64, f32) {
        let desired_target = (self.target_luma * 2.0_f32.powf(ev_bias)).clamp(0.04, 0.55);
        let measured = stats.mean_luma.max(0.005);
        let mut ratio = (desired_target / measured).clamp(0.25, 4.0);
        // Protect highlights when >5% of pixels saturate.
        if stats.clipped_fraction > 0.05 && ratio > 1.0 {
            ratio = 1.0;
        } else if stats.clipped_fraction > 0.12 {
            ratio = ratio.min(0.8);
        }
        // Damped step to prevent oscillation across sensor settle frames.
        let damped = 1.0 + (ratio - 1.0) * 0.45;
        let current_total = (self.exposure_us as f64) * (self.analogue_gain as f64);
        let next_total = (current_total * (damped as f64)).clamp(
            self.min_exposure_us as f64,
            (self.max_exposure_us as f64) * (self.max_analogue_gain as f64),
        );

        if next_total <= self.max_exposure_us as f64 {
            self.exposure_us = next_total.round() as u64;
            self.analogue_gain = 1.0;
        } else {
            self.exposure_us = self.max_exposure_us;
            self.analogue_gain = (next_total / (self.max_exposure_us as f64))
                .clamp(1.0, self.max_analogue_gain as f64) as f32;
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

/// Two-stage Contrast-Detection Autofocus (CDAF) controller for VCM lenses
/// such as the AK7377 (`0..1023`), respecting per-step frame settling.
#[derive(Clone, Debug)]
pub struct CdafController {
    profile: FocusProfile,
    phase: FocusPhase,
    current_pos: u32,
    best_pos: u32,
    best_sharpness: f64,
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
        self.sweep_end = hi;
        self.step = self.profile.coarse_step.max(1);
        self.settle_remaining = self.profile.settle_frames;
        self.current_pos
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
    fn ae_converges_toward_target_luma() {
        let mut ae = AeState::new(16.0);
        let dark = FrameStats {
            mean_luma: 0.04,
            ..Default::default()
        };
        let (exp1, gain1) = ae.update(&dark, 0.0);
        assert!(exp1 > 10_000);
        assert!(gain1 >= 1.0);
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
