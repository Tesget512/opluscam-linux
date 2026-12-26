use crate::calibration::{apply_color_look, EepromAfCalib, SensorCalibration};
use crate::profile::FocusProfile;

/// 16x12 metering & AWB grid dimensions (matching GPU-ISP statistics buffer).
pub const STAT_ZONES_X: usize = 16;
pub const STAT_ZONES_Y: usize = 12;
pub const STAT_ZONES_TOTAL: usize = STAT_ZONES_X * STAT_ZONES_Y;

/// Maximum nonlinear digital gain lift applied after sensor exposure & analogue
/// gain saturate (`10.0x = +3.3 EV` shadow lift without clipping light sources).
pub const MAX_DIGITAL_GAIN: f32 = 10.0;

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
        let ccm = apply_color_look(
            calibration.ccm_at(ct),
            calibration.tuning.saturation_photo,
            calibration.tuning.hue_shift_deg,
        );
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
    pub fn update(&mut self, stats: &FrameStats, is_video: bool) {
        self.update_with_gain(stats, is_video, 1.0);
    }

    /// Updates AWB gains and CCT-interpolated CCM with stock `cv12_ipe_v2`
    /// gain-adaptive chroma saturation (`effective_gain = analogue_gain * digital_gain`).
    pub fn update_with_gain(&mut self, stats: &FrameStats, is_video: bool, effective_gain: f32) {
        const LOCUS_BAND: f32 = 0.08;
        const SHOWN_CT_TARGET: f32 = 5500.0;
        const KEEP_WARM: f32 = 0.22;

        // Adaptive noise floor: reject dark ISO-6400 shadow zones so sensor read/shot
        // noise never biases backlit daylight rooms warm (causing cyan-green window tint).
        let zone_floor = (0.005 + 0.0012 * effective_gain.max(1.0).sqrt()).min(0.032);
        let speed = if is_video { 0.08_f32 } else { 0.22_f32 };
        let mut sum = [0.0_f64; 3];
        let mut fallback = [0.0_f64; 3];

        if !stats.zone_rgb.is_empty() && stats.zone_rgb.len() == stats.zone_counts.len() {
            for (rgb, &cnt) in stats.zone_rgb.iter().zip(&stats.zone_counts) {
                if cnt == 0 || rgb[1] < zone_floor {
                    continue;
                }
                let rg = rgb[0] / rgb[1];
                let bg = rgb[2] / rgb[1];
                // Weight brighter neutral zones higher (Chromatix bright-neutral weighting)
                // so a sunlit window curtain or white ceiling anchors CCT over dim warm wood.
                let luma_w = 0.25 + (rgb[1].clamp(0.0, 0.90) as f64).sqrt() * 2.4;
                let weight = (cnt as f64) * luma_w;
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
            let sat = self
                .calibration
                .tuning
                .effective_saturation(is_video, effective_gain);
            self.ccm = apply_color_look(
                self.calibration.ccm_at(self.shown_ct),
                sat,
                self.calibration.tuning.hue_shift_deg,
            );
        } else {
            let tr = (1.0 / rg).clamp(0.85, 3.2);
            let tb = (1.0 / bg).clamp(0.85, 3.2);
            self.gains.r = (self.gains.r.ln() + (tr.ln() - self.gains.r.ln()) * speed).exp();
            self.gains.b = (self.gains.b.ln() + (tb.ln() - self.gains.b.ln()) * speed).exp();
        }
    }

    /// Computes sensor-calibrated WB gains for a manual Kelvin setting (`2000..=8000 K`)
    /// directly along this sensor's Chromatix `refPtV1` Planckian locus + EEPROM AWB ratio.
    pub fn gains_for_kelvin(&self, kelvin: u32) -> AwbGains {
        let (rg, bg) = self.calibration.locus_at(kelvin.clamp(2000, 10000) as f32);
        AwbGains {
            r: (1.0 / rg.max(0.1)).clamp(0.85, 3.6),
            g: 1.0,
            b: (1.0 / bg.max(0.1)).clamp(0.85, 3.6),
        }
    }

    pub fn ccm_for_kelvin(&self, kelvin: u32, is_video: bool) -> [[f32; 3]; 3] {
        self.ccm_for_kelvin_with_gain(kelvin, is_video, 1.0)
    }

    pub fn ccm_for_kelvin_with_gain(
        &self,
        kelvin: u32,
        is_video: bool,
        effective_gain: f32,
    ) -> [[f32; 3]; 3] {
        let sat = self
            .calibration
            .tuning
            .effective_saturation(is_video, effective_gain);
        apply_color_look(
            self.calibration.ccm_at(kelvin as f32),
            sat,
            self.calibration.tuning.hue_shift_deg,
        )
    }
}

/// Mains power-line anti-banding mode eliminating rolling-shutter flicker under
/// AC indoor lighting (100 Hz ripple on 50 Hz mains -> 10,000 us period;
/// 120 Hz ripple on 60 Hz mains -> 8,333 us period).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AntiBandingMode {
    /// 50 Hz mains (China/EU/Asia): quantize exposures >= 10 ms to multiples of 10,000 us.
    #[default]
    Hz50,
    /// 60 Hz mains (US/JP/TW): quantize exposures >= 8.33 ms to multiples of 8,333 us.
    Hz60,
    /// Disabled: continuous sensor shutter time.
    Off,
}

impl AntiBandingMode {
    #[inline]
    pub const fn period_us(self) -> Option<u64> {
        match self {
            Self::Hz50 => Some(10_000),
            Self::Hz60 => Some(8_333),
            Self::Off => None,
        }
    }

    /// Snaps a maximum exposure ceiling down to an exact integer banding multiple
    /// (never returning 0 if `max_us` is below one banding period).
    #[inline]
    pub const fn snap_ceiling_us(self, max_us: u64) -> u64 {
        match self.period_us() {
            Some(p) if max_us >= p => (max_us / p) * p,
            _ => max_us,
        }
    }
}

/// Three-stage damped Auto-Exposure controller with mains anti-banding:
/// 1. Sensor exposure time (`min_exposure_us ..= max_exposure_us`), quantized to
///    exact integer multiples of the mains flicker period (`10,000 us` for 50 Hz)
///    whenever exposure >= 1 period so indoor 60fps/30fps video has zero banding,
/// 2. Sensor analogue gain (`1.0 ..= max_analogue_gain`), smoothly absorbing
///    exposure remainders between banding steps,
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
    pub antibanding: AntiBandingMode,
    settle_countdown: u8,
    fast_converge_frames: u8,
}

impl AeState {
    pub fn new(max_analogue_gain: f32) -> Self {
        Self {
            exposure_us: 20_000,
            analogue_gain: 4.0,
            digital_gain: 1.0,
            min_exposure_us: 100,
            max_exposure_us: 30_000,
            max_analogue_gain: max_analogue_gain.max(1.0),
            max_digital_gain: 3.0,
            target_luma: 0.175,
            video_mode: false,
            antibanding: AntiBandingMode::Hz50,
            settle_countdown: 0,
            fast_converge_frames: 8,
        }
    }

    /// Triggers rapid 1-2 frame AE convergence (used on cold start, mode switch,
    /// tap-to-meter, and user EV slider drag so brightness responds immediately).
    pub fn trigger_fast_converge(&mut self) {
        self.fast_converge_frames = 6;
        self.settle_countdown = 0;
    }

    /// Returns `true` during initial cold-start / EV-drag fast convergence frames.
    pub fn is_fast_converging(&self) -> bool {
        self.fast_converge_frames > 0
    }

    /// Immediately shifts on-sensor + digital exposure by `delta_ev` stops so dragging
    /// the viewfinder EV slider or Pro EV dial yields instantaneous visual feedback
    /// on the very next frame (including while AE/AF is locked).
    pub fn apply_ev_delta(&mut self, delta_ev: f32) {
        if delta_ev.abs() < 1e-4 {
            return;
        }
        let scale = 2.0_f64.powf(f64::from(delta_ev) * 0.90);
        let (exp, gain, dig) = self.split_total(self.total_exposure() * scale);
        self.exposure_us = exp;
        self.analogue_gain = gain;
        self.digital_gain = dig;
        self.fast_converge_frames = 6;
        self.settle_countdown = 0;
    }

    /// Configures AE pacing and shutter ceiling differently for Photo vs. Video pipelines,
    /// snapping the ceiling to an exact anti-banding period (`10,000 us` for 60fps 50Hz,
    /// `30,000 us` for 30fps 50Hz, `60,000 us` for Photo 50Hz) to prevent AC flicker beats.
    pub fn configure_pipeline(&mut self, is_video: bool, target_fps: u32) {
        self.video_mode = is_video;
        if is_video {
            let raw_max = if target_fps >= 100 {
                8_000
            } else if target_fps >= 50 {
                16_500
            } else {
                33_000
            };
            self.max_exposure_us = self.antibanding.snap_ceiling_us(raw_max);
            self.target_luma = 0.175;
            self.max_digital_gain = 3.0;
        } else {
            // Allow up to 1/12.5s (80 ms = 8x 50Hz cycles) handheld OIS exposure in dim rooms.
            // Target 18% middle grey (0.175 linear -> ~sRGB 122 on stock gamma15+s_curve_lut)
            // and cap photo digital gain at 2.5x so dim rooms keep natural mood, highlight
            // headroom, and instant negative-EV ISO reduction instead of noisy digital over-lift.
            self.max_exposure_us = self.antibanding.snap_ceiling_us(80_000);
            self.target_luma = 0.175;
            self.max_digital_gain = 2.5;
        }
        let (exp, gain, dig) = self.split_total(self.total_exposure());
        self.exposure_us = exp;
        self.analogue_gain = gain;
        self.digital_gain = dig;
        self.fast_converge_frames = 6;
        self.settle_countdown = 0;
    }

    /// Configures extended optical exposure ceiling for handheld multi-frame Night mode.
    pub fn configure_night_mode(&mut self) {
        self.video_mode = false;
        self.max_exposure_us = self.antibanding.snap_ceiling_us(180_000);
        self.target_luma = 0.21;
        self.max_digital_gain = 4.5;
        self.fast_converge_frames = 6;
        self.settle_countdown = 0;
    }

    /// Returns `true` while AE is waiting for newly written sensor exposure/gain registers
    /// to propagate through the CAMSS capture ring (AF must pause while settling).
    pub fn is_settling(&self) -> bool {
        self.settle_countdown > 0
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
    /// When mains anti-banding is enabled (`50 Hz` / `60 Hz`) and `total >= period_us`,
    /// quantizes `exposure_us` strictly to an integer multiple of `period_us` up to
    /// `max_exposure_us` and absorbs the fractional remainder seamlessly into `analogue_gain`.
    pub fn split_total(&self, total: f64) -> (u64, f32, f32) {
        let min_tot = self.min_exposure_us as f64;
        let eff_max_exp = self.antibanding.snap_ceiling_us(self.max_exposure_us);
        let max_sensor = (eff_max_exp as f64) * (self.max_analogue_gain as f64);
        let max_tot = max_sensor * (self.max_digital_gain as f64);
        let clamped = total.clamp(min_tot, max_tot);

        if let Some(period) = self.antibanding.period_us() {
            if eff_max_exp >= period && clamped >= period as f64 {
                let max_steps = (eff_max_exp / period).max(1);
                let steps = ((clamped / period as f64).floor() as u64).clamp(1, max_steps);
                let exp = steps * period;
                let rem_gain = clamped / exp as f64;
                if rem_gain <= self.max_analogue_gain as f64 {
                    return (
                        exp,
                        rem_gain.clamp(1.0, self.max_analogue_gain as f64) as f32,
                        1.0,
                    );
                }
                let digital =
                    (clamped / max_sensor).clamp(1.0, self.max_digital_gain as f64) as f32;
                return (eff_max_exp, self.max_analogue_gain, digital);
            }
        }

        if clamped <= eff_max_exp as f64 {
            (clamped.round() as u64, 1.0, 1.0)
        } else if clamped <= max_sensor {
            let gain =
                (clamped / eff_max_exp as f64).clamp(1.0, self.max_analogue_gain as f64) as f32;
            (eff_max_exp, gain, 1.0)
        } else {
            let digital = (clamped / max_sensor).clamp(1.0, self.max_digital_gain as f64) as f32;
            (eff_max_exp, self.max_analogue_gain, digital)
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

        // Gentle dim-room natural exposure rolloff (flagship scene intelligence):
        // when on-sensor exposure is already high (e.g. 80ms @ ISO 1600-6400), ease target
        // by up to -0.35 EV so dim bedrooms retain authentic contrast & highlight headroom
        // instead of cranking digital gain and blowing out screens/lamps.
        let dim_taper = if !self.video_mode && ev_bias <= 0.05 {
            let sens = self.on_sensor_exposure();
            let t = ((sens / 640_000.0).max(1.0).log2() / 3.0).clamp(0.0, 1.0) as f32;
            1.0 - 0.22 * t
        } else {
            1.0
        };
        let desired_target =
            (self.target_luma * dim_taper * 2.0_f32.powf(ev_bias)).clamp(0.025, 0.85);

        // Flagship center-weighted zone metering that accounts for clipped pixels:
        // `stats.zone_rgb` omits sensor-clipped pixels so AWB stays uncorrupted, so we
        // fold `stats.clipped_fraction` back in at 1.0 linear radiance to eliminate the
        // overexposure feedback loop where clipped skies/walls hid from AE metering.
        let clip_frac = stats.clipped_fraction.clamp(0.0, 0.95);
        let measured = if !stats.zone_rgb.is_empty()
            && stats.zone_rgb.len() == stats.zone_counts.len()
            && stats.mean_g > 1e-5
        {
            let lift_scale = (stats.mean_luma / stats.mean_g).clamp(0.5, 16.0);
            let mut w_sum = 0.0_f64;
            let mut capped_sum = 0.0_f64;
            let mut log_sum = 0.0_f64;
            for (idx, (rgb, &cnt)) in stats.zone_rgb.iter().zip(&stats.zone_counts).enumerate() {
                if cnt == 0 {
                    continue;
                }
                let zx = (idx % STAT_ZONES_X) as f64 / (STAT_ZONES_X - 1) as f64 - 0.5;
                let zy = (idx / STAT_ZONES_X) as f64 / (STAT_ZONES_Y - 1) as f64 - 0.5;
                let center_w = 1.0 + 0.85 * (-4.5 * (zx * zx + zy * zy)).exp();
                let raw_y = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
                let z_luma = (raw_y * lift_scale) as f64;
                let cap = if self.video_mode {
                    (0.88 * 2.0_f32.powf(ev_bias.max(0.0) * 0.20)).clamp(0.88, 0.98) as f64
                } else {
                    (0.85 * 2.0_f32.powf(ev_bias.max(0.0) * 0.25)).clamp(0.85, 0.98) as f64
                };
                let z_cap = z_luma.min(cap);
                capped_sum += z_cap * center_w;
                log_sum += z_cap.max(0.003).ln() * center_w;
                w_sum += center_w;
            }
            if w_sum > 0.0 {
                let unclipped_mean = (capped_sum / w_sum) as f32;
                let unclipped_log = (log_sum / w_sum).exp() as f32;
                let eff_arith = unclipped_mean * (1.0 - clip_frac) + clip_frac;
                let eff_log = unclipped_log * (1.0 - clip_frac) + 0.85 * clip_frac;
                let blend = if self.video_mode {
                    0.22 * eff_log + 0.78 * eff_arith
                } else {
                    0.25 * eff_log + 0.75 * eff_arith
                };
                blend.max(0.002)
            } else {
                stats.mean_luma.max(0.002)
            }
        } else {
            stats.mean_luma.max(0.002)
        };
        let by_mean = desired_target / measured;

        // Flagship highlight-weighted protection: keep raw sensor highlight clipping tight
        // (3.5% soft / 8.5% hard in Photo, 2.5% / 6% in Video) so bright skies, white walls,
        // and backlit subjects preserve clean texture before HDR fusion & filmic rolloff.
        let p96 = if stats.p96_luma > 0.0 {
            stats.p96_luma
        } else {
            (measured * 2.2).min(1.0)
        };
        let highlight_cap = if ev_bias > 0.25 {
            0.98
        } else if ev_bias > 0.08 {
            0.94
        } else {
            0.88
        };
        let ev_clip_relax = if ev_bias > 0.2 {
            (ev_bias * 0.10).clamp(0.0, 0.22)
        } else {
            0.0
        };
        let (soft_clip, hard_clip) = if self.video_mode {
            (0.025_f32 + ev_clip_relax, 0.060_f32 + ev_clip_relax)
        } else {
            (0.035_f32 + ev_clip_relax, 0.085_f32 + ev_clip_relax)
        };
        let by_highlights = if clip_frac > hard_clip {
            (highlight_cap / p96.max(0.05)).min(0.86)
        } else if clip_frac > soft_clip && by_mean > 1.0 {
            (highlight_cap / p96.max(0.05)).clamp(0.90, 1.0)
        } else {
            8.0
        };

        let wanted = by_mean.min(by_highlights);
        let fast_mode = self.fast_converge_frames > 0 || !(0.45..=2.2).contains(&wanted);
        let dead_band = if fast_mode {
            1.04
        } else if self.video_mode {
            1.10
        } else {
            1.06
        };
        if wanted < dead_band && wanted > 1.0 / dead_band {
            self.fast_converge_frames = 0;
            return (self.exposure_us, self.analogue_gain);
        }

        let max_step = if fast_mode {
            6.0_f32
        } else if self.video_mode {
            1.30_f32
        } else {
            1.75_f32
        };
        let damped = if fast_mode {
            wanted.powf(0.82)
        } else if self.video_mode {
            wanted.powf(0.42)
        } else {
            wanted.powf(0.58)
        };
        if self.fast_converge_frames > 0 {
            self.fast_converge_frames -= 1;
        }
        let factor = damped.clamp(1.0 / max_step, max_step);
        let prev_sensor = (self.exposure_us, self.analogue_gain);
        let (exp, gain, digital) = self.split_total(self.total_exposure() * (factor as f64));
        self.exposure_us = exp;
        self.analogue_gain = gain;
        self.digital_gain = digital;

        // Wait 1 settle frame during fast cold-start/EV jumps, or 2 in steady Video.
        if (exp as i64 - prev_sensor.0 as i64).abs() > 80 || (gain - prev_sensor.1).abs() > 0.05 {
            self.settle_countdown = if self.video_mode && !fast_mode { 2 } else { 1 };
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

/// Optional Phase-Detection Autofocus (PDAF) phase-error hint produced by
/// IMX766 2x1 OCL / QPD embedded data or kernel metadata.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PdafHint {
    /// Signed lens DAC delta (`> 0` moves closer/macro, `< 0` moves toward infinity).
    pub defocus_dac: i32,
    /// Normalized confidence in `[0.0, 1.0]`. Values `>= 0.55` trigger direct jump.
    pub confidence: f32,
}

/// Calibrated VCM autofocus travel bounds fused from `FocusProfile` + factory EEPROM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AfCalibration {
    pub infinity_dac: u32,
    pub macro_dac: u32,
    pub middle_dac: u32,
    pub coarse_step: u32,
    pub fine_step: u32,
    /// Minimum frames to wait after moving the VCM so the CAMSS 4-buffer ring settles.
    pub settle_frames: u32,
}

impl AfCalibration {
    /// Returns a true hyperfocal / medium-far safe DAC (~1.5m to infinity on IMX766 f/1.8)
    /// rather than `middle_dac` (which is a ~45-50 cm close-up factory test chart distance).
    pub fn hyperfocal_dac(&self) -> u32 {
        let mid_delta = self.middle_dac.saturating_sub(self.infinity_dac);
        self.infinity_dac
            .saturating_add(mid_delta / 3)
            .clamp(self.infinity_dac, self.macro_dac)
    }

    pub fn from_profile(profile: &FocusProfile, eeprom: Option<EepromAfCalib>) -> Self {
        let is_12bit = profile.max_position > 1500;
        let scale = if is_12bit { 4 } else { 1 };
        let (inf, mac, mid) = match eeprom {
            Some(ep) if ep.macro_dac > ep.infinity_dac + 40 => {
                // Rescale 10-bit EEPROM/TOML bounds (<= 1024) to 12-bit when the live VCM reports > 1500.
                let ep_scale = if is_12bit && ep.macro_dac <= 1024 {
                    4
                } else {
                    1
                };
                let margin = 24 * scale;
                let lo = ep
                    .infinity_dac
                    .saturating_mul(ep_scale)
                    .saturating_sub(margin)
                    .clamp(profile.min_position, profile.max_position);
                let hi = ep
                    .macro_dac
                    .saturating_mul(ep_scale)
                    .saturating_add(margin)
                    .clamp(lo + 40 * scale, profile.max_position);
                let mid = ep
                    .middle_dac
                    .map(|m| m.saturating_mul(ep_scale))
                    .unwrap_or((lo + hi) / 2)
                    .clamp(lo, hi);
                (lo, hi, mid)
            }
            _ => {
                // Trim dead mechanical stop zones (~12% at infinity, ~5% at macro) when uncalibrated.
                let span = profile.max_position.saturating_sub(profile.min_position);
                let lo = profile.min_position + (span * 12) / 100;
                let hi = profile
                    .max_position
                    .saturating_sub((span * 5) / 100)
                    .max(lo + 40 * scale);
                let mid = profile.default_position.clamp(lo, hi);
                (lo, hi, mid)
            }
        };
        Self {
            infinity_dac: inf,
            macro_dac: mac,
            middle_dac: mid,
            coarse_step: profile.coarse_step.clamp(24 * scale, 64 * scale),
            fine_step: profile.fine_step.clamp(6 * scale, 16 * scale),
            settle_frames: profile.settle_frames.max(2),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HybridAfPhase {
    Idle,
    /// Probing local direction (`center`, `+step`, `-step`) from current lens position.
    ProbeDirection,
    /// Adaptive directional hill-climb with early peak detection.
    HillClimb,
    /// Full-range fallback sweep when local scene contrast was flat.
    FullScan,
    /// Direct PDAF jump waiting to settle before tight fine-CDAF verification.
    PdafJump,
    /// Fine bracket sweep around the coarse/PDAF peak + 3-point parabolic vertex lock.
    FineBracket,
    /// Focus converged and monitoring CAF hysteresis.
    Locked,
}

/// Hybrid PDAF + EEPROM-bounded Hill-Climb + Parabolic Fine-CDAF autofocus controller.
///
/// Solves the three failure modes of naive full-range sweeps on SM8450 CAMSS:
/// 1. Accounts for 4-buffer V4L2 ring latency (`settle_frames >= 2`) so sharpness is
///    never attributed to the wrong lens position.
/// 2. Starts from the current lens position with directional hill-climb + early peak
///    stop (and instant PDAF jump when available), locking 3x faster than `0..1023`.
/// 3. Uses 3-point parabolic vertex interpolation and CAF cooldown + hysteresis to
///    prevent hunting.
#[derive(Clone, Debug)]
pub struct HybridAfController {
    cal: AfCalibration,
    phase: HybridAfPhase,
    current_pos: u32,
    range_lo: u32,
    range_hi: u32,
    settle_remaining: u32,
    // Directional probe state: (center_pos, center_s, plus_s, minus_s, step_idx)
    probe_center: u32,
    probe_scores: [(u32, f64); 3],
    probe_idx: usize,
    // Hill-climb / scan state
    climb_dir: i32,
    climb_step: u32,
    best_pos: u32,
    best_sharpness: f64,
    min_sharpness: f64,
    prev_sharpness: f64,
    decline_count: u32,
    // Golden-section + 3-point parabolic fine bracket state
    fine_samples: Vec<(u32, f64)>,
    fine_lo: u32,
    fine_hi: u32,
    fine_x1: u32,
    fine_x2: u32,
    fine_s1: Option<f64>,
    fine_s2: Option<f64>,
    fine_eval_second: bool,
    // CAF lock + hysteresis state
    locked_sharpness: f64,
    locked_luma: f32,
    caf_cooldown: u32,
    caf_trigger_frames: u32,
    video_mode: bool,
    is_macro_mode: bool,
}

impl HybridAfController {
    pub fn new(cal: AfCalibration) -> Self {
        let start = cal.hyperfocal_dac();
        Self {
            cal,
            phase: HybridAfPhase::Idle,
            current_pos: start,
            range_lo: cal.infinity_dac,
            range_hi: cal.macro_dac,
            settle_remaining: 0,
            probe_center: start,
            probe_scores: [(start, 0.0); 3],
            probe_idx: 0,
            climb_dir: 1,
            climb_step: cal.coarse_step,
            best_pos: start,
            best_sharpness: -1.0,
            min_sharpness: f64::MAX,
            prev_sharpness: -1.0,
            decline_count: 0,
            fine_samples: Vec::with_capacity(16),
            fine_lo: start,
            fine_hi: start,
            fine_x1: start,
            fine_x2: start,
            fine_s1: None,
            fine_s2: None,
            fine_eval_second: false,
            locked_sharpness: 0.0,
            locked_luma: 0.0,
            caf_cooldown: 0,
            caf_trigger_frames: 0,
            video_mode: false,
            is_macro_mode: false,
        }
    }

    /// Enables or disables Cinema Smooth Video CAF (`CAF-Video`): uses damped
    /// lens velocity, stronger scene-change hysteresis, and suppresses jarring
    /// full-range coarse sweeps while recording video.
    pub fn set_video_mode(&mut self, enabled: bool) {
        self.video_mode = enabled;
    }

    pub fn is_video_mode(&self) -> bool {
        self.video_mode
    }

    pub fn from_profile(profile: &FocusProfile, eeprom: Option<EepromAfCalib>) -> Self {
        Self::new(AfCalibration::from_profile(profile, eeprom))
    }

    pub fn phase(&self) -> HybridAfPhase {
        self.phase
    }

    pub fn is_locked(&self) -> bool {
        self.phase == HybridAfPhase::Locked
    }

    pub fn current_position(&self) -> u32 {
        self.current_pos
    }

    pub fn calibration(&self) -> AfCalibration {
        self.cal
    }

    /// Triggers fast directional hybrid AF over the calibrated infinity..macro range.
    pub fn trigger(&mut self) -> u32 {
        self.is_macro_mode = false;
        self.trigger_bounded(self.cal.infinity_dac, self.cal.macro_dac)
    }

    /// Triggers close-range macro AF in the upper half of calibrated VCM travel.
    pub fn trigger_macro(&mut self) -> u32 {
        self.is_macro_mode = true;
        let span = self.cal.macro_dac.saturating_sub(self.cal.infinity_dac);
        let lo = self.cal.infinity_dac + (span * 52) / 100;
        self.trigger_bounded(lo, self.cal.macro_dac)
    }

    /// Triggers directional hill-climb AF bounded to `[lo, hi]`.
    pub fn trigger_bounded(&mut self, lo: u32, hi: u32) -> u32 {
        self.range_lo = lo.clamp(self.cal.infinity_dac, self.cal.macro_dac);
        self.range_hi = hi.clamp(self.range_lo, self.cal.macro_dac);
        let center = self.current_pos.clamp(self.range_lo, self.range_hi);
        self.phase = HybridAfPhase::ProbeDirection;
        self.probe_center = center;
        self.probe_idx = 0;
        self.best_pos = center;
        self.best_sharpness = -1.0;
        self.min_sharpness = f64::MAX;
        self.prev_sharpness = -1.0;
        self.decline_count = 0;
        self.caf_trigger_frames = 0;
        self.current_pos = center;
        self.settle_remaining = self.cal.settle_frames;
        self.current_pos
    }

    /// Consumes a kernel/embedded PDAF phase-error estimate. When confidence is
    /// sufficient (`>= 0.55`), jumps directly to the predicted focal plane and
    /// runs a tight fine-CDAF verification bracket instead of coarse sweeping.
    pub fn feed_pdaf_hint(&mut self, hint: PdafHint) -> Option<u32> {
        if hint.confidence < 0.55 {
            return None;
        }
        let target = (self.current_pos as i32 + hint.defocus_dac)
            .clamp(self.range_lo as i32, self.range_hi as i32) as u32;
        if self.phase == HybridAfPhase::Locked
            && target.abs_diff(self.current_pos) <= self.cal.fine_step
        {
            return None;
        }
        self.phase = HybridAfPhase::PdafJump;
        self.best_pos = target;
        self.best_sharpness = -1.0;
        self.current_pos = target;
        self.settle_remaining = self.cal.settle_frames;
        Some(target)
    }

    /// Continuous Autofocus (CAF) observer with post-lock cooldown and sustained-change
    /// hysteresis so small hand tremor or noise ripples never trigger focus hunting.
    pub fn observe_caf(&mut self, luma: f32, sharpness: f64, is_macro: bool) -> Option<u32> {
        if self.phase != HybridAfPhase::Locked {
            return None;
        }
        if self.caf_cooldown > 0 {
            self.caf_cooldown -= 1;
            if self.locked_sharpness <= 1e-4 && sharpness > 1e-4 {
                self.locked_sharpness = sharpness;
                self.locked_luma = luma;
            }
            return None;
        }
        if self.locked_sharpness <= 1e-4 {
            self.locked_sharpness = sharpness.max(1e-3);
            self.locked_luma = luma;
            return None;
        }
        let (drop_ratio, jump_ratio, luma_thresh, trigger_need) = if self.video_mode {
            (0.55, 1.85, 0.18, 16)
        } else {
            (0.65, 1.65, 0.14, 10)
        };
        let sharp_drop = sharpness < self.locked_sharpness * drop_ratio;
        let sharp_jump = sharpness > self.locked_sharpness * jump_ratio;
        let luma_shift = (luma - self.locked_luma).abs() > luma_thresh;
        if sharp_drop || sharp_jump || luma_shift {
            self.caf_trigger_frames += 1;
            if self.caf_trigger_frames >= trigger_need {
                self.caf_trigger_frames = 0;
                return Some(if is_macro {
                    self.trigger_macro()
                } else {
                    self.trigger()
                });
            }
        } else {
            self.caf_trigger_frames = self.caf_trigger_frames.saturating_sub(1);
        }
        None
    }

    fn settle_for_jump(&self, target: u32) -> u32 {
        if self.cal.settle_frames == 0 {
            return 0;
        }
        let dist = target.abs_diff(self.current_pos);
        // On live RMX3301 (settle_frames = 3), small steps still wait 2 frames to clear
        // CAMSS 4-buffer latency while large coarse jumps wait the full 3 frames.
        if dist <= self.cal.coarse_step {
            self.cal.settle_frames.saturating_sub(1).max(1)
        } else {
            self.cal.settle_frames
        }
    }

    fn begin_fine_bracket(&mut self, center: u32, half_window: u32) -> u32 {
        self.begin_fine_bracket_seeded(center, half_window, None)
    }

    fn begin_fine_bracket_seeded(
        &mut self,
        center: u32,
        half_window: u32,
        seed_sharpness: Option<f64>,
    ) -> u32 {
        const PHI_INV: f64 = 0.618_033_988_749_895;
        let lo = center.saturating_sub(half_window).max(self.range_lo);
        let hi = (center + half_window).min(self.range_hi);
        self.phase = HybridAfPhase::FineBracket;
        self.fine_samples.clear();
        self.fine_lo = lo;
        self.fine_hi = hi;
        let clamped_center = center.clamp(lo, hi);
        self.best_pos = clamped_center;
        if let Some(s) = seed_sharpness.filter(|&s| s > 0.0) {
            self.fine_samples.push((clamped_center, s));
            self.best_sharpness = s;
        } else {
            self.best_sharpness = -1.0;
        }
        let span = hi.saturating_sub(lo);
        let x1 = hi.saturating_sub(((span as f64) * PHI_INV).round() as u32);
        let x2 = (lo + ((span as f64) * PHI_INV).round() as u32).min(hi);
        self.fine_x1 = x1.clamp(lo, hi);
        self.fine_x2 = x2.clamp(lo, hi);
        self.fine_s1 = None;
        self.fine_s2 = None;
        self.fine_eval_second = false;
        let target = self.fine_x1;
        self.settle_remaining = self.settle_for_jump(target);
        self.current_pos = target;
        target
    }

    fn parabolic_peak(&self) -> u32 {
        if self.fine_samples.is_empty() {
            return self.best_pos;
        }
        // Sort samples by lens position and deduplicate keeping highest sharpness.
        let mut sorted = self.fine_samples.clone();
        sorted.sort_by_key(|&(p, _)| p);
        let mut dedup: Vec<(u32, f64)> = Vec::with_capacity(sorted.len());
        for (p, s) in sorted {
            if let Some(last) = dedup.last_mut() {
                if last.0 == p {
                    if s > last.1 {
                        last.1 = s;
                    }
                    continue;
                }
            }
            dedup.push((p, s));
        }

        let mut best_i = 0usize;
        for i in 1..dedup.len() {
            if dedup[i].1 > dedup[best_i].1 {
                best_i = i;
            }
        }
        let (p1, s1) = dedup[best_i];
        if best_i > 0 && best_i + 1 < dedup.len() {
            let (p0, s0) = dedup[best_i - 1];
            let (p2, s2) = dedup[best_i + 1];
            let x0 = p0 as f64;
            let x1 = p1 as f64;
            let x2 = p2 as f64;
            // Exact 3-point unequal-spacing quadratic vertex interpolation.
            let denom = (x0 - x1) * (x0 - x2) * (x1 - x2);
            if denom.abs() > 1e-6 {
                let a = (x2 * (s1 - s0) + x1 * (s0 - s2) + x0 * (s2 - s1)) / denom;
                let b = (x2 * x2 * (s0 - s1) + x1 * x1 * (s2 - s0) + x0 * x0 * (s1 - s2)) / denom;
                if a < -1e-12 {
                    let vertex = (-b / (2.0 * a)).clamp(x0, x2).round() as i64;
                    return vertex.clamp(self.range_lo as i64, self.range_hi as i64) as u32;
                }
            }
        }
        p1
    }

    fn finish_lock(&mut self, luma: f32) -> Option<u32> {
        let mut peak = self.parabolic_peak();
        let peak_ratio = if self.min_sharpness.is_finite() && self.min_sharpness > 1e-6 {
            self.best_sharpness / self.min_sharpness
        } else {
            1.0
        };
        // Low-light / flat-contrast safety guard: never lock at extreme close-up macro
        // (e.g. DAC 843 = 5cm) on a noisy dark room curve without a strong unmistakable peak.
        // Fall back to true hyperfocal (~1.5m..infinity) rather than 50cm `middle_dac`.
        if !self.is_macro_mode {
            let safe_hyperfocal = self
                .cal
                .hyperfocal_dac()
                .clamp(self.range_lo, self.range_hi);
            let macro_guard = self.cal.middle_dac.saturating_add(200);
            if self.best_sharpness <= 1e-4
                || peak_ratio < 1.07
                || (peak > macro_guard && peak_ratio < 1.32)
            {
                peak = safe_hyperfocal;
            }
        }
        self.phase = HybridAfPhase::Locked;
        self.current_pos = peak;
        self.locked_sharpness = self.best_sharpness.max(0.0);
        self.locked_luma = luma;
        self.caf_cooldown = 24;
        self.caf_trigger_frames = 0;
        Some(peak)
    }

    /// Feeds one frame's sharpness and luma metrics. Returns `Some(new_vcm_position)`
    /// whenever the VCM should be moved, or `None` while settling or locked.
    pub fn step_frame(&mut self, sharpness: f64, luma: f32) -> Option<u32> {
        if matches!(self.phase, HybridAfPhase::Idle | HybridAfPhase::Locked) {
            return None;
        }
        if self.settle_remaining > 0 {
            self.settle_remaining -= 1;
            return None;
        }

        if sharpness < self.min_sharpness {
            self.min_sharpness = sharpness;
        }
        if sharpness > self.best_sharpness {
            self.best_sharpness = sharpness;
            self.best_pos = self.current_pos;
        }

        match self.phase {
            HybridAfPhase::ProbeDirection => {
                self.probe_scores[self.probe_idx] = (self.current_pos, sharpness);
                self.probe_idx += 1;
                let delta = if self.video_mode {
                    (self.cal.coarse_step / 2).max(self.cal.fine_step)
                } else {
                    self.cal.coarse_step
                };
                if self.probe_idx == 1 {
                    let plus = (self.probe_center + delta).min(self.range_hi);
                    if plus != self.probe_center {
                        self.settle_remaining = self.settle_for_jump(plus);
                        self.current_pos = plus;
                        return Some(self.current_pos);
                    }
                    self.probe_scores[1] = self.probe_scores[0];
                    self.probe_idx = 2;
                }
                if self.probe_idx == 2 {
                    let (_, s_c) = self.probe_scores[0];
                    let (p_p, s_p) = self.probe_scores[1];
                    if s_p > s_c * 1.03 {
                        // Plus probe is already clearly uphill: skip backward probe and climb immediately.
                        self.phase = HybridAfPhase::HillClimb;
                        self.climb_step = delta;
                        self.climb_dir = 1;
                        self.decline_count = 0;
                        self.best_pos = p_p;
                        self.best_sharpness = s_p;
                        self.prev_sharpness = s_p;
                        let next = (p_p + delta).min(self.range_hi);
                        if next == p_p {
                            return Some(self.begin_fine_bracket_seeded(p_p, delta, Some(s_p)));
                        }
                        self.settle_remaining = self.settle_for_jump(next);
                        self.current_pos = next;
                        return Some(self.current_pos);
                    }
                    let minus = self.probe_center.saturating_sub(delta).max(self.range_lo);
                    if minus != self.probe_center {
                        self.settle_remaining = self.settle_for_jump(minus);
                        self.current_pos = minus;
                        return Some(self.current_pos);
                    }
                    self.probe_scores[2] = self.probe_scores[0];
                    self.probe_idx = 3;
                }

                // Decide uphill direction from the 3 local probe points.
                let (p_c, s_c) = self.probe_scores[0];
                let (p_p, s_p) = self.probe_scores[1];
                let (p_m, s_m) = self.probe_scores[2];
                let s_max = s_c.max(s_p).max(s_m);
                let s_min = s_c.min(s_p).min(s_m).max(1e-9);
                if s_max / s_min < 1.03 {
                    if self.video_mode {
                        // Video CAF suppresses jarring full-range coarse sweeps: refine gently
                        // near the current plane so recorded video never exhibits focus breathing.
                        return Some(self.begin_fine_bracket(p_c, delta));
                    }
                    // Local gradient is flat (far out of focus): run accelerated calibrated coarse scan.
                    self.phase = HybridAfPhase::FullScan;
                    self.climb_step = ((self.cal.coarse_step * 3) / 2).max(self.cal.coarse_step);
                    self.best_pos = self.range_lo;
                    self.best_sharpness = -1.0;
                    self.prev_sharpness = -1.0;
                    self.decline_count = 0;
                    let target = self.range_lo;
                    self.settle_remaining = self.settle_for_jump(target);
                    self.current_pos = target;
                    return Some(self.current_pos);
                }
                if s_c >= s_p && s_c >= s_m {
                    // Peak is already bracketed inside [p_m, p_p] -> golden-section narrow immediately!
                    let target = self.begin_fine_bracket(p_c, delta);
                    self.fine_samples.push((p_m, s_m));
                    self.fine_samples.push((p_c, s_c));
                    self.fine_samples.push((p_p, s_p));
                    self.best_pos = p_c;
                    self.best_sharpness = s_c;
                    return Some(target);
                }
                self.phase = HybridAfPhase::HillClimb;
                self.climb_step = delta;
                self.decline_count = 0;
                if s_p >= s_m {
                    self.climb_dir = 1;
                    self.best_pos = p_p;
                    self.best_sharpness = s_p;
                    self.prev_sharpness = s_p;
                    let next = (p_p + delta).min(self.range_hi);
                    if next == p_p {
                        return Some(self.begin_fine_bracket(p_p, delta));
                    }
                    self.settle_remaining = self.settle_for_jump(next);
                    self.current_pos = next;
                } else {
                    self.climb_dir = -1;
                    self.best_pos = p_m;
                    self.best_sharpness = s_m;
                    self.prev_sharpness = s_m;
                    let next = p_m.saturating_sub(delta).max(self.range_lo);
                    if next == p_m {
                        return Some(self.begin_fine_bracket(p_m, delta));
                    }
                    self.settle_remaining = self.settle_for_jump(next);
                    self.current_pos = next;
                }
                Some(self.current_pos)
            }
            HybridAfPhase::HillClimb => {
                let climbed_strongly = self.prev_sharpness > 0.0
                    && sharpness > self.prev_sharpness * 1.05
                    && sharpness >= self.best_sharpness * 0.995;
                self.prev_sharpness = sharpness;
                if sharpness >= self.best_sharpness * 0.995 {
                    self.decline_count = 0;
                    if !self.video_mode && climbed_strongly {
                        let max_step = (self.cal.coarse_step * 2).max(self.climb_step);
                        self.climb_step = ((self.climb_step * 3) / 2).min(max_step);
                    }
                } else if sharpness < self.best_sharpness * 0.96 {
                    // Early-stop as soon as sharpness drops cleanly past the peak!
                    self.decline_count += 1;
                }
                let next_i = self.current_pos as i32 + self.climb_dir * (self.climb_step as i32);
                let hit_bound = next_i < self.range_lo as i32 || next_i > self.range_hi as i32;
                let early_stop = if self.video_mode {
                    self.decline_count >= 1
                } else {
                    self.decline_count >= 1 && self.best_sharpness > self.min_sharpness * 1.04
                };
                if early_stop || self.decline_count >= 2 || hit_bound {
                    let half_w = self.climb_step.min(self.cal.coarse_step * 2);
                    return Some(self.begin_fine_bracket_seeded(
                        self.best_pos,
                        half_w,
                        Some(self.best_sharpness),
                    ));
                }
                let next = next_i as u32;
                self.settle_remaining = self.settle_for_jump(next);
                self.current_pos = next;
                Some(self.current_pos)
            }
            HybridAfPhase::FullScan => {
                if sharpness < self.best_sharpness * 0.88
                    && self.best_sharpness > self.min_sharpness * 1.15
                {
                    self.decline_count += 1;
                } else if sharpness >= self.best_sharpness * 0.99 {
                    self.decline_count = 0;
                }
                let clear_drop = sharpness < self.best_sharpness * 0.80
                    && self.best_sharpness > self.min_sharpness * 1.25;
                if clear_drop
                    || self.decline_count >= 2
                    || self.current_pos + self.climb_step > self.range_hi
                {
                    return Some(self.begin_fine_bracket_seeded(
                        self.best_pos,
                        self.climb_step,
                        Some(self.best_sharpness),
                    ));
                }
                let next = self.current_pos + self.climb_step;
                self.settle_remaining = self.settle_for_jump(next);
                self.current_pos = next;
                Some(self.current_pos)
            }
            HybridAfPhase::PdafJump => {
                let half_win = (self.cal.fine_step * 3).max(28);
                Some(self.begin_fine_bracket_seeded(self.current_pos, half_win, Some(sharpness)))
            }
            HybridAfPhase::FineBracket => {
                const PHI_INV: f64 = 0.618_033_988_749_895;
                self.fine_samples.push((self.current_pos, sharpness));
                if !self.fine_eval_second {
                    self.fine_s1 = Some(sharpness);
                    if self.fine_s2.is_none() && self.fine_x2 != self.fine_x1 {
                        self.fine_eval_second = true;
                        let target = self.fine_x2;
                        self.settle_remaining = self.settle_for_jump(target);
                        self.current_pos = target;
                        return Some(target);
                    }
                } else {
                    self.fine_s2 = Some(sharpness);
                }

                // Golden-section interval contraction once both interior points are scored.
                let tol = (self.cal.fine_step * 2).max(16);
                let tight_bracket = (self.cal.fine_step * 4).max(32);
                if let (Some(s1), Some(s2)) = (self.fine_s1, self.fine_s2) {
                    let center_brackets_peak = self.best_pos > self.fine_x1
                        && self.best_pos < self.fine_x2
                        && self.best_sharpness >= s1
                        && self.best_sharpness >= s2
                        && self.fine_x2.saturating_sub(self.fine_x1) <= tight_bracket;
                    if center_brackets_peak
                        || self.fine_hi.saturating_sub(self.fine_lo) <= tol
                        || self.fine_samples.len() >= 8
                    {
                        return self.finish_lock(luma);
                    }
                    if s1 >= s2 {
                        self.fine_hi = self.fine_x2;
                        self.fine_x2 = self.fine_x1;
                        self.fine_s2 = Some(s1);
                        let span = self.fine_hi.saturating_sub(self.fine_lo);
                        let next_x1 = self
                            .fine_hi
                            .saturating_sub(((span as f64) * PHI_INV).round() as u32)
                            .clamp(self.fine_lo, self.fine_hi);
                        if next_x1 == self.fine_x2 || span <= tol {
                            return self.finish_lock(luma);
                        }
                        self.fine_x1 = next_x1;
                        self.fine_s1 = None;
                        self.fine_eval_second = false;
                        self.settle_remaining = self.settle_for_jump(next_x1);
                        self.current_pos = next_x1;
                        return Some(next_x1);
                    } else {
                        self.fine_lo = self.fine_x1;
                        self.fine_x1 = self.fine_x2;
                        self.fine_s1 = Some(s2);
                        let span = self.fine_hi.saturating_sub(self.fine_lo);
                        let next_x2 = (self.fine_lo + ((span as f64) * PHI_INV).round() as u32)
                            .clamp(self.fine_lo, self.fine_hi);
                        if next_x2 == self.fine_x1 || span <= tol {
                            return self.finish_lock(luma);
                        }
                        self.fine_x2 = next_x2;
                        self.fine_s2 = None;
                        self.fine_eval_second = true;
                        self.settle_remaining = self.settle_for_jump(next_x2);
                        self.current_pos = next_x2;
                        return Some(next_x2);
                    }
                }
                self.finish_lock(luma)
            }
            HybridAfPhase::Idle | HybridAfPhase::Locked => None,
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
    fn ae_highlight_guard_pulls_down_overexposed_scenes() {
        let mut ae = AeState::new(64.0);
        ae.configure_pipeline(false, 30);
        let initial_total = ae.total_exposure();
        let clipped_scene = FrameStats {
            mean_luma: 0.16,
            p96_luma: 0.99,
            clipped_fraction: 0.12,
            ..Default::default()
        };
        for _ in 0..10 {
            ae.update(&clipped_scene, 0.0);
        }
        assert!(
            ae.total_exposure() < initial_total * 0.75,
            "12% clipped scene must pull exposure down, got {:.0} vs {:.0}",
            ae.total_exposure(),
            initial_total
        );
    }

    #[test]
    fn ae_50hz_antibanding_locks_60fps_video_to_10ms_and_30fps_to_multiples() {
        let mut ae = AeState::new(64.0);
        ae.configure_pipeline(true, 60);
        assert_eq!(ae.max_exposure_us, 10_000);
        // Mid-indoor exposure (e.g. 25,000 us*gain equivalent) locks at 10,000 us * 2.5x gain.
        let (exp, gain, dig) = ae.split_total(25_000.0);
        assert_eq!(exp, 10_000);
        assert!((gain - 2.5).abs() < 1e-3);
        assert!((dig - 1.0).abs() < 1e-3);

        // Bright sunlight (< 10ms at 1x gain) smoothly drops below 10ms.
        let (exp_sun, gain_sun, _) = ae.split_total(2_500.0);
        assert_eq!(exp_sun, 2_500);
        assert!((gain_sun - 1.0).abs() < 1e-3);

        // 30fps video snaps to 10/20/30ms multiples and absorbs remainder in gain.
        ae.configure_pipeline(true, 30);
        assert_eq!(ae.max_exposure_us, 30_000);
        let (exp30, gain30, _) = ae.split_total(25_000.0);
        assert_eq!(exp30, 20_000);
        assert!((gain30 - 1.25).abs() < 1e-3);

        // Photo snaps ceiling to 80,000 us (8 cycles of 10ms with 200Hz OIS).
        ae.configure_pipeline(false, 30);
        assert_eq!(ae.max_exposure_us, 80_000);
        let (exp_p, gain_p, _) = ae.split_total(45_000.0);
        assert_eq!(exp_p, 40_000);
        assert!((gain_p - 1.125).abs() < 1e-3);

        // 60Hz mains snaps 60fps video to 8,333 us.
        ae.antibanding = AntiBandingMode::Hz60;
        ae.configure_pipeline(true, 60);
        assert_eq!(ae.max_exposure_us, 8_333);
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

    #[test]
    fn hybrid_af_locks_accurately_with_parabolic_refinement_and_pdaf_fast_path() {
        let profile = FocusProfile {
            min_position: 0,
            max_position: 1023,
            default_position: 320,
            coarse_step: 48,
            fine_step: 12,
            settle_frames: 2,
        };
        let eeprom = EepromAfCalib {
            infinity_dac: 160,
            macro_dac: 820,
            middle_dac: Some(340),
        };
        let mut af = HybridAfController::from_profile(&profile, Some(eeprom));
        let true_peak = 493.0_f64;
        let mut pos = af.trigger();
        let mut frames = 0u32;

        for _ in 0..200 {
            frames += 1;
            let dist = (pos as f64) - true_peak;
            let sharpness = 1000.0 / (1.0 + (dist / 42.0).powi(2));
            if let Some(next) = af.step_frame(sharpness, 0.25) {
                pos = next;
            }
            if af.is_locked() {
                break;
            }
        }
        assert!(af.is_locked());
        assert!(
            (pos as i32 - true_peak as i32).abs() <= 6,
            "parabolic peak {pos} too far from {true_peak}"
        );
        assert!(frames < 80, "hill-climb should lock quickly, took {frames}");

        // CAF cooldown prevents spurious re-triggers right after lock.
        for _ in 0..15 {
            assert!(af.observe_caf(0.25, 200.0, false).is_none());
        }

        // PDAF fast jump locks on a new target rapidly.
        let new_peak = 640.0_f64;
        let jump = af
            .feed_pdaf_hint(PdafHint {
                defocus_dac: (new_peak as i32) - (pos as i32),
                confidence: 0.9,
            })
            .expect("high-confidence PDAF should jump");
        pos = jump;
        let mut pdaf_frames = 0u32;
        for _ in 0..60 {
            pdaf_frames += 1;
            let dist = (pos as f64) - new_peak;
            let sharpness = 1000.0 / (1.0 + (dist / 42.0).powi(2));
            if let Some(next) = af.step_frame(sharpness, 0.25) {
                pos = next;
            }
            if af.is_locked() {
                break;
            }
        }
        assert!(af.is_locked());
        assert!((pos as i32 - new_peak as i32).abs() <= 6);
        assert!(pdaf_frames <= 30);
    }

    #[test]
    fn af_calibration_rescales_10bit_eeprom_for_12bit_vcm_range() {
        let eeprom = EepromAfCalib {
            infinity_dac: 147,
            macro_dac: 875,
            middle_dac: Some(260),
        };
        let prof_10 = FocusProfile {
            min_position: 0,
            max_position: 1023,
            default_position: 320,
            coarse_step: 48,
            fine_step: 12,
            settle_frames: 2,
        };
        let cal_10 = AfCalibration::from_profile(&prof_10, Some(eeprom));
        assert_eq!(cal_10.infinity_dac, 123);
        assert_eq!(cal_10.middle_dac, 260);
        assert_eq!(cal_10.macro_dac, 899);
        assert_eq!(cal_10.coarse_step, 48);
        assert_eq!(cal_10.fine_step, 12);

        let prof_12 = FocusProfile {
            min_position: 0,
            max_position: 4095,
            default_position: 1280,
            coarse_step: 192,
            fine_step: 48,
            settle_frames: 2,
        };
        let cal_12 = AfCalibration::from_profile(&prof_12, Some(eeprom));
        assert_eq!(cal_12.infinity_dac, 147 * 4 - 96);
        assert_eq!(cal_12.middle_dac, 260 * 4);
        assert_eq!(cal_12.macro_dac, 875 * 4 + 96);
        assert_eq!(cal_12.coarse_step, 192);
        assert_eq!(cal_12.fine_step, 48);
    }

    #[test]
    fn video_caf_suppresses_jarring_full_scan_and_uses_damped_steps() {
        let prof = FocusProfile {
            min_position: 0,
            max_position: 1023,
            default_position: 320,
            coarse_step: 48,
            fine_step: 12,
            settle_frames: 0,
        };
        let mut af = HybridAfController::from_profile(&prof, None);
        af.set_video_mode(true);
        assert!(af.is_video_mode());
        let start = af.trigger();
        let mut saw_full_scan = false;
        let mut max_step = 0u32;
        let mut prev = start;
        for _ in 0..40 {
            if let Some(next) = af.step_frame(100.0, 0.22) {
                max_step = max_step.max(next.abs_diff(prev));
                prev = next;
            }
            if af.phase() == HybridAfPhase::FullScan {
                saw_full_scan = true;
            }
            if af.is_locked() {
                break;
            }
        }
        assert!(
            !saw_full_scan,
            "Video CAF must never run jarring FullScan sweeps"
        );
        assert!(af.is_locked());
        assert!(max_step <= 48);
    }

    #[test]
    fn golden_section_hybrid_af_converges_fast_with_parabolic_accuracy() {
        let prof = FocusProfile {
            min_position: 0,
            max_position: 1023,
            default_position: 260,
            coarse_step: 48,
            fine_step: 12,
            settle_frames: 2,
        };
        let eeprom = EepromAfCalib {
            infinity_dac: 147,
            macro_dac: 875,
            middle_dac: Some(260),
        };
        for true_peak in [295.0_f64, 520.0_f64, 710.0_f64] {
            let mut af = HybridAfController::from_profile(&prof, Some(eeprom));
            let mut pos = af.trigger();
            let mut frames = 0usize;
            for _ in 0..80 {
                frames += 1;
                let dist = (pos as f64) - true_peak;
                let sharpness = 1200.0 / (1.0 + (dist / 48.0).powi(2));
                if let Some(next) = af.step_frame(sharpness, 0.24) {
                    pos = next;
                }
                if af.is_locked() {
                    break;
                }
            }
            assert!(af.is_locked(), "failed to lock for peak {true_peak}");
            assert!(
                (pos as i32 - true_peak as i32).abs() <= 8,
                "peak={true_peak} locked={pos} err>{}",
                (pos as i32 - true_peak as i32).abs()
            );
            assert!(
                frames <= 44,
                "golden-section AF should converge rapidly (peak={true_peak} took {frames} frames)"
            );
        }
    }

    #[test]
    fn low_light_flat_contrast_falls_back_to_hyperfocal_not_closeup_middle() {
        let prof = FocusProfile {
            min_position: 0,
            max_position: 1023,
            default_position: 185,
            coarse_step: 48,
            fine_step: 12,
            settle_frames: 3,
        };
        let eeprom = EepromAfCalib {
            infinity_dac: 147,
            macro_dac: 875,
            middle_dac: Some(260),
        };
        let mut af = HybridAfController::from_profile(&prof, Some(eeprom));
        assert!(
            af.calibration().hyperfocal_dac() < 200,
            "hyperfocal must be near infinity (~168..185), not 50cm middle_dac=260"
        );
        let mut pos = af.trigger();
        for _ in 0..120 {
            if let Some(next) = af.step_frame(0.0, 0.05) {
                pos = next;
            }
            if af.is_locked() {
                break;
            }
        }
        assert!(af.is_locked());
        assert_eq!(pos, af.calibration().hyperfocal_dac());
    }
}
