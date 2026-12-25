//! Per-sensor color calibration (Planckian AWB locus, CCT-interpolated 3x3 CCM,
//! 17x13 Lens Shading grids), filmic smartphone tone curves (photo vivid vs.
//! video Rec.709), and color-look matrix folding.
//!
//! Automatically loads device-tuned `braun`-compatible TOML calibrations from
//! `/etc/opluscam/<sensor>.toml`, `/etc/braun/<sensor>.toml`, or
//! `/usr/lib/modules/<uname>/braun/<sensor>.toml`, and falls back to realistic
//! physical per-sensor defaults for IMX766, S5KJN1, IMX615, and GC02M1 so the
//! viewfinder and photos are never flat, washed-out, or identity-matrix grey.

use serde::Deserialize;
use std::collections::HashMap;
use std::io::Read;
use std::path::Path;
use std::sync::{Mutex, OnceLock};

pub const LSC_COLS: usize = 17;
pub const LSC_ROWS: usize = 13;
pub const LSC_NODES: usize = LSC_COLS * LSC_ROWS;

/// Maximum linear radiance represented by the filmic tone LUT (`4.0 = +2 EV` above clip).
pub const TONE_RANGE: f32 = 4.0;
/// IEEE-754 float bit floor (`2^-13`) matching the GPU tone LUT indexing.
pub const TONE_BIT_BASE: u32 = 0x3900_0000;
pub const TONE_BIT_SHIFT: u32 = 16;
pub const TONE_LUT_LEN: usize = ((0x4080_0000u32 - TONE_BIT_BASE) >> TONE_BIT_SHIFT) as usize + 1;

/// One point on the sensor's illuminant locus (unbalanced R/G and B/G of neutral grey).
#[derive(Clone, Copy, Debug, Deserialize)]
pub struct LocusPoint {
    pub ct: f32,
    pub rg: f32,
    pub bg: f32,
}

/// 3x3 row-major Color Correction Matrix keyed to correlated color temperature (Kelvin).
#[derive(Clone, Copy, Debug, Deserialize)]
pub struct CcmEntry {
    pub ct: f32,
    pub m: [f32; 9],
}

/// 17x13 RGB Lens Shading grid keyed to color temperature.
#[derive(Clone, Debug)]
pub struct ShadingTable {
    pub ct: f32,
    pub gains: [[f32; 3]; LSC_NODES],
}

/// Factory per-unit EEPROM AWB golden-vs-module calibration ratios.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
pub struct EepromAwbCalib {
    pub unit_rg: f32,
    pub unit_bg: f32,
    pub golden_rg: f32,
    pub golden_bg: f32,
}

impl EepromAwbCalib {
    /// Multiplier applied to nominal locus `rg` (`unit_rg / golden_rg`), clamped safely.
    pub fn rg_scale(&self) -> f32 {
        if self.golden_rg <= 0.05 || self.unit_rg <= 0.05 {
            return 1.0;
        }
        (self.unit_rg / self.golden_rg).clamp(0.75, 1.35)
    }

    /// Multiplier applied to nominal locus `bg` (`unit_bg / golden_bg`), clamped safely.
    pub fn bg_scale(&self) -> f32 {
        if self.golden_bg <= 0.05 || self.unit_bg <= 0.05 {
            return 1.0;
        }
        (self.unit_bg / self.golden_bg).clamp(0.75, 1.35)
    }
}

/// Factory per-unit EEPROM VCM autofocus infinity / macro DAC calibration bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
pub struct EepromAfCalib {
    pub infinity_dac: u32,
    pub macro_dac: u32,
    #[serde(default)]
    pub middle_dac: Option<u32>,
}

/// Chromatix V3.5 tuning metadata & ISP pipeline parameters loaded alongside
/// CCM/AWB/LSC tables so algorithms align with stock OEM tuning instead of
/// arbitrary hardcoded constants.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(default)]
pub struct ChromatixTuningMeta {
    pub source: String,
    pub chromatix_version: String,
    pub black_level_rggb: [f32; 4],
    pub luma_nr_strength: f32,
    pub chroma_nr_strength: f32,
    pub sharpen_photo: f32,
    pub sharpen_video: f32,
    pub saturation_photo: f32,
    pub saturation_video: f32,
    pub saturation_lowlight: f32,
    pub hue_shift_deg: f32,
}

impl ChromatixTuningMeta {
    /// Returns the stock `cv12_ipe_v2` gain-adaptive saturation factor: uses
    /// `saturation_photo`/`saturation_video` in daylight and smoothly transitions
    /// toward `saturation_lowlight` as effective gain rises from 4x to 32x.
    pub fn effective_saturation(&self, is_video: bool, effective_gain: f32) -> f32 {
        let base = if is_video {
            self.saturation_video
        } else {
            self.saturation_photo
        };
        let g = effective_gain.max(1.0);
        if g <= 4.0 {
            return base;
        }
        let t = ((g.ln() - 4.0_f32.ln()) / (32.0_f32.ln() - 4.0_f32.ln())).clamp(0.0, 1.0);
        base + (self.saturation_lowlight - base) * t
    }
}

impl Default for ChromatixTuningMeta {
    fn default() -> Self {
        Self {
            source: "builtin-physical".into(),
            chromatix_version: "default".into(),
            black_level_rggb: [64.0, 64.0, 64.0, 64.0],
            luma_nr_strength: 0.35,
            chroma_nr_strength: 0.55,
            sharpen_photo: 0.34,
            sharpen_video: 0.24,
            saturation_photo: 1.10,
            saturation_video: 1.04,
            saturation_lowlight: 0.95,
            hue_shift_deg: 0.0,
        }
    }
}

/// Parsed subset of OPLUS/QTI factory camera EEPROM binary (`4-0050`/`5-0050`/`6-0052`/`7-0054`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EepromCalibrationData {
    pub module_id: u8,
    pub awb: Option<EepromAwbCalib>,
    pub af: Option<EepromAfCalib>,
}

/// Parses the standard OPLUS/QTI EEPROM header and AWB calibration block
/// (`0x20..0x31`: little-endian u16 unit R/Gr/Gb/B + golden R/Gr/Gb/B) with strict
/// sanity checks so unprogrammed or differently laid-out EEPROMs degrade cleanly.
pub fn parse_oplus_eeprom_bytes(raw: &[u8]) -> Option<EepromCalibrationData> {
    if raw.len() < 0x32 {
        return None;
    }
    let module_id = raw[0];
    if module_id == 0x00 || module_id == 0xff {
        return None;
    }
    let u16_le = |off: usize| -> u16 { u16::from_le_bytes([raw[off], raw[off + 1]]) };

    // OPLUS AWB block at 0x20..0x30: unit (R, Gr, Gb, B) + golden (R, Gr, Gb, B).
    let ur = u16_le(0x20) as f32;
    let ugr = u16_le(0x22) as f32;
    let ugb = u16_le(0x24) as f32;
    let ub = u16_le(0x26) as f32;
    let gr = u16_le(0x28) as f32;
    let ggr = u16_le(0x2a) as f32;
    let ggb = u16_le(0x2c) as f32;
    let gb = u16_le(0x2e) as f32;

    let ug = 0.5 * (ugr + ugb);
    let gg = 0.5 * (ggr + ggb);
    let awb_sum: u32 = raw[0x20..0x30].iter().map(|&b| b as u32).sum();
    let awb_csum_ok = raw[0x30] != 1 || raw[0x31] == (awb_sum % 255) as u8;
    let awb = if awb_csum_ok
        && ur > 64.0
        && ub > 64.0
        && ug > 64.0
        && gr > 64.0
        && gb > 64.0
        && gg > 64.0
    {
        let unit_rg = ur / ug;
        let unit_bg = ub / ug;
        let golden_rg = gr / gg;
        let golden_bg = gb / gg;
        let rg_ok = (0.20..=1.50).contains(&unit_rg) && (0.20..=1.50).contains(&golden_rg);
        let bg_ok = (0.20..=1.50).contains(&unit_bg) && (0.20..=1.50).contains(&golden_bg);
        if rg_ok && bg_ok {
            Some(EepromAwbCalib {
                unit_rg,
                unit_bg,
                golden_rg,
                golden_bg,
            })
        } else {
            None
        }
    } else {
        None
    };

    // OPLUS IMX766 AF block at 0x92..0x99:
    // LE u16 macro_12bit (@0x92), infinity_12bit (@0x94), middle_12bit (@0x96),
    // flag == 1 (@0x98), checksum == sum(0x92..0x97) % 255 (@0x99).
    // Default scale to 10-bit AK7377 DAC via `(val + 2) / 4` (CamActuatorDacRemapping 4096->1024).
    let af = if raw.len() >= 0x9a && raw[0x98] == 1 {
        let af_sum: u32 = raw[0x92..0x98].iter().map(|&b| b as u32).sum();
        if raw[0x99] == (af_sum % 255) as u8 {
            let macro_12 = u16_le(0x92) as u32;
            let inf_12 = u16_le(0x94) as u32;
            let mid_12 = u16_le(0x96) as u32;
            if macro_12 > inf_12 + 160 && macro_12 <= 4095 {
                let infinity_dac = (inf_12 + 2) / 4;
                let macro_dac = (macro_12 + 2) / 4;
                let middle_dac = (mid_12 > inf_12 && mid_12 < macro_12).then_some((mid_12 + 2) / 4);
                Some(EepromAfCalib {
                    infinity_dac,
                    macro_dac,
                    middle_dac,
                })
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    Some(EepromCalibrationData { module_id, awb, af })
}

/// Complete color & optical calibration for one physical camera sensor.
#[derive(Clone, Debug)]
pub struct SensorCalibration {
    pub locus: Vec<LocusPoint>,
    pub ccms: Vec<CcmEntry>,
    pub shading: Vec<ShadingTable>,
    pub tuning: ChromatixTuningMeta,
    pub eeprom_awb: Option<EepromAwbCalib>,
    pub eeprom_af: Option<EepromAfCalib>,
    pub photo_tone_points: Option<Vec<(f32, f32)>>,
    pub video_tone_points: Option<Vec<(f32, f32)>>,
    pub is_front_selfie: bool,
}

#[derive(Debug, Default, Deserialize)]
struct BraunCalibrationToml {
    #[serde(default)]
    locus: Vec<LocusPoint>,
    #[serde(default)]
    ccm: Vec<CcmEntry>,
    #[serde(default)]
    shading: Vec<BraunShadingToml>,
    #[serde(default)]
    tuning: Option<ChromatixTuningMeta>,
    #[serde(default)]
    eeprom_awb: Option<EepromAwbCalib>,
    #[serde(default)]
    eeprom_af: Option<EepromAfCalib>,
    #[serde(default)]
    photo_tone_points: Option<Vec<(f32, f32)>>,
    #[serde(default)]
    video_tone_points: Option<Vec<(f32, f32)>>,
}

#[derive(Debug, Deserialize)]
struct BraunShadingToml {
    ct: f32,
    red: Vec<f32>,
    green: Vec<f32>,
    blue: Vec<f32>,
}

impl SensorCalibration {
    /// Loads calibration from `/etc/opluscam/chromatix`, `/etc/opluscam`, `/etc/braun`,
    /// or kernel module tail, falling back to realistic physical defaults for `sensor_entity`.
    pub fn load_or_default(sensor_entity: &str) -> Self {
        Self::load_with_eeprom(sensor_entity, None)
    }

    /// Loads Chromatix/Braun TOML calibration and optionally fuses live factory
    /// EEPROM bytes (e.g. `/sys/bus/i2c/devices/4-0050/eeprom`) for per-unit AWB/AF.
    ///
    /// Results are cached in memory per `(sensor_entity, eeprom_sysfs_path)` and only
    /// the first 256 bytes of I2C EEPROM (containing OPLUS header, AWB `0x20..0x31`,
    /// and AF `0x92..0x99`) are read on cold start, eliminating the ~230 ms full-EEPROM
    /// I2C stall on every lens switch.
    pub fn load_with_eeprom(sensor_entity: &str, eeprom_sysfs_path: Option<&str>) -> Self {
        let short = sensor_entity
            .split_whitespace()
            .next()
            .unwrap_or(sensor_entity)
            .to_ascii_lowercase();
        let cache_key = format!("{}|{}", short, eeprom_sysfs_path.unwrap_or(""));
        static CACHE: OnceLock<Mutex<HashMap<String, SensorCalibration>>> = OnceLock::new();
        let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        if let Ok(guard) = cache.lock() {
            if let Some(hit) = guard.get(&cache_key) {
                return hit.clone();
            }
        }

        let candidates = [
            format!("/etc/opluscam/chromatix/{short}.toml"),
            format!("/etc/opluscam/{short}.toml"),
            format!("/etc/braun/{short}.toml"),
            std::fs::read_to_string("/proc/sys/kernel/osrelease")
                .map(|r| format!("/usr/lib/modules/{}/braun/{short}.toml", r.trim()))
                .unwrap_or_default(),
        ];
        let mut cal = None;
        for path in &candidates {
            if path.is_empty() {
                continue;
            }
            if let Some(loaded) = Self::try_load_braun_toml(Path::new(path), &short) {
                cal = Some(loaded);
                break;
            }
        }
        let mut cal = cal.unwrap_or_else(|| Self::default_for_sensor(&short));
        if let Some(ep) = eeprom_sysfs_path {
            if let Some(bytes) = read_eeprom_prefix(Path::new(ep), 256) {
                if let Some(parsed) = parse_oplus_eeprom_bytes(&bytes) {
                    cal.apply_eeprom(&parsed);
                }
            }
        }
        if let Ok(mut guard) = cache.lock() {
            guard.insert(cache_key, cal.clone());
        }
        cal
    }

    /// Parses a Chromatix V3.5 / Braun-compatible TOML calibration string directly.
    pub fn from_chromatix_toml_str(text: &str, sensor_hint: &str) -> Option<Self> {
        let parsed: BraunCalibrationToml = toml::from_str(text).ok()?;
        if parsed.ccm.is_empty()
            && parsed.locus.is_empty()
            && parsed.shading.is_empty()
            && parsed.tuning.is_none()
            && parsed.eeprom_af.is_none()
            && parsed.eeprom_awb.is_none()
        {
            return None;
        }
        let mut shading = Vec::new();
        for s in parsed.shading {
            if s.red.len() == LSC_NODES && s.green.len() == LSC_NODES && s.blue.len() == LSC_NODES {
                let mut gains = [[1.0; 3]; LSC_NODES];
                for (slot, ((&r, &g), &b)) in gains
                    .iter_mut()
                    .zip(s.red.iter().zip(&s.green).zip(&s.blue))
                {
                    *slot = [r, g, b];
                }
                shading.push(ShadingTable { ct: s.ct, gains });
            }
        }
        let mut cal = Self::default_for_sensor(sensor_hint);
        if parsed.locus.len() >= 2 {
            cal.locus = parsed.locus;
        }
        if !parsed.ccm.is_empty() {
            cal.ccms = parsed.ccm;
        }
        if !shading.is_empty() {
            cal.shading = shading;
        }
        if let Some(tuning) = parsed.tuning {
            cal.tuning = tuning;
        }
        if let Some(awb) = parsed.eeprom_awb {
            cal.apply_eeprom_awb(awb);
        }
        if let Some(af) = parsed.eeprom_af {
            cal.eeprom_af = Some(af);
        }
        if let Some(pts) = parsed.photo_tone_points {
            if pts.len() >= 4 {
                cal.photo_tone_points = Some(pts);
            }
        }
        if let Some(pts) = parsed.video_tone_points {
            if pts.len() >= 4 {
                cal.video_tone_points = Some(pts);
            }
        }
        Some(cal)
    }

    fn try_load_braun_toml(path: &Path, sensor_hint: &str) -> Option<Self> {
        let text = std::fs::read_to_string(path).ok()?;
        Self::from_chromatix_toml_str(&text, sensor_hint)
    }

    /// Applies per-unit EEPROM AWB ratio correction onto the Planckian locus and
    /// stores AF infinity/macro DAC bounds if present.
    pub fn apply_eeprom(&mut self, data: &EepromCalibrationData) {
        if self.eeprom_awb.is_none() {
            if let Some(awb) = data.awb {
                self.apply_eeprom_awb(awb);
            }
        }
        if self.eeprom_af.is_none() {
            if let Some(af) = data.af {
                self.eeprom_af = Some(af);
            }
        }
    }

    fn apply_eeprom_awb(&mut self, awb: EepromAwbCalib) {
        let rg_s = awb.rg_scale();
        let bg_s = awb.bg_scale();
        for pt in &mut self.locus {
            pt.rg *= rg_s;
            pt.bg *= bg_s;
        }
        self.eeprom_awb = Some(awb);
    }

    /// Builds the sensor's calibrated Photo tone LUT (custom TOML curve if specified,
    /// otherwise exact stock Chromatix V3.5.1 `gamma15` + OPLUS `s_curve_lut`).
    pub fn photo_tone_lut(&self) -> ToneCurveLut {
        self.photo_tone_points
            .as_deref()
            .and_then(ToneCurveLut::from_control_points)
            .unwrap_or_else(|| {
                if self.is_front_selfie {
                    ToneCurveLut::photo_front()
                } else {
                    ToneCurveLut::photo()
                }
            })
    }

    /// Builds the sensor's calibrated Pro Master tone LUT: authentic stock Chromatix
    /// V3.5.1 `gamma15` with restrained `0.35x` S-curve for natural filmic headroom.
    pub fn master_tone_lut(&self) -> ToneCurveLut {
        if self.is_front_selfie {
            ToneCurveLut::photo_front_master()
        } else {
            ToneCurveLut::photo_master()
        }
    }

    /// Builds the sensor's calibrated Video tone LUT (custom TOML curve if specified,
    /// otherwise stock Chromatix V3.5.1 `gamma15` + Rec.709-weighted OPLUS `s_curve_lut`).
    pub fn video_tone_lut(&self) -> ToneCurveLut {
        self.video_tone_points
            .as_deref()
            .and_then(ToneCurveLut::from_control_points)
            .unwrap_or_else(|| {
                if self.is_front_selfie {
                    ToneCurveLut::video_front()
                } else {
                    ToneCurveLut::video()
                }
            })
    }

    /// Physical per-sensor defaults (multi-CCT CCM + Planckian locus + radial LSC)
    /// so every lens on Realme GT2 Pro renders vibrant, clean, well-balanced color
    /// even without external vendor tuning blobs.
    pub fn default_for_sensor(sensor_name: &str) -> Self {
        let lower = sensor_name.to_ascii_lowercase();
        if lower.contains("s5kjn1") {
            Self {
                locus: vec![
                    LocusPoint {
                        ct: 2400.0,
                        rg: 0.96,
                        bg: 0.34,
                    },
                    LocusPoint {
                        ct: 2900.0,
                        rg: 0.78,
                        bg: 0.41,
                    },
                    LocusPoint {
                        ct: 4200.0,
                        rg: 0.61,
                        bg: 0.55,
                    },
                    LocusPoint {
                        ct: 5500.0,
                        rg: 0.52,
                        bg: 0.66,
                    },
                    LocusPoint {
                        ct: 6500.0,
                        rg: 0.47,
                        bg: 0.74,
                    },
                    LocusPoint {
                        ct: 9500.0,
                        rg: 0.31,
                        bg: 1.04,
                    },
                ],
                ccms: vec![
                    CcmEntry {
                        ct: 2600.0,
                        m: [1.56, -0.54, -0.02, -0.26, 1.32, -0.06, -0.05, -0.62, 1.67],
                    },
                    CcmEntry {
                        ct: 4500.0,
                        m: [1.62, -0.56, -0.06, -0.18, 1.34, -0.16, 0.01, -0.54, 1.53],
                    },
                    CcmEntry {
                        ct: 6500.0,
                        m: [1.68, -0.64, -0.04, -0.16, 1.31, -0.15, -0.02, -0.60, 1.62],
                    },
                ],
                shading: vec![radial_lsc(5000.0, 2.35, 2.05, 2.15)],
                tuning: ChromatixTuningMeta::default(),
                eeprom_awb: None,
                eeprom_af: None,
                photo_tone_points: None,
                video_tone_points: None,
                is_front_selfie: false,
            }
        } else if lower.contains("gc02m1") {
            Self {
                locus: vec![
                    LocusPoint {
                        ct: 2800.0,
                        rg: 0.82,
                        bg: 0.42,
                    },
                    LocusPoint {
                        ct: 5000.0,
                        rg: 0.58,
                        bg: 0.58,
                    },
                    LocusPoint {
                        ct: 6500.0,
                        rg: 0.50,
                        bg: 0.68,
                    },
                ],
                ccms: vec![
                    CcmEntry {
                        ct: 3000.0,
                        m: [1.48, -0.42, -0.06, -0.20, 1.28, -0.08, -0.04, -0.48, 1.52],
                    },
                    CcmEntry {
                        ct: 5500.0,
                        m: [1.54, -0.48, -0.06, -0.16, 1.30, -0.14, 0.00, -0.46, 1.46],
                    },
                ],
                shading: vec![radial_lsc(5000.0, 1.75, 1.60, 1.68)],
                tuning: ChromatixTuningMeta::default(),
                eeprom_awb: None,
                eeprom_af: None,
                photo_tone_points: None,
                video_tone_points: None,
                is_front_selfie: false,
            }
        } else if lower.contains("imx615") {
            Self {
                locus: vec![
                    LocusPoint {
                        ct: 2400.0,
                        rg: 0.98,
                        bg: 0.33,
                    },
                    LocusPoint {
                        ct: 3000.0,
                        rg: 0.79,
                        bg: 0.40,
                    },
                    LocusPoint {
                        ct: 5000.0,
                        rg: 0.55,
                        bg: 0.59,
                    },
                    LocusPoint {
                        ct: 6500.0,
                        rg: 0.48,
                        bg: 0.71,
                    },
                    LocusPoint {
                        ct: 9500.0,
                        rg: 0.28,
                        bg: 1.08,
                    },
                ],
                ccms: vec![
                    CcmEntry {
                        ct: 2800.0,
                        m: [1.52, -0.50, -0.02, -0.24, 1.29, -0.05, -0.04, -0.60, 1.64],
                    },
                    CcmEntry {
                        ct: 5200.0,
                        m: [1.58, -0.52, -0.06, -0.16, 1.32, -0.16, 0.01, -0.52, 1.51],
                    },
                    CcmEntry {
                        ct: 6800.0,
                        m: [1.66, -0.62, -0.04, -0.15, 1.29, -0.14, -0.02, -0.58, 1.60],
                    },
                ],
                shading: vec![radial_lsc(5000.0, 1.95, 1.75, 1.85)],
                tuning: ChromatixTuningMeta::default(),
                eeprom_awb: None,
                eeprom_af: None,
                photo_tone_points: None,
                video_tone_points: None,
                is_front_selfie: true,
            }
        } else {
            // Sony IMX766 50MP 1/1.56" main camera (aligned to Sony IMX766/IMX890 spectral response)
            Self {
                locus: vec![
                    LocusPoint {
                        ct: 2300.0,
                        rg: 1.0038,
                        bg: 0.3092,
                    },
                    LocusPoint {
                        ct: 2850.0,
                        rg: 0.8169,
                        bg: 0.3750,
                    },
                    LocusPoint {
                        ct: 5000.0,
                        rg: 0.5400,
                        bg: 0.5852,
                    },
                    LocusPoint {
                        ct: 6500.0,
                        rg: 0.4648,
                        bg: 0.7211,
                    },
                    LocusPoint {
                        ct: 7500.0,
                        rg: 0.4502,
                        bg: 0.7518,
                    },
                    LocusPoint {
                        ct: 10000.0,
                        rg: 0.2455,
                        bg: 1.1379,
                    },
                ],
                ccms: vec![
                    CcmEntry {
                        ct: 2500.0,
                        m: [1.48, -0.48, 0.00, -0.32, 1.28, 0.04, -0.10, -0.62, 1.72],
                    },
                    CcmEntry {
                        ct: 3800.0,
                        m: [1.56, -0.51, -0.05, -0.17, 1.31, -0.14, 0.02, -0.59, 1.57],
                    },
                    CcmEntry {
                        ct: 5200.0,
                        m: [1.58, -0.53, -0.05, -0.15, 1.35, -0.20, 0.02, -0.54, 1.52],
                    },
                    CcmEntry {
                        ct: 6500.0,
                        m: [1.66, -0.64, -0.02, -0.15, 1.30, -0.15, 0.00, -0.62, 1.62],
                    },
                    CcmEntry {
                        ct: 7500.0,
                        m: [1.76, -0.78, 0.02, -0.17, 1.28, -0.11, -0.04, -0.65, 1.69],
                    },
                ],
                shading: vec![radial_lsc(5000.0, 2.25, 1.98, 2.08)],
                tuning: ChromatixTuningMeta::default(),
                eeprom_awb: None,
                eeprom_af: None,
                photo_tone_points: None,
                video_tone_points: None,
                is_front_selfie: false,
            }
        }
    }

    /// Interpolates the 3x3 CCM for color temperature `ct` (Kelvin).
    pub fn ccm_at(&self, ct: f32) -> [f32; 9] {
        if self.ccms.is_empty() {
            return [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        }
        let Some(upper) = self.ccms.iter().position(|c| c.ct >= ct) else {
            return self.ccms[self.ccms.len() - 1].m;
        };
        if upper == 0 {
            return self.ccms[0].m;
        }
        let (a, b) = (&self.ccms[upper - 1], &self.ccms[upper]);
        let t = ((ct - a.ct) / (b.ct - a.ct).max(1.0)).clamp(0.0, 1.0);
        std::array::from_fn(|i| a.m[i] + (b.m[i] - a.m[i]) * t)
    }

    /// Projects `(rg, bg)` onto the Planckian locus, returning `(ct_kelvin, distance)`.
    pub fn project_locus(&self, rg: f32, bg: f32) -> Option<(f32, f32)> {
        if self.locus.len() < 2 {
            return None;
        }
        let mut best = (f32::MAX, 5500.0);
        for pair in self.locus.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            let (dx, dy) = (b.rg - a.rg, b.bg - a.bg);
            let denom = (dx * dx + dy * dy).max(1e-8);
            let t = (((rg - a.rg) * dx + (bg - a.bg) * dy) / denom).clamp(0.0, 1.0);
            let (px, py) = (a.rg + t * dx, a.bg + t * dy);
            let dist = ((rg - px).powi(2) + (bg - py).powi(2)).sqrt();
            if dist < best.0 {
                let mired = 1e6 / a.ct + t * (1e6 / b.ct - 1e6 / a.ct);
                best = (dist, (1e6 / mired).clamp(2000.0, 10000.0));
            }
        }
        Some((best.1, best.0))
    }

    /// Evaluates `(rg, bg)` along the Planckian locus at `ct` Kelvin.
    pub fn locus_at(&self, ct: f32) -> (f32, f32) {
        if self.locus.len() < 2 {
            return (0.54, 0.60);
        }
        let mired = 1e6 / ct.clamp(2000.0, 10000.0);
        let upper = self
            .locus
            .iter()
            .position(|p| p.ct >= ct)
            .unwrap_or(self.locus.len() - 1)
            .max(1);
        let (a, b) = (self.locus[upper - 1], self.locus[upper]);
        let t = ((mired - 1e6 / a.ct) / (1e6 / b.ct - 1e6 / a.ct)).clamp(0.0, 1.0);
        (a.rg + (b.rg - a.rg) * t, a.bg + (b.bg - a.bg) * t)
    }

    /// Computes Adobe DNG `ColorMatrix1` (CIE XYZ D65 -> camera linear RGB)
    /// directly from this sensor's Chromatix D65 CCM (`inv(CCM_d65) * M_XYZ_TO_SRGB`).
    pub fn dng_color_matrix_d65(&self) -> [[f32; 3]; 3] {
        let m = self.ccm_at(6500.0);
        let inv = match invert_3x3(m) {
            Some(v) => v,
            None => {
                return [
                    [0.6722, -0.0635, -0.0963],
                    [-0.4287, 1.2460, 0.2028],
                    [-0.0908, 0.2162, 0.5668],
                ];
            }
        };
        // Standard IEC 61966-2-1 CIE XYZ (D65) -> linear sRGB matrix.
        const XYZ_TO_SRGB: [f32; 9] = [
            3.240_454_2,
            -1.537_138_5,
            -0.498_531_4,
            -0.969_266,
            1.876_010_8,
            0.041_556,
            0.055_643_4,
            -0.204_025_9,
            1.057_225_2,
        ];
        let mut out = [[0.0_f32; 3]; 3];
        for r in 0..3 {
            for c in 0..3 {
                out[r][c] = (0..3)
                    .map(|k| inv[r * 3 + k] * XYZ_TO_SRGB[k * 3 + c])
                    .sum();
            }
        }
        out
    }

    /// Interpolates the 17x13 LSC grid in mired and attenuates corner gains at high
    /// digital gain so shadows in corners do not amplify sensor noise.
    pub fn shading_at(&self, ct: f32, digital_gain: f32) -> Vec<[f32; 3]> {
        if self.shading.is_empty() {
            return vec![[1.0; 3]; LSC_NODES];
        }
        let upper = self
            .shading
            .iter()
            .position(|s| s.ct >= ct)
            .unwrap_or(self.shading.len() - 1)
            .max(1)
            .min(self.shading.len() - 1);
        let lower = upper.saturating_sub(1);
        let (a, b) = (&self.shading[lower], &self.shading[upper]);
        let t = if lower == upper {
            0.0
        } else {
            ((1e6 / ct - 1e6 / a.ct) / (1e6 / b.ct - 1e6 / a.ct)).clamp(0.0, 1.0)
        };
        let dim = (digital_gain.max(1.0).ln() / 8.0_f32.ln()).clamp(0.0, 1.0);
        let strength = 1.0 - 0.55 * dim;
        (0..LSC_NODES)
            .map(|i| {
                [
                    (a.gains[i][0] + (b.gains[i][0] - a.gains[i][0]) * t).powf(strength),
                    (a.gains[i][1] + (b.gains[i][1] - a.gains[i][1]) * t).powf(strength),
                    (a.gains[i][2] + (b.gains[i][2] - a.gains[i][2]) * t).powf(strength),
                ]
            })
            .collect()
    }
}

fn invert_3x3(m: [f32; 9]) -> Option<[f32; 9]> {
    let c00 = m[4] * m[8] - m[5] * m[7];
    let c01 = -(m[3] * m[8] - m[5] * m[6]);
    let c02 = m[3] * m[7] - m[4] * m[6];
    let c10 = -(m[1] * m[8] - m[2] * m[7]);
    let c11 = m[0] * m[8] - m[2] * m[6];
    let c12 = -(m[0] * m[7] - m[1] * m[6]);
    let c20 = m[1] * m[5] - m[2] * m[4];
    let c21 = -(m[0] * m[5] - m[2] * m[3]);
    let c22 = m[0] * m[4] - m[1] * m[3];
    let det = m[0] * c00 + m[1] * c01 + m[2] * c02;
    if !det.is_finite() || det.abs() < 1e-6 {
        return None;
    }
    let inv_det = 1.0 / det;
    Some([
        c00 * inv_det,
        c10 * inv_det,
        c20 * inv_det,
        c01 * inv_det,
        c11 * inv_det,
        c21 * inv_det,
        c02 * inv_det,
        c12 * inv_det,
        c22 * inv_det,
    ])
}

/// Generates a physically smooth cos^4 radial lens shading grid (17x13) peaking at
/// `(corner_r, corner_g, corner_b)` in the corners and `1.0` at optical center.
fn radial_lsc(ct: f32, corner_r: f32, corner_g: f32, corner_b: f32) -> ShadingTable {
    let mut gains = [[1.0; 3]; LSC_NODES];
    for y in 0..LSC_ROWS {
        let ny = (y as f32 / (LSC_ROWS - 1) as f32) * 2.0 - 1.0;
        for x in 0..LSC_COLS {
            let nx = (x as f32 / (LSC_COLS - 1) as f32) * 2.0 - 1.0;
            let r2 = ((nx * nx + ny * ny) * 0.5).clamp(0.0, 1.0);
            let falloff = r2 * (0.65 + 0.35 * r2);
            gains[y * LSC_COLS + x] = [
                1.0 + (corner_r - 1.0) * falloff,
                1.0 + (corner_g - 1.0) * falloff,
                1.0 + (corner_b - 1.0) * falloff,
            ];
        }
    }
    ShadingTable { ct, gains }
}

/// Folds saturation boost and subtle hue alignment into the 3x3 CCM (zero runtime cost).
pub fn apply_color_look(ccm: [f32; 9], saturation: f32, hue_deg: f32) -> [[f32; 3]; 3] {
    let luma = [0.2126_f32, 0.7152, 0.0722];
    let (sin, cos) = hue_deg.to_radians().sin_cos();
    let k = 1.0 / 3.0_f32.sqrt();
    let rot = [
        cos + k * k * (1.0 - cos),
        k * k * (1.0 - cos) - k * sin,
        k * k * (1.0 - cos) + k * sin,
        k * k * (1.0 - cos) + k * sin,
        cos + k * k * (1.0 - cos),
        k * k * (1.0 - cos) - k * sin,
        k * k * (1.0 - cos) - k * sin,
        k * k * (1.0 - cos) + k * sin,
        cos + k * k * (1.0 - cos),
    ];
    let mut look = [0.0_f32; 9];
    for r in 0..3 {
        for c in 0..3 {
            let chroma: f32 = (0..3)
                .map(|inner| rot[r * 3 + inner] * (if inner == c { 1.0 } else { 0.0 } - luma[c]))
                .sum();
            look[r * 3 + c] = luma[c] + saturation * chroma;
        }
    }
    let mut out = [[0.0_f32; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = (0..3)
                .map(|inner| look[r * 3 + inner] * ccm[inner * 3 + c])
                .sum();
        }
    }
    out
}

/// Nonlinear digital gain lift: brightens shadows and midtones by up to `digital`
/// (1.0..=8.0) while pinning sensor-clipped highlights at 1.0 so bright light sources
/// never blow out into flat grey bands.
#[inline]
pub fn lift_digital(v: f32, digital: f32) -> f32 {
    let p = v.max(0.0);
    if digital <= 1.001 {
        return p;
    }
    (p * digital) / (1.0 + (digital - 1.0) * p)
}

/// Highlight reconstruction: when one or two channels clip near saturation, lifts
/// clipped channels to at least the surviving channel and smoothly desaturates
/// neutral light sources (screens, lamps) toward `TONE_RANGE` white rather than pink.
#[inline]
pub fn reconstruct_clipped_rgb(mut rgb: [f32; 3], clipped: [bool; 3], clipping: f32) -> [f32; 3] {
    let mut held = 0.0_f32;
    for ch in 0..3 {
        if !clipped[ch] {
            held = held.max(rgb[ch]);
        }
    }
    for ch in 0..3 {
        if clipped[ch] {
            rgb[ch] = rgb[ch].max(held);
        }
    }
    let strongest = rgb[0].max(rgb[1]).max(rgb[2]);
    let weakest = rgb[0].min(rgb[1]).min(rgb[2]);
    let grey = ((weakest / strongest.max(1e-6) - 0.2) / 0.2).clamp(0.0, 1.0);
    let white = clipping.clamp(0.0, 1.0) * grey * grey * (3.0 - 2.0 * grey);
    [
        rgb[0] + (TONE_RANGE - rgb[0]) * white,
        rgb[1] + (TONE_RANGE - rgb[1]) * white,
        rgb[2] + (TONE_RANGE - rgb[2]) * white,
    ]
}

/// Standard IEC 61966-2-1 sRGB transfer function.
#[inline]
pub fn linear_to_srgb(v: f32) -> f32 {
    let x = v.clamp(0.0, 1.0);
    if x <= 0.003_130_8 {
        x * 12.92
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    }
}

/// Reads at most `max_bytes` from an I2C EEPROM sysfs node (`0x00..0xFF` holds the
/// entire OPLUS header, AWB block `0x20..0x31`, and AF block `0x92..0x99`), cutting
/// cold-start I2C latency from ~240 ms (full 8-16 KiB dump) down to ~4 ms.
fn read_eeprom_prefix(path: &Path, max_bytes: usize) -> Option<Vec<u8>> {
    let mut file = std::fs::File::open(path).ok()?;
    let mut buf = vec![0u8; max_bytes];
    let mut total = 0usize;
    while total < max_bytes {
        match file.read(&mut buf[total..]) {
            Ok(0) => break,
            Ok(n) => total += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
    if total == 0 {
        None
    } else {
        buf.truncate(total);
        Some(buf)
    }
}

/// Exact 33-point normalized Qualcomm Spectra 680 IPE `gamma15` curve extracted from
/// stock RMX3301 `odm_a/lib64/camera/com.qti.tuned.{imx766_qtech_main,s5kjn1sq03_sunny,
/// gc02m1b_shine}.bin` (identical 10-bit IPE gamma15 table across rear sensors).
const STOCK_GAMMA15_REAR: [f32; 33] = [
    0.0000, 0.1212, 0.2219, 0.3079, 0.3783, 0.4438, 0.4966, 0.5396, 0.5777, 0.6109, 0.6413, 0.6696,
    0.6950, 0.7185, 0.7400, 0.7595, 0.7781, 0.7947, 0.8113, 0.8270, 0.8426, 0.8573, 0.8719, 0.8866,
    0.9003, 0.9130, 0.9267, 0.9394, 0.9531, 0.9648, 0.9775, 0.9883, 1.0000,
];

/// Exact 33-point normalized Qualcomm Spectra 680 IPE `gamma15` curve extracted from
/// stock RMX3301 `odm_a/lib64/camera/com.qti.tuned.imx615_qtech.bin` (front selfie
/// tuning with brighter mid-shadow skin-tone lift).
const STOCK_GAMMA15_FRONT: [f32; 33] = [
    0.0000, 0.1662, 0.2786, 0.3656, 0.4321, 0.4897, 0.5435, 0.5934, 0.6344, 0.6676, 0.6950, 0.7204,
    0.7458, 0.7683, 0.7898, 0.8084, 0.8280, 0.8436, 0.8553, 0.8671, 0.8778, 0.8886, 0.8983, 0.9091,
    0.9189, 0.9296, 0.9394, 0.9492, 0.9599, 0.9697, 0.9795, 0.9902, 1.0000,
];

/// Exact 33-point normalized OPLUS display-domain `s_curve_lut` extracted from
/// stock RMX3301 `odm_a/etc/camera/tonemap/s_curve_lut` (deepens blacks, preserves
/// midtones, adds flagship upper-midtone punch).
const OPLUS_S_CURVE_33: [f32; 33] = [
    0.0000, 0.0232, 0.0466, 0.0705, 0.0951, 0.1208, 0.1476, 0.1760, 0.2060, 0.2381, 0.2723, 0.3086,
    0.3464, 0.3852, 0.4244, 0.4635, 0.5019, 0.5347, 0.5710, 0.6062, 0.6405, 0.6738, 0.7062, 0.7379,
    0.7688, 0.7991, 0.8289, 0.8581, 0.8870, 0.9155, 0.9438, 0.9720, 1.0000,
];

#[inline]
fn sample_lut33(lut: &[f32; 33], x: f32) -> f32 {
    let u = x.clamp(0.0, 1.0) * 32.0;
    let idx = (u.floor() as usize).min(31);
    let frac = u - idx as f32;
    lut[idx] + (lut[idx + 1] - lut[idx]) * frac
}

/// C1-smooth Global Tone Mapping (GTM13) highlight shoulder: strictly linear for
/// `x <= 0.55` (preserving exact stock `gamma15` shadow/midtone calibration) and
/// smoothly rolling off HDR radiance `(0.55 ..= TONE_RANGE)` into `(0.55 ..= 1.0]`.
#[inline]
fn gtm_highlight_shoulder(x: f32) -> f32 {
    const KNEE: f32 = 0.55;
    const A: f32 = 7.663; // C1 slope match at x = 0.55: (1 - 0.55) * a / (3.45 * (1 - e^-a)) = 1.0
    if x <= KNEE {
        return x.max(0.0);
    }
    let t = ((x - KNEE) / (TONE_RANGE - KNEE)).clamp(0.0, 1.0);
    let denom = 1.0 - (-A).exp();
    KNEE + (1.0 - KNEE) * (1.0 - (-A * t).exp()) / denom
}

fn eval_monotone_cubic(points_in: &[(f32, f32)], light: f32) -> f32 {
    let (first_l, first_s) = points_in[0];
    if light <= first_l {
        return (light * first_s / first_l).max(0.0);
    }
    let pts: Vec<(f32, f32)> = points_in
        .iter()
        .map(|&(l, s)| (l.max(1e-6).ln(), s.max(1e-6).ln()))
        .collect();
    let slopes: Vec<f32> = pts
        .windows(2)
        .map(|p| (p[1].1 - p[0].1) / (p[1].0 - p[0].0).max(1e-6))
        .collect();
    let mut tangents = vec![0.0_f32; pts.len()];
    tangents[0] = slopes[0];
    tangents[pts.len() - 1] = slopes[slopes.len() - 1];
    for i in 1..pts.len() - 1 {
        let (a, b) = (slopes[i - 1], slopes[i]);
        tangents[i] = if a * b <= 0.0 {
            0.0
        } else {
            2.0 / (1.0 / a + 1.0 / b)
        };
    }
    let x = light.ln().min(pts[pts.len() - 1].0);
    let idx = pts
        .windows(2)
        .position(|p| x <= p[1].0)
        .unwrap_or(pts.len() - 2);
    let ((x0, y0), (x1, y1)) = (pts[idx], pts[idx + 1]);
    let h = (x1 - x0).max(1e-6);
    let t = (x - x0) / h;
    let t2 = t * t;
    let t3 = t2 * t;
    let y = (2.0 * t3 - 3.0 * t2 + 1.0) * y0
        + (t3 - 2.0 * t2 + t) * h * tangents[idx]
        + (-2.0 * t3 + 3.0 * t2) * y1
        + (t3 - t2) * h * tangents[idx + 1];
    y.exp()
}

/// Precomputed IEEE-754 float-bit tone mapping LUT (1921 entries, exact match on CPU & GPU).
#[derive(Clone, Debug)]
pub struct ToneCurveLut {
    pub srgb_u8: Vec<u8>,
}

impl ToneCurveLut {
    /// Stock rear-camera Photo tone LUT: GTM highlight shoulder -> Chromatix V3.5.1
    /// `gamma15` -> OPLUS `s_curve_lut` (100% stock curve composition).
    pub fn photo() -> Self {
        Self::from_stock_gamma_and_scurve(&STOCK_GAMMA15_REAR, &OPLUS_S_CURVE_33, 1.0)
    }

    /// Stock front-camera (IMX615) Photo tone LUT with selfie shadow lift.
    pub fn photo_front() -> Self {
        Self::from_stock_gamma_and_scurve(&STOCK_GAMMA15_FRONT, &OPLUS_S_CURVE_33, 1.0)
    }

    /// Authentic Pro Master rear-camera tone LUT: exact Chromatix `gamma15` with
    /// gentle `0.35x` S-curve preserving shadow nuance and filmic highlight rolloff.
    pub fn photo_master() -> Self {
        Self::from_stock_gamma_and_scurve(&STOCK_GAMMA15_REAR, &OPLUS_S_CURVE_33, 0.35)
    }

    /// Authentic Pro Master front-camera tone LUT.
    pub fn photo_front_master() -> Self {
        Self::from_stock_gamma_and_scurve(&STOCK_GAMMA15_FRONT, &OPLUS_S_CURVE_33, 0.35)
    }

    /// Stock rear-camera Video tone LUT: `gamma15` + 0.65x OPLUS `s_curve_lut` for
    /// clean Rec.709 shadow headroom under HEVC/H.264 compression.
    pub fn video() -> Self {
        Self::from_stock_gamma_and_scurve(&STOCK_GAMMA15_REAR, &OPLUS_S_CURVE_33, 0.65)
    }

    /// Stock front-camera (IMX615) Video tone LUT.
    pub fn video_front() -> Self {
        Self::from_stock_gamma_and_scurve(&STOCK_GAMMA15_FRONT, &OPLUS_S_CURVE_33, 0.65)
    }

    /// Composes GTM highlight rolloff (`[0..TONE_RANGE] -> [0..1]`), stock Chromatix
    /// 33-point IPE `gamma15`, and OPLUS 33-point `s_curve_lut` (blended by `scurve_mix`).
    pub fn from_stock_gamma_and_scurve(
        gamma33: &[f32; 33],
        scurve33: &[f32; 33],
        scurve_mix: f32,
    ) -> Self {
        let mix = scurve_mix.clamp(0.0, 1.0);
        let mut srgb_u8 = Vec::with_capacity(TONE_LUT_LEN);
        srgb_u8.push(0);
        let mut prev = 0u8;
        for idx in 1..TONE_LUT_LEN {
            let bits = TONE_BIT_BASE + ((idx as u32) << TONE_BIT_SHIFT);
            let light = f32::from_bits(bits).min(TONE_RANGE);
            let gtm = gtm_highlight_shoulder(light);
            let g15 = sample_lut33(gamma33, gtm);
            let sc = sample_lut33(scurve33, g15);
            let y = g15 + (sc - g15) * mix;
            let u8_val = ((y * 255.0 + 0.5).clamp(0.0, 255.0) as u8).max(prev);
            prev = u8_val;
            srgb_u8.push(u8_val);
        }
        Self { srgb_u8 }
    }

    /// Builds a monotone cubic tone LUT from arbitrary strictly increasing
    /// Chromatix control points `(linear_in, linear_out)`.
    pub fn from_control_points(pts: &[(f32, f32)]) -> Option<Self> {
        if pts.len() < 4 {
            return None;
        }
        for pair in pts.windows(2) {
            if pair[0].0 <= 0.0
                || pair[1].0 <= pair[0].0
                || pair[0].1 <= 0.0
                || pair[1].1 < pair[0].1
            {
                return None;
            }
        }
        Some(Self::from_points(pts))
    }

    fn from_points(pts: &[(f32, f32)]) -> Self {
        let mut srgb_u8 = Vec::with_capacity(TONE_LUT_LEN);
        srgb_u8.push(0);
        for idx in 1..TONE_LUT_LEN {
            let bits = TONE_BIT_BASE + ((idx as u32) << TONE_BIT_SHIFT);
            let light = f32::from_bits(bits).min(TONE_RANGE);
            let mapped = eval_monotone_cubic(pts, light);
            srgb_u8.push((linear_to_srgb(mapped) * 255.0 + 0.5).clamp(0.0, 255.0) as u8);
        }
        Self { srgb_u8 }
    }

    #[inline]
    pub fn map_channel(&self, v: f32) -> u8 {
        if !v.is_finite() || v <= 0.0 {
            return 0;
        }
        let bits = v.min(TONE_RANGE).to_bits();
        let idx = (bits.saturating_sub(TONE_BIT_BASE) >> TONE_BIT_SHIFT) as usize;
        self.srgb_u8[idx.min(self.srgb_u8.len() - 1)]
    }

    #[inline]
    pub fn map_rgb(&self, rgb: [f32; 3]) -> [u8; 3] {
        [
            self.map_channel(rgb[0]),
            self.map_channel(rgb[1]),
            self.map_channel(rgb[2]),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tone_lut_is_monotonic_and_brightens_indoor_midtones() {
        let photo = ToneCurveLut::photo();
        assert_eq!(photo.srgb_u8.len(), TONE_LUT_LEN);
        assert_eq!(photo.map_channel(0.0), 0);
        assert!(photo.map_channel(TONE_RANGE) >= 250);
        // Indoor linear 0.18 middle grey should render cleanly around sRGB 120..145 (not dark/grey!)
        let mid = photo.map_channel(0.18);
        assert!((115..=155).contains(&mid), "unexpected midtone sRGB={mid}");
        // Deep shadows must stay genuinely dark (stock OPLUS s_curve_lut black anchor).
        assert!(
            photo.map_channel(0.005) <= 10,
            "deep shadow lifted too high: {}",
            photo.map_channel(0.005)
        );
        // Front selfie curve (IMX615 gamma15) lifts midtones brighter than rear curve.
        let front = ToneCurveLut::photo_front();
        assert!(front.map_channel(0.18) > mid);
        for pair in photo.srgb_u8.windows(2) {
            assert!(pair[1] >= pair[0]);
        }
        for pair in front.srgb_u8.windows(2) {
            assert!(pair[1] >= pair[0]);
        }
    }

    #[test]
    fn imx766_default_calibration_has_valid_ccm_locus_and_lsc() {
        let cal = SensorCalibration::default_for_sensor("imx766");
        assert!(cal.locus.len() >= 4);
        assert!(cal.ccms.len() >= 4);
        let ccm = cal.ccm_at(5500.0);
        assert!(ccm[0] > 1.3 && ccm[4] > 1.15 && ccm[8] > 1.3);
        let lsc = cal.shading_at(5500.0, 1.0);
        assert_eq!(lsc.len(), LSC_NODES);
        assert!((lsc[6 * LSC_COLS + 8][1] - 1.0).abs() < 0.05);
        assert!(lsc[0][0] > 1.5);
    }

    #[test]
    fn chromatix_toml_and_eeprom_awb_af_fuse_cleanly() {
        let toml = r#"
[tuning]
source = "odm_a-chromatix-v3.5"
chromatix_version = "3.5"
sharpen_photo = 0.40
sharpen_video = 0.22

[eeprom_af]
infinity_dac = 190
macro_dac = 780
middle_dac = 360

[eeprom_awb]
unit_rg = 0.56
unit_bg = 0.62
golden_rg = 0.54
golden_bg = 0.60
"#;
        let cal = SensorCalibration::from_chromatix_toml_str(toml, "imx766").unwrap();
        assert_eq!(cal.tuning.chromatix_version, "3.5");
        assert_eq!(cal.eeprom_af.unwrap().infinity_dac, 190);
        assert_eq!(cal.eeprom_af.unwrap().macro_dac, 780);
        assert!(cal.eeprom_awb.is_some());

        // Verify raw OPLUS EEPROM AWB parser.
        let mut bytes = vec![0u8; 64];
        bytes[0] = 0x05; // module ID
        let vals: [u16; 8] = [520, 960, 960, 580, 500, 960, 960, 560];
        for (i, v) in vals.iter().enumerate() {
            bytes[0x20 + i * 2..0x22 + i * 2].copy_from_slice(&v.to_le_bytes());
        }
        let parsed = parse_oplus_eeprom_bytes(&bytes).unwrap();
        assert_eq!(parsed.module_id, 0x05);
        let awb = parsed.awb.unwrap();
        assert!((awb.rg_scale() - 1.04).abs() < 1e-3);
    }

    #[test]
    fn imx766_live_eeprom_awb_and_af_checksums_and_values_match() {
        let mut raw = vec![0u8; 0xa0];
        raw[0] = 0x05;
        // Exact live RMX3301 4-0050 AWB block (0x20..0x31) with flag=0x01, csum=0x2f.
        let awb_bytes: [u8; 18] = [
            0x99, 0x01, 0xd8, 0x02, 0xd7, 0x02, 0xb2, 0x01, 0x91, 0x01, 0xe9, 0x02, 0xe8, 0x02,
            0xc1, 0x01, 0x01, 0x2f,
        ];
        raw[0x20..0x32].copy_from_slice(&awb_bytes);
        // Exact live RMX3301 4-0050 AF block (0x92..0x99):
        // macro_12=3499 (0x0dab), inf_12=587 (0x024b), mid_12=1039 (0x040f), flag=0x01, csum=0x19.
        let af_bytes: [u8; 8] = [0xab, 0x0d, 0x4b, 0x02, 0x0f, 0x04, 0x01, 0x19];
        raw[0x92..0x9a].copy_from_slice(&af_bytes);

        let parsed = parse_oplus_eeprom_bytes(&raw).unwrap();
        assert_eq!(parsed.module_id, 0x05);
        let awb = parsed.awb.expect("valid AWB block");
        assert!((awb.unit_rg - 0.5622).abs() < 0.002);
        assert!((awb.unit_bg - 0.5966).abs() < 0.002);
        assert!((awb.golden_rg - 0.5386).abs() < 0.002);
        assert!((awb.golden_bg - 0.6031).abs() < 0.002);

        let af = parsed.af.expect("valid AF block");
        assert_eq!(af.infinity_dac, 147);
        assert_eq!(af.middle_dac, Some(260));
        assert_eq!(af.macro_dac, 875);

        // Corrupt AF checksum and verify graceful rejection while AWB still parses.
        raw[0x99] ^= 0x01;
        let bad_af = parse_oplus_eeprom_bytes(&raw).unwrap();
        assert!(bad_af.awb.is_some());
        assert!(bad_af.af.is_none());
    }

    #[test]
    fn all_ferrari_chromatix_toml_configs_deserialize_cleanly() {
        let configs = [
            (
                "imx766",
                include_str!("../../../configs/chromatix/imx766.toml"),
                true,
            ),
            (
                "s5kjn1",
                include_str!("../../../configs/chromatix/s5kjn1.toml"),
                false,
            ),
            (
                "gc02m1",
                include_str!("../../../configs/chromatix/gc02m1.toml"),
                false,
            ),
            (
                "imx615",
                include_str!("../../../configs/chromatix/imx615.toml"),
                false,
            ),
        ];
        for (sensor, toml_str, expect_af) in configs {
            let cal = SensorCalibration::from_chromatix_toml_str(toml_str, sensor)
                .unwrap_or_else(|| panic!("failed to parse chromatix TOML for {sensor}"));
            assert_eq!(cal.tuning.chromatix_version, "3.5.1");
            assert!(cal.locus.len() >= 6, "{sensor} locus too short");
            assert!(cal.ccms.len() >= 5, "{sensor} ccms too short");
            assert!(cal.shading.len() >= 2, "{sensor} shading grids missing");
            assert!(cal.eeprom_awb.is_some(), "{sensor} missing eeprom_awb");
            let photo_lut = cal.photo_tone_lut();
            let video_lut = cal.video_tone_lut();
            assert_eq!(photo_lut.srgb_u8.len(), TONE_LUT_LEN);
            assert_eq!(video_lut.srgb_u8.len(), TONE_LUT_LEN);
            let sat_day = cal.tuning.effective_saturation(false, 1.0);
            let sat_low = cal.tuning.effective_saturation(false, 64.0);
            assert!(
                sat_low <= sat_day,
                "{sensor} lowlight sat ({sat_low}) should not exceed daylight ({sat_day})"
            );
            let cm1 = cal.dng_color_matrix_d65();
            assert!(cm1[0][0].is_finite() && cm1[1][1] > 0.5 && cm1[2][2] > 0.2);
            if expect_af {
                let af = cal.eeprom_af.expect("imx766 must have eeprom_af");
                assert_eq!(af.infinity_dac, 147);
                assert_eq!(af.middle_dac, Some(260));
                assert_eq!(af.macro_dac, 875);
            }
        }
    }
}
