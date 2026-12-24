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
use std::path::Path;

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

/// Complete color & optical calibration for one physical camera sensor.
#[derive(Clone, Debug)]
pub struct SensorCalibration {
    pub locus: Vec<LocusPoint>,
    pub ccms: Vec<CcmEntry>,
    pub shading: Vec<ShadingTable>,
}

#[derive(Debug, Default, Deserialize)]
struct BraunCalibrationToml {
    #[serde(default)]
    locus: Vec<LocusPoint>,
    #[serde(default)]
    ccm: Vec<CcmEntry>,
    #[serde(default)]
    shading: Vec<BraunShadingToml>,
}

#[derive(Debug, Deserialize)]
struct BraunShadingToml {
    ct: f32,
    red: Vec<f32>,
    green: Vec<f32>,
    blue: Vec<f32>,
}

impl SensorCalibration {
    /// Loads calibration from `/etc/opluscam`, `/etc/braun`, or kernel module tail,
    /// falling back to realistic physical defaults for `sensor_entity`.
    pub fn load_or_default(sensor_entity: &str) -> Self {
        let short = sensor_entity
            .split_whitespace()
            .next()
            .unwrap_or(sensor_entity)
            .to_ascii_lowercase();
        let candidates = [
            format!("/etc/opluscam/{short}.toml"),
            format!("/etc/braun/{short}.toml"),
            std::fs::read_to_string("/proc/sys/kernel/osrelease")
                .map(|r| format!("/usr/lib/modules/{}/braun/{short}.toml", r.trim()))
                .unwrap_or_default(),
        ];
        for path in &candidates {
            if path.is_empty() {
                continue;
            }
            if let Some(cal) = Self::try_load_braun_toml(Path::new(path)) {
                return cal;
            }
        }
        Self::default_for_sensor(&short)
    }

    fn try_load_braun_toml(path: &Path) -> Option<Self> {
        let text = std::fs::read_to_string(path).ok()?;
        let parsed: BraunCalibrationToml = toml::from_str(&text).ok()?;
        if parsed.ccm.is_empty() && parsed.locus.is_empty() && parsed.shading.is_empty() {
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
        let mut fallback = Self::default_for_sensor("imx766");
        if parsed.locus.len() >= 2 {
            fallback.locus = parsed.locus;
        }
        if !parsed.ccm.is_empty() {
            fallback.ccms = parsed.ccm;
        }
        if !shading.is_empty() {
            fallback.shading = shading;
        }
        Some(fallback)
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

/// Smartphone photographic 14-point filmic S-curve (photo vibrant / video Rec.709).
/// Lifts indoor shadows cleanly, preserves crisp midtone punch, and smoothly rolls off
/// HDR highlights up to `TONE_RANGE = 4.0`.
const PHOTO_TONE_POINTS: [(f32, f32); 14] = [
    (0.0025, 0.0010),
    (0.008, 0.0032),
    (0.020, 0.0110),
    (0.045, 0.0320),
    (0.080, 0.0680),
    (0.130, 0.1250),
    (0.200, 0.2050),
    (0.300, 0.3050),
    (0.450, 0.4350),
    (0.680, 0.5900),
    (1.000, 0.7450),
    (1.500, 0.8650),
    (2.300, 0.9450),
    (TONE_RANGE, 1.0),
];

const VIDEO_TONE_POINTS: [(f32, f32); 14] = [
    (0.003, 0.0010),
    (0.010, 0.0030),
    (0.022, 0.0095),
    (0.045, 0.0260),
    (0.080, 0.0580),
    (0.130, 0.1120),
    (0.200, 0.1900),
    (0.320, 0.3050),
    (0.480, 0.4400),
    (0.720, 0.5950),
    (1.050, 0.7450),
    (1.550, 0.8600),
    (2.400, 0.9450),
    (TONE_RANGE, 1.0),
];

fn eval_monotone_cubic(points_in: &[(f32, f32); 14], light: f32) -> f32 {
    let (first_l, first_s) = points_in[0];
    if light <= first_l {
        return (light * first_s / first_l).max(0.0);
    }
    let pts = points_in.map(|(l, s)| (l.ln(), s.ln()));
    let slopes: Vec<f32> = pts
        .windows(2)
        .map(|p| (p[1].1 - p[0].1) / (p[1].0 - p[0].0))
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
    let h = x1 - x0;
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
    pub fn photo() -> Self {
        Self::from_points(&PHOTO_TONE_POINTS)
    }

    pub fn video() -> Self {
        Self::from_points(&VIDEO_TONE_POINTS)
    }

    fn from_points(pts: &[(f32, f32); 14]) -> Self {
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
        for pair in photo.srgb_u8.windows(2) {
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
}
