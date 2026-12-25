use crate::types::{BayerOrder, CameraRole, StreamIntent, VideoCodec};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ProfileError {
    #[error("failed to read profile file: {0}")]
    Io(#[from] std::io::Error),
    #[error("failed to parse profile TOML: {0}")]
    Toml(#[from] toml::de::Error),
    #[error("invalid profile: {0}")]
    Validation(String),
}

/// SMIA rational analogue gain model: `gain = (m0 * code + c0) / (m1 * code + c1)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AnalogueGainModel {
    pub m0: i32,
    pub c0: i32,
    pub m1: i32,
    pub c1: i32,
    pub max_gain: f32,
}

impl AnalogueGainModel {
    /// Converts a sensor V4L2 `ANALOGUE_GAIN` register code into linear gain.
    pub fn code_to_gain(&self, code: i32) -> f32 {
        let num = (self.m0 as f64) * (code as f64) + (self.c0 as f64);
        let den = (self.m1 as f64) * (code as f64) + (self.c1 as f64);
        if den <= 0.0 || num <= 0.0 {
            return 1.0;
        }
        (num / den).clamp(1.0, self.max_gain as f64) as f32
    }

    /// Converts a desired linear gain into the closest sensor V4L2 register code.
    pub fn gain_to_code(&self, gain: f32) -> i32 {
        let g = (gain as f64).clamp(1.0, self.max_gain as f64);
        let num = (self.c0 as f64) - g * (self.c1 as f64);
        let den = g * (self.m1 as f64) - (self.m0 as f64);
        if den.abs() < 1e-9 {
            return 0;
        }
        (num / den).round() as i32
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FocusProfile {
    pub min_position: u32,
    pub max_position: u32,
    pub default_position: u32,
    pub coarse_step: u32,
    pub fine_step: u32,
    pub settle_frames: u32,
}

fn default_calib_w() -> f32 {
    4080.0
}
fn default_calib_h() -> f32 {
    3060.0
}
fn default_fx() -> f32 {
    1781.4187
}
fn default_fy() -> f32 {
    1784.5037
}
fn default_cx() -> f32 {
    2050.3755
}
fn default_cy() -> f32 {
    1529.3635
}
fn default_rect_focal() -> f32 {
    1420.0
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DistortionModel {
    pub model: String,
    pub fov_deg: f32,
    #[serde(default = "default_calib_w")]
    pub calib_width: f32,
    #[serde(default = "default_calib_h")]
    pub calib_height: f32,
    #[serde(default = "default_fx")]
    pub fx: f32,
    #[serde(default = "default_fy")]
    pub fy: f32,
    #[serde(default = "default_cx")]
    pub cx: f32,
    #[serde(default = "default_cy")]
    pub cy: f32,
    #[serde(default = "default_rect_focal")]
    pub rectilinear_focal_px: f32,
    pub k1: f32,
    pub k2: f32,
    pub k3: f32,
    pub k4: f32,
    /// Optional factory per-radius distortion scale LUT (`theta_d / theta`) sampled
    /// uniformly across `theta in [0 .. fov_deg/2]` (derived from `distortionParams.bin`).
    #[serde(default)]
    pub radial_lut: Vec<f32>,
}

impl DistortionModel {
    /// Evaluates distorted incidence angle `theta_d` from rectilinear incidence
    /// angle `theta` (radians) using either the per-radius calibrated LUT when
    /// present or the full 4-term Kannala-Brandt odd polynomial `k1..k4`.
    #[inline]
    pub fn map_theta(&self, theta: f32) -> f32 {
        if !self.radial_lut.is_empty() {
            let max_theta = (self.fov_deg.clamp(40.0, 175.0) * 0.5).to_radians();
            let u = (theta / max_theta.max(1e-4)).clamp(0.0, 1.0);
            let n = self.radial_lut.len();
            if n == 1 {
                return theta * self.radial_lut[0];
            }
            let pos = u * (n - 1) as f32;
            let idx = (pos.floor() as usize).min(n - 2);
            let frac = pos - idx as f32;
            let scale =
                self.radial_lut[idx] + (self.radial_lut[idx + 1] - self.radial_lut[idx]) * frac;
            return theta * scale;
        }
        let t2 = theta * theta;
        let t4 = t2 * t2;
        let t6 = t4 * t2;
        let t8 = t4 * t4;
        theta * (1.0 + self.k1 * t2 + self.k2 * t4 + self.k3 * t6 + self.k4 * t8)
    }
}

/// One declarative sensor readout mode (e.g. 4:3 Photo 30fps, 16:9 4K60 Video,
/// 1080p60/120 high-speed, or 50MP full-res) used to negotiate distinct Photo vs.
/// Video pipelines on Linux V4L2 subdevs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SensorModeProfile {
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    #[serde(default)]
    pub is_video: bool,
    #[serde(default)]
    pub supports_pdaf: bool,
    #[serde(default)]
    pub is_quad_bayer: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CameraProfile {
    pub id: String,
    pub label: String,
    pub role: CameraRole,
    pub sensor_entity: String,
    pub csiphy_entity: Option<String>,
    pub vcm_entity: Option<String>,
    #[serde(default)]
    pub ois_entity: Option<String>,
    #[serde(default)]
    pub eeprom_sysfs_path: Option<String>,
    pub facing: String,
    pub rotation_ccw: u32,
    #[serde(default)]
    pub mirror_preview: bool,
    pub bayer_order: BayerOrder,
    pub bit_depth: u8,
    pub black_level: u16,
    pub white_level: u16,
    pub default_width: u32,
    pub default_height: u32,
    pub hires_width: Option<u32>,
    pub hires_height: Option<u32>,
    pub max_fps: u32,
    pub focal_length_mm: f32,
    pub equiv_35mm_mm: f32,
    pub aperture_f: f32,
    #[serde(default)]
    pub supports_2x_crop: bool,
    #[serde(default)]
    pub supports_fisheye_150: bool,
    #[serde(default)]
    pub auto_torch_on_enter: bool,
    #[serde(default)]
    pub modes: Vec<SensorModeProfile>,
    pub analogue_gain: AnalogueGainModel,
    pub focus: Option<FocusProfile>,
    pub distortion: Option<DistortionModel>,
}

impl CameraProfile {
    /// Clockwise rotation in degrees needed to bring a sensor frame upright,
    /// matching Linux `V4L2_CID_CAMERA_SENSOR_ROTATION` (CCW convention).
    pub const fn upright_rotation_cw(&self) -> u32 {
        (360 - (self.rotation_ccw % 360)) % 360
    }

    /// Returns true if the active sensor dimensions `(width, height)` correspond to
    /// an un-remosaiced 4-cell Quad-Bayer / Tetracell mode (e.g. S5KJN1 50MP 8160x6144).
    pub fn is_quad_bayer_mode(&self, width: u32, height: u32) -> bool {
        self.modes
            .iter()
            .any(|m| m.is_quad_bayer && m.width == width && m.height == height)
    }

    /// Selects the preferred `(width, height, fps)` sensor readout mode for a
    /// `StreamIntent`, keeping Photo, HiRes, and Video pipelines distinct while
    /// falling back cleanly to `default_width x default_height` when no dedicated
    /// mode is declared.
    pub fn preferred_mode_for_intent(&self, intent: StreamIntent) -> (u32, u32, u32) {
        match intent {
            StreamIntent::HiRes => {
                if let (Some(w), Some(h)) = (self.hires_width, self.hires_height) {
                    if let Some(m) = self.modes.iter().find(|m| m.width == w && m.height == h) {
                        return (m.width, m.height, m.fps);
                    }
                    return (w, h, 15.min(self.max_fps.max(10)));
                }
                if let Some(m) = self
                    .modes
                    .iter()
                    .max_by_key(|m| (m.width as u64) * (m.height as u64))
                {
                    return (m.width, m.height, m.fps);
                }
                (self.default_width, self.default_height, self.max_fps)
            }
            StreamIntent::Video {
                target_width,
                target_height,
                target_fps,
            } => {
                let req_long = target_width.max(target_height);
                let req_short = target_width.min(target_height);
                // Prefer a dedicated video mode meeting both resolution and FPS with minimal readout cost.
                // Reserve high-speed (>60fps, e.g. 4x4-binned 1920x1088@240) modes for slow-motion
                // (>60fps) requests so standard 30/60fps video uses superior 2x2-binned 4K60 readout.
                let best_video = self
                    .modes
                    .iter()
                    .filter(|m| {
                        let ml = m.width.max(m.height);
                        let ms = m.width.min(m.height);
                        let high_speed_ok = target_fps > 60 || m.fps <= 60;
                        m.is_video
                            && high_speed_ok
                            && ml >= req_long
                            && ms >= req_short
                            && m.fps >= target_fps
                    })
                    .min_by_key(|m| (m.width as u64) * (m.height as u64));
                if let Some(m) = best_video {
                    return (m.width, m.height, target_fps.min(m.fps));
                }
                // Next, prefer any mode hitting target_fps (e.g. high-fps 1080p/2K binned mode).
                let best_fps = self
                    .modes
                    .iter()
                    .filter(|m| m.fps >= target_fps)
                    .min_by_key(|m| {
                        let ml = m.width.max(m.height);
                        let under = if ml >= req_long { 0u64 } else { 1u64 };
                        (under, (m.width as u64) * (m.height as u64))
                    });
                if let Some(m) = best_fps {
                    return (m.width, m.height, target_fps.min(m.fps));
                }
                // Next, any dedicated video mode (e.g. 16:9 30fps crop).
                if let Some(m) = self
                    .modes
                    .iter()
                    .filter(|m| m.is_video)
                    .min_by_key(|m| (m.width as u64) * (m.height as u64))
                {
                    return (m.width, m.height, target_fps.min(m.fps));
                }
                (
                    self.default_width,
                    self.default_height,
                    target_fps.min(self.max_fps.max(30)),
                )
            }
            StreamIntent::Photo | StreamIntent::Photo2xCrop => {
                if let Some(m) = self.modes.iter().find(|m| {
                    !m.is_video && m.width == self.default_width && m.height == self.default_height
                }) {
                    return (m.width, m.height, m.fps);
                }
                (self.default_width, self.default_height, self.max_fps)
            }
        }
    }

    /// Returns the safe maximum analogue gain for the requested `StreamIntent`.
    /// On IMX766 (`supports_2x_crop`), 1x binned modes reach 64x (code 1008) while
    /// full-res / 2x remosaic center-crop modes cap at 16x (code 960).
    pub fn max_analogue_gain_for_intent(&self, intent: StreamIntent) -> f32 {
        if self.supports_2x_crop
            && matches!(intent, StreamIntent::Photo2xCrop | StreamIntent::HiRes)
        {
            self.analogue_gain.max_gain.min(16.0)
        } else {
            self.analogue_gain.max_gain
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DeviceMeta {
    pub name: String,
    pub codename: String,
    pub compatible: String,
    pub preferred_backend: String,
    pub media_device_driver: Option<String>,
    #[serde(default)]
    pub require_full_link_reset: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FlashProfile {
    pub led_sysfs_path: String,
    #[serde(default)]
    pub microscope_led_sysfs_path: Option<String>,
    pub max_torch_ma: u32,
    pub max_flash_ma: u32,
    pub max_flash_timeout_ms: u32,
    pub microscope_torch_ratio: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VideoHwProfile {
    pub v4l2_encoder_name: String,
    pub nv12_width_align: u32,
    pub nv12_height_align: u32,
    pub max_bitrate_bps: u32,
    pub supported_codecs: Vec<VideoCodec>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DeviceProfile {
    pub device: DeviceMeta,
    pub flash: Option<FlashProfile>,
    pub video: Option<VideoHwProfile>,
    pub cameras: Vec<CameraProfile>,
}

impl DeviceProfile {
    pub fn from_toml_str(text: &str) -> Result<Self, ProfileError> {
        let profile: Self = toml::from_str(text)?;
        profile.validate()?;
        Ok(profile)
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self, ProfileError> {
        let text = fs::read_to_string(path)?;
        Self::from_toml_str(&text)
    }

    pub fn camera_by_role(&self, role: CameraRole) -> Option<&CameraProfile> {
        self.cameras.iter().find(|c| c.role == role)
    }

    pub fn validate(&self) -> Result<(), ProfileError> {
        if self.cameras.is_empty() {
            return Err(ProfileError::Validation(
                "profile must declare at least one camera".into(),
            ));
        }
        for cam in &self.cameras {
            if cam.default_width == 0
                || !cam.default_width.is_multiple_of(4)
                || cam.default_height == 0
            {
                return Err(ProfileError::Validation(format!(
                    "camera '{}' has invalid dimensions {}x{}",
                    cam.id, cam.default_width, cam.default_height
                )));
            }
            if cam.white_level <= cam.black_level {
                return Err(ProfileError::Validation(format!(
                    "camera '{}' white_level ({}) must exceed black_level ({})",
                    cam.id, cam.white_level, cam.black_level
                )));
            }
            if !cam.rotation_ccw.is_multiple_of(90) {
                return Err(ProfileError::Validation(format!(
                    "camera '{}' rotation_ccw ({}) must be a multiple of 90",
                    cam.id, cam.rotation_ccw
                )));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_ferrari_four_camera_profile_and_smia_gains() {
        let toml_text = include_str!("../../../configs/profiles/realme-gt2-pro-ferrari.toml");
        let profile = DeviceProfile::from_toml_str(toml_text).unwrap();
        assert_eq!(profile.device.codename, "ferrari");
        assert_eq!(profile.cameras.len(), 4);

        let main = profile.camera_by_role(CameraRole::RearMain).unwrap();
        assert_eq!(main.sensor_entity, "imx766");
        assert_eq!(main.upright_rotation_cw(), 90);
        // Sony 1024/(1024-c): code=512 -> 2.0x, code=960 -> 16.0x, code=1008 -> 64.0x
        assert!((main.analogue_gain.code_to_gain(512) - 2.0).abs() < 1e-4);
        assert!((main.analogue_gain.code_to_gain(960) - 16.0).abs() < 1e-4);
        assert!((main.analogue_gain.code_to_gain(1008) - 64.0).abs() < 1e-4);
        assert_eq!(main.analogue_gain.gain_to_code(2.0), 512);
        assert_eq!(main.max_analogue_gain_for_intent(StreamIntent::Photo), 64.0);
        assert_eq!(
            main.max_analogue_gain_for_intent(StreamIntent::Photo2xCrop),
            16.0
        );
        assert_eq!(profile.video.as_ref().unwrap().max_bitrate_bps, 245_000_000);

        let uw = profile.camera_by_role(CameraRole::RearUltrawide).unwrap();
        assert_eq!(uw.bayer_order, BayerOrder::Grbg);
        assert!(uw.supports_fisheye_150);
        assert!((uw.analogue_gain.code_to_gain(4) - 4.0).abs() < 1e-4);

        let micro = profile.camera_by_role(CameraRole::RearMicroscope).unwrap();
        assert!(micro.auto_torch_on_enter);
        assert!((micro.analogue_gain.code_to_gain(2048) - 2.0).abs() < 1e-4);

        let front = profile.camera_by_role(CameraRole::Front).unwrap();
        assert_eq!(front.upright_rotation_cw(), 270);
        assert!(front.mirror_preview);

        // Distinct Photo vs. Video vs. HiRes mode selection (Stage 5 kernel modes).
        assert_eq!(
            main.preferred_mode_for_intent(StreamIntent::Photo),
            (4096, 3072, 30)
        );
        assert_eq!(
            main.preferred_mode_for_intent(StreamIntent::Video {
                target_width: 1920,
                target_height: 1080,
                target_fps: 60,
            }),
            (4096, 2304, 60)
        );
        assert_eq!(
            main.preferred_mode_for_intent(StreamIntent::Video {
                target_width: 1920,
                target_height: 1080,
                target_fps: 120,
            }),
            (1920, 1088, 120)
        );
        assert_eq!(
            main.preferred_mode_for_intent(StreamIntent::Video {
                target_width: 3840,
                target_height: 2160,
                target_fps: 60,
            }),
            (4096, 2304, 60)
        );
        assert_eq!(
            main.preferred_mode_for_intent(StreamIntent::Photo2xCrop),
            (4096, 3072, 30)
        );
        assert_eq!(
            main.preferred_mode_for_intent(StreamIntent::HiRes),
            (8192, 6144, 24)
        );
        assert_eq!(
            front.preferred_mode_for_intent(StreamIntent::HiRes),
            (6560, 4928, 15)
        );
        assert!(front.is_quad_bayer_mode(6560, 4928));
        assert!(!front.is_quad_bayer_mode(3280, 2464));
        assert_eq!(
            uw.preferred_mode_for_intent(StreamIntent::Photo),
            (4080, 3072, 30)
        );
        assert_eq!(
            uw.preferred_mode_for_intent(StreamIntent::Video {
                target_width: 3840,
                target_height: 2160,
                target_fps: 60,
            }),
            (3840, 2160, 60)
        );
        assert_eq!(
            uw.preferred_mode_for_intent(StreamIntent::HiRes),
            (8160, 6144, 10)
        );
        assert!(uw.is_quad_bayer_mode(8160, 6144));
        assert!(!uw.is_quad_bayer_mode(4080, 3072));
        let dist = uw.distortion.as_ref().expect("ultrawide distortion model");
        assert!(dist.radial_lut.len() >= 17);
        assert!((dist.map_theta(0.0) - 0.0).abs() < 1e-6);
        let th_mid = dist.map_theta(0.6);
        let th_edge = dist.map_theta(1.1);
        assert!(th_mid > 0.5 && th_edge > th_mid);
    }
}
