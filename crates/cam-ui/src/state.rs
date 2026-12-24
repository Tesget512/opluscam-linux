use cam_core::{
    CameraMode, CameraRole, DeviceProfile, FlashMode, FocalPreset, ProControls, VideoCodec,
    VideoProfile,
};

/// Normalized `(x, y)` tap-to-focus coordinate in `[0.0, 1.0]^2`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FocusPoint {
    pub x: f32,
    pub y: f32,
}

/// Complete reactive UI state for `com.opluscam.linux`, decoupled from GTK widgets
/// so every focal-length switch, mode transition, and Pro control is unit-testable.
#[derive(Clone, Debug)]
pub struct CameraUiState {
    pub mode: CameraMode,
    pub focal: FocalPreset,
    pub flash: FlashMode,
    pub hdr_enabled: bool,
    pub active_lut: Option<String>,
    pub pro: ProControls,
    pub video_profile: VideoProfile,
    pub recording: bool,
    pub focus_point: Option<FocusPoint>,
    pub available_focals: Vec<FocalPreset>,
}

impl CameraUiState {
    pub fn from_profile(profile: &DeviceProfile) -> Self {
        let mut focals = Vec::new();
        if let Some(uw) = profile.camera_by_role(CameraRole::RearUltrawide) {
            focals.push(FocalPreset::Ultrawide06x);
            if uw.supports_fisheye_150 {
                focals.push(FocalPreset::Fisheye150);
            }
        }
        if let Some(main) = profile.camera_by_role(CameraRole::RearMain) {
            focals.push(FocalPreset::Wide1x);
            if main.supports_2x_crop {
                focals.push(FocalPreset::Crop2x);
            }
        }
        if profile.camera_by_role(CameraRole::RearMicroscope).is_some() {
            focals.push(FocalPreset::Microscope20x);
            focals.push(FocalPreset::Microscope40x);
        }
        if profile.camera_by_role(CameraRole::Front).is_some() {
            focals.push(FocalPreset::Front1x);
        }

        let default_focal = if focals.contains(&FocalPreset::Wide1x) {
            FocalPreset::Wide1x
        } else {
            focals.first().copied().unwrap_or(FocalPreset::Wide1x)
        };

        Self {
            mode: CameraMode::Photo,
            focal: default_focal,
            flash: FlashMode::Off,
            hdr_enabled: true,
            active_lut: None,
            pro: ProControls::default(),
            video_profile: VideoProfile::fhd_1080_30(VideoCodec::H264),
            recording: false,
            focus_point: None,
            available_focals: focals,
        }
    }

    /// Switches camera mode and synchronizes default focal preset & torch state
    /// (e.g. entering Microscope selects `20x` and enables close-range torch).
    pub fn set_mode(&mut self, mode: CameraMode) {
        self.mode = mode;
        match mode {
            CameraMode::Microscope => {
                if self.available_focals.contains(&FocalPreset::Microscope20x) {
                    self.focal = FocalPreset::Microscope20x;
                    self.flash = FlashMode::Torch;
                }
            }
            CameraMode::Fisheye150 => {
                if self.available_focals.contains(&FocalPreset::Fisheye150) {
                    self.focal = FocalPreset::Fisheye150;
                }
            }
            _ => {
                if matches!(
                    self.focal,
                    FocalPreset::Microscope20x | FocalPreset::Microscope40x
                ) {
                    self.focal = FocalPreset::Wide1x;
                    if self.flash == FlashMode::Torch {
                        self.flash = FlashMode::Off;
                    }
                }
            }
        }
    }

    pub fn set_focal(&mut self, focal: FocalPreset) -> bool {
        if !self.available_focals.contains(&focal) {
            return false;
        }
        self.focal = focal;
        if matches!(
            focal,
            FocalPreset::Microscope20x | FocalPreset::Microscope40x
        ) {
            self.flash = FlashMode::Torch;
        }
        true
    }

    pub fn toggle_front_rear(&mut self) {
        if self.focal == FocalPreset::Front1x {
            let _ = self.set_focal(FocalPreset::Wide1x);
        } else {
            let _ = self.set_focal(FocalPreset::Front1x);
        }
    }

    pub fn set_tap_focus(&mut self, x: f32, y: f32) {
        self.focus_point = Some(FocusPoint {
            x: x.clamp(0.0, 1.0),
            y: y.clamp(0.0, 1.0),
        });
        self.pro.manual_focus_pos = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ferrari_ui_state_exposes_all_oem_focal_presets_and_microscope_torch() {
        let toml_text = include_str!("../../../configs/profiles/realme-gt2-pro-ferrari.toml");
        let profile = DeviceProfile::from_toml_str(toml_text).unwrap();
        let mut ui = CameraUiState::from_profile(&profile);

        assert_eq!(ui.focal, FocalPreset::Wide1x);
        assert!(ui.available_focals.contains(&FocalPreset::Ultrawide06x));
        assert!(ui.available_focals.contains(&FocalPreset::Fisheye150));
        assert!(ui.available_focals.contains(&FocalPreset::Crop2x));
        assert!(ui.available_focals.contains(&FocalPreset::Microscope20x));
        assert!(ui.available_focals.contains(&FocalPreset::Front1x));

        ui.set_mode(CameraMode::Microscope);
        assert_eq!(ui.focal, FocalPreset::Microscope20x);
        assert_eq!(ui.flash, FlashMode::Torch);

        ui.set_mode(CameraMode::Photo);
        assert_eq!(ui.focal, FocalPreset::Wide1x);
        assert_eq!(ui.flash, FlashMode::Off);
    }
}
