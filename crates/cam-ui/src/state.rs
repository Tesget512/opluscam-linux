use cam_core::{
    AspectRatio, CameraMode, CameraRole, ColorFilter, DeviceProfile, FlashMode, FocalPreset,
    GridStyle, ProControls, VideoCodec, VideoProfile,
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
    pub continuous_zoom: f32,
    pub flash: FlashMode,
    pub hdr_enabled: bool,
    pub ai_scene: bool,
    pub eis_enabled: bool,
    pub audio_enabled: bool,
    pub aspect: AspectRatio,
    pub filter: ColorFilter,
    pub grid: GridStyle,
    pub timer_sec: u32,
    pub mirror_front: bool,
    pub show_debug_hud: bool,
    pub ae_af_locked: bool,
    /// Microscope sub-mode: when true in `Microscope`, shutter records 720p30 video.
    pub microscope_video: bool,
    /// Microscope LED torch brightness ratio (`0.0`, `0.15`, `0.35`, `0.65`).
    pub microscope_torch_ratio: f32,
    /// Time-lapse capture interval in milliseconds (`500`, `1000`, `2000`).
    pub timelapse_interval_ms: u64,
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
                focals.push(FocalPreset::Zoom5x);
            }
            if main.focus.is_some() {
                focals.push(FocalPreset::Macro1x);
                focals.push(FocalPreset::Macro2x);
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
        let micro_ratio = profile
            .flash
            .as_ref()
            .map_or(0.55, |f| f.microscope_torch_ratio);

        Self {
            mode: CameraMode::Photo,
            focal: default_focal,
            continuous_zoom: 1.0,
            flash: FlashMode::Off,
            hdr_enabled: true,
            ai_scene: false,
            eis_enabled: true,
            audio_enabled: true,
            aspect: AspectRatio::Ratio4x3,
            filter: ColorFilter::Original,
            grid: GridStyle::Off,
            timer_sec: 0,
            mirror_front: true,
            show_debug_hud: false,
            ae_af_locked: false,
            microscope_video: false,
            microscope_torch_ratio: micro_ratio,
            timelapse_interval_ms: 1000,
            active_lut: None,
            pro: ProControls::default(),
            video_profile: VideoProfile::fhd_1080_30(VideoCodec::Hevc),
            recording: false,
            focus_point: None,
            available_focals: focals,
        }
    }

    /// Active digital zoom factor applied in the GPU-ISP shader.
    pub fn effective_digital_zoom(&self) -> f32 {
        self.continuous_zoom.max(1.0)
    }

    /// Displayed equivalent zoom ratio relative to `1.0x` main wide lens
    /// (`0.6x..0.99x` on ultrawide, `1.0x..20.0x` in photo, `1.0x..10.0x` in video).
    pub fn display_zoom_factor(&self) -> f32 {
        match self.focal {
            FocalPreset::Ultrawide06x => (0.6 * self.effective_digital_zoom()).clamp(0.6, 0.99),
            _ => self.effective_digital_zoom(),
        }
    }

    /// Stock RMX3301 maximum display zoom ratio for the active lens & mode:
    /// `20.0x` rear photo, `10.0x` rear video, `2.0x` front, `2.5x` microscope (40x).
    pub fn max_display_zoom(&self) -> f32 {
        if self.focal == FocalPreset::Front1x {
            2.0
        } else if matches!(
            self.focal,
            FocalPreset::Microscope20x | FocalPreset::Microscope40x
        ) {
            2.5
        } else if self.is_video_shutter() {
            10.0
        } else {
            20.0
        }
    }

    /// Active color filter combining explicit filter selection and AI/mode defaults.
    pub fn effective_color_filter(&self) -> ColorFilter {
        if self.filter != ColorFilter::Original {
            return self.filter;
        }
        match self.mode {
            CameraMode::Street => ColorFilter::StreetFilm,
            CameraMode::Portrait => ColorFilter::PortraitSoft,
            _ if self.ai_scene => ColorFilter::AiVivid,
            _ => ColorFilter::Original,
        }
    }

    /// Whether the shutter button currently triggers video recording.
    pub fn is_video_shutter(&self) -> bool {
        self.mode.is_video_mode() || (self.mode == CameraMode::Microscope && self.microscope_video)
    }

    /// Effective viewfinder & capture framing aspect ratio for the active mode.
    /// Photo-family modes honor user-selected `aspect` (4:3 default), whereas
    /// Video / Timelapse lock to 16:9 and Movie locks to 21:9 — matching stock OplusCamera.
    pub fn effective_aspect(&self) -> AspectRatio {
        match self.mode {
            CameraMode::Video | CameraMode::Timelapse => AspectRatio::Ratio16x9,
            CameraMode::Movie => AspectRatio::Ratio21x9,
            CameraMode::Microscope if self.microscope_video => AspectRatio::Ratio16x9,
            CameraMode::Microscope | CameraMode::HiRes | CameraMode::FisheyeCircle => {
                AspectRatio::Ratio4x3
            }
            _ => self.aspect,
        }
    }

    /// Switches camera mode and synchronizes default focal preset, aspect ratio,
    /// and torch state to match RMX3301 stock Realme UI Camera behavior.
    pub fn set_mode(&mut self, mode: CameraMode) {
        self.mode = mode;
        self.ae_af_locked = false;
        match mode {
            CameraMode::Microscope => {
                if self.available_focals.contains(&FocalPreset::Microscope20x) {
                    self.focal = FocalPreset::Microscope20x;
                    self.continuous_zoom = 1.0;
                    if self.microscope_torch_ratio <= 0.01 {
                        self.microscope_torch_ratio = 0.55;
                    }
                    self.flash = FlashMode::Torch;
                }
            }
            CameraMode::Macro => {
                if self.available_focals.contains(&FocalPreset::Macro1x) {
                    self.focal = FocalPreset::Macro1x;
                    self.continuous_zoom = 1.0;
                }
                if self.flash == FlashMode::Torch {
                    self.flash = FlashMode::Off;
                }
            }
            CameraMode::Fisheye150 | CameraMode::FisheyeCircle => {
                if self.available_focals.contains(&FocalPreset::Fisheye150) {
                    self.focal = FocalPreset::Fisheye150;
                    self.continuous_zoom = 1.0;
                }
                if self.flash == FlashMode::Torch {
                    self.flash = FlashMode::Off;
                }
            }
            CameraMode::Movie => {
                self.video_profile = VideoProfile::cinema_21x9_24(self.video_profile.codec);
                self.leave_specialized_lens();
            }
            CameraMode::Video | CameraMode::Timelapse => {
                if self.video_profile.width == 2560 {
                    self.video_profile = VideoProfile::fhd_1080_30(self.video_profile.codec);
                }
                self.leave_specialized_lens();
            }
            CameraMode::Portrait => {
                if !matches!(
                    self.focal,
                    FocalPreset::Wide1x | FocalPreset::Crop2x | FocalPreset::Front1x
                ) {
                    self.focal = FocalPreset::Wide1x;
                    self.continuous_zoom = 1.0;
                }
                if self.flash == FlashMode::Torch {
                    self.flash = FlashMode::Off;
                }
            }
            CameraMode::HiRes => {
                // Allow 50MP RearMain (1x), 50MP RearUltrawide (0.6x), and 32MP Front (IMX615).
                if !matches!(
                    self.focal,
                    FocalPreset::Wide1x | FocalPreset::Ultrawide06x | FocalPreset::Front1x
                ) {
                    self.focal = FocalPreset::Wide1x;
                }
                self.continuous_zoom = 1.0;
                if self.flash == FlashMode::Torch {
                    self.flash = FlashMode::Off;
                }
            }
            _ => {
                self.leave_specialized_lens();
            }
        }
    }

    fn leave_specialized_lens(&mut self) {
        if matches!(
            self.focal,
            FocalPreset::Microscope20x
                | FocalPreset::Microscope40x
                | FocalPreset::Macro1x
                | FocalPreset::Macro2x
                | FocalPreset::Fisheye150
        ) {
            self.focal = FocalPreset::Wide1x;
            self.continuous_zoom = 1.0;
            if self.flash == FlashMode::Torch {
                self.flash = FlashMode::Off;
            }
        }
    }

    pub fn set_focal(&mut self, focal: FocalPreset) -> bool {
        if !self.available_focals.contains(&focal) {
            return false;
        }
        self.focal = focal;
        self.continuous_zoom = focal.digital_zoom();
        if matches!(
            focal,
            FocalPreset::Microscope20x | FocalPreset::Microscope40x
        ) {
            self.flash = FlashMode::Torch;
        } else if self.flash == FlashMode::Torch && !self.is_video_shutter() {
            self.flash = FlashMode::Off;
        }
        true
    }

    /// Continuous pinch-to-zoom (`0.6x ..= 20.0x` photo / `10.0x` video) with
    /// hysteresis-damped automatic ultrawide (`0.6x`) <-> main (`1.0x`) handoff
    /// matching stock OplusCamera SAT zoom.
    pub fn set_pinch_zoom(&mut self, display_zoom: f32) {
        let max_z = self.max_display_zoom();
        let z = display_zoom.clamp(0.6, max_z);
        if matches!(
            self.focal,
            FocalPreset::Microscope20x | FocalPreset::Microscope40x
        ) {
            self.continuous_zoom = (z / 0.6).clamp(1.0, 2.5);
            self.focal = if self.continuous_zoom >= 1.7 {
                FocalPreset::Microscope40x
            } else {
                FocalPreset::Microscope20x
            };
            return;
        }
        if self.focal == FocalPreset::Front1x {
            self.continuous_zoom = z.clamp(1.0, 2.0);
            return;
        }
        // Hysteresis prevents rapid S5KJN1 <-> IMX766 chatter right at the 1.0x boundary:
        // zooming down from 1x hands off to 0.6x below 0.94x; zooming up from 0.6x hands off at 1.00x.
        let uw_thresh = if self.focal == FocalPreset::Ultrawide06x {
            1.00
        } else {
            0.94
        };
        if z < uw_thresh && self.available_focals.contains(&FocalPreset::Ultrawide06x) {
            self.focal = FocalPreset::Ultrawide06x;
            self.continuous_zoom = (z / 0.6).clamp(1.0, 1.66);
        } else if z >= 4.5 && self.available_focals.contains(&FocalPreset::Zoom5x) {
            self.focal = FocalPreset::Zoom5x;
            self.continuous_zoom = z;
        } else if z >= 1.9 && self.available_focals.contains(&FocalPreset::Crop2x) {
            self.focal = FocalPreset::Crop2x;
            self.continuous_zoom = z;
        } else {
            self.focal = FocalPreset::Wide1x;
            self.continuous_zoom = z.max(1.0);
        }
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
            x: x.clamp(0.05, 0.95),
            y: y.clamp(0.05, 0.95),
        });
        self.pro.manual_focus_pos = None;
    }

    pub fn cycle_timer(&mut self) {
        self.timer_sec = match self.timer_sec {
            0 => 3,
            3 => 10,
            _ => 0,
        };
    }

    pub fn cycle_microscope_torch(&mut self) {
        if self.flash != FlashMode::Torch || self.microscope_torch_ratio <= 0.01 {
            self.microscope_torch_ratio = 0.15;
            self.flash = FlashMode::Torch;
        } else if self.microscope_torch_ratio < 0.28 {
            self.microscope_torch_ratio = 0.35;
            self.flash = FlashMode::Torch;
        } else if self.microscope_torch_ratio < 0.55 {
            self.microscope_torch_ratio = 0.65;
            self.flash = FlashMode::Torch;
        } else {
            self.microscope_torch_ratio = 0.0;
            self.flash = FlashMode::Off;
        }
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
        assert!(ui.available_focals.contains(&FocalPreset::Zoom5x));
        assert!(ui.available_focals.contains(&FocalPreset::Macro1x));
        assert!(ui.available_focals.contains(&FocalPreset::Microscope20x));
        assert!(ui.available_focals.contains(&FocalPreset::Front1x));

        ui.set_mode(CameraMode::Microscope);
        assert_eq!(ui.focal, FocalPreset::Microscope20x);
        assert_eq!(ui.flash, FlashMode::Torch);

        ui.set_mode(CameraMode::Macro);
        assert_eq!(ui.focal, FocalPreset::Macro1x);
        assert_eq!(ui.flash, FlashMode::Off);

        ui.set_mode(CameraMode::Photo);
        assert_eq!(ui.focal, FocalPreset::Wide1x);
        assert_eq!(ui.flash, FlashMode::Off);

        // Smooth SAT pinch-zoom handoff with hysteresis across 0.6x <-> 1x <-> 2x.
        ui.set_pinch_zoom(0.95);
        assert_eq!(ui.focal, FocalPreset::Wide1x);
        ui.set_pinch_zoom(0.80);
        assert_eq!(ui.focal, FocalPreset::Ultrawide06x);
        assert!((ui.display_zoom_factor() - 0.80).abs() < 0.02);
        ui.set_pinch_zoom(0.97);
        assert_eq!(ui.focal, FocalPreset::Ultrawide06x);
        ui.set_pinch_zoom(1.02);
        assert_eq!(ui.focal, FocalPreset::Wide1x);
        ui.set_pinch_zoom(2.1);
        assert_eq!(ui.focal, FocalPreset::Crop2x);
        ui.set_pinch_zoom(20.0);
        assert!((ui.display_zoom_factor() - 20.0).abs() < 0.02);
        ui.set_mode(CameraMode::Video);
        ui.set_pinch_zoom(18.0);
        assert!((ui.display_zoom_factor() - 10.0).abs() < 0.02);
        ui.set_mode(CameraMode::Photo);

        // Front 32MP HiRes stays on Front1x when entered from Front or toggled via flip.
        ui.set_focal(FocalPreset::Front1x);
        ui.set_mode(CameraMode::HiRes);
        assert_eq!(ui.focal, FocalPreset::Front1x);
        assert_eq!(ui.continuous_zoom, 1.0);
        ui.toggle_front_rear();
        assert_eq!(ui.mode, CameraMode::HiRes);
        assert_eq!(ui.focal, FocalPreset::Wide1x);
        ui.toggle_front_rear();
        assert_eq!(ui.mode, CameraMode::HiRes);
        assert_eq!(ui.focal, FocalPreset::Front1x);
    }
}
