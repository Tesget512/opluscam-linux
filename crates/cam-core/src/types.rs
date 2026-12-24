use serde::{Deserialize, Serialize};

/// Application ID for Wayland/GTK4 desktop integration.
pub const APP_ID: &str = "com.opluscam.linux";

/// Standard Bayer mosaic order (top-left 2x2 quad).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BayerOrder {
    #[serde(rename = "RGGB")]
    Rggb,
    #[serde(rename = "GRBG")]
    Grbg,
    #[serde(rename = "GBRG")]
    Gbrg,
    #[serde(rename = "BGGR")]
    Bggr,
}

impl BayerOrder {
    /// FourCC string for packed MIPI RAW10 in Linux V4L2 (`qcom-camss` RDI).
    pub const fn v4l2_raw10p_fourcc(self) -> [u8; 4] {
        match self {
            Self::Rggb => *b"pRAA",
            Self::Grbg => *b"pgAA",
            Self::Gbrg => *b"pGAA",
            Self::Bggr => *b"pBAA",
        }
    }

    /// CFA pattern tag bytes for Adobe DNG `CFAPattern` (0=R, 1=G, 2=B).
    pub const fn dng_cfa_pattern(self) -> [u8; 4] {
        match self {
            Self::Rggb => [0, 1, 1, 2],
            Self::Grbg => [1, 0, 2, 1],
            Self::Gbrg => [1, 2, 0, 1],
            Self::Bggr => [2, 1, 1, 0],
        }
    }

    /// Returns `(r_x, r_y)` position of the red pixel inside the 2x2 quad.
    pub const fn red_offset(self) -> (usize, usize) {
        match self {
            Self::Rggb => (0, 0),
            Self::Grbg => (1, 0),
            Self::Gbrg => (0, 1),
            Self::Bggr => (1, 1),
        }
    }

    /// Returns `(b_x, b_y)` position of the blue pixel inside the 2x2 quad.
    pub const fn blue_offset(self) -> (usize, usize) {
        let (rx, ry) = self.red_offset();
        (1 - rx, 1 - ry)
    }

    /// Numeric phase index matching WGSL ISP uniforms.
    pub const fn shader_index(self) -> u32 {
        match self {
            Self::Rggb => 0,
            Self::Grbg => 1,
            Self::Gbrg => 2,
            Self::Bggr => 3,
        }
    }
}

/// Logical role of a physical camera sensor on a smartphone.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CameraRole {
    RearMain,
    RearUltrawide,
    RearMicroscope,
    RearTelephoto,
    Front,
}

/// Primary shooting modes mirroring the RMX3301 OEM camera layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CameraMode {
    Night,
    Street,
    Video,
    Photo,
    Portrait,
    Pro,
    HiRes,
    Microscope,
    Fisheye150,
}

impl CameraMode {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Night => "Night",
            Self::Street => "Street",
            Self::Video => "Video",
            Self::Photo => "Photo",
            Self::Portrait => "Portrait",
            Self::Pro => "Pro",
            Self::HiRes => "50MP",
            Self::Microscope => "Micro",
            Self::Fisheye150 => "150°",
        }
    }

    pub const fn is_multi_frame_still(self) -> bool {
        matches!(self, Self::Photo | Self::Night | Self::Street)
    }
}

/// Focal-length quick selector pills in the viewfinder bar.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FocalPreset {
    Ultrawide06x,
    Wide1x,
    Crop2x,
    Fisheye150,
    Microscope20x,
    Microscope40x,
    Front1x,
}

impl FocalPreset {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Ultrawide06x => "0.6x",
            Self::Wide1x => "1x",
            Self::Crop2x => "2x",
            Self::Fisheye150 => "150°",
            Self::Microscope20x => "20x",
            Self::Microscope40x => "40x",
            Self::Front1x => "Front",
        }
    }

    pub const fn digital_zoom(self) -> f32 {
        match self {
            Self::Crop2x | Self::Microscope40x => 2.0,
            _ => 1.0,
        }
    }

    pub const fn target_role(self) -> CameraRole {
        match self {
            Self::Ultrawide06x | Self::Fisheye150 => CameraRole::RearUltrawide,
            Self::Wide1x | Self::Crop2x => CameraRole::RearMain,
            Self::Microscope20x | Self::Microscope40x => CameraRole::RearMicroscope,
            Self::Front1x => CameraRole::Front,
        }
    }

    pub const fn rectilinear_undistort(self) -> bool {
        matches!(self, Self::Ultrawide06x)
    }
}

/// Flash / torch / microscope LED operating mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FlashMode {
    #[default]
    Off,
    Auto,
    On,
    Torch,
}

/// Output still-image container format.
/// Defaults to JPEG for maximum messaging/sharing compatibility; HEIF is opt-in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StillFormat {
    #[default]
    Jpeg,
    DngRaw,
    RawPlusJpeg,
    Heif8,
    Heif10,
}

/// Hardware/software video codec selection.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VideoCodec {
    #[default]
    H264,
    Hevc,
}

/// Video recording tier (dynamically pruned against probed encoder capabilities).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct VideoProfile {
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub bitrate_bps: u32,
    pub codec: VideoCodec,
}

impl VideoProfile {
    pub const fn uhd_4k_30(codec: VideoCodec) -> Self {
        Self {
            width: 3840,
            height: 2160,
            fps: 30,
            bitrate_bps: 42_000_000,
            codec,
        }
    }

    pub const fn fhd_1080_60(codec: VideoCodec) -> Self {
        Self {
            width: 1920,
            height: 1080,
            fps: 60,
            bitrate_bps: 28_000_000,
            codec,
        }
    }

    pub const fn fhd_1080_30(codec: VideoCodec) -> Self {
        Self {
            width: 1920,
            height: 1080,
            fps: 30,
            bitrate_bps: 20_000_000,
            codec,
        }
    }

    pub const fn hd_720_30(codec: VideoCodec) -> Self {
        Self {
            width: 1280,
            height: 720,
            fps: 30,
            bitrate_bps: 12_000_000,
            codec,
        }
    }
}

/// Manual / Pro-mode camera parameters (`None` means Auto).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ProControls {
    pub iso: Option<u32>,
    pub exposure_us: Option<u64>,
    pub ev_bias: f32,
    pub manual_focus_pos: Option<u32>,
    pub wb_kelvin: Option<u32>,
    pub focus_peaking: bool,
    pub zebra_highlights: bool,
    pub show_histogram: bool,
    pub show_level: bool,
    pub still_format: StillFormat,
}
