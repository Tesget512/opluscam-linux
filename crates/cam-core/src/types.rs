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
    Macro,
    Fisheye150,
    FisheyeCircle,
    Timelapse,
    Movie,
}

impl CameraMode {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Night => "夜景",
            Self::Street => "街拍",
            Self::Video => "录像",
            Self::Photo => "拍照",
            Self::Portrait => "人像",
            Self::Pro => "专业",
            Self::HiRes => "50MP",
            Self::Microscope => "显微镜",
            Self::Macro => "微距",
            Self::Fisheye150 => "150°",
            Self::FisheyeCircle => "鱼眼",
            Self::Timelapse => "延时",
            Self::Movie => "电影",
        }
    }

    pub const fn is_multi_frame_still(self) -> bool {
        matches!(self, Self::Photo | Self::Night | Self::Street)
    }

    pub const fn is_video_mode(self) -> bool {
        matches!(self, Self::Video | Self::Timelapse | Self::Movie)
    }
}

/// Output / viewfinder framing aspect ratio.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AspectRatio {
    #[default]
    Ratio4x3,
    Ratio1x1,
    Ratio16x9,
    Ratio21x9,
    Full,
}

impl AspectRatio {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Ratio4x3 => "4:3",
            Self::Ratio1x1 => "1:1",
            Self::Ratio16x9 => "16:9",
            Self::Ratio21x9 => "21:9",
            Self::Full => "全屏",
        }
    }

    /// Upright `(width / height)` ratio when holding the phone in portrait.
    pub const fn portrait_ratio(self) -> f32 {
        match self {
            Self::Ratio4x3 => 3.0 / 4.0,
            Self::Ratio1x1 => 1.0,
            Self::Ratio16x9 => 9.0 / 16.0,
            Self::Ratio21x9 => 9.0 / 21.0,
            // Exact Realme GT2 Pro 1440x3216 / 1080x2412 (20.1:9) display aspect ratio.
            Self::Full => 1080.0 / 2412.0,
        }
    }

    pub const fn next(self) -> Self {
        match self {
            Self::Ratio4x3 => Self::Ratio1x1,
            Self::Ratio1x1 => Self::Ratio16x9,
            Self::Ratio16x9 => Self::Full,
            Self::Full | Self::Ratio21x9 => Self::Ratio4x3,
        }
    }
}

/// Photographic tone/color rendering style:
/// - `Flagship`: Realme/ColorOS flagship tone curve, vibrant color, full 6-level HDR+.
/// - `ProMaster`: Authentic, restrained filmic response with natural contrast, minimal
///   vibrance boost, and gentle sharpening (auto-engaged in Pro mode).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PhotoStyle {
    #[default]
    Flagship,
    ProMaster,
}

impl PhotoStyle {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Flagship => "旗舰",
            Self::ProMaster => "大师",
        }
    }
}

/// Built-in GPU-ISP color looks & Realme UI Microscope/Street filters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColorFilter {
    #[default]
    Original,
    AiVivid,
    StreetFilm,
    StreetMono,
    MicroBlue,
    MicroGold,
    MicroContrast,
    PortraitSoft,
}

impl ColorFilter {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Original => "原色",
            Self::AiVivid => "AI 鲜明",
            Self::StreetFilm => "街拍胶片",
            Self::StreetMono => "高反差黑白",
            Self::MicroBlue => "蓝调显微",
            Self::MicroGold => "暖金显微",
            Self::MicroContrast => "高对比",
            Self::PortraitSoft => "人像柔光",
        }
    }

    pub const fn shader_index(self) -> u32 {
        match self {
            Self::Original => 0,
            Self::AiVivid => 1,
            Self::StreetFilm => 2,
            Self::StreetMono => 3,
            Self::MicroBlue => 4,
            Self::MicroGold => 5,
            Self::MicroContrast => 6,
            Self::PortraitSoft => 7,
        }
    }
}

/// Composition grid guide overlay style.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GridStyle {
    #[default]
    Off,
    RuleOfThirds,
    GoldenRatio,
}

impl GridStyle {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "关闭",
            Self::RuleOfThirds => "九宫格",
            Self::GoldenRatio => "黄金分割",
        }
    }

    pub const fn next(self) -> Self {
        match self {
            Self::Off => Self::RuleOfThirds,
            Self::RuleOfThirds => Self::GoldenRatio,
            Self::GoldenRatio => Self::Off,
        }
    }
}

/// Focal-length quick selector pills in the viewfinder bar.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FocalPreset {
    Ultrawide06x,
    Wide1x,
    Crop2x,
    Zoom5x,
    Fisheye150,
    Microscope20x,
    Microscope40x,
    Macro1x,
    Macro2x,
    Front1x,
}

impl FocalPreset {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Ultrawide06x => "0.6x",
            Self::Wide1x => "1x",
            Self::Crop2x => "2x",
            Self::Zoom5x => "5x",
            Self::Fisheye150 => "150°",
            Self::Microscope20x => "20x",
            Self::Microscope40x => "40x",
            Self::Macro1x => "1x",
            Self::Macro2x => "2x",
            Self::Front1x => "前置",
        }
    }

    pub const fn street_mm_label(self) -> &'static str {
        match self {
            Self::Ultrawide06x | Self::Fisheye150 => "15mm",
            Self::Wide1x | Self::Macro1x => "24mm",
            Self::Crop2x | Self::Macro2x => "50mm",
            Self::Zoom5x => "120mm",
            Self::Microscope20x => "20x",
            Self::Microscope40x => "40x",
            Self::Front1x => "25mm",
        }
    }

    pub const fn digital_zoom(self) -> f32 {
        match self {
            Self::Crop2x | Self::Microscope40x | Self::Macro2x => 2.0,
            Self::Zoom5x => 5.0,
            _ => 1.0,
        }
    }

    pub const fn target_role(self) -> CameraRole {
        match self {
            Self::Ultrawide06x | Self::Fisheye150 => CameraRole::RearUltrawide,
            Self::Wide1x | Self::Crop2x | Self::Zoom5x | Self::Macro1x | Self::Macro2x => {
                CameraRole::RearMain
            }
            Self::Microscope20x | Self::Microscope40x => CameraRole::RearMicroscope,
            Self::Front1x => CameraRole::Front,
        }
    }

    pub const fn rectilinear_undistort(self) -> bool {
        matches!(self, Self::Ultrawide06x)
    }

    pub const fn is_macro_vcm(self) -> bool {
        matches!(self, Self::Macro1x | Self::Macro2x)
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
    pub const fn uhd_4k_60(codec: VideoCodec) -> Self {
        Self {
            width: 3840,
            height: 2160,
            fps: 60,
            bitrate_bps: 68_000_000,
            codec,
        }
    }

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
            bitrate_bps: 8_000_000,
            codec,
        }
    }

    pub const fn hd_720_60(codec: VideoCodec) -> Self {
        Self {
            width: 1280,
            height: 720,
            fps: 60,
            bitrate_bps: 14_000_000,
            codec,
        }
    }

    pub const fn cinema_21x9_24(codec: VideoCodec) -> Self {
        Self {
            width: 2560,
            height: 1088,
            fps: 24,
            bitrate_bps: 24_000_000,
            codec,
        }
    }

    pub const fn cinema_4k_21x9_24(codec: VideoCodec) -> Self {
        Self {
            width: 3840,
            height: 1632,
            fps: 24,
            bitrate_bps: 42_000_000,
            codec,
        }
    }

    pub const fn from_res_fps(height: u32, fps: u32, codec: VideoCodec) -> Self {
        match (height, fps) {
            (2160, 60) => Self::uhd_4k_60(codec),
            (2160, _) => Self::uhd_4k_30(codec),
            (1632, _) => Self::cinema_4k_21x9_24(codec),
            (1088, _) => Self::cinema_21x9_24(codec),
            (1080, 60) => Self::fhd_1080_60(codec),
            (1080, _) => Self::fhd_1080_30(codec),
            (720, 60) => Self::hd_720_60(codec),
            _ => Self::hd_720_30(codec),
        }
    }

    pub fn short_label(self) -> String {
        let res = match (self.width, self.height) {
            (3840, 1632) => "4K 21:9",
            (3840, _) => "4K",
            (2560, _) => "1080P 21:9",
            (1920, _) => "1080P",
            (1280, _) => "720P",
            _ => "HD",
        };
        format!("{res} {}fps", self.fps)
    }

    /// Compact Realme UI top-bar spec badge (e.g. `4K 60`, `1080P 30`, `720P 60`).
    pub fn compact_badge(self) -> String {
        let res = match (self.width, self.height) {
            (3840, 1632) => "4K 21:9",
            (3840, _) => "4K",
            (2560, _) => "21:9",
            (1920, _) => "1080P",
            (1280, _) => "720P",
            _ => "HD",
        };
        format!("{res} {}", self.fps)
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

/// Distinguishes sensor stream negotiation for Photo, 2x lossless center-crop,
/// HiRes (50MP/32MP), and high-frame-rate Video pipelines so the backend can
/// choose independent V4L2 sensor modes, active crop rectangles, and frame intervals.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StreamIntent {
    Photo,
    Photo2xCrop,
    HiRes,
    Video {
        target_width: u32,
        target_height: u32,
        target_fps: u32,
    },
}

impl StreamIntent {
    pub const fn is_video(self) -> bool {
        matches!(self, Self::Video { .. })
    }

    pub const fn target_fps(self) -> u32 {
        match self {
            Self::Photo | Self::Photo2xCrop => 30,
            Self::HiRes => 15,
            Self::Video { target_fps, .. } => target_fps,
        }
    }
}
