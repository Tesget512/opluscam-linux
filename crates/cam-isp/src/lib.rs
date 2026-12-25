//! Dual-pass GPU-ISP (Vulkan 1.1+ Compute via WGSL/`naga`/`ash`) and bit-accurate
//! CPU reference ISP fallback for `com.opluscam.linux`.

#[cfg(feature = "vulkan")]
pub mod burst_gpu;
pub mod cpu;
pub mod shaders;
#[cfg(feature = "vulkan")]
pub mod vulkan;

use cam_core::{
    AwbGains, ColorFilter, DistortionModel, FrameStats, Lut3d, PhotoStyle, RawFrame, LSC_NODES,
};
use thiserror::Error;

/// Standard DRM fourcc / modifier constants for DMA-BUF negotiation.
pub const DRM_FORMAT_MOD_LINEAR: u64 = 0;
pub const DRM_FORMAT_MOD_INVALID: u64 = 0x00ff_ffff_ffff_ffff;
pub const DRM_FORMAT_ABGR8888: u32 = u32::from_le_bytes(*b"AB24");
pub const DRM_FORMAT_NV12: u32 = u32::from_le_bytes(*b"NV12");

#[derive(Debug, Error)]
pub enum IspError {
    #[error("RAW10 decode failed: {0}")]
    Raw10(#[from] cam_core::raw10::Raw10Error),
    #[error("WGSL shader compilation failed: {0}")]
    Shader(String),
    #[error("Vulkan backend unavailable: {0}")]
    VulkanUnavailable(String),
}

/// 17x13 RGB Lens Shading Correction table (matching `braun` & Qualcomm Chromatix).
#[derive(Clone, Debug)]
pub struct LensShadingGrid {
    pub rgb_gains: Vec<[f32; 3]>,
}

impl Default for LensShadingGrid {
    fn default() -> Self {
        Self {
            rgb_gains: vec![[1.0, 1.0, 1.0]; LSC_NODES],
        }
    }
}

impl LensShadingGrid {
    pub fn from_nodes(nodes: Vec<[f32; 3]>) -> Self {
        if nodes.len() == LSC_NODES {
            Self { rgb_gains: nodes }
        } else {
            Self::default()
        }
    }

    pub fn sample(&self, u: f32, v: f32, attenuation: f32) -> [f32; 3] {
        let gx = (u * 16.0).clamp(0.0, 16.0);
        let gy = (v * 12.0).clamp(0.0, 12.0);
        let x0 = gx.floor() as usize;
        let y0 = gy.floor() as usize;
        let x1 = (x0 + 1).min(16);
        let y1 = (y0 + 1).min(12);
        let fx = gx - x0 as f32;
        let fy = gy - y0 as f32;

        let at = |x: usize, y: usize| self.rgb_gains[y * 17 + x];
        let lerp3 = |a: [f32; 3], b: [f32; 3], t: f32| {
            [
                a[0] + (b[0] - a[0]) * t,
                a[1] + (b[1] - a[1]) * t,
                a[2] + (b[2] - a[2]) * t,
            ]
        };
        let raw = lerp3(
            lerp3(at(x0, y0), at(x1, y0), fx),
            lerp3(at(x0, y1), at(x1, y1), fx),
            fy,
        );
        let a = attenuation.clamp(0.0, 1.0);
        [
            1.0 + (raw[0] - 1.0) * a,
            1.0 + (raw[1] - 1.0) * a,
            1.0 + (raw[2] - 1.0) * a,
        ]
    }
}

/// Complete per-frame ISP configuration shared by Vulkan and CPU engines.
#[derive(Clone, Debug)]
pub struct IspConfig {
    pub wb_gains: AwbGains,
    pub ccm: [[f32; 3]; 3],
    pub lsc: LensShadingGrid,
    pub lsc_attenuation: f32,
    /// Nonlinear shadow-lifting digital gain (`1.0 ..= 8.0`) applied after sensor gain.
    pub digital_gain: f32,
    /// Selects Rec.709 video tone curve & video-tuned micro-sharpening when true.
    pub is_video_pipeline: bool,
    /// True when the raw sensor buffer uses 4-cell Quad-Bayer / Tetracell CFA (e.g. S5KJN1 50MP).
    pub is_quad_bayer: bool,
    /// Skips GPU 3A/histogram/AF atomic accumulation on alternating 60fps Video frames
    /// (keeping 3A/AF running at 30 Hz while eliminating global atomic contention).
    pub skip_stats: bool,
    /// Real-time EIS translational stabilization offset in normalized sensor UV (`[-0.06, 0.06]`).
    pub eis_offset: (f32, f32),
    /// Real-time EIS roll stabilization angle in radians (`[-0.08, 0.08]`).
    pub eis_roll_rad: f32,
    /// Edge-aware micro-sharpening strength (`0.0 ..= 0.8`).
    pub sharpen_strength: f32,
    /// OPLUS Live Auto-HDR / Local Tone preview strength (`0.0 ..= 1.0`, Photo mode).
    pub hdr_preview_strength: f32,
    /// Calibrated luminance denoising strength from Chromatix `[tuning]` (`0.0 ..= 1.0`).
    pub luma_nr_strength: f32,
    /// Calibrated chroma denoising / stabilization strength from Chromatix `[tuning]` (`0.0 ..= 1.0`).
    pub chroma_nr_strength: f32,
    pub rotation_cw: u32,
    pub mirror_x: bool,
    pub digital_zoom: f32,
    pub undistort: Option<DistortionModel>,
    /// Renders circular 150-degree fisheye optical mask when `undistort` is `None`.
    pub circular_fisheye_mask: bool,
    /// Photographic rendering style (`Flagship` ColorOS punch vs `ProMaster` natural authentic).
    pub photo_style: PhotoStyle,
    /// Built-in color look / Realme UI Microscope & Street filter.
    pub color_filter: ColorFilter,
    /// Normalized `(u, v)` tap-to-focus ROI center in upright preview coordinates.
    pub focus_roi: (f32, f32),
    pub lut_3d: Option<Lut3d>,
    pub focus_peaking: bool,
    pub zebra_highlights: bool,
    pub emit_nv12: bool,
    pub nv12_width_align: u32,
    pub nv12_height_align: u32,
}

impl Default for IspConfig {
    fn default() -> Self {
        Self {
            wb_gains: AwbGains::default(),
            ccm: [
                [1.56, -0.51, -0.05],
                [-0.16, 1.33, -0.17],
                [0.01, -0.55, 1.54],
            ],
            lsc: LensShadingGrid::default(),
            lsc_attenuation: 1.0,
            digital_gain: 1.0,
            is_video_pipeline: false,
            is_quad_bayer: false,
            skip_stats: false,
            eis_offset: (0.0, 0.0),
            eis_roll_rad: 0.0,
            sharpen_strength: 0.30,
            hdr_preview_strength: 0.0,
            luma_nr_strength: 0.32,
            chroma_nr_strength: 0.50,
            rotation_cw: 0,
            mirror_x: false,
            digital_zoom: 1.0,
            undistort: None,
            circular_fisheye_mask: false,
            photo_style: PhotoStyle::Flagship,
            color_filter: ColorFilter::Original,
            focus_roi: (0.5, 0.5),
            lut_3d: None,
            focus_peaking: false,
            zebra_highlights: false,
            emit_nv12: false,
            nv12_width_align: 128,
            nv12_height_align: 32,
        }
    }
}

/// 128x32-aligned BT.709 NV12 frame ready for Qualcomm Iris VPU20 (`qcom-iris-encoder`).
#[derive(Clone, Debug)]
pub struct Nv12Frame {
    pub visible_width: u32,
    pub visible_height: u32,
    pub aligned_width: u32,
    pub aligned_height: u32,
    /// Single contiguous NV12 buffer (`Y` plane followed by interleaved `UV` plane).
    pub data: Vec<u8>,
}

/// Output of one ISP frame execution (RGBA8 preview + stats + optional NV12 video frame).
#[derive(Clone, Debug)]
pub struct IspOutput {
    pub width: u32,
    pub height: u32,
    pub rgba8: Vec<u8>,
    pub stats: FrameStats,
    pub nv12: Option<Nv12Frame>,
}

/// Negotiates a shared DRM format modifier between producer (Vulkan ISP) and
/// consumer (Wayland/GTK4 compositor), always falling back to `DRM_FORMAT_MOD_LINEAR`
/// when both sides support it, or returning `None` to trigger CPU texture upload.
pub fn negotiate_drm_modifier(producer_mods: &[u64], consumer_mods: &[u64]) -> Option<u64> {
    if producer_mods.contains(&DRM_FORMAT_MOD_LINEAR)
        && consumer_mods.contains(&DRM_FORMAT_MOD_LINEAR)
    {
        return Some(DRM_FORMAT_MOD_LINEAR);
    }
    producer_mods
        .iter()
        .copied()
        .find(|m| *m != DRM_FORMAT_MOD_INVALID && consumer_mods.contains(m))
}

pub const fn align_up(value: u32, align: u32) -> u32 {
    if align <= 1 {
        return value;
    }
    let rem = value % align;
    if rem == 0 {
        value
    } else {
        value + (align - rem)
    }
}

pub use cpu::{
    preview_dimensions, preview_dimensions_aligned, process_preview_exact, rgba8_to_nv12_bt709,
};

pub fn process_frame_cpu(raw: &RawFrame, cfg: &IspConfig) -> Result<IspOutput, IspError> {
    cpu::process_frame(raw, cfg)
}

pub fn process_preview_cpu(
    raw: &RawFrame,
    cfg: &IspConfig,
    max_edge: u32,
) -> Result<IspOutput, IspError> {
    cpu::process_preview(raw, cfg, max_edge)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modifier_negotiation_prefers_linear_baseline_and_handles_disjoint() {
        assert_eq!(
            negotiate_drm_modifier(&[0x0100, DRM_FORMAT_MOD_LINEAR], &[DRM_FORMAT_MOD_LINEAR]),
            Some(DRM_FORMAT_MOD_LINEAR)
        );
        assert_eq!(
            negotiate_drm_modifier(&[0x0200, 0x0300], &[0x0300, 0x0400]),
            Some(0x0300)
        );
        assert_eq!(negotiate_drm_modifier(&[0x0200], &[0x0400]), None);
    }

    #[test]
    fn align_up_matches_iris_vpu20_nv12_requirements() {
        assert_eq!(align_up(1920, 128), 1920);
        assert_eq!(align_up(1080, 32), 1088);
        assert_eq!(align_up(3840, 128), 3840);
        assert_eq!(align_up(2160, 32), 2176);
    }
}
