use crate::IspError;
use naga::back::spv;
use naga::front::wgsl;
use naga::valid::{Capabilities, ValidationFlags, Validator};

pub const PASS1_WGSL: &str = include_str!("../shaders/pass1_demosaic_stats.wgsl");
pub const PASS2_WGSL: &str = include_str!("../shaders/pass2_color_output.wgsl");
pub const PREVIEW_FAST_WGSL: &str = include_str!("../shaders/preview_fast.wgsl");
pub const PREVIEW_VIDEO_FAST_WGSL: &str = include_str!("../shaders/preview_video_fast.wgsl");
pub const PREVIEW_NV12_WGSL: &str = include_str!("../shaders/preview_nv12.wgsl");
pub const NV12_TO_PREVIEW_RGBA_WGSL: &str = include_str!("../shaders/nv12_to_preview_rgba.wgsl");
pub const STILL_PHOTO_WGSL: &str = include_str!("../shaders/still_photo.wgsl");
pub const BURST_PYRAMID_WGSL: &str = include_str!("../shaders/burst_pyramid.wgsl");
pub const BURST_ALIGN_WGSL: &str = include_str!("../shaders/burst_align.wgsl");
pub const BURST_MERGE_WGSL: &str = include_str!("../shaders/burst_merge.wgsl");
pub const HDR_DEMOSAIC_RGB_WGSL: &str = include_str!("../shaders/hdr_demosaic_rgb.wgsl");
pub const HDR_DENOISE_WGSL: &str = include_str!("../shaders/hdr_denoise.wgsl");
pub const HDR_MERTENS_WGSL: &str = include_str!("../shaders/hdr_mertens.wgsl");
pub const HDR_TONE_FINISH_WGSL: &str = include_str!("../shaders/hdr_tone_finish.wgsl");

/// Compiles a WGSL compute shader into validated SPIR-V 1.3 words for Vulkan 1.1+.
pub fn compile_wgsl_to_spirv(source: &str) -> Result<Vec<u32>, IspError> {
    let module = wgsl::parse_str(source).map_err(|e| IspError::Shader(e.emit_to_string(source)))?;
    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
    let info = validator
        .validate(&module)
        .map_err(|e| IspError::Shader(e.emit_to_string(source)))?;
    let opts = spv::Options {
        lang_version: (1, 3),
        ..Default::default()
    };
    spv::write_vec(&module, &info, &opts, None).map_err(|e| IspError::Shader(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wgsl_isp_shaders_validate_and_compile_to_spirv13() {
        let spv1 = compile_wgsl_to_spirv(PASS1_WGSL).expect("pass1 WGSL must compile");
        let spv2 = compile_wgsl_to_spirv(PASS2_WGSL).expect("pass2 WGSL must compile");
        let spv_fast =
            compile_wgsl_to_spirv(PREVIEW_FAST_WGSL).expect("preview_fast WGSL must compile");
        let spv_video_fast = compile_wgsl_to_spirv(PREVIEW_VIDEO_FAST_WGSL)
            .expect("preview_video_fast WGSL must compile");
        let spv_nv12 =
            compile_wgsl_to_spirv(PREVIEW_NV12_WGSL).expect("preview_nv12 WGSL must compile");
        let spv_tap = compile_wgsl_to_spirv(NV12_TO_PREVIEW_RGBA_WGSL)
            .expect("nv12_to_preview_rgba WGSL must compile");
        let spv_still =
            compile_wgsl_to_spirv(STILL_PHOTO_WGSL).expect("still_photo WGSL must compile");
        let spv_bpyr =
            compile_wgsl_to_spirv(BURST_PYRAMID_WGSL).expect("burst_pyramid WGSL must compile");
        let spv_balign =
            compile_wgsl_to_spirv(BURST_ALIGN_WGSL).expect("burst_align WGSL must compile");
        let spv_bmerge =
            compile_wgsl_to_spirv(BURST_MERGE_WGSL).expect("burst_merge WGSL must compile");
        let spv_hdm = compile_wgsl_to_spirv(HDR_DEMOSAIC_RGB_WGSL)
            .expect("hdr_demosaic_rgb WGSL must compile");
        let spv_hdn =
            compile_wgsl_to_spirv(HDR_DENOISE_WGSL).expect("hdr_denoise WGSL must compile");
        let spv_hmert =
            compile_wgsl_to_spirv(HDR_MERTENS_WGSL).expect("hdr_mertens WGSL must compile");
        let spv_htone =
            compile_wgsl_to_spirv(HDR_TONE_FINISH_WGSL).expect("hdr_tone_finish WGSL must compile");
        assert_eq!(spv1[0], 0x0723_0203); // SPIR-V magic
        assert_eq!(spv2[0], 0x0723_0203);
        assert_eq!(spv_fast[0], 0x0723_0203);
        assert_eq!(spv_video_fast[0], 0x0723_0203);
        assert_eq!(spv_nv12[0], 0x0723_0203);
        assert_eq!(spv_tap[0], 0x0723_0203);
        assert_eq!(spv_still[0], 0x0723_0203);
        assert_eq!(spv_bpyr[0], 0x0723_0203);
        assert_eq!(spv_balign[0], 0x0723_0203);
        assert_eq!(spv_bmerge[0], 0x0723_0203);
        assert_eq!(spv_hdm[0], 0x0723_0203);
        assert_eq!(spv_hdn[0], 0x0723_0203);
        assert_eq!(spv_hmert[0], 0x0723_0203);
        assert_eq!(spv_htone[0], 0x0723_0203);
        assert!(spv1.len() > 64);
        assert!(spv2.len() > 64);
        assert!(spv_fast.len() > 64);
        assert!(spv_video_fast.len() > 64);
        assert!(spv_nv12.len() > 64);
        assert!(spv_tap.len() > 64);
        assert!(spv_still.len() > 64);
        assert!(spv_bpyr.len() > 64);
        assert!(spv_balign.len() > 64);
        assert!(spv_bmerge.len() > 64);
        assert!(spv_hdm.len() > 64);
        assert!(spv_hdn.len() > 64);
        assert!(spv_hmert.len() > 64);
        assert!(spv_htone.len() > 64);
    }
}
