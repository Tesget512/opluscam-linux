//! Hardware-accelerated video recording planner and GStreamer V4L2 M2M runtime
//! targeting Qualcomm Iris VPU20 (`qcom-iris-encoder`, 128x32-aligned BT.709 NV12)
//! with automatic software encoder fallback and PipeWire 48 kHz audio.

pub mod ffmpeg_recorder;
#[cfg(feature = "gstreamer")]
pub mod gst_runtime;
pub mod nv12;
pub mod planner;
pub mod v4l2_m2m_enc;

use cam_core::VideoCodec;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum VideoError {
    #[error("no hardware or software encoder available for codec {0:?}")]
    NoEncoder(VideoCodec),
    #[error("invalid video profile: {0}")]
    InvalidProfile(String),
    #[error("NV12 buffer contract violation: {0}")]
    Nv12Contract(String),
    #[error("GStreamer runtime error: {0}")]
    GStreamer(String),
}

pub use ffmpeg_recorder::{
    probe_ffmpeg_encoders, select_ffmpeg_encoder, FfmpegEncoder, LiveVideoOptions,
    LiveVideoRecorder, RecordingSummary,
};
#[cfg(feature = "gstreamer")]
pub use gst_runtime::probe_gstreamer_capabilities;
pub use nv12::Nv12BufferLayout;
pub use planner::{
    filter_supported_profiles, plan_recording_session, EncoderBackend, EncoderCapabilities,
    VideoRecordingPlan,
};
pub use v4l2_m2m_enc::{
    compute_m2m_nv12_geometry, probe_v4l2_m2m_encoder, V4l2M2mEncoderInfo, V4l2M2mNv12Geometry,
};
#[cfg(target_os = "linux")]
pub use v4l2_m2m_enc::V4l2M2mEncoder;

#[cfg(test)]
mod tests {
    use super::*;
    use cam_core::{DeviceProfile, VideoProfile};
    use cam_isp::{process_frame_cpu, IspConfig};

    #[test]
    fn sm8450_iris_vpu20_plans_4k30_and_validates_128x32_nv12_from_isp() {
        let toml_text = include_str!("../../../configs/profiles/realme-gt2-pro-ferrari.toml");
        let profile = DeviceProfile::from_toml_str(toml_text).unwrap();
        let hw = profile.video.as_ref().unwrap();
        let caps = EncoderCapabilities::sm8450_iris_vpu20();

        let candidates = [
            VideoProfile::uhd_4k_30(VideoCodec::Hevc),
            VideoProfile::fhd_1080_60(VideoCodec::H264),
            VideoProfile::fhd_1080_30(VideoCodec::H264),
            VideoProfile::hd_720_30(VideoCodec::H264),
        ];
        let allowed = filter_supported_profiles(Some(hw), &caps, &candidates);
        assert_eq!(allowed.len(), 4);

        let plan = plan_recording_session(
            Some(hw),
            &caps,
            VideoProfile::uhd_4k_30(VideoCodec::Hevc),
            "/tmp/VID_ferrari_4k.mp4",
        )
        .unwrap();
        assert_eq!(plan.encoder, EncoderBackend::V4l2M2mH265);
        assert!(plan.encoder.is_hardware());
        assert_eq!(plan.nv12_layout.aligned_width, 3840);
        assert_eq!(plan.nv12_layout.aligned_height, 2176);
        assert!(plan.gst_pipeline_desc.contains("v4l2h265enc"));
        assert!(plan.gst_pipeline_desc.contains("pipewiresrc"));
        assert!(plan.gst_pipeline_desc.contains("fragment-duration=1000"));

        // Verify software-only host prunes 4K and 60fps cleanly.
        let sw_caps = EncoderCapabilities::software_fallback();
        let sw_allowed = filter_supported_profiles(Some(hw), &sw_caps, &candidates);
        assert_eq!(sw_allowed.len(), 2);
        let sw_plan = plan_recording_session(
            Some(hw),
            &sw_caps,
            VideoProfile::fhd_1080_30(VideoCodec::H264),
            "/tmp/VID_sw.mp4",
        )
        .unwrap();
        assert_eq!(sw_plan.encoder, EncoderBackend::SoftwareX264);
        assert!(!sw_plan.audio_enabled);

        // End-to-end NV12 contract check between cam-isp output and cam-video layout.
        let raw = cam_core::RawFrame {
            width: 64,
            height: 48,
            stride: cam_core::rdi_bytes_per_line(64),
            bayer: cam_core::BayerOrder::Rggb,
            black_level: 64,
            white_level: 1023,
            exposure_us: 10_000,
            analogue_gain: 1.0,
            focus_position: None,
            sequence: 0,
            timestamp_ns: 0,
            data: vec![0u8; cam_core::rdi_bytes_per_line(64) * 48],
        };
        let isp_out = process_frame_cpu(
            &raw,
            &IspConfig {
                emit_nv12: true,
                nv12_width_align: hw.nv12_width_align,
                nv12_height_align: hw.nv12_height_align,
                ..IspConfig::default()
            },
        )
        .unwrap();
        let nv12 = isp_out.nv12.as_ref().unwrap();
        let layout = Nv12BufferLayout::compute(64, 48, hw.nv12_width_align, hw.nv12_height_align);
        layout.validate_frame(nv12).unwrap();
    }
}
