use crate::nv12::Nv12BufferLayout;
use crate::VideoError;
use cam_core::{VideoCodec, VideoHwProfile, VideoProfile};
use std::path::{Path, PathBuf};

/// Selected video encoder backend ordered by hardware acceleration preference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncoderBackend {
    V4l2M2mH264,
    V4l2M2mH265,
    SoftwareX264,
    SoftwareX265,
}

impl EncoderBackend {
    pub const fn gst_element(self) -> &'static str {
        match self {
            Self::V4l2M2mH264 => "v4l2h264enc",
            Self::V4l2M2mH265 => "v4l2h265enc",
            Self::SoftwareX264 => "x264enc",
            Self::SoftwareX265 => "x265enc",
        }
    }

    pub const fn is_hardware(self) -> bool {
        matches!(self, Self::V4l2M2mH264 | Self::V4l2M2mH265)
    }

    pub const fn parser_element(self) -> &'static str {
        match self {
            Self::V4l2M2mH264 | Self::SoftwareX264 => "h264parse",
            Self::V4l2M2mH265 | Self::SoftwareX265 => "h265parse",
        }
    }
}

/// Runtime-probed multimedia encoder and PipeWire audio availability.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncoderCapabilities {
    pub has_v4l2_h264: bool,
    pub has_v4l2_h265: bool,
    pub has_x264: bool,
    pub has_x265: bool,
    pub has_pipewire_audio: bool,
    pub has_mp4mux: bool,
    pub max_width: u32,
    pub max_height: u32,
    pub max_fps: u32,
}

impl EncoderCapabilities {
    /// Typical Qualcomm SM8450 Iris VPU20 capabilities (`v4l2h264enc` + `v4l2h265enc`).
    pub const fn sm8450_iris_vpu20() -> Self {
        Self {
            has_v4l2_h264: true,
            has_v4l2_h265: true,
            has_x264: true,
            has_x265: false,
            has_pipewire_audio: true,
            has_mp4mux: true,
            max_width: 3840,
            max_height: 2160,
            max_fps: 60,
        }
    }

    /// Minimal software-only fallback (e.g. headless CI or VM without VPU).
    pub const fn software_fallback() -> Self {
        Self {
            has_v4l2_h264: false,
            has_v4l2_h265: false,
            has_x264: true,
            has_x265: false,
            has_pipewire_audio: false,
            has_mp4mux: true,
            max_width: 1920,
            max_height: 1080,
            max_fps: 30,
        }
    }

    pub fn select_encoder(&self, codec: VideoCodec) -> Result<EncoderBackend, VideoError> {
        match codec {
            VideoCodec::H264 => {
                if self.has_v4l2_h264 {
                    Ok(EncoderBackend::V4l2M2mH264)
                } else if self.has_x264 {
                    Ok(EncoderBackend::SoftwareX264)
                } else {
                    Err(VideoError::NoEncoder(codec))
                }
            }
            VideoCodec::Hevc => {
                if self.has_v4l2_h265 {
                    Ok(EncoderBackend::V4l2M2mH265)
                } else if self.has_x265 {
                    Ok(EncoderBackend::SoftwareX265)
                } else if self.has_v4l2_h264 {
                    Ok(EncoderBackend::V4l2M2mH264)
                } else if self.has_x264 {
                    Ok(EncoderBackend::SoftwareX264)
                } else {
                    Err(VideoError::NoEncoder(codec))
                }
            }
        }
    }
}

/// Complete, crash-resilient fragmented fMP4 video recording plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VideoRecordingPlan {
    pub profile: VideoProfile,
    pub nv12_layout: Nv12BufferLayout,
    pub encoder: EncoderBackend,
    pub audio_enabled: bool,
    pub output_path: PathBuf,
    pub gst_pipeline_desc: String,
}

/// Filters candidate recording profiles against hardware profile limits and
/// runtime-probed encoder capabilities so the UI never exposes dead tiers.
pub fn filter_supported_profiles(
    hw: Option<&VideoHwProfile>,
    caps: &EncoderCapabilities,
    candidates: &[VideoProfile],
) -> Vec<VideoProfile> {
    candidates
        .iter()
        .copied()
        .filter(|p| {
            p.width <= caps.max_width
                && p.height <= caps.max_height
                && p.fps <= caps.max_fps
                && caps.select_encoder(p.codec).is_ok()
                && hw
                    .map(|h| {
                        p.bitrate_bps <= h.max_bitrate_bps && h.supported_codecs.contains(&p.codec)
                    })
                    .unwrap_or(true)
        })
        .collect()
}

/// Builds a validated GStreamer + V4L2 M2M / PipeWire fragmented fMP4 recording plan.
pub fn plan_recording_session(
    hw: Option<&VideoHwProfile>,
    caps: &EncoderCapabilities,
    mut requested: VideoProfile,
    output_path: impl AsRef<Path>,
) -> Result<VideoRecordingPlan, VideoError> {
    if requested.width == 0 || requested.height == 0 || requested.fps == 0 {
        return Err(VideoError::InvalidProfile(
            "width, height, and fps must be non-zero".into(),
        ));
    }
    if requested.width > caps.max_width || requested.height > caps.max_height {
        return Err(VideoError::InvalidProfile(format!(
            "requested {}x{} exceeds encoder cap {}x{}",
            requested.width, requested.height, caps.max_width, caps.max_height
        )));
    }
    if let Some(h) = hw {
        requested.bitrate_bps = requested.bitrate_bps.min(h.max_bitrate_bps);
    }

    let encoder = caps.select_encoder(requested.codec)?;
    let (w_align, h_align) = hw
        .map(|h| (h.nv12_width_align, h.nv12_height_align))
        .unwrap_or((16, 16));
    let nv12_layout =
        Nv12BufferLayout::compute(requested.width, requested.height, w_align, h_align);

    let out_path = output_path.as_ref().to_path_buf();
    let out_str = out_path.to_string_lossy();
    let audio_enabled = caps.has_pipewire_audio;

    let enc_stage = match encoder {
        EncoderBackend::V4l2M2mH264 | EncoderBackend::V4l2M2mH265 => format!(
            "{} extra-controls=\"controls,video_bitrate={};\" ! {}",
            encoder.gst_element(),
            requested.bitrate_bps,
            encoder.parser_element()
        ),
        EncoderBackend::SoftwareX264 => format!(
            "x264enc bitrate={} speed-preset=veryfast tune=zerolatency ! h264parse",
            requested.bitrate_bps / 1000
        ),
        EncoderBackend::SoftwareX265 => format!(
            "x265enc bitrate={} speed-preset=veryfast ! h265parse",
            requested.bitrate_bps / 1000
        ),
    };

    let video_branch = format!(
        "appsrc name=vidsrc is-live=true format=time caps=video/x-raw,format=NV12,width={},height={},framerate={}/1,colorimetry=bt709 ! queue ! {} ! mux.video_0",
        nv12_layout.visible_width, nv12_layout.visible_height, requested.fps, enc_stage
    );

    let audio_branch = if audio_enabled {
        " pipewiresrc do-timestamp=true ! audio/x-raw,rate=48000,channels=2 ! queue ! opusenc bitrate=128000 ! mux.audio_0"
    } else {
        ""
    };

    let gst_pipeline_desc = format!(
        "{video_branch}{audio_branch} mp4mux name=mux fragment-duration=1000 faststart=true ! filesink location=\"{out_str}\""
    );

    Ok(VideoRecordingPlan {
        profile: requested,
        nv12_layout,
        encoder,
        audio_enabled,
        output_path: out_path,
        gst_pipeline_desc,
    })
}
