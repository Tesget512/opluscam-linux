use crate::{EncoderCapabilities, VideoError};
use gstreamer as gst;

/// Probes the local GStreamer plugin registry for hardware V4L2 M2M encoders,
/// software fallbacks, PipeWire audio capture, and MP4 muxer availability.
pub fn probe_gstreamer_capabilities() -> Result<EncoderCapabilities, VideoError> {
    gst::init().map_err(|e| VideoError::GStreamer(e.to_string()))?;

    let has = |name: &str| gst::ElementFactory::find(name).is_some();

    let has_v4l2_h264 = has("v4l2h264enc");
    let has_v4l2_h265 = has("v4l2h265enc");
    let has_hw = has_v4l2_h264 || has_v4l2_h265;

    Ok(EncoderCapabilities {
        has_v4l2_h264,
        has_v4l2_h265,
        has_x264: has("x264enc"),
        has_x265: has("x265enc"),
        has_pipewire_audio: has("pipewiresrc"),
        has_mp4mux: has("mp4mux"),
        max_width: if has_hw { 3840 } else { 1920 },
        max_height: if has_hw { 2160 } else { 1080 },
        max_fps: if has_hw { 60 } else { 30 },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gstreamer_registry_probe_succeeds_headlessly() {
        let caps = probe_gstreamer_capabilities().expect("gstreamer::init should succeed");
        assert!(caps.max_width >= 1920);
        assert!(caps.max_height >= 1080);
    }
}
