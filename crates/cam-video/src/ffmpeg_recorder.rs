//! Live video recording runner backed by `ffmpeg` V4L2 M2M hardware encoding
//! (`h264_v4l2m2m` / `hevc_v4l2m2m` on Qualcomm Iris VPU20 `/dev/video4`), with
//! automatic fallback to `libx264` and crash-resilient fragmented fMP4 output.

use crate::VideoError;
use cam_core::VideoCodec;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};

/// Available `ffmpeg` encoder selection discovered on the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FfmpegEncoder {
    H264V4l2M2m,
    HevcV4l2M2m,
    LibX264,
}

impl FfmpegEncoder {
    pub const fn as_ffmpeg_name(self) -> &'static str {
        match self {
            Self::H264V4l2M2m => "h264_v4l2m2m",
            Self::HevcV4l2M2m => "hevc_v4l2m2m",
            Self::LibX264 => "libx264",
        }
    }

    pub const fn is_hardware(self) -> bool {
        matches!(self, Self::H264V4l2M2m | Self::HevcV4l2M2m)
    }
}

/// Probes whether `ffmpeg` is installed and which hardware/software encoders it supports.
pub fn probe_ffmpeg_encoders() -> Vec<FfmpegEncoder> {
    let Ok(out) = Command::new("ffmpeg")
        .args(["-hide_banner", "-encoders"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
    else {
        return Vec::new();
    };
    let text = String::from_utf8_lossy(&out.stdout);
    let mut found = Vec::new();
    if text.contains("h264_v4l2m2m") {
        found.push(FfmpegEncoder::H264V4l2M2m);
    }
    if text.contains("hevc_v4l2m2m") {
        found.push(FfmpegEncoder::HevcV4l2M2m);
    }
    if text.contains("libx264") {
        found.push(FfmpegEncoder::LibX264);
    }
    found
}

/// Picks the preferred encoder for `codec`, favoring Qualcomm Iris VPU20 V4L2 M2M.
pub fn select_ffmpeg_encoder(codec: VideoCodec) -> Result<FfmpegEncoder, VideoError> {
    let available = probe_ffmpeg_encoders();
    let preferred = match codec {
        VideoCodec::Hevc => [
            FfmpegEncoder::HevcV4l2M2m,
            FfmpegEncoder::H264V4l2M2m,
            FfmpegEncoder::LibX264,
        ],
        VideoCodec::H264 => [
            FfmpegEncoder::H264V4l2M2m,
            FfmpegEncoder::LibX264,
            FfmpegEncoder::HevcV4l2M2m,
        ],
    };
    preferred
        .into_iter()
        .find(|enc| available.contains(enc))
        .ok_or(VideoError::NoEncoder(codec))
}

#[derive(Clone, Debug)]
pub struct RecordingSummary {
    pub output_path: PathBuf,
    pub encoder: FfmpegEncoder,
    pub frames_written: u64,
    pub bytes_on_disk: u64,
}

/// Active live video recording process ingesting packed RGBA8 (or tight NV12)
/// frames via stdin pipe into `ffmpeg`.
pub struct LiveVideoRecorder {
    child: Child,
    stdin: Option<ChildStdin>,
    output_path: PathBuf,
    encoder: FfmpegEncoder,
    width: u32,
    height: u32,
    frames_written: u64,
}

impl LiveVideoRecorder {
    /// Starts a live fragmented fMP4 recording session at `width x height @ fps`.
    /// When `with_audio` is true, attempts to capture PipeWire/PulseAudio default input.
    pub fn start(
        output_path: impl AsRef<Path>,
        width: u32,
        height: u32,
        fps: u32,
        bitrate_bps: u32,
        codec: VideoCodec,
        with_audio: bool,
    ) -> Result<Self, VideoError> {
        let mut encoder = select_ffmpeg_encoder(codec)?;
        // Qualcomm Iris VPU20 V4L2 M2M requires 128-byte width & 32-row height alignment
        // for tight NV12 pipe input; fall back cleanly to libx264 for unaligned geometries.
        if encoder.is_hardware()
            && (!width.is_multiple_of(128) || !height.is_multiple_of(32))
            && probe_ffmpeg_encoders().contains(&FfmpegEncoder::LibX264)
        {
            encoder = FfmpegEncoder::LibX264;
        }
        Self::start_with_encoder(
            output_path,
            width,
            height,
            fps,
            bitrate_bps,
            encoder,
            with_audio,
        )
    }

    pub fn start_with_encoder(
        output_path: impl AsRef<Path>,
        width: u32,
        height: u32,
        fps: u32,
        bitrate_bps: u32,
        encoder: FfmpegEncoder,
        with_audio: bool,
    ) -> Result<Self, VideoError> {
        if width < 96 || height < 96 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
            return Err(VideoError::InvalidProfile(format!(
                "invalid live recording geometry {width}x{height} (must be even and >=96)"
            )));
        }
        let path = output_path.as_ref().to_path_buf();
        let size_arg = format!("{width}x{height}");
        let fps_arg = fps.clamp(10, 60).to_string();
        let bitrate_arg = format!("{}k", (bitrate_bps / 1000).clamp(1000, 80_000));

        let mut cmd = Command::new("ffmpeg");
        cmd.args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "nv12",
            "-s:v",
            &size_arg,
            "-r",
            &fps_arg,
            "-i",
            "pipe:0",
        ]);
        if with_audio {
            cmd.args(["-thread_queue_size", "512", "-f", "pulse", "-i", "default"]);
        }
        cmd.args([
            "-c:v",
            encoder.as_ffmpeg_name(),
            "-b:v",
            &bitrate_arg,
            "-pix_fmt",
            "nv12",
        ]);
        if encoder == FfmpegEncoder::LibX264 {
            cmd.args(["-preset", "ultrafast", "-tune", "zerolatency"]);
        }
        if with_audio {
            cmd.args(["-c:a", "aac", "-b:a", "128k", "-shortest"]);
        }
        // Avoid `+empty_moov` with V4L2 M2M encoders: their initial extradata packet
        // breaks AVCC/HVCC sample conversion when the moov box is written empty.
        let movflags = if encoder.is_hardware() {
            "+faststart"
        } else {
            "+frag_keyframe+empty_moov+default_base_moof"
        };
        cmd.args(["-movflags", movflags, path.to_string_lossy().as_ref()]);
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());

        let mut child = cmd
            .spawn()
            .map_err(|e| VideoError::GStreamer(format!("failed to spawn ffmpeg: {e}")))?;
        let stdin = child.stdin.take();

        Ok(Self {
            child,
            stdin,
            output_path: path,
            encoder,
            width,
            height,
            frames_written: 0,
        })
    }

    pub fn encoder(&self) -> FfmpegEncoder {
        self.encoder
    }

    pub fn frames_written(&self) -> u64 {
        self.frames_written
    }

    pub fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Writes one tight (1x1-aligned) NV12 frame (`width * height * 3 / 2` bytes).
    pub fn push_nv12(&mut self, nv12_tight: &[u8]) -> Result<(), VideoError> {
        let expected = (self.width as usize) * (self.height as usize) * 3 / 2;
        if nv12_tight.len() != expected {
            return Err(VideoError::Nv12Contract(format!(
                "expected {expected} tight NV12 bytes for {}x{}, got {}",
                self.width,
                self.height,
                nv12_tight.len()
            )));
        }
        let Some(stdin) = self.stdin.as_mut() else {
            return Err(VideoError::GStreamer(
                "recorder stdin already closed".into(),
            ));
        };
        stdin
            .write_all(nv12_tight)
            .map_err(|e| VideoError::GStreamer(format!("ffmpeg pipe write failed: {e}")))?;
        self.frames_written += 1;
        Ok(())
    }

    /// Finalizes the fragmented MP4 container and waits for `ffmpeg` to flush cleanly.
    pub fn finish(mut self) -> Result<RecordingSummary, VideoError> {
        drop(self.stdin.take());
        let output = self
            .child
            .wait_with_output()
            .map_err(|e| VideoError::GStreamer(format!("ffmpeg wait failed: {e}")))?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(VideoError::GStreamer(format!(
                "ffmpeg ({}) exited {}: {}",
                self.encoder.as_ffmpeg_name(),
                output.status,
                stderr.trim()
            )));
        }
        let bytes_on_disk = std::fs::metadata(&self.output_path)
            .map(|m| m.len())
            .unwrap_or(0);
        Ok(RecordingSummary {
            output_path: self.output_path,
            encoder: self.encoder,
            frames_written: self.frames_written,
            bytes_on_disk,
        })
    }
}
