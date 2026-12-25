//! Live video recording runner backed by `ffmpeg` V4L2 M2M hardware encoding
//! (`hevc_v4l2m2m` / `h264_v4l2m2m` on Qualcomm Iris VPU20 `/dev/video1`), with
//! automatic `libx264` fallback, MP4 display rotation metadata (portrait/landscape),
//! PipeWire/PulseAudio microphone discovery, and zero-copy-ownership background NV12 piping.

use crate::VideoError;
use cam_core::VideoCodec;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, SyncSender};
use std::thread::{self, JoinHandle};
use std::time::Duration;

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
        .args(["-nostdin", "-hide_banner", "-encoders"])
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
    pub audio_recorded: bool,
}

#[derive(Clone, Debug)]
pub struct LiveVideoOptions {
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub bitrate_bps: u32,
    pub codec: VideoCodec,
    pub with_audio: bool,
    /// Display rotation metadata stamped in MP4 `tkhd` (`0`, `90`, `180`, or `270`).
    pub rotation_deg: u32,
}

enum PipeMsg {
    Nv12(Vec<u8>),
    Rgba8(Vec<u8>),
}

/// Fast fixed-point BT.709 tight RGBA8 -> NV12 conversion (no padding).
fn rgba8_to_nv12_tight_fast(rgba8: &[u8], width: u32, height: u32, out: &mut Vec<u8>) {
    let w = width as usize;
    let h = height as usize;
    let y_size = w * h;
    let total = y_size + y_size / 2;
    out.resize(total, 128);

    for y in 0..h {
        let src = &rgba8[y * w * 4..(y + 1) * w * 4];
        let dst = &mut out[y * w..(y + 1) * w];
        for (dst_px, px) in dst.iter_mut().zip(src.as_chunks::<4>().0) {
            let r = px[0] as i32;
            let g = px[1] as i32;
            let b = px[2] as i32;
            *dst_px = (((47 * r + 157 * g + 16 * b + 128) >> 8) + 16).clamp(16, 235) as u8;
        }
    }

    for y in (0..h).step_by(2) {
        let y2 = (y + 1).min(h - 1);
        let r0 = &rgba8[y * w * 4..(y + 1) * w * 4];
        let r1 = &rgba8[y2 * w * 4..(y2 + 1) * w * 4];
        let uv_dst = &mut out[y_size + (y / 2) * w..y_size + (y / 2) * w + w];
        for x in (0..w).step_by(2) {
            let x2 = (x + 1).min(w - 1);
            let p0 = x * 4;
            let p1 = x2 * 4;
            let r = (r0[p0] as i32 + r0[p1] as i32 + r1[p0] as i32 + r1[p1] as i32 + 2) >> 2;
            let g =
                (r0[p0 + 1] as i32 + r0[p1 + 1] as i32 + r1[p0 + 1] as i32 + r1[p1 + 1] as i32 + 2)
                    >> 2;
            let b =
                (r0[p0 + 2] as i32 + r0[p1 + 2] as i32 + r1[p0 + 2] as i32 + r1[p1 + 2] as i32 + 2)
                    >> 2;
            uv_dst[x] = (((-26 * r - 87 * g + 112 * b + 128) >> 8) + 128).clamp(16, 240) as u8;
            uv_dst[x + 1] = (((112 * r - 102 * g - 10 * b + 128) >> 8) + 128).clamp(16, 240) as u8;
        }
    }
}

pub(crate) fn pulse_socket_available() -> bool {
    if std::env::var_os("PULSE_SERVER").is_some() {
        return true;
    }
    if let Ok(xdg) = std::env::var("XDG_RUNTIME_DIR") {
        if Path::new(&xdg).join("pulse/native").exists() {
            return true;
        }
    }
    false
}

/// Ranks PulseAudio/PipeWire `pactl list short sources` output, preferring a
/// dedicated stereo camcorder microphone (`CamcorderMic`) when exposed by UCM2,
/// then secondary/stereo capture sources, cleanly falling back to `HiFi__Mic1__source`
/// or any non-monitor `alsa_input.*` hardware microphone.
pub fn select_preferred_mic_source(pactl_short_sources: &str) -> String {
    let mut best: Option<(u8, String)> = None;
    for line in pactl_short_sources.lines() {
        let mut cols = line.split_whitespace();
        let _idx = cols.next();
        let Some(name) = cols.next() else {
            continue;
        };
        if !name.starts_with("alsa_input.") || name.ends_with(".monitor") {
            continue;
        }
        let lower = name.to_ascii_lowercase();
        let rank = if lower.contains("camcordermic") || lower.contains("camcorder") {
            0
        } else if lower.contains("stereo") || lower.contains("mic2") {
            1
        } else if lower.contains("mic1") {
            2
        } else {
            3
        };
        if best.as_ref().is_none_or(|(best_r, _)| rank < *best_r) {
            best = Some((rank, name.to_string()));
        }
    }
    best.map_or_else(|| "default".to_string(), |(_, name)| name)
}

/// Discovers the real hardware microphone source in PipeWire/PulseAudio
/// (preferring stereo `CamcorderMic` over `HiFi__Mic1__source`, never `.monitor`).
pub(crate) fn detect_pulse_mic_source() -> String {
    if let Ok(out) = Command::new("pactl")
        .args(["list", "short", "sources"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
    {
        let text = String::from_utf8_lossy(&out.stdout);
        return select_preferred_mic_source(&text);
    }
    "default".to_string()
}

/// Active live video recording process ingesting NV12 or RGBA8 frames via a
/// dedicated background worker thread so encoding never stalls camera capture.
pub struct LiveVideoRecorder {
    child: Child,
    tx: Option<SyncSender<PipeMsg>>,
    writer_handle: Option<JoinHandle<Result<u64, String>>>,
    output_path: PathBuf,
    encoder: FfmpegEncoder,
    width: u32,
    height: u32,
    fps: u32,
    audio_recorded: bool,
    frames_submitted: u64,
}

impl LiveVideoRecorder {
    pub fn start(
        output_path: impl AsRef<Path>,
        width: u32,
        height: u32,
        fps: u32,
        bitrate_bps: u32,
        codec: VideoCodec,
        with_audio: bool,
    ) -> Result<Self, VideoError> {
        Self::start_with_options(
            output_path,
            &LiveVideoOptions {
                width,
                height,
                fps,
                bitrate_bps,
                codec,
                with_audio,
                rotation_deg: 0,
            },
        )
    }

    pub fn start_with_options(
        output_path: impl AsRef<Path>,
        opts: &LiveVideoOptions,
    ) -> Result<Self, VideoError> {
        let mut encoder = select_ffmpeg_encoder(opts.codec)?;
        if encoder.is_hardware()
            && !opts.width.is_multiple_of(128)
            && probe_ffmpeg_encoders().contains(&FfmpegEncoder::LibX264)
        {
            encoder = FfmpegEncoder::LibX264;
        }
        Self::start_with_encoder_options(output_path, opts, encoder)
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
        Self::start_with_encoder_options(
            output_path,
            &LiveVideoOptions {
                width,
                height,
                fps,
                bitrate_bps,
                codec: VideoCodec::Hevc,
                with_audio,
                rotation_deg: 0,
            },
            encoder,
        )
    }

    fn spawn_ffmpeg(
        path: &Path,
        opts: &LiveVideoOptions,
        encoder: FfmpegEncoder,
        use_audio: bool,
    ) -> Result<Child, VideoError> {
        let width = opts.width;
        let height = opts.height;
        let size_arg = format!("{width}x{height}");
        let fps = opts.fps.clamp(10, 60);
        let fps_arg = fps.to_string();
        let gop_arg = fps.to_string();
        let bitrate_arg = format!("{}k", (opts.bitrate_bps / 1000).clamp(1000, 80_000));

        let mut cmd = Command::new("ffmpeg");
        cmd.args([
            "-nostdin",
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
        if use_audio {
            // NOTE: Do NOT pass `-thread_queue_size` before `-f pulse` on FFmpeg 9.x
            // (FFmpeg 9.1 rejects it with exit 234 on PulseAudio input URLs).
            let mic_src = detect_pulse_mic_source();
            cmd.args(["-f", "pulse", "-ac", "2", "-ar", "48000", "-i", &mic_src]);
        }
        cmd.args([
            "-c:v",
            encoder.as_ffmpeg_name(),
            "-b:v",
            &bitrate_arg,
            "-g",
            &gop_arg,
            "-pix_fmt",
            "nv12",
        ]);
        if encoder == FfmpegEncoder::LibX264 {
            cmd.args(["-preset", "ultrafast", "-tune", "zerolatency"]);
        }
        if use_audio {
            cmd.args([
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-af",
                "highpass=f=80,alimiter=limit=0.95:attack=5:release=50",
                "-shortest",
            ]);
        }
        let rot = opts.rotation_deg % 360;
        if rot != 0 {
            let rot_arg = format!("rotate={rot}");
            cmd.args(["-metadata:s:v:0", &rot_arg]);
        }
        let movflags = if encoder.is_hardware() {
            "+faststart"
        } else {
            "+frag_keyframe+empty_moov+default_base_moof"
        };
        cmd.args(["-movflags", movflags, path.to_string_lossy().as_ref()]);
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());

        cmd.spawn()
            .map_err(|e| VideoError::GStreamer(format!("failed to spawn ffmpeg: {e}")))
    }

    pub fn start_with_encoder_options(
        output_path: impl AsRef<Path>,
        opts: &LiveVideoOptions,
        encoder: FfmpegEncoder,
    ) -> Result<Self, VideoError> {
        let width = opts.width;
        let height = opts.height;
        if width < 96 || height < 96 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
            return Err(VideoError::InvalidProfile(format!(
                "invalid live recording geometry {width}x{height} (must be even and >=96)"
            )));
        }
        let path = output_path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }

        let want_audio = opts.with_audio && pulse_socket_available();
        let mut audio_recorded = want_audio;
        let mut child = Self::spawn_ffmpeg(&path, opts, encoder, want_audio)?;

        // Quick 80ms health check: if PulseAudio input fails immediately on a system
        // without a working mic, cleanly fall back to video-only instead of silently failing.
        if want_audio {
            thread::sleep(Duration::from_millis(80));
            if let Ok(Some(_early_exit)) = child.try_wait() {
                let _ = child.wait_with_output();
                audio_recorded = false;
                child = Self::spawn_ffmpeg(&path, opts, encoder, false)?;
            }
        }

        let mut stdin: ChildStdin = child
            .stdin
            .take()
            .ok_or_else(|| VideoError::GStreamer("ffmpeg stdin unavailable".into()))?;

        let (tx, rx) = mpsc::sync_channel::<PipeMsg>(4);
        let writer_handle = thread::spawn(move || -> Result<u64, String> {
            let mut written = 0u64;
            let mut scratch = Vec::new();
            while let Ok(msg) = rx.recv() {
                match msg {
                    PipeMsg::Nv12(buf) => {
                        stdin
                            .write_all(&buf)
                            .map_err(|e| format!("ffmpeg pipe write failed: {e}"))?;
                    }
                    PipeMsg::Rgba8(rgba) => {
                        rgba8_to_nv12_tight_fast(&rgba, width, height, &mut scratch);
                        stdin
                            .write_all(&scratch)
                            .map_err(|e| format!("ffmpeg pipe write failed: {e}"))?;
                    }
                }
                written += 1;
            }
            let _ = stdin.flush();
            Ok(written)
        });

        Ok(Self {
            child,
            tx: Some(tx),
            writer_handle: Some(writer_handle),
            output_path: path,
            encoder,
            width,
            height,
            fps: opts.fps.clamp(10, 60),
            audio_recorded,
            frames_submitted: 0,
        })
    }

    pub fn encoder(&self) -> FfmpegEncoder {
        self.encoder
    }

    pub fn audio_recorded(&self) -> bool {
        self.audio_recorded
    }

    pub fn frames_written(&self) -> u64 {
        self.frames_submitted
    }

    pub fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    pub fn fps(&self) -> u32 {
        self.fps
    }

    /// Moves an already-owned tight NV12 buffer (`width * height * 3 / 2` bytes)
    /// into the encoder worker with zero extra CPU copy.
    pub fn push_nv12_owned(&mut self, nv12_tight: Vec<u8>) -> Result<(), VideoError> {
        let expected = (self.width as usize) * (self.height as usize) * 3 / 2;
        if nv12_tight.len() != expected {
            return Err(VideoError::Nv12Contract(format!(
                "expected {expected} tight NV12 bytes for {}x{}, got {}",
                self.width,
                self.height,
                nv12_tight.len()
            )));
        }
        let Some(tx) = self.tx.as_ref() else {
            return Err(VideoError::GStreamer(
                "recorder stdin already closed".into(),
            ));
        };
        tx.send(PipeMsg::Nv12(nv12_tight))
            .map_err(|_| VideoError::GStreamer("encoder thread terminated".into()))?;
        self.frames_submitted += 1;
        Ok(())
    }

    /// Writes one tight NV12 frame slice (`width * height * 3 / 2` bytes).
    pub fn push_nv12(&mut self, nv12_tight: &[u8]) -> Result<(), VideoError> {
        self.push_nv12_owned(nv12_tight.to_vec())
    }

    /// Queues one RGBA8 frame (`width * height * 4` bytes) for off-thread fast
    /// fixed-point NV12 conversion & hardware encoding.
    pub fn push_rgba8(&mut self, rgba8: Vec<u8>) -> Result<(), VideoError> {
        let expected = (self.width as usize) * (self.height as usize) * 4;
        if rgba8.len() != expected {
            return Err(VideoError::Nv12Contract(format!(
                "expected {expected} RGBA8 bytes for {}x{}, got {}",
                self.width,
                self.height,
                rgba8.len()
            )));
        }
        let Some(tx) = self.tx.as_ref() else {
            return Err(VideoError::GStreamer(
                "recorder stdin already closed".into(),
            ));
        };
        tx.send(PipeMsg::Rgba8(rgba8))
            .map_err(|_| VideoError::GStreamer("encoder thread terminated".into()))?;
        self.frames_submitted += 1;
        Ok(())
    }

    /// Finalizes the MP4 container and waits for `ffmpeg` to flush cleanly.
    pub fn finish(mut self) -> Result<RecordingSummary, VideoError> {
        drop(self.tx.take());
        let writer_res = self
            .writer_handle
            .take()
            .map(|h| {
                h.join()
                    .unwrap_or_else(|_| Err("encoder thread panicked".into()))
            })
            .transpose()
            .map_err(VideoError::GStreamer)?;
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
            frames_written: writer_res.unwrap_or(self.frames_submitted),
            bytes_on_disk,
            audio_recorded: self.audio_recorded,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_returns_known_variant_list() {
        let list = probe_ffmpeg_encoders();
        for enc in &list {
            assert!(!enc.as_ffmpeg_name().is_empty());
        }
    }

    #[test]
    fn fast_rgba_to_nv12_produces_exact_tight_size() {
        let rgba = vec![128u8; 64 * 48 * 4];
        let mut out = Vec::new();
        rgba8_to_nv12_tight_fast(&rgba, 64, 48, &mut out);
        assert_eq!(out.len(), 64 * 48 * 3 / 2);
    }

    #[test]
    fn mic_source_selection_prefers_camcorder_mic_and_falls_back_to_mic1() {
        let with_camcorder = "\
42\talsa_output.platform-sound.HiFi__Speaker__sink.monitor\tPipeWire\ts16le 2ch 48000Hz\tIDLE
51\talsa_input.platform-sound.HiFi__Mic1__source\tPipeWire\ts16le 2ch 48000Hz\tSUSPENDED
52\talsa_input.platform-sound.HiFi__CamcorderMic__source\tPipeWire\ts16le 2ch 48000Hz\tSUSPENDED
";
        assert_eq!(
            select_preferred_mic_source(with_camcorder),
            "alsa_input.platform-sound.HiFi__CamcorderMic__source"
        );

        let fallback_mic1 = "\
42\talsa_output.platform-sound.HiFi__Speaker__sink.monitor\tPipeWire\ts16le 2ch 48000Hz\tIDLE
51\talsa_input.platform-sound.HiFi__Mic1__source\tPipeWire\ts16le 2ch 48000Hz\tSUSPENDED
";
        assert_eq!(
            select_preferred_mic_source(fallback_mic1),
            "alsa_input.platform-sound.HiFi__Mic1__source"
        );
        assert_eq!(select_preferred_mic_source(""), "default");
    }
}
