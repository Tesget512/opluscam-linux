//! Native Linux V4L2 M2M zero-copy hardware video encoder targeting Qualcomm
//! Iris VPU20 (`/dev/video1`, `qcom-iris-encoder` / `qcom-venus`) via
//! `V4L2_MEMORY_DMABUF` (direct from Vulkan GPU NV12 ring) or `V4L2_MEMORY_MMAP`,
//! paired with an ultra-lightweight `ffmpeg -c:v copy` MP4 + PipeWire AAC remuxer.
//!
//! Eliminates the 746 MB/s 4K60 CPU readback & stdin raw-NV12 pipe bottleneck by
//! passing only ~4 MB/s of hardware-compressed H.265/H.264 Annex-B NAL packets
//! into the MP4 container muxer.

use cam_core::VideoCodec;
use std::path::PathBuf;

/// Discovered V4L2 M2M hardware encoder node metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct V4l2M2mEncoderInfo {
    pub device_path: PathBuf,
    pub driver: String,
    pub card: String,
    pub supports_h264: bool,
    pub supports_hevc: bool,
}

/// Negotiated OUTPUT_MPLANE NV12 buffer geometry required by the hardware encoder
/// (e.g. 128x32-aligned Qualcomm Iris VPU20).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct V4l2M2mNv12Geometry {
    pub visible_width: u32,
    pub visible_height: u32,
    pub stride_bytes: u32,
    pub aligned_height: u32,
    pub plane_sizeimage: usize,
    pub slot_count: usize,
}

/// Computes the exact V4L2 M2M NV12 plane geometry from driver-reported `bytesperline`
/// and `sizeimage` so Vulkan writes directly into Iris VPU20's expected layout.
pub fn compute_m2m_nv12_geometry(
    visible_width: u32,
    visible_height: u32,
    driver_bytesperline: u32,
    driver_sizeimage: u32,
    slot_count: usize,
) -> V4l2M2mNv12Geometry {
    let stride = driver_bytesperline.max(cam_isp::align_up(visible_width, 128));
    let align32_h = cam_isp::align_up(visible_height, 32);
    let need_align32 = (stride as usize) * (align32_h as usize) * 3 / 2;
    let aligned_height = if (driver_sizeimage as usize) >= need_align32 || driver_sizeimage == 0 {
        align32_h
    } else {
        // Fallback when driver reports tight height without 32-row padding.
        let max_rows = ((driver_sizeimage as usize) * 2) / (3 * (stride as usize).max(1));
        (max_rows as u32).max(visible_height)
    };
    let plane_sizeimage =
        (driver_sizeimage as usize).max((stride as usize) * (aligned_height as usize) * 3 / 2);
    V4l2M2mNv12Geometry {
        visible_width,
        visible_height,
        stride_bytes: stride,
        aligned_height,
        plane_sizeimage,
        slot_count,
    }
}

/// Builds the `ffmpeg` CLI argument list for zero-reencode Annex-B bitstream -> MP4
/// remuxing (`-c:v copy`). Places `-display_rotation:v:0` strictly BEFORE `-i pipe:0`
/// (FFmpeg requires `display_rotation` as an input option), omits `-thread_queue_size`
/// before `-f pulse` for FFmpeg 9.x compatibility, and avoids `-use_wallclock_as_timestamps`
/// (which triggers ~700ms periodic PulseAudio interleave stalls on live hardware).
pub fn build_bitstream_remuxer_args(
    output_path: &std::path::Path,
    codec: VideoCodec,
    fps: u32,
    rotation_deg: u32,
    mic_source: Option<&str>,
) -> Vec<String> {
    let in_fmt = match codec {
        VideoCodec::Hevc => "hevc",
        VideoCodec::H264 => "h264",
    };
    let fps_str = fps.max(1).to_string();
    let mut args = vec![
        "-nostdin".into(),
        "-hide_banner".into(),
        "-loglevel".into(),
        "error".into(),
        "-y".into(),
        "-fflags".into(),
        "+genpts".into(),
        "-r".into(),
        fps_str.clone(),
        "-f".into(),
        in_fmt.into(),
        "-framerate".into(),
        fps_str,
    ];
    let norm_rot = rotation_deg % 360;
    if norm_rot != 0 {
        let display_rot = (360 - norm_rot) % 360;
        args.push("-display_rotation:v:0".into());
        args.push(display_rot.to_string());
    }
    args.push("-i".into());
    args.push("pipe:0".into());
    if let Some(mic_src) = mic_source {
        // NOTE: Do NOT pass `-thread_queue_size` before `-f pulse` on FFmpeg 9.x
        // (FFmpeg 9.1 rejects it with exit 234 on PulseAudio input URLs) and do NOT
        // pass `-use_wallclock_as_timestamps 1` (causes periodic ~700ms mux stalls).
        args.extend([
            "-f".into(),
            "pulse".into(),
            "-ac".into(),
            "2".into(),
            "-ar".into(),
            "48000".into(),
            "-i".into(),
            mic_src.into(),
        ]);
    }
    args.extend(["-map".into(), "0:v:0".into(), "-c:v".into(), "copy".into()]);
    if mic_source.is_some() {
        args.extend([
            "-map".into(),
            "1:a:0".into(),
            "-c:a".into(),
            "aac".into(),
            "-b:a".into(),
            "128k".into(),
            "-af".into(),
            "highpass=f=80,alimiter=limit=0.95:attack=5:release=50,aresample=async=1:first_pts=0"
                .into(),
            "-shortest".into(),
        ]);
    }
    args.extend([
        "-avoid_negative_ts".into(),
        "make_zero".into(),
        "-max_interleave_delta".into(),
        "500000".into(),
        "-movflags".into(),
        "+faststart+frag_keyframe+empty_moov".into(),
        "-f".into(),
        "mp4".into(),
        output_path.to_string_lossy().into_owned(),
    ]);
    args
}

#[cfg(target_os = "linux")]
mod linux_impl {
    use super::*;
    use crate::ffmpeg_recorder::{
        detect_pulse_mic_source, pulse_socket_available, FfmpegEncoder, LiveVideoOptions,
        RecordingSummary,
    };
    use crate::VideoError;
    use std::ffi::CStr;
    use std::fs::{File, OpenOptions};
    use std::io::{self, Write};
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::OpenOptionsExt;
    use std::path::Path;
    use std::process::{Child, ChildStdin, Command, Stdio};
    use std::sync::mpsc::{self, SyncSender, TrySendError};
    use std::sync::{Arc, Mutex};
    use std::thread::{self, JoinHandle};
    use std::time::{Duration, Instant};

    const IOC_NRBITS: u32 = 8;
    const IOC_TYPEBITS: u32 = 8;
    const IOC_SIZEBITS: u32 = 14;
    const IOC_NRSHIFT: u32 = 0;
    const IOC_TYPESHIFT: u32 = IOC_NRSHIFT + IOC_NRBITS;
    const IOC_SIZESHIFT: u32 = IOC_TYPESHIFT + IOC_TYPEBITS;
    const IOC_DIRSHIFT: u32 = IOC_SIZESHIFT + IOC_SIZEBITS;
    const IOC_WRITE: u32 = 1;
    const IOC_READ: u32 = 2;

    const fn ioc(dir: u32, ty: u8, nr: u8, size: usize) -> libc::c_ulong {
        (((dir) << IOC_DIRSHIFT)
            | ((ty as u32) << IOC_TYPESHIFT)
            | ((nr as u32) << IOC_NRSHIFT)
            | ((size as u32) << IOC_SIZESHIFT)) as libc::c_ulong
    }
    const fn ior(ty: u8, nr: u8, size: usize) -> libc::c_ulong {
        ioc(IOC_READ, ty, nr, size)
    }
    const fn iow(ty: u8, nr: u8, size: usize) -> libc::c_ulong {
        ioc(IOC_WRITE, ty, nr, size)
    }
    const fn iowr(ty: u8, nr: u8, size: usize) -> libc::c_ulong {
        ioc(IOC_READ | IOC_WRITE, ty, nr, size)
    }

    const fn fourcc(code: &[u8; 4]) -> u32 {
        (code[0] as u32)
            | ((code[1] as u32) << 8)
            | ((code[2] as u32) << 16)
            | ((code[3] as u32) << 24)
    }

    const V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE: u32 = 9;
    const V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE: u32 = 10;
    const V4L2_MEMORY_MMAP: u32 = 1;
    const V4L2_MEMORY_DMABUF: u32 = 4;
    const V4L2_FIELD_NONE: u32 = 1;
    const V4L2_COLORSPACE_REC709: u32 = 3;
    const V4L2_CAP_VIDEO_M2M_MPLANE: u32 = 0x0000_4000;
    const V4L2_CAP_DEVICE_CAPS: u32 = 0x8000_0000;
    const V4L2_BUF_FLAG_LAST: u32 = 0x0010_0000;
    const V4L2_SEL_TGT_CROP: u32 = 0x0000;
    const V4L2_ENC_CMD_STOP: u32 = 1;

    const V4L2_PIX_FMT_NV12: u32 = fourcc(b"NV12");
    const V4L2_PIX_FMT_H264: u32 = fourcc(b"H264");
    const V4L2_PIX_FMT_HEVC: u32 = fourcc(b"HEVC");

    const V4L2_CID_MPEG_VIDEO_GOP_SIZE: u32 = 0x0099_09cb;
    const V4L2_CID_MPEG_VIDEO_BITRATE_MODE: u32 = 0x0099_09ce;
    const V4L2_CID_MPEG_VIDEO_BITRATE: u32 = 0x0099_09cf;
    const V4L2_CID_MPEG_VIDEO_HEADER_MODE: u32 = 0x0099_09e8;
    const V4L2_CID_MPEG_VIDEO_PREPEND_SPSPPS_TO_IDR: u32 = 0x0099_0a24;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct V4l2Capability {
        driver: [u8; 16],
        card: [u8; 32],
        bus_info: [u8; 32],
        version: u32,
        capabilities: u32,
        device_caps: u32,
        reserved: [u32; 3],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct V4l2FmtDesc {
        index: u32,
        kind: u32,
        flags: u32,
        description: [u8; 32],
        pixelformat: u32,
        mbus_code: u32,
        reserved: [u32; 3],
    }

    #[repr(C, packed)]
    #[derive(Clone, Copy, Default)]
    struct V4l2PlanePixFormat {
        sizeimage: u32,
        bytesperline: u32,
        reserved: [u16; 6],
    }

    #[repr(C, packed)]
    #[derive(Clone, Copy, Default)]
    struct V4l2PixFormatMplane {
        width: u32,
        height: u32,
        pixelformat: u32,
        field: u32,
        colorspace: u32,
        planes: [V4l2PlanePixFormat; 8],
        num_planes: u8,
        flags: u8,
        ycbcr_enc: u8,
        quantization: u8,
        xfer_func: u8,
        reserved: [u8; 7],
    }

    #[repr(C)]
    struct V4l2Format {
        kind: u32,
        _pad: u32,
        pix: V4l2PixFormatMplane,
        _rest: [u8; 200 - std::mem::size_of::<V4l2PixFormatMplane>()],
        _align: [u64; 0],
    }

    #[repr(C)]
    #[derive(Default)]
    struct V4l2RequestBuffers {
        count: u32,
        kind: u32,
        memory: u32,
        capabilities: u32,
        flags: u8,
        reserved: [u8; 3],
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct V4l2Plane {
        bytesused: u32,
        length: u32,
        /// Union `{ mem_offset: u32, userptr: ulong, fd: i32 }` (little-endian low 32 bits).
        m: u64,
        data_offset: u32,
        reserved: [u32; 11],
    }

    #[repr(C)]
    struct V4l2Buffer {
        index: u32,
        kind: u32,
        bytesused: u32,
        flags: u32,
        field: u32,
        timestamp: libc::timeval,
        timecode: [u32; 4],
        sequence: u32,
        memory: u32,
        planes: *mut V4l2Plane,
        length: u32,
        reserved2: u32,
        request_fd: i32,
    }

    #[repr(C)]
    struct V4l2OutputParm {
        capability: u32,
        outputmode: u32,
        timeperframe_num: u32,
        timeperframe_den: u32,
        extendedmode: u32,
        writebuffers: u32,
        reserved: [u32; 4],
    }

    #[repr(C)]
    struct V4l2StreamParm {
        kind: u32,
        output: V4l2OutputParm,
        _rest: [u8; 200 - std::mem::size_of::<V4l2OutputParm>()],
    }

    #[repr(C)]
    #[derive(Default)]
    struct V4l2Selection {
        kind: u32,
        target: u32,
        flags: u32,
        left: i32,
        top: i32,
        width: u32,
        height: u32,
        reserved: [u32; 9],
    }

    #[repr(C)]
    #[derive(Default)]
    struct V4l2EncoderCmd {
        cmd: u32,
        flags: u32,
        raw: [u32; 8],
    }

    #[repr(C)]
    struct V4l2Control {
        id: u32,
        value: i32,
    }

    const _: () = assert!(std::mem::size_of::<V4l2Capability>() == 104);
    const _: () = assert!(std::mem::size_of::<V4l2FmtDesc>() == 64);
    const _: () = assert!(std::mem::size_of::<V4l2PixFormatMplane>() == 192);
    const _: () = assert!(std::mem::size_of::<V4l2Format>() == 208);
    const _: () = assert!(std::mem::size_of::<V4l2RequestBuffers>() == 20);
    const _: () = assert!(std::mem::size_of::<V4l2Plane>() == 64);
    const _: () = assert!(std::mem::size_of::<V4l2StreamParm>() == 204);
    const _: () = assert!(std::mem::size_of::<V4l2Selection>() == 64);
    const _: () = assert!(std::mem::size_of::<V4l2EncoderCmd>() == 40);
    const _: () = assert!(std::mem::size_of::<V4l2Control>() == 8);

    const VIDIOC_QUERYCAP: libc::c_ulong = ior(b'V', 0, std::mem::size_of::<V4l2Capability>());
    const VIDIOC_ENUM_FMT: libc::c_ulong = iowr(b'V', 2, std::mem::size_of::<V4l2FmtDesc>());
    const VIDIOC_S_FMT: libc::c_ulong = iowr(b'V', 5, std::mem::size_of::<V4l2Format>());
    const VIDIOC_REQBUFS: libc::c_ulong = iowr(b'V', 8, std::mem::size_of::<V4l2RequestBuffers>());
    const VIDIOC_QUERYBUF: libc::c_ulong = iowr(b'V', 9, std::mem::size_of::<V4l2Buffer>());
    const VIDIOC_QBUF: libc::c_ulong = iowr(b'V', 15, std::mem::size_of::<V4l2Buffer>());
    const VIDIOC_DQBUF: libc::c_ulong = iowr(b'V', 17, std::mem::size_of::<V4l2Buffer>());
    const VIDIOC_STREAMON: libc::c_ulong = iow(b'V', 18, std::mem::size_of::<u32>());
    const VIDIOC_STREAMOFF: libc::c_ulong = iow(b'V', 19, std::mem::size_of::<u32>());
    const VIDIOC_S_PARM: libc::c_ulong = iowr(b'V', 22, std::mem::size_of::<V4l2StreamParm>());
    const VIDIOC_S_CTRL: libc::c_ulong = iowr(b'V', 28, std::mem::size_of::<V4l2Control>());
    const VIDIOC_ENCODER_CMD: libc::c_ulong = iowr(b'V', 77, std::mem::size_of::<V4l2EncoderCmd>());
    const VIDIOC_S_SELECTION: libc::c_ulong = iowr(b'V', 95, std::mem::size_of::<V4l2Selection>());

    fn ioctl_call<T>(file: &File, req: libc::c_ulong, arg: &mut T) -> io::Result<()> {
        loop {
            let ret = unsafe { libc::ioctl(file.as_raw_fd(), req as _, arg as *mut T) };
            if ret == 0 {
                return Ok(());
            }
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            return Err(err);
        }
    }

    fn cstr_from_bytes(buf: &[u8]) -> String {
        let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        CStr::from_bytes_with_nul(&buf[..=end.min(buf.len() - 1)])
            .map(|c| c.to_string_lossy().into_owned())
            .unwrap_or_else(|_| String::from_utf8_lossy(&buf[..end]).into_owned())
    }

    fn set_ctrl(file: &File, id: u32, value: i32) {
        let mut ctrl = V4l2Control { id, value };
        let _ = ioctl_call(file, VIDIOC_S_CTRL, &mut ctrl);
    }

    fn enum_supports_pixfmt(file: &File, kind: u32, pixfmt: u32) -> bool {
        for index in 0..32u32 {
            let mut desc = V4l2FmtDesc {
                index,
                kind,
                flags: 0,
                description: [0; 32],
                pixelformat: 0,
                mbus_code: 0,
                reserved: [0; 3],
            };
            if ioctl_call(file, VIDIOC_ENUM_FMT, &mut desc).is_err() {
                break;
            }
            if desc.pixelformat == pixfmt {
                return true;
            }
        }
        false
    }

    /// Auto-discovers a Linux V4L2 M2M hardware encoder (preferring Qualcomm Iris
    /// VPU20 `/dev/video1` / `qcom-iris` / `venus`).
    pub fn probe_v4l2_m2m_encoder(codec: VideoCodec) -> Option<V4l2M2mEncoderInfo> {
        // Check `/dev/video1` first (Qualcomm SM8450 Iris VPU20 encoder node), then scan 0..=33.
        let mut candidates = Vec::with_capacity(35);
        candidates.push(PathBuf::from("/dev/video1"));
        for idx in 0..=33u32 {
            if idx != 1 {
                candidates.push(PathBuf::from(format!("/dev/video{idx}")));
            }
        }

        let mut best: Option<V4l2M2mEncoderInfo> = None;
        for path in candidates {
            let Ok(file) = OpenOptions::new()
                .read(true)
                .write(true)
                .custom_flags(libc::O_NONBLOCK)
                .open(&path)
            else {
                continue;
            };
            let mut cap: V4l2Capability = unsafe { std::mem::zeroed() };
            if ioctl_call(&file, VIDIOC_QUERYCAP, &mut cap).is_err() {
                continue;
            }
            let effective_caps = if (cap.capabilities & V4L2_CAP_DEVICE_CAPS) != 0 {
                cap.device_caps
            } else {
                cap.capabilities
            };
            if (effective_caps & V4L2_CAP_VIDEO_M2M_MPLANE) == 0 {
                continue;
            }
            if !enum_supports_pixfmt(&file, V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE, V4L2_PIX_FMT_NV12) {
                continue;
            }
            let supports_h264 =
                enum_supports_pixfmt(&file, V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE, V4L2_PIX_FMT_H264);
            let supports_hevc =
                enum_supports_pixfmt(&file, V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE, V4L2_PIX_FMT_HEVC);
            let wants_ok = match codec {
                VideoCodec::Hevc => supports_hevc || supports_h264,
                VideoCodec::H264 => supports_h264 || supports_hevc,
            };
            if !wants_ok {
                continue;
            }
            let driver = cstr_from_bytes(&cap.driver);
            let card = cstr_from_bytes(&cap.card);
            let info = V4l2M2mEncoderInfo {
                device_path: path,
                driver: driver.clone(),
                card,
                supports_h264,
                supports_hevc,
            };
            let is_qcom = driver.to_ascii_lowercase().contains("iris")
                || driver.to_ascii_lowercase().contains("venus");
            if is_qcom {
                return Some(info);
            }
            if best.is_none() {
                best = Some(info);
            }
        }
        best
    }

    struct MmapRegion {
        ptr: *mut u8,
        len: usize,
    }

    impl Drop for MmapRegion {
        fn drop(&mut self) {
            if !self.ptr.is_null() && self.len > 0 {
                unsafe {
                    libc::munmap(self.ptr.cast(), self.len);
                }
            }
        }
    }

    unsafe impl Send for MmapRegion {}

    fn spawn_bitstream_remuxer(
        output_path: &Path,
        codec: VideoCodec,
        fps: u32,
        rotation_deg: u32,
        with_audio: bool,
    ) -> Result<(Child, ChildStdin, bool), VideoError> {
        let want_audio = with_audio && pulse_socket_available();
        let mic_src = if want_audio {
            detect_pulse_mic_source()
        } else {
            String::new()
        };

        let spawn_once = |enable_audio: bool| -> io::Result<Child> {
            let mic = if enable_audio {
                Some(mic_src.as_str())
            } else {
                None
            };
            let args = build_bitstream_remuxer_args(output_path, codec, fps, rotation_deg, mic);
            let mut cmd = Command::new("ffmpeg");
            cmd.args(&args);
            cmd.stdin(Stdio::piped())
                .stdout(Stdio::null())
                .stderr(Stdio::piped());
            cmd.spawn()
        };

        let (mut child, audio_ok) = if want_audio {
            match spawn_once(true) {
                Ok(mut c) => {
                    std::thread::sleep(Duration::from_millis(50));
                    if let Ok(Some(_early_exit)) = c.try_wait() {
                        if let Ok(out) = c.wait_with_output() {
                            let err = String::from_utf8_lossy(&out.stderr);
                            if !err.trim().is_empty() {
                                eprintln!(
                                    "opluscam: remuxer audio startup failed ({}), retrying video-only: {}",
                                    out.status,
                                    err.trim()
                                );
                            }
                        }
                        (
                            spawn_once(false).map_err(|e| {
                                VideoError::GStreamer(format!("ffmpeg remuxer spawn failed: {e}"))
                            })?,
                            false,
                        )
                    } else {
                        (c, true)
                    }
                }
                Err(_) => (
                    spawn_once(false).map_err(|e| {
                        VideoError::GStreamer(format!("ffmpeg remuxer spawn failed: {e}"))
                    })?,
                    false,
                ),
            }
        } else {
            (
                spawn_once(false).map_err(|e| {
                    VideoError::GStreamer(format!("ffmpeg remuxer spawn failed: {e}"))
                })?,
                false,
            )
        };

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| VideoError::GStreamer("remuxer stdin unavailable".into()))?;
        Ok((child, stdin, audio_ok))
    }

    /// Native Linux V4L2 M2M hardware encoder supporting both zero-copy
    /// `V4L2_MEMORY_DMABUF` (Vulkan -> Iris VPU20) and `V4L2_MEMORY_MMAP`.
    pub struct V4l2M2mEncoder {
        dev: File,
        codec: VideoCodec,
        use_dmabuf: bool,
        geometry: V4l2M2mNv12Geometry,
        output_mmaps: Vec<MmapRegion>,
        capture_mmaps: Vec<MmapRegion>,
        free_slots: Vec<usize>,
        in_flight: usize,
        remux_child: Option<Child>,
        remux_tx: Option<SyncSender<Vec<u8>>>,
        remux_writer: Option<JoinHandle<()>>,
        remux_err: Arc<Mutex<Option<io::Error>>>,
        output_path: PathBuf,
        audio_recorded: bool,
        frames_submitted: u64,
        bytes_encoded: u64,
        streaming: bool,
    }

    impl V4l2M2mEncoder {
        pub fn open(
            output_path: impl AsRef<Path>,
            opts: &LiveVideoOptions,
            use_dmabuf: bool,
        ) -> Result<Self, VideoError> {
            let info =
                probe_v4l2_m2m_encoder(opts.codec).ok_or(VideoError::NoEncoder(opts.codec))?;
            let actual_codec = match opts.codec {
                VideoCodec::Hevc if info.supports_hevc => VideoCodec::Hevc,
                VideoCodec::H264 if info.supports_h264 => VideoCodec::H264,
                _ if info.supports_hevc => VideoCodec::Hevc,
                _ => VideoCodec::H264,
            };
            let dev = OpenOptions::new()
                .read(true)
                .write(true)
                .custom_flags(libc::O_NONBLOCK)
                .open(&info.device_path)
                .map_err(|e| {
                    VideoError::GStreamer(format!(
                        "open {} failed: {e}",
                        info.device_path.display()
                    ))
                })?;

            // 1. Negotiate CAPTURE_MPLANE compressed bitstream format (HEVC / H264).
            let cap_pixfmt = match actual_codec {
                VideoCodec::Hevc => V4L2_PIX_FMT_HEVC,
                VideoCodec::H264 => V4L2_PIX_FMT_H264,
            };
            let mut cap_fmt: V4l2Format = unsafe { std::mem::zeroed() };
            cap_fmt.kind = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
            cap_fmt.pix.width = opts.width;
            cap_fmt.pix.height = opts.height;
            cap_fmt.pix.pixelformat = cap_pixfmt;
            cap_fmt.pix.field = V4L2_FIELD_NONE;
            cap_fmt.pix.colorspace = V4L2_COLORSPACE_REC709;
            cap_fmt.pix.num_planes = 1;
            let mut cap_planes = [V4l2PlanePixFormat::default(); 8];
            cap_planes[0].sizeimage = (opts.width * opts.height).max(2 * 1024 * 1024);
            cap_fmt.pix.planes = cap_planes;
            ioctl_call(&dev, VIDIOC_S_FMT, &mut cap_fmt).map_err(|e| {
                VideoError::GStreamer(format!("VIDIOC_S_FMT CAPTURE_MPLANE failed: {e}"))
            })?;

            // 2. Negotiate OUTPUT_MPLANE NV12 input format and read back hardware alignment.
            let mut out_fmt: V4l2Format = unsafe { std::mem::zeroed() };
            out_fmt.kind = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
            out_fmt.pix.width = opts.width;
            out_fmt.pix.height = opts.height;
            out_fmt.pix.pixelformat = V4L2_PIX_FMT_NV12;
            out_fmt.pix.field = V4L2_FIELD_NONE;
            out_fmt.pix.colorspace = V4L2_COLORSPACE_REC709;
            out_fmt.pix.num_planes = 1;
            ioctl_call(&dev, VIDIOC_S_FMT, &mut out_fmt).map_err(|e| {
                VideoError::GStreamer(format!("VIDIOC_S_FMT OUTPUT_MPLANE NV12 failed: {e}"))
            })?;

            let out_planes = out_fmt.pix.planes;
            let driver_bpl = out_planes[0].bytesperline;
            let driver_size = out_planes[0].sizeimage;

            // 3. Program visible crop rectangle, framerate, and hardware rate control.
            let mut sel = V4l2Selection {
                kind: V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE,
                target: V4L2_SEL_TGT_CROP,
                width: opts.width,
                height: opts.height,
                ..Default::default()
            };
            let _ = ioctl_call(&dev, VIDIOC_S_SELECTION, &mut sel);

            let mut out_parm: V4l2StreamParm = unsafe { std::mem::zeroed() };
            out_parm.kind = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
            out_parm.output.timeperframe_num = 1;
            out_parm.output.timeperframe_den = opts.fps.max(1);
            let _ = ioctl_call(&dev, VIDIOC_S_PARM, &mut out_parm);

            // Qualcomm Iris VPU20 (`iris_venc_s_param`) maps OUTPUT_MPLANE -> operating_rate
            // and CAPTURE_MPLANE -> frame_rate (which controls BOTH VPU clock/bus scaling
            // AND rate-control bits-per-frame). Without CAPTURE_MPLANE S_PARM, 4K60 stays
            // at DEFAULT_FPS=30, causing 30fps VPU clocks and 2x bitrate (135 Mbps vs 68 Mbps).
            let mut cap_parm: V4l2StreamParm = unsafe { std::mem::zeroed() };
            cap_parm.kind = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
            cap_parm.output.timeperframe_num = 1;
            cap_parm.output.timeperframe_den = opts.fps.max(1);
            let _ = ioctl_call(&dev, VIDIOC_S_PARM, &mut cap_parm);

            set_ctrl(&dev, V4L2_CID_MPEG_VIDEO_BITRATE_MODE, 0); // VBR
            set_ctrl(&dev, V4L2_CID_MPEG_VIDEO_BITRATE, opts.bitrate_bps as i32);
            set_ctrl(&dev, V4L2_CID_MPEG_VIDEO_GOP_SIZE, opts.fps.max(15) as i32);
            set_ctrl(&dev, V4L2_CID_MPEG_VIDEO_HEADER_MODE, 1); // JOINED_WITH_1ST_FRAME
            set_ctrl(&dev, V4L2_CID_MPEG_VIDEO_PREPEND_SPSPPS_TO_IDR, 1);

            // 4. Request OUTPUT_MPLANE buffers (DMABUF or MMAP).
            let out_mem = if use_dmabuf {
                V4L2_MEMORY_DMABUF
            } else {
                V4L2_MEMORY_MMAP
            };
            let mut out_req = V4l2RequestBuffers {
                count: 4,
                kind: V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE,
                memory: out_mem,
                ..Default::default()
            };
            ioctl_call(&dev, VIDIOC_REQBUFS, &mut out_req).map_err(|e| {
                VideoError::GStreamer(format!(
                    "VIDIOC_REQBUFS OUTPUT_MPLANE (mem={out_mem}) failed: {e}"
                ))
            })?;
            let slot_count = (out_req.count as usize).max(2);

            let mut output_mmaps = Vec::new();
            if !use_dmabuf {
                for i in 0..slot_count {
                    let mut plane = V4l2Plane::default();
                    let mut buf: V4l2Buffer = unsafe { std::mem::zeroed() };
                    buf.index = i as u32;
                    buf.kind = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
                    buf.memory = V4L2_MEMORY_MMAP;
                    buf.planes = &mut plane;
                    buf.length = 1;
                    ioctl_call(&dev, VIDIOC_QUERYBUF, &mut buf).map_err(|e| {
                        VideoError::GStreamer(format!("QUERYBUF OUTPUT[{i}] failed: {e}"))
                    })?;
                    let len = plane.length as usize;
                    let off = (plane.m as u32) as libc::off_t;
                    let ptr = unsafe {
                        libc::mmap(
                            std::ptr::null_mut(),
                            len,
                            libc::PROT_READ | libc::PROT_WRITE,
                            libc::MAP_SHARED,
                            dev.as_raw_fd(),
                            off,
                        )
                    };
                    if ptr == libc::MAP_FAILED {
                        return Err(VideoError::GStreamer("mmap OUTPUT buffer failed".into()));
                    }
                    output_mmaps.push(MmapRegion {
                        ptr: ptr.cast(),
                        len,
                    });
                }
            }

            // 5. Request, mmap, and prime CAPTURE_MPLANE bitstream buffers.
            let mut cap_req = V4l2RequestBuffers {
                count: 6,
                kind: V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE,
                memory: V4L2_MEMORY_MMAP,
                ..Default::default()
            };
            ioctl_call(&dev, VIDIOC_REQBUFS, &mut cap_req).map_err(|e| {
                VideoError::GStreamer(format!("VIDIOC_REQBUFS CAPTURE_MPLANE failed: {e}"))
            })?;
            let cap_count = (cap_req.count as usize).max(2);
            let mut capture_mmaps = Vec::with_capacity(cap_count);
            for i in 0..cap_count {
                let mut plane = V4l2Plane::default();
                let mut buf: V4l2Buffer = unsafe { std::mem::zeroed() };
                buf.index = i as u32;
                buf.kind = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
                buf.memory = V4L2_MEMORY_MMAP;
                buf.planes = &mut plane;
                buf.length = 1;
                ioctl_call(&dev, VIDIOC_QUERYBUF, &mut buf).map_err(|e| {
                    VideoError::GStreamer(format!("QUERYBUF CAPTURE[{i}] failed: {e}"))
                })?;
                let len = plane.length as usize;
                let off = (plane.m as u32) as libc::off_t;
                let ptr = unsafe {
                    libc::mmap(
                        std::ptr::null_mut(),
                        len,
                        libc::PROT_READ | libc::PROT_WRITE,
                        libc::MAP_SHARED,
                        dev.as_raw_fd(),
                        off,
                    )
                };
                if ptr == libc::MAP_FAILED {
                    return Err(VideoError::GStreamer("mmap CAPTURE buffer failed".into()));
                }
                capture_mmaps.push(MmapRegion {
                    ptr: ptr.cast(),
                    len,
                });
                let mut qplane = V4l2Plane {
                    length: len as u32,
                    ..Default::default()
                };
                let mut qbuf: V4l2Buffer = unsafe { std::mem::zeroed() };
                qbuf.index = i as u32;
                qbuf.kind = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
                qbuf.memory = V4L2_MEMORY_MMAP;
                qbuf.planes = &mut qplane;
                qbuf.length = 1;
                ioctl_call(&dev, VIDIOC_QBUF, &mut qbuf)
                    .map_err(|e| VideoError::GStreamer(format!("QBUF CAPTURE[{i}] failed: {e}")))?;
            }

            // 6. Start both V4L2 M2M queues.
            let mut cap_type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
            ioctl_call(&dev, VIDIOC_STREAMON, &mut cap_type).map_err(|e| {
                VideoError::GStreamer(format!("STREAMON CAPTURE_MPLANE failed: {e}"))
            })?;
            let mut out_type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
            ioctl_call(&dev, VIDIOC_STREAMON, &mut out_type).map_err(|e| {
                let mut c = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
                let _ = ioctl_call(&dev, VIDIOC_STREAMOFF, &mut c);
                VideoError::GStreamer(format!("STREAMON OUTPUT_MPLANE failed: {e}"))
            })?;

            // 7. Spawn zero-reencode MP4 + PipeWire audio remuxer.
            let out_path = output_path.as_ref().to_path_buf();
            let (remux_child, remux_stdin, audio_recorded) = spawn_bitstream_remuxer(
                &out_path,
                actual_codec,
                opts.fps,
                opts.rotation_deg,
                opts.with_audio,
            )?;

            let geometry = compute_m2m_nv12_geometry(
                opts.width,
                opts.height,
                driver_bpl,
                driver_size,
                slot_count,
            );
            let free_slots = (0..slot_count).rev().collect();
            let (remux_tx, remux_rx) = mpsc::sync_channel::<Vec<u8>>(128);
            let remux_err: Arc<Mutex<Option<io::Error>>> = Arc::new(Mutex::new(None));
            let err_slot = Arc::clone(&remux_err);
            let mut writer_stdin = remux_stdin;
            let remux_writer = thread::spawn(move || {
                while let Ok(chunk) = remux_rx.recv() {
                    if let Err(e) = writer_stdin.write_all(&chunk) {
                        if let Ok(mut guard) = err_slot.lock() {
                            *guard = Some(e);
                        }
                        break;
                    }
                }
                let _ = writer_stdin.flush();
            });

            Ok(Self {
                dev,
                codec: actual_codec,
                use_dmabuf,
                geometry,
                output_mmaps,
                capture_mmaps,
                free_slots,
                in_flight: 0,
                remux_child: Some(remux_child),
                remux_tx: Some(remux_tx),
                remux_writer: Some(remux_writer),
                remux_err,
                output_path: out_path,
                audio_recorded,
                frames_submitted: 0,
                bytes_encoded: 0,
                streaming: true,
            })
        }

        pub fn geometry(&self) -> V4l2M2mNv12Geometry {
            self.geometry
        }

        pub fn audio_recorded(&self) -> bool {
            self.audio_recorded
        }

        pub fn is_dmabuf(&self) -> bool {
            self.use_dmabuf
        }

        pub fn encoder_tag(&self) -> FfmpegEncoder {
            match self.codec {
                VideoCodec::Hevc => FfmpegEncoder::HevcV4l2M2m,
                VideoCodec::H264 => FfmpegEncoder::H264V4l2M2m,
            }
        }

        fn take_remux_writer_err(&self) -> Option<io::Error> {
            self.remux_err.lock().ok().and_then(|mut g| g.take())
        }

        fn remuxer_write_error(&mut self, write_err: io::Error) -> VideoError {
            drop(self.remux_tx.take());
            if let Some(h) = self.remux_writer.take() {
                let _ = h.join();
            }
            if let Some(child) = self.remux_child.take() {
                if let Ok(out) = child.wait_with_output() {
                    let stderr = String::from_utf8_lossy(&out.stderr);
                    let trimmed = stderr.trim();
                    if !trimmed.is_empty() {
                        eprintln!("opluscam: MP4 remuxer error ({}): {trimmed}", out.status);
                        return VideoError::GStreamer(format!(
                            "remuxer bitstream write failed ({write_err}): {trimmed}"
                        ));
                    }
                }
            }
            VideoError::GStreamer(format!("remuxer bitstream write failed: {write_err}"))
        }

        /// Non-blockingly drains all completed encoded NAL packets from CAPTURE_MPLANE
        /// and any completed OUTPUT_MPLANE slots back into `free_slots`.
        /// Returns `true` if `V4L2_BUF_FLAG_LAST` (EOS) was observed.
        fn drain_ready(&mut self) -> Result<bool, VideoError> {
            let mut saw_last = false;
            // Reclaim finished OUTPUT slots.
            loop {
                let mut plane = V4l2Plane::default();
                let mut buf: V4l2Buffer = unsafe { std::mem::zeroed() };
                buf.kind = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
                buf.memory = if self.use_dmabuf {
                    V4L2_MEMORY_DMABUF
                } else {
                    V4L2_MEMORY_MMAP
                };
                buf.planes = &mut plane;
                buf.length = 1;
                match ioctl_call(&self.dev, VIDIOC_DQBUF, &mut buf) {
                    Ok(()) => {
                        self.in_flight = self.in_flight.saturating_sub(1);
                        let idx = buf.index as usize;
                        if !self.free_slots.contains(&idx) {
                            self.free_slots.push(idx);
                        }
                    }
                    Err(e) if e.raw_os_error() == Some(libc::EAGAIN) => break,
                    Err(_) => break,
                }
            }

            // Drain encoded H.265/H.264 bitstream packets to remuxer.
            loop {
                let mut plane = V4l2Plane::default();
                let mut buf: V4l2Buffer = unsafe { std::mem::zeroed() };
                buf.kind = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
                buf.memory = V4L2_MEMORY_MMAP;
                buf.planes = &mut plane;
                buf.length = 1;
                match ioctl_call(&self.dev, VIDIOC_DQBUF, &mut buf) {
                    Ok(()) => {
                        let idx = buf.index as usize;
                        let used = plane.bytesused as usize;
                        let off = plane.data_offset as usize;
                        if used > off && idx < self.capture_mmaps.len() {
                            let region = &self.capture_mmaps[idx];
                            let end = used.min(region.len);
                            if end > off {
                                let slice = unsafe {
                                    std::slice::from_raw_parts(region.ptr.add(off), end - off)
                                };
                                if let Some(prev_err) = self.take_remux_writer_err() {
                                    return Err(self.remuxer_write_error(prev_err));
                                }
                                if let Some(tx) = &self.remux_tx {
                                    match tx.try_send(slice.to_vec()) {
                                        Ok(()) => {}
                                        Err(TrySendError::Full(pkt)) => {
                                            if tx.send(pkt).is_err() {
                                                let err = self
                                                    .take_remux_writer_err()
                                                    .unwrap_or_else(|| {
                                                        io::Error::new(
                                                            io::ErrorKind::BrokenPipe,
                                                            "remuxer writer thread exited",
                                                        )
                                                    });
                                                return Err(self.remuxer_write_error(err));
                                            }
                                        }
                                        Err(TrySendError::Disconnected(_)) => {
                                            let err =
                                                self.take_remux_writer_err().unwrap_or_else(|| {
                                                    io::Error::new(
                                                        io::ErrorKind::BrokenPipe,
                                                        "remuxer writer thread disconnected",
                                                    )
                                                });
                                            return Err(self.remuxer_write_error(err));
                                        }
                                    }
                                }
                                self.bytes_encoded += (end - off) as u64;
                            }
                        }
                        if (buf.flags & V4L2_BUF_FLAG_LAST) != 0 {
                            saw_last = true;
                        } else if idx < self.capture_mmaps.len() {
                            let mut qplane = V4l2Plane {
                                length: self.capture_mmaps[idx].len as u32,
                                ..Default::default()
                            };
                            let mut qbuf: V4l2Buffer = unsafe { std::mem::zeroed() };
                            qbuf.index = idx as u32;
                            qbuf.kind = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
                            qbuf.memory = V4L2_MEMORY_MMAP;
                            qbuf.planes = &mut qplane;
                            qbuf.length = 1;
                            let _ = ioctl_call(&self.dev, VIDIOC_QBUF, &mut qbuf);
                        }
                    }
                    Err(e) if e.raw_os_error() == Some(libc::EAGAIN) => break,
                    Err(e) if e.raw_os_error() == Some(libc::EPIPE) => {
                        saw_last = true;
                        break;
                    }
                    Err(_) => break,
                }
            }
            Ok(saw_last)
        }

        fn poll_device(&self, timeout_ms: i32) {
            let mut pfd = libc::pollfd {
                fd: self.dev.as_raw_fd(),
                events: libc::POLLIN | libc::POLLOUT | libc::POLLPRI,
                revents: 0,
            };
            unsafe {
                libc::poll(&mut pfd, 1, timeout_ms);
            }
        }

        /// Acquires a free OUTPUT_MPLANE ring slot index (waiting briefly for Iris
        /// VPU20 to finish reading the oldest frame if all ring slots are in flight).
        pub fn acquire_output_slot(&mut self) -> Result<usize, VideoError> {
            let deadline = Instant::now() + Duration::from_millis(300);
            loop {
                self.drain_ready()?;
                if let Some(slot) = self.free_slots.pop() {
                    return Ok(slot);
                }
                if Instant::now() >= deadline {
                    return Err(VideoError::GStreamer(
                        "V4L2 M2M encoder timed out waiting for free OUTPUT slot".into(),
                    ));
                }
                self.poll_device(25);
            }
        }

        /// Zero-copy submits one Vulkan-exported DMA-BUF NV12 slot directly to Iris VPU20.
        pub fn submit_dmabuf_slot(
            &mut self,
            slot: usize,
            dmabuf_fd: i32,
            bytesused: usize,
            pts_us: u64,
        ) -> Result<(), VideoError> {
            if !self.use_dmabuf {
                return Err(VideoError::Nv12Contract(
                    "encoder was opened in MMAP mode, not DMABUF".into(),
                ));
            }
            let len = self.geometry.plane_sizeimage.max(bytesused) as u32;
            let mut plane = V4l2Plane {
                bytesused: bytesused as u32,
                length: len,
                m: (dmabuf_fd as u32) as u64,
                data_offset: 0,
                reserved: [0; 11],
            };
            let mut buf: V4l2Buffer = unsafe { std::mem::zeroed() };
            buf.index = slot as u32;
            buf.kind = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
            buf.memory = V4L2_MEMORY_DMABUF;
            buf.planes = &mut plane;
            buf.length = 1;
            buf.timestamp = libc::timeval {
                tv_sec: (pts_us / 1_000_000) as libc::time_t,
                tv_usec: (pts_us % 1_000_000) as libc::suseconds_t,
            };
            if let Err(e) = ioctl_call(&self.dev, VIDIOC_QBUF, &mut buf) {
                self.free_slots.push(slot);
                return Err(VideoError::GStreamer(format!(
                    "QBUF OUTPUT DMABUF slot {slot} failed: {e}"
                )));
            }
            self.in_flight += 1;
            self.frames_submitted += 1;
            let _ = self.drain_ready()?;
            Ok(())
        }

        /// Submits one tight NV12 buffer via V4L2 MMAP (row-strided copy into Iris
        /// 128x32 aligned MMAP plane, bypassing raw-NV12 ffmpeg stdin pipe).
        pub fn submit_mmap_nv12(
            &mut self,
            nv12_tight: &[u8],
            pts_us: u64,
        ) -> Result<(), VideoError> {
            if self.use_dmabuf {
                return Err(VideoError::Nv12Contract(
                    "encoder was opened in DMABUF mode, not MMAP".into(),
                ));
            }
            let w = self.geometry.visible_width as usize;
            let h = self.geometry.visible_height as usize;
            let expected = w * h * 3 / 2;
            if nv12_tight.len() != expected {
                return Err(VideoError::Nv12Contract(format!(
                    "expected {expected} tight NV12 bytes for {w}x{h}, got {}",
                    nv12_tight.len()
                )));
            }
            let slot = self.acquire_output_slot()?;
            let stride = self.geometry.stride_bytes as usize;
            let aligned_h = self.geometry.aligned_height as usize;
            let uv_off = stride * aligned_h;
            let total_used = uv_off + stride * (h / 2);

            let region = &self.output_mmaps[slot];
            if total_used > region.len {
                self.free_slots.push(slot);
                return Err(VideoError::Nv12Contract(format!(
                    "NV12 frame ({total_used} B) exceeds V4L2 MMAP buffer ({} B)",
                    region.len
                )));
            }
            unsafe {
                // Copy Y rows
                for y in 0..h {
                    std::ptr::copy_nonoverlapping(
                        nv12_tight.as_ptr().add(y * w),
                        region.ptr.add(y * stride),
                        w,
                    );
                }
                // Copy UV rows
                let src_uv = nv12_tight.as_ptr().add(w * h);
                for y in 0..(h / 2) {
                    std::ptr::copy_nonoverlapping(
                        src_uv.add(y * w),
                        region.ptr.add(uv_off + y * stride),
                        w,
                    );
                }
            }

            let mut plane = V4l2Plane {
                bytesused: total_used as u32,
                length: region.len as u32,
                m: 0,
                data_offset: 0,
                reserved: [0; 11],
            };
            let mut buf: V4l2Buffer = unsafe { std::mem::zeroed() };
            buf.index = slot as u32;
            buf.kind = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
            buf.memory = V4L2_MEMORY_MMAP;
            buf.planes = &mut plane;
            buf.length = 1;
            buf.timestamp = libc::timeval {
                tv_sec: (pts_us / 1_000_000) as libc::time_t,
                tv_usec: (pts_us % 1_000_000) as libc::suseconds_t,
            };
            if let Err(e) = ioctl_call(&self.dev, VIDIOC_QBUF, &mut buf) {
                self.free_slots.push(slot);
                return Err(VideoError::GStreamer(format!(
                    "QBUF OUTPUT MMAP slot {slot} failed: {e}"
                )));
            }
            self.in_flight += 1;
            self.frames_submitted += 1;
            let _ = self.drain_ready()?;
            Ok(())
        }

        fn stop_streams(&mut self) {
            if self.streaming {
                let mut out_t = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
                let mut cap_t = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
                let _ = ioctl_call(&self.dev, VIDIOC_STREAMOFF, &mut out_t);
                let _ = ioctl_call(&self.dev, VIDIOC_STREAMOFF, &mut cap_t);
                self.streaming = false;
            }
        }

        /// Flushes hardware encoder EOS (`V4L2_ENC_CMD_STOP`), drains remaining NAL
        /// packets into the MP4 remuxer, and waits cleanly for MP4 finalization.
        pub fn finish(mut self) -> Result<RecordingSummary, VideoError> {
            let mut cmd = V4l2EncoderCmd {
                cmd: V4L2_ENC_CMD_STOP,
                ..Default::default()
            };
            let _ = ioctl_call(&self.dev, VIDIOC_ENCODER_CMD, &mut cmd);

            let eos_deadline = Instant::now() + Duration::from_millis(800);
            while Instant::now() < eos_deadline {
                match self.drain_ready() {
                    Ok(true) => break,
                    Ok(false) => {
                        if self.in_flight == 0 && self.bytes_encoded > 0 {
                            self.poll_device(25);
                            if self.drain_ready().unwrap_or(true) {
                                break;
                            }
                        } else {
                            self.poll_device(30);
                        }
                    }
                    Err(_) => break,
                }
            }

            self.stop_streams();
            drop(self.remux_tx.take());
            if let Some(h) = self.remux_writer.take() {
                let _ = h.join();
            }

            let out = self
                .remux_child
                .take()
                .ok_or_else(|| VideoError::GStreamer("remuxer already finalized".into()))?
                .wait_with_output()
                .map_err(|e| VideoError::GStreamer(format!("remuxer wait failed: {e}")))?;
            if !out.status.success() {
                let stderr = String::from_utf8_lossy(&out.stderr);
                return Err(VideoError::GStreamer(format!(
                    "MP4 remuxer exited {}: {}",
                    out.status,
                    stderr.trim()
                )));
            }

            let bytes_on_disk = std::fs::metadata(&self.output_path)
                .map(|m| m.len())
                .unwrap_or(0);
            Ok(RecordingSummary {
                output_path: self.output_path.clone(),
                encoder: self.encoder_tag(),
                frames_written: self.frames_submitted,
                bytes_on_disk,
                audio_recorded: self.audio_recorded,
            })
        }
    }

    impl Drop for V4l2M2mEncoder {
        fn drop(&mut self) {
            self.stop_streams();
            drop(self.remux_tx.take());
            if let Some(h) = self.remux_writer.take() {
                let _ = h.join();
            }
            if let Some(mut child) = self.remux_child.take() {
                let _ = child.wait();
            }
        }
    }
}

#[cfg(target_os = "linux")]
pub use linux_impl::{probe_v4l2_m2m_encoder, V4l2M2mEncoder};

#[cfg(not(target_os = "linux"))]
pub fn probe_v4l2_m2m_encoder(_codec: VideoCodec) -> Option<V4l2M2mEncoderInfo> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iris_vpu20_geometry_aligns_1080p_and_4k_to_128x32() {
        let g1080 = compute_m2m_nv12_geometry(1920, 1080, 1920, 3_133_440, 4);
        assert_eq!(g1080.stride_bytes, 1920);
        assert_eq!(g1080.aligned_height, 1088);
        assert_eq!(g1080.plane_sizeimage, 3_133_440);

        let g4k = compute_m2m_nv12_geometry(3840, 2160, 3840, 12_533_760, 4);
        assert_eq!(g4k.stride_bytes, 3840);
        assert_eq!(g4k.aligned_height, 2176);
        assert_eq!(g4k.plane_sizeimage, 12_533_760);

        // Tight fallback if driver reports unpadded sizeimage.
        let g_tight = compute_m2m_nv12_geometry(1920, 1080, 1920, 1920 * 1080 * 3 / 2, 4);
        assert_eq!(g_tight.aligned_height, 1080);
    }

    #[test]
    fn remuxer_args_place_display_rotation_before_input_and_omit_pulse_thread_queue() {
        let out = std::path::Path::new("/tmp/test_60fps.mp4");
        let args =
            build_bitstream_remuxer_args(out, VideoCodec::Hevc, 60, 90, Some("alsa_input.mic"));
        let rot_idx = args
            .iter()
            .position(|a| a == "-display_rotation:v:0")
            .expect("display_rotation must be present when rotation_deg != 0");
        let input_idx = args
            .iter()
            .position(|a| a == "-i")
            .expect("-i input must be present");
        assert!(
            rot_idx < input_idx,
            "FFmpeg requires -display_rotation:v:0 before -i pipe:0: {args:?}"
        );
        assert_eq!(args[rot_idx + 1], "270");
        assert_eq!(args[input_idx + 1], "pipe:0");
        assert!(
            !args.iter().any(|a| a == "-thread_queue_size"),
            "FFmpeg 9.x rejects -thread_queue_size on PulseAudio input: {args:?}"
        );

        // Omit `-use_wallclock_as_timestamps` on both inputs so PulseAudio + Annex-B
        // HEVC start cleanly at 0.000s with locked 60.00 FPS and zero periodic stalls.
        assert!(
            !args.iter().any(|a| a == "-use_wallclock_as_timestamps"),
            "wallclock timestamps stall PulseAudio+HEVC remuxing: {args:?}"
        );
        let r_idx = args
            .iter()
            .position(|a| a == "-r")
            .expect("-r input framerate must be present");
        assert!(r_idx < input_idx);
        assert_eq!(args[r_idx + 1], "60");
        assert!(
            args.iter().any(|a| a.contains("first_pts=0")),
            "audio filter should anchor PTS at 0 matching 0-based genpts video: {args:?}"
        );
        assert!(
            args.iter()
                .any(|a| a.contains("highpass=f=80") && a.contains("alimiter=")),
            "audio filter should include wind-noise highpass and soft limiter: {args:?}"
        );
        assert!(args.iter().any(|a| a == "-avoid_negative_ts"));
        assert!(args.iter().any(|a| a == "-max_interleave_delta"));

        let no_rot = build_bitstream_remuxer_args(out, VideoCodec::H264, 30, 0, None);
        assert!(!no_rot.iter().any(|a| a == "-display_rotation:v:0"));
        assert!(no_rot.iter().any(|a| a == "h264"));
    }
}
