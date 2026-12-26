//! GTK-free native camera background worker for `vk-ui`.
//!
//! Drives SM8450 CAMSS (`V4l2McBackend`), Turnip Vulkan Compute ISP (zero-copy DMA-BUF
//! preview + zero-copy Iris VPU20 HEVC video recording), 200 Hz SLPI AK7322C hardware OIS,
//! 200 Hz BMI260/IIO video EIS, ZSL Lucky-Frame ring buffer, and asynchronous GPU HDR+
//! still capture on a dedicated thread so the 120 Hz Wayland/Vulkan UI never stalls.

use crate::live::PreviewIspEngine;
use crate::state::CameraUiState;
use crate::vk_ui::turbojpeg::make_square_thumb;
use cam_backend::{
    CameraBackend, CaptureControls, GyroEisController, GyroEisFilter, MockReplayBackend,
    MockSceneConfig, OisMode, QrtrOisController, StreamFormat, V4l2McBackend,
};
use cam_core::{
    AeState, AspectRatio, AwbController, CameraMode, CameraProfile, CameraRole, DeviceProfile,
    FlashMode, FocalPreset, FrameStats, HybridAfController, HybridAfPhase, PhotoStyle, RawFrame,
    SensorCalibration, StillFormat, StreamIntent, VideoProfile,
};
use cam_isp::{IspConfig, LensShadingGrid};
use cam_photo::capture::{
    compute_still_output_dims, encode_rgba8_to_jpeg, inject_full_exif, ExifExtra,
};
use cam_photo::{CaptureRequest, StillCapturePipeline};
use cam_video::{LiveVideoOptions, LiveVideoRecorder};
use std::collections::VecDeque;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const ZSL_RING_CAPACITY: usize = 6;
const ZSL_MAX_AGE: Duration = Duration::from_millis(950);

pub fn media_dir() -> PathBuf {
    let base = std::env::var_os("XDG_PICTURES_DIR")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join("Pictures")))
        .unwrap_or_else(|| PathBuf::from("/tmp"));
    let dir = base.join("OplusCam");
    let _ = fs::create_dir_all(&dir);
    dir
}

pub fn timestamp_stem(prefix: &str) -> String {
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    format!("{prefix}_{}_{:03}", dur.as_secs(), dur.subsec_millis())
}

pub fn format_shutter_speed(us: u64) -> String {
    if us >= 1_000_000 && us.is_multiple_of(1_000_000) {
        format!("{}s", us / 1_000_000)
    } else if us >= 500_000 {
        format!("{:.1}s", us as f64 / 1_000_000.0)
    } else if us > 0 {
        let denom = ((1_000_000.0 / us as f64).round() as u64).max(1);
        format!("1/{denom}")
    } else {
        "AUTO".into()
    }
}

#[cfg(unix)]
pub struct OwnedDmabufFrame {
    pub fd: std::os::fd::OwnedFd,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
}

pub struct LiveFrame {
    pub width: u32,
    pub height: u32,
    pub rgba8: Vec<u8>,
    #[cfg(unix)]
    pub dmabuf: Option<OwnedDmabufFrame>,
    pub histogram: [u32; 256],
    pub hud: String,
    pub measured_fps: f32,
    pub recording: bool,
    pub rec_elapsed_secs: u64,
    pub iso: u32,
    pub exposure_us: u64,
    pub focus_pos: Option<u32>,
    pub af_locked: bool,
    pub ois_locked: bool,
    pub ois_rate_hz: f32,
}

#[derive(Clone)]
pub struct SquareThumbRgba {
    pub size: u32,
    pub rgba8: Vec<u8>,
}

pub enum WorkerCommand {
    SyncState(Box<CameraUiState>),
    TapFocus { x: f32, y: f32 },
    CaptureStill,
    ToggleRecording { rotation_deg: u32 },
    VideoSnapshot,
    Shutdown,
}

pub enum WorkerEvent {
    Toast(String),
    RecordingState(bool),
    MediaSaved(PathBuf, Option<SquareThumbRgba>),
    SwitchingLens(bool),
}

// ============================================================================
// ZSL Ring Buffer + Async Still Worker + Active Video Recorder
// ============================================================================

struct ZslEntry {
    raw: RawFrame,
    captured_at: Instant,
    sharpness: f64,
    gyro_mag_dps: f32,
}

struct ZslRingBuffer {
    entries: VecDeque<ZslEntry>,
    max_entries: usize,
}

impl ZslRingBuffer {
    fn new(max_entries: usize) -> Self {
        Self {
            entries: VecDeque::with_capacity(max_entries + 1),
            max_entries: max_entries.max(1),
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
    }

    fn take_recycle_buf(&mut self) -> Vec<u8> {
        if self.entries.len() >= self.max_entries {
            self.entries
                .pop_front()
                .map(|mut e| {
                    e.raw.data.clear();
                    e.raw.data
                })
                .unwrap_or_default()
        } else {
            Vec::new()
        }
    }

    fn push(&mut self, raw: RawFrame, captured_at: Instant, gyro_mag_dps: f32) {
        while self.entries.len() >= self.max_entries {
            self.entries.pop_front();
        }
        self.entries.push_back(ZslEntry {
            raw,
            captured_at,
            sharpness: 0.0,
            gyro_mag_dps,
        });
    }

    fn set_latest_sharpness(&mut self, sharpness: f64) {
        if let Some(back) = self.entries.back_mut() {
            back.sharpness = sharpness;
        }
    }

    fn take_fresh_best(&mut self, count: usize, exp_w: u32, exp_h: u32) -> Vec<RawFrame> {
        if count == 0 {
            return Vec::new();
        }
        let mut valid: Vec<ZslEntry> = self
            .entries
            .drain(..)
            .filter(|e| {
                e.captured_at.elapsed() <= ZSL_MAX_AGE
                    && e.raw.width == exp_w
                    && e.raw.height == exp_h
                    && !e.raw.data.is_empty()
            })
            .collect();
        if valid.len() > count {
            let drop_n = valid.len() - count;
            valid.drain(..drop_n);
        }
        let lucky_score =
            |e: &ZslEntry| e.sharpness / (1.0 + 0.18 * f64::from(e.gyro_mag_dps.max(0.0)));
        valid.sort_by(|a, b| {
            lucky_score(b)
                .partial_cmp(&lucky_score(a))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        valid.into_iter().map(|e| e.raw).collect()
    }
}

struct AsyncStillJob {
    frames: Vec<RawFrame>,
    ref_index: usize,
    cfg: IspConfig,
    calibration: SensorCalibration,
    cam: CameraProfile,
    device_name: String,
    mode: CameraMode,
    format: StillFormat,
    aspect: AspectRatio,
    rot: u32,
    hdr_enabled: bool,
    hdr_strength: f32,
    want_dng: bool,
    hires_tag: &'static str,
    out_dir: PathBuf,
    stem: String,
    exif_extra: ExifExtra,
}

struct AsyncStillWorker {
    tx: Option<mpsc::SyncSender<AsyncStillJob>>,
    handle: Option<JoinHandle<()>>,
}

impl AsyncStillWorker {
    fn spawn(event_tx: mpsc::Sender<WorkerEvent>) -> Self {
        let (tx, rx) = mpsc::sync_channel::<AsyncStillJob>(3);
        let handle = thread::Builder::new()
            .name("opluscam-still-gpu".into())
            .spawn(move || {
                let mut bg_isp: Option<PreviewIspEngine> = None;
                while let Ok(job) = rx.recv() {
                    Self::execute_job(job, &mut bg_isp, &event_tx);
                }
            })
            .ok();
        Self {
            tx: Some(tx),
            handle,
        }
    }

    fn enqueue(&self, job: AsyncStillJob) -> Result<(), &'static str> {
        let Some(tx) = &self.tx else {
            return Err("后台成片线程未启动");
        };
        match tx.try_send(job) {
            Ok(()) => Ok(()),
            Err(mpsc::TrySendError::Full(_)) => Err("后台成片队列繁忙，请稍候"),
            Err(mpsc::TrySendError::Disconnected(_)) => Err("后台成片线程已退出"),
        }
    }

    fn shutdown(&mut self) {
        self.tx.take();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }

    fn execute_job(
        job: AsyncStillJob,
        bg_isp: &mut Option<PreviewIspEngine>,
        event_tx: &mpsc::Sender<WorkerEvent>,
    ) {
        let AsyncStillJob {
            frames,
            ref_index,
            cfg,
            calibration,
            cam,
            device_name,
            mode,
            format,
            aspect,
            rot,
            hdr_enabled,
            hdr_strength,
            want_dng,
            hires_tag,
            out_dir,
            stem,
            mut exif_extra,
        } = job;

        if !want_dng {
            let isp = bg_isp.get_or_insert_with(PreviewIspEngine::auto);
            if isp.is_vulkan() {
                isp.upload_calibration_luts(&calibration);
                let ref_raw = &frames[ref_index.min(frames.len() - 1)];
                let (out_w, out_h) =
                    compute_still_output_dims(ref_raw.width, ref_raw.height, rot, aspect);
                let gpu_rgba = if frames.len() >= 2 {
                    isp.process_burst_hdr_gpu(&frames, ref_index, &cfg, out_w, out_h, hdr_strength)
                } else {
                    isp.process_still_gpu(ref_raw, &cfg, out_w, out_h)
                };
                if let Some(rgba8) = gpu_rgba {
                    let exp_us = ref_raw.exposure_us;
                    let iso = (ref_raw.analogue_gain * 100.0).round() as u32;
                    let merged_n = frames.len();
                    exif_extra.pixel_width = out_w;
                    exif_extra.pixel_height = out_h;
                    let thumb = Some(SquareThumbRgba {
                        size: 128,
                        rgba8: make_square_thumb(&rgba8, out_w, out_h, 128),
                    });
                    if let Ok(raw_jpg) = encode_rgba8_to_jpeg(&rgba8, out_w, out_h, 94) {
                        let jpg = inject_full_exif(
                            &raw_jpg,
                            &device_name,
                            &cam,
                            exp_us,
                            iso,
                            &exif_extra,
                        );
                        let p = out_dir.join(format!("{stem}.jpg"));
                        if fs::write(&p, jpg).is_ok() {
                            let tag = match mode {
                                CameraMode::Night => format!("夜景 {merged_n}帧 HDR+ 已保存"),
                                CameraMode::HiRes => format!("{hires_tag} 超清已保存"),
                                _ if merged_n >= 2 => format!("HDR+ {merged_n}帧已保存"),
                                _ => "已保存".into(),
                            };
                            let _ = event_tx.send(WorkerEvent::MediaSaved(p, thumb));
                            let _ = event_tx.send(WorkerEvent::Toast(tag));
                            return;
                        }
                    }
                }
            }
        }

        let mut req = CaptureRequest::standard(device_name, mode, format, aspect, cfg);
        req.reference_index = ref_index;
        req.enable_local_tone_map = hdr_enabled && !matches!(mode, CameraMode::Pro);
        req.tone_lut = Some(if mode == CameraMode::Pro {
            calibration.master_tone_lut()
        } else {
            calibration.photo_tone_lut()
        });
        req.dng_color_matrix1 = Some(calibration.dng_color_matrix_d65());
        req.exif_extra = exif_extra;

        match StillCapturePipeline::execute(&cam, &frames, &req) {
            Ok(art) => {
                let mut saved_jpg: Option<PathBuf> = None;
                if let Some(dng) = &art.dng_bytes {
                    let _ = fs::write(out_dir.join(format!("{stem}.dng")), dng);
                }
                if let Some(jpg) = &art.jpeg_bytes {
                    let p = out_dir.join(format!("{stem}.jpg"));
                    if fs::write(&p, jpg).is_ok() {
                        saved_jpg = Some(p);
                    }
                }
                let thumb = art
                    .thumb_rgba8
                    .as_ref()
                    .map(|(w, h, rgba)| SquareThumbRgba {
                        size: 128,
                        rgba8: make_square_thumb(rgba, *w, *h, 128),
                    });
                if let Some(p) = saved_jpg {
                    let tag = match mode {
                        CameraMode::Night => format!("夜景 {}帧HDR 已保存", art.frames_merged),
                        CameraMode::HiRes => format!("{hires_tag} 超清已保存"),
                        _ if want_dng => "RAW+JPG 已保存".into(),
                        _ if art.frames_merged > 1 => {
                            format!("HDR {}帧融合已保存", art.frames_merged)
                        }
                        _ => "已保存".into(),
                    };
                    let _ = event_tx.send(WorkerEvent::MediaSaved(p, thumb));
                    let _ = event_tx.send(WorkerEvent::Toast(tag));
                } else if want_dng {
                    let _ = event_tx.send(WorkerEvent::Toast(format!("RAW 已保存 {stem}.dng")));
                } else {
                    let _ = event_tx.send(WorkerEvent::Toast("保存照片失败".into()));
                }
            }
            Err(e) => {
                let _ = event_tx.send(WorkerEvent::Toast(format!("成片失败: {e}")));
            }
        }
    }
}

enum ActiveRecorder {
    #[cfg(target_os = "linux")]
    V4l2Dmabuf {
        encoder: cam_video::V4l2M2mEncoder,
        dmabuf_fds: Vec<(i32, usize)>,
        started_at: Instant,
    },
    #[cfg(target_os = "linux")]
    V4l2Mmap {
        encoder: cam_video::V4l2M2mEncoder,
        started_at: Instant,
    },
    Ffmpeg(LiveVideoRecorder),
}

impl ActiveRecorder {
    fn audio_recorded(&self) -> bool {
        match self {
            #[cfg(target_os = "linux")]
            Self::V4l2Dmabuf { encoder, .. } | Self::V4l2Mmap { encoder, .. } => {
                encoder.audio_recorded()
            }
            Self::Ffmpeg(rec) => rec.audio_recorded(),
        }
    }

    fn mode_label(&self) -> &'static str {
        match self {
            #[cfg(target_os = "linux")]
            Self::V4l2Dmabuf { .. } => "零拷贝硬编",
            #[cfg(target_os = "linux")]
            Self::V4l2Mmap { .. } => "V4L2硬编",
            Self::Ffmpeg(_) => "硬编",
        }
    }

    fn finish(self) -> Result<cam_video::RecordingSummary, cam_video::VideoError> {
        match self {
            #[cfg(target_os = "linux")]
            Self::V4l2Dmabuf { encoder, .. } | Self::V4l2Mmap { encoder, .. } => encoder.finish(),
            Self::Ffmpeg(rec) => rec.finish(),
        }
    }
}

fn preview_dims_for_mode(
    mode: CameraMode,
    aspect: AspectRatio,
    is_vulkan: bool,
    is_video: bool,
    video_profile: VideoProfile,
) -> (u32, u32) {
    if !is_vulkan {
        return match aspect {
            AspectRatio::Ratio4x3 => (720, 960),
            AspectRatio::Ratio1x1 => (720, 720),
            AspectRatio::Ratio16x9 => (540, 960),
            AspectRatio::Ratio21x9 => (416, 960),
            AspectRatio::Full => (432, 960),
        };
    }
    if is_video {
        return match aspect {
            AspectRatio::Ratio16x9 => {
                if mode == CameraMode::Microscope || video_profile.height <= 720 {
                    (720, 1280)
                } else if mode == CameraMode::Video
                    && video_profile.height >= 2160
                    && video_profile.fps <= 30
                {
                    // 4K30 has a 33.3ms frame budget -> 1:1 1440p OLED viewfinder.
                    (1440, 2560)
                } else {
                    // 1080p30/60, Timelapse & 4K60 lock 60fps cleanly at 1080x1920.
                    (1080, 1920)
                }
            }
            AspectRatio::Ratio21x9 => (1080, 2520),
            AspectRatio::Ratio4x3 => (1080, 1440),
            AspectRatio::Ratio1x1 => (1080, 1080),
            AspectRatio::Full => (1080, 2412),
        };
    }
    // Photo modes (30fps sensor -> 33.3ms Adreno 730 budget): near-1:1 OLED density
    // on Realme GT2 Pro (1440x3216 LTPO OLED), all <= 14.95 MiB RGBA8.
    match aspect {
        AspectRatio::Ratio4x3 => (1440, 1920),
        AspectRatio::Ratio1x1 => (1440, 1440),
        AspectRatio::Ratio16x9 => (1440, 2560),
        AspectRatio::Ratio21x9 => (1296, 3024),
        AspectRatio::Full => (1320, 2948),
    }
}

fn equiv_35mm_for_role(role: CameraRole) -> f32 {
    match role {
        CameraRole::RearUltrawide => 15.0,
        CameraRole::RearMain => 24.0,
        CameraRole::RearMicroscope => 20.0,
        CameraRole::RearTelephoto => 50.0,
        CameraRole::Front => 25.0,
    }
}

fn map_portrait_eis_to_sensor_uv(du: f32, dv: f32, rotation_cw: u32) -> (f32, f32) {
    match rotation_cw % 360 {
        90 => (dv, -du),
        180 => (-du, -dv),
        270 => (-dv, du),
        _ => (du, dv),
    }
}

fn hires_mp_label(focal: FocalPreset) -> &'static str {
    if focal == FocalPreset::Front1x {
        "32MP"
    } else {
        "50MP"
    }
}

fn shader_digital_zoom_for_intent(state: &CameraUiState, intent: StreamIntent) -> f32 {
    let raw_zoom = state.effective_digital_zoom();
    if intent == StreamIntent::Photo2xCrop {
        (raw_zoom / 2.0).max(1.0)
    } else {
        raw_zoom
    }
}

fn exif_camera_profile_for_intent(cam: &CameraProfile, intent: StreamIntent) -> CameraProfile {
    let mut effective = cam.clone();
    if intent == StreamIntent::Photo2xCrop {
        effective.equiv_35mm_mm = (cam.equiv_35mm_mm * 2.0).round();
    }
    effective
}

struct CameraRuntime {
    profile: DeviceProfile,
    backend: Box<dyn CameraBackend>,
    state: CameraUiState,
    active_role: CameraRole,
    active_intent: StreamIntent,
    active_stream_fmt: StreamFormat,
    ae: AeState,
    awb: AwbController,
    af: Option<HybridAfController>,
    focus_pos: Option<u32>,
    recorder: Option<ActiveRecorder>,
    rec_output_path: Option<PathBuf>,
    rec_first_thumb: Option<SquareThumbRgba>,
    rec_started_at: Option<Instant>,
    last_timelapse_push: Option<Instant>,
    pending_video_snap: bool,
    eis_offset: (f32, f32),
    eis_roll_rad: f32,
    ois: QrtrOisController,
    ois_eis_filter: GyroEisFilter,
    zsl_ring: ZslRingBuffer,
    still_worker: AsyncStillWorker,
    hdr_preview_strength: f32,
    last_clipped_fraction: f32,
    last_p96_luma: f32,
    fps_counter: u32,
    fps_tick: Instant,
    measured_fps: f32,
}

impl CameraRuntime {
    fn role_supports_2x_crop(profile: &DeviceProfile, role: CameraRole) -> bool {
        profile
            .camera_by_role(role)
            .is_some_and(|c| c.supports_2x_crop)
    }

    fn desired_stream_intent_for(state: &CameraUiState, supports_2x_crop: bool) -> StreamIntent {
        if state.mode == CameraMode::HiRes {
            StreamIntent::HiRes
        } else if state.is_video_shutter() {
            let vp = if state.mode == CameraMode::Microscope {
                VideoProfile::hd_720_30(state.video_profile.codec)
            } else if state.mode == CameraMode::Timelapse {
                VideoProfile::fhd_1080_30(state.video_profile.codec)
            } else {
                state.video_profile
            };
            StreamIntent::Video {
                target_width: vp.width,
                target_height: vp.height,
                target_fps: vp.fps,
            }
        } else if supports_2x_crop
            && state.focal.target_role() == CameraRole::RearMain
            && matches!(
                state.mode,
                CameraMode::Photo | CameraMode::Portrait | CameraMode::Street | CameraMode::Pro
            )
            && (state.focal == FocalPreset::Crop2x || state.continuous_zoom >= 2.0)
        {
            StreamIntent::Photo2xCrop
        } else {
            StreamIntent::Photo
        }
    }

    fn open_active_camera(
        &mut self,
        isp: &mut PreviewIspEngine,
        event_tx: &mpsc::Sender<WorkerEvent>,
    ) {
        let role = self.state.focal.target_role();
        let supports_2x = Self::role_supports_2x_crop(&self.profile, role);
        let intent = Self::desired_stream_intent_for(&self.state, supports_2x);
        self.zsl_ring.clear();
        self.ois.set_enabled(false);
        isp.release_imported_raw_buffers();
        let _ = self.backend.stop_stream();
        if let Err(e) = self.backend.select_camera(role) {
            let _ = event_tx.send(WorkerEvent::Toast(format!("切换镜头失败: {e}")));
            return;
        }
        let Some(cam) = self.backend.active_camera().cloned() else {
            return;
        };
        let mut actual_intent = intent;
        let fmt = match self.backend.start_stream_for_intent(intent) {
            Ok(f) => f,
            Err(e) => {
                if intent != StreamIntent::Photo {
                    match self.backend.start_stream_for_intent(StreamIntent::Photo) {
                        Ok(f) => {
                            actual_intent = StreamIntent::Photo;
                            f
                        }
                        Err(e2) => {
                            let _ =
                                event_tx.send(WorkerEvent::Toast(format!("启动预览流失败: {e2}")));
                            return;
                        }
                    }
                } else {
                    let _ = event_tx.send(WorkerEvent::Toast(format!("启动预览流失败: {e}")));
                    return;
                }
            }
        };
        self.active_role = role;
        self.active_intent = actual_intent;
        self.active_stream_fmt = fmt;
        self.ois.set_mode(if self.state.is_video_shutter() {
            OisMode::Movie
        } else {
            OisMode::Still
        });
        self.ois.set_enabled(role == CameraRole::RearMain);
        self.ois_eis_filter.reset();

        self.ae = AeState::new(cam.max_analogue_gain_for_intent(actual_intent));
        if self.state.mode == CameraMode::Night {
            self.ae.configure_night_mode();
        } else {
            self.ae.configure_pipeline(
                self.state.is_video_shutter(),
                fmt.fps.max(self.state.video_profile.fps),
            );
        }
        let cal = SensorCalibration::load_with_eeprom(
            &cam.sensor_entity,
            cam.eeprom_sysfs_path.as_deref(),
        );
        isp.upload_calibration_luts(&cal);
        let eeprom_af = cal.eeprom_af;
        self.awb = AwbController::new(cal);
        let live_focus = cam.focus.as_ref().map(|f| {
            let mut f = f.clone();
            if let Some((vmin, vmax)) = self.backend.focus_range() {
                if vmax > vmin {
                    let up_scale = if vmax > 1500 && f.max_position <= 1024 {
                        4
                    } else {
                        1
                    };
                    f.min_position = vmin;
                    f.max_position = vmax;
                    f.default_position = f
                        .default_position
                        .saturating_mul(up_scale)
                        .clamp(vmin, vmax);
                    f.coarse_step = f.coarse_step.saturating_mul(up_scale);
                    f.fine_step = f.fine_step.saturating_mul(up_scale);
                }
            }
            f
        });
        self.af = live_focus.as_ref().map(|f| {
            let mut af = HybridAfController::from_profile(f, eeprom_af);
            af.set_video_mode(self.state.is_video_shutter());
            af
        });
        self.focus_pos = self.af.as_ref().map(HybridAfController::current_position);
        if self.state.mode == CameraMode::Macro {
            if let Some(af) = &mut self.af {
                self.focus_pos = Some(af.trigger_macro());
            }
        } else if let Some(af) = &mut self.af {
            self.focus_pos = Some(af.trigger());
        }
        self.apply_controls();
    }

    fn effective_focus_pos(&self) -> Option<u32> {
        if let Some(manual) = self.state.pro.manual_focus_pos {
            if let Some((vmin, vmax)) = self.backend.focus_range() {
                if vmax > 1500 && manual <= 1024 {
                    return Some(manual.saturating_mul(4).clamp(vmin, vmax));
                }
            }
            Some(manual)
        } else {
            self.focus_pos
        }
    }

    fn apply_controls(&mut self) {
        let exposure_us = self
            .state
            .pro
            .exposure_us
            .unwrap_or(self.ae.exposure_us)
            .clamp(100, 32_000_000);
        let max_g = self.ae.max_analogue_gain.max(1.0);
        let gain = if let Some(iso) = self.state.pro.iso {
            (iso as f32 / 100.0).clamp(1.0, max_g)
        } else {
            self.ae.analogue_gain.clamp(1.0, max_g)
        };
        let focus = self.effective_focus_pos();
        let micro_torch = self.state.mode == CameraMode::Microscope
            && self.state.flash != FlashMode::Off
            && self.state.microscope_torch_ratio > 0.01;
        let flash_mode = if micro_torch {
            FlashMode::Torch
        } else {
            self.state.flash
        };
        let torch_ratio = if micro_torch {
            self.state.microscope_torch_ratio
        } else if self.state.flash == FlashMode::Torch {
            0.55
        } else {
            0.0
        };
        let _ = self.backend.apply_controls(&CaptureControls {
            exposure_us: Some(exposure_us),
            analogue_gain: Some(gain),
            focus_position: focus,
            flash_mode,
            torch_ratio,
        });
    }

    fn build_isp_config(&self, rotation_cw: u32, for_video_encode: bool) -> IspConfig {
        let cam = self.backend.active_camera();
        let is_front = self.active_role == CameraRole::Front;
        let is_uw = self.active_role == CameraRole::RearUltrawide;
        let is_video_pipe = for_video_encode || self.state.is_video_shutter();
        let undistort = if is_uw
            && !matches!(
                self.state.mode,
                CameraMode::Fisheye150 | CameraMode::FisheyeCircle
            ) {
            cam.and_then(|c| c.distortion.clone())
        } else {
            None
        };
        let digital_gain = if self.state.pro.iso.is_some() || self.state.pro.exposure_us.is_some() {
            1.0
        } else {
            self.ae.digital_gain
        };
        let eff_gain = if let Some(iso) = self.state.pro.iso {
            (iso as f32 / 100.0).max(1.0)
        } else {
            self.ae.analogue_gain * digital_gain
        };
        let (wb, ccm) = if let Some(k) = self.state.pro.wb_kelvin {
            (
                self.awb.gains_for_kelvin(k),
                self.awb
                    .ccm_for_kelvin_with_gain(k, is_video_pipe, eff_gain),
            )
        } else {
            (self.awb.gains, self.awb.ccm)
        };
        let lsc_nodes = self
            .awb
            .calibration
            .shading_at(self.awb.shown_ct, digital_gain);

        let eis_active = is_video_pipe && self.state.eis_enabled && !is_front;
        let eis_zoom = if eis_active { 1.12 } else { 1.0 };
        let ois_locked =
            self.active_role == CameraRole::RearMain && self.ois.telemetry().servo_locked;
        let eis_offset = if eis_active {
            let scale = if ois_locked { 0.55 } else { 1.0 };
            (self.eis_offset.0 * scale, self.eis_offset.1 * scale)
        } else {
            (0.0, 0.0)
        };
        let eis_roll_rad = if eis_active { self.eis_roll_rad } else { 0.0 };
        let fp = self.state.focus_point.map_or((0.5, 0.5), |p| (p.x, p.y));
        let tuning = &self.awb.calibration.tuning;
        IspConfig {
            wb_gains: wb,
            ccm,
            lsc: LensShadingGrid::from_nodes(lsc_nodes),
            digital_gain,
            is_video_pipeline: is_video_pipe,
            is_quad_bayer: cam.is_some_and(|c| {
                c.is_quad_bayer_mode(self.active_stream_fmt.width, self.active_stream_fmt.height)
            }),
            eis_offset,
            eis_roll_rad,
            sharpen_strength: if is_video_pipe {
                tuning.sharpen_video
            } else {
                tuning.sharpen_photo
            },
            hdr_preview_strength: if !is_video_pipe && self.state.hdr_enabled {
                self.hdr_preview_strength
            } else {
                0.0
            },
            luma_nr_strength: tuning.luma_nr_strength,
            chroma_nr_strength: tuning.chroma_nr_strength,
            rotation_cw,
            mirror_x: !for_video_encode && is_front && self.state.mirror_front,
            digital_zoom: shader_digital_zoom_for_intent(&self.state, self.active_intent)
                * eis_zoom,
            undistort,
            circular_fisheye_mask: is_uw && self.state.mode == CameraMode::FisheyeCircle,
            color_filter: self.state.effective_color_filter(),
            focus_peaking: !for_video_encode
                && self.state.mode == CameraMode::Pro
                && self.state.pro.focus_peaking,
            zebra_highlights: !for_video_encode
                && self.state.mode == CameraMode::Pro
                && self.state.pro.zebra_highlights,
            focus_roi: fp,
            photo_style: if self.state.mode == CameraMode::Pro {
                PhotoStyle::ProMaster
            } else {
                PhotoStyle::Flagship
            },
            ..IspConfig::default()
        }
    }

    fn ois_gyro_mag_dps(&self) -> f32 {
        let t = self.ois.telemetry();
        if t.active {
            t.gyro_dps.0.hypot(t.gyro_dps.1)
        } else {
            0.0
        }
    }

    fn capture_still(&mut self, event_tx: &mpsc::Sender<WorkerEvent>) {
        let Some(raw_cam) = self.backend.active_camera().cloned() else {
            return;
        };
        let cam = exif_camera_profile_for_intent(&raw_cam, self.active_intent);
        let hires_tag = hires_mp_label(self.state.focal);
        let rot = cam.upright_rotation_cw();
        let cfg = self.build_isp_config(rot, false);
        let out_dir = media_dir();
        let stem = timestamp_stem("IMG");
        let aspect = self.state.effective_aspect();
        let mode = self.state.mode;
        let device_name = self.profile.device.name.clone();
        let base_exp_prod = self.ae.on_sensor_exposure();
        let is_manual = self.state.pro.iso.is_some() || self.state.pro.exposure_us.is_some();

        let want_dng = matches!(
            self.state.pro.still_format,
            StillFormat::DngRaw | StillFormat::RawPlusJpeg
        );
        let format = if want_dng {
            if self.state.pro.still_format == StillFormat::DngRaw {
                StillFormat::DngRaw
            } else {
                StillFormat::RawPlusJpeg
            }
        } else {
            StillFormat::Jpeg
        };

        let exp_w = self.active_stream_fmt.width;
        let exp_h = self.active_stream_fmt.height;
        let need_hi_bracket = self.state.hdr_enabled
            && !is_manual
            && matches!(
                mode,
                CameraMode::Photo | CameraMode::Street | CameraMode::Portrait
            )
            && (self.last_clipped_fraction > 0.002 || self.last_p96_luma > 0.65);

        let mut frames = Vec::new();
        let mut ref_index = 0usize;
        let mut best_shake = f32::MAX;

        if mode == CameraMode::Night && !is_manual {
            let _ = event_tx.send(WorkerEvent::Toast(
                "夜景 8帧HDR+ 融合中，请拿稳手机…".into(),
            ));
            for f in self.zsl_ring.take_fresh_best(2, exp_w, exp_h) {
                let prod = (f.exposure_us.max(1) as f64) * (f.analogue_gain.max(1.0) as f64);
                let ratio = prod / base_exp_prod.max(1.0);
                if (0.85..=1.18).contains(&ratio) {
                    frames.push(f);
                }
            }
            let zsl_seeded = !frames.is_empty();
            while frames.len() < 6 {
                if let Ok(f) = self.backend.next_frame() {
                    let shake = self.ois_gyro_mag_dps();
                    if !zsl_seeded && shake < best_shake {
                        best_shake = shake;
                        ref_index = frames.len();
                    }
                    frames.push(f);
                } else {
                    break;
                }
            }
            let (sh_exp, sh_gain, _) = self.ae.split_total(base_exp_prod * 0.25);
            let _ = self.backend.apply_controls(&CaptureControls {
                exposure_us: Some(sh_exp),
                analogue_gain: Some(sh_gain),
                focus_position: self.effective_focus_pos(),
                ..Default::default()
            });
            let _ = self.backend.next_frame();
            let _ = self.backend.next_frame();
            for _ in 0..2 {
                if let Ok(f) = self.backend.next_frame() {
                    frames.push(f);
                }
            }
            self.apply_controls();
        } else if matches!(
            mode,
            CameraMode::Photo | CameraMode::Street | CameraMode::Portrait
        ) && self.state.hdr_enabled
            && !is_manual
        {
            let base_frames = if self.ae.analogue_gain >= 8.0 {
                6
            } else if self.ae.analogue_gain >= 4.0 {
                5
            } else {
                4
            };
            frames.extend(self.zsl_ring.take_fresh_best(base_frames, exp_w, exp_h));
            let zsl_seeded = !frames.is_empty();
            while frames.len() < base_frames {
                if let Ok(f) = self.backend.next_frame() {
                    let shake = self.ois_gyro_mag_dps();
                    if !zsl_seeded && shake < best_shake {
                        best_shake = shake;
                        ref_index = frames.len();
                    }
                    frames.push(f);
                } else {
                    break;
                }
            }
            if need_hi_bracket {
                let (sh_exp, sh_gain, _) = self.ae.split_total(base_exp_prod * 0.25);
                let _ = self.backend.apply_controls(&CaptureControls {
                    exposure_us: Some(sh_exp),
                    analogue_gain: Some(sh_gain),
                    focus_position: self.effective_focus_pos(),
                    ..Default::default()
                });
                let _ = self.backend.next_frame();
                let _ = self.backend.next_frame();
                if let Ok(f) = self.backend.next_frame() {
                    frames.push(f);
                }
                self.apply_controls();
            }
        } else {
            let count = if matches!(mode, CameraMode::HiRes | CameraMode::Pro) {
                1
            } else {
                3
            };
            if !matches!(mode, CameraMode::HiRes | CameraMode::Pro) {
                frames.extend(self.zsl_ring.take_fresh_best(count, exp_w, exp_h));
            }
            let zsl_seeded = !frames.is_empty();
            while frames.len() < count {
                if let Ok(f) = self.backend.next_frame() {
                    let shake = self.ois_gyro_mag_dps();
                    if !zsl_seeded && shake < best_shake {
                        best_shake = shake;
                        ref_index = frames.len();
                    }
                    frames.push(f);
                } else {
                    break;
                }
            }
        }

        if frames.is_empty() {
            let _ = event_tx.send(WorkerEvent::Toast("拍照失败：无传感器帧".into()));
            return;
        }

        let hdr_strength = if !self.state.hdr_enabled {
            0.0
        } else if matches!(mode, CameraMode::Pro) {
            0.25
        } else if mode == CameraMode::Night {
            0.92
        } else if need_hi_bracket {
            0.85
        } else {
            0.55
        };

        let exif_extra = ExifExtra {
            pixel_width: 0,
            pixel_height: 0,
            ev_bias: self.state.pro.ev_bias,
            digital_zoom: self.state.display_zoom_factor(),
            manual_exposure: is_manual,
            manual_wb: self.state.pro.wb_kelvin.is_some(),
            flash_fired: matches!(self.state.flash, FlashMode::On | FlashMode::Torch),
        };

        let job = AsyncStillJob {
            frames,
            ref_index,
            cfg,
            calibration: self.awb.calibration.clone(),
            cam,
            device_name,
            mode,
            format,
            aspect,
            rot,
            hdr_enabled: self.state.hdr_enabled,
            hdr_strength,
            want_dng,
            hires_tag,
            out_dir,
            stem,
            exif_extra,
        };
        if let Err(msg) = self.still_worker.enqueue(job) {
            let _ = event_tx.send(WorkerEvent::Toast(msg.into()));
        }
    }

    fn toggle_recording(
        &mut self,
        rotation_deg: u32,
        isp: &mut PreviewIspEngine,
        event_tx: &mpsc::Sender<WorkerEvent>,
    ) {
        if let Some(rec) = self.recorder.take() {
            let path = self.rec_output_path.take();
            let thumb = self.rec_first_thumb.take();
            let elapsed = self
                .rec_started_at
                .take()
                .map_or(0.0, |t| t.elapsed().as_secs_f32());
            let _ = event_tx.send(WorkerEvent::RecordingState(false));
            match rec.finish() {
                Ok(summary) => {
                    isp.release_nv12_dmabuf_pool();
                    if let Some(p) = path {
                        let _ = event_tx.send(WorkerEvent::MediaSaved(p, thumb));
                    }
                    let _ = event_tx.send(WorkerEvent::Toast(format!(
                        "录像已保存 ({}帧 {:.1}s)",
                        summary.frames_written, elapsed
                    )));
                }
                Err(e) => {
                    isp.release_nv12_dmabuf_pool();
                    let _ = event_tx.send(WorkerEvent::Toast(format!("停止录像失败: {e}")));
                }
            }
            return;
        }

        let vp = if self.state.mode == CameraMode::Microscope {
            VideoProfile::hd_720_30(self.state.video_profile.codec)
        } else if self.state.mode == CameraMode::Timelapse {
            VideoProfile::fhd_1080_30(self.state.video_profile.codec)
        } else if self.state.mode == CameraMode::Movie {
            VideoProfile::cinema_21x9_24(self.state.video_profile.codec)
        } else {
            self.state.video_profile
        };
        let stem = timestamp_stem("VID");
        let path = media_dir().join(format!("{stem}.mp4"));
        let opts = LiveVideoOptions {
            width: vp.width,
            height: vp.height,
            fps: vp.fps,
            bitrate_bps: vp.bitrate_bps,
            codec: vp.codec,
            with_audio: self.state.audio_enabled && self.state.mode != CameraMode::Timelapse,
            rotation_deg,
        };

        let mut started: Option<ActiveRecorder> = None;
        #[cfg(target_os = "linux")]
        if isp.supports_nv12_dmabuf() {
            if let Ok(enc) = cam_video::V4l2M2mEncoder::open(&path, &opts, true) {
                let g = enc.geometry();
                if let Ok(dmabuf_fds) = isp.prepare_nv12_dmabuf_pool(
                    g.visible_width,
                    g.visible_height,
                    g.stride_bytes,
                    g.aligned_height,
                    g.slot_count,
                ) {
                    started = Some(ActiveRecorder::V4l2Dmabuf {
                        encoder: enc,
                        dmabuf_fds,
                        started_at: Instant::now(),
                    });
                }
            }
        }
        #[cfg(target_os = "linux")]
        if started.is_none() {
            if let Ok(enc) = cam_video::V4l2M2mEncoder::open(&path, &opts, false) {
                started = Some(ActiveRecorder::V4l2Mmap {
                    encoder: enc,
                    started_at: Instant::now(),
                });
            }
        }
        let recorder_res = match started {
            Some(r) => Ok(r),
            None => LiveVideoRecorder::start_with_options(&path, &opts).map(ActiveRecorder::Ffmpeg),
        };
        match recorder_res {
            Ok(rec) => {
                let aud = if rec.audio_recorded() {
                    ""
                } else {
                    " (静音)"
                };
                let mode_tag = rec.mode_label();
                self.recorder = Some(rec);
                self.rec_output_path = Some(path);
                self.rec_first_thumb = None;
                self.rec_started_at = Some(Instant::now());
                self.last_timelapse_push = None;
                let _ = event_tx.send(WorkerEvent::RecordingState(true));
                let _ = event_tx.send(WorkerEvent::Toast(format!(
                    "开始录制 {} · {}{}",
                    vp.short_label(),
                    mode_tag,
                    aud
                )));
            }
            Err(e) => {
                let _ = event_tx.send(WorkerEvent::Toast(format!("录像启动失败: {e}")));
            }
        }
    }
}

pub fn spawn_vk_camera_worker(
    profile: DeviceProfile,
    initial_state: CameraUiState,
    cmd_rx: mpsc::Receiver<WorkerCommand>,
    event_tx: mpsc::Sender<WorkerEvent>,
    latest_frame: Arc<Mutex<Option<LiveFrame>>>,
    use_dmabuf_vf: Arc<AtomicBool>,
) -> JoinHandle<()> {
    thread::Builder::new()
        .name("opluscam-vk-worker".into())
        .spawn(move || {
            let iio_gyro = GyroEisController::spawn();
            let backend: Box<dyn CameraBackend> = if V4l2McBackend::is_hardware_available(&profile)
            {
                Box::new(V4l2McBackend::new(profile.clone()))
            } else {
                let _ = event_tx.send(WorkerEvent::Toast(
                    "未检测到 CAMSS 硬件，运行模拟取景".into(),
                ));
                Box::new(MockReplayBackend::from_profile(
                    &profile,
                    MockSceneConfig::default(),
                ))
            };
            let mut isp = PreviewIspEngine::auto();
            let backend_label = isp.backend_label();
            let is_vulkan_isp = isp.is_vulkan();
            let initial_role = initial_state.focal.target_role();
            let initial_supports_2x = CameraRuntime::role_supports_2x_crop(&profile, initial_role);
            let initial_intent =
                CameraRuntime::desired_stream_intent_for(&initial_state, initial_supports_2x);

            let mut rt = CameraRuntime {
                profile,
                backend,
                state: initial_state,
                active_role: initial_role,
                active_intent: initial_intent,
                active_stream_fmt: StreamFormat {
                    width: 4096,
                    height: 3072,
                    fps: 30,
                },
                ae: AeState::new(16.0),
                awb: AwbController::new(SensorCalibration::default_for_sensor("imx766")),
                af: None,
                focus_pos: None,
                recorder: None,
                rec_output_path: None,
                rec_first_thumb: None,
                rec_started_at: None,
                last_timelapse_push: None,
                pending_video_snap: false,
                eis_offset: (0.0, 0.0),
                eis_roll_rad: 0.0,
                ois: QrtrOisController::new(),
                ois_eis_filter: GyroEisFilter::default(),
                zsl_ring: ZslRingBuffer::new(ZSL_RING_CAPACITY),
                still_worker: AsyncStillWorker::spawn(event_tx.clone()),
                hdr_preview_strength: 0.0,
                last_clipped_fraction: 0.0,
                last_p96_luma: 0.0,
                fps_counter: 0,
                fps_tick: Instant::now(),
                measured_fps: 0.0,
            };
            rt.open_active_camera(&mut isp, &event_tx);
            let mut frame_idx: u64 = 0;
            let mut cached_stats = FrameStats::default();
            let mut prev_eis_ts = Instant::now();

            loop {
                while let Ok(cmd) = cmd_rx.try_recv() {
                    match cmd {
                        WorkerCommand::SyncState(new_st) => {
                            let next_role = new_st.focal.target_role();
                            let next_supports_2x =
                                CameraRuntime::role_supports_2x_crop(&rt.profile, next_role);
                            let new_intent =
                                CameraRuntime::desired_stream_intent_for(&new_st, next_supports_2x);
                            let need_reopen = rt.recorder.is_none()
                                && (next_role != rt.active_role || new_intent != rt.active_intent);
                            let entered_macro = new_st.mode == CameraMode::Macro
                                && rt.state.mode != CameraMode::Macro;
                            let ev_delta = new_st.pro.ev_bias - rt.state.pro.ev_bias;
                            let mode_changed = new_st.is_video_shutter()
                                != rt.state.is_video_shutter()
                                || new_st.video_profile.fps != rt.state.video_profile.fps
                                || (new_st.mode == CameraMode::Night)
                                    != (rt.state.mode == CameraMode::Night);
                            rt.state = *new_st;
                            if need_reopen {
                                let _ = event_tx.send(WorkerEvent::SwitchingLens(true));
                                rt.open_active_camera(&mut isp, &event_tx);
                                let _ = event_tx.send(WorkerEvent::SwitchingLens(false));
                            } else {
                                if mode_changed {
                                    rt.ois.set_mode(if rt.state.is_video_shutter() {
                                        OisMode::Movie
                                    } else {
                                        OisMode::Still
                                    });
                                    if rt.state.mode == CameraMode::Night {
                                        rt.ae.configure_night_mode();
                                    } else {
                                        rt.ae.configure_pipeline(
                                            rt.state.is_video_shutter(),
                                            rt.state.video_profile.fps,
                                        );
                                    }
                                    if let Some(af) = &mut rt.af {
                                        af.set_video_mode(rt.state.is_video_shutter());
                                    }
                                } else if ev_delta.abs() > 0.005
                                    && rt.state.pro.iso.is_none()
                                    && rt.state.pro.exposure_us.is_none()
                                {
                                    // Instant optical + digital exposure response on EV drag/dial.
                                    rt.ae.apply_ev_delta(ev_delta);
                                }
                                if entered_macro {
                                    if let Some(af) = &mut rt.af {
                                        rt.focus_pos = Some(af.trigger_macro());
                                    }
                                }
                                rt.apply_controls();
                            }
                        }
                        WorkerCommand::TapFocus { x, y } => {
                            rt.state.set_tap_focus(x, y);
                            rt.ae.trigger_fast_converge();
                            if let Some(af) = &mut rt.af {
                                rt.focus_pos = Some(if rt.state.mode == CameraMode::Macro {
                                    af.trigger_macro()
                                } else {
                                    af.trigger()
                                });
                            }
                            rt.apply_controls();
                        }
                        WorkerCommand::CaptureStill => {
                            rt.capture_still(&event_tx);
                        }
                        WorkerCommand::ToggleRecording { rotation_deg } => {
                            rt.toggle_recording(rotation_deg, &mut isp, &event_tx);
                        }
                        WorkerCommand::VideoSnapshot => {
                            rt.pending_video_snap = true;
                        }
                        WorkerCommand::Shutdown => {
                            if let Some(rec) = rt.recorder.take() {
                                let _ = rec.finish();
                            }
                            rt.ois.set_enabled(false);
                            isp.release_nv12_dmabuf_pool();
                            isp.release_preview_dmabuf_pool();
                            isp.release_imported_raw_buffers();
                            let _ = rt.backend.apply_controls(&CaptureControls {
                                flash_mode: FlashMode::Off,
                                torch_ratio: 0.0,
                                ..Default::default()
                            });
                            let _ = rt.backend.stop_stream();
                            rt.still_worker.shutdown();
                            return;
                        }
                    }
                }

                let want_zsl = !rt.state.is_video_shutter()
                    && !matches!(rt.state.mode, CameraMode::HiRes | CameraMode::Pro)
                    && rt.recorder.is_none();
                let mut zsl_buf = if want_zsl {
                    rt.zsl_ring.take_recycle_buf()
                } else {
                    Vec::new()
                };
                let raw = match if want_zsl {
                    isp.capture_raw_into_isp_with_zsl(rt.backend.as_mut(), Some(&mut zsl_buf))
                } else {
                    isp.capture_raw_into_isp(rt.backend.as_mut())
                } {
                    Ok(f) => f,
                    Err(_) => {
                        thread::sleep(Duration::from_millis(12));
                        continue;
                    }
                };
                let frame_ts = Instant::now();
                if want_zsl && !zsl_buf.is_empty() {
                    let zsl_raw = RawFrame {
                        width: raw.width,
                        height: raw.height,
                        stride: raw.stride,
                        bayer: raw.bayer,
                        black_level: raw.black_level,
                        white_level: raw.white_level,
                        exposure_us: raw.exposure_us,
                        analogue_gain: raw.analogue_gain,
                        focus_position: raw.focus_position,
                        sequence: raw.sequence,
                        timestamp_ns: raw.timestamp_ns,
                        data: zsl_buf,
                    };
                    let gyro_mag = rt.ois_gyro_mag_dps();
                    rt.zsl_ring.push(zsl_raw, frame_ts, gyro_mag);
                }

                let cam_rot = rt
                    .backend
                    .active_camera()
                    .map_or(90, |c| c.upright_rotation_cw());
                let aspect = rt.state.effective_aspect();
                let is_video_pipe = rt.state.is_video_shutter();
                let (pw, ph) = preview_dims_for_mode(
                    rt.state.mode,
                    aspect,
                    is_vulkan_isp,
                    is_video_pipe,
                    rt.state.video_profile,
                );

                // Feed 200Hz SLPI BMI260 gyro directly into Video EIS when RearMain is active,
                // falling back to IIO gyro on other lenses.
                let eis_active =
                    is_video_pipe && rt.state.eis_enabled && rt.active_role != CameraRole::Front;
                iio_gyro.set_active(eis_active && rt.active_role != CameraRole::RearMain);
                if eis_active {
                    let equiv_mm = equiv_35mm_for_role(rt.active_role);
                    let dzoom = rt.state.effective_digital_zoom();
                    let aspect_wh = pw as f32 / ph.max(1) as f32;
                    let ois_t = rt.ois.telemetry();
                    let tf = if rt.active_role == CameraRole::RearMain && ois_t.active {
                        rt.ois_eis_filter
                            .set_fov_for_lens(equiv_mm, dzoom, aspect_wh);
                        let gx_rad = ois_t.gyro_dps.0.to_radians();
                        let gy_rad = ois_t.gyro_dps.1.to_radians();
                        let dt_eis = frame_ts
                            .duration_since(prev_eis_ts)
                            .as_secs_f32()
                            .clamp(0.002, 0.08);
                        prev_eis_ts = frame_ts;
                        rt.ois_eis_filter
                            .update_3dof_at(gx_rad, gy_rad, 0.0, dt_eis, frame_ts)
                    } else {
                        iio_gyro.set_fov_for_lens(equiv_mm, dzoom, aspect_wh);
                        iio_gyro.current_transform()
                    };
                    rt.eis_offset =
                        map_portrait_eis_to_sensor_uv(tf.offset_u, tf.offset_v, cam_rot);
                    rt.eis_roll_rad = tf.roll_rad;
                } else {
                    rt.eis_offset = (0.0, 0.0);
                    rt.eis_roll_rad = 0.0;
                }

                let mut cfg = rt.build_isp_config(cam_rot, false);
                let skip_stats = is_video_pipe
                    && rt.active_stream_fmt.fps >= 45
                    && !rt.ae.is_fast_converging()
                    && (frame_idx & 1) == 1;
                cfg.skip_stats = skip_stats;
                frame_idx = frame_idx.wrapping_add(1);

                let should_push_video = if rt.recorder.is_some() {
                    if rt.state.mode == CameraMode::Timelapse {
                        let iv = Duration::from_millis(rt.state.timelapse_interval_ms.max(250));
                        rt.last_timelapse_push
                            .is_none_or(|prev| prev.elapsed() >= iv)
                    } else {
                        true
                    }
                } else {
                    false
                };

                let t0 = Instant::now();
                let mut rec_push_err: Option<cam_video::VideoError> = None;
                let mut rec_pushed = false;
                let need_cpu_rgba = rt.recorder.is_some()
                    && (rt.pending_video_snap || rt.rec_first_thumb.is_none());
                #[cfg(unix)]
                let mut dmabuf_out: Option<OwnedDmabufFrame> = None;

                #[cfg(all(unix, feature = "vulkan"))]
                let want_zc_vf = !need_cpu_rgba
                    && use_dmabuf_vf.load(Ordering::Relaxed)
                    && isp.supports_preview_dmabuf();
                #[cfg(not(all(unix, feature = "vulkan")))]
                let want_zc_vf = {
                    let _ = (&use_dmabuf_vf, need_cpu_rgba);
                    false
                };

                let out = if should_push_video {
                    let vcfg = rt.build_isp_config(0, true);
                    match rt.recorder.as_mut() {
                        #[cfg(target_os = "linux")]
                        Some(ActiveRecorder::V4l2Dmabuf {
                            encoder,
                            dmabuf_fds,
                            started_at,
                        }) => match encoder.acquire_output_slot() {
                            Ok(slot) => {
                                if want_zc_vf {
                                    match isp.process_preview_dmabuf_and_nv12_dmabuf(
                                        &raw, &cfg, pw, ph, &vcfg, slot,
                                    ) {
                                        Ok((zc, bytesused)) => {
                                            if let Some(&(fd, _)) = dmabuf_fds.get(slot) {
                                                let pts_us =
                                                    started_at.elapsed().as_micros() as u64;
                                                match encoder
                                                    .submit_dmabuf_slot(slot, fd, bytesused, pts_us)
                                                {
                                                    Ok(()) => rec_pushed = true,
                                                    Err(e) => rec_push_err = Some(e),
                                                }
                                            }
                                            dmabuf_out = Some(OwnedDmabufFrame {
                                                fd: zc.fd,
                                                width: zc.width,
                                                height: zc.height,
                                                stride: zc.stride_bytes,
                                            });
                                            cam_isp::IspOutput {
                                                width: zc.width,
                                                height: zc.height,
                                                rgba8: Vec::new(),
                                                stats: zc.stats,
                                                nv12: None,
                                            }
                                        }
                                        Err(_) => continue,
                                    }
                                } else {
                                    match isp.process_preview_and_nv12_dmabuf(
                                        &raw, &cfg, pw, ph, &vcfg, slot,
                                    ) {
                                        Ok((o, bytesused)) => {
                                            if let Some(&(fd, _)) = dmabuf_fds.get(slot) {
                                                let pts_us =
                                                    started_at.elapsed().as_micros() as u64;
                                                match encoder
                                                    .submit_dmabuf_slot(slot, fd, bytesused, pts_us)
                                                {
                                                    Ok(()) => rec_pushed = true,
                                                    Err(e) => rec_push_err = Some(e),
                                                }
                                            }
                                            o
                                        }
                                        Err(_) => continue,
                                    }
                                }
                            }
                            Err(e) => {
                                rec_push_err = Some(e);
                                match isp.process_preview_exact(&raw, &cfg, pw, ph) {
                                    Ok(o) => o,
                                    Err(_) => continue,
                                }
                            }
                        },
                        #[cfg(target_os = "linux")]
                        Some(ActiveRecorder::V4l2Mmap {
                            encoder,
                            started_at,
                        }) => {
                            let g = encoder.geometry();
                            match isp.process_preview_and_nv12(
                                &raw,
                                &cfg,
                                pw,
                                ph,
                                &vcfg,
                                g.visible_width,
                                g.visible_height,
                            ) {
                                Ok((o, nv12)) => {
                                    let pts_us = started_at.elapsed().as_micros() as u64;
                                    match encoder.submit_mmap_nv12(&nv12, pts_us) {
                                        Ok(()) => rec_pushed = true,
                                        Err(e) => rec_push_err = Some(e),
                                    }
                                    o
                                }
                                Err(_) => continue,
                            }
                        }
                        Some(ActiveRecorder::Ffmpeg(rec)) => {
                            let (vw, vh) = rec.dimensions();
                            match isp.process_preview_and_nv12(&raw, &cfg, pw, ph, &vcfg, vw, vh) {
                                Ok((o, nv12)) => {
                                    match rec.push_nv12_owned(nv12) {
                                        Ok(()) => rec_pushed = true,
                                        Err(e) => rec_push_err = Some(e),
                                    }
                                    o
                                }
                                Err(_) => continue,
                            }
                        }
                        None => match isp.process_preview_exact(&raw, &cfg, pw, ph) {
                            Ok(o) => o,
                            Err(_) => continue,
                        },
                    }
                } else {
                    #[cfg(unix)]
                    if want_zc_vf {
                        match isp.process_preview_dmabuf(&raw, &cfg, pw, ph) {
                            Ok(zc) => {
                                dmabuf_out = Some(OwnedDmabufFrame {
                                    fd: zc.fd,
                                    width: zc.width,
                                    height: zc.height,
                                    stride: zc.stride_bytes,
                                });
                                cam_isp::IspOutput {
                                    width: zc.width,
                                    height: zc.height,
                                    rgba8: Vec::new(),
                                    stats: zc.stats,
                                    nv12: None,
                                }
                            }
                            Err(_) => {
                                use_dmabuf_vf.store(false, Ordering::Relaxed);
                                match isp.process_preview_exact(&raw, &cfg, pw, ph) {
                                    Ok(o) => o,
                                    Err(_) => continue,
                                }
                            }
                        }
                    } else {
                        match isp.process_preview_exact(&raw, &cfg, pw, ph) {
                            Ok(o) => o,
                            Err(_) => continue,
                        }
                    }
                    #[cfg(not(unix))]
                    match isp.process_preview_exact(&raw, &cfg, pw, ph) {
                        Ok(o) => o,
                        Err(_) => continue,
                    }
                };
                let isp_ms = t0.elapsed().as_secs_f32() * 1000.0;

                if !skip_stats {
                    cached_stats = out.stats.clone();
                    rt.last_clipped_fraction = out.stats.clipped_fraction;
                    rt.last_p96_luma = out.stats.p96_luma;
                    if want_zsl {
                        rt.zsl_ring.set_latest_sharpness(out.stats.sharpness);
                    }
                    if !is_video_pipe && rt.state.hdr_enabled {
                        let dr_ratio = (out.stats.p96_luma / out.stats.mean_luma.max(0.02)) - 2.2;
                        let target_hdr =
                            (dr_ratio * 0.35 + out.stats.clipped_fraction * 2.5).clamp(0.0, 0.85);
                        rt.hdr_preview_strength =
                            rt.hdr_preview_strength * 0.85 + target_hdr * 0.15;
                    } else {
                        rt.hdr_preview_strength = 0.0;
                    }

                    if !rt.state.ae_af_locked {
                        let prev_exp = rt.ae.exposure_us.max(1) as f64;
                        let prev_gain = rt.ae.analogue_gain.max(1.0) as f64;
                        if rt.state.pro.iso.is_none() && rt.state.pro.exposure_us.is_none() {
                            rt.ae.update(&out.stats, rt.state.pro.ev_bias);
                        }
                        let exp_ratio = (rt.ae.exposure_us.max(1) as f64) / prev_exp;
                        let gain_ratio = (rt.ae.analogue_gain.max(1.0) as f64) / prev_gain;
                        let ae_ramping = rt.ae.is_settling()
                            || !(0.92..=1.08).contains(&exp_ratio)
                            || !(0.92..=1.08).contains(&gain_ratio);
                        rt.awb.update_with_gain(
                            &out.stats,
                            is_video_pipe,
                            rt.ae.analogue_gain * rt.ae.digital_gain,
                        );
                        if rt.state.pro.manual_focus_pos.is_none() && !ae_ramping {
                            if let Some(af) = &mut rt.af {
                                if let Some(next_pos) =
                                    af.step_frame(out.stats.sharpness, out.stats.mean_luma)
                                {
                                    rt.focus_pos = Some(next_pos);
                                } else if let Some(caf_pos) = af.observe_caf(
                                    out.stats.mean_luma,
                                    out.stats.sharpness,
                                    rt.state.mode == CameraMode::Macro,
                                ) {
                                    rt.focus_pos = Some(caf_pos);
                                }
                            }
                        }
                        rt.apply_controls();
                    }
                }

                if rec_pushed {
                    if rt.rec_first_thumb.is_none() && !out.rgba8.is_empty() {
                        rt.rec_first_thumb = Some(SquareThumbRgba {
                            size: 128,
                            rgba8: make_square_thumb(&out.rgba8, out.width, out.height, 128),
                        });
                    }
                    if rt.state.mode == CameraMode::Timelapse {
                        rt.last_timelapse_push = Some(Instant::now());
                    }
                }
                if let Some(e) = rec_push_err {
                    let _ = event_tx.send(WorkerEvent::Toast(format!("录像中断: {e}")));
                    if let Some(rec) = rt.recorder.take() {
                        let _ = rec.finish();
                    }
                    isp.release_nv12_dmabuf_pool();
                    rt.rec_started_at = None;
                    let _ = event_tx.send(WorkerEvent::RecordingState(false));
                }

                if rt.recorder.is_some() && rt.pending_video_snap && !out.rgba8.is_empty() {
                    rt.pending_video_snap = false;
                    let thumb = Some(SquareThumbRgba {
                        size: 128,
                        rgba8: make_square_thumb(&out.rgba8, out.width, out.height, 128),
                    });
                    if let Ok(jpg) = encode_rgba8_to_jpeg(&out.rgba8, out.width, out.height, 94) {
                        let stem = timestamp_stem("VSNAP");
                        let p = media_dir().join(format!("{stem}.jpg"));
                        if fs::write(&p, jpg).is_ok() {
                            let _ = event_tx.send(WorkerEvent::MediaSaved(p, thumb));
                            let _ = event_tx.send(WorkerEvent::Toast(format!("已抓拍 {stem}.jpg")));
                        }
                    }
                }

                rt.fps_counter += 1;
                if rt.fps_tick.elapsed() >= Duration::from_millis(500) {
                    rt.measured_fps = rt.fps_counter as f32 / rt.fps_tick.elapsed().as_secs_f32();
                    rt.fps_counter = 0;
                    rt.fps_tick = Instant::now();
                }

                let iso = (rt.ae.analogue_gain * 100.0).round() as u32;
                let af_locked = rt.af.as_ref().is_some_and(HybridAfController::is_locked);
                let af_tag = match rt.af.as_ref().map(HybridAfController::phase) {
                    Some(HybridAfPhase::Locked) => {
                        format!("AF:LOCK({})", rt.focus_pos.unwrap_or(0))
                    }
                    Some(HybridAfPhase::Idle) | None => "AF:FF".into(),
                    Some(_) => format!("AF:SCAN({})", rt.focus_pos.unwrap_or(0)),
                };
                let ois_t = rt.ois.telemetry();
                let ois_tag = if ois_t.active {
                    format!("OIS:{:.0}Hz", ois_t.rate_hz)
                } else {
                    "OIS:OFF".into()
                };
                #[cfg(unix)]
                let vf_tag = if dmabuf_out.is_some() { "ZC" } else { "CPU" };
                #[cfg(not(unix))]
                let vf_tag = "CPU";
                let hud = format!(
                    "{} | {}x{}@{} | {:.1}fps ({:.1}ms {}) | ISO {} {} {:.0}K | {} | {}",
                    backend_label,
                    rt.active_stream_fmt.width,
                    rt.active_stream_fmt.height,
                    rt.active_stream_fmt.fps,
                    rt.measured_fps,
                    isp_ms,
                    vf_tag,
                    iso,
                    format_shutter_speed(rt.ae.exposure_us),
                    rt.awb.shown_ct,
                    af_tag,
                    ois_tag,
                );
                let frame = LiveFrame {
                    width: out.width,
                    height: out.height,
                    rgba8: out.rgba8,
                    #[cfg(unix)]
                    dmabuf: dmabuf_out,
                    histogram: if skip_stats {
                        cached_stats.histogram
                    } else {
                        out.stats.histogram
                    },
                    hud,
                    measured_fps: rt.measured_fps,
                    recording: rt.recorder.is_some(),
                    rec_elapsed_secs: rt.rec_started_at.map_or(0, |t| t.elapsed().as_secs()),
                    iso,
                    exposure_us: rt.ae.exposure_us,
                    focus_pos: rt.focus_pos,
                    af_locked,
                    ois_locked: ois_t.servo_locked,
                    ois_rate_hz: ois_t.rate_hz,
                };
                if let Ok(mut slot) = latest_frame.lock() {
                    *slot = Some(frame);
                }
            }
        })
        .expect("spawn opluscam-vk-worker")
}
