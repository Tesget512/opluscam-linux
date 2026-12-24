use crate::live::PreviewIspEngine;
use crate::overlay_draw::{draw_hud_overlay, HudOverlayState};
use crate::sensor_level::AttitudeMonitor;
use crate::state::CameraUiState;
use crate::viewfinder::{DmabufFrameDesc, ViewfinderTransport};
use crate::APPLICATION_ID;
use cam_backend::{
    CameraBackend, CaptureControls, MockReplayBackend, MockSceneConfig, V4l2McBackend,
};
use cam_core::{
    AeState, AspectRatio, AwbGains, CameraMode, CameraRole, CdafController, ColorFilter,
    DeviceProfile, FlashMode, FocalPreset, FocusPhase, GridStyle, StillFormat, VideoCodec,
    VideoProfile,
};
use cam_isp::IspConfig;
use cam_photo::capture::encode_rgba8_to_jpeg;
use cam_photo::{BurstMergeConfig, CaptureRequest, StillCapturePipeline};
use cam_video::{LiveVideoOptions, LiveVideoRecorder};
use gtk4::gdk;
use gtk4::glib;
use gtk4::prelude::*;
use libadwaita as adw;
use std::cell::RefCell;
use std::fs;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const UI_CSS: &str = include_str!("ui_style.css");

/// Builds a `gdk::Texture` from either a zero-copy DMA-BUF descriptor (via
/// `gdk::DmabufTextureBuilder`, falling back to CPU on import rejection) or
/// a packed RGBA8 slice (`gdk::MemoryTexture`).
pub fn build_viewfinder_texture(
    transport: &mut ViewfinderTransport,
    dmabuf: Option<&DmabufFrameDesc>,
    rgba8: &[u8],
    width: u32,
    height: u32,
) -> gdk::Texture {
    if let (ViewfinderTransport::DmabufZeroCopy { modifier }, Some(desc)) = (*transport, dmabuf) {
        if desc.drm_modifier == modifier {
            let builder = gdk::DmabufTextureBuilder::new();
            builder.set_width(desc.width);
            builder.set_height(desc.height);
            builder.set_fourcc(desc.drm_fourcc);
            builder.set_modifier(desc.drm_modifier);
            builder.set_n_planes(1);
            builder.set_fd(0, desc.fd);
            builder.set_stride(0, desc.stride);
            builder.set_offset(0, desc.offset);
            // SAFETY: caller guarantees `desc.fd` is a valid exported DMA-BUF fd
            // for the lifetime of the synchronous texture import call.
            if let Ok(tex) = unsafe { builder.build() } {
                return tex;
            }
            tracing::warn!("DMA-BUF texture import rejected; falling back to GdkMemoryTexture");
            transport.fallback_to_cpu();
        }
    }

    let bytes = glib::Bytes::from(rgba8);
    gdk::MemoryTexture::new(
        width as i32,
        height as i32,
        gdk::MemoryFormat::R8g8b8a8,
        &bytes,
        (width * 4) as usize,
    )
    .upcast()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ActiveDrawer {
    None,
    VideoSpec,
    Filters,
    MoreModes,
    Settings,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProParam {
    Iso,
    Shutter,
    Ev,
    Focus,
    Wb,
}

enum WorkerCommand {
    SetFocal(FocalPreset),
    SetMode(CameraMode),
    SetPinchZoom(f32),
    ToggleFrontRear,
    CycleFlash,
    CycleMicroscopeTorch,
    SetMicroscopeVideo(bool),
    SetHdr(bool),
    SetAiScene(bool),
    SetEis(bool),
    SetAspect(AspectRatio),
    SetFilter(ColorFilter),
    SetMirrorFront(bool),
    SetVideoProfile(VideoProfile),
    SetStillFormat(StillFormat),
    SetFocusPeaking(bool),
    SetZebra(bool),
    SetProIso(Option<u32>),
    SetProExposureUs(Option<u64>),
    SetProEvBias(f32),
    SetProManualFocus(Option<u32>),
    SetProWbKelvin(Option<u32>),
    TapFocus(f32, f32),
    ToggleAeAfLock,
    CapturePhoto,
    SnapshotDuringVideo,
    ToggleRecording { video_rotation_deg: u32 },
    Shutdown,
}

struct LatestFrame {
    width: u32,
    height: u32,
    rgba8: Vec<u8>,
    histogram: [u32; 256],
    hud: String,
    recording: bool,
    rec_elapsed_secs: u64,
    exposure_us: u64,
    analogue_gain: f32,
    focus_pos: Option<u32>,
}

enum WorkerEvent {
    Toast(String),
    RecordingState(bool),
    MediaSaved(PathBuf),
}

fn timestamp_stem(prefix: &str) -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format!("{prefix}_{secs}")
}

fn user_media_dir(subdir: &str) -> PathBuf {
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp"));
    home.join(subdir).join("OplusCam")
}

fn list_saved_photos() -> Vec<PathBuf> {
    let dir = user_media_dir("Pictures");
    let Ok(rd) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut files: Vec<PathBuf> = rd
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| {
            p.extension()
                .and_then(|s| s.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("jpg") || e.eq_ignore_ascii_case("jpeg"))
        })
        .collect();
    files.sort();
    files.reverse();
    files
}

fn preview_dims_for_aspect(aspect: AspectRatio, max_edge: u32) -> (u32, u32) {
    let r = aspect.portrait_ratio();
    if r <= 1.0 {
        let h = max_edge & !1;
        let w = (((h as f32) * r).round() as u32 & !1).max(64);
        (w, h)
    } else {
        let w = max_edge & !1;
        let h = (((w as f32) / r).round() as u32 & !1).max(64);
        (w, h)
    }
}

struct WorkerRuntime {
    backend: Box<dyn CameraBackend>,
    profile: DeviceProfile,
    isp_label: String,
    ui: CameraUiState,
    ae: AeState,
    wb: AwbGains,
    cdaf: Option<CdafController>,
    focus_pos: Option<u32>,
    active_role: Option<CameraRole>,
    active_stream_size: Option<(u32, u32)>,
}

impl WorkerRuntime {
    fn desired_stream_size(&self, role: CameraRole) -> (u32, u32) {
        let Some(cam) = self.profile.camera_by_role(role) else {
            return (1920, 1080);
        };
        // Front IMX615 exposes a native 1920x1080@120fps sensor mode; engage it for 60fps video!
        if role == CameraRole::Front && self.ui.is_video_shutter() && self.ui.video_profile.fps > 30
        {
            return (1920, 1080);
        }
        (cam.default_width, cam.default_height)
    }

    fn effective_torch_ratio(&self) -> f32 {
        if self.ui.mode == CameraMode::Microscope
            || matches!(
                self.ui.focal,
                FocalPreset::Microscope20x | FocalPreset::Microscope40x
            )
        {
            self.ui.microscope_torch_ratio
        } else {
            0.55
        }
    }

    fn apply_current_controls(&mut self) {
        let exp = self.ui.pro.exposure_us.unwrap_or(self.ae.exposure_us);
        let gain = self
            .ui
            .pro
            .iso
            .map(|iso| (iso as f32 / 100.0).clamp(1.0, 16.0))
            .unwrap_or(self.ae.analogue_gain);
        let focus = self.ui.pro.manual_focus_pos.or(self.focus_pos);
        let _ = self.backend.apply_controls(&CaptureControls {
            exposure_us: Some(exp),
            analogue_gain: Some(gain),
            focus_position: focus,
            flash_mode: self.ui.flash,
            torch_ratio: self.effective_torch_ratio(),
        });
    }

    fn open_active_camera(&mut self, event_tx: &mpsc::Sender<WorkerEvent>) {
        let role = self.ui.focal.target_role();
        let wanted_size = self.desired_stream_size(role);
        if self.active_role == Some(role) && self.active_stream_size == Some(wanted_size) {
            self.apply_current_controls();
            return;
        }
        let _ = self.backend.stop_stream();
        match self.backend.select_camera(role) {
            Ok(cam) => {
                let cam = cam.clone();
                self.ae = AeState::new(cam.analogue_gain.max_gain);
                self.wb = AwbGains::default();
                self.cdaf = cam.focus.clone().map(CdafController::new);
                self.focus_pos = self.cdaf.as_mut().map(|af| {
                    if self.ui.focal.is_macro_vcm() || self.ui.mode == CameraMode::Macro {
                        af.trigger_macro()
                    } else {
                        af.trigger()
                    }
                });
                self.apply_current_controls();
                if let Err(e) = self.backend.start_stream(wanted_size.0, wanted_size.1) {
                    let _ = event_tx.send(WorkerEvent::Toast(format!("流启动失败: {e}")));
                    self.active_role = None;
                    self.active_stream_size = None;
                } else {
                    self.active_role = Some(role);
                    self.active_stream_size = Some(wanted_size);
                }
            }
            Err(e) => {
                let _ = event_tx.send(WorkerEvent::Toast(format!("切镜失败: {e}")));
            }
        }
    }

    fn build_isp_config(&self, cam: &cam_core::CameraProfile, rotation_cw: u32) -> IspConfig {
        let mirror = cam.mirror_preview && self.ui.mirror_front;
        let undistort = if self.ui.focal.rectilinear_undistort()
            && !matches!(
                self.ui.mode,
                CameraMode::Fisheye150 | CameraMode::FisheyeCircle
            ) {
            cam.distortion.clone()
        } else {
            None
        };
        let circular_fisheye =
            self.ui.mode == CameraMode::FisheyeCircle && cam.role == CameraRole::RearUltrawide;
        let wb = self
            .ui
            .pro
            .wb_kelvin
            .map(AwbGains::from_kelvin)
            .unwrap_or(self.wb);
        let roi = self.ui.focus_point.map_or((0.5, 0.5), |p| (p.x, p.y));
        let eis_zoom = if self.ui.is_video_shutter() && self.ui.eis_enabled {
            1.10
        } else {
            1.0
        };

        IspConfig {
            wb_gains: wb,
            rotation_cw,
            mirror_x: mirror,
            digital_zoom: (self.ui.effective_digital_zoom() * eis_zoom).clamp(1.0, 10.0),
            undistort,
            circular_fisheye_mask: circular_fisheye,
            color_filter: self.ui.effective_color_filter(),
            focus_roi: roi,
            focus_peaking: self.ui.mode == CameraMode::Pro && self.ui.pro.focus_peaking,
            zebra_highlights: self.ui.mode == CameraMode::Pro && self.ui.pro.zebra_highlights,
            ..IspConfig::default()
        }
    }

    fn capture_still(&mut self, isp: &mut PreviewIspEngine, event_tx: &mpsc::Sender<WorkerEvent>) {
        let Some(cam) = self.backend.active_camera().cloned() else {
            return;
        };
        // True 50MP capture on S5KJN1 (8160x6144) in HiRes mode.
        let use_50mp = self.ui.mode == CameraMode::HiRes
            && cam.hires_width.is_some()
            && cam.hires_height.is_some();
        if use_50mp {
            if let (Some(hw), Some(hh)) = (cam.hires_width, cam.hires_height) {
                let _ = self.backend.stop_stream();
                if self.backend.start_stream(hw, hh).is_ok() {
                    self.active_stream_size = Some((hw, hh));
                }
            }
        }

        let burst_n = if self.ui.mode == CameraMode::Night {
            4
        } else {
            1
        };
        let mut frames = Vec::with_capacity(burst_n);
        for _ in 0..burst_n {
            if let Ok(f) = self.backend.next_frame() {
                frames.push(f);
            }
        }

        if use_50mp {
            let _ = self.backend.stop_stream();
            self.active_stream_size = None;
            self.open_active_camera(event_tx);
        }

        let Some(first) = frames.first() else {
            let _ = event_tx.send(WorkerEvent::Toast("抓帧失败".into()));
            return;
        };

        let out_dir = user_media_dir("Pictures");
        let _ = fs::create_dir_all(&out_dir);
        let stem = timestamp_stem("IMG");
        let cfg = self.build_isp_config(&cam, cam.upright_rotation_cw());
        let target_edge = if self.ui.mode == CameraMode::HiRes {
            4096
        } else {
            2560
        };
        let (out_w, out_h) = preview_dims_for_aspect(self.ui.aspect, target_edge);

        let mut saved_names = Vec::new();
        let mut saved_jpg: Option<PathBuf> = None;
        if let Ok(hi) = isp.process_preview_exact(first, &cfg, out_w, out_h) {
            if let Ok(jpg) = encode_rgba8_to_jpeg(&hi.rgba8, hi.width, hi.height, 93) {
                let p = out_dir.join(format!("{stem}.jpg"));
                if fs::write(&p, jpg).is_ok() {
                    saved_names.push(format!("{stem}.jpg"));
                    saved_jpg = Some(p);
                }
            }
        }

        let want_dng = matches!(
            self.ui.pro.still_format,
            StillFormat::DngRaw | StillFormat::RawPlusJpeg
        ) || self.ui.mode == CameraMode::Night;
        if want_dng {
            let req = CaptureRequest {
                device_name: self.profile.device.name.clone(),
                mode: self.ui.mode,
                format: StillFormat::DngRaw,
                jpeg_quality: 93,
                isp_config: cfg,
                burst_config: BurstMergeConfig::default(),
            };
            if let Ok(art) = StillCapturePipeline::execute(&cam, &frames, &req) {
                if let Some(dng) = art.dng_bytes {
                    let p = out_dir.join(format!("{stem}.dng"));
                    if fs::write(&p, dng).is_ok() {
                        saved_names.push(format!("{stem}.dng"));
                    }
                }
            }
        }

        if let Some(p) = saved_jpg {
            let _ = event_tx.send(WorkerEvent::MediaSaved(p));
        }
        let msg = if saved_names.is_empty() {
            "拍照保存失败".into()
        } else {
            format!("已保存 {}", saved_names.join(" + "))
        };
        let _ = event_tx.send(WorkerEvent::Toast(msg));
    }
}

fn spawn_camera_worker(
    profile: DeviceProfile,
    cmd_rx: mpsc::Receiver<WorkerCommand>,
    event_tx: mpsc::Sender<WorkerEvent>,
    latest_frame: Arc<Mutex<Option<LatestFrame>>>,
) -> thread::JoinHandle<()> {
    thread::spawn(move || {
        let backend: Box<dyn CameraBackend> = if V4l2McBackend::is_hardware_available(&profile) {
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
        let ui = CameraUiState::from_profile(&profile);
        let mut rt = WorkerRuntime {
            backend,
            profile,
            isp_label: isp.backend_label(),
            ui,
            ae: AeState::new(16.0),
            wb: AwbGains::default(),
            cdaf: None,
            focus_pos: None,
            active_role: None,
            active_stream_size: None,
        };

        let mut recorder: Option<LiveVideoRecorder> = None;
        let mut rec_started: Option<Instant> = None;
        let mut last_timelapse_push = Instant::now();
        let mut pending_video_snap = false;

        rt.open_active_camera(&event_tx);

        let mut fps_timer = Instant::now();
        let mut fps_frames = 0u32;
        let mut measured_fps = 0.0_f32;
        let mut running = true;

        while running {
            while let Ok(cmd) = cmd_rx.try_recv() {
                match cmd {
                    WorkerCommand::Shutdown => {
                        running = false;
                        break;
                    }
                    WorkerCommand::SetFocal(preset) => {
                        if recorder.is_none() && rt.ui.set_focal(preset) {
                            rt.open_active_camera(&event_tx);
                        }
                    }
                    WorkerCommand::SetMode(mode) => {
                        if recorder.is_none() {
                            rt.ui.set_mode(mode);
                            rt.open_active_camera(&event_tx);
                        }
                    }
                    WorkerCommand::SetPinchZoom(z) => {
                        let prev_role = rt.ui.focal.target_role();
                        rt.ui.set_pinch_zoom(z);
                        if recorder.is_none() && rt.ui.focal.target_role() != prev_role {
                            rt.open_active_camera(&event_tx);
                        }
                    }
                    WorkerCommand::ToggleFrontRear => {
                        if recorder.is_none() {
                            rt.ui.toggle_front_rear();
                            rt.open_active_camera(&event_tx);
                        }
                    }
                    WorkerCommand::CycleFlash => {
                        rt.ui.flash = if rt.ui.is_video_shutter() {
                            if rt.ui.flash == FlashMode::Torch {
                                FlashMode::Off
                            } else {
                                FlashMode::Torch
                            }
                        } else {
                            match rt.ui.flash {
                                FlashMode::Off => FlashMode::Auto,
                                FlashMode::Auto => FlashMode::On,
                                FlashMode::On => FlashMode::Torch,
                                FlashMode::Torch => FlashMode::Off,
                            }
                        };
                        rt.apply_current_controls();
                    }
                    WorkerCommand::CycleMicroscopeTorch => {
                        rt.ui.cycle_microscope_torch();
                        rt.apply_current_controls();
                    }
                    WorkerCommand::SetMicroscopeVideo(v) => {
                        if recorder.is_none() {
                            rt.ui.microscope_video = v;
                        }
                    }
                    WorkerCommand::SetHdr(v) => rt.ui.hdr_enabled = v,
                    WorkerCommand::SetAiScene(v) => rt.ui.ai_scene = v,
                    WorkerCommand::SetEis(v) => rt.ui.eis_enabled = v,
                    WorkerCommand::SetAspect(a) => rt.ui.aspect = a,
                    WorkerCommand::SetFilter(f) => rt.ui.filter = f,
                    WorkerCommand::SetMirrorFront(v) => rt.ui.mirror_front = v,
                    WorkerCommand::SetVideoProfile(vp) => {
                        if recorder.is_none() {
                            rt.ui.video_profile = vp;
                            rt.open_active_camera(&event_tx);
                        }
                    }
                    WorkerCommand::SetStillFormat(fmt) => rt.ui.pro.still_format = fmt,
                    WorkerCommand::SetFocusPeaking(v) => rt.ui.pro.focus_peaking = v,
                    WorkerCommand::SetZebra(v) => rt.ui.pro.zebra_highlights = v,
                    WorkerCommand::SetProIso(v) => {
                        rt.ui.pro.iso = v;
                        rt.apply_current_controls();
                    }
                    WorkerCommand::SetProExposureUs(v) => {
                        rt.ui.pro.exposure_us = v;
                        rt.apply_current_controls();
                    }
                    WorkerCommand::SetProEvBias(v) => rt.ui.pro.ev_bias = v.clamp(-3.0, 3.0),
                    WorkerCommand::SetProManualFocus(v) => {
                        rt.ui.pro.manual_focus_pos = v;
                        rt.apply_current_controls();
                    }
                    WorkerCommand::SetProWbKelvin(v) => rt.ui.pro.wb_kelvin = v,
                    WorkerCommand::TapFocus(x, y) => {
                        rt.ui.set_tap_focus(x, y);
                        rt.ui.ae_af_locked = false;
                        if let Some(af) = rt.cdaf.as_mut() {
                            rt.focus_pos = Some(
                                if rt.ui.focal.is_macro_vcm() || rt.ui.mode == CameraMode::Macro {
                                    af.trigger_macro()
                                } else {
                                    af.trigger()
                                },
                            );
                        }
                    }
                    WorkerCommand::ToggleAeAfLock => {
                        rt.ui.ae_af_locked = !rt.ui.ae_af_locked;
                    }
                    WorkerCommand::CapturePhoto => {
                        if recorder.is_none() {
                            rt.capture_still(&mut isp, &event_tx);
                        }
                    }
                    WorkerCommand::SnapshotDuringVideo => {
                        if recorder.is_some() {
                            pending_video_snap = true;
                        }
                    }
                    WorkerCommand::ToggleRecording { video_rotation_deg } => {
                        if let Some(rec) = recorder.take() {
                            rec_started = None;
                            rt.ui.recording = false;
                            let _ = event_tx.send(WorkerEvent::RecordingState(false));
                            match rec.finish() {
                                Ok(sum) => {
                                    let _ = event_tx.send(WorkerEvent::Toast(format!(
                                        "已保存 {} ({}帧 · {:.1}MB)",
                                        sum.output_path
                                            .file_name()
                                            .and_then(|s| s.to_str())
                                            .unwrap_or("video.mp4"),
                                        sum.frames_written,
                                        sum.bytes_on_disk as f64 / (1024.0 * 1024.0),
                                    )));
                                }
                                Err(e) => {
                                    let _ =
                                        event_tx.send(WorkerEvent::Toast(format!("录像异常: {e}")));
                                }
                            }
                        } else if rt.backend.active_camera().is_some() {
                            let out_dir = user_media_dir("Videos");
                            let _ = fs::create_dir_all(&out_dir);
                            let prefix = if rt.ui.mode == CameraMode::Timelapse {
                                "TLP"
                            } else {
                                "VID"
                            };
                            let mp4 = out_dir.join(format!("{}.mp4", timestamp_stem(prefix)));
                            let vp = if rt.ui.mode == CameraMode::Microscope {
                                VideoProfile::hd_720_30(rt.ui.video_profile.codec)
                            } else {
                                rt.ui.video_profile
                            };
                            let opts = LiveVideoOptions {
                                width: vp.width,
                                height: vp.height,
                                fps: vp.fps,
                                bitrate_bps: vp.bitrate_bps,
                                codec: vp.codec,
                                with_audio: rt.ui.mode != CameraMode::Timelapse,
                                rotation_deg: video_rotation_deg,
                            };
                            let started = LiveVideoRecorder::start_with_options(&mp4, &opts)
                                .or_else(|_| {
                                    let mut no_audio = opts.clone();
                                    no_audio.with_audio = false;
                                    LiveVideoRecorder::start_with_options(&mp4, &no_audio)
                                });
                            match started {
                                Ok(rec) => {
                                    let enc = rec.encoder();
                                    recorder = Some(rec);
                                    rec_started = Some(Instant::now());
                                    last_timelapse_push = Instant::now()
                                        .checked_sub(Duration::from_secs(10))
                                        .unwrap_or_else(Instant::now);
                                    rt.ui.recording = true;
                                    let _ = event_tx.send(WorkerEvent::RecordingState(true));
                                    let _ = event_tx.send(WorkerEvent::Toast(format!(
                                        "录制中 {} ({:?})",
                                        vp.short_label(),
                                        enc
                                    )));
                                }
                                Err(e) => {
                                    let _ = event_tx
                                        .send(WorkerEvent::Toast(format!("启动录像失败: {e}")));
                                }
                            }
                        }
                    }
                }
            }

            if !running {
                break;
            }

            let Some(cam) = rt.backend.active_camera().cloned() else {
                thread::sleep(Duration::from_millis(50));
                continue;
            };

            let raw = match rt.backend.next_frame() {
                Ok(f) => f,
                Err(e) => {
                    let _ = event_tx.send(WorkerEvent::Toast(format!("采集异常: {e}")));
                    thread::sleep(Duration::from_millis(80));
                    continue;
                }
            };

            // Determine preview aspect ratio (16:9 in Video/Timelapse, 21:9 in Movie, user aspect otherwise).
            let active_aspect = match rt.ui.mode {
                CameraMode::Video | CameraMode::Timelapse => AspectRatio::Ratio16x9,
                CameraMode::Movie => AspectRatio::Ratio21x9,
                _ => rt.ui.aspect,
            };
            let (pw, ph) = preview_dims_for_aspect(active_aspect, 960);
            let cfg = rt.build_isp_config(&cam, cam.upright_rotation_cw());
            let Ok(out) = isp.process_preview_exact(&raw, &cfg, pw, ph) else {
                continue;
            };

            // Run 3A only when not AE/AF locked.
            if !rt.ui.ae_af_locked {
                let (next_exp, next_gain) = rt.ae.update(&out.stats, rt.ui.pro.ev_bias);
                let _ = (next_exp, next_gain);
                let est = AwbGains::from_stats(&out.stats);
                rt.wb = AwbGains {
                    r: rt.wb.r * 0.8 + est.r * 0.2,
                    g: 1.0,
                    b: rt.wb.b * 0.8 + est.b * 0.2,
                };
                if rt.ui.pro.manual_focus_pos.is_none() {
                    if let Some(af) = rt.cdaf.as_mut() {
                        if let Some(next_pos) = af.step_frame(out.stats.sharpness) {
                            rt.focus_pos = Some(next_pos);
                        }
                    }
                }
                rt.apply_current_controls();
            }

            // If recording, render standard landscape 128-aligned video frame on Adreno GPU
            // and push to the async Iris VPU20 encoder thread (zero preview stall).
            if let Some(rec) = recorder.as_mut() {
                let should_push = if rt.ui.mode == CameraMode::Timelapse {
                    last_timelapse_push.elapsed().as_millis() as u64 >= rt.ui.timelapse_interval_ms
                } else {
                    true
                };
                if should_push {
                    let (rw, rh) = rec.dimensions();
                    let vcfg = rt.build_isp_config(&cam, 0);
                    if let Ok(vout) = isp.process_preview_exact(&raw, &vcfg, rw, rh) {
                        if pending_video_snap {
                            pending_video_snap = false;
                            let snap_dir = user_media_dir("Pictures");
                            let _ = fs::create_dir_all(&snap_dir);
                            let stem = timestamp_stem("SNAP");
                            if let Ok(jpg) =
                                encode_rgba8_to_jpeg(&out.rgba8, out.width, out.height, 92)
                            {
                                let p = snap_dir.join(format!("{stem}.jpg"));
                                if fs::write(&p, jpg).is_ok() {
                                    let _ = event_tx.send(WorkerEvent::MediaSaved(p));
                                    let _ = event_tx
                                        .send(WorkerEvent::Toast(format!("录像抓拍 {stem}.jpg")));
                                }
                            }
                        }
                        if let Err(e) = rec.push_rgba8(vout.rgba8) {
                            let _ = event_tx.send(WorkerEvent::Toast(format!("编码中断: {e}")));
                            if let Some(bad) = recorder.take() {
                                let _ = bad.finish();
                            }
                            rec_started = None;
                            rt.ui.recording = false;
                            let _ = event_tx.send(WorkerEvent::RecordingState(false));
                        } else {
                            last_timelapse_push = Instant::now();
                        }
                    }
                }
            }

            fps_frames += 1;
            let dt = fps_timer.elapsed().as_secs_f32();
            if dt >= 0.5 {
                measured_fps = fps_frames as f32 / dt;
                fps_frames = 0;
                fps_timer = Instant::now();
            }

            let af_tag = match rt.cdaf.as_ref().map(|a| a.phase()) {
                Some(FocusPhase::CoarseSweep | FocusPhase::FineSweep) => "AF…",
                Some(FocusPhase::Locked) => "AF✓",
                _ => "",
            };
            let hud = format!(
                "{} · {} · {:.1}fps · {:.1}ms ISO{} {}",
                cam.sensor_entity,
                rt.isp_label,
                measured_fps,
                raw.exposure_us as f32 / 1000.0,
                (raw.analogue_gain * 100.0).round() as u32,
                af_tag
            );
            let rec_secs = rec_started.map_or(0, |t| t.elapsed().as_secs());

            if let Ok(mut slot) = latest_frame.lock() {
                *slot = Some(LatestFrame {
                    width: out.width,
                    height: out.height,
                    rgba8: out.rgba8,
                    histogram: out.stats.histogram,
                    hud,
                    recording: recorder.is_some(),
                    rec_elapsed_secs: rec_secs,
                    exposure_us: raw.exposure_us,
                    analogue_gain: raw.analogue_gain,
                    focus_pos: rt.ui.pro.manual_focus_pos.or(rt.focus_pos),
                });
            }
        }

        if let Some(rec) = recorder.take() {
            let _ = rec.finish();
        }
        let _ = rt.backend.apply_controls(&CaptureControls {
            flash_mode: FlashMode::Off,
            torch_ratio: 0.0,
            ..Default::default()
        });
        let _ = rt.backend.stop_stream();
    })
}

fn format_shutter_speed(us: u64) -> String {
    if us >= 500_000 {
        format!("{:.1}s", us as f64 / 1_000_000.0)
    } else if let Some(denom) = 1_000_000_u64.checked_div(us) {
        format!("1/{}", denom.max(1))
    } else {
        "AUTO".into()
    }
}

fn load_texture_from_file(path: &Path) -> Option<gdk::Texture> {
    gdk::Texture::from_filename(path).ok()
}

/// Launches the 1:1 Realme UI / OplusCamera GTK4 + libadwaita Wayland application.
pub fn run_gtk_application(profile: DeviceProfile) -> glib::ExitCode {
    let app = adw::Application::builder()
        .application_id(APPLICATION_ID)
        .build();

    app.connect_activate(move |app| {
        // Load 1:1 Realme UI OLED Dark CSS
        let provider = gtk4::CssProvider::new();
        provider.load_from_string(UI_CSS);
        if let Some(display) = gdk::Display::default() {
            gtk4::style_context_add_provider_for_display(
                &display,
                &provider,
                gtk4::STYLE_PROVIDER_PRIORITY_APPLICATION,
            );
        }

        let ui_state = Rc::new(RefCell::new(CameraUiState::from_profile(&profile)));
        let active_drawer = Rc::new(RefCell::new(ActiveDrawer::None));
        let active_pro_param = Rc::new(RefCell::new(ProParam::Ev));
        let hud_state = Rc::new(RefCell::new(HudOverlayState::default()));
        let gallery_files = Rc::new(RefCell::new(list_saved_photos()));
        let gallery_idx = Rc::new(RefCell::new(0usize));
        let attitude = Rc::new(AttitudeMonitor::spawn());

        let (cmd_tx, cmd_rx) = mpsc::channel::<WorkerCommand>();
        let (event_tx, event_rx) = mpsc::channel::<WorkerEvent>();
        let latest_frame: Arc<Mutex<Option<LatestFrame>>> = Arc::new(Mutex::new(None));
        let worker_handle = Rc::new(RefCell::new(Some(spawn_camera_worker(
            profile.clone(),
            cmd_rx,
            event_tx,
            Arc::clone(&latest_frame),
        ))));

        // Root overlay: camera shell underneath, built-in full-screen gallery lightbox on top.
        let app_overlay = gtk4::Overlay::new();
        app_overlay.add_css_class("camera-root");

        let main_vbox = gtk4::Box::new(gtk4::Orientation::Vertical, 0);
        main_vbox.set_vexpand(true);
        main_vbox.set_hexpand(true);

        // =====================================================================
        // 1. TOP CONTROL BAR (mode-adaptive Realme UI icons)
        // =====================================================================
        let top_bar = gtk4::Box::new(gtk4::Orientation::Horizontal, 4);
        top_bar.add_css_class("top-bar");
        top_bar.set_halign(gtk4::Align::Fill);

        let btn_flash = gtk4::Button::with_label("⚡ 关");
        btn_flash.add_css_class("top-icon-btn");
        let btn_hdr = gtk4::Button::with_label("HDR");
        btn_hdr.add_css_class("top-icon-btn");
        btn_hdr.add_css_class("active");
        let btn_ai = gtk4::Button::with_label("AI");
        btn_ai.add_css_class("top-icon-btn");
        let btn_video_spec = gtk4::Button::with_label("1080P 30fps");
        btn_video_spec.add_css_class("video-spec-pill");
        btn_video_spec.set_visible(false);
        let btn_pro_raw = gtk4::Button::with_label("JPG");
        btn_pro_raw.add_css_class("top-icon-btn");
        btn_pro_raw.set_visible(false);
        let btn_pro_hist = gtk4::Button::with_label("直方图");
        btn_pro_hist.add_css_class("top-icon-btn");
        btn_pro_hist.set_visible(false);
        let btn_pro_peak = gtk4::Button::with_label("峰值");
        btn_pro_peak.add_css_class("top-icon-btn");
        btn_pro_peak.set_visible(false);
        let btn_aspect = gtk4::Button::with_label("4:3");
        btn_aspect.add_css_class("top-icon-btn");
        let btn_timer = gtk4::Button::with_label("⏱");
        btn_timer.add_css_class("top-icon-btn");
        let btn_filter = gtk4::Button::with_label("滤镜");
        btn_filter.add_css_class("top-icon-btn");
        let btn_settings = gtk4::Button::with_label("⚙");
        btn_settings.add_css_class("top-icon-btn");

        let top_spacer_l = gtk4::Box::new(gtk4::Orientation::Horizontal, 0);
        top_spacer_l.set_hexpand(true);
        let top_spacer_r = gtk4::Box::new(gtk4::Orientation::Horizontal, 0);
        top_spacer_r.set_hexpand(true);

        top_bar.append(&btn_flash);
        top_bar.append(&btn_hdr);
        top_bar.append(&btn_ai);
        top_bar.append(&btn_pro_raw);
        top_bar.append(&btn_pro_hist);
        top_bar.append(&btn_pro_peak);
        top_bar.append(&top_spacer_l);
        top_bar.append(&btn_video_spec);
        top_bar.append(&btn_aspect);
        top_bar.append(&top_spacer_r);
        top_bar.append(&btn_timer);
        top_bar.append(&btn_filter);
        top_bar.append(&btn_settings);
        main_vbox.append(&top_bar);

        // =====================================================================
        // 2. VIEWFINDER OVERLAY (Live Picture + Cairo HUD + Drawers + Focal Pill)
        // =====================================================================
        let vf_overlay = gtk4::Overlay::new();
        vf_overlay.add_css_class("viewfinder-frame");
        vf_overlay.set_vexpand(true);
        vf_overlay.set_hexpand(true);

        let picture = gtk4::Picture::new();
        picture.set_can_shrink(true);
        picture.set_hexpand(true);
        picture.set_vexpand(true);
        picture.set_content_fit(gtk4::ContentFit::Contain);
        vf_overlay.set_child(Some(&picture));

        let hud_canvas = gtk4::DrawingArea::new();
        hud_canvas.set_hexpand(true);
        hud_canvas.set_vexpand(true);
        hud_canvas.set_can_target(false);
        {
            let hs = Rc::clone(&hud_state);
            hud_canvas.set_draw_func(move |_area, cr, w, h| {
                draw_hud_overlay(cr, w as f64, h as f64, &hs.borrow());
            });
        }
        vf_overlay.add_overlay(&hud_canvas);

        // Top-center Recording Timer Pill & Toast Banner
        let rec_timer_lbl = gtk4::Label::new(Some("● 00:00"));
        rec_timer_lbl.add_css_class("rec-timer-pill");
        rec_timer_lbl.set_halign(gtk4::Align::Center);
        rec_timer_lbl.set_valign(gtk4::Align::Start);
        rec_timer_lbl.set_margin_top(10);
        rec_timer_lbl.set_visible(false);
        vf_overlay.add_overlay(&rec_timer_lbl);

        let toast_lbl = gtk4::Label::new(None);
        toast_lbl.add_css_class("toast-pill");
        toast_lbl.set_halign(gtk4::Align::Center);
        toast_lbl.set_valign(gtk4::Align::Start);
        toast_lbl.set_margin_top(46);
        toast_lbl.set_visible(false);
        vf_overlay.add_overlay(&toast_lbl);
        let toast_deadline: Rc<RefCell<Option<Instant>>> = Rc::new(RefCell::new(None));

        let debug_hud_lbl = gtk4::Label::new(None);
        debug_hud_lbl.add_css_class("hud-debug-pill");
        debug_hud_lbl.set_halign(gtk4::Align::Start);
        debug_hud_lbl.set_valign(gtk4::Align::Start);
        debug_hud_lbl.set_margin_top(8);
        debug_hud_lbl.set_margin_start(8);
        debug_hud_lbl.set_visible(false);
        vf_overlay.add_overlay(&debug_hud_lbl);

        // --- Floating Drawer A: Video Resolution & FPS & Codec Selector ---
        let video_sheet = gtk4::Box::new(gtk4::Orientation::Vertical, 10);
        video_sheet.add_css_class("floating-sheet");
        video_sheet.set_halign(gtk4::Align::Fill);
        video_sheet.set_valign(gtk4::Align::Start);
        video_sheet.set_visible(false);
        let video_res_title = gtk4::Label::new(Some("视频分辨率与帧率 (Qualcomm Iris VPU20)"));
        video_res_title.add_css_class("sheet-title");
        video_res_title.set_halign(gtk4::Align::Start);
        video_sheet.append(&video_res_title);
        let video_tiers_row = gtk4::Box::new(gtk4::Orientation::Horizontal, 6);
        video_tiers_row.set_homogeneous(true);
        let video_tier_defs = [
            ("720P 30", VideoProfile::hd_720_30(VideoCodec::Hevc)),
            ("1080P 30", VideoProfile::fhd_1080_30(VideoCodec::Hevc)),
            ("1080P 60", VideoProfile::fhd_1080_60(VideoCodec::Hevc)),
            ("4K 30", VideoProfile::uhd_4k_30(VideoCodec::Hevc)),
        ];
        let mut video_tier_btns: Vec<(gtk4::Button, VideoProfile)> = Vec::new();
        for (lbl, vp) in video_tier_defs {
            let b = gtk4::Button::with_label(lbl);
            b.add_css_class("chip-btn");
            video_tiers_row.append(&b);
            video_tier_btns.push((b, vp));
        }
        video_sheet.append(&video_tiers_row);
        let video_codec_row = gtk4::Box::new(gtk4::Orientation::Horizontal, 8);
        let btn_codec_hevc = gtk4::Button::with_label("H.265 (HEVC 推荐)");
        btn_codec_hevc.add_css_class("chip-btn");
        btn_codec_hevc.add_css_class("active");
        let btn_codec_h264 = gtk4::Button::with_label("H.264 (AVC)");
        btn_codec_h264.add_css_class("chip-btn");
        let btn_video_eis = gtk4::Button::with_label("防抖: 开");
        btn_video_eis.add_css_class("chip-btn");
        btn_video_eis.add_css_class("active");
        video_codec_row.append(&btn_codec_hevc);
        video_codec_row.append(&btn_codec_h264);
        video_codec_row.append(&btn_video_eis);
        video_sheet.append(&video_codec_row);
        vf_overlay.add_overlay(&video_sheet);

        // --- Floating Drawer B: Color Filters Strip ---
        let filter_sheet = gtk4::Box::new(gtk4::Orientation::Vertical, 8);
        filter_sheet.add_css_class("floating-sheet");
        filter_sheet.set_halign(gtk4::Align::Fill);
        filter_sheet.set_valign(gtk4::Align::End);
        filter_sheet.set_margin_bottom(58);
        filter_sheet.set_visible(false);
        let filter_scroll = gtk4::ScrolledWindow::builder()
            .hscrollbar_policy(gtk4::PolicyType::Automatic)
            .vscrollbar_policy(gtk4::PolicyType::Never)
            .build();
        let filter_row = gtk4::Box::new(gtk4::Orientation::Horizontal, 6);
        let all_filters = [
            ColorFilter::Original,
            ColorFilter::AiVivid,
            ColorFilter::StreetFilm,
            ColorFilter::StreetMono,
            ColorFilter::PortraitSoft,
            ColorFilter::MicroBlue,
            ColorFilter::MicroGold,
            ColorFilter::MicroContrast,
        ];
        let mut filter_btns: Vec<(gtk4::Button, ColorFilter)> = Vec::new();
        for f in all_filters {
            let b = gtk4::Button::with_label(f.label());
            b.add_css_class("chip-btn");
            if f == ColorFilter::Original {
                b.add_css_class("active");
            }
            filter_row.append(&b);
            filter_btns.push((b, f));
        }
        filter_scroll.set_child(Some(&filter_row));
        filter_sheet.append(&filter_scroll);
        vf_overlay.add_overlay(&filter_sheet);

        // --- Floating Drawer C: "更多 (More)" Mode Grid (1:1 Realme UI) ---
        let more_sheet = gtk4::Box::new(gtk4::Orientation::Vertical, 10);
        more_sheet.add_css_class("floating-sheet");
        more_sheet.set_halign(gtk4::Align::Fill);
        more_sheet.set_valign(gtk4::Align::End);
        more_sheet.set_margin_bottom(12);
        more_sheet.set_visible(false);
        let more_title = gtk4::Label::new(Some("更多拍摄模式"));
        more_title.add_css_class("sheet-title");
        more_title.set_halign(gtk4::Align::Start);
        more_sheet.append(&more_title);

        let more_grid = gtk4::Grid::new();
        more_grid.set_row_spacing(8);
        more_grid.set_column_spacing(8);
        more_grid.set_column_homogeneous(true);
        let more_modes = [
            ("50MP 高像素", CameraMode::HiRes),
            ("150° 超广角", CameraMode::Fisheye150),
            ("鱼眼镜头", CameraMode::FisheyeCircle),
            ("显微镜", CameraMode::Microscope),
            ("微距", CameraMode::Macro),
            ("延时摄影", CameraMode::Timelapse),
            ("电影 21:9", CameraMode::Movie),
        ];
        let mut more_tile_btns: Vec<(gtk4::Button, CameraMode)> = Vec::new();
        for (idx, (lbl, mode)) in more_modes.iter().enumerate() {
            let b = gtk4::Button::with_label(lbl);
            b.add_css_class("more-tile-btn");
            more_grid.attach(&b, (idx % 3) as i32, (idx / 3) as i32, 1, 1);
            more_tile_btns.push((b, *mode));
        }
        more_sheet.append(&more_grid);
        vf_overlay.add_overlay(&more_sheet);

        // --- Floating Drawer D: Settings Sheet ---
        let settings_sheet = gtk4::Box::new(gtk4::Orientation::Vertical, 10);
        settings_sheet.add_css_class("floating-sheet");
        settings_sheet.set_halign(gtk4::Align::Fill);
        settings_sheet.set_valign(gtk4::Align::Start);
        settings_sheet.set_visible(false);
        let settings_title = gtk4::Label::new(Some("相机设置 · Realme GT2 Pro"));
        settings_title.add_css_class("sheet-title");
        settings_title.set_halign(gtk4::Align::Start);
        settings_sheet.append(&settings_title);

        let set_row1 = gtk4::Box::new(gtk4::Orientation::Horizontal, 6);
        set_row1.set_homogeneous(true);
        let btn_set_grid = gtk4::Button::with_label("网格: 关闭");
        btn_set_grid.add_css_class("chip-btn");
        let btn_set_level = gtk4::Button::with_label("水平仪: 关");
        btn_set_level.add_css_class("chip-btn");
        let btn_set_mirror = gtk4::Button::with_label("自拍镜像: 开");
        btn_set_mirror.add_css_class("chip-btn");
        btn_set_mirror.add_css_class("active");
        set_row1.append(&btn_set_grid);
        set_row1.append(&btn_set_level);
        set_row1.append(&btn_set_mirror);

        let set_row2 = gtk4::Box::new(gtk4::Orientation::Horizontal, 6);
        set_row2.set_homogeneous(true);
        let btn_set_raw = gtk4::Button::with_label("格式: JPEG");
        btn_set_raw.add_css_class("chip-btn");
        let btn_set_zebra = gtk4::Button::with_label("斑马纹: 关");
        btn_set_zebra.add_css_class("chip-btn");
        let btn_set_hud = gtk4::Button::with_label("调试参数: 关");
        btn_set_hud.add_css_class("chip-btn");
        set_row2.append(&btn_set_raw);
        set_row2.append(&btn_set_zebra);
        set_row2.append(&btn_set_hud);

        settings_sheet.append(&set_row1);
        settings_sheet.append(&set_row2);
        vf_overlay.add_overlay(&settings_sheet);

        // --- Floating Focal Pill Bar directly over bottom of viewfinder ---
        let focal_outer = gtk4::Box::new(gtk4::Orientation::Horizontal, 8);
        focal_outer.set_halign(gtk4::Align::Center);
        focal_outer.set_valign(gtk4::Align::End);
        focal_outer.set_margin_bottom(12);

        let focal_capsule = gtk4::Box::new(gtk4::Orientation::Horizontal, 2);
        focal_capsule.add_css_class("focal-capsule");

        let btn_f_06 = gtk4::Button::with_label("0.6x");
        let btn_f_1x = gtk4::Button::with_label("1x");
        let btn_f_2x = gtk4::Button::with_label("2x");
        let btn_f_5x = gtk4::Button::with_label("5x");
        let btn_f_20x = gtk4::Button::with_label("20x");
        let btn_f_40x = gtk4::Button::with_label("40x");
        let btn_f_macro1 = gtk4::Button::with_label("微距 1x");
        let btn_f_macro2 = gtk4::Button::with_label("微距 2x");
        for b in [
            &btn_f_06,
            &btn_f_1x,
            &btn_f_2x,
            &btn_f_5x,
            &btn_f_20x,
            &btn_f_40x,
            &btn_f_macro1,
            &btn_f_macro2,
        ] {
            b.add_css_class("focal-dot-btn");
            focal_capsule.append(b);
        }
        btn_f_1x.add_css_class("active");
        btn_f_20x.set_visible(false);
        btn_f_40x.set_visible(false);
        btn_f_macro1.set_visible(false);
        btn_f_macro2.set_visible(false);

        // Contextual pill beside focal capsule: 150° toggle on UW, Photo/Video on Microscope, etc.
        let btn_ctx_sub = gtk4::Button::with_label("150°");
        btn_ctx_sub.add_css_class("sub-pill-btn");
        btn_ctx_sub.set_visible(false);

        focal_outer.append(&focal_capsule);
        focal_outer.append(&btn_ctx_sub);
        vf_overlay.add_overlay(&focal_outer);

        main_vbox.append(&vf_overlay);

        // =====================================================================
        // 3. BOTTOM 3-TIER CONTROL DECK (Pro Bar -> Mode Carousel -> Shutter Row)
        // =====================================================================
        let bottom_deck = gtk4::Box::new(gtk4::Orientation::Vertical, 4);
        bottom_deck.add_css_class("bottom-deck");

        // --- Tier 3A: Pro Mode 5-Knob Bar + Slider ---
        let pro_panel = gtk4::Box::new(gtk4::Orientation::Vertical, 4);
        pro_panel.add_css_class("pro-bar");
        pro_panel.set_visible(false);

        let pro_slider_row = gtk4::Box::new(gtk4::Orientation::Horizontal, 6);
        let pro_slider = gtk4::Scale::with_range(gtk4::Orientation::Horizontal, -3.0, 3.0, 0.1);
        pro_slider.add_css_class("pro-scale");
        pro_slider.set_draw_value(false);
        pro_slider.set_hexpand(true);
        pro_slider.set_value(0.0);
        let btn_pro_auto = gtk4::Button::with_label("AUTO");
        btn_pro_auto.add_css_class("sub-pill-btn");
        pro_slider_row.append(&pro_slider);
        pro_slider_row.append(&btn_pro_auto);
        pro_panel.append(&pro_slider_row);

        let pro_knobs = gtk4::Box::new(gtk4::Orientation::Horizontal, 2);
        pro_knobs.set_homogeneous(true);
        let btn_p_iso = gtk4::Button::with_label("ISO\nAUTO");
        let btn_p_shutter = gtk4::Button::with_label("S\nAUTO");
        let btn_p_ev = gtk4::Button::with_label("EV\n0.0");
        let btn_p_focus = gtk4::Button::with_label("AF\nAUTO");
        let btn_p_wb = gtk4::Button::with_label("WB\nAUTO");
        for b in [
            &btn_p_iso,
            &btn_p_shutter,
            &btn_p_ev,
            &btn_p_focus,
            &btn_p_wb,
        ] {
            b.add_css_class("pro-param-btn");
            pro_knobs.append(b);
        }
        btn_p_ev.add_css_class("active");
        pro_panel.append(&pro_knobs);
        bottom_deck.append(&pro_panel);

        // --- Tier 3B: Horizontal Mode Carousel (1:1 Realme UI order) ---
        let mode_scroll = gtk4::ScrolledWindow::builder()
            .hscrollbar_policy(gtk4::PolicyType::Automatic)
            .vscrollbar_policy(gtk4::PolicyType::Never)
            .build();
        let mode_row = gtk4::Box::new(gtk4::Orientation::Horizontal, 2);
        mode_row.add_css_class("mode-carousel");
        mode_row.set_halign(gtk4::Align::Center);

        let primary_modes = [
            CameraMode::Night,
            CameraMode::Street,
            CameraMode::Video,
            CameraMode::Photo,
            CameraMode::Portrait,
            CameraMode::Pro,
        ];
        let mut mode_btns: Vec<(gtk4::Button, CameraMode)> = Vec::new();
        for m in primary_modes {
            let b = gtk4::Button::with_label(m.label());
            b.add_css_class("mode-tab-btn");
            if m == CameraMode::Photo {
                b.add_css_class("active");
            }
            mode_row.append(&b);
            mode_btns.push((b, m));
        }
        let btn_active_more = gtk4::Button::with_label("显微镜 ×");
        btn_active_more.add_css_class("mode-tab-btn");
        btn_active_more.add_css_class("active");
        btn_active_more.set_visible(false);
        mode_row.append(&btn_active_more);

        let btn_more = gtk4::Button::with_label("更多");
        btn_more.add_css_class("mode-tab-btn");
        mode_row.append(&btn_more);

        mode_scroll.set_child(Some(&mode_row));
        bottom_deck.append(&mode_scroll);

        // --- Tier 3C: Iconic 3-Slot Shutter Row ---
        let shutter_row = gtk4::Box::new(gtk4::Orientation::Horizontal, 0);
        shutter_row.set_halign(gtk4::Align::Fill);
        shutter_row.set_margin_top(6);
        shutter_row.set_margin_bottom(2);
        shutter_row.set_margin_start(28);
        shutter_row.set_margin_end(28);

        // Left: Circular live thumbnail button
        let btn_thumb = gtk4::Button::new();
        btn_thumb.add_css_class("thumb-btn");
        btn_thumb.set_overflow(gtk4::Overflow::Hidden);
        btn_thumb.set_valign(gtk4::Align::Center);
        let thumb_pic = gtk4::Picture::new();
        thumb_pic.set_content_fit(gtk4::ContentFit::Cover);
        thumb_pic.set_size_request(46, 46);
        if let Some(first) = gallery_files.borrow().first() {
            if let Some(tex) = load_texture_from_file(first) {
                thumb_pic.set_paintable(Some(&tex));
            }
        }
        btn_thumb.set_child(Some(&thumb_pic));

        let sh_spacer_l = gtk4::Box::new(gtk4::Orientation::Horizontal, 0);
        sh_spacer_l.set_hexpand(true);
        let sh_spacer_r = gtk4::Box::new(gtk4::Orientation::Horizontal, 0);
        sh_spacer_r.set_hexpand(true);

        // Center: Iconic 74px Double-Ring Shutter
        let btn_shutter = gtk4::Button::new();
        btn_shutter.add_css_class("shutter-outer");
        btn_shutter.set_valign(gtk4::Align::Center);
        let shutter_core = gtk4::Box::new(gtk4::Orientation::Horizontal, 0);
        shutter_core.add_css_class("shutter-core");
        btn_shutter.set_child(Some(&shutter_core));

        // Right: Flip Camera / Snapshot-during-video
        let btn_flip = gtk4::Button::from_icon_name("camera-switch-symbolic");
        btn_flip.add_css_class("circle-action-btn");
        btn_flip.set_valign(gtk4::Align::Center);

        shutter_row.append(&btn_thumb);
        shutter_row.append(&sh_spacer_l);
        shutter_row.append(&btn_shutter);
        shutter_row.append(&sh_spacer_r);
        shutter_row.append(&btn_flip);
        bottom_deck.append(&shutter_row);

        main_vbox.append(&bottom_deck);
        app_overlay.set_child(Some(&main_vbox));

        // =====================================================================
        // 4. BUILT-IN FULL-SCREEN QUICK GALLERY LIGHTBOX
        // =====================================================================
        let gallery_box = gtk4::Box::new(gtk4::Orientation::Vertical, 8);
        gallery_box.add_css_class("gallery-overlay");
        gallery_box.set_visible(false);

        let gal_top = gtk4::Box::new(gtk4::Orientation::Horizontal, 8);
        let btn_gal_back = gtk4::Button::with_label("← 返回相机");
        btn_gal_back.add_css_class("chip-btn");
        let gal_meta = gtk4::Label::new(Some("相册"));
        gal_meta.add_css_class("gallery-meta");
        gal_meta.set_hexpand(true);
        let btn_gal_del = gtk4::Button::with_label("删除");
        btn_gal_del.add_css_class("chip-btn");
        gal_top.append(&btn_gal_back);
        gal_top.append(&gal_meta);
        gal_top.append(&btn_gal_del);

        let gal_pic = gtk4::Picture::new();
        gal_pic.set_hexpand(true);
        gal_pic.set_vexpand(true);
        gal_pic.set_content_fit(gtk4::ContentFit::Contain);

        let gal_nav = gtk4::Box::new(gtk4::Orientation::Horizontal, 16);
        gal_nav.set_halign(gtk4::Align::Center);
        let btn_gal_prev = gtk4::Button::with_label("上一张");
        btn_gal_prev.add_css_class("chip-btn");
        let btn_gal_next = gtk4::Button::with_label("下一张");
        btn_gal_next.add_css_class("chip-btn");
        gal_nav.append(&btn_gal_prev);
        gal_nav.append(&btn_gal_next);

        gallery_box.append(&gal_top);
        gallery_box.append(&gal_pic);
        gallery_box.append(&gal_nav);
        app_overlay.add_overlay(&gallery_box);

        // =====================================================================
        // 5. UNIFIED UI REFRESH HELPER
        // =====================================================================
        let video_tier_btns_rc = Rc::new(video_tier_btns);
        let filter_btns_rc = Rc::new(filter_btns);
        let mode_btns_rc = Rc::new(mode_btns);
        let more_tile_btns_rc = Rc::new(more_tile_btns);
        let slider_syncing = Rc::new(RefCell::new(false));

        let refresh_ui: Rc<dyn Fn()> = {
            let ui_state = Rc::clone(&ui_state);
            let active_drawer = Rc::clone(&active_drawer);
            let hud_state = Rc::clone(&hud_state);
            let btn_flash = btn_flash.clone();
            let btn_hdr = btn_hdr.clone();
            let btn_ai = btn_ai.clone();
            let btn_video_spec = btn_video_spec.clone();
            let btn_pro_raw = btn_pro_raw.clone();
            let btn_pro_hist = btn_pro_hist.clone();
            let btn_pro_peak = btn_pro_peak.clone();
            let btn_aspect = btn_aspect.clone();
            let btn_timer = btn_timer.clone();
            let btn_filter = btn_filter.clone();
            let video_sheet = video_sheet.clone();
            let filter_sheet = filter_sheet.clone();
            let more_sheet = more_sheet.clone();
            let settings_sheet = settings_sheet.clone();
            let btn_f_06 = btn_f_06.clone();
            let btn_f_1x = btn_f_1x.clone();
            let btn_f_2x = btn_f_2x.clone();
            let btn_f_5x = btn_f_5x.clone();
            let btn_f_20x = btn_f_20x.clone();
            let btn_f_40x = btn_f_40x.clone();
            let btn_f_macro1 = btn_f_macro1.clone();
            let btn_f_macro2 = btn_f_macro2.clone();
            let btn_ctx_sub = btn_ctx_sub.clone();
            let pro_panel = pro_panel.clone();
            let btn_active_more = btn_active_more.clone();
            let btn_more = btn_more.clone();
            let btn_shutter = btn_shutter.clone();
            let btn_flip = btn_flip.clone();
            let debug_hud_lbl = debug_hud_lbl.clone();
            let video_tier_btns_rc = Rc::clone(&video_tier_btns_rc);
            let filter_btns_rc = Rc::clone(&filter_btns_rc);
            let mode_btns_rc = Rc::clone(&mode_btns_rc);
            let more_tile_btns_rc = Rc::clone(&more_tile_btns_rc);
            let btn_codec_hevc = btn_codec_hevc.clone();
            let btn_codec_h264 = btn_codec_h264.clone();
            let btn_video_eis = btn_video_eis.clone();
            let btn_set_grid = btn_set_grid.clone();
            let btn_set_level = btn_set_level.clone();
            let btn_set_mirror = btn_set_mirror.clone();
            let btn_set_raw = btn_set_raw.clone();
            let btn_set_zebra = btn_set_zebra.clone();
            let btn_set_hud = btn_set_hud.clone();

            Rc::new(move || {
                let st = ui_state.borrow();
                let drawer = *active_drawer.borrow();

                // Update HUD overlay flags
                {
                    let mut h = hud_state.borrow_mut();
                    h.mode = st.mode;
                    h.grid = st.grid;
                    h.show_level = st.pro.show_level;
                    h.show_histogram = st.mode == CameraMode::Pro && st.pro.show_histogram;
                    h.ae_af_locked = st.ae_af_locked;
                    h.ev_bias = st.pro.ev_bias;
                }

                // Drawers visibility
                video_sheet.set_visible(drawer == ActiveDrawer::VideoSpec);
                filter_sheet.set_visible(drawer == ActiveDrawer::Filters);
                more_sheet.set_visible(drawer == ActiveDrawer::MoreModes);
                settings_sheet.set_visible(drawer == ActiveDrawer::Settings);

                // Top bar mode adaptation
                let is_vid = st.is_video_shutter();
                let is_pro = st.mode == CameraMode::Pro;
                let is_micro = st.mode == CameraMode::Microscope;

                if is_micro {
                    let pct = (st.microscope_torch_ratio * 100.0).round() as u32;
                    if st.flash == FlashMode::Torch && pct > 0 {
                        btn_flash.set_label(&format!("🔦 {pct}%"));
                        btn_flash.add_css_class("active");
                    } else {
                        btn_flash.set_label("🔦 关");
                        btn_flash.remove_css_class("active");
                    }
                } else {
                    let fl = match st.flash {
                        FlashMode::Off => "⚡ 关",
                        FlashMode::Auto => "⚡ 自动",
                        FlashMode::On => "⚡ 开",
                        FlashMode::Torch => "🔦 常亮",
                    };
                    btn_flash.set_label(fl);
                    if st.flash == FlashMode::Off {
                        btn_flash.remove_css_class("active");
                    } else {
                        btn_flash.add_css_class("active");
                    }
                }

                btn_hdr.set_visible(!is_vid && !is_pro && !is_micro);
                if st.hdr_enabled {
                    btn_hdr.add_css_class("active");
                } else {
                    btn_hdr.remove_css_class("active");
                }

                btn_ai.set_visible(matches!(st.mode, CameraMode::Photo | CameraMode::Portrait));
                if st.ai_scene {
                    btn_ai.add_css_class("active");
                } else {
                    btn_ai.remove_css_class("active");
                }

                btn_video_spec.set_visible(is_vid && !is_micro);
                let codec_tag = match st.video_profile.codec {
                    VideoCodec::Hevc => "HEVC",
                    VideoCodec::H264 => "H264",
                };
                btn_video_spec
                    .set_label(&format!("{} · {codec_tag}", st.video_profile.short_label()));
                if drawer == ActiveDrawer::VideoSpec {
                    btn_video_spec.add_css_class("active");
                } else {
                    btn_video_spec.remove_css_class("active");
                }

                btn_pro_raw.set_visible(is_pro);
                btn_pro_hist.set_visible(is_pro);
                btn_pro_peak.set_visible(is_pro);
                let raw_lbl = match st.pro.still_format {
                    StillFormat::RawPlusJpeg => "RAW+",
                    StillFormat::DngRaw => "RAW",
                    _ => "JPG",
                };
                btn_pro_raw.set_label(raw_lbl);
                if st.pro.still_format != StillFormat::Jpeg {
                    btn_pro_raw.add_css_class("active");
                } else {
                    btn_pro_raw.remove_css_class("active");
                }
                if st.pro.show_histogram {
                    btn_pro_hist.add_css_class("active");
                } else {
                    btn_pro_hist.remove_css_class("active");
                }
                if st.pro.focus_peaking {
                    btn_pro_peak.add_css_class("active");
                } else {
                    btn_pro_peak.remove_css_class("active");
                }

                btn_aspect.set_visible(!is_vid && !is_pro && !is_micro);
                btn_aspect.set_label(st.aspect.label());

                btn_timer.set_visible(!is_vid);
                if st.timer_sec > 0 {
                    btn_timer.set_label(&format!("⏱{}s", st.timer_sec));
                    btn_timer.add_css_class("active");
                } else {
                    btn_timer.set_label("⏱");
                    btn_timer.remove_css_class("active");
                }

                if st.filter != ColorFilter::Original || drawer == ActiveDrawer::Filters {
                    btn_filter.add_css_class("active");
                } else {
                    btn_filter.remove_css_class("active");
                }

                // Video spec sheet highlights
                for (b, vp) in video_tier_btns_rc.iter() {
                    if st.video_profile.width == vp.width && st.video_profile.fps == vp.fps {
                        b.add_css_class("active");
                    } else {
                        b.remove_css_class("active");
                    }
                }
                if st.video_profile.codec == VideoCodec::Hevc {
                    btn_codec_hevc.add_css_class("active");
                    btn_codec_h264.remove_css_class("active");
                } else {
                    btn_codec_h264.add_css_class("active");
                    btn_codec_hevc.remove_css_class("active");
                }
                btn_video_eis.set_label(if st.eis_enabled {
                    "防抖: 开"
                } else {
                    "防抖: 关"
                });
                if st.eis_enabled {
                    btn_video_eis.add_css_class("active");
                } else {
                    btn_video_eis.remove_css_class("active");
                }

                // Filter chips highlights
                for (b, f) in filter_btns_rc.iter() {
                    if st.filter == *f {
                        b.add_css_class("active");
                    } else {
                        b.remove_css_class("active");
                    }
                }

                // Settings chips
                btn_set_grid.set_label(&format!("网格: {}", st.grid.label()));
                if st.grid != GridStyle::Off {
                    btn_set_grid.add_css_class("active");
                } else {
                    btn_set_grid.remove_css_class("active");
                }
                btn_set_level.set_label(if st.pro.show_level {
                    "水平仪: 开"
                } else {
                    "水平仪: 关"
                });
                if st.pro.show_level {
                    btn_set_level.add_css_class("active");
                } else {
                    btn_set_level.remove_css_class("active");
                }
                btn_set_mirror.set_label(if st.mirror_front {
                    "自拍镜像: 开"
                } else {
                    "自拍镜像: 关"
                });
                if st.mirror_front {
                    btn_set_mirror.add_css_class("active");
                } else {
                    btn_set_mirror.remove_css_class("active");
                }
                btn_set_raw.set_label(&format!("格式: {raw_lbl}"));
                if st.pro.still_format != StillFormat::Jpeg {
                    btn_set_raw.add_css_class("active");
                } else {
                    btn_set_raw.remove_css_class("active");
                }
                btn_set_zebra.set_label(if st.pro.zebra_highlights {
                    "斑马纹: 开"
                } else {
                    "斑马纹: 关"
                });
                if st.pro.zebra_highlights {
                    btn_set_zebra.add_css_class("active");
                } else {
                    btn_set_zebra.remove_css_class("active");
                }
                btn_set_hud.set_label(if st.show_debug_hud {
                    "调试参数: 开"
                } else {
                    "调试参数: 关"
                });
                debug_hud_lbl.set_visible(st.show_debug_hud);

                // Focal length pill bar adaptation
                let is_front = st.focal == FocalPreset::Front1x;
                let is_macro = st.mode == CameraMode::Macro;
                let is_street = st.mode == CameraMode::Street;
                let is_portrait = st.mode == CameraMode::Portrait;
                let is_fisheye =
                    matches!(st.mode, CameraMode::Fisheye150 | CameraMode::FisheyeCircle);

                btn_f_06.set_visible(
                    !is_front && !is_micro && !is_macro && !is_portrait && !is_fisheye,
                );
                btn_f_1x.set_visible(!is_front && !is_micro && !is_macro && !is_fisheye);
                btn_f_2x.set_visible(!is_front && !is_micro && !is_macro && !is_fisheye);
                btn_f_5x.set_visible(
                    !is_front
                        && !is_micro
                        && !is_macro
                        && !is_portrait
                        && !is_street
                        && !is_fisheye,
                );
                btn_f_20x.set_visible(is_micro);
                btn_f_40x.set_visible(is_micro);
                btn_f_macro1.set_visible(is_macro);
                btn_f_macro2.set_visible(is_macro);

                if is_street {
                    btn_f_06.set_label("16mm");
                    btn_f_1x.set_label("24mm");
                    btn_f_2x.set_label("50mm");
                } else {
                    btn_f_06.set_label("0.6x");
                    btn_f_1x.set_label("1x");
                    btn_f_2x.set_label("2x");
                }

                for (b, preset) in [
                    (&btn_f_06, FocalPreset::Ultrawide06x),
                    (&btn_f_1x, FocalPreset::Wide1x),
                    (&btn_f_2x, FocalPreset::Crop2x),
                    (&btn_f_5x, FocalPreset::Zoom5x),
                    (&btn_f_20x, FocalPreset::Microscope20x),
                    (&btn_f_40x, FocalPreset::Microscope40x),
                    (&btn_f_macro1, FocalPreset::Macro1x),
                    (&btn_f_macro2, FocalPreset::Macro2x),
                ] {
                    if st.focal == preset {
                        b.add_css_class("active");
                    } else {
                        b.remove_css_class("active");
                    }
                }

                // Contextual sub-pill beside focal capsule
                if is_micro {
                    btn_ctx_sub.set_visible(true);
                    btn_ctx_sub.set_label(if st.microscope_video {
                        "显微录像"
                    } else {
                        "显微拍照"
                    });
                    if st.microscope_video {
                        btn_ctx_sub.add_css_class("active");
                    } else {
                        btn_ctx_sub.remove_css_class("active");
                    }
                } else if is_macro {
                    btn_ctx_sub.set_visible(true);
                    btn_ctx_sub.set_label("切至20x显微");
                    btn_ctx_sub.remove_css_class("active");
                } else if st.focal == FocalPreset::Ultrawide06x && !is_fisheye {
                    btn_ctx_sub.set_visible(true);
                    btn_ctx_sub.set_label("畸变校正 ✓");
                    btn_ctx_sub.add_css_class("active");
                } else if is_fisheye {
                    btn_ctx_sub.set_visible(true);
                    btn_ctx_sub.set_label(if st.mode == CameraMode::FisheyeCircle {
                        "圆形鱼眼"
                    } else {
                        "150° 原生"
                    });
                    btn_ctx_sub.add_css_class("active");
                } else {
                    btn_ctx_sub.set_visible(false);
                }

                // Pro bar visibility
                pro_panel.set_visible(is_pro);

                // Mode carousel active highlights
                let mut is_primary = false;
                for (b, m) in mode_btns_rc.iter() {
                    if st.mode == *m {
                        b.add_css_class("active");
                        is_primary = true;
                    } else {
                        b.remove_css_class("active");
                    }
                }
                if !is_primary {
                    btn_active_more.set_label(&format!("{} ×", st.mode.label()));
                    btn_active_more.set_visible(true);
                } else {
                    btn_active_more.set_visible(false);
                }
                if drawer == ActiveDrawer::MoreModes {
                    btn_more.add_css_class("active");
                } else {
                    btn_more.remove_css_class("active");
                }
                for (b, m) in more_tile_btns_rc.iter() {
                    if st.mode == *m {
                        b.add_css_class("active");
                    } else {
                        b.remove_css_class("active");
                    }
                }

                // Shutter button visual morphing
                btn_shutter.remove_css_class("mode-video");
                btn_shutter.remove_css_class("mode-night");
                btn_shutter.remove_css_class("recording");
                if st.recording {
                    btn_shutter.add_css_class("recording");
                    btn_flip.set_icon_name("camera-photo-symbolic");
                } else {
                    btn_flip.set_icon_name("camera-switch-symbolic");
                    if is_vid {
                        btn_shutter.add_css_class("mode-video");
                    } else if st.mode == CameraMode::Night {
                        btn_shutter.add_css_class("mode-night");
                    }
                }
            })
        };

        let show_toast = {
            let toast_lbl = toast_lbl.clone();
            let toast_deadline = Rc::clone(&toast_deadline);
            Rc::new(move |msg: String| {
                toast_lbl.set_text(&msg);
                toast_lbl.set_visible(true);
                *toast_deadline.borrow_mut() = Some(Instant::now() + Duration::from_millis(2200));
            })
        };

        // =====================================================================
        // 6. WIRE ALL SIGNALS, GESTURES, PRO SLIDER, AND LIGHTBOX
        // =====================================================================
        // Top bar buttons
        {
            let tx = cmd_tx.clone();
            let ui_state = Rc::clone(&ui_state);
            let refresh_ui = Rc::clone(&refresh_ui);
            btn_flash.connect_clicked(move |_| {
                let is_micro = ui_state.borrow().mode == CameraMode::Microscope;
                if is_micro {
                    ui_state.borrow_mut().cycle_microscope_torch();
                    let _ = tx.send(WorkerCommand::CycleMicroscopeTorch);
                } else {
                    let mut st = ui_state.borrow_mut();
                    st.flash = if st.is_video_shutter() {
                        if st.flash == FlashMode::Torch {
                            FlashMode::Off
                        } else {
                            FlashMode::Torch
                        }
                    } else {
                        match st.flash {
                            FlashMode::Off => FlashMode::Auto,
                            FlashMode::Auto => FlashMode::On,
                            FlashMode::On => FlashMode::Torch,
                            FlashMode::Torch => FlashMode::Off,
                        }
                    };
                    let _ = tx.send(WorkerCommand::CycleFlash);
                }
                refresh_ui();
            });
        }
        {
            let tx = cmd_tx.clone();
            let ui_state = Rc::clone(&ui_state);
            let refresh_ui = Rc::clone(&refresh_ui);
            btn_hdr.connect_clicked(move |_| {
                let next = !ui_state.borrow().hdr_enabled;
                ui_state.borrow_mut().hdr_enabled = next;
                let _ = tx.send(WorkerCommand::SetHdr(next));
                refresh_ui();
            });
        }
        {
            let tx = cmd_tx.clone();
            let ui_state = Rc::clone(&ui_state);
            let refresh_ui = Rc::clone(&refresh_ui);
            let show_toast = Rc::clone(&show_toast);
            btn_ai.connect_clicked(move |_| {
                let next = !ui_state.borrow().ai_scene;
                ui_state.borrow_mut().ai_scene = next;
                let _ = tx.send(WorkerCommand::SetAiScene(next));
                show_toast(if next {
                    "AI 场景增强已开启".into()
                } else {
                    "AI 场景增强已关闭".into()
                });
                refresh_ui();
            });
        }
        {
            let active_drawer = Rc::clone(&active_drawer);
            let refresh_ui = Rc::clone(&refresh_ui);
            btn_video_spec.connect_clicked(move |_| {
                let mut d = active_drawer.borrow_mut();
                *d = if *d == ActiveDrawer::VideoSpec {
                    ActiveDrawer::None
                } else {
                    ActiveDrawer::VideoSpec
                };
                drop(d);
                refresh_ui();
            });
        }
        {
            let tx = cmd_tx.clone();
            let ui_state = Rc::clone(&ui_state);
            let refresh_ui = Rc::clone(&refresh_ui);
            btn_pro_raw.connect_clicked(move |_| {
                let next = match ui_state.borrow().pro.still_format {
                    StillFormat::Jpeg => StillFormat::RawPlusJpeg,
                    _ => StillFormat::Jpeg,
                };
                ui_state.borrow_mut().pro.still_format = next;
                let _ = tx.send(WorkerCommand::SetStillFormat(next));
                refresh_ui();
            });
        }
        {
            let ui_state = Rc::clone(&ui_state);
            let refresh_ui = Rc::clone(&refresh_ui);
            btn_pro_hist.connect_clicked(move |_| {
                let next = !ui_state.borrow().pro.show_histogram;
                ui_state.borrow_mut().pro.show_histogram = next;
                refresh_ui();
            });
        }
        {
            let tx = cmd_tx.clone();
            let ui_state = Rc::clone(&ui_state);
            let refresh_ui = Rc::clone(&refresh_ui);
            btn_pro_peak.connect_clicked(move |_| {
                let next = !ui_state.borrow().pro.focus_peaking;
                ui_state.borrow_mut().pro.focus_peaking = next;
                let _ = tx.send(WorkerCommand::SetFocusPeaking(next));
                refresh_ui();
            });
        }
        {
            let tx = cmd_tx.clone();
            let ui_state = Rc::clone(&ui_state);
            let refresh_ui = Rc::clone(&refresh_ui);
            btn_aspect.connect_clicked(move |_| {
                let next = ui_state.borrow().aspect.next();
                ui_state.borrow_mut().aspect = next;
                let _ = tx.send(WorkerCommand::SetAspect(next));
                refresh_ui();
            });
        }
        {
            let ui_state = Rc::clone(&ui_state);
            let refresh_ui = Rc::clone(&refresh_ui);
            let show_toast = Rc::clone(&show_toast);
            btn_timer.connect_clicked(move |_| {
                ui_state.borrow_mut().cycle_timer();
                let s = ui_state.borrow().timer_sec;
                show_toast(if s == 0 {
                    "倒计时关闭".into()
                } else {
                    format!("倒计时 {s} 秒")
                });
                refresh_ui();
            });
        }
        {
            let active_drawer = Rc::clone(&active_drawer);
            let refresh_ui = Rc::clone(&refresh_ui);
            btn_filter.connect_clicked(move |_| {
                let mut d = active_drawer.borrow_mut();
                *d = if *d == ActiveDrawer::Filters {
                    ActiveDrawer::None
                } else {
                    ActiveDrawer::Filters
                };
                drop(d);
                refresh_ui();
            });
        }
        {
            let active_drawer = Rc::clone(&active_drawer);
            let refresh_ui = Rc::clone(&refresh_ui);
            btn_settings.connect_clicked(move |_| {
                let mut d = active_drawer.borrow_mut();
                *d = if *d == ActiveDrawer::Settings {
                    ActiveDrawer::None
                } else {
                    ActiveDrawer::Settings
                };
                drop(d);
                refresh_ui();
            });
        }

        // Video resolution/FPS sheet buttons
        for (b, base_vp) in video_tier_btns_rc.iter().cloned() {
            let tx = cmd_tx.clone();
            let ui_state = Rc::clone(&ui_state);
            let active_drawer = Rc::clone(&active_drawer);
            let refresh_ui = Rc::clone(&refresh_ui);
            let show_toast = Rc::clone(&show_toast);
            b.connect_clicked(move |_| {
                let mut vp = base_vp;
                vp.codec = ui_state.borrow().video_profile.codec;
                ui_state.borrow_mut().video_profile = vp;
                *active_drawer.borrow_mut() = ActiveDrawer::None;
                let _ = tx.send(WorkerCommand::SetVideoProfile(vp));
                show_toast(format!("录像规格: {}", vp.short_label()));
                refresh_ui();
            });
        }
        for (b, codec) in [
            (btn_codec_hevc.clone(), VideoCodec::Hevc),
            (btn_codec_h264.clone(), VideoCodec::H264),
        ] {
            let tx = cmd_tx.clone();
            let ui_state = Rc::clone(&ui_state);
            let refresh_ui = Rc::clone(&refresh_ui);
            b.connect_clicked(move |_| {
                let mut vp = ui_state.borrow().video_profile;
                vp.codec = codec;
                ui_state.borrow_mut().video_profile = vp;
                let _ = tx.send(WorkerCommand::SetVideoProfile(vp));
                refresh_ui();
            });
        }
        {
            let tx = cmd_tx.clone();
            let ui_state = Rc::clone(&ui_state);
            let refresh_ui = Rc::clone(&refresh_ui);
            btn_video_eis.connect_clicked(move |_| {
                let next = !ui_state.borrow().eis_enabled;
                ui_state.borrow_mut().eis_enabled = next;
                let _ = tx.send(WorkerCommand::SetEis(next));
                refresh_ui();
            });
        }

        // Filter strip buttons
        for (b, f) in filter_btns_rc.iter().cloned() {
            let tx = cmd_tx.clone();
            let ui_state = Rc::clone(&ui_state);
            let refresh_ui = Rc::clone(&refresh_ui);
            b.connect_clicked(move |_| {
                ui_state.borrow_mut().filter = f;
                let _ = tx.send(WorkerCommand::SetFilter(f));
                refresh_ui();
            });
        }

        // Settings sheet buttons
        {
            let ui_state = Rc::clone(&ui_state);
            let refresh_ui = Rc::clone(&refresh_ui);
            btn_set_grid.connect_clicked(move |_| {
                let next = ui_state.borrow().grid.next();
                ui_state.borrow_mut().grid = next;
                refresh_ui();
            });
        }
        {
            let ui_state = Rc::clone(&ui_state);
            let refresh_ui = Rc::clone(&refresh_ui);
            btn_set_level.connect_clicked(move |_| {
                let next = !ui_state.borrow().pro.show_level;
                ui_state.borrow_mut().pro.show_level = next;
                refresh_ui();
            });
        }
        {
            let tx = cmd_tx.clone();
            let ui_state = Rc::clone(&ui_state);
            let refresh_ui = Rc::clone(&refresh_ui);
            btn_set_mirror.connect_clicked(move |_| {
                let next = !ui_state.borrow().mirror_front;
                ui_state.borrow_mut().mirror_front = next;
                let _ = tx.send(WorkerCommand::SetMirrorFront(next));
                refresh_ui();
            });
        }
        {
            let tx = cmd_tx.clone();
            let ui_state = Rc::clone(&ui_state);
            let refresh_ui = Rc::clone(&refresh_ui);
            btn_set_raw.connect_clicked(move |_| {
                let next = match ui_state.borrow().pro.still_format {
                    StillFormat::Jpeg => StillFormat::RawPlusJpeg,
                    _ => StillFormat::Jpeg,
                };
                ui_state.borrow_mut().pro.still_format = next;
                let _ = tx.send(WorkerCommand::SetStillFormat(next));
                refresh_ui();
            });
        }
        {
            let tx = cmd_tx.clone();
            let ui_state = Rc::clone(&ui_state);
            let refresh_ui = Rc::clone(&refresh_ui);
            btn_set_zebra.connect_clicked(move |_| {
                let next = !ui_state.borrow().pro.zebra_highlights;
                ui_state.borrow_mut().pro.zebra_highlights = next;
                let _ = tx.send(WorkerCommand::SetZebra(next));
                refresh_ui();
            });
        }
        {
            let ui_state = Rc::clone(&ui_state);
            let refresh_ui = Rc::clone(&refresh_ui);
            btn_set_hud.connect_clicked(move |_| {
                let next = !ui_state.borrow().show_debug_hud;
                ui_state.borrow_mut().show_debug_hud = next;
                refresh_ui();
            });
        }

        // Focal pill buttons
        for (b, preset) in [
            (btn_f_06.clone(), FocalPreset::Ultrawide06x),
            (btn_f_1x.clone(), FocalPreset::Wide1x),
            (btn_f_2x.clone(), FocalPreset::Crop2x),
            (btn_f_5x.clone(), FocalPreset::Zoom5x),
            (btn_f_20x.clone(), FocalPreset::Microscope20x),
            (btn_f_40x.clone(), FocalPreset::Microscope40x),
            (btn_f_macro1.clone(), FocalPreset::Macro1x),
            (btn_f_macro2.clone(), FocalPreset::Macro2x),
        ] {
            let tx = cmd_tx.clone();
            let ui_state = Rc::clone(&ui_state);
            let refresh_ui = Rc::clone(&refresh_ui);
            let show_toast = Rc::clone(&show_toast);
            b.connect_clicked(move |_| {
                if ui_state.borrow_mut().set_focal(preset) {
                    let _ = tx.send(WorkerCommand::SetFocal(preset));
                    if preset == FocalPreset::Ultrawide06x {
                        show_toast("0.6x 超广角 · 出厂畸变校正已启用".into());
                    }
                    refresh_ui();
                }
            });
        }

        // Contextual sub-pill action
        {
            let tx = cmd_tx.clone();
            let ui_state = Rc::clone(&ui_state);
            let refresh_ui = Rc::clone(&refresh_ui);
            let show_toast = Rc::clone(&show_toast);
            btn_ctx_sub.connect_clicked(move |_| {
                let mode = ui_state.borrow().mode;
                let focal = ui_state.borrow().focal;
                if mode == CameraMode::Microscope {
                    let next = !ui_state.borrow().microscope_video;
                    ui_state.borrow_mut().microscope_video = next;
                    let _ = tx.send(WorkerCommand::SetMicroscopeVideo(next));
                } else if mode == CameraMode::Macro {
                    ui_state.borrow_mut().set_mode(CameraMode::Microscope);
                    let _ = tx.send(WorkerCommand::SetMode(CameraMode::Microscope));
                    show_toast("已切换至 20x 显微镜 · 贴近 2-4mm 观察".into());
                } else if focal == FocalPreset::Ultrawide06x {
                    ui_state.borrow_mut().set_mode(CameraMode::Fisheye150);
                    let _ = tx.send(WorkerCommand::SetMode(CameraMode::Fisheye150));
                    show_toast("150° 超广角原始视野".into());
                } else if mode == CameraMode::Fisheye150 {
                    ui_state.borrow_mut().set_mode(CameraMode::FisheyeCircle);
                    let _ = tx.send(WorkerCommand::SetMode(CameraMode::FisheyeCircle));
                } else if mode == CameraMode::FisheyeCircle {
                    ui_state.borrow_mut().set_mode(CameraMode::Photo);
                    let _ = ui_state.borrow_mut().set_focal(FocalPreset::Ultrawide06x);
                    let _ = tx.send(WorkerCommand::SetMode(CameraMode::Photo));
                    let _ = tx.send(WorkerCommand::SetFocal(FocalPreset::Ultrawide06x));
                }
                refresh_ui();
            });
        }

        // Pro mode parameter bar + interactive slider
        let sync_pro_slider: Rc<dyn Fn(ProParam)> = {
            let ui_state = Rc::clone(&ui_state);
            let active_pro_param = Rc::clone(&active_pro_param);
            let pro_slider = pro_slider.clone();
            let slider_syncing = Rc::clone(&slider_syncing);
            let btn_p_iso = btn_p_iso.clone();
            let btn_p_shutter = btn_p_shutter.clone();
            let btn_p_ev = btn_p_ev.clone();
            let btn_p_focus = btn_p_focus.clone();
            let btn_p_wb = btn_p_wb.clone();
            Rc::new(move |param: ProParam| {
                *active_pro_param.borrow_mut() = param;
                *slider_syncing.borrow_mut() = true;
                for (b, p) in [
                    (&btn_p_iso, ProParam::Iso),
                    (&btn_p_shutter, ProParam::Shutter),
                    (&btn_p_ev, ProParam::Ev),
                    (&btn_p_focus, ProParam::Focus),
                    (&btn_p_wb, ProParam::Wb),
                ] {
                    if p == param {
                        b.add_css_class("active");
                    } else {
                        b.remove_css_class("active");
                    }
                }
                let st = ui_state.borrow();
                match param {
                    ProParam::Iso => {
                        pro_slider.set_range(100.0, 1600.0);
                        pro_slider.set_value(st.pro.iso.unwrap_or(200) as f64);
                    }
                    ProParam::Shutter => {
                        pro_slider.set_range(250.0, 100_000.0);
                        pro_slider.set_value(st.pro.exposure_us.unwrap_or(10_000) as f64);
                    }
                    ProParam::Ev => {
                        pro_slider.set_range(-3.0, 3.0);
                        pro_slider.set_value(st.pro.ev_bias as f64);
                    }
                    ProParam::Focus => {
                        pro_slider.set_range(0.0, 1023.0);
                        pro_slider.set_value(st.pro.manual_focus_pos.unwrap_or(320) as f64);
                    }
                    ProParam::Wb => {
                        pro_slider.set_range(2500.0, 8000.0);
                        pro_slider.set_value(st.pro.wb_kelvin.unwrap_or(5500) as f64);
                    }
                }
                *slider_syncing.borrow_mut() = false;
            })
        };

        for (b, p) in [
            (btn_p_iso.clone(), ProParam::Iso),
            (btn_p_shutter.clone(), ProParam::Shutter),
            (btn_p_ev.clone(), ProParam::Ev),
            (btn_p_focus.clone(), ProParam::Focus),
            (btn_p_wb.clone(), ProParam::Wb),
        ] {
            let sync = Rc::clone(&sync_pro_slider);
            b.connect_clicked(move |_| sync(p));
        }

        {
            let tx = cmd_tx.clone();
            let ui_state = Rc::clone(&ui_state);
            let active_pro_param = Rc::clone(&active_pro_param);
            let slider_syncing = Rc::clone(&slider_syncing);
            let btn_p_iso = btn_p_iso.clone();
            let btn_p_shutter = btn_p_shutter.clone();
            let btn_p_ev = btn_p_ev.clone();
            let btn_p_focus = btn_p_focus.clone();
            let btn_p_wb = btn_p_wb.clone();
            pro_slider.connect_value_changed(move |s| {
                if *slider_syncing.borrow() {
                    return;
                }
                let val = s.value();
                match *active_pro_param.borrow() {
                    ProParam::Iso => {
                        let iso = (val.round() as u32 / 50 * 50).clamp(100, 1600);
                        ui_state.borrow_mut().pro.iso = Some(iso);
                        btn_p_iso.set_label(&format!("ISO\n{iso}"));
                        let _ = tx.send(WorkerCommand::SetProIso(Some(iso)));
                    }
                    ProParam::Shutter => {
                        let us = val.round() as u64;
                        ui_state.borrow_mut().pro.exposure_us = Some(us);
                        btn_p_shutter.set_label(&format!("S\n{}", format_shutter_speed(us)));
                        let _ = tx.send(WorkerCommand::SetProExposureUs(Some(us)));
                    }
                    ProParam::Ev => {
                        let ev = val as f32;
                        ui_state.borrow_mut().pro.ev_bias = ev;
                        btn_p_ev.set_label(&format!("EV\n{ev:+.1}"));
                        let _ = tx.send(WorkerCommand::SetProEvBias(ev));
                    }
                    ProParam::Focus => {
                        let pos = val.round() as u32;
                        ui_state.borrow_mut().pro.manual_focus_pos = Some(pos);
                        btn_p_focus.set_label(&format!("MF\n{pos}"));
                        let _ = tx.send(WorkerCommand::SetProManualFocus(Some(pos)));
                    }
                    ProParam::Wb => {
                        let k = (val.round() as u32 / 100 * 100).clamp(2500, 8000);
                        ui_state.borrow_mut().pro.wb_kelvin = Some(k);
                        btn_p_wb.set_label(&format!("WB\n{k}K"));
                        let _ = tx.send(WorkerCommand::SetProWbKelvin(Some(k)));
                    }
                }
            });
        }

        {
            let tx = cmd_tx.clone();
            let ui_state = Rc::clone(&ui_state);
            let active_pro_param = Rc::clone(&active_pro_param);
            let btn_p_iso = btn_p_iso.clone();
            let btn_p_shutter = btn_p_shutter.clone();
            let btn_p_ev = btn_p_ev.clone();
            let btn_p_focus = btn_p_focus.clone();
            let btn_p_wb = btn_p_wb.clone();
            btn_pro_auto.connect_clicked(move |_| match *active_pro_param.borrow() {
                ProParam::Iso => {
                    ui_state.borrow_mut().pro.iso = None;
                    btn_p_iso.set_label("ISO\nAUTO");
                    let _ = tx.send(WorkerCommand::SetProIso(None));
                }
                ProParam::Shutter => {
                    ui_state.borrow_mut().pro.exposure_us = None;
                    btn_p_shutter.set_label("S\nAUTO");
                    let _ = tx.send(WorkerCommand::SetProExposureUs(None));
                }
                ProParam::Ev => {
                    ui_state.borrow_mut().pro.ev_bias = 0.0;
                    btn_p_ev.set_label("EV\n0.0");
                    let _ = tx.send(WorkerCommand::SetProEvBias(0.0));
                }
                ProParam::Focus => {
                    ui_state.borrow_mut().pro.manual_focus_pos = None;
                    btn_p_focus.set_label("AF\nAUTO");
                    let _ = tx.send(WorkerCommand::SetProManualFocus(None));
                }
                ProParam::Wb => {
                    ui_state.borrow_mut().pro.wb_kelvin = None;
                    btn_p_wb.set_label("WB\nAUTO");
                    let _ = tx.send(WorkerCommand::SetProWbKelvin(None));
                }
            });
        }

        // Mode carousel buttons
        for (b, m) in mode_btns_rc.iter().cloned() {
            let tx = cmd_tx.clone();
            let ui_state = Rc::clone(&ui_state);
            let active_drawer = Rc::clone(&active_drawer);
            let refresh_ui = Rc::clone(&refresh_ui);
            b.connect_clicked(move |_| {
                ui_state.borrow_mut().set_mode(m);
                *active_drawer.borrow_mut() = ActiveDrawer::None;
                let _ = tx.send(WorkerCommand::SetMode(m));
                refresh_ui();
            });
        }
        {
            let active_drawer = Rc::clone(&active_drawer);
            let refresh_ui = Rc::clone(&refresh_ui);
            btn_more.connect_clicked(move |_| {
                let mut d = active_drawer.borrow_mut();
                *d = if *d == ActiveDrawer::MoreModes {
                    ActiveDrawer::None
                } else {
                    ActiveDrawer::MoreModes
                };
                drop(d);
                refresh_ui();
            });
        }
        {
            let tx = cmd_tx.clone();
            let ui_state = Rc::clone(&ui_state);
            let active_drawer = Rc::clone(&active_drawer);
            let refresh_ui = Rc::clone(&refresh_ui);
            btn_active_more.connect_clicked(move |_| {
                ui_state.borrow_mut().set_mode(CameraMode::Photo);
                *active_drawer.borrow_mut() = ActiveDrawer::None;
                let _ = tx.send(WorkerCommand::SetMode(CameraMode::Photo));
                refresh_ui();
            });
        }
        for (b, m) in more_tile_btns_rc.iter().cloned() {
            let tx = cmd_tx.clone();
            let ui_state = Rc::clone(&ui_state);
            let active_drawer = Rc::clone(&active_drawer);
            let refresh_ui = Rc::clone(&refresh_ui);
            let show_toast = Rc::clone(&show_toast);
            b.connect_clicked(move |_| {
                ui_state.borrow_mut().set_mode(m);
                *active_drawer.borrow_mut() = ActiveDrawer::None;
                let _ = tx.send(WorkerCommand::SetMode(m));
                match m {
                    CameraMode::Microscope => {
                        show_toast("显微镜模式 · 贴近物体 2-4mm，已开启补光".into())
                    }
                    CameraMode::Macro => show_toast("微距近焦模式 · 适用 5-12cm 近景拍摄".into()),
                    CameraMode::HiRes => show_toast("50MP 高像素模式已开启".into()),
                    CameraMode::Fisheye150 => show_toast("150° 超广角模式".into()),
                    CameraMode::FisheyeCircle => show_toast("圆形鱼眼模式".into()),
                    CameraMode::Timelapse => {
                        show_toast("延时摄影 · 每秒 1 帧合成 30fps 视频".into())
                    }
                    CameraMode::Movie => show_toast("电影 21:9 · 24fps 宽银幕录制".into()),
                    _ => {}
                }
                refresh_ui();
            });
        }

        // Shutter action (supports countdown timer, video toggle, and blink feedback)
        let trigger_shutter: Rc<dyn Fn()> = {
            let tx = cmd_tx.clone();
            let ui_state = Rc::clone(&ui_state);
            let hud_state = Rc::clone(&hud_state);
            let attitude = Rc::clone(&attitude);
            Rc::new(move || {
                let is_vid = ui_state.borrow().is_video_shutter();
                if is_vid {
                    let rot = attitude.snapshot().video_rotation_deg;
                    let _ = tx.send(WorkerCommand::ToggleRecording {
                        video_rotation_deg: rot,
                    });
                    return;
                }
                let timer = ui_state.borrow().timer_sec;
                if timer == 0 {
                    hud_state.borrow_mut().shutter_flash_at = Some(Instant::now());
                    let _ = tx.send(WorkerCommand::CapturePhoto);
                } else {
                    let remaining = Rc::new(RefCell::new(timer));
                    hud_state.borrow_mut().countdown_value = Some(timer);
                    let hs = Rc::clone(&hud_state);
                    let tx_t = tx.clone();
                    glib::timeout_add_local(Duration::from_secs(1), move || {
                        let mut rem = remaining.borrow_mut();
                        if *rem <= 1 {
                            hs.borrow_mut().countdown_value = None;
                            hs.borrow_mut().shutter_flash_at = Some(Instant::now());
                            let _ = tx_t.send(WorkerCommand::CapturePhoto);
                            glib::ControlFlow::Break
                        } else {
                            *rem -= 1;
                            hs.borrow_mut().countdown_value = Some(*rem);
                            glib::ControlFlow::Continue
                        }
                    });
                }
            })
        };

        {
            let trig = Rc::clone(&trigger_shutter);
            btn_shutter.connect_clicked(move |_| trig());
        }

        // Flip / Snapshot-during-video button
        {
            let tx = cmd_tx.clone();
            let ui_state = Rc::clone(&ui_state);
            let refresh_ui = Rc::clone(&refresh_ui);
            btn_flip.connect_clicked(move |_| {
                if ui_state.borrow().recording {
                    let _ = tx.send(WorkerCommand::SnapshotDuringVideo);
                } else {
                    ui_state.borrow_mut().toggle_front_rear();
                    let _ = tx.send(WorkerCommand::ToggleFrontRear);
                    refresh_ui();
                }
            });
        }

        // Viewfinder touch gestures: Tap-to-Focus, Long-Press AE/AF Lock, Vertical Drag EV, Pinch-to-Zoom
        {
            let click = gtk4::GestureClick::new();
            let tx = cmd_tx.clone();
            let pic_ref = picture.clone();
            let hud_state = Rc::clone(&hud_state);
            let active_drawer = Rc::clone(&active_drawer);
            let refresh_ui = Rc::clone(&refresh_ui);
            click.connect_released(move |_, _, x, y| {
                if *active_drawer.borrow() != ActiveDrawer::None {
                    *active_drawer.borrow_mut() = ActiveDrawer::None;
                    refresh_ui();
                    return;
                }
                let w = pic_ref.width().max(1) as f32;
                let h = pic_ref.height().max(1) as f32;
                let nx = (x as f32 / w).clamp(0.05, 0.95);
                let ny = (y as f32 / h).clamp(0.05, 0.95);
                {
                    let mut hs = hud_state.borrow_mut();
                    hs.focus_point = Some((nx, ny));
                    hs.focus_shown_at = Some(Instant::now());
                    hs.ae_af_locked = false;
                }
                let _ = tx.send(WorkerCommand::TapFocus(nx, ny));
            });
            picture.add_controller(click);
        }
        {
            let lp = gtk4::GestureLongPress::new();
            let tx = cmd_tx.clone();
            let ui_state = Rc::clone(&ui_state);
            let hud_state = Rc::clone(&hud_state);
            let show_toast = Rc::clone(&show_toast);
            lp.connect_pressed(move |_, _, _| {
                let locked = !ui_state.borrow().ae_af_locked;
                ui_state.borrow_mut().ae_af_locked = locked;
                hud_state.borrow_mut().ae_af_locked = locked;
                hud_state.borrow_mut().focus_shown_at = Some(Instant::now());
                let _ = tx.send(WorkerCommand::ToggleAeAfLock);
                show_toast(if locked {
                    "AE/AF 已锁定".into()
                } else {
                    "AE/AF 已解锁".into()
                });
            });
            picture.add_controller(lp);
        }
        {
            let drag = gtk4::GestureDrag::new();
            let tx = cmd_tx.clone();
            let ui_state = Rc::clone(&ui_state);
            let hud_state = Rc::clone(&hud_state);
            let start_ev = Rc::new(RefCell::new(0.0_f32));
            let s_ev_b = Rc::clone(&start_ev);
            let ui_b = Rc::clone(&ui_state);
            drag.connect_drag_begin(move |_, _, _| {
                *s_ev_b.borrow_mut() = ui_b.borrow().pro.ev_bias;
            });
            drag.connect_drag_update(move |_, _dx, dy| {
                let focus_active = hud_state
                    .borrow()
                    .focus_shown_at
                    .is_some_and(|t| t.elapsed().as_secs_f32() < 4.0);
                if !focus_active || dy.abs() < 8.0 {
                    return;
                }
                let next_ev = (*start_ev.borrow() - (dy as f32) / 90.0).clamp(-3.0, 3.0);
                ui_state.borrow_mut().pro.ev_bias = next_ev;
                {
                    let mut hs = hud_state.borrow_mut();
                    hs.ev_bias = next_ev;
                    hs.focus_shown_at = Some(Instant::now());
                }
                let _ = tx.send(WorkerCommand::SetProEvBias(next_ev));
            });
            picture.add_controller(drag);
        }
        {
            let pinch = gtk4::GestureZoom::new();
            let tx = cmd_tx.clone();
            let ui_state = Rc::clone(&ui_state);
            let hud_state = Rc::clone(&hud_state);
            let refresh_ui = Rc::clone(&refresh_ui);
            let base_zoom = Rc::new(RefCell::new(1.0_f32));
            let bz_b = Rc::clone(&base_zoom);
            let ui_b = Rc::clone(&ui_state);
            pinch.connect_begin(move |_, _| {
                let st = ui_b.borrow();
                let disp = if st.focal == FocalPreset::Ultrawide06x {
                    0.6 * st.continuous_zoom
                } else {
                    st.continuous_zoom
                };
                *bz_b.borrow_mut() = disp;
            });
            pinch.connect_scale_changed(move |_, scale| {
                let target = (*base_zoom.borrow() * scale as f32).clamp(0.6, 10.0);
                ui_state.borrow_mut().set_pinch_zoom(target);
                hud_state.borrow_mut().zoom_badge = Some((format!("{target:.1}x"), Instant::now()));
                let _ = tx.send(WorkerCommand::SetPinchZoom(target));
                refresh_ui();
            });
            picture.add_controller(pinch);
        }

        // Built-in Quick Gallery Lightbox wiring
        let refresh_gallery: Rc<dyn Fn()> = {
            let gallery_files = Rc::clone(&gallery_files);
            let gallery_idx = Rc::clone(&gallery_idx);
            let gal_pic = gal_pic.clone();
            let gal_meta = gal_meta.clone();
            Rc::new(move || {
                let files = gallery_files.borrow();
                if files.is_empty() {
                    gal_pic.set_paintable(gdk::Paintable::NONE);
                    gal_meta.set_text("暂无照片");
                    return;
                }
                let idx = (*gallery_idx.borrow()).min(files.len() - 1);
                *gallery_idx.borrow_mut() = idx;
                let path = &files[idx];
                if let Some(tex) = load_texture_from_file(path) {
                    let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
                    let sz_kb = fs::metadata(path).map(|m| m.len() / 1024).unwrap_or(0);
                    gal_meta.set_text(&format!(
                        "{}/{} · {} ({}x{}, {} KB)",
                        idx + 1,
                        files.len(),
                        fname,
                        tex.width(),
                        tex.height(),
                        sz_kb
                    ));
                    gal_pic.set_paintable(Some(&tex));
                }
            })
        };

        {
            let gallery_box = gallery_box.clone();
            let gallery_files = Rc::clone(&gallery_files);
            let gallery_idx = Rc::clone(&gallery_idx);
            let refresh_gallery = Rc::clone(&refresh_gallery);
            btn_thumb.connect_clicked(move |_| {
                *gallery_files.borrow_mut() = list_saved_photos();
                *gallery_idx.borrow_mut() = 0;
                refresh_gallery();
                gallery_box.set_visible(true);
            });
        }
        {
            let gallery_box = gallery_box.clone();
            btn_gal_back.connect_clicked(move |_| gallery_box.set_visible(false));
        }
        {
            let gallery_idx = Rc::clone(&gallery_idx);
            let refresh_gallery = Rc::clone(&refresh_gallery);
            btn_gal_prev.connect_clicked(move |_| {
                let cur = *gallery_idx.borrow();
                if cur > 0 {
                    *gallery_idx.borrow_mut() = cur - 1;
                    refresh_gallery();
                }
            });
        }
        {
            let gallery_files = Rc::clone(&gallery_files);
            let gallery_idx = Rc::clone(&gallery_idx);
            let refresh_gallery = Rc::clone(&refresh_gallery);
            btn_gal_next.connect_clicked(move |_| {
                let len = gallery_files.borrow().len();
                let cur = *gallery_idx.borrow();
                if cur + 1 < len {
                    *gallery_idx.borrow_mut() = cur + 1;
                    refresh_gallery();
                }
            });
        }
        {
            let gallery_files = Rc::clone(&gallery_files);
            let gallery_idx = Rc::clone(&gallery_idx);
            let refresh_gallery = Rc::clone(&refresh_gallery);
            let thumb_pic = thumb_pic.clone();
            btn_gal_del.connect_clicked(move |_| {
                let target = {
                    let files = gallery_files.borrow();
                    let idx = *gallery_idx.borrow();
                    files.get(idx).cloned()
                };
                if let Some(p) = target {
                    let _ = fs::remove_file(&p);
                    let _ = fs::remove_file(p.with_extension("dng"));
                }
                let updated = list_saved_photos();
                if let Some(first) = updated.first() {
                    if let Some(tex) = load_texture_from_file(first) {
                        thumb_pic.set_paintable(Some(&tex));
                    }
                } else {
                    thumb_pic.set_paintable(gdk::Paintable::NONE);
                }
                *gallery_files.borrow_mut() = updated;
                refresh_gallery();
            });
        }

        // =====================================================================
        // 7. 60Hz GTK UI PUMP (Viewfinder Texture + HUD + Events + Attitude)
        // =====================================================================
        let transport = Rc::new(RefCell::new(ViewfinderTransport::CpuMemoryTexture));
        {
            let picture = picture.clone();
            let hud_canvas = hud_canvas.clone();
            let hud_state = Rc::clone(&hud_state);
            let rec_timer_lbl = rec_timer_lbl.clone();
            let toast_lbl = toast_lbl.clone();
            let toast_deadline = Rc::clone(&toast_deadline);
            let debug_hud_lbl = debug_hud_lbl.clone();
            let thumb_pic = thumb_pic.clone();
            let gallery_files = Rc::clone(&gallery_files);
            let ui_state = Rc::clone(&ui_state);
            let refresh_ui = Rc::clone(&refresh_ui);
            let show_toast = Rc::clone(&show_toast);
            let attitude = Rc::clone(&attitude);
            let latest_frame = Arc::clone(&latest_frame);
            let transport = Rc::clone(&transport);
            let btn_p_iso = btn_p_iso.clone();
            let btn_p_shutter = btn_p_shutter.clone();
            let btn_p_focus = btn_p_focus.clone();

            glib::timeout_add_local(Duration::from_millis(16), move || {
                while let Ok(ev) = event_rx.try_recv() {
                    match ev {
                        WorkerEvent::Toast(msg) => show_toast(msg),
                        WorkerEvent::RecordingState(rec) => {
                            ui_state.borrow_mut().recording = rec;
                            rec_timer_lbl.set_visible(rec);
                            refresh_ui();
                        }
                        WorkerEvent::MediaSaved(path) => {
                            if let Some(tex) = load_texture_from_file(&path) {
                                thumb_pic.set_paintable(Some(&tex));
                            }
                            *gallery_files.borrow_mut() = list_saved_photos();
                        }
                    }
                }

                if let Some(dl) = *toast_deadline.borrow() {
                    if Instant::now() >= dl {
                        toast_lbl.set_visible(false);
                        *toast_deadline.borrow_mut() = None;
                    }
                }

                let att = attitude.snapshot();
                {
                    let mut hs = hud_state.borrow_mut();
                    hs.roll_deg = att.roll_deg;
                    hs.is_level = att.is_level;
                }

                let frame_opt = latest_frame.lock().ok().and_then(|mut g| g.take());
                if let Some(frame) = frame_opt {
                    let tex = build_viewfinder_texture(
                        &mut transport.borrow_mut(),
                        None,
                        &frame.rgba8,
                        frame.width,
                        frame.height,
                    );
                    picture.set_paintable(Some(&tex));
                    hud_state.borrow_mut().histogram = frame.histogram;
                    debug_hud_lbl.set_text(&frame.hud);

                    if frame.recording {
                        let s = frame.rec_elapsed_secs;
                        rec_timer_lbl.set_text(&format!("● {:02}:{:02}", s / 60, s % 60));
                    }

                    let st = ui_state.borrow();
                    if st.mode == CameraMode::Pro {
                        if st.pro.iso.is_none() {
                            btn_p_iso.set_label(&format!(
                                "ISO\n{}",
                                (frame.analogue_gain * 100.0).round() as u32
                            ));
                        }
                        if st.pro.exposure_us.is_none() {
                            btn_p_shutter.set_label(&format!(
                                "S\n{}",
                                format_shutter_speed(frame.exposure_us)
                            ));
                        }
                        if st.pro.manual_focus_pos.is_none() {
                            if let Some(fp) = frame.focus_pos {
                                btn_p_focus.set_label(&format!("AF\n{fp}"));
                            }
                        }
                    }
                }

                hud_canvas.queue_draw();
                glib::ControlFlow::Continue
            });
        }

        // Hardware volume keys & Space/Return shutter
        let key_ctrl = gtk4::EventControllerKey::new();
        {
            let trig = Rc::clone(&trigger_shutter);
            key_ctrl.connect_key_pressed(move |_, key, _, _| {
                if matches!(
                    key,
                    gdk::Key::AudioRaiseVolume
                        | gdk::Key::AudioLowerVolume
                        | gdk::Key::space
                        | gdk::Key::Return
                ) {
                    trig();
                    glib::Propagation::Stop
                } else {
                    glib::Propagation::Proceed
                }
            });
        }

        refresh_ui();

        let window = adw::ApplicationWindow::builder()
            .application(app)
            .title("OplusCam")
            .default_width(420)
            .default_height(880)
            .content(&app_overlay)
            .build();
        window.add_controller(key_ctrl);

        let shutdown_tx = cmd_tx.clone();
        let handle_ref = Rc::clone(&worker_handle);
        window.connect_close_request(move |_| {
            let _ = shutdown_tx.send(WorkerCommand::Shutdown);
            if let Some(h) = handle_ref.borrow_mut().take() {
                let _ = h.join();
            }
            glib::Propagation::Proceed
        });

        window.present();
    });

    app.run_with_args::<&str>(&[])
}
