use crate::live::PreviewIspEngine;
use crate::state::CameraUiState;
use crate::viewfinder::{DmabufFrameDesc, ViewfinderTransport};
use crate::APPLICATION_ID;
use cam_backend::{
    CameraBackend, CaptureControls, MockReplayBackend, MockSceneConfig, V4l2McBackend,
};
use cam_core::{
    AeState, AwbGains, CameraMode, CameraRole, CdafController, DeviceProfile, FlashMode,
    FocalPreset, FocusPhase, StillFormat, VideoCodec,
};
use cam_isp::{rgba8_to_nv12_bt709, IspConfig};
use cam_photo::capture::encode_rgba8_to_jpeg;
use cam_photo::{BurstMergeConfig, CaptureRequest, StillCapturePipeline};
use cam_video::LiveVideoRecorder;
use gtk4::gdk;
use gtk4::glib;
use gtk4::prelude::*;
use libadwaita as adw;
use std::cell::RefCell;
use std::fs;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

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

enum WorkerCommand {
    SetFocal(FocalPreset),
    SetMode(CameraMode),
    CycleFlash,
    TriggerAf,
    SetEvBias(f32),
    ToggleRaw,
    CapturePhoto,
    ToggleRecording,
    Shutdown,
}

struct LatestFrame {
    width: u32,
    height: u32,
    rgba8: Vec<u8>,
    hud: String,
    recording: bool,
    flash: FlashMode,
}

enum WorkerEvent {
    StatusBanner(String),
    RecordingState(bool),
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

struct WorkerRuntime {
    backend: Box<dyn CameraBackend>,
    isp_label: String,
    ui: CameraUiState,
    torch_ratio: f32,
    ae: AeState,
    wb: AwbGains,
    cdaf: Option<CdafController>,
    focus_pos: Option<u32>,
    active_role: Option<CameraRole>,
}

impl WorkerRuntime {
    fn open_active_camera(&mut self, event_tx: &mpsc::Sender<WorkerEvent>) {
        let role = self.ui.focal.target_role();
        if self.active_role == Some(role) {
            let _ = self.backend.apply_controls(&CaptureControls {
                exposure_us: Some(self.ae.exposure_us),
                analogue_gain: Some(self.ae.analogue_gain),
                focus_position: self.focus_pos,
                flash_mode: self.ui.flash,
                torch_ratio: self.torch_ratio,
            });
            return;
        }
        let _ = self.backend.stop_stream();
        match self.backend.select_camera(role) {
            Ok(cam) => {
                let cam = cam.clone();
                self.ae = AeState::new(cam.analogue_gain.max_gain);
                self.wb = AwbGains::default();
                self.cdaf = cam.focus.clone().map(CdafController::new);
                self.focus_pos = self.cdaf.as_mut().map(|af| af.trigger());
                let _ = self.backend.apply_controls(&CaptureControls {
                    exposure_us: Some(self.ae.exposure_us),
                    analogue_gain: Some(self.ae.analogue_gain),
                    focus_position: self.focus_pos,
                    flash_mode: self.ui.flash,
                    torch_ratio: self.torch_ratio,
                });
                if let Err(e) = self
                    .backend
                    .start_stream(cam.default_width, cam.default_height)
                {
                    let _ = event_tx.send(WorkerEvent::StatusBanner(format!(
                        "Stream error ({}): {e}",
                        cam.id
                    )));
                    self.active_role = None;
                } else {
                    self.active_role = Some(role);
                    let _ = event_tx.send(WorkerEvent::StatusBanner(format!(
                        "{} ({}) · {}",
                        cam.label, cam.sensor_entity, self.isp_label
                    )));
                }
            }
            Err(e) => {
                let _ = event_tx.send(WorkerEvent::StatusBanner(format!("Select error: {e}")));
            }
        }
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
            let _ = event_tx.send(WorkerEvent::StatusBanner(
                "No CAMSS hardware detected — running Mock preview".into(),
            ));
            Box::new(MockReplayBackend::from_profile(
                &profile,
                MockSceneConfig::default(),
            ))
        };

        let mut isp = PreviewIspEngine::auto();
        let torch_ratio = profile
            .flash
            .as_ref()
            .map_or(0.35, |f| f.microscope_torch_ratio);
        let mut rt = WorkerRuntime {
            backend,
            isp_label: isp.backend_label(),
            ui: CameraUiState::from_profile(&profile),
            torch_ratio,
            ae: AeState::new(16.0),
            wb: AwbGains::default(),
            cdaf: None,
            focus_pos: None,
            active_role: None,
        };
        let mut recorder: Option<LiveVideoRecorder> = None;
        let mut rec_started: Option<Instant> = None;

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
                    WorkerCommand::CycleFlash => {
                        rt.ui.flash = match rt.ui.flash {
                            FlashMode::Off => FlashMode::Torch,
                            FlashMode::Torch => FlashMode::Auto,
                            FlashMode::Auto | FlashMode::On => FlashMode::Off,
                        };
                        let _ = rt.backend.apply_controls(&CaptureControls {
                            exposure_us: Some(rt.ae.exposure_us),
                            analogue_gain: Some(rt.ae.analogue_gain),
                            focus_position: rt.focus_pos,
                            flash_mode: rt.ui.flash,
                            torch_ratio: rt.torch_ratio,
                        });
                        let _ = event_tx.send(WorkerEvent::StatusBanner(format!(
                            "Flash: {:?}",
                            rt.ui.flash
                        )));
                    }
                    WorkerCommand::TriggerAf => {
                        if let Some(af) = rt.cdaf.as_mut() {
                            rt.focus_pos = Some(af.trigger());
                            let _ = event_tx.send(WorkerEvent::StatusBanner("Focusing…".into()));
                        }
                    }
                    WorkerCommand::SetEvBias(ev) => {
                        rt.ui.pro.ev_bias = ev.clamp(-3.0, 3.0);
                    }
                    WorkerCommand::ToggleRaw => {
                        rt.ui.pro.still_format =
                            if rt.ui.pro.still_format == StillFormat::RawPlusJpeg {
                                StillFormat::Jpeg
                            } else {
                                StillFormat::RawPlusJpeg
                            };
                        let _ = event_tx.send(WorkerEvent::StatusBanner(format!(
                            "Format: {:?}",
                            rt.ui.pro.still_format
                        )));
                    }
                    WorkerCommand::CapturePhoto => {
                        if let Some(cam) = rt.backend.active_camera().cloned() {
                            let burst_n = if rt.ui.mode == CameraMode::Night {
                                4
                            } else {
                                1
                            };
                            let mut frames = Vec::with_capacity(burst_n);
                            for _ in 0..burst_n {
                                if let Ok(f) = rt.backend.next_frame() {
                                    frames.push(f);
                                }
                            }
                            if let Some(first) = frames.first() {
                                let out_dir = user_media_dir("Pictures");
                                let _ = fs::create_dir_all(&out_dir);
                                let stem = timestamp_stem("IMG");
                                let cfg = IspConfig {
                                    wb_gains: rt.wb,
                                    rotation_cw: cam.upright_rotation_cw(),
                                    mirror_x: cam.mirror_preview,
                                    digital_zoom: rt.ui.focal.digital_zoom(),
                                    undistort: if rt.ui.focal.rectilinear_undistort() {
                                        cam.distortion.clone()
                                    } else {
                                        None
                                    },
                                    ..IspConfig::default()
                                };
                                let mut saved = Vec::new();
                                if let Ok(hi) = isp.process_preview(first, &cfg, 2048) {
                                    if let Ok(jpg) =
                                        encode_rgba8_to_jpeg(&hi.rgba8, hi.width, hi.height, 93)
                                    {
                                        let p = out_dir.join(format!("{stem}.jpg"));
                                        if fs::write(&p, jpg).is_ok() {
                                            saved.push(format!("{stem}.jpg"));
                                        }
                                    }
                                }
                                if rt.ui.pro.still_format == StillFormat::RawPlusJpeg
                                    || rt.ui.mode == CameraMode::Pro
                                    || rt.ui.mode == CameraMode::Night
                                {
                                    let req = CaptureRequest {
                                        device_name: profile.device.name.clone(),
                                        mode: rt.ui.mode,
                                        format: StillFormat::DngRaw,
                                        jpeg_quality: 93,
                                        isp_config: cfg,
                                        burst_config: BurstMergeConfig::default(),
                                    };
                                    if let Ok(art) =
                                        StillCapturePipeline::execute(&cam, &frames, &req)
                                    {
                                        if let Some(dng) = art.dng_bytes {
                                            let p = out_dir.join(format!("{stem}.dng"));
                                            if fs::write(&p, dng).is_ok() {
                                                saved.push(format!("{stem}.dng"));
                                            }
                                        }
                                    }
                                }
                                let msg = if saved.is_empty() {
                                    "Capture failed".into()
                                } else {
                                    format!("Saved {}", saved.join(" + "))
                                };
                                let _ = event_tx.send(WorkerEvent::StatusBanner(msg));
                            }
                        }
                    }
                    WorkerCommand::ToggleRecording => {
                        if let Some(rec) = recorder.take() {
                            rec_started = None;
                            rt.ui.recording = false;
                            let _ = event_tx.send(WorkerEvent::RecordingState(false));
                            match rec.finish() {
                                Ok(sum) => {
                                    let _ = event_tx.send(WorkerEvent::StatusBanner(format!(
                                        "Saved {} ({}f, {:.1} MB, {:?})",
                                        sum.output_path
                                            .file_name()
                                            .and_then(|s| s.to_str())
                                            .unwrap_or("video.mp4"),
                                        sum.frames_written,
                                        sum.bytes_on_disk as f64 / (1024.0 * 1024.0),
                                        sum.encoder
                                    )));
                                }
                                Err(e) => {
                                    let _ = event_tx
                                        .send(WorkerEvent::StatusBanner(format!("Video err: {e}")));
                                }
                            }
                        } else if let Some(cam) = rt.backend.active_camera().cloned() {
                            let out_dir = user_media_dir("Videos");
                            let _ = fs::create_dir_all(&out_dir);
                            let mp4 = out_dir.join(format!("{}.mp4", timestamp_stem("VID")));
                            let (vw, vh) = cam_isp::preview_dimensions_aligned(
                                cam.default_width,
                                cam.default_height,
                                cam.upright_rotation_cw(),
                                1024,
                                128,
                                32,
                            );
                            let started = LiveVideoRecorder::start(
                                &mp4,
                                vw,
                                vh,
                                24,
                                10_000_000,
                                VideoCodec::Hevc,
                                true,
                            )
                            .or_else(|_| {
                                LiveVideoRecorder::start(
                                    &mp4,
                                    vw,
                                    vh,
                                    24,
                                    10_000_000,
                                    VideoCodec::Hevc,
                                    false,
                                )
                            });
                            match started {
                                Ok(rec) => {
                                    let enc = rec.encoder();
                                    recorder = Some(rec);
                                    rec_started = Some(Instant::now());
                                    rt.ui.recording = true;
                                    let _ = event_tx.send(WorkerEvent::RecordingState(true));
                                    let _ = event_tx.send(WorkerEvent::StatusBanner(format!(
                                        "REC {}x{} ({:?})",
                                        vw, vh, enc
                                    )));
                                }
                                Err(e) => {
                                    let _ = event_tx.send(WorkerEvent::StatusBanner(format!(
                                        "Record start failed: {e}"
                                    )));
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
                    let _ = event_tx.send(WorkerEvent::StatusBanner(format!("Frame error: {e}")));
                    thread::sleep(Duration::from_millis(100));
                    continue;
                }
            };

            let cfg = IspConfig {
                wb_gains: rt.wb,
                rotation_cw: cam.upright_rotation_cw(),
                mirror_x: cam.mirror_preview,
                digital_zoom: rt.ui.focal.digital_zoom(),
                undistort: if rt.ui.focal.rectilinear_undistort() {
                    cam.distortion.clone()
                } else {
                    None
                },
                focus_peaking: rt.ui.pro.focus_peaking,
                zebra_highlights: rt.ui.pro.zebra_highlights,
                ..IspConfig::default()
            };

            let out = if let Some(rec) = recorder.as_ref() {
                let (rw, rh) = rec.dimensions();
                isp.process_preview_exact(&raw, &cfg, rw, rh)
            } else {
                isp.process_preview(&raw, &cfg, 960)
            };
            let Ok(out) = out else {
                continue;
            };

            let (next_exp, next_gain) = rt.ae.update(&out.stats, rt.ui.pro.ev_bias);
            let est = AwbGains::from_stats(&out.stats);
            rt.wb = AwbGains {
                r: rt.wb.r * 0.8 + est.r * 0.2,
                g: 1.0,
                b: rt.wb.b * 0.8 + est.b * 0.2,
            };
            if let Some(af) = rt.cdaf.as_mut() {
                if let Some(next_pos) = af.step_frame(out.stats.sharpness) {
                    rt.focus_pos = Some(next_pos);
                }
            }
            let _ = rt.backend.apply_controls(&CaptureControls {
                exposure_us: Some(next_exp),
                analogue_gain: Some(next_gain),
                focus_position: rt.focus_pos,
                flash_mode: rt.ui.flash,
                torch_ratio: rt.torch_ratio,
            });

            if let Some(rec) = recorder.as_mut() {
                let (rw, rh) = rec.dimensions();
                if out.width == rw && out.height == rh {
                    let nv12 = rgba8_to_nv12_bt709(&out.rgba8, rw, rh, 1, 1);
                    if let Err(e) = rec.push_nv12(&nv12.data) {
                        let _ = event_tx.send(WorkerEvent::StatusBanner(format!("REC err: {e}")));
                        if let Some(bad) = recorder.take() {
                            let _ = bad.finish();
                        }
                        rec_started = None;
                        rt.ui.recording = false;
                        let _ = event_tx.send(WorkerEvent::RecordingState(false));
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
            let rec_tag = if let Some(t0) = rec_started {
                let s = t0.elapsed().as_secs();
                format!(" · ● {:02}:{:02}", s / 60, s % 60)
            } else {
                String::new()
            };
            let hud = format!(
                "{} · {} · {:.1} fps · {:.1}ms {:.1}x {}{}",
                rt.ui.focal.label(),
                rt.ui.mode.label(),
                measured_fps,
                raw.exposure_us as f32 / 1000.0,
                raw.analogue_gain,
                af_tag,
                rec_tag
            );

            if let Ok(mut slot) = latest_frame.lock() {
                *slot = Some(LatestFrame {
                    width: out.width,
                    height: out.height,
                    rgba8: out.rgba8,
                    hud,
                    recording: recorder.is_some(),
                    flash: rt.ui.flash,
                });
            }
        }

        if let Some(rec) = recorder.take() {
            let _ = rec.finish();
        }
        let _ = rt.backend.stop_stream();
    })
}

/// Launches the adaptive GTK4 + libadwaita Wayland mobile camera UI.
pub fn run_gtk_app(profile: DeviceProfile) -> glib::ExitCode {
    let app = adw::Application::builder()
        .application_id(APPLICATION_ID)
        .build();

    app.connect_activate(move |app| {
        adw::StyleManager::default().set_color_scheme(adw::ColorScheme::ForceDark);

        let (cmd_tx, cmd_rx) = mpsc::channel::<WorkerCommand>();
        let (event_tx, event_rx) = mpsc::channel::<WorkerEvent>();
        let latest_frame: Arc<Mutex<Option<LatestFrame>>> = Arc::new(Mutex::new(None));
        let worker_handle = Rc::new(RefCell::new(Some(spawn_camera_worker(
            profile.clone(),
            cmd_rx,
            event_tx,
            Arc::clone(&latest_frame),
        ))));

        let state = Rc::new(RefCell::new(CameraUiState::from_profile(&profile)));
        let root = gtk4::Box::new(gtk4::Orientation::Vertical, 0);

        let header = adw::HeaderBar::new();
        let status_label = gtk4::Label::new(Some("OplusCam · Starting…"));
        header.set_title_widget(Some(&status_label));
        let flash_btn = gtk4::Button::with_label("Flash: Off");
        {
            let tx = cmd_tx.clone();
            flash_btn.connect_clicked(move |_| {
                let _ = tx.send(WorkerCommand::CycleFlash);
            });
        }
        header.pack_start(&flash_btn);

        let raw_btn = gtk4::Button::with_label("JPG");
        {
            let tx = cmd_tx.clone();
            let btn = raw_btn.clone();
            raw_btn.connect_clicked(move |_| {
                let _ = tx.send(WorkerCommand::ToggleRaw);
                let next = if btn.label().as_deref() == Some("JPG") {
                    "RAW+JPG"
                } else {
                    "JPG"
                };
                btn.set_label(next);
            });
        }
        header.pack_end(&raw_btn);
        root.append(&header);

        let banner_label = gtk4::Label::new(Some("Tap viewfinder to autofocus"));
        banner_label.add_css_class("dim-label");
        banner_label.set_margin_top(2);
        banner_label.set_margin_bottom(2);
        root.append(&banner_label);

        let picture = gtk4::Picture::new();
        picture.set_vexpand(true);
        picture.set_hexpand(true);
        picture.set_content_fit(gtk4::ContentFit::Contain);
        let tap = gtk4::GestureClick::new();
        {
            let tx = cmd_tx.clone();
            tap.connect_pressed(move |_, _, _, _| {
                let _ = tx.send(WorkerCommand::TriggerAf);
            });
        }
        picture.add_controller(tap);

        let offload = gtk4::GraphicsOffload::new(Some(&picture));
        offload.set_vexpand(true);
        offload.set_hexpand(true);
        root.append(&offload);

        // Focal-length selector bar (0.6x / 150° / 1x / 2x / 20x / 40x / Front)
        let focal_scroll = gtk4::ScrolledWindow::builder()
            .vscrollbar_policy(gtk4::PolicyType::Never)
            .hscrollbar_policy(gtk4::PolicyType::Automatic)
            .build();
        let focal_bar = gtk4::Box::new(gtk4::Orientation::Horizontal, 6);
        focal_bar.set_halign(gtk4::Align::Center);
        focal_bar.set_margin_top(6);
        focal_bar.set_margin_bottom(6);
        focal_bar.set_margin_start(8);
        focal_bar.set_margin_end(8);

        let focals = state.borrow().available_focals.clone();
        for preset in focals {
            let btn = gtk4::Button::with_label(preset.label());
            let st = Rc::clone(&state);
            let tx = cmd_tx.clone();
            btn.connect_clicked(move |_| {
                if st.borrow_mut().set_focal(preset) {
                    let _ = tx.send(WorkerCommand::SetFocal(preset));
                }
            });
            focal_bar.append(&btn);
        }
        focal_scroll.set_child(Some(&focal_bar));
        root.append(&focal_scroll);

        // Mode strip (Night · Photo · Video · Pro · Micro)
        let mode_bar = gtk4::Box::new(gtk4::Orientation::Horizontal, 6);
        mode_bar.set_halign(gtk4::Align::Center);
        mode_bar.set_margin_bottom(8);
        let shutter = gtk4::Button::with_label("Capture");
        for mode in [
            CameraMode::Night,
            CameraMode::Photo,
            CameraMode::Video,
            CameraMode::Pro,
            CameraMode::Microscope,
        ] {
            let btn = gtk4::Button::with_label(mode.label());
            let st = Rc::clone(&state);
            let tx = cmd_tx.clone();
            let sh = shutter.clone();
            btn.connect_clicked(move |_| {
                st.borrow_mut().set_mode(mode);
                let _ = tx.send(WorkerCommand::SetMode(mode));
                if mode == CameraMode::Video {
                    sh.set_label("Record");
                } else {
                    sh.set_label("Capture");
                }
            });
            mode_bar.append(&btn);
        }
        root.append(&mode_bar);

        // Bottom control row: EV- / Shutter / EV+
        let bottom_bar = gtk4::Box::new(gtk4::Orientation::Horizontal, 16);
        bottom_bar.set_halign(gtk4::Align::Center);
        bottom_bar.set_margin_bottom(14);

        let ev_minus = gtk4::Button::with_label("EV -");
        {
            let st = Rc::clone(&state);
            let tx = cmd_tx.clone();
            ev_minus.connect_clicked(move |_| {
                let mut g = st.borrow_mut();
                g.pro.ev_bias = (g.pro.ev_bias - 0.5).max(-3.0);
                let _ = tx.send(WorkerCommand::SetEvBias(g.pro.ev_bias));
            });
        }
        let ev_plus = gtk4::Button::with_label("EV +");
        {
            let st = Rc::clone(&state);
            let tx = cmd_tx.clone();
            ev_plus.connect_clicked(move |_| {
                let mut g = st.borrow_mut();
                g.pro.ev_bias = (g.pro.ev_bias + 0.5).min(3.0);
                let _ = tx.send(WorkerCommand::SetEvBias(g.pro.ev_bias));
            });
        }

        shutter.add_css_class("suggested-action");
        shutter.add_css_class("pill");
        {
            let st = Rc::clone(&state);
            let tx = cmd_tx.clone();
            shutter.connect_clicked(move |_| {
                if st.borrow().mode == CameraMode::Video {
                    let _ = tx.send(WorkerCommand::ToggleRecording);
                } else {
                    let _ = tx.send(WorkerCommand::CapturePhoto);
                }
            });
        }

        bottom_bar.append(&ev_minus);
        bottom_bar.append(&shutter);
        bottom_bar.append(&ev_plus);
        root.append(&bottom_bar);

        // 60 Hz UI refresh timer consuming only the latest preview frame.
        let pic_ref = picture.clone();
        let status_ref = status_label.clone();
        let banner_ref = banner_label.clone();
        let shutter_ref = shutter.clone();
        let flash_ref = flash_btn.clone();
        let transport = Rc::new(RefCell::new(ViewfinderTransport::CpuMemoryTexture));

        glib::timeout_add_local(Duration::from_millis(16), move || {
            while let Ok(ev) = event_rx.try_recv() {
                match ev {
                    WorkerEvent::StatusBanner(msg) => banner_ref.set_text(&msg),
                    WorkerEvent::RecordingState(rec) => {
                        if rec {
                            shutter_ref.set_label("Stop");
                            shutter_ref.remove_css_class("suggested-action");
                            shutter_ref.add_css_class("destructive-action");
                        } else {
                            shutter_ref.set_label("Record");
                            shutter_ref.remove_css_class("destructive-action");
                            shutter_ref.add_css_class("suggested-action");
                        }
                    }
                }
            }

            let frame = latest_frame.lock().ok().and_then(|mut g| g.take());
            if let Some(f) = frame {
                let tex = build_viewfinder_texture(
                    &mut transport.borrow_mut(),
                    None,
                    &f.rgba8,
                    f.width,
                    f.height,
                );
                pic_ref.set_paintable(Some(&tex));
                status_ref.set_text(&f.hud);
                let flash_txt = match f.flash {
                    FlashMode::Off => "Flash: Off",
                    FlashMode::Torch => "Flash: Torch",
                    FlashMode::Auto => "Flash: Auto",
                    FlashMode::On => "Flash: On",
                };
                if flash_ref.label().as_deref() != Some(flash_txt) {
                    flash_ref.set_label(flash_txt);
                }
                let _ = f.recording;
            }
            glib::ControlFlow::Continue
        });

        let window = adw::ApplicationWindow::builder()
            .application(app)
            .title("OplusCam Linux")
            .default_width(390)
            .default_height(844)
            .content(&root)
            .build();

        let close_tx = cmd_tx.clone();
        let close_worker = Rc::clone(&worker_handle);
        window.connect_close_request(move |_| {
            let _ = close_tx.send(WorkerCommand::Shutdown);
            if let Some(handle) = close_worker.borrow_mut().take() {
                let _ = handle.join();
            }
            glib::Propagation::Proceed
        });

        window.present();
    });

    app.run()
}
