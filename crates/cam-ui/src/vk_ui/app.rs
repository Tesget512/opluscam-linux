//! Commercial-Grade Native Wayland + Vulkan Camera Application (`app.rs`).
//!
//! Pure Rust OLED UI (Hasselblad / Leica / Halide aesthetic) running directly on
//! Adreno 730 Turnip Vulkan at native 60/120 Hz with zero GTK4/Cairo overhead.

use crate::sensor_level::AttitudeMonitor;
use crate::state::CameraUiState;
use crate::vk_ui::camera_engine::{
    format_shutter_speed, media_dir, spawn_vk_camera_worker, LiveFrame, WorkerCommand, WorkerEvent,
};
use crate::vk_ui::gallery::VkGallery;
use crate::vk_ui::gfx::{DrawList, VulkanUiRenderer, TEX_THUMB, TEX_VIEWFINDER};
use crate::vk_ui::turbojpeg::{decode_media_thumb, MediaItem};
use crate::vk_ui::wayland::{InputEvent, WaylandWindow};
use cam_core::{
    AspectRatio, CameraMode, CameraRole, DeviceProfile, FlashMode, FocalPreset, GridStyle,
    StillFormat, VideoProfile,
};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

const AMBER: [f32; 4] = [1.0, 0.72, 0.0, 1.0];
const CRIMSON: [f32; 4] = [1.0, 0.23, 0.19, 1.0];
const WHITE: [f32; 4] = [1.0, 1.0, 1.0, 0.96];
const WHITE_DIM: [f32; 4] = [1.0, 1.0, 1.0, 0.62];
const GLASS_BG: [f32; 4] = [0.09, 0.09, 0.11, 0.76];
const GLASS_BORDER: [f32; 4] = [1.0, 1.0, 1.0, 0.14];

const MODES: &[CameraMode] = &[
    CameraMode::Night,
    CameraMode::Photo,
    CameraMode::Portrait,
    CameraMode::Video,
    CameraMode::Pro,
    CameraMode::HiRes,
    CameraMode::Microscope,
];

const PRO_ISO_STEPS: &[u32] = &[
    100, 125, 160, 200, 250, 320, 400, 500, 640, 800, 1000, 1250, 1600, 2000, 2500, 3200, 4000,
    5000, 6400,
];

const PRO_SHUTTER_US_STEPS: &[u64] = &[
    125, 250, 500, 1_000, 2_000, 4_000, 8_000, 10_000, 16_667, 25_000, 33_333, 50_000, 66_667,
    100_000, 166_667, 250_000, 500_000, 1_000_000, 2_000_000, 4_000_000, 8_000_000, 15_000_000,
    30_000_000,
];

const PRO_WB_STEPS: &[u32] = &[
    2400, 2800, 3200, 3600, 4000, 4400, 4800, 5200, 5600, 6000, 6500, 7000, 7500, 8000,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProParam {
    Iso,
    Shutter,
    Focus,
    Wb,
    Ev,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CamGesture {
    None,
    VfSwipeOrEv,
    VfEvDrag,
    PinchZoom,
    ModeDrag,
    ProDialDrag,
}

#[derive(Clone, Copy)]
struct Rect {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
}

impl Rect {
    fn contains(self, px: f32, py: f32) -> bool {
        px >= self.x && px <= self.x + self.w && py >= self.y && py <= self.y + self.h
    }
    fn cx(self) -> f32 {
        self.x + self.w * 0.5
    }
    fn cy(self) -> f32 {
        self.y + self.h * 0.5
    }
}

struct Layout {
    sw: f32,
    sh: f32,
    s: f32,
    top_bar: Rect,
    vf: Rect,
    lens_bar: Rect,
    pro_bar: Rect,
    pro_dial: Rect,
    mode_strip: Rect,
    shutter_btn: Rect,
    thumb_btn: Rect,
    flip_btn: Rect,
}

impl Layout {
    fn compute(sw: f32, sh: f32, scale: f32, aspect: AspectRatio, is_pro: bool) -> Self {
        let s = scale.clamp(1.0, 4.0);
        let top_h = 76.0 * s;
        let top_bar = Rect {
            x: 0.0,
            y: 12.0 * s,
            w: sw,
            h: top_h,
        };

        let dock_h = 164.0 * s;
        let mode_h = 44.0 * s;
        let mode_strip = Rect {
            x: 0.0,
            y: sh - dock_h - mode_h,
            w: sw,
            h: mode_h,
        };

        let pro_bar_h = if is_pro { 46.0 * s } else { 0.0 };
        let pro_dial_h = if is_pro { 54.0 * s } else { 0.0 };
        let pro_bar = Rect {
            x: 12.0 * s,
            y: mode_strip.y - pro_bar_h - 4.0 * s,
            w: sw - 24.0 * s,
            h: pro_bar_h,
        };
        let pro_dial = Rect {
            x: 16.0 * s,
            y: pro_bar.y - pro_dial_h - 4.0 * s,
            w: sw - 32.0 * s,
            h: pro_dial_h,
        };

        let lens_h = 40.0 * s;
        let lens_y = if is_pro {
            pro_dial.y - lens_h - 8.0 * s
        } else {
            mode_strip.y - lens_h - 10.0 * s
        };
        let lens_bar = Rect {
            x: sw * 0.14,
            y: lens_y,
            w: sw * 0.72,
            h: lens_h,
        };

        // True commercial aspect framing on OLED canvas.
        let vf = match aspect {
            AspectRatio::Full => Rect {
                x: 0.0,
                y: 0.0,
                w: sw,
                h: sh,
            },
            AspectRatio::Ratio16x9 => {
                let h = (sw * 16.0 / 9.0).min(sh);
                let y = ((sh - dock_h - h) * 0.45).max(0.0);
                Rect {
                    x: 0.0,
                    y,
                    w: sw,
                    h,
                }
            }
            AspectRatio::Ratio21x9 => {
                let h = (sw * 21.0 / 9.0).min(sh);
                let y = ((sh - h) * 0.45).max(0.0);
                Rect {
                    x: 0.0,
                    y,
                    w: sw,
                    h,
                }
            }
            AspectRatio::Ratio1x1 => {
                let h = sw;
                let y = top_bar.y
                    + top_bar.h
                    + ((lens_y - top_bar.y - top_bar.h - h) * 0.42).max(8.0 * s);
                Rect {
                    x: 0.0,
                    y,
                    w: sw,
                    h,
                }
            }
            AspectRatio::Ratio4x3 => {
                let h = (sw * 4.0 / 3.0).min(sh - top_bar.h - dock_h);
                let y = top_bar.y + top_bar.h + 10.0 * s;
                Rect {
                    x: 0.0,
                    y,
                    w: sw,
                    h,
                }
            }
        };

        let shutter_cy = sh - dock_h * 0.56;
        let sh_sz = 82.0 * s;
        let shutter_btn = Rect {
            x: sw * 0.5 - sh_sz * 0.5,
            y: shutter_cy - sh_sz * 0.5,
            w: sh_sz,
            h: sh_sz,
        };
        let side_sz = 54.0 * s;
        let thumb_btn = Rect {
            x: sw * 0.18 - side_sz * 0.5,
            y: shutter_cy - side_sz * 0.5,
            w: side_sz,
            h: side_sz,
        };
        let flip_btn = Rect {
            x: sw * 0.82 - side_sz * 0.5,
            y: shutter_cy - side_sz * 0.5,
            w: side_sz,
            h: side_sz,
        };

        Self {
            sw,
            sh,
            s,
            top_bar,
            vf,
            lens_bar,
            pro_bar,
            pro_dial,
            mode_strip,
            shutter_btn,
            thumb_btn,
            flip_btn,
        }
    }
}

pub fn run_vk_application(profile: DeviceProfile) -> Result<(), String> {
    let mut win = WaylandWindow::connect(crate::APPLICATION_ID, "OplusCam")?;
    let (init_w, init_h) = win.physical_size();
    let mut gfx =
        VulkanUiRenderer::new(win.raw_display_ptr(), win.raw_surface_ptr(), init_w, init_h)?;

    let mut ui = CameraUiState::from_profile(&profile);
    let (cmd_tx, cmd_rx) = mpsc::channel::<WorkerCommand>();
    let (event_tx, event_rx) = mpsc::channel::<WorkerEvent>();
    let latest_frame: Arc<Mutex<Option<LiveFrame>>> = Arc::new(Mutex::new(None));
    let use_dmabuf_vf = Arc::new(AtomicBool::new(gfx.supports_dmabuf_import()));

    let worker_handle = spawn_vk_camera_worker(
        profile,
        ui.clone(),
        cmd_rx,
        event_tx,
        Arc::clone(&latest_frame),
        Arc::clone(&use_dmabuf_vf),
    );
    let attitude = AttitudeMonitor::spawn();
    let mut gallery = VkGallery::new(media_dir());

    // Preload latest photo thumbnail into TEX_THUMB for instant gallery button art.
    let mut has_thumb = false;
    if let Some(first) = MediaItem::list_in_dir(&media_dir()).first() {
        if let Some(rgba) = decode_media_thumb(&first.path, first.is_video, 128) {
            if gfx.upload_rgba_texture(TEX_THUMB, 128, 128, &rgba).is_ok() {
                has_thumb = true;
            }
        }
    }

    let mut dl = DrawList::new();
    let mut last_tick = Instant::now();
    let mut last_hud = String::new();
    let mut last_hist = [0u32; 256];
    let mut last_iso = 100u32;
    let mut last_exp_us = 10_000u64;
    let mut last_focus_pos: Option<u32> = None;
    let mut last_af_locked = false;
    let mut last_ois_locked = false;
    let mut last_ois_hz = 0.0f32;
    let mut last_fps = 0.0f32;
    let mut rec_elapsed_secs = 0u64;
    let mut vf_tex_dims = (1080u32, 1440u32);
    let mut switching_lens = false;

    // Commercial UI animations & interaction state
    let mut shutter_scale = 1.0f32;
    let mut rec_morph = 0.0f32; // 0.0 = circle, 1.0 = red rounded square
    let mut switch_dim = 0.0f32;
    let mut flash_alpha = 0.0f32;
    let mut mode_scroll = mode_index(ui.mode) as f32;
    let mut active_pro = ProParam::Iso;
    let mut toast: Option<(String, Instant)> = None;
    let mut focus_reticle: Option<(f32, f32, Instant)> = None;
    let mut ev_overlay_until: Option<Instant> = None;
    let mut zoom_badge_until: Option<Instant> = None;
    let mut countdown: Option<(u32, Instant)> = None;

    // Multi-touch state
    let mut touches: HashMap<i32, (f32, f32)> = HashMap::new();
    let mut gesture = CamGesture::None;
    let mut touch_start = (0.0f32, 0.0f32);
    let mut touch_down_at = Instant::now();
    let mut touch_last = (0.0f32, 0.0f32);
    let mut pinch_start_dist = 1.0f32;
    let mut pinch_start_zoom = 1.0f32;
    let mut ev_start_bias = 0.0f32;
    let mut pro_dial_accum = 0.0f32;
    let mut long_press_fired = false;

    let sync_state = |st: &CameraUiState, tx: &mpsc::Sender<WorkerCommand>| {
        let _ = tx.send(WorkerCommand::SyncState(Box::new(st.clone())));
    };

    let trigger_capture = |ui: &CameraUiState,
                           att: &AttitudeMonitor,
                           tx: &mpsc::Sender<WorkerCommand>,
                           countdown: &mut Option<(u32, Instant)>,
                           flash_alpha: &mut f32,
                           shutter_scale: &mut f32| {
        *shutter_scale = 0.86;
        if ui.is_video_shutter() {
            let rot = att.snapshot().video_rotation_deg;
            let _ = tx.send(WorkerCommand::ToggleRecording { rotation_deg: rot });
        } else if ui.timer_sec > 0 && countdown.is_none() {
            *countdown = Some((ui.timer_sec, Instant::now() + Duration::from_secs(1)));
        } else {
            *flash_alpha = 0.72;
            let _ = tx.send(WorkerCommand::CaptureStill);
        }
    };

    while !win.is_closed() {
        let now = Instant::now();
        let dt_s = now
            .duration_since(last_tick)
            .as_secs_f32()
            .clamp(0.001, 0.05);
        last_tick = now;

        // 1. Poll Wayland input & window events (non-blocking if frame is ready, else 4ms wait).
        let wait_ms = if win.is_frame_ready() { 1 } else { 4 };
        let events = win.poll_events(wait_ms)?;
        if win.take_size_dirty() {
            let (pw, ph) = win.physical_size();
            let _ = gfx.recreate_swapchain(pw, ph);
        }

        let (ew, eh) = gfx.extent();
        let sw = ew as f32;
        let sh = eh as f32;
        let scale = win.scale_factor();
        let lay = Layout::compute(
            sw,
            sh,
            scale,
            ui.effective_aspect(),
            ui.mode == CameraMode::Pro,
        );

        // 2. Drain camera worker events.
        while let Ok(ev) = event_rx.try_recv() {
            match ev {
                WorkerEvent::Toast(msg) => {
                    toast = Some((msg, Instant::now() + Duration::from_millis(2200)));
                }
                WorkerEvent::RecordingState(rec) => {
                    ui.recording = rec;
                }
                WorkerEvent::MediaSaved(path, thumb_opt) => {
                    if let Some(t) = thumb_opt {
                        if gfx
                            .upload_rgba_texture(TEX_THUMB, t.size, t.size, &t.rgba8)
                            .is_ok()
                        {
                            has_thumb = true;
                        }
                    } else if let Some(rgba) = decode_media_thumb(&path, false, 128) {
                        if gfx.upload_rgba_texture(TEX_THUMB, 128, 128, &rgba).is_ok() {
                            has_thumb = true;
                        }
                    }
                }
                WorkerEvent::SwitchingLens(sw_on) => {
                    switching_lens = sw_on;
                }
            }
        }

        // 3. Process Wayland touch/key events.
        for ev in events {
            match ev {
                InputEvent::CloseRequested => break,
                InputEvent::BackKey => {
                    if gallery.handle_back() {
                        continue;
                    }
                    if ui.recording {
                        let rot = attitude.snapshot().video_rotation_deg;
                        let _ = cmd_tx.send(WorkerCommand::ToggleRecording { rotation_deg: rot });
                    } else {
                        break;
                    }
                }
                InputEvent::ShutterKey => {
                    if !gallery.open {
                        trigger_capture(
                            &ui,
                            &attitude,
                            &cmd_tx,
                            &mut countdown,
                            &mut flash_alpha,
                            &mut shutter_scale,
                        );
                    }
                }
                InputEvent::TouchDown { id, x, y } => {
                    if gallery.open {
                        gallery.on_touch_down(id, x, y, sw, sh, scale);
                        continue;
                    }
                    touches.insert(id, (x, y));
                    if touches.len() == 2 {
                        let pts: Vec<(f32, f32)> = touches.values().copied().collect();
                        pinch_start_dist =
                            (pts[0].0 - pts[1].0).hypot(pts[0].1 - pts[1].1).max(24.0);
                        pinch_start_zoom = ui.display_zoom_factor();
                        gesture = CamGesture::PinchZoom;
                        continue;
                    }
                    touch_start = (x, y);
                    touch_last = (x, y);
                    touch_down_at = Instant::now();
                    long_press_fired = false;
                    ev_start_bias = ui.pro.ev_bias;
                    pro_dial_accum = 0.0;

                    if ui.mode == CameraMode::Pro && lay.pro_dial.contains(x, y) {
                        gesture = CamGesture::ProDialDrag;
                    } else if lay.mode_strip.contains(x, y) {
                        gesture = CamGesture::ModeDrag;
                    } else if lay.vf.contains(x, y)
                        && y > lay.top_bar.y + lay.top_bar.h
                        && y < lay.lens_bar.y
                    {
                        gesture = CamGesture::VfSwipeOrEv;
                    } else {
                        gesture = CamGesture::None;
                    }
                }
                InputEvent::TouchMove { id, x, y } => {
                    if gallery.open {
                        gallery.on_touch_move(id, x, y, sw, sh, scale);
                        continue;
                    }
                    touches.insert(id, (x, y));
                    if gesture == CamGesture::PinchZoom && touches.len() >= 2 {
                        let pts: Vec<(f32, f32)> = touches.values().copied().collect();
                        let dist = (pts[0].0 - pts[1].0).hypot(pts[0].1 - pts[1].1).max(12.0);
                        let target_z = pinch_start_zoom * (dist / pinch_start_dist);
                        ui.set_pinch_zoom(target_z);
                        zoom_badge_until = Some(Instant::now() + Duration::from_millis(1200));
                        sync_state(&ui, &cmd_tx);
                        continue;
                    }
                    let dx = x - touch_last.0;
                    let tot_dx = x - touch_start.0;
                    let tot_dy = y - touch_start.1;
                    touch_last = (x, y);

                    match gesture {
                        CamGesture::VfSwipeOrEv => {
                            if tot_dy.abs() > 16.0 * scale && tot_dy.abs() > tot_dx.abs() * 1.3 {
                                gesture = CamGesture::VfEvDrag;
                                ev_overlay_until =
                                    Some(Instant::now() + Duration::from_millis(1800));
                            }
                        }
                        CamGesture::VfEvDrag => {
                            let delta_ev = -(y - touch_start.1) / (110.0 * scale);
                            ui.pro.ev_bias = (ev_start_bias + delta_ev).clamp(-3.0, 3.0);
                            ev_overlay_until = Some(Instant::now() + Duration::from_millis(1800));
                            if let Some((fx, fy, _)) = focus_reticle {
                                focus_reticle = Some((fx, fy, Instant::now()));
                            }
                            sync_state(&ui, &cmd_tx);
                        }
                        CamGesture::ModeDrag => {
                            mode_scroll = (mode_scroll - dx / (86.0 * scale))
                                .clamp(0.0, (MODES.len() - 1) as f32);
                        }
                        CamGesture::ProDialDrag => {
                            pro_dial_accum += dx;
                            let step_px = 18.0 * scale;
                            while pro_dial_accum.abs() >= step_px {
                                let dir = if pro_dial_accum > 0.0 { 1i32 } else { -1i32 };
                                pro_dial_accum -= (dir as f32) * step_px;
                                step_pro_param(&mut ui, active_pro, dir);
                                if active_pro == ProParam::Ev {
                                    ev_overlay_until =
                                        Some(Instant::now() + Duration::from_millis(1500));
                                }
                                sync_state(&ui, &cmd_tx);
                            }
                        }
                        _ => {}
                    }
                }
                InputEvent::TouchUp { id } => {
                    if gallery.open {
                        gallery.on_touch_up(id, sw, sh, scale);
                        continue;
                    }
                    let pos = touches.remove(&id).unwrap_or(touch_last);
                    if !touches.is_empty() {
                        if gesture == CamGesture::PinchZoom {
                            gesture = CamGesture::None;
                        }
                        continue;
                    }

                    let tot_dx = pos.0 - touch_start.0;
                    let tot_dy = pos.1 - touch_start.1;
                    let is_tap = tot_dx.hypot(tot_dy) < 16.0 * scale && !long_press_fired;

                    match gesture {
                        CamGesture::ModeDrag => {
                            let target_idx = if is_tap {
                                let offset = ((pos.0 - sw * 0.5) / (86.0 * scale)).round() as isize;
                                (mode_index(ui.mode) as isize + offset)
                                    .clamp(0, (MODES.len() - 1) as isize)
                                    as usize
                            } else {
                                (mode_scroll.round() as usize).min(MODES.len() - 1)
                            };
                            if !ui.recording && MODES[target_idx] != ui.mode {
                                ui.pro.ev_bias = 0.0;
                                ui.set_mode(MODES[target_idx]);
                                sync_state(&ui, &cmd_tx);
                            }
                        }
                        CamGesture::VfSwipeOrEv if !is_tap && !ui.recording => {
                            if tot_dx.abs() > 70.0 * scale && tot_dx.abs() > tot_dy.abs() * 1.3 {
                                let cur = mode_index(ui.mode) as isize;
                                let next = if tot_dx < 0.0 { cur + 1 } else { cur - 1 }
                                    .clamp(0, (MODES.len() - 1) as isize)
                                    as usize;
                                if MODES[next] != ui.mode {
                                    ui.pro.ev_bias = 0.0;
                                    ui.set_mode(MODES[next]);
                                    sync_state(&ui, &cmd_tx);
                                }
                            }
                        }
                        _ if is_tap => {
                            handle_camera_tap(
                                pos.0,
                                pos.1,
                                &lay,
                                &mut ui,
                                &mut active_pro,
                                &mut gallery,
                                &attitude,
                                &cmd_tx,
                                &mut countdown,
                                &mut flash_alpha,
                                &mut shutter_scale,
                                &mut focus_reticle,
                                &mut toast,
                            );
                        }
                        _ => {}
                    }
                    gesture = CamGesture::None;
                }
                InputEvent::TouchCancel => {
                    touches.clear();
                    gesture = CamGesture::None;
                }
            }
        }

        // Long-press AE/AF Lock on viewfinder (550ms stationary hold).
        if !gallery.open
            && gesture == CamGesture::VfSwipeOrEv
            && touches.len() == 1
            && !long_press_fired
            && touch_down_at.elapsed() >= Duration::from_millis(550)
            && (touch_last.0 - touch_start.0).hypot(touch_last.1 - touch_start.1) < 14.0 * scale
        {
            long_press_fired = true;
            ui.ae_af_locked = !ui.ae_af_locked;
            let fx = ((touch_last.0 - lay.vf.x) / lay.vf.w.max(1.0)).clamp(0.05, 0.95);
            let fy = ((touch_last.1 - lay.vf.y) / lay.vf.h.max(1.0)).clamp(0.05, 0.95);
            focus_reticle = Some((touch_last.0, touch_last.1, Instant::now()));
            let _ = cmd_tx.send(WorkerCommand::TapFocus { x: fx, y: fy });
            sync_state(&ui, &cmd_tx);
            toast = Some((
                if ui.ae_af_locked {
                    "AE/AF 已锁定".into()
                } else {
                    "AE/AF 已解锁".into()
                },
                Instant::now() + Duration::from_millis(1600),
            ));
        }

        // Timer countdown tick.
        if let Some((rem, next_at)) = countdown {
            if now >= next_at {
                if rem <= 1 {
                    countdown = None;
                    flash_alpha = 0.72;
                    let _ = cmd_tx.send(WorkerCommand::CaptureStill);
                } else {
                    countdown = Some((rem - 1, now + Duration::from_secs(1)));
                }
            }
        }

        // 4. Consume latest zero-copy live camera frame when viewfinder is active.
        if !gallery.open {
            let frame_opt = latest_frame.lock().ok().and_then(|mut g| g.take());
            if let Some(frame) = frame_opt {
                vf_tex_dims = (frame.width.max(1), frame.height.max(1));
                let mut uploaded = false;
                #[cfg(unix)]
                if let Some(ref db) = frame.dmabuf {
                    if gfx
                        .upload_viewfinder_dmabuf(&db.fd, db.width, db.height, db.stride)
                        .is_ok()
                    {
                        uploaded = true;
                    } else {
                        use_dmabuf_vf.store(false, Ordering::Relaxed);
                    }
                }
                if !uploaded && !frame.rgba8.is_empty() {
                    let _ = gfx.upload_rgba_texture(
                        TEX_VIEWFINDER,
                        frame.width,
                        frame.height,
                        &frame.rgba8,
                    );
                }
                last_hud = frame.hud;
                last_hist = frame.histogram;
                last_iso = frame.iso;
                last_exp_us = frame.exposure_us;
                last_focus_pos = frame.focus_pos;
                last_af_locked = frame.af_locked;
                last_ois_locked = frame.ois_locked;
                last_ois_hz = frame.ois_rate_hz;
                last_fps = frame.measured_fps;
                rec_elapsed_secs = frame.rec_elapsed_secs;
            }
        } else {
            gallery.tick(&mut gfx, dt_s);
        }

        // 5. Step 120Hz UI animations.
        let k = 1.0 - (-18.0 * dt_s).exp();
        shutter_scale += (1.0 - shutter_scale) * k;
        let target_morph = if ui.recording { 1.0 } else { 0.0 };
        rec_morph += (target_morph - rec_morph) * k;
        let target_dim = if switching_lens { 0.65 } else { 0.0 };
        switch_dim += (target_dim - switch_dim) * k;
        flash_alpha = (flash_alpha - dt_s * 3.8).max(0.0);
        if gesture != CamGesture::ModeDrag {
            let target_mode = mode_index(ui.mode) as f32;
            mode_scroll += (target_mode - mode_scroll) * k;
        }
        if let Some((_, dl_ts)) = &toast {
            if now >= *dl_ts {
                toast = None;
            }
        }
        if let Some((_, _, ts)) = focus_reticle {
            if !ui.ae_af_locked && ts.elapsed() > Duration::from_secs(3) {
                focus_reticle = None;
            }
        }
        if let Some(dl_ts) = ev_overlay_until {
            if now >= dl_ts && gesture != CamGesture::VfEvDrag {
                ev_overlay_until = None;
            }
        }
        if let Some(dl_ts) = zoom_badge_until {
            if now >= dl_ts {
                zoom_badge_until = None;
            }
        }

        // 6. Build GPU draw list & present at native OLED vblank!
        if !win.is_frame_ready() {
            continue;
        }
        dl.clear();
        if gallery.open {
            gallery.draw(&mut dl, &mut gfx, sw, sh, scale);
        } else {
            draw_camera_ui(
                &mut dl,
                &mut gfx,
                &lay,
                &ui,
                vf_tex_dims,
                has_thumb,
                shutter_scale,
                rec_morph,
                switch_dim,
                flash_alpha,
                mode_scroll,
                active_pro,
                focus_reticle,
                ev_overlay_until.is_some() || gesture == CamGesture::VfEvDrag,
                zoom_badge_until.is_some(),
                countdown.map(|(n, _)| n),
                toast.as_ref().map(|(s, _)| s.as_str()),
                &attitude.snapshot(),
                &last_hud,
                &last_hist,
                last_iso,
                last_exp_us,
                last_focus_pos,
                last_af_locked,
                last_ois_locked,
                last_ois_hz,
                last_fps,
                rec_elapsed_secs,
            );
        }

        win.request_next_frame();
        match gfx.render(&dl) {
            Ok(true) => {
                let (pw, ph) = win.physical_size();
                let _ = gfx.recreate_swapchain(pw, ph);
            }
            Ok(false) => {}
            Err(e) => {
                eprintln!("opluscam vk-ui render warning: {e}");
            }
        }
    }

    let _ = cmd_tx.send(WorkerCommand::Shutdown);
    let _ = worker_handle.join();
    Ok(())
}

fn mode_index(m: CameraMode) -> usize {
    MODES.iter().position(|&x| x == m).unwrap_or(1)
}

fn step_pro_param(ui: &mut CameraUiState, p: ProParam, dir: i32) {
    match p {
        ProParam::Iso => {
            let cur = ui.pro.iso;
            match (cur, dir) {
                (None, d) if d > 0 => ui.pro.iso = Some(PRO_ISO_STEPS[0]),
                (None, _) => {}
                (Some(v), d) => {
                    let idx = PRO_ISO_STEPS.iter().position(|&s| s >= v).unwrap_or(0) as isize;
                    let next = idx + d as isize;
                    if next < 0 {
                        ui.pro.iso = None;
                    } else {
                        ui.pro.iso =
                            Some(PRO_ISO_STEPS[(next as usize).min(PRO_ISO_STEPS.len() - 1)]);
                    }
                }
            }
        }
        ProParam::Shutter => {
            let cur = ui.pro.exposure_us;
            match (cur, dir) {
                (None, d) if d > 0 => ui.pro.exposure_us = Some(PRO_SHUTTER_US_STEPS[8]),
                (None, _) => {}
                (Some(v), d) => {
                    let idx = PRO_SHUTTER_US_STEPS
                        .iter()
                        .position(|&s| s >= v)
                        .unwrap_or(8) as isize;
                    let next = idx + d as isize;
                    if next < 0 {
                        ui.pro.exposure_us = None;
                    } else {
                        ui.pro.exposure_us = Some(
                            PRO_SHUTTER_US_STEPS
                                [(next as usize).min(PRO_SHUTTER_US_STEPS.len() - 1)],
                        );
                    }
                }
            }
        }
        ProParam::Focus => {
            let cur = ui.pro.manual_focus_pos;
            match (cur, dir) {
                (None, d) if d > 0 => ui.pro.manual_focus_pos = Some(185),
                (None, _) => {}
                (Some(v), d) => {
                    let next = v as i32 + d * 24;
                    if next < 0 {
                        ui.pro.manual_focus_pos = None;
                    } else {
                        ui.pro.manual_focus_pos = Some(next.clamp(0, 1023) as u32);
                    }
                }
            }
        }
        ProParam::Wb => {
            let cur = ui.pro.wb_kelvin;
            match (cur, dir) {
                (None, d) if d > 0 => ui.pro.wb_kelvin = Some(5200),
                (None, _) => {}
                (Some(v), d) => {
                    let idx = PRO_WB_STEPS.iter().position(|&s| s >= v).unwrap_or(6) as isize;
                    let next = idx + d as isize;
                    if next < 0 {
                        ui.pro.wb_kelvin = None;
                    } else {
                        ui.pro.wb_kelvin =
                            Some(PRO_WB_STEPS[(next as usize).min(PRO_WB_STEPS.len() - 1)]);
                    }
                }
            }
        }
        ProParam::Ev => {
            ui.pro.ev_bias = (ui.pro.ev_bias + (dir as f32) * 0.25).clamp(-3.0, 3.0);
        }
    }
}

fn focal_pills_for_mode(ui: &CameraUiState) -> Vec<FocalPreset> {
    if ui.focal == FocalPreset::Front1x {
        return vec![FocalPreset::Front1x];
    }
    match ui.mode {
        CameraMode::Microscope => vec![FocalPreset::Microscope20x, FocalPreset::Microscope40x],
        CameraMode::Macro => vec![FocalPreset::Macro1x, FocalPreset::Macro2x],
        CameraMode::HiRes => vec![FocalPreset::Ultrawide06x, FocalPreset::Wide1x],
        CameraMode::Video | CameraMode::Movie | CameraMode::Timelapse => {
            vec![
                FocalPreset::Ultrawide06x,
                FocalPreset::Wide1x,
                FocalPreset::Crop2x,
            ]
        }
        _ => vec![
            FocalPreset::Ultrawide06x,
            FocalPreset::Wide1x,
            FocalPreset::Crop2x,
            FocalPreset::Zoom5x,
        ],
    }
}

fn cycle_video_profile(cur: VideoProfile) -> VideoProfile {
    match (cur.height, cur.fps) {
        (1080, 30) => VideoProfile::fhd_1080_60(cur.codec),
        (1080, 60) => VideoProfile::uhd_4k_30(cur.codec),
        (2160, 30) => VideoProfile::uhd_4k_60(cur.codec),
        _ => VideoProfile::fhd_1080_30(cur.codec),
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_camera_tap(
    x: f32,
    y: f32,
    lay: &Layout,
    ui: &mut CameraUiState,
    active_pro: &mut ProParam,
    gallery: &mut VkGallery,
    att: &AttitudeMonitor,
    cmd_tx: &mpsc::Sender<WorkerCommand>,
    countdown: &mut Option<(u32, Instant)>,
    flash_alpha: &mut f32,
    shutter_scale: &mut f32,
    focus_reticle: &mut Option<(f32, f32, Instant)>,
    toast: &mut Option<(String, Instant)>,
) {
    let sync = |st: &CameraUiState| {
        let _ = cmd_tx.send(WorkerCommand::SyncState(Box::new(st.clone())));
    };

    // 1. Shutter button
    if lay.shutter_btn.contains(x, y) {
        *shutter_scale = 0.84;
        if ui.is_video_shutter() {
            let rot = att.snapshot().video_rotation_deg;
            let _ = cmd_tx.send(WorkerCommand::ToggleRecording { rotation_deg: rot });
        } else if ui.timer_sec > 0 && countdown.is_none() {
            *countdown = Some((ui.timer_sec, Instant::now() + Duration::from_secs(1)));
        } else {
            *flash_alpha = 0.72;
            let _ = cmd_tx.send(WorkerCommand::CaptureStill);
        }
        return;
    }

    // 2. Gallery Thumbnail button (instant <16ms switch to 120fps GPU Gallery!)
    if !ui.recording && lay.thumb_btn.contains(x, y) {
        if !gallery.open_latest() {
            *toast = Some((
                "相册暂无照片或视频".into(),
                Instant::now() + Duration::from_millis(1600),
            ));
        }
        return;
    }

    // 3. Flip Camera or Video Snapshot button
    if lay.flip_btn.contains(x, y) {
        if ui.recording {
            *flash_alpha = 0.45;
            let _ = cmd_tx.send(WorkerCommand::VideoSnapshot);
        } else {
            ui.toggle_front_rear();
            sync(ui);
        }
        return;
    }

    // 4. Top Bar (6 even pill buttons)
    if lay.top_bar.contains(x, y) {
        let idx = ((x / lay.sw.max(1.0)) * 6.0).floor() as usize;
        match idx {
            0 => {
                if ui.mode == CameraMode::Microscope {
                    ui.flash = if ui.flash == FlashMode::Torch {
                        FlashMode::Off
                    } else {
                        FlashMode::Torch
                    };
                    *toast = Some((
                        if ui.flash == FlashMode::Torch {
                            "显微镜环灯 常亮已开启".into()
                        } else {
                            "显微镜环灯 已关闭".into()
                        },
                        Instant::now() + Duration::from_millis(1400),
                    ));
                } else {
                    ui.flash = match ui.flash {
                        FlashMode::Off => FlashMode::Auto,
                        FlashMode::Auto => FlashMode::On,
                        FlashMode::On => FlashMode::Torch,
                        FlashMode::Torch => FlashMode::Off,
                    };
                }
                sync(ui);
            }
            1 => {
                if ui.is_video_shutter() {
                    ui.eis_enabled = !ui.eis_enabled;
                    *toast = Some((
                        if ui.eis_enabled {
                            "超级防抖 EIS 已开启".into()
                        } else {
                            "EIS 已关闭".into()
                        },
                        Instant::now() + Duration::from_millis(1500),
                    ));
                } else {
                    ui.hdr_enabled = !ui.hdr_enabled;
                    *toast = Some((
                        if ui.hdr_enabled {
                            "HDR+ 已开启".into()
                        } else {
                            "HDR+ 已关闭".into()
                        },
                        Instant::now() + Duration::from_millis(1500),
                    ));
                }
                sync(ui);
            }
            2 => {
                if ui.is_video_shutter() && !ui.recording {
                    ui.video_profile = cycle_video_profile(ui.video_profile);
                    *toast = Some((
                        format!("视频规格 {}", ui.video_profile.short_label()),
                        Instant::now() + Duration::from_millis(1500),
                    ));
                    sync(ui);
                } else if !ui.is_video_shutter() {
                    ui.aspect = match ui.aspect {
                        AspectRatio::Ratio4x3 => AspectRatio::Ratio16x9,
                        AspectRatio::Ratio16x9 => AspectRatio::Ratio1x1,
                        AspectRatio::Ratio1x1 => AspectRatio::Full,
                        _ => AspectRatio::Ratio4x3,
                    };
                    sync(ui);
                }
            }
            3 => {
                ui.grid = match ui.grid {
                    GridStyle::Off => GridStyle::RuleOfThirds,
                    GridStyle::RuleOfThirds => GridStyle::GoldenRatio,
                    _ => GridStyle::Off,
                };
            }
            4 => {
                ui.timer_sec = match ui.timer_sec {
                    0 => 3,
                    3 => 10,
                    _ => 0,
                };
                *toast = Some((
                    if ui.timer_sec == 0 {
                        "倒计时已关闭".into()
                    } else {
                        format!("定时拍照 {} 秒", ui.timer_sec)
                    },
                    Instant::now() + Duration::from_millis(1400),
                ));
            }
            _ => {
                ui.show_debug_hud = !ui.show_debug_hud;
            }
        }
        return;
    }

    // 5. Lens Focal Pill Bar
    if !ui.recording && lay.lens_bar.contains(x, y) {
        let pills = focal_pills_for_mode(ui);
        if !pills.is_empty() {
            let rel = ((x - lay.lens_bar.x) / lay.lens_bar.w.max(1.0)).clamp(0.0, 0.999);
            let idx = (rel * pills.len() as f32) as usize;
            if let Some(&f) = pills.get(idx) {
                ui.set_focal(f);
                sync(ui);
            }
        }
        return;
    }

    // 6. Pro Parameter Selector Bar
    if ui.mode == CameraMode::Pro && lay.pro_bar.contains(x, y) {
        let rel = ((x - lay.pro_bar.x) / lay.pro_bar.w.max(1.0)).clamp(0.0, 0.999);
        let idx = (rel * 6.0) as usize;
        match idx {
            0 => *active_pro = ProParam::Iso,
            1 => *active_pro = ProParam::Shutter,
            2 => *active_pro = ProParam::Focus,
            3 => *active_pro = ProParam::Wb,
            4 => *active_pro = ProParam::Ev,
            _ => {
                ui.pro.still_format = match ui.pro.still_format {
                    StillFormat::Jpeg => StillFormat::RawPlusJpeg,
                    StillFormat::RawPlusJpeg => StillFormat::DngRaw,
                    StillFormat::DngRaw | StillFormat::Heif8 | StillFormat::Heif10 => {
                        StillFormat::Jpeg
                    }
                };
                sync(ui);
            }
        }
        return;
    }

    // 7. Viewfinder Tap-to-Focus
    if lay.vf.contains(x, y) {
        let fx = ((x - lay.vf.x) / lay.vf.w.max(1.0)).clamp(0.05, 0.95);
        let fy = ((y - lay.vf.y) / lay.vf.h.max(1.0)).clamp(0.05, 0.95);
        ui.ae_af_locked = false;
        ui.pro.ev_bias = 0.0;
        *focus_reticle = Some((x, y, Instant::now()));
        sync(ui);
        let _ = cmd_tx.send(WorkerCommand::TapFocus { x: fx, y: fy });
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_camera_ui(
    dl: &mut DrawList,
    gfx: &mut VulkanUiRenderer,
    lay: &Layout,
    ui: &CameraUiState,
    vf_tex_dims: (u32, u32),
    has_thumb: bool,
    shutter_scale: f32,
    rec_morph: f32,
    switch_dim: f32,
    flash_alpha: f32,
    mode_scroll: f32,
    active_pro: ProParam,
    focus_reticle: Option<(f32, f32, Instant)>,
    show_ev_slider: bool,
    show_zoom_badge: bool,
    countdown: Option<u32>,
    toast: Option<&str>,
    att: &crate::sensor_level::DeviceAttitude,
    hud_str: &str,
    histogram: &[u32; 256],
    iso: u32,
    exp_us: u64,
    focus_pos: Option<u32>,
    af_locked: bool,
    ois_locked: bool,
    ois_hz: f32,
    measured_fps: f32,
    rec_elapsed_secs: u64,
) {
    let s = lay.s;
    let sw = lay.sw;
    let sh = lay.sh;

    // 1. Live Zero-Copy Viewfinder Quad (center-cropped cleanly to match `lay.vf` aspect!)
    let tex_aspect = vf_tex_dims.0 as f32 / vf_tex_dims.1.max(1) as f32;
    let dst_aspect = lay.vf.w / lay.vf.h.max(1.0);
    let (u0, v0, u1, v1) = if tex_aspect > dst_aspect {
        let keep = dst_aspect / tex_aspect;
        let pad = (1.0 - keep) * 0.5;
        (pad, 0.0, 1.0 - pad, 1.0)
    } else {
        let keep = tex_aspect / dst_aspect;
        let pad = (1.0 - keep) * 0.5;
        (0.0, pad, 1.0, 1.0 - pad)
    };
    let vf_tint = [
        1.0 - switch_dim * 0.65,
        1.0 - switch_dim * 0.65,
        1.0 - switch_dim * 0.65,
        1.0,
    ];
    let vf_radius = if ui.effective_aspect() == AspectRatio::Full {
        0.0
    } else {
        16.0 * s
    };
    dl.image(
        TEX_VIEWFINDER,
        lay.vf.x,
        lay.vf.y,
        lay.vf.w,
        lay.vf.h,
        [u0, v0, u1, v1],
        vf_radius,
        vf_tint,
        0.0,
        [0.0; 4],
    );

    // 2. Composition Grid overlay
    if ui.grid != GridStyle::Off {
        let (f1, f2) = if ui.grid == GridStyle::GoldenRatio {
            (0.382, 0.618)
        } else {
            (0.3333, 0.6667)
        };
        let line_c = [1.0, 1.0, 1.0, 0.28];
        let lw = (1.0 * s).max(1.0);
        for f in [f1, f2] {
            dl.rect(lay.vf.x + lay.vf.w * f, lay.vf.y, lw, lay.vf.h, 0.0, line_c);
            dl.rect(lay.vf.x, lay.vf.y + lay.vf.h * f, lay.vf.w, lw, 0.0, line_c);
        }
    }

    // 3. Horizon Spirit Level (subtle commercial crosshair near center)
    if att.available && att.roll_deg.abs() < 28.0 {
        let cx = lay.vf.cx();
        let cy = lay.vf.cy();
        let col = if att.is_level {
            AMBER
        } else {
            [1.0, 1.0, 1.0, 0.50]
        };
        let half_w = 24.0 * s;
        let gap = 8.0 * s;
        let dy = (att.roll_deg.to_radians().sin()) * half_w;
        dl.rect(
            cx - half_w - gap,
            cy - 1.0 * s - dy,
            half_w,
            2.0 * s,
            1.0 * s,
            col,
        );
        dl.rect(cx + gap, cy - 1.0 * s + dy, half_w, 2.0 * s, 1.0 * s, col);
    }

    // 4. Tap-to-Focus Animated Reticle + EV Sun Slider
    if let Some((fx, fy, ts)) = focus_reticle {
        let age = ts.elapsed().as_secs_f32();
        let pop = 1.0 + 0.24 * (-age * 14.0).exp();
        let rsz = 68.0 * s * pop;
        let rcol = if ui.ae_af_locked || af_locked {
            AMBER
        } else {
            WHITE
        };
        dl.icon(fx, fy, rsz, 10, rcol);

        // EV bar beside reticle
        let ev_x = if fx > sw * 0.72 {
            fx - 48.0 * s
        } else {
            fx + 48.0 * s
        };
        let bar_h = 84.0 * s;
        dl.rect(
            ev_x - 1.0 * s,
            fy - bar_h * 0.5,
            2.0 * s,
            bar_h,
            1.0 * s,
            [1.0, 1.0, 1.0, 0.42],
        );
        let ev_t = (-ui.pro.ev_bias / 3.0).clamp(-1.0, 1.0);
        let sun_y = fy + ev_t * (bar_h * 0.46);
        dl.icon(ev_x, sun_y, 20.0 * s, 9, AMBER);
        if ui.pro.ev_bias.abs() >= 0.05 {
            let ev_txt = format!("{:+.1} EV", ui.pro.ev_bias);
            dl.text_centered(
                &mut gfx.atlas,
                &ev_txt,
                ev_x,
                fy + bar_h * 0.5 + 14.0 * s,
                11.0 * s,
                AMBER,
            );
        }

        if ui.ae_af_locked {
            let bw = 96.0 * s;
            let bh = 22.0 * s;
            dl.rect(
                fx - bw * 0.5,
                fy - rsz * 0.5 - bh - 6.0 * s,
                bw,
                bh,
                11.0 * s,
                [0.0, 0.0, 0.0, 0.65],
            );
            dl.text_centered(
                &mut gfx.atlas,
                "AE/AF 锁定",
                fx,
                fy - rsz * 0.5 - bh * 0.5 - 6.0 * s,
                11.0 * s,
                AMBER,
            );
        }
    } else if show_ev_slider {
        // Dedicated floating EV sun slider when dragging vertically anywhere on viewfinder.
        let ev_x = sw - 34.0 * s;
        let ev_cy = lay.vf.cy();
        let bar_h = 148.0 * s;
        dl.rect_border(
            ev_x - 16.0 * s,
            ev_cy - bar_h * 0.5 - 14.0 * s,
            32.0 * s,
            bar_h + 28.0 * s,
            16.0 * s,
            [0.06, 0.06, 0.08, 0.72],
            1.0 * s,
            GLASS_BORDER,
        );
        dl.rect(
            ev_x - 1.5 * s,
            ev_cy - bar_h * 0.44,
            3.0 * s,
            bar_h * 0.88,
            1.5 * s,
            [1.0, 1.0, 1.0, 0.32],
        );
        let ev_t = (-ui.pro.ev_bias / 3.0).clamp(-1.0, 1.0);
        let sun_y = ev_cy + ev_t * (bar_h * 0.42);
        dl.icon(ev_x, sun_y, 22.0 * s, 9, AMBER);
        let ev_badge = format!("EV {:+.1}", ui.pro.ev_bias);
        let bw = gfx.atlas.measure_width(&ev_badge, 13.0 * s) + 22.0 * s;
        let bh = 28.0 * s;
        dl.rect_border(
            (sw - bw) * 0.5,
            lay.vf.y + 46.0 * s,
            bw,
            bh,
            14.0 * s,
            [0.06, 0.06, 0.08, 0.80],
            1.0 * s,
            AMBER,
        );
        dl.text_centered(
            &mut gfx.atlas,
            &ev_badge,
            sw * 0.5,
            lay.vf.y + 46.0 * s + bh * 0.5,
            13.0 * s,
            AMBER,
        );
    }

    // 5. Top Scrim + Translucent Glass Bar
    dl.gradient_v(
        0.0,
        0.0,
        sw,
        lay.top_bar.y + lay.top_bar.h + 18.0 * s,
        0.0,
        [0.0, 0.0, 0.0, 0.74],
        [0.0, 0.0, 0.0, 0.0],
    );
    let tb_cy = lay.top_bar.cy();
    let slot_w = sw / 6.0;

    // [0] Flash icon
    let flash_icon = if ui.flash == FlashMode::Off { 4 } else { 3 };
    let flash_col = if ui.flash == FlashMode::Off {
        WHITE_DIM
    } else {
        AMBER
    };
    dl.icon(slot_w * 0.5, tb_cy, 24.0 * s, flash_icon, flash_col);
    let flash_sub = match ui.flash {
        FlashMode::Auto => "A",
        FlashMode::Torch => "补",
        _ => "",
    };
    if !flash_sub.is_empty() {
        dl.text(
            &mut gfx.atlas,
            flash_sub,
            slot_w * 0.5 + 10.0 * s,
            tb_cy + 12.0 * s,
            10.0 * s,
            AMBER,
        );
    }

    // [1] HDR / EIS pill
    let (p1_lbl, p1_on) = if ui.is_video_shutter() {
        (
            "EIS",
            ui.eis_enabled && ui.focal.target_role() != CameraRole::Front,
        )
    } else {
        ("HDR", ui.hdr_enabled)
    };
    draw_top_pill(dl, gfx, slot_w * 1.5, tb_cy, p1_lbl, p1_on, s);

    // [2] Aspect or Video Resolution/FPS pill
    let p2_lbl = if ui.is_video_shutter() {
        ui.video_profile.compact_badge()
    } else {
        match ui.aspect {
            AspectRatio::Ratio4x3 => "4:3".into(),
            AspectRatio::Ratio16x9 => "16:9".into(),
            AspectRatio::Ratio1x1 => "1:1".into(),
            AspectRatio::Full => "全屏".into(),
            AspectRatio::Ratio21x9 => "21:9".into(),
        }
    };
    draw_top_pill(
        dl,
        gfx,
        slot_w * 2.5,
        tb_cy,
        &p2_lbl,
        ui.is_video_shutter() && ui.video_profile.fps >= 60,
        s,
    );

    // [3] Grid
    dl.icon(
        slot_w * 3.5,
        tb_cy,
        22.0 * s,
        8,
        if ui.grid != GridStyle::Off {
            AMBER
        } else {
            WHITE_DIM
        },
    );

    // [4] Timer
    let t_lbl = if ui.timer_sec == 0 {
        "定时".into()
    } else {
        format!("{}s", ui.timer_sec)
    };
    draw_top_pill(dl, gfx, slot_w * 4.5, tb_cy, &t_lbl, ui.timer_sec > 0, s);

    // [5] HUD
    draw_top_pill(dl, gfx, slot_w * 5.5, tb_cy, "HUD", ui.show_debug_hud, s);

    // 6. Recording Red Timer Pill OR Live Diagnostic HUD + Histogram
    if ui.recording {
        let rec_txt = format!(
            "● {:02}:{:02}",
            rec_elapsed_secs / 60,
            rec_elapsed_secs % 60
        );
        let pw = 98.0 * s;
        let ph = 30.0 * s;
        let py = lay.top_bar.y + lay.top_bar.h + 6.0 * s;
        dl.rect_border(
            (sw - pw) * 0.5,
            py,
            pw,
            ph,
            15.0 * s,
            [0.0, 0.0, 0.0, 0.72],
            1.2 * s,
            CRIMSON,
        );
        dl.text_centered(
            &mut gfx.atlas,
            &rec_txt,
            sw * 0.5,
            py + ph * 0.5,
            14.0 * s,
            CRIMSON,
        );
    } else if ui.show_debug_hud {
        let hy = lay.top_bar.y + lay.top_bar.h + 6.0 * s;
        let hh = 52.0 * s;
        dl.rect_border(
            12.0 * s,
            hy,
            sw - 24.0 * s,
            hh,
            12.0 * s,
            [0.05, 0.05, 0.07, 0.78],
            1.0 * s,
            GLASS_BORDER,
        );
        dl.text(
            &mut gfx.atlas,
            hud_str,
            22.0 * s,
            hy + 21.0 * s,
            11.5 * s,
            WHITE,
        );
        let status_line = format!(
            "Vulkan Native 120Hz UI  |  VF {:.1}fps  |  OIS {} ({:.0}Hz)  |  AF {}",
            measured_fps,
            if ois_locked { "LOCK" } else { "OFF" },
            ois_hz,
            focus_pos.map_or_else(|| "FF".into(), |p| p.to_string()),
        );
        dl.text(
            &mut gfx.atlas,
            &status_line,
            22.0 * s,
            hy + 41.0 * s,
            11.0 * s,
            AMBER,
        );

        // Live compact 64-bin luminance histogram
        let hist_w = 136.0 * s;
        let hist_h = 44.0 * s;
        let hx = sw - hist_w - 16.0 * s;
        let hy2 = hy + hh + 6.0 * s;
        dl.rect_border(
            hx,
            hy2,
            hist_w,
            hist_h,
            8.0 * s,
            [0.05, 0.05, 0.07, 0.70],
            1.0 * s,
            GLASS_BORDER,
        );
        let mut bins = [0u32; 64];
        let mut max_b = 1u32;
        for (i, &c) in histogram.iter().enumerate() {
            bins[i >> 2] += c;
            if bins[i >> 2] > max_b {
                max_b = bins[i >> 2];
            }
        }
        let bw = (hist_w - 8.0 * s) / 64.0;
        for (i, &v) in bins.iter().enumerate() {
            let bh = (v as f32 / max_b as f32).sqrt() * (hist_h - 8.0 * s);
            dl.rect(
                hx + 4.0 * s + i as f32 * bw,
                hy2 + hist_h - 4.0 * s - bh,
                (bw - 0.5).max(1.0),
                bh,
                0.0,
                [1.0, 1.0, 1.0, 0.72],
            );
        }
    } else {
        // Always-visible sleek commercial exposure telemetry pill inside viewfinder top-left:
        // live shutter speed, ISO, EV bias, and OIS/Microscope torch status.
        let mut parts: Vec<String> = vec![format_shutter_speed(exp_us), format!("ISO {iso}")];
        if ui.pro.ev_bias.abs() >= 0.05 {
            parts.push(format!("EV {:+.1}", ui.pro.ev_bias));
        }
        if ui.mode == CameraMode::Microscope && ui.flash == FlashMode::Torch {
            parts.push("环灯常亮".into());
        } else if ois_locked {
            parts.push("OIS".into());
        }
        let pill_txt = parts.join(" · ");
        let pill_w = gfx.atlas.measure_width(&pill_txt, 11.5 * s) + 20.0 * s;
        let pill_h = 24.0 * s;
        let pill_x = lay.vf.x + 12.0 * s;
        let pill_y = (lay.top_bar.y + lay.top_bar.h + 8.0 * s).max(lay.vf.y + 10.0 * s);
        let ev_active = ui.pro.ev_bias.abs() >= 0.05
            || (ui.mode == CameraMode::Microscope && ui.flash == FlashMode::Torch);
        dl.rect_border(
            pill_x,
            pill_y,
            pill_w,
            pill_h,
            12.0 * s,
            [0.05, 0.05, 0.07, 0.62],
            1.0 * s,
            if ev_active { AMBER } else { GLASS_BORDER },
        );
        dl.text_centered(
            &mut gfx.atlas,
            &pill_txt,
            pill_x + pill_w * 0.5,
            pill_y + pill_h * 0.5,
            11.5 * s,
            if ev_active { AMBER } else { WHITE },
        );
    }

    // 7. Bottom Dark Gradient Backdrop
    let bot_bg_top = lay.lens_bar.y - 16.0 * s;
    dl.gradient_v(
        0.0,
        bot_bg_top,
        sw,
        sh - bot_bg_top,
        0.0,
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.92],
    );

    // 8. Floating Focal Lens Pill Bar
    let pills = focal_pills_for_mode(ui);
    if !pills.is_empty() && !ui.recording {
        let pill_w = (pills.len() as f32 * 56.0 * s + 16.0 * s).min(lay.lens_bar.w);
        let px = (sw - pill_w) * 0.5;
        let py = lay.lens_bar.y;
        let ph = lay.lens_bar.h;
        dl.rect_border(
            px,
            py,
            pill_w,
            ph,
            ph * 0.5,
            GLASS_BG,
            1.0 * s,
            GLASS_BORDER,
        );
        let cell_w = (pill_w - 12.0 * s) / pills.len() as f32;
        for (i, &fp) in pills.iter().enumerate() {
            let cx = px + 6.0 * s + (i as f32 + 0.5) * cell_w;
            let active = fp == ui.focal;
            if active {
                dl.circle(cx, py + ph * 0.5, ph * 0.40, [1.0, 0.72, 0.0, 0.22]);
            }
            let base_zoom = if fp == FocalPreset::Ultrawide06x {
                0.6
            } else {
                fp.digital_zoom()
            };
            let lbl = if active && (ui.display_zoom_factor() - base_zoom).abs() > 0.08 {
                format!("{:.1}x", ui.display_zoom_factor())
            } else {
                fp.label().to_string()
            };
            dl.text_centered(
                &mut gfx.atlas,
                &lbl,
                cx,
                py + ph * 0.5,
                if active { 13.5 * s } else { 12.5 * s },
                if active { AMBER } else { WHITE_DIM },
            );
        }
    }

    // Zoom pill popup during pinch
    if show_zoom_badge {
        let ztxt = format!("{:.1}x", ui.display_zoom_factor());
        let zw = 68.0 * s;
        let zh = 30.0 * s;
        let zy = lay.lens_bar.y - zh - 10.0 * s;
        dl.rect_border(
            (sw - zw) * 0.5,
            zy,
            zw,
            zh,
            15.0 * s,
            GLASS_BG,
            1.0 * s,
            AMBER,
        );
        dl.text_centered(
            &mut gfx.atlas,
            &ztxt,
            sw * 0.5,
            zy + zh * 0.5,
            14.0 * s,
            AMBER,
        );
    }

    // 9. Pro Mode Parameter Strip + 120fps Precision Ruler Dial
    if ui.mode == CameraMode::Pro {
        // Dial background & tick marks
        dl.rect_border(
            lay.pro_dial.x,
            lay.pro_dial.y,
            lay.pro_dial.w,
            lay.pro_dial.h,
            14.0 * s,
            GLASS_BG,
            1.0 * s,
            GLASS_BORDER,
        );
        let d_cx = lay.pro_dial.cx();
        let d_cy = lay.pro_dial.cy();
        for t in -14..=14 {
            let tx = d_cx + t as f32 * 12.0 * s;
            if tx < lay.pro_dial.x + 12.0 * s || tx > lay.pro_dial.x + lay.pro_dial.w - 12.0 * s {
                continue;
            }
            let major = t % 5 == 0;
            let th = if major { 18.0 * s } else { 10.0 * s };
            dl.rect(
                tx - 1.0 * s,
                d_cy + 4.0 * s - th * 0.5,
                2.0 * s,
                th,
                1.0 * s,
                if t == 0 {
                    AMBER
                } else if major {
                    WHITE
                } else {
                    WHITE_DIM
                },
            );
        }
        let dial_val = match active_pro {
            ProParam::Iso => ui
                .pro
                .iso
                .map_or_else(|| format!("ISO AUTO ({iso})"), |v| format!("ISO {v}")),
            ProParam::Shutter => ui.pro.exposure_us.map_or_else(
                || format!("S AUTO ({})", format_shutter_speed(exp_us)),
                format_shutter_speed,
            ),
            ProParam::Focus => ui
                .pro
                .manual_focus_pos
                .map_or_else(|| "MF AUTO".into(), |v| format!("MF {v}")),
            ProParam::Wb => ui
                .pro
                .wb_kelvin
                .map_or_else(|| "WB AUTO".into(), |v| format!("WB {v}K")),
            ProParam::Ev => format!("EV {:+.2}", ui.pro.ev_bias),
        };
        dl.text_centered(
            &mut gfx.atlas,
            &dial_val,
            d_cx,
            lay.pro_dial.y + 13.0 * s,
            12.0 * s,
            AMBER,
        );

        // 6 Pro parameter pills
        dl.rect_border(
            lay.pro_bar.x,
            lay.pro_bar.y,
            lay.pro_bar.w,
            lay.pro_bar.h,
            14.0 * s,
            GLASS_BG,
            1.0 * s,
            GLASS_BORDER,
        );
        let cw = lay.pro_bar.w / 6.0;
        let items = [
            (
                "ISO",
                ui.pro
                    .iso
                    .map_or_else(|| format!("A {iso}"), |v| v.to_string()),
                active_pro == ProParam::Iso,
            ),
            (
                "快门",
                ui.pro.exposure_us.map_or_else(
                    || format!("A {}", format_shutter_speed(exp_us)),
                    format_shutter_speed,
                ),
                active_pro == ProParam::Shutter,
            ),
            (
                "对焦",
                ui.pro
                    .manual_focus_pos
                    .map_or("AF".into(), |v| v.to_string()),
                active_pro == ProParam::Focus,
            ),
            (
                "色温",
                ui.pro.wb_kelvin.map_or("AWB".into(), |v| format!("{v}K")),
                active_pro == ProParam::Wb,
            ),
            (
                "EV",
                format!("{:+.1}", ui.pro.ev_bias),
                active_pro == ProParam::Ev,
            ),
            (
                "格式",
                match ui.pro.still_format {
                    StillFormat::Jpeg => "JPG".into(),
                    StillFormat::RawPlusJpeg => "RAW+".into(),
                    StillFormat::DngRaw => "DNG".into(),
                    StillFormat::Heif8 => "HEIF".into(),
                    StillFormat::Heif10 => "HE10".into(),
                },
                ui.pro.still_format != StillFormat::Jpeg,
            ),
        ];
        for (i, (title, val, sel)) in items.iter().enumerate() {
            let cx = lay.pro_bar.x + (i as f32 + 0.5) * cw;
            dl.text_centered(
                &mut gfx.atlas,
                title,
                cx,
                lay.pro_bar.y + 13.0 * s,
                10.5 * s,
                WHITE_DIM,
            );
            dl.text_centered(
                &mut gfx.atlas,
                val,
                cx,
                lay.pro_bar.y + 31.0 * s,
                12.0 * s,
                if *sel { AMBER } else { WHITE },
            );
        }
    }

    // 10. Horizontal Spring Mode Carousel
    if !ui.recording {
        let my = lay.mode_strip.cy();
        for (i, &m) in MODES.iter().enumerate() {
            let dx = (i as f32 - mode_scroll) * 84.0 * s;
            let cx = sw * 0.5 + dx;
            if cx < -40.0 * s || cx > sw + 40.0 * s {
                continue;
            }
            let dist = (i as f32 - mode_scroll).abs();
            let alpha = (1.0 - dist * 0.28).clamp(0.20, 1.0);
            let active = m == ui.mode;
            let col = if active {
                AMBER
            } else {
                [1.0, 1.0, 1.0, alpha * 0.82]
            };
            dl.text_centered(
                &mut gfx.atlas,
                m.label(),
                cx,
                my - 3.0 * s,
                if active { 15.0 * s } else { 14.0 * s },
                col,
            );
        }
        dl.circle(sw * 0.5, my + 14.0 * s, 2.5 * s, AMBER);
    }

    // 11. Bottom Shutter Row: Gallery Thumb | Dual-Ring Shutter | Camera Flip
    // Left: Rounded-square GPU Gallery Thumbnail
    if !ui.recording {
        let tb = lay.thumb_btn;
        if has_thumb {
            dl.image(
                TEX_THUMB,
                tb.x,
                tb.y,
                tb.w,
                tb.h,
                [0.0, 0.0, 1.0, 1.0],
                14.0 * s,
                [1.0; 4],
                1.6 * s,
                [1.0, 1.0, 1.0, 0.45],
            );
        } else {
            dl.rect_border(
                tb.x,
                tb.y,
                tb.w,
                tb.h,
                14.0 * s,
                GLASS_BG,
                1.5 * s,
                GLASS_BORDER,
            );
        }
    }

    // Center: Commercial Dual-Ring Shutter / Record Button
    let scx = lay.shutter_btn.cx();
    let scy = lay.shutter_btn.cy();
    let outer_r = 39.0 * s;
    dl.circle_border(scx, scy, outer_r, [0.0, 0.0, 0.0, 0.25], 3.5 * s, WHITE);

    let is_vid = ui.is_video_shutter();
    let inner_col = if is_vid || rec_morph > 0.05 {
        CRIMSON
    } else {
        WHITE
    };
    let base_r = 31.0 * s * shutter_scale;
    let half_sz = base_r * (1.0 - 0.42 * rec_morph);
    let corner_r = half_sz * (1.0 - 0.68 * rec_morph);
    dl.rect(
        scx - half_sz,
        scy - half_sz,
        half_sz * 2.0,
        half_sz * 2.0,
        corner_r,
        inner_col,
    );

    // Right: Flip Camera (or Video Snapshot while recording)
    let fb = lay.flip_btn;
    dl.circle_border(
        fb.cx(),
        fb.cy(),
        fb.w * 0.5,
        GLASS_BG,
        1.2 * s,
        GLASS_BORDER,
    );
    if ui.recording {
        dl.circle(fb.cx(), fb.cy(), 14.0 * s, WHITE);
    } else {
        dl.icon(fb.cx(), fb.cy(), 28.0 * s, 2, WHITE);
    }

    // 12. Countdown Overlay, Shutter Flash & Toast
    if let Some(n) = countdown {
        dl.text_centered(
            &mut gfx.atlas,
            &n.to_string(),
            lay.vf.cx(),
            lay.vf.cy(),
            84.0 * s,
            WHITE,
        );
    }
    if flash_alpha > 0.01 {
        dl.rect(
            lay.vf.x,
            lay.vf.y,
            lay.vf.w,
            lay.vf.h,
            vf_radius,
            [1.0, 1.0, 1.0, flash_alpha],
        );
    }
    if let Some(msg) = toast {
        let tw = gfx.atlas.measure_width(msg, 13.5 * s) + 30.0 * s;
        let th = 34.0 * s;
        let ty = lay.top_bar.y
            + lay.top_bar.h
            + if ui.show_debug_hud {
                66.0 * s
            } else {
                10.0 * s
            };
        dl.rect_border(
            (sw - tw) * 0.5,
            ty,
            tw,
            th,
            17.0 * s,
            [0.08, 0.08, 0.10, 0.86],
            1.0 * s,
            GLASS_BORDER,
        );
        dl.text_centered(
            &mut gfx.atlas,
            msg,
            sw * 0.5,
            ty + th * 0.5,
            13.5 * s,
            WHITE,
        );
    }
}

fn draw_top_pill(
    dl: &mut DrawList,
    gfx: &mut VulkanUiRenderer,
    cx: f32,
    cy: f32,
    label: &str,
    active: bool,
    s: f32,
) {
    let tw = gfx.atlas.measure_width(label, 12.0 * s) + 18.0 * s;
    let pw = tw.max(44.0 * s);
    let ph = 26.0 * s;
    dl.rect_border(
        cx - pw * 0.5,
        cy - ph * 0.5,
        pw,
        ph,
        13.0 * s,
        if active {
            [1.0, 0.72, 0.0, 0.20]
        } else {
            [0.12, 0.12, 0.14, 0.65]
        },
        1.0 * s,
        if active { AMBER } else { GLASS_BORDER },
    );
    dl.text_centered(
        &mut gfx.atlas,
        label,
        cx,
        cy,
        12.0 * s,
        if active { AMBER } else { WHITE },
    );
}
