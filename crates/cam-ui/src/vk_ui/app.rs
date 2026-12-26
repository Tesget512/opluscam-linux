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

const AMBER: [f32; 4] = [1.0, 0.745, 0.04, 1.0];
const AMBER_SOFT: [f32; 4] = [1.0, 0.745, 0.04, 0.16];
const AMBER_RIM: [f32; 4] = [1.0, 0.745, 0.04, 0.62];
const CRIMSON: [f32; 4] = [0.98, 0.22, 0.19, 1.0];
const WHITE: [f32; 4] = [1.0, 1.0, 1.0, 0.96];
const WHITE_MED: [f32; 4] = [1.0, 1.0, 1.0, 0.76];
const WHITE_DIM: [f32; 4] = [1.0, 1.0, 1.0, 0.50];
const GLASS_BG: [f32; 4] = [0.075, 0.078, 0.095, 0.68];
const GLASS_BG_SOLID: [f32; 4] = [0.065, 0.068, 0.082, 0.84];
const GLASS_RIM: [f32; 4] = [1.0, 1.0, 1.0, 0.15];
const SHADOW_COL: [f32; 4] = [0.0, 0.0, 0.0, 0.42];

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
        // Clear Realme GT2 Pro top-left punch-hole & status bar cleanly.
        let top_bar = Rect {
            x: 16.0 * s,
            y: 38.0 * s,
            w: (sw - 32.0 * s).max(1.0),
            h: 46.0 * s,
        };
        let top_bar_bottom = top_bar.y + top_bar.h;

        // Ergonomic bottom thumb dock (65dp gesture safe margin on 20:9 OLED).
        let sh_sz = 82.0 * s;
        let shutter_cy = sh - 106.0 * s;
        let shutter_btn = Rect {
            x: sw * 0.5 - sh_sz * 0.5,
            y: shutter_cy - sh_sz * 0.5,
            w: sh_sz,
            h: sh_sz,
        };
        let side_sz = 54.0 * s;
        let thumb_btn = Rect {
            x: sw * 0.175 - side_sz * 0.5,
            y: shutter_cy - side_sz * 0.5,
            w: side_sz,
            h: side_sz,
        };
        let flip_btn = Rect {
            x: sw * 0.825 - side_sz * 0.5,
            y: shutter_cy - side_sz * 0.5,
            w: side_sz,
            h: side_sz,
        };

        let mode_h = 46.0 * s;
        let mode_strip = Rect {
            x: 0.0,
            y: shutter_btn.y - 32.0 * s - mode_h,
            w: sw,
            h: mode_h,
        };

        let pro_bar_h = if is_pro { 48.0 * s } else { 0.0 };
        let pro_dial_h = if is_pro { 56.0 * s } else { 0.0 };
        let pro_bar = Rect {
            x: 14.0 * s,
            y: mode_strip.y - pro_bar_h - 10.0 * s,
            w: (sw - 28.0 * s).max(1.0),
            h: pro_bar_h,
        };
        let pro_dial = Rect {
            x: 14.0 * s,
            y: pro_bar.y - pro_dial_h - 8.0 * s,
            w: (sw - 28.0 * s).max(1.0),
            h: pro_dial_h,
        };

        let lens_h = if is_pro { 38.0 * s } else { 42.0 * s };
        let (vf, lens_y) = match aspect {
            AspectRatio::Full => {
                let ly = if is_pro {
                    pro_dial.y - lens_h - 12.0 * s
                } else {
                    mode_strip.y - lens_h - 26.0 * s
                };
                (
                    Rect {
                        x: 0.0,
                        y: 0.0,
                        w: sw,
                        h: sh,
                    },
                    ly,
                )
            }
            AspectRatio::Ratio16x9 => {
                let h = (sw * 16.0 / 9.0).min(sh);
                let y = ((sh - 138.0 * s - h) * 0.42).max(0.0);
                let ly = if is_pro {
                    pro_dial.y - lens_h - 12.0 * s
                } else {
                    mode_strip.y - lens_h - 26.0 * s
                };
                (
                    Rect {
                        x: 0.0,
                        y,
                        w: sw,
                        h,
                    },
                    ly,
                )
            }
            AspectRatio::Ratio21x9 => {
                let h = (sw * 21.0 / 9.0).min(sh);
                let y = ((sh - h) * 0.45).max(0.0);
                let ly = if is_pro {
                    pro_dial.y - lens_h - 12.0 * s
                } else {
                    mode_strip.y - lens_h - 26.0 * s
                };
                (
                    Rect {
                        x: 0.0,
                        y,
                        w: sw,
                        h,
                    },
                    ly,
                )
            }
            AspectRatio::Ratio1x1 => {
                let ly = if is_pro {
                    pro_dial.y - lens_h - 12.0 * s
                } else {
                    mode_strip.y - lens_h - 30.0 * s
                };
                let h = sw.min((ly - top_bar_bottom - 20.0 * s).max(sw * 0.5));
                let y = top_bar_bottom + ((ly - top_bar_bottom - h) * 0.48).max(10.0 * s);
                (
                    Rect {
                        x: 0.0,
                        y,
                        w: sw,
                        h,
                    },
                    ly,
                )
            }
            AspectRatio::Ratio4x3 => {
                if is_pro {
                    let max_h = (pro_dial.y - top_bar_bottom - 18.0 * s).max(sw * 0.8);
                    let h = (sw * 4.0 / 3.0).min(max_h);
                    let y =
                        top_bar_bottom + ((pro_dial.y - top_bar_bottom - h) * 0.5).max(8.0 * s);
                    let ly = y + h - lens_h - 14.0 * s;
                    (
                        Rect {
                            x: 0.0,
                            y,
                            w: sw,
                            h,
                        },
                        ly,
                    )
                } else {
                    let max_h = (mode_strip.y - top_bar_bottom - lens_h - 32.0 * s).max(sw * 0.8);
                    let h = (sw * 4.0 / 3.0).min(max_h);
                    let spare = (mode_strip.y - top_bar_bottom - h - lens_h).max(0.0);
                    let top_gap = (spare * 0.34).max(12.0 * s);
                    let mid_gap = (spare * 0.37).max(12.0 * s);
                    let y = top_bar_bottom + top_gap;
                    let ly = (y + h + mid_gap).min(mode_strip.y - lens_h - 16.0 * s);
                    (
                        Rect {
                            x: 0.0,
                            y,
                            w: sw,
                            h,
                        },
                        ly,
                    )
                }
            }
        };

        let lens_bar = Rect {
            x: sw * 0.14,
            y: lens_y,
            w: sw * 0.72,
            h: lens_h,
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

fn lens_pill_rect(lay: &Layout, count: usize) -> Rect {
    let s = lay.s;
    let cell = 52.0 * s;
    let w = (count as f32 * cell + 14.0 * s).min(lay.lens_bar.w);
    Rect {
        x: (lay.sw - w) * 0.5,
        y: lay.lens_bar.y,
        w,
        h: lay.lens_bar.h,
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
    let mut lens_indicator_pos = 1.0f32;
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
        let pills_now = focal_pills_for_mode(&ui);
        if !pills_now.is_empty() {
            let active_idx = pills_now
                .iter()
                .position(|&fp| fp == ui.focal)
                .unwrap_or(0) as f32;
            let max_idx = (pills_now.len() - 1) as f32;
            lens_indicator_pos = lens_indicator_pos.clamp(0.0, max_idx);
            lens_indicator_pos += (active_idx - lens_indicator_pos) * k;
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
                lens_indicator_pos,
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

    // 4. Top Bar (6 even optical slots inside the floating glass island)
    if lay.top_bar.contains(x, y) {
        let rel = ((x - lay.top_bar.x) / lay.top_bar.w.max(1.0)).clamp(0.0, 0.999);
        let idx = (rel * 6.0) as usize;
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

    // 5. Lens Focal Pill Bar (exact hit-test matching drawn frosted glass capsule)
    let pills = focal_pills_for_mode(ui);
    if !ui.recording && !pills.is_empty() {
        let pill_rect = lens_pill_rect(lay, pills.len());
        if pill_rect.contains(x, y) {
            let pad = 7.0 * lay.s;
            let inner_w = (pill_rect.w - pad * 2.0).max(1.0);
            let rel = ((x - (pill_rect.x + pad)) / inner_w).clamp(0.0, 0.999);
            let idx = (rel * pills.len() as f32) as usize;
            if let Some(&f) = pills.get(idx) {
                ui.set_focal(f);
                sync(ui);
            }
            return;
        }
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
    lens_indicator_pos: f32,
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
    let eff_aspect = ui.effective_aspect();
    let full_bleed = matches!(
        eff_aspect,
        AspectRatio::Full | AspectRatio::Ratio16x9 | AspectRatio::Ratio21x9
    );

    // 1. Live Zero-Copy Viewfinder Quad (center-cropped cleanly to match `lay.vf` aspect)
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
    let vf_radius = if eff_aspect == AspectRatio::Full {
        0.0
    } else {
        18.0 * s
    };
    let vf_border_w = if eff_aspect == AspectRatio::Full {
        0.0
    } else {
        0.85 * s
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
        vf_border_w,
        [1.0, 1.0, 1.0, 0.085],
    );

    // Subtle bottom vignette inside viewfinder when focal pills float inside it (Pro 4:3)
    if ui.mode == CameraMode::Pro && eff_aspect == AspectRatio::Ratio4x3 {
        let scrim_h = 74.0 * s;
        dl.gradient_v(
            lay.vf.x,
            lay.vf.y + lay.vf.h - scrim_h,
            lay.vf.w,
            scrim_h,
            vf_radius,
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.52],
        );
    }

    // 2. Composition Grid overlay (delicate optical hairlines)
    if ui.grid != GridStyle::Off {
        let (f1, f2) = if ui.grid == GridStyle::GoldenRatio {
            (0.382, 0.618)
        } else {
            (0.3333, 0.6667)
        };
        let line_c = [1.0, 1.0, 1.0, 0.22];
        let lw = (0.9 * s).max(1.0);
        for f in [f1, f2] {
            dl.rect(lay.vf.x + lay.vf.w * f, lay.vf.y, lw, lay.vf.h, 0.0, line_c);
            dl.rect(lay.vf.x, lay.vf.y + lay.vf.h * f, lay.vf.w, lw, 0.0, line_c);
        }
    }

    // 3. Horizon Spirit Level (refined Leica-style center crosshair)
    if att.available && att.roll_deg.abs() < 28.0 {
        let cx = lay.vf.cx();
        let cy = lay.vf.cy();
        let col = if att.is_level {
            AMBER
        } else {
            [1.0, 1.0, 1.0, 0.44]
        };
        let half_w = 22.0 * s;
        let gap = 7.0 * s;
        let dy = att.roll_deg.to_radians().sin() * half_w;
        dl.rect(
            cx - half_w - gap,
            cy - 0.9 * s - dy,
            half_w,
            1.8 * s,
            0.9 * s,
            col,
        );
        dl.rect(cx + gap, cy - 0.9 * s + dy, half_w, 1.8 * s, 0.9 * s, col);
        if att.is_level {
            dl.rect(cx - 0.9 * s, cy - 3.5 * s, 1.8 * s, 7.0 * s, 0.9 * s, AMBER);
        }
    }

    // 4. Tap-to-Focus Optical Rangefinder Reticle + EV Sun Slider
    if let Some((fx, fy, ts)) = focus_reticle {
        let age = ts.elapsed().as_secs_f32();
        let fade = if ui.ae_af_locked {
            1.0
        } else {
            ((3.0 - age) / 0.4).clamp(0.0, 1.0)
        };
        let pop = 1.0 + 0.24 * (-age * 14.0).exp();
        let rsz = 68.0 * s * pop;
        let mut rcol = if ui.ae_af_locked || af_locked {
            AMBER
        } else {
            WHITE
        };
        rcol[3] *= fade;
        dl.icon(fx, fy, rsz, 10, rcol);

        // Precision vertical EV track + active amber fill beside reticle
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
            [1.0, 1.0, 1.0, 0.34 * fade],
        );
        let ev_t = (-ui.pro.ev_bias / 3.0).clamp(-1.0, 1.0);
        let sun_y = fy + ev_t * (bar_h * 0.45);
        if (sun_y - fy).abs() > 1.0 {
            let y0 = fy.min(sun_y);
            let h0 = (sun_y - fy).abs();
            dl.rect(
                ev_x - 1.1 * s,
                y0,
                2.2 * s,
                h0,
                1.1 * s,
                [AMBER[0], AMBER[1], AMBER[2], 0.85 * fade],
            );
        }
        dl.circle(ev_x, sun_y, 11.5 * s, [0.0, 0.0, 0.0, 0.48 * fade]);
        dl.icon(
            ev_x,
            sun_y,
            19.0 * s,
            9,
            [AMBER[0], AMBER[1], AMBER[2], fade],
        );
        if ui.pro.ev_bias.abs() >= 0.05 {
            let ev_txt = format!("{:+.1} EV", ui.pro.ev_bias);
            dl.text_mono_centered(
                &mut gfx.atlas,
                &ev_txt,
                ev_x,
                fy + bar_h * 0.5 + 14.0 * s,
                11.0 * s,
                [AMBER[0], AMBER[1], AMBER[2], fade],
            );
        }

        if ui.ae_af_locked {
            let bw = 96.0 * s;
            let bh = 23.0 * s;
            let bx = (fx - bw * 0.5).clamp(lay.vf.x + 8.0 * s, lay.vf.x + lay.vf.w - bw - 8.0 * s);
            let by = (fy - rsz * 0.5 - bh - 8.0 * s).max(lay.vf.y + 8.0 * s);
            dl.glass_rect(bx, by, bw, bh, bh * 0.5, GLASS_BG_SOLID, 0.9 * s, AMBER_RIM);
            dl.text_centered(
                &mut gfx.atlas,
                "AE/AF 锁定",
                bx + bw * 0.5,
                by + bh * 0.5,
                11.0 * s,
                AMBER,
            );
        }
    } else if show_ev_slider {
        // Dedicated floating frosted glass EV sun slider during vertical viewfinder drag
        let ev_x = sw - 34.0 * s;
        let ev_cy = lay.vf.cy();
        let bar_h = 148.0 * s;
        let cap_x = ev_x - 16.0 * s;
        let cap_y = ev_cy - bar_h * 0.5 - 14.0 * s;
        let cap_w = 32.0 * s;
        let cap_h = bar_h + 28.0 * s;
        dl.shadow(cap_x, cap_y, cap_w, cap_h, 16.0 * s, 10.0 * s, SHADOW_COL);
        dl.glass_rect(
            cap_x,
            cap_y,
            cap_w,
            cap_h,
            16.0 * s,
            GLASS_BG,
            0.9 * s,
            GLASS_RIM,
        );
        dl.rect(
            ev_x - 1.25 * s,
            ev_cy - bar_h * 0.44,
            2.5 * s,
            bar_h * 0.88,
            1.25 * s,
            [1.0, 1.0, 1.0, 0.26],
        );
        let ev_t = (-ui.pro.ev_bias / 3.0).clamp(-1.0, 1.0);
        let sun_y = ev_cy + ev_t * (bar_h * 0.42);
        if (sun_y - ev_cy).abs() > 1.0 {
            let y0 = ev_cy.min(sun_y);
            let h0 = (sun_y - ev_cy).abs();
            dl.rect(ev_x - 1.3 * s, y0, 2.6 * s, h0, 1.3 * s, AMBER);
        }
        dl.icon(ev_x, sun_y, 21.0 * s, 9, AMBER);

        let ev_badge = format!("EV {:+.1}", ui.pro.ev_bias);
        let bw = gfx.atlas.measure_width_mono(&ev_badge, 12.5 * s) + 24.0 * s;
        let bh = 28.0 * s;
        let bx = (sw - bw) * 0.5;
        let by = (lay.top_bar.y + lay.top_bar.h + 14.0 * s).max(lay.vf.y + 14.0 * s);
        dl.shadow(bx, by, bw, bh, 14.0 * s, 8.0 * s, SHADOW_COL);
        dl.glass_rect(bx, by, bw, bh, 14.0 * s, GLASS_BG_SOLID, 0.9 * s, AMBER_RIM);
        dl.text_mono_centered(
            &mut gfx.atlas,
            &ev_badge,
            sw * 0.5,
            by + bh * 0.5,
            12.5 * s,
            AMBER,
        );
    }

    // 5. Unified Minimalist Top Frosted Glass Island (clears punch-hole & status bar)
    if full_bleed {
        dl.gradient_v(
            0.0,
            0.0,
            sw,
            lay.top_bar.y + lay.top_bar.h + 26.0 * s,
            0.0,
            [0.0, 0.0, 0.0, 0.72],
            [0.0, 0.0, 0.0, 0.0],
        );
    }
    dl.shadow(
        lay.top_bar.x,
        lay.top_bar.y,
        lay.top_bar.w,
        lay.top_bar.h,
        lay.top_bar.h * 0.5,
        10.0 * s,
        SHADOW_COL,
    );
    dl.glass_rect(
        lay.top_bar.x,
        lay.top_bar.y,
        lay.top_bar.w,
        lay.top_bar.h,
        lay.top_bar.h * 0.5,
        GLASS_BG,
        0.9 * s,
        GLASS_RIM,
    );

    let tb_cy = lay.top_bar.cy();
    let slot_w = lay.top_bar.w / 6.0;
    let slot_cx = |idx: usize| lay.top_bar.x + (idx as f32 + 0.5) * slot_w;

    // [0] Flash (sculpted bolt + subtle amber halo when active)
    let flash_on = ui.flash != FlashMode::Off;
    let flash_x = slot_cx(0);
    if flash_on {
        dl.glass_circle(flash_x, tb_cy, 15.5 * s, AMBER_SOFT, 0.8 * s, AMBER_RIM);
    }
    dl.icon(
        flash_x,
        tb_cy,
        20.0 * s,
        if flash_on { 3 } else { 4 },
        if flash_on { AMBER } else { WHITE_MED },
    );
    match ui.flash {
        FlashMode::Auto => {
            dl.text_mono(
                &mut gfx.atlas,
                "A",
                flash_x + 7.5 * s,
                tb_cy + 10.0 * s,
                9.0 * s,
                AMBER,
            );
        }
        FlashMode::Torch => {
            dl.circle(flash_x + 10.5 * s, tb_cy - 8.5 * s, 2.5 * s, AMBER);
        }
        _ => {}
    }

    // [1] HDR / EIS badge (clean typography; soft amber glass capsule only when ON)
    let (p1_lbl, p1_on) = if ui.is_video_shutter() {
        (
            "EIS",
            ui.eis_enabled && ui.focal.target_role() != CameraRole::Front,
        )
    } else {
        ("HDR", ui.hdr_enabled)
    };
    draw_top_badge(dl, gfx, slot_cx(1), tb_cy, p1_lbl, p1_on, s);

    // [2] Aspect ratio or Video Resolution/FPS badge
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
    let p2_hi =
        ui.is_video_shutter() && (ui.video_profile.fps >= 60 || ui.video_profile.height >= 2160);
    draw_top_badge(dl, gfx, slot_cx(2), tb_cy, &p2_lbl, p2_hi, s);

    // [3] Framed 3x3 Viewfinder Composition Grid icon
    let grid_on = ui.grid != GridStyle::Off;
    let grid_x = slot_cx(3);
    if grid_on {
        dl.glass_circle(grid_x, tb_cy, 15.5 * s, AMBER_SOFT, 0.8 * s, AMBER_RIM);
    }
    dl.icon(
        grid_x,
        tb_cy,
        19.5 * s,
        8,
        if grid_on { AMBER } else { WHITE_MED },
    );

    // [4] Stopwatch Timer icon (expands cleanly into compact amber pill when 3s/10s)
    let timer_x = slot_cx(4);
    if ui.timer_sec == 0 {
        dl.icon(timer_x, tb_cy, 20.0 * s, 11, WHITE_MED);
    } else {
        let t_lbl = format!("{}s", ui.timer_sec);
        let pw = 50.0 * s;
        let ph = 26.0 * s;
        dl.glass_rect(
            timer_x - pw * 0.5,
            tb_cy - ph * 0.5,
            pw,
            ph,
            ph * 0.5,
            AMBER_SOFT,
            0.85 * s,
            AMBER_RIM,
        );
        dl.icon(timer_x - 11.0 * s, tb_cy, 15.0 * s, 11, AMBER);
        dl.text_mono_centered(
            &mut gfx.atlas,
            &t_lbl,
            timer_x + 9.0 * s,
            tb_cy,
            11.0 * s,
            AMBER,
        );
    }

    // [5] Telemetry / Pro HUD Sliders icon (replaces clunky "HUD" text box)
    let hud_x = slot_cx(5);
    if ui.show_debug_hud {
        dl.glass_circle(hud_x, tb_cy, 15.5 * s, AMBER_SOFT, 0.8 * s, AMBER_RIM);
    }
    dl.icon(
        hud_x,
        tb_cy,
        19.5 * s,
        12,
        if ui.show_debug_hud { AMBER } else { WHITE_MED },
    );

    // 6. Recording Pill OR Expanded Telemetry HUD + Histogram OR Whisper-Quiet Exposure Pill
    if ui.recording {
        let rec_txt = format!("{:02}:{:02}", rec_elapsed_secs / 60, rec_elapsed_secs % 60);
        let pw = 92.0 * s;
        let ph = 30.0 * s;
        let px = (sw - pw) * 0.5;
        let py = (lay.top_bar.y + lay.top_bar.h + 10.0 * s).max(lay.vf.y + 12.0 * s);
        dl.shadow(px, py, pw, ph, 15.0 * s, 8.0 * s, SHADOW_COL);
        dl.glass_rect(
            px,
            py,
            pw,
            ph,
            15.0 * s,
            [0.10, 0.03, 0.03, 0.78],
            1.0 * s,
            [CRIMSON[0], CRIMSON[1], CRIMSON[2], 0.75],
        );
        dl.circle(px + 18.0 * s, py + ph * 0.5, 4.0 * s, CRIMSON);
        dl.text_mono_centered(
            &mut gfx.atlas,
            &rec_txt,
            px + pw * 0.5 + 7.0 * s,
            py + ph * 0.5,
            13.5 * s,
            WHITE,
        );
    } else if ui.show_debug_hud {
        let hy = lay.top_bar.y + lay.top_bar.h + 10.0 * s;
        let hh = 54.0 * s;
        let hx_card = 16.0 * s;
        let hw_card = sw - 32.0 * s;
        dl.shadow(hx_card, hy, hw_card, hh, 14.0 * s, 10.0 * s, SHADOW_COL);
        dl.glass_rect(
            hx_card,
            hy,
            hw_card,
            hh,
            14.0 * s,
            GLASS_BG_SOLID,
            0.9 * s,
            GLASS_RIM,
        );
        dl.text_mono(
            &mut gfx.atlas,
            hud_str,
            hx_card + 14.0 * s,
            hy + 22.0 * s,
            11.0 * s,
            WHITE,
        );
        let status_line = format!(
            "120Hz VK  ·  VF {:.1}fps  ·  OIS {} ({:.0}Hz)  ·  AF {}",
            measured_fps,
            if ois_locked { "LOCK" } else { "OFF" },
            ois_hz,
            focus_pos.map_or_else(|| "FF".into(), |p| p.to_string()),
        );
        dl.text_mono(
            &mut gfx.atlas,
            &status_line,
            hx_card + 14.0 * s,
            hy + 42.0 * s,
            10.5 * s,
            AMBER,
        );

        // Sleek 64-bin luminance histogram card
        let hist_w = 140.0 * s;
        let hist_h = 46.0 * s;
        let hx = sw - hist_w - 16.0 * s;
        let hy2 = hy + hh + 8.0 * s;
        dl.shadow(hx, hy2, hist_w, hist_h, 10.0 * s, 8.0 * s, SHADOW_COL);
        dl.glass_rect(
            hx,
            hy2,
            hist_w,
            hist_h,
            10.0 * s,
            GLASS_BG_SOLID,
            0.9 * s,
            GLASS_RIM,
        );
        for g in [0.333, 0.667] {
            dl.rect(
                hx + hist_w * g,
                hy2 + 4.0 * s,
                1.0,
                hist_h - 8.0 * s,
                0.0,
                [1.0, 1.0, 1.0, 0.08],
            );
        }
        let mut bins = [0u32; 64];
        let mut max_b = 1u32;
        for (i, &c) in histogram.iter().enumerate() {
            bins[i >> 2] += c;
            if bins[i >> 2] > max_b {
                max_b = bins[i >> 2];
            }
        }
        let bw = (hist_w - 10.0 * s) / 64.0;
        for (i, &v) in bins.iter().enumerate() {
            let bh = (v as f32 / max_b as f32).sqrt() * (hist_h - 10.0 * s);
            dl.rect(
                hx + 5.0 * s + i as f32 * bw,
                hy2 + hist_h - 5.0 * s - bh,
                (bw - 0.5).max(1.0),
                bh,
                0.0,
                [1.0, 1.0, 1.0, 0.78],
            );
        }
    } else {
        // Whisper-quiet frosted glass exposure telemetry pill inside viewfinder top-left:
        // tabular monospace shutter / ISO / EV / OIS — refined Leica/Halide subtlety.
        let mut parts: Vec<String> = vec![format_shutter_speed(exp_us), format!("ISO {iso}")];
        if ui.pro.ev_bias.abs() >= 0.05 {
            parts.push(format!("EV {:+.1}", ui.pro.ev_bias));
        }
        if ui.mode == CameraMode::Microscope && ui.flash == FlashMode::Torch {
            parts.push("环灯".into());
        } else if ois_locked {
            parts.push("OIS".into());
        }
        let pill_txt = parts.join("  ·  ");
        let txt_w = gfx.atlas.measure_width_mono(&pill_txt, 10.8 * s);
        let pill_w = txt_w + 28.0 * s;
        let pill_h = 24.0 * s;
        let pill_x = lay.vf.x + 14.0 * s;
        let pill_y = (lay.top_bar.y + lay.top_bar.h + 12.0 * s).max(lay.vf.y + 12.0 * s);
        let ev_active = ui.pro.ev_bias.abs() >= 0.05
            || (ui.mode == CameraMode::Microscope && ui.flash == FlashMode::Torch);
        dl.glass_rect(
            pill_x,
            pill_y,
            pill_w,
            pill_h,
            pill_h * 0.5,
            [0.045, 0.048, 0.062, 0.52],
            0.85 * s,
            if ev_active {
                [AMBER[0], AMBER[1], AMBER[2], 0.44]
            } else {
                [1.0, 1.0, 1.0, 0.13]
            },
        );
        dl.circle(
            pill_x + 10.5 * s,
            pill_y + pill_h * 0.5,
            2.4 * s,
            if ev_active || ois_locked {
                AMBER
            } else {
                WHITE_DIM
            },
        );
        dl.text_mono_centered(
            &mut gfx.atlas,
            &pill_txt,
            pill_x + 16.0 * s + txt_w * 0.5,
            pill_y + pill_h * 0.5,
            10.8 * s,
            if ev_active {
                [1.0, 0.86, 0.42, 0.96]
            } else {
                [1.0, 1.0, 1.0, 0.88]
            },
        );
    }

    // 7. Bottom Dark Scrim over full-bleed viewfinders so dock & pills stay effortlessly crisp
    if full_bleed {
        let bot_bg_top = lay.lens_bar.y - 24.0 * s;
        dl.gradient_v(
            0.0,
            bot_bg_top,
            sw,
            sh - bot_bg_top,
            0.0,
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.90],
        );
    }

    // 8. 120Hz Spring-Animated Floating Focal Lens Glass Capsule
    let pills = focal_pills_for_mode(ui);
    if !pills.is_empty() && !ui.recording {
        let pr = lens_pill_rect(lay, pills.len());
        let pad = 7.0 * s;
        let cell_w = (pr.w - pad * 2.0) / pills.len() as f32;
        dl.shadow(pr.x, pr.y, pr.w, pr.h, pr.h * 0.5, 10.0 * s, SHADOW_COL);
        dl.glass_rect(
            pr.x,
            pr.y,
            pr.w,
            pr.h,
            pr.h * 0.5,
            GLASS_BG,
            0.9 * s,
            GLASS_RIM,
        );

        // Smoothly sliding jewel-like active lens indicator ring
        let ind_cx = pr.x + pad + (lens_indicator_pos + 0.5) * cell_w;
        let ind_cy = pr.cy();
        let ind_r = pr.h * 0.40;
        dl.shadow(
            ind_cx - ind_r,
            ind_cy - ind_r,
            ind_r * 2.0,
            ind_r * 2.0,
            ind_r,
            8.0 * s,
            [AMBER[0], AMBER[1], AMBER[2], 0.18],
        );
        dl.glass_circle(
            ind_cx,
            ind_cy,
            ind_r,
            [0.14, 0.12, 0.065, 0.92],
            1.2 * s,
            [AMBER[0], AMBER[1], AMBER[2], 0.82],
        );

        for (i, &fp) in pills.iter().enumerate() {
            let cx = pr.x + pad + (i as f32 + 0.5) * cell_w;
            let active = fp == ui.focal;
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
            dl.text_mono_centered(
                &mut gfx.atlas,
                &lbl,
                cx,
                ind_cy,
                if active { 12.5 * s } else { 11.8 * s },
                if active { AMBER } else { WHITE_MED },
            );
        }
    }

    // Pinch-to-zoom frosted popup pill
    if show_zoom_badge {
        let ztxt = format!("{:.1}x", ui.display_zoom_factor());
        let zw = 70.0 * s;
        let zh = 30.0 * s;
        let zx = (sw - zw) * 0.5;
        let zy = lay.lens_bar.y - zh - 10.0 * s;
        dl.shadow(zx, zy, zw, zh, 15.0 * s, 8.0 * s, SHADOW_COL);
        dl.glass_rect(zx, zy, zw, zh, 15.0 * s, GLASS_BG_SOLID, 0.95 * s, AMBER_RIM);
        dl.text_mono_centered(
            &mut gfx.atlas,
            &ztxt,
            sw * 0.5,
            zy + zh * 0.5,
            13.5 * s,
            AMBER,
        );
    }

    // 9. Pro Mode Precision Ruler Dial + 6-Slot Frosted Parameter Strip
    if ui.mode == CameraMode::Pro {
        dl.shadow(
            lay.pro_dial.x,
            lay.pro_dial.y,
            lay.pro_dial.w,
            lay.pro_dial.h,
            16.0 * s,
            10.0 * s,
            SHADOW_COL,
        );
        dl.glass_rect(
            lay.pro_dial.x,
            lay.pro_dial.y,
            lay.pro_dial.w,
            lay.pro_dial.h,
            16.0 * s,
            GLASS_BG,
            0.9 * s,
            GLASS_RIM,
        );
        let d_cx = lay.pro_dial.cx();
        let tick_y = lay.pro_dial.y + 37.0 * s;
        let half_span = (lay.pro_dial.w * 0.5 - 16.0 * s).max(1.0);
        for t in -15..=15 {
            let dx = t as f32 * 11.5 * s;
            if dx.abs() > half_span {
                continue;
            }
            let edge_fade = (1.0 - (dx.abs() / half_span).powf(2.2)).clamp(0.0, 1.0);
            let major = t % 5 == 0;
            let th = if t == 0 {
                20.0 * s
            } else if major {
                15.0 * s
            } else {
                8.5 * s
            };
            let tw = if t == 0 {
                2.2 * s
            } else if major {
                1.6 * s
            } else {
                1.1 * s
            };
            let col = if t == 0 {
                AMBER
            } else if major {
                [1.0, 1.0, 1.0, 0.85 * edge_fade]
            } else {
                [1.0, 1.0, 1.0, 0.36 * edge_fade]
            };
            dl.rect(
                d_cx + dx - tw * 0.5,
                tick_y - th * 0.5,
                tw,
                th,
                tw * 0.5,
                col,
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
        dl.text_mono_centered(
            &mut gfx.atlas,
            &dial_val,
            d_cx,
            lay.pro_dial.y + 13.5 * s,
            11.8 * s,
            AMBER,
        );

        // 6-slot Pro parameter frosted glass strip
        dl.glass_rect(
            lay.pro_bar.x,
            lay.pro_bar.y,
            lay.pro_bar.w,
            lay.pro_bar.h,
            15.0 * s,
            GLASS_BG,
            0.9 * s,
            GLASS_RIM,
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
            let cell_x = lay.pro_bar.x + i as f32 * cw;
            let cx = cell_x + cw * 0.5;
            if *sel {
                dl.glass_rect(
                    cell_x + 3.0 * s,
                    lay.pro_bar.y + 3.0 * s,
                    cw - 6.0 * s,
                    lay.pro_bar.h - 6.0 * s,
                    12.0 * s,
                    AMBER_SOFT,
                    0.8 * s,
                    AMBER_RIM,
                );
            }
            dl.text_centered(
                &mut gfx.atlas,
                title,
                cx,
                lay.pro_bar.y + 14.0 * s,
                10.0 * s,
                if *sel {
                    [AMBER[0], AMBER[1], AMBER[2], 0.85]
                } else {
                    WHITE_DIM
                },
            );
            dl.text_mono_centered(
                &mut gfx.atlas,
                val,
                cx,
                lay.pro_bar.y + 33.0 * s,
                11.5 * s,
                if *sel { AMBER } else { WHITE },
            );
        }
    }

    // 10. Tactile Edge-Faded Mode Carousel
    if !ui.recording {
        let my = lay.mode_strip.cy();
        let spacing = 84.0 * s;
        for (i, &m) in MODES.iter().enumerate() {
            let dist = i as f32 - mode_scroll;
            let abs_d = dist.abs();
            if abs_d > 2.8 {
                continue;
            }
            let cx = sw * 0.5 + dist * spacing;
            let active = abs_d < 0.35;
            let fade = (1.0 - (abs_d / 2.65).powf(1.6)).clamp(0.0, 1.0);
            let col = if active {
                AMBER
            } else {
                [1.0, 1.0, 1.0, fade * 0.72]
            };
            dl.text_centered(
                &mut gfx.atlas,
                m.label(),
                cx,
                my - 4.0 * s,
                if active { 15.5 * s } else { 14.5 * s },
                col,
            );
        }
        // Smooth horizontal edge-fade scrims (zero hard mid-character clipping!)
        let fade_w = 58.0 * s;
        let edge_a = if full_bleed { 0.85 } else { 1.0 };
        dl.gradient_h(
            0.0,
            lay.mode_strip.y,
            fade_w,
            lay.mode_strip.h,
            0.0,
            [0.0, 0.0, 0.0, edge_a],
            [0.0, 0.0, 0.0, 0.0],
        );
        dl.gradient_h(
            sw - fade_w,
            lay.mode_strip.y,
            fade_w,
            lay.mode_strip.h,
            0.0,
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, edge_a],
        );
        // Signature Hasselblad Amber micro-bar indicator with warm glow
        let bar_w = 18.0 * s;
        let bar_h = 2.8 * s;
        let bar_x = sw * 0.5 - bar_w * 0.5;
        let bar_y = my + 12.5 * s;
        dl.shadow(
            bar_x,
            bar_y,
            bar_w,
            bar_h,
            1.4 * s,
            5.0 * s,
            [AMBER[0], AMBER[1], AMBER[2], 0.45],
        );
        dl.rect(bar_x, bar_y, bar_w, bar_h, 1.4 * s, AMBER);
    }

    // 11. Flagship Bottom Shutter Dock: Gallery Thumb | Dual-Ring Shutter | Glass Flip
    // Left: Rounded-square GPU Gallery Preview Thumbnail
    if !ui.recording {
        let tb = lay.thumb_btn;
        dl.shadow(tb.x, tb.y, tb.w, tb.h, 16.0 * s, 10.0 * s, SHADOW_COL);
        if has_thumb {
            dl.image(
                TEX_THUMB,
                tb.x,
                tb.y,
                tb.w,
                tb.h,
                [0.0, 0.0, 1.0, 1.0],
                16.0 * s,
                [1.0; 4],
                1.2 * s,
                [1.0, 1.0, 1.0, 0.34],
            );
        } else {
            dl.glass_rect(
                tb.x,
                tb.y,
                tb.w,
                tb.h,
                16.0 * s,
                GLASS_BG,
                1.0 * s,
                GLASS_RIM,
            );
            dl.icon(tb.cx(), tb.cy(), 24.0 * s, 13, WHITE_DIM);
        }
    }

    // Center: Precision Dual-Ring Flagship Shutter / Record Button
    let scx = lay.shutter_btn.cx();
    let scy = lay.shutter_btn.cy();
    let outer_r = 40.0 * s;
    dl.shadow(
        scx - outer_r,
        scy - outer_r,
        outer_r * 2.0,
        outer_r * 2.0,
        outer_r,
        12.0 * s,
        [0.0, 0.0, 0.0, 0.52],
    );
    dl.circle_border(
        scx,
        scy,
        outer_r,
        [0.05, 0.05, 0.07, 0.44],
        3.2 * s,
        [1.0, 1.0, 1.0, 0.96],
    );

    let is_vid = ui.is_video_shutter();
    let inner_col = if is_vid || rec_morph > 0.05 {
        CRIMSON
    } else if ui.mode == CameraMode::Pro {
        AMBER
    } else {
        [0.98, 0.98, 0.99, 1.0]
    };
    let base_r = 32.0 * s * shutter_scale;
    let half_sz = base_r * (1.0 - 0.43 * rec_morph);
    let corner_r = half_sz * (1.0 - 0.68 * rec_morph);
    dl.rect(
        scx - half_sz,
        scy - half_sz,
        half_sz * 2.0,
        half_sz * 2.0,
        corner_r,
        inner_col,
    );

    // Right: Jewel-Like Frosted Glass Camera Flip (or Video Snapshot while recording)
    let fb = lay.flip_btn;
    let fr = fb.w * 0.5;
    dl.shadow(fb.x, fb.y, fb.w, fb.h, fr, 10.0 * s, SHADOW_COL);
    dl.glass_circle(
        fb.cx(),
        fb.cy(),
        fr,
        [0.11, 0.115, 0.135, 0.76],
        1.0 * s,
        [1.0, 1.0, 1.0, 0.22],
    );
    if ui.recording {
        dl.circle_border(fb.cx(), fb.cy(), 15.0 * s, [0.0; 4], 1.8 * s, WHITE);
        dl.circle(fb.cx(), fb.cy(), 11.0 * s, WHITE);
    } else {
        dl.icon(fb.cx(), fb.cy(), 24.0 * s, 2, WHITE);
    }

    // 12. Countdown Overlay, Shutter Flash & Non-Colliding Frosted Toast
    if let Some(n) = countdown {
        dl.circle(lay.vf.cx(), lay.vf.cy(), 58.0 * s, [0.0, 0.0, 0.0, 0.42]);
        dl.text_mono_centered(
            &mut gfx.atlas,
            &n.to_string(),
            lay.vf.cx(),
            lay.vf.cy(),
            80.0 * s,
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
        let tw = gfx.atlas.measure_width(msg, 13.0 * s) + 30.0 * s;
        let th = 34.0 * s;
        let tx = (sw - tw) * 0.5;
        // Sit safely below top bar / expanded HUD / viewfinder telemetry pill without colliding
        let ty = if ui.show_debug_hud {
            lay.top_bar.y + lay.top_bar.h + 74.0 * s
        } else {
            (lay.vf.y + 44.0 * s).max(lay.top_bar.y + lay.top_bar.h + 44.0 * s)
        };
        dl.shadow(tx, ty, tw, th, 17.0 * s, 10.0 * s, SHADOW_COL);
        dl.glass_rect(
            tx,
            ty,
            tw,
            th,
            17.0 * s,
            GLASS_BG_SOLID,
            0.9 * s,
            GLASS_RIM,
        );
        dl.text_centered(
            &mut gfx.atlas,
            msg,
            sw * 0.5,
            ty + th * 0.5,
            13.0 * s,
            WHITE,
        );
    }
}

fn draw_top_badge(
    dl: &mut DrawList,
    gfx: &mut VulkanUiRenderer,
    cx: f32,
    cy: f32,
    label: &str,
    active: bool,
    s: f32,
) {
    let tw = gfx.atlas.measure_width_mono(label, 11.5 * s);
    if active {
        let pw = (tw + 18.0 * s).max(44.0 * s);
        let ph = 26.0 * s;
        dl.glass_rect(
            cx - pw * 0.5,
            cy - ph * 0.5,
            pw,
            ph,
            ph * 0.5,
            AMBER_SOFT,
            0.85 * s,
            AMBER_RIM,
        );
    }
    dl.text_mono_centered(
        &mut gfx.atlas,
        label,
        cx,
        cy,
        11.5 * s,
        if active { AMBER } else { WHITE_MED },
    );
}
