//! Wayland / GTK4 1:1 Realme UI 4.0 (`OplusCamera`) frontend for `com.opluscam.linux`.
//!
//! Key architectural guarantees:
//! - True mode-differentiated viewfinder geometry: Photo-family defaults to boxed
//!   `4:3` (switchable to `1:1` / `16:9` / `Full`), whereas Video/Timelapse use
//!   tall `16:9` full-bleed with translucent scrims and Movie uses `21:9`.
//! - Crisp custom monochrome/yellow SVG vector icons (`icons.rs`) — zero Unicode emojis.
//! - Fixed `46x46` Cairo circular thumbnail (`SquareThumb`) that physically cannot
//!   inflate or crush the shutter row, and custom `76x76` Realme double-ring/red shutter.
//! - Zero re-entrant `RefCell` borrows (strictly scoped reads before any mutation/UI call).
//! - Direct Vulkan GPU NV12 video path (`process_nv12_exact`) for 1080p60 / 4K30 / 4K60.
//! - Built-in `--ui-snapshot <dir>` self-audit rendering all key views to PNG.

use crate::gallery::GalleryOverlay;
use crate::icons::{
    draw_circular_thumb, draw_realme_shutter, make_svg_image, set_svg_image, svg_ai,
    svg_chevron_more, svg_eis_steady, svg_filter_rings, svg_flash_auto, svg_flash_off,
    svg_flash_on, svg_flash_torch, svg_flip_camera, svg_hdr, svg_histogram, svg_more_mode,
    svg_peaking, svg_raw_badge, svg_ring_light, svg_video_snap, ShutterVisual, SquareThumb,
};
use crate::live::PreviewIspEngine;
use crate::overlay_draw::{draw_hud_overlay, HudOverlayState};
use crate::sensor_level::AttitudeMonitor;
use crate::state::CameraUiState;
use crate::viewfinder::{DmabufFrameDesc, ViewfinderTransport};
use cam_backend::{
    CameraBackend, CaptureControls, EisTransform, GyroEisController, GyroEisFilter,
    MockReplayBackend, MockSceneConfig, OisMode, QrtrOisController, StreamFormat, V4l2McBackend,
};
use cam_core::{
    AeState, AspectRatio, AwbController, CameraMode, CameraProfile, CameraRole, ColorFilter,
    DeviceProfile, FlashMode, FocalPreset, FrameStats, GridStyle, HybridAfController,
    HybridAfPhase, PhotoStyle, RawFrame, SensorCalibration, StillFormat, StreamIntent, VideoCodec,
    VideoProfile,
};
use cam_isp::{IspConfig, LensShadingGrid, DRM_FORMAT_ABGR8888, DRM_FORMAT_MOD_LINEAR};
use cam_photo::capture::{
    compute_still_output_dims, encode_rgba8_to_jpeg, inject_full_exif, ExifExtra,
};
use cam_photo::{CaptureRequest, StillCapturePipeline};
use cam_video::{LiveVideoOptions, LiveVideoRecorder};
use gtk4::gdk;
use gtk4::gio;
use gtk4::glib;
use gtk4::graphene;
use gtk4::gsk;
use gtk4::prelude::*;
use libadwaita as adw;
use libadwaita::prelude::AdwApplicationWindowExt;
use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::fs;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const UI_CSS: &str = include_str!("ui_style.css");

/// Builds a GTK4 `gdk::Texture` from either an exported linear DMA-BUF fd
/// (zero-copy `GdkDmabufTextureBuilder`) or RGBA8 CPU fallback (`GdkMemoryTexture`).
pub fn build_viewfinder_texture(
    transport: &mut ViewfinderTransport,
    dmabuf: Option<&DmabufFrameDesc>,
    rgba8_fallback: &[u8],
    width: u32,
    height: u32,
) -> gdk::Texture {
    if let Some(tex) =
        try_build_viewfinder_texture(transport, dmabuf, rgba8_fallback, width, height)
    {
        return tex;
    }
    let empty = glib::Bytes::from_owned(vec![0u8; (width * height * 4) as usize]);
    gdk::MemoryTexture::new(
        width as i32,
        height as i32,
        gdk::MemoryFormat::R8g8b8a8,
        &empty,
        (width * 4) as usize,
    )
    .upcast()
}

fn build_cpu_memory_texture(rgba8: &[u8], width: u32, height: u32) -> Option<gdk::Texture> {
    if rgba8.len() < (width as usize) * (height as usize) * 4 {
        return None;
    }
    let bytes = glib::Bytes::from(rgba8);
    Some(
        gdk::MemoryTexture::new(
            width as i32,
            height as i32,
            gdk::MemoryFormat::R8g8b8a8,
            &bytes,
            (width * 4) as usize,
        )
        .upcast(),
    )
}

#[cfg(unix)]
fn build_dmabuf_texture_from_owned_fd(
    transport: &mut ViewfinderTransport,
    desc: &DmabufFrameDesc,
    owned_fd: std::os::fd::OwnedFd,
) -> Option<gdk::Texture> {
    use std::os::fd::AsRawFd;

    let display = gdk::Display::default()?;
    let builder = gdk::DmabufTextureBuilder::new();
    builder.set_display(&display);
    builder.set_width(desc.width);
    builder.set_height(desc.height);
    builder.set_fourcc(desc.drm_fourcc);
    builder.set_modifier(desc.drm_modifier);
    builder.set_n_planes(1);
    builder.set_fd(0, owned_fd.as_raw_fd());
    builder.set_stride(0, desc.stride);
    builder.set_offset(0, desc.offset);
    // CRITICAL: GTK4 `gdk_dmabuf_texture_builder_build()` does NOT dup() plane fds.
    // The caller must keep the DMA-BUF fd open for the ENTIRE lifetime of the returned
    // `GdkTexture` (until GSK Vulkan / Wayland finishes sampling it), closing it only
    // when GTK invokes the release callback on texture finalization.
    match unsafe { builder.build_with_release_func(move || drop(owned_fd)) } {
        Ok(tex) => Some(tex),
        Err(e) => {
            eprintln!(
                "opluscam: GdkDmabufTextureBuilder failed ({e}), falling back to CPU texture"
            );
            transport.fallback_to_cpu();
            None
        }
    }
}

fn try_build_viewfinder_texture(
    transport: &mut ViewfinderTransport,
    dmabuf: Option<&DmabufFrameDesc>,
    rgba8_fallback: &[u8],
    width: u32,
    height: u32,
) -> Option<gdk::Texture> {
    #[cfg(unix)]
    if let (ViewfinderTransport::DmabufZeroCopy { .. }, Some(desc)) = (*transport, dmabuf) {
        use std::os::fd::BorrowedFd;
        match unsafe { BorrowedFd::borrow_raw(desc.fd) }.try_clone_to_owned() {
            Ok(owned_fd) => {
                if let Some(tex) = build_dmabuf_texture_from_owned_fd(transport, desc, owned_fd) {
                    return Some(tex);
                }
            }
            Err(e) => {
                eprintln!("opluscam: dup dmabuf fd failed ({e}), falling back to CPU texture");
                transport.fallback_to_cpu();
            }
        }
    }
    #[cfg(not(unix))]
    let _ = (transport, dmabuf);

    build_cpu_memory_texture(rgba8_fallback, width, height)
}

#[cfg(unix)]
fn try_build_viewfinder_texture_owned(
    transport: &mut ViewfinderTransport,
    dmabuf: Option<OwnedDmabufFrame>,
    rgba8_fallback: &[u8],
    width: u32,
    height: u32,
) -> Option<gdk::Texture> {
    if let (ViewfinderTransport::DmabufZeroCopy { .. }, Some(owned)) = (*transport, dmabuf) {
        let desc = owned.as_desc();
        if let Some(tex) = build_dmabuf_texture_from_owned_fd(transport, &desc, owned.fd) {
            return Some(tex);
        }
    }
    build_cpu_memory_texture(rgba8_fallback, width, height)
}

// ============================================================================
// Worker <-> UI Message Types
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ActiveDrawer {
    None,
    VideoSpec,
    Filters,
    TopMore,
    MoreModes,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProParam {
    Iso,
    Shutter,
    Ev,
    Wb,
    Focus,
}

enum WorkerCommand {
    SyncState(Box<CameraUiState>),
    TapFocus { x: f32, y: f32 },
    CaptureStill,
    ToggleRecording { rotation_deg: u32 },
    VideoSnapshot,
    Shutdown,
}

#[cfg(unix)]
struct OwnedDmabufFrame {
    fd: std::os::fd::OwnedFd,
    width: u32,
    height: u32,
    stride: u32,
}

#[cfg(unix)]
impl OwnedDmabufFrame {
    fn as_desc(&self) -> DmabufFrameDesc {
        use std::os::fd::AsRawFd;
        DmabufFrameDesc {
            fd: self.fd.as_raw_fd(),
            width: self.width,
            height: self.height,
            stride: self.stride,
            offset: 0,
            drm_fourcc: DRM_FORMAT_ABGR8888,
            drm_modifier: DRM_FORMAT_MOD_LINEAR,
        }
    }
}

struct LiveFrame {
    width: u32,
    height: u32,
    rgba8: Vec<u8>,
    #[cfg(unix)]
    dmabuf: Option<OwnedDmabufFrame>,
    histogram: [u32; 256],
    hud: String,
    recording: bool,
    rec_elapsed_secs: u64,
    iso: u32,
    exposure_us: u64,
    focus_pos: Option<u32>,
    af_locked: bool,
}

enum WorkerEvent {
    Toast(String),
    RecordingState(bool),
    MediaSaved(PathBuf, Option<SquareThumb>),
    SwitchingLens(bool),
}

// ============================================================================
// Media Directory & Helpers
// ============================================================================

fn media_dir() -> PathBuf {
    let base = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp"));
    let dir = base.join("Pictures").join("OplusCam");
    let _ = fs::create_dir_all(&dir);
    dir
}

fn timestamp_stem(prefix: &str) -> String {
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    format!("{prefix}_{}_{:03}", dur.as_secs(), dur.subsec_millis())
}

fn list_saved_photos() -> Vec<PathBuf> {
    let dir = media_dir();
    let mut files: Vec<PathBuf> = fs::read_dir(&dir)
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.extension()
                .and_then(|s| s.to_str())
                .map(|s| matches!(s.to_ascii_lowercase().as_str(), "jpg" | "jpeg" | "png"))
                .unwrap_or(false)
        })
        .collect();
    files.sort_by(|a, b| {
        let ma = fs::metadata(a).and_then(|m| m.modified()).ok();
        let mb = fs::metadata(b).and_then(|m| m.modified()).ok();
        mb.cmp(&ma)
    });
    files
}

/// Stock RMX3301 Pro-mode ISO 1/3-EV discrete steps (`100..=6400`, matching 64x sensor gain).
const PRO_ISO_STEPS: &[u32] = &[
    100, 125, 160, 200, 250, 320, 400, 500, 640, 800, 1000, 1250, 1600, 2000, 2500, 3200, 4000,
    5000, 6400,
];

/// Stock RMX3301 Pro-mode shutter stops (`1/8000s ..= 32s`, in microseconds).
const PRO_SHUTTER_US_STEPS: &[u64] = &[
    125, 156, 200, 250, 313, 400, 500, 625, 800, 1_000, 1_250, 1_563, 2_000, 2_500, 3_125, 4_000,
    5_000, 6_250, 8_000, 10_000, 12_500, 16_667, 20_000, 25_000, 33_333, 40_000, 50_000, 66_667,
    100_000, 125_000, 166_667, 200_000, 250_000, 333_333, 500_000, 800_000, 1_000_000, 1_300_000,
    1_600_000, 2_000_000, 2_500_000, 3_200_000, 4_000_000, 5_000_000, 6_000_000, 8_000_000,
    10_000_000, 13_000_000, 15_000_000, 20_000_000, 25_000_000, 30_000_000, 32_000_000,
];

fn nearest_u32_step_index(steps: &[u32], val: u32) -> usize {
    steps
        .iter()
        .enumerate()
        .min_by_key(|(_, &s)| s.abs_diff(val))
        .map_or(0, |(i, _)| i)
}

fn nearest_u64_step_index(steps: &[u64], val: u64) -> usize {
    steps
        .iter()
        .enumerate()
        .min_by_key(|(_, &s)| s.abs_diff(val))
        .map_or(0, |(i, _)| i)
}

fn format_shutter_speed(us: u64) -> String {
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

fn make_pro_btn(title: &str, val: &str) -> gtk4::Button {
    let lbl = gtk4::Label::new(None);
    lbl.set_justify(gtk4::Justification::Center);
    lbl.set_halign(gtk4::Align::Center);
    lbl.set_valign(gtk4::Align::Center);
    lbl.set_use_markup(true);
    lbl.set_markup(&format!(
        "<span size=\"x-small\" alpha=\"65%\">{title}</span>\n<b>{val}</b>"
    ));
    let btn = gtk4::Button::new();
    btn.add_css_class("pro-param-btn");
    btn.set_child(Some(&lbl));
    btn
}

fn set_pro_btn_text(btn: &gtk4::Button, title: &str, val: &str) {
    if let Some(lbl) = btn.child().and_then(|c| c.downcast::<gtk4::Label>().ok()) {
        lbl.set_markup(&format!(
            "<span size=\"x-small\" alpha=\"65%\">{title}</span>\n<b>{val}</b>"
        ));
    }
}

/// Computes exact RMX3301 stock upright viewfinder dimensions (4-pixel width
/// aligned for 16-byte RGBA8, NEVER 4K on the viewfinder):
/// - Photo / Portrait / Night / Pro (4:3): `1080x1440` (`specific_preview_ratio_size.standard`).
/// - Video 1080P30/60 & 4K30/60 (16:9): `1080x1920` (`support_default_preview_sizes = 1920x1080`).
/// - 1:1 / Full / 21:9: `1200x1200` / `1080x2412` / `1080x2520`.
pub(crate) fn preview_dims_for_mode(
    aspect: AspectRatio,
    _is_video: bool,
    _target_fps: u32,
    is_vulkan: bool,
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
    match aspect {
        AspectRatio::Ratio4x3 => (1080, 1440),
        AspectRatio::Ratio1x1 => (1200, 1200),
        AspectRatio::Ratio16x9 => (1080, 1920),
        AspectRatio::Ratio21x9 => (1080, 2520),
        AspectRatio::Full => (1080, 2412),
    }
}

/// 35mm-equivalent focal length for each Realme GT2 Pro camera role, used for
/// dynamic per-lens EIS FOV scaling.
fn equiv_35mm_for_role(role: CameraRole) -> f32 {
    match role {
        CameraRole::RearUltrawide => 15.0,
        CameraRole::RearMain => 24.0,
        CameraRole::RearMicroscope => 20.0,
        CameraRole::RearTelephoto => 50.0,
        CameraRole::Front => 25.0,
    }
}

/// Maps portrait screen-aligned gyro EIS UV shift `(du, dv)` into landscape sensor
/// UV coordinates according to the sensor's upright clockwise rotation angle.
pub(crate) fn map_portrait_eis_to_sensor_uv(du: f32, dv: f32, rotation_cw: u32) -> (f32, f32) {
    match rotation_cw % 360 {
        90 => (dv, -du),
        180 => (-du, -dv),
        270 => (-dv, du),
        _ => (du, dv),
    }
}

/// Primary Ferrari/Denial Mobile hardware gyroscope EIS bridge over System D-Bus
/// (`org.steinerd` `/org/steinerd` `org.steinerd.Sensors1`: `Claim("gyro")` /
/// `Release("gyro")` + `PropertiesChanged` on `RotationRate` `(ddd)` in rad/s).
/// Auto-releases on close or when switching to Photo mode (zero idle SLPI power).
struct SteinerGyroEis {
    proxy: gio::DBusProxy,
    claimed: Cell<bool>,
    active: Arc<AtomicBool>,
    filter: Arc<Mutex<GyroEisFilter>>,
}

impl SteinerGyroEis {
    fn try_connect(filter: Arc<Mutex<GyroEisFilter>>) -> Option<Self> {
        let proxy = gio::DBusProxy::for_bus_sync(
            gio::BusType::System,
            gio::DBusProxyFlags::NONE,
            None,
            "org.steinerd",
            "/org/steinerd",
            "org.steinerd.Sensors1",
            gio::Cancellable::NONE,
        )
        .ok()?;
        let has_gyro = proxy
            .cached_property("HasGyro")
            .and_then(|v| v.get::<bool>())
            .unwrap_or(false);
        if !has_gyro {
            return None;
        }
        let active = Arc::new(AtomicBool::new(false));
        let last_ts = RefCell::new(None::<Instant>);
        let active_cb = Arc::clone(&active);
        let filter_cb = Arc::clone(&filter);
        proxy.connect_local("g-properties-changed", false, move |args| {
            if !active_cb.load(Ordering::Relaxed) {
                *last_ts.borrow_mut() = None;
                return None;
            }
            let changed = args.get(1).and_then(|v| v.get::<glib::Variant>().ok())?;
            let dict = glib::VariantDict::new(Some(&changed));
            if let Ok(Some((wx, wy, wz))) = dict.lookup::<(f64, f64, f64)>("RotationRate") {
                let now = Instant::now();
                let dt = {
                    let mut prev = last_ts.borrow_mut();
                    let d = prev
                        .map(|t| now.duration_since(t).as_secs_f32())
                        .unwrap_or(0.038);
                    *prev = Some(now);
                    d
                };
                if let Ok(mut f) = filter_cb.lock() {
                    let _ = f.update_3dof_at(wx as f32, wy as f32, wz as f32, dt, now);
                }
            }
            None
        });
        Some(Self {
            proxy,
            claimed: Cell::new(false),
            active,
            filter,
        })
    }

    fn set_active(&self, enable: bool) {
        if self.claimed.get() == enable {
            return;
        }
        self.claimed.set(enable);
        self.active.store(enable, Ordering::Relaxed);
        if enable {
            if let Ok(mut f) = self.filter.lock() {
                f.reset();
            }
            self.proxy.call(
                "Claim",
                Some(&("gyro",).to_variant()),
                gio::DBusCallFlags::NONE,
                1000,
                gio::Cancellable::NONE,
                |_| {},
            );
        } else {
            self.proxy.call(
                "Release",
                Some(&("gyro",).to_variant()),
                gio::DBusCallFlags::NONE,
                1000,
                gio::Cancellable::NONE,
                |_| {},
            );
            if let Ok(mut f) = self.filter.lock() {
                f.reset();
            }
        }
    }
}

impl Drop for SteinerGyroEis {
    fn drop(&mut self) {
        self.set_active(false);
    }
}

/// Non-blocking fail-silent haptic feedback client over Denial's `org.hapticd`
/// system D-Bus service (`/org/hapticd/Haptics`, `org.hapticd.Haptics1`).
struct HapticFeedback {
    proxy: gio::DBusProxy,
}

impl HapticFeedback {
    fn try_connect() -> Option<Self> {
        let proxy = gio::DBusProxy::for_bus_sync(
            gio::BusType::System,
            gio::DBusProxyFlags::DO_NOT_LOAD_PROPERTIES
                | gio::DBusProxyFlags::DO_NOT_CONNECT_SIGNALS,
            None,
            "org.hapticd",
            "/org/hapticd/Haptics",
            "org.hapticd.Haptics1",
            gio::Cancellable::NONE,
        )
        .ok()?;
        Some(Self { proxy })
    }

    fn play_pattern(&self, pattern: &[(u32, f64)]) {
        let pat: Vec<(u32, f64)> = pattern.to_vec();
        let args = ("", pat).to_variant();
        self.proxy.call(
            "PlayPattern",
            Some(&args),
            gio::DBusCallFlags::NONE,
            150,
            gio::Cancellable::NONE,
            |_| {},
        );
    }

    fn shutter_click(&self) {
        self.play_pattern(&[(16, 0.55)]);
    }

    fn video_toggle(&self, starting: bool) {
        if starting {
            self.play_pattern(&[(18, 0.65)]);
        } else {
            self.play_pattern(&[(14, 0.48), (32, 0.0), (14, 0.36)]);
        }
    }
}

/// Bounded Zero-Shutter-Lag (ZSL) RAW10 ring buffer holding the last few preview
/// frames with sharpness & timestamp metadata. Recycles backing `Vec<u8>` buffers
/// to prevent per-frame heap churn during live Photo/Portrait/Night preview.
const ZSL_RING_CAPACITY: usize = 6;
const ZSL_MAX_AGE: Duration = Duration::from_millis(950);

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

    /// Reclaims the oldest buffer when the ring is full so the caller can reuse its
    /// heap allocation without allocating a fresh 15 MiB vector on every preview frame.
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

    /// Consumes up to `count` freshest valid frames matching `(exp_w, exp_h)` and
    /// orders them by OIS Lucky-Frame score (`sharpness / (1 + 0.18 * gyro_dps)`)
    /// so index `0` is both crisp and minimally shaken.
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
            // Keep the newest `count` frames, then sort by OIS Lucky-Frame score.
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

/// Asynchronous background still-capture job processed on a dedicated Vulkan Compute
/// thread so shutter taps never stall the 60fps live viewfinder.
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
                    let thumb = SquareThumb::from_rgba(&rgba8, out_w, out_h, 128);
                    match encode_rgba8_to_jpeg(&rgba8, out_w, out_h, 95) {
                        Ok(jpg_raw) => {
                            let jpg = inject_full_exif(
                                &jpg_raw,
                                &device_name,
                                &cam,
                                exp_us,
                                iso,
                                &exif_extra,
                            );
                            let p = out_dir.join(format!("{stem}.jpg"));
                            if fs::write(&p, &jpg).is_ok() {
                                let tag = match mode {
                                    CameraMode::Night => {
                                        format!("夜景 {merged_n}帧HDR+ 已保存")
                                    }
                                    CameraMode::HiRes => format!("{hires_tag} 超清已保存"),
                                    _ if merged_n > 1 => {
                                        format!("HDR+ {merged_n}帧融合已保存")
                                    }
                                    _ => "已保存".into(),
                                };
                                let _ = event_tx.send(WorkerEvent::MediaSaved(p, thumb));
                                let _ = event_tx.send(WorkerEvent::Toast(tag));
                            } else {
                                let _ = event_tx.send(WorkerEvent::Toast("保存照片失败".into()));
                            }
                        }
                        Err(e) => {
                            let _ = event_tx.send(WorkerEvent::Toast(format!("编码照片失败: {e}")));
                        }
                    }
                    return;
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
                    .and_then(|(w, h, rgba)| SquareThumb::from_rgba(rgba, *w, *h, 128));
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

/// Active live video recording backend ordered by zero-copy hardware efficiency:
/// 1. Native Linux V4L2 M2M `V4L2_MEMORY_DMABUF` directly from Vulkan NV12 ring -> Iris VPU20
/// 2. Native Linux V4L2 M2M `V4L2_MEMORY_MMAP` direct -> Iris VPU20 (zero raw-NV12 pipe)
/// 3. Portable `ffmpeg` subprocess fallback (`hevc_v4l2m2m` / `h264_v4l2m2m` / `libx264`)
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

// ============================================================================
// Camera Worker Thread (Dual Photo / Video Pipelines + Async Computational HDR)
// ============================================================================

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
    rec_first_thumb: Option<SquareThumb>,
    rec_started_at: Option<Instant>,
    last_timelapse_push: Option<Instant>,
    pending_video_snap: bool,
    eis_offset: (f32, f32),
    eis_roll_rad: f32,
    ois: QrtrOisController,
    zsl_ring: ZslRingBuffer,
    still_worker: AsyncStillWorker,
    hdr_preview_strength: f32,
    last_clipped_fraction: f32,
    last_p96_luma: f32,
    fps_counter: u32,
    fps_tick: Instant,
    measured_fps: f32,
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
        // Engage native SLPI AK7322C 2 kHz hardware OIS closed-loop whenever RearMain (IMX766)
        // is active, switching dynamically between Still (Photo/Night) and Movie (Video) profiles.
        self.ois.set_mode(if self.state.is_video_shutter() {
            OisMode::Movie
        } else {
            OisMode::Still
        });
        self.ois.set_enabled(role == CameraRole::RearMain);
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
        let micro_torch =
            self.state.mode == CameraMode::Microscope && self.state.microscope_torch_ratio > 0.01;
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

        // Video EIS applies an authentic 1.12x stabilization crop margin + live offset,
        // visually and optically distinguishing Video pipeline framing from Photo pipeline.
        let eis_active = is_video_pipe && self.state.eis_enabled && !is_front;
        let eis_zoom = if eis_active { 1.12 } else { 1.0 };
        let ois_locked =
            self.active_role == CameraRole::RearMain && self.ois.telemetry().servo_locked;
        let eis_offset = if eis_active {
            // When hardware AK7322C OIS is actively stabilizing pitch/yaw mechanically,
            // attenuate software translational EIS slightly to avoid double-compensation.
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
            mirror_x: is_front && self.state.mirror_front,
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

    /// Captures a still photo asynchronously via `AsyncStillWorker` (dedicated
    /// Adreno 730 Vulkan Compute thread + 6-level Mertens Exposure Fusion) so the
    /// live viewfinder never stalls on shutter press and supports rapid-fire queueing.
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
            && (self.last_clipped_fraction > 0.005 || self.last_p96_luma > 0.72);

        let mut frames = Vec::new();
        let mut ref_index = 0usize;
        let mut best_shake = f32::MAX;

        if mode == CameraMode::Night && !is_manual {
            // Night Mode: seed up to 2 exposure-matched sharp ZSL frames, then capture
            // fresh OIS-stabilized frames to reach 6 base frames + 2 short -2 EV highlight
            // rescue brackets (8 frames total -> 6x variance reduction on Adreno 730 GPU).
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
            // Google HDR+ / OPLUS HyperHDR Zero-Shutter-Lag: pull 4-6 sharpest & steadiest
            // base frames straight from the ZSL ring (more frames at high ISO for clean
            // shadows), and append a -2 EV highlight-rescue bracket when highlights clip.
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
            // Single-frame HiRes/Pro or 3-frame ZSL multi-frame denoised capture.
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
        } else if self.ae.analogue_gain >= 8.0 {
            0.78
        } else {
            0.68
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
            exif_extra: ExifExtra {
                pixel_width: 0,
                pixel_height: 0,
                ev_bias: self.state.pro.ev_bias,
                digital_zoom: self.state.display_zoom_factor(),
                manual_exposure: is_manual,
                manual_wb: self.state.pro.wb_kelvin.is_some(),
                flash_fired: matches!(self.state.flash, FlashMode::On | FlashMode::Torch),
            },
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
            let saved_path = self.rec_output_path.take();
            let first_thumb = self.rec_first_thumb.take();
            self.rec_started_at = None;
            self.last_timelapse_push = None;
            let _ = event_tx.send(WorkerEvent::RecordingState(false));
            let finish_res = rec.finish();
            isp.release_nv12_dmabuf_pool();
            match finish_res {
                Ok(sum) => {
                    let mb = sum.bytes_on_disk as f64 / (1024.0 * 1024.0);
                    let aud_tag = if sum.audio_recorded {
                        "有声"
                    } else {
                        "静音"
                    };
                    if let Some(p) = saved_path {
                        let _ = event_tx.send(WorkerEvent::MediaSaved(p, first_thumb));
                    }
                    let _ = event_tx.send(WorkerEvent::Toast(format!(
                        "录像已保存 ({:.1} MB · {}帧 · {})",
                        mb, sum.frames_written, aud_tag
                    )));
                }
                Err(e) => {
                    let _ = event_tx.send(WorkerEvent::Toast(format!("停止录像异常: {e}")));
                }
            }
            return;
        }

        let vp = if self.state.mode == CameraMode::Microscope {
            VideoProfile::hd_720_30(self.state.video_profile.codec)
        } else if self.state.mode == CameraMode::Timelapse {
            VideoProfile::fhd_1080_30(self.state.video_profile.codec)
        } else {
            self.state.video_profile
        };

        let prefix = match self.state.mode {
            CameraMode::Timelapse => "TLAPSE",
            CameraMode::Movie => "MOVIE",
            CameraMode::Microscope => "MICRO",
            _ => "VID",
        };
        let path = media_dir().join(format!("{}.mp4", timestamp_stem(prefix)));
        let opts = LiveVideoOptions {
            width: vp.width,
            height: vp.height,
            fps: vp.fps,
            bitrate_bps: vp.bitrate_bps,
            codec: vp.codec,
            with_audio: self.state.audio_enabled && self.state.mode != CameraMode::Timelapse,
            rotation_deg,
        };

        // 1. Prefer zero-copy Vulkan DMA-BUF -> Iris VPU20 (/dev/video1) V4L2 M2M encoder.
        let mut started: Option<ActiveRecorder> = None;
        #[cfg(target_os = "linux")]
        if isp.supports_nv12_dmabuf() {
            if let Ok(enc) = cam_video::V4l2M2mEncoder::open(&path, &opts, true) {
                let g = enc.geometry();
                match isp.prepare_nv12_dmabuf_pool(
                    g.visible_width,
                    g.visible_height,
                    g.stride_bytes,
                    g.aligned_height,
                    g.slot_count,
                ) {
                    Ok(dmabuf_fds) => {
                        started = Some(ActiveRecorder::V4l2Dmabuf {
                            encoder: enc,
                            dmabuf_fds,
                            started_at: Instant::now(),
                        });
                    }
                    Err(e) => {
                        eprintln!(
                            "opluscam: Vulkan DMA-BUF NV12 pool unavailable ({e}), falling back"
                        );
                        drop(enc);
                    }
                }
            }
        }
        // 2. Fallback: native V4L2 M2M MMAP encoder (eliminates raw-NV12 ffmpeg pipe).
        #[cfg(target_os = "linux")]
        if started.is_none() {
            if let Ok(enc) = cam_video::V4l2M2mEncoder::open(&path, &opts, false) {
                started = Some(ActiveRecorder::V4l2Mmap {
                    encoder: enc,
                    started_at: Instant::now(),
                });
            }
        }
        // 3. Portable fallback: ffmpeg subprocess (`hevc_v4l2m2m` / `h264_v4l2m2m` / `libx264`).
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

#[allow(clippy::too_many_arguments)]
fn spawn_camera_worker(
    profile: DeviceProfile,
    initial_state: CameraUiState,
    cmd_rx: mpsc::Receiver<WorkerCommand>,
    event_tx: mpsc::Sender<WorkerEvent>,
    latest_frame: Arc<Mutex<Option<LiveFrame>>>,
    use_dmabuf_vf: Arc<AtomicBool>,
    steiner_eis_filter: Arc<Mutex<GyroEisFilter>>,
    eis_wanted: Arc<AtomicBool>,
    has_steiner_gyro: bool,
) -> JoinHandle<()> {
    thread::spawn(move || {
        let iio_gyro = if has_steiner_gyro {
            None
        } else {
            Some(GyroEisController::spawn())
        };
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
                width: 4080,
                height: 3060,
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
                        let entered_macro =
                            new_st.mode == CameraMode::Macro && rt.state.mode != CameraMode::Macro;
                        let mode_changed = new_st.is_video_shutter() != rt.state.is_video_shutter()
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
                        if let Some(af) = &mut rt.af {
                            rt.focus_pos = Some(if rt.state.mode == CameraMode::Macro {
                                af.trigger_macro()
                            } else {
                                af.trigger()
                            });
                            rt.apply_controls();
                        }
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
                    thread::sleep(Duration::from_millis(20));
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
            let video_target_fps = if is_video_pipe {
                rt.state.video_profile.fps.max(rt.active_stream_fmt.fps)
            } else {
                30
            };
            let (pw, ph) = if is_video_pipe
                && rt.state.video_profile.height <= 720
                && aspect == AspectRatio::Ratio16x9
                && is_vulkan_isp
            {
                (720, 1280)
            } else {
                preview_dims_for_mode(aspect, is_video_pipe, video_target_fps, is_vulkan_isp)
            };

            // Live 3-DOF Hardware Gyroscope EIS (STRICTLY Video mode with eis_enabled && !front)
            // with dynamic per-lens / per-zoom FOV scaling and frame-timestamp interpolation.
            let eis_active =
                is_video_pipe && rt.state.eis_enabled && rt.active_role != CameraRole::Front;
            eis_wanted.store(eis_active, Ordering::Relaxed);
            if let Some(iio) = &iio_gyro {
                iio.set_active(eis_active);
            }
            if eis_active {
                let equiv_mm = equiv_35mm_for_role(rt.active_role);
                let dzoom = rt.state.effective_digital_zoom();
                let aspect_wh = pw as f32 / ph.max(1) as f32;
                let tf: EisTransform = if has_steiner_gyro {
                    steiner_eis_filter
                        .lock()
                        .map(|mut f| {
                            f.set_fov_for_lens(equiv_mm, dzoom, aspect_wh);
                            f.sample_at(frame_ts)
                        })
                        .unwrap_or_default()
                } else if let Some(iio) = iio_gyro.as_ref() {
                    iio.set_fov_for_lens(equiv_mm, dzoom, aspect_wh);
                    iio.current_transform()
                } else {
                    EisTransform::default()
                };
                rt.eis_offset = map_portrait_eis_to_sensor_uv(tf.offset_u, tf.offset_v, cam_rot);
                rt.eis_roll_rad = tf.roll_rad;
            } else {
                rt.eis_offset = (0.0, 0.0);
                rt.eis_roll_rad = 0.0;
            };

            let mut cfg = rt.build_isp_config(cam_rot, false);
            let skip_stats =
                is_video_pipe && rt.active_stream_fmt.fps >= 45 && (frame_idx & 1) == 1;
            cfg.skip_stats = skip_stats;
            frame_idx = frame_idx.wrapping_add(1);

            let should_push_video = if rt.recorder.is_some() {
                if rt.state.mode == CameraMode::Timelapse {
                    let iv = Duration::from_millis(rt.state.timelapse_interval_ms.max(250));
                    match rt.last_timelapse_push {
                        None => true,
                        Some(prev) => prev.elapsed() >= iv,
                    }
                } else {
                    true
                }
            } else {
                false
            };

            let t0 = Instant::now();
            let mut rec_push_err: Option<cam_video::VideoError> = None;
            let mut rec_pushed = false;
            let need_cpu_rgba =
                rt.recorder.is_some() && (rt.pending_video_snap || rt.rec_first_thumb.is_none());
            #[cfg(unix)]
            let mut dmabuf_out: Option<OwnedDmabufFrame> = None;

            // Zero-copy Vulkan DMA-BUF viewfinder + zero-copy Vulkan DMA-BUF -> Iris VPU20
            // video encoder (0 bytes GPU->CPU readback on Turnip Adreno 730!).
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
                            #[cfg(feature = "vulkan")]
                            if want_zc_vf {
                                match isp.process_preview_dmabuf_and_nv12_dmabuf(
                                    &raw, &cfg, pw, ph, &vcfg, slot,
                                ) {
                                    Ok((zc, bytesused)) => {
                                        if let Some(&(fd, _)) = dmabuf_fds.get(slot) {
                                            let pts_us = started_at.elapsed().as_micros() as u64;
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
                                            let pts_us = started_at.elapsed().as_micros() as u64;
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
                            #[cfg(not(feature = "vulkan"))]
                            match isp
                                .process_preview_and_nv12_dmabuf(&raw, &cfg, pw, ph, &vcfg, slot)
                            {
                                Ok((o, bytesused)) => {
                                    if let Some(&(fd, _)) = dmabuf_fds.get(slot) {
                                        let pts_us = started_at.elapsed().as_micros() as u64;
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
                #[cfg(all(unix, feature = "vulkan"))]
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
                        Err(e) => {
                            eprintln!(
                                "opluscam: Vulkan DMA-BUF preview unavailable ({e}), using CPU readback"
                            );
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
                #[cfg(not(all(unix, feature = "vulkan")))]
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
                // OPLUS Live Auto-HDR dynamic-range detector (Photo mode only):
                // smoothly ramps local shadow lift & highlight protection when raw p96
                // is bright relative to mean luminance.
                if !is_video_pipe && rt.state.hdr_enabled {
                    let dr_ratio = (out.stats.p96_luma / out.stats.mean_luma.max(0.02)) - 2.2;
                    let target_hdr =
                        (dr_ratio * 0.35 + out.stats.clipped_fraction * 2.5).clamp(0.0, 0.85);
                    rt.hdr_preview_strength = rt.hdr_preview_strength * 0.85 + target_hdr * 0.15;
                } else {
                    rt.hdr_preview_strength = 0.0;
                }
                if !rt.state.ae_af_locked {
                    let prev_exp = rt.ae.exposure_us.max(1) as f64;
                    let prev_gain = rt.ae.analogue_gain.max(1.0) as f64;
                    rt.ae.update(&out.stats, rt.state.pro.ev_bias);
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
                    // Hold AF sweep while AE is ramping exposure/gain so rising sensor ISO
                    // noise never corrupts the CDAF focus curve or traps VCM at macro!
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
                if rt.rec_first_thumb.is_none() {
                    rt.rec_first_thumb =
                        SquareThumb::from_rgba(&out.rgba8, out.width, out.height, 128);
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

            if rt.recorder.is_some() && rt.pending_video_snap {
                rt.pending_video_snap = false;
                let thumb = SquareThumb::from_rgba(&out.rgba8, out.width, out.height, 128);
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
            #[cfg(unix)]
            let vf_tag = match (dmabuf_out.is_some(), isp.is_raw_dmabuf_active()) {
                (true, true) => "ZC+RAW",
                (true, false) => "ZC",
                (false, true) => "CPU+RAW",
                (false, false) => "CPU",
            };
            #[cfg(not(unix))]
            let vf_tag = "CPU";
            let hud = format!(
                "{} | {} {}x{}@{} | VF {}x{} {} {:.1}fps ({:.1}ms) | ISO {} {} {:.0}K | {}",
                backend_label,
                rt.state.mode.label(),
                rt.active_stream_fmt.width,
                rt.active_stream_fmt.height,
                rt.active_stream_fmt.fps,
                out.width,
                out.height,
                vf_tag,
                rt.measured_fps,
                isp_ms,
                iso,
                format_shutter_speed(rt.ae.exposure_us),
                rt.awb.shown_ct,
                af_tag,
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
                recording: rt.recorder.is_some(),
                rec_elapsed_secs: rt.rec_started_at.map_or(0, |t| t.elapsed().as_secs()),
                iso,
                exposure_us: rt.ae.exposure_us,
                focus_pos: rt.focus_pos,
                af_locked,
            };
            if let Ok(mut slot) = latest_frame.lock() {
                *slot = Some(frame);
            }
        }
    })
}

// ============================================================================
// Synthetic Studio Scene Texture (for `--ui-snapshot` Visual QA)
// ============================================================================

fn build_studio_sample_frame(w: u32, h: u32) -> Vec<u8> {
    let mut rgba = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        let ny = y as f32 / h.max(1) as f32;
        for x in 0..w {
            let nx = x as f32 / w.max(1) as f32;
            // Warm architectural twilight sky + horizon silhouette so aspect crop & UI contrast pop
            let (mut r, mut g, mut b) = if ny < 0.58 {
                let t = ny / 0.58;
                (
                    32.0 + 185.0 * t * t,
                    58.0 + 112.0 * t,
                    128.0 + 30.0 * (1.0 - t),
                )
            } else {
                let t = (ny - 0.58) / 0.42;
                (44.0 * (1.0 - t * 0.5), 48.0 * (1.0 - t * 0.45), 62.0)
            };
            // Subtle architectural building blocks along the horizon
            let bx = ((nx * 9.0).floor() as u32) % 4;
            let bldg_top = match bx {
                0 => 0.42,
                1 => 0.50,
                2 => 0.36,
                _ => 0.47,
            };
            if ny >= bldg_top && ny < 0.60 && ((nx * 9.0).fract() > 0.08) {
                r *= 0.25;
                g *= 0.28;
                b *= 0.35;
                if ((nx * 45.0).fract() > 0.35 && (nx * 45.0).fract() < 0.65)
                    && ((ny * 80.0).fract() > 0.3 && (ny * 80.0).fract() < 0.6)
                {
                    r = 250.0;
                    g = 205.0;
                    b = 115.0;
                }
            }
            // Subtle sunlit circle near upper-right
            let d = (nx - 0.72).hypot((ny - 0.28) * (h as f32 / w.max(1) as f32));
            if d < 0.14 {
                let glow = (1.0 - d / 0.14).powf(2.0);
                r = (r + 140.0 * glow).min(255.0);
                g = (g + 120.0 * glow).min(255.0);
                b = (b + 75.0 * glow).min(255.0);
            }
            let idx = ((y * w + x) * 4) as usize;
            rgba[idx] = r.clamp(0.0, 255.0) as u8;
            rgba[idx + 1] = g.clamp(0.0, 255.0) as u8;
            rgba[idx + 2] = b.clamp(0.0, 255.0) as u8;
            rgba[idx + 3] = 255;
        }
    }
    rgba
}

fn snapshot_widget_to_png(widget: &impl IsA<gtk4::Widget>, path: &Path) -> Result<(), String> {
    let w = widget.width();
    let h = widget.height();
    if w <= 0 || h <= 0 {
        return Err(format!("widget not allocated yet ({w}x{h})"));
    }
    let paintable = gtk4::WidgetPaintable::new(Some(widget));
    let snapshot = gtk4::Snapshot::new();
    paintable.snapshot(&snapshot, w as f64, h as f64);
    let node = match snapshot.to_node() {
        Some(n) => n,
        None => {
            // When Wayland screen is asleep or compositor defers frame callbacks after layout
            // mutations, `WidgetPaintable` can return an empty node. Fall back to snapshotting
            // the widget directly via its immediate GTK parent container.
            let parent = widget
                .parent()
                .ok_or_else(|| "empty render node (no parent)".to_string())?;
            let direct = gtk4::Snapshot::new();
            parent.snapshot_child(widget, &direct);
            direct
                .to_node()
                .ok_or_else(|| "empty render node".to_string())?
        }
    };
    let renderer = gsk::CairoRenderer::new();
    renderer
        .realize_for_display(&gdk::Display::default().ok_or("no display")?)
        .map_err(|e| format!("realize CairoRenderer: {e}"))?;
    let rect = graphene::Rect::new(0.0, 0.0, w as f32, h as f32);
    let tex = renderer.render_texture(&node, Some(&rect));
    renderer.unrealize();
    tex.save_to_png(path)
        .map_err(|e| format!("save_to_png {}: {e}", path.display()))
}

// ============================================================================
// GTK4 Application Construction (Shared by Live App & `--ui-snapshot`)
// ============================================================================

pub fn run_gtk_application(profile: DeviceProfile) -> glib::ExitCode {
    run_app_internal(profile, None)
}

pub fn run_ui_snapshot_audit(profile: DeviceProfile, out_dir: PathBuf) -> glib::ExitCode {
    run_app_internal(profile, Some(out_dir))
}

/// Live hardware zero-copy viewfinder verification (`--verify-preview`):
/// exercises the exact GUI `ZC+RAW` path (`V4L2 EXPBUF` -> Vulkan GPU-ISP ->
/// `GdkDmabufTextureBuilder::build_with_release_func` -> `GdkTexture::download`
/// via GDK's Vulkan DMA-BUF importer) on both Photo 4:3 (`1080x1440`) and
/// Video 16:9 (`1080x1920`) without opening a window or waking the OLED screen.
#[cfg(all(unix, feature = "vulkan"))]
pub fn run_verify_preview(profile: DeviceProfile) -> Result<(), String> {
    gtk4::init().map_err(|e| format!("gtk4::init failed: {e}"))?;
    let display =
        gdk::Display::default().ok_or_else(|| "no Wayland/X11 GdkDisplay available".to_string())?;
    println!(
        "=== OplusCam Live Zero-Copy Viewfinder Verification (display={}) ===",
        display.name()
    );

    let mut isp = PreviewIspEngine::auto();
    println!(
        "ISP Engine: {} | preview_dmabuf={}",
        isp.backend_label(),
        isp.supports_preview_dmabuf()
    );
    if !isp.supports_preview_dmabuf() {
        return Err("Vulkan preview DMA-BUF export is unavailable".into());
    }

    let mut backend = V4l2McBackend::new(profile.clone());
    let cam = profile
        .camera_by_role(CameraRole::RearMain)
        .ok_or_else(|| "RearMain camera missing from profile".to_string())?
        .clone();
    backend
        .select_camera(CameraRole::RearMain)
        .map_err(|e| format!("select_camera: {e}"))?;
    let cal =
        SensorCalibration::load_with_eeprom(&cam.sensor_entity, cam.eeprom_sysfs_path.as_deref());
    isp.upload_calibration_luts(&cal);

    let cases: [(&str, StreamIntent, bool, u32, u32); 2] = [
        ("photo_4x3", StreamIntent::Photo, false, 1080, 1440),
        (
            "video_16x9",
            StreamIntent::Video {
                target_width: 1920,
                target_height: 1080,
                target_fps: 60,
            },
            true,
            1080,
            1920,
        ),
    ];

    for (label, intent, is_video, pw, ph) in cases {
        isp.release_imported_raw_buffers();
        let _ = backend.stop_stream();
        let fmt = backend
            .start_stream_for_intent(intent)
            .map_err(|e| format!("{label}: start_stream_for_intent: {e}"))?;
        let mut ae = AeState::new(cam.max_analogue_gain_for_intent(intent));
        ae.configure_pipeline(is_video, fmt.fps.max(30));
        let mut awb = AwbController::new(cal.clone());
        let _ = backend.apply_controls(&CaptureControls {
            exposure_us: Some(ae.exposure_us),
            analogue_gain: Some(ae.analogue_gain),
            focus_position: None,
            flash_mode: FlashMode::Off,
            torch_ratio: 0.0,
        });

        let mut zsl_buf = Vec::new();
        let mut last_cfg = IspConfig::default();
        for i in 0..8 {
            let raw = if !is_video {
                isp.capture_raw_into_isp_with_zsl(&mut backend, Some(&mut zsl_buf))
            } else {
                isp.capture_raw_into_isp(&mut backend)
            }
            .map_err(|e| format!("{label} warmup frame {i}: {e}"))?;
            let lsc_nodes = awb.calibration.shading_at(awb.shown_ct, ae.digital_gain);
            let cfg = IspConfig {
                wb_gains: awb.gains,
                ccm: awb.ccm,
                lsc: LensShadingGrid::from_nodes(lsc_nodes),
                digital_gain: ae.digital_gain,
                is_video_pipeline: is_video,
                rotation_cw: cam.upright_rotation_cw(),
                ..IspConfig::default()
            };
            let zc = isp
                .process_preview_dmabuf(&raw, &cfg, pw, ph)
                .map_err(|e| format!("{label} warmup dmabuf {i}: {e}"))?;
            ae.update(&zc.stats, 0.0);
            awb.update(&zc.stats, is_video);
            let _ = backend.apply_controls(&CaptureControls {
                exposure_us: Some(ae.exposure_us),
                analogue_gain: Some(ae.analogue_gain),
                focus_position: None,
                flash_mode: FlashMode::Off,
                torch_ratio: 0.0,
            });
            last_cfg = cfg;
        }

        // Verify 6 consecutive frames cycling through all 4 DMA-BUF pool slots while
        // retaining the previous GdkDmabufTexture alive (matching gtk4::Picture).
        let mut transport = ViewfinderTransport::DmabufZeroCopy {
            modifier: DRM_FORMAT_MOD_LINEAR,
        };
        let mut prev_tex: Option<gdk::Texture> = None;
        for fidx in 0..6usize {
            let raw = if !is_video {
                isp.capture_raw_into_isp_with_zsl(&mut backend, Some(&mut zsl_buf))
            } else {
                isp.capture_raw_into_isp(&mut backend)
            }
            .map_err(|e| format!("{label} verify capture {fidx}: {e}"))?;

            let zc = isp
                .process_preview_dmabuf(&raw, &last_cfg, pw, ph)
                .map_err(|e| format!("{label} process_preview_dmabuf {fidx}: {e}"))?;

            let tex = try_build_viewfinder_texture_owned(
                &mut transport,
                Some(OwnedDmabufFrame {
                    fd: zc.fd,
                    width: zc.width,
                    height: zc.height,
                    stride: zc.stride_bytes,
                }),
                &[],
                zc.width,
                zc.height,
            )
            .ok_or_else(|| format!("{label} frame {fidx}: dmabuf texture builder failed"))?;

            if !matches!(transport, ViewfinderTransport::DmabufZeroCopy { .. }) {
                return Err(format!("{label}: transport downgraded to {transport:?}"));
            }
            let row_stride = (zc.width as usize) * 4;
            let mut downloaded = vec![0u8; row_stride * (zc.height as usize)];
            tex.download(&mut downloaded, row_stride);

            let mut sum_rgb: u64 = 0;
            let mut max_rgb: u8 = 0;
            let mut min_alpha: u8 = 255;
            let mut non_black: usize = 0;
            for px in downloaded.as_chunks::<4>().0 {
                let m = px[0].max(px[1]).max(px[2]);
                sum_rgb += px[0] as u64 + px[1] as u64 + px[2] as u64;
                if m > max_rgb {
                    max_rgb = m;
                }
                if m > 0 {
                    non_black += 1;
                }
                if px[3] < min_alpha {
                    min_alpha = px[3];
                }
            }
            let total_px = (zc.width as usize) * (zc.height as usize);
            let mean_rgb = sum_rgb as f64 / (total_px as f64 * 3.0);
            if fidx == 5 {
                println!(
                    "  [{label}] 6/6 frames OK ({}x{} stride={} raw_dmabuf={}) | stats_luma={:.4} | GdkDmabufTexture mean_rgb={:.2} max_rgb={} min_a={} non_black={}/{}",
                    zc.width,
                    zc.height,
                    zc.stride_bytes,
                    isp.is_raw_dmabuf_active(),
                    zc.stats.mean_luma,
                    mean_rgb,
                    max_rgb,
                    min_alpha,
                    non_black,
                    total_px
                );
            }
            if max_rgb == 0 || non_black == 0 {
                return Err(format!(
                    "{label} frame {fidx}: GdkDmabufTexture downloaded all-black pixels!"
                ));
            }
            // Replace previous texture only after the new frame is bound, matching
            // gtk4::Picture::set_paintable() lifetime semantics.
            prev_tex = Some(tex);
        }
        drop(prev_tex);
    }

    isp.release_preview_dmabuf_pool();
    isp.release_imported_raw_buffers();
    let _ = backend.stop_stream();
    println!("=== Live Zero-Copy Viewfinder Verification PASSED ===");
    Ok(())
}

#[cfg(not(all(unix, feature = "vulkan")))]
pub fn run_verify_preview(_profile: DeviceProfile) -> Result<(), String> {
    Err("verify-preview requires unix + vulkan features".into())
}

fn run_app_internal(profile: DeviceProfile, snapshot_dir: Option<PathBuf>) -> glib::ExitCode {
    let app = adw::Application::builder()
        .application_id(crate::APPLICATION_ID)
        .flags(gtk4::gio::ApplicationFlags::NON_UNIQUE)
        .build();

    app.connect_activate(move |app| {
        adw::StyleManager::default().set_color_scheme(adw::ColorScheme::ForceDark);

        let provider = gtk4::CssProvider::new();
        provider.load_from_string(UI_CSS);
        if let Some(display) = gdk::Display::default() {
            gtk4::style_context_add_provider_for_display(
                &display,
                &provider,
                gtk4::STYLE_PROVIDER_PRIORITY_APPLICATION,
            );
        }

        let is_audit = snapshot_dir.is_some();
        let initial_state = CameraUiState::from_profile(&profile);
        let ui_state = Rc::new(RefCell::new(initial_state.clone()));
        let active_drawer = Rc::new(RefCell::new(ActiveDrawer::None));
        let active_pro_param: Rc<Cell<Option<ProParam>>> = Rc::new(Cell::new(None));
        let hud_state = Rc::new(RefCell::new(HudOverlayState::default()));
        let shutter_vis = Rc::new(RefCell::new(ShutterVisual::default()));
        let thumb_data: Rc<RefCell<Option<SquareThumb>>> = Rc::new(RefCell::new(None));
        let toast_deadline: Rc<Cell<Option<Instant>>> = Rc::new(Cell::new(None));
        let attitude = Rc::new(if is_audit {
            // Skip spawning busctl thread in offline snapshot mode
            None
        } else {
            Some(AttitudeMonitor::spawn())
        });

        // Pre-populate circular thumbnail from newest saved photo (never expands!)
        if is_audit {
            let sample = build_studio_sample_frame(240, 320);
            *thumb_data.borrow_mut() = SquareThumb::from_rgba(&sample, 240, 320, 128);
        } else if let Some(p) = list_saved_photos().first().cloned() {
            *thumb_data.borrow_mut() = SquareThumb::from_file(&p);
        }

        let (cmd_tx, cmd_rx) = mpsc::channel::<WorkerCommand>();
        let (event_tx, event_rx) = mpsc::channel::<WorkerEvent>();
        let latest_frame: Arc<Mutex<Option<LiveFrame>>> = Arc::new(Mutex::new(None));
        let use_dmabuf_vf = Arc::new(AtomicBool::new(cfg!(all(unix, feature = "vulkan"))));
        let steiner_eis_filter: Arc<Mutex<GyroEisFilter>> =
            Arc::new(Mutex::new(GyroEisFilter::default()));
        let eis_wanted = Arc::new(AtomicBool::new(false));
        let steiner_gyro = if is_audit {
            None
        } else {
            SteinerGyroEis::try_connect(Arc::clone(&steiner_eis_filter)).map(Rc::new)
        };
        let haptics = if is_audit {
            None
        } else {
            HapticFeedback::try_connect().map(Rc::new)
        };
        let has_steiner_gyro = steiner_gyro.is_some();

        let worker_handle: Rc<RefCell<Option<JoinHandle<()>>>> = if is_audit {
            Rc::new(RefCell::new(None))
        } else {
            Rc::new(RefCell::new(Some(spawn_camera_worker(
                profile.clone(),
                initial_state,
                cmd_rx,
                event_tx,
                Arc::clone(&latest_frame),
                Arc::clone(&use_dmabuf_vf),
                Arc::clone(&steiner_eis_filter),
                Arc::clone(&eis_wanted),
                has_steiner_gyro,
            ))))
        };

        let window = adw::ApplicationWindow::builder()
            .application(app)
            .title("相机")
            .default_width(412)
            .default_height(916)
            .build();
        window.add_css_class("camera-window");

        // Root overlay stack
        let app_overlay = gtk4::Overlay::new();
        app_overlay.add_css_class("camera-root");
        app_overlay.set_hexpand(true);
        app_overlay.set_vexpand(true);

        // =====================================================================
        // LAYER 0: VIEWFINDER STAGE (Mode-Dependent Geometry!)
        // =====================================================================
        let vf_stage = gtk4::Box::new(gtk4::Orientation::Vertical, 0);
        vf_stage.set_hexpand(true);
        vf_stage.set_vexpand(true);
        vf_stage.set_valign(gtk4::Align::Fill);

        let vf_aspect = gtk4::AspectFrame::new(0.5, 0.0, 0.75, false);
        vf_aspect.set_hexpand(true);
        vf_aspect.set_vexpand(true);
        vf_aspect.set_halign(gtk4::Align::Fill);
        vf_aspect.set_valign(gtk4::Align::Fill);

        let vf_overlay = gtk4::Overlay::new();
        vf_overlay.set_hexpand(true);
        vf_overlay.set_vexpand(true);

        let picture = gtk4::Picture::new();
        picture.set_content_fit(gtk4::ContentFit::Cover);
        picture.set_can_shrink(true);
        picture.set_hexpand(true);
        picture.set_vexpand(true);
        vf_overlay.set_child(Some(&picture));

        let hud_area = gtk4::DrawingArea::new();
        hud_area.set_hexpand(true);
        hud_area.set_vexpand(true);
        hud_area.set_can_target(false);
        {
            let hs = Rc::clone(&hud_state);
            hud_area.set_draw_func(move |_, cr, w, h| {
                let snap = hs.borrow().clone();
                draw_hud_overlay(cr, w as f64, h as f64, &snap);
            });
        }
        vf_overlay.add_overlay(&hud_area);

        // Floating Zoom Capsule + Microscope Sub-Mode Capsule (anchored near bottom of viewfinder)
        let vf_bottom_stack = gtk4::Box::new(gtk4::Orientation::Vertical, 6);
        vf_bottom_stack.set_halign(gtk4::Align::Center);
        vf_bottom_stack.set_valign(gtk4::Align::End);
        vf_bottom_stack.set_margin_bottom(14);

        let micro_sub_box = gtk4::Box::new(gtk4::Orientation::Horizontal, 2);
        micro_sub_box.add_css_class("submode-capsule");
        micro_sub_box.set_halign(gtk4::Align::Center);
        let btn_micro_photo = gtk4::Button::with_label("拍照");
        btn_micro_photo.add_css_class("submode-btn");
        let btn_micro_video = gtk4::Button::with_label("录像");
        btn_micro_video.add_css_class("submode-btn");
        micro_sub_box.append(&btn_micro_photo);
        micro_sub_box.append(&btn_micro_video);
        micro_sub_box.set_visible(false);
        vf_bottom_stack.append(&micro_sub_box);

        let zoom_capsule = gtk4::Box::new(gtk4::Orientation::Horizontal, 2);
        zoom_capsule.add_css_class("zoom-capsule");
        zoom_capsule.set_halign(gtk4::Align::Center);

        let mk_zoom_btn = |lbl: &str| {
            let b = gtk4::Button::with_label(lbl);
            b.add_css_class("zoom-dot");
            b
        };
        let btn_z_06 = mk_zoom_btn("0.6");
        let btn_z_1x = mk_zoom_btn("1x");
        let btn_z_2x = mk_zoom_btn("2");
        let btn_z_5x = mk_zoom_btn("5");
        let btn_z_20x = mk_zoom_btn("20x");
        let btn_z_40x = mk_zoom_btn("40x");
        let btn_z_m1 = mk_zoom_btn("1x");
        let btn_z_m2 = mk_zoom_btn("2x");
        for b in [
            &btn_z_06, &btn_z_1x, &btn_z_2x, &btn_z_5x, &btn_z_20x, &btn_z_40x, &btn_z_m1,
            &btn_z_m2,
        ] {
            zoom_capsule.append(b);
        }
        vf_bottom_stack.append(&zoom_capsule);
        vf_overlay.add_overlay(&vf_bottom_stack);

        vf_aspect.set_child(Some(&vf_overlay));
        vf_stage.append(&vf_aspect);
        app_overlay.set_child(Some(&vf_stage));

        // =====================================================================
        // LAYER 1: TOP BAR + SLIM TRANSLUCENT DROPDOWN SHEETS
        // =====================================================================
        let top_container = gtk4::Box::new(gtk4::Orientation::Vertical, 0);
        top_container.set_halign(gtk4::Align::Fill);
        top_container.set_valign(gtk4::Align::Start);

        let top_bar = gtk4::Box::new(gtk4::Orientation::Horizontal, 0);
        top_bar.add_css_class("top-bar-solid");
        top_bar.set_halign(gtk4::Align::Fill);

        let mk_top_icon_btn = |svg: &str, px: i32| -> (gtk4::Button, gtk4::Image) {
            let img = make_svg_image(svg, px);
            let b = gtk4::Button::new();
            b.add_css_class("top-icon-btn");
            b.set_child(Some(&img));
            (b, img)
        };
        let mk_spacer = || {
            let s = gtk4::Box::new(gtk4::Orientation::Horizontal, 0);
            s.set_hexpand(true);
            s
        };

        let (btn_flash, img_flash) = mk_top_icon_btn(&svg_flash_off(), 32);
        let (btn_hdr, img_hdr) = mk_top_icon_btn(&svg_hdr(true), 36);
        let (btn_eis, img_eis) = mk_top_icon_btn(&svg_eis_steady(true), 32);
        let (btn_pro_raw, img_pro_raw) = mk_top_icon_btn(&svg_raw_badge(false), 38);

        let (btn_ai, img_ai) = mk_top_icon_btn(&svg_ai(false), 36);
        let btn_video_spec = gtk4::Button::with_label("1080P 30");
        btn_video_spec.add_css_class("video-spec-badge");
        btn_video_spec.set_valign(gtk4::Align::Center);
        let (btn_pro_hist, img_pro_hist) = mk_top_icon_btn(&svg_histogram(false), 32);

        let (btn_filter, img_filter) = mk_top_icon_btn(&svg_filter_rings(false), 32);
        let (btn_pro_peak, img_pro_peak) = mk_top_icon_btn(&svg_peaking(false), 32);

        let (btn_top_more, img_top_more) = mk_top_icon_btn(&svg_chevron_more(false), 32);

        // Slot 1: Flash / Microscope Ring Light
        top_bar.append(&btn_flash);
        top_bar.append(&mk_spacer());
        // Slot 2: HDR (Photo) | EIS (Video) | RAW (Pro)
        top_bar.append(&btn_hdr);
        top_bar.append(&btn_eis);
        top_bar.append(&btn_pro_raw);
        top_bar.append(&mk_spacer());
        // Slot 3: AI (Photo) | Video Spec Badge (Video) | Histogram (Pro)
        top_bar.append(&btn_ai);
        top_bar.append(&btn_video_spec);
        top_bar.append(&btn_pro_hist);
        top_bar.append(&mk_spacer());
        // Slot 4: Filter Rings (Photo/Video) | Peaking (Pro)
        top_bar.append(&btn_filter);
        top_bar.append(&btn_pro_peak);
        top_bar.append(&mk_spacer());
        // Slot 5: Top More / Settings Chevron
        top_bar.append(&btn_top_more);
        top_container.append(&top_bar);

        // --- Dropdown Sheet A: Video 2-Row Resolution x FPS Popover (Realme UI 1:1) ---
        let video_spec_sheet = gtk4::Box::new(gtk4::Orientation::Vertical, 10);
        video_spec_sheet.add_css_class("top-sheet");
        video_spec_sheet.set_visible(false);

        let res_title = gtk4::Label::new(Some("分辨率"));
        res_title.add_css_class("sheet-section-lbl");
        res_title.set_halign(gtk4::Align::Start);
        video_spec_sheet.append(&res_title);

        let res_row = gtk4::Box::new(gtk4::Orientation::Horizontal, 8);
        let btn_res_720 = gtk4::Button::with_label("720P");
        let btn_res_1080 = gtk4::Button::with_label("1080P");
        let btn_res_4k = gtk4::Button::with_label("4K");
        let btn_res_21x9_1080 = gtk4::Button::with_label("1080P 21:9");
        let btn_res_21x9_4k = gtk4::Button::with_label("4K 21:9");
        for b in [
            &btn_res_720,
            &btn_res_1080,
            &btn_res_4k,
            &btn_res_21x9_1080,
            &btn_res_21x9_4k,
        ] {
            b.add_css_class("sheet-pill");
            res_row.append(b);
        }
        video_spec_sheet.append(&res_row);

        let fps_title = gtk4::Label::new(Some("帧率"));
        fps_title.add_css_class("sheet-section-lbl");
        fps_title.set_halign(gtk4::Align::Start);
        video_spec_sheet.append(&fps_title);

        let fps_row = gtk4::Box::new(gtk4::Orientation::Horizontal, 8);
        let btn_fps_30 = gtk4::Button::with_label("30 fps");
        let btn_fps_60 = gtk4::Button::with_label("60 fps");
        btn_fps_30.add_css_class("sheet-pill");
        btn_fps_60.add_css_class("sheet-pill");
        fps_row.append(&btn_fps_30);
        fps_row.append(&btn_fps_60);
        video_spec_sheet.append(&fps_row);

        let enc_title = gtk4::Label::new(Some("编码与收音"));
        enc_title.add_css_class("sheet-section-lbl");
        enc_title.set_halign(gtk4::Align::Start);
        video_spec_sheet.append(&enc_title);

        let enc_row = gtk4::Box::new(gtk4::Orientation::Horizontal, 8);
        let btn_codec_hevc = gtk4::Button::with_label("H.265 高效");
        let btn_codec_h264 = gtk4::Button::with_label("H.264 兼容");
        let btn_audio_toggle = gtk4::Button::with_label("收音 开");
        for b in [&btn_codec_hevc, &btn_codec_h264, &btn_audio_toggle] {
            b.add_css_class("sheet-pill");
            enc_row.append(b);
        }
        video_spec_sheet.append(&enc_row);
        top_container.append(&video_spec_sheet);

        // --- Dropdown Sheet B: Color Filter Ribbon ---
        let filter_sheet = gtk4::Box::new(gtk4::Orientation::Vertical, 6);
        filter_sheet.add_css_class("top-sheet");
        filter_sheet.set_visible(false);
        let filter_scroll = gtk4::ScrolledWindow::new();
        filter_scroll.set_policy(gtk4::PolicyType::Automatic, gtk4::PolicyType::Never);
        let filter_row = gtk4::Box::new(gtk4::Orientation::Horizontal, 8);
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
            b.add_css_class("sheet-pill");
            filter_row.append(&b);
            filter_btns.push((b, f));
        }
        filter_scroll.set_child(Some(&filter_row));
        filter_sheet.append(&filter_scroll);
        top_container.append(&filter_sheet);

        // --- Dropdown Sheet C: Top More Drawer (Aspect Ratio / Timer / Grid / Level / Format) ---
        let top_more_sheet = gtk4::Box::new(gtk4::Orientation::Vertical, 10);
        top_more_sheet.add_css_class("top-sheet");
        top_more_sheet.set_visible(false);

        let asp_lbl = gtk4::Label::new(Some("画幅比例"));
        asp_lbl.add_css_class("sheet-section-lbl");
        asp_lbl.set_halign(gtk4::Align::Start);
        top_more_sheet.append(&asp_lbl);

        let asp_row = gtk4::Box::new(gtk4::Orientation::Horizontal, 8);
        let asp_choices = [
            AspectRatio::Ratio4x3,
            AspectRatio::Ratio1x1,
            AspectRatio::Ratio16x9,
            AspectRatio::Full,
        ];
        let mut asp_btns: Vec<(gtk4::Button, AspectRatio)> = Vec::new();
        for a in asp_choices {
            let b = gtk4::Button::with_label(a.label());
            b.add_css_class("sheet-pill");
            asp_row.append(&b);
            asp_btns.push((b, a));
        }
        top_more_sheet.append(&asp_row);

        let timer_lbl = gtk4::Label::new(Some("定时拍照"));
        timer_lbl.add_css_class("sheet-section-lbl");
        timer_lbl.set_halign(gtk4::Align::Start);
        top_more_sheet.append(&timer_lbl);

        let timer_row = gtk4::Box::new(gtk4::Orientation::Horizontal, 8);
        let timer_choices = [(0u32, "关"), (3u32, "3秒"), (10u32, "10秒")];
        let mut timer_btns: Vec<(gtk4::Button, u32)> = Vec::new();
        for (sec, lbl) in timer_choices {
            let b = gtk4::Button::with_label(lbl);
            b.add_css_class("sheet-pill");
            timer_row.append(&b);
            timer_btns.push((b, sec));
        }
        top_more_sheet.append(&timer_row);

        let util_lbl = gtk4::Label::new(Some("辅助与画质"));
        util_lbl.add_css_class("sheet-section-lbl");
        util_lbl.set_halign(gtk4::Align::Start);
        top_more_sheet.append(&util_lbl);

        let util_row1 = gtk4::Box::new(gtk4::Orientation::Horizontal, 8);
        let btn_set_grid = gtk4::Button::with_label("参考线: 关");
        let btn_set_level = gtk4::Button::with_label("水平仪");
        let btn_set_mirror = gtk4::Button::with_label("前置镜像");
        for b in [&btn_set_grid, &btn_set_level, &btn_set_mirror] {
            b.add_css_class("sheet-pill");
            util_row1.append(b);
        }
        top_more_sheet.append(&util_row1);

        let util_row2 = gtk4::Box::new(gtk4::Orientation::Horizontal, 8);
        let btn_set_format = gtk4::Button::with_label("格式: JPG");
        let btn_set_zebra = gtk4::Button::with_label("斑马纹");
        let btn_set_debug = gtk4::Button::with_label("调试信息");
        for b in [&btn_set_format, &btn_set_zebra, &btn_set_debug] {
            b.add_css_class("sheet-pill");
            util_row2.append(b);
        }
        top_more_sheet.append(&util_row2);
        top_container.append(&top_more_sheet);

        app_overlay.add_overlay(&top_container);

        // Floating Recording Timer Pill + Toast Pill + Optional Debug HUD
        let rec_timer_lbl = gtk4::Label::new(Some("● 00:00"));
        rec_timer_lbl.add_css_class("rec-timer-pill");
        rec_timer_lbl.set_halign(gtk4::Align::Center);
        rec_timer_lbl.set_valign(gtk4::Align::Start);
        rec_timer_lbl.set_margin_top(84);
        rec_timer_lbl.set_visible(false);
        app_overlay.add_overlay(&rec_timer_lbl);

        let toast_lbl = gtk4::Label::new(None);
        toast_lbl.add_css_class("toast-pill");
        toast_lbl.set_halign(gtk4::Align::Center);
        toast_lbl.set_valign(gtk4::Align::Start);
        toast_lbl.set_margin_top(134);
        toast_lbl.set_visible(false);
        toast_lbl.set_can_target(false);
        app_overlay.add_overlay(&toast_lbl);

        let debug_hud_lbl = gtk4::Label::new(None);
        debug_hud_lbl.add_css_class("debug-hud");
        debug_hud_lbl.set_halign(gtk4::Align::Start);
        debug_hud_lbl.set_valign(gtk4::Align::Start);
        debug_hud_lbl.set_margin_top(80);
        debug_hud_lbl.set_margin_start(14);
        debug_hud_lbl.set_visible(false);
        debug_hud_lbl.set_can_target(false);
        app_overlay.add_overlay(&debug_hud_lbl);

        // =====================================================================
        // LAYER 2: BOTTOM DECK (Full-Bleed Zoom Slot + Pro Strip + Modes + Shutter)
        // =====================================================================
        let bottom_deck_wrapper = gtk4::Box::new(gtk4::Orientation::Vertical, 0);
        bottom_deck_wrapper.set_halign(gtk4::Align::Fill);
        bottom_deck_wrapper.set_valign(gtk4::Align::End);

        let full_bleed_zoom_holder = gtk4::Box::new(gtk4::Orientation::Vertical, 0);
        full_bleed_zoom_holder.set_halign(gtk4::Align::Center);
        full_bleed_zoom_holder.set_margin_bottom(12);
        bottom_deck_wrapper.append(&full_bleed_zoom_holder);

        let bottom_deck = gtk4::Box::new(gtk4::Orientation::Vertical, 4);
        bottom_deck.add_css_class("bottom-deck-solid");
        bottom_deck.set_halign(gtk4::Align::Fill);

        // --- Pro Mode Parameter Deck ---
        let pro_deck = gtk4::Box::new(gtk4::Orientation::Vertical, 4);
        pro_deck.add_css_class("pro-deck");
        pro_deck.set_visible(false);

        let pro_slider_row = gtk4::Box::new(gtk4::Orientation::Horizontal, 8);
        pro_slider_row.set_visible(false);
        let pro_slider_lbl = gtk4::Label::new(Some("ISO"));
        pro_slider_lbl.set_width_chars(7);
        let pro_slider = gtk4::Scale::with_range(gtk4::Orientation::Horizontal, 0.0, 100.0, 1.0);
        pro_slider.add_css_class("pro-slider");
        pro_slider.set_hexpand(true);
        pro_slider.set_draw_value(false);
        let btn_pro_auto = gtk4::Button::with_label("自动");
        btn_pro_auto.add_css_class("sheet-pill");
        pro_slider_row.append(&pro_slider_lbl);
        pro_slider_row.append(&pro_slider);
        pro_slider_row.append(&btn_pro_auto);
        pro_deck.append(&pro_slider_row);

        let pro_btn_row = gtk4::Box::new(gtk4::Orientation::Horizontal, 2);
        pro_btn_row.set_homogeneous(true);
        let btn_p_iso = make_pro_btn("ISO", "AUTO");
        let btn_p_shutter = make_pro_btn("S", "AUTO");
        let btn_p_ev = make_pro_btn("EV", "+0.0");
        let btn_p_wb = make_pro_btn("WB", "AUTO");
        let btn_p_focus = make_pro_btn("AF", "AUTO");
        for b in [
            &btn_p_iso,
            &btn_p_shutter,
            &btn_p_ev,
            &btn_p_wb,
            &btn_p_focus,
        ] {
            pro_btn_row.append(b);
        }
        pro_deck.append(&pro_btn_row);
        bottom_deck.append(&pro_deck);

        // --- Borderless Mode Strip (夜景  街拍  录像  拍照  人像  专业  更多) ---
        let mode_scroll = gtk4::ScrolledWindow::new();
        mode_scroll.set_policy(gtk4::PolicyType::Automatic, gtk4::PolicyType::Never);
        mode_scroll.set_vexpand(false);
        let mode_row = gtk4::Box::new(gtk4::Orientation::Horizontal, 2);
        mode_row.set_halign(gtk4::Align::Center);
        mode_row.set_margin_start(10);
        mode_row.set_margin_end(10);

        let primary_modes = [
            (Some(CameraMode::Night), "夜景"),
            (Some(CameraMode::Street), "街拍"),
            (Some(CameraMode::Video), "录像"),
            (Some(CameraMode::Photo), "拍照"),
            (Some(CameraMode::Portrait), "人像"),
            (Some(CameraMode::Pro), "专业"),
            (None, "更多"),
        ];
        let mut mode_entries: Vec<(gtk4::Button, gtk4::Box, Option<CameraMode>)> = Vec::new();
        for (m_opt, lbl) in primary_modes {
            let col = gtk4::Box::new(gtk4::Orientation::Vertical, 2);
            col.set_halign(gtk4::Align::Center);
            let b = gtk4::Button::with_label(lbl);
            b.add_css_class("mode-tab");
            let dot = gtk4::Box::new(gtk4::Orientation::Horizontal, 0);
            dot.add_css_class("mode-dot-idle");
            dot.set_halign(gtk4::Align::Center);
            col.append(&b);
            col.append(&dot);
            mode_row.append(&col);
            mode_entries.push((b, dot, m_opt));
        }
        mode_scroll.set_child(Some(&mode_row));
        bottom_deck.append(&mode_scroll);

        // --- 3-Slot Iconic Shutter Row (66x66 Circular Thumb | 108x108 Shutter | 66x66 Flip) ---
        let shutter_row = gtk4::Box::new(gtk4::Orientation::Horizontal, 0);
        shutter_row.set_halign(gtk4::Align::Fill);
        shutter_row.set_margin_top(14);
        shutter_row.set_margin_bottom(6);
        shutter_row.set_margin_start(32);
        shutter_row.set_margin_end(32);

        // Left: Custom 66x66 Cairo Circular Thumbnail wrapped in accessible Button
        let thumb_area = gtk4::DrawingArea::new();
        thumb_area.set_content_width(66);
        thumb_area.set_content_height(66);
        thumb_area.set_hexpand(false);
        thumb_area.set_vexpand(false);
        thumb_area.set_halign(gtk4::Align::Center);
        thumb_area.set_valign(gtk4::Align::Center);
        {
            let td = Rc::clone(&thumb_data);
            thumb_area.set_draw_func(move |_, cr, w, h| {
                let guard = td.borrow();
                draw_circular_thumb(cr, w as f64, h as f64, guard.as_ref());
            });
        }
        let btn_thumb = gtk4::Button::new();
        btn_thumb.add_css_class("cairo-icon-btn");
        btn_thumb.set_widget_name("gallery-thumb-btn");
        btn_thumb.update_property(&[gtk4::accessible::Property::Label("相册预览")]);
        btn_thumb.set_hexpand(false);
        btn_thumb.set_vexpand(false);
        btn_thumb.set_halign(gtk4::Align::Center);
        btn_thumb.set_valign(gtk4::Align::Center);
        btn_thumb.set_child(Some(&thumb_area));

        // Center: Custom 108x108 Cairo Iconic Realme Shutter wrapped in accessible Button
        let shutter_area = gtk4::DrawingArea::new();
        shutter_area.set_content_width(108);
        shutter_area.set_content_height(108);
        shutter_area.set_hexpand(false);
        shutter_area.set_vexpand(false);
        shutter_area.set_halign(gtk4::Align::Center);
        shutter_area.set_valign(gtk4::Align::Center);
        {
            let sv = Rc::clone(&shutter_vis);
            shutter_area.set_draw_func(move |_, cr, w, h| {
                let st = *sv.borrow();
                draw_realme_shutter(cr, w as f64, h as f64, st);
            });
        }
        let btn_shutter = gtk4::Button::new();
        btn_shutter.add_css_class("cairo-icon-btn");
        btn_shutter.set_widget_name("shutter-btn");
        btn_shutter.update_property(&[gtk4::accessible::Property::Label("快门")]);
        btn_shutter.set_hexpand(false);
        btn_shutter.set_vexpand(false);
        btn_shutter.set_halign(gtk4::Align::Center);
        btn_shutter.set_valign(gtk4::Align::Center);
        btn_shutter.set_child(Some(&shutter_area));

        // Right: 66x66 Circular Flip Camera / Video Snapshot Button
        let img_flip = make_svg_image(&svg_flip_camera(), 32);
        let btn_flip = gtk4::Button::new();
        btn_flip.add_css_class("side-circle-btn");
        btn_flip.set_widget_name("flip-camera-btn");
        btn_flip.update_property(&[gtk4::accessible::Property::Label("切换镜头")]);
        btn_flip.set_size_request(66, 66);
        btn_flip.set_hexpand(false);
        btn_flip.set_vexpand(false);
        btn_flip.set_valign(gtk4::Align::Center);
        btn_flip.set_child(Some(&img_flip));

        shutter_row.append(&btn_thumb);
        shutter_row.append(&mk_spacer());
        shutter_row.append(&btn_shutter);
        shutter_row.append(&mk_spacer());
        shutter_row.append(&btn_flip);
        bottom_deck.append(&shutter_row);
        bottom_deck_wrapper.append(&bottom_deck);

        app_overlay.add_overlay(&bottom_deck_wrapper);

        // =====================================================================
        // LAYER 3: 3-COLUMN REALME UI "MORE" MODE DRAWER
        // =====================================================================
        let more_drawer_overlay = gtk4::Box::new(gtk4::Orientation::Vertical, 18);
        more_drawer_overlay.add_css_class("more-drawer-overlay");
        more_drawer_overlay.set_hexpand(true);
        more_drawer_overlay.set_vexpand(true);
        more_drawer_overlay.set_visible(false);

        let more_hdr = gtk4::Box::new(gtk4::Orientation::Horizontal, 8);
        more_hdr.set_vexpand(false);
        let more_title = gtk4::Label::new(Some("更多模式"));
        more_title.add_css_class("more-drawer-title");
        let btn_more_close = gtk4::Button::with_label("完成");
        btn_more_close.add_css_class("sheet-pill");
        more_hdr.append(&more_title);
        more_hdr.append(&mk_spacer());
        more_hdr.append(&btn_more_close);
        more_drawer_overlay.append(&more_hdr);

        let more_grid = gtk4::Grid::new();
        more_grid.set_row_spacing(26);
        more_grid.set_column_spacing(16);
        more_grid.set_column_homogeneous(true);
        more_grid.set_row_homogeneous(false);
        more_grid.set_halign(gtk4::Align::Fill);
        more_grid.set_valign(gtk4::Align::Start);
        more_grid.set_vexpand(false);
        more_grid.set_margin_top(20);

        let more_items = [
            (CameraMode::Pro, "pro", "专业"),
            (CameraMode::HiRes, "hires", "超清 50MP"),
            (CameraMode::Fisheye150, "fisheye150", "150° 超广角"),
            (CameraMode::FisheyeCircle, "fisheye_circle", "圆形鱼眼"),
            (CameraMode::Microscope, "microscope", "显微镜"),
            (CameraMode::Macro, "macro", "超级微距"),
            (CameraMode::Movie, "movie", "电影 21:9"),
            (CameraMode::Timelapse, "timelapse", "延时摄影"),
        ];
        let mut more_tiles: Vec<(gtk4::Button, gtk4::Box, gtk4::Label, CameraMode)> = Vec::new();
        for (idx, (mode, icon_key, title)) in more_items.into_iter().enumerate() {
            let tile_box = gtk4::Box::new(gtk4::Orientation::Vertical, 8);
            tile_box.set_halign(gtk4::Align::Center);
            tile_box.set_valign(gtk4::Align::Start);
            tile_box.set_vexpand(false);
            let icon_box = gtk4::Box::new(gtk4::Orientation::Horizontal, 0);
            icon_box.add_css_class("more-tile-icon-box");
            icon_box.set_size_request(82, 82);
            icon_box.set_hexpand(false);
            icon_box.set_vexpand(false);
            icon_box.set_halign(gtk4::Align::Center);
            icon_box.set_valign(gtk4::Align::Center);
            let ic = make_svg_image(&svg_more_mode(icon_key), 42);
            ic.set_halign(gtk4::Align::Center);
            ic.set_valign(gtk4::Align::Center);
            ic.set_hexpand(true);
            ic.set_vexpand(false);
            icon_box.append(&ic);
            let lbl = gtk4::Label::new(Some(title));
            lbl.add_css_class("more-tile-label");
            lbl.set_halign(gtk4::Align::Center);
            lbl.set_vexpand(false);
            tile_box.append(&icon_box);
            tile_box.append(&lbl);

            let btn = gtk4::Button::new();
            btn.add_css_class("more-tile");
            btn.set_vexpand(false);
            btn.set_valign(gtk4::Align::Start);
            btn.set_child(Some(&tile_box));
            more_grid.attach(&btn, (idx % 3) as i32, (idx / 3) as i32, 1, 1);
            more_tiles.push((btn, icon_box, lbl, mode));
        }
        more_drawer_overlay.append(&more_grid);
        app_overlay.add_overlay(&more_drawer_overlay);

        // =====================================================================
        // LAYER 4: FULL-SCREEN INTERACTIVE PHOTO & VIDEO GALLERY VIEWER
        // =====================================================================
        let on_gallery_deleted: Rc<dyn Fn()> = {
            let td = Rc::clone(&thumb_data);
            let ta = thumb_area.clone();
            Rc::new(move || {
                let next = list_saved_photos()
                    .first()
                    .and_then(|f| SquareThumb::from_file(f));
                *td.borrow_mut() = next;
                ta.queue_draw();
            })
        };
        let gallery_viewer = GalleryOverlay::build(media_dir(), on_gallery_deleted);
        app_overlay.add_overlay(&gallery_viewer.root);

        window.set_content(Some(&app_overlay));

        // =====================================================================
        // CENTRAL REACTIVE `refresh_ui` (ZERO RE-ENTRANT REFCELL BORROWS!)
        // =====================================================================
        let mode_entries_rc = Rc::new(mode_entries);
        let more_tiles_rc = Rc::new(more_tiles);
        let filter_btns_rc = Rc::new(filter_btns);
        let asp_btns_rc = Rc::new(asp_btns);
        let timer_btns_rc = Rc::new(timer_btns);

        let refresh_ui: Rc<dyn Fn()> = {
            let ui_state = Rc::clone(&ui_state);
            let active_drawer = Rc::clone(&active_drawer);
            let active_pro_param = Rc::clone(&active_pro_param);
            let hud_state = Rc::clone(&hud_state);
            let shutter_vis = Rc::clone(&shutter_vis);
            let vf_aspect = vf_aspect.clone();
            let vf_overlay = vf_overlay.clone();
            let full_bleed_zoom_holder = full_bleed_zoom_holder.clone();
            let vf_bottom_stack = vf_bottom_stack.clone();
            let top_bar = top_bar.clone();
            let bottom_deck = bottom_deck.clone();
            let img_flash = img_flash.clone();
            let btn_hdr = btn_hdr.clone();
            let img_hdr = img_hdr.clone();
            let btn_eis = btn_eis.clone();
            let img_eis = img_eis.clone();
            let btn_pro_raw = btn_pro_raw.clone();
            let img_pro_raw = img_pro_raw.clone();
            let btn_ai = btn_ai.clone();
            let img_ai = img_ai.clone();
            let btn_video_spec = btn_video_spec.clone();
            let btn_pro_hist = btn_pro_hist.clone();
            let img_pro_hist = img_pro_hist.clone();
            let btn_filter = btn_filter.clone();
            let img_filter = img_filter.clone();
            let btn_pro_peak = btn_pro_peak.clone();
            let img_pro_peak = img_pro_peak.clone();
            let img_top_more = img_top_more.clone();
            let video_spec_sheet = video_spec_sheet.clone();
            let filter_sheet = filter_sheet.clone();
            let top_more_sheet = top_more_sheet.clone();
            let more_drawer_overlay = more_drawer_overlay.clone();
            let btn_res_720 = btn_res_720.clone();
            let btn_res_1080 = btn_res_1080.clone();
            let btn_res_4k = btn_res_4k.clone();
            let btn_res_21x9_1080 = btn_res_21x9_1080.clone();
            let btn_res_21x9_4k = btn_res_21x9_4k.clone();
            let fps_title = fps_title.clone();
            let fps_row = fps_row.clone();
            let btn_fps_30 = btn_fps_30.clone();
            let btn_fps_60 = btn_fps_60.clone();
            let btn_codec_hevc = btn_codec_hevc.clone();
            let btn_codec_h264 = btn_codec_h264.clone();
            let btn_audio_toggle = btn_audio_toggle.clone();
            let btn_set_grid = btn_set_grid.clone();
            let btn_set_level = btn_set_level.clone();
            let btn_set_mirror = btn_set_mirror.clone();
            let btn_set_format = btn_set_format.clone();
            let btn_set_zebra = btn_set_zebra.clone();
            let btn_set_debug = btn_set_debug.clone();
            let debug_hud_lbl = debug_hud_lbl.clone();
            let micro_sub_box = micro_sub_box.clone();
            let btn_micro_photo = btn_micro_photo.clone();
            let btn_micro_video = btn_micro_video.clone();
            let zoom_capsule = zoom_capsule.clone();
            let btn_z_06 = btn_z_06.clone();
            let btn_z_1x = btn_z_1x.clone();
            let btn_z_2x = btn_z_2x.clone();
            let btn_z_5x = btn_z_5x.clone();
            let btn_z_20x = btn_z_20x.clone();
            let btn_z_40x = btn_z_40x.clone();
            let btn_z_m1 = btn_z_m1.clone();
            let btn_z_m2 = btn_z_m2.clone();
            let pro_deck = pro_deck.clone();
            let pro_slider_row = pro_slider_row.clone();
            let btn_p_iso = btn_p_iso.clone();
            let btn_p_shutter = btn_p_shutter.clone();
            let btn_p_ev = btn_p_ev.clone();
            let btn_p_wb = btn_p_wb.clone();
            let btn_p_focus = btn_p_focus.clone();
            let shutter_area = shutter_area.clone();
            let img_flip = img_flip.clone();
            let hud_area = hud_area.clone();
            let mode_entries_rc = Rc::clone(&mode_entries_rc);
            let more_tiles_rc = Rc::clone(&more_tiles_rc);
            let filter_btns_rc = Rc::clone(&filter_btns_rc);
            let asp_btns_rc = Rc::clone(&asp_btns_rc);
            let timer_btns_rc = Rc::clone(&timer_btns_rc);

            Rc::new(move || {
                // Clone immutable snapshot immediately so RefCell is NEVER held across UI calls
                let st = ui_state.borrow().clone();
                let drawer = *active_drawer.borrow();
                let aspect = st.effective_aspect();
                let is_video_ui = st.mode.is_video_mode();
                let is_pro = st.mode == CameraMode::Pro;
                let is_micro = st.mode == CameraMode::Microscope;
                let is_macro = st.mode == CameraMode::Macro;
                let is_street = st.mode == CameraMode::Street;
                let is_portrait = st.mode == CameraMode::Portrait;
                let is_hires = st.mode == CameraMode::HiRes;
                let is_front = st.focal == FocalPreset::Front1x;
                let is_fisheye =
                    matches!(st.mode, CameraMode::Fisheye150 | CameraMode::FisheyeCircle);
                let is_movie = st.mode == CameraMode::Movie;

                // 1. Mode-Dependent Viewfinder Geometry (Photo 4:3 boxed vs Video 16:9 tall!)
                vf_aspect.set_ratio(aspect.portrait_ratio());
                let full_bleed = matches!(
                    aspect,
                    AspectRatio::Ratio16x9 | AspectRatio::Ratio21x9 | AspectRatio::Full
                );
                match aspect {
                    AspectRatio::Ratio4x3 => {
                        vf_aspect.set_yalign(0.0);
                        vf_aspect.set_margin_top(78);
                        vf_aspect.set_margin_bottom(0);
                    }
                    AspectRatio::Ratio1x1 => {
                        vf_aspect.set_yalign(0.5);
                        vf_aspect.set_margin_top(78);
                        vf_aspect.set_margin_bottom(if is_pro { 300 } else { 240 });
                    }
                    AspectRatio::Ratio16x9 => {
                        vf_aspect.set_yalign(0.0);
                        vf_aspect.set_margin_top(0);
                        vf_aspect.set_margin_bottom(0);
                    }
                    AspectRatio::Ratio21x9 | AspectRatio::Full => {
                        vf_aspect.set_yalign(0.5);
                        vf_aspect.set_margin_top(0);
                        vf_aspect.set_margin_bottom(0);
                    }
                }
                // Keep the zoom / microscope pill mathematically above the bottom deck in
                // full-bleed modes (16:9 / 21:9 / Full) and inside the viewfinder in 4:3 / 1:1.
                if full_bleed {
                    if vf_bottom_stack.parent().as_ref()
                        != Some(full_bleed_zoom_holder.upcast_ref::<gtk4::Widget>())
                    {
                        vf_overlay.remove_overlay(&vf_bottom_stack);
                        full_bleed_zoom_holder.append(&vf_bottom_stack);
                    }
                    vf_bottom_stack.set_margin_bottom(0);
                    top_bar.remove_css_class("top-bar-solid");
                    top_bar.add_css_class("top-bar-translucent");
                    bottom_deck.remove_css_class("bottom-deck-solid");
                    bottom_deck.add_css_class("bottom-deck-translucent");
                } else {
                    if vf_bottom_stack.parent().as_ref()
                        != Some(vf_overlay.upcast_ref::<gtk4::Widget>())
                    {
                        full_bleed_zoom_holder.remove(&vf_bottom_stack);
                        vf_overlay.add_overlay(&vf_bottom_stack);
                    }
                    vf_bottom_stack.set_margin_bottom(16);
                    top_bar.remove_css_class("top-bar-translucent");
                    top_bar.add_css_class("top-bar-solid");
                    bottom_deck.remove_css_class("bottom-deck-translucent");
                    bottom_deck.add_css_class("bottom-deck-solid");
                }

                // 2. Sync HUD overlay state
                {
                    let mut h = hud_state.borrow_mut();
                    h.mode = st.mode;
                    h.grid = st.grid;
                    h.show_level = (st.pro.show_level || is_pro) && !is_micro;
                    h.show_histogram = st.pro.show_histogram && is_pro;
                    h.ae_af_locked = st.ae_af_locked;
                    h.ev_bias = st.pro.ev_bias;
                }
                hud_area.queue_draw();

                // 3. Top Bar Icons (Distinct per Photo / Video / Pro / Microscope!)
                if is_micro {
                    let on = st.flash == FlashMode::Torch && st.microscope_torch_ratio > 0.01;
                    set_svg_image(&img_flash, &svg_ring_light(on), 32);
                } else {
                    let svg = match st.flash {
                        FlashMode::Off => svg_flash_off(),
                        FlashMode::Auto => svg_flash_auto(),
                        FlashMode::On => svg_flash_on(),
                        FlashMode::Torch => svg_flash_torch(),
                    };
                    set_svg_image(&img_flash, &svg, 32);
                }

                btn_hdr.set_visible(!is_video_ui && !is_pro);
                set_svg_image(&img_hdr, &svg_hdr(st.hdr_enabled), 36);

                btn_eis.set_visible(is_video_ui);
                set_svg_image(&img_eis, &svg_eis_steady(st.eis_enabled), 32);

                btn_pro_raw.set_visible(is_pro);
                let raw_on = matches!(
                    st.pro.still_format,
                    StillFormat::RawPlusJpeg | StillFormat::DngRaw
                );
                set_svg_image(&img_pro_raw, &svg_raw_badge(raw_on), 38);

                btn_ai.set_visible(!is_video_ui && !is_pro);
                set_svg_image(&img_ai, &svg_ai(st.ai_scene), 36);

                btn_video_spec.set_visible(is_video_ui);
                btn_video_spec.set_label(&st.video_profile.compact_badge());
                if drawer == ActiveDrawer::VideoSpec {
                    btn_video_spec.add_css_class("active");
                } else {
                    btn_video_spec.remove_css_class("active");
                }

                btn_pro_hist.set_visible(is_pro);
                set_svg_image(&img_pro_hist, &svg_histogram(st.pro.show_histogram), 32);

                btn_filter.set_visible(!is_pro);
                let filter_on =
                    drawer == ActiveDrawer::Filters || st.filter != ColorFilter::Original;
                set_svg_image(&img_filter, &svg_filter_rings(filter_on), 32);

                btn_pro_peak.set_visible(is_pro);
                set_svg_image(&img_pro_peak, &svg_peaking(st.pro.focus_peaking), 32);

                set_svg_image(
                    &img_top_more,
                    &svg_chevron_more(drawer == ActiveDrawer::TopMore),
                    32,
                );

                // 4. Dropdown Sheets Visibility & Active States
                video_spec_sheet.set_visible(drawer == ActiveDrawer::VideoSpec && is_video_ui);
                filter_sheet.set_visible(drawer == ActiveDrawer::Filters);
                top_more_sheet.set_visible(drawer == ActiveDrawer::TopMore);
                more_drawer_overlay.set_visible(drawer == ActiveDrawer::MoreModes);

                let set_active = |b: &gtk4::Button, on: bool| {
                    if on {
                        b.add_css_class("active");
                    } else {
                        b.remove_css_class("active");
                    }
                };
                btn_res_720.set_visible(!is_movie);
                btn_res_1080.set_visible(!is_movie);
                btn_res_4k.set_visible(!is_movie);
                btn_res_21x9_1080.set_visible(is_movie);
                btn_res_21x9_4k.set_visible(is_movie);
                fps_title.set_visible(!is_movie);
                fps_row.set_visible(!is_movie);

                set_active(&btn_res_720, st.video_profile.height == 720);
                set_active(&btn_res_1080, st.video_profile.height == 1080);
                set_active(&btn_res_4k, st.video_profile.height == 2160);
                set_active(&btn_res_21x9_1080, st.video_profile.height == 1088);
                set_active(&btn_res_21x9_4k, st.video_profile.height == 1632);
                set_active(&btn_fps_30, st.video_profile.fps == 30);
                set_active(&btn_fps_60, st.video_profile.fps == 60);
                set_active(&btn_codec_hevc, st.video_profile.codec == VideoCodec::Hevc);
                set_active(&btn_codec_h264, st.video_profile.codec == VideoCodec::H264);
                btn_audio_toggle.set_label(if st.audio_enabled {
                    "收音 开"
                } else {
                    "收音 关"
                });
                set_active(&btn_audio_toggle, st.audio_enabled);

                for (b, f) in filter_btns_rc.iter() {
                    set_active(b, st.filter == *f);
                }
                for (b, a) in asp_btns_rc.iter() {
                    set_active(b, st.aspect == *a);
                }
                for (b, s) in timer_btns_rc.iter() {
                    set_active(b, st.timer_sec == *s);
                }
                btn_set_grid.set_label(&format!("参考线: {}", st.grid.label()));
                set_active(&btn_set_grid, st.grid != GridStyle::Off);
                set_active(&btn_set_level, st.pro.show_level);
                set_active(&btn_set_mirror, st.mirror_front);
                btn_set_format.set_label(match st.pro.still_format {
                    StillFormat::RawPlusJpeg => "格式: RAW+JPG",
                    StillFormat::DngRaw => "格式: RAW",
                    _ => "格式: JPG",
                });
                set_active(&btn_set_format, raw_on);
                set_active(&btn_set_zebra, st.pro.zebra_highlights);
                set_active(&btn_set_debug, st.show_debug_hud);
                debug_hud_lbl.set_visible(st.show_debug_hud);

                // 5. Floating Zoom Capsule & Microscope Sub-Mode
                micro_sub_box.set_visible(is_micro);
                set_active(&btn_micro_photo, !st.microscope_video);
                set_active(&btn_micro_video, st.microscope_video);

                zoom_capsule.set_visible(!is_front && !is_fisheye);
                btn_z_06.set_visible(
                    !is_front && !is_micro && !is_macro && !is_portrait && !is_fisheye,
                );
                btn_z_1x.set_visible(!is_front && !is_micro && !is_macro && !is_fisheye);
                btn_z_2x
                    .set_visible(!is_front && !is_micro && !is_macro && !is_fisheye && !is_hires);
                btn_z_5x.set_visible(
                    !is_front && !is_micro && !is_macro && !is_portrait && !is_fisheye && !is_hires,
                );
                btn_z_20x.set_visible(is_micro);
                btn_z_40x.set_visible(is_micro);
                btn_z_m1.set_visible(is_macro);
                btn_z_m2.set_visible(is_macro);

                if is_street {
                    btn_z_06.set_label("15mm");
                    btn_z_1x.set_label("24mm");
                    btn_z_2x.set_label("50mm");
                    btn_z_5x.set_label("120mm");
                } else {
                    btn_z_06.set_label(if st.focal == FocalPreset::Ultrawide06x {
                        "0.6x"
                    } else {
                        "0.6"
                    });
                    btn_z_1x.set_label(if st.focal == FocalPreset::Wide1x {
                        "1x"
                    } else {
                        "1"
                    });
                    btn_z_2x.set_label(if st.focal == FocalPreset::Crop2x {
                        "2x"
                    } else {
                        "2"
                    });
                    btn_z_5x.set_label(if st.focal == FocalPreset::Zoom5x {
                        "5x"
                    } else {
                        "5"
                    });
                }
                set_active(&btn_z_06, st.focal == FocalPreset::Ultrawide06x);
                set_active(&btn_z_1x, st.focal == FocalPreset::Wide1x);
                set_active(&btn_z_2x, st.focal == FocalPreset::Crop2x);
                set_active(&btn_z_5x, st.focal == FocalPreset::Zoom5x);
                set_active(&btn_z_20x, st.focal == FocalPreset::Microscope20x);
                set_active(&btn_z_40x, st.focal == FocalPreset::Microscope40x);
                set_active(&btn_z_m1, st.focal == FocalPreset::Macro1x);
                set_active(&btn_z_m2, st.focal == FocalPreset::Macro2x);

                // 6. Pro Manual Strip
                pro_deck.set_visible(is_pro);
                if !is_pro {
                    active_pro_param.set(None);
                    pro_slider_row.set_visible(false);
                }
                let ap = active_pro_param.get();
                set_active(&btn_p_iso, ap == Some(ProParam::Iso));
                set_active(&btn_p_shutter, ap == Some(ProParam::Shutter));
                set_active(&btn_p_ev, ap == Some(ProParam::Ev));
                set_active(&btn_p_wb, ap == Some(ProParam::Wb));
                set_active(&btn_p_focus, ap == Some(ProParam::Focus));
                if let Some(iso) = st.pro.iso {
                    set_pro_btn_text(&btn_p_iso, "ISO", &iso.to_string());
                } else {
                    set_pro_btn_text(&btn_p_iso, "ISO", "AUTO");
                }
                if let Some(us) = st.pro.exposure_us {
                    set_pro_btn_text(&btn_p_shutter, "S", &format_shutter_speed(us));
                } else {
                    set_pro_btn_text(&btn_p_shutter, "S", "AUTO");
                }
                set_pro_btn_text(&btn_p_ev, "EV", &format!("{:+.1}", st.pro.ev_bias));
                match st.pro.wb_kelvin {
                    Some(k) => set_pro_btn_text(&btn_p_wb, "WB", &format!("{k}K")),
                    None => set_pro_btn_text(&btn_p_wb, "WB", "AUTO"),
                }
                match st.pro.manual_focus_pos {
                    Some(p) => set_pro_btn_text(&btn_p_focus, "MF", &p.to_string()),
                    None => set_pro_btn_text(&btn_p_focus, "AF", "AUTO"),
                }

                // 7. Borderless Mode Strip + Realme Yellow Dot
                let is_more_mode = matches!(
                    st.mode,
                    CameraMode::HiRes
                        | CameraMode::Fisheye150
                        | CameraMode::FisheyeCircle
                        | CameraMode::Microscope
                        | CameraMode::Macro
                        | CameraMode::Movie
                        | CameraMode::Timelapse
                );
                for (b, dot, m_opt) in mode_entries_rc.iter() {
                    let active = match m_opt {
                        Some(m) => st.mode == *m,
                        None => is_more_mode || drawer == ActiveDrawer::MoreModes,
                    };
                    set_active(b, active);
                    if active {
                        dot.remove_css_class("mode-dot-idle");
                        dot.add_css_class("mode-dot-active");
                    } else {
                        dot.remove_css_class("mode-dot-active");
                        dot.add_css_class("mode-dot-idle");
                    }
                    if m_opt.is_none() {
                        b.set_label(if is_more_mode {
                            if st.mode == CameraMode::HiRes {
                                hires_mp_label(st.focal)
                            } else {
                                st.mode.label()
                            }
                        } else {
                            "更多"
                        });
                    }
                }
                for (_, icon_box, lbl, mode) in more_tiles_rc.iter() {
                    if *mode == CameraMode::HiRes {
                        lbl.set_text(if is_front {
                            "超清 32MP"
                        } else {
                            "超清 50MP"
                        });
                    }
                    if st.mode == *mode {
                        icon_box.add_css_class("active");
                    } else {
                        icon_box.remove_css_class("active");
                    }
                }

                // 8. Custom Cairo Shutter Visual + Flip/Snap Side Icon
                {
                    let mut sv = shutter_vis.borrow_mut();
                    sv.is_video = st.is_video_shutter();
                    sv.recording = st.recording;
                    sv.night_mode = st.mode == CameraMode::Night;
                }
                shutter_area.queue_draw();
                if st.recording {
                    set_svg_image(&img_flip, &svg_video_snap(), 32);
                } else {
                    set_svg_image(&img_flip, &svg_flip_camera(), 32);
                }
            })
        };

        let show_toast: Rc<dyn Fn(String)> = {
            let toast_lbl = toast_lbl.clone();
            let toast_deadline = Rc::clone(&toast_deadline);
            Rc::new(move |msg: String| {
                toast_lbl.set_text(&msg);
                toast_lbl.set_visible(true);
                toast_deadline.set(Some(Instant::now() + Duration::from_millis(2100)));
            })
        };

        let sync_worker: Rc<dyn Fn()> = {
            let ui_state = Rc::clone(&ui_state);
            let cmd_tx = cmd_tx.clone();
            Rc::new(move || {
                let st = ui_state.borrow().clone();
                let _ = cmd_tx.send(WorkerCommand::SyncState(Box::new(st)));
            })
        };

        // =====================================================================
        // SIGNAL WIRING (ALL STRICTLY SCOPED — ZERO RE-ENTRANT BORROWS!)
        // =====================================================================

        // Top Bar: Flash / Microscope Ring Light
        {
            let ui_state = Rc::clone(&ui_state);
            let sync_worker = Rc::clone(&sync_worker);
            let refresh_ui = Rc::clone(&refresh_ui);
            let show_toast = Rc::clone(&show_toast);
            btn_flash.connect_clicked(move |_| {
                let msg = {
                    let mut st = ui_state.borrow_mut();
                    if st.mode == CameraMode::Microscope {
                        st.cycle_microscope_torch();
                        if st.microscope_torch_ratio <= 0.01 {
                            "显微补光灯: 关".to_string()
                        } else {
                            format!(
                                "显微补光灯: {}%",
                                (st.microscope_torch_ratio * 100.0).round() as u32
                            )
                        }
                    } else if st.mode.is_video_mode() {
                        st.flash = if st.flash == FlashMode::Torch {
                            FlashMode::Off
                        } else {
                            FlashMode::Torch
                        };
                        if st.flash == FlashMode::Torch {
                            "录像补光灯: 开".into()
                        } else {
                            "录像补光灯: 关".into()
                        }
                    } else {
                        st.flash = match st.flash {
                            FlashMode::Off => FlashMode::Auto,
                            FlashMode::Auto => FlashMode::On,
                            FlashMode::On => FlashMode::Torch,
                            FlashMode::Torch => FlashMode::Off,
                        };
                        match st.flash {
                            FlashMode::Off => "闪光灯: 关".into(),
                            FlashMode::Auto => "闪光灯: 自动".into(),
                            FlashMode::On => "闪光灯: 开".into(),
                            FlashMode::Torch => "闪光灯: 常亮".into(),
                        }
                    }
                };
                sync_worker();
                show_toast(msg);
                refresh_ui();
            });
        }

        // Top Bar: HDR
        {
            let ui_state = Rc::clone(&ui_state);
            let sync_worker = Rc::clone(&sync_worker);
            let refresh_ui = Rc::clone(&refresh_ui);
            let show_toast = Rc::clone(&show_toast);
            btn_hdr.connect_clicked(move |_| {
                let on = {
                    let mut st = ui_state.borrow_mut();
                    st.hdr_enabled = !st.hdr_enabled;
                    st.hdr_enabled
                };
                sync_worker();
                show_toast(if on { "HDR: 自动开启" } else { "HDR: 关" }.into());
                refresh_ui();
            });
        }

        // Top Bar: Video Ultra Steady EIS
        {
            let ui_state = Rc::clone(&ui_state);
            let sync_worker = Rc::clone(&sync_worker);
            let refresh_ui = Rc::clone(&refresh_ui);
            let show_toast = Rc::clone(&show_toast);
            btn_eis.connect_clicked(move |_| {
                let on = {
                    let mut st = ui_state.borrow_mut();
                    st.eis_enabled = !st.eis_enabled;
                    st.eis_enabled
                };
                sync_worker();
                show_toast(
                    if on {
                        "超级防抖: 开"
                    } else {
                        "超级防抖: 关"
                    }
                    .into(),
                );
                refresh_ui();
            });
        }

        // Top Bar: AI Scene
        {
            let ui_state = Rc::clone(&ui_state);
            let sync_worker = Rc::clone(&sync_worker);
            let refresh_ui = Rc::clone(&refresh_ui);
            let show_toast = Rc::clone(&show_toast);
            btn_ai.connect_clicked(move |_| {
                let on = {
                    let mut st = ui_state.borrow_mut();
                    st.ai_scene = !st.ai_scene;
                    st.ai_scene
                };
                sync_worker();
                show_toast(
                    if on {
                        "AI 炫彩场景: 开"
                    } else {
                        "AI 炫彩场景: 关"
                    }
                    .into(),
                );
                refresh_ui();
            });
        }

        // Top Bar: Pro RAW / Histogram / Peaking
        {
            let ui_state = Rc::clone(&ui_state);
            let sync_worker = Rc::clone(&sync_worker);
            let refresh_ui = Rc::clone(&refresh_ui);
            let show_toast = Rc::clone(&show_toast);
            btn_pro_raw.connect_clicked(move |_| {
                let raw_on = {
                    let mut st = ui_state.borrow_mut();
                    st.pro.still_format = match st.pro.still_format {
                        StillFormat::RawPlusJpeg => StillFormat::Jpeg,
                        _ => StillFormat::RawPlusJpeg,
                    };
                    st.pro.still_format == StillFormat::RawPlusJpeg
                };
                sync_worker();
                show_toast(
                    if raw_on {
                        "RAW + JPG 无损格式已开启"
                    } else {
                        "仅保存 JPG 格式"
                    }
                    .into(),
                );
                refresh_ui();
            });
        }
        {
            let ui_state = Rc::clone(&ui_state);
            let refresh_ui = Rc::clone(&refresh_ui);
            btn_pro_hist.connect_clicked(move |_| {
                {
                    let mut st = ui_state.borrow_mut();
                    st.pro.show_histogram = !st.pro.show_histogram;
                }
                refresh_ui();
            });
        }
        {
            let ui_state = Rc::clone(&ui_state);
            let sync_worker = Rc::clone(&sync_worker);
            let refresh_ui = Rc::clone(&refresh_ui);
            let show_toast = Rc::clone(&show_toast);
            btn_pro_peak.connect_clicked(move |_| {
                let on = {
                    let mut st = ui_state.borrow_mut();
                    st.pro.focus_peaking = !st.pro.focus_peaking;
                    st.pro.focus_peaking
                };
                sync_worker();
                show_toast(
                    if on {
                        "峰值对焦辅助: 开"
                    } else {
                        "峰值对焦辅助: 关"
                    }
                    .into(),
                );
                refresh_ui();
            });
        }

        // Top Bar Drawer Toggles (Video Spec, Filters, Top More)
        for (btn, target) in [
            (btn_video_spec.clone(), ActiveDrawer::VideoSpec),
            (btn_filter.clone(), ActiveDrawer::Filters),
            (btn_top_more.clone(), ActiveDrawer::TopMore),
        ] {
            let active_drawer = Rc::clone(&active_drawer);
            let refresh_ui = Rc::clone(&refresh_ui);
            btn.connect_clicked(move |_| {
                let cur = *active_drawer.borrow();
                *active_drawer.borrow_mut() = if cur == target {
                    ActiveDrawer::None
                } else {
                    target
                };
                refresh_ui();
            });
        }

        // Video Spec 2-Row Resolution x FPS Sheet
        for (btn, target_h) in [
            (btn_res_720.clone(), 720u32),
            (btn_res_1080.clone(), 1080u32),
            (btn_res_4k.clone(), 2160u32),
            (btn_res_21x9_1080.clone(), 1088u32),
            (btn_res_21x9_4k.clone(), 1632u32),
        ] {
            let ui_state = Rc::clone(&ui_state);
            let sync_worker = Rc::clone(&sync_worker);
            let refresh_ui = Rc::clone(&refresh_ui);
            let show_toast = Rc::clone(&show_toast);
            btn.connect_clicked(move |_| {
                let label = {
                    let mut st = ui_state.borrow_mut();
                    let fps = if target_h == 1088 || target_h == 1632 {
                        24
                    } else {
                        st.video_profile.fps
                    };
                    st.video_profile =
                        VideoProfile::from_res_fps(target_h, fps, st.video_profile.codec);
                    st.video_profile.short_label()
                };
                sync_worker();
                show_toast(format!("录像规格: {label}"));
                refresh_ui();
            });
        }
        for (btn, target_fps) in [(btn_fps_30.clone(), 30u32), (btn_fps_60.clone(), 60u32)] {
            let ui_state = Rc::clone(&ui_state);
            let sync_worker = Rc::clone(&sync_worker);
            let refresh_ui = Rc::clone(&refresh_ui);
            let show_toast = Rc::clone(&show_toast);
            btn.connect_clicked(move |_| {
                let label = {
                    let mut st = ui_state.borrow_mut();
                    let h = match st.video_profile.height {
                        720 | 1080 | 2160 => st.video_profile.height,
                        _ => 1080,
                    };
                    st.video_profile =
                        VideoProfile::from_res_fps(h, target_fps, st.video_profile.codec);
                    st.video_profile.short_label()
                };
                sync_worker();
                show_toast(format!("录像规格: {label}"));
                refresh_ui();
            });
        }
        for (btn, codec) in [
            (btn_codec_hevc.clone(), VideoCodec::Hevc),
            (btn_codec_h264.clone(), VideoCodec::H264),
        ] {
            let ui_state = Rc::clone(&ui_state);
            let sync_worker = Rc::clone(&sync_worker);
            let refresh_ui = Rc::clone(&refresh_ui);
            btn.connect_clicked(move |_| {
                {
                    let mut st = ui_state.borrow_mut();
                    st.video_profile.codec = codec;
                }
                sync_worker();
                refresh_ui();
            });
        }
        {
            let ui_state = Rc::clone(&ui_state);
            let sync_worker = Rc::clone(&sync_worker);
            let refresh_ui = Rc::clone(&refresh_ui);
            btn_audio_toggle.connect_clicked(move |_| {
                {
                    let mut st = ui_state.borrow_mut();
                    st.audio_enabled = !st.audio_enabled;
                }
                sync_worker();
                refresh_ui();
            });
        }

        // Filter Ribbon
        for (b, f) in filter_btns_rc.iter() {
            let filter = *f;
            let ui_state = Rc::clone(&ui_state);
            let sync_worker = Rc::clone(&sync_worker);
            let refresh_ui = Rc::clone(&refresh_ui);
            b.connect_clicked(move |_| {
                {
                    ui_state.borrow_mut().filter = filter;
                }
                sync_worker();
                refresh_ui();
            });
        }

        // Top More Drawer: Aspect Ratio, Timer, Grid, Level, Mirror, Format, Zebra, Debug
        for (b, a) in asp_btns_rc.iter() {
            let asp = *a;
            let ui_state = Rc::clone(&ui_state);
            let active_drawer = Rc::clone(&active_drawer);
            let sync_worker = Rc::clone(&sync_worker);
            let refresh_ui = Rc::clone(&refresh_ui);
            b.connect_clicked(move |_| {
                {
                    ui_state.borrow_mut().aspect = asp;
                }
                *active_drawer.borrow_mut() = ActiveDrawer::None;
                sync_worker();
                refresh_ui();
            });
        }
        for (b, sec) in timer_btns_rc.iter() {
            let s = *sec;
            let ui_state = Rc::clone(&ui_state);
            let refresh_ui = Rc::clone(&refresh_ui);
            b.connect_clicked(move |_| {
                {
                    ui_state.borrow_mut().timer_sec = s;
                }
                refresh_ui();
            });
        }
        {
            let ui_state = Rc::clone(&ui_state);
            let refresh_ui = Rc::clone(&refresh_ui);
            btn_set_grid.connect_clicked(move |_| {
                {
                    let mut st = ui_state.borrow_mut();
                    st.grid = st.grid.next();
                }
                refresh_ui();
            });
        }
        {
            let ui_state = Rc::clone(&ui_state);
            let refresh_ui = Rc::clone(&refresh_ui);
            btn_set_level.connect_clicked(move |_| {
                {
                    let mut st = ui_state.borrow_mut();
                    st.pro.show_level = !st.pro.show_level;
                }
                refresh_ui();
            });
        }
        {
            let ui_state = Rc::clone(&ui_state);
            let sync_worker = Rc::clone(&sync_worker);
            let refresh_ui = Rc::clone(&refresh_ui);
            btn_set_mirror.connect_clicked(move |_| {
                {
                    let mut st = ui_state.borrow_mut();
                    st.mirror_front = !st.mirror_front;
                }
                sync_worker();
                refresh_ui();
            });
        }
        {
            let ui_state = Rc::clone(&ui_state);
            let sync_worker = Rc::clone(&sync_worker);
            let refresh_ui = Rc::clone(&refresh_ui);
            btn_set_format.connect_clicked(move |_| {
                {
                    let mut st = ui_state.borrow_mut();
                    st.pro.still_format = match st.pro.still_format {
                        StillFormat::Jpeg => StillFormat::RawPlusJpeg,
                        StillFormat::RawPlusJpeg => StillFormat::DngRaw,
                        _ => StillFormat::Jpeg,
                    };
                }
                sync_worker();
                refresh_ui();
            });
        }
        {
            let ui_state = Rc::clone(&ui_state);
            let sync_worker = Rc::clone(&sync_worker);
            let refresh_ui = Rc::clone(&refresh_ui);
            btn_set_zebra.connect_clicked(move |_| {
                {
                    let mut st = ui_state.borrow_mut();
                    st.pro.zebra_highlights = !st.pro.zebra_highlights;
                }
                sync_worker();
                refresh_ui();
            });
        }
        {
            let ui_state = Rc::clone(&ui_state);
            let refresh_ui = Rc::clone(&refresh_ui);
            btn_set_debug.connect_clicked(move |_| {
                {
                    let mut st = ui_state.borrow_mut();
                    st.show_debug_hud = !st.show_debug_hud;
                }
                refresh_ui();
            });
        }

        // Floating Zoom Capsule & Microscope Sub-Mode
        for (btn, preset) in [
            (btn_z_06.clone(), FocalPreset::Ultrawide06x),
            (btn_z_1x.clone(), FocalPreset::Wide1x),
            (btn_z_2x.clone(), FocalPreset::Crop2x),
            (btn_z_5x.clone(), FocalPreset::Zoom5x),
            (btn_z_20x.clone(), FocalPreset::Microscope20x),
            (btn_z_40x.clone(), FocalPreset::Microscope40x),
            (btn_z_m1.clone(), FocalPreset::Macro1x),
            (btn_z_m2.clone(), FocalPreset::Macro2x),
        ] {
            let ui_state = Rc::clone(&ui_state);
            let sync_worker = Rc::clone(&sync_worker);
            let refresh_ui = Rc::clone(&refresh_ui);
            btn.connect_clicked(move |_| {
                {
                    let _ = ui_state.borrow_mut().set_focal(preset);
                }
                sync_worker();
                refresh_ui();
            });
        }
        for (btn, is_vid) in [
            (btn_micro_photo.clone(), false),
            (btn_micro_video.clone(), true),
        ] {
            let ui_state = Rc::clone(&ui_state);
            let sync_worker = Rc::clone(&sync_worker);
            let refresh_ui = Rc::clone(&refresh_ui);
            btn.connect_clicked(move |_| {
                {
                    ui_state.borrow_mut().microscope_video = is_vid;
                }
                sync_worker();
                refresh_ui();
            });
        }

        // Pro Parameter Buttons + Slider (1:1 RMX3301 stock photographic stops:
        // ISO 100..6400 1/3-EV, Shutter 1/8000s..32s, EV -3.0..+3.0, WB 2000..8000K, MF 0..1023)
        let slider_guard = Rc::new(Cell::new(false));
        for (btn, param, title, min, max) in [
            (
                btn_p_iso.clone(),
                ProParam::Iso,
                "ISO",
                0.0,
                (PRO_ISO_STEPS.len() - 1) as f64,
            ),
            (
                btn_p_shutter.clone(),
                ProParam::Shutter,
                "快门",
                0.0,
                (PRO_SHUTTER_US_STEPS.len() - 1) as f64,
            ),
            (btn_p_ev.clone(), ProParam::Ev, "曝光", -30.0, 30.0),
            (btn_p_wb.clone(), ProParam::Wb, "色温", 2000.0, 8000.0),
            (btn_p_focus.clone(), ProParam::Focus, "对焦", 0.0, 1023.0),
        ] {
            let active_pro_param = Rc::clone(&active_pro_param);
            let ui_state = Rc::clone(&ui_state);
            let pro_slider_row = pro_slider_row.clone();
            let pro_slider_lbl = pro_slider_lbl.clone();
            let pro_slider = pro_slider.clone();
            let slider_guard = Rc::clone(&slider_guard);
            let refresh_ui = Rc::clone(&refresh_ui);
            btn.connect_clicked(move |_| {
                if active_pro_param.get() == Some(param) {
                    active_pro_param.set(None);
                    pro_slider_row.set_visible(false);
                } else {
                    active_pro_param.set(Some(param));
                    pro_slider_lbl.set_text(title);
                    let st = ui_state.borrow().clone();
                    slider_guard.set(true);
                    pro_slider.set_range(min, max);
                    let val = match param {
                        ProParam::Iso => {
                            nearest_u32_step_index(PRO_ISO_STEPS, st.pro.iso.unwrap_or(200)) as f64
                        }
                        ProParam::Shutter => nearest_u64_step_index(
                            PRO_SHUTTER_US_STEPS,
                            st.pro.exposure_us.unwrap_or(10_000),
                        ) as f64,
                        ProParam::Ev => (st.pro.ev_bias * 10.0) as f64,
                        ProParam::Wb => st.pro.wb_kelvin.unwrap_or(5200) as f64,
                        ProParam::Focus => st.pro.manual_focus_pos.unwrap_or(260) as f64,
                    };
                    pro_slider.set_value(val);
                    slider_guard.set(false);
                    pro_slider_row.set_visible(true);
                }
                refresh_ui();
            });
        }
        {
            let active_pro_param = Rc::clone(&active_pro_param);
            let ui_state = Rc::clone(&ui_state);
            let slider_guard = Rc::clone(&slider_guard);
            let sync_worker = Rc::clone(&sync_worker);
            let refresh_ui = Rc::clone(&refresh_ui);
            pro_slider.connect_value_changed(move |sc| {
                if slider_guard.get() {
                    return;
                }
                let Some(param) = active_pro_param.get() else {
                    return;
                };
                let v = sc.value();
                {
                    let mut st = ui_state.borrow_mut();
                    match param {
                        ProParam::Iso => {
                            let idx = (v.round() as usize).min(PRO_ISO_STEPS.len() - 1);
                            st.pro.iso = Some(PRO_ISO_STEPS[idx]);
                        }
                        ProParam::Shutter => {
                            let idx = (v.round() as usize).min(PRO_SHUTTER_US_STEPS.len() - 1);
                            st.pro.exposure_us = Some(PRO_SHUTTER_US_STEPS[idx]);
                        }
                        ProParam::Ev => st.pro.ev_bias = (v.round() as f32) / 10.0,
                        ProParam::Wb => {
                            let k = ((v / 100.0).round() as u32 * 100).clamp(2000, 8000);
                            st.pro.wb_kelvin = Some(k);
                        }
                        ProParam::Focus => {
                            st.pro.manual_focus_pos = Some((v.round() as u32).min(1023));
                        }
                    }
                }
                sync_worker();
                refresh_ui();
            });
        }
        {
            let active_pro_param = Rc::clone(&active_pro_param);
            let ui_state = Rc::clone(&ui_state);
            let sync_worker = Rc::clone(&sync_worker);
            let refresh_ui = Rc::clone(&refresh_ui);
            btn_pro_auto.connect_clicked(move |_| {
                if let Some(param) = active_pro_param.get() {
                    {
                        let mut st = ui_state.borrow_mut();
                        match param {
                            ProParam::Iso => st.pro.iso = None,
                            ProParam::Shutter => st.pro.exposure_us = None,
                            ProParam::Ev => st.pro.ev_bias = 0.0,
                            ProParam::Wb => st.pro.wb_kelvin = None,
                            ProParam::Focus => st.pro.manual_focus_pos = None,
                        }
                    }
                    sync_worker();
                    refresh_ui();
                }
            });
        }

        // Mode Strip & More Drawer
        for (btn, _, m_opt) in mode_entries_rc.iter() {
            let mode_opt = *m_opt;
            let ui_state = Rc::clone(&ui_state);
            let active_drawer = Rc::clone(&active_drawer);
            let sync_worker = Rc::clone(&sync_worker);
            let refresh_ui = Rc::clone(&refresh_ui);
            btn.connect_clicked(move |_| {
                if let Some(m) = mode_opt {
                    {
                        ui_state.borrow_mut().set_mode(m);
                    }
                    *active_drawer.borrow_mut() = ActiveDrawer::None;
                    sync_worker();
                } else {
                    let cur = *active_drawer.borrow();
                    *active_drawer.borrow_mut() = if cur == ActiveDrawer::MoreModes {
                        ActiveDrawer::None
                    } else {
                        ActiveDrawer::MoreModes
                    };
                }
                refresh_ui();
            });
        }
        for (btn, _, _, mode) in more_tiles_rc.iter() {
            let target_mode = *mode;
            let ui_state = Rc::clone(&ui_state);
            let active_drawer = Rc::clone(&active_drawer);
            let sync_worker = Rc::clone(&sync_worker);
            let refresh_ui = Rc::clone(&refresh_ui);
            let show_toast = Rc::clone(&show_toast);
            btn.connect_clicked(move |_| {
                let active_focal = {
                    let mut st = ui_state.borrow_mut();
                    st.set_mode(target_mode);
                    st.focal
                };
                *active_drawer.borrow_mut() = ActiveDrawer::None;
                sync_worker();
                let tip = match target_mode {
                    CameraMode::HiRes => {
                        Some(format!("{} 超清画质模式", hires_mp_label(active_focal)))
                    }
                    CameraMode::Fisheye150 => Some("150° 超广角模式".into()),
                    CameraMode::FisheyeCircle => Some("圆形鱼眼模式".into()),
                    CameraMode::Microscope => Some("显微镜模式 · 请贴近被摄物 2-4mm".into()),
                    CameraMode::Macro => Some("超级微距近焦模式".into()),
                    CameraMode::Movie => Some("电影 21:9 · 24fps 宽银幕".into()),
                    CameraMode::Timelapse => Some("延时摄影模式".into()),
                    _ => None,
                };
                if let Some(t) = tip {
                    show_toast(t);
                }
                refresh_ui();
            });
        }
        {
            let active_drawer = Rc::clone(&active_drawer);
            let refresh_ui = Rc::clone(&refresh_ui);
            btn_more_close.connect_clicked(move |_| {
                *active_drawer.borrow_mut() = ActiveDrawer::None;
                refresh_ui();
            });
        }

        // Accessible Shutter Button (Touch, Mouse, Keyboard Space/Return, AT-SPI2 Click)
        {
            let gesture = gtk4::GestureClick::new();
            gesture.set_propagation_phase(gtk4::PropagationPhase::Capture);
            let shutter_vis_p = Rc::clone(&shutter_vis);
            let shutter_area_p = shutter_area.clone();
            gesture.connect_pressed(move |_, _, _, _| {
                shutter_vis_p.borrow_mut().pressed = true;
                shutter_area_p.queue_draw();
            });
            let shutter_vis_r = Rc::clone(&shutter_vis);
            let shutter_area_r = shutter_area.clone();
            gesture.connect_released(move |_, _, _, _| {
                shutter_vis_r.borrow_mut().pressed = false;
                shutter_area_r.queue_draw();
            });
            btn_shutter.add_controller(gesture);

            let shutter_vis_c = Rc::clone(&shutter_vis);
            let shutter_area_c = shutter_area.clone();
            let ui_state = Rc::clone(&ui_state);
            let hud_state = Rc::clone(&hud_state);
            let hud_area = hud_area.clone();
            let attitude = Rc::clone(&attitude);
            let haptics_s = haptics.as_ref().map(Rc::clone);
            let cmd_tx = cmd_tx.clone();
            btn_shutter.connect_clicked(move |_| {
                shutter_vis_c.borrow_mut().pressed = false;
                shutter_area_c.queue_draw();
                let (is_vid, was_rec, timer_sec) = {
                    let st = ui_state.borrow();
                    (st.is_video_shutter(), st.recording, st.timer_sec)
                };
                if is_vid {
                    if let Some(h) = haptics_s.as_ref() {
                        h.video_toggle(!was_rec);
                    }
                    let rot = attitude
                        .as_ref()
                        .as_ref()
                        .map_or(90, |a| a.snapshot().video_rotation_deg);
                    let _ = cmd_tx.send(WorkerCommand::ToggleRecording { rotation_deg: rot });
                } else if timer_sec == 0 {
                    if let Some(h) = haptics_s.as_ref() {
                        h.shutter_click();
                    }
                    hud_state.borrow_mut().shutter_flash_at = Some(Instant::now());
                    hud_area.queue_draw();
                    let _ = cmd_tx.send(WorkerCommand::CaptureStill);
                } else {
                    let rem = Rc::new(Cell::new(timer_sec));
                    hud_state.borrow_mut().countdown_value = Some(timer_sec);
                    hud_area.queue_draw();
                    let hs = Rc::clone(&hud_state);
                    let ha = hud_area.clone();
                    let tx = cmd_tx.clone();
                    let haptics_t = haptics_s.as_ref().map(Rc::clone);
                    glib::timeout_add_local(Duration::from_secs(1), move || {
                        let cur = rem.get();
                        if cur <= 1 {
                            if let Some(h) = haptics_t.as_ref() {
                                h.shutter_click();
                            }
                            {
                                let mut h = hs.borrow_mut();
                                h.countdown_value = None;
                                h.shutter_flash_at = Some(Instant::now());
                            }
                            ha.queue_draw();
                            let _ = tx.send(WorkerCommand::CaptureStill);
                            glib::ControlFlow::Break
                        } else {
                            rem.set(cur - 1);
                            hs.borrow_mut().countdown_value = Some(cur - 1);
                            ha.queue_draw();
                            glib::ControlFlow::Continue
                        }
                    });
                }
            });
        }

        // Flip Camera / Video Snapshot Button
        {
            let ui_state = Rc::clone(&ui_state);
            let cmd_tx = cmd_tx.clone();
            let sync_worker = Rc::clone(&sync_worker);
            let refresh_ui = Rc::clone(&refresh_ui);
            let show_toast = Rc::clone(&show_toast);
            btn_flip.connect_clicked(move |_| {
                let rec = ui_state.borrow().recording;
                if rec {
                    let _ = cmd_tx.send(WorkerCommand::VideoSnapshot);
                } else {
                    let hires_tip = {
                        let mut st = ui_state.borrow_mut();
                        st.toggle_front_rear();
                        (st.mode == CameraMode::HiRes)
                            .then(|| format!("{} 超清画质模式", hires_mp_label(st.focal)))
                    };
                    sync_worker();
                    if let Some(tip) = hires_tip {
                        show_toast(tip);
                    }
                    refresh_ui();
                }
            });
        }

        // Viewfinder Gestures: Tap-to-Focus, Long-Press AE/AF Lock, Pinch-to-Zoom
        {
            let tap = gtk4::GestureClick::new();
            let active_drawer = Rc::clone(&active_drawer);
            let hud_state = Rc::clone(&hud_state);
            let hud_area = hud_area.clone();
            let vf_overlay_ref = vf_overlay.clone();
            let cmd_tx = cmd_tx.clone();
            let refresh_ui = Rc::clone(&refresh_ui);
            tap.connect_released(move |_, _, x, y| {
                let cur_drawer = *active_drawer.borrow();
                if cur_drawer != ActiveDrawer::None {
                    *active_drawer.borrow_mut() = ActiveDrawer::None;
                    refresh_ui();
                    return;
                }
                let w = vf_overlay_ref.width().max(1) as f32;
                let h = vf_overlay_ref.height().max(1) as f32;
                let nx = (x as f32 / w).clamp(0.05, 0.95);
                let ny = (y as f32 / h).clamp(0.05, 0.95);
                {
                    let mut hs = hud_state.borrow_mut();
                    hs.focus_point = Some((nx, ny));
                    hs.focus_shown_at = Some(Instant::now());
                }
                hud_area.queue_draw();
                let _ = cmd_tx.send(WorkerCommand::TapFocus { x: nx, y: ny });
            });
            vf_overlay.add_controller(tap);
        }
        {
            let lp = gtk4::GestureLongPress::new();
            let ui_state = Rc::clone(&ui_state);
            let hud_state = Rc::clone(&hud_state);
            let sync_worker = Rc::clone(&sync_worker);
            let refresh_ui = Rc::clone(&refresh_ui);
            let show_toast = Rc::clone(&show_toast);
            lp.connect_pressed(move |_, _, _| {
                let locked = {
                    let mut st = ui_state.borrow_mut();
                    st.ae_af_locked = !st.ae_af_locked;
                    st.ae_af_locked
                };
                {
                    let mut hs = hud_state.borrow_mut();
                    hs.ae_af_locked = locked;
                    hs.focus_shown_at = Some(Instant::now());
                }
                sync_worker();
                show_toast(
                    if locked {
                        "AE/AF 已锁定"
                    } else {
                        "已解除 AE/AF 锁定"
                    }
                    .into(),
                );
                refresh_ui();
            });
            vf_overlay.add_controller(lp);
        }
        {
            let pinch = gtk4::GestureZoom::new();
            let base_zoom = Rc::new(Cell::new(1.0_f32));
            let ui_b = Rc::clone(&ui_state);
            let bz_b = Rc::clone(&base_zoom);
            pinch.connect_begin(move |_, _| {
                let st = ui_b.borrow();
                bz_b.set(st.display_zoom_factor());
            });
            let ui_u = Rc::clone(&ui_state);
            let bz_u = Rc::clone(&base_zoom);
            let hud_u = Rc::clone(&hud_state);
            let sync_worker = Rc::clone(&sync_worker);
            let refresh_ui = Rc::clone(&refresh_ui);
            pinch.connect_scale_changed(move |_, scale| {
                let max_z = ui_u.borrow().max_display_zoom();
                let target = (bz_u.get() * scale as f32).clamp(0.6, max_z);
                {
                    ui_u.borrow_mut().set_pinch_zoom(target);
                }
                hud_u.borrow_mut().zoom_badge = Some((format!("{target:.1}x"), Instant::now()));
                sync_worker();
                refresh_ui();
            });
            vf_overlay.add_controller(pinch);
        }

        // Interactive Mobile Media Viewer (Opened from Accessible 66x66 Circular Thumbnail Button)
        {
            let viewer = gallery_viewer.clone();
            btn_thumb.connect_clicked(move |_| {
                viewer.open();
            });
        }

        // =====================================================================
        // INITIAL REFRESH & MODE BRANCH: LIVE LOOP VS `--ui-snapshot` AUDIT
        // =====================================================================
        refresh_ui();
        window.present();

        if let Some(out_dir) = snapshot_dir.clone() {
            let _ = fs::create_dir_all(&out_dir);
            let sample_4x3 = build_studio_sample_frame(720, 960);
            let sample_16x9 = build_studio_sample_frame(540, 960);
            let mut transport_init = ViewfinderTransport::CpuMemoryTexture;
            let tex_4x3 =
                build_viewfinder_texture(&mut transport_init, None, &sample_4x3, 720, 960);
            let tex_16x9 =
                build_viewfinder_texture(&mut transport_init, None, &sample_16x9, 540, 960);
            picture.set_paintable(Some(&tex_4x3));

            let step = Rc::new(Cell::new(0usize));
            let wait_ticks = Rc::new(Cell::new(0usize));
            let ui_state = Rc::clone(&ui_state);
            let active_drawer = Rc::clone(&active_drawer);
            let hud_state = Rc::clone(&hud_state);
            let refresh_ui = Rc::clone(&refresh_ui);
            let app_overlay_s = app_overlay.clone();
            let picture_s = picture.clone();
            let window_s = window.clone();

            glib::timeout_add_local(Duration::from_millis(420), move || {
                let idx = step.get();
                if idx == 0 && app_overlay_s.width() <= 0 && wait_ticks.get() < 12 {
                    wait_ticks.set(wait_ticks.get() + 1);
                    return glib::ControlFlow::Continue;
                }
                let dump = |name: &str| {
                    if let Err(e) = snapshot_widget_to_png(&app_overlay_s, &out_dir.join(name)) {
                        eprintln!("ui-snapshot {name} failed: {e}");
                    }
                };
                match idx {
                    0 => {
                        // Capture Photo 4:3 (default) with circular thumbnail
                        dump("01_photo_4x3.png");
                        // Switch to Video 16:9 tall viewport
                        ui_state.borrow_mut().set_mode(CameraMode::Video);
                        ui_state.borrow_mut().video_profile =
                            VideoProfile::uhd_4k_60(VideoCodec::Hevc);
                        picture_s.set_paintable(Some(&tex_16x9));
                        refresh_ui();
                        app_overlay_s.queue_draw();
                    }
                    1 => {
                        dump("02_video_16x9.png");
                        // Open 2-Row Video Resolution x FPS Sheet
                        *active_drawer.borrow_mut() = ActiveDrawer::VideoSpec;
                        refresh_ui();
                        app_overlay_s.queue_draw();
                    }
                    2 => {
                        dump("03_video_spec_sheet.png");
                        // Switch to Pro mode with Histogram + Level
                        *active_drawer.borrow_mut() = ActiveDrawer::None;
                        {
                            let mut st = ui_state.borrow_mut();
                            st.set_mode(CameraMode::Pro);
                            st.pro.show_histogram = true;
                            st.pro.show_level = true;
                        }
                        {
                            let mut hs = hud_state.borrow_mut();
                            for (i, bin) in hs.histogram.iter_mut().enumerate() {
                                let x = (i as f32 - 128.0) / 48.0;
                                *bin = ((-x * x).exp() * 900.0) as u32;
                            }
                            hs.roll_deg = 0.4;
                            hs.is_level = true;
                        }
                        picture_s.set_paintable(Some(&tex_4x3));
                        refresh_ui();
                        app_overlay_s.queue_draw();
                    }
                    3 => {
                        dump("04_pro_mode.png");
                        // Switch to Microscope 20x/40x
                        {
                            ui_state.borrow_mut().set_mode(CameraMode::Microscope);
                        }
                        refresh_ui();
                        app_overlay_s.queue_draw();
                    }
                    4 => {
                        dump("05_microscope.png");
                        // Open 3-column More Modes Drawer
                        *active_drawer.borrow_mut() = ActiveDrawer::MoreModes;
                        refresh_ui();
                        app_overlay_s.queue_draw();
                    }
                    5 => {
                        dump("06_more_drawer.png");
                        window_s.close();
                        return glib::ControlFlow::Break;
                    }
                    _ => {
                        window_s.close();
                        return glib::ControlFlow::Break;
                    }
                }
                step.set(idx + 1);
                glib::ControlFlow::Continue
            });
            return;
        }

        // Live 120Hz-ready Zero-Copy Viewfinder & Event Pump (STRICTLY ZERO RE-ENTRANT REFCELL BORROWS!)
        let initial_transport = if cfg!(all(unix, feature = "vulkan")) {
            ViewfinderTransport::DmabufZeroCopy {
                modifier: DRM_FORMAT_MOD_LINEAR,
            }
        } else {
            ViewfinderTransport::CpuMemoryTexture
        };
        let transport = Rc::new(RefCell::new(initial_transport));
        {
            let picture = picture.clone();
            let hud_area = hud_area.clone();
            let hud_state = Rc::clone(&hud_state);
            let debug_hud_lbl = debug_hud_lbl.clone();
            let rec_timer_lbl = rec_timer_lbl.clone();
            let toast_lbl = toast_lbl.clone();
            let toast_deadline = Rc::clone(&toast_deadline);
            let thumb_data = Rc::clone(&thumb_data);
            let thumb_area = thumb_area.clone();
            let ui_state = Rc::clone(&ui_state);
            let refresh_ui = Rc::clone(&refresh_ui);
            let show_toast = Rc::clone(&show_toast);
            let attitude = Rc::clone(&attitude);
            let latest_frame = Arc::clone(&latest_frame);
            let use_dmabuf_vf = Arc::clone(&use_dmabuf_vf);
            let eis_wanted_tk = Arc::clone(&eis_wanted);
            let steiner_gyro_tk = steiner_gyro.as_ref().map(Rc::clone);
            let transport = Rc::clone(&transport);
            let btn_p_iso = btn_p_iso.clone();
            let btn_p_shutter = btn_p_shutter.clone();
            let btn_p_focus = btn_p_focus.clone();

            // Control-plane pump (33ms glib timer): ALWAYS runs even when Wayland DPMS
            // is blanked (when wl_surface.frame pauses add_tick_callback), keeping
            // recording state transitions, org.steinerd gyro claim/release, toasts, and
            // HUD labels responsive at all times.
            {
                let rec_timer_ctrl = rec_timer_lbl.clone();
                let picture_ctrl = picture.clone();
                let ui_state_ctrl = Rc::clone(&ui_state);
                let debug_hud_ctrl = debug_hud_lbl.clone();
                let latest_frame_ctrl = Arc::clone(&latest_frame);
                glib::timeout_add_local(Duration::from_millis(33), move || {
                    if let Some(gyro) = steiner_gyro_tk.as_ref() {
                        gyro.set_active(eis_wanted_tk.load(Ordering::Relaxed));
                    }
                    while let Ok(ev) = event_rx.try_recv() {
                        match ev {
                            WorkerEvent::Toast(msg) => show_toast(msg),
                            WorkerEvent::RecordingState(rec) => {
                                {
                                    ui_state_ctrl.borrow_mut().recording = rec;
                                }
                                rec_timer_ctrl.set_visible(rec);
                                refresh_ui();
                            }
                            WorkerEvent::MediaSaved(path, thumb_opt) => {
                                let thumb = thumb_opt.or_else(|| SquareThumb::from_file(&path));
                                if let Some(t) = thumb {
                                    *thumb_data.borrow_mut() = Some(t);
                                    thumb_area.queue_draw();
                                }
                            }
                            WorkerEvent::SwitchingLens(switching) => {
                                // Retain the last rendered paintable on `picture` while dimming
                                // gently so lens switches never produce a harsh black flash.
                                if switching {
                                    picture_ctrl.add_css_class("vf-switching");
                                } else {
                                    picture_ctrl.remove_css_class("vf-switching");
                                }
                            }
                        }
                    }

                    // Safe Cell-based deadline check (eliminates the previous RefCell panic!)
                    if let Some(dl) = toast_deadline.get() {
                        if Instant::now() >= dl {
                            toast_deadline.set(None);
                            toast_lbl.set_visible(false);
                        }
                    }

                    // Non-destructively mirror HUD & recording timer when DPMS-off pauses
                    // the Wayland frame clock (skip locking/relayout when HUD is hidden!).
                    let hud_visible = debug_hud_ctrl.is_visible();
                    let rec_visible = rec_timer_ctrl.is_visible();
                    if hud_visible || rec_visible {
                        if let Ok(guard) = latest_frame_ctrl.try_lock() {
                            if let Some(frame) = guard.as_ref() {
                                if hud_visible {
                                    debug_hud_ctrl.set_text(&frame.hud);
                                }
                                if frame.recording {
                                    let s = frame.rec_elapsed_secs;
                                    rec_timer_ctrl.set_text(&format!(
                                        "● {:02}:{:02}",
                                        s / 60,
                                        s % 60
                                    ));
                                }
                            }
                        }
                    }
                    glib::ControlFlow::Continue
                });
            }

            // Synced 1:1 to Wayland's 120Hz OLED vblank frame clock (eliminates 8ms timer beat jitter!).
            let last_rec_secs = Cell::new(u64::MAX);
            let last_hud_tick = Cell::new(Instant::now() - Duration::from_secs(1));
            picture.add_tick_callback(move |pic, _clock| {
                let mut hud_dirty = false;
                if let Some(att_mon) = attitude.as_ref() {
                    let att = att_mon.snapshot();
                    let mut hs = hud_state.borrow_mut();
                    if (hs.roll_deg - att.roll_deg).abs() >= 0.25 || hs.is_level != att.is_level {
                        hs.roll_deg = att.roll_deg;
                        hs.is_level = att.is_level;
                        hud_dirty = true;
                    }
                }

                let frame_opt = latest_frame.lock().ok().and_then(|mut g| g.take());
                if let Some(mut frame) = frame_opt {
                    let mut tr = transport.borrow_mut();
                    #[cfg(unix)]
                    let tex_opt = try_build_viewfinder_texture_owned(
                        &mut tr,
                        frame.dmabuf.take(),
                        &frame.rgba8,
                        frame.width,
                        frame.height,
                    );
                    #[cfg(not(unix))]
                    let tex_opt = try_build_viewfinder_texture(
                        &mut tr,
                        None,
                        &frame.rgba8,
                        frame.width,
                        frame.height,
                    );
                    if let Some(tex) = tex_opt {
                        pic.set_paintable(Some(&tex));
                    }
                    if *tr == ViewfinderTransport::CpuMemoryTexture {
                        use_dmabuf_vf.store(false, Ordering::Relaxed);
                    }
                    drop(tr);
                    {
                        let mut hs = hud_state.borrow_mut();
                        let af_changed = hs.af_locked != frame.af_locked;
                        hs.histogram = frame.histogram;
                        hs.af_locked = frame.af_locked;
                        // Avoid full-screen Cairo HUD redraws at 60fps when no dynamic overlay is active.
                        if hs.show_histogram
                            || hs.focus_shown_at.is_some()
                            || hs.shutter_flash_at.is_some()
                            || hs.countdown_value.is_some()
                            || hs.zoom_badge.is_some()
                            || af_changed
                        {
                            hud_dirty = true;
                        }
                    }
                    if debug_hud_lbl.is_visible()
                        && last_hud_tick.get().elapsed() >= Duration::from_millis(200)
                    {
                        last_hud_tick.set(Instant::now());
                        debug_hud_lbl.set_text(&frame.hud);
                    }

                    if frame.recording {
                        let s = frame.rec_elapsed_secs;
                        if s != last_rec_secs.get() {
                            last_rec_secs.set(s);
                            rec_timer_lbl.set_text(&format!("● {:02}:{:02}", s / 60, s % 60));
                        }
                    } else if last_rec_secs.get() != u64::MAX {
                        last_rec_secs.set(u64::MAX);
                    }

                    let pro_readout = {
                        let st = ui_state.borrow();
                        if st.mode == CameraMode::Pro {
                            Some((
                                st.pro.iso.is_none(),
                                st.pro.exposure_us.is_none(),
                                st.pro.manual_focus_pos.is_none(),
                            ))
                        } else {
                            None
                        }
                    };
                    if let Some((auto_iso, auto_s, auto_af)) = pro_readout {
                        if auto_iso {
                            set_pro_btn_text(&btn_p_iso, "ISO", &frame.iso.to_string());
                        }
                        if auto_s {
                            set_pro_btn_text(
                                &btn_p_shutter,
                                "S",
                                &format_shutter_speed(frame.exposure_us),
                            );
                        }
                        if auto_af {
                            if let Some(fp) = frame.focus_pos {
                                set_pro_btn_text(&btn_p_focus, "AF", &fp.to_string());
                            }
                        }
                    }
                }
                if hud_dirty {
                    hud_area.queue_draw();
                }
                glib::ControlFlow::Continue
            });
        }

        // Denial System Back Gesture (XF86Back / KEY_BACK 158) & Escape Priority Stack:
        //   1. Dismiss Gallery info sheet / armed delete / fullscreen Gallery overlay
        //   2. Close active top/mode drawer (VideoSpec / Filters / TopMore / MoreModes)
        //   3. Close active Pro manual slider drawer
        //   4. Cleanly stop recording, CAMSS stream, VCM, and flash, then close window
        {
            let back_ctrl = gtk4::EventControllerKey::new();
            back_ctrl.set_propagation_phase(gtk4::PropagationPhase::Capture);
            let viewer_b = gallery_viewer.clone();
            let drawer_b = Rc::clone(&active_drawer);
            let pro_param_b = Rc::clone(&active_pro_param);
            let pro_slider_b = pro_slider_row.clone();
            let refresh_b = Rc::clone(&refresh_ui);
            let win_b = window.clone();
            let btn_shutter_k = btn_shutter.clone();
            let btn_thumb_k = btn_thumb.clone();
            back_ctrl.connect_key_pressed(move |_, key, _, _| {
                if matches!(key, gdk::Key::Back | gdk::Key::Escape) {
                    if viewer_b.handle_back() {
                        return glib::Propagation::Stop;
                    }
                    if *drawer_b.borrow() != ActiveDrawer::None {
                        *drawer_b.borrow_mut() = ActiveDrawer::None;
                        refresh_b();
                        return glib::Propagation::Stop;
                    }
                    if pro_param_b.get().is_some() {
                        pro_param_b.set(None);
                        pro_slider_b.set_visible(false);
                        refresh_b();
                        return glib::Propagation::Stop;
                    }
                    win_b.close();
                    return glib::Propagation::Stop;
                }
                if !viewer_b.is_open() {
                    if matches!(key, gdk::Key::space | gdk::Key::Return) {
                        btn_shutter_k.emit_clicked();
                        return glib::Propagation::Stop;
                    }
                    if matches!(key, gdk::Key::g | gdk::Key::G) {
                        btn_thumb_k.emit_clicked();
                        return glib::Propagation::Stop;
                    }
                }
                glib::Propagation::Proceed
            });
            window.add_controller(back_ctrl);
        }

        // Clean Shutdown
        let cmd_tx_close = cmd_tx.clone();
        let handle_ref = Rc::clone(&worker_handle);
        let steiner_gyro_close = steiner_gyro.as_ref().map(Rc::clone);
        window.connect_close_request(move |_| {
            if let Some(gyro) = steiner_gyro_close.as_ref() {
                gyro.set_active(false);
            }
            let _ = cmd_tx_close.send(WorkerCommand::Shutdown);
            if let Some(h) = handle_ref.borrow_mut().take() {
                let _ = h.join();
            }
            glib::Propagation::Proceed
        });
    });

    app.run_with_args::<&str>(&[])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preview_dims_match_stock_rmx3301_resolutions_and_alignment() {
        // Photo 4:3 matches stock `specific_preview_ratio_size.standard` (1080x1440).
        assert_eq!(
            preview_dims_for_mode(AspectRatio::Ratio4x3, false, 30, true),
            (1080, 1440)
        );
        // Video 1080p30/60 & 4K30/60 match stock `support_default_preview_sizes` (1080x1920).
        assert_eq!(
            preview_dims_for_mode(AspectRatio::Ratio16x9, true, 60, true),
            (1080, 1920)
        );
        assert_eq!(
            preview_dims_for_mode(AspectRatio::Ratio16x9, true, 30, true),
            (1080, 1920)
        );
        assert_eq!(
            preview_dims_for_mode(AspectRatio::Ratio1x1, false, 30, true),
            (1200, 1200)
        );
        assert_eq!(
            preview_dims_for_mode(AspectRatio::Full, false, 30, true),
            (1080, 2412)
        );
        assert_eq!(
            preview_dims_for_mode(AspectRatio::Ratio21x9, true, 24, true),
            (1080, 2520)
        );

        for aspect in [
            AspectRatio::Ratio4x3,
            AspectRatio::Ratio1x1,
            AspectRatio::Ratio16x9,
            AspectRatio::Ratio21x9,
            AspectRatio::Full,
        ] {
            for fps in [24, 30, 60] {
                let (w, h) = preview_dims_for_mode(aspect, true, fps, true);
                assert!(
                    w * h <= 1080 * 2520,
                    "viewfinder must remain stock-sized (never 4K)"
                );
                assert_eq!(w % 4, 0);
                assert_eq!(h % 2, 0);
            }
        }
    }

    #[test]
    fn zsl_ring_orders_sharpest_first_and_recycles_buffers() {
        let mut ring = ZslRingBuffer::new(3);
        let mk = |tag: u8| RawFrame {
            width: 64,
            height: 48,
            stride: 80,
            bayer: cam_core::BayerOrder::Rggb,
            black_level: 64,
            white_level: 1023,
            exposure_us: 10_000,
            analogue_gain: 1.0,
            focus_position: None,
            sequence: tag as u64,
            timestamp_ns: tag as u64,
            data: vec![tag; 48 * 80],
        };
        let now = Instant::now();
        ring.push(mk(1), now, 0.2);
        ring.set_latest_sharpness(12.0);
        ring.push(mk(2), now, 0.2);
        ring.set_latest_sharpness(48.5);
        ring.push(mk(3), now, 0.1);
        ring.set_latest_sharpness(22.0);

        // Ring is full: recycling reclaims oldest buffer capacity.
        let recycled = ring.take_recycle_buf();
        assert!(recycled.capacity() >= 48 * 80);
        ring.push(mk(4), now, 0.1);
        ring.set_latest_sharpness(31.0);

        let best = ring.take_fresh_best(2, 64, 48);
        assert_eq!(best.len(), 2);
        assert_eq!(
            best[0].timestamp_ns, 4,
            "sharpest among newest 2 goes first"
        );
        assert_eq!(best[1].timestamp_ns, 3);

        // OIS Lucky Frame: heavily shaken frame loses to a steady sharp frame.
        ring.push(mk(5), now, 12.0);
        ring.set_latest_sharpness(40.0);
        ring.push(mk(6), now, 0.2);
        ring.set_latest_sharpness(32.0);
        let lucky = ring.take_fresh_best(2, 64, 48);
        assert_eq!(lucky[0].timestamp_ns, 6);
    }

    #[test]
    fn portrait_eis_maps_cleanly_to_landscape_sensor_axes() {
        assert_eq!(
            map_portrait_eis_to_sensor_uv(0.02, -0.01, 90),
            (-0.01, -0.02)
        );
        assert_eq!(
            map_portrait_eis_to_sensor_uv(0.02, -0.01, 270),
            (0.01, 0.02)
        );
        assert_eq!(map_portrait_eis_to_sensor_uv(0.02, -0.01, 0), (0.02, -0.01));
    }

    #[test]
    fn lossless_2x_crop_intent_avoids_double_zoom_and_reports_48mm_exif() {
        let toml_text = include_str!("../../../configs/profiles/realme-gt2-pro-ferrari.toml");
        let profile = DeviceProfile::from_toml_str(toml_text).unwrap();
        let main = profile.camera_by_role(CameraRole::RearMain).unwrap();
        let mut st = CameraUiState::from_profile(&profile);

        // 1x Photo stays on full binned StreamIntent::Photo.
        assert_eq!(
            CameraRuntime::desired_stream_intent_for(&st, main.supports_2x_crop),
            StreamIntent::Photo
        );
        assert!((shader_digital_zoom_for_intent(&st, StreamIntent::Photo) - 1.0).abs() < 1e-5);

        // 2x Photo selects hardware StreamIntent::Photo2xCrop with shader zoom = 1.0 (no double-crop!).
        assert!(st.set_focal(FocalPreset::Crop2x));
        let intent_2x = CameraRuntime::desired_stream_intent_for(&st, main.supports_2x_crop);
        assert_eq!(intent_2x, StreamIntent::Photo2xCrop);
        assert!((shader_digital_zoom_for_intent(&st, intent_2x) - 1.0).abs() < 1e-5);
        // Fallback to StreamIntent::Photo preserves 2.0x digital zoom cleanly.
        assert!((shader_digital_zoom_for_intent(&st, StreamIntent::Photo) - 2.0).abs() < 1e-5);

        // 5x Photo runs 2.5x digital zoom on top of lossless 2x hardware crop.
        assert!(st.set_focal(FocalPreset::Zoom5x));
        let intent_5x = CameraRuntime::desired_stream_intent_for(&st, main.supports_2x_crop);
        assert_eq!(intent_5x, StreamIntent::Photo2xCrop);
        assert!((shader_digital_zoom_for_intent(&st, intent_5x) - 2.5).abs() < 1e-5);

        // EXIF reports 48mm equivalent focal length for IMX766 2x lossless crop.
        let exif_cam = exif_camera_profile_for_intent(main, StreamIntent::Photo2xCrop);
        assert!((exif_cam.equiv_35mm_mm - 48.0).abs() < 1e-5);
        assert!((exif_cam.focal_length_mm - main.focal_length_mm).abs() < 1e-5);

        // Video mode at 2x keeps StreamIntent::Video (never forces 30fps Photo2xCrop).
        st.set_mode(CameraMode::Video);
        assert!(st.set_focal(FocalPreset::Crop2x));
        assert!(CameraRuntime::desired_stream_intent_for(&st, main.supports_2x_crop).is_video());
    }

    #[test]
    fn front_32mp_hires_intent_and_dynamic_mp_labels() {
        let toml_text = include_str!("../../../configs/profiles/realme-gt2-pro-ferrari.toml");
        let profile = DeviceProfile::from_toml_str(toml_text).unwrap();
        let mut st = CameraUiState::from_profile(&profile);

        st.set_mode(CameraMode::HiRes);
        assert_eq!(hires_mp_label(st.focal), "50MP");
        assert_eq!(
            CameraRuntime::desired_stream_intent_for(&st, true),
            StreamIntent::HiRes
        );

        st.toggle_front_rear();
        assert_eq!(st.mode, CameraMode::HiRes);
        assert_eq!(st.focal, FocalPreset::Front1x);
        assert_eq!(hires_mp_label(st.focal), "32MP");
        assert_eq!(
            CameraRuntime::desired_stream_intent_for(&st, false),
            StreamIntent::HiRes
        );
    }
}
