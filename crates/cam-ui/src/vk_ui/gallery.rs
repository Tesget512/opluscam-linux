//! 120fps Hardware-Accelerated Vulkan GPU Gallery (`gallery.rs`).
//!
//! Replaces the sluggish GTK4/Cairo software gallery with:
//! - 2-thread background `libturbojpeg` DCT-scaled decoder pool (`~12ms` per 12.5MP JPEG)
//!   with priority prefetching (`curr` -> `±1` neighbors -> visible filmstrip thumbnails).
//! - GPU LRU texture cache (`8` full-res display `VkImage`s + `48` filmstrip thumbnail `VkImage`s).
//! - Native 120 Hz spring-physics horizontal swipe/fling (draws `prev`, `curr`, `next` GPU quads
//!   simultaneously during finger drag), multi-touch pinch-to-zoom (`1.0x .. 8.0x`), double-tap
//!   smooth zoom (`1.0x <-> 2.8x`), clamped pan, swipe-down-to-dismiss, interactive filmstrip
//!   scrubber, EXIF info sheet, video playback launcher, and safe 2-tap delete.

use crate::vk_ui::gfx::{DrawList, VulkanUiRenderer};
use crate::vk_ui::turbojpeg::{decode_media_image, decode_media_thumb, DecodedRgba, MediaItem};
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const FULL_SLOTS_START: u32 = 2;
const FULL_SLOTS_COUNT: usize = 8; // Slots 2..10
const THUMB_SLOTS_START: u32 = 10;
const THUMB_SLOTS_COUNT: usize = 56; // Slots 10..66
const GALLERY_MAX_EDGE: u32 = 2048;
const FILMSTRIP_THUMB_PX: u32 = 144;

enum DecodeTask {
    Full { path: PathBuf, is_video: bool },
    Thumb { path: PathBuf, is_video: bool },
}

enum DecodeDone {
    Full {
        path: PathBuf,
        img: Option<DecodedRgba>,
    },
    Thumb {
        path: PathBuf,
        rgba: Option<Vec<u8>>,
    },
}

struct CachedFull {
    slot: u32,
    width: u32,
    height: u32,
    exif_summary: String,
    meta_line: String,
    last_used: u64,
}

struct CachedThumb {
    slot: u32,
    last_used: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GestureKind {
    None,
    HorizontalSwipe,
    VerticalDismiss,
    Pan,
    Pinch,
    FilmstripScrub,
}

pub struct VkGallery {
    pub open: bool,
    dir: PathBuf,
    items: Vec<MediaItem>,
    index: usize,

    // Smooth 120Hz spring physics state
    swipe_x: f32,
    swipe_vx: f32,
    dismiss_y: f32,
    zoom: f32,
    target_zoom: f32,
    pan_x: f32,
    pan_y: f32,
    chrome_visible: bool,
    show_info: bool,
    delete_armed_until: Option<Instant>,

    // Active touch tracking
    touches: HashMap<i32, (f32, f32)>,
    gesture: GestureKind,
    drag_start: (f32, f32),
    last_touch: (f32, f32),
    last_move_ts: Instant,
    pinch_start_dist: f32,
    pinch_start_zoom: f32,
    last_tap_ts: Option<Instant>,
    last_tap_pos: (f32, f32),
    moved_beyond_tap: bool,

    // Background 2-thread turbojpeg decoder pool + GPU texture LRU
    task_queue: Arc<Mutex<VecDeque<DecodeTask>>>,
    result_rx: mpsc::Receiver<DecodeDone>,
    inflight_full: HashSet<PathBuf>,
    inflight_thumb: HashSet<PathBuf>,
    full_cache: HashMap<PathBuf, CachedFull>,
    thumb_cache: HashMap<PathBuf, CachedThumb>,
    lru_clock: u64,
    toast: Option<(String, Instant)>,
}

impl VkGallery {
    pub fn new(dir: PathBuf) -> Self {
        let task_queue = Arc::new(Mutex::new(VecDeque::<DecodeTask>::new()));
        let (tx, rx) = mpsc::channel::<DecodeDone>();
        for i in 0..2 {
            let q = Arc::clone(&task_queue);
            let tx_i = tx.clone();
            let _ = thread::Builder::new()
                .name(format!("opluscam-gal-dec-{i}"))
                .spawn(move || loop {
                    let next = q.lock().ok().and_then(|mut g| g.pop_front());
                    let Some(task) = next else {
                        thread::sleep(Duration::from_millis(8));
                        continue;
                    };
                    match task {
                        DecodeTask::Full { path, is_video } => {
                            let img = decode_media_image(&path, is_video, GALLERY_MAX_EDGE);
                            let _ = tx_i.send(DecodeDone::Full { path, img });
                        }
                        DecodeTask::Thumb { path, is_video } => {
                            let rgba = decode_media_thumb(&path, is_video, FILMSTRIP_THUMB_PX);
                            let _ = tx_i.send(DecodeDone::Thumb { path, rgba });
                        }
                    }
                });
        }

        Self {
            open: false,
            dir,
            items: Vec::new(),
            index: 0,
            swipe_x: 0.0,
            swipe_vx: 0.0,
            dismiss_y: 0.0,
            zoom: 1.0,
            target_zoom: 1.0,
            pan_x: 0.0,
            pan_y: 0.0,
            chrome_visible: true,
            show_info: false,
            delete_armed_until: None,
            touches: HashMap::new(),
            gesture: GestureKind::None,
            drag_start: (0.0, 0.0),
            last_touch: (0.0, 0.0),
            last_move_ts: Instant::now(),
            pinch_start_dist: 1.0,
            pinch_start_zoom: 1.0,
            last_tap_ts: None,
            last_tap_pos: (0.0, 0.0),
            moved_beyond_tap: false,
            task_queue,
            result_rx: rx,
            inflight_full: HashSet::new(),
            inflight_thumb: HashSet::new(),
            full_cache: HashMap::new(),
            thumb_cache: HashMap::new(),
            lru_clock: 1,
            toast: None,
        }
    }

    pub fn open_latest(&mut self) -> bool {
        self.items = MediaItem::list_in_dir(&self.dir);
        if self.items.is_empty() {
            return false;
        }
        self.open = true;
        self.index = 0;
        self.reset_view_transform();
        self.chrome_visible = true;
        self.show_info = false;
        self.delete_armed_until = None;
        self.prefetch_around_current();
        true
    }

    pub fn close(&mut self) {
        self.open = false;
        self.touches.clear();
        self.gesture = GestureKind::None;
        self.show_info = false;
        self.delete_armed_until = None;
    }

    /// Returns true if Back was consumed inside gallery.
    pub fn handle_back(&mut self) -> bool {
        if !self.open {
            return false;
        }
        if self.show_info {
            self.show_info = false;
            return true;
        }
        if self.delete_armed_until.is_some() {
            self.delete_armed_until = None;
            return true;
        }
        if self.zoom > 1.05 {
            self.target_zoom = 1.0;
            self.pan_x = 0.0;
            self.pan_y = 0.0;
            return true;
        }
        self.close();
        true
    }

    fn reset_view_transform(&mut self) {
        self.swipe_x = 0.0;
        self.swipe_vx = 0.0;
        self.dismiss_y = 0.0;
        self.zoom = 1.0;
        self.target_zoom = 1.0;
        self.pan_x = 0.0;
        self.pan_y = 0.0;
    }

    fn enqueue_full(&mut self, item: &MediaItem, front: bool) {
        if self.full_cache.contains_key(&item.path) || self.inflight_full.contains(&item.path) {
            return;
        }
        self.inflight_full.insert(item.path.clone());
        if let Ok(mut q) = self.task_queue.lock() {
            let task = DecodeTask::Full {
                path: item.path.clone(),
                is_video: item.is_video,
            };
            if front {
                q.push_front(task);
            } else {
                q.push_back(task);
            }
        }
    }

    fn enqueue_thumb(&mut self, item: &MediaItem) {
        if self.thumb_cache.contains_key(&item.path) || self.inflight_thumb.contains(&item.path) {
            return;
        }
        self.inflight_thumb.insert(item.path.clone());
        if let Ok(mut q) = self.task_queue.lock() {
            q.push_back(DecodeTask::Thumb {
                path: item.path.clone(),
                is_video: item.is_video,
            });
        }
    }

    fn prefetch_around_current(&mut self) {
        if self.items.is_empty() {
            return;
        }
        let cur = self.items[self.index].clone();
        self.enqueue_full(&cur, true);
        if self.index + 1 < self.items.len() {
            let next = self.items[self.index + 1].clone();
            self.enqueue_full(&next, false);
        }
        if self.index > 0 {
            let prev = self.items[self.index - 1].clone();
            self.enqueue_full(&prev, false);
        }
        let start = self.index.saturating_sub(6);
        let end = (self.index + 7).min(self.items.len());
        let thumbs: Vec<MediaItem> = self.items[start..end].to_vec();
        for it in thumbs {
            self.enqueue_thumb(&it);
        }
    }

    fn allocate_full_slot(&mut self) -> u32 {
        let mut used = [false; FULL_SLOTS_COUNT];
        for c in self.full_cache.values() {
            let idx = (c.slot - FULL_SLOTS_START) as usize;
            if idx < FULL_SLOTS_COUNT {
                used[idx] = true;
            }
        }
        if let Some(free) = used.iter().position(|&u| !u) {
            return FULL_SLOTS_START + free as u32;
        }
        // Evict least-recently-used full texture.
        let evict_key = self
            .full_cache
            .iter()
            .min_by_key(|(_, v)| v.last_used)
            .map(|(k, _)| k.clone());
        if let Some(k) = evict_key {
            if let Some(old) = self.full_cache.remove(&k) {
                return old.slot;
            }
        }
        FULL_SLOTS_START
    }

    fn allocate_thumb_slot(&mut self) -> u32 {
        let mut used = [false; THUMB_SLOTS_COUNT];
        for c in self.thumb_cache.values() {
            let idx = (c.slot - THUMB_SLOTS_START) as usize;
            if idx < THUMB_SLOTS_COUNT {
                used[idx] = true;
            }
        }
        if let Some(free) = used.iter().position(|&u| !u) {
            return THUMB_SLOTS_START + free as u32;
        }
        let evict_key = self
            .thumb_cache
            .iter()
            .min_by_key(|(_, v)| v.last_used)
            .map(|(k, _)| k.clone());
        if let Some(k) = evict_key {
            if let Some(old) = self.thumb_cache.remove(&k) {
                return old.slot;
            }
        }
        THUMB_SLOTS_START
    }

    /// Uploads completed async decodes into GPU `VkImage`s and steps 120Hz spring physics.
    pub fn tick(&mut self, gfx: &mut VulkanUiRenderer, dt_s: f32) {
        // Upload up to 2 decoded textures per frame so 120Hz pacing never hitches.
        let mut uploads = 0u32;
        while uploads < 2 {
            let Ok(done) = self.result_rx.try_recv() else {
                break;
            };
            match done {
                DecodeDone::Full { path, img } => {
                    self.inflight_full.remove(&path);
                    if let Some(dec) = img {
                        let slot = self.allocate_full_slot();
                        if gfx
                            .upload_rgba_texture(slot, dec.width, dec.height, &dec.rgba8)
                            .is_ok()
                        {
                            self.lru_clock += 1;
                            self.full_cache.insert(
                                path,
                                CachedFull {
                                    slot,
                                    width: dec.width,
                                    height: dec.height,
                                    exif_summary: dec.exif_summary,
                                    meta_line: dec.meta_line,
                                    last_used: self.lru_clock,
                                },
                            );
                            uploads += 1;
                        }
                    }
                }
                DecodeDone::Thumb { path, rgba } => {
                    self.inflight_thumb.remove(&path);
                    if let Some(buf) = rgba {
                        let slot = self.allocate_thumb_slot();
                        if gfx
                            .upload_rgba_texture(slot, FILMSTRIP_THUMB_PX, FILMSTRIP_THUMB_PX, &buf)
                            .is_ok()
                        {
                            self.lru_clock += 1;
                            self.thumb_cache.insert(
                                path,
                                CachedThumb {
                                    slot,
                                    last_used: self.lru_clock,
                                },
                            );
                            uploads += 1;
                        }
                    }
                }
            }
        }

        if let Some(dl) = self.delete_armed_until {
            if Instant::now() >= dl {
                self.delete_armed_until = None;
            }
        }
        if let Some((_, dl)) = &self.toast {
            if Instant::now() >= *dl {
                self.toast = None;
            }
        }

        // Smooth 120Hz exponential spring damping when fingers are released.
        let k = 1.0 - (-16.0 * dt_s.clamp(0.001, 0.05)).exp();
        if self.gesture == GestureKind::None {
            self.swipe_x += (0.0 - self.swipe_x) * k;
            if self.swipe_x.abs() < 0.5 {
                self.swipe_x = 0.0;
            }
            self.dismiss_y += (0.0 - self.dismiss_y) * k;
            if self.dismiss_y.abs() < 0.5 {
                self.dismiss_y = 0.0;
            }
            self.zoom += (self.target_zoom - self.zoom) * k;
            if (self.zoom - self.target_zoom).abs() < 0.003 {
                self.zoom = self.target_zoom;
            }
            if self.zoom <= 1.01 {
                self.pan_x += (0.0 - self.pan_x) * k;
                self.pan_y += (0.0 - self.pan_y) * k;
            }
        }
    }

    pub fn on_touch_down(&mut self, id: i32, x: f32, y: f32, sw: f32, sh: f32, scale: f32) {
        self.touches.insert(id, (x, y));
        if self.touches.len() == 2 {
            let pts: Vec<(f32, f32)> = self.touches.values().copied().collect();
            self.pinch_start_dist = (pts[0].0 - pts[1].0).hypot(pts[0].1 - pts[1].1).max(20.0);
            self.pinch_start_zoom = self.zoom;
            self.gesture = GestureKind::Pinch;
            self.moved_beyond_tap = true;
            return;
        }
        self.drag_start = (x, y);
        self.last_touch = (x, y);
        self.last_move_ts = Instant::now();
        self.moved_beyond_tap = false;

        let strip_y = sh - 118.0 * scale;
        if self.chrome_visible && y >= strip_y - 44.0 * scale && y <= strip_y + 44.0 * scale {
            self.gesture = GestureKind::FilmstripScrub;
            self.scrub_filmstrip(x, sw, scale);
        } else {
            self.gesture = GestureKind::None;
        }
    }

    pub fn on_touch_move(&mut self, id: i32, x: f32, y: f32, sw: f32, sh: f32, scale: f32) {
        self.touches.insert(id, (x, y));
        if self.gesture == GestureKind::Pinch && self.touches.len() >= 2 {
            let pts: Vec<(f32, f32)> = self.touches.values().copied().collect();
            let dist = (pts[0].0 - pts[1].0).hypot(pts[0].1 - pts[1].1).max(10.0);
            let next_z = (self.pinch_start_zoom * (dist / self.pinch_start_dist)).clamp(1.0, 8.0);
            self.zoom = next_z;
            self.target_zoom = next_z;
            self.clamp_pan(sw, sh);
            return;
        }

        let dx_total = x - self.drag_start.0;
        let dy_total = y - self.drag_start.1;
        let dx_step = x - self.last_touch.0;
        let dy_step = y - self.last_touch.1;
        let dt = self.last_move_ts.elapsed().as_secs_f32().max(0.002);
        self.last_touch = (x, y);
        self.last_move_ts = Instant::now();

        if self.gesture == GestureKind::FilmstripScrub {
            self.scrub_filmstrip(x, sw, scale);
            return;
        }

        if dx_total.hypot(dy_total) > 12.0 * scale {
            self.moved_beyond_tap = true;
            if self.gesture == GestureKind::None {
                if self.zoom > 1.08 {
                    self.gesture = GestureKind::Pan;
                } else if dy_total > 0.0 && dy_total.abs() > dx_total.abs() * 1.25 {
                    self.gesture = GestureKind::VerticalDismiss;
                } else {
                    self.gesture = GestureKind::HorizontalSwipe;
                }
            }
        }

        match self.gesture {
            GestureKind::HorizontalSwipe => {
                // Rubber-band resistance at first/last photo.
                let at_start = self.index == 0 && dx_total > 0.0;
                let at_end = self.index + 1 >= self.items.len() && dx_total < 0.0;
                let resist = if at_start || at_end { 0.32 } else { 1.0 };
                self.swipe_x = dx_total * resist;
                self.swipe_vx = (dx_step / dt) * resist;
            }
            GestureKind::VerticalDismiss => {
                self.dismiss_y = dy_total.max(0.0);
            }
            GestureKind::Pan => {
                self.pan_x += dx_step;
                self.pan_y += dy_step;
                self.clamp_pan(sw, sh);
            }
            _ => {}
        }
    }

    pub fn on_touch_up(&mut self, id: i32, sw: f32, sh: f32, scale: f32) {
        let pos = self.touches.remove(&id).unwrap_or(self.last_touch);
        if !self.touches.is_empty() {
            if self.gesture == GestureKind::Pinch {
                self.gesture = GestureKind::None;
            }
            return;
        }

        match self.gesture {
            GestureKind::HorizontalSwipe => {
                let threshold = sw * 0.22;
                let fling = self.swipe_vx.abs() > 750.0 * scale;
                if (self.swipe_x < -threshold || (fling && self.swipe_vx < 0.0))
                    && self.index + 1 < self.items.len()
                {
                    self.index += 1;
                    self.swipe_x += sw;
                    self.show_info = false;
                    self.delete_armed_until = None;
                    self.prefetch_around_current();
                } else if (self.swipe_x > threshold || (fling && self.swipe_vx > 0.0))
                    && self.index > 0
                {
                    self.index -= 1;
                    self.swipe_x -= sw;
                    self.show_info = false;
                    self.delete_armed_until = None;
                    self.prefetch_around_current();
                }
            }
            GestureKind::VerticalDismiss => {
                if self.dismiss_y > sh * 0.16 {
                    self.close();
                    return;
                }
            }
            GestureKind::None if !self.moved_beyond_tap => {
                self.handle_tap(pos.0, pos.1, sw, sh, scale);
            }
            _ => {}
        }
        self.gesture = GestureKind::None;
    }

    fn scrub_filmstrip(&mut self, x: f32, sw: f32, scale: f32) {
        if self.items.is_empty() {
            return;
        }
        let cell = 58.0 * scale;
        let offset_cells = ((x - sw * 0.5) / cell).round() as isize;
        let target =
            (self.index as isize + offset_cells).clamp(0, (self.items.len() - 1) as isize) as usize;
        if target != self.index {
            self.index = target;
            self.reset_view_transform();
            self.show_info = false;
            self.delete_armed_until = None;
            self.prefetch_around_current();
        }
    }

    fn handle_tap(&mut self, x: f32, y: f32, sw: f32, sh: f32, scale: f32) {
        let top_bar_h = 96.0 * scale;
        let bot_bar_y = sh - 74.0 * scale;

        if self.chrome_visible && y <= top_bar_h {
            // Top-left Back button
            if x <= 96.0 * scale {
                self.close();
                return;
            }
            // Top-right Info button
            if x >= sw - 96.0 * scale {
                self.show_info = !self.show_info;
                return;
            }
            return;
        }

        if self.chrome_visible && y >= bot_bar_y {
            // Bottom-right Delete (safe 2-tap confirm)
            if x >= sw * 0.56 {
                if self.delete_armed_until.is_some() {
                    self.delete_current();
                } else {
                    self.delete_armed_until = Some(Instant::now() + Duration::from_secs(3));
                    self.toast = Some((
                        "再次点击删除确认移除".into(),
                        Instant::now() + Duration::from_secs(3),
                    ));
                }
                return;
            }
            // Bottom-left Info toggle
            if x <= sw * 0.44 {
                self.show_info = !self.show_info;
                return;
            }
            return;
        }

        // Video Play button in center
        if let Some(cur) = self.items.get(self.index) {
            if cur.is_video && (x - sw * 0.5).hypot(y - sh * 0.5) <= 64.0 * scale {
                Self::launch_video_player(&cur.path);
                self.toast = Some((
                    "正在调用系统播放器打开视频…".into(),
                    Instant::now() + Duration::from_secs(2),
                ));
                return;
            }
        }

        // Double-tap zoom (1.0x <-> 2.8x) vs single-tap chrome toggle.
        let now = Instant::now();
        if let Some(prev_ts) = self.last_tap_ts {
            if now.duration_since(prev_ts) <= Duration::from_millis(290)
                && (x - self.last_tap_pos.0).hypot(y - self.last_tap_pos.1) <= 56.0 * scale
            {
                self.last_tap_ts = None;
                if self.target_zoom > 1.2 {
                    self.target_zoom = 1.0;
                    self.pan_x = 0.0;
                    self.pan_y = 0.0;
                } else {
                    self.target_zoom = 2.8;
                    self.pan_x = (sw * 0.5 - x) * 1.6;
                    self.pan_y = (sh * 0.5 - y) * 1.6;
                    self.clamp_pan(sw, sh);
                }
                return;
            }
        }
        self.last_tap_ts = Some(now);
        self.last_tap_pos = (x, y);
        self.chrome_visible = !self.chrome_visible;
    }

    fn delete_current(&mut self) {
        self.delete_armed_until = None;
        if self.index >= self.items.len() {
            return;
        }
        let item = self.items.remove(self.index);
        let _ = fs::remove_file(&item.path);
        // Also delete sidecar DNG if present.
        let dng = item.path.with_extension("dng");
        if dng.exists() {
            let _ = fs::remove_file(&dng);
        }
        self.full_cache.remove(&item.path);
        self.thumb_cache.remove(&item.path);
        if self.items.is_empty() {
            self.close();
            return;
        }
        if self.index >= self.items.len() {
            self.index = self.items.len() - 1;
        }
        self.reset_view_transform();
        self.prefetch_around_current();
        self.toast = Some((
            "已删除".into(),
            Instant::now() + Duration::from_millis(1400),
        ));
    }

    fn launch_video_player(path: &Path) {
        for (cmd, args) in [("mpv", vec!["--fs", "--hwdec=auto"]), ("xdg-open", vec![])] {
            let mut c = Command::new(cmd);
            c.args(&args)
                .arg(path)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null());
            if c.spawn().is_ok() {
                return;
            }
        }
    }

    fn clamp_pan(&mut self, sw: f32, sh: f32) {
        let max_x = ((self.zoom - 1.0) * sw * 0.5).max(0.0);
        let max_y = ((self.zoom - 1.0) * sh * 0.5).max(0.0);
        self.pan_x = self.pan_x.clamp(-max_x, max_x);
        self.pan_y = self.pan_y.clamp(-max_y, max_y);
    }

    /// Draws the entire 120fps GPU gallery into `dl`.
    pub fn draw(
        &mut self,
        dl: &mut DrawList,
        gfx: &mut VulkanUiRenderer,
        sw: f32,
        sh: f32,
        scale: f32,
    ) {
        let dismiss_frac = (self.dismiss_y / (sh * 0.45)).clamp(0.0, 1.0);
        let bg_alpha = (1.0 - dismiss_frac * 0.85).clamp(0.15, 1.0);
        dl.rect(0.0, 0.0, sw, sh, 0.0, [0.0, 0.0, 0.0, bg_alpha]);

        let gap = 28.0 * scale;
        let dismiss_scale = 1.0 - dismiss_frac * 0.22;

        // Draw prev, curr, next photos simultaneously for buttery 120fps swipe tracking!
        for rel in [-1isize, 0, 1] {
            let idx_i = self.index as isize + rel;
            if idx_i < 0 || idx_i >= self.items.len() as isize {
                continue;
            }
            if rel != 0 && self.swipe_x.abs() < 1.0 {
                continue;
            }
            let item = &self.items[idx_i as usize];
            let base_cx = sw * 0.5 + self.swipe_x + (rel as f32) * (sw + gap);
            let base_cy = sh * 0.5 + if rel == 0 { self.dismiss_y } else { 0.0 };

            if let Some(cached) = self.full_cache.get_mut(&item.path) {
                self.lru_clock += 1;
                cached.last_used = self.lru_clock;
                let iw = cached.width as f32;
                let ih = cached.height as f32;
                let fit = (sw / iw).min((sh * 0.88) / ih);
                let z = if rel == 0 {
                    self.zoom * dismiss_scale
                } else {
                    1.0
                };
                let dw = iw * fit * z;
                let dh = ih * fit * z;
                let px = if rel == 0 { self.pan_x } else { 0.0 };
                let py = if rel == 0 { self.pan_y } else { 0.0 };
                let radius = if rel == 0 && self.dismiss_y > 4.0 {
                    18.0 * scale
                } else {
                    0.0
                };
                dl.image(
                    cached.slot,
                    base_cx - dw * 0.5 + px,
                    base_cy - dh * 0.5 + py,
                    dw,
                    dh,
                    [0.0, 0.0, 1.0, 1.0],
                    radius,
                    [1.0, 1.0, 1.0, 1.0],
                    0.0,
                    [0.0; 4],
                );
            } else {
                // Lightweight placeholder while 12ms turbojpeg decode completes.
                dl.rect(
                    base_cx - 80.0 * scale,
                    base_cy - 22.0 * scale,
                    160.0 * scale,
                    44.0 * scale,
                    22.0 * scale,
                    [0.12, 0.12, 0.13, 0.85],
                );
                dl.text_centered(
                    &mut gfx.atlas,
                    "加载中…",
                    base_cx,
                    base_cy,
                    15.0 * scale,
                    [0.85, 0.85, 0.88, 0.9],
                );
            }

            if rel == 0 && item.is_video {
                let pr = 34.0 * scale;
                dl.shadow(
                    base_cx - pr,
                    base_cy - pr,
                    pr * 2.0,
                    pr * 2.0,
                    pr,
                    12.0 * scale,
                    [0.0, 0.0, 0.0, 0.48],
                );
                dl.glass_circle(
                    base_cx,
                    base_cy,
                    pr,
                    [0.06, 0.06, 0.08, 0.64],
                    1.4 * scale,
                    [1.0, 1.0, 1.0, 0.34],
                );
                dl.icon(
                    base_cx + 2.0 * scale,
                    base_cy,
                    28.0 * scale,
                    5,
                    [1.0, 1.0, 1.0, 0.96],
                );
            }
        }

        if !self.chrome_visible || self.dismiss_y > 16.0 * scale {
            return;
        }

        // Top floating darkroom scrim + frosted glass header (clears top punch-hole safely)
        let top_h = 98.0 * scale;
        dl.gradient_v(
            0.0,
            0.0,
            sw,
            top_h + 28.0 * scale,
            0.0,
            [0.0, 0.0, 0.0, 0.82],
            [0.0, 0.0, 0.0, 0.0],
        );
        let btn_y = 60.0 * scale;
        let btn_r = 21.0 * scale;
        let back_x = 38.0 * scale;
        dl.shadow(
            back_x - btn_r,
            btn_y - btn_r,
            btn_r * 2.0,
            btn_r * 2.0,
            btn_r,
            8.0 * scale,
            [0.0, 0.0, 0.0, 0.42],
        );
        dl.glass_circle(
            back_x,
            btn_y,
            btn_r,
            [0.09, 0.095, 0.115, 0.72],
            1.0 * scale,
            [1.0, 1.0, 1.0, 0.18],
        );
        dl.icon(back_x, btn_y, 20.0 * scale, 1, [1.0, 1.0, 1.0, 0.96]);

        let counter = format!("{} / {}", self.index + 1, self.items.len());
        let cnt_w = gfx.atlas.measure_width_mono(&counter, 14.0 * scale) + 26.0 * scale;
        let cnt_h = 30.0 * scale;
        dl.glass_rect(
            (sw - cnt_w) * 0.5,
            btn_y - cnt_h * 0.5,
            cnt_w,
            cnt_h,
            cnt_h * 0.5,
            [0.08, 0.085, 0.10, 0.62],
            0.9 * scale,
            [1.0, 1.0, 1.0, 0.14],
        );
        dl.text_mono_centered(
            &mut gfx.atlas,
            &counter,
            sw * 0.5,
            btn_y,
            14.0 * scale,
            [1.0, 1.0, 1.0, 0.96],
        );

        let info_x = sw - 38.0 * scale;
        dl.shadow(
            info_x - btn_r,
            btn_y - btn_r,
            btn_r * 2.0,
            btn_r * 2.0,
            btn_r,
            8.0 * scale,
            [0.0, 0.0, 0.0, 0.42],
        );
        dl.glass_circle(
            info_x,
            btn_y,
            btn_r,
            if self.show_info {
                [1.0, 0.745, 0.04, 0.22]
            } else {
                [0.09, 0.095, 0.115, 0.72]
            },
            1.0 * scale,
            if self.show_info {
                [1.0, 0.745, 0.04, 0.75]
            } else {
                [1.0, 1.0, 1.0, 0.18]
            },
        );
        dl.icon(
            info_x,
            btn_y,
            20.0 * scale,
            7,
            if self.show_info {
                [1.0, 0.745, 0.04, 1.0]
            } else {
                [1.0, 1.0, 1.0, 0.94]
            },
        );

        // Bottom gradient + 120fps GPU filmstrip scrubber + frosted action dock
        let bot_h = 186.0 * scale;
        dl.gradient_v(
            0.0,
            sh - bot_h,
            sw,
            bot_h,
            0.0,
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.92],
        );

        let strip_cy = sh - 118.0 * scale;
        let cell = 56.0 * scale;
        let thumb_s = 46.0 * scale;
        for rel in -5isize..=5isize {
            let idx_i = self.index as isize + rel;
            if idx_i < 0 || idx_i >= self.items.len() as isize {
                continue;
            }
            let cx = sw * 0.5 + (rel as f32) * cell;
            let active = rel == 0;
            let sz = if active { thumb_s * 1.18 } else { thumb_s };
            let item = &self.items[idx_i as usize];
            if active {
                dl.shadow(
                    cx - sz * 0.5,
                    strip_cy - sz * 0.5,
                    sz,
                    sz,
                    10.0 * scale,
                    8.0 * scale,
                    [0.0, 0.0, 0.0, 0.52],
                );
            }
            if let Some(tc) = self.thumb_cache.get(&item.path) {
                dl.image(
                    tc.slot,
                    cx - sz * 0.5,
                    strip_cy - sz * 0.5,
                    sz,
                    sz,
                    [0.0, 0.0, 1.0, 1.0],
                    10.0 * scale,
                    [1.0, 1.0, 1.0, if active { 1.0 } else { 0.68 }],
                    if active { 2.0 * scale } else { 0.9 * scale },
                    if active {
                        [1.0, 0.745, 0.04, 0.95]
                    } else {
                        [1.0, 1.0, 1.0, 0.16]
                    },
                );
            } else {
                dl.glass_rect(
                    cx - sz * 0.5,
                    strip_cy - sz * 0.5,
                    sz,
                    sz,
                    10.0 * scale,
                    [0.12, 0.12, 0.14, 0.80],
                    0.9 * scale,
                    [1.0, 1.0, 1.0, 0.14],
                );
            }
            if item.is_video {
                dl.icon(cx, strip_cy, 16.0 * scale, 5, [1.0, 1.0, 1.0, 0.92]);
            }
        }
        // Subtle edge fade scrims over filmstrip edges
        let fade_w = 48.0 * scale;
        dl.gradient_h(
            0.0,
            strip_cy - 34.0 * scale,
            fade_w,
            68.0 * scale,
            0.0,
            [0.0, 0.0, 0.0, 0.92],
            [0.0, 0.0, 0.0, 0.0],
        );
        dl.gradient_h(
            sw - fade_w,
            strip_cy - 34.0 * scale,
            fade_w,
            68.0 * scale,
            0.0,
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.92],
        );

        // Bottom frosted glass action pills: Photo Info & Safe 2-Tap Delete
        let act_y = sh - 46.0 * scale;
        let pill_h = 38.0 * scale;
        let info_w = 118.0 * scale;
        let info_cx = sw * 0.25;
        dl.glass_rect(
            info_cx - info_w * 0.5,
            act_y - pill_h * 0.5,
            info_w,
            pill_h,
            pill_h * 0.5,
            if self.show_info {
                [1.0, 0.745, 0.04, 0.18]
            } else {
                [0.10, 0.105, 0.125, 0.72]
            },
            0.9 * scale,
            if self.show_info {
                [1.0, 0.745, 0.04, 0.65]
            } else {
                [1.0, 1.0, 1.0, 0.16]
            },
        );
        let info_col = if self.show_info {
            [1.0, 0.745, 0.04, 1.0]
        } else {
            [0.95, 0.95, 0.98, 0.94]
        };
        dl.icon(info_cx - 32.0 * scale, act_y, 17.0 * scale, 7, info_col);
        dl.text_centered(
            &mut gfx.atlas,
            if self.show_info {
                "隐藏详情"
            } else {
                "照片详情"
            },
            info_cx + 12.0 * scale,
            act_y,
            13.5 * scale,
            info_col,
        );

        let armed = self.delete_armed_until.is_some();
        let del_w = if armed { 122.0 * scale } else { 104.0 * scale };
        let del_cx = sw * 0.75;
        let del_col = if armed {
            [1.0, 0.28, 0.24, 1.0]
        } else {
            [0.95, 0.95, 0.98, 0.92]
        };
        dl.glass_rect(
            del_cx - del_w * 0.5,
            act_y - pill_h * 0.5,
            del_w,
            pill_h,
            pill_h * 0.5,
            if armed {
                [0.98, 0.22, 0.19, 0.22]
            } else {
                [0.10, 0.105, 0.125, 0.72]
            },
            0.9 * scale,
            if armed {
                [1.0, 0.30, 0.25, 0.72]
            } else {
                [1.0, 1.0, 1.0, 0.16]
            },
        );
        dl.icon(
            del_cx - if armed { 34.0 } else { 20.0 } * scale,
            act_y,
            18.0 * scale,
            6,
            del_col,
        );
        dl.text_centered(
            &mut gfx.atlas,
            if armed { "确认删除" } else { "删除" },
            del_cx + if armed { 12.0 } else { 14.0 } * scale,
            act_y,
            13.5 * scale,
            del_col,
        );

        // Floating Darkroom Frosted Glass EXIF / Metadata Card
        if self.show_info {
            if let Some(cur) = self.items.get(self.index) {
                let (meta_line, exif_line) = self
                    .full_cache
                    .get(&cur.path)
                    .map(|c| (c.meta_line.clone(), c.exif_summary.clone()))
                    .unwrap_or_else(|| {
                        (
                            cur.path
                                .file_name()
                                .and_then(|s| s.to_str())
                                .unwrap_or("")
                                .to_string(),
                            "正在读取 EXIF 信息…".into(),
                        )
                    });
                let card_w = sw - 32.0 * scale;
                let card_h = 88.0 * scale;
                let card_x = 16.0 * scale;
                let card_y = strip_cy - 36.0 * scale - card_h - 14.0 * scale;
                dl.shadow(
                    card_x,
                    card_y,
                    card_w,
                    card_h,
                    18.0 * scale,
                    12.0 * scale,
                    [0.0, 0.0, 0.0, 0.50],
                );
                dl.glass_rect(
                    card_x,
                    card_y,
                    card_w,
                    card_h,
                    18.0 * scale,
                    [0.075, 0.08, 0.095, 0.88],
                    1.0 * scale,
                    [1.0, 1.0, 1.0, 0.16],
                );
                dl.text(
                    &mut gfx.atlas,
                    &meta_line,
                    card_x + 18.0 * scale,
                    card_y + 34.0 * scale,
                    13.5 * scale,
                    [1.0, 1.0, 1.0, 0.96],
                );
                // Delicate hairline divider between filename and EXIF readout
                dl.rect(
                    card_x + 18.0 * scale,
                    card_y + 45.0 * scale,
                    card_w - 36.0 * scale,
                    (0.8 * scale).max(1.0),
                    0.0,
                    [1.0, 1.0, 1.0, 0.10],
                );
                dl.text_mono(
                    &mut gfx.atlas,
                    &exif_line,
                    card_x + 18.0 * scale,
                    card_y + 68.0 * scale,
                    12.5 * scale,
                    [1.0, 0.745, 0.04, 0.96],
                );
            }
        }

        // Gallery Frosted Toast Pill
        if let Some((msg, _)) = &self.toast {
            let tw = gfx.atlas.measure_width(msg, 13.5 * scale) + 32.0 * scale;
            let th = 36.0 * scale;
            let tx = (sw - tw) * 0.5;
            let ty = top_h + 6.0 * scale;
            dl.shadow(
                tx,
                ty,
                tw,
                th,
                18.0 * scale,
                10.0 * scale,
                [0.0, 0.0, 0.0, 0.44],
            );
            dl.glass_rect(
                tx,
                ty,
                tw,
                th,
                18.0 * scale,
                [0.08, 0.085, 0.10, 0.86],
                0.9 * scale,
                [1.0, 1.0, 1.0, 0.16],
            );
            dl.text_centered(
                &mut gfx.atlas,
                msg,
                sw * 0.5,
                ty + th * 0.5,
                13.5 * scale,
                [1.0, 1.0, 1.0, 0.96],
            );
        }
    }
}
