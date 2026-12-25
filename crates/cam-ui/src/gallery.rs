//! Mobile-grade interactive photo & video gallery overlay for `com.opluscam.linux`.
//!
//! Architectural highlights (Stage 5 Overhaul):
//! - **Zero main-thread decode stalls**: full-res JPEGs (12.5MP / 50MP) and MP4
//!   video posters + `ffprobe` metadata are decoded asynchronously on a background
//!   worker thread with an in-memory LRU cache and ±1 neighbor prefetching.
//! - **Interactive filmstrip thumbnail bar**: smooth horizontal `ScrolledWindow`
//!   with async `58×58` square thumbnails, video badges, and instant tap-to-jump.
//! - **Conflict-free touch gestures**: live finger-tracking horizontal swipe at
//!   `1.0x`, focal-point double-tap zoom (`1.0x <-> 2.8x`), pinch-to-zoom
//!   (`1.0x .. 6.0x`), clamped pan while zoomed, and single-tap chrome toggle
//!   that never collides with drags/swipes.
//! - **Video playback with fallback**: native `gtk4::Video` plus one-tap external
//!   player launch (`xdg-open`) and rich resolution/FPS/codec/EXIF metadata card.
//! - **Denial Back-gesture integration**: `is_open()` / `handle_back()` / `close()`
//!   dismisses info card -> armed delete -> fullscreen viewer cleanly.

use gtk4::cairo;
use gtk4::gdk;
use gtk4::gio;
use gtk4::glib;
use gtk4::prelude::*;
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::rc::Rc;
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

const MAX_DISPLAY_EDGE: u32 = 1600;
const FILMSTRIP_THUMB_PX: u32 = 112;
const LRU_CACHE_CAPACITY: usize = 6;

#[derive(Clone, Debug)]
pub struct MediaItem {
    pub path: PathBuf,
    pub is_video: bool,
}

impl MediaItem {
    pub fn list_in_dir(dir: &Path) -> Vec<Self> {
        let mut items: Vec<Self> = fs::read_dir(dir)
            .ok()
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .filter_map(|p| {
                let ext = p.extension()?.to_str()?.to_ascii_lowercase();
                match ext.as_str() {
                    "jpg" | "jpeg" | "png" => Some(Self {
                        path: p,
                        is_video: false,
                    }),
                    "mp4" | "mkv" | "mov" => Some(Self {
                        path: p,
                        is_video: true,
                    }),
                    _ => None,
                }
            })
            .collect();
        items.sort_by(|a, b| {
            let ma = fs::metadata(&a.path).and_then(|m| m.modified()).ok();
            let mb = fs::metadata(&b.path).and_then(|m| m.modified()).ok();
            mb.cmp(&ma)
        });
        items
    }
}

/// Decoded BGRA8 image payload ready to wrap into a Cairo `ImageSurface`.
#[derive(Clone)]
struct DecodedImage {
    bgra: Vec<u8>,
    disp_w: i32,
    disp_h: i32,
    meta_summary: String,
    meta_detail: String,
}

#[derive(Clone)]
struct DecodedThumb {
    bgra: Vec<u8>,
    size: i32,
}

enum DecodeRequest {
    Full { path: PathBuf, is_video: bool },
    Thumb { path: PathBuf, is_video: bool },
    RotateCw90 { path: PathBuf },
}

enum DecodeResult {
    Full {
        path: PathBuf,
        image: Option<DecodedImage>,
    },
    Thumb {
        path: PathBuf,
        thumb: Option<DecodedThumb>,
    },
    Rotated {
        path: PathBuf,
        image: Option<DecodedImage>,
        thumb: Option<DecodedThumb>,
    },
}

fn format_bytes(bytes: u64) -> String {
    if bytes >= 1024 * 1024 {
        format!("{:.2} MB", bytes as f64 / (1024.0 * 1024.0))
    } else {
        format!("{} KB", (bytes / 1024).max(1))
    }
}

/// Downscales BGRA8 (`B8G8R8A8_PREMULTIPLIED`) with bilinear box sampling so
/// giant 50MP/12.5MP photos display crisply at `<= 1600px` with low RAM usage.
fn downscale_bgra(src: &[u8], src_w: u32, src_h: u32, max_edge: u32) -> (Vec<u8>, u32, u32) {
    let long = src_w.max(src_h);
    if long <= max_edge || src_w == 0 || src_h == 0 {
        return (src.to_vec(), src_w, src_h);
    }
    let scale = max_edge as f64 / long as f64;
    let dst_w = ((src_w as f64 * scale).round() as u32).max(1);
    let dst_h = ((src_h as f64 * scale).round() as u32).max(1);
    let mut dst = vec![0u8; (dst_w as usize) * (dst_h as usize) * 4];
    let sw = src_w as usize;
    let sh = src_h as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;

    for y in 0..dh {
        let fy = (y as f64 + 0.5) * (sh as f64) / (dh as f64) - 0.5;
        let y0 = (fy.floor().max(0.0) as usize).min(sh - 1);
        let y1 = (y0 + 1).min(sh - 1);
        let wy = (fy - y0 as f64).clamp(0.0, 1.0);
        for x in 0..dw {
            let fx = (x as f64 + 0.5) * (sw as f64) / (dw as f64) - 0.5;
            let x0 = (fx.floor().max(0.0) as usize).min(sw - 1);
            let x1 = (x0 + 1).min(sw - 1);
            let wx = (fx - x0 as f64).clamp(0.0, 1.0);

            let i00 = (y0 * sw + x0) * 4;
            let i10 = (y0 * sw + x1) * 4;
            let i01 = (y1 * sw + x0) * 4;
            let i11 = (y1 * sw + x1) * 4;
            let di = (y * dw + x) * 4;
            let w00 = (1.0 - wx) * (1.0 - wy);
            let w10 = wx * (1.0 - wy);
            let w01 = (1.0 - wx) * wy;
            let w11 = wx * wy;
            for c in 0..4 {
                let v = src[i00 + c] as f64 * w00
                    + src[i10 + c] as f64 * w10
                    + src[i01 + c] as f64 * w01
                    + src[i11 + c] as f64 * w11;
                dst[di + c] = v.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    (dst, dst_w, dst_h)
}

fn crop_square_thumb_bgra(src: &[u8], src_w: u32, src_h: u32, out_px: u32) -> Option<DecodedThumb> {
    if src_w == 0 || src_h == 0 || src.len() < (src_w as usize) * (src_h as usize) * 4 {
        return None;
    }
    let side = src_w.min(src_h);
    let x0 = (src_w - side) / 2;
    let y0 = (src_h - side) / 2;
    let d = out_px as usize;
    let mut out = vec![0u8; d * d * 4];
    for ty in 0..d {
        let sy = (y0 + (ty as u32 * side) / out_px).min(src_h - 1) as usize;
        for tx in 0..d {
            let sx = (x0 + (tx as u32 * side) / out_px).min(src_w - 1) as usize;
            let si = (sy * src_w as usize + sx) * 4;
            let di = (ty * d + tx) * 4;
            out[di..di + 4].copy_from_slice(&src[si..si + 4]);
        }
    }
    Some(DecodedThumb {
        bgra: out,
        size: out_px as i32,
    })
}

/// Formats rich EXIF metadata lines from a JPEG's APP1 TIFF segment using our
/// pure-Rust binary EXIF parser (Model, LensModel, DateTimeOriginal, ExposureTime,
/// FNumber, ISO, FocalLength, Orientation) plus DNG sidecar badge.
fn format_jpeg_exif_lines(path: &Path) -> Option<String> {
    let bytes = fs::read(path).ok()?;
    let mut lines = Vec::new();
    if let Some(ex) = cam_photo::capture::parse_jpeg_exif(&bytes) {
        if let Some(dt) = ex.date_time_original.or(ex.date_time) {
            lines.push(format!("拍摄时间：{dt}"));
        }
        if let Some(model) = ex.model {
            let make_prefix = ex
                .make
                .filter(|m| !model.to_ascii_lowercase().contains(&m.to_ascii_lowercase()))
                .map(|m| format!("{m} "))
                .unwrap_or_default();
            lines.push(format!("设备：{make_prefix}{model}"));
        }
        if let Some(lens) = ex.lens_model {
            lines.push(format!("镜头：{lens}"));
        }
        let mut shot_parts = Vec::new();
        if let Some(f) = ex.f_number {
            shot_parts.push(format!("f/{f:.1}"));
        }
        if let Some(exp) = ex.exposure_time_s {
            if exp > 0.0 && exp < 0.5 {
                shot_parts.push(format!("1/{:.0}s", (1.0 / exp).round()));
            } else {
                shot_parts.push(format!("{exp:.2}s"));
            }
        }
        if let Some(iso) = ex.iso {
            shot_parts.push(format!("ISO {iso}"));
        }
        if let Some(fl) = ex.focal_length_mm {
            if let Some(eq) = ex.focal_length_35mm {
                shot_parts.push(format!("{fl:.2}mm ({eq}mm)"));
            } else {
                shot_parts.push(format!("{fl:.2}mm"));
            }
        }
        if !shot_parts.is_empty() {
            lines.push(format!("参数：{}", shot_parts.join("  ·  ")));
        }
        if let Some(orient) = ex.orientation {
            lines.push(format!("方向：EXIF Orientation {orient}"));
        }
    }
    let dng_path = path.with_extension("dng");
    if dng_path.exists() {
        lines.push("RAW 伴生文件：含 10-bit DNG".into());
    }
    if lines.is_empty() {
        None
    } else {
        Some(lines.join("\n"))
    }
}

/// Rotates a photo 90 degrees clockwise on disk (preserving original EXIF segment),
/// then returns the refreshed display image and square filmstrip thumbnail.
fn rotate_photo_90_cw_on_disk(path: &Path) -> (Option<DecodedImage>, Option<DecodedThumb>) {
    let orig_bytes = fs::read(path).ok();
    let orig_exif = orig_bytes
        .as_deref()
        .and_then(cam_photo::capture::extract_jpeg_exif_tiff);
    let Some(tex) = gdk::Texture::from_filename(path).ok() else {
        return (None, None);
    };
    let w = tex.width().max(1) as usize;
    let h = tex.height().max(1) as usize;
    let mut bgra = vec![0u8; w * h * 4];
    tex.download(&mut bgra, w * 4);

    // 90 degrees clockwise pixel transpose: dst(new_w = h, new_h = w),
    // dst_x = h - 1 - src_y, dst_y = src_x.
    let new_w = h;
    let new_h = w;
    let mut rot_rgb = vec![0u8; new_w * new_h * 3];
    for sy in 0..h {
        let dx = h - 1 - sy;
        for sx in 0..w {
            let dy = sx;
            let si = (sy * w + sx) * 4;
            let di = (dy * new_w + dx) * 3;
            // GDK download is BGRA8 (B=0, G=1, R=2, A=3).
            rot_rgb[di] = bgra[si + 2];
            rot_rgb[di + 1] = bgra[si + 1];
            rot_rgb[di + 2] = bgra[si];
        }
    }
    let Ok(mut jpg) =
        cam_photo::capture::encode_rgb8_to_jpeg(&rot_rgb, new_w as u32, new_h as u32, 95)
    else {
        return (None, None);
    };
    if let Some(tiff) = orig_exif {
        jpg = cam_photo::capture::inject_raw_app1_exif(&jpg, &tiff);
    }
    if fs::write(path, &jpg).is_err() {
        return (None, None);
    }
    let full = decode_full_media(path, false);
    let thumb = decode_thumb_media(path, false);
    (full, thumb)
}

/// Probes video resolution, FPS, codec, and duration via `ffprobe` on worker thread.
fn probe_video_metadata(path: &Path) -> (u32, u32, String, String) {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let bytes = fs::metadata(path).map_or(0, |m| m.len());
    let size_str = format_bytes(bytes);

    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate,codec_name",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1",
        ])
        .arg(path)
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output();

    let mut w = 0u32;
    let mut h = 0u32;
    let mut codec = String::from("MP4");
    let mut fps_str = String::new();
    let mut dur_secs = 0.0f64;

    if let Ok(o) = out {
        let text = String::from_utf8_lossy(&o.stdout);
        for line in text.lines() {
            if let Some((k, v)) = line.split_once('=') {
                match k.trim() {
                    "width" => w = v.trim().parse().unwrap_or(0),
                    "height" => h = v.trim().parse().unwrap_or(0),
                    "codec_name" => codec = v.trim().to_ascii_uppercase(),
                    "r_frame_rate" => {
                        if let Some((n, d)) = v.trim().split_once('/') {
                            let nf: f64 = n.parse::<f64>().unwrap_or(0.0);
                            let df: f64 = d.parse::<f64>().unwrap_or(1.0).max(1.0);
                            if nf > 0.0 {
                                fps_str = format!("{:.0}fps", nf / df);
                            }
                        }
                    }
                    "duration" => dur_secs = v.trim().parse().unwrap_or(0.0),
                    _ => {}
                }
            }
        }
    }

    let dur_fmt = if dur_secs >= 1.0 {
        let s = dur_secs.round() as u64;
        format!("{:02}:{:02}", s / 60, s % 60)
    } else {
        "00:00".into()
    };

    let summary = if w > 0 && h > 0 {
        format!("{w}×{h} {fps_str} · {dur_fmt} · {size_str}")
    } else {
        format!("{name} · {size_str}")
    };
    let detail = format!(
        "文件：{name}\n格式：{codec} 视频 ({dur_fmt})\n分辨率：{w} × {h}  {fps_str}\n大小：{size_str}\n路径：{}",
        path.display()
    );
    (w, h, summary, detail)
}

fn extract_video_poster_texture(path: &Path, scale_w: u32) -> Option<gdk::Texture> {
    let out = Command::new("ffmpeg")
        .args([
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            "0.1",
            "-i",
        ])
        .arg(path)
        .args([
            "-frames:v",
            "1",
            "-vf",
            &format!("scale={scale_w}:-1"),
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "pipe:1",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    if !out.status.success() || out.stdout.is_empty() {
        return None;
    }
    let bytes = glib::Bytes::from_owned(out.stdout);
    gdk::Texture::from_bytes(&bytes).ok()
}

fn decode_full_media(path: &Path, is_video: bool) -> Option<DecodedImage> {
    if is_video {
        let (_vw, _vh, summary, detail) = probe_video_metadata(path);
        let tex = extract_video_poster_texture(path, 720);
        if let Some(t) = tex {
            let w = t.width().max(1) as u32;
            let h = t.height().max(1) as u32;
            let mut bgra = vec![0u8; (w as usize) * (h as usize) * 4];
            t.download(&mut bgra, (w as usize) * 4);
            return Some(DecodedImage {
                bgra,
                disp_w: w as i32,
                disp_h: h as i32,
                meta_summary: summary,
                meta_detail: detail,
            });
        }
        return Some(DecodedImage {
            bgra: Vec::new(),
            disp_w: 0,
            disp_h: 0,
            meta_summary: summary,
            meta_detail: detail,
        });
    }

    let tex = gdk::Texture::from_filename(path).ok()?;
    let orig_w = tex.width().max(1) as u32;
    let orig_h = tex.height().max(1) as u32;
    let mut full_bgra = vec![0u8; (orig_w as usize) * (orig_h as usize) * 4];
    tex.download(&mut full_bgra, (orig_w as usize) * 4);
    let (bgra, dw, dh) = downscale_bgra(&full_bgra, orig_w, orig_h, MAX_DISPLAY_EDGE);

    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let bytes = fs::metadata(path).map_or(0, |m| m.len());
    let size_str = format_bytes(bytes);
    let mp = (orig_w as f64 * orig_h as f64) / 1_000_000.0;
    let exif_line = format_jpeg_exif_lines(path)
        .map(|h| format!("\n{h}"))
        .unwrap_or_default();
    let meta_summary = format!("{orig_w}×{orig_h} · {size_str}");
    let meta_detail = format!(
        "文件：{name}\n分辨率：{orig_w} × {orig_h} ({mp:.1} MP)\n大小：{size_str}{exif_line}\n路径：{}",
        path.display()
    );
    Some(DecodedImage {
        bgra,
        disp_w: dw as i32,
        disp_h: dh as i32,
        meta_summary,
        meta_detail,
    })
}

fn decode_thumb_media(path: &Path, is_video: bool) -> Option<DecodedThumb> {
    let tex = if is_video {
        extract_video_poster_texture(path, 160)?
    } else {
        gdk::Texture::from_filename(path).ok()?
    };
    let w = tex.width().max(1) as u32;
    let h = tex.height().max(1) as u32;
    let mut bgra = vec![0u8; (w as usize) * (h as usize) * 4];
    tex.download(&mut bgra, (w as usize) * 4);
    crop_square_thumb_bgra(&bgra, w, h, FILMSTRIP_THUMB_PX)
}

struct ImageCanvasState {
    surface: Option<cairo::ImageSurface>,
    img_w: i32,
    img_h: i32,
    loading: bool,
    scale: f64,
    pan_x: f64,
    pan_y: f64,
    swipe_dx: f64,
    drag_base_x: f64,
    drag_base_y: f64,
    pinch_base_scale: f64,
    did_drag: bool,
}

impl Default for ImageCanvasState {
    fn default() -> Self {
        Self {
            surface: None,
            img_w: 0,
            img_h: 0,
            loading: false,
            scale: 1.0,
            pan_x: 0.0,
            pan_y: 0.0,
            swipe_dx: 0.0,
            drag_base_x: 0.0,
            drag_base_y: 0.0,
            pinch_base_scale: 1.0,
            did_drag: false,
        }
    }
}

impl ImageCanvasState {
    fn reset_view(&mut self) {
        self.scale = 1.0;
        self.pan_x = 0.0;
        self.pan_y = 0.0;
        self.swipe_dx = 0.0;
    }

    fn set_decoded(&mut self, img: &DecodedImage) {
        self.loading = false;
        self.reset_view();
        if img.disp_w > 0 && img.disp_h > 0 && !img.bgra.is_empty() {
            let stride = img.disp_w * 4;
            if let Ok(surf) = cairo::ImageSurface::create_for_data(
                img.bgra.clone(),
                cairo::Format::ARgb32,
                img.disp_w,
                img.disp_h,
                stride,
            ) {
                self.surface = Some(surf);
                self.img_w = img.disp_w;
                self.img_h = img.disp_h;
                return;
            }
        }
        self.surface = None;
        self.img_w = 0;
        self.img_h = 0;
    }
}

/// Handle to the full-screen interactive mobile media gallery overlay.
#[derive(Clone)]
pub struct GalleryOverlay {
    pub root: gtk4::Overlay,
    open_fn: Rc<dyn Fn()>,
    close_fn: Rc<dyn Fn()>,
    back_fn: Rc<dyn Fn() -> bool>,
}

impl GalleryOverlay {
    pub fn open(&self) {
        (self.open_fn)();
    }

    pub fn close(&self) {
        (self.close_fn)();
    }

    pub fn is_open(&self) -> bool {
        self.root.is_visible()
    }

    /// Handles Denial system Back gesture (`XF86Back` / `Escape`) while gallery
    /// is visible. Returns `true` if the event was consumed.
    pub fn handle_back(&self) -> bool {
        (self.back_fn)()
    }

    pub fn build(media_dir: PathBuf, on_media_deleted: Rc<dyn Fn()>) -> Self {
        let root = gtk4::Overlay::new();
        root.add_css_class("gallery-overlay");
        root.set_hexpand(true);
        root.set_vexpand(true);
        root.set_visible(false);

        // Background async image/poster decode worker (never blocks GTK main thread!).
        let (req_tx, req_rx) = mpsc::channel::<DecodeRequest>();
        let (res_tx, res_rx) = mpsc::channel::<DecodeResult>();
        thread::spawn(move || {
            while let Ok(req) = req_rx.recv() {
                match req {
                    DecodeRequest::Full { path, is_video } => {
                        let image = decode_full_media(&path, is_video);
                        let _ = res_tx.send(DecodeResult::Full { path, image });
                    }
                    DecodeRequest::Thumb { path, is_video } => {
                        let thumb = decode_thumb_media(&path, is_video);
                        let _ = res_tx.send(DecodeResult::Thumb { path, thumb });
                    }
                    DecodeRequest::RotateCw90 { path } => {
                        let (image, thumb) = rotate_photo_90_cw_on_disk(&path);
                        let _ = res_tx.send(DecodeResult::Rotated { path, image, thumb });
                    }
                }
            }
        });

        let items: Rc<RefCell<Vec<MediaItem>>> = Rc::new(RefCell::new(Vec::new()));
        let current_idx = Rc::new(Cell::new(0usize));
        let chrome_visible = Rc::new(Cell::new(true));
        let info_visible = Rc::new(Cell::new(false));
        let confirm_delete = Rc::new(Cell::new(false));
        let canvas_state = Rc::new(RefCell::new(ImageCanvasState::default()));

        let full_cache: Rc<RefCell<HashMap<PathBuf, DecodedImage>>> =
            Rc::new(RefCell::new(HashMap::new()));
        let full_lru: Rc<RefCell<VecDeque<PathBuf>>> = Rc::new(RefCell::new(VecDeque::new()));
        let full_inflight: Rc<RefCell<HashSet<PathBuf>>> = Rc::new(RefCell::new(HashSet::new()));
        let thumb_cache: Rc<RefCell<HashMap<PathBuf, DecodedThumb>>> =
            Rc::new(RefCell::new(HashMap::new()));
        let thumb_inflight: Rc<RefCell<HashSet<PathBuf>>> = Rc::new(RefCell::new(HashSet::new()));
        let strip_buttons: Rc<RefCell<Vec<(PathBuf, gtk4::Button, gtk4::DrawingArea)>>> =
            Rc::new(RefCell::new(Vec::new()));

        // Base content stack: interactive photo canvas vs. video player vs. empty placeholder
        let stage_stack = gtk4::Stack::new();
        stage_stack.set_hexpand(true);
        stage_stack.set_vexpand(true);

        let photo_canvas = gtk4::DrawingArea::new();
        photo_canvas.set_hexpand(true);
        photo_canvas.set_vexpand(true);
        {
            let cs = Rc::clone(&canvas_state);
            photo_canvas.set_draw_func(move |_, cr, w, h| {
                let wf = w as f64;
                let hf = h as f64;
                cr.set_source_rgb(0.0, 0.0, 0.0);
                let _ = cr.paint();

                let st = cs.borrow();
                let Some(surf) = &st.surface else {
                    if st.loading {
                        cr.set_source_rgba(1.0, 1.0, 1.0, 0.65);
                        cr.select_font_face(
                            "Sans",
                            cairo::FontSlant::Normal,
                            cairo::FontWeight::Normal,
                        );
                        cr.set_font_size(16.0);
                        let msg = "加载中…";
                        if let Ok(ext) = cr.text_extents(msg) {
                            cr.move_to((wf - ext.width()) * 0.5, hf * 0.5);
                            let _ = cr.show_text(msg);
                        }
                    }
                    return;
                };
                let iw = st.img_w.max(1) as f64;
                let ih = st.img_h.max(1) as f64;
                let fit = (wf / iw).min(hf / ih);
                let eff_scale = fit * st.scale;
                let draw_w = iw * eff_scale;
                let draw_h = ih * eff_scale;
                let max_pan_x = ((draw_w - wf) * 0.5).max(0.0);
                let max_pan_y = ((draw_h - hf) * 0.5).max(0.0);
                let px = st.pan_x.clamp(-max_pan_x, max_pan_x) + st.swipe_dx;
                let py = st.pan_y.clamp(-max_pan_y, max_pan_y);

                let _ = cr.save();
                cr.translate(wf * 0.5 + px, hf * 0.5 + py);
                cr.scale(eff_scale, eff_scale);
                cr.translate(-iw * 0.5, -ih * 0.5);
                let _ = cr.set_source_surface(surf, 0.0, 0.0);
                cr.source().set_filter(cairo::Filter::Bilinear);
                let _ = cr.paint();
                let _ = cr.restore();
            });
        }
        stage_stack.add_named(&photo_canvas, Some("photo"));

        let video_widget = gtk4::Video::new();
        video_widget.set_autoplay(true);
        video_widget.set_loop(true);
        video_widget.set_hexpand(true);
        video_widget.set_vexpand(true);
        let video_box = gtk4::Box::new(gtk4::Orientation::Vertical, 0);
        video_box.set_hexpand(true);
        video_box.set_vexpand(true);
        video_box.set_margin_top(76);
        video_box.set_margin_bottom(164);
        video_box.append(&video_widget);
        stage_stack.add_named(&video_box, Some("video"));

        let empty_lbl = gtk4::Label::new(Some("相册暂无照片或录像"));
        empty_lbl.add_css_class("gallery-title");
        empty_lbl.set_halign(gtk4::Align::Center);
        empty_lbl.set_valign(gtk4::Align::Center);
        stage_stack.add_named(&empty_lbl, Some("empty"));

        root.set_child(Some(&stage_stack));

        // Top Bar overlay
        let top_bar = gtk4::Box::new(gtk4::Orientation::Horizontal, 10);
        top_bar.add_css_class("gallery-top-bar");
        top_bar.set_halign(gtk4::Align::Fill);
        top_bar.set_valign(gtk4::Align::Start);

        let btn_back = gtk4::Button::with_label("← 返回");
        btn_back.add_css_class("gallery-action-btn");

        let title_col = gtk4::Box::new(gtk4::Orientation::Vertical, 2);
        title_col.set_hexpand(true);
        title_col.set_valign(gtk4::Align::Center);
        let lbl_title = gtk4::Label::new(Some(""));
        lbl_title.add_css_class("gallery-title");
        lbl_title.set_halign(gtk4::Align::Center);
        let lbl_sub = gtk4::Label::new(Some(""));
        lbl_sub.add_css_class("gallery-sub");
        lbl_sub.set_halign(gtk4::Align::Center);
        lbl_sub.set_ellipsize(gtk4::pango::EllipsizeMode::Middle);
        title_col.append(&lbl_title);
        title_col.append(&lbl_sub);

        let btn_info = gtk4::Button::with_label("详情");
        btn_info.add_css_class("gallery-action-btn");

        top_bar.append(&btn_back);
        top_bar.append(&title_col);
        top_bar.append(&btn_info);
        root.add_overlay(&top_bar);

        // Slide-up EXIF Details Drawer (Revealer + close header)
        let info_revealer = gtk4::Revealer::new();
        info_revealer.set_transition_type(gtk4::RevealerTransitionType::SlideUp);
        info_revealer.set_transition_duration(220);
        info_revealer.set_reveal_child(false);
        info_revealer.set_halign(gtk4::Align::Fill);
        info_revealer.set_valign(gtk4::Align::End);
        info_revealer.set_margin_bottom(172);

        let info_card = gtk4::Box::new(gtk4::Orientation::Vertical, 8);
        info_card.add_css_class("gallery-info-card");
        let info_hdr = gtk4::Label::new(Some("EXIF 详细信息"));
        info_hdr.add_css_class("gallery-info-header");
        info_hdr.set_halign(gtk4::Align::Start);
        let info_lbl = gtk4::Label::new(Some(""));
        info_lbl.add_css_class("gallery-info-text");
        info_lbl.set_halign(gtk4::Align::Start);
        info_lbl.set_wrap(true);
        info_lbl.set_selectable(true);
        info_card.append(&info_hdr);
        info_card.append(&info_lbl);
        info_revealer.set_child(Some(&info_card));
        root.add_overlay(&info_revealer);

        // Bottom Dock: Filmstrip Thumbnail Strip + Action Bar
        let bottom_bar = gtk4::Box::new(gtk4::Orientation::Vertical, 10);
        bottom_bar.add_css_class("gallery-bottom-bar");
        bottom_bar.set_halign(gtk4::Align::Fill);
        bottom_bar.set_valign(gtk4::Align::End);

        let strip_box = gtk4::Box::new(gtk4::Orientation::Horizontal, 6);
        strip_box.add_css_class("gallery-filmstrip-box");
        strip_box.set_halign(gtk4::Align::Start);
        strip_box.set_valign(gtk4::Align::Center);

        let strip_scroll = gtk4::ScrolledWindow::new();
        strip_scroll.add_css_class("gallery-filmstrip-scroll");
        strip_scroll.set_policy(gtk4::PolicyType::Automatic, gtk4::PolicyType::Never);
        strip_scroll.set_min_content_height(66);
        strip_scroll.set_hexpand(true);
        strip_scroll.set_child(Some(&strip_box));
        bottom_bar.append(&strip_scroll);

        let action_row = gtk4::Box::new(gtk4::Orientation::Horizontal, 8);
        action_row.set_halign(gtk4::Align::Fill);

        let btn_prev = gtk4::Button::with_label("上一张");
        btn_prev.add_css_class("gallery-action-btn");
        btn_prev.set_hexpand(true);

        let btn_zoom = gtk4::Button::with_label("放大");
        btn_zoom.add_css_class("gallery-action-btn");
        btn_zoom.set_hexpand(true);

        let btn_rotate = gtk4::Button::with_label("旋转 90°");
        btn_rotate.add_css_class("gallery-action-btn");
        btn_rotate.set_hexpand(true);

        let btn_delete = gtk4::Button::with_label("删除");
        btn_delete.add_css_class("gallery-danger-btn");
        btn_delete.set_hexpand(true);

        let btn_next = gtk4::Button::with_label("下一张");
        btn_next.add_css_class("gallery-action-btn");
        btn_next.set_hexpand(true);

        action_row.append(&btn_prev);
        action_row.append(&btn_zoom);
        action_row.append(&btn_rotate);
        action_row.append(&btn_delete);
        action_row.append(&btn_next);
        bottom_bar.append(&action_row);
        root.add_overlay(&bottom_bar);

        // Request async full decode if not cached or in-flight.
        let request_full_decode: Rc<dyn Fn(&MediaItem)> = {
            let full_cache = Rc::clone(&full_cache);
            let full_inflight = Rc::clone(&full_inflight);
            let req_tx = req_tx.clone();
            Rc::new(move |item: &MediaItem| {
                if full_cache.borrow().contains_key(&item.path)
                    || full_inflight.borrow().contains(&item.path)
                {
                    return;
                }
                full_inflight.borrow_mut().insert(item.path.clone());
                let _ = req_tx.send(DecodeRequest::Full {
                    path: item.path.clone(),
                    is_video: item.is_video,
                });
            })
        };

        // Helper: highlight active filmstrip tile
        let sync_filmstrip_highlight: Rc<dyn Fn(usize)> = {
            let strip_buttons = Rc::clone(&strip_buttons);
            Rc::new(move |active_idx: usize| {
                for (i, (_, btn, _)) in strip_buttons.borrow().iter().enumerate() {
                    if i == active_idx {
                        btn.add_css_class("active");
                    } else {
                        btn.remove_css_class("active");
                    }
                }
            })
        };

        // Helper: render active media item instantly from cache or trigger async decode
        let load_current: Rc<dyn Fn()> = {
            let items = Rc::clone(&items);
            let current_idx = Rc::clone(&current_idx);
            let canvas_state = Rc::clone(&canvas_state);
            let full_cache = Rc::clone(&full_cache);
            let confirm_delete = Rc::clone(&confirm_delete);
            let info_visible = Rc::clone(&info_visible);
            let photo_canvas = photo_canvas.clone();
            let video_widget = video_widget.clone();
            let stage_stack = stage_stack.clone();
            let lbl_title = lbl_title.clone();
            let lbl_sub = lbl_sub.clone();
            let info_lbl = info_lbl.clone();
            let info_rev = info_revealer.clone();
            let btn_zoom = btn_zoom.clone();
            let btn_rotate = btn_rotate.clone();
            let btn_delete = btn_delete.clone();
            let btn_prev = btn_prev.clone();
            let btn_next = btn_next.clone();
            let request_full_decode = Rc::clone(&request_full_decode);
            let sync_filmstrip_highlight = Rc::clone(&sync_filmstrip_highlight);
            Rc::new(move || {
                confirm_delete.set(false);
                btn_delete.set_label("删除");
                let list = items.borrow().clone();
                if list.is_empty() {
                    video_widget.set_file(gio::File::NONE);
                    stage_stack.set_visible_child_name("empty");
                    lbl_title.set_text("相册");
                    lbl_sub.set_text("0 / 0");
                    info_rev.set_reveal_child(false);
                    btn_prev.set_sensitive(false);
                    btn_next.set_sensitive(false);
                    btn_zoom.set_sensitive(false);
                    btn_rotate.set_sensitive(false);
                    btn_delete.set_sensitive(false);
                    return;
                }
                let idx = current_idx.get().min(list.len() - 1);
                current_idx.set(idx);
                sync_filmstrip_highlight(idx);

                let item = &list[idx];
                let name = item
                    .path
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default();
                let bytes = fs::metadata(&item.path).map_or(0, |m| m.len());
                let size_str = format_bytes(bytes);

                btn_prev.set_sensitive(idx > 0);
                btn_next.set_sensitive(idx + 1 < list.len());
                btn_delete.set_sensitive(true);

                // Prefetch ±1 neighbors on background worker so next swipe is instantaneous.
                if idx > 0 {
                    request_full_decode(&list[idx - 1]);
                }
                if idx + 1 < list.len() {
                    request_full_decode(&list[idx + 1]);
                }

                let cached = full_cache.borrow().get(&item.path).cloned();

                if item.is_video {
                    btn_zoom.set_sensitive(true);
                    btn_zoom.set_label("外部播放");
                    btn_rotate.set_sensitive(false);
                    btn_rotate.set_visible(false);
                    let gfile = gio::File::for_path(&item.path);
                    video_widget.set_file(Some(&gfile));
                    stage_stack.set_visible_child_name("video");
                    lbl_title.set_text(&format!("录像  {} / {}", idx + 1, list.len()));
                    if let Some(meta) = cached {
                        lbl_sub.set_text(&meta.meta_summary);
                        info_lbl.set_text(&meta.meta_detail);
                    } else {
                        lbl_sub.set_text(&format!("{name} · {size_str}"));
                        info_lbl.set_text(&format!(
                            "文件：{name}\n类型：MP4 视频录像\n大小：{size_str}\n路径：{}",
                            item.path.display()
                        ));
                        request_full_decode(item);
                    }
                } else {
                    video_widget.set_file(gio::File::NONE);
                    btn_zoom.set_sensitive(true);
                    btn_zoom.set_label("放大");
                    btn_rotate.set_visible(true);
                    btn_rotate.set_sensitive(true);
                    stage_stack.set_visible_child_name("photo");
                    lbl_title.set_text(&format!("照片  {} / {}", idx + 1, list.len()));
                    if let Some(img) = cached {
                        canvas_state.borrow_mut().set_decoded(&img);
                        lbl_sub.set_text(&img.meta_summary);
                        info_lbl.set_text(&img.meta_detail);
                    } else {
                        {
                            let mut cs = canvas_state.borrow_mut();
                            cs.surface = None;
                            cs.loading = true;
                            cs.reset_view();
                        }
                        lbl_sub.set_text(&format!("{name} · {size_str}"));
                        info_lbl.set_text(&format!(
                            "文件：{name}\n大小：{size_str}\n正在读取分辨率与 EXIF 信息…\n路径：{}",
                            item.path.display()
                        ));
                        request_full_decode(item);
                    }
                    photo_canvas.queue_draw();
                }
                info_rev.set_reveal_child(info_visible.get());
            })
        };

        // Helper: rebuild horizontal filmstrip buttons from current media list
        let rebuild_filmstrip: Rc<dyn Fn()> = {
            let items = Rc::clone(&items);
            let current_idx = Rc::clone(&current_idx);
            let thumb_cache = Rc::clone(&thumb_cache);
            let thumb_inflight = Rc::clone(&thumb_inflight);
            let strip_buttons = Rc::clone(&strip_buttons);
            let strip_box = strip_box.clone();
            let req_tx = req_tx.clone();
            let load_current = Rc::clone(&load_current);
            Rc::new(move || {
                while let Some(child) = strip_box.first_child() {
                    strip_box.remove(&child);
                }
                strip_buttons.borrow_mut().clear();

                let list = items.borrow().clone();
                let active = current_idx.get();
                // Show up to 48 newest captures in the filmstrip for crisp memory footprint.
                for (i, item) in list.iter().take(48).enumerate() {
                    let btn = gtk4::Button::new();
                    btn.add_css_class("gallery-thumb-btn");
                    btn.set_overflow(gtk4::Overflow::Hidden);
                    if i == active {
                        btn.add_css_class("active");
                    }
                    let da = gtk4::DrawingArea::new();
                    da.set_size_request(54, 54);
                    da.set_hexpand(false);
                    da.set_vexpand(false);

                    let path_draw = item.path.clone();
                    let is_vid = item.is_video;
                    let tc = Rc::clone(&thumb_cache);
                    da.set_draw_func(move |_, cr, w, h| {
                        let wf = w as f64;
                        let hf = h as f64;
                        cr.set_source_rgb(0.11, 0.11, 0.13);
                        let _ = cr.paint();
                        if let Some(th) = tc.borrow().get(&path_draw) {
                            let s = th.size.max(1);
                            if let Ok(surf) = cairo::ImageSurface::create_for_data(
                                th.bgra.clone(),
                                cairo::Format::ARgb32,
                                s,
                                s,
                                s * 4,
                            ) {
                                let _ = cr.save();
                                cr.scale(wf / s as f64, hf / s as f64);
                                let _ = cr.set_source_surface(&surf, 0.0, 0.0);
                                cr.source().set_filter(cairo::Filter::Bilinear);
                                let _ = cr.paint();
                                let _ = cr.restore();
                            }
                        }
                        if is_vid {
                            // Subtle dark bottom badge + crisp play triangle
                            cr.set_source_rgba(0.0, 0.0, 0.0, 0.50);
                            cr.arc(wf * 0.5, hf * 0.5, 11.0, 0.0, std::f64::consts::TAU);
                            let _ = cr.fill();
                            cr.set_source_rgba(1.0, 1.0, 1.0, 0.95);
                            cr.move_to(wf * 0.5 - 3.5, hf * 0.5 - 5.5);
                            cr.line_to(wf * 0.5 + 6.0, hf * 0.5);
                            cr.line_to(wf * 0.5 - 3.5, hf * 0.5 + 5.5);
                            cr.close_path();
                            let _ = cr.fill();
                        }
                    });

                    btn.set_child(Some(&da));
                    let idx_c = Rc::clone(&current_idx);
                    let load_c = Rc::clone(&load_current);
                    btn.connect_clicked(move |_| {
                        idx_c.set(i);
                        load_c();
                    });
                    strip_box.append(&btn);
                    strip_buttons
                        .borrow_mut()
                        .push((item.path.clone(), btn, da));

                    if !thumb_cache.borrow().contains_key(&item.path)
                        && !thumb_inflight.borrow().contains(&item.path)
                    {
                        thumb_inflight.borrow_mut().insert(item.path.clone());
                        let _ = req_tx.send(DecodeRequest::Thumb {
                            path: item.path.clone(),
                            is_video: item.is_video,
                        });
                    }
                }
            })
        };

        // Main-loop poll draining completed background image & thumbnail decodes (25ms)
        {
            let root_p = root.clone();
            let canvas_state = Rc::clone(&canvas_state);
            let full_cache = Rc::clone(&full_cache);
            let full_lru = Rc::clone(&full_lru);
            let full_inflight = Rc::clone(&full_inflight);
            let thumb_cache = Rc::clone(&thumb_cache);
            let thumb_inflight = Rc::clone(&thumb_inflight);
            let strip_buttons = Rc::clone(&strip_buttons);
            let items = Rc::clone(&items);
            let current_idx = Rc::clone(&current_idx);
            let photo_canvas = photo_canvas.clone();
            let lbl_sub = lbl_sub.clone();
            let info_lbl = info_lbl.clone();
            glib::timeout_add_local(Duration::from_millis(25), move || {
                while let Ok(res) = res_rx.try_recv() {
                    match res {
                        DecodeResult::Full { path, image } => {
                            full_inflight.borrow_mut().remove(&path);
                            if let Some(img) = image {
                                {
                                    let mut cache = full_cache.borrow_mut();
                                    let mut lru = full_lru.borrow_mut();
                                    cache.insert(path.clone(), img.clone());
                                    lru.retain(|p| p != &path);
                                    lru.push_back(path.clone());
                                    while lru.len() > LRU_CACHE_CAPACITY {
                                        if let Some(evict) = lru.pop_front() {
                                            cache.remove(&evict);
                                        }
                                    }
                                }
                                if root_p.is_visible() {
                                    let is_active = items
                                        .borrow()
                                        .get(current_idx.get())
                                        .is_some_and(|it| it.path == path);
                                    if is_active {
                                        lbl_sub.set_text(&img.meta_summary);
                                        info_lbl.set_text(&img.meta_detail);
                                        if img.disp_w > 0 && img.disp_h > 0 {
                                            canvas_state.borrow_mut().set_decoded(&img);
                                            photo_canvas.queue_draw();
                                        }
                                    }
                                }
                            }
                        }
                        DecodeResult::Thumb { path, thumb } => {
                            thumb_inflight.borrow_mut().remove(&path);
                            if let Some(th) = thumb {
                                thumb_cache.borrow_mut().insert(path.clone(), th);
                                for (p, _, da) in strip_buttons.borrow().iter() {
                                    if p == &path {
                                        da.queue_draw();
                                    }
                                }
                            }
                        }
                        DecodeResult::Rotated { path, image, thumb } => {
                            full_inflight.borrow_mut().remove(&path);
                            thumb_inflight.borrow_mut().remove(&path);
                            if let Some(th) = thumb {
                                thumb_cache.borrow_mut().insert(path.clone(), th);
                                for (p, _, da) in strip_buttons.borrow().iter() {
                                    if p == &path {
                                        da.queue_draw();
                                    }
                                }
                            }
                            if let Some(img) = image {
                                {
                                    let mut cache = full_cache.borrow_mut();
                                    cache.insert(path.clone(), img.clone());
                                }
                                if root_p.is_visible() {
                                    let is_active = items
                                        .borrow()
                                        .get(current_idx.get())
                                        .is_some_and(|it| it.path == path);
                                    if is_active {
                                        lbl_sub.set_text(&img.meta_summary);
                                        info_lbl.set_text(&img.meta_detail);
                                        if img.disp_w > 0 && img.disp_h > 0 {
                                            canvas_state.borrow_mut().set_decoded(&img);
                                            photo_canvas.queue_draw();
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                glib::ControlFlow::Continue
            });
        }

        // Gesture 1: Pinch-to-Zoom on photo canvas (1.0x .. 6.0x)
        {
            let pinch = gtk4::GestureZoom::new();
            let cs_b = Rc::clone(&canvas_state);
            pinch.connect_begin(move |_, _| {
                let mut cs = cs_b.borrow_mut();
                cs.pinch_base_scale = cs.scale;
                cs.did_drag = true;
            });
            let cs_c = Rc::clone(&canvas_state);
            let canvas_c = photo_canvas.clone();
            let btn_z = btn_zoom.clone();
            pinch.connect_scale_changed(move |_, scale| {
                let next = {
                    let mut cs = cs_c.borrow_mut();
                    cs.scale = (cs.pinch_base_scale * scale).clamp(1.0, 6.0);
                    if cs.scale <= 1.02 {
                        cs.pan_x = 0.0;
                        cs.pan_y = 0.0;
                    }
                    cs.scale
                };
                btn_z.set_label(if next > 1.15 { "还原" } else { "放大" });
                canvas_c.queue_draw();
            });
            photo_canvas.add_controller(pinch);
        }

        // Gesture 2: Drag to Pan (when zoomed) or Live Finger-Tracking Swipe (at 1.0x)
        {
            let drag = gtk4::GestureDrag::new();
            let cs_b = Rc::clone(&canvas_state);
            drag.connect_drag_begin(move |_, _, _| {
                let mut cs = cs_b.borrow_mut();
                cs.drag_base_x = cs.pan_x;
                cs.drag_base_y = cs.pan_y;
                cs.swipe_dx = 0.0;
                cs.did_drag = false;
            });
            let cs_u = Rc::clone(&canvas_state);
            let canvas_u = photo_canvas.clone();
            drag.connect_drag_update(move |_, ox, oy| {
                let mut cs = cs_u.borrow_mut();
                if ox.abs() > 8.0 || oy.abs() > 8.0 {
                    cs.did_drag = true;
                }
                if cs.scale > 1.05 {
                    cs.pan_x = cs.drag_base_x + ox;
                    cs.pan_y = cs.drag_base_y + oy;
                    drop(cs);
                    canvas_u.queue_draw();
                } else if ox.abs() > oy.abs() {
                    cs.swipe_dx = ox * 0.65;
                    drop(cs);
                    canvas_u.queue_draw();
                }
            });
            let cs_e = Rc::clone(&canvas_state);
            let canvas_e = photo_canvas.clone();
            let items_e = Rc::clone(&items);
            let idx_e = Rc::clone(&current_idx);
            let load_e = Rc::clone(&load_current);
            drag.connect_drag_end(move |_, ox, oy| {
                let scale = {
                    let mut cs = cs_e.borrow_mut();
                    cs.swipe_dx = 0.0;
                    cs.scale
                };
                if scale <= 1.05 && ox.abs() > 64.0 && ox.abs() > oy.abs() * 1.2 {
                    let len = items_e.borrow().len();
                    let cur = idx_e.get();
                    if ox < 0.0 && cur + 1 < len {
                        idx_e.set(cur + 1);
                        load_e();
                        return;
                    } else if ox > 0.0 && cur > 0 {
                        idx_e.set(cur - 1);
                        load_e();
                        return;
                    }
                }
                canvas_e.queue_draw();
            });
            photo_canvas.add_controller(drag);
        }

        // Gesture 3: Single tap (toggle clean chrome, ignoring drags) & Focal Double-tap Zoom
        {
            let tap = gtk4::GestureClick::new();
            let cs_t = Rc::clone(&canvas_state);
            let canvas_t = photo_canvas.clone();
            let chrome_vis = Rc::clone(&chrome_visible);
            let info_vis = Rc::clone(&info_visible);
            let top_b = top_bar.clone();
            let bot_b = bottom_bar.clone();
            let info_rev = info_revealer.clone();
            let btn_z = btn_zoom.clone();
            tap.connect_released(move |_, n_press, tx, ty| {
                if n_press >= 2 {
                    let cw = canvas_t.width().max(1) as f64;
                    let ch = canvas_t.height().max(1) as f64;
                    let next_scale = {
                        let mut cs = cs_t.borrow_mut();
                        cs.did_drag = false;
                        if cs.scale > 1.2 {
                            cs.reset_view();
                        } else {
                            cs.scale = 2.8;
                            cs.pan_x = (cw * 0.5 - tx) * 1.6;
                            cs.pan_y = (ch * 0.5 - ty) * 1.6;
                        }
                        cs.scale
                    };
                    btn_z.set_label(if next_scale > 1.15 {
                        "还原"
                    } else {
                        "放大"
                    });
                    canvas_t.queue_draw();
                } else {
                    if cs_t.borrow().did_drag {
                        cs_t.borrow_mut().did_drag = false;
                        return;
                    }
                    let vis = !chrome_vis.get();
                    chrome_vis.set(vis);
                    top_b.set_visible(vis);
                    bot_b.set_visible(vis);
                    if !vis {
                        info_vis.set(false);
                        info_rev.set_reveal_child(false);
                    }
                }
            });
            photo_canvas.add_controller(tap);
        }

        let close_fn: Rc<dyn Fn()> = {
            let root_c = root.clone();
            let video_c = video_widget.clone();
            let info_vis = Rc::clone(&info_visible);
            let info_rev = info_revealer.clone();
            let conf = Rc::clone(&confirm_delete);
            let btn_d = btn_delete.clone();
            Rc::new(move || {
                video_c.set_file(gio::File::NONE);
                info_vis.set(false);
                info_rev.set_reveal_child(false);
                conf.set(false);
                btn_d.set_label("删除");
                root_c.set_visible(false);
            })
        };

        let back_fn: Rc<dyn Fn() -> bool> = {
            let root_b = root.clone();
            let info_vis = Rc::clone(&info_visible);
            let info_rev = info_revealer.clone();
            let conf = Rc::clone(&confirm_delete);
            let btn_d = btn_delete.clone();
            let close = Rc::clone(&close_fn);
            Rc::new(move || {
                if !root_b.is_visible() {
                    return false;
                }
                if info_vis.get() {
                    info_vis.set(false);
                    info_rev.set_reveal_child(false);
                    return true;
                }
                if conf.get() {
                    conf.set(false);
                    btn_d.set_label("删除");
                    return true;
                }
                close();
                true
            })
        };

        // Button Actions
        {
            let close = Rc::clone(&close_fn);
            btn_back.connect_clicked(move |_| {
                close();
            });
        }
        {
            let info_vis = Rc::clone(&info_visible);
            let info_rev = info_revealer.clone();
            btn_info.connect_clicked(move |_| {
                let next = !info_vis.get();
                info_vis.set(next);
                info_rev.set_reveal_child(next);
            });
        }
        {
            let items_r = Rc::clone(&items);
            let idx_r = Rc::clone(&current_idx);
            let full_inflight = Rc::clone(&full_inflight);
            let req_tx_r = req_tx.clone();
            let lbl_sub_r = lbl_sub.clone();
            btn_rotate.connect_clicked(move |_| {
                let photo_path = items_r
                    .borrow()
                    .get(idx_r.get())
                    .filter(|it| !it.is_video)
                    .map(|it| it.path.clone());
                if let Some(p) = photo_path {
                    if full_inflight.borrow().contains(&p) {
                        return;
                    }
                    full_inflight.borrow_mut().insert(p.clone());
                    lbl_sub_r.set_text("正在旋转 90°…");
                    let _ = req_tx_r.send(DecodeRequest::RotateCw90 { path: p });
                }
            });
        }
        {
            let idx = Rc::clone(&current_idx);
            let load = Rc::clone(&load_current);
            btn_prev.connect_clicked(move |_| {
                let cur = idx.get();
                if cur > 0 {
                    idx.set(cur - 1);
                    load();
                }
            });
        }
        {
            let items_n = Rc::clone(&items);
            let idx = Rc::clone(&current_idx);
            let load = Rc::clone(&load_current);
            btn_next.connect_clicked(move |_| {
                let len = items_n.borrow().len();
                let cur = idx.get();
                if cur + 1 < len {
                    idx.set(cur + 1);
                    load();
                }
            });
        }
        {
            let items_z = Rc::clone(&items);
            let idx_z = Rc::clone(&current_idx);
            let cs_z = Rc::clone(&canvas_state);
            let canvas_z = photo_canvas.clone();
            let btn_z = btn_zoom.clone();
            btn_zoom.connect_clicked(move |_| {
                let active_video = items_z
                    .borrow()
                    .get(idx_z.get())
                    .filter(|it| it.is_video)
                    .map(|it| it.path.clone());
                if let Some(vp) = active_video {
                    // Launch system player cleanly if user wants external playback.
                    let _ = Command::new("xdg-open")
                        .arg(&vp)
                        .stdout(Stdio::null())
                        .stderr(Stdio::null())
                        .spawn();
                    return;
                }
                let next = {
                    let mut cs = cs_z.borrow_mut();
                    if cs.scale > 1.2 {
                        cs.reset_view();
                    } else {
                        cs.scale = 2.8;
                        cs.pan_x = 0.0;
                        cs.pan_y = 0.0;
                    }
                    cs.scale
                };
                btn_z.set_label(if next > 1.15 { "还原" } else { "放大" });
                canvas_z.queue_draw();
            });
        }
        {
            let items_d = Rc::clone(&items);
            let idx_d = Rc::clone(&current_idx);
            let conf = Rc::clone(&confirm_delete);
            let btn_d = btn_delete.clone();
            let load = Rc::clone(&load_current);
            let rebuild = Rc::clone(&rebuild_filmstrip);
            let video_d = video_widget.clone();
            let full_cache = Rc::clone(&full_cache);
            let thumb_cache = Rc::clone(&thumb_cache);
            let on_del = Rc::clone(&on_media_deleted);
            btn_delete.connect_clicked(move |_| {
                if !conf.get() {
                    conf.set(true);
                    btn_d.set_label("确认删除");
                    return;
                }
                let path_opt = {
                    let list = items_d.borrow();
                    list.get(idx_d.get()).map(|it| it.path.clone())
                };
                if let Some(p) = path_opt {
                    video_d.set_file(gio::File::NONE);
                    let _ = fs::remove_file(&p);
                    let dng = p.with_extension("dng");
                    if dng.exists() {
                        let _ = fs::remove_file(dng);
                    }
                    full_cache.borrow_mut().remove(&p);
                    thumb_cache.borrow_mut().remove(&p);
                    items_d.borrow_mut().remove(idx_d.get());
                    on_del();
                }
                rebuild();
                load();
            });
        }

        let open_fn: Rc<dyn Fn()> = {
            let root_o = root.clone();
            let items_o = Rc::clone(&items);
            let idx_o = Rc::clone(&current_idx);
            let chrome_vis = Rc::clone(&chrome_visible);
            let info_vis = Rc::clone(&info_visible);
            let top_b = top_bar.clone();
            let bot_b = bottom_bar.clone();
            let rebuild = Rc::clone(&rebuild_filmstrip);
            let load = Rc::clone(&load_current);
            Rc::new(move || {
                *items_o.borrow_mut() = MediaItem::list_in_dir(&media_dir);
                idx_o.set(0);
                chrome_vis.set(true);
                info_vis.set(false);
                top_b.set_visible(true);
                bot_b.set_visible(true);
                rebuild();
                load();
                root_o.set_visible(true);
            })
        };

        Self {
            root,
            open_fn,
            close_fn,
            back_fn,
        }
    }
}
