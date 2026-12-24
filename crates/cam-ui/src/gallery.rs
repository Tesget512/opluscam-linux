//! Full-featured mobile photo & video viewer overlay for `com.opluscam.linux`.
//!
//! Features:
//! - Unified reverse-chronological feed of photos (`.jpg`, `.jpeg`, `.png`) and
//!   recorded videos (`.mp4`).
//! - Interactive Cairo image canvas with pinch-to-zoom (`1.0x .. 6.0x`),
//!   double-tap zoom toggle (`1.0x <-> 2.6x`), single-finger pan while zoomed,
//!   and smooth horizontal swipe left/right to navigate between items at `1.0x`.
//! - Native `gtk4::Video` playback for `.mp4` recordings.
//! - Tap to toggle clean full-screen chrome, EXIF/file info card, and two-step
//!   delete with live camera thumbnail refresh callback.

use gtk4::cairo;
use gtk4::gdk;
use gtk4::gio;
use gtk4::prelude::*;
use std::cell::{Cell, RefCell};
use std::fs;
use std::path::{Path, PathBuf};
use std::rc::Rc;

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

struct ImageCanvasState {
    surface: Option<cairo::ImageSurface>,
    img_w: i32,
    img_h: i32,
    scale: f64,
    pan_x: f64,
    pan_y: f64,
    drag_base_x: f64,
    drag_base_y: f64,
    pinch_base_scale: f64,
}

impl Default for ImageCanvasState {
    fn default() -> Self {
        Self {
            surface: None,
            img_w: 0,
            img_h: 0,
            scale: 1.0,
            pan_x: 0.0,
            pan_y: 0.0,
            drag_base_x: 0.0,
            drag_base_y: 0.0,
            pinch_base_scale: 1.0,
        }
    }
}

impl ImageCanvasState {
    fn reset_view(&mut self) {
        self.scale = 1.0;
        self.pan_x = 0.0;
        self.pan_y = 0.0;
    }

    fn load_file(&mut self, path: &Path) {
        self.reset_view();
        self.surface = None;
        self.img_w = 0;
        self.img_h = 0;
        let Ok(tex) = gdk::Texture::from_filename(path) else {
            return;
        };
        let w = tex.width();
        let h = tex.height();
        if w <= 0 || h <= 0 {
            return;
        }
        let stride = (w as usize) * 4;
        let mut bgra = vec![0u8; stride * (h as usize)];
        tex.download(&mut bgra, stride);
        // gdk::Texture::download writes B8G8R8A8 premultiplied on little-endian, matching Cairo ARgb32!
        if let Ok(surf) =
            cairo::ImageSurface::create_for_data(bgra, cairo::Format::ARgb32, w, h, stride as i32)
        {
            self.surface = Some(surf);
            self.img_w = w;
            self.img_h = h;
        }
    }
}

/// Handle to the full-screen interactive media gallery overlay.
#[derive(Clone)]
pub struct GalleryOverlay {
    pub root: gtk4::Overlay,
    open_fn: Rc<dyn Fn()>,
}

impl GalleryOverlay {
    pub fn open(&self) {
        (self.open_fn)();
    }

    pub fn build(media_dir: PathBuf, on_media_deleted: Rc<dyn Fn()>) -> Self {
        let root = gtk4::Overlay::new();
        root.add_css_class("gallery-overlay");
        root.set_hexpand(true);
        root.set_vexpand(true);
        root.set_visible(false);

        let items: Rc<RefCell<Vec<MediaItem>>> = Rc::new(RefCell::new(Vec::new()));
        let current_idx = Rc::new(Cell::new(0usize));
        let chrome_visible = Rc::new(Cell::new(true));
        let info_visible = Rc::new(Cell::new(false));
        let confirm_delete = Rc::new(Cell::new(false));
        let canvas_state = Rc::new(RefCell::new(ImageCanvasState::default()));

        // Base content stack: interactive photo canvas vs. native video player vs. empty placeholder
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
                let px = st.pan_x.clamp(-max_pan_x, max_pan_x);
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
        video_box.set_margin_bottom(92);
        video_box.append(&video_widget);
        stage_stack.add_named(&video_box, Some("video"));

        let empty_lbl = gtk4::Label::new(Some("相册暂无照片或录像"));
        empty_lbl.add_css_class("gallery-title");
        empty_lbl.set_halign(gtk4::Align::Center);
        empty_lbl.set_valign(gtk4::Align::Center);
        stage_stack.add_named(&empty_lbl, Some("empty"));

        root.set_child(Some(&stage_stack));

        // Top Bar overlay
        let top_bar = gtk4::Box::new(gtk4::Orientation::Horizontal, 12);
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
        title_col.append(&lbl_title);
        title_col.append(&lbl_sub);

        let btn_info = gtk4::Button::with_label("详情");
        btn_info.add_css_class("gallery-action-btn");

        top_bar.append(&btn_back);
        top_bar.append(&title_col);
        top_bar.append(&btn_info);
        root.add_overlay(&top_bar);

        // Info details card overlay
        let info_card = gtk4::Box::new(gtk4::Orientation::Vertical, 10);
        info_card.add_css_class("gallery-info-card");
        info_card.set_halign(gtk4::Align::Fill);
        info_card.set_valign(gtk4::Align::End);
        info_card.set_margin_bottom(104);
        info_card.set_visible(false);
        let info_lbl = gtk4::Label::new(Some(""));
        info_lbl.add_css_class("gallery-info-text");
        info_lbl.set_halign(gtk4::Align::Start);
        info_lbl.set_wrap(true);
        info_card.append(&info_lbl);
        root.add_overlay(&info_card);

        // Bottom Action Bar overlay
        let bottom_bar = gtk4::Box::new(gtk4::Orientation::Horizontal, 10);
        bottom_bar.add_css_class("gallery-bottom-bar");
        bottom_bar.set_halign(gtk4::Align::Fill);
        bottom_bar.set_valign(gtk4::Align::End);

        let btn_prev = gtk4::Button::with_label("上一张");
        btn_prev.add_css_class("gallery-action-btn");
        btn_prev.set_hexpand(true);

        let btn_zoom = gtk4::Button::with_label("放大");
        btn_zoom.add_css_class("gallery-action-btn");
        btn_zoom.set_hexpand(true);

        let btn_delete = gtk4::Button::with_label("删除");
        btn_delete.add_css_class("gallery-danger-btn");
        btn_delete.set_hexpand(true);

        let btn_next = gtk4::Button::with_label("下一张");
        btn_next.add_css_class("gallery-action-btn");
        btn_next.set_hexpand(true);

        bottom_bar.append(&btn_prev);
        bottom_bar.append(&btn_zoom);
        bottom_bar.append(&btn_delete);
        bottom_bar.append(&btn_next);
        root.add_overlay(&bottom_bar);

        // Helper: render active media item
        let load_current: Rc<dyn Fn()> = {
            let items = Rc::clone(&items);
            let current_idx = Rc::clone(&current_idx);
            let canvas_state = Rc::clone(&canvas_state);
            let confirm_delete = Rc::clone(&confirm_delete);
            let info_visible = Rc::clone(&info_visible);
            let photo_canvas = photo_canvas.clone();
            let video_widget = video_widget.clone();
            let stage_stack = stage_stack.clone();
            let lbl_title = lbl_title.clone();
            let lbl_sub = lbl_sub.clone();
            let info_lbl = info_lbl.clone();
            let info_card = info_card.clone();
            let btn_zoom = btn_zoom.clone();
            let btn_delete = btn_delete.clone();
            let btn_prev = btn_prev.clone();
            let btn_next = btn_next.clone();
            Rc::new(move || {
                confirm_delete.set(false);
                btn_delete.set_label("删除");
                let list = items.borrow().clone();
                if list.is_empty() {
                    video_widget.set_file(gio::File::NONE);
                    stage_stack.set_visible_child_name("empty");
                    lbl_title.set_text("相册");
                    lbl_sub.set_text("0 / 0");
                    info_card.set_visible(false);
                    btn_prev.set_sensitive(false);
                    btn_next.set_sensitive(false);
                    btn_zoom.set_sensitive(false);
                    btn_delete.set_sensitive(false);
                    return;
                }
                let idx = current_idx.get().min(list.len() - 1);
                current_idx.set(idx);
                let item = &list[idx];
                let name = item
                    .path
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default();
                let bytes = fs::metadata(&item.path).map_or(0, |m| m.len());
                let size_str = if bytes >= 1024 * 1024 {
                    format!("{:.2} MB", bytes as f64 / (1024.0 * 1024.0))
                } else {
                    format!("{} KB", bytes / 1024)
                };

                btn_prev.set_sensitive(idx > 0);
                btn_next.set_sensitive(idx + 1 < list.len());
                btn_delete.set_sensitive(true);

                if item.is_video {
                    btn_zoom.set_sensitive(false);
                    btn_zoom.set_label("视频");
                    let gfile = gio::File::for_path(&item.path);
                    video_widget.set_file(Some(&gfile));
                    stage_stack.set_visible_child_name("video");
                    lbl_title.set_text(&format!("录像  {} / {}", idx + 1, list.len()));
                    lbl_sub.set_text(&format!("{name}  ·  {size_str}"));
                    info_lbl.set_text(&format!(
                        "文件：{name}\n类型：MP4 视频录像\n大小：{size_str}\n路径：{}",
                        item.path.display()
                    ));
                } else {
                    video_widget.set_file(gio::File::NONE);
                    btn_zoom.set_sensitive(true);
                    btn_zoom.set_label("放大");
                    let (w, h) = {
                        let mut cs = canvas_state.borrow_mut();
                        cs.load_file(&item.path);
                        (cs.img_w, cs.img_h)
                    };
                    stage_stack.set_visible_child_name("photo");
                    photo_canvas.queue_draw();
                    lbl_title.set_text(&format!("照片  {} / {}", idx + 1, list.len()));
                    lbl_sub.set_text(&format!("{w}×{h}  ·  {size_str}"));
                    let mp = (w as f64 * h as f64) / 1_000_000.0;
                    info_lbl.set_text(&format!(
                        "文件：{name}\n分辨率：{w} × {h} ({mp:.1} MP)\n大小：{size_str}\n路径：{}",
                        item.path.display()
                    ));
                }
                info_card.set_visible(info_visible.get());
            })
        };

        // Gesture 1: Pinch-to-Zoom on photo canvas (1.0x .. 6.0x)
        {
            let pinch = gtk4::GestureZoom::new();
            let cs_b = Rc::clone(&canvas_state);
            pinch.connect_begin(move |_, _| {
                let mut cs = cs_b.borrow_mut();
                cs.pinch_base_scale = cs.scale;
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

        // Gesture 2: Drag to Pan (when zoomed) or Horizontal Swipe to Change Photo (at 1.0x)
        {
            let drag = gtk4::GestureDrag::new();
            let cs_b = Rc::clone(&canvas_state);
            drag.connect_drag_begin(move |_, _, _| {
                let mut cs = cs_b.borrow_mut();
                cs.drag_base_x = cs.pan_x;
                cs.drag_base_y = cs.pan_y;
            });
            let cs_u = Rc::clone(&canvas_state);
            let canvas_u = photo_canvas.clone();
            drag.connect_drag_update(move |_, ox, oy| {
                let zoomed = {
                    let mut cs = cs_u.borrow_mut();
                    if cs.scale > 1.05 {
                        cs.pan_x = cs.drag_base_x + ox;
                        cs.pan_y = cs.drag_base_y + oy;
                        true
                    } else {
                        false
                    }
                };
                if zoomed {
                    canvas_u.queue_draw();
                }
            });
            let cs_e = Rc::clone(&canvas_state);
            let items_e = Rc::clone(&items);
            let idx_e = Rc::clone(&current_idx);
            let load_e = Rc::clone(&load_current);
            drag.connect_drag_end(move |_, ox, oy| {
                let scale = cs_e.borrow().scale;
                if scale <= 1.05 && ox.abs() > 70.0 && ox.abs() > oy.abs() * 1.4 {
                    let len = items_e.borrow().len();
                    let cur = idx_e.get();
                    if ox < 0.0 && cur + 1 < len {
                        idx_e.set(cur + 1);
                        load_e();
                    } else if ox > 0.0 && cur > 0 {
                        idx_e.set(cur - 1);
                        load_e();
                    }
                }
            });
            photo_canvas.add_controller(drag);
        }

        // Gesture 3: Single tap (toggle clean chrome) & Double tap (toggle 1.0x <-> 2.6x zoom)
        {
            let tap = gtk4::GestureClick::new();
            let cs_t = Rc::clone(&canvas_state);
            let canvas_t = photo_canvas.clone();
            let chrome_vis = Rc::clone(&chrome_visible);
            let info_vis = Rc::clone(&info_visible);
            let top_b = top_bar.clone();
            let bot_b = bottom_bar.clone();
            let info_c = info_card.clone();
            let btn_z = btn_zoom.clone();
            tap.connect_released(move |_, n_press, _, _| {
                if n_press >= 2 {
                    let next_scale = {
                        let mut cs = cs_t.borrow_mut();
                        if cs.scale > 1.2 {
                            cs.reset_view();
                        } else {
                            cs.scale = 2.6;
                            cs.pan_x = 0.0;
                            cs.pan_y = 0.0;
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
                    let vis = !chrome_vis.get();
                    chrome_vis.set(vis);
                    top_b.set_visible(vis);
                    bot_b.set_visible(vis);
                    if !vis {
                        info_vis.set(false);
                        info_c.set_visible(false);
                    }
                }
            });
            photo_canvas.add_controller(tap);
        }

        // Button Actions
        {
            let root_c = root.clone();
            let video_c = video_widget.clone();
            btn_back.connect_clicked(move |_| {
                video_c.set_file(gio::File::NONE);
                root_c.set_visible(false);
            });
        }
        {
            let info_vis = Rc::clone(&info_visible);
            let info_c = info_card.clone();
            btn_info.connect_clicked(move |_| {
                let next = !info_vis.get();
                info_vis.set(next);
                info_c.set_visible(next);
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
            let cs_z = Rc::clone(&canvas_state);
            let canvas_z = photo_canvas.clone();
            let btn_z = btn_zoom.clone();
            btn_zoom.connect_clicked(move |_| {
                let next = {
                    let mut cs = cs_z.borrow_mut();
                    if cs.scale > 1.2 {
                        cs.reset_view();
                    } else {
                        cs.scale = 2.6;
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
            let video_d = video_widget.clone();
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
                    // Also remove sibling DNG if present
                    let dng = p.with_extension("dng");
                    if dng.exists() {
                        let _ = fs::remove_file(dng);
                    }
                    items_d.borrow_mut().remove(idx_d.get());
                    on_del();
                }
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
            let load = Rc::clone(&load_current);
            Rc::new(move || {
                *items_o.borrow_mut() = MediaItem::list_in_dir(&media_dir);
                idx_o.set(0);
                chrome_vis.set(true);
                info_vis.set(false);
                top_b.set_visible(true);
                bot_b.set_visible(true);
                load();
                root_o.set_visible(true);
            })
        };

        Self { root, open_fn }
    }
}
