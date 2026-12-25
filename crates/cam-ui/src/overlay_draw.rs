//! Cairo 2D HUD overlay renderer drawn directly on top of the live viewfinder:
//! composition grids (3x3 / Golden Ratio), animated Realme Yellow tap-to-focus
//! reticle + vertical sun EV slider, live `org.steinerd` spirit horizon level,
//! Pro-mode luminance histogram, microscope optical reticle, countdown & flash.

use cam_core::{CameraMode, GridStyle};
use gtk4::cairo;
use std::time::Instant;

#[derive(Clone, Debug)]
pub struct HudOverlayState {
    pub mode: CameraMode,
    pub grid: GridStyle,
    pub show_level: bool,
    pub roll_deg: f32,
    pub is_level: bool,
    pub show_histogram: bool,
    pub histogram: [u32; 256],
    pub focus_point: Option<(f32, f32)>,
    pub focus_shown_at: Option<Instant>,
    pub af_locked: bool,
    pub ae_af_locked: bool,
    pub ev_bias: f32,
    pub countdown_value: Option<u32>,
    pub shutter_flash_at: Option<Instant>,
    pub zoom_badge: Option<(String, Instant)>,
}

impl Default for HudOverlayState {
    fn default() -> Self {
        Self {
            mode: CameraMode::Photo,
            grid: GridStyle::Off,
            show_level: false,
            roll_deg: 0.0,
            is_level: true,
            show_histogram: false,
            histogram: [0; 256],
            focus_point: None,
            focus_shown_at: None,
            af_locked: false,
            ae_af_locked: false,
            ev_bias: 0.0,
            countdown_value: None,
            shutter_flash_at: None,
            zoom_badge: None,
        }
    }
}

pub fn draw_hud_overlay(cr: &cairo::Context, width: f64, height: f64, hud: &HudOverlayState) {
    if width < 8.0 || height < 8.0 {
        return;
    }

    // 1. Composition Grid (Rule of Thirds or Golden Ratio)
    match hud.grid {
        GridStyle::RuleOfThirds => {
            cr.set_source_rgba(1.0, 1.0, 1.0, 0.30);
            cr.set_line_width(1.0);
            for i in 1..=2 {
                let x = width * (i as f64) / 3.0;
                cr.move_to(x, 0.0);
                cr.line_to(x, height);
                let y = height * (i as f64) / 3.0;
                cr.move_to(0.0, y);
                cr.line_to(width, y);
            }
            let _ = cr.stroke();
        }
        GridStyle::GoldenRatio => {
            cr.set_source_rgba(1.0, 0.85, 0.2, 0.32);
            cr.set_line_width(1.0);
            for frac in [0.382_f64, 0.618_f64] {
                cr.move_to(width * frac, 0.0);
                cr.line_to(width * frac, height);
                cr.move_to(0.0, height * frac);
                cr.line_to(width, height * frac);
            }
            let _ = cr.stroke();
        }
        GridStyle::Off => {}
    }

    // 2. Microscope optical circular guide ring & Macro corner brackets
    if hud.mode == CameraMode::Microscope {
        let cx = width * 0.5;
        let cy = height * 0.5;
        let r = width.min(height) * 0.36;
        cr.set_source_rgba(1.0, 0.78, 0.0, 0.45);
        cr.set_line_width(1.5);
        cr.arc(cx, cy, r, 0.0, std::f64::consts::TAU);
        let _ = cr.stroke();
        // Subtle crosshair ticks
        cr.set_source_rgba(1.0, 1.0, 1.0, 0.38);
        cr.set_line_width(1.0);
        for &(dx, dy) in &[(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
            cr.move_to(cx + dx * (r - 10.0), cy + dy * (r - 10.0));
            cr.line_to(cx + dx * (r + 6.0), cy + dy * (r + 6.0));
        }
        let _ = cr.stroke();
    } else if hud.mode == CameraMode::Macro {
        let cx = width * 0.5;
        let cy = height * 0.5;
        let half = width.min(height) * 0.22;
        let tick = 14.0;
        cr.set_source_rgba(1.0, 0.78, 0.0, 0.65);
        cr.set_line_width(1.8);
        for &(sx, sy) in &[(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
            let x = cx + sx * half;
            let y = cy + sy * half;
            cr.move_to(x - sx * tick, y);
            cr.line_to(x, y);
            cr.line_to(x, y - sy * tick);
        }
        let _ = cr.stroke();
    }

    // 3. Live Spirit Horizon Level (Pro mode or enabled in Settings)
    if hud.show_level {
        let cx = width * 0.5;
        let cy = height * 0.5;
        let wing = 44.0;
        let gap = 28.0;
        if hud.is_level {
            cr.set_source_rgba(1.0, 0.78, 0.0, 0.92);
        } else {
            cr.set_source_rgba(1.0, 1.0, 1.0, 0.70);
        }
        cr.set_line_width(1.8);
        // Fixed horizontal reference wings
        cr.move_to(cx - gap - wing, cy);
        cr.line_to(cx - gap, cy);
        cr.move_to(cx + gap, cy);
        cr.line_to(cx + gap + wing, cy);
        let _ = cr.stroke();

        // Rotating live pitch/roll center bar
        let _ = cr.save();
        cr.translate(cx, cy);
        cr.rotate((-hud.roll_deg as f64).to_radians());
        if hud.is_level {
            cr.set_source_rgba(1.0, 0.78, 0.0, 0.98);
            cr.set_line_width(2.4);
        } else {
            cr.set_source_rgba(1.0, 1.0, 1.0, 0.92);
            cr.set_line_width(2.0);
        }
        cr.move_to(-22.0, 0.0);
        cr.line_to(22.0, 0.0);
        let _ = cr.stroke();
        let _ = cr.restore();
    }

    // 4. Tap-to-Focus Realme Yellow Reticle + Vertical Sun EV Slider
    if let (Some((fx, fy)), Some(t0)) = (hud.focus_point, hud.focus_shown_at) {
        let age = t0.elapsed().as_secs_f64();
        if hud.ae_af_locked || age < 3.6 {
            let alpha = if hud.ae_af_locked || age < 2.6 {
                1.0
            } else {
                (3.6 - age).clamp(0.0, 1.0)
            };
            let px = (fx as f64) * width;
            let py = (fy as f64) * height;
            let anim = (1.0 - (age * 6.0).min(1.0)) * 10.0;
            let half = 30.0 + anim;

            // Crisp emerald-green ring when Hybrid AF converges & locks; Realme Yellow
            // while actively scanning or when AE/AF is manually locked.
            if hud.af_locked && !hud.ae_af_locked {
                cr.set_source_rgba(0.18, 0.90, 0.42, alpha);
            } else {
                cr.set_source_rgba(1.0, 0.784, 0.0, alpha);
            }
            cr.set_line_width(2.0);
            cr.rectangle(px - half, py - half, half * 2.0, half * 2.0);
            let _ = cr.stroke();

            // Inner 4 center ticks (classic ColorOS/Realme focus box)
            let tick = 5.0;
            cr.move_to(px - half, py);
            cr.line_to(px - half + tick, py);
            cr.move_to(px + half, py);
            cr.line_to(px + half - tick, py);
            cr.move_to(px, py - half);
            cr.line_to(px, py - half + tick);
            cr.move_to(px, py + half);
            cr.line_to(px, py + half - tick);
            let _ = cr.stroke();

            // Vertical Sun EV Exposure Bar on the right side of the reticle
            let sx = if px + half + 22.0 < width - 14.0 {
                px + half + 18.0
            } else {
                px - half - 18.0
            };
            let bar_h = 48.0;
            cr.set_source_rgba(1.0, 0.784, 0.0, alpha * 0.45);
            cr.set_line_width(1.6);
            cr.move_to(sx, py - bar_h);
            cr.line_to(sx, py + bar_h);
            let _ = cr.stroke();

            let norm_ev = (hud.ev_bias / 3.0).clamp(-1.0, 1.0) as f64;
            let sun_y = py - norm_ev * bar_h;
            cr.set_source_rgba(1.0, 0.784, 0.0, alpha);
            cr.arc(sx, sun_y, 5.5, 0.0, std::f64::consts::TAU);
            let _ = cr.fill();

            if hud.ae_af_locked {
                cr.set_source_rgba(1.0, 0.784, 0.0, 0.95);
                cr.select_font_face("Sans", cairo::FontSlant::Normal, cairo::FontWeight::Bold);
                cr.set_font_size(11.0);
                cr.move_to(px - 28.0, py - half - 8.0);
                let _ = cr.show_text("AE/AF 锁定");
            }
        }
    }

    // 5. Pro-mode Live Luminance Histogram (top-right floating translucent card)
    if hud.show_histogram {
        let hw = 136.0;
        let hh = 52.0;
        let x0 = (width - hw - 12.0).max(8.0);
        let y0 = 12.0;

        cr.set_source_rgba(0.05, 0.05, 0.07, 0.64);
        cr.rectangle(x0, y0, hw, hh);
        let _ = cr.fill();
        cr.set_source_rgba(1.0, 1.0, 1.0, 0.18);
        cr.set_line_width(1.0);
        cr.rectangle(x0, y0, hw, hh);
        let _ = cr.stroke();

        let max_bin = hud.histogram.iter().copied().max().unwrap_or(1).max(1) as f64;
        cr.set_source_rgba(1.0, 0.86, 0.25, 0.82);
        cr.move_to(x0 + 2.0, y0 + hh - 2.0);
        for (i, &count) in hud.histogram.iter().enumerate() {
            let bx = x0 + 2.0 + (i as f64 / 255.0) * (hw - 4.0);
            let bh = ((count as f64) / max_bin).sqrt() * (hh - 8.0);
            cr.line_to(bx, y0 + hh - 2.0 - bh);
        }
        cr.line_to(x0 + hw - 2.0, y0 + hh - 2.0);
        cr.close_path();
        let _ = cr.fill();
    }

    // 6. Pinch-to-Zoom transient badge
    if let Some((ref label, t0)) = hud.zoom_badge {
        let age = t0.elapsed().as_secs_f64();
        if age < 1.3 {
            let alpha = if age < 0.8 { 0.95 } else { (1.3 - age) * 1.9 };
            cr.set_source_rgba(1.0, 0.784, 0.0, alpha.clamp(0.0, 1.0));
            cr.select_font_face("Sans", cairo::FontSlant::Normal, cairo::FontWeight::Bold);
            cr.set_font_size(24.0);
            if let Ok(ext) = cr.text_extents(label) {
                cr.move_to((width - ext.width()) * 0.5, height * 0.22);
                let _ = cr.show_text(label);
            }
        }
    }

    // 7. Countdown timer giant digits (3 / 2 / 1)
    if let Some(sec) = hud.countdown_value {
        let text = sec.to_string();
        cr.set_source_rgba(1.0, 1.0, 1.0, 0.92);
        cr.select_font_face("Sans", cairo::FontSlant::Normal, cairo::FontWeight::Bold);
        cr.set_font_size(96.0);
        if let Ok(ext) = cr.text_extents(&text) {
            cr.move_to((width - ext.width()) * 0.5, (height + ext.height()) * 0.5);
            let _ = cr.show_text(&text);
        }
    }

    // 8. Brief shutter blink feedback (90ms)
    if let Some(t0) = hud.shutter_flash_at {
        let age = t0.elapsed().as_secs_f64();
        if age < 0.09 {
            let a = (1.0 - age / 0.09) * 0.55;
            cr.set_source_rgba(0.0, 0.0, 0.0, a);
            cr.rectangle(0.0, 0.0, width, height);
            let _ = cr.fill();
        }
    }
}
