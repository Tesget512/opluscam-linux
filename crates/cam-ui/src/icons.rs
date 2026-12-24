//! Crisp monochrome & Realme Yellow (`#FFC800`) inline SVG vector icons and
//! custom Cairo canvas renderers (46x46 strictly clipped circular gallery
//! thumbnail + 76x76 iconic Realme double-ring / red-dot shutter) matching
//! stock ColorOS / Realme UI 4.0 (`OplusCamera`).

use gtk4::cairo;
use gtk4::gdk;
use gtk4::glib;
use gtk4::prelude::*;

const WHITE: &str = "#FFFFFF";
const YELLOW: &str = "#FFC800";
const MUTED: &str = "#B8B8BE";

fn svg_texture(svg: &str) -> Option<gdk::Texture> {
    let bytes = glib::Bytes::from_owned(svg.as_bytes().to_vec());
    gdk::Texture::from_bytes(&bytes).ok()
}

pub fn make_svg_image(svg: &str, px: i32) -> gtk4::Image {
    let img = match svg_texture(svg) {
        Some(tex) => gtk4::Image::from_paintable(Some(&tex)),
        None => gtk4::Image::new(),
    };
    img.set_pixel_size(px);
    img.set_halign(gtk4::Align::Center);
    img.set_valign(gtk4::Align::Center);
    img
}

pub fn set_svg_image(img: &gtk4::Image, svg: &str, px: i32) {
    if let Some(tex) = svg_texture(svg) {
        img.set_paintable(Some(&tex));
    }
    img.set_pixel_size(px);
}

// ============================================================================
// Top Bar & Control Vector Icons (24x24 viewBox, 1.8px crisp rounded stroke)
// ============================================================================

pub fn svg_flash_off() -> String {
    format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="48" height="48" viewBox="0 0 24 24" fill="none">
<path d="M13.2 3L7 12.6H12L10.8 21L17 11.4H12L13.2 3Z" stroke="{WHITE}" stroke-width="1.75" stroke-linejoin="round" opacity="0.85"/>
<line x1="4" y1="4" x2="20" y2="20" stroke="{WHITE}" stroke-width="1.9" stroke-linecap="round"/>
</svg>"##
    )
}

pub fn svg_flash_auto() -> String {
    format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="48" height="48" viewBox="0 0 24 24" fill="none">
<path d="M11.6 3L5.8 12.4H10.5L9.4 20.5L15.2 11.1H10.5L11.6 3Z" stroke="{WHITE}" stroke-width="1.75" stroke-linejoin="round"/>
<path d="M16.2 19.5L18.2 14.2L20.2 19.5M16.9 17.8H19.5" stroke="{YELLOW}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>
</svg>"##
    )
}

pub fn svg_flash_on() -> String {
    format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="48" height="48" viewBox="0 0 24 24" fill="none">
<path d="M13.2 3L7 12.6H12L10.8 21L17 11.4H12L13.2 3Z" fill="{YELLOW}" stroke="{YELLOW}" stroke-width="1.5" stroke-linejoin="round"/>
</svg>"##
    )
}

pub fn svg_flash_torch() -> String {
    format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="48" height="48" viewBox="0 0 24 24" fill="none">
<circle cx="12" cy="12" r="4" fill="{YELLOW}"/>
<path d="M12 3V5.5M12 18.5V21M3 12H5.5M18.5 12H21M5.6 5.6L7.4 7.4M16.6 16.6L18.4 18.4M18.4 5.6L16.6 7.4M7.4 16.6L5.6 18.4" stroke="{YELLOW}" stroke-width="1.8" stroke-linecap="round"/>
</svg>"##
    )
}

pub fn svg_ring_light(active: bool) -> String {
    let c = if active { YELLOW } else { WHITE };
    format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="48" height="48" viewBox="0 0 24 24" fill="none">
<circle cx="12" cy="12" r="6.5" stroke="{c}" stroke-width="1.8"/>
<circle cx="12" cy="12" r="2.6" stroke="{c}" stroke-width="1.4" opacity="0.7"/>
<circle cx="12" cy="3" r="1.1" fill="{c}"/>
<circle cx="12" cy="21" r="1.1" fill="{c}"/>
<circle cx="3" cy="12" r="1.1" fill="{c}"/>
<circle cx="21" cy="12" r="1.1" fill="{c}"/>
</svg>"##
    )
}

pub fn svg_hdr(active: bool) -> String {
    let c = if active { YELLOW } else { WHITE };
    let op = if active { "1.0" } else { "0.72" };
    let slash = if active {
        ""
    } else {
        r##"<line x1="4" y1="19" x2="20" y2="5" stroke="#FFFFFF" stroke-width="1.5" stroke-linecap="round" opacity="0.7"/>"##
    };
    format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="56" height="48" viewBox="0 0 28 24" fill="none">
<text x="14" y="15.5" text-anchor="middle" fill="{c}" opacity="{op}" font-family="Sans" font-size="10.5" font-weight="700" letter-spacing="0.4">HDR</text>
{slash}
</svg>"##
    )
}

pub fn svg_ai(active: bool) -> String {
    let c = if active { YELLOW } else { WHITE };
    let op = if active { "1.0" } else { "0.78" };
    let ring = if active {
        format!(
            r##"<rect x="2.5" y="4.5" width="23" height="15" rx="4.5" stroke="{YELLOW}" stroke-width="1.5"/>"##
        )
    } else {
        format!(
            r##"<rect x="2.5" y="4.5" width="23" height="15" rx="4.5" stroke="{WHITE}" stroke-width="1.3" opacity="0.55"/>"##
        )
    };
    format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="56" height="48" viewBox="0 0 28 24" fill="none">
{ring}
<text x="14" y="15.3" text-anchor="middle" fill="{c}" opacity="{op}" font-family="Sans" font-size="10.2" font-weight="700" letter-spacing="0.5">AI</text>
</svg>"##
    )
}

pub fn svg_filter_rings(active: bool) -> String {
    let c = if active { YELLOW } else { WHITE };
    format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="48" height="48" viewBox="0 0 24 24" fill="none">
<circle cx="12" cy="8.6" r="4.6" stroke="{c}" stroke-width="1.65"/>
<circle cx="8.6" cy="14.6" r="4.6" stroke="{c}" stroke-width="1.65"/>
<circle cx="15.4" cy="14.6" r="4.6" stroke="{c}" stroke-width="1.65"/>
</svg>"##
    )
}

pub fn svg_eis_steady(active: bool) -> String {
    let c = if active { YELLOW } else { WHITE };
    let op = if active { "1.0" } else { "0.75" };
    format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="48" height="48" viewBox="0 0 24 24" fill="none">
<rect x="6.5" y="6.5" width="11" height="11" rx="2.5" stroke="{c}" stroke-width="1.75" opacity="{op}"/>
<circle cx="12" cy="12" r="2.2" fill="{c}" opacity="{op}"/>
<path d="M3.2 8.5C2.3 10.7 2.3 13.3 3.2 15.5M20.8 8.5C21.7 10.7 21.7 13.3 20.8 15.5" stroke="{c}" stroke-width="1.65" stroke-linecap="round" opacity="{op}"/>
</svg>"##
    )
}

pub fn svg_chevron_more(open: bool) -> String {
    let c = if open { YELLOW } else { WHITE };
    let path = if open {
        "M7 14.5L12 9.5L17 14.5"
    } else {
        "M7 9.5L12 14.5L17 9.5"
    };
    format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="48" height="48" viewBox="0 0 24 24" fill="none">
<circle cx="12" cy="12" r="9.2" stroke="{c}" stroke-width="1.4" opacity="0.45"/>
<path d="{path}" stroke="{c}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/>
</svg>"##
    )
}

pub fn svg_raw_badge(active: bool) -> String {
    let c = if active { YELLOW } else { WHITE };
    format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="60" height="48" viewBox="0 0 30 24" fill="none">
<rect x="1.8" y="4.8" width="26.4" height="14.4" rx="3.8" stroke="{c}" stroke-width="1.4"/>
<text x="15" y="15.2" text-anchor="middle" fill="{c}" font-family="Sans" font-size="8.8" font-weight="700">RAW</text>
</svg>"##
    )
}

pub fn svg_histogram(active: bool) -> String {
    let c = if active { YELLOW } else { WHITE };
    format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="48" height="48" viewBox="0 0 24 24" fill="none">
<rect x="3" y="5" width="18" height="14" rx="2.5" stroke="{c}" stroke-width="1.6"/>
<path d="M5.5 16.5L8.2 13L11.2 14.5L14.5 9L17.2 12.5L18.8 16.5Z" fill="{c}" opacity="0.75"/>
</svg>"##
    )
}

pub fn svg_peaking(active: bool) -> String {
    let c = if active { YELLOW } else { WHITE };
    format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="48" height="48" viewBox="0 0 24 24" fill="none">
<path d="M4 8V5.5A1.5 1.5 0 0 1 5.5 4H8M16 4H18.5A1.5 1.5 0 0 1 20 5.5V8M20 16V18.5A1.5 1.5 0 0 1 18.5 20H16M8 20H5.5A1.5 1.5 0 0 1 4 18.5V16" stroke="{c}" stroke-width="1.75" stroke-linecap="round"/>
<circle cx="12" cy="12" r="3" stroke="{c}" stroke-width="1.7"/>
</svg>"##
    )
}

pub fn svg_flip_camera() -> String {
    format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="48" height="48" viewBox="0 0 24 24" fill="none">
<path d="M17.5 8.5A6.5 6.5 0 0 0 6.8 7.5M6.5 15.5A6.5 6.5 0 0 0 17.2 16.5" stroke="{WHITE}" stroke-width="1.8" stroke-linecap="round"/>
<path d="M17.8 5.2V8.8H14.2M6.2 18.8V15.2H9.8" stroke="{WHITE}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
</svg>"##
    )
}

pub fn svg_video_snap() -> String {
    format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="48" height="48" viewBox="0 0 24 24" fill="none">
<circle cx="12" cy="12" r="8.5" stroke="{WHITE}" stroke-width="1.8"/>
<circle cx="12" cy="12" r="5.5" fill="{WHITE}"/>
</svg>"##
    )
}

// ============================================================================
// More Drawer 3-Column Realme UI Mode Icons (32x32)
// ============================================================================

pub fn svg_more_mode(key: &str) -> String {
    match key {
        "pro" => format!(
            r##"<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64" viewBox="0 0 32 32" fill="none">
<circle cx="16" cy="16" r="10.5" stroke="{WHITE}" stroke-width="1.8"/>
<text x="16" y="19.5" text-anchor="middle" fill="{YELLOW}" font-family="Sans" font-size="9.5" font-weight="700">PRO</text>
</svg>"##
        ),
        "hires" => format!(
            r##"<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64" viewBox="0 0 32 32" fill="none">
<rect x="4.5" y="7.5" width="23" height="17" rx="4" stroke="{WHITE}" stroke-width="1.8"/>
<text x="16" y="19.2" text-anchor="middle" fill="{YELLOW}" font-family="Sans" font-size="10" font-weight="700">50M</text>
</svg>"##
        ),
        "fisheye150" => format!(
            r##"<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64" viewBox="0 0 32 32" fill="none">
<path d="M5 12C11.5 7 20.5 7 27 12M5 20C11.5 25 20.5 25 27 20" stroke="{WHITE}" stroke-width="1.8" stroke-linecap="round"/>
<text x="16" y="19" text-anchor="middle" fill="{YELLOW}" font-family="Sans" font-size="8.8" font-weight="700">150°</text>
</svg>"##
        ),
        "fisheye_circle" => format!(
            r##"<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64" viewBox="0 0 32 32" fill="none">
<circle cx="16" cy="16" r="10.5" stroke="{WHITE}" stroke-width="1.8"/>
<circle cx="16" cy="16" r="5.5" stroke="{YELLOW}" stroke-width="1.6"/>
<circle cx="16" cy="16" r="1.8" fill="{WHITE}"/>
</svg>"##
        ),
        "microscope" => format!(
            r##"<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64" viewBox="0 0 32 32" fill="none">
<circle cx="16" cy="15" r="8.5" stroke="{WHITE}" stroke-width="1.8"/>
<circle cx="16" cy="15" r="3.5" stroke="{YELLOW}" stroke-width="1.8"/>
<path d="M16 4V6.5M16 23.5V26M6 15H8.5M23.5 15H26M10 27H22" stroke="{WHITE}" stroke-width="1.7" stroke-linecap="round"/>
</svg>"##
        ),
        "macro" => format!(
            r##"<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64" viewBox="0 0 32 32" fill="none">
<path d="M16 24V15" stroke="{WHITE}" stroke-width="1.8" stroke-linecap="round"/>
<path d="M16 15C16 10 11 8 8 11C10 14.5 13 15 16 15Z" stroke="{YELLOW}" stroke-width="1.7" stroke-linejoin="round"/>
<path d="M16 15C16 10 21 8 24 11C22 14.5 19 15 16 15Z" stroke="{WHITE}" stroke-width="1.7" stroke-linejoin="round"/>
<circle cx="16" cy="11.5" r="2.2" stroke="{YELLOW}" stroke-width="1.6"/>
</svg>"##
        ),
        "movie" => format!(
            r##"<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64" viewBox="0 0 32 32" fill="none">
<rect x="4" y="9" width="24" height="14" rx="2.8" stroke="{WHITE}" stroke-width="1.8"/>
<path d="M9 9V23M23 9V23" stroke="{YELLOW}" stroke-width="1.4" opacity="0.8"/>
<text x="16" y="18.8" text-anchor="middle" fill="{WHITE}" font-family="Sans" font-size="7.2" font-weight="700">21:9</text>
</svg>"##
        ),
        _ => format!(
            r##"<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64" viewBox="0 0 32 32" fill="none">
<circle cx="16" cy="16" r="10" stroke="{WHITE}" stroke-width="1.8" stroke-dasharray="3 2.5"/>
<path d="M16 10V16L20.5 18.5" stroke="{YELLOW}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/>
</svg>"##
        ),
    }
}

// ============================================================================
// Custom Cairo Canvas Widgets (Fixed-Size Circular Thumbnail & Realme Shutter)
// ============================================================================

/// Pre-scaled square cover-cropped RGBA thumbnail (e.g. 96x96) so the bottom-left
/// gallery button NEVER expands or triggers GTK4 natural-size layout distortion.
#[derive(Clone)]
pub struct SquareThumb {
    pub size: u32,
    pub rgba: Vec<u8>,
}

impl SquareThumb {
    /// Center-crops and scales any RGBA8 image into a crisp `dst x dst` square.
    pub fn from_rgba(src: &[u8], src_w: u32, src_h: u32, dst: u32) -> Option<Self> {
        if src_w == 0 || src_h == 0 || dst == 0 || src.len() < (src_w as usize * src_h as usize * 4)
        {
            return None;
        }
        let side = src_w.min(src_h);
        let x0 = (src_w - side) / 2;
        let y0 = (src_h - side) / 2;
        let d = dst as usize;
        let mut rgba = vec![0u8; d * d * 4];
        for ty in 0..d {
            let sy = (y0 + (ty as u32 * side) / dst).min(src_h - 1) as usize;
            for tx in 0..d {
                let sx = (x0 + (tx as u32 * side) / dst).min(src_w - 1) as usize;
                let si = (sy * src_w as usize + sx) * 4;
                let di = (ty * d + tx) * 4;
                rgba[di..di + 4].copy_from_slice(&src[si..si + 4]);
            }
        }
        Some(Self { size: dst, rgba })
    }

    /// Loads a JPEG/PNG from disk via `gdk::Texture` and downscales to `96x96`.
    pub fn from_file(path: &std::path::Path) -> Option<Self> {
        let tex = gdk::Texture::from_filename(path).ok()?;
        let w = tex.width() as u32;
        let h = tex.height() as u32;
        if w == 0 || h == 0 {
            return None;
        }
        let stride = (w as usize) * 4;
        let mut buf = vec![0u8; stride * (h as usize)];
        tex.download(&mut buf, stride);
        // gdk::Texture::download writes BGRA8 (B8G8R8A8_PREMULTIPLIED) on little-endian;
        // swap B/R so SquareThumb stores canonical RGBA8.
        for px in buf.as_chunks_mut::<4>().0 {
            px.swap(0, 2);
        }
        Self::from_rgba(&buf, w, h, 96)
    }
}

/// Draws the fixed-size `46x46` Realme UI circular gallery thumbnail using Cairo.
pub fn draw_circular_thumb(
    cr: &cairo::Context,
    width: f64,
    height: f64,
    thumb: Option<&SquareThumb>,
) {
    let cx = width * 0.5;
    let cy = height * 0.5;
    let r = (width.min(height) * 0.5 - 1.5).max(8.0);

    let _ = cr.save();
    cr.arc(cx, cy, r, 0.0, std::f64::consts::TAU);
    cr.clip();

    if let Some(th) = thumb {
        let s = th.size as i32;
        let mut bgra = vec![0u8; (s * s * 4) as usize];
        for (dst, src) in bgra
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(th.rgba.as_chunks::<4>().0)
        {
            dst[0] = src[2];
            dst[1] = src[1];
            dst[2] = src[0];
            dst[3] = 255;
        }
        if let Ok(surf) =
            cairo::ImageSurface::create_for_data(bgra, cairo::Format::ARgb32, s, s, s * 4)
        {
            let scale = (r * 2.0) / (s as f64);
            cr.translate(cx - r, cy - r);
            cr.scale(scale, scale);
            let _ = cr.set_source_surface(&surf, 0.0, 0.0);
            let _ = cr.paint();
        }
    } else {
        cr.set_source_rgba(0.11, 0.11, 0.13, 1.0);
        let _ = cr.paint();
        // Minimalist gallery glyph when no photo exists yet
        cr.set_source_rgba(1.0, 1.0, 1.0, 0.42);
        cr.set_line_width(1.5);
        cr.rectangle(cx - 8.5, cy - 6.5, 17.0, 13.0);
        let _ = cr.stroke();
        cr.move_to(cx - 6.5, cy + 4.5);
        cr.line_to(cx - 2.0, cy - 0.5);
        cr.line_to(cx + 2.0, cy + 2.5);
        cr.line_to(cx + 5.0, cy - 1.0);
        cr.line_to(cx + 7.5, cy + 4.5);
        let _ = cr.stroke();
    }
    let _ = cr.restore();

    // Crisp outer white border ring
    cr.set_source_rgba(1.0, 1.0, 1.0, 0.72);
    cr.set_line_width(1.6);
    cr.arc(cx, cy, r, 0.0, std::f64::consts::TAU);
    let _ = cr.stroke();
}

/// Visual state of the central 76x76 Realme UI shutter button.
#[derive(Clone, Copy, Debug, Default)]
pub struct ShutterVisual {
    pub is_video: bool,
    pub recording: bool,
    pub pressed: bool,
    pub night_mode: bool,
}

/// Draws the iconic Realme UI / ColorOS double-ring shutter button.
pub fn draw_realme_shutter(cr: &cairo::Context, width: f64, height: f64, st: ShutterVisual) {
    let cx = width * 0.5;
    let cy = height * 0.5;
    let outer_r = (width.min(height) * 0.5 - 3.0).max(20.0);

    // Outer crisp white ring (Realme Yellow ring in Night mode)
    if st.night_mode && !st.is_video {
        cr.set_source_rgba(1.0, 0.784, 0.0, 0.95);
    } else if st.recording {
        cr.set_source_rgba(1.0, 1.0, 1.0, 0.88);
    } else {
        cr.set_source_rgba(1.0, 1.0, 1.0, 0.96);
    }
    cr.set_line_width(3.0);
    cr.arc(cx, cy, outer_r, 0.0, std::f64::consts::TAU);
    let _ = cr.stroke();

    if st.is_video {
        // Subtle dark fill inside ring for Video mode
        cr.set_source_rgba(0.10, 0.10, 0.12, 0.65);
        cr.arc(cx, cy, outer_r - 3.2, 0.0, std::f64::consts::TAU);
        let _ = cr.fill();

        cr.set_source_rgba(0.98, 0.165, 0.176, 1.0); // #FA2A2D Realme Video Red
        if st.recording {
            // Rounded stop square (22x22, r=5.5)
            let half = if st.pressed { 10.0 } else { 11.0 };
            let rr = 5.5;
            let x = cx - half;
            let y = cy - half;
            let w = half * 2.0;
            let h = half * 2.0;
            cr.new_sub_path();
            cr.arc(x + w - rr, y + rr, rr, -std::f64::consts::FRAC_PI_2, 0.0);
            cr.arc(x + w - rr, y + h - rr, rr, 0.0, std::f64::consts::FRAC_PI_2);
            cr.arc(
                x + rr,
                y + h - rr,
                rr,
                std::f64::consts::FRAC_PI_2,
                std::f64::consts::PI,
            );
            cr.arc(
                x + rr,
                y + rr,
                rr,
                std::f64::consts::PI,
                3.0 * std::f64::consts::FRAC_PI_2,
            );
            cr.close_path();
            let _ = cr.fill();
        } else {
            // Iconic solid red center disc inside white ring
            let r_in = if st.pressed {
                outer_r - 11.5
            } else {
                outer_r - 9.5
            };
            cr.arc(cx, cy, r_in, 0.0, std::f64::consts::TAU);
            let _ = cr.fill();
        }
    } else {
        // Photo / Portrait / Pro / Night / Street: pure white solid inner disc
        let r_in = if st.pressed {
            outer_r - 8.5
        } else {
            outer_r - 5.5
        };
        cr.set_source_rgba(1.0, 1.0, 1.0, 1.0);
        cr.arc(cx, cy, r_in, 0.0, std::f64::consts::TAU);
        let _ = cr.fill();
    }
}

pub const MUTED_COLOR: &str = MUTED;
