use crate::state::CameraUiState;
use crate::viewfinder::{DmabufFrameDesc, ViewfinderTransport};
use crate::APPLICATION_ID;
use cam_core::{CameraMode, DeviceProfile};
use gtk4::gdk;
use gtk4::glib;
use gtk4::prelude::*;
use libadwaita as adw;
use libadwaita::prelude::*;
use std::cell::RefCell;
use std::rc::Rc;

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

/// Launches the adaptive GTK4 + libadwaita Wayland mobile camera UI.
pub fn run_gtk_app(profile: DeviceProfile) -> glib::ExitCode {
    let app = adw::Application::builder()
        .application_id(APPLICATION_ID)
        .build();

    let state = Rc::new(RefCell::new(CameraUiState::from_profile(&profile)));
    app.connect_activate(move |app| {
        let root = gtk4::Box::new(gtk4::Orientation::Vertical, 0);

        let header = adw::HeaderBar::new();
        let status_label = gtk4::Label::new(Some("1x · Photo"));
        header.set_title_widget(Some(&status_label));
        root.append(&header);

        let picture = gtk4::Picture::new();
        picture.set_vexpand(true);
        picture.set_hexpand(true);
        picture.set_content_fit(gtk4::ContentFit::Contain);

        let offload = gtk4::GraphicsOffload::new(Some(&picture));
        offload.set_vexpand(true);
        offload.set_hexpand(true);
        root.append(&offload);

        // Focal-length selector bar (0.6x / 1x / 2x / 150° / Micro / Front)
        let focal_bar = gtk4::Box::new(gtk4::Orientation::Horizontal, 6);
        focal_bar.set_halign(gtk4::Align::Center);
        focal_bar.set_margin_top(6);
        focal_bar.set_margin_bottom(6);

        let focals = state.borrow().available_focals.clone();
        for preset in focals {
            let btn = gtk4::Button::with_label(preset.label());
            let st = Rc::clone(&state);
            let lbl = status_label.clone();
            btn.connect_clicked(move |_| {
                let mut guard = st.borrow_mut();
                if guard.set_focal(preset) {
                    lbl.set_text(&format!("{} · {}", guard.focal.label(), guard.mode.label()));
                }
            });
            focal_bar.append(&btn);
        }
        root.append(&focal_bar);

        // Mode strip (Night · Street · Video · Photo · Portrait · Pro · Micro)
        let mode_bar = gtk4::Box::new(gtk4::Orientation::Horizontal, 6);
        mode_bar.set_halign(gtk4::Align::Center);
        mode_bar.set_margin_bottom(8);
        for mode in [
            CameraMode::Night,
            CameraMode::Street,
            CameraMode::Video,
            CameraMode::Photo,
            CameraMode::Portrait,
            CameraMode::Pro,
            CameraMode::Microscope,
        ] {
            let btn = gtk4::Button::with_label(mode.label());
            let st = Rc::clone(&state);
            let lbl = status_label.clone();
            btn.connect_clicked(move |_| {
                let mut guard = st.borrow_mut();
                guard.set_mode(mode);
                lbl.set_text(&format!("{} · {}", guard.focal.label(), guard.mode.label()));
            });
            mode_bar.append(&btn);
        }
        root.append(&mode_bar);

        // Bottom shutter bar
        let shutter = gtk4::Button::with_label("Capture");
        shutter.add_css_class("suggested-action");
        shutter.add_css_class("pill");
        shutter.set_halign(gtk4::Align::Center);
        shutter.set_margin_bottom(12);
        root.append(&shutter);

        let window = adw::ApplicationWindow::builder()
            .application(app)
            .title("OplusCam Linux")
            .default_width(390)
            .default_height(844)
            .content(&root)
            .build();
        window.present();
    });

    app.run()
}
