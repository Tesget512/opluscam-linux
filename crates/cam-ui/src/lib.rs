//! Wayland mobile UI (`com.opluscam.linux`, GTK4 >= 4.14 + libadwaita) with
//! 1:1 Realme UI / OplusCamera layout, Vulkan Compute GPU-ISP, DMA-BUF modifier
//! negotiation, automatic CPU fallback, live SM8450 hardware runner, and
//! `org.steinerd` horizon-level orientation tracking.

pub mod controller;
#[cfg(feature = "gtk-ui")]
pub mod gallery;
#[cfg(feature = "gtk-ui")]
pub mod gtk_app;
#[cfg(feature = "gtk-ui")]
pub mod icons;
pub mod live;
#[cfg(feature = "gtk-ui")]
pub mod overlay_draw;
pub mod sensor_level;
pub mod state;
pub mod viewfinder;

pub const APPLICATION_ID: &str = cam_core::APP_ID;

pub use controller::{CameraSessionController, SessionError};
pub use live::{
    run_capture_corpus, run_eval_corpus, run_live_capture_suite, run_live_probe, PreviewIspEngine,
};
pub use state::{CameraUiState, FocusPoint};
pub use viewfinder::{DmabufFrameDesc, ViewfinderTransport};
