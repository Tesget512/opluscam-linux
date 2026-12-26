//! Mobile camera UI (`com.opluscam.linux`) featuring a zero-GTK Pure-Rust Native
//! Wayland + Vulkan 120fps frontend (`vk-ui`, default on Realme GT2 Pro), optional
//! legacy GTK4 frontend (`gtk-ui`), Vulkan Compute GPU-ISP, DMA-BUF zero-copy
//! viewfinder, 200 Hz SLPI OIS, and `org.steinerd` orientation tracking.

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
#[cfg(feature = "vk-ui")]
pub mod vk_ui;

pub const APPLICATION_ID: &str = cam_core::APP_ID;

pub use controller::{CameraSessionController, SessionError};
pub use live::{
    run_capture_corpus, run_eval_corpus, run_live_capture_suite, run_live_probe, PreviewIspEngine,
};
pub use state::{CameraUiState, FocusPoint};
pub use viewfinder::{DmabufFrameDesc, ViewfinderTransport};
