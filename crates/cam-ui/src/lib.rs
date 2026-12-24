//! Wayland mobile UI (`com.opluscam.linux`, GTK4 >= 4.14 + libadwaita) with
//! Vulkan -> GTK4 DMA-BUF modifier negotiation, automatic CPU texture fallback,
//! live SM8450 hardware runner, and a unified `CameraSessionController`.

pub mod controller;
#[cfg(feature = "gtk-ui")]
pub mod gtk_app;
pub mod live;
pub mod state;
pub mod viewfinder;

pub const APPLICATION_ID: &str = cam_core::APP_ID;

pub use controller::{CameraSessionController, SessionError};
pub use live::{run_live_capture_suite, run_live_probe, PreviewIspEngine};
pub use state::{CameraUiState, FocusPoint};
pub use viewfinder::{DmabufFrameDesc, ViewfinderTransport};
