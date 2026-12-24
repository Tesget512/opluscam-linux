//! Wayland mobile UI (`com.opluscam.linux`, GTK4 >= 4.14 + libadwaita) with
//! Vulkan -> GTK4 DMA-BUF modifier negotiation, automatic CPU texture fallback,
//! and a unified `CameraSessionController` wiring all pipeline crates.

pub mod controller;
#[cfg(feature = "gtk-ui")]
pub mod gtk_app;
pub mod state;
pub mod viewfinder;

pub const APPLICATION_ID: &str = cam_core::APP_ID;

pub use controller::{CameraSessionController, SessionError};
pub use state::{CameraUiState, FocusPoint};
pub use viewfinder::{DmabufFrameDesc, ViewfinderTransport};
