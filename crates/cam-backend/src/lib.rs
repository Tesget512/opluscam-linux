//! Camera hardware abstraction (`CameraBackend`) with three implementations:
//! 1. `MockReplayBackend` — deterministic offline synthetic RAW10 replay.
//! 2. `V4l2McBackend` — direct Linux V4L2 + Media Controller (`qcom-camss`)
//!    fast-path with full-graph mutable link reset, persistent VCM subdev fd
//!    (AK7377), and sysfs/V4L2 flash & microscope torch control (PM8350C).
//! 3. `LibcameraBackend` — distro-independent `libcamera` Raw/Viewfinder
//!    adapter with declarative capability selection.

pub mod flash;
pub mod gyro_eis;
pub mod libcamera;
#[cfg(target_os = "linux")]
pub mod linux_camss;
pub mod mock;
pub mod ois_qrtr;
pub mod v4l2_mc;

use cam_core::{CameraProfile, CameraRole, FlashMode, RawFrame, StreamIntent};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum BackendError {
    #[error("camera role {0:?} not available on this device")]
    CameraNotFound(CameraRole),
    #[error("camera stream is not started")]
    NotStreaming,
    #[error("control unsupported: {0}")]
    Unsupported(&'static str),
    #[error("hardware I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("backend protocol error: {0}")]
    Protocol(String),
}

/// Outcome returned by a zero-copy DMA-BUF consumer callback in
/// `CameraBackend::next_frame_with_dmabuf`.
#[cfg(unix)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DmabufBindOutcome {
    /// GPU bound the exported V4L2 DMA-BUF directly; hold the V4L2 capture buffer
    /// dequeued until the next frame so CAMSS cannot overwrite it mid-compute.
    BoundZeroCopy,
    /// Caller synchronously copied the mapped slice (e.g. into Vulkan staging);
    /// re-queue the V4L2 buffer immediately and return an empty `RawFrame::data`.
    ConsumedCopy,
    /// Caller did not consume the payload; re-queue the V4L2 buffer and clone a `Vec<u8>`.
    FallbackAlloc,
}

/// Callback invoked on a dequeued V4L2 DMA-BUF capture buffer during
/// `CameraBackend::next_frame_with_dmabuf`.
#[cfg(unix)]
pub type DmabufBindFn<'a> =
    dyn FnMut(usize, std::os::fd::RawFd, usize, &[u8]) -> DmabufBindOutcome + 'a;

/// Runtime exposure, gain, focus, and illumination controls applied to an open camera.
#[derive(Clone, Debug, Default)]
pub struct CaptureControls {
    pub exposure_us: Option<u64>,
    pub analogue_gain: Option<f32>,
    pub focus_position: Option<u32>,
    pub flash_mode: FlashMode,
    pub torch_ratio: f32,
}

/// Negotiated active sensor stream geometry & framerate returned by `start_stream_for_intent`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamFormat {
    pub width: u32,
    pub height: u32,
    pub fps: u32,
}

/// Distro-independent camera backend interface shared by `libcamera`, direct
/// `v4l2-mc` (e.g. SM8450 `qcom-camss`), and offline `MockReplayBackend`.
pub trait CameraBackend: Send {
    fn backend_name(&self) -> &'static str;
    fn cameras(&self) -> &[CameraProfile];
    fn active_camera(&self) -> Option<&CameraProfile>;
    fn select_camera(&mut self, role: CameraRole) -> Result<&CameraProfile, BackendError>;
    fn start_stream(&mut self, width: u32, height: u32) -> Result<(), BackendError>;
    fn start_stream_for_intent(
        &mut self,
        intent: StreamIntent,
    ) -> Result<StreamFormat, BackendError> {
        let (w, h, fps) = self
            .active_camera()
            .map(|c| c.preferred_mode_for_intent(intent))
            .unwrap_or((640, 480, 30));
        self.start_stream(w, h)?;
        Ok(StreamFormat {
            width: w,
            height: h,
            fps,
        })
    }
    fn stop_stream(&mut self) -> Result<(), BackendError>;
    /// Returns the live VCM `(min, max)` DAC range queried from V4L2, if a focus actuator is bound.
    fn focus_range(&self) -> Option<(u32, u32)> {
        None
    }
    fn apply_controls(&mut self, controls: &CaptureControls) -> Result<(), BackendError>;
    fn next_frame(&mut self) -> Result<RawFrame, BackendError>;
    /// Zero-allocation fast path: passes the live V4L2 MMAP RAW10 slice directly
    /// to `write_raw` (e.g., copying once into persistently mapped Vulkan staging
    /// memory). Returns `(frame, true)` with empty `frame.data` when `write_raw`
    /// consumed the payload, or `(frame, false)` on fallback.
    fn next_frame_with_sink(
        &mut self,
        _write_raw: &mut dyn FnMut(&[u8]) -> bool,
    ) -> Result<(RawFrame, bool), BackendError> {
        Ok((self.next_frame()?, false))
    }
    /// Zero-copy DMA-BUF capture path (`VIDIOC_EXPBUF` -> Vulkan external memory):
    /// invokes `bind_dmabuf(slot_index, dmabuf_fd, buf_len, mmap_slice)` on the
    /// dequeued V4L2 buffer. Returns `Ok(None)` when the backend does not export
    /// DMA-BUF fds (caller falls back to `next_frame_with_sink`).
    #[cfg(unix)]
    fn next_frame_with_dmabuf(
        &mut self,
        _bind_dmabuf: &mut DmabufBindFn<'_>,
    ) -> Result<Option<(RawFrame, DmabufBindOutcome)>, BackendError> {
        Ok(None)
    }
}

pub use flash::{FlashController, SysfsFlashController};
pub use gyro_eis::{
    EisTransform, GyroEisController, GyroEisFilter, EIS_MAX_ROLL_RAD, EIS_MAX_UV_OFFSET,
};
pub use libcamera::{LibcameraBackend, LibcameraStreamPolicy};
pub use mock::{MockReplayBackend, MockSceneConfig};
pub use ois_qrtr::{OisFactoryCalib, OisMode, OisTelemetry, QrtrOisController};
pub use v4l2_mc::{
    MediaGraph, MediaLink, MediaPad, MediaRoutePlan, V4l2McBackend, V4l2PipelinePlan,
};
