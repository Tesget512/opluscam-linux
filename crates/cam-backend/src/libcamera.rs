use crate::{BackendError, CameraBackend, CaptureControls};
use cam_core::{CameraProfile, CameraRole, DeviceProfile, RawFrame};

/// Stream negotiation policy for the distro-independent `libcamera` backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LibcameraStreamPolicy {
    /// Request `StreamRole::Raw` (preferred for our Vulkan GPU-ISP, Pro/DNG,
    /// 150° undistortion, 3D LUT, and HDR+ multi-frame merge).
    PreferRaw,
    /// Fall back to `StreamRole::Viewfinder` RGB/YUV for UVC webcams or sensors
    /// without RAW Bayer stream support.
    ViewfinderFallback,
}

/// Distro-independent `libcamera` backend adapter.
///
/// Selects `StreamRole::Raw` whenever the active sensor exposes RAW10/12 Bayer
/// output so our Vulkan GPU-ISP remains in control, while preserving a clean
/// `ViewfinderFallback` policy for generic UVC/desktop cameras.
pub struct LibcameraBackend {
    profile: DeviceProfile,
    active_index: usize,
    policy: LibcameraStreamPolicy,
    streaming: bool,
}

impl LibcameraBackend {
    pub fn new(profile: DeviceProfile, policy: LibcameraStreamPolicy) -> Self {
        Self {
            profile,
            active_index: 0,
            policy,
            streaming: false,
        }
    }

    pub fn stream_policy(&self) -> LibcameraStreamPolicy {
        self.policy
    }

    /// Chooses whether `StreamRole::Raw` or `StreamRole::Viewfinder` should be
    /// negotiated for the currently selected camera.
    pub fn negotiated_role_for_active(&self) -> &'static str {
        let supports_raw = self.active_camera().is_some_and(|c| c.bit_depth >= 10);
        match (self.policy, supports_raw) {
            (LibcameraStreamPolicy::PreferRaw, true) => "StreamRole::Raw",
            _ => "StreamRole::Viewfinder",
        }
    }
}

impl CameraBackend for LibcameraBackend {
    fn backend_name(&self) -> &'static str {
        "libcamera"
    }

    fn cameras(&self) -> &[CameraProfile] {
        &self.profile.cameras
    }

    fn active_camera(&self) -> Option<&CameraProfile> {
        self.profile.cameras.get(self.active_index)
    }

    fn select_camera(&mut self, role: CameraRole) -> Result<&CameraProfile, BackendError> {
        let idx = self
            .profile
            .cameras
            .iter()
            .position(|c| c.role == role)
            .ok_or(BackendError::CameraNotFound(role))?;
        self.streaming = false;
        self.active_index = idx;
        Ok(&self.profile.cameras[idx])
    }

    fn start_stream(&mut self, _width: u32, _height: u32) -> Result<(), BackendError> {
        #[cfg(not(feature = "libcamera"))]
        {
            Err(BackendError::Unsupported(
                "libcamera feature not enabled in this build; use v4l2-mc or mock-replay",
            ))
        }
        #[cfg(feature = "libcamera")]
        {
            self.streaming = true;
            Ok(())
        }
    }

    fn stop_stream(&mut self) -> Result<(), BackendError> {
        self.streaming = false;
        Ok(())
    }

    fn apply_controls(&mut self, _controls: &CaptureControls) -> Result<(), BackendError> {
        Ok(())
    }

    fn next_frame(&mut self) -> Result<RawFrame, BackendError> {
        if !self.streaming {
            return Err(BackendError::NotStreaming);
        }
        Err(BackendError::Unsupported(
            "live libcamera capture requires system libcamera CameraManager",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn libcamera_backend_prefers_raw_stream_for_10bit_sensors() {
        let toml_text = include_str!("../../../configs/profiles/realme-gt2-pro-ferrari.toml");
        let profile = DeviceProfile::from_toml_str(toml_text).unwrap();
        let backend = LibcameraBackend::new(profile, LibcameraStreamPolicy::PreferRaw);
        assert_eq!(backend.negotiated_role_for_active(), "StreamRole::Raw");
    }
}
