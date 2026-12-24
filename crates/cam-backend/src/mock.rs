use crate::{BackendError, CameraBackend, CaptureControls};
use cam_core::{
    pack_raw10_line, rdi_bytes_per_line, CameraProfile, CameraRole, DeviceProfile, FlashMode,
    RawFrame,
};

/// Configures deterministic synthetic RAW10 generation for offline testing of
/// the ISP, CDAF autofocus sweep, and multi-frame HDR+/Night burst alignment.
#[derive(Clone, Debug)]
pub struct MockSceneConfig {
    /// VCM focus position where the synthetic chart has peak edge sharpness.
    pub true_focus_position: u32,
    /// Per-frame `(dx, dy)` sub-pixel or integer hand-shake shift sequence for burst tests.
    pub burst_shifts: Vec<(i32, i32)>,
    /// Additive pseudo-random shot/read noise amplitude in 10-bit DN units.
    pub noise_amplitude: i32,
}

impl Default for MockSceneConfig {
    fn default() -> Self {
        Self {
            true_focus_position: 460,
            burst_shifts: vec![(0, 0), (2, -1), (-1, 2), (1, 1)],
            noise_amplitude: 6,
        }
    }
}

/// Offline deterministic RAW10 replay backend backed by a `DeviceProfile`.
pub struct MockReplayBackend {
    cameras: Vec<CameraProfile>,
    active_index: usize,
    streaming: bool,
    stream_width: u32,
    stream_height: u32,
    exposure_us: u64,
    analogue_gain: f32,
    focus_position: Option<u32>,
    flash_mode: FlashMode,
    sequence: u64,
    scene: MockSceneConfig,
}

impl MockReplayBackend {
    pub fn from_profile(profile: &DeviceProfile, scene: MockSceneConfig) -> Self {
        let cameras = profile.cameras.clone();
        let default_focus = cameras
            .first()
            .and_then(|c| c.focus.as_ref().map(|f| f.default_position));
        let (w, h) = cameras
            .first()
            .map(|c| (c.default_width, c.default_height))
            .unwrap_or((640, 480));
        Self {
            cameras,
            active_index: 0,
            streaming: false,
            stream_width: w,
            stream_height: h,
            exposure_us: 10_000,
            analogue_gain: 1.0,
            focus_position: default_focus,
            flash_mode: FlashMode::Off,
            sequence: 0,
            scene,
        }
    }

    pub fn flash_mode(&self) -> FlashMode {
        self.flash_mode
    }

    fn synthesize_frame(&self, cam: &CameraProfile, seq: u64) -> RawFrame {
        let w = self.stream_width;
        let h = self.stream_height;
        let stride = rdi_bytes_per_line(w);
        let mut data = vec![0u8; stride * h as usize];

        let (dx, dy) = if self.scene.burst_shifts.is_empty() {
            (0, 0)
        } else {
            self.scene.burst_shifts[(seq as usize) % self.scene.burst_shifts.len()]
        };

        // Defocus attenuation factor when VCM moves away from true_focus_position.
        let focus_blur = match self.focus_position {
            Some(pos) => {
                let delta = (pos as f32 - self.scene.true_focus_position as f32).abs();
                (delta / 120.0).min(1.0)
            }
            None => 0.0,
        };

        let exposure_scale =
            ((self.exposure_us as f32 / 10_000.0) * self.analogue_gain).clamp(0.1, 8.0);
        let black = cam.black_level as f32;
        let span = (cam.white_level - cam.black_level) as f32;
        let (rx, ry) = cam.bayer_order.red_offset();
        let (bx, by) = cam.bayer_order.blue_offset();

        let mut line_u16 = vec![0u16; w as usize];
        for y in 0..h {
            let sy = (y as i32 + dy).clamp(0, h as i32 - 1) as u32;
            for x in 0..w {
                let sx = (x as i32 + dx).clamp(0, w as i32 - 1) as u32;
                let (r, g, b) = synthetic_chart_rgb(sx, sy, w, h, focus_blur);
                let chan = match (x as usize & 1, y as usize & 1) {
                    (px, py) if px == rx && py == ry => r,
                    (px, py) if px == bx && py == by => b,
                    _ => g,
                };
                let noise = deterministic_noise(x, y, seq, self.scene.noise_amplitude) as f32;
                let dn = (black + chan * span * 0.65 * exposure_scale + noise)
                    .round()
                    .clamp(0.0, 1023.0) as u16;
                line_u16[x as usize] = dn;
            }
            pack_raw10_line(&line_u16, &mut data[y as usize * stride..])
                .expect("stream width validated as multiple of 4");
        }

        RawFrame {
            width: w,
            height: h,
            stride,
            bayer: cam.bayer_order,
            black_level: cam.black_level,
            white_level: cam.white_level,
            exposure_us: self.exposure_us,
            analogue_gain: self.analogue_gain,
            focus_position: self.focus_position,
            sequence: seq,
            timestamp_ns: seq * 33_333_333,
            data,
        }
    }
}

fn synthetic_chart_rgb(x: u32, y: u32, w: u32, h: u32, focus_blur: f32) -> (f32, f32, f32) {
    let u = x as f32 / w.max(1) as f32;
    let v = y as f32 / h.max(1) as f32;
    // 4x2 ColorChecker-like patches + high-contrast center resolution target.
    let in_center = (u - 0.5).abs() < 0.18 && (v - 0.5).abs() < 0.18;
    if in_center {
        let stripe = (((x / 4) + (y / 4)) & 1) as f32;
        let contrast = 1.0 - 0.85 * focus_blur;
        let luma = 0.5 + (stripe - 0.5) * contrast * 0.85;
        return (luma, luma, luma);
    }
    let col = ((u * 4.0) as u32).min(3);
    let row = ((v * 2.0) as u32).min(1);
    match (row, col) {
        (0, 0) => (0.85, 0.20, 0.18), // Red patch
        (0, 1) => (0.22, 0.78, 0.24), // Green patch
        (0, 2) => (0.18, 0.30, 0.85), // Blue patch
        (0, 3) => (0.90, 0.82, 0.20), // Yellow patch
        (1, 0) => (0.15, 0.15, 0.15), // Dark neutral
        (1, 1) => (0.45, 0.45, 0.45), // Mid neutral
        (1, 2) => (0.72, 0.72, 0.72), // Light neutral
        _ => (0.92, 0.92, 0.92),      // White reference
    }
}

fn deterministic_noise(x: u32, y: u32, seq: u64, amp: i32) -> i32 {
    if amp <= 0 {
        return 0;
    }
    let mut h = (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (y as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ seq.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    let span = (amp * 2 + 1) as u64;
    (h % span) as i32 - amp
}

impl CameraBackend for MockReplayBackend {
    fn backend_name(&self) -> &'static str {
        "mock-replay"
    }

    fn cameras(&self) -> &[CameraProfile] {
        &self.cameras
    }

    fn active_camera(&self) -> Option<&CameraProfile> {
        self.cameras.get(self.active_index)
    }

    fn select_camera(&mut self, role: CameraRole) -> Result<&CameraProfile, BackendError> {
        let idx = self
            .cameras
            .iter()
            .position(|c| c.role == role)
            .ok_or(BackendError::CameraNotFound(role))?;
        self.streaming = false;
        self.active_index = idx;
        let cam = &self.cameras[idx];
        self.stream_width = cam.default_width;
        self.stream_height = cam.default_height;
        self.focus_position = cam.focus.as_ref().map(|f| f.default_position);
        self.flash_mode = if cam.auto_torch_on_enter {
            FlashMode::Torch
        } else {
            FlashMode::Off
        };
        Ok(&self.cameras[idx])
    }

    fn start_stream(&mut self, width: u32, height: u32) -> Result<(), BackendError> {
        if width == 0 || !width.is_multiple_of(4) || height == 0 {
            return Err(BackendError::Protocol(format!(
                "invalid RAW10 dimensions {width}x{height}"
            )));
        }
        self.stream_width = width;
        self.stream_height = height;
        self.streaming = true;
        Ok(())
    }

    fn stop_stream(&mut self) -> Result<(), BackendError> {
        self.streaming = false;
        Ok(())
    }

    fn apply_controls(&mut self, controls: &CaptureControls) -> Result<(), BackendError> {
        if let Some(exp) = controls.exposure_us {
            self.exposure_us = exp.max(100);
        }
        if let Some(gain) = controls.analogue_gain {
            let max = self
                .active_camera()
                .map(|c| c.analogue_gain.max_gain)
                .unwrap_or(16.0);
            self.analogue_gain = gain.clamp(1.0, max);
        }
        if let Some(pos) = controls.focus_position {
            if let Some(focus) = self.active_camera().and_then(|c| c.focus.as_ref()) {
                self.focus_position = Some(pos.clamp(focus.min_position, focus.max_position));
            }
        }
        self.flash_mode = controls.flash_mode;
        Ok(())
    }

    fn next_frame(&mut self) -> Result<RawFrame, BackendError> {
        if !self.streaming {
            return Err(BackendError::NotStreaming);
        }
        let cam = self
            .cameras
            .get(self.active_index)
            .cloned()
            .ok_or(BackendError::NotStreaming)?;
        let seq = self.sequence;
        self.sequence += 1;
        Ok(self.synthesize_frame(&cam, seq))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cam_core::BayerOrder;

    #[test]
    fn mock_replay_switches_all_four_ferrari_cameras_and_streams_raw10() {
        let toml_text = include_str!("../../../configs/profiles/realme-gt2-pro-ferrari.toml");
        let profile = DeviceProfile::from_toml_str(toml_text).unwrap();
        let mut backend = MockReplayBackend::from_profile(&profile, MockSceneConfig::default());

        for (role, expected_bayer) in [
            (CameraRole::RearMain, BayerOrder::Rggb),
            (CameraRole::RearUltrawide, BayerOrder::Grbg),
            (CameraRole::RearMicroscope, BayerOrder::Rggb),
            (CameraRole::Front, BayerOrder::Rggb),
        ] {
            let cam = backend.select_camera(role).unwrap();
            assert_eq!(cam.bayer_order, expected_bayer);
            if role == CameraRole::RearMicroscope {
                assert_eq!(backend.flash_mode(), FlashMode::Torch);
            }
            backend.start_stream(64, 48).unwrap();
            let frame = backend.next_frame().unwrap();
            assert_eq!(frame.width, 64);
            assert_eq!(frame.height, 48);
            assert_eq!(frame.stride, rdi_bytes_per_line(64));
            let unpacked = frame.unpack_u16().unwrap();
            assert_eq!(unpacked.len(), 64 * 48);
            assert!(unpacked.iter().all(|&p| p <= 1023));
        }
    }
}
