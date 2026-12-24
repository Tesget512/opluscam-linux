use crate::state::CameraUiState;
use cam_backend::{BackendError, CameraBackend, CaptureControls};
use cam_core::{AeState, AwbGains, CameraMode, DeviceProfile, FocalPreset, VideoProfile};
use cam_isp::{process_frame_cpu, IspConfig, IspError, IspOutput};
use cam_photo::{
    BurstMergeConfig, CaptureArtifacts, CaptureRequest, PhotoError, StillCapturePipeline,
};
use cam_video::{
    filter_supported_profiles, plan_recording_session, EncoderCapabilities, VideoError,
    VideoRecordingPlan,
};
use std::path::Path;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum SessionError {
    #[error("camera backend error: {0}")]
    Backend(#[from] BackendError),
    #[error("ISP error: {0}")]
    Isp(#[from] IspError),
    #[error("photo capture error: {0}")]
    Photo(#[from] PhotoError),
    #[error("video recording error: {0}")]
    Video(#[from] VideoError),
}

/// Unified end-to-end camera session controller wiring `cam-core`, `cam-backend`,
/// `cam-isp`, `cam-photo`, and `cam-video` behind `CameraUiState`.
pub struct CameraSessionController<B: CameraBackend> {
    profile: DeviceProfile,
    ui: CameraUiState,
    backend: B,
    ae: AeState,
    wb_gains: AwbGains,
    encoder_caps: EncoderCapabilities,
    active_video_plan: Option<VideoRecordingPlan>,
}

impl<B: CameraBackend> CameraSessionController<B> {
    pub fn new(profile: DeviceProfile, backend: B, encoder_caps: EncoderCapabilities) -> Self {
        let ui = CameraUiState::from_profile(&profile);
        let max_gain = profile
            .cameras
            .first()
            .map_or(16.0, |c| c.analogue_gain.max_gain);
        Self {
            profile,
            ui,
            backend,
            ae: AeState::new(max_gain),
            wb_gains: AwbGains::default(),
            encoder_caps,
            active_video_plan: None,
        }
    }

    pub fn ui(&self) -> &CameraUiState {
        &self.ui
    }

    pub fn ui_mut(&mut self) -> &mut CameraUiState {
        &mut self.ui
    }

    pub fn active_video_plan(&self) -> Option<&VideoRecordingPlan> {
        self.active_video_plan.as_ref()
    }

    pub fn supported_video_profiles(&self, candidates: &[VideoProfile]) -> Vec<VideoProfile> {
        filter_supported_profiles(self.profile.video.as_ref(), &self.encoder_caps, candidates)
    }

    pub fn select_mode(&mut self, mode: CameraMode) -> Result<(), SessionError> {
        self.ui.set_mode(mode);
        self.sync_backend_to_ui()
    }

    pub fn select_focal(&mut self, focal: FocalPreset) -> Result<bool, SessionError> {
        if !self.ui.set_focal(focal) {
            return Ok(false);
        }
        self.sync_backend_to_ui()?;
        Ok(true)
    }

    pub fn sync_backend_to_ui(&mut self) -> Result<(), SessionError> {
        let role = self.ui.focal.target_role();
        self.backend.select_camera(role)?;
        let torch_ratio = self
            .profile
            .flash
            .as_ref()
            .map(|f| f.microscope_torch_ratio)
            .unwrap_or(0.35);
        self.backend.apply_controls(&CaptureControls {
            exposure_us: self.ui.pro.exposure_us.or(Some(self.ae.exposure_us)),
            analogue_gain: Some(self.ae.analogue_gain),
            focus_position: self.ui.pro.manual_focus_pos,
            flash_mode: self.ui.flash,
            torch_ratio,
        })?;
        Ok(())
    }

    pub fn start_preview(&mut self, width: u32, height: u32) -> Result<(), SessionError> {
        self.sync_backend_to_ui()?;
        self.backend.start_stream(width, height)?;
        Ok(())
    }

    /// Builds an `IspConfig` matching the active camera's rotation, mirroring,
    /// digital zoom, 150° Kannala-Brandt undistortion, Pro overlays, and NV12 output.
    pub fn build_isp_config(&self) -> IspConfig {
        let cam = self.backend.active_camera();
        let (rotation_cw, mirror_x, undistort) = match cam {
            Some(c) => {
                let undistort = if self.ui.focal.rectilinear_undistort() {
                    c.distortion.clone()
                } else {
                    None
                };
                (c.upright_rotation_cw(), c.mirror_preview, undistort)
            }
            None => (0, false, None),
        };
        let (nv12_w, nv12_h) = self
            .profile
            .video
            .as_ref()
            .map(|v| (v.nv12_width_align, v.nv12_height_align))
            .unwrap_or((128, 32));
        IspConfig {
            wb_gains: self.wb_gains,
            rotation_cw,
            mirror_x,
            digital_zoom: self.ui.focal.digital_zoom(),
            undistort,
            focus_peaking: self.ui.pro.focus_peaking,
            zebra_highlights: self.ui.pro.zebra_highlights,
            emit_nv12: self.ui.recording,
            nv12_width_align: nv12_w,
            nv12_height_align: nv12_h,
            ..IspConfig::default()
        }
    }

    /// Pulls one preview frame from the active backend, executes the reference ISP,
    /// updates AE/AWB, and verifies the NV12 contract whenever recording is active.
    pub fn step_preview_frame(&mut self) -> Result<IspOutput, SessionError> {
        let raw = self.backend.next_frame()?;
        let cfg = self.build_isp_config();
        let out = process_frame_cpu(&raw, &cfg)?;

        if self.ui.pro.exposure_us.is_none() {
            let _ = self.ae.update(&out.stats, self.ui.pro.ev_bias);
        }
        if let Some(kelvin) = self.ui.pro.wb_kelvin {
            self.wb_gains = AwbGains::from_kelvin(kelvin);
        } else {
            let est = AwbGains::from_stats(&out.stats);
            self.wb_gains = AwbGains {
                r: self.wb_gains.r * 0.8 + est.r * 0.2,
                g: 1.0,
                b: self.wb_gains.b * 0.8 + est.b * 0.2,
            };
        }
        if let (Some(plan), Some(nv12)) = (&self.active_video_plan, &out.nv12) {
            plan.nv12_layout.validate_frame(nv12)?;
        }
        Ok(out)
    }

    /// Captures a still image (single-frame or multi-frame HDR+/Night burst).
    pub fn capture_still(&mut self, burst_frames: usize) -> Result<CaptureArtifacts, SessionError> {
        let count = if self.ui.mode.is_multi_frame_still() && self.ui.hdr_enabled {
            burst_frames.max(1)
        } else {
            1
        };
        let mut frames = Vec::with_capacity(count);
        for _ in 0..count {
            frames.push(self.backend.next_frame()?);
        }
        let cam = self
            .backend
            .active_camera()
            .cloned()
            .ok_or(BackendError::NotStreaming)?;
        let req = CaptureRequest {
            device_name: self.profile.device.name.clone(),
            mode: self.ui.mode,
            format: self.ui.pro.still_format,
            jpeg_quality: 92,
            isp_config: self.build_isp_config(),
            burst_config: BurstMergeConfig::default(),
        };
        StillCapturePipeline::execute(&cam, &frames, &req).map_err(Into::into)
    }

    /// Starts or stops a hardware-accelerated (or fallback) video recording session.
    pub fn toggle_recording(
        &mut self,
        output_path: impl AsRef<Path>,
    ) -> Result<Option<VideoRecordingPlan>, SessionError> {
        if self.ui.recording {
            self.ui.recording = false;
            self.active_video_plan = None;
            return Ok(None);
        }
        let plan = plan_recording_session(
            self.profile.video.as_ref(),
            &self.encoder_caps,
            self.ui.video_profile,
            output_path,
        )?;
        self.ui.recording = true;
        self.active_video_plan = Some(plan.clone());
        Ok(Some(plan))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cam_backend::{MockReplayBackend, MockSceneConfig};
    use cam_core::{FlashMode, StillFormat, VideoCodec};
    use cam_photo::parse_dng_header_summary;

    #[test]
    fn end_to_end_session_runs_preview_night_raw_plus_jpeg_microscope_and_video() {
        let toml_text = include_str!("../../../configs/profiles/realme-gt2-pro-ferrari.toml");
        let profile = DeviceProfile::from_toml_str(toml_text).unwrap();
        let backend = MockReplayBackend::from_profile(&profile, MockSceneConfig::default());
        let mut session = CameraSessionController::new(
            profile,
            backend,
            EncoderCapabilities::sm8450_iris_vpu20(),
        );

        // 1. Night mode 4-frame RAW+JPEG capture on Rear Main IMX766.
        session.select_mode(CameraMode::Night).unwrap();
        session.ui_mut().pro.still_format = StillFormat::RawPlusJpeg;
        session.start_preview(64, 48).unwrap();
        let preview = session.step_preview_frame().unwrap();
        assert_eq!((preview.width, preview.height), (48, 64));

        let still = session.capture_still(4).unwrap();
        assert_eq!(still.frames_merged, 4);
        assert!(still.jpeg_bytes.is_some());
        let dng_summary = parse_dng_header_summary(still.dng_bytes.as_ref().unwrap()).unwrap();
        assert_eq!(dng_summary.dng_version, [1, 4, 0, 0]);

        // 2. Microscope mode switches sensor and enables close-range torch.
        session.select_mode(CameraMode::Microscope).unwrap();
        assert_eq!(session.ui().flash, FlashMode::Torch);
        assert_eq!(session.ui().focal, FocalPreset::Microscope20x);

        // 3. Video mode validates 128x32 NV12 contract from live ISP output.
        session.select_mode(CameraMode::Video).unwrap();
        session.ui_mut().video_profile = VideoProfile {
            width: 48,
            height: 64,
            fps: 30,
            bitrate_bps: 8_000_000,
            codec: VideoCodec::H264,
        };
        session.start_preview(64, 48).unwrap();
        let plan = session
            .toggle_recording("/tmp/VID_selftest.mp4")
            .unwrap()
            .expect("recording plan created");
        assert!(plan.encoder.is_hardware());
        let rec_frame = session.step_preview_frame().unwrap();
        assert!(rec_frame.nv12.is_some());
        assert!(session
            .toggle_recording("/tmp/VID_selftest.mp4")
            .unwrap()
            .is_none());
    }
}
