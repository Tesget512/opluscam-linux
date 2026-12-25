use crate::flash::{FlashController, SysfsFlashController};
#[cfg(target_os = "linux")]
use crate::linux_camss::{probe_camss_available, LiveCamssStream};
use crate::{BackendError, CameraBackend, CaptureControls, StreamFormat};
use cam_core::{
    rdi_bytes_per_line, BayerOrder, CameraProfile, CameraRole, DeviceProfile, FlashMode, RawFrame,
    StreamIntent,
};

/// Media controller link flag constants matching `<linux/media.h>`.
pub const MEDIA_LNK_FL_ENABLED: u32 = 1 << 0;
pub const MEDIA_LNK_FL_IMMUTABLE: u32 = 1 << 1;

/// Media pad descriptor inside a V4L2 media graph topology snapshot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MediaPad {
    pub id: u32,
    pub entity_name: String,
    pub pad_index: u16,
}

/// Media data link descriptor (`source_pad -> sink_pad`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MediaLink {
    pub id: u32,
    pub source_entity: String,
    pub source_pad: u16,
    pub sink_entity: String,
    pub sink_pad: u16,
    pub flags: u32,
}

impl MediaLink {
    pub const fn is_enabled(&self) -> bool {
        (self.flags & MEDIA_LNK_FL_ENABLED) != 0
    }

    pub const fn is_immutable(&self) -> bool {
        (self.flags & MEDIA_LNK_FL_IMMUTABLE) != 0
    }
}

/// Pure-Rust representation of a Linux Media Controller graph (`qcom-camss`).
#[derive(Clone, Debug, Default)]
pub struct MediaGraph {
    pub links: Vec<MediaLink>,
}

/// Exact media routing & format setup plan required before `VIDIOC_STREAMON`
/// on SM8450 `qcom-camss` to avoid `-EPIPE`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MediaRoutePlan {
    pub disable_links: Vec<u32>,
    pub enable_links: Vec<(String, u16, String, u16)>,
    pub format_pads: Vec<(String, u16)>,
    pub video_entity: String,
    pub v4l2_fourcc: [u8; 4],
    pub bytesperline: usize,
}

/// Complete SM8450 CAMSS + VCM pipeline plan derived from `DeviceProfile` and topology.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct V4l2PipelinePlan {
    pub sensor_entity: String,
    pub vcm_entity: Option<String>,
    pub route: MediaRoutePlan,
    pub hold_vcm_fd_open: bool,
}

impl MediaGraph {
    /// Plans a safe link-reset and single-sensor `CSIPHY -> CSID0 -> VFE0_RDI0`
    /// route on SM8450 CAMSS. Disabling *all* active mutable data links across
    /// the entire graph before enabling the target route prevents stale-link
    /// `-EPIPE` failures when switching between IMX766, S5KJN1, GC02M1B, and IMX615.
    pub fn plan_camss_route(
        &self,
        cam: &CameraProfile,
        width: u32,
        csid_index: u32,
        full_link_reset: bool,
    ) -> Result<V4l2PipelinePlan, BackendError> {
        let csiphy = cam.csiphy_entity.clone().ok_or_else(|| {
            BackendError::Protocol(format!("camera '{}' missing csiphy_entity", cam.id))
        })?;
        let csid = format!("msm_csid{csid_index}");
        let vfe_rdi = format!("msm_vfe{csid_index}_rdi0");
        let video = format!("msm_vfe{csid_index}_video0");

        let disable_links: Vec<u32> = if full_link_reset {
            self.links
                .iter()
                .filter(|l| l.is_enabled() && !l.is_immutable())
                .map(|l| l.id)
                .collect()
        } else {
            Vec::new()
        };

        let enable_links = vec![
            (csiphy.clone(), 1, csid.clone(), 0),
            (csid.clone(), 1, vfe_rdi.clone(), 0),
        ];

        // All 7 pads in the CAMSS chain must share matching `(width, height, mbus_code)`.
        let format_pads = vec![
            (cam.sensor_entity.clone(), 0),
            (csiphy.clone(), 0),
            (csiphy, 1),
            (csid.clone(), 0),
            (csid, 1),
            (vfe_rdi.clone(), 0),
            (vfe_rdi, 1),
        ];

        let fourcc = cam.bayer_order.v4l2_raw10p_fourcc();
        let bytesperline = rdi_bytes_per_line(width);

        Ok(V4l2PipelinePlan {
            sensor_entity: cam.sensor_entity.clone(),
            vcm_entity: cam.vcm_entity.clone(),
            route: MediaRoutePlan {
                disable_links,
                enable_links,
                format_pads,
                video_entity: video,
                v4l2_fourcc: fourcc,
                bytesperline,
            },
            // AK7377 ramps down and powers off ~1s after subdev close; keep fd open!
            hold_vcm_fd_open: cam.vcm_entity.is_some(),
        })
    }
}

/// Maps `BayerOrder` to Linux V4L2 `MEDIA_BUS_FMT_S*10_1X10` media bus codes.
pub const fn bayer_to_mbus_code_10(order: BayerOrder) -> u32 {
    match order {
        BayerOrder::Rggb => 0x300f, // MEDIA_BUS_FMT_SRGGB10_1X10
        BayerOrder::Grbg => 0x300a, // MEDIA_BUS_FMT_SGRBG10_1X10
        BayerOrder::Gbrg => 0x300e, // MEDIA_BUS_FMT_SGBRG10_1X10
        BayerOrder::Bggr => 0x3007, // MEDIA_BUS_FMT_SBGGR10_1X10
    }
}

/// Direct Linux V4L2 + Media Controller (`qcom-camss`) backend.
///
/// Offline builds retain the full routing planner, SMIA gain math, VCM
/// lifecycle rules, and control validation; live ioctl execution binds to
/// `/dev/media*`, `/dev/v4l-subdev*`, and `/dev/video*` on Linux hosts.
pub struct V4l2McBackend {
    profile: DeviceProfile,
    active_index: usize,
    streaming: bool,
    last_plan: Option<V4l2PipelinePlan>,
    last_controls: CaptureControls,
    flash: Option<SysfsFlashController>,
    #[cfg(target_os = "linux")]
    live: Option<LiveCamssStream>,
}

impl V4l2McBackend {
    pub fn new(profile: DeviceProfile) -> Self {
        let flash = profile
            .flash
            .as_ref()
            .map(SysfsFlashController::from_profile);
        Self {
            profile,
            active_index: 0,
            streaming: false,
            last_plan: None,
            last_controls: CaptureControls::default(),
            flash,
            #[cfg(target_os = "linux")]
            live: None,
        }
    }

    pub fn is_hardware_available(profile: &DeviceProfile) -> bool {
        #[cfg(target_os = "linux")]
        {
            probe_camss_available(profile)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = profile;
            false
        }
    }

    pub fn last_plan(&self) -> Option<&V4l2PipelinePlan> {
        self.last_plan.as_ref()
    }

    pub fn last_controls(&self) -> &CaptureControls {
        &self.last_controls
    }

    pub fn plan_active_route(
        &self,
        graph: &MediaGraph,
        width: u32,
    ) -> Result<V4l2PipelinePlan, BackendError> {
        let cam = self
            .active_camera()
            .ok_or(BackendError::CameraNotFound(CameraRole::RearMain))?;
        graph.plan_camss_route(cam, width, 0, self.profile.device.require_full_link_reset)
    }

    /// Computes sensor V4L2 `ANALOGUE_GAIN` register code from the active camera's SMIA model.
    pub fn analogue_gain_code(&self, gain: f32) -> Result<i32, BackendError> {
        let cam = self
            .active_camera()
            .ok_or(BackendError::CameraNotFound(CameraRole::RearMain))?;
        Ok(cam.analogue_gain.gain_to_code(gain))
    }

    fn turn_off_torch(&mut self) {
        if let Some(flash) = &mut self.flash {
            let _ = flash.set_mode_for_microscope(FlashMode::Off, 0.0, false);
            let _ = flash.set_mode(FlashMode::Off, 0.0);
        }
    }
}

impl Drop for V4l2McBackend {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        {
            self.live = None;
        }
        self.turn_off_torch();
    }
}

impl CameraBackend for V4l2McBackend {
    fn backend_name(&self) -> &'static str {
        "v4l2-mc"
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
        if idx != self.active_index {
            #[cfg(target_os = "linux")]
            {
                self.live = None;
            }
            self.streaming = false;
            self.active_index = idx;
        }
        Ok(&self.profile.cameras[idx])
    }

    fn start_stream(&mut self, width: u32, height: u32) -> Result<(), BackendError> {
        let cam = self
            .active_camera()
            .cloned()
            .ok_or(BackendError::CameraNotFound(CameraRole::RearMain))?;
        let target_w = if width > 0 { width } else { cam.default_width };
        let target_h = if height > 0 {
            height
        } else {
            cam.default_height
        };
        let plan = self.plan_active_route(&MediaGraph::default(), target_w)?;
        self.last_plan = Some(plan);

        #[cfg(target_os = "linux")]
        {
            // Release any prior stream cleanly before resetting CAMSS links.
            self.live = None;
            let mut stream = LiveCamssStream::open(&self.profile, &cam, target_w, target_h)?;
            let _ = stream.apply_controls(&self.last_controls);
            self.live = Some(stream);
            self.streaming = true;
            Ok(())
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = target_h;
            Err(BackendError::Unsupported(
                "V4L2 media-controller streaming requires Linux",
            ))
        }
    }

    fn start_stream_for_intent(
        &mut self,
        intent: StreamIntent,
    ) -> Result<StreamFormat, BackendError> {
        let cam = self
            .active_camera()
            .cloned()
            .ok_or(BackendError::CameraNotFound(CameraRole::RearMain))?;
        let (pref_w, _pref_h, _pref_fps) = cam.preferred_mode_for_intent(intent);
        let plan = self.plan_active_route(&MediaGraph::default(), pref_w)?;
        self.last_plan = Some(plan);

        #[cfg(target_os = "linux")]
        {
            self.live = None;
            let mut stream = LiveCamssStream::open_for_intent(&self.profile, &cam, intent)?;
            let fmt = stream.active_format();
            let _ = stream.apply_controls(&self.last_controls);
            self.live = Some(stream);
            self.streaming = true;
            Ok(fmt)
        }
        #[cfg(not(target_os = "linux"))]
        {
            Err(BackendError::Unsupported(
                "V4L2 media-controller streaming requires Linux",
            ))
        }
    }

    fn stop_stream(&mut self) -> Result<(), BackendError> {
        #[cfg(target_os = "linux")]
        {
            self.live = None;
        }
        self.streaming = false;
        self.turn_off_torch();
        Ok(())
    }

    fn focus_range(&self) -> Option<(u32, u32)> {
        #[cfg(target_os = "linux")]
        if let Some(stream) = &self.live {
            return stream.vcm_range();
        }
        None
    }

    fn apply_controls(&mut self, controls: &CaptureControls) -> Result<(), BackendError> {
        self.last_controls = controls.clone();
        let is_micro = self
            .active_camera()
            .is_some_and(|c| c.role == CameraRole::RearMicroscope);
        if let Some(flash) = &mut self.flash {
            let _ =
                flash.set_mode_for_microscope(controls.flash_mode, controls.torch_ratio, is_micro);
        }
        #[cfg(target_os = "linux")]
        if let Some(stream) = &mut self.live {
            stream.apply_controls(controls)?;
        }
        Ok(())
    }

    fn next_frame(&mut self) -> Result<RawFrame, BackendError> {
        if !self.streaming {
            return Err(BackendError::NotStreaming);
        }
        #[cfg(target_os = "linux")]
        {
            if let Some(stream) = &mut self.live {
                return stream.next_frame();
            }
        }
        Err(BackendError::Unsupported(
            "live V4L2 DQBUF loop requires connected CAMSS hardware",
        ))
    }

    fn next_frame_with_sink(
        &mut self,
        write_raw: &mut dyn FnMut(&[u8]) -> bool,
    ) -> Result<(RawFrame, bool), BackendError> {
        if !self.streaming {
            return Err(BackendError::NotStreaming);
        }
        #[cfg(target_os = "linux")]
        {
            if let Some(stream) = &mut self.live {
                return stream.next_frame_with_sink(write_raw);
            }
        }
        let _ = write_raw;
        Err(BackendError::Unsupported(
            "live V4L2 DQBUF loop requires connected CAMSS hardware",
        ))
    }

    #[cfg(unix)]
    fn next_frame_with_dmabuf(
        &mut self,
        bind_dmabuf: &mut dyn FnMut(
            usize,
            std::os::fd::RawFd,
            usize,
            &[u8],
        ) -> crate::DmabufBindOutcome,
    ) -> Result<Option<(RawFrame, crate::DmabufBindOutcome)>, BackendError> {
        if !self.streaming {
            return Err(BackendError::NotStreaming);
        }
        #[cfg(target_os = "linux")]
        {
            if let Some(stream) = &mut self.live {
                return stream.next_frame_with_dmabuf(bind_dmabuf);
            }
        }
        let _ = bind_dmabuf;
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sm8450_route_planner_resets_all_mutable_links_and_matches_bayer_fourcc() {
        let toml_text = include_str!("../../../configs/profiles/realme-gt2-pro-ferrari.toml");
        let profile = DeviceProfile::from_toml_str(toml_text).unwrap();

        // Simulate stale active links left on CSID0 and CSID_LITE3 plus an immutable link.
        let graph = MediaGraph {
            links: vec![
                MediaLink {
                    id: 10,
                    source_entity: "msm_csiphy1".into(),
                    source_pad: 1,
                    sink_entity: "msm_csid0".into(),
                    sink_pad: 0,
                    flags: MEDIA_LNK_FL_ENABLED,
                },
                MediaLink {
                    id: 11,
                    source_entity: "msm_csiphy4".into(),
                    source_pad: 1,
                    sink_entity: "msm_csid3".into(),
                    sink_pad: 0,
                    flags: MEDIA_LNK_FL_ENABLED,
                },
                MediaLink {
                    id: 12,
                    source_entity: "imx766".into(),
                    source_pad: 0,
                    sink_entity: "msm_csiphy1".into(),
                    sink_pad: 0,
                    flags: MEDIA_LNK_FL_ENABLED | MEDIA_LNK_FL_IMMUTABLE,
                },
            ],
        };

        let mut backend = V4l2McBackend::new(profile);
        backend.select_camera(CameraRole::RearUltrawide).unwrap();
        let uw_plan = backend.plan_active_route(&graph, 4080).unwrap();
        assert_eq!(uw_plan.route.disable_links, vec![10, 11]);
        assert_eq!(uw_plan.route.v4l2_fourcc, *b"pgAA"); // S5KJN1 GRBG10P
        assert_eq!(uw_plan.route.bytesperline, 5104);
        assert_eq!(uw_plan.route.format_pads.len(), 7);
        assert!(!uw_plan.hold_vcm_fd_open);

        backend.select_camera(CameraRole::RearMain).unwrap();
        let main_plan = backend.plan_active_route(&graph, 4096).unwrap();
        assert_eq!(main_plan.route.v4l2_fourcc, *b"pRAA"); // IMX766 RGGB10P
        assert_eq!(main_plan.vcm_entity.as_deref(), Some("ak7375"));
        assert!(main_plan.hold_vcm_fd_open);
        assert_eq!(backend.analogue_gain_code(2.0).unwrap(), 512);
    }
}
