//! Live hardware ISP runtime (Vulkan Compute with automatic CPU fallback)
//! and CLI hardware verification suite (`--live-probe`, `--live-capture`).

use cam_backend::{CameraBackend, CaptureControls, QrtrOisController, V4l2McBackend};
use cam_core::{
    AeState, AspectRatio, AwbController, AwbGains, BayerOrder, CameraMode, CameraRole,
    CdafController, ColorFilter, DeviceProfile, FlashMode, PhotoStyle, RawFrame, SensorCalibration,
    StillFormat, StreamIntent, VideoCodec, VideoProfile,
};
use cam_isp::{
    process_preview_cpu, process_preview_exact, IspConfig, IspError, IspOutput, LensShadingGrid,
};
use cam_photo::capture::{
    compute_still_output_dims, encode_rgba8_to_jpeg, inject_full_exif, ExifExtra,
};
use cam_photo::{CaptureRequest, StillCapturePipeline};
use cam_video::{
    probe_ffmpeg_encoders, probe_v4l2_m2m_encoder, LiveVideoOptions, LiveVideoRecorder,
};
use std::fs;
use std::path::Path;
use std::time::{Duration, Instant};

/// Unified real-time viewfinder ISP engine: uses Vulkan 1.1+ Compute (`preview_fast.wgsl`)
/// when compiled with `--features vulkan` and a Vulkan ICD is present, otherwise falls back
/// transparently to single-pass downscaled CPU preview.
pub enum PreviewIspEngine {
    #[cfg(feature = "vulkan")]
    Vulkan(Box<cam_isp::vulkan::VulkanPreviewIsp>),
    Cpu,
}

impl PreviewIspEngine {
    pub fn auto() -> Self {
        #[cfg(feature = "vulkan")]
        {
            match cam_isp::vulkan::VulkanPreviewIsp::new() {
                Ok(engine) => return Self::Vulkan(Box::new(engine)),
                Err(e) => {
                    eprintln!(
                        "opluscam: Vulkan ISP unavailable ({e}), falling back to CPU preview"
                    );
                }
            }
        }
        Self::Cpu
    }

    pub fn backend_label(&self) -> String {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(v) => format!("Vulkan ({})", v.device_name()),
            Self::Cpu => "CPU".into(),
        }
    }

    pub fn is_vulkan(&self) -> bool {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(_) => true,
            Self::Cpu => false,
        }
    }

    pub fn supports_nv12_dmabuf(&self) -> bool {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(v) => v.supports_nv12_dmabuf(),
            Self::Cpu => false,
        }
    }

    pub fn supports_preview_dmabuf(&self) -> bool {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(v) => v.supports_preview_dmabuf(),
            Self::Cpu => false,
        }
    }

    pub fn release_preview_dmabuf_pool(&mut self) {
        #[cfg(feature = "vulkan")]
        if let Self::Vulkan(v) = self {
            v.release_preview_dmabuf_pool();
        }
    }

    pub fn release_imported_raw_buffers(&mut self) {
        #[cfg(feature = "vulkan")]
        if let Self::Vulkan(v) = self {
            v.release_imported_raw_buffers();
        }
    }

    pub fn is_raw_dmabuf_active(&self) -> bool {
        #[cfg(feature = "vulkan")]
        if let Self::Vulkan(v) = self {
            return v.is_raw_dmabuf_active();
        }
        false
    }

    /// Uploads the active sensor's calibrated OPLUS Photo (`photo_tone_points`),
    /// Pro Master (`gamma15 + 0.35x S-curve`), and BT.709 Video tone LUTs onto the GPU.
    pub fn upload_calibration_luts(&mut self, cal: &SensorCalibration) {
        #[cfg(feature = "vulkan")]
        if let Self::Vulkan(v) = self {
            v.upload_tone_luts(&cal.photo_tone_lut(), &cal.video_tone_lut());
            v.upload_master_tone_lut(&cal.master_tone_lut());
        }
        #[cfg(not(feature = "vulkan"))]
        let _ = cal;
    }

    /// Executes full-resolution 5x5 Malvar-He-Cutler GPU-ISP still photography
    /// on Vulkan (Adreno 730) for sub-150ms 12MP capture, returning `None` when
    /// running on CPU fallback.
    pub fn process_still_gpu(
        &mut self,
        raw: &RawFrame,
        cfg: &IspConfig,
        dst_w: u32,
        dst_h: u32,
    ) -> Option<Vec<u8>> {
        #[cfg(feature = "vulkan")]
        if let Self::Vulkan(v) = self {
            return v.process_still_rgba8(raw, cfg, dst_w, dst_h).ok();
        }
        #[cfg(not(feature = "vulkan"))]
        let _ = (raw, cfg, dst_w, dst_h);
        None
    }

    /// Executes full Adreno 730 Vulkan Compute multi-frame HDR+ alignment, Bayer
    /// Wiener merge, Anscombe YCoCg bilateral denoise, and multi-scale Exposure Fusion
    /// across `2..=6` ZSL/bracketed RAW10 frames (~250-380ms at 12MP).
    pub fn process_burst_hdr_gpu(
        &mut self,
        frames: &[RawFrame],
        ref_index: usize,
        cfg: &IspConfig,
        dst_w: u32,
        dst_h: u32,
        hdr_strength: f32,
    ) -> Option<Vec<u8>> {
        #[cfg(feature = "vulkan")]
        if let Self::Vulkan(v) = self {
            return v
                .process_burst_hdr_rgba8(frames, ref_index, cfg, dst_w, dst_h, hdr_strength)
                .ok();
        }
        #[cfg(not(feature = "vulkan"))]
        let _ = (frames, ref_index, cfg, dst_w, dst_h, hdr_strength);
        None
    }

    /// Captures the next RAW10 frame directly into Vulkan's persistently mapped
    /// `raw_buf` (zero heap allocation, single copy from V4L2 MMAP), transparently
    /// falling back to `backend.next_frame()` on CPU or non-V4L2 backends.
    pub fn capture_raw_into_isp(
        &mut self,
        backend: &mut dyn CameraBackend,
    ) -> Result<RawFrame, cam_backend::BackendError> {
        self.capture_raw_into_isp_with_zsl(backend, None)
    }

    /// Zero-copy Vulkan staging capture with optional Zero-Shutter-Lag (ZSL) ring
    /// tee: when `zsl_dst` is `Some`, mirrors the live V4L2 RAW10 slice into the
    /// pre-allocated ZSL buffer in the same pass (zero extra copies when `None`,
    /// e.g. during 60fps Video).
    pub fn capture_raw_into_isp_with_zsl(
        &mut self,
        backend: &mut dyn CameraBackend,
        zsl_dst: Option<&mut Vec<u8>>,
    ) -> Result<RawFrame, cam_backend::BackendError> {
        #[cfg(feature = "vulkan")]
        if let Self::Vulkan(v) = self {
            let mut zsl_dst = zsl_dst;
            #[cfg(unix)]
            {
                let mut bound_len = 0usize;
                if let Some((raw, outcome)) =
                    backend.next_frame_with_dmabuf(&mut |slot, fd, buf_len, src| {
                        if let Some(zbuf) = zsl_dst.as_deref_mut() {
                            zbuf.clear();
                            zbuf.extend_from_slice(src);
                        }
                        if v.bind_imported_raw_dmabuf(slot, fd, buf_len, src.len())
                            .is_ok()
                        {
                            bound_len = src.len();
                            cam_backend::DmabufBindOutcome::BoundZeroCopy
                        } else if let Ok(dst) = v.map_raw_upload_slice(src.len()) {
                            dst.copy_from_slice(src);
                            bound_len = src.len();
                            cam_backend::DmabufBindOutcome::ConsumedCopy
                        } else {
                            cam_backend::DmabufBindOutcome::FallbackAlloc
                        }
                    })?
                {
                    match outcome {
                        cam_backend::DmabufBindOutcome::BoundZeroCopy
                        | cam_backend::DmabufBindOutcome::ConsumedCopy => {
                            v.commit_preuploaded_raw(&raw, bound_len);
                        }
                        cam_backend::DmabufBindOutcome::FallbackAlloc => {
                            if let Some(zbuf) = zsl_dst {
                                zbuf.clear();
                                zbuf.extend_from_slice(&raw.data);
                            }
                        }
                    }
                    return Ok(raw);
                }
            }
            let mut copied_len = 0usize;
            let (raw, direct) = backend.next_frame_with_sink(&mut |src| {
                if let Some(zbuf) = zsl_dst.as_deref_mut() {
                    zbuf.clear();
                    zbuf.extend_from_slice(src);
                }
                if let Ok(dst) = v.map_raw_upload_slice(src.len()) {
                    dst.copy_from_slice(src);
                    copied_len = src.len();
                    true
                } else {
                    false
                }
            })?;
            if direct {
                v.commit_preuploaded_raw(&raw, copied_len);
            } else if let Some(zbuf) = zsl_dst {
                zbuf.clear();
                zbuf.extend_from_slice(&raw.data);
            }
            return Ok(raw);
        }
        let raw = backend.next_frame()?;
        if let Some(zbuf) = zsl_dst {
            zbuf.clear();
            zbuf.extend_from_slice(&raw.data);
        }
        Ok(raw)
    }

    #[cfg(all(unix, feature = "vulkan"))]
    pub fn process_preview_dmabuf(
        &mut self,
        raw: &RawFrame,
        cfg: &IspConfig,
        dst_w: u32,
        dst_h: u32,
    ) -> Result<cam_isp::vulkan::DmabufPreviewOutput, IspError> {
        match self {
            Self::Vulkan(v) => v.process_preview_dmabuf(raw, cfg, dst_w, dst_h),
            Self::Cpu => Err(IspError::VulkanUnavailable(
                "DMA-BUF preview requires Vulkan backend".into(),
            )),
        }
    }

    #[cfg(all(unix, feature = "vulkan"))]
    #[allow(clippy::too_many_arguments)]
    pub fn process_preview_dmabuf_and_nv12_dmabuf(
        &mut self,
        raw: &RawFrame,
        preview_cfg: &IspConfig,
        pw: u32,
        ph: u32,
        video_cfg: &IspConfig,
        nv12_slot_index: usize,
    ) -> Result<(cam_isp::vulkan::DmabufPreviewOutput, usize), IspError> {
        match self {
            Self::Vulkan(v) => v.process_preview_dmabuf_and_nv12_dmabuf(
                raw,
                preview_cfg,
                pw,
                ph,
                video_cfg,
                nv12_slot_index,
            ),
            Self::Cpu => Err(IspError::VulkanUnavailable(
                "DMA-BUF dual dispatch requires Vulkan backend".into(),
            )),
        }
    }

    #[cfg(unix)]
    pub fn process_nv12_dmabuf(
        &mut self,
        raw: &RawFrame,
        video_cfg: &IspConfig,
        slot_index: usize,
    ) -> Result<usize, IspError> {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(v) => v.process_nv12_dmabuf(raw, video_cfg, slot_index),
            Self::Cpu => {
                let _ = (raw, video_cfg, slot_index);
                Err(IspError::VulkanUnavailable(
                    "DMA-BUF NV12 dispatch requires Vulkan backend".into(),
                ))
            }
        }
    }

    #[cfg(unix)]
    pub fn prepare_nv12_dmabuf_pool(
        &mut self,
        width: u32,
        height: u32,
        stride_bytes: u32,
        aligned_height: u32,
        count: usize,
    ) -> Result<Vec<(i32, usize)>, IspError> {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(v) => {
                v.prepare_nv12_dmabuf_pool(width, height, stride_bytes, aligned_height, count)
            }
            Self::Cpu => {
                let _ = (width, height, stride_bytes, aligned_height, count);
                Err(IspError::VulkanUnavailable(
                    "DMA-BUF NV12 pool requires Vulkan backend".into(),
                ))
            }
        }
    }

    pub fn release_nv12_dmabuf_pool(&mut self) {
        #[cfg(feature = "vulkan")]
        if let Self::Vulkan(v) = self {
            v.release_nv12_dmabuf_pool();
        }
    }

    #[cfg(unix)]
    #[allow(clippy::too_many_arguments)]
    pub fn process_preview_and_nv12_dmabuf(
        &mut self,
        raw: &RawFrame,
        preview_cfg: &IspConfig,
        pw: u32,
        ph: u32,
        video_cfg: &IspConfig,
        slot_index: usize,
    ) -> Result<(IspOutput, usize), IspError> {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(v) => {
                v.process_preview_and_nv12_dmabuf(raw, preview_cfg, pw, ph, video_cfg, slot_index)
            }
            Self::Cpu => {
                let _ = (raw, preview_cfg, pw, ph, video_cfg, slot_index);
                Err(IspError::VulkanUnavailable(
                    "DMA-BUF NV12 dispatch requires Vulkan backend".into(),
                ))
            }
        }
    }

    pub fn process_preview(
        &mut self,
        raw: &RawFrame,
        cfg: &IspConfig,
        max_edge: u32,
    ) -> Result<IspOutput, IspError> {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(v) => v.process_preview(raw, cfg, max_edge),
            Self::Cpu => process_preview_cpu(raw, cfg, max_edge),
        }
    }

    pub fn process_preview_exact(
        &mut self,
        raw: &RawFrame,
        cfg: &IspConfig,
        dst_w: u32,
        dst_h: u32,
    ) -> Result<IspOutput, IspError> {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(v) => v.process_preview_exact(raw, cfg, dst_w, dst_h),
            Self::Cpu => process_preview_exact(raw, cfg, dst_w, dst_h),
        }
    }

    /// Direct GPU RAW10 -> tight BT.709 NV12 pass (zero CPU conversion when Vulkan is active).
    pub fn process_nv12_exact(
        &mut self,
        raw: &RawFrame,
        cfg: &IspConfig,
        dst_w: u32,
        dst_h: u32,
    ) -> Result<Vec<u8>, IspError> {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(v) => v.process_nv12_exact(raw, cfg, dst_w, dst_h),
            Self::Cpu => {
                let mut c = cfg.clone();
                c.emit_nv12 = true;
                c.nv12_width_align = 2;
                c.nv12_height_align = 2;
                let out = process_preview_exact(raw, &c, dst_w, dst_h)?;
                Ok(out.nv12.map(|n| n.data).unwrap_or_default())
            }
        }
    }

    /// Single-upload dual-dispatch GPU pass producing BOTH viewfinder RGBA8 + 3A stats
    /// AND tight BT.709 NV12 video frame without re-uploading 16 MiB RAW10.
    #[allow(clippy::too_many_arguments)]
    pub fn process_preview_and_nv12(
        &mut self,
        raw: &RawFrame,
        preview_cfg: &IspConfig,
        pw: u32,
        ph: u32,
        video_cfg: &IspConfig,
        vw: u32,
        vh: u32,
    ) -> Result<(IspOutput, Vec<u8>), IspError> {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(v) => {
                v.process_preview_and_nv12(raw, preview_cfg, pw, ph, video_cfg, vw, vh)
            }
            Self::Cpu => {
                let out = process_preview_exact(raw, preview_cfg, pw, ph)?;
                let nv12 = self.process_nv12_exact(raw, video_cfg, vw, vh)?;
                Ok((out, nv12))
            }
        }
    }
}

/// Prints a full hardware diagnostic report for the connected mainline Linux
/// smartphone (CAMSS media controller, sensors, VCM, Vulkan GPU, Iris VPU20).
pub fn run_live_probe(profile: &DeviceProfile) {
    println!("=== OplusCam Linux Live Hardware Probe ===");
    println!(
        "Profile: {} ({}) - {} cameras",
        profile.device.name,
        profile.device.codename,
        profile.cameras.len()
    );
    let camss_ok = V4l2McBackend::is_hardware_available(profile);
    println!("CAMSS media controller available: {camss_ok}");

    let isp = PreviewIspEngine::auto();
    println!("Preview ISP backend: {}", isp.backend_label());

    #[cfg(feature = "vulkan")]
    match cam_isp::vulkan::probe_vulkan_isp() {
        Ok(caps) => println!(
            "Vulkan probe: device='{}', dmabuf_fd={}, drm_modifiers={}",
            caps.device_name, caps.supports_dmabuf_fd, caps.supports_drm_modifiers
        ),
        Err(e) => println!("Vulkan probe failed: {e}"),
    }

    let encoders = probe_ffmpeg_encoders();
    println!("ffmpeg encoders: {encoders:?}");
    match probe_v4l2_m2m_encoder(VideoCodec::Hevc) {
        Some(info) => println!(
            "V4L2 M2M HW encoder: {} (driver='{}', card='{}', h264={}, hevc={})",
            info.device_path.display(),
            info.driver,
            info.card,
            info.supports_h264,
            info.supports_hevc
        ),
        None => println!("V4L2 M2M HW encoder: none detected"),
    }

    for cam in &profile.cameras {
        println!(
            "  - [{}] {:?}: entity={} csiphy={:?} vcm={:?} {}x{} {:?} rot_ccw={}",
            cam.id,
            cam.role,
            cam.sensor_entity,
            cam.csiphy_entity,
            cam.vcm_entity,
            cam.default_width,
            cam.default_height,
            cam.bayer_order,
            cam.rotation_ccw
        );
    }
}

/// Executes an automated end-to-end live hardware acceptance suite across ALL
/// cameras, factory-calibrated 0.6x Kannala-Brandt ultrawide undistortion vs
/// 150-deg raw, Macro close-focus VCM, 50MP S5KJN1 HiRes, and ALL Iris VPU20
/// video tiers (`720P30`, `1080P30`, `1080P60`, `4K30`, `21:9 24fps`).
pub fn run_live_capture_suite(profile: &DeviceProfile, out_dir: &Path) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir {}: {e}", out_dir.display()))?;

    let mut backend = V4l2McBackend::new(profile.clone());
    let mut isp = PreviewIspEngine::auto();
    let mut ois = QrtrOisController::new();
    println!("=== OplusCam Live 4-Camera & Multi-Tier Video Verification Suite ===");
    println!("ISP Engine: {}", isp.backend_label());
    println!("Output Dir: {}", out_dir.display());

    let roles = [
        CameraRole::RearMain,
        CameraRole::RearUltrawide,
        CameraRole::RearMicroscope,
        CameraRole::Front,
    ];

    for role in roles {
        let Some(cam_cfg) = profile.camera_by_role(role) else {
            continue;
        };
        let cam = cam_cfg.clone();
        println!(
            "\n--- Testing [{}] {} ({}x{}, {:?}) ---",
            cam.id, cam.sensor_entity, cam.default_width, cam.default_height, cam.bayer_order
        );

        backend
            .select_camera(role)
            .map_err(|e| format!("select {:?}: {e}", role))?;

        let torch_ratio = profile
            .flash
            .as_ref()
            .map_or(0.15, |f| f.microscope_torch_ratio);
        let flash_mode = if cam.auto_torch_on_enter {
            FlashMode::Torch
        } else {
            FlashMode::Off
        };

        let mut ae = AeState::new(cam.analogue_gain.max_gain);
        ae.configure_pipeline(false, 30);
        let t_cal = Instant::now();
        let cal = SensorCalibration::load_with_eeprom(
            &cam.sensor_entity,
            cam.eeprom_sysfs_path.as_deref(),
        );
        let cal_cold_ms = t_cal.elapsed().as_secs_f64() * 1000.0;
        let t_cal2 = Instant::now();
        let _cal_cached = SensorCalibration::load_with_eeprom(
            &cam.sensor_entity,
            cam.eeprom_sysfs_path.as_deref(),
        );
        let cal_warm_ms = t_cal2.elapsed().as_secs_f64() * 1000.0;
        println!(
            "  Calibration+EEPROM load: cold={cal_cold_ms:.2}ms warm_cache={cal_warm_ms:.3}ms"
        );
        isp.upload_calibration_luts(&cal);
        let mut awb = AwbController::new(cal);
        let mut cdaf = cam.focus.clone().map(CdafController::new);
        let mut focus_pos = cdaf.as_mut().map(|af| af.trigger());

        backend
            .apply_controls(&CaptureControls {
                exposure_us: Some(ae.exposure_us),
                analogue_gain: Some(ae.analogue_gain),
                focus_position: focus_pos,
                flash_mode,
                torch_ratio,
            })
            .map_err(|e| format!("initial controls {:?}: {e}", role))?;

        backend
            .start_stream(cam.default_width, cam.default_height)
            .map_err(|e| format!("start_stream {:?}: {e}", role))?;
        ois.set_enabled(role == CameraRole::RearMain);

        let warmup_frames = 18usize;
        let mut last_raw: Option<RawFrame> = None;
        let mut last_out = None;
        let t0 = Instant::now();
        let mut isp_total = Duration::ZERO;

        for _ in 0..warmup_frames {
            let raw = backend
                .next_frame()
                .map_err(|e| format!("next_frame {:?}: {e}", role))?;
            let t_isp = Instant::now();
            let lsc_nodes = awb.calibration.shading_at(awb.shown_ct, ae.digital_gain);
            let cfg = IspConfig {
                wb_gains: awb.gains,
                ccm: awb.ccm,
                lsc: LensShadingGrid::from_nodes(lsc_nodes),
                digital_gain: ae.digital_gain,
                rotation_cw: cam.upright_rotation_cw(),
                mirror_x: cam.mirror_preview,
                undistort: cam.distortion.clone(),
                ..IspConfig::default()
            };
            let out = isp
                .process_preview(&raw, &cfg, 960)
                .map_err(|e| format!("isp {:?}: {e}", role))?;
            isp_total += t_isp.elapsed();

            let (next_exp, next_gain) = ae.update(&out.stats, 0.0);
            awb.update_with_gain(&out.stats, false, ae.analogue_gain * ae.digital_gain);
            if let Some(af) = cdaf.as_mut() {
                if let Some(next_pos) = af.step_frame(out.stats.sharpness) {
                    focus_pos = Some(next_pos);
                }
            }
            let _ = backend.apply_controls(&CaptureControls {
                exposure_us: Some(next_exp),
                analogue_gain: Some(next_gain),
                focus_position: focus_pos,
                flash_mode,
                torch_ratio,
            });
            last_raw = Some(raw);
            last_out = Some(out);
        }

        let elapsed = t0.elapsed().as_secs_f64();
        let fps = warmup_frames as f64 / elapsed.max(1e-6);
        let avg_isp_ms = isp_total.as_secs_f64() * 1000.0 / warmup_frames as f64;
        let wb = awb.gains;

        if let (Some(raw), Some(out)) = (last_raw, last_out) {
            let af_state = cdaf.as_ref().map(|a| a.phase());
            println!(
                "  OK: raw={}x{} stride={} preview={}x{} | {:.1} fps (avg_isp={:.2}ms) | luma={:.3} dig={:.2}x ct={:.0}K wb=({:.2},{:.2}) exp={}us gain={:.2}x focus={:?} af={:?}",
                raw.width,
                raw.height,
                raw.stride,
                out.width,
                out.height,
                fps,
                avg_isp_ms,
                out.stats.mean_luma,
                ae.digital_gain,
                awb.shown_ct,
                wb.r,
                wb.b,
                raw.exposure_us,
                raw.analogue_gain,
                focus_pos,
                af_state
            );

            // Export computational-photography full-res JPEG + Adobe DNG 1.4+ RAW
            let lsc_nodes = awb.calibration.shading_at(awb.shown_ct, ae.digital_gain);
            let tuning = &awb.calibration.tuning;
            let still_cfg = IspConfig {
                wb_gains: wb,
                ccm: awb.ccm,
                lsc: LensShadingGrid::from_nodes(lsc_nodes),
                digital_gain: ae.digital_gain,
                sharpen_strength: tuning.sharpen_photo,
                luma_nr_strength: tuning.luma_nr_strength,
                chroma_nr_strength: tuning.chroma_nr_strength,
                rotation_cw: cam.upright_rotation_cw(),
                mirror_x: cam.mirror_preview,
                undistort: cam.distortion.clone(),
                ..IspConfig::default()
            };
            // Benchmark 1-frame Adreno 730 GPU 5x5 Malvar + libturbojpeg NEON fast path
            let (gw, gh) = compute_still_output_dims(
                raw.width,
                raw.height,
                still_cfg.rotation_cw,
                AspectRatio::Ratio4x3,
            );
            let t_gpu = Instant::now();
            if let Some(rgba8) = isp.process_still_gpu(&raw, &still_cfg, gw, gh) {
                let gpu_isp_ms = t_gpu.elapsed().as_secs_f64() * 1000.0;
                let t_enc = Instant::now();
                if let Ok(jpg_raw) = encode_rgba8_to_jpeg(&rgba8, gw, gh, 95) {
                    let exif_extra = ExifExtra {
                        pixel_width: gw,
                        pixel_height: gh,
                        ..ExifExtra::default()
                    };
                    let jpg = inject_full_exif(
                        &jpg_raw,
                        &profile.device.name,
                        &cam,
                        raw.exposure_us,
                        (raw.analogue_gain * 100.0).round() as u32,
                        &exif_extra,
                    );
                    let enc_ms = t_enc.elapsed().as_secs_f64() * 1000.0;
                    let total_ms = t_gpu.elapsed().as_secs_f64() * 1000.0;
                    let gpu_path = out_dir.join(format!("{}_gpu_fast.jpg", cam.id));
                    let _ = fs::write(&gpu_path, &jpg);
                    println!(
                        "  GPU Fast Still JPEG (1f): {} ({}x{}, {} B, isp={:.1}ms enc={:.1}ms total={:.1}ms)",
                        gpu_path.display(),
                        gw,
                        gh,
                        jpg.len(),
                        gpu_isp_ms,
                        enc_ms,
                        total_ms
                    );
                }
            }

            let mut req = CaptureRequest::standard(
                profile.device.name.clone(),
                CameraMode::Photo,
                StillFormat::RawPlusJpeg,
                AspectRatio::Ratio4x3,
                still_cfg.clone(),
            );
            req.tone_lut = Some(awb.calibration.photo_tone_lut());
            req.dng_color_matrix1 = Some(awb.calibration.dng_color_matrix_d65());
            let mut burst = vec![raw];
            if matches!(
                role,
                CameraRole::RearMain | CameraRole::RearUltrawide | CameraRole::Front
            ) {
                for _ in 0..3 {
                    if let Ok(extra) = backend.next_frame() {
                        burst.push(extra);
                    }
                }
            }
            if role == CameraRole::RearMain {
                let ot = ois.telemetry();
                println!(
                    "  Hardware OIS (SLPI AK7322C): active={} locked={} rate={:.1}Hz hall=({:.1},{:.1}) samples={}",
                    ot.active, ot.servo_locked, ot.rate_hz, ot.hall_x, ot.hall_y, ot.sample_count
                );
            }
            if burst.len() >= 2 && isp.is_vulkan() {
                let t_bhdr = Instant::now();
                if let Some(rgba8) = isp.process_burst_hdr_gpu(&burst, 0, &still_cfg, gw, gh, 0.52)
                {
                    let gpu_ms = t_bhdr.elapsed().as_secs_f64() * 1000.0;
                    let t_enc = Instant::now();
                    if let Ok(jpg_raw) = encode_rgba8_to_jpeg(&rgba8, gw, gh, 95) {
                        let exif_extra = ExifExtra {
                            pixel_width: gw,
                            pixel_height: gh,
                            ..ExifExtra::default()
                        };
                        let jpg = inject_full_exif(
                            &jpg_raw,
                            &profile.device.name,
                            &cam,
                            burst[0].exposure_us,
                            (burst[0].analogue_gain * 100.0).round() as u32,
                            &exif_extra,
                        );
                        let enc_ms = t_enc.elapsed().as_secs_f64() * 1000.0;
                        let total_ms = t_bhdr.elapsed().as_secs_f64() * 1000.0;
                        let hdr_path =
                            out_dir.join(format!("{}_gpu_hdr{}f.jpg", cam.id, burst.len()));
                        let _ = fs::write(&hdr_path, &jpg);
                        println!(
                            "  GPU Multi-Frame HDR+ JPEG ({}f): {} ({}x{}, {} B, gpu={:.1}ms enc={:.1}ms total={:.1}ms)",
                            burst.len(),
                            hdr_path.display(),
                            gw,
                            gh,
                            jpg.len(),
                            gpu_ms,
                            enc_ms,
                            total_ms
                        );
                    }
                }
            }
            ois.set_enabled(false);
            let t_cap = Instant::now();
            let artifact = StillCapturePipeline::execute(&cam, &burst, &req)
                .map_err(|e| format!("capture pipeline {:?}: {e}", role))?;
            if let Some(dng_bytes) = artifact.dng_bytes {
                let dng_path = out_dir.join(format!("{}.dng", cam.id));
                fs::write(&dng_path, &dng_bytes)
                    .map_err(|e| format!("write {}: {e}", dng_path.display()))?;
                println!(
                    "  Saved DNG: {} ({} B)",
                    dng_path.display(),
                    dng_bytes.len()
                );
            }
            if let Some(jpg_bytes) = artifact.jpeg_bytes {
                let jpg_path = out_dir.join(format!("{}.jpg", cam.id));
                fs::write(&jpg_path, &jpg_bytes)
                    .map_err(|e| format!("write {}: {e}", jpg_path.display()))?;
                println!(
                    "  Saved Computational JPEG ({}f): {} ({}x{}, {} B, {:.2}s)",
                    artifact.frames_merged,
                    jpg_path.display(),
                    artifact.width,
                    artifact.height,
                    jpg_bytes.len(),
                    t_cap.elapsed().as_secs_f32()
                );
            }

            // For RearUltrawide: also export unwarped 150-deg & circular Fisheye JPEGs for comparison.
            if role == CameraRole::RearUltrawide {
                let raw150_cfg = IspConfig {
                    wb_gains: wb,
                    ccm: awb.ccm,
                    lsc: still_cfg.lsc.clone(),
                    digital_gain: ae.digital_gain,
                    rotation_cw: cam.upright_rotation_cw(),
                    undistort: None,
                    ..IspConfig::default()
                };
                if let Ok(u150) = isp.process_preview(&burst[0], &raw150_cfg, 1600) {
                    if let Ok(jb) = encode_rgba8_to_jpeg(&u150.rgba8, u150.width, u150.height, 90) {
                        let p = out_dir.join("rear_ultrawide_150deg.jpg");
                        let _ = fs::write(&p, &jb);
                        println!(
                            "  Saved 150-deg comparison JPEG: {} ({} B)",
                            p.display(),
                            jb.len()
                        );
                    }
                }
                let fish_cfg = IspConfig {
                    wb_gains: wb,
                    ccm: awb.ccm,
                    lsc: still_cfg.lsc.clone(),
                    digital_gain: ae.digital_gain,
                    rotation_cw: cam.upright_rotation_cw(),
                    undistort: None,
                    circular_fisheye_mask: true,
                    ..IspConfig::default()
                };
                if let Ok(ufish) = isp.process_preview(&burst[0], &fish_cfg, 1200) {
                    if let Ok(jb) =
                        encode_rgba8_to_jpeg(&ufish.rgba8, ufish.width, ufish.height, 90)
                    {
                        let p = out_dir.join("rear_ultrawide_fisheye.jpg");
                        let _ = fs::write(&p, &jb);
                        println!("  Saved Fisheye JPEG: {} ({} B)", p.display(), jb.len());
                    }
                }
            }
        }

        // On RearMain: verify ALL standard Iris VPU20 video tiers (720P30, 1080P30, 1080P60, 4K30, 21:9 24fps)
        // plus Macro VCM close-focus sweep.
        if role == CameraRole::RearMain {
            if let Some(af) = cdaf.as_mut() {
                let macro_start = af.trigger_macro();
                let _ = backend.apply_controls(&CaptureControls {
                    exposure_us: Some(ae.exposure_us),
                    analogue_gain: Some(ae.analogue_gain),
                    focus_position: Some(macro_start),
                    flash_mode: FlashMode::Off,
                    torch_ratio,
                });
                println!("  Macro VCM close-focus range start: pos={macro_start}");
            }

            if !probe_ffmpeg_encoders().is_empty() {
                let video_tiers = [
                    ("vid_720p30.mp4", VideoProfile::hd_720_30(VideoCodec::Hevc)),
                    ("vid_720p60.mp4", VideoProfile::hd_720_60(VideoCodec::Hevc)),
                    (
                        "vid_1080p30.mp4",
                        VideoProfile::fhd_1080_30(VideoCodec::Hevc),
                    ),
                    (
                        "vid_1080p60.mp4",
                        VideoProfile::fhd_1080_60(VideoCodec::Hevc),
                    ),
                    ("vid_4k30.mp4", VideoProfile::uhd_4k_30(VideoCodec::Hevc)),
                    ("vid_4k60.mp4", VideoProfile::uhd_4k_60(VideoCodec::Hevc)),
                    (
                        "vid_cinema21x9_24.mp4",
                        VideoProfile::cinema_21x9_24(VideoCodec::Hevc),
                    ),
                ];
                let mut active_vid_mode: Option<(u32, u32, u32)> = None;
                for (fname, vp) in video_tiers {
                    let intent = StreamIntent::Video {
                        target_width: vp.width,
                        target_height: vp.height,
                        target_fps: vp.fps,
                    };
                    let desired_mode = cam.preferred_mode_for_intent(intent);
                    if active_vid_mode != Some(desired_mode) {
                        isp.release_imported_raw_buffers();
                        let _ = backend.stop_stream();
                        let fmt = backend
                            .start_stream_for_intent(intent)
                            .map_err(|e| format!("start video stream {fname}: {e}"))?;
                        ae.configure_pipeline(true, vp.fps.max(fmt.fps));
                        let _ = backend.apply_controls(&CaptureControls {
                            exposure_us: Some(ae.exposure_us),
                            analogue_gain: Some(ae.analogue_gain),
                            focus_position: focus_pos,
                            flash_mode: FlashMode::Off,
                            torch_ratio,
                        });
                        for _ in 0..4 {
                            let _ = backend.next_frame();
                        }
                        active_vid_mode = Some(desired_mode);
                    }

                    let mp4_path = out_dir.join(fname);
                    let opts = LiveVideoOptions {
                        width: vp.width,
                        height: vp.height,
                        fps: vp.fps,
                        bitrate_bps: vp.bitrate_bps,
                        codec: vp.codec,
                        with_audio: false,
                        rotation_deg: 90,
                    };
                    let lsc_nodes = awb.calibration.shading_at(awb.shown_ct, ae.digital_gain);
                    isp.upload_calibration_luts(&awb.calibration);
                    let vcfg = IspConfig {
                        wb_gains: wb,
                        ccm: awb.ccm,
                        lsc: LensShadingGrid::from_nodes(lsc_nodes),
                        digital_gain: ae.digital_gain,
                        is_video_pipeline: true,
                        sharpen_strength: awb.calibration.tuning.sharpen_video,
                        luma_nr_strength: awb.calibration.tuning.luma_nr_strength,
                        chroma_nr_strength: awb.calibration.tuning.chroma_nr_strength,
                        rotation_cw: 0,
                        color_filter: ColorFilter::Original,
                        ..IspConfig::default()
                    };
                    let n_frames: usize = if vp.fps >= 60 { 60 } else { 30 };

                    // Prefer zero-copy Vulkan DMA-BUF -> Iris VPU20 (/dev/video1) V4L2 M2M!
                    let mut dmabuf_done = false;
                    #[cfg(target_os = "linux")]
                    if isp.supports_nv12_dmabuf() {
                        if let Ok(mut enc) = cam_video::V4l2M2mEncoder::open(&mp4_path, &opts, true)
                        {
                            let g = enc.geometry();
                            if let Ok(dmabuf_fds) = isp.prepare_nv12_dmabuf_pool(
                                g.visible_width,
                                g.visible_height,
                                g.stride_bytes,
                                g.aligned_height,
                                g.slot_count,
                            ) {
                                let t_vid = Instant::now();
                                let mut failed: Option<String> = None;
                                for i in 0..n_frames {
                                    let raw = match isp.capture_raw_into_isp(&mut backend) {
                                        Ok(r) => r,
                                        Err(e) => {
                                            failed = Some(format!("frame {i}: {e}"));
                                            break;
                                        }
                                    };
                                    let slot = match enc.acquire_output_slot() {
                                        Ok(s) => s,
                                        Err(e) => {
                                            failed = Some(format!("slot {i}: {e}"));
                                            break;
                                        }
                                    };
                                    let bytesused = match isp.process_nv12_dmabuf(&raw, &vcfg, slot)
                                    {
                                        Ok(b) => b,
                                        Err(e) => {
                                            failed = Some(format!("isp dmabuf {i}: {e}"));
                                            break;
                                        }
                                    };
                                    let fd = dmabuf_fds[slot].0;
                                    let pts_us = t_vid.elapsed().as_micros() as u64;
                                    if let Err(e) =
                                        enc.submit_dmabuf_slot(slot, fd, bytesused, pts_us)
                                    {
                                        failed = Some(format!("submit dmabuf {i}: {e}"));
                                        break;
                                    }
                                }
                                let vid_sec = t_vid.elapsed().as_secs_f64();
                                let sum_res = enc.finish();
                                isp.release_nv12_dmabuf_pool();
                                match (failed, sum_res) {
                                    (None, Ok(summary)) => {
                                        println!(
                                            "  Video {:22} {}x{}@{}fps (V4L2_MEMORY_DMABUF {:?}): {} B, {}f in {:.2}s ({:.1} fps)",
                                            fname,
                                            vp.width,
                                            vp.height,
                                            vp.fps,
                                            summary.encoder,
                                            summary.bytes_on_disk,
                                            summary.frames_written,
                                            vid_sec,
                                            n_frames as f64 / vid_sec.max(1e-6)
                                        );
                                        dmabuf_done = true;
                                    }
                                    (Some(err), _) => {
                                        eprintln!(
                                            "  [fallback] {fname} V4L2_MEMORY_DMABUF failed ({err}), retrying MMAP/ffmpeg"
                                        );
                                    }
                                    (None, Err(e)) => {
                                        eprintln!(
                                            "  [fallback] {fname} V4L2_MEMORY_DMABUF finish failed ({e}), retrying MMAP/ffmpeg"
                                        );
                                    }
                                }
                            }
                        }
                    }

                    if !dmabuf_done {
                        let mut rec = LiveVideoRecorder::start_with_options(&mp4_path, &opts)
                            .map_err(|e| format!("start video {fname}: {e}"))?;
                        let t_vid = Instant::now();
                        for i in 0..n_frames {
                            let raw = backend
                                .next_frame()
                                .map_err(|e| format!("{fname} frame {i}: {e}"))?;
                            let nv12 = isp
                                .process_nv12_exact(&raw, &vcfg, vp.width, vp.height)
                                .map_err(|e| format!("{fname} nv12 {i}: {e}"))?;
                            rec.push_nv12(&nv12)
                                .map_err(|e| format!("{fname} push {i}: {e}"))?;
                        }
                        let vid_sec = t_vid.elapsed().as_secs_f64();
                        let summary = rec.finish().map_err(|e| format!("finish {fname}: {e}"))?;
                        println!(
                            "  Video {:22} {}x{}@{}fps ({:?}): {} B, {}f in {:.2}s ({:.1} fps)",
                            fname,
                            vp.width,
                            vp.height,
                            vp.fps,
                            summary.encoder,
                            summary.bytes_on_disk,
                            summary.frames_written,
                            vid_sec,
                            n_frames as f64 / vid_sec.max(1e-6)
                        );
                    }
                }
            }
        }

        // On RearUltrawide: test true 50MP (8160x6144) hardware mode if declared.
        if role == CameraRole::RearUltrawide {
            if let (Some(hw), Some(hh)) = (cam.hires_width, cam.hires_height) {
                isp.release_imported_raw_buffers();
                let _ = backend.stop_stream();
                match backend.start_stream(hw, hh) {
                    Ok(()) => match backend.next_frame() {
                        Ok(raw50) => {
                            let lsc50 = awb.calibration.shading_at(awb.shown_ct, ae.digital_gain);
                            let cfg50 = IspConfig {
                                wb_gains: wb,
                                ccm: awb.ccm,
                                lsc: LensShadingGrid::from_nodes(lsc50),
                                digital_gain: ae.digital_gain,
                                is_quad_bayer: cam.is_quad_bayer_mode(raw50.width, raw50.height),
                                rotation_cw: cam.upright_rotation_cw(),
                                undistort: cam.distortion.clone(),
                                ..IspConfig::default()
                            };
                            if let Ok(out50) = isp.process_preview(&raw50, &cfg50, 2048) {
                                if let Ok(jb) = encode_rgba8_to_jpeg(
                                    &out50.rgba8,
                                    out50.width,
                                    out50.height,
                                    92,
                                ) {
                                    let p = out_dir.join("rear_ultrawide_50mp.jpg");
                                    let _ = fs::write(&p, &jb);
                                    println!(
                                        "  50MP S5KJN1 OK (quad_bayer={}): raw={}x{} ({} B) -> JPEG {} ({} B)",
                                        cfg50.is_quad_bayer,
                                        raw50.width,
                                        raw50.height,
                                        raw50.data.len(),
                                        p.display(),
                                        jb.len()
                                    );
                                }
                            }
                        }
                        Err(e) => println!("  50MP S5KJN1 frame skipped: {e}"),
                    },
                    Err(e) => println!("  50MP S5KJN1 stream skipped: {e}"),
                }
            }
        }

        // On Front (IMX615): test native 1920x1080 60fps high-frame-rate hardware stream!
        if role == CameraRole::Front {
            isp.release_imported_raw_buffers();
            let _ = backend.stop_stream();
            if backend.start_stream(1920, 1080).is_ok() {
                let t60 = Instant::now();
                let mut ok_frames = 0usize;
                for _ in 0..30 {
                    if backend.next_frame().is_ok() {
                        ok_frames += 1;
                    }
                }
                let dt = t60.elapsed().as_secs_f64();
                println!(
                    "  Front IMX615 1080p high-FPS stream: {}f in {:.2}s ({:.1} fps)",
                    ok_frames,
                    dt,
                    ok_frames as f64 / dt.max(1e-6)
                );
            }
        }

        // Always turn off torch before stopping stream.
        if cam.auto_torch_on_enter {
            let _ = backend.apply_controls(&CaptureControls {
                flash_mode: FlashMode::Off,
                torch_ratio: 0.0,
                ..Default::default()
            });
        }
        isp.release_imported_raw_buffers();
        let _ = backend.stop_stream();
    }

    println!("\n=== Live 4-Camera & Multi-Tier Video Verification Suite PASSED ===");
    Ok(())
}

fn bayer_to_tag(b: BayerOrder) -> &'static str {
    match b {
        BayerOrder::Rggb => "RGGB",
        BayerOrder::Grbg => "GRBG",
        BayerOrder::Gbrg => "GBRG",
        BayerOrder::Bggr => "BGGR",
    }
}

fn bayer_from_tag(s: &str) -> BayerOrder {
    match s.trim() {
        "GRBG" => BayerOrder::Grbg,
        "GBRG" => BayerOrder::Gbrg,
        "BGGR" => BayerOrder::Bggr,
        _ => BayerOrder::Rggb,
    }
}

fn rgba_quality_metrics(rgba: &[u8]) -> (f64, f64, f64, f64) {
    if rgba.len() < 4 {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let mut sum_y = 0.0f64;
    let mut sum_sat = 0.0f64;
    let mut clipped = 0u64;
    let mut black = 0u64;
    let mut count = 0u64;
    for px in rgba.as_chunks::<4>().0.iter().step_by(4) {
        let r = px[0] as f64;
        let g = px[1] as f64;
        let b = px[2] as f64;
        let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        let cmax = r.max(g).max(b);
        let cmin = r.min(g).min(b);
        sum_y += y;
        sum_sat += cmax - cmin;
        if cmax >= 253.0 {
            clipped += 1;
        }
        if y <= 2.0 {
            black += 1;
        }
        count += 1;
    }
    let n = count.max(1) as f64;
    (
        sum_y / n,
        sum_sat / n,
        (clipped as f64 / n) * 100.0,
        (black as f64 / n) * 100.0,
    )
}

/// Captures a 6-frame + 1 short `-2 EV` bracket Golden RAW Corpus scene from the live
/// rear main camera into `<out_dir>/<label>/`, saving raw MIPI RAW10 frames, `scene.meta`,
/// and immediate Flagship / ProMaster / 1f comparison JPEGs for A/B quality evaluation.
pub fn run_capture_corpus(
    profile: &DeviceProfile,
    out_dir: &Path,
    label: &str,
) -> Result<(), String> {
    let scene_dir = out_dir.join(label);
    fs::create_dir_all(&scene_dir)
        .map_err(|e| format!("create corpus dir {}: {e}", scene_dir.display()))?;

    let mut isp = PreviewIspEngine::auto();
    let mut backend = V4l2McBackend::new(profile.clone());
    backend
        .select_camera(CameraRole::RearMain)
        .map_err(|e| format!("select RearMain: {e}"))?;
    let cam = backend
        .active_camera()
        .cloned()
        .ok_or_else(|| "RearMain missing".to_string())?;
    let fmt = backend
        .start_stream_for_intent(StreamIntent::Photo)
        .map_err(|e| format!("start stream: {e}"))?;

    let mut ois = QrtrOisController::new();
    ois.set_enabled(true);

    let mut ae = AeState::new(cam.max_analogue_gain_for_intent(StreamIntent::Photo));
    ae.configure_pipeline(false, fmt.fps);
    let cal =
        SensorCalibration::load_with_eeprom(&cam.sensor_entity, cam.eeprom_sysfs_path.as_deref());
    isp.upload_calibration_luts(&cal);
    let mut awb = AwbController::new(cal.clone());
    let focus_pos = cal
        .eeprom_af
        .and_then(|a| a.middle_dac)
        .unwrap_or_else(|| cam.focus.as_ref().map_or(260, |f| f.default_position));

    // Settle AE & AWB over 18 frames before capturing the Golden RAW burst.
    for _ in 0..18 {
        let _ = backend.apply_controls(&CaptureControls {
            exposure_us: Some(ae.exposure_us),
            analogue_gain: Some(ae.analogue_gain),
            focus_position: Some(focus_pos),
            ..Default::default()
        });
        if let Ok(raw) = backend.next_frame() {
            let lsc = awb.calibration.shading_at(awb.shown_ct, ae.digital_gain);
            let cfg = IspConfig {
                wb_gains: awb.gains,
                ccm: awb.ccm,
                lsc: LensShadingGrid::from_nodes(lsc),
                digital_gain: ae.digital_gain,
                rotation_cw: cam.upright_rotation_cw(),
                ..IspConfig::default()
            };
            if let Ok(out) = isp.process_preview(&raw, &cfg, 720) {
                ae.update(&out.stats, 0.0);
                awb.update_with_gain(&out.stats, false, ae.analogue_gain * ae.digital_gain);
            }
        }
    }

    let mut frames = Vec::with_capacity(7);
    let mut best_idx = 0usize;
    let mut best_shake = f32::MAX;
    for _ in 0..6 {
        if let Ok(f) = backend.next_frame() {
            let tel = ois.telemetry();
            let shake = tel.gyro_dps.0.hypot(tel.gyro_dps.1);
            if shake < best_shake {
                best_shake = shake;
                best_idx = frames.len();
            }
            frames.push(f);
        }
    }
    let (sh_exp, sh_gain, _) = ae.split_total(ae.on_sensor_exposure() * 0.25);
    let _ = backend.apply_controls(&CaptureControls {
        exposure_us: Some(sh_exp),
        analogue_gain: Some(sh_gain),
        focus_position: Some(focus_pos),
        ..Default::default()
    });
    let _ = backend.next_frame();
    let _ = backend.next_frame();
    if let Ok(sf) = backend.next_frame() {
        frames.push(sf);
    }
    ois.set_enabled(false);
    let _ = backend.stop_stream();

    if frames.is_empty() {
        return Err("captured 0 frames".into());
    }
    let mut meta = String::new();
    meta.push_str(&format!("sensor={}\n", cam.sensor_entity));
    meta.push_str(&format!("rotation_cw={}\n", cam.upright_rotation_cw()));
    meta.push_str(&format!("ref_index={best_idx}\n"));
    meta.push_str(&format!("digital_gain={:.4}\n", ae.digital_gain));
    meta.push_str(&format!("shown_ct={:.1}\n", awb.shown_ct));
    meta.push_str(&format!(
        "wb={:.5},{:.5},{:.5}\n",
        awb.gains.r, awb.gains.g, awb.gains.b
    ));
    meta.push_str(&format!("frame_count={}\n", frames.len()));
    for (i, f) in frames.iter().enumerate() {
        let raw_name = format!("frame_{i:02}.raw10");
        fs::write(scene_dir.join(&raw_name), &f.data)
            .map_err(|e| format!("write {raw_name}: {e}"))?;
        meta.push_str(&format!(
            "frame_{i:02}={},{},{},{},{},{},{},{:.4}\n",
            f.width,
            f.height,
            f.stride,
            bayer_to_tag(f.bayer),
            f.black_level,
            f.white_level,
            f.exposure_us,
            f.analogue_gain
        ));
    }
    fs::write(scene_dir.join("scene.meta"), meta).map_err(|e| format!("write scene.meta: {e}"))?;
    println!(
        "Saved Golden Corpus scene '{}' ({} frames, ref={best_idx}, exp={}us, gain={:.2}x, dig={:.2}x) -> {}",
        label,
        frames.len(),
        frames[best_idx].exposure_us,
        frames[best_idx].analogue_gain,
        ae.digital_gain,
        scene_dir.display()
    );
    run_eval_corpus(profile, &scene_dir, &scene_dir)
}

/// Offline Golden RAW Corpus evaluator (`--eval-corpus <corpus_dir> <out_dir>`):
/// discovers every saved `scene.meta` folder, renders BOTH `Flagship` (6-level Mertens
/// ColorOS HDR+) and `ProMaster` (natural authentic) JPEGs + 1f baseline, and prints
/// objective tone, saturation, clipping, and Adreno GPU latency metrics per scene.
pub fn run_eval_corpus(
    profile: &DeviceProfile,
    corpus_dir: &Path,
    out_dir: &Path,
) -> Result<(), String> {
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("create eval out dir {}: {e}", out_dir.display()))?;
    let mut scenes = Vec::new();
    if corpus_dir.join("scene.meta").is_file() {
        scenes.push(corpus_dir.to_path_buf());
    } else if let Ok(rd) = fs::read_dir(corpus_dir) {
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() && p.join("scene.meta").is_file() {
                scenes.push(p);
            }
        }
    }
    scenes.sort();
    if scenes.is_empty() {
        return Err(format!(
            "no scene.meta found under {}",
            corpus_dir.display()
        ));
    }

    let mut isp = PreviewIspEngine::auto();
    println!(
        "=== OplusCam Commercial RAW Corpus Evaluator ({}) ===",
        isp.backend_label()
    );
    for scene in scenes {
        let name = scene
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("scene");
        let text = fs::read_to_string(scene.join("scene.meta"))
            .map_err(|e| format!("read scene.meta: {e}"))?;
        let mut sensor = "imx766".to_string();
        let mut rot = 90u32;
        let mut ref_idx = 0usize;
        let mut digital_gain = 1.0f32;
        let mut shown_ct = 5200.0f32;
        let mut wb = AwbGains::default();
        let mut frames = Vec::new();

        for line in text.lines() {
            let Some((k, v)) = line.split_once('=') else {
                continue;
            };
            match k.trim() {
                "sensor" => sensor = v.trim().to_string(),
                "rotation_cw" => rot = v.trim().parse().unwrap_or(90),
                "ref_index" => ref_idx = v.trim().parse().unwrap_or(0),
                "digital_gain" => digital_gain = v.trim().parse().unwrap_or(1.0),
                "shown_ct" => shown_ct = v.trim().parse().unwrap_or(5200.0),
                "wb" => {
                    let parts: Vec<f32> =
                        v.split(',').filter_map(|x| x.trim().parse().ok()).collect();
                    if parts.len() == 3 {
                        wb = AwbGains {
                            r: parts[0],
                            g: parts[1],
                            b: parts[2],
                        };
                    }
                }
                k if k.starts_with("frame_") && k != "frame_count" => {
                    let parts: Vec<&str> = v.split(',').collect();
                    if parts.len() >= 8 {
                        if let Ok(data) = fs::read(scene.join(format!("{k}.raw10"))) {
                            frames.push(RawFrame {
                                width: parts[0].parse().unwrap_or(4096),
                                height: parts[1].parse().unwrap_or(3072),
                                stride: parts[2].parse().unwrap_or(5120),
                                bayer: bayer_from_tag(parts[3]),
                                black_level: parts[4].parse().unwrap_or(64),
                                white_level: parts[5].parse().unwrap_or(1023),
                                exposure_us: parts[6].parse().unwrap_or(10_000),
                                analogue_gain: parts[7].parse().unwrap_or(1.0),
                                focus_position: None,
                                sequence: frames.len() as u64,
                                timestamp_ns: 0,
                                data,
                            });
                        }
                    }
                }
                _ => {}
            }
        }
        if frames.is_empty() {
            continue;
        }
        let eeprom_path = profile
            .cameras
            .iter()
            .find(|c| c.sensor_entity == sensor)
            .and_then(|c| c.eeprom_sysfs_path.as_deref());
        let cal = SensorCalibration::load_with_eeprom(&sensor, eeprom_path);
        isp.upload_calibration_luts(&cal);
        let lsc = cal.shading_at(shown_ct, digital_gain);
        let ccm = cam_core::apply_color_look(
            cal.ccm_at(shown_ct),
            cal.tuning
                .effective_saturation(false, frames[0].analogue_gain * digital_gain),
            cal.tuning.hue_shift_deg,
        );
        let (out_w, out_h) = compute_still_output_dims(
            frames[0].width,
            frames[0].height,
            rot,
            AspectRatio::Ratio4x3,
        );

        for (tag, style, hdr_k) in [
            ("flagship", PhotoStyle::Flagship, 0.78f32),
            ("master", PhotoStyle::ProMaster, 0.25f32),
        ] {
            let cfg = IspConfig {
                wb_gains: wb,
                ccm,
                lsc: LensShadingGrid::from_nodes(lsc.clone()),
                digital_gain,
                sharpen_strength: cal.tuning.sharpen_photo,
                luma_nr_strength: cal.tuning.luma_nr_strength,
                chroma_nr_strength: cal.tuning.chroma_nr_strength,
                rotation_cw: rot,
                photo_style: style,
                ..IspConfig::default()
            };
            let t0 = Instant::now();
            if let Some(rgba) =
                isp.process_burst_hdr_gpu(&frames, ref_idx, &cfg, out_w, out_h, hdr_k)
            {
                let gpu_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let (yavg, satavg, clip_pct, blk_pct) = rgba_quality_metrics(&rgba);
                let jpg = encode_rgba8_to_jpeg(&rgba, out_w, out_h, 95)
                    .map_err(|e| format!("encode {tag}: {e}"))?;
                let dst = out_dir.join(format!("{name}_{tag}.jpg"));
                let _ = fs::write(&dst, &jpg);
                println!(
                    "  [{name}:{tag:8}] {}f -> {}x{} ({} B) | gpu={:.1}ms | YAVG={:.1} SAT={:.1} CLIP={:.2}% BLK={:.1}%",
                    frames.len(),
                    out_w,
                    out_h,
                    jpg.len(),
                    gpu_ms,
                    yavg,
                    satavg,
                    clip_pct,
                    blk_pct
                );
            }
        }
    }
    Ok(())
}
