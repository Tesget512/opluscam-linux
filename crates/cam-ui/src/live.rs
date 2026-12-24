//! Live hardware ISP runtime (Vulkan Compute with automatic CPU fallback)
//! and CLI hardware verification suite (`--live-probe`, `--live-capture`).

use cam_backend::{CameraBackend, CaptureControls, V4l2McBackend};
use cam_core::{
    AeState, AwbGains, CameraMode, CameraRole, CdafController, DeviceProfile, FlashMode,
    FocusPhase, RawFrame, StillFormat, VideoCodec,
};
use cam_isp::{
    preview_dimensions_aligned, process_preview_cpu, process_preview_exact, rgba8_to_nv12_bt709,
    IspConfig, IspError, IspOutput,
};
use cam_photo::capture::encode_rgba8_to_jpeg;
use cam_photo::{BurstMergeConfig, CaptureRequest, StillCapturePipeline};
use cam_video::{probe_ffmpeg_encoders, LiveVideoRecorder};
use std::fs;
use std::path::Path;
use std::time::{Duration, Instant};

/// Unified real-time viewfinder ISP engine: uses Vulkan 1.1+ Compute (`preview_fast.wgsl`)
/// when compiled with `--features vulkan` and a Vulkan ICD is present, otherwise falls back
/// transparently to single-pass downscaled CPU preview.
pub enum PreviewIspEngine {
    #[cfg(feature = "vulkan")]
    Vulkan(cam_isp::vulkan::VulkanPreviewIsp),
    Cpu,
}

impl PreviewIspEngine {
    pub fn auto() -> Self {
        #[cfg(feature = "vulkan")]
        {
            match cam_isp::vulkan::VulkanPreviewIsp::new() {
                Ok(engine) => return Self::Vulkan(engine),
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
}

/// Prints detected live hardware capabilities (CAMSS, Vulkan GPU, ffmpeg Iris encoders).
pub fn run_live_probe(profile: &DeviceProfile) {
    println!("=== OplusCam Linux Live Hardware Probe ===");
    println!(
        "Profile: {} ({}) - {} cameras",
        profile.device.name,
        profile.device.codename,
        profile.cameras.len()
    );
    let camss = V4l2McBackend::is_hardware_available(profile);
    println!("CAMSS media controller available: {camss}");

    let isp = PreviewIspEngine::auto();
    println!("Preview ISP backend: {}", isp.backend_label());

    #[cfg(feature = "vulkan")]
    match cam_isp::vulkan::probe_vulkan_isp() {
        Ok(caps) => println!(
            "Vulkan probe: device='{}', dmabuf_fd={}, drm_modifiers={}",
            caps.device_name, caps.supports_dmabuf_fd, caps.supports_drm_modifiers
        ),
        Err(e) => println!("Vulkan probe: unavailable ({e})"),
    }

    let encoders = probe_ffmpeg_encoders();
    println!("ffmpeg encoders: {encoders:?}");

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

/// Runs an automated 4-camera live bring-up verification suite on real hardware:
/// streams every declared sensor through CAMSS + Vulkan/CPU preview ISP, converges AE/AWB,
/// exercises AK7375 CDAF on RearMain and torch on RearMicroscope, writes `.jpg` + `.dng`,
/// and records a short Iris VPU20 `h264_v4l2m2m` `.mp4` clip.
pub fn run_live_capture_suite(profile: &DeviceProfile, out_dir: &Path) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir {}: {e}", out_dir.display()))?;
    if !V4l2McBackend::is_hardware_available(profile) {
        return Err("qcom-camss media controller not found on this host".into());
    }

    let mut isp = PreviewIspEngine::auto();
    println!("=== OplusCam Live 4-Camera Verification Suite ===");
    println!("ISP Engine: {}", isp.backend_label());
    println!("Output Dir: {}", out_dir.display());

    let mut backend = V4l2McBackend::new(profile.clone());
    let torch_ratio = profile
        .flash
        .as_ref()
        .map_or(0.35, |f| f.microscope_torch_ratio);

    let roles = [
        CameraRole::RearMain,
        CameraRole::RearUltrawide,
        CameraRole::RearMicroscope,
        CameraRole::Front,
    ];

    for role in roles {
        let Some(cam) = profile.camera_by_role(role).cloned() else {
            continue;
        };
        println!(
            "\n--- Testing [{}] {} ({}x{}, {:?}) ---",
            cam.id, cam.sensor_entity, cam.default_width, cam.default_height, cam.bayer_order
        );
        backend
            .select_camera(role)
            .map_err(|e| format!("select {role:?}: {e}"))?;

        let flash_mode = if cam.auto_torch_on_enter {
            FlashMode::Torch
        } else {
            FlashMode::Off
        };
        let mut ae = AeState::new(cam.analogue_gain.max_gain);
        let mut wb = AwbGains::default();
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
            .map_err(|e| format!("initial controls {}: {e}", cam.id))?;

        backend
            .start_stream(cam.default_width, cam.default_height)
            .map_err(|e| format!("start_stream {}: {e}", cam.id))?;

        let warmup_frames = if cdaf.is_some() { 30 } else { 15 };
        let t0 = Instant::now();
        let mut isp_total = Duration::ZERO;
        let mut frames_run = 0u32;
        let mut last_raw: Option<RawFrame> = None;
        let mut last_out: Option<IspOutput> = None;

        for frame_idx in 0..warmup_frames {
            let raw = backend
                .next_frame()
                .map_err(|e| format!("next_frame {} #{frame_idx}: {e}", cam.id))?;
            let cfg = IspConfig {
                wb_gains: wb,
                rotation_cw: cam.upright_rotation_cw(),
                mirror_x: cam.mirror_preview,
                undistort: if cam.supports_fisheye_150 {
                    cam.distortion.clone()
                } else {
                    None
                },
                ..IspConfig::default()
            };
            let t_isp = Instant::now();
            let out = isp
                .process_preview(&raw, &cfg, 960)
                .map_err(|e| format!("isp {}: {e}", cam.id))?;
            isp_total += t_isp.elapsed();
            frames_run += 1;

            let (next_exp, next_gain) = ae.update(&out.stats, 0.0);
            let est = AwbGains::from_stats(&out.stats);
            wb = AwbGains {
                r: wb.r * 0.7 + est.r * 0.3,
                g: 1.0,
                b: wb.b * 0.7 + est.b * 0.3,
            };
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
            if let Some(af) = &cdaf {
                if af.phase() == FocusPhase::Locked && frame_idx >= 15 {
                    break;
                }
            }
        }

        let elapsed = t0.elapsed().as_secs_f64().max(1e-3);
        let avg_isp_ms = (isp_total.as_secs_f64() * 1000.0) / (frames_run.max(1) as f64);
        let fps = (frames_run as f64) / elapsed;

        if let (Some(raw), Some(out)) = (last_raw, last_out) {
            println!(
                "  OK: raw={}x{} stride={} preview={}x{} | {:.1} fps (avg_isp={:.2}ms) | luma={:.3} wb=({:.2},{:.2}) exp={}us gain={:.2}x focus={:?} af={:?}",
                raw.width,
                raw.height,
                raw.stride,
                out.width,
                out.height,
                fps,
                avg_isp_ms,
                out.stats.mean_luma,
                wb.r,
                wb.b,
                raw.exposure_us,
                raw.analogue_gain,
                raw.focus_position,
                cdaf.as_ref().map(|a| a.phase())
            );

            let req = CaptureRequest {
                device_name: profile.device.name.clone(),
                mode: CameraMode::Photo,
                format: StillFormat::DngRaw,
                jpeg_quality: 92,
                isp_config: IspConfig {
                    wb_gains: wb,
                    rotation_cw: cam.upright_rotation_cw(),
                    mirror_x: cam.mirror_preview,
                    ..IspConfig::default()
                },
                burst_config: BurstMergeConfig::default(),
            };
            let dng_art = StillCapturePipeline::execute(&cam, std::slice::from_ref(&raw), &req)
                .map_err(|e| format!("dng capture {}: {e}", cam.id))?;
            if let Some(dng_bytes) = dng_art.dng_bytes {
                let dng_path = out_dir.join(format!("{}.dng", cam.id));
                fs::write(&dng_path, &dng_bytes)
                    .map_err(|e| format!("write {}: {e}", dng_path.display()))?;
                println!(
                    "  Saved DNG: {} ({} B)",
                    dng_path.display(),
                    dng_bytes.len()
                );
            }

            // Render high-resolution GPU/CPU preview JPEG (up to 2048px long edge).
            let hi_cfg = IspConfig {
                wb_gains: wb,
                rotation_cw: cam.upright_rotation_cw(),
                mirror_x: cam.mirror_preview,
                undistort: if cam.supports_fisheye_150 {
                    cam.distortion.clone()
                } else {
                    None
                },
                ..IspConfig::default()
            };
            let hi_out = isp
                .process_preview(&raw, &hi_cfg, 2048)
                .map_err(|e| format!("hi-res isp {}: {e}", cam.id))?;
            let jpg_bytes = encode_rgba8_to_jpeg(&hi_out.rgba8, hi_out.width, hi_out.height, 92)
                .map_err(|e| format!("jpeg encode {}: {e}", cam.id))?;
            let jpg_path = out_dir.join(format!("{}.jpg", cam.id));
            fs::write(&jpg_path, &jpg_bytes)
                .map_err(|e| format!("write {}: {e}", jpg_path.display()))?;
            println!(
                "  Saved JPEG: {} ({}x{}, {} B)",
                jpg_path.display(),
                hi_out.width,
                hi_out.height,
                jpg_bytes.len()
            );
        }

        if role == CameraRole::RearMain && !probe_ffmpeg_encoders().is_empty() {
            let (vw, vh) = preview_dimensions_aligned(
                cam.default_width,
                cam.default_height,
                cam.upright_rotation_cw(),
                1024,
                128,
                32,
            );
            println!(
                "  --- Testing Iris VPU20 Live Video Recording (30 frames, {vw}x{vh}, H.264) ---"
            );
            let mp4_path = out_dir.join("ferrari_iris_test.mp4");
            let first_raw = backend
                .next_frame()
                .map_err(|e| format!("video first frame: {e}"))?;
            let cfg = IspConfig {
                wb_gains: wb,
                rotation_cw: cam.upright_rotation_cw(),
                ..IspConfig::default()
            };
            let first_out = isp
                .process_preview_exact(&first_raw, &cfg, vw, vh)
                .map_err(|e| format!("video first isp: {e}"))?;
            let mut rec = LiveVideoRecorder::start(
                &mp4_path,
                vw,
                vh,
                24,
                8_000_000,
                VideoCodec::H264,
                false,
            )
            .map_err(|e| format!("start video recorder: {e}"))?;
            let nv12 = rgba8_to_nv12_bt709(&first_out.rgba8, vw, vh, 1, 1);
            rec.push_nv12(&nv12.data)
                .map_err(|e| format!("push frame 0: {e}"))?;
            let t_vid = Instant::now();
            for i in 1..30 {
                let raw = backend
                    .next_frame()
                    .map_err(|e| format!("video frame {i}: {e}"))?;
                let out = isp
                    .process_preview_exact(&raw, &cfg, vw, vh)
                    .map_err(|e| format!("video isp {i}: {e}"))?;
                let nv12 = rgba8_to_nv12_bt709(&out.rgba8, vw, vh, 1, 1);
                rec.push_nv12(&nv12.data)
                    .map_err(|e| format!("push frame {i}: {e}"))?;
            }
            let vid_sec = t_vid.elapsed().as_secs_f64();
            let summary = rec.finish().map_err(|e| format!("finish video: {e}"))?;
            println!(
                "  Saved Video: {} ({} B, encoder={:?}, frames={}, {:.2}s)",
                summary.output_path.display(),
                summary.bytes_on_disk,
                summary.encoder,
                summary.frames_written,
                vid_sec
            );
        }

        backend
            .stop_stream()
            .map_err(|e| format!("stop_stream {}: {e}", cam.id))?;
    }

    println!("\n=== Live 4-Camera Verification Suite PASSED ===");
    Ok(())
}
