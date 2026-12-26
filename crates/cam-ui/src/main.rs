use cam_backend::{MockReplayBackend, MockSceneConfig};
use cam_core::{CameraMode, DeviceProfile, StillFormat, VideoCodec, VideoProfile};
use cam_ui::{
    run_capture_corpus, run_eval_corpus, run_live_capture_suite, run_live_probe,
    CameraSessionController, APPLICATION_ID,
};
use cam_video::EncoderCapabilities;
use std::path::PathBuf;
use std::process::ExitCode;

fn main() -> ExitCode {
    let default_toml = include_str!("../../../configs/profiles/realme-gt2-pro-ferrari.toml");
    let profile =
        DeviceProfile::from_toml_str(default_toml).expect("embedded default profile must be valid");

    let args: Vec<String> = std::env::args().collect();

    if args.iter().any(|a| a == "--live-probe") {
        run_live_probe(&profile);
        return ExitCode::SUCCESS;
    }

    if let Some(pos) = args.iter().position(|a| a == "--capture-corpus") {
        let out_dir = args
            .get(pos + 1)
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("/tmp/opluscam-corpus"));
        let label = args.get(pos + 2).map(String::as_str).unwrap_or("scene01");
        return match run_capture_corpus(&profile, &out_dir, label) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("{APPLICATION_ID}: capture-corpus failed: {e}");
                ExitCode::FAILURE
            }
        };
    }

    if let Some(pos) = args.iter().position(|a| a == "--eval-corpus") {
        let in_dir = args
            .get(pos + 1)
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("/tmp/opluscam-corpus"));
        let out_dir = args
            .get(pos + 2)
            .map(PathBuf::from)
            .unwrap_or_else(|| in_dir.join("eval_out"));
        return match run_eval_corpus(&profile, &in_dir, &out_dir) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("{APPLICATION_ID}: eval-corpus failed: {e}");
                ExitCode::FAILURE
            }
        };
    }

    if let Some(pos) = args.iter().position(|a| a == "--live-capture") {
        let out_dir = args
            .get(pos + 1)
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("/tmp/opluscam-live-capture"));
        return match run_live_capture_suite(&profile, &out_dir) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("{APPLICATION_ID}: live capture suite failed: {e}");
                ExitCode::FAILURE
            }
        };
    }

    #[cfg(feature = "vk-ui")]
    {
        if args.iter().any(|a| a == "--verify-vk-ui") {
            return match cam_ui::vk_ui::gfx::compile_ui_wgsl_to_spirv() {
                Ok(spv) => {
                    println!(
                        "{APPLICATION_ID}: native Wayland+Vulkan UI self-test OK (spv_words={}, turbojpeg={})",
                        spv.len(),
                        cam_ui::vk_ui::turbojpeg::turbojpeg_available()
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("{APPLICATION_ID}: verify-vk-ui failed: {e}");
                    ExitCode::FAILURE
                }
            };
        }
        if !args.iter().any(|a| a == "--headless-selftest")
            && !args.iter().any(|a| a == "--gtk-legacy")
        {
            return match cam_ui::vk_ui::run_vk_application(profile) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("{APPLICATION_ID}: native Wayland+Vulkan UI failed: {e}");
                    ExitCode::FAILURE
                }
            };
        }
    }

    #[cfg(feature = "gtk-ui")]
    {
        if args.iter().any(|a| a == "--verify-preview") {
            return match cam_ui::gtk_app::run_verify_preview(profile) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("{APPLICATION_ID}: verify-preview failed: {e}");
                    ExitCode::FAILURE
                }
            };
        }
        if let Some(pos) = args.iter().position(|a| a == "--ui-snapshot") {
            let out_dir = args
                .get(pos + 1)
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("/tmp/opluscam-ui-snapshots"));
            let code = cam_ui::gtk_app::run_ui_snapshot_audit(profile, out_dir);
            return if code == gtk4::glib::ExitCode::SUCCESS {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            };
        }
        if !args.iter().any(|a| a == "--headless-selftest") {
            let code = cam_ui::gtk_app::run_gtk_application(profile);
            return if code == gtk4::glib::ExitCode::SUCCESS {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            };
        }
    }

    // Headless offline replay self-test mode (runs cleanly without Wayland/display).
    let backend = MockReplayBackend::from_profile(&profile, MockSceneConfig::default());
    let mut session = CameraSessionController::new(
        profile.clone(),
        backend,
        EncoderCapabilities::sm8450_iris_vpu20(),
    );
    session.select_mode(CameraMode::Night).expect("night mode");
    session.ui_mut().pro.still_format = StillFormat::RawPlusJpeg;
    session.start_preview(64, 48).expect("mock stream starts");
    let preview = session.step_preview_frame().expect("preview succeeds");
    let still = session.capture_still(4).expect("night capture succeeds");

    session.select_mode(CameraMode::Video).expect("video mode");
    session.ui_mut().video_profile = VideoProfile {
        width: 48,
        height: 64,
        fps: 30,
        bitrate_bps: 8_000_000,
        codec: VideoCodec::H264,
    };
    session.start_preview(64, 48).expect("video preview starts");
    let plan = session
        .toggle_recording("/tmp/VID_selftest.mp4")
        .expect("video session plan succeeds")
        .expect("recording active");
    let _ = session.step_preview_frame().expect("NV12 video frame ok");

    println!(
        "{APPLICATION_ID}: headless self-test OK (device={}, preview={}x{}, luma={:.3}, merged={}, jpeg={}B, dng={}B, video_enc={})",
        profile.device.codename,
        preview.width,
        preview.height,
        preview.stats.mean_luma,
        still.frames_merged,
        still.jpeg_bytes.as_ref().map_or(0, Vec::len),
        still.dng_bytes.as_ref().map_or(0, Vec::len),
        plan.encoder.gst_element()
    );
    ExitCode::SUCCESS
}
