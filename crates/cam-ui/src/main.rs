use cam_backend::{CameraBackend, MockReplayBackend, MockSceneConfig};
use cam_core::{CameraRole, DeviceProfile};
use cam_isp::{process_frame_cpu, IspConfig};
use cam_ui::{CameraUiState, APPLICATION_ID};

fn main() {
    let default_toml = include_str!("../../../configs/profiles/realme-gt2-pro-ferrari.toml");
    let profile =
        DeviceProfile::from_toml_str(default_toml).expect("embedded default profile must be valid");

    #[cfg(feature = "gtk-ui")]
    {
        if !std::env::args().any(|a| a == "--headless-selftest") {
            let _ = cam_ui::gtk_app::run_gtk_app(profile);
            return;
        }
    }

    // Headless offline replay self-test mode (runs cleanly without Wayland/display).
    let ui = CameraUiState::from_profile(&profile);
    let mut backend = MockReplayBackend::from_profile(&profile, MockSceneConfig::default());
    let cam = backend
        .select_camera(CameraRole::RearMain)
        .expect("rear main camera available")
        .clone();
    backend.start_stream(64, 48).expect("mock stream starts");
    let frame = backend.next_frame().expect("mock frame generated");
    let out = process_frame_cpu(
        &frame,
        &IspConfig {
            rotation_cw: cam.upright_rotation_cw(),
            ..Default::default()
        },
    )
    .expect("CPU reference ISP succeeds");
    println!(
        "{APPLICATION_ID}: headless self-test OK (device={}, focal={}, frame={}x{}, luma={:.3})",
        profile.device.codename,
        ui.focal.label(),
        out.width,
        out.height,
        out.stats.mean_luma
    );
}
