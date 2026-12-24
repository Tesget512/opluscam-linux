# OplusCam Linux (`com.opluscam.linux`)

A distro-independent, mainline Linux mobile native camera application targeting Wayland compositors (Phosh, Plasma Mobile, GNOME Mobile, Denial, Sway/wlroots).

Designed around **Realme GT2 Pro (`RMX3301` / `ferrari` / SM8450)** as the flagship 4-camera reference hardware — while keeping all sensor geometries, calibration curves, VCM parameters, and LED controls strictly declarative in external TOML profiles (`configs/profiles/*.toml`) so any mainline Linux smartphone or webcam works without hardcoding.

## Architecture

| Crate | Responsibility |
| :--- | :--- |
| `cam-core` | Domain model, MIPI RAW10 pack/unpack (`rdi_bytes_per_line` 16-byte stride), declarative device/sensor profile TOML schema, 33³ `.cube` 3D LUT parser, AE/AWB/CDAF 3A algorithms |
| `cam-backend` | `CameraBackend` trait, offline `MockReplayBackend` (synthetic RAW10 test charts & jittered bursts), `v4l2-mc` direct Media Controller backend (SM8450 full-graph mutable link reset preventing `-EPIPE`, AK7377 VCM persistent fd, PM8350C flash/microscope LED sysfs), and `libcamera` Raw/Viewfinder adapter |
| `cam-isp` | Vulkan 1.1+ Compute GPU-ISP (`ash` + WGSL validated to SPIR-V 1.3 via `naga`) with dual-pass RAW10 → Linear → 17×13 LSC → Demosaic → 150° Kannala-Brandt undistortion → CCM/Tone/3D LUT → Rotation → RGBA preview DMA-BUF & 128×32-aligned BT.709 NV12 video output, plus bit-accurate CPU reference fallback |
| `cam-photo` | Still capture pipeline (`StillCapturePipeline`), Adobe DNG 1.4+ uncompressed CFA RAW writer (`ColorMatrix1`, `AsShotNeutral`, `BlackLevel`, `WhiteLevel`, `CFAPattern`, EXIF `Orientation`), Bayer-domain HDR+/Night multi-frame alignment & robust merge, and baseline JPEG export |
| `cam-video` | Qualcomm Iris VPU20 (`qcom-iris-encoder`) 128×32-aligned NV12 contract validator, runtime GStreamer encoder capability probing (`v4l2h264enc`/`v4l2h265enc` with `x264enc` fallback), PipeWire 48 kHz audio, and crash-resilient fragmented fMP4 (`fragment-duration=1000`) recording planner |
| `cam-ui` | GTK4 (≥4.14) + libadwaita mobile UI (`com.opluscam.linux`), unified `CameraSessionController`, zero-copy `GdkDmabufTextureBuilder` with DRM modifier negotiation and `GdkMemoryTexture` CPU fallback, focal bar (`0.6x`/`1x`/`2x`/`150°`/`20x`/`40x`/`Front`), mode strip, and Pro manual state |

## Offline Milestones Completed

- **Phase 0**: Workspace layout, declarative `configs/profiles/realme-gt2-pro-ferrari.toml`, MIPI RAW10 codec, `.cube` 3D LUT, AE/AWB/CDAF, `MockReplayBackend`, GitHub Actions CI.
- **Phase 1**: Dual-pass WGSL compute shaders (`naga` SPIR-V 1.3 validation), Vulkan 1.1+ capability probe (`--features vulkan`), bit-accurate CPU reference ISP, GTK4/libadwaita adaptive UI with DMA-BUF modifier negotiation & CPU fallback (`--features gtk-ui`).
- **Phase 2**: SM8450 `v4l2-mc` full-graph link-reset planner, AK7377 persistent VCM lifecycle, SMIA analogue gain conversion, `SysfsFlashController` (PM8350C), `LibcameraBackend` Raw/Viewfinder policy.
- **Phase 3**: Adobe DNG 1.4+ writer & header validator, Bayer-domain HDR+/Night jittered burst alignment & noise-reduction merge, `StillCapturePipeline` RAW+JPEG export.
- **Phase 4**: Iris VPU20 128×32 NV12 contract verification, dynamic profile pruning, fragmented fMP4 GStreamer planner, headless GStreamer registry probing (`--features gstreamer`).
- **Phase 5**: End-to-end `CameraSessionController` integrating all 5 pipeline crates, headless full-pipeline self-test (`opluscam-linux --headless-selftest`), and Wayland `.desktop` launcher (`data/com.opluscam.linux.desktop`).

## Development & Verification

```bash
# Format, lint, and run all offline unit & regression tests
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --all-targets

# Run the full offline replay self-test (preview + Night 4-frame RAW+JPEG + Iris NV12 video plan)
cargo run -p cam-ui -- --headless-selftest

# Feature-gated native checks (Linux)
cargo test -p cam-isp --features vulkan
cargo test -p cam-video --features gstreamer
cargo test -p cam-ui --features gtk-ui
```

## On-Device Calibration Roadmap (Next Live-Hardware Stage)

Once connected to Realme GT2 Pro (`ferrari`), live RAW10 captures from IMX766, S5KJN1, GC02M1B, and IMX615 will be used to finalize:
1. Per-sensor 17×13 LSC grids and D65/A ColorMatrix1 tuning in `configs/profiles/realme-gt2-pro-ferrari.toml`.
2. S5KJN1 150° Kannala-Brandt `k1..k4` rectilinear undistortion coefficients.
3. Live `qcom-camss` ioctl streaming & Qualcomm Iris VPU20 real-time 4K30/1080p60 bitrate/thermal tuning.

## License

GPL-3.0-or-later
