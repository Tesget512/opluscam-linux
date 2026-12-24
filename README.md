# OplusCam Linux (`com.opluscam.linux`)

A distro-independent, mainline Linux mobile native camera application targeting Wayland compositors (Phosh, Plasma Mobile, GNOME Mobile, Denial, Sway/wlroots).

Designed around **Realme GT2 Pro (`RMX3301` / `ferrari` / SM8450)** as the flagship 4-camera reference hardware — while keeping all sensor geometries, calibration curves, VCM parameters, and LED controls strictly declarative in external TOML profiles so any mainline Linux smartphone or webcam works out of the box.

## Architecture

| Crate | Responsibility |
| :--- | :--- |
| `cam-core` | Domain model, MIPI RAW10 pack/unpack, declarative device/sensor profile TOML schema, 33³ `.cube` 3D LUT parser, AE/AWB/CDAF 3A algorithms |
| `cam-backend` | `CameraBackend` trait, offline `MockReplayBackend` (synthetic RAW10 test charts & jittered bursts), `v4l2-mc` direct Media Controller backend (SM8450 full-graph link reset, AK7377 VCM persistent fd, PM8350C flash/microscope LED), and `libcamera` Raw/Viewfinder adapter |
| `cam-isp` | Vulkan 1.1+ Compute GPU-ISP (`ash` + WGSL via `naga`) with dual-pass RAW10 → Linear → LSC → Demosaic → 150° Kannala-Brandt distortion correction → CCM/Tone/3D LUT → Rotation → RGBA preview DMA-BUF & 128×32-aligned NV12 video DMA-BUF, plus bit-accurate CPU reference fallback |
| `cam-photo` | Async still capture worker, Adobe DNG 1.4+ RAW/RAW+ writer (CCM, Black/WhiteLevel, AsShotNeutral, GainMap, EXIF), tile-based pyramid alignment + Bayer-domain HDR+/Night robust merge + local tone mapping + JPEG/HEIF output |
| `cam-video` | GStreamer V4L2 M2M hardware encoder pipeline (Qualcomm Iris VPU20 `v4l2h264enc`/`v4l2h265enc` with `x264enc` fallback), PipeWire 48 kHz audio, fragmented fMP4 muxing, and runtime encoder capability probing |
| `cam-ui` | GTK4 (≥4.14) + libadwaita mobile UI (`com.opluscam.linux`), zero-copy `GdkDmabufTextureBuilder` with DRM modifier negotiation and `GdkMemoryTexture` CPU fallback, focal bar (`0.6x`/`1x`/`2x`/`150°`/`Micro`), mode carousel, Pro manual dials, tap-to-focus, histogram & level |

## Development & Verification

```bash
# Format, lint, and run all offline unit & regression tests
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

Feature flags:
- `--features gtk-ui` (on `cam-ui`): builds the full GTK4 + libadwaita Wayland binary (requires GTK4 ≥ 4.14 & libadwaita ≥ 1.5).
- `--features vulkan` (on `cam-isp`): enables live Vulkan 1.1+ Compute execution alongside the built-in CPU reference ISP and WGSL validator.
- `--features gstreamer` (on `cam-video`): enables live GStreamer V4L2 M2M / PipeWire pipeline execution alongside the pure-Rust pipeline planner & capability matcher.
- `--features libcamera` (on `cam-backend`): enables system `libcamera` C++ FFI integration alongside the built-in Linux `v4l2-mc` and offline `mock-replay` backends.

## License

GPL-3.0-or-later
