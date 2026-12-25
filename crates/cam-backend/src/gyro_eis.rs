//! Hardware Linux IIO Gyroscope Electronic Image Stabilization (EIS) controller
//! for Video mode (`is_video_pipeline && eis_enabled`).
//!
//! Auto-discovers `/sys/bus/iio/devices/iio:device*` exposing angular velocity
//! (`in_anglvel_{x,y,z}_raw` + `in_anglvel_scale`, or `in_anglvel_{x,y,z}_input`)
//! and optional `mount_matrix`. Applies an online zero-rate bias tracker, high-pass
//! shake-compensation filter (letting intentional slow pans pass smoothly), and
//! soft `tanh` boundary damping clamped safely inside the 1.12x Video EIS crop
//! margin (`±0.052` UV). Gracefully degrades to `(0.0, 0.0)` when no readable
//! IIO gyroscope exists or when inactive (Photo mode / EIS disabled).

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Maximum normalized UV stabilization offset fitting inside the 1.12x EIS crop
/// margin (`(1.0 - 1.0 / 1.12) * 0.5 = 0.0536`).
pub const EIS_MAX_UV_OFFSET: f32 = 0.052;

/// Pure-Rust high-pass gyroscope EIS filter converting angular velocity (`rad/s`)
/// into smooth, softly-clamped normalized sensor UV compensation offsets.
#[derive(Clone, Debug)]
pub struct GyroEisFilter {
    offset_u: f32,
    offset_v: f32,
    bias_x: f32,
    bias_y: f32,
    /// High-pass decay time constant in seconds (removes slow intentional pans).
    hp_tau_s: f32,
    /// Nominal horizontal / vertical field of view in radians (24mm 16:9 main lens).
    fov_rad_x: f32,
    fov_rad_y: f32,
    max_offset: f32,
}

impl Default for GyroEisFilter {
    fn default() -> Self {
        Self {
            offset_u: 0.0,
            offset_v: 0.0,
            bias_x: 0.0,
            bias_y: 0.0,
            hp_tau_s: 0.35,
            fov_rad_x: 1.15,
            fov_rad_y: 0.68,
            max_offset: EIS_MAX_UV_OFFSET,
        }
    }
}

impl GyroEisFilter {
    pub fn reset(&mut self) {
        self.offset_u = 0.0;
        self.offset_v = 0.0;
    }

    pub fn current(&self) -> (f32, f32) {
        (self.offset_u, self.offset_v)
    }

    /// Feeds one angular-velocity sample `(wx, wy)` in `rad/s` over elapsed `dt_s`
    /// and returns the updated `(eis_u, eis_v)` normalized sensor UV offset.
    pub fn update(&mut self, wx_rad_s: f32, wy_rad_s: f32, dt_s: f32) -> (f32, f32) {
        if !wx_rad_s.is_finite() || !wy_rad_s.is_finite() || !dt_s.is_finite() || dt_s <= 0.0 {
            return self.current();
        }
        let dt = dt_s.clamp(0.0005, 0.1);

        // Slow zero-rate bias estimation when handset is nearly stationary.
        if wx_rad_s.abs() < 0.08 && wy_rad_s.abs() < 0.08 {
            let b_alpha = (dt * 0.5).min(0.05);
            self.bias_x += (wx_rad_s - self.bias_x) * b_alpha;
            self.bias_y += (wy_rad_s - self.bias_y) * b_alpha;
        }

        let gx = wx_rad_s - self.bias_x;
        let gy = wy_rad_s - self.bias_y;

        // Integrate shake displacement into normalized sensor UV and apply high-pass
        // exponential leak so intentional slow pans glide naturally without pinning.
        let decay = (-dt / self.hp_tau_s.max(0.05)).exp();
        let raw_u = self.offset_u * decay - (gy * dt) / self.fov_rad_x.max(0.2);
        let raw_v = self.offset_v * decay + (gx * dt) / self.fov_rad_y.max(0.2);

        // Soft tanh boundary damping prevents harsh hitting of the 1.12x crop wall.
        let lim = self.max_offset.max(0.005);
        self.offset_u = lim * (raw_u / lim).tanh();
        self.offset_v = lim * (raw_v / lim).tanh();
        (self.offset_u, self.offset_v)
    }
}

/// Parses a standard Linux IIO `mount_matrix` string (`"a, b, c; d, e, f; g, h, i"`).
pub fn parse_mount_matrix(text: &str) -> Option<[[f32; 3]; 3]> {
    let mut rows = [[0.0_f32; 3]; 3];
    let parts: Vec<&str> = text.trim().split(';').collect();
    if parts.len() != 3 {
        return None;
    }
    for (r, row_str) in parts.iter().enumerate() {
        let cols: Vec<&str> = row_str.split(',').collect();
        if cols.len() != 3 {
            return None;
        }
        for (c, col_str) in cols.iter().enumerate() {
            rows[r][c] = col_str.trim().parse::<f32>().ok()?;
        }
    }
    Some(rows)
}

fn apply_mount_matrix(m: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

#[derive(Clone, Debug)]
struct IioGyroDevice {
    x_path: PathBuf,
    y_path: PathBuf,
    z_path: PathBuf,
    scale: f32,
    mount_matrix: [[f32; 3]; 3],
}

impl IioGyroDevice {
    fn discover() -> Option<Self> {
        let entries = fs::read_dir("/sys/bus/iio/devices").ok()?;
        for entry in entries.flatten() {
            let dir = entry.path();
            let raw_x = dir.join("in_anglvel_x_raw");
            let raw_y = dir.join("in_anglvel_y_raw");
            let raw_z = dir.join("in_anglvel_z_raw");
            let in_x = dir.join("in_anglvel_x_input");
            let in_y = dir.join("in_anglvel_y_input");
            let in_z = dir.join("in_anglvel_z_input");

            let (x_path, y_path, z_path, scale) =
                if raw_x.exists() && raw_y.exists() && raw_z.exists() {
                    // Verify read permission before claiming the IIO node.
                    if fs::read_to_string(&raw_x).is_err() {
                        continue;
                    }
                    let sc = fs::read_to_string(dir.join("in_anglvel_scale"))
                        .or_else(|_| fs::read_to_string(dir.join("in_anglvel_x_scale")))
                        .ok()
                        .and_then(|s| s.trim().parse::<f32>().ok())
                        .filter(|v| v.is_finite() && *v > 0.0)
                        .unwrap_or(0.001_065_26);
                    (raw_x, raw_y, raw_z, sc)
                } else if in_x.exists() && in_y.exists() && in_z.exists() {
                    if fs::read_to_string(&in_x).is_err() {
                        continue;
                    }
                    (in_x, in_y, in_z, 1.0)
                } else {
                    continue;
                };

            let mount_matrix = read_mount_matrix(&dir).unwrap_or([
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ]);
            return Some(Self {
                x_path,
                y_path,
                z_path,
                scale,
                mount_matrix,
            });
        }
        None
    }

    fn read_rad_s(&self) -> Option<[f32; 3]> {
        let rx = fs::read_to_string(&self.x_path)
            .ok()?
            .trim()
            .parse::<f32>()
            .ok()?;
        let ry = fs::read_to_string(&self.y_path)
            .ok()?
            .trim()
            .parse::<f32>()
            .ok()?;
        let rz = fs::read_to_string(&self.z_path)
            .ok()?
            .trim()
            .parse::<f32>()
            .ok()?;
        let raw = [rx * self.scale, ry * self.scale, rz * self.scale];
        Some(apply_mount_matrix(&self.mount_matrix, raw))
    }
}

fn read_mount_matrix(dir: &Path) -> Option<[[f32; 3]; 3]> {
    for name in [
        "in_anglvel_mount_matrix",
        "mount_matrix",
        "in_mount_matrix",
    ] {
        if let Ok(text) = fs::read_to_string(dir.join(name)) {
            if let Some(m) = parse_mount_matrix(&text) {
                return Some(m);
            }
        }
    }
    None
}

/// Live background Linux IIO gyroscope EIS controller.
/// Polls the gyroscope ONLY when `active == true` (Video mode with EIS enabled);
/// sleeps completely idle with zero sysfs reads in Photo mode or when EIS is off.
pub struct GyroEisController {
    active: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    offset: Arc<Mutex<(f32, f32)>>,
    hw_available: bool,
    handle: Option<JoinHandle<()>>,
}

impl GyroEisController {
    pub fn spawn() -> Self {
        let active = Arc::new(AtomicBool::new(false));
        let stop = Arc::new(AtomicBool::new(false));
        let offset = Arc::new(Mutex::new((0.0_f32, 0.0_f32)));

        let dev = IioGyroDevice::discover();
        let hw_available = dev.is_some();

        let handle = dev.map(|gyro| {
            let act_bg = Arc::clone(&active);
            let stop_bg = Arc::clone(&stop);
            let off_bg = Arc::clone(&offset);
            thread::spawn(move || {
                let mut filter = GyroEisFilter::default();
                let mut last_ts = Instant::now();
                let mut was_active = false;
                while !stop_bg.load(Ordering::Relaxed) {
                    if !act_bg.load(Ordering::Relaxed) {
                        if was_active {
                            filter.reset();
                            if let Ok(mut g) = off_bg.lock() {
                                *g = (0.0, 0.0);
                            }
                            was_active = false;
                        }
                        thread::sleep(Duration::from_millis(80));
                        continue;
                    }
                    let now = Instant::now();
                    let dt = if was_active {
                        now.duration_since(last_ts).as_secs_f32()
                    } else {
                        was_active = true;
                        0.008
                    };
                    last_ts = now;
                    if let Some(w) = gyro.read_rad_s() {
                        let uv = filter.update(w[0], w[1], dt);
                        if let Ok(mut g) = off_bg.lock() {
                            *g = uv;
                        }
                    }
                    thread::sleep(Duration::from_millis(8));
                }
            })
        });

        Self {
            active,
            stop,
            offset,
            hw_available,
            handle,
        }
    }

    pub fn is_hardware_available(&self) -> bool {
        self.hw_available
    }

    /// Enables or disables live gyro sampling. Disabling immediately resets offset to `(0, 0)`.
    pub fn set_active(&self, enabled: bool) {
        let prev = self.active.swap(enabled, Ordering::Relaxed);
        if prev && !enabled {
            if let Ok(mut g) = self.offset.lock() {
                *g = (0.0, 0.0);
            }
        }
    }

    /// Returns the latest compensated `(eis_u, eis_v)` offset, strictly `(0.0, 0.0)` when inactive.
    pub fn current_offset(&self) -> (f32, f32) {
        if !self.active.load(Ordering::Relaxed) {
            return (0.0, 0.0);
        }
        self.offset.lock().map(|g| *g).unwrap_or((0.0, 0.0))
    }
}

impl Drop for GyroEisController {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gyro_eis_filter_compensates_shake_and_stays_inside_crop_margin() {
        let mut f = GyroEisFilter::default();
        let mut max_u = 0.0_f32;
        let mut max_v = 0.0_f32;
        // Simulate 5 Hz hand tremor at 120 Hz sampling.
        for i in 0..120 {
            let t = i as f32 / 120.0;
            let phase = (2.0 * std::f32::consts::PI * 5.0 * t).sin();
            let (u, v) = f.update(0.6 * phase, 0.9 * phase, 1.0 / 120.0);
            assert!(u.abs() <= EIS_MAX_UV_OFFSET + 1e-6);
            assert!(v.abs() <= EIS_MAX_UV_OFFSET + 1e-6);
            max_u = max_u.max(u.abs());
            max_v = max_v.max(v.abs());
        }
        assert!(max_u > 0.005, "EIS must actively compensate hand tremor");
        assert!(max_v > 0.005, "EIS must actively compensate pitch tremor");

        // After shaking stops, high-pass filter decays smoothly back to center.
        for _ in 0..240 {
            f.update(0.0, 0.0, 1.0 / 120.0);
        }
        let (u_end, v_end) = f.current();
        assert!(u_end.abs() < 0.002 && v_end.abs() < 0.002);
    }

    #[test]
    fn mount_matrix_parses_standard_iio_format() {
        let m = parse_mount_matrix("0, 1, 0; -1, 0, 0; 0, 0, 1").expect("valid mount_matrix");
        let rotated = apply_mount_matrix(&m, [1.0, 2.0, 3.0]);
        assert!((rotated[0] - 2.0).abs() < 1e-6);
        assert!((rotated[1] - (-1.0)).abs() < 1e-6);
        assert!((rotated[2] - 3.0).abs() < 1e-6);
        assert!(parse_mount_matrix("invalid").is_none());
    }
}
