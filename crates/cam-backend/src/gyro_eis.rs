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
/// Maximum roll angle compensation in radians (`±2.6 deg`, safely inside 1.12x crop).
pub const EIS_MAX_ROLL_RAD: f32 = 0.045;

/// 3-DOF gyroscope EIS compensation transform (pitch/yaw UV shift + roll angle).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EisTransform {
    pub offset_u: f32,
    pub offset_v: f32,
    pub roll_rad: f32,
}

/// Pure-Rust 3-DOF high-pass gyroscope EIS filter converting angular velocity
/// `(wx, wy, wz)` in `rad/s` into smooth, softly-clamped normalized UV shift
/// plus roll angle, with dynamic per-lens & per-zoom FOV scaling and smooth
/// timestamp interpolation for 60fps video over ~26 Hz D-Bus gyro updates.
#[derive(Clone, Debug)]
pub struct GyroEisFilter {
    offset_u: f32,
    offset_v: f32,
    roll_rad: f32,
    bias_x: f32,
    bias_y: f32,
    bias_z: f32,
    last_wx: f32,
    last_wy: f32,
    last_wz: f32,
    last_update_ts: Option<Instant>,
    /// High-pass decay time constant in seconds (removes slow intentional pans).
    hp_tau_s: f32,
    /// Active horizontal / vertical field of view in radians (scaled per lens & zoom).
    fov_rad_x: f32,
    fov_rad_y: f32,
    max_offset: f32,
    max_roll_rad: f32,
}

impl Default for GyroEisFilter {
    fn default() -> Self {
        Self {
            offset_u: 0.0,
            offset_v: 0.0,
            roll_rad: 0.0,
            bias_x: 0.0,
            bias_y: 0.0,
            bias_z: 0.0,
            last_wx: 0.0,
            last_wy: 0.0,
            last_wz: 0.0,
            last_update_ts: None,
            hp_tau_s: 0.35,
            fov_rad_x: 1.15,
            fov_rad_y: 0.68,
            max_offset: EIS_MAX_UV_OFFSET,
            max_roll_rad: EIS_MAX_ROLL_RAD,
        }
    }
}

impl GyroEisFilter {
    pub fn reset(&mut self) {
        self.offset_u = 0.0;
        self.offset_v = 0.0;
        self.roll_rad = 0.0;
        self.last_wx = 0.0;
        self.last_wy = 0.0;
        self.last_wz = 0.0;
        self.last_update_ts = None;
    }

    /// Configures dynamic FOV scaling from the active lens's 35mm-equivalent focal
    /// length (e.g. `15.0` mm ultrawide, `24.0` mm main), active digital zoom factor,
    /// and upright portrait video aspect ratio (`width / height`, e.g. `9.0 / 16.0`).
    /// Prevents ultrawide over-compensation wobble and zoomed under-compensation.
    pub fn set_fov_for_lens(
        &mut self,
        equiv_35mm_mm: f32,
        digital_zoom: f32,
        portrait_aspect_w_over_h: f32,
    ) {
        let eff_mm = (equiv_35mm_mm.clamp(10.0, 200.0)) * digital_zoom.clamp(1.0, 12.0);
        // 36mm full-frame horizontal sensor span along long edge.
        let fov_long = 2.0 * (18.0 / eff_mm).atan();
        let aspect = portrait_aspect_w_over_h.clamp(0.4, 2.5);
        let fov_short = 2.0 * ((fov_long * 0.5).tan() * aspect.min(1.0)).atan();
        if aspect < 1.0 {
            // Portrait orientation: X is short edge (yaw), Y is long edge (pitch).
            self.fov_rad_x = fov_short.clamp(0.12, 2.4);
            self.fov_rad_y = fov_long.clamp(0.15, 2.6);
        } else {
            // Landscape orientation: X is long edge, Y is short edge.
            self.fov_rad_x = fov_long.clamp(0.15, 2.6);
            self.fov_rad_y = (2.0 * ((fov_long * 0.5).tan() / aspect).atan()).clamp(0.12, 2.4);
        }
    }

    pub fn fov_rad(&self) -> (f32, f32) {
        (self.fov_rad_x, self.fov_rad_y)
    }

    pub fn current(&self) -> (f32, f32) {
        (self.offset_u, self.offset_v)
    }

    pub fn current_3dof(&self) -> EisTransform {
        EisTransform {
            offset_u: self.offset_u,
            offset_v: self.offset_v,
            roll_rad: self.roll_rad,
        }
    }

    /// Feeds one 2-axis angular-velocity sample `(wx, wy)` in `rad/s` over elapsed `dt_s`
    /// and returns the updated `(eis_u, eis_v)` normalized sensor UV offset.
    pub fn update(&mut self, wx_rad_s: f32, wy_rad_s: f32, dt_s: f32) -> (f32, f32) {
        let tf = self.update_3dof(wx_rad_s, wy_rad_s, 0.0, dt_s);
        (tf.offset_u, tf.offset_v)
    }

    /// Feeds one 3-axis angular-velocity sample `(wx, wy, wz)` in `rad/s` over elapsed
    /// `dt_s` and returns the full 3-DOF EIS compensation transform (UV shift + roll).
    pub fn update_3dof(
        &mut self,
        wx_rad_s: f32,
        wy_rad_s: f32,
        wz_rad_s: f32,
        dt_s: f32,
    ) -> EisTransform {
        self.update_3dof_at(wx_rad_s, wy_rad_s, wz_rad_s, dt_s, Instant::now())
    }

    /// Feeds a timestamped 3-axis gyro sample so `sample_at(frame_ts)` can smoothly
    /// interpolate between ~26 Hz D-Bus gyro updates at 60 fps video cadence.
    pub fn update_3dof_at(
        &mut self,
        wx_rad_s: f32,
        wy_rad_s: f32,
        wz_rad_s: f32,
        dt_s: f32,
        ts: Instant,
    ) -> EisTransform {
        if !wx_rad_s.is_finite()
            || !wy_rad_s.is_finite()
            || !wz_rad_s.is_finite()
            || !dt_s.is_finite()
            || dt_s <= 0.0
        {
            return self.current_3dof();
        }
        let dt = dt_s.clamp(0.0005, 0.1);

        // Slow zero-rate bias estimation when handset is nearly stationary.
        if wx_rad_s.abs() < 0.08 && wy_rad_s.abs() < 0.08 && wz_rad_s.abs() < 0.08 {
            let b_alpha = (dt * 0.5).min(0.05);
            self.bias_x += (wx_rad_s - self.bias_x) * b_alpha;
            self.bias_y += (wy_rad_s - self.bias_y) * b_alpha;
            self.bias_z += (wz_rad_s - self.bias_z) * b_alpha;
        }

        let gx = wx_rad_s - self.bias_x;
        let gy = wy_rad_s - self.bias_y;
        let gz = wz_rad_s - self.bias_z;
        self.last_wx = gx;
        self.last_wy = gy;
        self.last_wz = gz;
        self.last_update_ts = Some(ts);

        // Integrate shake displacement into normalized sensor UV + roll angle and apply
        // high-pass exponential leak so intentional slow pans glide naturally.
        let decay = (-dt / self.hp_tau_s.max(0.05)).exp();
        let raw_u = self.offset_u * decay - (gy * dt) / self.fov_rad_x.max(0.12);
        let raw_v = self.offset_v * decay + (gx * dt) / self.fov_rad_y.max(0.12);
        let raw_roll = self.roll_rad * decay - gz * dt;

        // Soft tanh boundary damping prevents harsh hitting of the 1.12x crop wall.
        let lim = self.max_offset.max(0.005);
        let rlim = self.max_roll_rad.max(0.005);
        self.offset_u = lim * (raw_u / lim).tanh();
        self.offset_v = lim * (raw_v / lim).tanh();
        self.roll_rad = rlim * (raw_roll / rlim).tanh();
        self.current_3dof()
    }

    /// Interpolates/predicts the 3-DOF EIS transform at `frame_ts` using bounded
    /// velocity integration since the latest gyro packet (eliminating 26 Hz D-Bus
    /// stairstepping on 60 fps video streams).
    pub fn sample_at(&self, frame_ts: Instant) -> EisTransform {
        let Some(prev_ts) = self.last_update_ts else {
            return self.current_3dof();
        };
        let dt_extra = frame_ts
            .saturating_duration_since(prev_ts)
            .as_secs_f32()
            .min(0.036);
        if dt_extra <= 0.0005 {
            return self.current_3dof();
        }
        // Gentle velocity damping during inter-packet prediction avoids overshoot.
        let pred_gain = 0.65_f32;
        let decay = (-dt_extra / self.hp_tau_s.max(0.05)).exp();
        let raw_u = self.offset_u * decay
            - (self.last_wy * dt_extra * pred_gain) / self.fov_rad_x.max(0.12);
        let raw_v = self.offset_v * decay
            + (self.last_wx * dt_extra * pred_gain) / self.fov_rad_y.max(0.12);
        let raw_roll = self.roll_rad * decay - self.last_wz * dt_extra * pred_gain;
        let lim = self.max_offset.max(0.005);
        let rlim = self.max_roll_rad.max(0.005);
        EisTransform {
            offset_u: lim * (raw_u / lim).tanh(),
            offset_v: lim * (raw_v / lim).tanh(),
            roll_rad: rlim * (raw_roll / rlim).tanh(),
        }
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
    for name in ["in_anglvel_mount_matrix", "mount_matrix", "in_mount_matrix"] {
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
    transform: Arc<Mutex<EisTransform>>,
    fov_params: Arc<Mutex<(f32, f32, f32)>>,
    hw_available: bool,
    handle: Option<JoinHandle<()>>,
}

impl GyroEisController {
    pub fn spawn() -> Self {
        let active = Arc::new(AtomicBool::new(false));
        let stop = Arc::new(AtomicBool::new(false));
        let transform = Arc::new(Mutex::new(EisTransform::default()));
        let fov_params = Arc::new(Mutex::new((24.0_f32, 1.0_f32, 9.0 / 16.0)));

        let dev = IioGyroDevice::discover();
        let hw_available = dev.is_some();

        let handle = dev.map(|gyro| {
            let act_bg = Arc::clone(&active);
            let stop_bg = Arc::clone(&stop);
            let tf_bg = Arc::clone(&transform);
            let fov_bg = Arc::clone(&fov_params);
            thread::spawn(move || {
                let mut filter = GyroEisFilter::default();
                let mut last_ts = Instant::now();
                let mut was_active = false;
                while !stop_bg.load(Ordering::Relaxed) {
                    if !act_bg.load(Ordering::Relaxed) {
                        if was_active {
                            filter.reset();
                            if let Ok(mut g) = tf_bg.lock() {
                                *g = EisTransform::default();
                            }
                            was_active = false;
                        }
                        thread::sleep(Duration::from_millis(80));
                        continue;
                    }
                    if let Ok(fov) = fov_bg.lock() {
                        filter.set_fov_for_lens(fov.0, fov.1, fov.2);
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
                        let tf = filter.update_3dof_at(w[0], w[1], w[2], dt, now);
                        if let Ok(mut g) = tf_bg.lock() {
                            *g = tf;
                        }
                    }
                    thread::sleep(Duration::from_millis(8));
                }
            })
        });

        Self {
            active,
            stop,
            transform,
            fov_params,
            hw_available,
            handle,
        }
    }

    pub fn is_hardware_available(&self) -> bool {
        self.hw_available
    }

    pub fn set_fov_for_lens(&self, equiv_35mm_mm: f32, digital_zoom: f32, aspect_w_over_h: f32) {
        if let Ok(mut g) = self.fov_params.lock() {
            *g = (equiv_35mm_mm, digital_zoom, aspect_w_over_h);
        }
    }

    /// Enables or disables live gyro sampling. Disabling immediately resets offset to `(0, 0)`.
    pub fn set_active(&self, enabled: bool) {
        let prev = self.active.swap(enabled, Ordering::Relaxed);
        if prev && !enabled {
            if let Ok(mut g) = self.transform.lock() {
                *g = EisTransform::default();
            }
        }
    }

    /// Returns the latest compensated `(eis_u, eis_v)` offset, strictly `(0.0, 0.0)` when inactive.
    pub fn current_offset(&self) -> (f32, f32) {
        let tf = self.current_transform();
        (tf.offset_u, tf.offset_v)
    }

    /// Returns the latest compensated 3-DOF EIS transform (`offset_u`, `offset_v`, `roll_rad`).
    pub fn current_transform(&self) -> EisTransform {
        if !self.active.load(Ordering::Relaxed) {
            return EisTransform::default();
        }
        self.transform
            .lock()
            .map(|g| *g)
            .unwrap_or_default()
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

    #[test]
    fn dynamic_lens_fov_and_3dof_roll_with_timestamp_interpolation() {
        let mut f_uw = GyroEisFilter::default();
        f_uw.set_fov_for_lens(15.0, 1.0, 9.0 / 16.0);
        let mut f_main = GyroEisFilter::default();
        f_main.set_fov_for_lens(24.0, 1.0, 9.0 / 16.0);
        let mut f_2x = GyroEisFilter::default();
        f_2x.set_fov_for_lens(24.0, 2.0, 9.0 / 16.0);

        // Wider lens -> larger FOV -> smaller UV shift per radian; zoomed lens -> larger UV shift.
        let t0 = Instant::now();
        let uw = f_uw.update_3dof_at(0.5, 0.5, 0.8, 0.02, t0);
        let main = f_main.update_3dof_at(0.5, 0.5, 0.8, 0.02, t0);
        let z2 = f_2x.update_3dof_at(0.5, 0.5, 0.8, 0.02, t0);
        assert!(uw.offset_u.abs() < main.offset_u.abs());
        assert!(z2.offset_u.abs() > main.offset_u.abs());
        assert!(main.roll_rad.abs() > 0.005 && main.roll_rad.abs() <= EIS_MAX_ROLL_RAD + 1e-6);

        // Inter-packet timestamp interpolation smoothly advances 60fps frame between 26Hz samples.
        let mid = f_main.sample_at(t0 + Duration::from_millis(16));
        assert!(mid.offset_u.abs() > main.offset_u.abs());
        assert!(mid.roll_rad.abs() > main.roll_rad.abs());
    }
}
