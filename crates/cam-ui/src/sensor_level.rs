//! Lightweight live horizon-level & device-orientation poller backed by
//! Denial Mobile's `org.steinerd` (`org.steinerd.Sensors1`) D-Bus service.
//! Gracefully degrades to portrait `0.0°` on hosts without `steinerd`.

use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

#[derive(Clone, Copy, Debug)]
pub struct DeviceAttitude {
    /// Roll angle in degrees (`0.0` = perfectly level portrait/landscape).
    pub roll_deg: f32,
    /// True when `|roll_deg| <= 1.5°` (triggers Realme Yellow level-lock snap).
    pub is_level: bool,
    /// MP4 `rotate` metadata angle matching current physical device orientation
    /// when encoding landscape 16:9 video (`90` upright, `0` left-up, `180` right-up).
    pub video_rotation_deg: u32,
    /// Whether live sensor data is actively flowing.
    pub available: bool,
}

impl Default for DeviceAttitude {
    fn default() -> Self {
        Self {
            roll_deg: 0.0,
            is_level: true,
            video_rotation_deg: 90,
            available: false,
        }
    }
}

pub struct AttitudeMonitor {
    state: Arc<Mutex<DeviceAttitude>>,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl AttitudeMonitor {
    pub fn spawn() -> Self {
        let state = Arc::new(Mutex::new(DeviceAttitude::default()));
        let stop = Arc::new(AtomicBool::new(false));
        let st_bg = Arc::clone(&state);
        let stop_bg = Arc::clone(&stop);

        let handle = thread::spawn(move || {
            // Quick probe: if busctl / org.steinerd is absent, exit quietly.
            let probe = Command::new("busctl")
                .args([
                    "--no-pager",
                    "get-property",
                    "org.steinerd",
                    "/org/steinerd",
                    "org.steinerd.Sensors1",
                    "HasAccel",
                ])
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .output();
            let Ok(out) = probe else {
                return;
            };
            if !out.status.success() || !String::from_utf8_lossy(&out.stdout).contains("true") {
                return;
            }

            let mut smoothed_roll = 0.0_f32;
            while !stop_bg.load(Ordering::Relaxed) {
                let ori = read_orientation().unwrap_or_else(|| "normal".into());
                let video_rot = match ori.as_str() {
                    "left-up" => 0,
                    "right-up" => 180,
                    "bottom-up" => 270,
                    _ => 90,
                };
                if let Some((ax, ay, az)) = read_accel() {
                    let norm = (ax * ax + ay * ay + az * az).sqrt();
                    if norm > 1.0 {
                        // Compute roll relative to the nearest 90-degree gravity axis.
                        let raw_deg = (ax.atan2(ay).to_degrees()) as f32;
                        let nearest_90 = (raw_deg / 90.0).round() * 90.0;
                        let delta = (raw_deg - nearest_90).clamp(-45.0, 45.0);
                        smoothed_roll = smoothed_roll * 0.65 + delta * 0.35;
                    }
                }
                if let Ok(mut g) = st_bg.lock() {
                    g.roll_deg = smoothed_roll;
                    g.is_level = smoothed_roll.abs() <= 1.5;
                    g.video_rotation_deg = video_rot;
                    g.available = true;
                }
                thread::sleep(Duration::from_millis(180));
            }
        });

        Self {
            state,
            stop,
            handle: Some(handle),
        }
    }

    pub fn snapshot(&self) -> DeviceAttitude {
        self.state.lock().map(|g| *g).unwrap_or_default()
    }
}

impl Drop for AttitudeMonitor {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn read_orientation() -> Option<String> {
    let out = Command::new("busctl")
        .args([
            "--no-pager",
            "get-property",
            "org.steinerd",
            "/org/steinerd",
            "org.steinerd.Sensors1",
            "Orientation",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout);
    // Format: `s "normal"`
    let start = s.find('"')? + 1;
    let end = s[start..].find('"')? + start;
    Some(s[start..end].to_string())
}

fn read_accel() -> Option<(f64, f64, f64)> {
    let out = Command::new("busctl")
        .args([
            "--no-pager",
            "get-property",
            "org.steinerd",
            "/org/steinerd",
            "org.steinerd.Sensors1",
            "Acceleration",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout);
    // Format: `(ddd) 0.12 -9.78 0.45`
    let mut parts = s.split_whitespace();
    let _sig = parts.next()?;
    let x = parts.next()?.parse::<f64>().ok()?;
    let y = parts.next()?.parse::<f64>().ok()?;
    let z = parts.next()?.parse::<f64>().ok()?;
    Some((x, y, z))
}
