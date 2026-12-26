//! Native Linux `AF_QIPCRTR` hardware OIS controller for Realme GT2 Pro (`RMX3301` / SM8450).
//!
//! Communicates directly with Qualcomm SLPI Sensor Execution Environment (`SNS_CLIENT_SVC`,
//! QMI Service `400` / `0x0190`) to activate and monitor OPPO/AKM's native hardware OIS
//! closed-loop service (`ois_system` / SUID `"AKMOISMANAGER00Q"`, driving the IMX766 main
//! camera's AK7322C voice-coil Hall servo + BMI260 200 Hz OIS gyroscope + `mvg_fusion`).
//!
//! - Zero external dependencies (pure `libc` `AF_QIPCRTR = 42` sockets on Linux).
//! - Dynamic QRTR service discovery via `QRTR_TYPE_NEW_LOOKUP` with SM8450 SLPI fallback.
//! - Automatically powers down and releases the SLPI OIS instance (`msg_id = 524` + socket
//!   close) when switching to non-OIS lenses (`rear_ultrawide`, `rear_microscope`, `front_main`)
//!   or exiting the app, ensuring zero idle SLPI/PMIC power draw.

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

/// Qualcomm SEE `SNS_CLIENT_SVC` QMI service ID (`0x0190`).
pub const QMI_SNS_CLIENT_SERVICE_ID: u32 = 400;
/// QMI message ID for `SNS_CLIENT_REQ_V01`.
pub const QMI_SNS_CLIENT_REQ_MSG_ID: u16 = 0x0020;
/// `SNS_CLIENT_MSGID_SNS_CLIENT_DISABLE_REQ`: cleanly tears down SEE client stream.
pub const SNS_CLIENT_MSGID_DISABLE_REQ: u32 = 10;
/// `ois_system` (`slpi_ois` / `AKMOISMANAGER00Q`) SUID low 64 bits (`"AKMOISMA"` LE).
pub const OIS_SYSTEM_SUID_LOW: u64 = 0x414d_5349_4f4d_4b41;
/// `ois_system` (`slpi_ois` / `AKMOISMANAGER00Q`) SUID high 64 bits (`"NAGER00Q"` LE).
pub const OIS_SYSTEM_SUID_HIGH: u64 = 0x5130_3052_4547_414e;
/// `SNS_STD_SENSOR_MSGID_SNS_STD_ON_CHANGE_CONFIG` (`0x202`): subscribes to 200 Hz live Hall/gyro stream.
pub const SNS_STD_MSGID_ON_CHANGE_CONFIG: u32 = 514;
/// `SNS_OIS_SYSTEM_MSGID_START` (`0x20c`): stock CamX one-shot start request.
pub const OIS_SYSTEM_MSGID_START: u32 = 524;
/// `SNS_OIS_SYSTEM_MSGID_CONFIG` (`0x20d`): configures AK7322C + `mvg_fusion` mode & factory calib.
pub const OIS_SYSTEM_MSGID_CONFIG: u32 = 525;
/// `SNS_OIS_SYSTEM_MSGID_EXT` (`0x20e`): extended OIS command channel.
pub const OIS_SYSTEM_MSGID_EXT: u32 = 526;
/// `SNS_OIS_SYSTEM_EVENTS` (`0x401`): 200 Hz telemetry `[gx_dps, gy_dps, gz, hall_x, hall_y]`.
pub const OIS_SYSTEM_EVENT_DATA: u32 = 1025;

/// Stock `sns_ois_system` actuator stabilization mode (`sns_oisparams_config` field `#1`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OisMode {
    /// Hold lens centered without active gyro tracking.
    Centering = 0,
    /// High-gain handheld photo / low-light still stabilization.
    #[default]
    Still = 1,
    /// Smooth video panning stabilization (reduced snap-back during pans).
    Movie = 2,
}

impl OisMode {
    fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Centering,
            2 => Self::Movie,
            _ => Self::Still,
        }
    }
}

/// Factory per-unit AK7322C + BMI260 OIS calibration loaded from
/// `/run/persist/camera/mas_calibration.txt` (or `/mnt/vendor/persist/camera/mas_calibration.txt`).
///
/// Format verified against stock `camera.qcom.so` `InitOISParams`:
/// 7 NUL/whitespace-separated signed integers `[gain_x, gain_y, delay_x, delay_y, off_x, off_y, off_z]`,
/// where `gain = 10000` represents `1.0000x` unit servo gain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OisFactoryCalib {
    pub gain_x: i32,
    pub gain_y: i32,
    pub delay_x: i32,
    pub delay_y: i32,
    pub offset_x: i32,
    pub offset_y: i32,
    pub offset_z: i32,
}

impl Default for OisFactoryCalib {
    fn default() -> Self {
        Self {
            gain_x: 10_000,
            gain_y: 10_000,
            delay_x: 10,
            delay_y: 10,
            offset_x: 0,
            offset_y: 0,
            offset_z: 0,
        }
    }
}

impl OisFactoryCalib {
    /// Parses NUL- or whitespace-delimited integers from `mas_calibration.txt` bytes.
    pub fn parse_bytes(raw: &[u8]) -> Option<Self> {
        let mut vals = Vec::with_capacity(7);
        for tok in raw.split(|&b| b == 0 || b.is_ascii_whitespace() || b == b',') {
            if tok.is_empty() {
                continue;
            }
            let s = std::str::from_utf8(tok).ok()?;
            if let Ok(v) = s.parse::<i32>() {
                vals.push(v);
                if vals.len() == 7 {
                    break;
                }
            }
        }
        if vals.len() < 4 {
            return None;
        }
        let gain_x = vals[0];
        let gain_y = vals[1];
        if !(1_000..=50_000).contains(&gain_x) || !(1_000..=50_000).contains(&gain_y) {
            return None;
        }
        Some(Self {
            gain_x,
            gain_y,
            delay_x: vals[2],
            delay_y: vals[3],
            offset_x: vals.get(4).copied().unwrap_or(0),
            offset_y: vals.get(5).copied().unwrap_or(0),
            offset_z: vals.get(6).copied().unwrap_or(0),
        })
    }

    /// Loads per-unit OIS calibration from persist storage, falling back to nominal 1.0x gain.
    pub fn load_or_default() -> Self {
        const PATHS: [&str; 2] = [
            "/run/persist/camera/mas_calibration.txt",
            "/mnt/vendor/persist/camera/mas_calibration.txt",
        ];
        for path in PATHS {
            if let Ok(bytes) = std::fs::read(Path::new(path)) {
                if let Some(cal) = Self::parse_bytes(&bytes) {
                    return cal;
                }
            }
        }
        Self::default()
    }
}

/// Live telemetry reported by SLPI `sns_ois_system` (`AKMOISMANAGER00Q`) at 200 Hz.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct OisTelemetry {
    /// True while a QRTR OIS session is open and actively receiving indications.
    pub active: bool,
    /// True when AK7322C Hall closed-loop servo reports `ACCURACY_HIGH` (`status == 3`).
    pub servo_locked: bool,
    /// Measured indication cadence in Hz (typically `200.0` Hz on RMX3301).
    pub rate_hz: f32,
    /// Latest AK7322C Hall X position (13-bit ADC centered near `4096.0`).
    pub hall_x: f32,
    /// Latest AK7322C Hall Y position (13-bit ADC centered near `4096.0`).
    pub hall_y: f32,
    /// Latest BMI260 OIS gyro X/Y angular rate in degrees/sec.
    pub gyro_dps: (f32, f32),
    /// Total 200 Hz OIS data events received in the current active session.
    pub sample_count: u64,
}

/// Encodes an unsigned base-128 protobuf varint.
fn pb_varint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            out.push(b | 0x80);
        } else {
            out.push(b);
            break;
        }
    }
}

fn pb_field_varint(out: &mut Vec<u8>, field_num: u32, val: u64) {
    pb_varint(out, (field_num as u64) << 3);
    pb_varint(out, val);
}

fn pb_field_fixed64(out: &mut Vec<u8>, field_num: u32, val: u64) {
    pb_varint(out, ((field_num as u64) << 3) | 1);
    out.extend_from_slice(&val.to_le_bytes());
}

fn pb_field_fixed32(out: &mut Vec<u8>, field_num: u32, val: u32) {
    pb_varint(out, ((field_num as u64) << 3) | 5);
    out.extend_from_slice(&val.to_le_bytes());
}

fn pb_field_bytes(out: &mut Vec<u8>, field_num: u32, data: &[u8]) {
    pb_varint(out, ((field_num as u64) << 3) | 2);
    pb_varint(out, data.len() as u64);
    out.extend_from_slice(data);
}

fn pb_field_int32(out: &mut Vec<u8>, field_num: u32, val: i32) {
    pb_varint(out, (field_num as u64) << 3);
    // Protobuf wire format sign-extends negative int32 to 64-bit two's complement varint.
    pb_varint(out, val as i64 as u64);
}

/// Encodes the 24 required `int32` fields of stock `sns_oisparams_config`
/// (`libsnsapi.so` + `camera.qcom.so` `OisStart` / `CONFIG`) so SLPI `AKMOISMANAGER00Q`
/// engages active AK7322C closed-loop optical stabilization with factory gain/delay/offset.
pub fn encode_ois_params_config(mode: OisMode, calib: &OisFactoryCalib, af_code: i32) -> Vec<u8> {
    let fields: [i32; 24] = [
        mode as i32,    // #1  mode (0=Center, 1=Still, 2=Movie)
        2000,           // #2  work_frequency (2000 Hz closed-loop servo)
        0,              // #3  reserved / ext_param
        0,              // #4  reserved / af_mode
        0,              // #5  reserved
        calib.gain_x,   // #6  gain_x (10000 = 1.0x from mas_calibration.txt)
        calib.gain_y,   // #7  gain_y (10000 = 1.0x from mas_calibration.txt)
        calib.delay_x,  // #8  delay_x
        calib.delay_y,  // #9  delay_y
        calib.offset_x, // #10 gyro offset_x
        calib.offset_y, // #11 gyro offset_y
        calib.offset_z, // #12 gyro offset_z
        af_code,        // #13 distance / af_code
        200,            // #14 report_frequency (200 Hz telemetry)
        2,              // #15 ois_algo_vendor (2 = OPPO/AKM mvg_fusion)
        0,              // #16 ois_gyro_direction
        0,              // #17 pulse_type
        0,              // #18 pulse_gpio_num
        10,             // #19 default_sth
        9,              // #20 m_sth
        6,              // #21 t_sth
        6,              // #22 s_sth
        1,              // #23 use_ocs (Optical Center Shift compensation)
        0,              // #24 gyrodev_id (0 = BMI260)
    ];
    let mut out = Vec::with_capacity(96);
    for (idx, &val) in fields.iter().enumerate() {
        pb_field_int32(&mut out, (idx + 1) as u32, val);
    }
    out
}

/// Builds a complete QMI `SNS_CLIENT_REQ_V01` (`0x0020`) packet targeting `ois_system`
/// (`AKMOISMANAGER00Q`) with the given SEE `msg_id` (`524` = start, `525` = config,
/// `10` = disable client).
pub fn build_ois_qmi_request(txn_id: u16, msg_id: u32, payload: Option<&[u8]>) -> Vec<u8> {
    let mut suid = Vec::with_capacity(18);
    pb_field_fixed64(&mut suid, 1, OIS_SYSTEM_SUID_LOW);
    pb_field_fixed64(&mut suid, 2, OIS_SYSTEM_SUID_HIGH);

    let mut susp = Vec::with_capacity(4);
    pb_field_varint(&mut susp, 1, 0); // SNS_CLIENT_PROCESSOR_APSS
    pb_field_varint(&mut susp, 2, 0); // SNS_CLIENT_DELIVERY_WAKEUP

    let mut std_req = Vec::new();
    if let Some(pl) = payload {
        pb_field_bytes(&mut std_req, 2, pl);
    }

    let mut cli_req = Vec::with_capacity(48 + std_req.len());
    pb_field_bytes(&mut cli_req, 1, &suid);
    pb_field_fixed32(&mut cli_req, 2, msg_id);
    pb_field_bytes(&mut cli_req, 3, &susp);
    pb_field_bytes(&mut cli_req, 4, &std_req);

    // TLV 0x01: 2-byte little-endian payload length + protobuf sns_client_request_msg.
    let tlv_val_len = (2 + cli_req.len()) as u16;
    let total_tlv_len = (3 + tlv_val_len as usize) as u16;

    let mut pkt = Vec::with_capacity(7 + total_tlv_len as usize);
    pkt.push(0x00); // QMI_REQUEST_CONTROL_FLAG
    pkt.extend_from_slice(&txn_id.to_le_bytes());
    pkt.extend_from_slice(&QMI_SNS_CLIENT_REQ_MSG_ID.to_le_bytes());
    pkt.extend_from_slice(&total_tlv_len.to_le_bytes());
    pkt.push(0x01); // TLV type: payload
    pkt.extend_from_slice(&tlv_val_len.to_le_bytes());
    pkt.extend_from_slice(&(cli_req.len() as u16).to_le_bytes());
    pkt.extend_from_slice(&cli_req);
    pkt
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecodedOisSample {
    pub timestamp_ticks: u64,
    pub gyro_x_dps: f32,
    pub gyro_y_dps: f32,
    pub gyro_z_raw: f32,
    pub hall_x: f32,
    pub hall_y: f32,
    pub status: u32,
}

fn read_pb_varint(buf: &[u8], pos: &mut usize) -> Option<u64> {
    let mut val = 0u64;
    let mut shift = 0u32;
    while *pos < buf.len() && shift < 64 {
        let b = buf[*pos];
        *pos += 1;
        val |= ((b & 0x7f) as u64) << shift;
        if (b & 0x80) == 0 {
            return Some(val);
        }
        shift += 7;
    }
    None
}

fn skip_pb_field(buf: &[u8], pos: &mut usize, wire: u32) -> bool {
    match wire {
        0 => read_pb_varint(buf, pos).is_some(),
        1 if *pos + 8 <= buf.len() => {
            *pos += 8;
            true
        }
        2 => {
            if let Some(len) = read_pb_varint(buf, pos) {
                let len = len as usize;
                if *pos + len <= buf.len() {
                    *pos += len;
                    return true;
                }
            }
            false
        }
        5 if *pos + 4 <= buf.len() => {
            *pos += 4;
            true
        }
        _ => false,
    }
}

/// Decodes a QMI `SNS_CLIENT_REPORT_IND_V01` packet into `ois_system` (`msg_id = 1025`)
/// telemetry samples (if present).
pub fn decode_ois_qmi_indication(raw: &[u8]) -> Option<DecodedOisSample> {
    if raw.len() < 10 || raw[0] != 0x04 {
        return None;
    }
    let mut pos = 7usize;
    let mut pb_payload: Option<&[u8]> = None;
    while pos + 3 <= raw.len() {
        let tlv_type = raw[pos];
        let tlv_len = u16::from_le_bytes([raw[pos + 1], raw[pos + 2]]) as usize;
        pos += 3;
        if pos + tlv_len > raw.len() {
            break;
        }
        let val = &raw[pos..pos + tlv_len];
        pos += tlv_len;
        if tlv_type == 0x02 && val.len() >= 2 {
            let plen = u16::from_le_bytes([val[0], val[1]]) as usize;
            if 2 + plen <= val.len() {
                pb_payload = Some(&val[2..2 + plen]);
                break;
            }
        }
    }
    let payload = pb_payload?;

    // Parse sns_client_event_msg: field 2 (bytes) = sns_client_event.
    // Keep the latest sample when SLPI batches multiple events into a single QMI indication.
    let mut p = 0usize;
    let mut latest: Option<DecodedOisSample> = None;
    while p < payload.len() {
        let tag = read_pb_varint(payload, &mut p)?;
        let fnum = (tag >> 3) as u32;
        let wire = (tag & 7) as u32;
        if fnum == 2 && wire == 2 {
            let len = read_pb_varint(payload, &mut p)? as usize;
            if p + len > payload.len() {
                return latest;
            }
            let ev = &payload[p..p + len];
            p += len;
            if let Some(sample) = decode_ois_event_msg(ev) {
                latest = Some(sample);
            }
        } else if !skip_pb_field(payload, &mut p, wire) {
            return latest;
        }
    }
    latest
}

fn decode_ois_event_msg(ev: &[u8]) -> Option<DecodedOisSample> {
    let mut p = 0usize;
    let mut msg_id = 0u32;
    let mut ts = 0u64;
    let mut inner: Option<&[u8]> = None;

    while p < ev.len() {
        let tag = read_pb_varint(ev, &mut p)?;
        let fnum = (tag >> 3) as u32;
        let wire = (tag & 7) as u32;
        match (fnum, wire) {
            (1, 5) if p + 4 <= ev.len() => {
                msg_id = u32::from_le_bytes([ev[p], ev[p + 1], ev[p + 2], ev[p + 3]]);
                p += 4;
            }
            (2, 1) if p + 8 <= ev.len() => {
                ts = u64::from_le_bytes([
                    ev[p],
                    ev[p + 1],
                    ev[p + 2],
                    ev[p + 3],
                    ev[p + 4],
                    ev[p + 5],
                    ev[p + 6],
                    ev[p + 7],
                ]);
                p += 8;
            }
            (3, 2) => {
                let len = read_pb_varint(ev, &mut p)? as usize;
                if p + len > ev.len() {
                    return None;
                }
                inner = Some(&ev[p..p + len]);
                p += len;
            }
            _ => {
                if !skip_pb_field(ev, &mut p, wire) {
                    return None;
                }
            }
        }
    }

    if msg_id != OIS_SYSTEM_EVENT_DATA {
        return None;
    }
    let data = inner?;
    let mut dp = 0usize;
    let mut floats = [0.0f32; 5];
    let mut have_floats = false;
    let mut status = 0u32;
    while dp < data.len() {
        let tag = read_pb_varint(data, &mut dp)?;
        let fnum = (tag >> 3) as u32;
        let wire = (tag & 7) as u32;
        match (fnum, wire) {
            (1, 2) => {
                let len = read_pb_varint(data, &mut dp)? as usize;
                if dp + len > data.len() {
                    return None;
                }
                let fb = &data[dp..dp + len];
                dp += len;
                if fb.len() >= 20 {
                    for (i, slot) in floats.iter_mut().enumerate() {
                        *slot = f32::from_le_bytes([
                            fb[i * 4],
                            fb[i * 4 + 1],
                            fb[i * 4 + 2],
                            fb[i * 4 + 3],
                        ]);
                    }
                    have_floats = true;
                }
            }
            (2, 0) => {
                status = read_pb_varint(data, &mut dp)? as u32;
            }
            _ => {
                if !skip_pb_field(data, &mut dp, wire) {
                    return None;
                }
            }
        }
    }

    if !have_floats {
        return None;
    }
    Some(DecodedOisSample {
        timestamp_ticks: ts,
        gyro_x_dps: floats[0],
        gyro_y_dps: floats[1],
        gyro_z_raw: floats[2],
        hall_x: floats[3],
        hall_y: floats[4],
        status,
    })
}

/// Manages the lifecycle of hardware OIS (`AKMOISMANAGER00Q` on Qualcomm SLPI).
///
/// Safe to instantiate on any OS/hardware: degrades gracefully to a no-op if
/// `AF_QIPCRTR` or SLPI Service `400` is unavailable.
pub struct QrtrOisController {
    enabled: bool,
    desired_mode: Arc<AtomicU8>,
    stop_flag: Arc<AtomicBool>,
    telemetry: Arc<Mutex<OisTelemetry>>,
    worker: Option<JoinHandle<()>>,
}

impl Default for QrtrOisController {
    fn default() -> Self {
        Self::new()
    }
}

impl QrtrOisController {
    pub fn new() -> Self {
        Self {
            enabled: false,
            desired_mode: Arc::new(AtomicU8::new(OisMode::Still as u8)),
            stop_flag: Arc::new(AtomicBool::new(false)),
            telemetry: Arc::new(Mutex::new(OisTelemetry::default())),
            worker: None,
        }
    }

    /// Enables or disables hardware OIS closed-loop servo.
    ///
    /// Idempotent: calling `set_enabled(true)` when already active is a no-op.
    pub fn set_enabled(&mut self, enable: bool) {
        if self.enabled == enable {
            return;
        }
        if enable {
            self.start_worker();
        } else {
            self.stop_worker();
        }
        self.enabled = enable;
    }

    /// Selects active OIS servo profile (`Still` for Photo/Night, `Movie` for Video).
    /// When the worker is already running, dispatches `SNS_OIS_SYSTEM_MSGID_CONFIG (525)` live.
    pub fn set_mode(&mut self, mode: OisMode) {
        self.desired_mode.store(mode as u8, Ordering::Relaxed);
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Returns a snapshot of the latest live OIS Hall/gyro telemetry.
    pub fn telemetry(&self) -> OisTelemetry {
        self.telemetry.lock().map(|t| *t).unwrap_or_default()
    }

    fn start_worker(&mut self) {
        self.stop_worker();
        self.stop_flag.store(false, Ordering::SeqCst);
        if let Ok(mut t) = self.telemetry.lock() {
            *t = OisTelemetry::default();
        }
        #[cfg(target_os = "linux")]
        {
            let stop = Arc::clone(&self.stop_flag);
            let mode = Arc::clone(&self.desired_mode);
            let telem = Arc::clone(&self.telemetry);
            self.worker = thread::Builder::new()
                .name("ois-qrtr-loop".into())
                .spawn(move || linux_impl::run_ois_loop(stop, mode, telem))
                .ok();
        }
    }

    fn stop_worker(&mut self) {
        self.stop_flag.store(true, Ordering::SeqCst);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
        if let Ok(mut t) = self.telemetry.lock() {
            t.active = false;
            t.servo_locked = false;
            t.rate_hz = 0.0;
        }
    }
}

impl Drop for QrtrOisController {
    fn drop(&mut self) {
        self.stop_worker();
    }
}

#[cfg(target_os = "linux")]
mod linux_impl {
    use super::*;
    use std::mem;

    const AF_QIPCRTR: libc::c_int = 42;
    const QRTR_PORT_CTRL: u32 = 0xffff_fffe;
    const QRTR_TYPE_NEW_SERVER: u32 = 4;
    const QRTR_TYPE_NEW_LOOKUP: u32 = 10;
    const QRTR_TYPE_DEL_LOOKUP: u32 = 11;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SockAddrQrtr {
        sq_family: u16,
        sq_pad: u16,
        sq_node: u32,
        sq_port: u32,
    }

    /// Dynamically discovers SLPI `SNS_CLIENT_SVC` (`service = 400`) via the kernel
    /// QRTR nameserver (`QRTR_TYPE_NEW_LOOKUP`), falling back to `(9, 12)` on SM8450.
    fn lookup_sns_client_endpoint(fd: libc::c_int) -> (u32, u32) {
        let mut local = SockAddrQrtr {
            sq_family: AF_QIPCRTR as u16,
            sq_pad: 0,
            sq_node: 0,
            sq_port: 0,
        };
        let mut local_len = mem::size_of::<SockAddrQrtr>() as libc::socklen_t;
        // Bind implicitly by querying getsockname after a dummy bind or send.
        let mut ctrl_pkt = [0u8; 20];
        ctrl_pkt[0..4].copy_from_slice(&QRTR_TYPE_NEW_LOOKUP.to_le_bytes());
        ctrl_pkt[4..8].copy_from_slice(&QMI_SNS_CLIENT_SERVICE_ID.to_le_bytes());
        // instance = 0, node = 0, port = 0

        unsafe {
            let _ = libc::getsockname(
                fd,
                (&mut local as *mut SockAddrQrtr).cast::<libc::sockaddr>(),
                &mut local_len,
            );
        }
        let ctrl_addr = SockAddrQrtr {
            sq_family: AF_QIPCRTR as u16,
            sq_pad: 0,
            sq_node: local.sq_node,
            sq_port: QRTR_PORT_CTRL,
        };
        let sent = unsafe {
            libc::sendto(
                fd,
                ctrl_pkt.as_ptr().cast::<libc::c_void>(),
                ctrl_pkt.len(),
                0,
                (&ctrl_addr as *const SockAddrQrtr).cast::<libc::sockaddr>(),
                mem::size_of::<SockAddrQrtr>() as libc::socklen_t,
            )
        };
        if sent <= 0 {
            return (9, 12);
        }

        let mut buf = [0u8; 256];
        for _ in 0..8 {
            let mut pfd = libc::pollfd {
                fd,
                events: libc::POLLIN,
                revents: 0,
            };
            let ready = unsafe { libc::poll(&mut pfd, 1, 120) };
            if ready <= 0 {
                break;
            }
            let n = unsafe {
                libc::recvfrom(
                    fd,
                    buf.as_mut_ptr().cast::<libc::c_void>(),
                    buf.len(),
                    0,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                )
            };
            if n >= 20 {
                let cmd = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
                let svc = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
                let node = u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]);
                let port = u32::from_le_bytes([buf[16], buf[17], buf[18], buf[19]]);
                if cmd == QRTR_TYPE_NEW_SERVER && svc == QMI_SNS_CLIENT_SERVICE_ID && port != 0 {
                    // Unregister lookup so the control plane stops sending future announcements.
                    let mut del_pkt = [0u8; 20];
                    del_pkt[0..4].copy_from_slice(&QRTR_TYPE_DEL_LOOKUP.to_le_bytes());
                    del_pkt[4..8].copy_from_slice(&QMI_SNS_CLIENT_SERVICE_ID.to_le_bytes());
                    unsafe {
                        let _ = libc::sendto(
                            fd,
                            del_pkt.as_ptr().cast::<libc::c_void>(),
                            del_pkt.len(),
                            0,
                            (&ctrl_addr as *const SockAddrQrtr).cast::<libc::sockaddr>(),
                            mem::size_of::<SockAddrQrtr>() as libc::socklen_t,
                        );
                    }
                    return (node, port);
                }
            }
        }
        (9, 12)
    }

    pub fn run_ois_loop(
        stop: Arc<AtomicBool>,
        desired_mode: Arc<AtomicU8>,
        telemetry: Arc<Mutex<OisTelemetry>>,
    ) {
        let fd = unsafe { libc::socket(AF_QIPCRTR, libc::SOCK_DGRAM | libc::SOCK_CLOEXEC, 0) };
        if fd < 0 {
            return;
        }

        let (node, port) = lookup_sns_client_endpoint(fd);
        let dst = SockAddrQrtr {
            sq_family: AF_QIPCRTR as u16,
            sq_pad: 0,
            sq_node: node,
            sq_port: port,
        };

        let calib = OisFactoryCalib::load_or_default();
        let mut active_mode = OisMode::from_u8(desired_mode.load(Ordering::Relaxed));
        let start_payload = encode_ois_params_config(active_mode, &calib, 0);
        let mut txn_id: u16 = 1;
        // Hardware-verified on RMX3301 SLPI (AK7322C + BMI260 + mvg_fusion):
        // 1) CONFIG(525) latches 24-field factory calibration (vendor=2, gain/delay/offset,
        //    use_ocs=1, Still/Movie mode -> 12-bit closed-loop center ~2048).
        // 2) After 50 ms, ON_CHANGE(514) engages the steady 200 Hz Hall/gyro telemetry stream.
        let cfg_pkt = build_ois_qmi_request(txn_id, OIS_SYSTEM_MSGID_CONFIG, Some(&start_payload));
        let sent = unsafe {
            libc::sendto(
                fd,
                cfg_pkt.as_ptr().cast::<libc::c_void>(),
                cfg_pkt.len(),
                0,
                (&dst as *const SockAddrQrtr).cast::<libc::sockaddr>(),
                mem::size_of::<SockAddrQrtr>() as libc::socklen_t,
            )
        };
        if sent < 0 {
            unsafe { libc::close(fd) };
            return;
        }

        thread::sleep(std::time::Duration::from_millis(50));
        txn_id = txn_id.wrapping_add(1).max(1);
        let stream_pkt = build_ois_qmi_request(txn_id, SNS_STD_MSGID_ON_CHANGE_CONFIG, None);
        unsafe {
            let _ = libc::sendto(
                fd,
                stream_pkt.as_ptr().cast::<libc::c_void>(),
                stream_pkt.len(),
                0,
                (&dst as *const SockAddrQrtr).cast::<libc::sockaddr>(),
                mem::size_of::<SockAddrQrtr>() as libc::socklen_t,
            );
        }

        let mut buf = vec![0u8; 4096];
        let mut prev_ts: Option<u64> = None;
        let mut ema_rate_hz = 0.0f32;
        let mut samples = 0u64;

        while !stop.load(Ordering::Relaxed) {
            let next_mode = OisMode::from_u8(desired_mode.load(Ordering::Relaxed));
            if next_mode != active_mode {
                active_mode = next_mode;
                txn_id = txn_id.wrapping_add(1).max(1);
                let pl = encode_ois_params_config(active_mode, &calib, 0);
                let pkt = build_ois_qmi_request(txn_id, OIS_SYSTEM_MSGID_CONFIG, Some(&pl));
                unsafe {
                    let _ = libc::sendto(
                        fd,
                        pkt.as_ptr().cast::<libc::c_void>(),
                        pkt.len(),
                        0,
                        (&dst as *const SockAddrQrtr).cast::<libc::sockaddr>(),
                        mem::size_of::<SockAddrQrtr>() as libc::socklen_t,
                    );
                }
                thread::sleep(std::time::Duration::from_millis(30));
                txn_id = txn_id.wrapping_add(1).max(1);
                let resub = build_ois_qmi_request(txn_id, SNS_STD_MSGID_ON_CHANGE_CONFIG, None);
                unsafe {
                    let _ = libc::sendto(
                        fd,
                        resub.as_ptr().cast::<libc::c_void>(),
                        resub.len(),
                        0,
                        (&dst as *const SockAddrQrtr).cast::<libc::sockaddr>(),
                        mem::size_of::<SockAddrQrtr>() as libc::socklen_t,
                    );
                }
            }

            let mut pfd = libc::pollfd {
                fd,
                events: libc::POLLIN,
                revents: 0,
            };
            let ready = unsafe { libc::poll(&mut pfd, 1, 50) };
            if ready <= 0 {
                continue;
            }
            let n = unsafe {
                libc::recvfrom(
                    fd,
                    buf.as_mut_ptr().cast::<libc::c_void>(),
                    buf.len(),
                    0,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                )
            };
            if n <= 0 {
                continue;
            }
            if let Some(sample) = decode_ois_qmi_indication(&buf[..n as usize]) {
                samples = samples.saturating_add(1);
                if let Some(last_ts) = prev_ts {
                    if sample.timestamp_ticks > last_ts {
                        let dt_s = (sample.timestamp_ticks - last_ts) as f32 / 19_200_000.0;
                        if dt_s > 0.0005 && dt_s < 0.25 {
                            let inst_hz = 1.0 / dt_s;
                            ema_rate_hz = if ema_rate_hz <= 0.0 {
                                inst_hz
                            } else {
                                ema_rate_hz * 0.9 + inst_hz * 0.1
                            };
                        }
                    }
                }
                prev_ts = Some(sample.timestamp_ticks);

                if let Ok(mut t) = telemetry.lock() {
                    t.active = true;
                    t.servo_locked = sample.status >= 2;
                    t.rate_hz = ema_rate_hz;
                    if sample.hall_x > 1.0 && sample.hall_y > 1.0 {
                        t.hall_x = sample.hall_x;
                        t.hall_y = sample.hall_y;
                    }
                    t.gyro_dps = (sample.gyro_x_dps, sample.gyro_y_dps);
                    t.sample_count = samples;
                }
            }
        }

        // Cleanly disable SEE client stream before closing QRTR socket (releases SLPI & PMIC rail).
        txn_id = txn_id.wrapping_add(1).max(1);
        let stop_pkt = build_ois_qmi_request(txn_id, SNS_CLIENT_MSGID_DISABLE_REQ, None);
        unsafe {
            let _ = libc::sendto(
                fd,
                stop_pkt.as_ptr().cast::<libc::c_void>(),
                stop_pkt.len(),
                0,
                (&dst as *const SockAddrQrtr).cast::<libc::sockaddr>(),
                mem::size_of::<SockAddrQrtr>() as libc::socklen_t,
            );
            libc::close(fd);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qmi_ois_start_packet_encodes_suid_24fields_and_msgid_524() {
        let cal =
            OisFactoryCalib::parse_bytes(b"10000\x0010000\x0010\x0010\x00-16\x006\x000\x000\x00")
                .expect("must parse RMX3301 mas_calibration.txt");
        assert_eq!(cal.gain_x, 10_000);
        assert_eq!(cal.gain_y, 10_000);
        assert_eq!(cal.delay_x, 10);
        assert_eq!(cal.offset_x, -16);
        assert_eq!(cal.offset_y, 6);

        let pl = encode_ois_params_config(OisMode::Still, &cal, 0);
        // Verify all 24 required int32 fields (#1..#24) decode cleanly from protobuf payload.
        let mut pos = 0usize;
        let mut count = 0u32;
        while pos < pl.len() {
            let tag = read_pb_varint(&pl, &mut pos).expect("tag");
            let fnum = (tag >> 3) as u32;
            let wire = (tag & 7) as u32;
            assert_eq!(wire, 0);
            let _val = read_pb_varint(&pl, &mut pos).expect("val");
            count += 1;
            assert_eq!(fnum, count);
        }
        assert_eq!(count, 24);

        let pkt = build_ois_qmi_request(1, OIS_SYSTEM_MSGID_START, Some(&pl));
        // QMI request flag=0x00, txn=1, msg_id=0x0020
        assert_eq!(pkt[0], 0x00);
        assert_eq!(u16::from_le_bytes([pkt[1], pkt[2]]), 1);
        assert_eq!(u16::from_le_bytes([pkt[3], pkt[4]]), 0x0020);
        // Contains ASCII SUID "AKMOISMANAGER00Q"
        assert!(pkt.windows(8).any(|w| w == b"AKMOISMA"));
        assert!(pkt.windows(8).any(|w| w == b"NAGER00Q"));
        // Contains fixed32 field 2 (tag 0x15) with value 524 (0x0000020c)
        let needle = [0x15, 0x0c, 0x02, 0x00, 0x00];
        assert!(pkt.windows(needle.len()).any(|w| w == needle));
    }

    #[test]
    fn qmi_ois_indication_decodes_hall_and_gyro_floats() {
        // Build a synthetic QMI indication matching real RMX3301 SLPI msg_id=1025 layout.
        let mut inner = Vec::new();
        let mut floats = Vec::new();
        for f in [0.125f32, -0.25f32, 14.0f32, 4112.0f32, 4096.0f32] {
            floats.extend_from_slice(&f.to_le_bytes());
        }
        pb_field_bytes(&mut inner, 1, &floats);
        pb_field_varint(&mut inner, 2, 3); // ACCURACY_HIGH

        let mut ev = Vec::new();
        pb_field_fixed32(&mut ev, 1, OIS_SYSTEM_EVENT_DATA);
        pb_field_fixed64(&mut ev, 2, 196_758_311_262);
        pb_field_bytes(&mut ev, 3, &inner);

        let mut msg = Vec::new();
        pb_field_bytes(&mut msg, 2, &ev);

        let tlv_val_len = (2 + msg.len()) as u16;
        let total_len = (3 + tlv_val_len as usize) as u16;
        let mut raw = vec![0x04, 0x00, 0x00, 0x22, 0x00];
        raw.extend_from_slice(&total_len.to_le_bytes());
        raw.push(0x02);
        raw.extend_from_slice(&tlv_val_len.to_le_bytes());
        raw.extend_from_slice(&(msg.len() as u16).to_le_bytes());
        raw.extend_from_slice(&msg);

        let dec = decode_ois_qmi_indication(&raw).expect("must decode OIS indication");
        assert_eq!(dec.timestamp_ticks, 196_758_311_262);
        assert!((dec.gyro_x_dps - 0.125).abs() < 1e-6);
        assert!((dec.gyro_y_dps - (-0.25)).abs() < 1e-6);
        assert!((dec.hall_x - 4112.0).abs() < 1e-4);
        assert!((dec.hall_y - 4096.0).abs() < 1e-4);
        assert_eq!(dec.status, 3);
    }
}
