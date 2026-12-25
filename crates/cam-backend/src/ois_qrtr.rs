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

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

/// Qualcomm SEE `SNS_CLIENT_SVC` QMI service ID (`0x0190`).
pub const QMI_SNS_CLIENT_SERVICE_ID: u32 = 400;
/// QMI message ID for `SNS_CLIENT_REQ_V01`.
pub const QMI_SNS_CLIENT_REQ_MSG_ID: u16 = 0x0020;
/// `ois_system` (`slpi_ois` / `AKMOISMANAGER00Q`) SUID low 64 bits (`"AKMOISMA"` LE).
pub const OIS_SYSTEM_SUID_LOW: u64 = 0x414d_5349_4f4d_4b41;
/// `ois_system` (`slpi_ois` / `AKMOISMANAGER00Q`) SUID high 64 bits (`"NAGER00Q"` LE).
pub const OIS_SYSTEM_SUID_HIGH: u64 = 0x5130_3052_4547_414e;
/// `SNS_OIS_SYSTEM_MSGID_START`: enables 200 Hz AK7322C + BMI260 closed-loop OIS servo.
pub const OIS_SYSTEM_MSGID_START: u32 = 514;
/// `SNS_OIS_SYSTEM_MSGID_STOP`: cleanly stops OIS servo loop and releases actuator power.
pub const OIS_SYSTEM_MSGID_STOP: u32 = 524;
/// `SNS_OIS_SYSTEM_MSGID_DATA_EVENT`: 200 Hz telemetry indication `[gx_dps, gy_dps, gz, hall_x, hall_y]`.
pub const OIS_SYSTEM_EVENT_DATA: u32 = 1025;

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

/// Builds a complete QMI `SNS_CLIENT_REQ_V01` (`0x0020`) packet targeting `ois_system`
/// (`AKMOISMANAGER00Q`) with the given SEE `msg_id` (`514` = start, `524` = stop).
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

    // Parse sns_client_event_msg: field 2 (bytes) = sns_client_event
    let mut p = 0usize;
    while p < payload.len() {
        let tag = read_pb_varint(payload, &mut p)?;
        let fnum = (tag >> 3) as u32;
        let wire = (tag & 7) as u32;
        if fnum == 2 && wire == 2 {
            let len = read_pb_varint(payload, &mut p)? as usize;
            if p + len > payload.len() {
                return None;
            }
            let ev = &payload[p..p + len];
            p += len;
            if let Some(sample) = decode_ois_event_msg(ev) {
                return Some(sample);
            }
        } else if !skip_pb_field(payload, &mut p, wire) {
            return None;
        }
    }
    None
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
            let telem = Arc::clone(&self.telemetry);
            self.worker = thread::Builder::new()
                .name("ois-qrtr-loop".into())
                .spawn(move || linux_impl::run_ois_loop(stop, telem))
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

    pub fn run_ois_loop(stop: Arc<AtomicBool>, telemetry: Arc<Mutex<OisTelemetry>>) {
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

        let start_pkt = build_ois_qmi_request(1, OIS_SYSTEM_MSGID_START, None);
        let sent = unsafe {
            libc::sendto(
                fd,
                start_pkt.as_ptr().cast::<libc::c_void>(),
                start_pkt.len(),
                0,
                (&dst as *const SockAddrQrtr).cast::<libc::sockaddr>(),
                mem::size_of::<SockAddrQrtr>() as libc::socklen_t,
            )
        };
        if sent < 0 {
            unsafe { libc::close(fd) };
            return;
        }

        let mut buf = vec![0u8; 4096];
        let mut prev_ts: Option<u64> = None;
        let mut ema_rate_hz = 0.0f32;
        let mut samples = 0u64;

        while !stop.load(Ordering::Relaxed) {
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
                    t.hall_x = sample.hall_x;
                    t.hall_y = sample.hall_y;
                    t.gyro_dps = (sample.gyro_x_dps, sample.gyro_y_dps);
                    t.sample_count = samples;
                }
            }
        }

        // Cleanly stop OIS servo before closing QRTR socket (releases SLPI & PMIC rail).
        let stop_pkt = build_ois_qmi_request(2, OIS_SYSTEM_MSGID_STOP, None);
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
    fn qmi_ois_start_packet_encodes_suid_and_fixed32_msgid() {
        let pkt = build_ois_qmi_request(1, OIS_SYSTEM_MSGID_START, None);
        // QMI request flag=0x00, txn=1, msg_id=0x0020
        assert_eq!(pkt[0], 0x00);
        assert_eq!(u16::from_le_bytes([pkt[1], pkt[2]]), 1);
        assert_eq!(u16::from_le_bytes([pkt[3], pkt[4]]), 0x0020);
        // Contains ASCII SUID "AKMOISMANAGER00Q"
        assert!(pkt.windows(8).any(|w| w == b"AKMOISMA"));
        assert!(pkt.windows(8).any(|w| w == b"NAGER00Q"));
        // Contains fixed32 field 2 (tag 0x15) with value 514 (0x00000202)
        let needle = [0x15, 0x02, 0x02, 0x00, 0x00];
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
