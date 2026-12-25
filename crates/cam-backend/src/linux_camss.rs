//! Live Linux Media Controller + V4L2 multi-planar capture backend for
//! Qualcomm SM8450 `qcom-camss` (and compatible Media Controller pipelines).

use crate::v4l2_mc::bayer_to_mbus_code_10;
use crate::{BackendError, CaptureControls, DmabufBindOutcome, StreamFormat};
use cam_core::{CameraProfile, DeviceProfile, RawFrame, StreamIntent};
use std::ffi::CStr;
use std::fs::{File, OpenOptions};
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::fs::FileTypeExt;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

const LNK_FL_ENABLED: u32 = 1;
const LNK_FL_IMMUTABLE: u32 = 2;
const LNK_FL_LINK_TYPE: u32 = 0xf << 28;
const LNK_FL_DATA_LINK: u32 = 0;
const LNK_FL_INTERFACE_LINK: u32 = 1 << 28;

const SUBDEV_FORMAT_ACTIVE: u32 = 1;
const V4L2_SEL_TGT_CROP: u32 = 0x0000;
const FIELD_NONE: u32 = 1;
const BUF_TYPE_VIDEO_CAPTURE_MPLANE: u32 = 9;
const MEMORY_MMAP: u32 = 1;
const CTRL_TYPE_INTEGER64: u32 = 5;
const CTRL_WHICH_CUR_VAL: u32 = 0;

const CID_EXPOSURE: u32 = 0x0098_0911;
const CID_FOCUS_ABSOLUTE: u32 = 0x009a_090a;
const CID_VBLANK: u32 = 0x009e_0901;
const CID_HBLANK: u32 = 0x009e_0902;
const CID_ANALOGUE_GAIN: u32 = 0x009e_0903;
const CID_PIXEL_RATE: u32 = 0x009f_0902;

const CAPTURE_BUFFERS: u32 = 4;
const POLL_TIMEOUT_MS: i32 = 2000;

const fn iowr(kind: u8, nr: u8, size: usize) -> libc::c_ulong {
    (3 << 30)
        | ((size as libc::c_ulong) << 16)
        | ((kind as libc::c_ulong) << 8)
        | nr as libc::c_ulong
}

const fn iow(kind: u8, nr: u8, size: usize) -> libc::c_ulong {
    (1 << 30)
        | ((size as libc::c_ulong) << 16)
        | ((kind as libc::c_ulong) << 8)
        | nr as libc::c_ulong
}

fn ioctl_call<T>(file: &File, request: libc::c_ulong, arg: &mut T) -> io::Result<()> {
    loop {
        let rc = unsafe { libc::ioctl(file.as_raw_fd(), request, arg as *mut T) };
        if rc >= 0 {
            return Ok(());
        }
        let err = io::Error::last_os_error();
        if err.kind() != io::ErrorKind::Interrupted {
            return Err(err);
        }
    }
}

fn open_rw(path: &Path) -> io::Result<File> {
    OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", path.display())))
}

#[repr(C)]
struct MediaDeviceInfo {
    driver: [u8; 16],
    model: [u8; 32],
    serial: [u8; 40],
    bus_info: [u8; 32],
    media_version: u32,
    hw_revision: u32,
    driver_version: u32,
    reserved: [u32; 31],
}

#[repr(C)]
#[derive(Default)]
struct MediaTopology {
    topology_version: u64,
    num_entities: u32,
    reserved1: u32,
    ptr_entities: u64,
    num_interfaces: u32,
    reserved2: u32,
    ptr_interfaces: u64,
    num_pads: u32,
    reserved3: u32,
    ptr_pads: u64,
    num_links: u32,
    reserved4: u32,
    ptr_links: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MediaV2Entity {
    id: u32,
    name: [u8; 64],
    function: u32,
    flags: u32,
    reserved: [u32; 5],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MediaV2Interface {
    id: u32,
    intf_type: u32,
    flags: u32,
    reserved: [u32; 9],
    major: u32,
    minor: u32,
    raw: [u32; 14],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MediaV2Pad {
    id: u32,
    entity_id: u32,
    flags: u32,
    index: u32,
    reserved: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MediaV2Link {
    id: u32,
    source_id: u32,
    sink_id: u32,
    flags: u32,
    reserved: [u32; 6],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MediaPadDesc {
    entity: u32,
    index: u16,
    flags: u32,
    reserved: [u32; 2],
}

#[repr(C)]
struct MediaLinkDesc {
    source: MediaPadDesc,
    sink: MediaPadDesc,
    flags: u32,
    reserved: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct V4l2MbusFormat {
    width: u32,
    height: u32,
    code: u32,
    field: u32,
    colorspace: u32,
    ycbcr_enc: u16,
    quantization: u16,
    xfer_func: u16,
    flags: u16,
    reserved: [u16; 10],
}

#[repr(C)]
#[derive(Default)]
struct V4l2SubdevFormat {
    which: u32,
    pad: u32,
    format: V4l2MbusFormat,
    stream: u32,
    reserved: [u32; 7],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct V4l2Rect {
    left: i32,
    top: i32,
    width: u32,
    height: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct V4l2SubdevSelection {
    which: u32,
    pad: u32,
    target: u32,
    flags: u32,
    r: V4l2Rect,
    stream: u32,
    reserved: [u32; 7],
}

#[repr(C)]
#[derive(Default)]
struct V4l2SubdevFrameSizeEnum {
    index: u32,
    pad: u32,
    code: u32,
    min_width: u32,
    max_width: u32,
    min_height: u32,
    max_height: u32,
    which: u32,
    stream: u32,
    reserved: [u32; 7],
}

#[repr(C)]
struct V4l2QueryExtCtrl {
    id: u32,
    kind: u32,
    name: [u8; 32],
    minimum: i64,
    maximum: i64,
    step: u64,
    default_value: i64,
    flags: u32,
    elem_size: u32,
    elems: u32,
    nr_of_dims: u32,
    dims: [u32; 4],
    reserved: [u32; 32],
}

#[repr(C, packed)]
struct V4l2ExtControl {
    id: u32,
    size: u32,
    reserved2: u32,
    value: [u8; 8],
}

#[repr(C)]
struct V4l2ExtControls {
    which: u32,
    count: u32,
    error_idx: u32,
    request_fd: i32,
    reserved: u32,
    controls: *mut V4l2ExtControl,
}

#[repr(C)]
struct V4l2Control {
    id: u32,
    value: i32,
}

#[repr(C, packed)]
#[derive(Clone, Copy, Default)]
struct V4l2PlanePixFormat {
    sizeimage: u32,
    bytesperline: u32,
    reserved: [u16; 6],
}

#[repr(C, packed)]
#[derive(Clone, Copy, Default)]
struct V4l2PixFormatMplane {
    width: u32,
    height: u32,
    pixelformat: u32,
    field: u32,
    colorspace: u32,
    planes: [V4l2PlanePixFormat; 8],
    num_planes: u8,
    flags: u8,
    ycbcr_enc: u8,
    quantization: u8,
    xfer_func: u8,
    reserved: [u8; 7],
}

#[repr(C)]
struct V4l2Format {
    kind: u32,
    _pad: u32,
    pix: V4l2PixFormatMplane,
    _rest: [u8; 200 - std::mem::size_of::<V4l2PixFormatMplane>()],
    _align: [u64; 0],
}

#[repr(C)]
#[derive(Default)]
struct V4l2RequestBuffers {
    count: u32,
    kind: u32,
    memory: u32,
    capabilities: u32,
    flags: u8,
    reserved: [u8; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct V4l2Plane {
    bytesused: u32,
    length: u32,
    mem_offset: u64,
    data_offset: u32,
    reserved: [u32; 11],
}

#[repr(C)]
struct V4l2Buffer {
    index: u32,
    kind: u32,
    bytesused: u32,
    flags: u32,
    field: u32,
    timestamp: libc::timeval,
    timecode: [u32; 4],
    sequence: u32,
    memory: u32,
    planes: *mut V4l2Plane,
    length: u32,
    reserved2: u32,
    request_fd: i32,
}

#[repr(C)]
#[derive(Default)]
struct V4l2ExportBuffer {
    kind: u32,
    index: u32,
    plane: u32,
    flags: u32,
    fd: i32,
    reserved: [u32; 11],
}

const MEDIA_IOC_DEVICE_INFO: libc::c_ulong =
    iowr(b'|', 0x00, std::mem::size_of::<MediaDeviceInfo>());
const MEDIA_IOC_SETUP_LINK: libc::c_ulong = iowr(b'|', 0x03, std::mem::size_of::<MediaLinkDesc>());
const MEDIA_IOC_G_TOPOLOGY: libc::c_ulong = iowr(b'|', 0x04, std::mem::size_of::<MediaTopology>());

const VIDIOC_SUBDEV_G_FMT: libc::c_ulong = iowr(b'V', 4, std::mem::size_of::<V4l2SubdevFormat>());
const VIDIOC_SUBDEV_S_FMT: libc::c_ulong = iowr(b'V', 5, std::mem::size_of::<V4l2SubdevFormat>());
const VIDIOC_SUBDEV_S_SELECTION: libc::c_ulong =
    iowr(b'V', 62, std::mem::size_of::<V4l2SubdevSelection>());
const VIDIOC_SUBDEV_ENUM_FRAME_SIZE: libc::c_ulong =
    iowr(b'V', 74, std::mem::size_of::<V4l2SubdevFrameSizeEnum>());
const VIDIOC_S_FMT: libc::c_ulong = iowr(b'V', 5, std::mem::size_of::<V4l2Format>());
const VIDIOC_REQBUFS: libc::c_ulong = iowr(b'V', 8, std::mem::size_of::<V4l2RequestBuffers>());
const VIDIOC_QUERYBUF: libc::c_ulong = iowr(b'V', 9, std::mem::size_of::<V4l2Buffer>());
const VIDIOC_QBUF: libc::c_ulong = iowr(b'V', 15, std::mem::size_of::<V4l2Buffer>());
const VIDIOC_EXPBUF: libc::c_ulong = iowr(b'V', 16, std::mem::size_of::<V4l2ExportBuffer>());
const VIDIOC_DQBUF: libc::c_ulong = iowr(b'V', 17, std::mem::size_of::<V4l2Buffer>());
const VIDIOC_STREAMON: libc::c_ulong = iow(b'V', 18, std::mem::size_of::<i32>());
const VIDIOC_STREAMOFF: libc::c_ulong = iow(b'V', 19, std::mem::size_of::<i32>());
const VIDIOC_S_CTRL: libc::c_ulong = iowr(b'V', 28, std::mem::size_of::<V4l2Control>());
const VIDIOC_G_EXT_CTRLS: libc::c_ulong = iowr(b'V', 71, std::mem::size_of::<V4l2ExtControls>());
const VIDIOC_QUERY_EXT_CTRL: libc::c_ulong =
    iowr(b'V', 103, std::mem::size_of::<V4l2QueryExtCtrl>());

const _: () = assert!(std::mem::size_of::<MediaDeviceInfo>() == 256);
const _: () = assert!(std::mem::size_of::<MediaTopology>() == 72);
const _: () = assert!(std::mem::size_of::<MediaV2Entity>() == 96);
const _: () = assert!(std::mem::size_of::<MediaV2Interface>() == 112);
const _: () = assert!(std::mem::size_of::<MediaV2Pad>() == 32);
const _: () = assert!(std::mem::size_of::<MediaV2Link>() == 40);
const _: () = assert!(std::mem::size_of::<MediaLinkDesc>() == 52);
const _: () = assert!(std::mem::size_of::<V4l2SubdevFormat>() == 88);
const _: () = assert!(std::mem::size_of::<V4l2SubdevSelection>() == 64);
const _: () = assert!(std::mem::size_of::<V4l2Format>() == 208);
const _: () = assert!(std::mem::size_of::<V4l2Buffer>() == 88);
const _: () = assert!(std::mem::size_of::<V4l2Plane>() == 64);
const _: () = assert!(std::mem::size_of::<V4l2ExportBuffer>() == 64);

fn cstr_text(bytes: &[u8]) -> String {
    CStr::from_bytes_until_nul(bytes)
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default()
}

fn char_dev_node(major: u32, minor: u32) -> Option<PathBuf> {
    if major == 0 && minor == 0 {
        return None;
    }
    let link = PathBuf::from(format!("/dev/char/{major}:{minor}"));
    if let Ok(path) = std::fs::canonicalize(&link) {
        return Some(path);
    }
    let wanted = libc::makedev(major, minor);
    std::fs::read_dir("/dev").ok()?.flatten().find_map(|entry| {
        use std::os::unix::fs::MetadataExt;
        let meta = entry.metadata().ok()?;
        (meta.file_type().is_char_device() && meta.rdev() == wanted).then(|| entry.path())
    })
}

fn media_devices() -> Vec<PathBuf> {
    let mut devs: Vec<(u32, PathBuf)> = std::fs::read_dir("/dev")
        .map(|entries| {
            entries
                .flatten()
                .filter_map(|entry| {
                    let name = entry.file_name();
                    let idx = name.to_str()?.strip_prefix("media")?.parse().ok()?;
                    Some((idx, entry.path()))
                })
                .collect()
        })
        .unwrap_or_default();
    devs.sort();
    devs.into_iter().map(|(_, p)| p).collect()
}

#[derive(Clone, Debug)]
struct LiveEntity {
    id: u32,
    name: String,
    node: Option<PathBuf>,
}

#[derive(Clone, Copy)]
struct LivePad {
    id: u32,
    entity: u32,
    index: u16,
}

#[derive(Clone, Copy)]
struct LiveLink {
    source: u32,
    sink: u32,
    flags: u32,
}

struct LiveMediaGraph {
    media: File,
    driver: String,
    entities: Vec<LiveEntity>,
    pads: Vec<LivePad>,
    links: Vec<LiveLink>,
}

impl LiveMediaGraph {
    fn open_driver(target_driver: &str) -> io::Result<Self> {
        for path in media_devices() {
            if let Ok(graph) = Self::open_path(&path) {
                if graph.driver == target_driver {
                    return Ok(graph);
                }
            }
        }
        Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("no /dev/media* device with driver '{target_driver}'"),
        ))
    }

    fn open_path(path: &Path) -> io::Result<Self> {
        let media = open_rw(path)?;
        let mut info: MediaDeviceInfo = unsafe { std::mem::zeroed() };
        ioctl_call(&media, MEDIA_IOC_DEVICE_INFO, &mut info)?;
        let driver = cstr_text(&info.driver);

        let (raw_entities, raw_interfaces, raw_pads, raw_links) = loop {
            let mut topo = MediaTopology::default();
            ioctl_call(&media, MEDIA_IOC_G_TOPOLOGY, &mut topo)?;
            let ver = topo.topology_version;
            let mut entities =
                vec![unsafe { std::mem::zeroed::<MediaV2Entity>() }; topo.num_entities as usize];
            let mut interfaces = vec![
                unsafe { std::mem::zeroed::<MediaV2Interface>() };
                topo.num_interfaces as usize
            ];
            let mut pads = vec![MediaV2Pad::default(); topo.num_pads as usize];
            let mut links = vec![MediaV2Link::default(); topo.num_links as usize];
            topo.ptr_entities = entities.as_mut_ptr() as u64;
            topo.ptr_interfaces = interfaces.as_mut_ptr() as u64;
            topo.ptr_pads = pads.as_mut_ptr() as u64;
            topo.ptr_links = links.as_mut_ptr() as u64;
            ioctl_call(&media, MEDIA_IOC_G_TOPOLOGY, &mut topo)?;
            if topo.topology_version == ver {
                break (entities, interfaces, pads, links);
            }
        };

        let node_for_entity = |entity_id: u32| {
            raw_links
                .iter()
                .filter(|l| {
                    (l.flags & LNK_FL_LINK_TYPE) == LNK_FL_INTERFACE_LINK && l.sink_id == entity_id
                })
                .find_map(|l| raw_interfaces.iter().find(|i| i.id == l.source_id))
                .and_then(|i| char_dev_node(i.major, i.minor))
        };

        let entities = raw_entities
            .into_iter()
            .map(|e| LiveEntity {
                id: e.id,
                name: cstr_text(&e.name),
                node: node_for_entity(e.id),
            })
            .collect();

        let pads = raw_pads
            .into_iter()
            .map(|p| LivePad {
                id: p.id,
                entity: p.entity_id,
                index: p.index as u16,
            })
            .collect();

        let links = raw_links
            .into_iter()
            .map(|l| LiveLink {
                source: l.source_id,
                sink: l.sink_id,
                flags: l.flags,
            })
            .collect();

        Ok(Self {
            media,
            driver,
            entities,
            pads,
            links,
        })
    }

    /// Resolves an entity by exact name, or by `<prefix> ` (for I2C suffixes
    /// like `imx766 4-0010` or `ak7375 4-000c`).
    fn find_entity(&self, wanted: &str) -> io::Result<&LiveEntity> {
        if let Some(e) = self.entities.iter().find(|e| e.name == wanted) {
            return Ok(e);
        }
        let prefix = format!("{wanted} ");
        if let Some(e) = self.entities.iter().find(|e| e.name.starts_with(&prefix)) {
            return Ok(e);
        }
        // Compatibility alias between ak7377 and ak7375 kernel driver names.
        if wanted == "ak7377" {
            if let Some(e) = self.entities.iter().find(|e| e.name.starts_with("ak7375 ")) {
                return Ok(e);
            }
        }
        Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("media entity '{wanted}' not found in {}", self.driver),
        ))
    }

    fn open_node(&self, wanted: &str) -> io::Result<File> {
        let entity = self.find_entity(wanted)?;
        let node = entity.node.as_deref().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::NotFound,
                format!("media entity '{}' has no /dev node", entity.name),
            )
        })?;
        open_rw(node)
    }

    fn reset_mutable_data_links(&self) -> io::Result<()> {
        for link in &self.links {
            let is_data = (link.flags & LNK_FL_LINK_TYPE) == LNK_FL_DATA_LINK;
            let is_enabled = (link.flags & LNK_FL_ENABLED) != 0;
            let is_immutable = (link.flags & LNK_FL_IMMUTABLE) != 0;
            if !is_data || !is_enabled || is_immutable {
                continue;
            }
            let (Some(src), Some(dst)) = (
                self.pads.iter().find(|p| p.id == link.source),
                self.pads.iter().find(|p| p.id == link.sink),
            ) else {
                continue;
            };
            let mut desc = MediaLinkDesc {
                source: MediaPadDesc {
                    entity: src.entity,
                    index: src.index,
                    ..Default::default()
                },
                sink: MediaPadDesc {
                    entity: dst.entity,
                    index: dst.index,
                    ..Default::default()
                },
                flags: 0,
                reserved: [0; 2],
            };
            match ioctl_call(&self.media, MEDIA_IOC_SETUP_LINK, &mut desc) {
                Ok(()) => {}
                Err(e) if e.raw_os_error() == Some(libc::EINVAL) => {}
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    fn setup_link(
        &self,
        src_name: &str,
        src_pad: u16,
        dst_name: &str,
        dst_pad: u16,
        enable: bool,
    ) -> io::Result<()> {
        let src = self.find_entity(src_name)?;
        let dst = self.find_entity(dst_name)?;
        let mut desc = MediaLinkDesc {
            source: MediaPadDesc {
                entity: src.id,
                index: src_pad,
                ..Default::default()
            },
            sink: MediaPadDesc {
                entity: dst.id,
                index: dst_pad,
                ..Default::default()
            },
            flags: if enable { LNK_FL_ENABLED } else { 0 },
            reserved: [0; 2],
        };
        ioctl_call(&self.media, MEDIA_IOC_SETUP_LINK, &mut desc)
    }
}

fn get_subdev_format(file: &File, pad: u32) -> io::Result<V4l2MbusFormat> {
    let mut fmt = V4l2SubdevFormat {
        which: SUBDEV_FORMAT_ACTIVE,
        pad,
        ..Default::default()
    };
    ioctl_call(file, VIDIOC_SUBDEV_G_FMT, &mut fmt)?;
    Ok(fmt.format)
}

fn set_subdev_format(file: &File, pad: u32, width: u32, height: u32, code: u32) -> io::Result<()> {
    let mut fmt = V4l2SubdevFormat {
        which: SUBDEV_FORMAT_ACTIVE,
        pad,
        format: V4l2MbusFormat {
            width,
            height,
            code,
            field: FIELD_NONE,
            ..Default::default()
        },
        ..Default::default()
    };
    ioctl_call(file, VIDIOC_SUBDEV_S_FMT, &mut fmt)
}

fn set_subdev_crop(
    file: &File,
    pad: u32,
    left: i32,
    top: i32,
    width: u32,
    height: u32,
) -> io::Result<()> {
    let mut sel = V4l2SubdevSelection {
        which: SUBDEV_FORMAT_ACTIVE,
        pad,
        target: V4L2_SEL_TGT_CROP,
        flags: 0,
        r: V4l2Rect {
            left,
            top,
            width,
            height,
        },
        stream: 0,
        reserved: [0; 7],
    };
    ioctl_call(file, VIDIOC_SUBDEV_S_SELECTION, &mut sel)
}

fn enum_subdev_frame_sizes(file: &File, pad: u32, code: u32) -> Vec<(u32, u32)> {
    let mut modes = Vec::new();
    for index in 0..16u32 {
        let mut fse = V4l2SubdevFrameSizeEnum {
            index,
            pad,
            code,
            which: SUBDEV_FORMAT_ACTIVE,
            ..Default::default()
        };
        if ioctl_call(file, VIDIOC_SUBDEV_ENUM_FRAME_SIZE, &mut fse).is_err() {
            break;
        }
        if fse.max_width > 0 && fse.max_height > 0 {
            modes.push((fse.max_width, fse.max_height));
        }
    }
    modes
}

/// Chooses the best live kernel-enumerated sensor mode for `intent`, falling back
/// cleanly to `(pref_w, pref_h)` / `default_width x default_height` if the sensor
/// driver only exposes a single readout mode.
fn select_enumerated_sensor_mode(
    enumerated: &[(u32, u32)],
    intent: StreamIntent,
    cam: &CameraProfile,
) -> (u32, u32) {
    let (pref_w, pref_h, _) = cam.preferred_mode_for_intent(intent);
    if enumerated.is_empty() {
        return (pref_w, pref_h);
    }
    // Exact match to profile's preferred mode for this intent wins immediately.
    if enumerated.contains(&(pref_w, pref_h)) {
        return (pref_w, pref_h);
    }
    match intent {
        StreamIntent::HiRes => enumerated
            .iter()
            .copied()
            .max_by_key(|&(w, h)| (w as u64) * (h as u64))
            .unwrap_or((pref_w, pref_h)),
        StreamIntent::Video {
            target_width,
            target_height,
            ..
        } => {
            let req_long = target_width.max(target_height);
            let req_short = target_width.min(target_height);
            // Prefer smallest mode >= target resolution (and 16:9-ish aspect if available)
            // so sensor readout can sustain 60fps cleanly.
            enumerated
                .iter()
                .copied()
                .filter(|&(w, h)| w.max(h) >= req_long && w.min(h) >= req_short)
                .min_by_key(|&(w, h)| {
                    let is_16x9 = (w as f32 / h.max(1) as f32 - 16.0 / 9.0).abs() < 0.2;
                    (if is_16x9 { 0u8 } else { 1u8 }, (w as u64) * (h as u64))
                })
                .unwrap_or_else(|| {
                    enumerated
                        .iter()
                        .copied()
                        .min_by_key(|&(w, h)| (w as u64) * (h as u64))
                        .unwrap_or((cam.default_width, cam.default_height))
                })
        }
        StreamIntent::Photo | StreamIntent::Photo2xCrop => enumerated
            .iter()
            .copied()
            .find(|&(w, h)| w == cam.default_width && h == cam.default_height)
            .unwrap_or(enumerated[0]),
    }
}

fn query_ctrl_range(file: &File, id: u32) -> io::Result<(i64, i64, u32)> {
    let mut q: V4l2QueryExtCtrl = unsafe { std::mem::zeroed() };
    q.id = id;
    ioctl_call(file, VIDIOC_QUERY_EXT_CTRL, &mut q)?;
    Ok((q.minimum, q.maximum, q.kind))
}

fn get_ext_ctrl(file: &File, id: u32) -> io::Result<i64> {
    let (_, _, kind) = query_ctrl_range(file, id)?;
    let mut ctrl = V4l2ExtControl {
        id,
        size: 0,
        reserved2: 0,
        value: [0; 8],
    };
    let mut ctrls = V4l2ExtControls {
        which: CTRL_WHICH_CUR_VAL,
        count: 1,
        error_idx: 0,
        request_fd: 0,
        reserved: 0,
        controls: &mut ctrl,
    };
    ioctl_call(file, VIDIOC_G_EXT_CTRLS, &mut ctrls)?;
    let bytes = ctrl.value;
    if kind == CTRL_TYPE_INTEGER64 {
        Ok(i64::from_le_bytes(bytes))
    } else {
        Ok(i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as i64)
    }
}

fn set_ctrl(file: &File, id: u32, value: i32) -> io::Result<()> {
    let mut ctrl = V4l2Control { id, value };
    ioctl_call(file, VIDIOC_S_CTRL, &mut ctrl)
}

struct MmapBuffer {
    ptr: *mut u8,
    len: usize,
    dmabuf_fd: Option<OwnedFd>,
}

impl Drop for MmapBuffer {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.ptr.cast(), self.len);
        }
    }
}

pub struct LiveCamssStream {
    sensor: File,
    /// Persistent VCM fd (AK7375/AK7377 drops power ~1s after close).
    vcm: Option<File>,
    video: File,
    buffers: Vec<MmapBuffer>,
    held_buf: Option<u32>,
    cam: CameraProfile,
    width: u32,
    height: u32,
    active_fps: u32,
    video_fps_locked: bool,
    stride: usize,
    line_time_us: f64,
    exp_range: (i32, i32),
    base_exp_max: i32,
    vblank_range: Option<(i32, i32)>,
    default_vblank: i32,
    current_vblank: i32,
    gain_range: (i32, i32),
    vcm_range: Option<(i32, i32)>,
    current_exposure_us: u64,
    current_gain: f32,
    current_focus: Option<u32>,
    last_exp_lines: Option<i32>,
    last_gain_code: Option<i32>,
    last_focus_pos: Option<i32>,
    sequence: u64,
}

unsafe impl Send for LiveCamssStream {}

/// Returns true if the target media controller driver (e.g. `qcom-camss`) is
/// reachable on this Linux host.
pub fn probe_camss_available(profile: &DeviceProfile) -> bool {
    let driver = profile
        .device
        .media_device_driver
        .as_deref()
        .unwrap_or("qcom-camss");
    LiveMediaGraph::open_driver(driver).is_ok()
}

impl LiveCamssStream {
    pub fn active_format(&self) -> StreamFormat {
        StreamFormat {
            width: self.width,
            height: self.height,
            fps: self.active_fps,
        }
    }

    pub fn vcm_range(&self) -> Option<(u32, u32)> {
        self.vcm_range
            .map(|(min, max)| (min.max(0) as u32, max.max(0) as u32))
    }

    pub fn open(
        profile: &DeviceProfile,
        cam: &CameraProfile,
        req_width: u32,
        req_height: u32,
    ) -> Result<Self, BackendError> {
        let intent = if req_width > 0 && req_height > 0 {
            if Some((req_width, req_height)) == cam.hires_width.zip(cam.hires_height) {
                StreamIntent::HiRes
            } else if req_width != cam.default_width || req_height != cam.default_height {
                StreamIntent::Video {
                    target_width: req_width,
                    target_height: req_height,
                    target_fps: cam.max_fps.max(30),
                }
            } else {
                StreamIntent::Photo
            }
        } else {
            StreamIntent::Photo
        };
        Self::open_internal(profile, cam, intent, Some((req_width, req_height)))
    }

    pub fn open_for_intent(
        profile: &DeviceProfile,
        cam: &CameraProfile,
        intent: StreamIntent,
    ) -> Result<Self, BackendError> {
        Self::open_internal(profile, cam, intent, None)
    }

    fn open_internal(
        profile: &DeviceProfile,
        cam: &CameraProfile,
        intent: StreamIntent,
        explicit_dims: Option<(u32, u32)>,
    ) -> Result<Self, BackendError> {
        let driver = profile
            .device
            .media_device_driver
            .as_deref()
            .unwrap_or("qcom-camss");
        let csiphy_name = cam.csiphy_entity.as_deref().ok_or_else(|| {
            BackendError::Protocol(format!("camera '{}' missing csiphy_entity", cam.id))
        })?;
        let csid_name = "msm_csid0";
        let rdi_name = "msm_vfe0_rdi0";
        let video_name = "msm_vfe0_video0";

        let graph = LiveMediaGraph::open_driver(driver)?;
        if profile.device.require_full_link_reset {
            graph.reset_mutable_data_links()?;
        }

        graph.setup_link(csiphy_name, 1, csid_name, 0, true)?;
        graph.setup_link(csid_name, 1, rdi_name, 0, true)?;

        let sensor = graph.open_node(&cam.sensor_entity)?;
        let mbus_code = bayer_to_mbus_code_10(cam.bayer_order);
        let (width, height) = match explicit_dims {
            Some((w, h)) if w > 0 && h > 0 => (w, h),
            _ => {
                let enumerated = enum_subdev_frame_sizes(&sensor, 0, mbus_code);
                select_enumerated_sensor_mode(&enumerated, intent, cam)
            }
        };

        // Program active sensor crop rectangle BEFORE S_FMT on sensors supporting
        // hardware 2x lossless center-crop (e.g. IMX766 2048,1536,4096x3072 Mode[13]),
        // and explicitly reset to full sensor array on 1x/Video/HiRes to guarantee
        // switching 2x -> 1x always restores full FOV.
        if cam.supports_2x_crop {
            let full_w = cam
                .hires_width
                .unwrap_or(cam.default_width.saturating_mul(2));
            let full_h = cam
                .hires_height
                .unwrap_or(cam.default_height.saturating_mul(2));
            let crop_res = if intent == StreamIntent::Photo2xCrop {
                let crop_w = cam.default_width.min(full_w);
                let crop_h = cam.default_height.min(full_h);
                let left = ((full_w.saturating_sub(crop_w)) / 2) as i32;
                let top = ((full_h.saturating_sub(crop_h)) / 2) as i32;
                set_subdev_crop(&sensor, 0, left, top, crop_w, crop_h)
            } else {
                set_subdev_crop(&sensor, 0, 0, 0, full_w, full_h)
            };
            if let Err(e) = crop_res {
                let ignorable = matches!(
                    e.raw_os_error(),
                    Some(libc::ENOTTY) | Some(libc::EINVAL) | Some(libc::EOPNOTSUPP)
                );
                if !ignorable {
                    return Err(BackendError::Io(e));
                }
            }
        }

        // Apply sensor mode first; then read back active dimensions in case
        // the sensor driver clamps to a fixed mode.
        set_subdev_format(&sensor, 0, width, height, mbus_code)?;
        let active_fmt = get_subdev_format(&sensor, 0)?;
        let width = active_fmt.width;
        let height = active_fmt.height;
        let mbus_code = active_fmt.code;

        let csiphy = graph.open_node(csiphy_name)?;
        set_subdev_format(&csiphy, 0, width, height, mbus_code)?;
        set_subdev_format(&csiphy, 1, width, height, mbus_code)?;

        let csid = graph.open_node(csid_name)?;
        set_subdev_format(&csid, 0, width, height, mbus_code)?;
        set_subdev_format(&csid, 1, width, height, mbus_code)?;

        let rdi = graph.open_node(rdi_name)?;
        set_subdev_format(&rdi, 0, width, height, mbus_code)?;
        set_subdev_format(&rdi, 1, width, height, mbus_code)?;

        let pixel_rate = get_ext_ctrl(&sensor, CID_PIXEL_RATE).unwrap_or(560_000_000) as f64;
        let hblank = get_ext_ctrl(&sensor, CID_HBLANK).unwrap_or(500) as f64;
        let line_len = (width as f64 + hblank).max(1.0);
        let line_time_us = (line_len / pixel_rate.max(1.0)) * 1_000_000.0;

        let vblank_range = query_ctrl_range(&sensor, CID_VBLANK)
            .ok()
            .map(|(min, max, _)| (min as i32, max as i32));
        let desired_fps = intent.target_fps().max(1);
        let default_vblank = if let Some((vb_min, vb_max)) = vblank_range {
            if intent.is_video() {
                let target_frame_lines =
                    (pixel_rate / (line_len * (desired_fps as f64))).round() as i32;
                target_frame_lines
                    .saturating_sub(height as i32)
                    .clamp(vb_min, vb_max)
            } else {
                vb_min
            }
        } else {
            get_ext_ctrl(&sensor, CID_VBLANK)
                .ok()
                .map(|v| v as i32)
                .unwrap_or(0)
        };
        if vblank_range.is_some() {
            let _ = set_ctrl(&sensor, CID_VBLANK, default_vblank);
        }
        let actual_frame_lines = (height as f64 + default_vblank.max(0) as f64).max(1.0);
        let active_fps = (pixel_rate / (line_len * actual_frame_lines))
            .round()
            .clamp(1.0, 240.0) as u32;
        let video_fps_locked = intent.is_video();

        let exp_range = query_ctrl_range(&sensor, CID_EXPOSURE)
            .map(|(min, max, _)| (min as i32, max as i32))
            .unwrap_or((8, 3000));
        let base_exp_max = exp_range.1;
        let gain_range = query_ctrl_range(&sensor, CID_ANALOGUE_GAIN)
            .map(|(min, max, _)| (min as i32, max as i32))
            .unwrap_or((0, 1024));

        let (vcm, vcm_range, current_focus) = match &cam.vcm_entity {
            Some(vcm_name) => match graph.open_node(vcm_name) {
                Ok(vcm_file) => {
                    let range = query_ctrl_range(&vcm_file, CID_FOCUS_ABSOLUTE)
                        .map(|(min, max, _)| (min as i32, max as i32))
                        .ok();
                    let base_default = cam
                        .focus
                        .as_ref()
                        .map(|f| f.default_position)
                        .unwrap_or(320);
                    let default_pos = match range {
                        Some((min, max)) => {
                            let prof_max =
                                cam.focus.as_ref().map(|f| f.max_position).unwrap_or(1023);
                            let scaled = if max > 1500 && prof_max <= 1024 {
                                base_default.saturating_mul(4)
                            } else {
                                base_default
                            };
                            (scaled as i32).clamp(min, max) as u32
                        }
                        None => base_default,
                    };
                    let _ = set_ctrl(&vcm_file, CID_FOCUS_ABSOLUTE, default_pos as i32);
                    (Some(vcm_file), range, Some(default_pos))
                }
                Err(_) => (None, None, None),
            },
            None => (None, None, None),
        };

        let video = graph.open_node(video_name)?;
        let pixelformat = u32::from_le_bytes(cam.bayer_order.v4l2_raw10p_fourcc());
        let mut vfmt = V4l2Format {
            kind: BUF_TYPE_VIDEO_CAPTURE_MPLANE,
            _pad: 0,
            pix: V4l2PixFormatMplane {
                width,
                height,
                pixelformat,
                field: FIELD_NONE,
                num_planes: 1,
                ..Default::default()
            },
            _rest: [0; 200 - std::mem::size_of::<V4l2PixFormatMplane>()],
            _align: [],
        };
        ioctl_call(&video, VIDIOC_S_FMT, &mut vfmt)?;
        let plane_fmt = vfmt.pix.planes[0];
        let stride = plane_fmt.bytesperline as usize;
        let min_stride = (width as usize * 5) / 4;
        if stride < min_stride {
            return Err(BackendError::Protocol(format!(
                "video node returned invalid RAW10 stride {stride} < {min_stride}"
            )));
        }

        let mut req = V4l2RequestBuffers {
            count: CAPTURE_BUFFERS,
            kind: BUF_TYPE_VIDEO_CAPTURE_MPLANE,
            memory: MEMORY_MMAP,
            ..Default::default()
        };
        ioctl_call(&video, VIDIOC_REQBUFS, &mut req)?;
        if req.count == 0 {
            return Err(BackendError::Protocol(
                "VIDIOC_REQBUFS allocated 0 buffers".into(),
            ));
        }

        let mut buffers = Vec::with_capacity(req.count as usize);
        for index in 0..req.count {
            let mut planes = [V4l2Plane::default(); 1];
            let mut buf = Self::make_buffer(index, &mut planes);
            ioctl_call(&video, VIDIOC_QUERYBUF, &mut buf)?;
            let length = planes[0].length as usize;
            let offset = planes[0].mem_offset as libc::off_t;
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    length,
                    libc::PROT_READ,
                    libc::MAP_SHARED,
                    video.as_raw_fd(),
                    offset,
                )
            };
            if ptr == libc::MAP_FAILED {
                return Err(BackendError::Io(io::Error::last_os_error()));
            }
            let dmabuf_fd = {
                let mut exp = V4l2ExportBuffer {
                    kind: BUF_TYPE_VIDEO_CAPTURE_MPLANE,
                    index,
                    plane: 0,
                    flags: (libc::O_CLOEXEC | libc::O_RDWR) as u32,
                    fd: -1,
                    reserved: [0; 11],
                };
                if ioctl_call(&video, VIDIOC_EXPBUF, &mut exp).is_ok() && exp.fd >= 0 {
                    Some(unsafe { OwnedFd::from_raw_fd(exp.fd) })
                } else {
                    let mut exp_ro = V4l2ExportBuffer {
                        kind: BUF_TYPE_VIDEO_CAPTURE_MPLANE,
                        index,
                        plane: 0,
                        flags: (libc::O_CLOEXEC | libc::O_RDONLY) as u32,
                        fd: -1,
                        reserved: [0; 11],
                    };
                    if ioctl_call(&video, VIDIOC_EXPBUF, &mut exp_ro).is_ok() && exp_ro.fd >= 0 {
                        Some(unsafe { OwnedFd::from_raw_fd(exp_ro.fd) })
                    } else {
                        None
                    }
                }
            };
            buffers.push(MmapBuffer {
                ptr: ptr.cast(),
                len: length,
                dmabuf_fd,
            });
        }

        for index in 0..buffers.len() as u32 {
            let mut planes = [V4l2Plane::default(); 1];
            let mut buf = Self::make_buffer(index, &mut planes);
            ioctl_call(&video, VIDIOC_QBUF, &mut buf)?;
        }

        let mut kind = BUF_TYPE_VIDEO_CAPTURE_MPLANE as i32;
        ioctl_call(&video, VIDIOC_STREAMON, &mut kind)?;

        Ok(Self {
            sensor,
            vcm,
            video,
            buffers,
            held_buf: None,
            cam: cam.clone(),
            width,
            height,
            active_fps,
            video_fps_locked,
            stride,
            line_time_us,
            exp_range,
            base_exp_max,
            vblank_range,
            default_vblank,
            current_vblank: default_vblank,
            gain_range,
            vcm_range,
            current_exposure_us: 10_000,
            current_gain: 1.0,
            current_focus,
            last_exp_lines: None,
            last_gain_code: None,
            last_focus_pos: None,
            sequence: 0,
        })
    }

    fn make_buffer(index: u32, planes: &mut [V4l2Plane; 1]) -> V4l2Buffer {
        V4l2Buffer {
            index,
            kind: BUF_TYPE_VIDEO_CAPTURE_MPLANE,
            bytesused: 0,
            flags: 0,
            field: 0,
            timestamp: libc::timeval {
                tv_sec: 0,
                tv_usec: 0,
            },
            timecode: [0; 4],
            sequence: 0,
            memory: MEMORY_MMAP,
            planes: planes.as_mut_ptr(),
            length: 1,
            reserved2: 0,
            request_fd: 0,
        }
    }

    pub fn apply_controls(&mut self, controls: &CaptureControls) -> Result<(), BackendError> {
        if let Some(exp_us) = controls.exposure_us {
            let lines = ((exp_us as f64) / self.line_time_us.max(0.1)).round() as i32;
            if let Some((vb_min, vb_max)) = self.vblank_range {
                // Never expand VBLANK beyond the locked video frame period (keeps 30/60fps steady!).
                let target_vb = if !self.video_fps_locked && lines > self.base_exp_max {
                    self.default_vblank
                        .saturating_add(lines - self.base_exp_max + 24)
                        .clamp(vb_min, vb_max)
                } else {
                    self.default_vblank.clamp(vb_min, vb_max)
                };
                if target_vb > self.current_vblank + 8 {
                    if set_ctrl(&self.sensor, CID_VBLANK, target_vb).is_ok() {
                        self.current_vblank = target_vb;
                        if let Ok((min, max, _)) = query_ctrl_range(&self.sensor, CID_EXPOSURE) {
                            self.exp_range = (min as i32, max as i32);
                        }
                    }
                    let clamped = lines.clamp(self.exp_range.0, self.exp_range.1);
                    if self.last_exp_lines != Some(clamped)
                        && set_ctrl(&self.sensor, CID_EXPOSURE, clamped).is_ok()
                    {
                        self.last_exp_lines = Some(clamped);
                    }
                    self.current_exposure_us =
                        ((clamped as f64) * self.line_time_us).round() as u64;
                } else if target_vb + 8 < self.current_vblank {
                    let safe_max = self.base_exp_max.min(self.exp_range.1);
                    let clamped = lines.clamp(self.exp_range.0, safe_max);
                    if self.last_exp_lines != Some(clamped)
                        && set_ctrl(&self.sensor, CID_EXPOSURE, clamped).is_ok()
                    {
                        self.last_exp_lines = Some(clamped);
                    }
                    if set_ctrl(&self.sensor, CID_VBLANK, target_vb).is_ok() {
                        self.current_vblank = target_vb;
                        if let Ok((min, max, _)) = query_ctrl_range(&self.sensor, CID_EXPOSURE) {
                            self.exp_range = (min as i32, max as i32);
                        }
                    }
                    self.current_exposure_us =
                        ((clamped as f64) * self.line_time_us).round() as u64;
                } else {
                    let clamped = lines.clamp(self.exp_range.0, self.exp_range.1);
                    if self.last_exp_lines != Some(clamped)
                        && set_ctrl(&self.sensor, CID_EXPOSURE, clamped).is_ok()
                    {
                        self.last_exp_lines = Some(clamped);
                    }
                    self.current_exposure_us =
                        ((clamped as f64) * self.line_time_us).round() as u64;
                }
            } else {
                let clamped = lines.clamp(self.exp_range.0, self.exp_range.1);
                if self.last_exp_lines != Some(clamped)
                    && set_ctrl(&self.sensor, CID_EXPOSURE, clamped).is_ok()
                {
                    self.last_exp_lines = Some(clamped);
                }
                self.current_exposure_us = ((clamped as f64) * self.line_time_us).round() as u64;
            }
        }
        if let Some(gain) = controls.analogue_gain {
            let code = self
                .cam
                .analogue_gain
                .gain_to_code(gain)
                .clamp(self.gain_range.0, self.gain_range.1);
            if self.last_gain_code != Some(code)
                && set_ctrl(&self.sensor, CID_ANALOGUE_GAIN, code).is_ok()
            {
                self.last_gain_code = Some(code);
            }
            self.current_gain = self.cam.analogue_gain.code_to_gain(code);
        }
        if let (Some(pos), Some(vcm)) = (controls.focus_position, &self.vcm) {
            let clamped = if let Some((min, max)) = self.vcm_range {
                (pos as i32).clamp(min, max)
            } else {
                pos as i32
            };
            if self.last_focus_pos != Some(clamped)
                && set_ctrl(vcm, CID_FOCUS_ABSOLUTE, clamped).is_ok()
            {
                self.last_focus_pos = Some(clamped);
            }
            self.current_focus = Some(clamped as u32);
        }
        Ok(())
    }

    pub fn next_frame(&mut self) -> Result<RawFrame, BackendError> {
        let (frame, _) = self.next_frame_with_sink(&mut |_| false)?;
        Ok(frame)
    }

    fn release_held_buf(&mut self) -> Result<(), BackendError> {
        if let Some(prev_idx) = self.held_buf.take() {
            let mut q_planes = [V4l2Plane::default(); 1];
            let mut qbuf = Self::make_buffer(prev_idx, &mut q_planes);
            ioctl_call(&self.video, VIDIOC_QBUF, &mut qbuf)?;
        }
        Ok(())
    }

    fn dequeue_latest_index(&mut self) -> Result<u32, BackendError> {
        self.release_held_buf()?;

        let mut pfd = libc::pollfd {
            fd: self.video.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        let ready = unsafe { libc::poll(&mut pfd, 1, POLL_TIMEOUT_MS) };
        if ready < 0 {
            return Err(BackendError::Io(io::Error::last_os_error()));
        }
        if ready == 0 {
            return Err(BackendError::Protocol(format!(
                "timed out waiting for RAW10 frame from {}",
                self.cam.sensor_entity
            )));
        }

        let mut planes = [V4l2Plane::default(); 1];
        let mut dq = Self::make_buffer(0, &mut planes);
        ioctl_call(&self.video, VIDIOC_DQBUF, &mut dq)?;
        let mut idx = dq.index;

        // Drain any older queued frames so viewfinder latency stays minimal.
        for _ in 0..self.buffers.len() {
            pfd.revents = 0;
            if unsafe { libc::poll(&mut pfd, 1, 0) } <= 0 {
                break;
            }
            let mut q_planes = [V4l2Plane::default(); 1];
            let mut qbuf = Self::make_buffer(idx, &mut q_planes);
            ioctl_call(&self.video, VIDIOC_QBUF, &mut qbuf)?;
            let mut next_planes = [V4l2Plane::default(); 1];
            let mut next = Self::make_buffer(0, &mut next_planes);
            ioctl_call(&self.video, VIDIOC_DQBUF, &mut next)?;
            idx = next.index;
        }
        Ok(idx)
    }

    fn make_raw_frame(&mut self, data: Vec<u8>) -> RawFrame {
        let ts_ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        let seq = self.sequence;
        self.sequence += 1;

        RawFrame {
            width: self.width,
            height: self.height,
            stride: self.stride,
            bayer: self.cam.bayer_order,
            black_level: self.cam.black_level,
            white_level: self.cam.white_level,
            exposure_us: self.current_exposure_us,
            analogue_gain: self.current_gain,
            focus_position: self.current_focus,
            sequence: seq,
            timestamp_ns: ts_ns,
            data,
        }
    }

    /// Zero-allocation V4L2 DQBUF fast path: passes the CAMSS MMAP RAW10 slice
    /// directly to `write_raw` (e.g. Vulkan persistently mapped `raw_buf`)
    /// without allocating or freeing a 12 MiB heap `Vec<u8>` every frame.
    pub fn next_frame_with_sink(
        &mut self,
        write_raw: &mut dyn FnMut(&[u8]) -> bool,
    ) -> Result<(RawFrame, bool), BackendError> {
        let idx = self.dequeue_latest_index()?;
        let copy_len = (self.stride * self.height as usize).min(self.buffers[idx as usize].len);
        let src = unsafe { std::slice::from_raw_parts(self.buffers[idx as usize].ptr, copy_len) };
        let (data, direct) = if write_raw(src) {
            (Vec::new(), true)
        } else {
            (src.to_vec(), false)
        };

        // Immediately re-queue buffer back to CAMSS.
        let mut q_planes = [V4l2Plane::default(); 1];
        let mut qbuf = Self::make_buffer(idx, &mut q_planes);
        ioctl_call(&self.video, VIDIOC_QBUF, &mut qbuf)?;

        Ok((self.make_raw_frame(data), direct))
    }

    /// Zero-copy V4L2 `VIDIOC_EXPBUF` -> Vulkan external DMA-BUF fast path:
    /// keeps the dequeued capture buffer pinned (`held_buf = Some(idx)`) while GPU
    /// compute reads RAW10 directly from CAMSS DMA memory, and re-queues it on the
    /// next capture call once the GPU fence has completed (zero memcpy, zero tearing).
    pub fn next_frame_with_dmabuf(
        &mut self,
        bind_dmabuf: &mut dyn FnMut(usize, RawFd, usize, &[u8]) -> DmabufBindOutcome,
    ) -> Result<Option<(RawFrame, DmabufBindOutcome)>, BackendError> {
        if self.buffers.iter().all(|b| b.dmabuf_fd.is_none()) {
            return Ok(None);
        }
        let idx = self.dequeue_latest_index()?;
        let buf = &self.buffers[idx as usize];
        let copy_len = (self.stride * self.height as usize).min(buf.len);
        let src = unsafe { std::slice::from_raw_parts(buf.ptr, copy_len) };
        let outcome = if let Some(ref owned_fd) = buf.dmabuf_fd {
            bind_dmabuf(idx as usize, owned_fd.as_raw_fd(), buf.len, src)
        } else {
            DmabufBindOutcome::FallbackAlloc
        };

        let data = match outcome {
            DmabufBindOutcome::BoundZeroCopy => {
                // Keep V4L2 buffer pinned until next capture call (after GPU fence).
                self.held_buf = Some(idx);
                Vec::new()
            }
            DmabufBindOutcome::ConsumedCopy => {
                let mut q_planes = [V4l2Plane::default(); 1];
                let mut qbuf = Self::make_buffer(idx, &mut q_planes);
                ioctl_call(&self.video, VIDIOC_QBUF, &mut qbuf)?;
                Vec::new()
            }
            DmabufBindOutcome::FallbackAlloc => {
                let cloned = src.to_vec();
                let mut q_planes = [V4l2Plane::default(); 1];
                let mut qbuf = Self::make_buffer(idx, &mut q_planes);
                ioctl_call(&self.video, VIDIOC_QBUF, &mut qbuf)?;
                cloned
            }
        };
        Ok(Some((self.make_raw_frame(data), outcome)))
    }
}

impl Drop for LiveCamssStream {
    fn drop(&mut self) {
        self.held_buf = None;
        let mut kind = BUF_TYPE_VIDEO_CAPTURE_MPLANE as i32;
        let _ = ioctl_call(&self.video, VIDIOC_STREAMOFF, &mut kind);
        self.buffers.clear();
        let mut req = V4l2RequestBuffers {
            count: 0,
            kind: BUF_TYPE_VIDEO_CAPTURE_MPLANE,
            memory: MEMORY_MMAP,
            ..Default::default()
        };
        let _ = ioctl_call(&self.video, VIDIOC_REQBUFS, &mut req);
    }
}
