use crate::PhotoError;
use cam_core::{AwbGains, CameraProfile, RawFrame};

/// Metadata embedded into the Adobe DNG 1.4+ TIFF IFD0 header.
#[derive(Clone, Debug)]
pub struct DngMetadata {
    pub make: String,
    pub model: String,
    pub unique_camera_model: String,
    pub software: String,
    pub orientation: u16,
    pub wb_gains: AwbGains,
    /// Row-major 3x3 ColorMatrix1 (XYZ D65 -> camera linear RGB).
    pub color_matrix1: [[f32; 3]; 3],
}

impl DngMetadata {
    pub fn from_profile(device_name: &str, cam: &CameraProfile, wb_gains: AwbGains) -> Self {
        let orientation = match cam.upright_rotation_cw() {
            90 => 6,  // Rotate 90 CW
            180 => 3, // Rotate 180
            270 => 8, // Rotate 270 CW
            _ => 1,   // Normal
        };
        Self {
            make: device_name
                .split_whitespace()
                .next()
                .unwrap_or("Linux")
                .to_string(),
            model: device_name.to_string(),
            unique_camera_model: format!("{device_name} {}", cam.sensor_entity),
            software: "OplusCam Linux (com.opluscam.linux)".to_string(),
            orientation,
            wb_gains,
            color_matrix1: [
                [0.6722, -0.0635, -0.0963],
                [-0.4287, 1.2460, 0.2028],
                [-0.0908, 0.2162, 0.5668],
            ],
        }
    }
}

/// Summary extracted by parsing a generated DNG container for verification tests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DngSummary {
    pub width: u32,
    pub height: u32,
    pub bits_per_sample: u16,
    pub orientation: u16,
    pub cfa_pattern: [u8; 4],
    pub dng_version: [u8; 4],
    pub black_level: u32,
    pub white_level: u32,
    pub strip_offset: u32,
    pub strip_byte_count: u32,
    pub tag_count: u16,
}

const TYPE_BYTE: u16 = 1;
const TYPE_ASCII: u16 = 2;
const TYPE_SHORT: u16 = 3;
const TYPE_LONG: u16 = 4;
const TYPE_RATIONAL: u16 = 5;
const TYPE_SRATIONAL: u16 = 10;

struct IfdEntry {
    tag: u16,
    ty: u16,
    count: u32,
    value_or_offset: [u8; 4],
    extra: Option<Vec<u8>>,
}

impl IfdEntry {
    fn short_inline(tag: u16, val: u16) -> Self {
        let b = val.to_le_bytes();
        Self {
            tag,
            ty: TYPE_SHORT,
            count: 1,
            value_or_offset: [b[0], b[1], 0, 0],
            extra: None,
        }
    }

    fn two_shorts_inline(tag: u16, a: u16, b: u16) -> Self {
        let ab = a.to_le_bytes();
        let bb = b.to_le_bytes();
        Self {
            tag,
            ty: TYPE_SHORT,
            count: 2,
            value_or_offset: [ab[0], ab[1], bb[0], bb[1]],
            extra: None,
        }
    }

    fn long_inline(tag: u16, val: u32) -> Self {
        Self {
            tag,
            ty: TYPE_LONG,
            count: 1,
            value_or_offset: val.to_le_bytes(),
            extra: None,
        }
    }

    fn four_bytes_inline(tag: u16, bytes: [u8; 4]) -> Self {
        Self {
            tag,
            ty: TYPE_BYTE,
            count: 4,
            value_or_offset: bytes,
            extra: None,
        }
    }

    fn ascii(tag: u16, text: &str) -> Self {
        let mut bytes = text.as_bytes().to_vec();
        bytes.push(0);
        let count = bytes.len() as u32;
        if bytes.len() <= 4 {
            let mut inline = [0u8; 4];
            inline[..bytes.len()].copy_from_slice(&bytes);
            Self {
                tag,
                ty: TYPE_ASCII,
                count,
                value_or_offset: inline,
                extra: None,
            }
        } else {
            Self {
                tag,
                ty: TYPE_ASCII,
                count,
                value_or_offset: [0; 4],
                extra: Some(bytes),
            }
        }
    }

    fn rationals(tag: u16, pairs: &[(u32, u32)]) -> Self {
        let mut buf = Vec::with_capacity(pairs.len() * 8);
        for &(num, den) in pairs {
            buf.extend_from_slice(&num.to_le_bytes());
            buf.extend_from_slice(&den.to_le_bytes());
        }
        Self {
            tag,
            ty: TYPE_RATIONAL,
            count: pairs.len() as u32,
            value_or_offset: [0; 4],
            extra: Some(buf),
        }
    }

    fn srationals(tag: u16, pairs: &[(i32, i32)]) -> Self {
        let mut buf = Vec::with_capacity(pairs.len() * 8);
        for &(num, den) in pairs {
            buf.extend_from_slice(&num.to_le_bytes());
            buf.extend_from_slice(&den.to_le_bytes());
        }
        Self {
            tag,
            ty: TYPE_SRATIONAL,
            count: pairs.len() as u32,
            value_or_offset: [0; 4],
            extra: Some(buf),
        }
    }
}

/// Encodes a `RawFrame` into a standards-compliant uncompressed Adobe DNG 1.4+
/// container (16-bit linear CFA samples with full color/calibration IFD tags).
pub fn write_dng(raw: &RawFrame, meta: &DngMetadata) -> Result<Vec<u8>, PhotoError> {
    let pixels = raw.unpack_u16()?;
    let pixel_bytes_len = pixels.len() * 2;
    let strip_byte_count = u32::try_from(pixel_bytes_len)
        .map_err(|_| PhotoError::Dng("RAW frame exceeds 4 GiB TIFF limit".into()))?;

    let mut cm1 = Vec::with_capacity(9);
    for row in &meta.color_matrix1 {
        for &val in row {
            cm1.push(((val * 10_000.0).round() as i32, 10_000));
        }
    }

    let g = meta.wb_gains.g.max(1e-4);
    let as_shot = [
        (
            ((g / meta.wb_gains.r.max(1e-4)) * 10_000.0).round() as u32,
            10_000,
        ),
        (10_000, 10_000),
        (
            ((g / meta.wb_gains.b.max(1e-4)) * 10_000.0).round() as u32,
            10_000,
        ),
    ];

    let mut entries = vec![
        IfdEntry::long_inline(254, 0),                             // NewSubfileType: full-res
        IfdEntry::long_inline(256, raw.width),                     // ImageWidth
        IfdEntry::long_inline(257, raw.height),                    // ImageLength
        IfdEntry::short_inline(258, 16),                           // BitsPerSample
        IfdEntry::short_inline(259, 1),                            // Compression: None
        IfdEntry::short_inline(262, 32803),                        // Photometric: CFA
        IfdEntry::ascii(271, &meta.make),                          // Make
        IfdEntry::ascii(272, &meta.model),                         // Model
        IfdEntry::long_inline(273, 0),                             // StripOffsets (patched below)
        IfdEntry::short_inline(274, meta.orientation),             // Orientation
        IfdEntry::short_inline(277, 1),                            // SamplesPerPixel
        IfdEntry::long_inline(278, raw.height),                    // RowsPerStrip
        IfdEntry::long_inline(279, strip_byte_count),              // StripByteCounts
        IfdEntry::short_inline(284, 1),                            // PlanarConfiguration
        IfdEntry::ascii(305, &meta.software),                      // Software
        IfdEntry::two_shorts_inline(33421, 2, 2),                  // CFARepeatPatternDim
        IfdEntry::four_bytes_inline(33422, raw.bayer.dng_cfa_pattern()), // CFAPattern
        IfdEntry::four_bytes_inline(50706, [1, 4, 0, 0]),          // DNGVersion 1.4.0.0
        IfdEntry::four_bytes_inline(50707, [1, 1, 0, 0]),          // DNGBackwardVersion
        IfdEntry::ascii(50708, &meta.unique_camera_model),         // UniqueCameraModel
        IfdEntry::long_inline(50714, raw.black_level as u32),      // BlackLevel
        IfdEntry::long_inline(50717, raw.white_level as u32),      // WhiteLevel
        IfdEntry::srationals(50721, &cm1),                         // ColorMatrix1
        IfdEntry::rationals(50728, &as_shot),                      // AsShotNeutral
        IfdEntry::short_inline(50778, 21),                         // CalibrationIlluminant1: D65
    ];

    entries.sort_by_key(|e| e.tag);

    let ifd_offset: u32 = 8;
    let ifd_size = 2 + entries.len() * 12 + 4;
    let mut cursor = (ifd_offset as usize) + ifd_size;
    let mut extra_blob = Vec::new();

    for entry in &mut entries {
        if let Some(data) = &entry.extra {
            if cursor % 2 != 0 {
                extra_blob.push(0);
                cursor += 1;
            }
            entry.value_or_offset = (cursor as u32).to_le_bytes();
            extra_blob.extend_from_slice(data);
            cursor += data.len();
        }
    }

    // Align pixel strip on a 4-byte boundary.
    while cursor % 4 != 0 {
        extra_blob.push(0);
        cursor += 1;
    }
    let strip_offset = cursor as u32;
    if let Some(strip_entry) = entries.iter_mut().find(|e| e.tag == 273) {
        strip_entry.value_or_offset = strip_offset.to_le_bytes();
    }

    let mut out = Vec::with_capacity(cursor + pixel_bytes_len);
    // TIFF little-endian header: "II", 42, IFD0 offset = 8.
    out.extend_from_slice(b"II");
    out.extend_from_slice(&42u16.to_le_bytes());
    out.extend_from_slice(&ifd_offset.to_le_bytes());

    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    for entry in &entries {
        out.extend_from_slice(&entry.tag.to_le_bytes());
        out.extend_from_slice(&entry.ty.to_le_bytes());
        out.extend_from_slice(&entry.count.to_le_bytes());
        out.extend_from_slice(&entry.value_or_offset);
    }
    out.extend_from_slice(&0u32.to_le_bytes()); // Next IFD = 0
    out.extend_from_slice(&extra_blob);

    for px in pixels {
        out.extend_from_slice(&px.to_le_bytes());
    }
    Ok(out)
}

/// Parses a little-endian DNG/TIFF IFD0 header to validate structural integrity.
pub fn parse_dng_header_summary(bytes: &[u8]) -> Result<DngSummary, PhotoError> {
    if bytes.len() < 14 || &bytes[0..2] != b"II" {
        return Err(PhotoError::Dng("missing TIFF II little-endian header".into()));
    }
    let magic = u16::from_le_bytes([bytes[2], bytes[3]]);
    if magic != 42 {
        return Err(PhotoError::Dng(format!("invalid TIFF magic {magic}")));
    }
    let ifd_off = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
    if ifd_off + 2 > bytes.len() {
        return Err(PhotoError::Dng("truncated IFD0".into()));
    }
    let tag_count = u16::from_le_bytes([bytes[ifd_off], bytes[ifd_off + 1]]);
    let mut summary = DngSummary {
        width: 0,
        height: 0,
        bits_per_sample: 0,
        orientation: 1,
        cfa_pattern: [0; 4],
        dng_version: [0; 4],
        black_level: 0,
        white_level: 0,
        strip_offset: 0,
        strip_byte_count: 0,
        tag_count,
    };

    let mut prev_tag = 0u16;
    for i in 0..tag_count as usize {
        let base = ifd_off + 2 + i * 12;
        if base + 12 > bytes.len() {
            return Err(PhotoError::Dng("truncated IFD entry".into()));
        }
        let tag = u16::from_le_bytes([bytes[base], bytes[base + 1]]);
        if i > 0 && tag <= prev_tag {
            return Err(PhotoError::Dng(format!(
                "TIFF tags not strictly ascending: {prev_tag} -> {tag}"
            )));
        }
        prev_tag = tag;
        let val_bytes = [
            bytes[base + 8],
            bytes[base + 9],
            bytes[base + 10],
            bytes[base + 11],
        ];
        let val_u32 = u32::from_le_bytes(val_bytes);
        let val_u16 = u16::from_le_bytes([val_bytes[0], val_bytes[1]]);

        match tag {
            256 => summary.width = val_u32,
            257 => summary.height = val_u32,
            258 => summary.bits_per_sample = val_u16,
            273 => summary.strip_offset = val_u32,
            274 => summary.orientation = val_u16,
            279 => summary.strip_byte_count = val_u32,
            33422 => summary.cfa_pattern = val_bytes,
            50706 => summary.dng_version = val_bytes,
            50714 => summary.black_level = val_u32,
            50717 => summary.white_level = val_u32,
            _ => {}
        }
    }

    let end = (summary.strip_offset as usize) + (summary.strip_byte_count as usize);
    if end > bytes.len() {
        return Err(PhotoError::Dng(format!(
            "strip extends past EOF: {end} > {}",
            bytes.len()
        )));
    }
    Ok(summary)
}
