use crate::types::BayerOrder;
use thiserror::Error;

/// Alignment required by SM8450 CAMSS RDI DMA write masters (16 bytes).
pub const CAMSS_RDI_BPL_ALIGN: usize = 16;

#[derive(Debug, Error)]
pub enum Raw10Error {
    #[error("width {0} must be non-zero and divisible by 4 for MIPI RAW10")]
    InvalidWidth(u32),
    #[error("height {0} must be non-zero")]
    InvalidHeight(u32),
    #[error("stride {stride} is smaller than minimum packed line length {min}")]
    StrideTooSmall { stride: usize, min: usize },
    #[error("buffer too small: got {actual} bytes, expected at least {expected}")]
    BufferTooSmall { actual: usize, expected: usize },
}

/// Computes the 16-byte aligned MIPI RAW10 `bytesperline` matching SM8450 CAMSS RDI.
pub const fn rdi_bytes_per_line(width: u32) -> usize {
    let packed = (width as usize * 5) / 4;
    (packed + CAMSS_RDI_BPL_ALIGN - 1) & !(CAMSS_RDI_BPL_ALIGN - 1)
}

/// A captured packed MIPI RAW10 frame along with per-frame metadata.
#[derive(Clone, Debug)]
pub struct RawFrame {
    pub width: u32,
    pub height: u32,
    pub stride: usize,
    pub bayer: BayerOrder,
    pub black_level: u16,
    pub white_level: u16,
    pub exposure_us: u64,
    pub analogue_gain: f32,
    pub focus_position: Option<u32>,
    pub sequence: u64,
    pub timestamp_ns: u64,
    pub data: Vec<u8>,
}

impl RawFrame {
    /// Unpacks the entire MIPI RAW10 frame into 10-bit values stored in `u16`.
    pub fn unpack_u16(&self) -> Result<Vec<u16>, Raw10Error> {
        unpack_raw10_frame(&self.data, self.width, self.height, self.stride)
    }
}

/// Packs one line of 10-bit pixel samples (in `0..=1023`) into MIPI CSI-2 RAW10.
///
/// Layout per 4 pixels `(p0, p1, p2, p3)` -> 5 bytes:
/// `[p0>>2, p1>>2, p2>>2, p3>>2, (p0&3) | ((p1&3)<<2) | ((p2&3)<<4) | ((p3&3)<<6)]`.
pub fn pack_raw10_line(pixels: &[u16], out: &mut [u8]) -> Result<(), Raw10Error> {
    let width = pixels.len();
    if width == 0 || !width.is_multiple_of(4) {
        return Err(Raw10Error::InvalidWidth(width as u32));
    }
    let min_bytes = (width * 5) / 4;
    if out.len() < min_bytes {
        return Err(Raw10Error::BufferTooSmall {
            actual: out.len(),
            expected: min_bytes,
        });
    }
    for (group_idx, quad) in pixels.as_chunks::<4>().0.iter().enumerate() {
        let base = group_idx * 5;
        let p0 = quad[0].min(1023);
        let p1 = quad[1].min(1023);
        let p2 = quad[2].min(1023);
        let p3 = quad[3].min(1023);
        out[base] = (p0 >> 2) as u8;
        out[base + 1] = (p1 >> 2) as u8;
        out[base + 2] = (p2 >> 2) as u8;
        out[base + 3] = (p3 >> 2) as u8;
        out[base + 4] = ((p0 & 3) | ((p1 & 3) << 2) | ((p2 & 3) << 4) | ((p3 & 3) << 6)) as u8;
    }
    Ok(())
}

/// Unpacks one line of MIPI CSI-2 RAW10 bytes into `width` 10-bit `u16` samples.
pub fn unpack_raw10_line(packed: &[u8], width: u32, out: &mut [u16]) -> Result<(), Raw10Error> {
    if width == 0 || !width.is_multiple_of(4) {
        return Err(Raw10Error::InvalidWidth(width));
    }
    let w = width as usize;
    let min_bytes = (w * 5) / 4;
    if packed.len() < min_bytes {
        return Err(Raw10Error::BufferTooSmall {
            actual: packed.len(),
            expected: min_bytes,
        });
    }
    if out.len() < w {
        return Err(Raw10Error::BufferTooSmall {
            actual: out.len(),
            expected: w,
        });
    }
    for group in 0..(w / 4) {
        let sb = group * 5;
        let db = group * 4;
        let lsb = packed[sb + 4] as u16;
        out[db] = ((packed[sb] as u16) << 2) | (lsb & 0x3);
        out[db + 1] = ((packed[sb + 1] as u16) << 2) | ((lsb >> 2) & 0x3);
        out[db + 2] = ((packed[sb + 2] as u16) << 2) | ((lsb >> 4) & 0x3);
        out[db + 3] = ((packed[sb + 3] as u16) << 2) | ((lsb >> 6) & 0x3);
    }
    Ok(())
}

/// Unpacks an entire strided MIPI RAW10 buffer into tightly packed `width * height` `u16`s.
pub fn unpack_raw10_frame(
    data: &[u8],
    width: u32,
    height: u32,
    stride: usize,
) -> Result<Vec<u16>, Raw10Error> {
    if width == 0 || !width.is_multiple_of(4) {
        return Err(Raw10Error::InvalidWidth(width));
    }
    if height == 0 {
        return Err(Raw10Error::InvalidHeight(height));
    }
    let min_stride = (width as usize * 5) / 4;
    if stride < min_stride {
        return Err(Raw10Error::StrideTooSmall {
            stride,
            min: min_stride,
        });
    }
    let expected = stride
        .checked_mul(height as usize)
        .ok_or(Raw10Error::BufferTooSmall {
            actual: data.len(),
            expected: usize::MAX,
        })?;
    if data.len() < expected {
        return Err(Raw10Error::BufferTooSmall {
            actual: data.len(),
            expected,
        });
    }
    let w = width as usize;
    let h = height as usize;
    let mut out = vec![0u16; w * h];
    for y in 0..h {
        let src = &data[y * stride..y * stride + min_stride];
        let dst = &mut out[y * w..(y + 1) * w];
        unpack_raw10_line(src, width, dst)?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rdi_stride_matches_sm8450_sensors() {
        assert_eq!(rdi_bytes_per_line(4096), 5120);
        assert_eq!(rdi_bytes_per_line(4080), 5104);
        assert_eq!(rdi_bytes_per_line(8160), 10208);
        assert_eq!(rdi_bytes_per_line(3280), 4112);
        assert_eq!(rdi_bytes_per_line(1600), 2000);
    }

    #[test]
    fn raw10_pack_unpack_roundtrip_all_10bit_values() {
        let src: Vec<u16> = (0..1024).collect();
        let mut packed = vec![0u8; (src.len() * 5) / 4];
        pack_raw10_line(&src, &mut packed).unwrap();
        let mut decoded = vec![0u16; src.len()];
        unpack_raw10_line(&packed, src.len() as u32, &mut decoded).unwrap();
        assert_eq!(src, decoded);
    }

    #[test]
    fn strided_frame_roundtrip_ignores_padding() {
        let width = 12u32;
        let height = 4u32;
        let stride = rdi_bytes_per_line(width);
        assert_eq!(stride, 16);
        let mut buf = vec![0xA5u8; stride * height as usize];
        let mut expected = Vec::new();
        for y in 0..height {
            let line: Vec<u16> = (0..width)
                .map(|x| ((y * 100 + x * 17) % 1024) as u16)
                .collect();
            pack_raw10_line(&line, &mut buf[y as usize * stride..]).unwrap();
            expected.extend_from_slice(&line);
        }
        let unpacked = unpack_raw10_frame(&buf, width, height, stride).unwrap();
        assert_eq!(unpacked, expected);
    }
}
