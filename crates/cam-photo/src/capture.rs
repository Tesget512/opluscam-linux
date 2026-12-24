use crate::burst::{merge_bayer_burst, BurstMergeConfig};
use crate::dng::{write_dng, DngMetadata};
use crate::PhotoError;
use cam_core::{CameraMode, CameraProfile, RawFrame, StillFormat};
use cam_isp::{process_frame_cpu, IspConfig};
use jpeg_encoder::{ColorType, Encoder};
use std::fs;
use std::path::{Path, PathBuf};

/// Parameters controlling a single still capture job (Photo, Night, Pro RAW, 50MP, Micro).
#[derive(Clone, Debug)]
pub struct CaptureRequest {
    pub device_name: String,
    pub mode: CameraMode,
    pub format: StillFormat,
    pub jpeg_quality: u8,
    pub isp_config: IspConfig,
    pub burst_config: BurstMergeConfig,
}

/// Encoded output artifacts produced by `StillCapturePipeline`.
#[derive(Clone, Debug)]
pub struct CaptureArtifacts {
    pub width: u32,
    pub height: u32,
    pub frames_merged: usize,
    pub estimated_shifts: Vec<(i32, i32)>,
    pub jpeg_bytes: Option<Vec<u8>>,
    pub dng_bytes: Option<Vec<u8>>,
}

impl CaptureArtifacts {
    /// Writes generated JPEG and/or DNG artifacts to `output_dir` using `stem`
    /// as the base filename and returns the written paths.
    pub fn save_to_dir(
        &self,
        output_dir: impl AsRef<Path>,
        stem: &str,
    ) -> Result<Vec<PathBuf>, PhotoError> {
        let dir = output_dir.as_ref();
        fs::create_dir_all(dir)?;
        let mut written = Vec::new();
        if let Some(jpeg) = &self.jpeg_bytes {
            let p = dir.join(format!("{stem}.jpg"));
            fs::write(&p, jpeg)?;
            written.push(p);
        }
        if let Some(dng) = &self.dng_bytes {
            let p = dir.join(format!("{stem}.dng"));
            fs::write(&p, dng)?;
            written.push(p);
        }
        Ok(written)
    }
}

/// Offline-testable still capture pipeline converting single or multi-frame
/// RAW10 captures into JPEG and/or Adobe DNG 1.4+ artifacts.
pub struct StillCapturePipeline;

impl StillCapturePipeline {
    pub fn execute(
        cam: &CameraProfile,
        frames: &[RawFrame],
        req: &CaptureRequest,
    ) -> Result<CaptureArtifacts, PhotoError> {
        if frames.is_empty() {
            return Err(PhotoError::EmptyBurst);
        }

        let (working_raw, frames_merged, estimated_shifts) =
            if frames.len() > 1 && req.mode.is_multi_frame_still() {
                let merged = merge_bayer_burst(frames, &req.burst_config)?;
                (
                    merged.merged_frame,
                    merged.frame_count,
                    merged.estimated_shifts,
                )
            } else {
                (frames[0].clone(), 1, vec![(0, 0)])
            };

        let want_dng = matches!(req.format, StillFormat::DngRaw | StillFormat::RawPlusJpeg);
        let want_jpeg = matches!(
            req.format,
            StillFormat::Jpeg | StillFormat::RawPlusJpeg | StillFormat::Heif8 | StillFormat::Heif10
        );

        let dng_bytes = if want_dng {
            let meta = DngMetadata::from_profile(&req.device_name, cam, req.isp_config.wb_gains);
            Some(write_dng(&working_raw, &meta)?)
        } else {
            None
        };

        let (width, height, jpeg_bytes) = if want_jpeg {
            let isp_out = process_frame_cpu(&working_raw, &req.isp_config)?;
            let jpeg = encode_rgba8_to_jpeg(
                &isp_out.rgba8,
                isp_out.width,
                isp_out.height,
                req.jpeg_quality.clamp(50, 100),
            )?;
            (isp_out.width, isp_out.height, Some(jpeg))
        } else {
            (working_raw.width, working_raw.height, None)
        };

        Ok(CaptureArtifacts {
            width,
            height,
            frames_merged,
            estimated_shifts,
            jpeg_bytes,
            dng_bytes,
        })
    }
}

pub fn encode_rgba8_to_jpeg(
    rgba8: &[u8],
    width: u32,
    height: u32,
    quality: u8,
) -> Result<Vec<u8>, PhotoError> {
    let w = u16::try_from(width)
        .map_err(|_| PhotoError::Jpeg(format!("width {width} exceeds JPEG 65535 limit")))?;
    let h = u16::try_from(height)
        .map_err(|_| PhotoError::Jpeg(format!("height {height} exceeds JPEG 65535 limit")))?;
    let expected = (width as usize) * (height as usize) * 4;
    if rgba8.len() < expected {
        return Err(PhotoError::Jpeg(
            "RGBA8 buffer smaller than dimensions".into(),
        ));
    }

    let mut rgb = Vec::with_capacity((width as usize) * (height as usize) * 3);
    for px in rgba8[..expected].as_chunks::<4>().0 {
        rgb.push(px[0]);
        rgb.push(px[1]);
        rgb.push(px[2]);
    }

    let mut out = Vec::new();
    let encoder = Encoder::new(&mut out, quality);
    encoder
        .encode(&rgb, w, h, ColorType::Rgb)
        .map_err(|e| PhotoError::Jpeg(e.to_string()))?;
    Ok(out)
}
