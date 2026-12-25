//! Computational photography still capture pipeline:
//! - Adobe DNG 1.4+ uncompressed CFA RAW writer with ColorMatrix1 & AsShotNeutral
//! - 5-level pyramid NCC Bayer-domain HDR+ & Night multi-frame alignment & 32-bit radiance merge
//! - Full-resolution 5x5 Malvar-He-Cutler demosaic, multi-scale Local Tone Mapping,
//!   edge-preserving chroma denoising, CAS sharpening, and EXIF-tagged JPEG export

pub mod burst;
pub mod capture;
pub mod dng;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum PhotoError {
    #[error("empty capture burst")]
    EmptyBurst,
    #[error("burst frames do not share identical dimensions and Bayer pattern")]
    BurstGeometryMismatch,
    #[error("RAW10 codec error: {0}")]
    Raw10(#[from] cam_core::raw10::Raw10Error),
    #[error("ISP processing error: {0}")]
    Isp(#[from] cam_isp::IspError),
    #[error("DNG encoding/parsing error: {0}")]
    Dng(String),
    #[error("JPEG encoding error: {0}")]
    Jpeg(String),
    #[error("filesystem I/O error: {0}")]
    Io(#[from] std::io::Error),
}

pub use burst::{
    merge_bayer_burst, merge_hdr_mosaic, BurstMergeConfig, BurstMergeResult, HdrMosaic,
};
pub use capture::{
    encode_rgb8_to_jpeg, encode_rgba8_to_jpeg, inject_basic_exif, inject_full_exif,
    CaptureArtifacts, CaptureRequest, ExifExtra, StillCapturePipeline,
};
pub use dng::{parse_dng_header_summary, write_dng, DngMetadata, DngSummary};

#[cfg(test)]
mod tests {
    use super::*;
    use cam_backend::{CameraBackend, MockReplayBackend, MockSceneConfig};
    use cam_core::{AspectRatio, CameraMode, CameraRole, DeviceProfile, StillFormat};
    use cam_isp::IspConfig;

    fn patch_std_dev(raw: &cam_core::RawFrame) -> f64 {
        let px = raw.unpack_u16().unwrap();
        let w = raw.width as usize;
        let h = raw.height as usize;
        let mut vals = Vec::new();
        for y in (h * 3 / 4)..(h - 4) {
            for x in 4..(w / 5) {
                vals.push(px[y * w + x] as f64);
            }
        }
        let mean = vals.iter().sum::<f64>() / vals.len() as f64;
        let var = vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / vals.len() as f64;
        var.sqrt()
    }

    #[test]
    fn night_burst_aligns_jittered_frames_reduces_noise_and_writes_raw_plus_jpeg() {
        let toml_text = include_str!("../../../configs/profiles/realme-gt2-pro-ferrari.toml");
        let profile = DeviceProfile::from_toml_str(toml_text).unwrap();
        let scene = MockSceneConfig {
            true_focus_position: 460,
            burst_shifts: vec![(0, 0), (2, -2), (-2, 2), (2, 2)],
            noise_amplitude: 18,
        };
        let mut backend = MockReplayBackend::from_profile(&profile, scene);
        let cam = backend.select_camera(CameraRole::RearMain).unwrap().clone();
        backend.start_stream(64, 48).unwrap();

        let frames: Vec<_> = (0..4).map(|_| backend.next_frame().unwrap()).collect();
        let single_noise = patch_std_dev(&frames[0]);

        let merged = merge_bayer_burst(&frames, &BurstMergeConfig::default()).unwrap();
        assert_eq!(merged.frame_count, 4);
        assert_eq!(merged.estimated_shifts[0], (0, 0));

        let merged_noise = patch_std_dev(&merged.merged_frame);
        assert!(
            merged_noise < single_noise * 0.78,
            "expected multi-frame merge to cut noise: single={single_noise:.2}, merged={merged_noise:.2}"
        );

        let req = CaptureRequest::standard(
            profile.device.name.clone(),
            CameraMode::Night,
            StillFormat::RawPlusJpeg,
            AspectRatio::Ratio4x3,
            IspConfig {
                rotation_cw: cam.upright_rotation_cw(),
                ..IspConfig::default()
            },
        );

        let artifacts = StillCapturePipeline::execute(&cam, &frames, &req).unwrap();
        assert_eq!(artifacts.frames_merged, 4);
        assert_eq!((artifacts.width, artifacts.height), (48, 64));

        let jpeg = artifacts.jpeg_bytes.as_ref().unwrap();
        assert!(jpeg.len() > 200);
        assert_eq!(&jpeg[0..2], &[0xFF, 0xD8]); // JPEG SOI
        assert_eq!(&jpeg[2..4], &[0xFF, 0xE1]); // EXIF APP1
        assert_eq!(&jpeg[jpeg.len() - 2..], &[0xFF, 0xD9]); // JPEG EOI
        assert!(artifacts.thumb_rgba8.is_some());

        let dng = artifacts.dng_bytes.as_ref().unwrap();
        let summary = parse_dng_header_summary(dng).unwrap();
        assert_eq!(summary.width, 64);
        assert_eq!(summary.height, 48);
        assert_eq!(summary.bits_per_sample, 16);
        assert_eq!(summary.orientation, 6); // 90 CW
        assert_eq!(summary.cfa_pattern, [0, 1, 1, 2]); // IMX766 RGGB
        assert_eq!(summary.dng_version, [1, 4, 0, 0]);
        assert_eq!(summary.black_level, cam.black_level as u32);
        assert_eq!(summary.white_level, cam.white_level as u32);
        assert_eq!(summary.strip_byte_count, 64 * 48 * 2);
    }
}
