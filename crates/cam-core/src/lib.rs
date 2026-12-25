//! Core domain types, MIPI RAW10 codecs, declarative device profiles,
//! per-sensor color calibration & tone curves, 3D `.cube` LUT parsing,
//! and 3A (AE/AWB/CAF) algorithms shared across `com.opluscam.linux`.

pub mod aaa;
pub mod calibration;
pub mod lut;
pub mod profile;
pub mod raw10;
pub mod types;

pub use aaa::{
    AeState, AfCalibration, AntiBandingMode, AwbController, AwbGains, CdafController, FocusPhase,
    FrameStats, HybridAfController, HybridAfPhase, PdafHint, MAX_DIGITAL_GAIN, STAT_ZONES_TOTAL,
    STAT_ZONES_X, STAT_ZONES_Y,
};
pub use calibration::{
    apply_color_look, lift_digital, linear_to_srgb, parse_oplus_eeprom_bytes,
    reconstruct_clipped_rgb, CcmEntry, ChromatixTuningMeta, EepromAfCalib, EepromAwbCalib,
    EepromCalibrationData, LocusPoint, SensorCalibration, ShadingTable, ToneCurveLut, LSC_COLS,
    LSC_NODES, LSC_ROWS, TONE_BIT_BASE, TONE_BIT_SHIFT, TONE_LUT_LEN, TONE_RANGE,
};
pub use lut::Lut3d;
pub use profile::{
    AnalogueGainModel, CameraProfile, DeviceMeta, DeviceProfile, DistortionModel, FlashProfile,
    FocusProfile, SensorModeProfile, VideoHwProfile,
};
pub use raw10::{
    pack_raw10_line, rdi_bytes_per_line, unpack_raw10_frame, unpack_raw10_line, RawFrame,
};
pub use types::{
    AspectRatio, BayerOrder, CameraMode, CameraRole, ColorFilter, FlashMode, FocalPreset,
    GridStyle, PhotoStyle, ProControls, StillFormat, StreamIntent, VideoCodec, VideoProfile,
    APP_ID,
};
