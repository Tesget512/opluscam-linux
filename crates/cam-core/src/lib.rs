//! Core domain types, MIPI RAW10 codecs, declarative device profiles,
//! 3D `.cube` LUT parsing, and 3A (AE/AWB/CDAF) algorithms shared across
//! `com.opluscam.linux`.

pub mod aaa;
pub mod lut;
pub mod profile;
pub mod raw10;
pub mod types;

pub use aaa::{AeState, AwbGains, CdafController, FocusPhase, FrameStats};
pub use lut::Lut3d;
pub use profile::{
    AnalogueGainModel, CameraProfile, DeviceMeta, DeviceProfile, DistortionModel, FlashProfile,
    FocusProfile, VideoHwProfile,
};
pub use raw10::{
    pack_raw10_line, rdi_bytes_per_line, unpack_raw10_frame, unpack_raw10_line, RawFrame,
};
pub use types::{
    AspectRatio, BayerOrder, CameraMode, CameraRole, ColorFilter, FlashMode, FocalPreset,
    GridStyle, ProControls, StillFormat, VideoCodec, VideoProfile, APP_ID,
};
