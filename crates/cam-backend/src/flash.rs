use crate::BackendError;
use cam_core::{FlashMode, FlashProfile};
use std::fs;
use std::path::{Path, PathBuf};

/// Hardware-independent flash, continuous torch, and microscope illumination interface.
pub trait FlashController: Send {
    fn set_mode(&mut self, mode: FlashMode, torch_ratio: f32) -> Result<(), BackendError>;
    fn trigger_strobe(&mut self, intensity_ratio: f32, timeout_ms: u32)
        -> Result<(), BackendError>;
    fn current_mode(&self) -> FlashMode;
}

/// Drives Linux LED class flash nodes such as Qualcomm PM8350C MVFLASH
/// (`/sys/class/leds/white:flash`) used for rear flash and GC02M1B microscope fill.
#[derive(Debug)]
pub struct SysfsFlashController {
    sysfs_dir: PathBuf,
    max_torch_ma: u32,
    max_flash_ma: u32,
    max_timeout_ms: u32,
    mode: FlashMode,
}

impl SysfsFlashController {
    pub fn from_profile(profile: &FlashProfile) -> Self {
        Self {
            sysfs_dir: PathBuf::from(&profile.led_sysfs_path),
            max_torch_ma: profile.max_torch_ma,
            max_flash_ma: profile.max_flash_ma,
            max_timeout_ms: profile.max_flash_timeout_ms,
            mode: FlashMode::Off,
        }
    }

    pub fn at_path(path: impl AsRef<Path>, max_torch_ma: u32, max_flash_ma: u32) -> Self {
        Self {
            sysfs_dir: path.as_ref().to_path_buf(),
            max_torch_ma,
            max_flash_ma,
            max_timeout_ms: 1280,
            mode: FlashMode::Off,
        }
    }

    fn write_u32(&self, node: &str, value: u32) -> Result<(), BackendError> {
        let path = self.sysfs_dir.join(node);
        fs::write(path, format!("{value}\n"))?;
        Ok(())
    }

    fn read_max_brightness(&self) -> u32 {
        let path = self.sysfs_dir.join("max_brightness");
        fs::read_to_string(path)
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .unwrap_or(self.max_torch_ma)
    }
}

impl FlashController for SysfsFlashController {
    fn set_mode(&mut self, mode: FlashMode, torch_ratio: f32) -> Result<(), BackendError> {
        self.mode = mode;
        let max_b = self.read_max_brightness();
        let brightness = match mode {
            FlashMode::Torch => ((max_b as f32) * torch_ratio.clamp(0.05, 1.0)).round() as u32,
            FlashMode::Off | FlashMode::Auto | FlashMode::On => 0,
        };
        self.write_u32("brightness", brightness)
    }

    fn trigger_strobe(
        &mut self,
        intensity_ratio: f32,
        timeout_ms: u32,
    ) -> Result<(), BackendError> {
        let ma = ((self.max_flash_ma as f32) * intensity_ratio.clamp(0.1, 1.0)).round() as u32;
        let timeout_us = timeout_ms.clamp(10, self.max_timeout_ms) * 1000;
        self.write_u32("flash_brightness", ma * 1000)?;
        self.write_u32("flash_timeout", timeout_us)?;
        self.write_u32("flash_strobe", 1)
    }

    fn current_mode(&self) -> FlashMode {
        self.mode
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sysfs_flash_controller_writes_torch_and_strobe_nodes() {
        let dir = std::env::temp_dir().join(format!("opluscam-flash-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("max_brightness"), "500\n").unwrap();

        let mut ctrl = SysfsFlashController::at_path(&dir, 500, 1500);
        ctrl.set_mode(FlashMode::Torch, 0.35).unwrap();
        assert_eq!(
            fs::read_to_string(dir.join("brightness")).unwrap().trim(),
            "175"
        );

        ctrl.trigger_strobe(0.5, 250).unwrap();
        assert_eq!(
            fs::read_to_string(dir.join("flash_brightness"))
                .unwrap()
                .trim(),
            "750000"
        );
        assert_eq!(
            fs::read_to_string(dir.join("flash_timeout"))
                .unwrap()
                .trim(),
            "250000"
        );
        assert_eq!(
            fs::read_to_string(dir.join("flash_strobe")).unwrap().trim(),
            "1"
        );

        ctrl.set_mode(FlashMode::Off, 0.0).unwrap();
        assert_eq!(
            fs::read_to_string(dir.join("brightness")).unwrap().trim(),
            "0"
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
