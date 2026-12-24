use crate::VideoError;
use cam_isp::{align_up, Nv12Frame};

/// Hardware buffer geometry contract for Qualcomm Iris VPU20 (`qcom-iris-encoder`)
/// and generic Linux V4L2 M2M NV12 encoders.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Nv12BufferLayout {
    pub visible_width: u32,
    pub visible_height: u32,
    pub aligned_width: u32,
    pub aligned_height: u32,
    pub y_stride: usize,
    pub uv_offset: usize,
    pub total_bytes: usize,
}

impl Nv12BufferLayout {
    pub const fn compute(width: u32, height: u32, width_align: u32, height_align: u32) -> Self {
        let aligned_width = align_up(width, width_align);
        let aligned_height = align_up(height, height_align);
        let y_stride = aligned_width as usize;
        let uv_offset = (aligned_width as usize) * (aligned_height as usize);
        let total_bytes = uv_offset + uv_offset / 2;
        Self {
            visible_width: width,
            visible_height: height,
            aligned_width,
            aligned_height,
            y_stride,
            uv_offset,
            total_bytes,
        }
    }

    pub fn validate_frame(&self, frame: &Nv12Frame) -> Result<(), VideoError> {
        let vis = (frame.visible_width, frame.visible_height);
        if vis != (self.visible_width, self.visible_height) {
            return Err(VideoError::Nv12Contract(format!(
                "visible dimensions {}x{} do not match planned {}x{}",
                frame.visible_width, frame.visible_height, self.visible_width, self.visible_height
            )));
        }
        let aligned = (frame.aligned_width, frame.aligned_height);
        if aligned != (self.aligned_width, self.aligned_height) {
            return Err(VideoError::Nv12Contract(format!(
                "aligned dimensions {}x{} do not match required {}x{}",
                frame.aligned_width, frame.aligned_height, self.aligned_width, self.aligned_height
            )));
        }
        if frame.data.len() != self.total_bytes {
            return Err(VideoError::Nv12Contract(format!(
                "NV12 buffer length {} != expected {}",
                frame.data.len(),
                self.total_bytes
            )));
        }
        Ok(())
    }
}
