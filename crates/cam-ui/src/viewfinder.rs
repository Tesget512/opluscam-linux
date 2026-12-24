use cam_isp::{negotiate_drm_modifier, DRM_FORMAT_ABGR8888, DRM_FORMAT_MOD_LINEAR};

/// Describes an exported single-plane RGBA/ABGR DMA-BUF produced by the Vulkan GPU-ISP.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DmabufFrameDesc {
    pub fd: i32,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub offset: u32,
    pub drm_fourcc: u32,
    pub drm_modifier: u64,
}

impl DmabufFrameDesc {
    pub fn linear_rgba(fd: i32, width: u32, height: u32, stride: u32) -> Self {
        Self {
            fd,
            width,
            height,
            stride,
            offset: 0,
            drm_fourcc: DRM_FORMAT_ABGR8888,
            drm_modifier: DRM_FORMAT_MOD_LINEAR,
        }
    }
}

/// Selected viewfinder texture delivery mechanism between `cam-isp` and GTK4.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViewfinderTransport {
    /// Zero-copy `GdkDmabufTextureBuilder` + `GtkGraphicsOffload` using the negotiated modifier.
    DmabufZeroCopy { modifier: u64 },
    /// Safe fallback uploading RGBA8 frames via `GdkMemoryTexture` (works on every compositor).
    CpuMemoryTexture,
}

impl ViewfinderTransport {
    /// Selects DMA-BUF zero-copy only when both producer (Vulkan ISP) and
    /// consumer (Wayland compositor / GTK4) agree on a DRM format modifier;
    /// otherwise falls back cleanly to `CpuMemoryTexture`.
    pub fn negotiate(
        vulkan_dmabuf_ready: bool,
        producer_modifiers: &[u64],
        compositor_modifiers: &[u64],
    ) -> Self {
        if !vulkan_dmabuf_ready {
            return Self::CpuMemoryTexture;
        }
        match negotiate_drm_modifier(producer_modifiers, compositor_modifiers) {
            Some(modifier) => Self::DmabufZeroCopy { modifier },
            None => Self::CpuMemoryTexture,
        }
    }

    /// Runtime downgrade triggered if `GdkDmabufTextureBuilder::build()` rejects a frame.
    pub fn fallback_to_cpu(&mut self) {
        *self = Self::CpuMemoryTexture;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transport_negotiates_dmabuf_and_falls_back_cleanly_to_cpu() {
        let mut t = ViewfinderTransport::negotiate(
            true,
            &[DRM_FORMAT_MOD_LINEAR],
            &[DRM_FORMAT_MOD_LINEAR],
        );
        assert_eq!(
            t,
            ViewfinderTransport::DmabufZeroCopy {
                modifier: DRM_FORMAT_MOD_LINEAR
            }
        );

        t.fallback_to_cpu();
        assert_eq!(t, ViewfinderTransport::CpuMemoryTexture);

        assert_eq!(
            ViewfinderTransport::negotiate(
                false,
                &[DRM_FORMAT_MOD_LINEAR],
                &[DRM_FORMAT_MOD_LINEAR]
            ),
            ViewfinderTransport::CpuMemoryTexture
        );
        assert_eq!(
            ViewfinderTransport::negotiate(true, &[0x1234], &[0x5678]),
            ViewfinderTransport::CpuMemoryTexture
        );
    }
}
