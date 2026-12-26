use crate::cpu::{preview_dimensions, rgba8_to_nv12_bt709};
use crate::shaders::{
    compile_wgsl_to_spirv, NV12_TO_PREVIEW_RGBA_WGSL, PASS1_WGSL, PASS2_WGSL, PREVIEW_FAST_WGSL,
    PREVIEW_NV12_WGSL, PREVIEW_VIDEO_FAST_WGSL, STILL_PHOTO_WGSL,
};
use crate::{align_up, IspConfig, IspError, IspOutput, DRM_FORMAT_MOD_LINEAR};
use ash::vk;
use cam_core::{BayerOrder, FrameStats, RawFrame, ToneCurveLut, STAT_ZONES_TOTAL, TONE_LUT_LEN};
use std::ffi::CStr;

/// Packed 4-bytes-per-u32 tone LUT length (`1921.div_ceil(4) = 481` u32 words,
/// 1,924 B total -> stays 100% resident in L1/UCHE cache with zero LDS/barriers).
const PACKED_TONE_WORDS: usize = TONE_LUT_LEN.div_ceil(4);

fn pack_tone_lut_u32(srgb_u8: &[u8]) -> [u32; PACKED_TONE_WORDS] {
    let mut words = [0u32; PACKED_TONE_WORDS];
    for (i, &b) in srgb_u8.iter().take(TONE_LUT_LEN).enumerate() {
        words[i >> 2] |= u32::from(b) << ((i & 3) * 8);
    }
    words
}

fn vk_pipeline_cache_path() -> std::path::PathBuf {
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
        if !xdg.is_empty() {
            return std::path::PathBuf::from(xdg)
                .join("opluscam")
                .join("vk_pipeline_v1.bin");
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        if !home.is_empty() {
            return std::path::PathBuf::from(home)
                .join(".cache")
                .join("opluscam")
                .join("vk_pipeline_v1.bin");
        }
    }
    std::path::PathBuf::from("/tmp/opluscam-vk-pipeline-v1.bin")
}

fn load_vk_pipeline_cache(device: &ash::Device) -> vk::PipelineCache {
    let path = vk_pipeline_cache_path();
    let initial = std::fs::read(&path)
        .ok()
        .filter(|b| b.len() >= 16 && b.len() <= 32 * 1024 * 1024)
        .unwrap_or_default();
    let info = vk::PipelineCacheCreateInfo::default().initial_data(&initial);
    unsafe { device.create_pipeline_cache(&info, None) }.unwrap_or(vk::PipelineCache::null())
}

fn save_vk_pipeline_cache(device: &ash::Device, cache: vk::PipelineCache) {
    if cache == vk::PipelineCache::null() {
        return;
    }
    let Ok(bytes) = (unsafe { device.get_pipeline_cache_data(cache) }) else {
        return;
    };
    if bytes.is_empty() {
        return;
    }
    let path = vk_pipeline_cache_path();
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    if std::fs::write(&tmp, &bytes).is_ok() {
        let _ = std::fs::rename(&tmp, &path);
    }
}

/// Runtime capabilities probed from the system Vulkan 1.1+ compute device
/// (e.g. Mesa Turnip on Adreno A730, Panfrost, or Lavapipe in CI).
#[derive(Clone, Debug)]
pub struct VulkanIspCapabilities {
    pub device_name: String,
    pub supports_dmabuf_fd: bool,
    pub supports_drm_modifiers: bool,
    pub exported_modifiers: Vec<u64>,
}

/// Probes Vulkan 1.1+ compute capability and validates that all WGSL shaders
/// compile into Vulkan shader modules on the available ICD (including Lavapipe).
pub fn probe_vulkan_isp() -> Result<VulkanIspCapabilities, IspError> {
    let entry = unsafe { ash::Entry::load() }
        .map_err(|e| IspError::VulkanUnavailable(format!("failed to load libvulkan: {e}")))?;

    let app_info = vk::ApplicationInfo::default().api_version(vk::make_api_version(0, 1, 1, 0));
    let instance_info = vk::InstanceCreateInfo::default().application_info(&app_info);
    let instance = unsafe { entry.create_instance(&instance_info, None) }
        .map_err(|e| IspError::VulkanUnavailable(format!("vkCreateInstance failed: {e}")))?;

    let result = (|| -> Result<VulkanIspCapabilities, IspError> {
        let pdevs = unsafe { instance.enumerate_physical_devices() }
            .map_err(|e| IspError::VulkanUnavailable(format!("enumerate devices failed: {e}")))?;
        let pdev = *pdevs
            .first()
            .ok_or_else(|| IspError::VulkanUnavailable("no Vulkan physical device found".into()))?;

        let props = unsafe { instance.get_physical_device_properties(pdev) };
        let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
            .to_string_lossy()
            .into_owned();

        let exts =
            unsafe { instance.enumerate_device_extension_properties(pdev) }.unwrap_or_default();
        let has_ext = |target: &CStr| {
            exts.iter().any(|e| {
                let c = unsafe { CStr::from_ptr(e.extension_name.as_ptr()) };
                c == target
            })
        };

        let supports_dmabuf_fd = has_ext(ash::khr::external_memory_fd::NAME)
            && has_ext(ash::ext::external_memory_dma_buf::NAME);
        let supports_drm_modifiers = has_ext(ash::ext::image_drm_format_modifier::NAME);

        let queue_families = unsafe { instance.get_physical_device_queue_family_properties(pdev) };
        let compute_family = queue_families
            .iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            .ok_or_else(|| IspError::VulkanUnavailable("no Vulkan compute queue family".into()))?
            as u32;

        let priorities = [1.0_f32];
        let q_info = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(compute_family)
            .queue_priorities(&priorities)];
        let dev_info = vk::DeviceCreateInfo::default().queue_create_infos(&q_info);
        let device = unsafe { instance.create_device(pdev, &dev_info, None) }
            .map_err(|e| IspError::VulkanUnavailable(format!("vkCreateDevice failed: {e}")))?;

        let spv1 = compile_wgsl_to_spirv(PASS1_WGSL)?;
        let spv2 = compile_wgsl_to_spirv(PASS2_WGSL)?;
        let spv_fast = compile_wgsl_to_spirv(PREVIEW_FAST_WGSL)?;
        let spv_video_fast = compile_wgsl_to_spirv(PREVIEW_VIDEO_FAST_WGSL)?;
        let spv_nv12 = compile_wgsl_to_spirv(PREVIEW_NV12_WGSL)?;
        let spv_tap = compile_wgsl_to_spirv(NV12_TO_PREVIEW_RGBA_WGSL)?;
        let m1 = unsafe {
            device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&spv1), None)
        };
        let m2 = unsafe {
            device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&spv2), None)
        };
        let m3 = unsafe {
            device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&spv_fast), None)
        };
        let m3v = unsafe {
            device.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(&spv_video_fast),
                None,
            )
        };
        let m4 = unsafe {
            device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&spv_nv12), None)
        };
        let m5 = unsafe {
            device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&spv_tap), None)
        };

        if let Ok(module) = m1 {
            unsafe { device.destroy_shader_module(module, None) };
        }
        if let Ok(module) = m2 {
            unsafe { device.destroy_shader_module(module, None) };
        }
        if let Ok(module) = m3 {
            unsafe { device.destroy_shader_module(module, None) };
        }
        if let Ok(module) = m3v {
            unsafe { device.destroy_shader_module(module, None) };
        }
        if let Ok(module) = m4 {
            unsafe { device.destroy_shader_module(module, None) };
        }
        if let Ok(module) = m5 {
            unsafe { device.destroy_shader_module(module, None) };
        }
        unsafe { device.destroy_device(None) };

        m1.map_err(|e| IspError::Shader(format!("pass1 vkCreateShaderModule: {e}")))?;
        m2.map_err(|e| IspError::Shader(format!("pass2 vkCreateShaderModule: {e}")))?;
        m3.map_err(|e| IspError::Shader(format!("preview_fast vkCreateShaderModule: {e}")))?;
        m3v.map_err(|e| IspError::Shader(format!("preview_video_fast vkCreateShaderModule: {e}")))?;
        m4.map_err(|e| IspError::Shader(format!("preview_nv12 vkCreateShaderModule: {e}")))?;
        m5.map_err(|e| IspError::Shader(format!("nv12_to_preview vkCreateShaderModule: {e}")))?;

        let exported_modifiers = if supports_dmabuf_fd {
            vec![DRM_FORMAT_MOD_LINEAR]
        } else {
            Vec::new()
        };

        Ok(VulkanIspCapabilities {
            device_name: name,
            supports_dmabuf_fd,
            supports_drm_modifiers,
            exported_modifiers,
        })
    })();

    unsafe { instance.destroy_instance(None) };
    result
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct PreviewUniformsGpu {
    pub(crate) src_width: u32,
    pub(crate) src_height: u32,
    pub(crate) src_stride: u32,
    pub(crate) bayer_order: u32,
    pub(crate) dst_width: u32,
    pub(crate) dst_height: u32,
    pub(crate) rotation_cw: u32,
    pub(crate) mirror_x: u32,
    pub(crate) undistort_mode: u32,
    pub(crate) flags: u32,
    pub(crate) color_filter: u32,
    pub(crate) _pad0: u32,
    pub(crate) black_level: f32,
    pub(crate) inv_white_span: f32,
    pub(crate) digital_zoom: f32,
    pub(crate) lsc_attenuation: f32,
    pub(crate) dist_fx_fy_cx_cy: [f32; 4],
    pub(crate) dist_cal_frect_k1: [f32; 4],
    pub(crate) dist_k2_af_roi: [f32; 4], // [k2, af_u, af_v, digital_gain]
    pub(crate) wb_gains: [f32; 4],       // [wb_r, wb_g, wb_b, sharpen_strength]
    pub(crate) ccm_row0: [f32; 4],       // [m00, m01, m02, eis_u]
    pub(crate) ccm_row1: [f32; 4],       // [m10, m11, m12, eis_v]
    pub(crate) ccm_row2: [f32; 4],       // [m20, m21, m22, white_level]
    pub(crate) nv12_layout: [u32; 4],    // [stride_words, y_rows, preview_stride_words, 0]
    pub(crate) tuning_params: [f32; 4],  // [hdr_preview_strength, luma_nr, chroma_nr, 0.0]
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Nv12TapUniformsGpu {
    src_width: u32,
    src_height: u32,
    src_stride_bytes: u32,
    src_y_rows: u32,
    dst_width: u32,
    dst_height: u32,
    dst_stride_words: u32,
    rotation_cw: u32,
    mirror_x: u32,
    flags: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PreviewStatsGpu {
    histogram: [u32; 256],
    zones: [u32; STAT_ZONES_TOTAL * 4],
    sum_r: u32,
    sum_g: u32,
    sum_b: u32,
    sum_luma_post: u32,
    sample_count: u32,
    clipped_count: u32,
    sharpness_accum: u32,
    sharpness_luma: u32,
}

const _: () = assert!(std::mem::size_of::<PreviewUniformsGpu>() == 208);
const _: () = assert!(std::mem::size_of::<Nv12TapUniformsGpu>() == 48);
const _: () = assert!(std::mem::size_of::<PreviewStatsGpu>() == (256 + 768 + 8) * 4);

pub(crate) struct MappedGpuBuffer {
    pub(crate) buffer: vk::Buffer,
    pub(crate) memory: vk::DeviceMemory,
    pub(crate) size: u64,
    pub(crate) ptr: *mut u8,
}

impl MappedGpuBuffer {
    pub(crate) fn create(
        device: &ash::Device,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        size: u64,
        usage: vk::BufferUsageFlags,
    ) -> Result<Self, IspError> {
        let alloc_size = size.max(16);
        let buf_info = vk::BufferCreateInfo::default()
            .size(alloc_size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { device.create_buffer(&buf_info, None) }
            .map_err(|e| IspError::VulkanUnavailable(format!("vkCreateBuffer: {e}")))?;
        let req = unsafe { device.get_buffer_memory_requirements(buffer) };
        let cached = vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT
            | vk::MemoryPropertyFlags::HOST_CACHED;
        let wanted = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let find_mem = |flags: vk::MemoryPropertyFlags| {
            (0..mem_props.memory_type_count).find(|&i| {
                (req.memory_type_bits & (1 << i)) != 0
                    && mem_props.memory_types[i as usize]
                        .property_flags
                        .contains(flags)
            })
        };
        let mem_type = find_mem(cached)
            .or_else(|| find_mem(wanted))
            .ok_or_else(|| {
                unsafe { device.destroy_buffer(buffer, None) };
                IspError::VulkanUnavailable("no HOST_VISIBLE|HOST_COHERENT memory type".into())
            })?;
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type);
        let memory = unsafe { device.allocate_memory(&alloc_info, None) }.map_err(|e| {
            unsafe { device.destroy_buffer(buffer, None) };
            IspError::VulkanUnavailable(format!("vkAllocateMemory: {e}"))
        })?;
        if let Err(e) = unsafe { device.bind_buffer_memory(buffer, memory, 0) } {
            unsafe {
                device.free_memory(memory, None);
                device.destroy_buffer(buffer, None);
            }
            return Err(IspError::VulkanUnavailable(format!(
                "vkBindBufferMemory: {e}"
            )));
        }
        let ptr = unsafe { device.map_memory(memory, 0, alloc_size, vk::MemoryMapFlags::empty()) }
            .map_err(|e| {
            unsafe {
                device.free_memory(memory, None);
                device.destroy_buffer(buffer, None);
            }
            IspError::VulkanUnavailable(format!("vkMapMemory: {e}"))
        })? as *mut u8;
        Ok(Self {
            buffer,
            memory,
            size: alloc_size,
            ptr,
        })
    }

    pub(crate) fn destroy(&self, device: &ash::Device) {
        unsafe {
            device.unmap_memory(self.memory);
            device.destroy_buffer(self.buffer, None);
            device.free_memory(self.memory, None);
        }
    }
}

#[cfg(unix)]
struct DmabufNv12Slot {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    size: u64,
    desc_set: vk::DescriptorSet,
    fd: std::os::fd::OwnedFd,
}

#[cfg(unix)]
struct DmabufNv12Pool {
    width: u32,
    height: u32,
    stride_bytes: u32,
    aligned_height: u32,
    total_bytes: usize,
    desc_pool: vk::DescriptorPool,
    slots: Vec<DmabufNv12Slot>,
}

/// Zero-copy exported linear RGBA8 DMA-BUF viewfinder frame (`DRM_FORMAT_ABGR8888`,
/// `DRM_FORMAT_MOD_LINEAR`) ready for `gdk::DmabufTextureBuilder` without CPU readback.
#[cfg(unix)]
#[derive(Debug)]
pub struct DmabufPreviewOutput {
    pub fd: std::os::fd::OwnedFd,
    pub width: u32,
    pub height: u32,
    pub stride_bytes: u32,
    pub stats: FrameStats,
}

#[cfg(unix)]
struct DmabufPreviewPool {
    width: u32,
    height: u32,
    stride_bytes: u32,
    next_slot: usize,
    desc_pool: vk::DescriptorPool,
    slots: Vec<DmabufNv12Slot>,
}

#[cfg(unix)]
impl DmabufPreviewPool {
    fn destroy(self, device: &ash::Device) {
        unsafe {
            let _ = device.device_wait_idle();
            for slot in self.slots {
                drop(slot.fd);
                device.destroy_buffer(slot.buffer, None);
                device.free_memory(slot.memory, None);
            }
            device.destroy_descriptor_pool(self.desc_pool, None);
        }
    }
}

#[cfg(unix)]
impl DmabufNv12Pool {
    fn destroy(self, device: &ash::Device) {
        unsafe {
            let _ = device.device_wait_idle();
            for slot in self.slots {
                drop(slot.fd);
                device.destroy_buffer(slot.buffer, None);
                device.free_memory(slot.memory, None);
            }
            device.destroy_descriptor_pool(self.desc_pool, None);
        }
    }
}

#[cfg(unix)]
struct ImportedRawSlot {
    slot_index: usize,
    raw_fd_tag: i32,
    size: u64,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
}

/// Persistent Vulkan 1.1 Compute ISP engine executing `preview_fast.wgsl`,
/// `preview_video_fast.wgsl`, & `preview_nv12.wgsl` on Adreno 730 (Mesa Turnip)
/// or any Vulkan compute ICD. Supports single-upload dual-dispatch, zero-copy
/// V4L2 `VIDIOC_EXPBUF` RAW10 DMA-BUF import, and zero-copy DMA-BUF NV12 export
/// directly into Qualcomm Iris VPU20 (`V4L2_MEMORY_DMABUF`).
pub struct VulkanPreviewIsp {
    _entry: ash::Entry,
    instance: ash::Instance,
    device: ash::Device,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    queue: vk::Queue,
    command_pool: vk::CommandPool,
    command_buffer: vk::CommandBuffer,
    fence: vk::Fence,
    desc_set_layout: vk::DescriptorSetLayout,
    desc_pool: vk::DescriptorPool,
    preview_desc_set: vk::DescriptorSet,
    nv12_desc_set: vk::DescriptorSet,
    pipeline_cache: vk::PipelineCache,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    video_preview_pipeline: vk::Pipeline,
    nv12_pipeline: vk::Pipeline,
    still_pipeline: vk::Pipeline,
    burst_engine: Option<crate::burst_gpu::GpuBurstHdrEngine>,
    tap_desc_set_layout: vk::DescriptorSetLayout,
    tap_pipeline_layout: vk::PipelineLayout,
    tap_pipeline: vk::Pipeline,
    tap_desc_pool: vk::DescriptorPool,
    tap_desc_set: vk::DescriptorSet,
    uniform_buf: MappedGpuBuffer,
    nv12_uniform_buf: MappedGpuBuffer,
    tap_uniform_buf: MappedGpuBuffer,
    lsc_buf: MappedGpuBuffer,
    stats_buf: MappedGpuBuffer,
    raw_buf: MappedGpuBuffer,
    out_buf: MappedGpuBuffer,
    nv12_out_buf: MappedGpuBuffer,
    photo_tone_buf: MappedGpuBuffer,
    master_tone_buf: MappedGpuBuffer,
    video_tone_buf: MappedGpuBuffer,
    bound_preview_tone_lut: u8,
    dmabuf_export_supported: bool,
    #[cfg(unix)]
    dmabuf_pool: Option<DmabufNv12Pool>,
    #[cfg(unix)]
    preview_dmabuf_pool: Option<DmabufPreviewPool>,
    #[cfg(unix)]
    imported_raw_slots: Vec<ImportedRawSlot>,
    #[cfg(unix)]
    active_imported_raw: Option<usize>,
    #[cfg(unix)]
    bound_raw_buffer: vk::Buffer,
    #[cfg(unix)]
    raw_dmabuf_import_disabled: bool,
    descriptors_dirty: bool,
    last_raw_sig: Option<(u64, u64, usize)>,
    preuploaded_raw_sig: Option<(u64, u64, usize)>,
    device_name: String,
}

unsafe impl Send for VulkanPreviewIsp {}

pub(crate) fn build_uniforms(
    raw: &RawFrame,
    cfg: &IspConfig,
    dst_w: u32,
    dst_h: u32,
) -> PreviewUniformsGpu {
    let bayer_order = match raw.bayer {
        BayerOrder::Rggb => 0u32,
        BayerOrder::Grbg => 1u32,
        BayerOrder::Gbrg => 2u32,
        BayerOrder::Bggr => 3u32,
    };
    let (undistort_mode, dist_fx_fy_cx_cy, dist_cal_frect_k1, k2) = match &cfg.undistort {
        Some(d) => (
            1u32,
            [d.fx, d.fy, d.cx, d.cy],
            [d.calib_width, d.calib_height, d.rectilinear_focal_px, d.k1],
            d.k2,
        ),
        None if cfg.circular_fisheye_mask => (2u32, [0.0; 4], [4080.0, 3060.0, 1420.0, 0.0], 0.0),
        None => (0u32, [0.0; 4], [4080.0, 3060.0, 1420.0, 0.0], 0.0),
    };
    let mut flags = 0u32;
    if cfg.focus_peaking {
        flags |= 1;
    }
    if cfg.zebra_highlights {
        flags |= 2;
    }
    if cfg.is_video_pipeline {
        flags |= 4;
    }
    if cfg.is_quad_bayer {
        flags |= 8;
    }
    if cfg.skip_stats {
        flags |= 16;
    }
    if cfg.photo_style == cam_core::PhotoStyle::ProMaster {
        flags |= 32;
    }
    let inv_span = 1.0 / (raw.white_level.saturating_sub(raw.black_level).max(1) as f32);
    PreviewUniformsGpu {
        src_width: raw.width,
        src_height: raw.height,
        src_stride: raw.stride as u32,
        bayer_order,
        dst_width: dst_w,
        dst_height: dst_h,
        rotation_cw: cfg.rotation_cw % 360,
        mirror_x: u32::from(cfg.mirror_x),
        undistort_mode,
        flags,
        color_filter: cfg.color_filter.shader_index(),
        _pad0: (raw.analogue_gain.clamp(1.0, 256.0) * 256.0).round() as u32,
        black_level: raw.black_level as f32,
        inv_white_span: inv_span,
        digital_zoom: cfg.digital_zoom.max(1.0),
        lsc_attenuation: cfg.lsc_attenuation.clamp(0.0, 1.0),
        dist_fx_fy_cx_cy,
        dist_cal_frect_k1,
        dist_k2_af_roi: [
            k2,
            cfg.focus_roi.0.clamp(0.05, 0.95),
            cfg.focus_roi.1.clamp(0.05, 0.95),
            cfg.digital_gain.clamp(1.0, 12.0),
        ],
        wb_gains: [
            cfg.wb_gains.r,
            cfg.wb_gains.g,
            cfg.wb_gains.b,
            cfg.sharpen_strength.clamp(0.0, 0.8),
        ],
        ccm_row0: [
            cfg.ccm[0][0],
            cfg.ccm[0][1],
            cfg.ccm[0][2],
            cfg.eis_offset.0.clamp(-0.08, 0.08),
        ],
        ccm_row1: [
            cfg.ccm[1][0],
            cfg.ccm[1][1],
            cfg.ccm[1][2],
            cfg.eis_offset.1.clamp(-0.08, 0.08),
        ],
        ccm_row2: [
            cfg.ccm[2][0],
            cfg.ccm[2][1],
            cfg.ccm[2][2],
            raw.white_level as f32,
        ],
        nv12_layout: [0, 0, 0, (raw.analogue_gain.max(1.0) * 100.0).round() as u32],
        tuning_params: [
            cfg.hdr_preview_strength.clamp(0.0, 1.0),
            cfg.luma_nr_strength.clamp(0.0, 1.0),
            cfg.chroma_nr_strength.clamp(0.0, 1.0),
            cfg.eis_roll_rad.clamp(-0.08, 0.08),
        ],
    }
}

/// Computes coalesced Vulkan workgroup dispatch `(gx, gy)` for `preview_fast` /
/// `nv12_to_preview_rgba`: swaps X/Y workgroups when `rotation_cw == 90 || 270`
/// so `lid.x` sweeps horizontally along landscape sensor/NV12 scanlines.
#[inline]
pub(crate) fn preview_dispatch_groups(dst_w: u32, dst_h: u32, rotation_cw: u32) -> (u32, u32) {
    let rot = rotation_cw % 360;
    if rot == 90 || rot == 270 {
        (dst_h.div_ceil(16), dst_w.div_ceil(16))
    } else {
        (dst_w.div_ceil(16), dst_h.div_ceil(16))
    }
}

/// Computes coalesced 2x2-block Vulkan workgroup dispatch `(gx, gy)` for
/// `preview_video_fast.wgsl` (`@workgroup_size(8, 8, 1)` = 64 threads = 1 Adreno wave,
/// 1 thread per 2x2 output block = 16x16 pixels/WG, 0 B LDS, 0 barriers).
#[inline]
fn video_preview_dispatch_groups(dst_w: u32, dst_h: u32, rotation_cw: u32) -> (u32, u32) {
    let bw = dst_w.div_ceil(2);
    let bh = dst_h.div_ceil(2);
    let rot = rotation_cw % 360;
    if rot == 90 || rot == 270 {
        (bh.div_ceil(8), bw.div_ceil(8))
    } else {
        (bw.div_ceil(8), bh.div_ceil(8))
    }
}

/// Routes high-resolution (>= 1 MP) Video-pipeline viewfinder previews through
/// the 2x2-block-deduplicated `preview_video_fast.wgsl` shader for locked 60fps
/// unrecording 1080x1920 preview, while keeping Photo mode on per-pixel `preview_fast`.
#[inline]
fn use_fast_video_preview(cfg: &IspConfig, dst_w: u32, dst_h: u32) -> bool {
    cfg.is_video_pipeline && (dst_w as u64) * (dst_h as u64) >= 1_000_000
}

#[allow(clippy::too_many_arguments)]
fn build_tap_uniforms(
    src_w: u32,
    src_h: u32,
    src_stride_bytes: u32,
    src_y_rows: u32,
    dst_w: u32,
    dst_h: u32,
    dst_stride_words: u32,
    preview_cfg: &IspConfig,
) -> Nv12TapUniformsGpu {
    let mut flags = 0u32;
    if preview_cfg.focus_peaking {
        flags |= 1;
    }
    if preview_cfg.zebra_highlights {
        flags |= 2;
    }
    Nv12TapUniformsGpu {
        src_width: src_w,
        src_height: src_h,
        src_stride_bytes,
        src_y_rows,
        dst_width: dst_w,
        dst_height: dst_h,
        dst_stride_words,
        rotation_cw: preview_cfg.rotation_cw % 360,
        mirror_x: u32::from(preview_cfg.mirror_x),
        flags,
        _pad0: 0,
        _pad1: 0,
    }
}

fn rotate_af_roi_to_landscape(roi: (f32, f32), preview_rot_cw: u32) -> (f32, f32) {
    let (du, dv) = roi;
    match preview_rot_cw % 360 {
        90 => (dv, 1.0 - du),
        180 => (1.0 - du, 1.0 - dv),
        270 => (1.0 - dv, du),
        _ => (du, dv),
    }
}

fn decode_gpu_stats(gpu_stats: &PreviewStatsGpu) -> FrameStats {
    let mut stats = FrameStats {
        histogram: gpu_stats.histogram,
        zone_rgb: vec![[0.0; 3]; STAT_ZONES_TOTAL],
        zone_counts: vec![0; STAT_ZONES_TOTAL],
        ..Default::default()
    };
    for z in 0..STAT_ZONES_TOTAL {
        let base = z * 4;
        let cnt = gpu_stats.zones[base + 3];
        stats.zone_counts[z] = cnt;
        if cnt > 0 {
            let denom = (cnt as f64) * 16384.0;
            stats.zone_rgb[z] = [
                (gpu_stats.zones[base] as f64 / denom) as f32,
                (gpu_stats.zones[base + 1] as f64 / denom) as f32,
                (gpu_stats.zones[base + 2] as f64 / denom) as f32,
            ];
        }
    }
    if gpu_stats.sample_count > 0 {
        let n = gpu_stats.sample_count as f64;
        stats.mean_r = (gpu_stats.sum_r as f64 / (n * 1024.0)) as f32;
        stats.mean_g = (gpu_stats.sum_g as f64 / (n * 1024.0)) as f32;
        stats.mean_b = (gpu_stats.sum_b as f64 / (n * 1024.0)) as f32;
        stats.mean_luma = (gpu_stats.sum_luma_post as f64 / (n * 1024.0)) as f32;
        stats.clipped_fraction = (gpu_stats.clipped_count as f64 / n) as f32;
        // Exposure-normalized CDAF sharpness: gradient / mean_green inside AF ROI.
        let luma_den = (gpu_stats.sharpness_luma as f64).max(1.0);
        stats.sharpness = (gpu_stats.sharpness_accum as f64 / luma_den) * 1000.0;
    }
    stats.compute_p96_from_histogram();
    stats
}

impl VulkanPreviewIsp {
    pub fn new() -> Result<Self, IspError> {
        let entry = unsafe { ash::Entry::load() }
            .map_err(|e| IspError::VulkanUnavailable(format!("failed to load libvulkan: {e}")))?;
        let app_info = vk::ApplicationInfo::default().api_version(vk::make_api_version(0, 1, 1, 0));
        let instance_info = vk::InstanceCreateInfo::default().application_info(&app_info);
        let instance = unsafe { entry.create_instance(&instance_info, None) }
            .map_err(|e| IspError::VulkanUnavailable(format!("vkCreateInstance: {e}")))?;

        let pdevs = unsafe { instance.enumerate_physical_devices() }
            .map_err(|e| IspError::VulkanUnavailable(format!("enumerate devices: {e}")))?;
        let pdev = *pdevs
            .first()
            .ok_or_else(|| IspError::VulkanUnavailable("no Vulkan physical device".into()))?;
        let props = unsafe { instance.get_physical_device_properties(pdev) };
        let device_name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        let mem_props = unsafe { instance.get_physical_device_memory_properties(pdev) };

        let queue_families = unsafe { instance.get_physical_device_queue_family_properties(pdev) };
        let compute_family = queue_families
            .iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            .ok_or_else(|| IspError::VulkanUnavailable("no Vulkan compute queue family".into()))?
            as u32;

        let exts =
            unsafe { instance.enumerate_device_extension_properties(pdev) }.unwrap_or_default();
        let has_ext = |target: &CStr| {
            exts.iter().any(|e| {
                let c = unsafe { CStr::from_ptr(e.extension_name.as_ptr()) };
                c == target
            })
        };
        let dmabuf_export_supported = has_ext(ash::khr::external_memory_fd::NAME)
            && has_ext(ash::ext::external_memory_dma_buf::NAME);
        let mut enabled_exts = Vec::new();
        if dmabuf_export_supported {
            enabled_exts.push(ash::khr::external_memory_fd::NAME.as_ptr());
            enabled_exts.push(ash::ext::external_memory_dma_buf::NAME.as_ptr());
        }

        let priorities = [1.0_f32];
        let q_info = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(compute_family)
            .queue_priorities(&priorities)];
        let dev_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&q_info)
            .enabled_extension_names(&enabled_exts);
        let device = unsafe { instance.create_device(pdev, &dev_info, None) }
            .map_err(|e| IspError::VulkanUnavailable(format!("vkCreateDevice: {e}")))?;
        let queue = unsafe { device.get_device_queue(compute_family, 0) };

        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(3)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(4)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(5)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let dsl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        let desc_set_layout = unsafe { device.create_descriptor_set_layout(&dsl_info, None) }
            .map_err(|e| {
                IspError::VulkanUnavailable(format!("create_descriptor_set_layout: {e}"))
            })?;

        let layouts = [desc_set_layout];
        let pl_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts);
        let pipeline_layout = unsafe { device.create_pipeline_layout(&pl_info, None) }
            .map_err(|e| IspError::VulkanUnavailable(format!("create_pipeline_layout: {e}")))?;

        let pipeline_cache = load_vk_pipeline_cache(&device);

        let spv = compile_wgsl_to_spirv(PREVIEW_FAST_WGSL)?;
        let shader_module = unsafe {
            device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&spv), None)
        }
        .map_err(|e| IspError::Shader(format!("preview_fast vkCreateShaderModule: {e}")))?;
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(shader_module)
            .name(c"main");
        let cp_info = [vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(pipeline_layout)];
        let pipeline = unsafe { device.create_compute_pipelines(pipeline_cache, &cp_info, None) }
            .map_err(|(_, e)| {
            unsafe { device.destroy_shader_module(shader_module, None) };
            IspError::VulkanUnavailable(format!("create_compute_pipelines: {e}"))
        })?[0];
        unsafe { device.destroy_shader_module(shader_module, None) };

        let spv_video_fast = compile_wgsl_to_spirv(PREVIEW_VIDEO_FAST_WGSL)?;
        let video_fast_module = unsafe {
            device.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(&spv_video_fast),
                None,
            )
        }
        .map_err(|e| IspError::Shader(format!("preview_video_fast vkCreateShaderModule: {e}")))?;
        let video_fast_stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(video_fast_module)
            .name(c"main");
        let video_fast_cp_info = [vk::ComputePipelineCreateInfo::default()
            .stage(video_fast_stage)
            .layout(pipeline_layout)];
        let video_preview_pipeline =
            unsafe { device.create_compute_pipelines(pipeline_cache, &video_fast_cp_info, None) }
                .map_err(|(_, e)| {
                unsafe { device.destroy_shader_module(video_fast_module, None) };
                IspError::VulkanUnavailable(format!("create video_preview compute pipeline: {e}"))
            })?[0];
        unsafe { device.destroy_shader_module(video_fast_module, None) };

        let spv_nv12 = compile_wgsl_to_spirv(PREVIEW_NV12_WGSL)?;
        let nv12_module = unsafe {
            device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&spv_nv12), None)
        }
        .map_err(|e| IspError::Shader(format!("preview_nv12 vkCreateShaderModule: {e}")))?;
        let nv12_stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(nv12_module)
            .name(c"main");
        let nv12_cp_info = [vk::ComputePipelineCreateInfo::default()
            .stage(nv12_stage)
            .layout(pipeline_layout)];
        let nv12_pipeline =
            unsafe { device.create_compute_pipelines(pipeline_cache, &nv12_cp_info, None) }
                .map_err(|(_, e)| {
                    unsafe { device.destroy_shader_module(nv12_module, None) };
                    IspError::VulkanUnavailable(format!("create nv12 compute pipeline: {e}"))
                })?[0];
        unsafe { device.destroy_shader_module(nv12_module, None) };

        let spv_still = compile_wgsl_to_spirv(STILL_PHOTO_WGSL)?;
        let still_module = unsafe {
            device.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(&spv_still),
                None,
            )
        }
        .map_err(|e| IspError::Shader(format!("still_photo vkCreateShaderModule: {e}")))?;
        let still_stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(still_module)
            .name(c"main");
        let still_cp_info = [vk::ComputePipelineCreateInfo::default()
            .stage(still_stage)
            .layout(pipeline_layout)];
        let still_pipeline =
            unsafe { device.create_compute_pipelines(pipeline_cache, &still_cp_info, None) }
                .map_err(|(_, e)| {
                    unsafe { device.destroy_shader_module(still_module, None) };
                    IspError::VulkanUnavailable(format!("create still_photo compute pipeline: {e}"))
                })?[0];
        unsafe { device.destroy_shader_module(still_module, None) };

        // Secondary dual-tap pipeline: NV12 -> rotated/scaled RGBA8 viewfinder (<0.6ms).
        let tap_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let tap_dsl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&tap_bindings);
        let tap_desc_set_layout =
            unsafe { device.create_descriptor_set_layout(&tap_dsl_info, None) }
                .map_err(|e| IspError::VulkanUnavailable(format!("tap desc_set_layout: {e}")))?;
        let tap_layouts = [tap_desc_set_layout];
        let tap_pl_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&tap_layouts);
        let tap_pipeline_layout = unsafe { device.create_pipeline_layout(&tap_pl_info, None) }
            .map_err(|e| IspError::VulkanUnavailable(format!("tap pipeline_layout: {e}")))?;
        let spv_tap = compile_wgsl_to_spirv(NV12_TO_PREVIEW_RGBA_WGSL)?;
        let tap_module = unsafe {
            device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&spv_tap), None)
        }
        .map_err(|e| IspError::Shader(format!("nv12_to_preview vkCreateShaderModule: {e}")))?;
        let tap_stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(tap_module)
            .name(c"main");
        let tap_cp_info = [vk::ComputePipelineCreateInfo::default()
            .stage(tap_stage)
            .layout(tap_pipeline_layout)];
        let tap_pipeline =
            unsafe { device.create_compute_pipelines(pipeline_cache, &tap_cp_info, None) }
                .map_err(|(_, e)| {
                    unsafe { device.destroy_shader_module(tap_module, None) };
                    IspError::VulkanUnavailable(format!("create nv12_to_preview pipeline: {e}"))
                })?[0];
        unsafe { device.destroy_shader_module(tap_module, None) };
        save_vk_pipeline_cache(&device, pipeline_cache);

        let tap_pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_BUFFER,
                descriptor_count: 1,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 2,
            },
        ];
        let tap_dp_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(1)
            .pool_sizes(&tap_pool_sizes);
        let tap_desc_pool = unsafe { device.create_descriptor_pool(&tap_dp_info, None) }
            .map_err(|e| IspError::VulkanUnavailable(format!("tap desc_pool: {e}")))?;
        let tap_ds_alloc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(tap_desc_pool)
            .set_layouts(&tap_layouts);
        let tap_desc_set =
            unsafe { device.allocate_descriptor_sets(&tap_ds_alloc) }.map_err(|e| {
                IspError::VulkanUnavailable(format!("tap allocate_descriptor_sets: {e}"))
            })?[0];

        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_BUFFER,
                descriptor_count: 2,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 10,
            },
        ];
        let dp_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(2)
            .pool_sizes(&pool_sizes);
        let desc_pool = unsafe { device.create_descriptor_pool(&dp_info, None) }
            .map_err(|e| IspError::VulkanUnavailable(format!("create_descriptor_pool: {e}")))?;
        let two_layouts = [desc_set_layout, desc_set_layout];
        let ds_alloc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(desc_pool)
            .set_layouts(&two_layouts);
        let sets = unsafe { device.allocate_descriptor_sets(&ds_alloc) }
            .map_err(|e| IspError::VulkanUnavailable(format!("allocate_descriptor_sets: {e}")))?;
        let preview_desc_set = sets[0];
        let nv12_desc_set = sets[1];

        let cp_create = vk::CommandPoolCreateInfo::default()
            .queue_family_index(compute_family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let command_pool = unsafe { device.create_command_pool(&cp_create, None) }
            .map_err(|e| IspError::VulkanUnavailable(format!("create_command_pool: {e}")))?;
        let cb_alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let command_buffer = unsafe { device.allocate_command_buffers(&cb_alloc) }
            .map_err(|e| IspError::VulkanUnavailable(format!("allocate_command_buffers: {e}")))?[0];
        let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }
            .map_err(|e| IspError::VulkanUnavailable(format!("create_fence: {e}")))?;

        let uniform_buf = MappedGpuBuffer::create(
            &device,
            &mem_props,
            std::mem::size_of::<PreviewUniformsGpu>() as u64,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
        )?;
        let nv12_uniform_buf = MappedGpuBuffer::create(
            &device,
            &mem_props,
            std::mem::size_of::<PreviewUniformsGpu>() as u64,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
        )?;
        let tap_uniform_buf = MappedGpuBuffer::create(
            &device,
            &mem_props,
            std::mem::size_of::<Nv12TapUniformsGpu>() as u64,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
        )?;
        let lsc_buf = MappedGpuBuffer::create(
            &device,
            &mem_props,
            (17 * 13 * std::mem::size_of::<[f32; 4]>()) as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER,
        )?;
        let stats_buf = MappedGpuBuffer::create(
            &device,
            &mem_props,
            std::mem::size_of::<PreviewStatsGpu>() as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER,
        )?;
        let raw_buf = MappedGpuBuffer::create(
            &device,
            &mem_props,
            16 * 1024 * 1024,
            vk::BufferUsageFlags::STORAGE_BUFFER,
        )?;
        let out_buf = MappedGpuBuffer::create(
            &device,
            &mem_props,
            10 * 1024 * 1024,
            vk::BufferUsageFlags::STORAGE_BUFFER,
        )?;
        // Pre-size NV12 output buffer for 4K (3840x2160*3/2 = ~12.44 MiB).
        let nv12_out_buf = MappedGpuBuffer::create(
            &device,
            &mem_props,
            13 * 1024 * 1024,
            vk::BufferUsageFlags::STORAGE_BUFFER,
        )?;

        let lut_bytes = (PACKED_TONE_WORDS * std::mem::size_of::<u32>()) as u64;
        let photo_tone_buf = MappedGpuBuffer::create(
            &device,
            &mem_props,
            lut_bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER,
        )?;
        let master_tone_buf = MappedGpuBuffer::create(
            &device,
            &mem_props,
            lut_bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER,
        )?;
        let video_tone_buf = MappedGpuBuffer::create(
            &device,
            &mem_props,
            lut_bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER,
        )?;
        let photo_lut = pack_tone_lut_u32(&ToneCurveLut::photo().srgb_u8);
        let master_lut = pack_tone_lut_u32(&ToneCurveLut::photo_master().srgb_u8);
        let video_lut = pack_tone_lut_u32(&ToneCurveLut::video().srgb_u8);
        unsafe {
            std::ptr::copy_nonoverlapping(
                photo_lut.as_ptr().cast::<u8>(),
                photo_tone_buf.ptr,
                lut_bytes as usize,
            );
            std::ptr::copy_nonoverlapping(
                master_lut.as_ptr().cast::<u8>(),
                master_tone_buf.ptr,
                lut_bytes as usize,
            );
            std::ptr::copy_nonoverlapping(
                video_lut.as_ptr().cast::<u8>(),
                video_tone_buf.ptr,
                lut_bytes as usize,
            );
        }

        let mut engine = Self {
            _entry: entry,
            instance,
            device,
            mem_props,
            queue,
            command_pool,
            command_buffer,
            fence,
            desc_set_layout,
            desc_pool,
            preview_desc_set,
            nv12_desc_set,
            pipeline_cache,
            pipeline_layout,
            pipeline,
            video_preview_pipeline,
            nv12_pipeline,
            still_pipeline,
            burst_engine: None,
            tap_desc_set_layout,
            tap_pipeline_layout,
            tap_pipeline,
            tap_desc_pool,
            tap_desc_set,
            uniform_buf,
            nv12_uniform_buf,
            tap_uniform_buf,
            lsc_buf,
            stats_buf,
            raw_buf,
            out_buf,
            nv12_out_buf,
            photo_tone_buf,
            master_tone_buf,
            video_tone_buf,
            bound_preview_tone_lut: 0,
            dmabuf_export_supported,
            #[cfg(unix)]
            dmabuf_pool: None,
            #[cfg(unix)]
            preview_dmabuf_pool: None,
            #[cfg(unix)]
            imported_raw_slots: Vec::new(),
            #[cfg(unix)]
            active_imported_raw: None,
            #[cfg(unix)]
            bound_raw_buffer: vk::Buffer::null(),
            #[cfg(unix)]
            raw_dmabuf_import_disabled: false,
            descriptors_dirty: false,
            last_raw_sig: None,
            preuploaded_raw_sig: None,
            device_name,
        };
        engine.update_descriptors(0);
        Ok(engine)
    }

    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    /// Uploads sensor-calibrated OPLUS Photo (`photo_tone_points`) and BT.709 Video
    /// (`video_tone_points`) 14-point Tone LUTs into the GPU storage buffers so live
    /// Chromatix curves run directly on Adreno 730 instead of static defaults.
    pub fn upload_tone_luts(&mut self, photo: &ToneCurveLut, video: &ToneCurveLut) {
        let lut_bytes = PACKED_TONE_WORDS * std::mem::size_of::<u32>();
        let photo_u32 = pack_tone_lut_u32(&photo.srgb_u8);
        let video_u32 = pack_tone_lut_u32(&video.srgb_u8);
        unsafe {
            std::ptr::copy_nonoverlapping(
                photo_u32.as_ptr().cast::<u8>(),
                self.photo_tone_buf.ptr,
                lut_bytes,
            );
            std::ptr::copy_nonoverlapping(
                video_u32.as_ptr().cast::<u8>(),
                self.video_tone_buf.ptr,
                lut_bytes,
            );
        }
    }

    /// Uploads the sensor's restrained Pro Master tone LUT (`gamma15` + 0.35x S-curve).
    pub fn upload_master_tone_lut(&mut self, master: &ToneCurveLut) {
        let lut_bytes = PACKED_TONE_WORDS * std::mem::size_of::<u32>();
        let master_u32 = pack_tone_lut_u32(&master.srgb_u8);
        unsafe {
            std::ptr::copy_nonoverlapping(
                master_u32.as_ptr().cast::<u8>(),
                self.master_tone_buf.ptr,
                lut_bytes,
            );
        }
    }

    pub fn supports_nv12_dmabuf(&self) -> bool {
        #[cfg(unix)]
        {
            self.dmabuf_export_supported
        }
        #[cfg(not(unix))]
        {
            let _ = self.dmabuf_export_supported;
            false
        }
    }

    pub fn supports_preview_dmabuf(&self) -> bool {
        self.supports_nv12_dmabuf()
    }

    /// Releases any active zero-copy Vulkan DMA-BUF preview ring.
    pub fn release_preview_dmabuf_pool(&mut self) {
        #[cfg(unix)]
        if let Some(pool) = self.preview_dmabuf_pool.take() {
            pool.destroy(&self.device);
        }
    }

    /// Ensures a triple-buffered linear RGBA8 DMA-BUF preview ring (`256`-byte aligned
    /// stride for Adreno Turnip + Wayland/GTK4 `GdkDmabufTextureBuilder`) is allocated.
    #[cfg(unix)]
    fn ensure_preview_dmabuf_pool(&mut self, width: u32, height: u32) -> Result<bool, IspError> {
        use std::os::fd::{FromRawFd, OwnedFd};

        if let Some(pool) = &self.preview_dmabuf_pool {
            if pool.width == width && pool.height == height {
                return Ok(false);
            }
        }
        if !self.dmabuf_export_supported {
            return Err(IspError::VulkanUnavailable(
                "Vulkan ICD does not advertise DMA-BUF export extensions".into(),
            ));
        }
        self.release_preview_dmabuf_pool();

        let slot_count = 4usize;
        let stride_bytes = align_up(width * 4, 256);
        // Pad height to 32 rows and round total size up to 4 KiB page boundary so
        // Adreno/Turnip linear VkImage import requirements never exceed the exported
        // DMA-BUF allocation on any aspect ratio (4:3, 16:9, 1:1, 21:9, Full).
        let alloc_height = align_up(height, 32);
        let raw_bytes = (stride_bytes as u64) * (alloc_height as u64);
        let alloc_bytes = ((raw_bytes + 4095) & !4095).max(4096);

        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_BUFFER,
                descriptor_count: slot_count as u32,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: (slot_count * 5) as u32,
            },
        ];
        let dp_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(slot_count as u32)
            .pool_sizes(&pool_sizes);
        let desc_pool = unsafe { self.device.create_descriptor_pool(&dp_info, None) }
            .map_err(|e| IspError::VulkanUnavailable(format!("preview dmabuf desc_pool: {e}")))?;
        let layouts = vec![self.desc_set_layout; slot_count];
        let ds_alloc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(desc_pool)
            .set_layouts(&layouts);
        let desc_sets =
            unsafe { self.device.allocate_descriptor_sets(&ds_alloc) }.map_err(|e| {
                unsafe { self.device.destroy_descriptor_pool(desc_pool, None) };
                IspError::VulkanUnavailable(format!("preview dmabuf allocate_descriptor_sets: {e}"))
            })?;

        let ext_fd_loader = ash::khr::external_memory_fd::Device::new(&self.instance, &self.device);
        let mut slots = Vec::with_capacity(slot_count);

        for desc_set in desc_sets {
            let mut ext_buf = vk::ExternalMemoryBufferCreateInfo::default()
                .handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
            let buf_info = vk::BufferCreateInfo::default()
                .push_next(&mut ext_buf)
                .size(alloc_bytes)
                .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            let buffer = match unsafe { self.device.create_buffer(&buf_info, None) } {
                Ok(b) => b,
                Err(e) => {
                    DmabufPreviewPool {
                        width,
                        height,
                        stride_bytes,
                        next_slot: 0,
                        desc_pool,
                        slots,
                    }
                    .destroy(&self.device);
                    return Err(IspError::VulkanUnavailable(format!(
                        "preview dmabuf vkCreateBuffer: {e}"
                    )));
                }
            };
            let req = unsafe { self.device.get_buffer_memory_requirements(buffer) };
            let find_mem = |flags: vk::MemoryPropertyFlags| {
                (0..self.mem_props.memory_type_count).find(|&i| {
                    (req.memory_type_bits & (1 << i)) != 0
                        && self.mem_props.memory_types[i as usize]
                            .property_flags
                            .contains(flags)
                })
            };
            let mem_type = find_mem(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                .or_else(|| {
                    find_mem(
                        vk::MemoryPropertyFlags::HOST_VISIBLE
                            | vk::MemoryPropertyFlags::HOST_COHERENT,
                    )
                })
                .or_else(|| {
                    (0..self.mem_props.memory_type_count)
                        .find(|&i| (req.memory_type_bits & (1 << i)) != 0)
                });
            let Some(mem_type) = mem_type else {
                unsafe { self.device.destroy_buffer(buffer, None) };
                DmabufPreviewPool {
                    width,
                    height,
                    stride_bytes,
                    next_slot: 0,
                    desc_pool,
                    slots,
                }
                .destroy(&self.device);
                return Err(IspError::VulkanUnavailable(
                    "no suitable Vulkan memory type for preview DMA-BUF".into(),
                ));
            };
            let mut export_info = vk::ExportMemoryAllocateInfo::default()
                .handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
            let alloc_info = vk::MemoryAllocateInfo::default()
                .push_next(&mut export_info)
                .allocation_size(req.size)
                .memory_type_index(mem_type);
            let memory = match unsafe { self.device.allocate_memory(&alloc_info, None) } {
                Ok(m) => m,
                Err(e) => {
                    unsafe { self.device.destroy_buffer(buffer, None) };
                    DmabufPreviewPool {
                        width,
                        height,
                        stride_bytes,
                        next_slot: 0,
                        desc_pool,
                        slots,
                    }
                    .destroy(&self.device);
                    return Err(IspError::VulkanUnavailable(format!(
                        "preview dmabuf vkAllocateMemory: {e}"
                    )));
                }
            };
            if let Err(e) = unsafe { self.device.bind_buffer_memory(buffer, memory, 0) } {
                unsafe {
                    self.device.free_memory(memory, None);
                    self.device.destroy_buffer(buffer, None);
                }
                DmabufPreviewPool {
                    width,
                    height,
                    stride_bytes,
                    next_slot: 0,
                    desc_pool,
                    slots,
                }
                .destroy(&self.device);
                return Err(IspError::VulkanUnavailable(format!(
                    "preview dmabuf vkBindBufferMemory: {e}"
                )));
            }
            let fd_info = vk::MemoryGetFdInfoKHR::default()
                .memory(memory)
                .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
            let raw_fd = match unsafe { ext_fd_loader.get_memory_fd(&fd_info) } {
                Ok(fd) if fd >= 0 => fd,
                Ok(_) => {
                    unsafe {
                        self.device.free_memory(memory, None);
                        self.device.destroy_buffer(buffer, None);
                    }
                    DmabufPreviewPool {
                        width,
                        height,
                        stride_bytes,
                        next_slot: 0,
                        desc_pool,
                        slots,
                    }
                    .destroy(&self.device);
                    return Err(IspError::VulkanUnavailable(
                        "preview dmabuf vkGetMemoryFdKHR returned invalid fd".into(),
                    ));
                }
                Err(e) => {
                    unsafe {
                        self.device.free_memory(memory, None);
                        self.device.destroy_buffer(buffer, None);
                    }
                    DmabufPreviewPool {
                        width,
                        height,
                        stride_bytes,
                        next_slot: 0,
                        desc_pool,
                        slots,
                    }
                    .destroy(&self.device);
                    return Err(IspError::VulkanUnavailable(format!(
                        "preview dmabuf vkGetMemoryFdKHR: {e}"
                    )));
                }
            };
            let owned_fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };
            slots.push(DmabufNv12Slot {
                buffer,
                memory,
                size: alloc_bytes,
                desc_set,
                fd: owned_fd,
            });
        }

        self.preview_dmabuf_pool = Some(DmabufPreviewPool {
            width,
            height,
            stride_bytes,
            next_slot: 0,
            desc_pool,
            slots,
        });
        Ok(true)
    }

    /// Releases any active zero-copy Vulkan DMA-BUF NV12 export pool.
    pub fn release_nv12_dmabuf_pool(&mut self) {
        #[cfg(unix)]
        if let Some(pool) = self.dmabuf_pool.take() {
            pool.destroy(&self.device);
        }
    }

    /// Allocates a ring of `count` Vulkan external-memory DMA-BUF buffers sized for
    /// strided/aligned BT.709 NV12 (e.g. 128x32-aligned Qualcomm Iris VPU20) and
    /// returns `(raw_fd, total_bytes)` for each ring slot.
    #[cfg(unix)]
    pub fn prepare_nv12_dmabuf_pool(
        &mut self,
        width: u32,
        height: u32,
        stride_bytes: u32,
        aligned_height: u32,
        count: usize,
    ) -> Result<Vec<(i32, usize)>, IspError> {
        use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

        if !self.dmabuf_export_supported {
            return Err(IspError::VulkanUnavailable(
                "Vulkan ICD does not advertise VK_KHR_external_memory_fd + VK_EXT_external_memory_dma_buf".into(),
            ));
        }
        self.release_nv12_dmabuf_pool();

        let slot_count = count.clamp(2, 8);
        let stride = stride_bytes.max(width);
        let y_rows = aligned_height.max(height);
        let total_bytes = (stride as usize) * (y_rows as usize) * 3 / 2;
        let alloc_bytes = total_bytes.max(4096) as u64;

        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_BUFFER,
                descriptor_count: slot_count as u32,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: (slot_count * 5) as u32,
            },
        ];
        let dp_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(slot_count as u32)
            .pool_sizes(&pool_sizes);
        let desc_pool = unsafe { self.device.create_descriptor_pool(&dp_info, None) }
            .map_err(|e| IspError::VulkanUnavailable(format!("dmabuf desc_pool: {e}")))?;
        let layouts = vec![self.desc_set_layout; slot_count];
        let ds_alloc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(desc_pool)
            .set_layouts(&layouts);
        let desc_sets =
            unsafe { self.device.allocate_descriptor_sets(&ds_alloc) }.map_err(|e| {
                unsafe { self.device.destroy_descriptor_pool(desc_pool, None) };
                IspError::VulkanUnavailable(format!("dmabuf allocate_descriptor_sets: {e}"))
            })?;

        let ext_fd_loader = ash::khr::external_memory_fd::Device::new(&self.instance, &self.device);
        let mut slots = Vec::with_capacity(slot_count);
        let mut result = Vec::with_capacity(slot_count);

        for desc_set in desc_sets {
            let mut ext_buf = vk::ExternalMemoryBufferCreateInfo::default()
                .handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
            let buf_info = vk::BufferCreateInfo::default()
                .push_next(&mut ext_buf)
                .size(alloc_bytes)
                .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            let buffer = match unsafe { self.device.create_buffer(&buf_info, None) } {
                Ok(b) => b,
                Err(e) => {
                    DmabufNv12Pool {
                        width,
                        height,
                        stride_bytes: stride,
                        aligned_height: y_rows,
                        total_bytes,
                        desc_pool,
                        slots,
                    }
                    .destroy(&self.device);
                    return Err(IspError::VulkanUnavailable(format!(
                        "dmabuf vkCreateBuffer: {e}"
                    )));
                }
            };
            let req = unsafe { self.device.get_buffer_memory_requirements(buffer) };
            let find_mem = |flags: vk::MemoryPropertyFlags| {
                (0..self.mem_props.memory_type_count).find(|&i| {
                    (req.memory_type_bits & (1 << i)) != 0
                        && self.mem_props.memory_types[i as usize]
                            .property_flags
                            .contains(flags)
                })
            };
            let mem_type = find_mem(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                .or_else(|| {
                    find_mem(
                        vk::MemoryPropertyFlags::HOST_VISIBLE
                            | vk::MemoryPropertyFlags::HOST_COHERENT,
                    )
                })
                .or_else(|| {
                    (0..self.mem_props.memory_type_count)
                        .find(|&i| (req.memory_type_bits & (1 << i)) != 0)
                });
            let Some(mem_type) = mem_type else {
                unsafe { self.device.destroy_buffer(buffer, None) };
                DmabufNv12Pool {
                    width,
                    height,
                    stride_bytes: stride,
                    aligned_height: y_rows,
                    total_bytes,
                    desc_pool,
                    slots,
                }
                .destroy(&self.device);
                return Err(IspError::VulkanUnavailable(
                    "no suitable Vulkan memory type for DMA-BUF NV12".into(),
                ));
            };

            let mut export_info = vk::ExportMemoryAllocateInfo::default()
                .handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
            let alloc_info = vk::MemoryAllocateInfo::default()
                .push_next(&mut export_info)
                .allocation_size(req.size)
                .memory_type_index(mem_type);
            let memory = match unsafe { self.device.allocate_memory(&alloc_info, None) } {
                Ok(m) => m,
                Err(e) => {
                    unsafe { self.device.destroy_buffer(buffer, None) };
                    DmabufNv12Pool {
                        width,
                        height,
                        stride_bytes: stride,
                        aligned_height: y_rows,
                        total_bytes,
                        desc_pool,
                        slots,
                    }
                    .destroy(&self.device);
                    return Err(IspError::VulkanUnavailable(format!(
                        "dmabuf vkAllocateMemory: {e}"
                    )));
                }
            };
            if let Err(e) = unsafe { self.device.bind_buffer_memory(buffer, memory, 0) } {
                unsafe {
                    self.device.free_memory(memory, None);
                    self.device.destroy_buffer(buffer, None);
                }
                DmabufNv12Pool {
                    width,
                    height,
                    stride_bytes: stride,
                    aligned_height: y_rows,
                    total_bytes,
                    desc_pool,
                    slots,
                }
                .destroy(&self.device);
                return Err(IspError::VulkanUnavailable(format!(
                    "dmabuf vkBindBufferMemory: {e}"
                )));
            }
            let fd_info = vk::MemoryGetFdInfoKHR::default()
                .memory(memory)
                .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
            let raw_fd = match unsafe { ext_fd_loader.get_memory_fd(&fd_info) } {
                Ok(fd) if fd >= 0 => fd,
                Ok(_) => {
                    unsafe {
                        self.device.free_memory(memory, None);
                        self.device.destroy_buffer(buffer, None);
                    }
                    DmabufNv12Pool {
                        width,
                        height,
                        stride_bytes: stride,
                        aligned_height: y_rows,
                        total_bytes,
                        desc_pool,
                        slots,
                    }
                    .destroy(&self.device);
                    return Err(IspError::VulkanUnavailable(
                        "vkGetMemoryFdKHR returned invalid fd".into(),
                    ));
                }
                Err(e) => {
                    unsafe {
                        self.device.free_memory(memory, None);
                        self.device.destroy_buffer(buffer, None);
                    }
                    DmabufNv12Pool {
                        width,
                        height,
                        stride_bytes: stride,
                        aligned_height: y_rows,
                        total_bytes,
                        desc_pool,
                        slots,
                    }
                    .destroy(&self.device);
                    return Err(IspError::VulkanUnavailable(format!(
                        "vkGetMemoryFdKHR: {e}"
                    )));
                }
            };
            let owned_fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };
            result.push((owned_fd.as_raw_fd(), total_bytes));
            slots.push(DmabufNv12Slot {
                buffer,
                memory,
                size: alloc_bytes,
                desc_set,
                fd: owned_fd,
            });
        }

        self.dmabuf_pool = Some(DmabufNv12Pool {
            width,
            height,
            stride_bytes: stride,
            aligned_height: y_rows,
            total_bytes,
            desc_pool,
            slots,
        });
        self.update_descriptors(self.bound_preview_tone_lut);
        Ok(result)
    }

    fn active_raw_buffer_info(&self) -> (vk::Buffer, u64) {
        #[cfg(unix)]
        if let Some(pos) = self.active_imported_raw {
            if let Some(slot) = self.imported_raw_slots.get(pos) {
                return (slot.buffer, slot.size);
            }
        }
        (self.raw_buf.buffer, self.raw_buf.size)
    }

    #[cfg(unix)]
    unsafe fn cmd_invalidate_imported_raw(&self) {
        if let Some(pos) = self.active_imported_raw {
            if let Some(slot) = self.imported_raw_slots.get(pos) {
                let barrier = [vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(slot.buffer)
                    .offset(0)
                    .size(vk::WHOLE_SIZE)];
                self.device.cmd_pipeline_barrier(
                    self.command_buffer,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &barrier,
                    &[],
                );
            }
        }
    }

    #[cfg(unix)]
    unsafe fn cmd_flush_exported_dmabuf(&self, buffer: vk::Buffer) {
        let barrier = [vk::BufferMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(buffer)
            .offset(0)
            .size(vk::WHOLE_SIZE)];
        self.device.cmd_pipeline_barrier(
            self.command_buffer,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::DependencyFlags::empty(),
            &[],
            &barrier,
            &[],
        );
    }

    #[cfg(not(unix))]
    unsafe fn cmd_invalidate_imported_raw(&self) {}

    /// Returns `true` when the latest frame is bound directly via zero-copy V4L2
    /// `VIDIOC_EXPBUF` -> Vulkan `VK_EXT_external_memory_dma_buf` RAW10 import.
    pub fn is_raw_dmabuf_active(&self) -> bool {
        #[cfg(unix)]
        {
            self.active_imported_raw.is_some()
        }
        #[cfg(not(unix))]
        {
            false
        }
    }

    /// Destroys all cached imported V4L2 RAW10 DMA-BUF `VkBuffer`s & `VkDeviceMemory`.
    /// Must be called before closing/reconfiguring the V4L2 camera stream so the
    /// kernel vb2 DMA-BUF references drop cleanly with zero leaks.
    pub fn release_imported_raw_buffers(&mut self) {
        #[cfg(unix)]
        {
            if !self.imported_raw_slots.is_empty() {
                unsafe {
                    let _ = self.device.device_wait_idle();
                    for slot in self.imported_raw_slots.drain(..) {
                        self.device.destroy_buffer(slot.buffer, None);
                        self.device.free_memory(slot.memory, None);
                    }
                }
            }
            self.active_imported_raw = None;
            self.bound_raw_buffer = vk::Buffer::null();
            self.preuploaded_raw_sig = None;
            self.last_raw_sig = None;
            self.descriptors_dirty = true;
        }
    }

    /// Imports (or hits the per-slot cache for) a V4L2 `VIDIOC_EXPBUF` RAW10 DMA-BUF
    /// fd directly as a Vulkan `STORAGE_BUFFER`, eliminating the ~12 MB CPU `memcpy`
    /// on every 60fps frame. Falls back cleanly on unsupported ICDs or memory mismatch.
    #[cfg(unix)]
    pub fn bind_imported_raw_dmabuf(
        &mut self,
        slot_index: usize,
        fd: std::os::fd::RawFd,
        buf_len: usize,
        valid_len: usize,
    ) -> Result<(), IspError> {
        use std::os::fd::{AsRawFd, BorrowedFd, IntoRawFd};

        if !self.dmabuf_export_supported || self.raw_dmabuf_import_disabled || fd < 0 {
            return Err(IspError::VulkanUnavailable(
                "Vulkan RAW10 DMA-BUF import unavailable".into(),
            ));
        }
        let buf_len_u64 = buf_len as u64;
        if let Some(pos) = self
            .imported_raw_slots
            .iter()
            .position(|s| s.slot_index == slot_index)
        {
            let existing = &self.imported_raw_slots[pos];
            if existing.raw_fd_tag == fd && existing.size == buf_len_u64 {
                self.active_imported_raw = Some(pos);
                self.last_raw_sig = None;
                self.preuploaded_raw_sig = None;
                return Ok(());
            }
            // Stream was reopened with new V4L2 buffers; flush stale imported cache.
            self.release_imported_raw_buffers();
        }

        let ext_fd_loader = ash::khr::external_memory_fd::Device::new(&self.instance, &self.device);
        let mut fd_props = vk::MemoryFdPropertiesKHR::default();
        if let Err(e) = unsafe {
            ext_fd_loader.get_memory_fd_properties(
                vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT,
                fd,
                &mut fd_props,
            )
        } {
            self.raw_dmabuf_import_disabled = true;
            return Err(IspError::VulkanUnavailable(format!(
                "vkGetMemoryFdPropertiesKHR(raw): {e}"
            )));
        }

        let alloc_size = ((valid_len.max(4) + 3) & !3) as u64;
        if alloc_size > buf_len_u64 {
            return Err(IspError::VulkanUnavailable(
                "raw DMA-BUF smaller than valid RAW10 frame".into(),
            ));
        }

        let mut ext_buf = vk::ExternalMemoryBufferCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
        let buf_info = vk::BufferCreateInfo::default()
            .push_next(&mut ext_buf)
            .size(buf_len_u64 & !3)
            .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { self.device.create_buffer(&buf_info, None) }
            .map_err(|e| IspError::VulkanUnavailable(format!("raw dmabuf vkCreateBuffer: {e}")))?;

        let req = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        let allowed_bits = req.memory_type_bits & fd_props.memory_type_bits;
        if allowed_bits == 0 || req.size > buf_len_u64 {
            unsafe { self.device.destroy_buffer(buffer, None) };
            if allowed_bits == 0 {
                self.raw_dmabuf_import_disabled = true;
            }
            return Err(IspError::VulkanUnavailable(
                "incompatible Vulkan memory type or size for raw DMA-BUF".into(),
            ));
        }

        let mem_type = (0..self.mem_props.memory_type_count)
            .find(|&i| {
                (allowed_bits & (1 << i)) != 0
                    && self.mem_props.memory_types[i as usize]
                        .property_flags
                        .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            })
            .or_else(|| {
                (0..self.mem_props.memory_type_count).find(|&i| (allowed_bits & (1 << i)) != 0)
            })
            .ok_or_else(|| {
                unsafe { self.device.destroy_buffer(buffer, None) };
                self.raw_dmabuf_import_disabled = true;
                IspError::VulkanUnavailable("no memory type bit for raw DMA-BUF".into())
            })?;

        let owned_dup = unsafe { BorrowedFd::borrow_raw(fd) }
            .try_clone_to_owned()
            .map_err(|e| {
                unsafe { self.device.destroy_buffer(buffer, None) };
                IspError::VulkanUnavailable(format!("dup raw dmabuf fd: {e}"))
            })?;
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().buffer(buffer);
        let mut import_info = vk::ImportMemoryFdInfoKHR::default()
            .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT)
            .fd(owned_dup.as_raw_fd());
        let alloc_info = vk::MemoryAllocateInfo::default()
            .push_next(&mut dedicated)
            .push_next(&mut import_info)
            .allocation_size(req.size)
            .memory_type_index(mem_type);

        let memory = match unsafe { self.device.allocate_memory(&alloc_info, None) } {
            Ok(m) => {
                // Vulkan takes ownership of the imported fd strictly on success.
                let _ = owned_dup.into_raw_fd();
                m
            }
            Err(e) => {
                // `owned_dup` closes automatically on drop.
                unsafe { self.device.destroy_buffer(buffer, None) };
                if e == vk::Result::ERROR_INVALID_EXTERNAL_HANDLE {
                    self.raw_dmabuf_import_disabled = true;
                }
                return Err(IspError::VulkanUnavailable(format!(
                    "raw dmabuf vkAllocateMemory import: {e}"
                )));
            }
        };

        if let Err(e) = unsafe { self.device.bind_buffer_memory(buffer, memory, 0) } {
            unsafe {
                self.device.free_memory(memory, None);
                self.device.destroy_buffer(buffer, None);
            }
            self.raw_dmabuf_import_disabled = true;
            return Err(IspError::VulkanUnavailable(format!(
                "raw dmabuf vkBindBufferMemory: {e}"
            )));
        }

        let pos = self.imported_raw_slots.len();
        self.imported_raw_slots.push(ImportedRawSlot {
            slot_index,
            raw_fd_tag: fd,
            size: buf_len_u64,
            buffer,
            memory,
        });
        self.active_imported_raw = Some(pos);
        self.last_raw_sig = None;
        self.preuploaded_raw_sig = None;
        self.descriptors_dirty = true;
        Ok(())
    }

    fn desired_preview_tone_lut(cfg: &IspConfig) -> u8 {
        if cfg.is_video_pipeline {
            1
        } else if cfg.photo_style == cam_core::PhotoStyle::ProMaster {
            2
        } else {
            0
        }
    }

    fn update_descriptors(&mut self, tone_lut_kind: u8) {
        let p_tone = match tone_lut_kind {
            1 => &self.video_tone_buf,
            2 => &self.master_tone_buf,
            _ => &self.photo_tone_buf,
        };
        let (active_raw_buf, active_raw_size) = self.active_raw_buffer_info();
        #[cfg(unix)]
        {
            self.bound_raw_buffer = active_raw_buf;
        }
        let u_info = [vk::DescriptorBufferInfo {
            buffer: self.uniform_buf.buffer,
            offset: 0,
            range: self.uniform_buf.size,
        }];
        let nu_info = [vk::DescriptorBufferInfo {
            buffer: self.nv12_uniform_buf.buffer,
            offset: 0,
            range: self.nv12_uniform_buf.size,
        }];
        let raw_info = [vk::DescriptorBufferInfo {
            buffer: active_raw_buf,
            offset: 0,
            range: active_raw_size,
        }];
        let lsc_info = [vk::DescriptorBufferInfo {
            buffer: self.lsc_buf.buffer,
            offset: 0,
            range: self.lsc_buf.size,
        }];
        let out_info = [vk::DescriptorBufferInfo {
            buffer: self.out_buf.buffer,
            offset: 0,
            range: self.out_buf.size,
        }];
        let nv12_info = [vk::DescriptorBufferInfo {
            buffer: self.nv12_out_buf.buffer,
            offset: 0,
            range: self.nv12_out_buf.size,
        }];
        let stats_info = [vk::DescriptorBufferInfo {
            buffer: self.stats_buf.buffer,
            offset: 0,
            range: self.stats_buf.size,
        }];
        let p_tone_info = [vk::DescriptorBufferInfo {
            buffer: p_tone.buffer,
            offset: 0,
            range: p_tone.size,
        }];
        let v_tone_info = [vk::DescriptorBufferInfo {
            buffer: self.video_tone_buf.buffer,
            offset: 0,
            range: self.video_tone_buf.size,
        }];
        let writes = [
            // Preview descriptor set
            vk::WriteDescriptorSet::default()
                .dst_set(self.preview_desc_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(&u_info),
            vk::WriteDescriptorSet::default()
                .dst_set(self.preview_desc_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&raw_info),
            vk::WriteDescriptorSet::default()
                .dst_set(self.preview_desc_set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&lsc_info),
            vk::WriteDescriptorSet::default()
                .dst_set(self.preview_desc_set)
                .dst_binding(3)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&out_info),
            vk::WriteDescriptorSet::default()
                .dst_set(self.preview_desc_set)
                .dst_binding(4)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&stats_info),
            vk::WriteDescriptorSet::default()
                .dst_set(self.preview_desc_set)
                .dst_binding(5)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&p_tone_info),
            // NV12 descriptor set (shares raw_buf & lsc_buf, independent uniform & output)
            vk::WriteDescriptorSet::default()
                .dst_set(self.nv12_desc_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(&nu_info),
            vk::WriteDescriptorSet::default()
                .dst_set(self.nv12_desc_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&raw_info),
            vk::WriteDescriptorSet::default()
                .dst_set(self.nv12_desc_set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&lsc_info),
            vk::WriteDescriptorSet::default()
                .dst_set(self.nv12_desc_set)
                .dst_binding(3)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&nv12_info),
            vk::WriteDescriptorSet::default()
                .dst_set(self.nv12_desc_set)
                .dst_binding(4)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&stats_info),
            vk::WriteDescriptorSet::default()
                .dst_set(self.nv12_desc_set)
                .dst_binding(5)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&v_tone_info),
        ];
        unsafe {
            self.device.update_descriptor_sets(&writes, &[]);
        }

        #[cfg(unix)]
        if let Some(pool) = &self.dmabuf_pool {
            for slot in &pool.slots {
                let slot_info = [vk::DescriptorBufferInfo {
                    buffer: slot.buffer,
                    offset: 0,
                    range: slot.size,
                }];
                let slot_writes = [
                    vk::WriteDescriptorSet::default()
                        .dst_set(slot.desc_set)
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                        .buffer_info(&nu_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(slot.desc_set)
                        .dst_binding(1)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(&raw_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(slot.desc_set)
                        .dst_binding(2)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(&lsc_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(slot.desc_set)
                        .dst_binding(3)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(&slot_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(slot.desc_set)
                        .dst_binding(4)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(&stats_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(slot.desc_set)
                        .dst_binding(5)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(&v_tone_info),
                ];
                unsafe {
                    self.device.update_descriptor_sets(&slot_writes, &[]);
                }
            }
        }

        #[cfg(unix)]
        if let Some(pool) = &self.preview_dmabuf_pool {
            for slot in &pool.slots {
                let slot_info = [vk::DescriptorBufferInfo {
                    buffer: slot.buffer,
                    offset: 0,
                    range: slot.size,
                }];
                let slot_writes = [
                    vk::WriteDescriptorSet::default()
                        .dst_set(slot.desc_set)
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                        .buffer_info(&u_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(slot.desc_set)
                        .dst_binding(1)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(&raw_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(slot.desc_set)
                        .dst_binding(2)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(&lsc_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(slot.desc_set)
                        .dst_binding(3)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(&slot_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(slot.desc_set)
                        .dst_binding(4)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(&stats_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(slot.desc_set)
                        .dst_binding(5)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(&p_tone_info),
                ];
                unsafe {
                    self.device.update_descriptor_sets(&slot_writes, &[]);
                }
            }
        }
    }

    /// Returns a writable slice pointing directly into the persistently mapped
    /// Vulkan `raw_buf` so V4L2 capture can copy RAW10 once with zero heap allocation.
    pub fn map_raw_upload_slice(&mut self, len: usize) -> Result<&mut [u8], IspError> {
        #[cfg(unix)]
        if self.active_imported_raw.take().is_some() {
            self.descriptors_dirty = true;
        }
        let raw_bytes_aligned = ((len + 3) & !3) as u64;
        if raw_bytes_aligned > self.raw_buf.size {
            let new_buf = MappedGpuBuffer::create(
                &self.device,
                &self.mem_props,
                raw_bytes_aligned,
                vk::BufferUsageFlags::STORAGE_BUFFER,
            )?;
            self.raw_buf.destroy(&self.device);
            self.raw_buf = new_buf;
            self.descriptors_dirty = true;
        }
        self.last_raw_sig = None;
        self.preuploaded_raw_sig = None;
        let tail = raw_bytes_aligned as usize - len;
        unsafe {
            if tail > 0 {
                std::ptr::write_bytes(self.raw_buf.ptr.add(len), 0, tail);
            }
            Ok(std::slice::from_raw_parts_mut(self.raw_buf.ptr, len))
        }
    }

    /// Marks `raw_buf` as already populated with `raw`'s payload via `map_raw_upload_slice`.
    pub fn commit_preuploaded_raw(&mut self, raw: &RawFrame, len: usize) {
        let sig = (raw.sequence, raw.timestamp_ns, len);
        self.preuploaded_raw_sig = Some(sig);
        self.last_raw_sig = Some(sig);
    }

    fn ensure_raw_uploaded(&mut self, raw: &RawFrame) -> Result<bool, IspError> {
        let mut resized = std::mem::take(&mut self.descriptors_dirty);
        if raw.data.is_empty() {
            if let Some((seq, ts, _)) = self.preuploaded_raw_sig {
                if seq == raw.sequence && ts == raw.timestamp_ns {
                    #[cfg(unix)]
                    if self.active_raw_buffer_info().0 != self.bound_raw_buffer {
                        resized = true;
                    }
                    return Ok(resized);
                }
            }
            return Err(IspError::VulkanUnavailable(
                "empty RawFrame passed without matching pre-uploaded Vulkan RAW buffer".into(),
            ));
        }
        #[cfg(unix)]
        if self.active_imported_raw.take().is_some() {
            resized = true;
        }
        self.preuploaded_raw_sig = None;
        let raw_bytes_aligned = ((raw.data.len() + 3) & !3) as u64;
        if raw_bytes_aligned > self.raw_buf.size {
            let new_buf = MappedGpuBuffer::create(
                &self.device,
                &self.mem_props,
                raw_bytes_aligned,
                vk::BufferUsageFlags::STORAGE_BUFFER,
            )?;
            self.raw_buf.destroy(&self.device);
            self.raw_buf = new_buf;
            self.last_raw_sig = None;
            resized = true;
        }
        let sig = (raw.sequence, raw.timestamp_ns, raw.data.len());
        if self.last_raw_sig != Some(sig) {
            unsafe {
                std::ptr::copy_nonoverlapping(raw.data.as_ptr(), self.raw_buf.ptr, raw.data.len());
                let tail = raw_bytes_aligned as usize - raw.data.len();
                if tail > 0 {
                    std::ptr::write_bytes(self.raw_buf.ptr.add(raw.data.len()), 0, tail);
                }
            }
            self.last_raw_sig = Some(sig);
        }
        Ok(resized)
    }

    fn update_tap_descriptors(
        &self,
        src_nv12: vk::Buffer,
        src_nv12_size: u64,
        dst_rgba: vk::Buffer,
        dst_rgba_size: u64,
    ) {
        let u_info = [vk::DescriptorBufferInfo {
            buffer: self.tap_uniform_buf.buffer,
            offset: 0,
            range: self.tap_uniform_buf.size,
        }];
        let src_info = [vk::DescriptorBufferInfo {
            buffer: src_nv12,
            offset: 0,
            range: src_nv12_size,
        }];
        let dst_info = [vk::DescriptorBufferInfo {
            buffer: dst_rgba,
            offset: 0,
            range: dst_rgba_size,
        }];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(self.tap_desc_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(&u_info),
            vk::WriteDescriptorSet::default()
                .dst_set(self.tap_desc_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&src_info),
            vk::WriteDescriptorSet::default()
                .dst_set(self.tap_desc_set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&dst_info),
        ];
        unsafe {
            self.device.update_descriptor_sets(&writes, &[]);
        }
    }

    fn upload_lsc(&self, cfg: &IspConfig) {
        unsafe {
            let lsc_dst = self.lsc_buf.ptr.cast::<[f32; 4]>();
            for (i, rgb) in cfg.lsc.rgb_gains.iter().take(17 * 13).enumerate() {
                *lsc_dst.add(i) = [rgb[0], rgb[1], rgb[2], 1.0];
            }
        }
    }

    pub fn process_preview(
        &mut self,
        raw: &RawFrame,
        cfg: &IspConfig,
        max_edge: u32,
    ) -> Result<IspOutput, IspError> {
        let (dst_w, dst_h) = preview_dimensions(raw.width, raw.height, cfg.rotation_cw, max_edge);
        self.process_preview_exact(raw, cfg, dst_w, dst_h)
    }

    /// Executes the full-resolution 5x5 Malvar-He-Cutler GPU-ISP still photography
    /// pipeline (`still_photo.wgsl`) on Adreno 730, returning upright RGBA8 pixels
    /// ready for zero-copy `libturbojpeg` `TJPF_RGBX` encoding (~25-35 ms at 12MP).
    pub fn process_still_rgba8(
        &mut self,
        raw: &RawFrame,
        cfg: &IspConfig,
        dst_w: u32,
        dst_h: u32,
    ) -> Result<Vec<u8>, IspError> {
        let mut still_cfg = cfg.clone();
        still_cfg.is_video_pipeline = false;
        still_cfg.skip_stats = true;
        still_cfg.emit_nv12 = false;
        let out_bytes = (dst_w as u64) * (dst_h as u64) * 4;
        let mut dirty = self.ensure_raw_uploaded(raw)?;
        if out_bytes > self.out_buf.size {
            let new_buf = MappedGpuBuffer::create(
                &self.device,
                &self.mem_props,
                out_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER,
            )?;
            self.out_buf.destroy(&self.device);
            self.out_buf = new_buf;
            dirty = true;
        }
        let desired_lut = Self::desired_preview_tone_lut(&still_cfg);
        if desired_lut != self.bound_preview_tone_lut {
            self.bound_preview_tone_lut = desired_lut;
            dirty = true;
        }
        if dirty {
            self.update_descriptors(self.bound_preview_tone_lut);
        }

        let uniforms = build_uniforms(raw, &still_cfg, dst_w, dst_h);
        self.upload_lsc(&still_cfg);
        unsafe {
            std::ptr::copy_nonoverlapping(
                (&uniforms as *const PreviewUniformsGpu).cast::<u8>(),
                self.uniform_buf.ptr,
                std::mem::size_of::<PreviewUniformsGpu>(),
            );
        }

        let (gx, gy) = preview_dispatch_groups(dst_w, dst_h, still_cfg.rotation_cw);
        unsafe {
            self.device
                .reset_command_buffer(self.command_buffer, vk::CommandBufferResetFlags::empty())
                .map_err(|e| IspError::VulkanUnavailable(format!("reset_command_buffer: {e}")))?;
            self.device
                .begin_command_buffer(
                    self.command_buffer,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| IspError::VulkanUnavailable(format!("begin_command_buffer: {e}")))?;
            self.cmd_invalidate_imported_raw();
            self.device.cmd_bind_pipeline(
                self.command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.still_pipeline,
            );
            self.device.cmd_bind_descriptor_sets(
                self.command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline_layout,
                0,
                &[self.preview_desc_set],
                &[],
            );
            self.device.cmd_dispatch(self.command_buffer, gx, gy, 1);
            self.device
                .end_command_buffer(self.command_buffer)
                .map_err(|e| IspError::VulkanUnavailable(format!("end_command_buffer: {e}")))?;

            self.device
                .reset_fences(&[self.fence])
                .map_err(|e| IspError::VulkanUnavailable(format!("reset_fences: {e}")))?;
            let cbs = [self.command_buffer];
            let submit = [vk::SubmitInfo::default().command_buffers(&cbs)];
            self.device
                .queue_submit(self.queue, &submit, self.fence)
                .map_err(|e| IspError::VulkanUnavailable(format!("queue_submit: {e}")))?;
            self.device
                .wait_for_fences(&[self.fence], true, 10_000_000_000)
                .map_err(|e| IspError::VulkanUnavailable(format!("wait_for_fences: {e}")))?;
        }

        let mut rgba8 = vec![0u8; out_bytes as usize];
        unsafe {
            std::ptr::copy_nonoverlapping(self.out_buf.ptr, rgba8.as_mut_ptr(), out_bytes as usize);
        }
        Ok(rgba8)
    }

    /// Executes the full multi-frame GPU HDR+ & Exposure Fusion compute pipeline
    /// (`burst_pyramid` -> `burst_align` -> `burst_merge` -> `hdr_demosaic_rgb`
    /// -> `hdr_tone_finish`) on Adreno 730 for 2..=6 aligned ZSL / bracketed RAW10 frames.
    pub fn process_burst_hdr_rgba8(
        &mut self,
        frames: &[RawFrame],
        ref_index: usize,
        cfg: &IspConfig,
        dst_w: u32,
        dst_h: u32,
        hdr_strength: f32,
    ) -> Result<Vec<u8>, IspError> {
        if frames.len() <= 1 {
            return if let Some(first) = frames.first() {
                self.process_still_rgba8(first, cfg, dst_w, dst_h)
            } else {
                Err(IspError::VulkanUnavailable("empty burst frame list".into()))
            };
        }
        if self.burst_engine.is_none() {
            self.burst_engine = Some(crate::burst_gpu::GpuBurstHdrEngine::new(
                &self.device,
                &self.mem_props,
                self.pipeline_cache,
            )?);
            save_vk_pipeline_cache(&self.device, self.pipeline_cache);
        }
        self.upload_lsc(cfg);
        let engine = self
            .burst_engine
            .as_ref()
            .expect("burst_engine initialized above");
        let tone_buf = if cfg.photo_style == cam_core::PhotoStyle::ProMaster {
            self.master_tone_buf.buffer
        } else {
            self.photo_tone_buf.buffer
        };
        engine.execute_burst(
            &self.device,
            self.queue,
            &self.mem_props,
            self.command_buffer,
            self.fence,
            self.lsc_buf.buffer,
            tone_buf,
            frames,
            ref_index,
            cfg,
            dst_w,
            dst_h,
            hdr_strength,
        )
    }

    /// Executes the single-pass GPU-ISP compute pipeline at explicit `(dst_w, dst_h)`.
    pub fn process_preview_exact(
        &mut self,
        raw: &RawFrame,
        cfg: &IspConfig,
        dst_w: u32,
        dst_h: u32,
    ) -> Result<IspOutput, IspError> {
        let fast_video = use_fast_video_preview(cfg, dst_w, dst_h);
        self.run_preview_exact(raw, cfg, dst_w, dst_h, fast_video)
    }

    fn run_preview_exact(
        &mut self,
        raw: &RawFrame,
        cfg: &IspConfig,
        dst_w: u32,
        dst_h: u32,
        fast_video: bool,
    ) -> Result<IspOutput, IspError> {
        let out_bytes = (dst_w as u64) * (dst_h as u64) * 4;
        let mut dirty = self.ensure_raw_uploaded(raw)?;
        if out_bytes > self.out_buf.size {
            let new_buf = MappedGpuBuffer::create(
                &self.device,
                &self.mem_props,
                out_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER,
            )?;
            self.out_buf.destroy(&self.device);
            self.out_buf = new_buf;
            dirty = true;
        }
        let desired_lut = Self::desired_preview_tone_lut(cfg);
        if desired_lut != self.bound_preview_tone_lut {
            self.bound_preview_tone_lut = desired_lut;
            dirty = true;
        }
        if dirty {
            self.update_descriptors(self.bound_preview_tone_lut);
        }

        let uniforms = build_uniforms(raw, cfg, dst_w, dst_h);
        self.upload_lsc(cfg);
        unsafe {
            std::ptr::copy_nonoverlapping(
                (&uniforms as *const PreviewUniformsGpu).cast::<u8>(),
                self.uniform_buf.ptr,
                std::mem::size_of::<PreviewUniformsGpu>(),
            );
            if !cfg.skip_stats {
                std::ptr::write_bytes(
                    self.stats_buf.ptr,
                    0,
                    std::mem::size_of::<PreviewStatsGpu>(),
                );
            }
        }

        let (selected_pipe, (gx, gy)) = if fast_video {
            (
                self.video_preview_pipeline,
                video_preview_dispatch_groups(dst_w, dst_h, cfg.rotation_cw),
            )
        } else {
            (
                self.pipeline,
                preview_dispatch_groups(dst_w, dst_h, cfg.rotation_cw),
            )
        };

        unsafe {
            self.device
                .reset_command_buffer(self.command_buffer, vk::CommandBufferResetFlags::empty())
                .map_err(|e| IspError::VulkanUnavailable(format!("reset_command_buffer: {e}")))?;
            self.device
                .begin_command_buffer(
                    self.command_buffer,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| IspError::VulkanUnavailable(format!("begin_command_buffer: {e}")))?;
            self.cmd_invalidate_imported_raw();
            self.device.cmd_bind_pipeline(
                self.command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                selected_pipe,
            );
            self.device.cmd_bind_descriptor_sets(
                self.command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline_layout,
                0,
                &[self.preview_desc_set],
                &[],
            );
            self.device.cmd_dispatch(self.command_buffer, gx, gy, 1);
            self.device
                .end_command_buffer(self.command_buffer)
                .map_err(|e| IspError::VulkanUnavailable(format!("end_command_buffer: {e}")))?;

            self.device
                .reset_fences(&[self.fence])
                .map_err(|e| IspError::VulkanUnavailable(format!("reset_fences: {e}")))?;
            let cbs = [self.command_buffer];
            let submit = [vk::SubmitInfo::default().command_buffers(&cbs)];
            self.device
                .queue_submit(self.queue, &submit, self.fence)
                .map_err(|e| IspError::VulkanUnavailable(format!("queue_submit: {e}")))?;
            self.device
                .wait_for_fences(&[self.fence], true, 5_000_000_000)
                .map_err(|e| IspError::VulkanUnavailable(format!("wait_for_fences: {e}")))?;
        }

        let mut rgba8 = vec![0u8; out_bytes as usize];
        unsafe {
            std::ptr::copy_nonoverlapping(self.out_buf.ptr, rgba8.as_mut_ptr(), out_bytes as usize);
        }
        let stats = if cfg.skip_stats {
            FrameStats::default()
        } else {
            let gpu_stats = unsafe { std::ptr::read(self.stats_buf.ptr.cast::<PreviewStatsGpu>()) };
            decode_gpu_stats(&gpu_stats)
        };
        let nv12 = if cfg.emit_nv12 {
            Some(rgba8_to_nv12_bt709(
                &rgba8,
                dst_w,
                dst_h,
                cfg.nv12_width_align,
                cfg.nv12_height_align,
            ))
        } else {
            None
        };

        Ok(IspOutput {
            width: dst_w,
            height: dst_h,
            rgba8,
            stats,
            nv12,
        })
    }

    /// True Qualcomm IPE-style single-ISP dual-tap pass (single RAW10 read!):
    /// Pass 1 (`preview_nv12.wgsl`) renders BT.709 NV12 + optional 3A/CAF stats;
    /// Pass 2 (`nv12_to_preview_rgba.wgsl`) converts that exact NV12 into the
    /// upright viewfinder RGBA8 frame inside the same Vulkan command buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn process_preview_and_nv12(
        &mut self,
        raw: &RawFrame,
        preview_cfg: &IspConfig,
        pw: u32,
        ph: u32,
        video_cfg: &IspConfig,
        vw: u32,
        vh: u32,
    ) -> Result<(IspOutput, Vec<u8>), IspError> {
        let nw = (vw & !3).max(4);
        let nh = (vh & !1).max(2);
        let out_bytes = (pw as u64) * (ph as u64) * 4;
        let nv12_bytes = (nw as u64) * (nh as u64) * 3 / 2;

        let mut dirty = self.ensure_raw_uploaded(raw)?;
        if out_bytes > self.out_buf.size {
            let new_buf = MappedGpuBuffer::create(
                &self.device,
                &self.mem_props,
                out_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER,
            )?;
            self.out_buf.destroy(&self.device);
            self.out_buf = new_buf;
            dirty = true;
        }
        if nv12_bytes > self.nv12_out_buf.size {
            let new_buf = MappedGpuBuffer::create(
                &self.device,
                &self.mem_props,
                nv12_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER,
            )?;
            self.nv12_out_buf.destroy(&self.device);
            self.nv12_out_buf = new_buf;
            dirty = true;
        }
        let desired_lut = Self::desired_preview_tone_lut(preview_cfg);
        if desired_lut != self.bound_preview_tone_lut {
            self.bound_preview_tone_lut = desired_lut;
            dirty = true;
        }
        if dirty {
            self.update_descriptors(self.bound_preview_tone_lut);
        }

        let mut v_uni = build_uniforms(raw, video_cfg, nw, nh);
        let af_land = rotate_af_roi_to_landscape(preview_cfg.focus_roi, preview_cfg.rotation_cw);
        v_uni.dist_k2_af_roi[1] = af_land.0.clamp(0.05, 0.95);
        v_uni.dist_k2_af_roi[2] = af_land.1.clamp(0.05, 0.95);
        if preview_cfg.skip_stats {
            v_uni.flags |= 16;
        } else {
            v_uni.flags &= !16;
        }
        let tap_uni = build_tap_uniforms(nw, nh, nw, nh, pw, ph, pw, preview_cfg);
        self.update_tap_descriptors(
            self.nv12_out_buf.buffer,
            self.nv12_out_buf.size,
            self.out_buf.buffer,
            self.out_buf.size,
        );
        self.upload_lsc(video_cfg);
        unsafe {
            std::ptr::copy_nonoverlapping(
                (&v_uni as *const PreviewUniformsGpu).cast::<u8>(),
                self.nv12_uniform_buf.ptr,
                std::mem::size_of::<PreviewUniformsGpu>(),
            );
            std::ptr::copy_nonoverlapping(
                (&tap_uni as *const Nv12TapUniformsGpu).cast::<u8>(),
                self.tap_uniform_buf.ptr,
                std::mem::size_of::<Nv12TapUniformsGpu>(),
            );
            if !preview_cfg.skip_stats {
                std::ptr::write_bytes(
                    self.stats_buf.ptr,
                    0,
                    std::mem::size_of::<PreviewStatsGpu>(),
                );
            }
        }

        unsafe {
            self.device
                .reset_command_buffer(self.command_buffer, vk::CommandBufferResetFlags::empty())
                .map_err(|e| IspError::VulkanUnavailable(format!("reset_command_buffer: {e}")))?;
            self.device
                .begin_command_buffer(
                    self.command_buffer,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| IspError::VulkanUnavailable(format!("begin_command_buffer: {e}")))?;
            self.cmd_invalidate_imported_raw();

            // Pass 1: Single RAW10 read -> BT.709 NV12 + 3A/CAF stats
            self.device.cmd_bind_pipeline(
                self.command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.nv12_pipeline,
            );
            self.device.cmd_bind_descriptor_sets(
                self.command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline_layout,
                0,
                &[self.nv12_desc_set],
                &[],
            );
            let tiles_x = nw / 4;
            let tiles_y = nh / 2;
            self.device.cmd_dispatch(
                self.command_buffer,
                tiles_x.div_ceil(16),
                tiles_y.div_ceil(8),
                1,
            );

            // In-command-buffer barrier: NV12 write -> dual-tap preview read
            let barrier = [vk::BufferMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(self.nv12_out_buf.buffer)
                .offset(0)
                .size(vk::WHOLE_SIZE)];
            self.device.cmd_pipeline_barrier(
                self.command_buffer,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &barrier,
                &[],
            );

            // Pass 2: Fast NV12 -> rotated/downscaled RGBA8 viewfinder tap
            self.device.cmd_bind_pipeline(
                self.command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.tap_pipeline,
            );
            self.device.cmd_bind_descriptor_sets(
                self.command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.tap_pipeline_layout,
                0,
                &[self.tap_desc_set],
                &[],
            );
            let (gx, gy) = preview_dispatch_groups(pw, ph, preview_cfg.rotation_cw);
            self.device.cmd_dispatch(self.command_buffer, gx, gy, 1);

            self.device
                .end_command_buffer(self.command_buffer)
                .map_err(|e| IspError::VulkanUnavailable(format!("end_command_buffer: {e}")))?;

            self.device
                .reset_fences(&[self.fence])
                .map_err(|e| IspError::VulkanUnavailable(format!("reset_fences: {e}")))?;
            let cbs = [self.command_buffer];
            let submit = [vk::SubmitInfo::default().command_buffers(&cbs)];
            self.device
                .queue_submit(self.queue, &submit, self.fence)
                .map_err(|e| IspError::VulkanUnavailable(format!("queue_submit: {e}")))?;
            self.device
                .wait_for_fences(&[self.fence], true, 5_000_000_000)
                .map_err(|e| IspError::VulkanUnavailable(format!("wait_for_fences: {e}")))?;
        }

        let mut rgba8 = vec![0u8; out_bytes as usize];
        let mut nv12 = vec![0u8; nv12_bytes as usize];
        unsafe {
            std::ptr::copy_nonoverlapping(self.out_buf.ptr, rgba8.as_mut_ptr(), out_bytes as usize);
            std::ptr::copy_nonoverlapping(
                self.nv12_out_buf.ptr,
                nv12.as_mut_ptr(),
                nv12_bytes as usize,
            );
        }
        let stats = if preview_cfg.skip_stats {
            FrameStats::default()
        } else {
            let gpu_stats = unsafe { std::ptr::read(self.stats_buf.ptr.cast::<PreviewStatsGpu>()) };
            decode_gpu_stats(&gpu_stats)
        };
        Ok((
            IspOutput {
                width: pw,
                height: ph,
                rgba8,
                stats,
                nv12: None,
            },
            nv12,
        ))
    }

    /// True Qualcomm IPE-style single-ISP dual-tap GPU pass (CPU RGBA8 tap for
    /// first-frame thumbnail / video snapshot + zero-copy Iris VPU20 NV12 DMA-BUF).
    #[cfg(unix)]
    #[allow(clippy::too_many_arguments)]
    pub fn process_preview_and_nv12_dmabuf(
        &mut self,
        raw: &RawFrame,
        preview_cfg: &IspConfig,
        pw: u32,
        ph: u32,
        video_cfg: &IspConfig,
        slot_index: usize,
    ) -> Result<(IspOutput, usize), IspError> {
        let (nw, nh, stride_bytes, aligned_height, total_bytes, slot_desc_set, v_buf, v_size) = {
            let pool = self.dmabuf_pool.as_ref().ok_or_else(|| {
                IspError::VulkanUnavailable("NV12 DMA-BUF pool not initialized".into())
            })?;
            let slot = pool.slots.get(slot_index).ok_or_else(|| {
                IspError::VulkanUnavailable(format!("invalid DMA-BUF slot {slot_index}"))
            })?;
            (
                (pool.width & !3).max(4),
                (pool.height & !1).max(2),
                pool.stride_bytes,
                pool.aligned_height,
                pool.total_bytes,
                slot.desc_set,
                slot.buffer,
                slot.size,
            )
        };
        let out_bytes = (pw as u64) * (ph as u64) * 4;

        let mut dirty = self.ensure_raw_uploaded(raw)?;
        if out_bytes > self.out_buf.size {
            let new_buf = MappedGpuBuffer::create(
                &self.device,
                &self.mem_props,
                out_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER,
            )?;
            self.out_buf.destroy(&self.device);
            self.out_buf = new_buf;
            dirty = true;
        }
        let desired_lut = Self::desired_preview_tone_lut(preview_cfg);
        if desired_lut != self.bound_preview_tone_lut {
            self.bound_preview_tone_lut = desired_lut;
            dirty = true;
        }
        if dirty {
            self.update_descriptors(self.bound_preview_tone_lut);
        }

        let mut v_uni = build_uniforms(raw, video_cfg, nw, nh);
        v_uni.nv12_layout = [stride_bytes / 4, aligned_height, 0, 0];
        let af_land = rotate_af_roi_to_landscape(preview_cfg.focus_roi, preview_cfg.rotation_cw);
        v_uni.dist_k2_af_roi[1] = af_land.0.clamp(0.05, 0.95);
        v_uni.dist_k2_af_roi[2] = af_land.1.clamp(0.05, 0.95);
        if preview_cfg.skip_stats {
            v_uni.flags |= 16;
        } else {
            v_uni.flags &= !16;
        }
        let tap_uni = build_tap_uniforms(
            nw,
            nh,
            stride_bytes,
            aligned_height,
            pw,
            ph,
            pw,
            preview_cfg,
        );
        self.update_tap_descriptors(v_buf, v_size, self.out_buf.buffer, self.out_buf.size);
        self.upload_lsc(video_cfg);
        unsafe {
            std::ptr::copy_nonoverlapping(
                (&v_uni as *const PreviewUniformsGpu).cast::<u8>(),
                self.nv12_uniform_buf.ptr,
                std::mem::size_of::<PreviewUniformsGpu>(),
            );
            std::ptr::copy_nonoverlapping(
                (&tap_uni as *const Nv12TapUniformsGpu).cast::<u8>(),
                self.tap_uniform_buf.ptr,
                std::mem::size_of::<Nv12TapUniformsGpu>(),
            );
            if !preview_cfg.skip_stats {
                std::ptr::write_bytes(
                    self.stats_buf.ptr,
                    0,
                    std::mem::size_of::<PreviewStatsGpu>(),
                );
            }
        }

        unsafe {
            self.device
                .reset_command_buffer(self.command_buffer, vk::CommandBufferResetFlags::empty())
                .map_err(|e| IspError::VulkanUnavailable(format!("reset_command_buffer: {e}")))?;
            self.device
                .begin_command_buffer(
                    self.command_buffer,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| IspError::VulkanUnavailable(format!("begin_command_buffer: {e}")))?;
            self.cmd_invalidate_imported_raw();

            // Pass 1: Single RAW10 read -> 128x32-aligned BT.709 NV12 DMA-BUF + 3A stats
            self.device.cmd_bind_pipeline(
                self.command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.nv12_pipeline,
            );
            self.device.cmd_bind_descriptor_sets(
                self.command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline_layout,
                0,
                &[slot_desc_set],
                &[],
            );
            let tiles_x = nw / 4;
            let tiles_y = nh / 2;
            self.device.cmd_dispatch(
                self.command_buffer,
                tiles_x.div_ceil(16),
                tiles_y.div_ceil(8),
                1,
            );

            let barrier = [vk::BufferMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(v_buf)
                .offset(0)
                .size(vk::WHOLE_SIZE)];
            self.device.cmd_pipeline_barrier(
                self.command_buffer,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &barrier,
                &[],
            );

            // Pass 2: Fast NV12 -> upright viewfinder RGBA8 tap (for video thumb/snapshot)
            self.device.cmd_bind_pipeline(
                self.command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.tap_pipeline,
            );
            self.device.cmd_bind_descriptor_sets(
                self.command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.tap_pipeline_layout,
                0,
                &[self.tap_desc_set],
                &[],
            );
            let (gx, gy) = preview_dispatch_groups(pw, ph, preview_cfg.rotation_cw);
            self.device.cmd_dispatch(self.command_buffer, gx, gy, 1);
            self.cmd_flush_exported_dmabuf(v_buf);

            self.device
                .end_command_buffer(self.command_buffer)
                .map_err(|e| IspError::VulkanUnavailable(format!("end_command_buffer: {e}")))?;

            self.device
                .reset_fences(&[self.fence])
                .map_err(|e| IspError::VulkanUnavailable(format!("reset_fences: {e}")))?;
            let cbs = [self.command_buffer];
            let submit = [vk::SubmitInfo::default().command_buffers(&cbs)];
            self.device
                .queue_submit(self.queue, &submit, self.fence)
                .map_err(|e| IspError::VulkanUnavailable(format!("queue_submit: {e}")))?;
            self.device
                .wait_for_fences(&[self.fence], true, 5_000_000_000)
                .map_err(|e| IspError::VulkanUnavailable(format!("wait_for_fences: {e}")))?;
        }

        let mut rgba8 = vec![0u8; out_bytes as usize];
        let gpu_stats = unsafe {
            std::ptr::copy_nonoverlapping(self.out_buf.ptr, rgba8.as_mut_ptr(), out_bytes as usize);
            std::ptr::read(self.stats_buf.ptr.cast::<PreviewStatsGpu>())
        };
        let stats = decode_gpu_stats(&gpu_stats);
        Ok((
            IspOutput {
                width: pw,
                height: ph,
                rgba8,
                stats,
                nv12: None,
            },
            total_bytes,
        ))
    }

    /// Zero-copy Vulkan GPU viewfinder pass: renders directly into the next slot of
    /// the triple-buffered linear RGBA8 DMA-BUF ring (0 bytes RGBA8 CPU readback!).
    #[cfg(unix)]
    pub fn process_preview_dmabuf(
        &mut self,
        raw: &RawFrame,
        cfg: &IspConfig,
        dst_w: u32,
        dst_h: u32,
    ) -> Result<DmabufPreviewOutput, IspError> {
        let mut dirty = self.ensure_raw_uploaded(raw)?;
        if self.ensure_preview_dmabuf_pool(dst_w, dst_h)? {
            dirty = true;
        }
        let desired_lut = Self::desired_preview_tone_lut(cfg);
        if desired_lut != self.bound_preview_tone_lut {
            self.bound_preview_tone_lut = desired_lut;
            dirty = true;
        }
        if dirty {
            self.update_descriptors(self.bound_preview_tone_lut);
        }

        let (stride_bytes, slot_buf, desc_set, cloned_fd) = {
            let pool = self.preview_dmabuf_pool.as_mut().ok_or_else(|| {
                IspError::VulkanUnavailable("preview DMA-BUF pool not initialized".into())
            })?;
            let idx = pool.next_slot % pool.slots.len();
            pool.next_slot = (idx + 1) % pool.slots.len();
            let slot = &pool.slots[idx];
            let fd = slot
                .fd
                .try_clone()
                .map_err(|e| IspError::VulkanUnavailable(format!("dup preview dmabuf fd: {e}")))?;
            (pool.stride_bytes, slot.buffer, slot.desc_set, fd)
        };

        let mut uniforms = build_uniforms(raw, cfg, dst_w, dst_h);
        uniforms.nv12_layout[2] = stride_bytes / 4;
        self.upload_lsc(cfg);
        unsafe {
            std::ptr::copy_nonoverlapping(
                (&uniforms as *const PreviewUniformsGpu).cast::<u8>(),
                self.uniform_buf.ptr,
                std::mem::size_of::<PreviewUniformsGpu>(),
            );
            if !cfg.skip_stats {
                std::ptr::write_bytes(
                    self.stats_buf.ptr,
                    0,
                    std::mem::size_of::<PreviewStatsGpu>(),
                );
            }
        }

        let (selected_pipe, (gx, gy)) = if use_fast_video_preview(cfg, dst_w, dst_h) {
            (
                self.video_preview_pipeline,
                video_preview_dispatch_groups(dst_w, dst_h, cfg.rotation_cw),
            )
        } else {
            (
                self.pipeline,
                preview_dispatch_groups(dst_w, dst_h, cfg.rotation_cw),
            )
        };

        unsafe {
            self.device
                .reset_command_buffer(self.command_buffer, vk::CommandBufferResetFlags::empty())
                .map_err(|e| IspError::VulkanUnavailable(format!("reset_command_buffer: {e}")))?;
            self.device
                .begin_command_buffer(
                    self.command_buffer,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| IspError::VulkanUnavailable(format!("begin_command_buffer: {e}")))?;
            self.cmd_invalidate_imported_raw();
            self.device.cmd_bind_pipeline(
                self.command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                selected_pipe,
            );
            self.device.cmd_bind_descriptor_sets(
                self.command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline_layout,
                0,
                &[desc_set],
                &[],
            );
            self.device.cmd_dispatch(self.command_buffer, gx, gy, 1);
            self.cmd_flush_exported_dmabuf(slot_buf);
            self.device
                .end_command_buffer(self.command_buffer)
                .map_err(|e| IspError::VulkanUnavailable(format!("end_command_buffer: {e}")))?;

            self.device
                .reset_fences(&[self.fence])
                .map_err(|e| IspError::VulkanUnavailable(format!("reset_fences: {e}")))?;
            let cbs = [self.command_buffer];
            let submit = [vk::SubmitInfo::default().command_buffers(&cbs)];
            self.device
                .queue_submit(self.queue, &submit, self.fence)
                .map_err(|e| IspError::VulkanUnavailable(format!("queue_submit: {e}")))?;
            self.device
                .wait_for_fences(&[self.fence], true, 5_000_000_000)
                .map_err(|e| IspError::VulkanUnavailable(format!("wait_for_fences: {e}")))?;
        }

        let stats = if cfg.skip_stats {
            FrameStats::default()
        } else {
            let gpu_stats = unsafe { std::ptr::read(self.stats_buf.ptr.cast::<PreviewStatsGpu>()) };
            decode_gpu_stats(&gpu_stats)
        };
        Ok(DmabufPreviewOutput {
            fd: cloned_fd,
            width: dst_w,
            height: dst_h,
            stride_bytes,
            stats,
        })
    }

    /// Dual zero-copy single-upload GPU pass: renders BOTH viewfinder RGBA8 into
    /// the triple-buffered preview DMA-BUF ring AND 128x32-aligned BT.709 NV12 into
    /// the video encoder DMA-BUF slot with ZERO CPU readback of either buffer!
    #[cfg(unix)]
    #[allow(clippy::too_many_arguments)]
    pub fn process_preview_dmabuf_and_nv12_dmabuf(
        &mut self,
        raw: &RawFrame,
        preview_cfg: &IspConfig,
        pw: u32,
        ph: u32,
        video_cfg: &IspConfig,
        nv12_slot_index: usize,
    ) -> Result<(DmabufPreviewOutput, usize), IspError> {
        let mut dirty = self.ensure_raw_uploaded(raw)?;
        if self.ensure_preview_dmabuf_pool(pw, ph)? {
            dirty = true;
        }
        let desired_lut = Self::desired_preview_tone_lut(preview_cfg);
        if desired_lut != self.bound_preview_tone_lut {
            self.bound_preview_tone_lut = desired_lut;
            dirty = true;
        }
        if dirty {
            self.update_descriptors(self.bound_preview_tone_lut);
        }

        let (p_stride, p_buf, p_size, p_fd) = {
            let pool = self.preview_dmabuf_pool.as_mut().ok_or_else(|| {
                IspError::VulkanUnavailable("preview DMA-BUF pool not initialized".into())
            })?;
            let idx = pool.next_slot % pool.slots.len();
            pool.next_slot = (idx + 1) % pool.slots.len();
            let slot = &pool.slots[idx];
            let fd = slot
                .fd
                .try_clone()
                .map_err(|e| IspError::VulkanUnavailable(format!("dup preview dmabuf fd: {e}")))?;
            (pool.stride_bytes, slot.buffer, slot.size, fd)
        };
        let (nw, nh, v_stride, aligned_height, total_bytes, v_desc_set, v_buf, v_size) = {
            let pool = self.dmabuf_pool.as_ref().ok_or_else(|| {
                IspError::VulkanUnavailable("NV12 DMA-BUF pool not initialized".into())
            })?;
            let slot = pool.slots.get(nv12_slot_index).ok_or_else(|| {
                IspError::VulkanUnavailable(format!("invalid DMA-BUF slot {nv12_slot_index}"))
            })?;
            (
                (pool.width & !3).max(4),
                (pool.height & !1).max(2),
                pool.stride_bytes,
                pool.aligned_height,
                pool.total_bytes,
                slot.desc_set,
                slot.buffer,
                slot.size,
            )
        };

        let mut v_uni = build_uniforms(raw, video_cfg, nw, nh);
        v_uni.nv12_layout = [v_stride / 4, aligned_height, 0, 0];
        let af_land = rotate_af_roi_to_landscape(preview_cfg.focus_roi, preview_cfg.rotation_cw);
        v_uni.dist_k2_af_roi[1] = af_land.0.clamp(0.05, 0.95);
        v_uni.dist_k2_af_roi[2] = af_land.1.clamp(0.05, 0.95);
        if preview_cfg.skip_stats {
            v_uni.flags |= 16;
        } else {
            v_uni.flags &= !16;
        }
        let tap_uni = build_tap_uniforms(
            nw,
            nh,
            v_stride,
            aligned_height,
            pw,
            ph,
            p_stride / 4,
            preview_cfg,
        );
        self.update_tap_descriptors(v_buf, v_size, p_buf, p_size);
        self.upload_lsc(video_cfg);
        unsafe {
            std::ptr::copy_nonoverlapping(
                (&v_uni as *const PreviewUniformsGpu).cast::<u8>(),
                self.nv12_uniform_buf.ptr,
                std::mem::size_of::<PreviewUniformsGpu>(),
            );
            std::ptr::copy_nonoverlapping(
                (&tap_uni as *const Nv12TapUniformsGpu).cast::<u8>(),
                self.tap_uniform_buf.ptr,
                std::mem::size_of::<Nv12TapUniformsGpu>(),
            );
            if !preview_cfg.skip_stats {
                std::ptr::write_bytes(
                    self.stats_buf.ptr,
                    0,
                    std::mem::size_of::<PreviewStatsGpu>(),
                );
            }
        }

        unsafe {
            self.device
                .reset_command_buffer(self.command_buffer, vk::CommandBufferResetFlags::empty())
                .map_err(|e| IspError::VulkanUnavailable(format!("reset_command_buffer: {e}")))?;
            self.device
                .begin_command_buffer(
                    self.command_buffer,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| IspError::VulkanUnavailable(format!("begin_command_buffer: {e}")))?;
            self.cmd_invalidate_imported_raw();

            // Pass 1: Single RAW10 read -> 128x32-aligned BT.709 NV12 DMA-BUF + optional 3A stats
            self.device.cmd_bind_pipeline(
                self.command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.nv12_pipeline,
            );
            self.device.cmd_bind_descriptor_sets(
                self.command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline_layout,
                0,
                &[v_desc_set],
                &[],
            );
            let tiles_x = nw / 4;
            let tiles_y = nh / 2;
            self.device.cmd_dispatch(
                self.command_buffer,
                tiles_x.div_ceil(16),
                tiles_y.div_ceil(8),
                1,
            );

            // In-command-buffer barrier: NV12 DMA-BUF write -> dual-tap preview read
            let barrier = [vk::BufferMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(v_buf)
                .offset(0)
                .size(vk::WHOLE_SIZE)];
            self.device.cmd_pipeline_barrier(
                self.command_buffer,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &barrier,
                &[],
            );

            // Pass 2: Fast NV12 -> rotated/downscaled RGBA8 preview DMA-BUF (<0.6ms, WYSIWYG!)
            self.device.cmd_bind_pipeline(
                self.command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.tap_pipeline,
            );
            self.device.cmd_bind_descriptor_sets(
                self.command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.tap_pipeline_layout,
                0,
                &[self.tap_desc_set],
                &[],
            );
            let (gx, gy) = preview_dispatch_groups(pw, ph, preview_cfg.rotation_cw);
            self.device.cmd_dispatch(self.command_buffer, gx, gy, 1);
            self.cmd_flush_exported_dmabuf(p_buf);
            self.cmd_flush_exported_dmabuf(v_buf);

            self.device
                .end_command_buffer(self.command_buffer)
                .map_err(|e| IspError::VulkanUnavailable(format!("end_command_buffer: {e}")))?;

            self.device
                .reset_fences(&[self.fence])
                .map_err(|e| IspError::VulkanUnavailable(format!("reset_fences: {e}")))?;
            let cbs = [self.command_buffer];
            let submit = [vk::SubmitInfo::default().command_buffers(&cbs)];
            self.device
                .queue_submit(self.queue, &submit, self.fence)
                .map_err(|e| IspError::VulkanUnavailable(format!("queue_submit: {e}")))?;
            self.device
                .wait_for_fences(&[self.fence], true, 5_000_000_000)
                .map_err(|e| IspError::VulkanUnavailable(format!("wait_for_fences: {e}")))?;
        }

        let stats = if preview_cfg.skip_stats {
            FrameStats::default()
        } else {
            let gpu_stats = unsafe { std::ptr::read(self.stats_buf.ptr.cast::<PreviewStatsGpu>()) };
            decode_gpu_stats(&gpu_stats)
        };
        Ok((
            DmabufPreviewOutput {
                fd: p_fd,
                width: pw,
                height: ph,
                stride_bytes: p_stride,
                stats,
            },
            total_bytes,
        ))
    }

    /// Standalone zero-copy RAW10 -> 128x32-aligned BT.709 NV12 DMA-BUF compute pass
    /// (for headless/CLI `--live-capture` benchmarking without viewfinder overhead).
    #[cfg(unix)]
    pub fn process_nv12_dmabuf(
        &mut self,
        raw: &RawFrame,
        video_cfg: &IspConfig,
        slot_index: usize,
    ) -> Result<usize, IspError> {
        let dirty = self.ensure_raw_uploaded(raw)?;
        if dirty {
            self.update_descriptors(self.bound_preview_tone_lut);
        }
        let (nw, nh, stride_bytes, aligned_height, total_bytes, slot_buf, slot_desc_set) = {
            let pool = self.dmabuf_pool.as_ref().ok_or_else(|| {
                IspError::VulkanUnavailable("NV12 DMA-BUF pool not initialized".into())
            })?;
            let slot = pool.slots.get(slot_index).ok_or_else(|| {
                IspError::VulkanUnavailable(format!("invalid DMA-BUF slot {slot_index}"))
            })?;
            (
                (pool.width & !3).max(4),
                (pool.height & !1).max(2),
                pool.stride_bytes,
                pool.aligned_height,
                pool.total_bytes,
                slot.buffer,
                slot.desc_set,
            )
        };

        let mut v_uni = build_uniforms(raw, video_cfg, nw, nh);
        v_uni.nv12_layout = [stride_bytes / 4, aligned_height, 0, 0];
        v_uni.flags |= 16; // Headless NV12 pass skips 3A stats atomics
        self.upload_lsc(video_cfg);
        unsafe {
            std::ptr::copy_nonoverlapping(
                (&v_uni as *const PreviewUniformsGpu).cast::<u8>(),
                self.nv12_uniform_buf.ptr,
                std::mem::size_of::<PreviewUniformsGpu>(),
            );
        }

        unsafe {
            self.device
                .reset_command_buffer(self.command_buffer, vk::CommandBufferResetFlags::empty())
                .map_err(|e| IspError::VulkanUnavailable(format!("reset_command_buffer: {e}")))?;
            self.device
                .begin_command_buffer(
                    self.command_buffer,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| IspError::VulkanUnavailable(format!("begin_command_buffer: {e}")))?;
            self.cmd_invalidate_imported_raw();
            self.device.cmd_bind_pipeline(
                self.command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.nv12_pipeline,
            );
            self.device.cmd_bind_descriptor_sets(
                self.command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline_layout,
                0,
                &[slot_desc_set],
                &[],
            );
            let tiles_x = nw / 4;
            let tiles_y = nh / 2;
            self.device.cmd_dispatch(
                self.command_buffer,
                tiles_x.div_ceil(16),
                tiles_y.div_ceil(8),
                1,
            );
            self.cmd_flush_exported_dmabuf(slot_buf);
            self.device
                .end_command_buffer(self.command_buffer)
                .map_err(|e| IspError::VulkanUnavailable(format!("end_command_buffer: {e}")))?;

            self.device
                .reset_fences(&[self.fence])
                .map_err(|e| IspError::VulkanUnavailable(format!("reset_fences: {e}")))?;
            let cbs = [self.command_buffer];
            let submit = [vk::SubmitInfo::default().command_buffers(&cbs)];
            self.device
                .queue_submit(self.queue, &submit, self.fence)
                .map_err(|e| IspError::VulkanUnavailable(format!("queue_submit: {e}")))?;
            self.device
                .wait_for_fences(&[self.fence], true, 5_000_000_000)
                .map_err(|e| IspError::VulkanUnavailable(format!("wait_for_fences: {e}")))?;
        }
        Ok(total_bytes)
    }

    /// Executes direct RAW10 -> BT.709 tight NV12 GPU compute pass (`preview_nv12.wgsl`).
    pub fn process_nv12_exact(
        &mut self,
        raw: &RawFrame,
        cfg: &IspConfig,
        dst_w: u32,
        dst_h: u32,
    ) -> Result<Vec<u8>, IspError> {
        let w = (dst_w & !3).max(4);
        let h = (dst_h & !1).max(2);
        let out_bytes = (w as u64) * (h as u64) * 3 / 2;

        let mut dirty = self.ensure_raw_uploaded(raw)?;
        if out_bytes > self.nv12_out_buf.size {
            let new_buf = MappedGpuBuffer::create(
                &self.device,
                &self.mem_props,
                out_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER,
            )?;
            self.nv12_out_buf.destroy(&self.device);
            self.nv12_out_buf = new_buf;
            dirty = true;
        }
        if dirty {
            self.update_descriptors(self.bound_preview_tone_lut);
        }

        let mut uniforms = build_uniforms(raw, cfg, w, h);
        uniforms.flags |= 16; // Standalone NV12 pass skips 3A stats atomics
        self.upload_lsc(cfg);
        unsafe {
            std::ptr::copy_nonoverlapping(
                (&uniforms as *const PreviewUniformsGpu).cast::<u8>(),
                self.nv12_uniform_buf.ptr,
                std::mem::size_of::<PreviewUniformsGpu>(),
            );
        }

        unsafe {
            self.device
                .reset_command_buffer(self.command_buffer, vk::CommandBufferResetFlags::empty())
                .map_err(|e| IspError::VulkanUnavailable(format!("reset_command_buffer: {e}")))?;
            self.device
                .begin_command_buffer(
                    self.command_buffer,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| IspError::VulkanUnavailable(format!("begin_command_buffer: {e}")))?;
            self.cmd_invalidate_imported_raw();
            self.device.cmd_bind_pipeline(
                self.command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.nv12_pipeline,
            );
            self.device.cmd_bind_descriptor_sets(
                self.command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline_layout,
                0,
                &[self.nv12_desc_set],
                &[],
            );
            let tiles_x = w / 4;
            let tiles_y = h / 2;
            self.device.cmd_dispatch(
                self.command_buffer,
                tiles_x.div_ceil(16),
                tiles_y.div_ceil(8),
                1,
            );
            self.device
                .end_command_buffer(self.command_buffer)
                .map_err(|e| IspError::VulkanUnavailable(format!("end_command_buffer: {e}")))?;

            self.device
                .reset_fences(&[self.fence])
                .map_err(|e| IspError::VulkanUnavailable(format!("reset_fences: {e}")))?;
            let cbs = [self.command_buffer];
            let submit = [vk::SubmitInfo::default().command_buffers(&cbs)];
            self.device
                .queue_submit(self.queue, &submit, self.fence)
                .map_err(|e| IspError::VulkanUnavailable(format!("queue_submit: {e}")))?;
            self.device
                .wait_for_fences(&[self.fence], true, 5_000_000_000)
                .map_err(|e| IspError::VulkanUnavailable(format!("wait_for_fences: {e}")))?;
        }

        let mut nv12 = vec![0u8; out_bytes as usize];
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.nv12_out_buf.ptr,
                nv12.as_mut_ptr(),
                out_bytes as usize,
            );
        }
        Ok(nv12)
    }
}

impl Drop for VulkanPreviewIsp {
    fn drop(&mut self) {
        self.release_imported_raw_buffers();
        #[cfg(unix)]
        if let Some(pool) = self.dmabuf_pool.take() {
            pool.destroy(&self.device);
        }
        #[cfg(unix)]
        if let Some(pool) = self.preview_dmabuf_pool.take() {
            pool.destroy(&self.device);
        }
        unsafe {
            let _ = self.device.device_wait_idle();
            if let Some(burst) = self.burst_engine.take() {
                burst.destroy(&self.device);
            }
            self.uniform_buf.destroy(&self.device);
            self.nv12_uniform_buf.destroy(&self.device);
            self.tap_uniform_buf.destroy(&self.device);
            self.lsc_buf.destroy(&self.device);
            self.stats_buf.destroy(&self.device);
            self.raw_buf.destroy(&self.device);
            self.out_buf.destroy(&self.device);
            self.nv12_out_buf.destroy(&self.device);
            self.photo_tone_buf.destroy(&self.device);
            self.master_tone_buf.destroy(&self.device);
            self.video_tone_buf.destroy(&self.device);
            self.device.destroy_fence(self.fence, None);
            self.device.destroy_command_pool(self.command_pool, None);
            self.device.destroy_pipeline(self.tap_pipeline, None);
            self.device.destroy_pipeline(self.still_pipeline, None);
            self.device.destroy_pipeline(self.nv12_pipeline, None);
            self.device
                .destroy_pipeline(self.video_preview_pipeline, None);
            self.device.destroy_pipeline(self.pipeline, None);
            if self.pipeline_cache != vk::PipelineCache::null() {
                self.device
                    .destroy_pipeline_cache(self.pipeline_cache, None);
            }
            self.device
                .destroy_pipeline_layout(self.tap_pipeline_layout, None);
            self.device
                .destroy_pipeline_layout(self.pipeline_layout, None);
            self.device
                .destroy_descriptor_pool(self.tap_desc_pool, None);
            self.device.destroy_descriptor_pool(self.desc_pool, None);
            self.device
                .destroy_descriptor_set_layout(self.tap_desc_set_layout, None);
            self.device
                .destroy_descriptor_set_layout(self.desc_set_layout, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cam_backend::{CameraBackend, MockReplayBackend, MockSceneConfig};
    use cam_core::{CameraRole, DeviceProfile};

    #[test]
    fn vulkan_shader_modules_load_on_available_icd_or_report_unavailable() {
        match probe_vulkan_isp() {
            Ok(caps) => {
                assert!(!caps.device_name.is_empty());
            }
            Err(IspError::VulkanUnavailable(_)) => {}
            Err(other) => panic!("unexpected shader compilation error: {other}"),
        }
    }

    #[test]
    fn vulkan_preview_engine_executes_when_icd_available() {
        let Ok(mut engine) = VulkanPreviewIsp::new() else {
            return;
        };
        let toml_text = include_str!("../../../configs/profiles/realme-gt2-pro-ferrari.toml");
        let profile = DeviceProfile::from_toml_str(toml_text).unwrap();
        let mut backend = MockReplayBackend::from_profile(&profile, MockSceneConfig::default());
        backend.select_camera(CameraRole::RearMain).unwrap();
        backend.start_stream(64, 48).unwrap();
        let raw = backend.next_frame().unwrap();
        let out = engine
            .process_preview(
                &raw,
                &IspConfig {
                    rotation_cw: 90,
                    digital_gain: 2.0,
                    ..Default::default()
                },
                64,
            )
            .expect("vulkan preview should execute");
        assert_eq!(out.width, 48);
        assert_eq!(out.height, 64);
        assert!(out.stats.mean_luma > 0.0);

        // Verify zero-alloc pre-uploaded RAW10 path & NV12 fast shader match output geometry.
        let raw_len = raw.data.len();
        {
            let dst = engine
                .map_raw_upload_slice(raw_len)
                .expect("map_raw_upload_slice should succeed");
            dst.copy_from_slice(&raw.data);
        }
        let mut header = raw;
        header.data = Vec::new();
        engine.commit_preuploaded_raw(&header, raw_len);
        let out_pre = engine
            .process_preview_exact(
                &header,
                &IspConfig {
                    rotation_cw: 90,
                    digital_gain: 2.0,
                    is_video_pipeline: true,
                    skip_stats: true,
                    ..Default::default()
                },
                48,
                64,
            )
            .expect("pre-uploaded vulkan preview should execute");
        assert_eq!(out_pre.rgba8.len(), 48 * 64 * 4);
        let nv12 = engine
            .process_nv12_exact(&header, &IspConfig::default(), 64, 48)
            .expect("pre-uploaded vulkan nv12 should execute");
        assert_eq!(nv12.len(), 64 * 48 * 3 / 2);

        // Verify calibrated Tone LUT upload + Photo Auto-HDR vs Video pipeline differentiation.
        let photo_lut = ToneCurveLut::photo();
        let video_lut = ToneCurveLut::video();
        engine.upload_tone_luts(&photo_lut, &video_lut);
        let photo_hdr = engine
            .process_preview_exact(
                &header,
                &IspConfig {
                    rotation_cw: 90,
                    digital_gain: 1.5,
                    is_video_pipeline: false,
                    hdr_preview_strength: 0.85,
                    sharpen_strength: 0.36,
                    ..Default::default()
                },
                48,
                64,
            )
            .expect("photo Auto-HDR preview should execute");
        let video_out = engine
            .process_preview_exact(
                &header,
                &IspConfig {
                    rotation_cw: 90,
                    digital_gain: 1.5,
                    is_video_pipeline: true,
                    sharpen_strength: 0.24,
                    ..Default::default()
                },
                48,
                64,
            )
            .expect("video Movie-HDR preview should execute");
        assert_ne!(
            photo_hdr.rgba8, video_out.rgba8,
            "Photo Auto-HDR and Video Movie-HDR pipelines must produce distinct output"
        );

        // Verify true Qualcomm IPE-style single-ISP dual-tap (preview_nv12 -> barrier -> nv12_to_preview_rgba).
        let (dual_preview, dual_nv12) = engine
            .process_preview_and_nv12(
                &header,
                &IspConfig {
                    rotation_cw: 90,
                    is_video_pipeline: true,
                    skip_stats: false,
                    ..Default::default()
                },
                48,
                64,
                &IspConfig {
                    rotation_cw: 0,
                    is_video_pipeline: true,
                    sharpen_strength: 0.24,
                    ..Default::default()
                },
                64,
                48,
            )
            .expect("single-ISP dual-tap must execute cleanly");
        assert_eq!(dual_preview.width, 48);
        assert_eq!(dual_preview.height, 64);
        assert_eq!(dual_preview.rgba8.len(), 48 * 64 * 4);
        assert_eq!(dual_nv12.len(), 64 * 48 * 3 / 2);
        assert!(
            dual_preview.stats.mean_luma > 0.0,
            "dual-tap Pass 1 must populate 3A stats from NV12 pass"
        );
        // Verify non-black RGB pixels came out of BT.709 NV12 -> RGBA8 secondary tap.
        let (chunks, _) = dual_preview.rgba8.as_chunks::<4>();
        let sum_rgb: u64 = chunks
            .iter()
            .map(|p| p[0] as u64 + p[1] as u64 + p[2] as u64)
            .sum();
        assert!(sum_rgb > 0, "dual-tap preview RGBA8 must be non-black");

        // Verify 2x2-block-deduplicated preview_video_fast.wgsl routing & color parity.
        let vid_cfg = IspConfig {
            rotation_cw: 90,
            digital_gain: 1.5,
            is_video_pipeline: true,
            sharpen_strength: 0.24,
            ..Default::default()
        };
        assert!(use_fast_video_preview(&vid_cfg, 1080, 1920));
        assert!(!use_fast_video_preview(
            &IspConfig {
                is_video_pipeline: false,
                ..vid_cfg.clone()
            },
            1080,
            1440
        ));
        let fast_vid = engine
            .run_preview_exact(&header, &vid_cfg, 48, 64, true)
            .expect("preview_video_fast.wgsl must execute cleanly");
        assert_eq!(fast_vid.rgba8.len(), 48 * 64 * 4);
        assert!(
            fast_vid.stats.mean_luma > 0.0,
            "preview_video_fast must populate 3A stats"
        );
        let fast_mean: f64 = fast_vid
            .rgba8
            .as_chunks::<4>()
            .0
            .iter()
            .map(|p| (p[0] as f64 + p[1] as f64 + p[2] as f64) / 3.0)
            .sum::<f64>()
            / (48.0 * 64.0);
        let ref_mean: f64 = video_out
            .rgba8
            .as_chunks::<4>()
            .0
            .iter()
            .map(|p| (p[0] as f64 + p[1] as f64 + p[2] as f64) / 3.0)
            .sum::<f64>()
            / (48.0 * 64.0);
        assert!(
            (fast_mean - ref_mean).abs() < 12.0,
            "preview_video_fast mean ({fast_mean:.1}) must match preview_fast ({ref_mean:.1})"
        );
        assert_eq!(video_preview_dispatch_groups(1080, 1920, 90), (120, 68));
        assert!(!engine.is_raw_dmabuf_active());
        engine.release_imported_raw_buffers();
        assert!(!engine.is_raw_dmabuf_active());
    }
}
