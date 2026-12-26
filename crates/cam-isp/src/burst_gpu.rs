//! Adreno 730 Vulkan Compute Multi-Frame HDR+ & Exposure Fusion Engine (`burst_gpu.rs`).
//!
//! Executes the full 5-stage computational photography pipeline on Vulkan 1.1+ Compute:
//!   1. `burst_pyramid.wgsl`: RAW10 -> exposure-normalized log-green pyramid (`L0..L3`)
//!      and HDR linear RGB -> illumination log-luminance pyramid (`L0..L4`).
//!   2. `burst_align.wgsl`: 4-level coarse-to-fine local tile block matching (`±64px` range,
//!      exposure-invariant zero-mean L1 matching so `-2 EV` brackets align accurately).
//!   3. `burst_merge.wgsl`: Bayer-domain 4th-order Wiener ghost rejection + short-bracket
//!      HDR highlight rescue into a 32-bit float HDR Bayer mosaic (`[0.0 .. 4.0+]`).
//!   4. `hdr_demosaic_rgb.wgsl`: 5x5 Malvar-He-Cutler demosaic + 17x13 Chromatix LSC
//!      + AWB + 3x3 CCM -> packed `RGBA16F` linear HDR RGB + per-pixel stack confidence.
//!   5. `hdr_tone_finish.wgsl`: Anscombe YCoCg 9-tap joint bilateral chroma/luma denoise
//!      + multi-scale (`L2 + L4`) black-anchored Exposure Fusion local tone mapping
//!      + tile-local CAS micro-sharpening + stock Chromatix `gamma15/s_curve_lut`
//!      + OPLUS `sce11` vibrance + 150-deg undistortion + portrait rotation -> `RGBA8`.

use crate::shaders::{
    compile_wgsl_to_spirv, BURST_ALIGN_WGSL, BURST_MERGE_WGSL, BURST_PYRAMID_WGSL,
    HDR_DEMOSAIC_RGB_WGSL, HDR_DENOISE_WGSL, HDR_MERTENS_WGSL, HDR_TONE_FINISH_WGSL,
};
use crate::vulkan::{build_uniforms, preview_dispatch_groups, MappedGpuBuffer, PreviewUniformsGpu};
use crate::{IspConfig, IspError};
use ash::vk;
use cam_core::{BayerOrder, RawFrame};

const UNIFORM_SLOT_STRIDE: u64 = 256;
const UNIFORM_SLOT_COUNT: usize = 32;

#[repr(C)]
#[derive(Clone, Copy)]
struct BurstPyrUniformsGpu {
    mode: u32,
    src_w: u32,
    src_h: u32,
    src_stride: u32,
    dst_w: u32,
    dst_h: u32,
    bayer_order: u32,
    _pad0: u32,
    black_level: f32,
    inv_white_span: f32,
    inv_exp_ratio: f32,
    _pad1: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AlignUniformsGpu {
    plane_w: u32,
    plane_h: u32,
    tiles_x: u32,
    tiles_y: u32,
    tile_size: u32,
    search_rad: i32,
    has_prev: u32,
    sample_step: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MergeUniformsGpu {
    width: u32,
    height: u32,
    stride: u32,
    bayer_order: u32,
    tiles_x: u32,
    tiles_y: u32,
    is_ref: u32,
    is_quad_bayer: u32,
    black_level: f32,
    inv_white_span: f32,
    white_level: f32,
    exp_ratio: f32,
    read_sigma: f32,
    shot_k: f32,
    robust_scale: f32,
    _pad0: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DenoiseUniformsGpu {
    width: u32,
    height: u32,
    step_px: u32,
    _pad0: u32,
    eff_gain: f32,
    luma_nr: f32,
    chroma_nr: f32,
    luma_pass_scale: f32,
    chroma_pass_scale: f32,
    _pad1: f32,
    _pad2: f32,
    _pad3: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MertensUniformsGpu {
    mode: u32,
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    coarse_w: u32,
    coarse_h: u32,
    flags: u32,
    hdr_strength: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}

const _: () = assert!(std::mem::size_of::<BurstPyrUniformsGpu>() == 48);
const _: () = assert!(std::mem::size_of::<AlignUniformsGpu>() == 32);
const _: () = assert!(std::mem::size_of::<MergeUniformsGpu>() == 64);
const _: () = assert!(std::mem::size_of::<DenoiseUniformsGpu>() == 48);
const _: () = assert!(std::mem::size_of::<MertensUniformsGpu>() == 48);

fn bayer_order_u32(b: BayerOrder) -> u32 {
    match b {
        BayerOrder::Rggb => 0,
        BayerOrder::Grbg => 1,
        BayerOrder::Gbrg => 2,
        BayerOrder::Bggr => 3,
    }
}

fn create_compute_pipeline(
    device: &ash::Device,
    cache: vk::PipelineCache,
    wgsl: &str,
    label: &str,
    layout: vk::PipelineLayout,
) -> Result<vk::Pipeline, IspError> {
    let spv = compile_wgsl_to_spirv(wgsl)?;
    let module = unsafe {
        device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&spv), None)
    }
    .map_err(|e| IspError::Shader(format!("{label} vkCreateShaderModule: {e}")))?;
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(c"main");
    let info = [vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(layout)];
    let res = unsafe { device.create_compute_pipelines(cache, &info, None) };
    unsafe { device.destroy_shader_module(module, None) };
    res.map(|v| v[0])
        .map_err(|(_, e)| IspError::VulkanUnavailable(format!("create {label} pipeline: {e}")))
}

fn create_dsl(
    device: &ash::Device,
    storage_count: u32,
) -> Result<vk::DescriptorSetLayout, IspError> {
    let mut bindings = Vec::with_capacity(1 + storage_count as usize);
    bindings.push(
        vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE),
    );
    for i in 1..=storage_count {
        bindings.push(
            vk::DescriptorSetLayoutBinding::default()
                .binding(i)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        );
    }
    let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
    unsafe { device.create_descriptor_set_layout(&info, None) }
        .map_err(|e| IspError::VulkanUnavailable(format!("burst desc_set_layout: {e}")))
}

fn create_pl(
    device: &ash::Device,
    dsl: vk::DescriptorSetLayout,
) -> Result<vk::PipelineLayout, IspError> {
    let layouts = [dsl];
    let info = vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts);
    unsafe { device.create_pipeline_layout(&info, None) }
        .map_err(|e| IspError::VulkanUnavailable(format!("burst pipeline_layout: {e}")))
}

/// Persistent Vulkan Compute pipelines for multi-frame HDR+ burst processing.
///
/// Big intermediate framebuffers (`accum`, `hdr_rgb`, pyramids) are allocated
/// transiently during `execute_burst` and released immediately on return so idle
/// preview/video memory overhead stays zero.
pub(crate) struct GpuBurstHdrEngine {
    // 4-binding layout (1 uniform + 3 storage): pyramid, hdr_demosaic
    dsl_4: vk::DescriptorSetLayout,
    pl_4: vk::PipelineLayout,
    // 5-binding layout (1 uniform + 4 storage): align, merge
    dsl_5: vk::DescriptorSetLayout,
    pl_5: vk::PipelineLayout,
    // 6-binding layout (1 uniform + 5 storage): hdr_tone_finish
    dsl_6: vk::DescriptorSetLayout,
    pl_6: vk::PipelineLayout,

    pyr_pipeline: vk::Pipeline,
    align_pipeline: vk::Pipeline,
    merge_pipeline: vk::Pipeline,
    demosaic_pipeline: vk::Pipeline,
    denoise_pipeline: vk::Pipeline,
    mertens_pipeline: vk::Pipeline,
    finish_pipeline: vk::Pipeline,

    desc_pool: vk::DescriptorPool,
    sets_4: [vk::DescriptorSet; 10],
    sets_5: [vk::DescriptorSet; 8],
    sets_6: [vk::DescriptorSet; 14],
    uniform_ring: MappedGpuBuffer,
    dummy_buf: MappedGpuBuffer,
}

impl GpuBurstHdrEngine {
    pub(crate) fn new(
        device: &ash::Device,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        pipeline_cache: vk::PipelineCache,
    ) -> Result<Self, IspError> {
        let dsl_4 = create_dsl(device, 3)?;
        let pl_4 = create_pl(device, dsl_4)?;
        let dsl_5 = create_dsl(device, 4)?;
        let pl_5 = create_pl(device, dsl_5)?;
        let dsl_6 = create_dsl(device, 5)?;
        let pl_6 = create_pl(device, dsl_6)?;

        let pyr_pipeline = create_compute_pipeline(
            device,
            pipeline_cache,
            BURST_PYRAMID_WGSL,
            "burst_pyramid",
            pl_4,
        )?;
        let align_pipeline = create_compute_pipeline(
            device,
            pipeline_cache,
            BURST_ALIGN_WGSL,
            "burst_align",
            pl_5,
        )?;
        let merge_pipeline = create_compute_pipeline(
            device,
            pipeline_cache,
            BURST_MERGE_WGSL,
            "burst_merge",
            pl_5,
        )?;
        let demosaic_pipeline = create_compute_pipeline(
            device,
            pipeline_cache,
            HDR_DEMOSAIC_RGB_WGSL,
            "hdr_demosaic_rgb",
            pl_4,
        )?;
        let denoise_pipeline = create_compute_pipeline(
            device,
            pipeline_cache,
            HDR_DENOISE_WGSL,
            "hdr_denoise",
            pl_4,
        )?;
        let mertens_pipeline = create_compute_pipeline(
            device,
            pipeline_cache,
            HDR_MERTENS_WGSL,
            "hdr_mertens",
            pl_6,
        )?;
        let finish_pipeline = create_compute_pipeline(
            device,
            pipeline_cache,
            HDR_TONE_FINISH_WGSL,
            "hdr_tone_finish",
            pl_6,
        )?;

        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_BUFFER,
                descriptor_count: 36,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 180,
            },
        ];
        let dp_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(36)
            .pool_sizes(&pool_sizes);
        let desc_pool = unsafe { device.create_descriptor_pool(&dp_info, None) }
            .map_err(|e| IspError::VulkanUnavailable(format!("burst desc_pool: {e}")))?;

        let layouts_4 = [dsl_4; 10];
        let alloc_4 = unsafe {
            device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(desc_pool)
                    .set_layouts(&layouts_4),
            )
        }
        .map_err(|e| IspError::VulkanUnavailable(format!("burst alloc sets_4: {e}")))?;
        let mut sets_4 = [vk::DescriptorSet::null(); 10];
        sets_4.copy_from_slice(&alloc_4);

        let layouts_5 = [dsl_5; 8];
        let alloc_5 = unsafe {
            device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(desc_pool)
                    .set_layouts(&layouts_5),
            )
        }
        .map_err(|e| IspError::VulkanUnavailable(format!("burst alloc sets_5: {e}")))?;
        let mut sets_5 = [vk::DescriptorSet::null(); 8];
        sets_5.copy_from_slice(&alloc_5);

        let layouts_6 = [dsl_6; 14];
        let alloc_6 = unsafe {
            device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(desc_pool)
                    .set_layouts(&layouts_6),
            )
        }
        .map_err(|e| IspError::VulkanUnavailable(format!("burst alloc sets_6: {e}")))?;
        let mut sets_6 = [vk::DescriptorSet::null(); 14];
        sets_6.copy_from_slice(&alloc_6);

        let uniform_ring = MappedGpuBuffer::create(
            device,
            mem_props,
            UNIFORM_SLOT_STRIDE * UNIFORM_SLOT_COUNT as u64,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
        )?;
        let dummy_buf =
            MappedGpuBuffer::create(device, mem_props, 64, vk::BufferUsageFlags::STORAGE_BUFFER)?;

        Ok(Self {
            dsl_4,
            pl_4,
            dsl_5,
            pl_5,
            dsl_6,
            pl_6,
            pyr_pipeline,
            align_pipeline,
            merge_pipeline,
            demosaic_pipeline,
            denoise_pipeline,
            mertens_pipeline,
            finish_pipeline,
            desc_pool,
            sets_4,
            sets_5,
            sets_6,
            uniform_ring,
            dummy_buf,
        })
    }

    pub(crate) fn destroy(&self, device: &ash::Device) {
        unsafe {
            self.uniform_ring.destroy(device);
            self.dummy_buf.destroy(device);
            device.destroy_descriptor_pool(self.desc_pool, None);
            device.destroy_pipeline(self.pyr_pipeline, None);
            device.destroy_pipeline(self.align_pipeline, None);
            device.destroy_pipeline(self.merge_pipeline, None);
            device.destroy_pipeline(self.demosaic_pipeline, None);
            device.destroy_pipeline(self.denoise_pipeline, None);
            device.destroy_pipeline(self.mertens_pipeline, None);
            device.destroy_pipeline(self.finish_pipeline, None);
            device.destroy_pipeline_layout(self.pl_4, None);
            device.destroy_pipeline_layout(self.pl_5, None);
            device.destroy_pipeline_layout(self.pl_6, None);
            device.destroy_descriptor_set_layout(self.dsl_4, None);
            device.destroy_descriptor_set_layout(self.dsl_5, None);
            device.destroy_descriptor_set_layout(self.dsl_6, None);
        }
    }

    fn write_uniform_slot<T: Copy>(&self, slot: usize, val: &T) {
        debug_assert!(slot < UNIFORM_SLOT_COUNT);
        debug_assert!(std::mem::size_of::<T>() <= UNIFORM_SLOT_STRIDE as usize);
        unsafe {
            let dst = self
                .uniform_ring
                .ptr
                .add(slot * UNIFORM_SLOT_STRIDE as usize);
            std::ptr::copy_nonoverlapping(
                (val as *const T).cast::<u8>(),
                dst,
                std::mem::size_of::<T>(),
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn bind_set_4(
        &self,
        device: &ash::Device,
        set: vk::DescriptorSet,
        u_slot: usize,
        u_size: u64,
        s1: vk::Buffer,
        s2: vk::Buffer,
        s3: vk::Buffer,
    ) {
        let u_info = [vk::DescriptorBufferInfo::default()
            .buffer(self.uniform_ring.buffer)
            .offset(u_slot as u64 * UNIFORM_SLOT_STRIDE)
            .range(u_size)];
        let b1 = [vk::DescriptorBufferInfo::default()
            .buffer(s1)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let b2 = [vk::DescriptorBufferInfo::default()
            .buffer(s2)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let b3 = [vk::DescriptorBufferInfo::default()
            .buffer(s3)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(&u_info),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&b1),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&b2),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(3)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&b3),
        ];
        unsafe { device.update_descriptor_sets(&writes, &[]) };
    }

    #[allow(clippy::too_many_arguments)]
    fn bind_set_5(
        &self,
        device: &ash::Device,
        set: vk::DescriptorSet,
        u_slot: usize,
        u_size: u64,
        s1: vk::Buffer,
        s2: vk::Buffer,
        s3: vk::Buffer,
        s4: vk::Buffer,
    ) {
        let u_info = [vk::DescriptorBufferInfo::default()
            .buffer(self.uniform_ring.buffer)
            .offset(u_slot as u64 * UNIFORM_SLOT_STRIDE)
            .range(u_size)];
        let b1 = [vk::DescriptorBufferInfo::default()
            .buffer(s1)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let b2 = [vk::DescriptorBufferInfo::default()
            .buffer(s2)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let b3 = [vk::DescriptorBufferInfo::default()
            .buffer(s3)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let b4 = [vk::DescriptorBufferInfo::default()
            .buffer(s4)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(&u_info),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&b1),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&b2),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(3)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&b3),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(4)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&b4),
        ];
        unsafe { device.update_descriptor_sets(&writes, &[]) };
    }

    #[allow(clippy::too_many_arguments)]
    fn bind_set_6(
        &self,
        device: &ash::Device,
        set: vk::DescriptorSet,
        u_slot: usize,
        u_size: u64,
        s1: vk::Buffer,
        s2: vk::Buffer,
        s3: vk::Buffer,
        s4: vk::Buffer,
        s5: vk::Buffer,
    ) {
        let u_info = [vk::DescriptorBufferInfo::default()
            .buffer(self.uniform_ring.buffer)
            .offset(u_slot as u64 * UNIFORM_SLOT_STRIDE)
            .range(u_size)];
        let b1 = [vk::DescriptorBufferInfo::default()
            .buffer(s1)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let b2 = [vk::DescriptorBufferInfo::default()
            .buffer(s2)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let b3 = [vk::DescriptorBufferInfo::default()
            .buffer(s3)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let b4 = [vk::DescriptorBufferInfo::default()
            .buffer(s4)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let b5 = [vk::DescriptorBufferInfo::default()
            .buffer(s5)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(&u_info),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&b1),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&b2),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(3)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&b3),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(4)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&b4),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(5)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&b5),
        ];
        unsafe { device.update_descriptor_sets(&writes, &[]) };
    }

    fn cmd_compute_barrier(device: &ash::Device, cb: vk::CommandBuffer) {
        let barrier = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
        unsafe {
            device.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &barrier,
                &[],
                &[],
            );
        }
    }

    fn submit_and_wait(
        device: &ash::Device,
        queue: vk::Queue,
        cb: vk::CommandBuffer,
        fence: vk::Fence,
    ) -> Result<(), IspError> {
        unsafe {
            device
                .end_command_buffer(cb)
                .map_err(|e| IspError::VulkanUnavailable(format!("burst end_cb: {e}")))?;
            device
                .reset_fences(&[fence])
                .map_err(|e| IspError::VulkanUnavailable(format!("burst reset_fences: {e}")))?;
            let cbs = [cb];
            let submit = [vk::SubmitInfo::default().command_buffers(&cbs)];
            device
                .queue_submit(queue, &submit, fence)
                .map_err(|e| IspError::VulkanUnavailable(format!("burst queue_submit: {e}")))?;
            device
                .wait_for_fences(&[fence], true, 15_000_000_000)
                .map_err(|e| IspError::VulkanUnavailable(format!("burst wait_fences: {e}")))?;
        }
        Ok(())
    }

    /// Runs full GPU multi-frame HDR+ alignment, Bayer temporal merge, 5x5 Malvar demosaic,
    /// Anscombe joint bilateral chroma/luma denoise, and multi-scale Exposure Fusion on
    /// `frames[0..N]` (with `ref_index` as the sharpest reference frame), returning upright
    /// `dst_w x dst_h` RGBA8 pixels ready for zero-copy `libturbojpeg` encoding.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute_burst(
        &self,
        device: &ash::Device,
        queue: vk::Queue,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        cb: vk::CommandBuffer,
        fence: vk::Fence,
        lsc_buf: vk::Buffer,
        tone_lut_buf: vk::Buffer,
        frames: &[RawFrame],
        ref_index: usize,
        cfg: &IspConfig,
        dst_w: u32,
        dst_h: u32,
        hdr_strength: f32,
    ) -> Result<Vec<u8>, IspError> {
        if frames.is_empty() {
            return Err(IspError::VulkanUnavailable(
                "empty burst frame slice".into(),
            ));
        }
        let ref_idx = ref_index.min(frames.len() - 1);
        let ref_frame = &frames[ref_idx];
        let w = ref_frame.width;
        let h = ref_frame.height;
        let raw_bytes = ref_frame.data.len().max(ref_frame.stride * h as usize) as u64;

        // Pyramid dimensions (L0..L5) in Bayer-cell / half-res coordinates.
        let l0 = ((w / 2).max(1), (h / 2).max(1));
        let l1 = ((l0.0 / 2).max(1), (l0.1 / 2).max(1));
        let l2 = ((l1.0 / 2).max(1), (l1.1 / 2).max(1));
        let l3 = ((l2.0 / 2).max(1), (l2.1 / 2).max(1));
        let l4 = ((l3.0 / 2).max(1), (l3.1 / 2).max(1));
        let l5 = ((l4.0 / 2).max(1), (l4.1 / 2).max(1));
        let mertens_dims = [l0, l1, l2, l3, l4, l5];
        let tiles_x = l0.0.div_ceil(16).max(1);
        let tiles_y = l0.1.div_ceil(16).max(1);
        let tile_count = (tiles_x as u64) * (tiles_y as u64);

        let mk_ssbo = |bytes: u64| {
            MappedGpuBuffer::create(
                device,
                mem_props,
                bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER,
            )
        };

        // Transient GPU workspace (destroyed cleanly before returning -> 0 idle VRAM).
        let mut transient: Vec<MappedGpuBuffer> = Vec::with_capacity(32);
        let ref_raw_buf = mk_ssbo(raw_bytes)?;
        let alt_raw_buf = mk_ssbo(raw_bytes)?;
        let accum_buf = mk_ssbo((w as u64) * (h as u64) * 8)?; // vec2<f32>
        let hdr_bytes = (((w as u64) * (h as u64) * 8 + 15) & !15).max(64);
        let hdr_rgb_buf = mk_ssbo(hdr_bytes)?; // vec2<u32> (f16x4)
        let hdr_tmp_buf = mk_ssbo(hdr_bytes)?; // vec2<u32> (f16x4 ping-pong)
        let out_rgba_buf = mk_ssbo((dst_w as u64) * (dst_h as u64) * 4)?;
        let shift_a = mk_ssbo(tile_count * 16)?; // vec4<i32>
        let shift_b = mk_ssbo(tile_count * 16)?;

        let ref_l0 = mk_ssbo((((l0.0 as u64) * (l0.1 as u64) * 4 + 15) & !15).max(64))?;
        let ref_l1 = mk_ssbo((l1.0 as u64) * (l1.1 as u64) * 4)?;
        let ref_l2 = mk_ssbo((l2.0 as u64) * (l2.1 as u64) * 4)?;
        let ref_l3 = mk_ssbo((l3.0 as u64) * (l3.1 as u64) * 4)?;

        let alt_l0 = mk_ssbo((l0.0 as u64) * (l0.1 as u64) * 4)?;
        let alt_l1 = mk_ssbo((l1.0 as u64) * (l1.1 as u64) * 4)?;
        let alt_l2 = mk_ssbo((l2.0 as u64) * (l2.1 as u64) * 4)?;
        let alt_l3 = mk_ssbo((l3.0 as u64) * (l3.1 as u64) * 4)?;

        // 6-level Mertens Laplacian exposure & weight pyramids (L0..L5) + ping-pong fused planes.
        let mut mert_exp = Vec::with_capacity(6);
        let mut mert_wgt = Vec::with_capacity(6);
        for &(dw, dh) in &mertens_dims {
            let v4_bytes = ((dw as u64) * (dh as u64) * 16).max(64);
            mert_exp.push(mk_ssbo(v4_bytes)?);
            mert_wgt.push(mk_ssbo(v4_bytes)?);
        }
        let fused_bytes = (((l0.0 as u64) * (l0.1 as u64) * 4 + 15) & !15).max(64);
        let fused_a = mk_ssbo(fused_bytes)?;
        let fused_b = mk_ssbo(fused_bytes)?;

        let run_result = (|| -> Result<Vec<u8>, IspError> {
            // Upload reference RAW10 once.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    ref_frame.data.as_ptr(),
                    ref_raw_buf.ptr,
                    ref_frame.data.len().min(ref_raw_buf.size as usize),
                );
            }

            let black = ref_frame.black_level as f32;
            let white = ref_frame.white_level as f32;
            let inv_span = 1.0 / (white - black).max(1.0);
            let bayer = bayer_order_u32(ref_frame.bayer);
            let ref_exp_prod =
                (ref_frame.exposure_us.max(1) as f32) * ref_frame.analogue_gain.max(1.0);
            let iso_gain = ref_frame.analogue_gain.max(1.0);

            // Physical IMX766/S5KJN1 shot + read noise model scaled by sensor gain.
            let read_sigma = (0.0065 * iso_gain).clamp(0.005, 0.11);
            let shot_k = (0.0024 * iso_gain).clamp(0.002, 0.080);

            // --- Submission 1: Build reference pyramid (L0..L3) + initialize accum from ref ---
            let pyr_ref_u = [
                BurstPyrUniformsGpu {
                    mode: 0,
                    src_w: w,
                    src_h: h,
                    src_stride: ref_frame.stride as u32,
                    dst_w: l0.0,
                    dst_h: l0.1,
                    bayer_order: bayer,
                    _pad0: 0,
                    black_level: black,
                    inv_white_span: inv_span,
                    inv_exp_ratio: 1.0,
                    _pad1: 0.0,
                },
                BurstPyrUniformsGpu {
                    mode: 1,
                    src_w: l0.0,
                    src_h: l0.1,
                    src_stride: 0,
                    dst_w: l1.0,
                    dst_h: l1.1,
                    bayer_order: bayer,
                    _pad0: 0,
                    black_level: 0.0,
                    inv_white_span: 1.0,
                    inv_exp_ratio: 1.0,
                    _pad1: 0.0,
                },
                BurstPyrUniformsGpu {
                    mode: 1,
                    src_w: l1.0,
                    src_h: l1.1,
                    src_stride: 0,
                    dst_w: l2.0,
                    dst_h: l2.1,
                    bayer_order: bayer,
                    _pad0: 0,
                    black_level: 0.0,
                    inv_white_span: 1.0,
                    inv_exp_ratio: 1.0,
                    _pad1: 0.0,
                },
                BurstPyrUniformsGpu {
                    mode: 1,
                    src_w: l2.0,
                    src_h: l2.1,
                    src_stride: 0,
                    dst_w: l3.0,
                    dst_h: l3.1,
                    bayer_order: bayer,
                    _pad0: 0,
                    black_level: 0.0,
                    inv_white_span: 1.0,
                    inv_exp_ratio: 1.0,
                    _pad1: 0.0,
                },
            ];
            for (i, u) in pyr_ref_u.iter().enumerate() {
                self.write_uniform_slot(i, u);
            }
            let pyr_sz = std::mem::size_of::<BurstPyrUniformsGpu>() as u64;
            self.bind_set_4(
                device,
                self.sets_4[0],
                0,
                pyr_sz,
                ref_raw_buf.buffer,
                self.dummy_buf.buffer,
                ref_l0.buffer,
            );
            self.bind_set_4(
                device,
                self.sets_4[1],
                1,
                pyr_sz,
                self.dummy_buf.buffer,
                ref_l0.buffer,
                ref_l1.buffer,
            );
            self.bind_set_4(
                device,
                self.sets_4[2],
                2,
                pyr_sz,
                self.dummy_buf.buffer,
                ref_l1.buffer,
                ref_l2.buffer,
            );
            self.bind_set_4(
                device,
                self.sets_4[3],
                3,
                pyr_sz,
                self.dummy_buf.buffer,
                ref_l2.buffer,
                ref_l3.buffer,
            );

            let ref_merge_u = MergeUniformsGpu {
                width: w,
                height: h,
                stride: ref_frame.stride as u32,
                bayer_order: bayer,
                tiles_x,
                tiles_y,
                is_ref: 1,
                is_quad_bayer: u32::from(cfg.is_quad_bayer),
                black_level: black,
                inv_white_span: inv_span,
                white_level: white,
                exp_ratio: 1.0,
                read_sigma,
                shot_k,
                robust_scale: 3.10,
                _pad0: 0.0,
            };
            self.write_uniform_slot(4, &ref_merge_u);
            self.bind_set_5(
                device,
                self.sets_5[0],
                4,
                std::mem::size_of::<MergeUniformsGpu>() as u64,
                ref_raw_buf.buffer,
                ref_raw_buf.buffer,
                shift_a.buffer,
                accum_buf.buffer,
            );

            unsafe {
                device
                    .reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())
                    .map_err(|e| IspError::VulkanUnavailable(format!("burst reset_cb: {e}")))?;
                device
                    .begin_command_buffer(
                        cb,
                        &vk::CommandBufferBeginInfo::default()
                            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                    )
                    .map_err(|e| IspError::VulkanUnavailable(format!("burst begin_cb: {e}")))?;

                let ref_dims = [l0, l1, l2, l3];
                device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pyr_pipeline);
                for (i, &(dw, dh)) in ref_dims.iter().enumerate() {
                    if i > 0 {
                        Self::cmd_compute_barrier(device, cb);
                    }
                    device.cmd_bind_descriptor_sets(
                        cb,
                        vk::PipelineBindPoint::COMPUTE,
                        self.pl_4,
                        0,
                        &[self.sets_4[i]],
                        &[],
                    );
                    device.cmd_dispatch(cb, dw.div_ceil(16), dh.div_ceil(16), 1);
                }

                // Initialize accum_buf from reference frame in parallel.
                device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.merge_pipeline);
                device.cmd_bind_descriptor_sets(
                    cb,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pl_5,
                    0,
                    &[self.sets_5[0]],
                    &[],
                );
                device.cmd_dispatch(cb, w.div_ceil(16), h.div_ceil(16), 1);
            }
            Self::submit_and_wait(device, queue, cb, fence)?;

            // --- Submissions 2..N: For each alternate frame, pyramid -> 4-level align -> Bayer Wiener merge ---
            let align_sz = std::mem::size_of::<AlignUniformsGpu>() as u64;
            let merge_sz = std::mem::size_of::<MergeUniformsGpu>() as u64;

            for (fi, alt) in frames.iter().enumerate() {
                if fi == ref_idx || alt.width != w || alt.height != h {
                    continue;
                }
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        alt.data.as_ptr(),
                        alt_raw_buf.ptr,
                        alt.data.len().min(alt_raw_buf.size as usize),
                    );
                }
                let alt_exp_prod = (alt.exposure_us.max(1) as f32) * alt.analogue_gain.max(1.0);
                let exp_ratio = (alt_exp_prod / ref_exp_prod.max(1.0)).clamp(0.05, 4.0);
                let inv_exp_ratio = 1.0 / exp_ratio;

                let alt_inv_span = 1.0 / (alt.white_level as f32 - alt.black_level as f32).max(1.0);
                let pyr_alt_u = [
                    BurstPyrUniformsGpu {
                        mode: 0,
                        src_w: w,
                        src_h: h,
                        src_stride: alt.stride as u32,
                        dst_w: l0.0,
                        dst_h: l0.1,
                        bayer_order: bayer,
                        _pad0: 0,
                        black_level: alt.black_level as f32,
                        inv_white_span: alt_inv_span,
                        inv_exp_ratio,
                        _pad1: 0.0,
                    },
                    BurstPyrUniformsGpu {
                        mode: 1,
                        src_w: l0.0,
                        src_h: l0.1,
                        src_stride: 0,
                        dst_w: l1.0,
                        dst_h: l1.1,
                        bayer_order: bayer,
                        _pad0: 0,
                        black_level: 0.0,
                        inv_white_span: 1.0,
                        inv_exp_ratio: 1.0,
                        _pad1: 0.0,
                    },
                    BurstPyrUniformsGpu {
                        mode: 1,
                        src_w: l1.0,
                        src_h: l1.1,
                        src_stride: 0,
                        dst_w: l2.0,
                        dst_h: l2.1,
                        bayer_order: bayer,
                        _pad0: 0,
                        black_level: 0.0,
                        inv_white_span: 1.0,
                        inv_exp_ratio: 1.0,
                        _pad1: 0.0,
                    },
                    BurstPyrUniformsGpu {
                        mode: 1,
                        src_w: l2.0,
                        src_h: l2.1,
                        src_stride: 0,
                        dst_w: l3.0,
                        dst_h: l3.1,
                        bayer_order: bayer,
                        _pad0: 0,
                        black_level: 0.0,
                        inv_white_span: 1.0,
                        inv_exp_ratio: 1.0,
                        _pad1: 0.0,
                    },
                ];
                for (i, u) in pyr_alt_u.iter().enumerate() {
                    self.write_uniform_slot(i, u);
                }
                self.bind_set_4(
                    device,
                    self.sets_4[0],
                    0,
                    pyr_sz,
                    alt_raw_buf.buffer,
                    self.dummy_buf.buffer,
                    alt_l0.buffer,
                );
                self.bind_set_4(
                    device,
                    self.sets_4[1],
                    1,
                    pyr_sz,
                    self.dummy_buf.buffer,
                    alt_l0.buffer,
                    alt_l1.buffer,
                );
                self.bind_set_4(
                    device,
                    self.sets_4[2],
                    2,
                    pyr_sz,
                    self.dummy_buf.buffer,
                    alt_l1.buffer,
                    alt_l2.buffer,
                );
                self.bind_set_4(
                    device,
                    self.sets_4[3],
                    3,
                    pyr_sz,
                    self.dummy_buf.buffer,
                    alt_l2.buffer,
                    alt_l3.buffer,
                );

                // 4-level hierarchical tile alignment: L3 -> L2 -> L1 -> L0 (ping-pong shift_a <-> shift_b).
                let align_levels = [
                    (
                        l3,
                        2u32,
                        4i32,
                        0u32,
                        1u32,
                        ref_l3.buffer,
                        alt_l3.buffer,
                        shift_b.buffer,
                        shift_a.buffer,
                    ),
                    (
                        l2,
                        4u32,
                        2i32,
                        1u32,
                        1u32,
                        ref_l2.buffer,
                        alt_l2.buffer,
                        shift_a.buffer,
                        shift_b.buffer,
                    ),
                    (
                        l1,
                        8u32,
                        2i32,
                        1u32,
                        2u32,
                        ref_l1.buffer,
                        alt_l1.buffer,
                        shift_b.buffer,
                        shift_a.buffer,
                    ),
                    (
                        l0,
                        16u32,
                        2i32,
                        1u32,
                        2u32,
                        ref_l0.buffer,
                        alt_l0.buffer,
                        shift_a.buffer,
                        shift_b.buffer,
                    ),
                ];
                for (k, &(dim, tsz, rad, has_prev, step, rbuf, abuf, prev_s, out_s)) in
                    align_levels.iter().enumerate()
                {
                    let au = AlignUniformsGpu {
                        plane_w: dim.0,
                        plane_h: dim.1,
                        tiles_x,
                        tiles_y,
                        tile_size: tsz,
                        search_rad: rad,
                        has_prev,
                        sample_step: step,
                    };
                    self.write_uniform_slot(4 + k, &au);
                    self.bind_set_5(
                        device,
                        self.sets_5[k],
                        4 + k,
                        align_sz,
                        rbuf,
                        abuf,
                        prev_s,
                        out_s,
                    );
                }

                // Final aligned shift vector lands in `shift_b`.
                let alt_merge_u = MergeUniformsGpu {
                    width: w,
                    height: h,
                    stride: alt.stride as u32,
                    bayer_order: bayer,
                    tiles_x,
                    tiles_y,
                    is_ref: 0,
                    is_quad_bayer: u32::from(cfg.is_quad_bayer),
                    black_level: alt.black_level as f32,
                    inv_white_span: alt_inv_span,
                    white_level: alt.white_level as f32,
                    exp_ratio,
                    read_sigma,
                    shot_k,
                    robust_scale: 3.10,
                    _pad0: 0.0,
                };
                self.write_uniform_slot(8, &alt_merge_u);
                self.bind_set_5(
                    device,
                    self.sets_5[4],
                    8,
                    merge_sz,
                    alt_raw_buf.buffer,
                    ref_raw_buf.buffer,
                    shift_b.buffer,
                    accum_buf.buffer,
                );

                unsafe {
                    device
                        .reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())
                        .map_err(|e| {
                            IspError::VulkanUnavailable(format!("burst alt reset_cb: {e}"))
                        })?;
                    device
                        .begin_command_buffer(
                            cb,
                            &vk::CommandBufferBeginInfo::default()
                                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                        )
                        .map_err(|e| {
                            IspError::VulkanUnavailable(format!("burst alt begin_cb: {e}"))
                        })?;

                    let alt_dims = [l0, l1, l2, l3];
                    device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pyr_pipeline);
                    for (i, &(dw, dh)) in alt_dims.iter().enumerate() {
                        if i > 0 {
                            Self::cmd_compute_barrier(device, cb);
                        }
                        device.cmd_bind_descriptor_sets(
                            cb,
                            vk::PipelineBindPoint::COMPUTE,
                            self.pl_4,
                            0,
                            &[self.sets_4[i]],
                            &[],
                        );
                        device.cmd_dispatch(cb, dw.div_ceil(16), dh.div_ceil(16), 1);
                    }

                    device.cmd_bind_pipeline(
                        cb,
                        vk::PipelineBindPoint::COMPUTE,
                        self.align_pipeline,
                    );
                    for set in &self.sets_5[..4] {
                        Self::cmd_compute_barrier(device, cb);
                        device.cmd_bind_descriptor_sets(
                            cb,
                            vk::PipelineBindPoint::COMPUTE,
                            self.pl_5,
                            0,
                            &[*set],
                            &[],
                        );
                        device.cmd_dispatch(cb, tiles_x.div_ceil(8), tiles_y.div_ceil(8), 1);
                    }

                    Self::cmd_compute_barrier(device, cb);
                    device.cmd_bind_pipeline(
                        cb,
                        vk::PipelineBindPoint::COMPUTE,
                        self.merge_pipeline,
                    );
                    device.cmd_bind_descriptor_sets(
                        cb,
                        vk::PipelineBindPoint::COMPUTE,
                        self.pl_5,
                        0,
                        &[self.sets_5[4]],
                        &[],
                    );
                    device.cmd_dispatch(cb, w.div_ceil(16), h.div_ceil(16), 1);
                }
                Self::submit_and_wait(device, queue, cb, fence)?;
            }

            // --- Final Submission: 5x5 Malvar+BPC HDR Demosaic -> 3-Pass À-Trous YCoCg Denoise ->
            //     6-Level Laplacian Pyramid Mertens Exposure Fusion -> Stock Color Finish ---
            let mut still_cfg = cfg.clone();
            still_cfg.is_video_pipeline = false;
            still_cfg.skip_stats = true;
            still_cfg.emit_nv12 = false;
            let eff_gain = (iso_gain * still_cfg.digital_gain.max(1.0)).clamp(1.0, 512.0);
            let is_master_flag = if still_cfg.photo_style == cam_core::PhotoStyle::ProMaster {
                2u32
            } else {
                0u32
            };
            let demosaic_u = build_uniforms(ref_frame, &still_cfg, dst_w, dst_h);
            let mut finish_u = demosaic_u;
            // Both `pyr_mid` (fused L0) and `pyr_coarse` (base L0) live at L0 (`W/2 x H/2`).
            finish_u.ccm_row0[3] = l0.0 as f32;
            finish_u.ccm_row1[3] = l0.1 as f32;
            finish_u.ccm_row2[3] = l0.0 as f32;
            finish_u.nv12_layout = [l0.1, frames.len() as u32, dst_w, 0];
            finish_u.tuning_params = [
                hdr_strength.clamp(0.0, 1.0),
                cfg.luma_nr_strength.clamp(0.0, 1.0),
                cfg.chroma_nr_strength.clamp(0.0, 1.0),
                eff_gain,
            ];

            let prev_u_sz = std::mem::size_of::<PreviewUniformsGpu>() as u64;
            let dn_u_sz = std::mem::size_of::<DenoiseUniformsGpu>() as u64;
            let mert_u_sz = std::mem::size_of::<MertensUniformsGpu>() as u64;
            self.write_uniform_slot(0, &demosaic_u);
            self.bind_set_4(
                device,
                self.sets_4[0],
                0,
                prev_u_sz,
                accum_buf.buffer,
                lsc_buf,
                hdr_rgb_buf.buffer,
            );

            // 3-pass À-Trous edge-preserving Anscombe YCoCg wavelet denoise (step = 1, 2, 4).
            // Pass 1 cleans fine 1px shot grain; Pass 2 gently tapers medium grain only at high ISO;
            // Pass 3 (step = 4, 17x17 receptive field) is strictly chroma-only (`luma_ps = 0.0`)
            // so wide purple/green shadow blotches disappear with zero watercolor luma smear.
            let pass2_luma = if eff_gain >= 12.0 { 0.40f32 } else { 0.15f32 };
            let dn_passes = [
                (
                    1u32,
                    0.85f32,
                    1.05f32,
                    hdr_rgb_buf.buffer,
                    hdr_tmp_buf.buffer,
                ),
                (
                    2u32,
                    pass2_luma,
                    1.35f32,
                    hdr_tmp_buf.buffer,
                    hdr_rgb_buf.buffer,
                ),
                (
                    4u32,
                    0.00f32,
                    1.75f32,
                    hdr_rgb_buf.buffer,
                    hdr_tmp_buf.buffer,
                ),
            ];
            for (pi, &(step_px, luma_ps, chroma_ps, src_b, dst_b)) in dn_passes.iter().enumerate() {
                let dn_u = DenoiseUniformsGpu {
                    width: w,
                    height: h,
                    step_px,
                    _pad0: 0,
                    eff_gain,
                    luma_nr: cfg.luma_nr_strength.clamp(0.0, 1.0),
                    chroma_nr: cfg.chroma_nr_strength.clamp(0.0, 1.0),
                    luma_pass_scale: luma_ps,
                    chroma_pass_scale: chroma_ps,
                    _pad1: 0.0,
                    _pad2: 0.0,
                    _pad3: 0.0,
                };
                self.write_uniform_slot(1 + pi, &dn_u);
                self.bind_set_4(
                    device,
                    self.sets_4[1 + pi],
                    1 + pi,
                    dn_u_sz,
                    src_b,
                    self.dummy_buf.buffer,
                    dst_b,
                );
            }

            // 6-level Mertens Exposure Fusion:
            //   sets_6[0]      = mode 0 build_l0 (hdr_tmp_buf -> mert_exp[0], mert_wgt[0], ref_l0)
            //   sets_6[1..6]   = mode 1 downsample L0->L1..L4->L5
            //   sets_6[6..12]  = mode 2 Laplacian collapse L5->L4->...->L0 (final output in fused_a)
            //   sets_6[12]     = hdr_tone_finish
            let build_u = MertensUniformsGpu {
                mode: 0,
                src_w: w,
                src_h: h,
                dst_w: l0.0,
                dst_h: l0.1,
                coarse_w: 0,
                coarse_h: 0,
                flags: is_master_flag,
                hdr_strength: hdr_strength.clamp(0.0, 1.0),
                _pad0: 0.0,
                _pad1: 0.0,
                _pad2: 0.0,
            };
            self.write_uniform_slot(4, &build_u);
            self.bind_set_6(
                device,
                self.sets_6[0],
                4,
                mert_u_sz,
                hdr_tmp_buf.buffer,
                self.dummy_buf.buffer,
                mert_exp[0].buffer,
                mert_wgt[0].buffer,
                ref_l0.buffer,
            );

            for lvl in 0..5usize {
                let (sw, sh) = mertens_dims[lvl];
                let (dw, dh) = mertens_dims[lvl + 1];
                let ds_u = MertensUniformsGpu {
                    mode: 1,
                    src_w: sw,
                    src_h: sh,
                    dst_w: dw,
                    dst_h: dh,
                    coarse_w: 0,
                    coarse_h: 0,
                    flags: 0,
                    hdr_strength: 0.0,
                    _pad0: 0.0,
                    _pad1: 0.0,
                    _pad2: 0.0,
                };
                self.write_uniform_slot(5 + lvl, &ds_u);
                self.bind_set_6(
                    device,
                    self.sets_6[1 + lvl],
                    5 + lvl,
                    mert_u_sz,
                    mert_exp[lvl].buffer,
                    mert_wgt[lvl].buffer,
                    mert_exp[lvl + 1].buffer,
                    mert_wgt[lvl + 1].buffer,
                    self.dummy_buf.buffer,
                );
            }

            // Bottom-up Laplacian collapse: L5(odd)->fused_b, L4(even)->fused_a, ..., L0(even)->fused_a.
            for step in 0..6usize {
                let lvl = 5 - step;
                let (dw, dh) = mertens_dims[lvl];
                let (cw, ch) = if lvl == 5 {
                    (0, 0)
                } else {
                    mertens_dims[lvl + 1]
                };
                let col_u = MertensUniformsGpu {
                    mode: 2,
                    src_w: dw,
                    src_h: dh,
                    dst_w: dw,
                    dst_h: dh,
                    coarse_w: cw,
                    coarse_h: ch,
                    flags: if lvl == 5 { 1 } else { 0 },
                    hdr_strength: hdr_strength.clamp(0.0, 1.0),
                    _pad0: 0.0,
                    _pad1: 0.0,
                    _pad2: 0.0,
                };
                let (exp_c_buf, fused_src_buf, fused_dst_buf) = if lvl == 5 {
                    (self.dummy_buf.buffer, self.dummy_buf.buffer, fused_b.buffer)
                } else if lvl % 2 == 0 {
                    (mert_exp[lvl + 1].buffer, fused_b.buffer, fused_a.buffer)
                } else {
                    (mert_exp[lvl + 1].buffer, fused_a.buffer, fused_b.buffer)
                };
                self.write_uniform_slot(10 + step, &col_u);
                self.bind_set_6(
                    device,
                    self.sets_6[6 + step],
                    10 + step,
                    mert_u_sz,
                    mert_exp[lvl].buffer,
                    mert_wgt[lvl].buffer,
                    exp_c_buf,
                    fused_src_buf,
                    fused_dst_buf,
                );
            }

            self.write_uniform_slot(16, &finish_u);
            self.bind_set_6(
                device,
                self.sets_6[12],
                16,
                prev_u_sz,
                hdr_tmp_buf.buffer,
                fused_a.buffer,
                ref_l0.buffer,
                tone_lut_buf,
                out_rgba_buf.buffer,
            );

            let (fgx, fgy) = preview_dispatch_groups(dst_w, dst_h, still_cfg.rotation_cw);
            unsafe {
                device
                    .reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())
                    .map_err(|e| IspError::VulkanUnavailable(format!("burst fin reset_cb: {e}")))?;
                device
                    .begin_command_buffer(
                        cb,
                        &vk::CommandBufferBeginInfo::default()
                            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                    )
                    .map_err(|e| IspError::VulkanUnavailable(format!("burst fin begin_cb: {e}")))?;

                // 1. 5x5 Malvar + BPC HDR Demosaic -> hdr_rgb_buf
                device.cmd_bind_pipeline(
                    cb,
                    vk::PipelineBindPoint::COMPUTE,
                    self.demosaic_pipeline,
                );
                device.cmd_bind_descriptor_sets(
                    cb,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pl_4,
                    0,
                    &[self.sets_4[0]],
                    &[],
                );
                device.cmd_dispatch(cb, w.div_ceil(16), h.div_ceil(16), 1);

                // 2. 3-pass À-Trous multi-scale Anscombe YCoCg wavelet denoise -> hdr_tmp_buf
                device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.denoise_pipeline);
                for pi in 0..3 {
                    Self::cmd_compute_barrier(device, cb);
                    device.cmd_bind_descriptor_sets(
                        cb,
                        vk::PipelineBindPoint::COMPUTE,
                        self.pl_4,
                        0,
                        &[self.sets_4[1 + pi]],
                        &[],
                    );
                    device.cmd_dispatch(cb, w.div_ceil(16), h.div_ceil(16), 1);
                }

                // 3. 6-Level Laplacian Pyramid Mertens Exposure Fusion (build L0 + down L1..L5 + collapse L5..L0)
                device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.mertens_pipeline);
                Self::cmd_compute_barrier(device, cb);
                device.cmd_bind_descriptor_sets(
                    cb,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pl_6,
                    0,
                    &[self.sets_6[0]],
                    &[],
                );
                device.cmd_dispatch(cb, l0.0.div_ceil(16), l0.1.div_ceil(16), 1);

                for lvl in 0..5usize {
                    let (dw, dh) = mertens_dims[lvl + 1];
                    Self::cmd_compute_barrier(device, cb);
                    device.cmd_bind_descriptor_sets(
                        cb,
                        vk::PipelineBindPoint::COMPUTE,
                        self.pl_6,
                        0,
                        &[self.sets_6[1 + lvl]],
                        &[],
                    );
                    device.cmd_dispatch(cb, dw.div_ceil(16), dh.div_ceil(16), 1);
                }

                for step in 0..6usize {
                    let (dw, dh) = mertens_dims[5 - step];
                    Self::cmd_compute_barrier(device, cb);
                    device.cmd_bind_descriptor_sets(
                        cb,
                        vk::PipelineBindPoint::COMPUTE,
                        self.pl_6,
                        0,
                        &[self.sets_6[6 + step]],
                        &[],
                    );
                    device.cmd_dispatch(cb, dw.div_ceil(16), dh.div_ceil(16), 1);
                }

                // 4. Full-res Mertens detail transfer + gain-adaptive CAS + Stock tone + rotate -> RGBA8
                Self::cmd_compute_barrier(device, cb);
                device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.finish_pipeline);
                device.cmd_bind_descriptor_sets(
                    cb,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pl_6,
                    0,
                    &[self.sets_6[12]],
                    &[],
                );
                device.cmd_dispatch(cb, fgx, fgy, 1);
            }
            Self::submit_and_wait(device, queue, cb, fence)?;

            let out_bytes = (dst_w as usize) * (dst_h as usize) * 4;
            let mut rgba8 = vec![0u8; out_bytes];
            unsafe {
                std::ptr::copy_nonoverlapping(out_rgba_buf.ptr, rgba8.as_mut_ptr(), out_bytes);
            }
            Ok(rgba8)
        })();

        // Always release transient burst buffers cleanly (zero idle memory overhead).
        transient.extend([
            ref_raw_buf,
            alt_raw_buf,
            accum_buf,
            hdr_rgb_buf,
            hdr_tmp_buf,
            out_rgba_buf,
            shift_a,
            shift_b,
            ref_l0,
            ref_l1,
            ref_l2,
            ref_l3,
            alt_l0,
            alt_l1,
            alt_l2,
            alt_l3,
            fused_a,
            fused_b,
        ]);
        transient.extend(mert_exp);
        transient.extend(mert_wgt);
        for buf in &transient {
            buf.destroy(device);
        }

        run_result
    }
}
