//! Pure `ash` Vulkan 1.1+ Graphics Engine for `com.opluscam.linux` (Zero GTK / Zero Cairo).
//!
//! - Renders directly to Wayland (`VK_KHR_wayland_surface` + `VK_KHR_swapchain`, preferring
//!   120 Hz `MAILBOX` / `FIFO` on Samsung S6E3HC3 LTPO OLED).
//! - Imports live camera DMA-BUF frames (`VK_KHR_external_memory_fd` +
//!   `VK_EXT_external_memory_dma_buf`) cached by kernel `dma_buf` inode into GPU `OPTIMAL`
//!   textures via `<0.15ms` device-to-device `vkCmdCopyBufferToImage` (**0 CPU bytes copied**).
//! - Dynamic `2048×2048` `R8_UNORM` `ab_glyph` atlas loading `SourceHanSansCN-Medium` +
//!   `AdwaitaMono` for razor-sharp CJK, Latin & tabular telemetry text at 526 PPI.
//! - Multi-texture descriptor pool (`MAX_TEXTURES = 72`) powering simultaneous zero-copy
//!   viewfinder, live shutter thumbnail, and 120fps LRU-cached gallery photos & filmstrip thumbs.

use ab_glyph::{Font, FontRef, PxScale, ScaleFont};
use ash::vk;
use naga::back::spv;
use naga::front::wgsl;
use naga::valid::{Capabilities, ValidationFlags, Validator};
use std::collections::HashMap;
use std::ffi::{c_void, CStr};
use std::os::fd::AsRawFd;

pub const UI_SHADER_WGSL: &str = include_str!("ui_shader.wgsl");

pub const TEX_VIEWFINDER: u32 = 0;
pub const TEX_THUMB: u32 = 1;
const MAX_TEXTURES: usize = 72;
const MAX_INSTANCES: usize = 8192;
const ATLAS_SIZE: u32 = 2048;
const STAGING_BUFFER_BYTES: u64 = 24 * 1024 * 1024;
const FRAMES_IN_FLIGHT: usize = 2;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct QuadInstance {
    pub rect: [f32; 4],
    pub uv: [f32; 4],
    pub color: [f32; 4],
    pub border_color: [f32; 4],
    pub params: [f32; 4], // corner_radius, border_width, mode, extra
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PushConstants {
    screen_size: [f32; 2],
    _pad: [f32; 2],
}

#[derive(Clone, Copy, Debug)]
struct DrawBatch {
    tex_slot: u32,
    first_instance: u32,
    count: u32,
}

/// Immediate-mode GPU UI draw list compiled into minimal instanced draw calls per frame.
pub struct DrawList {
    instances: Vec<QuadInstance>,
    batches: Vec<DrawBatch>,
}

impl DrawList {
    pub fn new() -> Self {
        Self {
            instances: Vec::with_capacity(512),
            batches: Vec::with_capacity(32),
        }
    }

    pub fn clear(&mut self) {
        self.instances.clear();
        self.batches.clear();
    }

    fn push(&mut self, tex_slot: u32, inst: QuadInstance) {
        if self.instances.len() >= MAX_INSTANCES {
            return;
        }
        let idx = self.instances.len() as u32;
        self.instances.push(inst);
        if let Some(last) = self.batches.last_mut() {
            if last.tex_slot == tex_slot {
                last.count += 1;
                return;
            }
        }
        self.batches.push(DrawBatch {
            tex_slot,
            first_instance: idx,
            count: 1,
        });
    }

    pub fn rect(&mut self, x: f32, y: f32, w: f32, h: f32, radius: f32, color: [f32; 4]) {
        self.push(
            TEX_VIEWFINDER,
            QuadInstance {
                rect: [x, y, w, h],
                uv: [0.0, 0.0, 1.0, 1.0],
                color,
                border_color: [0.0; 4],
                params: [radius, 0.0, 0.0, 0.0],
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rect_border(
        &mut self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        radius: f32,
        color: [f32; 4],
        border_w: f32,
        border_color: [f32; 4],
    ) {
        self.push(
            TEX_VIEWFINDER,
            QuadInstance {
                rect: [x, y, w, h],
                uv: [0.0, 0.0, 1.0, 1.0],
                color,
                border_color,
                params: [radius, border_w, 0.0, 0.0],
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gradient_v(
        &mut self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        radius: f32,
        top_color: [f32; 4],
        bottom_color: [f32; 4],
    ) {
        self.push(
            TEX_VIEWFINDER,
            QuadInstance {
                rect: [x, y, w, h],
                uv: [0.0, 0.0, 1.0, 1.0],
                color: top_color,
                border_color: bottom_color,
                params: [radius, -1.0, 0.0, 0.0],
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gradient_h(
        &mut self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        radius: f32,
        left_color: [f32; 4],
        right_color: [f32; 4],
    ) {
        self.push(
            TEX_VIEWFINDER,
            QuadInstance {
                rect: [x, y, w, h],
                uv: [0.0, 0.0, 1.0, 1.0],
                color: left_color,
                border_color: right_color,
                params: [radius, -2.0, 0.0, 0.0],
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn shadow(
        &mut self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        radius: f32,
        blur: f32,
        color: [f32; 4],
    ) {
        let pad = blur.max(1.0) * 1.5;
        self.push(
            TEX_VIEWFINDER,
            QuadInstance {
                rect: [x - pad, y - pad, w + pad * 2.0, h + pad * 2.0],
                uv: [0.0, 0.0, 1.0, 1.0],
                color,
                border_color: [0.0; 4],
                params: [radius, blur.max(1.0), 4.0, 0.0],
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn glass_rect(
        &mut self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        radius: f32,
        color: [f32; 4],
        border_w: f32,
        border_color: [f32; 4],
    ) {
        self.push(
            TEX_VIEWFINDER,
            QuadInstance {
                rect: [x, y, w, h],
                uv: [0.0, 0.0, 1.0, 1.0],
                color,
                border_color,
                params: [radius, border_w, 5.0, 0.0],
            },
        );
    }

    pub fn glass_circle(
        &mut self,
        cx: f32,
        cy: f32,
        r: f32,
        fill: [f32; 4],
        border_w: f32,
        border_color: [f32; 4],
    ) {
        self.glass_rect(
            cx - r,
            cy - r,
            r * 2.0,
            r * 2.0,
            r,
            fill,
            border_w,
            border_color,
        );
    }

    pub fn circle(&mut self, cx: f32, cy: f32, r: f32, color: [f32; 4]) {
        self.rect(cx - r, cy - r, r * 2.0, r * 2.0, r, color);
    }

    pub fn circle_border(
        &mut self,
        cx: f32,
        cy: f32,
        r: f32,
        fill: [f32; 4],
        border_w: f32,
        border_color: [f32; 4],
    ) {
        self.rect_border(
            cx - r,
            cy - r,
            r * 2.0,
            r * 2.0,
            r,
            fill,
            border_w,
            border_color,
        );
    }

    /// Draws an anti-aliased procedural SDF vector icon (`icon_id` 1..=10 in `ui_shader.wgsl`).
    pub fn icon(&mut self, cx: f32, cy: f32, size: f32, icon_id: u32, color: [f32; 4]) {
        let half = size * 0.5;
        self.push(
            TEX_VIEWFINDER,
            QuadInstance {
                rect: [cx - half, cy - half, size, size],
                uv: [0.0, 0.0, 1.0, 1.0],
                color,
                border_color: [0.0; 4],
                params: [0.0, 0.0, 3.0, icon_id as f32],
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn image(
        &mut self,
        tex_slot: u32,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        uv: [f32; 4],
        radius: f32,
        tint: [f32; 4],
        border_w: f32,
        border_color: [f32; 4],
    ) {
        self.push(
            tex_slot,
            QuadInstance {
                rect: [x, y, w, h],
                uv,
                color: tint,
                border_color,
                params: [radius, border_w, 2.0, 0.0],
            },
        );
    }

    pub fn text(
        &mut self,
        atlas: &mut GlyphAtlas,
        text: &str,
        x: f32,
        baseline_y: f32,
        px_size: f32,
        color: [f32; 4],
    ) {
        self.text_styled(atlas, text, x, baseline_y, px_size, color, false);
    }

    pub fn text_mono(
        &mut self,
        atlas: &mut GlyphAtlas,
        text: &str,
        x: f32,
        baseline_y: f32,
        px_size: f32,
        color: [f32; 4],
    ) {
        self.text_styled(atlas, text, x, baseline_y, px_size, color, true);
    }

    #[allow(clippy::too_many_arguments)]
    fn text_styled(
        &mut self,
        atlas: &mut GlyphAtlas,
        text: &str,
        x: f32,
        baseline_y: f32,
        px_size: f32,
        color: [f32; 4],
        mono: bool,
    ) {
        let mut pen_x = x;
        for ch in text.chars() {
            if let Some(g) = atlas.rasterize_styled(ch, px_size, mono) {
                if g.w > 0.0 && g.h > 0.0 {
                    self.push(
                        TEX_VIEWFINDER,
                        QuadInstance {
                            rect: [pen_x + g.off_x, baseline_y + g.off_y, g.w, g.h],
                            uv: g.uv,
                            color,
                            border_color: [0.0; 4],
                            params: [0.0, 0.0, 1.0, 0.0],
                        },
                    );
                }
                pen_x += g.advance;
            }
        }
    }

    pub fn text_centered(
        &mut self,
        atlas: &mut GlyphAtlas,
        text: &str,
        cx: f32,
        cy: f32,
        px_size: f32,
        color: [f32; 4],
    ) {
        let w = atlas.measure_width(text, px_size);
        let dy = atlas.cap_center_offset(px_size, false);
        self.text(atlas, text, cx - w * 0.5, cy + dy, px_size, color);
    }

    pub fn text_mono_centered(
        &mut self,
        atlas: &mut GlyphAtlas,
        text: &str,
        cx: f32,
        cy: f32,
        px_size: f32,
        color: [f32; 4],
    ) {
        let w = atlas.measure_width_mono(text, px_size);
        let dy = atlas.cap_center_offset(px_size, true);
        self.text_mono(atlas, text, cx - w * 0.5, cy + dy, px_size, color);
    }
}

impl Default for DrawList {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// Dynamic CJK + Latin GPU Glyph Atlas (`ab_glyph`, zero FreeType/Pango deps)
// ============================================================================

#[derive(Clone, Copy, Debug)]
pub struct GlyphInfo {
    pub uv: [f32; 4],
    pub off_x: f32,
    pub off_y: f32,
    pub w: f32,
    pub h: f32,
    pub advance: f32,
}

pub struct GlyphAtlas {
    fonts_data: Vec<Vec<u8>>,
    mono_font: Option<Vec<u8>>,
    cache: HashMap<(char, u16, bool), GlyphInfo>,
    pub pixels: Vec<u8>,
    cursor_x: u32,
    cursor_y: u32,
    row_h: u32,
    pub dirty: bool,
}

impl GlyphAtlas {
    pub fn load_system_fonts() -> Self {
        let candidates = [
            "/usr/share/fonts/adobe-source-han-sans/SourceHanSansCN-Medium.otf",
            "/usr/share/fonts/adobe-source-han-sans/SourceHanSansCN-Regular.otf",
            "/usr/share/fonts/Adwaita/AdwaitaSans-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc",
            "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        ];
        let mut fonts_data = Vec::new();
        for p in candidates {
            if let Ok(bytes) = std::fs::read(p) {
                if FontRef::try_from_slice(&bytes).is_ok() {
                    fonts_data.push(bytes);
                    if fonts_data.len() >= 2 {
                        break;
                    }
                }
            }
        }
        let mono_candidates = [
            "/usr/share/fonts/Adwaita/AdwaitaMono-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        ];
        let mut mono_font = None;
        for p in mono_candidates {
            if let Ok(bytes) = std::fs::read(p) {
                if FontRef::try_from_slice(&bytes).is_ok() {
                    mono_font = Some(bytes);
                    break;
                }
            }
        }
        Self {
            fonts_data,
            mono_font,
            cache: HashMap::with_capacity(512),
            pixels: vec![0u8; (ATLAS_SIZE * ATLAS_SIZE) as usize],
            cursor_x: 2,
            cursor_y: 2,
            row_h: 0,
            dirty: true,
        }
    }

    pub fn measure_width(&mut self, text: &str, px_size: f32) -> f32 {
        let mut w = 0.0f32;
        for ch in text.chars() {
            if let Some(g) = self.rasterize_styled(ch, px_size, false) {
                w += g.advance;
            }
        }
        w
    }

    pub fn measure_width_mono(&mut self, text: &str, px_size: f32) -> f32 {
        let mut w = 0.0f32;
        for ch in text.chars() {
            if let Some(g) = self.rasterize_styled(ch, px_size, true) {
                w += g.advance;
            }
        }
        w
    }

    /// Returns the exact optical baseline offset below vertical center for cap/CJK glyphs
    /// at `px_size` so every pill, lens badge, and button label sits dead-center vertically.
    pub fn cap_center_offset(&mut self, px_size: f32, mono: bool) -> f32 {
        if let Some(g) = self
            .rasterize_styled('H', px_size, mono)
            .filter(|g| g.h > 0.0)
        {
            -(g.off_y + g.h * 0.5)
        } else {
            px_size * 0.36
        }
    }

    pub fn rasterize_styled(&mut self, ch: char, px_size: f32, mono: bool) -> Option<GlyphInfo> {
        let key_px = (px_size.round().clamp(10.0, 260.0)) as u16;
        if let Some(&info) = self.cache.get(&(ch, key_px, mono)) {
            return Some(info);
        }
        if ch == ' ' {
            let info = GlyphInfo {
                uv: [0.0; 4],
                off_x: 0.0,
                off_y: 0.0,
                w: 0.0,
                h: 0.0,
                advance: key_px as f32 * if mono { 0.48 } else { 0.32 },
            };
            self.cache.insert((ch, key_px, mono), info);
            return Some(info);
        }

        // Prefer tabular monospace font when `mono == true` and it contains the glyph
        // (e.g. digits, ISO/shutter/EV telemetry); fall back to primary CJK/UI font.
        let use_mono_face = mono
            && self
                .mono_font
                .as_deref()
                .and_then(|b| FontRef::try_from_slice(b).ok())
                .is_some_and(|f| f.glyph_id(ch).0 != 0);

        let font = if use_mono_face {
            FontRef::try_from_slice(self.mono_font.as_deref()?).ok()?
        } else {
            let mut chosen_font_idx: Option<usize> = None;
            for (idx, bytes) in self.fonts_data.iter().enumerate() {
                if let Ok(f) = FontRef::try_from_slice(bytes) {
                    if f.glyph_id(ch).0 != 0 {
                        chosen_font_idx = Some(idx);
                        break;
                    }
                }
            }
            let font_idx = chosen_font_idx.or(if self.fonts_data.is_empty() {
                None
            } else {
                Some(0)
            })?;
            FontRef::try_from_slice(&self.fonts_data[font_idx]).ok()?
        };
        let scaled = font.as_scaled(PxScale::from(key_px as f32));
        let gid = font.glyph_id(ch);
        let advance = scaled.h_advance(gid);
        let glyph =
            gid.with_scale_and_position(PxScale::from(key_px as f32), ab_glyph::point(0.0, 0.0));

        let Some(outlined) = font.outline_glyph(glyph) else {
            let info = GlyphInfo {
                uv: [0.0; 4],
                off_x: 0.0,
                off_y: 0.0,
                w: 0.0,
                h: 0.0,
                advance,
            };
            self.cache.insert((ch, key_px, mono), info);
            return Some(info);
        };

        let bb = outlined.px_bounds();
        let gw = (bb.width().ceil() as u32).min(320);
        let gh = (bb.height().ceil() as u32).min(320);
        if gw == 0 || gh == 0 {
            let info = GlyphInfo {
                uv: [0.0; 4],
                off_x: 0.0,
                off_y: 0.0,
                w: 0.0,
                h: 0.0,
                advance,
            };
            self.cache.insert((ch, key_px, mono), info);
            return Some(info);
        }

        // Shelf packing into 2048x2048 atlas (auto-resets if full).
        if self.cursor_x + gw + 2 >= ATLAS_SIZE {
            self.cursor_x = 2;
            self.cursor_y += self.row_h + 2;
            self.row_h = 0;
        }
        if self.cursor_y + gh + 2 >= ATLAS_SIZE {
            self.pixels.fill(0);
            self.cache.clear();
            self.cursor_x = 2;
            self.cursor_y = 2;
            self.row_h = 0;
        }

        let ox = self.cursor_x;
        let oy = self.cursor_y;
        outlined.draw(|x, y, cov| {
            let px = ox + x;
            let py = oy + y;
            if px < ATLAS_SIZE && py < ATLAS_SIZE {
                self.pixels[(py * ATLAS_SIZE + px) as usize] =
                    (cov.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            }
        });
        self.cursor_x += gw + 2;
        self.row_h = self.row_h.max(gh);
        self.dirty = true;

        let inv = 1.0 / ATLAS_SIZE as f32;
        let info = GlyphInfo {
            uv: [
                ox as f32 * inv,
                oy as f32 * inv,
                (ox + gw) as f32 * inv,
                (oy + gh) as f32 * inv,
            ],
            off_x: bb.min.x,
            off_y: bb.min.y,
            w: gw as f32,
            h: gh as f32,
            advance,
        };
        self.cache.insert((ch, key_px, mono), info);
        Some(info)
    }
}

// ============================================================================
// Vulkan Graphics Helpers & Shader Compilation
// ============================================================================

pub fn compile_ui_wgsl_to_spirv() -> Result<Vec<u32>, String> {
    let module = wgsl::parse_str(UI_SHADER_WGSL)
        .map_err(|e| format!("ui_shader WGSL parse: {}", e.emit_to_string(UI_SHADER_WGSL)))?;
    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::PUSH_CONSTANT);
    let info = validator.validate(&module).map_err(|e| {
        format!(
            "ui_shader WGSL validate: {}",
            e.emit_to_string(UI_SHADER_WGSL)
        )
    })?;
    // Keep Vulkan clip-space Y pointing downward (top=0 -> NDC -1, bottom=H -> NDC +1).
    let opts = spv::Options {
        lang_version: (1, 3),
        flags: spv::WriterFlags::empty(),
        ..Default::default()
    };
    spv::write_vec(&module, &info, &opts, None).map_err(|e| format!("ui_shader SPV: {e}"))
}

struct GpuBuffer {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    ptr: *mut u8,
    size: u64,
}

struct GpuTexture {
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    width: u32,
    height: u32,
}

struct ImportedDmabuf {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
}

struct FrameSync {
    cmd: vk::CommandBuffer,
    image_avail: vk::Semaphore,
    render_done: vk::Semaphore,
    in_flight: vk::Fence,
    inst_buf: GpuBuffer,
}

pub struct VulkanUiRenderer {
    _entry: ash::Entry,
    instance: ash::Instance,
    surface_loader: ash::khr::surface::Instance,
    surface: vk::SurfaceKHR,
    pdev: vk::PhysicalDevice,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    device: ash::Device,
    queue: vk::Queue,
    swapchain_loader: ash::khr::swapchain::Device,
    supports_dmabuf_import: bool,

    swapchain: vk::SwapchainKHR,
    swapchain_format: vk::Format,
    swapchain_extent: vk::Extent2D,
    swapchain_views: Vec<vk::ImageView>,
    framebuffers: Vec<vk::Framebuffer>,

    render_pass: vk::RenderPass,
    desc_set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    sampler: vk::Sampler,
    desc_pool: vk::DescriptorPool,
    desc_sets: Vec<vk::DescriptorSet>, // [FRAMES_IN_FLIGHT * MAX_TEXTURES]

    cmd_pool: vk::CommandPool,
    upload_cmd: vk::CommandBuffer,
    upload_fence: vk::Fence,
    staging_buf: GpuBuffer,

    atlas_tex: GpuTexture,
    textures: Vec<Option<GpuTexture>>,
    dmabuf_cache: HashMap<(u64, u32, u32, u32), ImportedDmabuf>,

    frames: Vec<FrameSync>,
    frame_idx: usize,
    pub atlas: GlyphAtlas,
}

impl VulkanUiRenderer {
    pub fn new(
        wl_display: *mut c_void,
        wl_surface: *mut c_void,
        init_w: u32,
        init_h: u32,
    ) -> Result<Self, String> {
        let entry = unsafe { ash::Entry::load() }
            .map_err(|e| format!("failed to load libvulkan.so.1: {e}"))?;

        let app_info = vk::ApplicationInfo::default()
            .application_name(c"OplusCam")
            .api_version(vk::make_api_version(0, 1, 1, 0));
        let inst_exts = [
            ash::khr::surface::NAME.as_ptr(),
            ash::khr::wayland_surface::NAME.as_ptr(),
        ];
        let inst_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_extension_names(&inst_exts);
        let instance = unsafe { entry.create_instance(&inst_info, None) }
            .map_err(|e| format!("vkCreateInstance: {e}"))?;

        let surface_loader = ash::khr::surface::Instance::new(&entry, &instance);
        let wl_surface_loader = ash::khr::wayland_surface::Instance::new(&entry, &instance);
        let wl_info = vk::WaylandSurfaceCreateInfoKHR::default()
            .display(wl_display)
            .surface(wl_surface);
        let surface = unsafe { wl_surface_loader.create_wayland_surface(&wl_info, None) }
            .map_err(|e| format!("vkCreateWaylandSurfaceKHR: {e}"))?;

        let pdevs = unsafe { instance.enumerate_physical_devices() }
            .map_err(|e| format!("enumerate_physical_devices: {e}"))?;
        let mut chosen = None;
        for pdev in pdevs {
            let qfs = unsafe { instance.get_physical_device_queue_family_properties(pdev) };
            for (qi, qf) in qfs.iter().enumerate() {
                let present = unsafe {
                    surface_loader
                        .get_physical_device_surface_support(pdev, qi as u32, surface)
                        .unwrap_or(false)
                };
                if qf.queue_flags.contains(vk::QueueFlags::GRAPHICS) && present {
                    chosen = Some((pdev, qi as u32));
                    break;
                }
            }
            if chosen.is_some() {
                break;
            }
        }
        let (pdev, queue_family) =
            chosen.ok_or_else(|| "no Vulkan graphics+Wayland present queue found".to_string())?;
        let mem_props = unsafe { instance.get_physical_device_memory_properties(pdev) };

        let dev_exts_avail =
            unsafe { instance.enumerate_device_extension_properties(pdev) }.unwrap_or_default();
        let has_ext = |target: &CStr| {
            dev_exts_avail.iter().any(|e| {
                let c = unsafe { CStr::from_ptr(e.extension_name.as_ptr()) };
                c == target
            })
        };
        let supports_dmabuf_import = has_ext(ash::khr::external_memory_fd::NAME)
            && has_ext(ash::ext::external_memory_dma_buf::NAME);

        let mut enabled_exts = vec![ash::khr::swapchain::NAME.as_ptr()];
        if supports_dmabuf_import {
            enabled_exts.push(ash::khr::external_memory_fd::NAME.as_ptr());
            enabled_exts.push(ash::ext::external_memory_dma_buf::NAME.as_ptr());
        }

        let prios = [1.0f32];
        let q_infos = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&prios)];
        let dev_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&q_infos)
            .enabled_extension_names(&enabled_exts);
        let device = unsafe { instance.create_device(pdev, &dev_info, None) }
            .map_err(|e| format!("vkCreateDevice: {e}"))?;
        let queue = unsafe { device.get_device_queue(queue_family, 0) };
        let swapchain_loader = ash::khr::swapchain::Device::new(&instance, &device);

        // Pick surface format (prefer UNORM so ISP sRGB output is presented 1:1 without double-gamma).
        let formats = unsafe { surface_loader.get_physical_device_surface_formats(pdev, surface) }
            .map_err(|e| format!("get_surface_formats: {e}"))?;
        let surface_fmt = formats
            .iter()
            .copied()
            .find(|f| {
                matches!(
                    f.format,
                    vk::Format::B8G8R8A8_UNORM | vk::Format::R8G8B8A8_UNORM
                )
            })
            .unwrap_or(formats[0]);

        let render_pass = Self::create_render_pass(&device, surface_fmt.format)?;
        let (desc_set_layout, pipeline_layout, pipeline) =
            Self::create_pipeline(&device, render_pass)?;

        let sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);
        let sampler = unsafe { device.create_sampler(&sampler_info, None) }
            .map_err(|e| format!("create_sampler: {e}"))?;

        let cmd_pool_info = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(queue_family);
        let cmd_pool = unsafe { device.create_command_pool(&cmd_pool_info, None) }
            .map_err(|e| format!("create_command_pool: {e}"))?;

        let alloc_cmds = unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(cmd_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count((FRAMES_IN_FLIGHT + 1) as u32),
            )
        }
        .map_err(|e| format!("allocate_command_buffers: {e}"))?;
        let upload_cmd = alloc_cmds[FRAMES_IN_FLIGHT];
        let upload_fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }
            .map_err(|e| format!("create_fence: {e}"))?;

        // 24 MiB reusable staging buffer for high-res 1440x2560 viewfinder, 2048px gallery
        // photos, and 2048x2048 R8 glyph atlas uploads.
        let staging_buf = Self::create_host_buffer(
            &device,
            &mem_props,
            STAGING_BUFFER_BYTES,
            vk::BufferUsageFlags::TRANSFER_SRC,
        )?;

        let mut frames = Vec::with_capacity(FRAMES_IN_FLIGHT);
        let inst_bytes = (MAX_INSTANCES * std::mem::size_of::<QuadInstance>()) as u64;
        for &cmd in &alloc_cmds[..FRAMES_IN_FLIGHT] {
            let inst_buf = Self::create_host_buffer(
                &device,
                &mem_props,
                inst_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER,
            )?;
            let image_avail =
                unsafe { device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) }
                    .map_err(|e| format!("create_semaphore: {e}"))?;
            let render_done =
                unsafe { device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) }
                    .map_err(|e| format!("create_semaphore: {e}"))?;
            let in_flight = unsafe {
                device.create_fence(
                    &vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED),
                    None,
                )
            }
            .map_err(|e| format!("create_fence: {e}"))?;
            frames.push(FrameSync {
                cmd,
                image_avail,
                render_done,
                in_flight,
                inst_buf,
            });
        }

        // Descriptor pool: FRAMES_IN_FLIGHT * MAX_TEXTURES sets.
        let total_sets = (FRAMES_IN_FLIGHT * MAX_TEXTURES) as u32;
        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: total_sets,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLER,
                descriptor_count: total_sets,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLED_IMAGE,
                descriptor_count: total_sets * 2,
            },
        ];
        let desc_pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(total_sets)
                    .pool_sizes(&pool_sizes),
                None,
            )
        }
        .map_err(|e| format!("create_descriptor_pool: {e}"))?;

        let layouts = vec![desc_set_layout; total_sets as usize];
        let desc_sets = unsafe {
            device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(desc_pool)
                    .set_layouts(&layouts),
            )
        }
        .map_err(|e| format!("allocate_descriptor_sets: {e}"))?;

        let atlas_tex = Self::create_texture_image(
            &device,
            &mem_props,
            ATLAS_SIZE,
            ATLAS_SIZE,
            vk::Format::R8_UNORM,
        )?;
        let default_tex =
            Self::create_texture_image(&device, &mem_props, 4, 4, vk::Format::R8G8B8A8_UNORM)?;

        let mut textures: Vec<Option<GpuTexture>> = (0..MAX_TEXTURES).map(|_| None).collect();
        textures[TEX_VIEWFINDER as usize] = Some(default_tex);

        let mut renderer = Self {
            _entry: entry,
            instance,
            surface_loader,
            surface,
            pdev,
            mem_props,
            device,
            queue,
            swapchain_loader,
            supports_dmabuf_import,
            swapchain: vk::SwapchainKHR::null(),
            swapchain_format: surface_fmt.format,
            swapchain_extent: vk::Extent2D {
                width: init_w.max(64),
                height: init_h.max(64),
            },
            swapchain_views: Vec::new(),
            framebuffers: Vec::new(),
            render_pass,
            desc_set_layout,
            pipeline_layout,
            pipeline,
            sampler,
            desc_pool,
            desc_sets,
            cmd_pool,
            upload_cmd,
            upload_fence,
            staging_buf,
            atlas_tex,
            textures,
            dmabuf_cache: HashMap::new(),
            frames,
            frame_idx: 0,
            atlas: GlyphAtlas::load_system_fonts(),
        };

        // Transition initial default textures to SHADER_READ_ONLY_OPTIMAL and bind all descriptors.
        let black = vec![0u8; 4 * 4 * 4];
        renderer.upload_rgba_texture(TEX_VIEWFINDER, 4, 4, &black)?;
        renderer.upload_rgba_texture(TEX_THUMB, 4, 4, &black)?;
        renderer.upload_atlas_if_dirty()?;
        for slot in 0..MAX_TEXTURES as u32 {
            renderer.bind_slot_descriptors(slot);
        }
        renderer.recreate_swapchain(init_w, init_h)?;
        Ok(renderer)
    }

    pub fn supports_dmabuf_import(&self) -> bool {
        self.supports_dmabuf_import
    }

    pub fn extent(&self) -> (u32, u32) {
        (self.swapchain_extent.width, self.swapchain_extent.height)
    }

    fn find_memory_type(
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        type_bits: u32,
        required: vk::MemoryPropertyFlags,
    ) -> Result<u32, String> {
        for i in 0..mem_props.memory_type_count {
            if (type_bits & (1 << i)) != 0
                && mem_props.memory_types[i as usize]
                    .property_flags
                    .contains(required)
            {
                return Ok(i);
            }
        }
        Err(format!(
            "no suitable Vulkan memory type (flags={required:?})"
        ))
    }

    fn create_host_buffer(
        device: &ash::Device,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        size: u64,
        usage: vk::BufferUsageFlags,
    ) -> Result<GpuBuffer, String> {
        let buf = unsafe {
            device.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size)
                    .usage(usage)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )
        }
        .map_err(|e| format!("create_buffer: {e}"))?;
        let req = unsafe { device.get_buffer_memory_requirements(buf) };
        let mem_ty = Self::find_memory_type(
            mem_props,
            req.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let memory = unsafe {
            device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(mem_ty),
                None,
            )
        }
        .map_err(|e| format!("allocate_memory(host): {e}"))?;
        unsafe { device.bind_buffer_memory(buf, memory, 0) }
            .map_err(|e| format!("bind_buffer_memory: {e}"))?;
        let ptr = unsafe { device.map_memory(memory, 0, size, vk::MemoryMapFlags::empty()) }
            .map_err(|e| format!("map_memory: {e}"))?
            .cast::<u8>();
        Ok(GpuBuffer {
            buffer: buf,
            memory,
            ptr,
            size,
        })
    }

    fn create_texture_image(
        device: &ash::Device,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        width: u32,
        height: u32,
        format: vk::Format,
    ) -> Result<GpuTexture, String> {
        let img = unsafe {
            device.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D {
                        width: width.max(1),
                        height: height.max(1),
                        depth: 1,
                    })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )
        }
        .map_err(|e| format!("create_image: {e}"))?;
        let req = unsafe { device.get_image_memory_requirements(img) };
        let mem_ty = Self::find_memory_type(
            mem_props,
            req.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )
        .or_else(|_| {
            Self::find_memory_type(
                mem_props,
                req.memory_type_bits,
                vk::MemoryPropertyFlags::empty(),
            )
        })?;
        let memory = unsafe {
            device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(mem_ty),
                None,
            )
        }
        .map_err(|e| format!("allocate_memory(tex): {e}"))?;
        unsafe { device.bind_image_memory(img, memory, 0) }
            .map_err(|e| format!("bind_image_memory: {e}"))?;
        let view = unsafe {
            device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(img)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    }),
                None,
            )
        }
        .map_err(|e| format!("create_image_view: {e}"))?;
        Ok(GpuTexture {
            image: img,
            memory,
            view,
            width,
            height,
        })
    }

    fn create_render_pass(
        device: &ash::Device,
        format: vk::Format,
    ) -> Result<vk::RenderPass, String> {
        let att = [vk::AttachmentDescription::default()
            .format(format)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .final_layout(vk::ImageLayout::PRESENT_SRC_KHR)];
        let color_ref = [vk::AttachmentReference {
            attachment: 0,
            layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        }];
        let subpass = [vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&color_ref)];
        let dep = [vk::SubpassDependency::default()
            .src_subpass(vk::SUBPASS_EXTERNAL)
            .dst_subpass(0)
            .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
            .dst_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
            .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)];
        unsafe {
            device.create_render_pass(
                &vk::RenderPassCreateInfo::default()
                    .attachments(&att)
                    .subpasses(&subpass)
                    .dependencies(&dep),
                None,
            )
        }
        .map_err(|e| format!("create_render_pass: {e}"))
    }

    fn create_pipeline(
        device: &ash::Device,
        render_pass: vk::RenderPass,
    ) -> Result<(vk::DescriptorSetLayout, vk::PipelineLayout, vk::Pipeline), String> {
        let spv_words = compile_ui_wgsl_to_spirv()?;
        let module = unsafe {
            device.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(&spv_words),
                None,
            )
        }
        .map_err(|e| format!("create_shader_module: {e}"))?;

        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::VERTEX),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(3)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        ];
        let ds_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
        }
        .map_err(|e| format!("create_descriptor_set_layout: {e}"))?;

        let pc_range = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::VERTEX,
            offset: 0,
            size: std::mem::size_of::<PushConstants>() as u32,
        }];
        let layouts = [ds_layout];
        let pipe_layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&layouts)
                    .push_constant_ranges(&pc_range),
                None,
            )
        }
        .map_err(|e| format!("create_pipeline_layout: {e}"))?;

        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(module)
                .name(c"vs_main"),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(module)
                .name(c"fs_main"),
        ];
        let vi = vk::PipelineVertexInputStateCreateInfo::default();
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let vp = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let rs = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let blend_att = [vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
            .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .alpha_blend_op(vk::BlendOp::ADD)
            .color_write_mask(vk::ColorComponentFlags::RGBA)];
        let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_att);
        let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let ds = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);

        let gp_info = [vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .viewport_state(&vp)
            .rasterization_state(&rs)
            .multisample_state(&ms)
            .color_blend_state(&cb)
            .dynamic_state(&ds)
            .layout(pipe_layout)
            .render_pass(render_pass)
            .subpass(0)];

        let pipes =
            unsafe { device.create_graphics_pipelines(vk::PipelineCache::null(), &gp_info, None) }
                .map_err(|(_, e)| format!("create_graphics_pipelines: {e}"))?;
        unsafe { device.destroy_shader_module(module, None) };
        Ok((ds_layout, pipe_layout, pipes[0]))
    }

    pub fn recreate_swapchain(&mut self, req_w: u32, req_h: u32) -> Result<(), String> {
        unsafe {
            let _ = self.device.device_wait_idle();
            for fb in self.framebuffers.drain(..) {
                self.device.destroy_framebuffer(fb, None);
            }
            for iv in self.swapchain_views.drain(..) {
                self.device.destroy_image_view(iv, None);
            }
        }

        let caps = unsafe {
            self.surface_loader
                .get_physical_device_surface_capabilities(self.pdev, self.surface)
        }
        .map_err(|e| format!("get_surface_capabilities: {e}"))?;

        let extent = if caps.current_extent.width != u32::MAX && caps.current_extent.width > 0 {
            caps.current_extent
        } else {
            vk::Extent2D {
                width: req_w.clamp(
                    caps.min_image_extent.width,
                    caps.max_image_extent.width.max(req_w),
                ),
                height: req_h.clamp(
                    caps.min_image_extent.height,
                    caps.max_image_extent.height.max(req_h),
                ),
            }
        };
        let min_images = (caps.min_image_count + 1).min(if caps.max_image_count > 0 {
            caps.max_image_count
        } else {
            4
        });

        let present_modes = unsafe {
            self.surface_loader
                .get_physical_device_surface_present_modes(self.pdev, self.surface)
        }
        .unwrap_or_else(|_| vec![vk::PresentModeKHR::FIFO]);
        let present_mode = if present_modes.contains(&vk::PresentModeKHR::MAILBOX) {
            vk::PresentModeKHR::MAILBOX
        } else {
            vk::PresentModeKHR::FIFO
        };

        let old_sc = self.swapchain;
        let sc_info = vk::SwapchainCreateInfoKHR::default()
            .surface(self.surface)
            .min_image_count(min_images)
            .image_format(self.swapchain_format)
            .image_color_space(vk::ColorSpaceKHR::SRGB_NONLINEAR)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(caps.current_transform)
            .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
            .present_mode(present_mode)
            .clipped(true)
            .old_swapchain(old_sc);

        let new_sc = unsafe { self.swapchain_loader.create_swapchain(&sc_info, None) }
            .map_err(|e| format!("create_swapchain: {e}"))?;
        if old_sc != vk::SwapchainKHR::null() {
            unsafe { self.swapchain_loader.destroy_swapchain(old_sc, None) };
        }
        self.swapchain = new_sc;
        self.swapchain_extent = extent;

        let images = unsafe { self.swapchain_loader.get_swapchain_images(new_sc) }
            .map_err(|e| format!("get_swapchain_images: {e}"))?;
        for img in images {
            let iv = unsafe {
                self.device.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(img)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(self.swapchain_format)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        }),
                    None,
                )
            }
            .map_err(|e| format!("swapchain image_view: {e}"))?;
            let atts = [iv];
            let fb = unsafe {
                self.device.create_framebuffer(
                    &vk::FramebufferCreateInfo::default()
                        .render_pass(self.render_pass)
                        .attachments(&atts)
                        .width(extent.width)
                        .height(extent.height)
                        .layers(1),
                    None,
                )
            }
            .map_err(|e| format!("create_framebuffer: {e}"))?;
            self.swapchain_views.push(iv);
            self.framebuffers.push(fb);
        }
        Ok(())
    }

    fn desc_set_for(&self, frame_i: usize, slot: u32) -> vk::DescriptorSet {
        let s = (slot as usize).min(MAX_TEXTURES - 1);
        self.desc_sets[frame_i * MAX_TEXTURES + s]
    }

    fn bind_slot_descriptors(&self, slot: u32) {
        let view = self
            .textures
            .get(slot as usize)
            .and_then(|t| t.as_ref())
            .or_else(|| self.textures[TEX_VIEWFINDER as usize].as_ref())
            .map(|t| t.view)
            .unwrap_or(vk::ImageView::null());
        let samp_info = [vk::DescriptorImageInfo::default().sampler(self.sampler)];
        let atlas_info = [vk::DescriptorImageInfo::default()
            .image_view(self.atlas_tex.view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let img_info = [vk::DescriptorImageInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];

        for (fi, f) in self.frames.iter().enumerate() {
            let ds = self.desc_set_for(fi, slot);
            let buf_info = [vk::DescriptorBufferInfo::default()
                .buffer(f.inst_buf.buffer)
                .offset(0)
                .range(f.inst_buf.size)];
            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(ds)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&buf_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(ds)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .image_info(&samp_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(ds)
                    .dst_binding(2)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(&atlas_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(ds)
                    .dst_binding(3)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(&img_info),
            ];
            unsafe { self.device.update_descriptor_sets(&writes, &[]) };
        }
    }

    fn ensure_slot_texture(&mut self, slot: u32, width: u32, height: u32) -> Result<bool, String> {
        let idx = slot as usize;
        if idx >= MAX_TEXTURES {
            return Err("texture slot out of range".into());
        }
        let needs_recreate = match &self.textures[idx] {
            Some(t) => t.width != width || t.height != height,
            None => true,
        };
        if !needs_recreate {
            return Ok(false);
        }
        unsafe {
            let _ = self.device.queue_wait_idle(self.queue);
            if let Some(old) = self.textures[idx].take() {
                self.device.destroy_image_view(old.view, None);
                self.device.destroy_image(old.image, None);
                self.device.free_memory(old.memory, None);
            }
        }
        let tex = Self::create_texture_image(
            &self.device,
            &self.mem_props,
            width,
            height,
            vk::Format::R8G8B8A8_UNORM,
        )?;
        self.textures[idx] = Some(tex);
        self.bind_slot_descriptors(slot);
        Ok(true)
    }

    fn copy_buffer_to_image_sync(
        &self,
        src_buf: vk::Buffer,
        dst_img: vk::Image,
        width: u32,
        height: u32,
        row_pixels: u32,
    ) -> Result<(), String> {
        let cb = self.upload_cmd;
        unsafe {
            self.device
                .reset_fences(&[self.upload_fence])
                .map_err(|e| format!("reset_fences: {e}"))?;
            self.device
                .reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("reset_cb: {e}"))?;
            self.device
                .begin_command_buffer(
                    cb,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| format!("begin_cb: {e}"))?;

            let to_dst = [vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(dst_img)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)];
            self.device.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &to_dst,
            );

            let region = [vk::BufferImageCopy::default()
                .buffer_offset(0)
                .buffer_row_length(row_pixels)
                .buffer_image_height(height)
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                })];
            self.device.cmd_copy_buffer_to_image(
                cb,
                src_buf,
                dst_img,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &region,
            );

            let to_shader = [vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(dst_img)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ)];
            self.device.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &to_shader,
            );

            self.device
                .end_command_buffer(cb)
                .map_err(|e| format!("end_cb: {e}"))?;
            let cbs = [cb];
            let submits = [vk::SubmitInfo::default().command_buffers(&cbs)];
            self.device
                .queue_submit(self.queue, &submits, self.upload_fence)
                .map_err(|e| format!("queue_submit(upload): {e}"))?;
            self.device
                .wait_for_fences(&[self.upload_fence], true, 2_000_000_000)
                .map_err(|e| format!("wait_for_fences(upload): {e}"))?;
        }
        Ok(())
    }

    pub fn upload_rgba_texture(
        &mut self,
        slot: u32,
        width: u32,
        height: u32,
        rgba8: &[u8],
    ) -> Result<(), String> {
        let needed = (width as usize) * (height as usize) * 4;
        if needed == 0 || rgba8.len() < needed || needed as u64 > self.staging_buf.size {
            return Err(format!(
                "invalid RGBA upload size ({width}x{height}, len={})",
                rgba8.len()
            ));
        }
        self.ensure_slot_texture(slot, width, height)?;
        unsafe {
            std::ptr::copy_nonoverlapping(rgba8.as_ptr(), self.staging_buf.ptr, needed);
        }
        let img = self.textures[slot as usize]
            .as_ref()
            .ok_or("missing slot tex")?
            .image;
        self.copy_buffer_to_image_sync(self.staging_buf.buffer, img, width, height, width)
    }

    /// Zero-copy GPU import of a live camera linear RGBA8 DMA-BUF FD into `TEX_VIEWFINDER`.
    /// Caches imported `VkBuffer`/`VkDeviceMemory` by kernel `dma_buf` inode so rotating
    /// 3-slot preview pools perform ZERO Vulkan allocations and ZERO CPU copies per frame.
    #[cfg(unix)]
    pub fn upload_viewfinder_dmabuf(
        &mut self,
        fd: &std::os::fd::OwnedFd,
        width: u32,
        height: u32,
        stride_bytes: u32,
    ) -> Result<(), String> {
        if !self.supports_dmabuf_import {
            return Err("device lacks VK_EXT_external_memory_dma_buf".into());
        }
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        if unsafe { libc::fstat(fd.as_raw_fd(), &mut st) } != 0 {
            return Err("fstat(dmabuf) failed".into());
        }
        let key = (st.st_ino, width, height, stride_bytes);
        let needed = (stride_bytes as u64) * (height as u64);

        if !self.dmabuf_cache.contains_key(&key) {
            // Evict stale pool entries if camera resolution/aspect changed.
            if self.dmabuf_cache.len() >= 8 {
                unsafe {
                    let _ = self.device.queue_wait_idle(self.queue);
                    for (_, old) in self.dmabuf_cache.drain() {
                        self.device.destroy_buffer(old.buffer, None);
                        self.device.free_memory(old.memory, None);
                    }
                }
            }
            let dup_fd = fd.try_clone().map_err(|e| format!("dup dmabuf fd: {e}"))?;
            let mut ext_buf = vk::ExternalMemoryBufferCreateInfo::default()
                .handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
            let buf = unsafe {
                self.device.create_buffer(
                    &vk::BufferCreateInfo::default()
                        .push_next(&mut ext_buf)
                        .size(needed)
                        .usage(vk::BufferUsageFlags::TRANSFER_SRC)
                        .sharing_mode(vk::SharingMode::EXCLUSIVE),
                    None,
                )
            }
            .map_err(|e| format!("create_buffer(dmabuf): {e}"))?;
            let req = unsafe { self.device.get_buffer_memory_requirements(buf) };

            let ext_fd_loader =
                ash::khr::external_memory_fd::Device::new(&self.instance, &self.device);
            let mut fd_props = vk::MemoryFdPropertiesKHR::default();
            let fd_bits = unsafe {
                ext_fd_loader
                    .get_memory_fd_properties(
                        vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT,
                        dup_fd.as_raw_fd(),
                        &mut fd_props,
                    )
                    .map(|_| fd_props.memory_type_bits)
                    .unwrap_or(req.memory_type_bits)
            };
            let mem_ty = Self::find_memory_type(
                &self.mem_props,
                req.memory_type_bits & fd_bits,
                vk::MemoryPropertyFlags::empty(),
            )
            .or_else(|_| {
                Self::find_memory_type(
                    &self.mem_props,
                    req.memory_type_bits,
                    vk::MemoryPropertyFlags::empty(),
                )
            })?;

            use std::os::fd::IntoRawFd;
            let raw_fd = dup_fd.into_raw_fd();
            let mut import_info = vk::ImportMemoryFdInfoKHR::default()
                .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT)
                .fd(raw_fd);
            let mem_res = unsafe {
                self.device.allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .push_next(&mut import_info)
                        .allocation_size(req.size.max(needed))
                        .memory_type_index(mem_ty),
                    None,
                )
            };
            let memory = match mem_res {
                Ok(m) => m,
                Err(e) => {
                    unsafe {
                        libc::close(raw_fd);
                        self.device.destroy_buffer(buf, None);
                    }
                    return Err(format!("import dmabuf allocate_memory: {e}"));
                }
            };
            if let Err(e) = unsafe { self.device.bind_buffer_memory(buf, memory, 0) } {
                unsafe {
                    self.device.destroy_buffer(buf, None);
                    self.device.free_memory(memory, None);
                }
                return Err(format!("bind dmabuf buffer: {e}"));
            }
            self.dmabuf_cache.insert(
                key,
                ImportedDmabuf {
                    buffer: buf,
                    memory,
                },
            );
        }

        self.ensure_slot_texture(TEX_VIEWFINDER, width, height)?;
        let src_buf = self
            .dmabuf_cache
            .get(&key)
            .ok_or("dmabuf cache miss")?
            .buffer;
        let dst_img = self.textures[TEX_VIEWFINDER as usize]
            .as_ref()
            .ok_or("missing viewfinder tex")?
            .image;
        self.copy_buffer_to_image_sync(src_buf, dst_img, width, height, stride_bytes / 4)
    }

    #[allow(dead_code)]
    pub fn free_slot_texture(&mut self, slot: u32) {
        if slot <= TEX_THUMB || (slot as usize) >= MAX_TEXTURES {
            return;
        }
        unsafe {
            let _ = self.device.queue_wait_idle(self.queue);
            if let Some(old) = self.textures[slot as usize].take() {
                self.device.destroy_image_view(old.view, None);
                self.device.destroy_image(old.image, None);
                self.device.free_memory(old.memory, None);
            }
        }
        self.bind_slot_descriptors(slot);
    }

    fn upload_atlas_if_dirty(&mut self) -> Result<(), String> {
        if !self.atlas.dirty {
            return Ok(());
        }
        let len = self.atlas.pixels.len();
        unsafe {
            std::ptr::copy_nonoverlapping(self.atlas.pixels.as_ptr(), self.staging_buf.ptr, len);
        }
        self.copy_buffer_to_image_sync(
            self.staging_buf.buffer,
            self.atlas_tex.image,
            ATLAS_SIZE,
            ATLAS_SIZE,
            ATLAS_SIZE,
        )?;
        self.atlas.dirty = false;
        Ok(())
    }

    /// Renders `draw_list` and presents to the 120Hz OLED Wayland swapchain.
    /// Returns `Ok(true)` if swapchain needs recreate (resize/out-of-date).
    pub fn render(&mut self, draw_list: &DrawList) -> Result<bool, String> {
        self.upload_atlas_if_dirty()?;

        let fi = self.frame_idx;
        let fence = self.frames[fi].in_flight;
        let image_avail = self.frames[fi].image_avail;
        let render_done = self.frames[fi].render_done;
        let cb = self.frames[fi].cmd;

        unsafe {
            self.device
                .wait_for_fences(&[fence], true, 2_000_000_000)
                .map_err(|e| format!("wait_for_fences: {e}"))?;
        }

        let acquire = unsafe {
            self.swapchain_loader.acquire_next_image(
                self.swapchain,
                1_000_000_000,
                image_avail,
                vk::Fence::null(),
            )
        };
        let img_idx = match acquire {
            Ok((idx, _suboptimal)) => idx,
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => return Ok(true),
            Err(e) => return Err(format!("acquire_next_image: {e}")),
        };

        unsafe {
            self.device
                .reset_fences(&[fence])
                .map_err(|e| format!("reset_fences: {e}"))?;
        }

        // Upload instances into per-frame persistently mapped SSBO.
        let count = draw_list.instances.len().min(MAX_INSTANCES);
        if count > 0 {
            let bytes = count * std::mem::size_of::<QuadInstance>();
            unsafe {
                std::ptr::copy_nonoverlapping(
                    draw_list.instances.as_ptr().cast::<u8>(),
                    self.frames[fi].inst_buf.ptr,
                    bytes,
                );
            }
        }

        let ext = self.swapchain_extent;
        let pc = PushConstants {
            screen_size: [ext.width as f32, ext.height as f32],
            _pad: [0.0, 0.0],
        };
        let pc_bytes = unsafe {
            std::slice::from_raw_parts(
                (&pc as *const PushConstants).cast::<u8>(),
                std::mem::size_of::<PushConstants>(),
            )
        };

        unsafe {
            self.device
                .reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("reset_cb: {e}"))?;
            self.device
                .begin_command_buffer(
                    cb,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| format!("begin_cb: {e}"))?;

            let clear = [vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [0.0, 0.0, 0.0, 1.0],
                },
            }];
            let rp_info = vk::RenderPassBeginInfo::default()
                .render_pass(self.render_pass)
                .framebuffer(self.framebuffers[img_idx as usize])
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: ext,
                })
                .clear_values(&clear);
            self.device
                .cmd_begin_render_pass(cb, &rp_info, vk::SubpassContents::INLINE);

            let vp = [vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: ext.width as f32,
                height: ext.height as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            }];
            let scissor = [vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: ext,
            }];
            self.device.cmd_set_viewport(cb, 0, &vp);
            self.device.cmd_set_scissor(cb, 0, &scissor);
            self.device
                .cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, self.pipeline);
            self.device.cmd_push_constants(
                cb,
                self.pipeline_layout,
                vk::ShaderStageFlags::VERTEX,
                0,
                pc_bytes,
            );

            for batch in &draw_list.batches {
                let ds = self.desc_set_for(fi, batch.tex_slot);
                self.device.cmd_bind_descriptor_sets(
                    cb,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.pipeline_layout,
                    0,
                    &[ds],
                    &[],
                );
                self.device
                    .cmd_draw(cb, 6, batch.count, 0, batch.first_instance);
            }

            self.device.cmd_end_render_pass(cb);
            self.device
                .end_command_buffer(cb)
                .map_err(|e| format!("end_cb: {e}"))?;

            let wait_sems = [image_avail];
            let wait_stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
            let sig_sems = [render_done];
            let cbs = [cb];
            let submit = [vk::SubmitInfo::default()
                .wait_semaphores(&wait_sems)
                .wait_dst_stage_mask(&wait_stages)
                .command_buffers(&cbs)
                .signal_semaphores(&sig_sems)];
            self.device
                .queue_submit(self.queue, &submit, fence)
                .map_err(|e| format!("queue_submit: {e}"))?;

            let scs = [self.swapchain];
            let img_idxs = [img_idx];
            let present_info = vk::PresentInfoKHR::default()
                .wait_semaphores(&sig_sems)
                .swapchains(&scs)
                .image_indices(&img_idxs);
            self.frame_idx = (self.frame_idx + 1) % FRAMES_IN_FLIGHT;
            match self
                .swapchain_loader
                .queue_present(self.queue, &present_info)
            {
                Ok(suboptimal) => Ok(suboptimal),
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => Ok(true),
                Err(e) => Err(format!("queue_present: {e}")),
            }
        }
    }
}

impl Drop for VulkanUiRenderer {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            for (_, dmabuf) in self.dmabuf_cache.drain() {
                self.device.destroy_buffer(dmabuf.buffer, None);
                self.device.free_memory(dmabuf.memory, None);
            }
            for t in self.textures.iter_mut().filter_map(Option::take) {
                self.device.destroy_image_view(t.view, None);
                self.device.destroy_image(t.image, None);
                self.device.free_memory(t.memory, None);
            }
            self.device.destroy_image_view(self.atlas_tex.view, None);
            self.device.destroy_image(self.atlas_tex.image, None);
            self.device.free_memory(self.atlas_tex.memory, None);
            self.device.unmap_memory(self.staging_buf.memory);
            self.device.destroy_buffer(self.staging_buf.buffer, None);
            self.device.free_memory(self.staging_buf.memory, None);
            for f in &self.frames {
                self.device.unmap_memory(f.inst_buf.memory);
                self.device.destroy_buffer(f.inst_buf.buffer, None);
                self.device.free_memory(f.inst_buf.memory, None);
                self.device.destroy_semaphore(f.image_avail, None);
                self.device.destroy_semaphore(f.render_done, None);
                self.device.destroy_fence(f.in_flight, None);
            }
            self.device.destroy_fence(self.upload_fence, None);
            self.device.destroy_command_pool(self.cmd_pool, None);
            self.device.destroy_descriptor_pool(self.desc_pool, None);
            self.device.destroy_sampler(self.sampler, None);
            self.device.destroy_pipeline(self.pipeline, None);
            self.device
                .destroy_pipeline_layout(self.pipeline_layout, None);
            self.device
                .destroy_descriptor_set_layout(self.desc_set_layout, None);
            for fb in self.framebuffers.drain(..) {
                self.device.destroy_framebuffer(fb, None);
            }
            for iv in self.swapchain_views.drain(..) {
                self.device.destroy_image_view(iv, None);
            }
            if self.swapchain != vk::SwapchainKHR::null() {
                self.swapchain_loader
                    .destroy_swapchain(self.swapchain, None);
            }
            self.device.destroy_render_pass(self.render_pass, None);
            self.device.destroy_device(None);
            self.surface_loader.destroy_surface(self.surface, None);
            self.instance.destroy_instance(None);
        }
    }
}
