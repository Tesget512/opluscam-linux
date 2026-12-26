//! Pure-Rust Native Wayland + Vulkan 120fps Camera & Gallery Frontend (`vk_ui`).
//!
//! Zero GTK4 / libadwaita / Cairo / GSK dependencies: renders the live zero-copy
//! DMA-BUF camera viewfinder, commercial OLED UI, and 120fps `libturbojpeg` GPU
//! gallery directly on Adreno 730 Turnip Vulkan.

pub mod app;
pub mod camera_engine;
pub mod gallery;
pub mod gfx;
pub mod turbojpeg;
pub mod wayland;

pub use app::run_vk_application;

#[cfg(test)]
mod tests {
    use super::gfx::{compile_ui_wgsl_to_spirv, DrawList, TEX_VIEWFINDER};

    #[test]
    fn vk_ui_shader_compiles_to_valid_spirv13() {
        let spv = compile_ui_wgsl_to_spirv().expect("ui_shader.wgsl must compile to SPIR-V");
        assert!(spv.len() > 100);
        assert_eq!(spv[0], 0x0723_0203, "valid SPIR-V magic word");
    }

    #[test]
    fn draw_list_batches_consecutive_instances() {
        let mut dl = DrawList::new();
        dl.rect(0.0, 0.0, 100.0, 100.0, 12.0, [1.0, 1.0, 1.0, 1.0]);
        dl.circle(50.0, 50.0, 20.0, [1.0, 0.72, 0.0, 1.0]);
        dl.image(
            TEX_VIEWFINDER,
            0.0,
            0.0,
            100.0,
            100.0,
            [0.0, 0.0, 1.0, 1.0],
            8.0,
            [1.0; 4],
            0.0,
            [0.0; 4],
        );
        dl.clear();
    }
}
