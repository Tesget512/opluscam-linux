use crate::shaders::{compile_wgsl_to_spirv, PASS1_WGSL, PASS2_WGSL};
use crate::{IspError, DRM_FORMAT_MOD_LINEAR};
use ash::vk;
use std::ffi::CStr;

/// Runtime capabilities probed from the system Vulkan 1.1+ compute device
/// (e.g. Mesa Turnip on Adreno A730, Panfrost, or Lavapipe in CI).
#[derive(Clone, Debug)]
pub struct VulkanIspCapabilities {
    pub device_name: String,
    pub supports_dmabuf_fd: bool,
    pub supports_drm_modifiers: bool,
    pub exported_modifiers: Vec<u64>,
}

/// Probes Vulkan 1.1+ compute capability and validates that both WGSL shaders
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
        let m1 = unsafe {
            device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&spv1), None)
        };
        let m2 = unsafe {
            device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&spv2), None)
        };

        if let Ok(module) = m1 {
            unsafe { device.destroy_shader_module(module, None) };
        }
        if let Ok(module) = m2 {
            unsafe { device.destroy_shader_module(module, None) };
        }
        unsafe { device.destroy_device(None) };

        m1.map_err(|e| IspError::Shader(format!("pass1 vkCreateShaderModule: {e}")))?;
        m2.map_err(|e| IspError::Shader(format!("pass2 vkCreateShaderModule: {e}")))?;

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vulkan_shader_modules_load_on_available_icd_or_report_unavailable() {
        match probe_vulkan_isp() {
            Ok(caps) => {
                assert!(!caps.device_name.is_empty());
            }
            Err(IspError::VulkanUnavailable(_)) => {
                // Acceptable on runners without a Vulkan ICD; CI installs mesa-vulkan-drivers.
            }
            Err(other) => panic!("unexpected shader compilation error: {other}"),
        }
    }
}
