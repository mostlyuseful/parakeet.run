"""Reusable Vulkan context helpers for standalone runtime code."""

from __future__ import annotations

from dataclasses import dataclass

import vulkan as vk


@dataclass
class VkCtx:
    instance: object
    physical_device: object
    device: object
    queue: object
    queue_family_index: int
    command_pool: object
    descriptor_pool: object


def create_context(*, print_device: bool = True) -> VkCtx:
    app_info = vk.VkApplicationInfo(
        sType=vk.VK_STRUCTURE_TYPE_APPLICATION_INFO,
        pApplicationName="parakeet-run",
        applicationVersion=vk.VK_MAKE_VERSION(1, 0, 0),
        engineVersion=vk.VK_MAKE_VERSION(1, 0, 0),
        apiVersion=vk.VK_MAKE_VERSION(1, 0, 0),
    )
    inst_info = vk.VkInstanceCreateInfo(sType=vk.VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, pApplicationInfo=app_info)
    instance = vk.vkCreateInstance(inst_info, None)

    devices = vk.vkEnumeratePhysicalDevices(instance)
    if not devices:
        raise RuntimeError("No Vulkan devices")
    pd = devices[0]
    props = vk.vkGetPhysicalDeviceProperties(pd)
    if print_device:
        print(f"  GPU: {props.deviceName}")

    qfs = vk.vkGetPhysicalDeviceQueueFamilyProperties(pd)
    qi = next(i for i, qf in enumerate(qfs) if qf.queueFlags & vk.VK_QUEUE_COMPUTE_BIT)

    qinfo = vk.VkDeviceQueueCreateInfo(
        sType=vk.VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        queueFamilyIndex=qi,
        queueCount=1,
        pQueuePriorities=[1.0],
    )
    dev_info = vk.VkDeviceCreateInfo(
        sType=vk.VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        queueCreateInfoCount=1,
        pQueueCreateInfos=[qinfo],
    )
    device = vk.vkCreateDevice(pd, dev_info, None)
    queue = vk.vkGetDeviceQueue(device, qi, 0)

    cp_info = vk.VkCommandPoolCreateInfo(
        sType=vk.VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        queueFamilyIndex=qi,
        flags=vk.VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
    )
    command_pool = vk.vkCreateCommandPool(device, cp_info, None)

    pool_size = vk.VkDescriptorPoolSize(type=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptorCount=4096)
    dp_info = vk.VkDescriptorPoolCreateInfo(
        sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        maxSets=1024,
        poolSizeCount=1,
        pPoolSizes=[pool_size],
    )
    descriptor_pool = vk.vkCreateDescriptorPool(device, dp_info, None)

    return VkCtx(instance, pd, device, queue, qi, command_pool, descriptor_pool)


def destroy_context(ctx: VkCtx) -> None:
    vk.vkDestroyDescriptorPool(ctx.device, ctx.descriptor_pool, None)
    vk.vkDestroyCommandPool(ctx.device, ctx.command_pool, None)
    vk.vkDestroyDevice(ctx.device, None)
    vk.vkDestroyInstance(ctx.instance, None)
