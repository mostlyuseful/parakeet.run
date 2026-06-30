"""GPU buffer manager for Vulkan compute pipelines.

Provides allocation, tracking, and reuse of host-visible device buffers
for the standalone Vulkan encoder backend.

Phase 1: backend.vulkan-encoder-backend
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import vulkan as vk


def _find_mem_type(
    physical_device: object,
    type_filter: int,
    props: int,
) -> int:
    mp = vk.vkGetPhysicalDeviceMemoryProperties(physical_device)
    for i in range(mp.memoryTypeCount):
        if (type_filter & (1 << i)) and (mp.memoryTypes[i].propertyFlags & props) == props:
            return i
    raise RuntimeError("No suitable memory type")


@dataclass
class GpuBuffer:
    """A single Vulkan buffer + device memory allocation."""

    buffer: object  # VkBuffer
    memory: object  # VkDeviceMemory
    size: int
    mapped: object | None = None  # cffi buffer for host access (if host-visible)

    def write(self, data: np.ndarray):
        """Write numpy array to this buffer (must be host-visible)."""
        if self.mapped is None:
            raise RuntimeError("Buffer is not host-mapped")
        arr = np.ascontiguousarray(data, dtype=np.float32)
        if arr.nbytes > self.size:
            raise ValueError(f"Data size {arr.nbytes} exceeds buffer size {self.size}")
        memoryview(self.mapped).cast("B")[: arr.nbytes] = arr.tobytes()

    def read(self, shape: tuple) -> np.ndarray:
        """Read buffer contents as float32 numpy array."""
        return self.read_view(shape).copy()

    def read_view(self, shape: tuple) -> np.ndarray:
        """Return a zero-copy float32 ndarray view into mapped buffer contents."""
        if self.mapped is None:
            raise RuntimeError("Buffer is not host-mapped")
        count = int(np.prod(shape))
        return np.frombuffer(self.mapped, dtype=np.float32, count=count).reshape(shape)

    def read_flat(self, count: int) -> np.ndarray:
        """Read flat float32 array."""
        if self.mapped is None:
            raise RuntimeError("Buffer is not host-mapped")
        return np.frombuffer(self.mapped, dtype=np.float32, count=count).copy()


class BufferManager:
    """Manages allocation and lifecycle of Vulkan GPU buffers."""

    def __init__(self, device: object, physical_device: object):
        self._device = device
        self._pd = physical_device
        self._buffers: list[GpuBuffer] = []

    def create(self, size: int) -> GpuBuffer:
        """Create a host-visible, host-coherent storage buffer."""
        ci = vk.VkBufferCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            size=size,
            usage=vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            sharingMode=vk.VK_SHARING_MODE_EXCLUSIVE,
        )
        buf = vk.vkCreateBuffer(self._device, ci, None)
        reqs = vk.vkGetBufferMemoryRequirements(self._device, buf)
        mem_props = vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
        mi = _find_mem_type(self._pd, reqs.memoryTypeBits, mem_props)
        ai = vk.VkMemoryAllocateInfo(
            sType=vk.VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            allocationSize=reqs.size,
            memoryTypeIndex=mi,
        )
        mem = vk.vkAllocateMemory(self._device, ai, None)
        vk.vkBindBufferMemory(self._device, buf, mem, 0)
        mapped = vk.vkMapMemory(self._device, mem, 0, size, 0)
        gb = GpuBuffer(buffer=buf, memory=mem, size=size, mapped=mapped)
        self._buffers.append(gb)
        return gb

    def create_from(self, data: np.ndarray) -> GpuBuffer:
        """Create buffer and upload data."""
        arr = np.ascontiguousarray(data, dtype=np.float32)
        gb = self.create(arr.nbytes)
        gb.write(arr)
        return gb

    def create_zero(self, size: int) -> GpuBuffer:
        """Create zero-initialized buffer."""
        gb = self.create(size)
        memoryview(gb.mapped).cast("B")[:size] = b"\x00" * size
        return gb

    def destroy_all(self):
        """Free all buffers."""
        for gb in self._buffers:
            if gb.mapped is not None:
                vk.vkUnmapMemory(self._device, gb.memory)
            vk.vkDestroyBuffer(self._device, gb.buffer, None)
            vk.vkFreeMemory(self._device, gb.memory, None)
        self._buffers.clear()

    @property
    def device(self) -> object:
        return self._device
