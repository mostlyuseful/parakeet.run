"""Single-MatMul Vulkan POC — Phase 1 of standalone Vulkan encoder backend.

Direct Vulkan compute via the Python 'vulkan' package (cffi bindings).
Uses host-visible coherent memory for all buffers (no staging).

CRITICAL: Vulkan structs must NOT be created inline in list literals —
the cffi bindings can prematurely GC them. Always assign structs to
named variables before passing to Vulkan API calls.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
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


def create_context() -> VkCtx:
    app_info = vk.VkApplicationInfo(
        sType=vk.VK_STRUCTURE_TYPE_APPLICATION_INFO,
        pApplicationName="vk-poc",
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


def destroy_context(ctx: VkCtx):
    vk.vkDestroyDescriptorPool(ctx.device, ctx.descriptor_pool, None)
    vk.vkDestroyCommandPool(ctx.device, ctx.command_pool, None)
    vk.vkDestroyDevice(ctx.device, None)
    vk.vkDestroyInstance(ctx.instance, None)


# ── host-visible buffers ──────────────────────────────────────────────────


def _find_mem_type(ctx: VkCtx, type_filter: int, props: int) -> int:
    mp = vk.vkGetPhysicalDeviceMemoryProperties(ctx.physical_device)
    for i in range(mp.memoryTypeCount):
        if (type_filter & (1 << i)) and (mp.memoryTypes[i].propertyFlags & props) == props:
            return i
    raise RuntimeError("No suitable memory type")


def _make_buf(ctx: VkCtx, size: int) -> tuple:
    ci = vk.VkBufferCreateInfo(
        sType=vk.VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        size=size,
        usage=vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        sharingMode=vk.VK_SHARING_MODE_EXCLUSIVE,
    )
    buf = vk.vkCreateBuffer(ctx.device, ci, None)
    reqs = vk.vkGetBufferMemoryRequirements(ctx.device, buf)
    mem_props = vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
    mi = _find_mem_type(ctx, reqs.memoryTypeBits, mem_props)
    ai = vk.VkMemoryAllocateInfo(
        sType=vk.VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        allocationSize=reqs.size,
        memoryTypeIndex=mi,
    )
    mem = vk.vkAllocateMemory(ctx.device, ai, None)
    vk.vkBindBufferMemory(ctx.device, buf, mem, 0)
    mapped = vk.vkMapMemory(ctx.device, mem, 0, size, 0)
    return buf, mem, mapped


def _free_buf(ctx: VkCtx, buf, mem):
    vk.vkUnmapMemory(ctx.device, mem)
    vk.vkDestroyBuffer(ctx.device, buf, None)
    vk.vkFreeMemory(ctx.device, mem, None)


# ── pipeline ──────────────────────────────────────────────────────────────


@dataclass
class MatMulPipeline:
    ctx: VkCtx
    pipeline: object
    layout: object
    ds_layout: object
    ds_expand: object  # descriptor set for expand (A, W_exp, T)
    ds_contract: object  # descriptor set for contract (T, W_out, Y)
    shader: object


@dataclass
class SiluPipeline:
    ctx: VkCtx
    pipeline: object
    layout: object
    ds_layout: object
    ds: object
    shader: object


@dataclass
class LayerNormPipeline:
    ctx: VkCtx
    pipeline: object
    layout: object
    ds_layout: object
    ds: object
    shader: object


@dataclass
class ElementwisePipeline:
    ctx: VkCtx
    pipeline: object
    layout: object
    ds_layout: object
    ds_add: object  # for residual adds (x + y)
    ds_glu: object  # for GLU gating (sigmoid(gate) * act)
    shader: object


@dataclass
class SoftmaxPipeline:
    ctx: VkCtx
    pipeline: object
    layout: object
    ds_layout: object
    ds: object
    shader: object


class ConvPipeline:  # depthwise conv, not a dataclass since we may expand it
    ctx: VkCtx
    pipeline: object
    layout: object
    ds_layout: object
    ds: object
    shader: object

    def __init__(self, ctx, pipeline, layout, ds_layout, ds, shader):
        self.ctx = ctx
        self.pipeline = pipeline
        self.layout = layout
        self.ds_layout = ds_layout
        self.ds = ds
        self.shader = shader


def create_pipeline(ctx: VkCtx) -> MatMulPipeline:
    with open(".tmp/vulkan_matmul.spv", "rb") as f:
        code = f.read()
    sm_info = vk.VkShaderModuleCreateInfo(
        sType=vk.VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        codeSize=len(code),
        pCode=code,
    )
    shader = vk.vkCreateShaderModule(ctx.device, sm_info, None)

    # Descriptor set layout: 3 storage buffers (A, B, Y)
    bindings = [
        vk.VkDescriptorSetLayoutBinding(
            binding=i,
            descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptorCount=1,
            stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT,
        )
        for i in range(3)
    ]
    dsl_info = vk.VkDescriptorSetLayoutCreateInfo(
        sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        bindingCount=3,
        pBindings=bindings,
    )
    ds_layout = vk.vkCreateDescriptorSetLayout(ctx.device, dsl_info, None)

    # Pipeline layout with push constants (M, N, K, batches as uint32[4])
    push_range = vk.VkPushConstantRange(stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT, offset=0, size=16)
    pl_info = vk.VkPipelineLayoutCreateInfo(
        sType=vk.VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        setLayoutCount=1,
        pSetLayouts=[ds_layout],
        pushConstantRangeCount=1,
        pPushConstantRanges=[push_range],
    )
    layout = vk.vkCreatePipelineLayout(ctx.device, pl_info, None)

    # Compute pipeline
    stage_info = vk.VkPipelineShaderStageCreateInfo(
        sType=vk.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        stage=vk.VK_SHADER_STAGE_COMPUTE_BIT,
        module=shader,
        pName="main",
    )
    pipe_info = vk.VkComputePipelineCreateInfo(
        sType=vk.VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        stage=stage_info,
        layout=layout,
    )
    pipes = vk.vkCreateComputePipelines(ctx.device, 0, 1, [pipe_info], None)
    pipeline = pipes[0]

    # Allocate two descriptor sets for MatMul (expand + contract)
    ds_alloc = vk.VkDescriptorSetAllocateInfo(
        sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        descriptorPool=ctx.descriptor_pool,
        descriptorSetCount=2,
        pSetLayouts=[ds_layout, ds_layout],
    )
    dsets = vk.vkAllocateDescriptorSets(ctx.device, ds_alloc, None)

    return MatMulPipeline(ctx, pipeline, layout, ds_layout, dsets[0], dsets[1], shader)


def destroy_pipeline(p: MatMulPipeline):
    vk.vkDestroyPipeline(p.ctx.device, p.pipeline, None)
    vk.vkDestroyPipelineLayout(p.ctx.device, p.layout, None)
    vk.vkDestroyDescriptorSetLayout(p.ctx.device, p.ds_layout, None)
    vk.vkDestroyShaderModule(p.ctx.device, p.shader, None)


# ── matmul ────────────────────────────────────────────────────────────────


def vulkan_matmul(pipeline: MatMulPipeline, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(a, dtype=np.float32)
    b = np.ascontiguousarray(b, dtype=np.float32)
    M, K = a.shape
    K2, N = b.shape
    if K != K2:
        raise ValueError(f"Inner dim mismatch: {a.shape} vs {b.shape}")
    ctx = pipeline.ctx

    sz_a, sz_b, sz_y = a.nbytes, b.nbytes, M * N * 4
    buf_a, mem_a, map_a = _make_buf(ctx, sz_a)
    buf_b, mem_b, map_b = _make_buf(ctx, sz_b)
    buf_y, mem_y, map_y = _make_buf(ctx, sz_y)

    # Write data via memoryview (mapped buffer supports the buffer protocol)
    memoryview(map_a).cast("B")[:sz_a] = a.tobytes()
    memoryview(map_b).cast("B")[:sz_b] = b.tobytes()
    # Zero the output buffer before dispatch
    memoryview(map_y).cast("B")[:sz_y] = b"\x00" * sz_y

    # Write descriptors (use exact sizes; VK_WHOLE_SIZE overflows Python binding)
    d_a = vk.VkDescriptorBufferInfo(buffer=buf_a, offset=0, range=sz_a)
    d_b = vk.VkDescriptorBufferInfo(buffer=buf_b, offset=0, range=sz_b)
    d_y = vk.VkDescriptorBufferInfo(buffer=buf_y, offset=0, range=sz_y)
    w_a = vk.VkWriteDescriptorSet(
        sType=vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        dstSet=pipeline.ds_expand,
        dstBinding=0,
        dstArrayElement=0,
        descriptorCount=1,
        descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        pBufferInfo=[d_a],
    )
    w_b = vk.VkWriteDescriptorSet(
        sType=vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        dstSet=pipeline.ds_expand,
        dstBinding=1,
        dstArrayElement=0,
        descriptorCount=1,
        descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        pBufferInfo=[d_b],
    )
    w_y = vk.VkWriteDescriptorSet(
        sType=vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        dstSet=pipeline.ds_expand,
        dstBinding=2,
        dstArrayElement=0,
        descriptorCount=1,
        descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        pBufferInfo=[d_y],
    )
    vk.vkUpdateDescriptorSets(ctx.device, 3, [w_a, w_b, w_y], 0, None)

    # Command buffer
    cb_alloc = vk.VkCommandBufferAllocateInfo(
        sType=vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        commandPool=ctx.command_pool,
        level=vk.VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        commandBufferCount=1,
    )
    cmd = vk.vkAllocateCommandBuffers(ctx.device, cb_alloc, None)[0]

    begin_info = vk.VkCommandBufferBeginInfo(sType=vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO)
    vk.vkBeginCommandBuffer(cmd, begin_info)
    vk.vkCmdBindPipeline(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.pipeline)
    vk.vkCmdBindDescriptorSets(
        cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.layout, 0, 1, [pipeline.ds_expand], 0, None
    )
    # Push constants: shader expects {M, N, K, batches} (see GLSL layout)
    import vulkan as _vk

    shape_arr = _vk.ffi.new("uint32_t[]", [M, N, K, 1])
    vk.vkCmdPushConstants(cmd, pipeline.layout, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, shape_arr)
    # Dispatch: gx=col_workgroup, gy=row_workgroup → (ceil(N/16), ceil(M/16), 1)
    vk.vkCmdDispatch(cmd, (N + 15) // 16, (M + 15) // 16, 1)
    vk.vkEndCommandBuffer(cmd)

    # Submit
    fence_info = vk.VkFenceCreateInfo(sType=vk.VK_STRUCTURE_TYPE_FENCE_CREATE_INFO)
    fence = vk.vkCreateFence(ctx.device, fence_info, None)
    submit_info = vk.VkSubmitInfo(sType=vk.VK_STRUCTURE_TYPE_SUBMIT_INFO, commandBufferCount=1, pCommandBuffers=[cmd])
    vk.vkQueueSubmit(ctx.queue, 1, [submit_info], fence)
    vk.vkWaitForFences(ctx.device, 1, [fence], vk.VK_TRUE, 10_000_000_000)
    vk.vkQueueWaitIdle(ctx.queue)  # Ensure all writes are visible to host

    # Read result
    result = np.frombuffer(map_y, dtype=np.float32, count=M * N).reshape(M, N).copy()

    # Cleanup
    vk.vkDestroyFence(ctx.device, fence, None)
    vk.vkFreeCommandBuffers(ctx.device, ctx.command_pool, 1, [cmd])
    _free_buf(ctx, buf_a, mem_a)
    _free_buf(ctx, buf_b, mem_b)
    _free_buf(ctx, buf_y, mem_y)

    return result


# ── SiLU pipeline ──────────────────────────────────────────────────────────


def create_silu_pipeline(ctx: VkCtx) -> SiluPipeline:
    with open(".tmp/vulkan_silu.spv", "rb") as f:
        code = f.read()
    sm_info = vk.VkShaderModuleCreateInfo(
        sType=vk.VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        codeSize=len(code),
        pCode=code,
    )
    shader = vk.vkCreateShaderModule(ctx.device, sm_info, None)

    bindings = [
        vk.VkDescriptorSetLayoutBinding(
            binding=0,
            descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptorCount=1,
            stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT,
        ),
        vk.VkDescriptorSetLayoutBinding(
            binding=1,
            descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptorCount=1,
            stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT,
        ),
    ]
    dsl_info = vk.VkDescriptorSetLayoutCreateInfo(
        sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        bindingCount=2,
        pBindings=bindings,
    )
    ds_layout = vk.vkCreateDescriptorSetLayout(ctx.device, dsl_info, None)

    push_range = vk.VkPushConstantRange(stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT, offset=0, size=4)
    pl_info = vk.VkPipelineLayoutCreateInfo(
        sType=vk.VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        setLayoutCount=1,
        pSetLayouts=[ds_layout],
        pushConstantRangeCount=1,
        pPushConstantRanges=[push_range],
    )
    layout = vk.vkCreatePipelineLayout(ctx.device, pl_info, None)

    stage_info = vk.VkPipelineShaderStageCreateInfo(
        sType=vk.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        stage=vk.VK_SHADER_STAGE_COMPUTE_BIT,
        module=shader,
        pName="main",
    )
    pipe_info = vk.VkComputePipelineCreateInfo(
        sType=vk.VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        stage=stage_info,
        layout=layout,
    )
    pipes = vk.vkCreateComputePipelines(ctx.device, 0, 1, [pipe_info], None)
    pipeline = pipes[0]

    ds_alloc = vk.VkDescriptorSetAllocateInfo(
        sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        descriptorPool=ctx.descriptor_pool,
        descriptorSetCount=1,
        pSetLayouts=[ds_layout],
    )
    ds = vk.vkAllocateDescriptorSets(ctx.device, ds_alloc, None)[0]

    return SiluPipeline(ctx, pipeline, layout, ds_layout, ds, shader)


def destroy_silu_pipeline(p: SiluPipeline):
    vk.vkDestroyPipeline(p.ctx.device, p.pipeline, None)
    vk.vkDestroyPipelineLayout(p.ctx.device, p.layout, None)
    vk.vkDestroyDescriptorSetLayout(p.ctx.device, p.ds_layout, None)
    vk.vkDestroyShaderModule(p.ctx.device, p.shader, None)


# ── chained FFN1 ──────────────────────────────────────────────────────────


def ffn1_forward(
    mm: MatMulPipeline,
    silu: SiluPipeline,
    x: np.ndarray,
    w_exp: np.ndarray,
    w_out: np.ndarray,
) -> np.ndarray:
    """FFN1: MatMul(x, w_exp) → SiLU → MatMul(result, w_out).

    All in a single command buffer with device-resident intermediates.
    Weights can be pre-uploaded (resident).

    Args:
        x: [M, K] input activation
        w_exp: [K, N] expansion weight
        w_out: [N, K] contraction weight
    Returns:
        y: [M, K] output after SiLU gating + contraction
    """
    x = np.ascontiguousarray(x, dtype=np.float32)
    w_exp = np.ascontiguousarray(w_exp, dtype=np.float32)
    w_out = np.ascontiguousarray(w_out, dtype=np.float32)

    M, K = x.shape
    K2, N = w_exp.shape
    N2, K3 = w_out.shape
    if K != K2 or N != N2 or K != K3:
        raise ValueError(f"Shape mismatch: x={x.shape}, w_exp={w_exp.shape}, w_out={w_out.shape}")

    ctx = mm.ctx
    import vulkan as _vk

    # Allocate buffers
    sz_x, sz_w1, sz_t, sz_w2, sz_y = x.nbytes, w_exp.nbytes, M * N * 4, w_out.nbytes, M * K * 4
    buf_x, mem_x, map_x = _make_buf(ctx, sz_x)
    buf_w1, mem_w1, map_w1 = _make_buf(ctx, sz_w1)
    buf_t, mem_t, _ = _make_buf(ctx, sz_t)  # intermediate (device-only, no host read)
    buf_w2, mem_w2, map_w2 = _make_buf(ctx, sz_w2)
    buf_y, mem_y, map_y = _make_buf(ctx, sz_y)

    # Upload inputs and weights
    memoryview(map_x).cast("B")[:sz_x] = x.tobytes()
    memoryview(map_w1).cast("B")[:sz_w1] = w_exp.tobytes()
    memoryview(map_w2).cast("B")[:sz_w2] = w_out.tobytes()
    memoryview(map_y).cast("B")[:sz_y] = b"\x00" * sz_y

    # Descriptor set 0 (MatMul expand): buf_t is output
    d_a1 = vk.VkDescriptorBufferInfo(buffer=buf_x, offset=0, range=sz_x)
    d_b1 = vk.VkDescriptorBufferInfo(buffer=buf_w1, offset=0, range=sz_w1)
    d_y1 = vk.VkDescriptorBufferInfo(buffer=buf_t, offset=0, range=sz_t)
    w_a1 = vk.VkWriteDescriptorSet(
        sType=vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        dstSet=mm.ds_expand,
        dstBinding=0,
        dstArrayElement=0,
        descriptorCount=1,
        descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        pBufferInfo=[d_a1],
    )
    w_b1 = vk.VkWriteDescriptorSet(
        sType=vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        dstSet=mm.ds_expand,
        dstBinding=1,
        dstArrayElement=0,
        descriptorCount=1,
        descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        pBufferInfo=[d_b1],
    )
    w_y1 = vk.VkWriteDescriptorSet(
        sType=vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        dstSet=mm.ds_expand,
        dstBinding=2,
        dstArrayElement=0,
        descriptorCount=1,
        descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        pBufferInfo=[d_y1],
    )
    vk.vkUpdateDescriptorSets(ctx.device, 3, [w_a1, w_b1, w_y1], 0, None)

    # Descriptor set for SiLU: buf_t is input, buf_t (same) is output (in-place)
    d_x_silu = vk.VkDescriptorBufferInfo(buffer=buf_t, offset=0, range=sz_t)
    d_y_silu = vk.VkDescriptorBufferInfo(buffer=buf_t, offset=0, range=sz_t)
    w_x_silu = vk.VkWriteDescriptorSet(
        sType=vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        dstSet=silu.ds,
        dstBinding=0,
        dstArrayElement=0,
        descriptorCount=1,
        descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        pBufferInfo=[d_x_silu],
    )
    w_y_silu = vk.VkWriteDescriptorSet(
        sType=vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        dstSet=silu.ds,
        dstBinding=1,
        dstArrayElement=0,
        descriptorCount=1,
        descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        pBufferInfo=[d_y_silu],
    )
    vk.vkUpdateDescriptorSets(ctx.device, 2, [w_x_silu, w_y_silu], 0, None)

    # Descriptor set for MatMul contract: buf_t is input, buf_w2 is weight
    d_a2 = vk.VkDescriptorBufferInfo(buffer=buf_t, offset=0, range=sz_t)
    d_b2 = vk.VkDescriptorBufferInfo(buffer=buf_w2, offset=0, range=sz_w2)
    d_y2 = vk.VkDescriptorBufferInfo(buffer=buf_y, offset=0, range=sz_y)
    w_a2 = vk.VkWriteDescriptorSet(
        sType=vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        dstSet=mm.ds_contract,
        dstBinding=0,
        dstArrayElement=0,
        descriptorCount=1,
        descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        pBufferInfo=[d_a2],
    )
    w_b2 = vk.VkWriteDescriptorSet(
        sType=vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        dstSet=mm.ds_contract,
        dstBinding=1,
        dstArrayElement=0,
        descriptorCount=1,
        descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        pBufferInfo=[d_b2],
    )
    w_y2 = vk.VkWriteDescriptorSet(
        sType=vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        dstSet=mm.ds_contract,
        dstBinding=2,
        dstArrayElement=0,
        descriptorCount=1,
        descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        pBufferInfo=[d_y2],
    )
    # Note: we update the same mm.ds_contract descriptor set with new buffer bindings

    # Command buffer
    cb_alloc = vk.VkCommandBufferAllocateInfo(
        sType=vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        commandPool=ctx.command_pool,
        level=vk.VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        commandBufferCount=1,
    )
    cmd = vk.vkAllocateCommandBuffers(ctx.device, cb_alloc, None)[0]

    begin_info = vk.VkCommandBufferBeginInfo(sType=vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO)
    vk.vkBeginCommandBuffer(cmd, begin_info)

    # Step 1: MatMul expand (x @ w_exp → t)
    vk.vkCmdBindPipeline(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, mm.pipeline)
    vk.vkCmdBindDescriptorSets(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, mm.layout, 0, 1, [mm.ds_expand], 0, None)
    shape1 = _vk.ffi.new("uint32_t[]", [M, N, K, 1])
    vk.vkCmdPushConstants(cmd, mm.layout, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, shape1)
    vk.vkCmdDispatch(cmd, (N + 15) // 16, (M + 15) // 16, 1)

    # Barrier: MatMul write → SiLU read
    barrier1 = vk.VkMemoryBarrier(
        sType=vk.VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        srcAccessMask=vk.VK_ACCESS_SHADER_WRITE_BIT,
        dstAccessMask=vk.VK_ACCESS_SHADER_READ_BIT,
    )
    vk.vkCmdPipelineBarrier(
        cmd,
        vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0,
        1,
        [barrier1],
        0,
        None,
        0,
        None,
    )

    # Step 2: SiLU (in-place on buf_t)
    vk.vkCmdBindPipeline(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, silu.pipeline)
    vk.vkCmdBindDescriptorSets(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, silu.layout, 0, 1, [silu.ds], 0, None)
    shape_silu = _vk.ffi.new("uint32_t[]", [M * N])
    vk.vkCmdPushConstants(cmd, silu.layout, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, shape_silu)
    vk.vkCmdDispatch(cmd, (M * N + 255) // 256, 1, 1)

    # Barrier: SiLU write → MatMul read
    barrier2 = vk.VkMemoryBarrier(
        sType=vk.VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        srcAccessMask=vk.VK_ACCESS_SHADER_WRITE_BIT,
        dstAccessMask=vk.VK_ACCESS_SHADER_READ_BIT,
    )
    vk.vkCmdPipelineBarrier(
        cmd,
        vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0,
        1,
        [barrier2],
        0,
        None,
        0,
        None,
    )

    # Step 3: MatMul contract (buf_t @ w_out → y) — rebind mm.ds_contract with new buffer bindings
    vk.vkUpdateDescriptorSets(ctx.device, 3, [w_a2, w_b2, w_y2], 0, None)
    vk.vkCmdBindPipeline(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, mm.pipeline)
    vk.vkCmdBindDescriptorSets(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, mm.layout, 0, 1, [mm.ds_contract], 0, None)
    shape2 = _vk.ffi.new("uint32_t[]", [M, K, N, 1])
    vk.vkCmdPushConstants(cmd, mm.layout, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, shape2)
    vk.vkCmdDispatch(cmd, (K + 15) // 16, (M + 15) // 16, 1)

    vk.vkEndCommandBuffer(cmd)

    # Submit
    fence_info = vk.VkFenceCreateInfo(sType=vk.VK_STRUCTURE_TYPE_FENCE_CREATE_INFO)
    fence = vk.vkCreateFence(ctx.device, fence_info, None)
    submit_info = vk.VkSubmitInfo(sType=vk.VK_STRUCTURE_TYPE_SUBMIT_INFO, commandBufferCount=1, pCommandBuffers=[cmd])
    vk.vkQueueSubmit(ctx.queue, 1, [submit_info], fence)
    vk.vkWaitForFences(ctx.device, 1, [fence], vk.VK_TRUE, 10_000_000_000)
    vk.vkQueueWaitIdle(ctx.queue)

    result = np.frombuffer(map_y, dtype=np.float32, count=M * K).reshape(M, K).copy()

    vk.vkDestroyFence(ctx.device, fence, None)
    vk.vkFreeCommandBuffers(ctx.device, ctx.command_pool, 1, [cmd])
    for buf, mem in [(buf_x, mem_x), (buf_w1, mem_w1), (buf_t, mem_t), (buf_w2, mem_w2), (buf_y, mem_y)]:
        _free_buf(ctx, buf, mem)

    return result


# ── LayerNorm pipeline ───────────────────────────────────────────────────


def create_layernorm_pipeline(ctx: VkCtx) -> LayerNormPipeline:
    with open("tools/vulkan_shaders/vulkan_layernorm.spv", "rb") as f:
        code = f.read()
    sm_info = vk.VkShaderModuleCreateInfo(
        sType=vk.VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        codeSize=len(code),
        pCode=code,
    )
    shader = vk.vkCreateShaderModule(ctx.device, sm_info, None)

    bindings = [
        vk.VkDescriptorSetLayoutBinding(
            binding=i,
            descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptorCount=1,
            stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT,
        )
        for i in range(4)
    ]
    dsl_info = vk.VkDescriptorSetLayoutCreateInfo(
        sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        bindingCount=4,
        pBindings=bindings,
    )
    ds_layout = vk.vkCreateDescriptorSetLayout(ctx.device, dsl_info, None)

    push_range = vk.VkPushConstantRange(stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT, offset=0, size=12)
    pl_info = vk.VkPipelineLayoutCreateInfo(
        sType=vk.VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        setLayoutCount=1,
        pSetLayouts=[ds_layout],
        pushConstantRangeCount=1,
        pPushConstantRanges=[push_range],
    )
    layout = vk.vkCreatePipelineLayout(ctx.device, pl_info, None)

    stage_info = vk.VkPipelineShaderStageCreateInfo(
        sType=vk.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        stage=vk.VK_SHADER_STAGE_COMPUTE_BIT,
        module=shader,
        pName="main",
    )
    pipe_info = vk.VkComputePipelineCreateInfo(
        sType=vk.VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        stage=stage_info,
        layout=layout,
    )
    pipes = vk.vkCreateComputePipelines(ctx.device, 0, 1, [pipe_info], None)
    pipeline = pipes[0]

    ds_alloc = vk.VkDescriptorSetAllocateInfo(
        sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        descriptorPool=ctx.descriptor_pool,
        descriptorSetCount=1,
        pSetLayouts=[ds_layout],
    )
    ds = vk.vkAllocateDescriptorSets(ctx.device, ds_alloc, None)[0]

    return LayerNormPipeline(ctx, pipeline, layout, ds_layout, ds, shader)


def destroy_layernorm_pipeline(p: LayerNormPipeline):
    vk.vkDestroyPipeline(p.ctx.device, p.pipeline, None)
    vk.vkDestroyPipelineLayout(p.ctx.device, p.layout, None)
    vk.vkDestroyDescriptorSetLayout(p.ctx.device, p.ds_layout, None)
    vk.vkDestroyShaderModule(p.ctx.device, p.shader, None)


# ── chained Norm+FFN1 ────────────────────────────────────────────────────


def norm_ffn1_forward(
    ln: LayerNormPipeline,
    mm: MatMulPipeline,
    silu: SiluPipeline,
    x: np.ndarray,
    norm_weight: np.ndarray,
    norm_bias: np.ndarray,
    w_exp: np.ndarray,
    w_out: np.ndarray,
) -> np.ndarray:
    """LayerNorm(x) → MatMul → SiLU → MatMul in single command buffer."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    norm_weight = np.ascontiguousarray(norm_weight, dtype=np.float32)
    norm_bias = np.ascontiguousarray(norm_bias, dtype=np.float32)
    w_exp = np.ascontiguousarray(w_exp, dtype=np.float32)
    w_out = np.ascontiguousarray(w_out, dtype=np.float32)

    M, H = x.shape
    H2, F = w_exp.shape
    F2, H3 = w_out.shape
    if H != H2 or F != F2 or H != H3:
        raise ValueError("Shape mismatch")
    if norm_weight.shape != (H,) or norm_bias.shape != (H,):
        raise ValueError("Norm weight/bias shape mismatch")

    ctx = ln.ctx
    import struct as _struct

    import vulkan as _vk

    # Allocate buffers
    sz_x, sz_nw, sz_nb = x.nbytes, norm_weight.nbytes, norm_bias.nbytes
    sz_xn = M * H * 4  # normalized output
    sz_t = M * F * 4  # MatMul expand output
    sz_w1, sz_w2 = w_exp.nbytes, w_out.nbytes
    sz_y = M * H * 4

    buf_x, mem_x, map_x = _make_buf(ctx, sz_x)
    buf_nw, mem_nw, map_nw = _make_buf(ctx, sz_nw)
    buf_nb, mem_nb, map_nb = _make_buf(ctx, sz_nb)
    buf_xn, mem_xn, _ = _make_buf(ctx, sz_xn)
    buf_t, mem_t, _ = _make_buf(ctx, sz_t)
    buf_w1, mem_w1, map_w1 = _make_buf(ctx, sz_w1)
    buf_w2, mem_w2, map_w2 = _make_buf(ctx, sz_w2)
    buf_y, mem_y, map_y = _make_buf(ctx, sz_y)

    memoryview(map_x).cast("B")[:sz_x] = x.tobytes()
    memoryview(map_nw).cast("B")[:sz_nw] = norm_weight.tobytes()
    memoryview(map_nb).cast("B")[:sz_nb] = norm_bias.tobytes()
    memoryview(map_w1).cast("B")[:sz_w1] = w_exp.tobytes()
    memoryview(map_w2).cast("B")[:sz_w2] = w_out.tobytes()
    memoryview(map_y).cast("B")[:sz_y] = b"\x00" * sz_y

    # Descriptors: LayerNorm
    for i, (buf, sz) in enumerate([(buf_x, sz_x), (buf_nw, sz_nw), (buf_nb, sz_nb), (buf_xn, sz_xn)]):
        d = vk.VkDescriptorBufferInfo(buffer=buf, offset=0, range=sz)
        w = vk.VkWriteDescriptorSet(
            sType=vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            dstSet=ln.ds,
            dstBinding=i,
            dstArrayElement=0,
            descriptorCount=1,
            descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            pBufferInfo=[d],
        )
        vk.vkUpdateDescriptorSets(ctx.device, 1, [w], 0, None)

    # Descriptors: MatMul expand (buf_xn → buf_t)
    _write_mm_ds(ctx, mm.ds_expand, buf_xn, sz_xn, buf_w1, sz_w1, buf_t, sz_t)
    # Descriptors: SiLU (buf_t → buf_t, in-place)
    _write_silu_ds(ctx, silu.ds, buf_t, sz_t)
    # Descriptors: MatMul contract (buf_t → buf_y)
    _write_mm_ds(ctx, mm.ds_contract, buf_t, sz_t, buf_w2, sz_w2, buf_y, sz_y)

    # Command buffer
    cb_alloc = vk.VkCommandBufferAllocateInfo(
        sType=vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        commandPool=ctx.command_pool,
        level=vk.VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        commandBufferCount=1,
    )
    cmd = vk.vkAllocateCommandBuffers(ctx.device, cb_alloc, None)[0]
    vk.vkBeginCommandBuffer(cmd, vk.VkCommandBufferBeginInfo(sType=vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO))

    # 1. LayerNorm
    vk.vkCmdBindPipeline(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, ln.pipeline)
    vk.vkCmdBindDescriptorSets(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, ln.layout, 0, 1, [ln.ds], 0, None)
    pc_ln = _vk.ffi.new("uint8_t[]", _struct.pack("<IIf", M, H, 1e-5))
    vk.vkCmdPushConstants(cmd, ln.layout, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, 12, pc_ln)
    vk.vkCmdDispatch(cmd, M, 1, 1)

    # Barrier
    _barrier(cmd)

    # 2. MatMul expand
    _dispatch_mm(cmd, mm, mm.ds_expand, M, F, H)
    _barrier(cmd)

    # 3. SiLU
    _dispatch_silu(cmd, silu, M * F)
    _barrier(cmd)

    # 4. MatMul contract
    _dispatch_mm(cmd, mm, mm.ds_contract, M, H, F)

    vk.vkEndCommandBuffer(cmd)

    fence = vk.vkCreateFence(ctx.device, vk.VkFenceCreateInfo(sType=vk.VK_STRUCTURE_TYPE_FENCE_CREATE_INFO), None)
    si = vk.VkSubmitInfo(sType=vk.VK_STRUCTURE_TYPE_SUBMIT_INFO, commandBufferCount=1, pCommandBuffers=[cmd])
    vk.vkQueueSubmit(ctx.queue, 1, [si], fence)
    vk.vkWaitForFences(ctx.device, 1, [fence], vk.VK_TRUE, 10_000_000_000)
    vk.vkQueueWaitIdle(ctx.queue)

    result = np.frombuffer(map_y, dtype=np.float32, count=M * H).reshape(M, H).copy()

    vk.vkDestroyFence(ctx.device, fence, None)
    vk.vkFreeCommandBuffers(ctx.device, ctx.command_pool, 1, [cmd])
    bufs = [
        (buf_x, mem_x),
        (buf_nw, mem_nw),
        (buf_nb, mem_nb),
        (buf_xn, mem_xn),
        (buf_t, mem_t),
        (buf_w1, mem_w1),
        (buf_w2, mem_w2),
        (buf_y, mem_y),
    ]
    for buf, mem in bufs:
        _free_buf(ctx, buf, mem)

    return result


# ── helpers ───────────────────────────────────────────────────────────────


def _write_mm_ds(ctx, ds, buf_a, sz_a, buf_b, sz_b, buf_y, sz_y):
    for binding, (buf, sz) in enumerate([(buf_a, sz_a), (buf_b, sz_b), (buf_y, sz_y)]):
        d = vk.VkDescriptorBufferInfo(buffer=buf, offset=0, range=sz)
        w = vk.VkWriteDescriptorSet(
            sType=vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            dstSet=ds,
            dstBinding=binding,
            dstArrayElement=0,
            descriptorCount=1,
            descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            pBufferInfo=[d],
        )
        vk.vkUpdateDescriptorSets(ctx.device, 1, [w], 0, None)


def _write_silu_ds(ctx, ds, buf, sz):
    for binding in range(2):
        d = vk.VkDescriptorBufferInfo(buffer=buf, offset=0, range=sz)
        w = vk.VkWriteDescriptorSet(
            sType=vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            dstSet=ds,
            dstBinding=binding,
            dstArrayElement=0,
            descriptorCount=1,
            descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            pBufferInfo=[d],
        )
        vk.vkUpdateDescriptorSets(ctx.device, 1, [w], 0, None)


def _barrier(cmd):
    b = vk.VkMemoryBarrier(
        sType=vk.VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        srcAccessMask=vk.VK_ACCESS_SHADER_WRITE_BIT,
        dstAccessMask=vk.VK_ACCESS_SHADER_READ_BIT,
    )
    vk.vkCmdPipelineBarrier(
        cmd,
        vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0,
        1,
        [b],
        0,
        None,
        0,
        None,
    )


def _dispatch_mm(cmd, mm, ds, m, n, k):
    import vulkan as _vk

    vk.vkCmdBindPipeline(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, mm.pipeline)
    vk.vkCmdBindDescriptorSets(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, mm.layout, 0, 1, [ds], 0, None)
    shape = _vk.ffi.new("uint32_t[]", [m, n, k, 1])
    vk.vkCmdPushConstants(cmd, mm.layout, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, shape)
    vk.vkCmdDispatch(cmd, (n + 15) // 16, (m + 15) // 16, 1)


def _dispatch_silu(cmd, silu, n):
    import vulkan as _vk

    vk.vkCmdBindPipeline(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, silu.pipeline)
    vk.vkCmdBindDescriptorSets(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, silu.layout, 0, 1, [silu.ds], 0, None)
    shape = _vk.ffi.new("uint32_t[]", [n])
    vk.vkCmdPushConstants(cmd, silu.layout, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, shape)
    vk.vkCmdDispatch(cmd, (n + 255) // 256, 1, 1)


# ── main ──────────────────────────────────────────────────────────────────


def main():
    print("=== Vulkan Compute POC ===")
    ctx = create_context()
    mm = create_pipeline(ctx)
    silu = create_silu_pipeline(ctx)
    print("Pipelines ready.\n")

    rng = np.random.default_rng(42)

    # ── Test 1: single MatMul ──
    M, K, N_mat = 10, 1024, 4096
    a = rng.normal(0, 0.2, (M, K)).astype(np.float32)
    b = rng.normal(0, 0.02, (K, N_mat)).astype(np.float32)
    print(f"Single MatMul: A={a.shape}, B={b.shape}")

    import time

    t0 = time.perf_counter()
    y_np = a @ b
    t_np = time.perf_counter() - t0
    t0 = time.perf_counter()
    y_vk = vulkan_matmul(mm, a, b)
    t_vk = time.perf_counter() - t0
    diff = np.abs(y_np - y_vk).max()
    print(f"  Numpy: {t_np * 1000:.1f}ms  Vulkan: {t_vk * 1000:.1f}ms  Max diff: {diff:.2e}\n")

    # ── Test 2: chained FFN1 ──
    M, H, F = 10, 1024, 4096  # T=10 frames, hidden=1024, ffn=4096
    x = rng.normal(0, 0.2, (M, H)).astype(np.float32)
    w_exp = rng.normal(0, 0.02, (H, F)).astype(np.float32)
    w_out = rng.normal(0, 0.02, (F, H)).astype(np.float32)
    print(f"Chained FFN1: x={x.shape}, W_exp={w_exp.shape}, W_out={w_out.shape}")

    # Numpy reference: SiLU(x @ W_exp) @ W_out
    t0 = time.perf_counter()
    t = x @ w_exp
    t_silu = t / (1.0 + np.exp(-t))  # SiLU
    y_np = t_silu @ w_out
    t_np = time.perf_counter() - t0

    # Vulkan: single command buffer
    t0 = time.perf_counter()
    y_vk = ffn1_forward(mm, silu, x, w_exp, w_out)
    t_vk = time.perf_counter() - t0
    diff = np.abs(y_np - y_vk).max()
    print(f"  Numpy: {t_np * 1000:.1f}ms  Vulkan: {t_vk * 1000:.1f}ms  Max diff: {diff:.2e}")

    if diff < 1e-4:
        print("  ✓ CHAINED FFN1 (MatMul→SiLU→MatMul) == NUMPY")

    # ── Test 3: chained Norm+FFN1 ──
    ln = create_layernorm_pipeline(ctx)
    norm_w = rng.normal(0, 1.0, H).astype(np.float32)
    norm_b = rng.normal(0, 0.1, H).astype(np.float32)
    print("\nChained Norm+FFN1: LN→MatMul→SiLU→MatMul")

    t0 = time.perf_counter()
    m = x.mean(axis=-1, keepdims=True)
    v = x.var(axis=-1, keepdims=True)
    xn = (x - m) / np.sqrt(v + 1e-5) * norm_w + norm_b
    t = xn @ w_exp
    ts = t / (1.0 + np.exp(-t))
    y_np = ts @ w_out
    t_np = time.perf_counter() - t0

    t0 = time.perf_counter()
    y_vk = norm_ffn1_forward(ln, mm, silu, x, norm_w, norm_b, w_exp, w_out)
    t_vk = time.perf_counter() - t0
    diff = np.abs(y_np - y_vk).max()
    print(f"  Numpy: {t_np * 1000:.1f}ms  Vulkan: {t_vk * 1000:.1f}ms  Max diff: {diff:.2e}")
    if diff < 1e-4:
        print("  ✓ NORM+FFN1 == NUMPY")

    destroy_layernorm_pipeline(ln)

    destroy_silu_pipeline(silu)
    destroy_pipeline(mm)
    destroy_context(ctx)


if __name__ == "__main__":
    main()
