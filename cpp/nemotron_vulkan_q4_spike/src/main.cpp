#include <vulkan/vulkan.h>

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <immintrin.h>
#include <iostream>
#include <string>
#include <vector>

// Embedded SPIR‑V
#include "q4_fused_spv.h"

namespace fs = std::filesystem;
using namespace std::chrono;

// ---- tiny helpers -------------------------------------------------------
static std::vector<uint8_t> read_binary(const fs::path& p) {
    std::ifstream in(p, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("cannot open " + p.string());
    std::vector<uint8_t> data(static_cast<size_t>(in.tellg()));
    in.seekg(0);
    in.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size()));
    return data;
}

static std::vector<float> read_floats(const fs::path& p) {
    auto raw = read_binary(p);
    std::vector<float> vals(raw.size() / sizeof(float));
    std::memcpy(vals.data(), raw.data(), raw.size());
    return vals;
}

// ---- Vulkan helper macros & buffer helpers ------------------------------
#define VK_CHECK(call)                                                              \
    do { VkResult __r = (call);                                                     \
        if (__r != VK_SUCCESS) { std::fprintf(stderr, "Vulkan error %d at %s:%d\n",\
            __r, __FILE__, __LINE__); std::abort(); }                               \
    } while (0)

static uint32_t find_compute_queue_family(VkPhysicalDevice dev) {
    uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(dev, &count, nullptr);
    std::vector<VkQueueFamilyProperties> props(count);
    vkGetPhysicalDeviceQueueFamilyProperties(dev, &count, props.data());
    for (uint32_t i = 0; i < count; ++i)
        if (props[i].queueFlags & VK_QUEUE_COMPUTE_BIT) return i;
    throw std::runtime_error("no compute queue family");
}

struct Buffer { VkBuffer handle = VK_NULL_HANDLE; VkDeviceMemory memory = VK_NULL_HANDLE; VkDeviceSize size = 0; };

static uint32_t find_memory_type(VkPhysicalDevice dev, uint32_t type_bits, VkMemoryPropertyFlags props) {
    VkPhysicalDeviceMemoryProperties mem;
    vkGetPhysicalDeviceMemoryProperties(dev, &mem);
    for (uint32_t i = 0; i < mem.memoryTypeCount; ++i)
        if ((type_bits & (1u << i)) && (mem.memoryTypes[i].propertyFlags & props) == props) return i;
    throw std::runtime_error("no suitable memory type");
}

static Buffer create_buffer(VkDevice dev, VkPhysicalDevice phys, VkDeviceSize size,
                             VkBufferUsageFlags usage, VkMemoryPropertyFlags mem_flags) {
    VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    ci.size = size; ci.usage = usage; ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    Buffer buf; buf.size = size;
    VK_CHECK(vkCreateBuffer(dev, &ci, nullptr, &buf.handle));
    VkMemoryRequirements req; vkGetBufferMemoryRequirements(dev, buf.handle, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size; ai.memoryTypeIndex = find_memory_type(phys, req.memoryTypeBits, mem_flags);
    VK_CHECK(vkAllocateMemory(dev, &ai, nullptr, &buf.memory));
    VK_CHECK(vkBindBufferMemory(dev, buf.handle, buf.memory, 0));
    return buf;
}

static void upload_buffer(VkDevice dev, const Buffer& buf, const void* data, size_t bytes) {
    void* p = nullptr;
    VK_CHECK(vkMapMemory(dev, buf.memory, 0, bytes, 0, &p));
    std::memcpy(p, data, bytes); vkUnmapMemory(dev, buf.memory);
}

static void download_buffer(VkDevice dev, const Buffer& buf, void* data, size_t bytes) {
    void* p = nullptr;
    VK_CHECK(vkMapMemory(dev, buf.memory, 0, bytes, 0, &p));
    std::memcpy(data, p, bytes); vkUnmapMemory(dev, buf.memory);
}

static void destroy_buffer(VkDevice dev, Buffer& buf) {
    if (buf.memory) vkFreeMemory(dev, buf.memory, nullptr);
    if (buf.handle) vkDestroyBuffer(dev, buf.handle, nullptr);
    buf = {};
}

// ---- Q4 weight loader (matches tile-major layout of Q4FusedLinear) -----
struct Q4Weight {
    int K=0, N=0, block_size=128, blocks=0, n_blocks=0, k_pairs=0;
    static constexpr int tile_cols=16;
    std::vector<uint8_t>  packed_q4;      // tile-major uint8 (for CPU AVX)
    std::vector<uint32_t> packed_q4_u32;  // GPU-friendly: 4 bytes per uint32
    std::vector<float>    scale_tiles;
};

static Q4Weight load_q4_fused_linear(const fs::path& artifact_dir,
                                      const std::string& graph_label,
                                      const std::string& wt_file, const std::string& sc_file,
                                      int K, int N, int block_size=128) {
    Q4Weight w; w.K=K; w.N=N; w.block_size=block_size;
    w.blocks=(K+block_size-1)/block_size; w.n_blocks=(N+Q4Weight::tile_cols-1)/Q4Weight::tile_cols;
    w.k_pairs=block_size/2;

    auto q4_raw=read_binary(artifact_dir/graph_label/"tensors"/wt_file);
    auto sc_raw=read_floats(artifact_dir/graph_label/"tensors"/sc_file);
    size_t bpb=static_cast<size_t>(block_size/2);

    w.packed_q4.assign(w.blocks*w.n_blocks*w.k_pairs*w.tile_cols, 0);
    w.scale_tiles.assign(w.blocks*w.n_blocks*w.tile_cols, 0.0f);

    for (int block=0; block<w.blocks; ++block)
        for (int nb=0; nb<w.n_blocks; ++nb) {
            auto* dq=w.packed_q4.data()+(block*w.n_blocks+nb)*w.k_pairs*w.tile_cols;
            auto* ds=w.scale_tiles.data()+(block*w.n_blocks+nb)*w.tile_cols;
            int col0=nb*w.tile_cols;
            for (int c=0; c<w.tile_cols; ++c) {
                ds[c]=sc_raw[(col0+c)*w.blocks+block];
                for (int kp=0; kp<w.k_pairs; ++kp)
                    dq[kp*w.tile_cols+c]=q4_raw[((col0+c)*w.blocks+block)*bpb+kp];
            }
        }

    // Pack 4 bytes per uint32 (little-endian)
    size_t u32cnt=w.blocks*w.n_blocks*w.k_pairs*(w.tile_cols/4);
    w.packed_q4_u32.assign(u32cnt,0);
    for (size_t i=0; i<w.blocks*w.n_blocks*w.k_pairs; ++i)
        for (int c=0; c<w.tile_cols; c+=4) {
            size_t bo=i*w.tile_cols+c;
            uint32_t val=0;
            val|=uint32_t(w.packed_q4[bo+0])<<0;
            val|=uint32_t(w.packed_q4[bo+1])<<8;
            val|=uint32_t(w.packed_q4[bo+2])<<16;
            val|=uint32_t(w.packed_q4[bo+3])<<24;
            w.packed_q4_u32[(i*(w.tile_cols/4))+(c/4)]=val;
        }
    return w;
}

// ---- CPU AVX2 reference (identical to Q4FusedLinear::kernel_range) ------
static void cpu_q4_fused(const Q4Weight& w, const float* input, int rows, float* output) {
    const __m128i mask4=_mm_set1_epi8(0x0F); const __m256 eight=_mm256_set1_ps(8.0f);
    for (int row=0; row<rows; ++row)
        for (int nb=0; nb<w.n_blocks; ++nb) {
            __m256 out_lo=_mm256_setzero_ps(), out_hi=_mm256_setzero_ps();
            for (int block=0; block<w.blocks; ++block) {
                size_t so=(block*w.n_blocks+nb)*w.tile_cols;
                __m256 sl=_mm256_loadu_ps(w.scale_tiles.data()+so), sh=_mm256_loadu_ps(w.scale_tiles.data()+so+8);
                size_t qo=(block*w.n_blocks+nb)*w.k_pairs*w.tile_cols;
                auto* ab=input+row*w.K+block*w.block_size;
                for (int kp=0; kp<w.k_pairs; ++kp) {
                    __m128i bytes=_mm_loadu_si128(reinterpret_cast<const __m128i*>(w.packed_q4.data()+qo+kp*w.tile_cols));
                    __m128i lo4=_mm_and_si128(bytes,mask4), hi4=_mm_and_si128(_mm_srli_epi16(bytes,4),mask4);
                    __m256 lcl=_mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo4)),eight);
                    __m256 lch=_mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo4,8))),eight);
                    __m256 hcl=_mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi4)),eight);
                    __m256 hch=_mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi4,8))),eight);
                    __m256 a0=_mm256_set1_ps(ab[kp*2]), a1=_mm256_set1_ps(ab[kp*2+1]);
                    out_lo=_mm256_fmadd_ps(_mm256_mul_ps(a0,sl),lcl,out_lo);
                    out_hi=_mm256_fmadd_ps(_mm256_mul_ps(a0,sh),lch,out_hi);
                    out_lo=_mm256_fmadd_ps(_mm256_mul_ps(a1,sl),hcl,out_lo);
                    out_hi=_mm256_fmadd_ps(_mm256_mul_ps(a1,sh),hch,out_hi);
                }
            }
            auto* dst=output+row*w.N+nb*w.tile_cols;
            _mm256_storeu_ps(dst+0,out_lo); _mm256_storeu_ps(dst+8,out_hi);
        }
}

// ---- main ---------------------------------------------------------------
int main() {
    const fs::path artifact(NEMOTRON_ARTIFACT_DIR);
    auto w=load_q4_fused_linear(artifact,"steady",
        "tensor-00426-16eda07591707942.bin","tensor-00427-d8af702a6440c936.bin", 4096,1024);
    std::printf("Q4FusedLinear loaded: K=%d N=%d blocks=%d n_blocks=%d k_pairs=%d\n", w.K,w.N,w.blocks,w.n_blocks,w.k_pairs);

    // -- Vulkan instance --------------------------------------------------
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO}; ai.pApplicationName="q4-spike"; ai.apiVersion=VK_API_VERSION_1_1;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo=&ai;
    VkInstance inst; VK_CHECK(vkCreateInstance(&ici,nullptr,&inst));

    uint32_t dc=0; VK_CHECK(vkEnumeratePhysicalDevices(inst,&dc,nullptr));
    std::vector<VkPhysicalDevice> pl(dc); VK_CHECK(vkEnumeratePhysicalDevices(inst,&dc,pl.data()));
    VkPhysicalDevice phys=pl[0];
    for (auto p:pl) { VkPhysicalDeviceProperties pr; vkGetPhysicalDeviceProperties(p,&pr);
        if (pr.deviceType==VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU){phys=p;break;} }
    { VkPhysicalDeviceProperties pr; vkGetPhysicalDeviceProperties(phys,&pr);
        std::printf("GPU: %s\n",pr.deviceName); }

    // -- Device / queue ---------------------------------------------------
    uint32_t qf=find_compute_queue_family(phys); float qp=1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex=qf; qci.queueCount=1; qci.pQueuePriorities=&qp;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount=1; dci.pQueueCreateInfos=&qci;
    VkDevice dev; VK_CHECK(vkCreateDevice(phys,&dci,nullptr,&dev));
    VkQueue queue; vkGetDeviceQueue(dev,qf,0,&queue);

    // -- Dispatch dims ----------------------------------------------------
    uint32_t pc_rows=4, pc_K=uint32_t(w.K), pc_N=uint32_t(w.N);
    uint32_t pc_blocks=uint32_t(w.blocks), pc_n_blocks=uint32_t(w.n_blocks);
    uint32_t pc_k_pairs=uint32_t(w.k_pairs), pc_tc=uint32_t(Q4Weight::tile_cols);

    // -- Buffers ----------------------------------------------------------
    auto make_d=[&](VkDeviceSize sz, VkBufferUsageFlags u){return create_buffer(dev,phys,sz,u,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);};
    auto make_h=[&](VkDeviceSize sz, VkBufferUsageFlags u){return create_buffer(dev,phys,sz,u,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);};

    VkDeviceSize ib=pc_rows*pc_K*sizeof(float);
    VkDeviceSize qb=w.packed_q4_u32.size()*sizeof(uint32_t);
    VkDeviceSize sb=w.scale_tiles.size()*sizeof(float);
    VkDeviceSize ob=pc_rows*pc_N*sizeof(float);

    Buffer input_buf=make_d(ib, VK_BUFFER_USAGE_TRANSFER_DST_BIT|VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    Buffer input_stg=make_h(ib, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    Buffer q4_buf=make_d(qb, VK_BUFFER_USAGE_TRANSFER_DST_BIT|VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    Buffer scale_buf=make_d(sb, VK_BUFFER_USAGE_TRANSFER_DST_BIT|VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    Buffer output_buf=make_d(ob, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    Buffer staging_buf=make_h(ob, VK_BUFFER_USAGE_TRANSFER_DST_BIT);

    // -- One-time weight upload -------------------------------------------
    {   Buffer sq=make_h(qb,VK_BUFFER_USAGE_TRANSFER_SRC_BIT); upload_buffer(dev,sq,w.packed_q4_u32.data(),qb);
        Buffer ss=make_h(sb,VK_BUFFER_USAGE_TRANSFER_SRC_BIT); upload_buffer(dev,ss,w.scale_tiles.data(),sb);

        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; cpci.queueFamilyIndex=qf;
        VkCommandPool xp; VK_CHECK(vkCreateCommandPool(dev,&cpci,nullptr,&xp));
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool=xp; cbai.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount=1;
        VkCommandBuffer xc; VK_CHECK(vkAllocateCommandBuffers(dev,&cbai,&xc));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT; VK_CHECK(vkBeginCommandBuffer(xc,&bi));
        VkBufferCopy qc{0,0,qb}; vkCmdCopyBuffer(xc,sq.handle,q4_buf.handle,1,&qc);
        VkBufferCopy sc{0,0,sb}; vkCmdCopyBuffer(xc,ss.handle,scale_buf.handle,1,&sc);
        VK_CHECK(vkEndCommandBuffer(xc));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount=1; si.pCommandBuffers=&xc;
        VK_CHECK(vkQueueSubmit(queue,1,&si,VK_NULL_HANDLE)); VK_CHECK(vkQueueWaitIdle(queue));
        vkFreeCommandBuffers(dev,xp,1,&xc); vkDestroyCommandPool(dev,xp,nullptr);
        destroy_buffer(dev,sq); destroy_buffer(dev,ss);
    }

    // -- Descriptor set / pipeline ----------------------------------------
    VkDescriptorSetLayoutBinding bindings[4]={};
    for (int i=0;i<4;++i){bindings[i].binding=uint32_t(i); bindings[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; bindings[i].descriptorCount=1; bindings[i].stageFlags=VK_SHADER_STAGE_COMPUTE_BIT;}
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount=4; dslci.pBindings=bindings;
    VkDescriptorSetLayout dsl; VK_CHECK(vkCreateDescriptorSetLayout(dev,&dslci,nullptr,&dsl));

    VkPushConstantRange pcr{}; pcr.stageFlags=VK_SHADER_STAGE_COMPUTE_BIT; pcr.size=8*sizeof(uint32_t);
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount=1; plci.pSetLayouts=&dsl; plci.pushConstantRangeCount=1; plci.pPushConstantRanges=&pcr;
    VkPipelineLayout plo; VK_CHECK(vkCreatePipelineLayout(dev,&plci,nullptr,&plo));

    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize=q4_fused_spv_len; smci.pCode=reinterpret_cast<const uint32_t*>(q4_fused_spv);
    VkShaderModule sh; VK_CHECK(vkCreateShaderModule(dev,&smci,nullptr,&sh));
    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpci.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT; cpci.stage.module=sh; cpci.stage.pName="main"; cpci.layout=plo;
    VkPipeline pipe; VK_CHECK(vkCreateComputePipelines(dev,VK_NULL_HANDLE,1,&cpci,nullptr,&pipe));
    vkDestroyShaderModule(dev,sh,nullptr);

    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,4};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO}; dpci.maxSets=1; dpci.poolSizeCount=1; dpci.pPoolSizes=&dps;
    VkDescriptorPool dpool; VK_CHECK(vkCreateDescriptorPool(dev,&dpci,nullptr,&dpool));
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool=dpool; dsai.descriptorSetCount=1; dsai.pSetLayouts=&dsl;
    VkDescriptorSet dset; VK_CHECK(vkAllocateDescriptorSets(dev,&dsai,&dset));
    VkDescriptorBufferInfo dbi[4]={{input_buf.handle,0,VK_WHOLE_SIZE},{q4_buf.handle,0,VK_WHOLE_SIZE},{scale_buf.handle,0,VK_WHOLE_SIZE},{output_buf.handle,0,VK_WHOLE_SIZE}};
    VkWriteDescriptorSet writes[4]={};
    for (int i=0;i<4;++i){writes[i].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; writes[i].dstSet=dset; writes[i].dstBinding=uint32_t(i); writes[i].descriptorCount=1; writes[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; writes[i].pBufferInfo=&dbi[i];}
    vkUpdateDescriptorSets(dev,4,writes,0,nullptr);

    // -- Command pool / buffer --------------------------------------------
    VkCommandPoolCreateInfo cpc{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; cpc.queueFamilyIndex=qf;
    VkCommandPool cpool; VK_CHECK(vkCreateCommandPool(dev,&cpc,nullptr,&cpool));
    VkCommandBufferAllocateInfo cba{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cba.commandPool=cpool; cba.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY; cba.commandBufferCount=1;
    VkCommandBuffer cb; VK_CHECK(vkAllocateCommandBuffers(dev,&cba,&cb));

    // -- Benchmark --------------------------------------------------------
    // --- GPU run lambda --------------------------------------------------
    auto gpu_dispatch=[&]()->double{
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT; VK_CHECK(vkBeginCommandBuffer(cb,&bi));
        VkBufferCopy ic{0,0,ib}; vkCmdCopyBuffer(cb,input_stg.handle,input_buf.handle,1,&ic);
        VkBufferMemoryBarrier ir{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
        ir.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT; ir.dstAccessMask=VK_ACCESS_SHADER_READ_BIT;
        ir.buffer=input_buf.handle; ir.size=VK_WHOLE_SIZE;
        vkCmdPipelineBarrier(cb,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,0,nullptr,1,&ir,0,nullptr);
        vkCmdBindPipeline(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pipe);
        vkCmdBindDescriptorSets(cb,VK_PIPELINE_BIND_POINT_COMPUTE,plo,0,1,&dset,0,nullptr);
        uint32_t pc[8]={pc_rows,pc_K,pc_N,pc_blocks,pc_n_blocks,pc_k_pairs,pc_tc,0};
        vkCmdPushConstants(cb,plo,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(pc),pc);
        vkCmdDispatch(cb,pc_n_blocks,pc_rows,1);
        VkBufferMemoryBarrier obr{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
        obr.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT; obr.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT;
        obr.buffer=output_buf.handle; obr.size=VK_WHOLE_SIZE;
        vkCmdPipelineBarrier(cb,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,0,0,nullptr,1,&obr,0,nullptr);
        VkBufferCopy oc{0,0,ob}; vkCmdCopyBuffer(cb,output_buf.handle,staging_buf.handle,1,&oc);
        VK_CHECK(vkEndCommandBuffer(cb));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount=1; si.pCommandBuffers=&cb;
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; VkFence f;
        VK_CHECK(vkCreateFence(dev,&fci,nullptr,&f));
        auto start=high_resolution_clock::now();
        VK_CHECK(vkQueueSubmit(queue,1,&si,f)); VK_CHECK(vkWaitForFences(dev,1,&f,VK_TRUE,UINT64_MAX));
        auto end=high_resolution_clock::now(); vkDestroyFence(dev,f,nullptr);
        return duration_cast<microseconds>(end-start).count();
    };

    std::vector<float> input_cpu(pc_rows*pc_K), cpu_out(pc_rows*pc_N), gpu_out(pc_rows*pc_N);
    for (auto& v:input_cpu) v=float(rand())/float(RAND_MAX)*2.0f-1.0f;

    // CPU timing
    auto cpu_start=high_resolution_clock::now();
    cpu_q4_fused(w,input_cpu.data(),pc_rows,cpu_out.data());
    double cpu_us=duration_cast<microseconds>(high_resolution_clock::now()-cpu_start).count();

    // GPU cold
    upload_buffer(dev,input_stg,input_cpu.data(),ib);
    double cold_us=gpu_dispatch();

    // GPU warm (50 iterations, fresh input each time)
    constexpr int warm_iters=50; double warm_total=0;
    std::vector<float> warm_gpu_out(pc_rows*pc_N);
    for (int i=0;i<warm_iters;++i){
        for (auto& v:input_cpu) v=float(rand())/float(RAND_MAX)*2.0f-1.0f;
        upload_buffer(dev,input_stg,input_cpu.data(),ib);
        warm_total+=gpu_dispatch();
    }
    double warm_avg_us=warm_total/warm_iters;

    // Download GPU result for error check (re-run with saved input)
    for (auto& v:input_cpu) v=float(rand())/float(RAND_MAX)*2.0f-1.0f;
    upload_buffer(dev,input_stg,input_cpu.data(),ib);
    gpu_dispatch();
    download_buffer(dev,staging_buf,gpu_out.data(),ob);
    cpu_q4_fused(w,input_cpu.data(),pc_rows,cpu_out.data());

    // Numerical error
    double max_abs=0, sum_abs=0;
    for (size_t i=0;i<gpu_out.size();++i){
        double e=std::abs(double(gpu_out[i])-double(cpu_out[i]));
        max_abs=std::max(max_abs,e); sum_abs+=e;
    }
    double mean_abs=sum_abs/double(gpu_out.size());

    std::printf("\n========== RESULTS ==========\n");
    std::printf("Shape: K=%d N=%d rows=%d blocks=%d n_blocks=%d k_pairs=%d\n",w.K,w.N,pc_rows,w.blocks,w.n_blocks,w.k_pairs);
    std::printf("Weights (one-time): %.1f MB q4 + %.0f KB scales\n",qb/1e6,sb/1e3);
    std::printf("Per-call IO: %.1f KB up + %.1f KB down\n\n",ib/1e3,ob/1e3);
    std::printf("CPU (AVX2):            %8.1f us\n",cpu_us);
    std::printf("GPU cold (first call): %8.1f us\n",cold_us);
    std::printf("GPU warm (avg of %d):  %8.1f us\n",warm_iters,warm_avg_us);
    std::printf("GPU warm / CPU:        %8.2fx\n\n",warm_avg_us/cpu_us);
    std::printf("Numerical error: max_abs=%.6e  mean_abs=%.6e\n",max_abs,mean_abs);
    std::printf("VERDICT: %s\n",max_abs<1e-4?"numerical drift within fp32 tolerance":"ERROR – check shader");

    // -- Cleanup ----------------------------------------------------------
    vkDestroyCommandPool(dev,cpool,nullptr); vkDestroyDescriptorPool(dev,dpool,nullptr);
    vkDestroyPipeline(dev,pipe,nullptr); vkDestroyPipelineLayout(dev,plo,nullptr);
    vkDestroyDescriptorSetLayout(dev,dsl,nullptr);
    destroy_buffer(dev,input_buf); destroy_buffer(dev,input_stg);
    destroy_buffer(dev,q4_buf); destroy_buffer(dev,scale_buf);
    destroy_buffer(dev,output_buf); destroy_buffer(dev,staging_buf);
    vkDestroyDevice(dev,nullptr); vkDestroyInstance(inst,nullptr);
    return 0;
}
