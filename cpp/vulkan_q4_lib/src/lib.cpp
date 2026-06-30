#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <stdexcept>
#include <vulkan/vulkan.h>

// ---- embedded SPIR-V -----------------------------------------------------
static const unsigned char kSpv[] = {
#include "../../nemotron_int4_encoder/src/q4_fused_spv.txt"
};
static const unsigned int kSpvLen = sizeof(kSpv);
static const unsigned char kSiluSpv[] = {
#include "silu_spv.txt"
};
static const unsigned int kSiluSpvLen = sizeof(kSiluSpv);

// ---- Vulkan helpers -------------------------------------------------------
struct VkBuf { VkBuffer buf=VK_NULL_HANDLE; VkDeviceMemory mem=VK_NULL_HANDLE; VkDeviceSize size=0; };

static VkBuf vk_create_buf(VkDevice dev, VkPhysicalDevice phys, VkDeviceSize sz,
                            VkBufferUsageFlags usage, VkMemoryPropertyFlags props,
                            VkPhysicalDeviceMemoryProperties* memp) {
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size=sz; bi.usage=usage; bi.sharingMode=VK_SHARING_MODE_EXCLUSIVE;
    VkBuf b; b.size=sz; vkCreateBuffer(dev,&bi,nullptr,&b.buf);
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev,b.buf,&mr);
    uint32_t mti=0;
    for(;mti<32;++mti) if((mr.memoryTypeBits&(1u<<mti))&&(memp->memoryTypes[mti].propertyFlags&props)==props) break;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize=mr.size; ai.memoryTypeIndex=mti;
    vkAllocateMemory(dev,&ai,nullptr,&b.mem); vkBindBufferMemory(dev,b.buf,b.mem,0);
    return b;
}
static void vk_destroy_buf(VkDevice dev, VkBuf& b) {
    if(b.buf) vkDestroyBuffer(dev,b.buf,nullptr);
    if(b.mem) vkFreeMemory(dev,b.mem,nullptr); b={};
}
static void vk_map_upload(VkDevice dev, VkBuf& b, const void* data, VkDeviceSize sz){
    void* p; vkMapMemory(dev,b.mem,0,sz,0,&p); std::memcpy(p,data,sz); vkUnmapMemory(dev,b.mem);
}
static void vk_map_download(VkDevice dev, VkBuf& b, void* data, VkDeviceSize sz){
    void* p; vkMapMemory(dev,b.mem,0,sz,0,&p); std::memcpy(data,p,sz); vkUnmapMemory(dev,b.mem);
}

// ---- Vulkan singleton ----------------------------------------------------
struct VkCtx {
    VkInstance inst=0; VkPhysicalDevice phys=0; VkDevice dev=0; VkQueue queue=0;
    uint32_t qf=0; VkPhysicalDeviceMemoryProperties memp{};
    VkDescriptorSetLayout dsl=0; VkPipelineLayout plo=0; VkPipeline silu_pipe=0;
} g_ctx;

static void vk_ctx_init() {
    if(g_ctx.dev) return;
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO}; ai.pApplicationName="q4-lib"; ai.apiVersion=VK_API_VERSION_1_1;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo=&ai;
    vkCreateInstance(&ici,nullptr,&g_ctx.inst);
    uint32_t dc=0; vkEnumeratePhysicalDevices(g_ctx.inst,&dc,nullptr);
    std::vector<VkPhysicalDevice> pl(dc); vkEnumeratePhysicalDevices(g_ctx.inst,&dc,pl.data());
    g_ctx.phys=pl[0];
    for(auto p:pl){VkPhysicalDeviceProperties pr; vkGetPhysicalDeviceProperties(p,&pr); if(pr.deviceType==VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU){g_ctx.phys=p;break;}}
    vkGetPhysicalDeviceMemoryProperties(g_ctx.phys,&g_ctx.memp);
    uint32_t qc=0; vkGetPhysicalDeviceQueueFamilyProperties(g_ctx.phys,&qc,nullptr);
    std::vector<VkQueueFamilyProperties> qps(qc); vkGetPhysicalDeviceQueueFamilyProperties(g_ctx.phys,&qc,qps.data());
    for(uint32_t i=0;i<qc;++i) if(qps[i].queueFlags&VK_QUEUE_COMPUTE_BIT){g_ctx.qf=i;break;}
    float qp=1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}; qci.queueFamilyIndex=g_ctx.qf; qci.queueCount=1; qci.pQueuePriorities=&qp;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; dci.queueCreateInfoCount=1; dci.pQueueCreateInfos=&qci;
    vkCreateDevice(g_ctx.phys,&dci,nullptr,&g_ctx.dev);
    vkGetDeviceQueue(g_ctx.dev,g_ctx.qf,0,&g_ctx.queue);
    VkDescriptorSetLayoutBinding bindings[4]={};
    for(int i=0;i<4;++i){bindings[i].binding=uint32_t(i);bindings[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;bindings[i].descriptorCount=1;bindings[i].stageFlags=VK_SHADER_STAGE_COMPUTE_BIT;}
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO}; dslci.bindingCount=4; dslci.pBindings=bindings;
    vkCreateDescriptorSetLayout(g_ctx.dev,&dslci,nullptr,&g_ctx.dsl);
    VkPushConstantRange pcr{0,0,8*sizeof(uint32_t)}; pcr.stageFlags=VK_SHADER_STAGE_COMPUTE_BIT;
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO}; plci.setLayoutCount=1; plci.pSetLayouts=&g_ctx.dsl; plci.pushConstantRangeCount=1; plci.pPushConstantRanges=&pcr;
    vkCreatePipelineLayout(g_ctx.dev,&plci,nullptr,&g_ctx.plo);
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO}; smci.codeSize=kSiluSpvLen; smci.pCode=(const uint32_t*)kSiluSpv;
    VkShaderModule sm; vkCreateShaderModule(g_ctx.dev,&smci,nullptr,&sm);
    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpci.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO; cpci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT; cpci.stage.module=sm; cpci.stage.pName="main"; cpci.layout=g_ctx.plo;
    vkCreateComputePipelines(g_ctx.dev,VK_NULL_HANDLE,1,&cpci,nullptr,&g_ctx.silu_pipe);
    vkDestroyShaderModule(g_ctx.dev,sm,nullptr);
}

// ---- per-instance state --------------------------------------------------
struct Instance {
    VkPipeline pipe=0; VkCommandPool cpool=0; VkCommandBuffer cb=0;
    VkDescriptorPool dpool=0; VkDescriptorSet dset=0;
    VkBuf input_dev, input_stg, q4_buf, scale_buf, output_buf, output_stg;
    void* input_stg_map=nullptr;
    void* output_stg_map=nullptr;
    uint32_t K,N, blocks,n_blocks,k_pairs,tc,rows;
};

static void append_run_commands(VkCommandBuffer cb, Instance* I, uint32_t rows) {
    auto& vk=g_ctx;
    VkBufferCopy ic{0,0,rows*I->K*4}; vkCmdCopyBuffer(cb,I->input_stg.buf,I->input_dev.buf,1,&ic);
    VkBufferMemoryBarrier ir{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER}; ir.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT; ir.dstAccessMask=VK_ACCESS_SHADER_READ_BIT; ir.buffer=I->input_dev.buf; ir.size=VK_WHOLE_SIZE;
    vkCmdPipelineBarrier(cb,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,0,nullptr,1,&ir,0,nullptr);
    vkCmdBindPipeline(cb,VK_PIPELINE_BIND_POINT_COMPUTE,I->pipe);
    vkCmdBindDescriptorSets(cb,VK_PIPELINE_BIND_POINT_COMPUTE,vk.plo,0,1,&I->dset,0,nullptr);
    uint32_t pc[8]={rows,I->K,I->N,I->blocks,I->n_blocks,I->k_pairs,I->tc,0};
    vkCmdPushConstants(cb,vk.plo,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(pc),pc);
    vkCmdDispatch(cb,I->n_blocks,rows,1);
    VkBufferMemoryBarrier obr{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER}; obr.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT; obr.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT; obr.buffer=I->output_buf.buf; obr.size=VK_WHOLE_SIZE;
    vkCmdPipelineBarrier(cb,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,0,0,nullptr,1,&obr,0,nullptr);
    VkBufferCopy oc{0,0,rows*I->N*4}; vkCmdCopyBuffer(cb,I->output_buf.buf,I->output_stg.buf,1,&oc);
}

static void record_run_commands(Instance* I, uint32_t rows) {
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; bi.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(I->cb,&bi);
    append_run_commands(I->cb,I,rows);
    vkEndCommandBuffer(I->cb);
}

static int submit_recorded(std::vector<VkCommandBuffer>& cbs) {
    if(cbs.empty()) return 0;
    auto& vk=g_ctx;
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount=uint32_t(cbs.size()); si.pCommandBuffers=cbs.data();
    static thread_local VkFence fence=nullptr;
    if(!fence){ VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; vkCreateFence(vk.dev,&fci,nullptr,&fence); }
    VkResult r=vkQueueSubmit(vk.queue,1,&si,fence);
    if(r!=VK_SUCCESS) return -1;
    r=vkWaitForFences(vk.dev,1,&fence,VK_TRUE,UINT64_MAX);
    vkResetFences(vk.dev,1,&fence);
    return r==VK_SUCCESS?0:-1;
}

static void update_input_descriptor(Instance* I, VkBuffer input_buf) {
    auto& vk=g_ctx;
    VkDescriptorBufferInfo dbi{input_buf,0,VK_WHOLE_SIZE};
    VkWriteDescriptorSet write{};
    write.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.dstSet=I->dset;
    write.dstBinding=0;
    write.descriptorCount=1;
    write.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write.pBufferInfo=&dbi;
    vkUpdateDescriptorSets(vk.dev,1,&write,0,nullptr);
}

static void append_chain_silu_commands(VkCommandBuffer cb, Instance* A, Instance* B, uint32_t rows) {
    auto& vk=g_ctx;
    VkBufferCopy ic{0,0,rows*A->K*4}; vkCmdCopyBuffer(cb,A->input_stg.buf,A->input_dev.buf,1,&ic);
    VkBufferMemoryBarrier a_in{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER}; a_in.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT; a_in.dstAccessMask=VK_ACCESS_SHADER_READ_BIT; a_in.buffer=A->input_dev.buf; a_in.size=VK_WHOLE_SIZE;
    vkCmdPipelineBarrier(cb,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,0,nullptr,1,&a_in,0,nullptr);
    vkCmdBindPipeline(cb,VK_PIPELINE_BIND_POINT_COMPUTE,A->pipe);
    vkCmdBindDescriptorSets(cb,VK_PIPELINE_BIND_POINT_COMPUTE,vk.plo,0,1,&A->dset,0,nullptr);
    uint32_t pc_a[8]={rows,A->K,A->N,A->blocks,A->n_blocks,A->k_pairs,A->tc,0};
    vkCmdPushConstants(cb,vk.plo,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(pc_a),pc_a);
    vkCmdDispatch(cb,A->n_blocks,rows,1);
    VkBufferMemoryBarrier mid{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER}; mid.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT; mid.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT; mid.buffer=A->output_buf.buf; mid.size=VK_WHOLE_SIZE;
    vkCmdPipelineBarrier(cb,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,0,nullptr,1,&mid,0,nullptr);
    vkCmdBindPipeline(cb,VK_PIPELINE_BIND_POINT_COMPUTE,vk.silu_pipe);
    vkCmdBindDescriptorSets(cb,VK_PIPELINE_BIND_POINT_COMPUTE,vk.plo,0,1,&B->dset,0,nullptr);
    uint32_t silu_pc[4]={rows*A->N,0,0,0};
    vkCmdPushConstants(cb,vk.plo,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(silu_pc),silu_pc);
    vkCmdDispatch(cb,(rows*A->N+255)/256,1,1);
    VkBufferMemoryBarrier act{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER}; act.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT; act.dstAccessMask=VK_ACCESS_SHADER_READ_BIT; act.buffer=A->output_buf.buf; act.size=VK_WHOLE_SIZE;
    vkCmdPipelineBarrier(cb,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,0,nullptr,1,&act,0,nullptr);
    vkCmdBindPipeline(cb,VK_PIPELINE_BIND_POINT_COMPUTE,B->pipe);
    vkCmdBindDescriptorSets(cb,VK_PIPELINE_BIND_POINT_COMPUTE,vk.plo,0,1,&B->dset,0,nullptr);
    uint32_t pc_b[8]={rows,B->K,B->N,B->blocks,B->n_blocks,B->k_pairs,B->tc,0};
    vkCmdPushConstants(cb,vk.plo,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(pc_b),pc_b);
    vkCmdDispatch(cb,B->n_blocks,rows,1);
    VkBufferMemoryBarrier out{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER}; out.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT; out.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT; out.buffer=B->output_buf.buf; out.size=VK_WHOLE_SIZE;
    vkCmdPipelineBarrier(cb,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,0,0,nullptr,1,&out,0,nullptr);
    VkBufferCopy oc{0,0,rows*B->N*4}; vkCmdCopyBuffer(cb,B->output_buf.buf,B->output_stg.buf,1,&oc);
}

// ---- C API ---------------------------------------------------------------
extern "C" {

void* q4_fused_create(const uint32_t* q4_u32, uint32_t q4_len, const float* scales, uint32_t scales_len, uint32_t K, uint32_t N) {
    try{
        vk_ctx_init();
        auto* I=new Instance;
        I->K=K; I->N=N; I->tc=16; I->k_pairs=64;
        I->blocks=(K+127)/128; I->n_blocks=(N+15)/16; I->rows=8;
        auto& vk=g_ctx;
        size_t spv_len=kSpvLen; const unsigned char* spv=kSpv;
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO}; smci.codeSize=spv_len; smci.pCode=(const uint32_t*)spv;
        VkShaderModule sm; vkCreateShaderModule(vk.dev,&smci,nullptr,&sm);
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO; cpci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT; cpci.stage.module=sm; cpci.stage.pName="main"; cpci.layout=vk.plo;
        vkCreateComputePipelines(vk.dev,VK_NULL_HANDLE,1,&cpci,nullptr,&I->pipe);
        vkDestroyShaderModule(vk.dev,sm,nullptr);
        VkCommandPoolCreateInfo cpci2{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; cpci2.queueFamilyIndex=vk.qf; cpci2.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        vkCreateCommandPool(vk.dev,&cpci2,nullptr,&I->cpool);
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; cbai.commandPool=I->cpool; cbai.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount=1;
        vkAllocateCommandBuffers(vk.dev,&cbai,&I->cb);
        auto make_d=[&](VkDeviceSize sz, VkBufferUsageFlags u){return vk_create_buf(vk.dev,vk.phys,sz,u,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,&vk.memp);};
        auto make_h=[&](VkDeviceSize sz, VkBufferUsageFlags u){return vk_create_buf(vk.dev,vk.phys,sz,u,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,&vk.memp);};
        I->input_dev=make_d(I->rows*I->K*4, VK_BUFFER_USAGE_TRANSFER_DST_BIT|VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        I->input_stg=make_h(I->rows*I->K*4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        I->q4_buf=make_d(q4_len*4, VK_BUFFER_USAGE_TRANSFER_DST_BIT|VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        I->scale_buf=make_d(scales_len*4, VK_BUFFER_USAGE_TRANSFER_DST_BIT|VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        I->output_buf=make_d(I->rows*I->N*4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        I->output_stg=make_h(I->rows*I->N*4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        vkMapMemory(vk.dev,I->input_stg.mem,0,I->input_stg.size,0,&I->input_stg_map);
        vkMapMemory(vk.dev,I->output_stg.mem,0,I->output_stg.size,0,&I->output_stg_map);
        auto sq=make_h(q4_len*4,VK_BUFFER_USAGE_TRANSFER_SRC_BIT); vk_map_upload(vk.dev,sq,q4_u32,q4_len*4);
        auto ss=make_h(scales_len*4,VK_BUFFER_USAGE_TRANSFER_SRC_BIT); vk_map_upload(vk.dev,ss,scales,scales_len*4);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; bi.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(I->cb,&bi);
        VkBufferCopy cpy{0,0,sq.size}; vkCmdCopyBuffer(I->cb,sq.buf,I->q4_buf.buf,1,&cpy);
        cpy.size=ss.size; vkCmdCopyBuffer(I->cb,ss.buf,I->scale_buf.buf,1,&cpy);
        vkEndCommandBuffer(I->cb);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount=1; si.pCommandBuffers=&I->cb;
        vkQueueSubmit(vk.queue,1,&si,VK_NULL_HANDLE); vkQueueWaitIdle(vk.queue);
        vkResetCommandBuffer(I->cb,0);
        vk_destroy_buf(vk.dev,sq); vk_destroy_buf(vk.dev,ss);
        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,4};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO}; dpci.maxSets=1; dpci.poolSizeCount=1; dpci.pPoolSizes=&dps;
        vkCreateDescriptorPool(vk.dev,&dpci,nullptr,&I->dpool);
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO}; dsai.descriptorPool=I->dpool; dsai.descriptorSetCount=1; dsai.pSetLayouts=&vk.dsl;
        vkAllocateDescriptorSets(vk.dev,&dsai,&I->dset);
        VkDescriptorBufferInfo dbi[4]={{I->input_dev.buf,0,VK_WHOLE_SIZE},{I->q4_buf.buf,0,VK_WHOLE_SIZE},{I->scale_buf.buf,0,VK_WHOLE_SIZE},{I->output_buf.buf,0,VK_WHOLE_SIZE}};
        VkWriteDescriptorSet writes[4]={};
        for(int i=0;i<4;++i){writes[i].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; writes[i].dstSet=I->dset; writes[i].dstBinding=uint32_t(i); writes[i].descriptorCount=1; writes[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; writes[i].pBufferInfo=&dbi[i];}
        vkUpdateDescriptorSets(vk.dev,4,writes,0,nullptr);
        return I;
    }catch(...){ return nullptr; }
}

void q4_fused_destroy(void* handle) {
    if(!handle) return;
    auto* I=static_cast<Instance*>(handle);
    auto& vk=g_ctx;
    vkFreeCommandBuffers(vk.dev,I->cpool,1,&I->cb); vkDestroyCommandPool(vk.dev,I->cpool,nullptr);
    vkDestroyDescriptorPool(vk.dev,I->dpool,nullptr); vkDestroyPipeline(vk.dev,I->pipe,nullptr);
    if(I->input_stg_map) vkUnmapMemory(vk.dev,I->input_stg.mem);
    if(I->output_stg_map) vkUnmapMemory(vk.dev,I->output_stg.mem);
    vk_destroy_buf(vk.dev,I->input_dev); vk_destroy_buf(vk.dev,I->input_stg);
    vk_destroy_buf(vk.dev,I->q4_buf); vk_destroy_buf(vk.dev,I->scale_buf);
    vk_destroy_buf(vk.dev,I->output_buf); vk_destroy_buf(vk.dev,I->output_stg);
    delete I;
}

int q4_fused_run(void* handle, const float* input, uint32_t rows, float* output) {
    if(!handle||rows==0) return -1;
    auto* I=static_cast<Instance*>(handle);
    auto& vk=g_ctx;
    try{
        std::memcpy(I->input_stg_map,input,rows*I->K*4);
        record_run_commands(I,rows);
        std::vector<VkCommandBuffer> cbs{I->cb};
        if(submit_recorded(cbs)!=0) return -1;
        vkResetCommandBuffer(I->cb,0);
        std::memcpy(output,I->output_stg_map,rows*I->N*4);
        return 0;
    }catch(...){ return -1; }
}

int q4_fused_run_many(void** handles, const float** inputs, const uint32_t* rows, float** outputs, uint32_t count) {
    if(!handles||!inputs||!rows||!outputs||count==0) return -1;
    auto& vk=g_ctx;
    try{
        std::vector<Instance*> instances; instances.reserve(count);
        for(uint32_t i=0;i<count;++i){
            if(!handles[i]||!inputs[i]||!outputs[i]||rows[i]==0) return -1;
            auto* I=static_cast<Instance*>(handles[i]);
            if(rows[i]>I->rows) return -1;
            update_input_descriptor(I,I->input_dev.buf);
            std::memcpy(I->input_stg_map,inputs[i],rows[i]*I->K*4);
            instances.push_back(I);
        }
        VkCommandBuffer cb=instances[0]->cb;
        vkResetCommandBuffer(cb,0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; bi.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cb,&bi);
        for(uint32_t i=0;i<count;++i) append_run_commands(cb,instances[i],rows[i]);
        vkEndCommandBuffer(cb);
        std::vector<VkCommandBuffer> cbs{cb};
        if(submit_recorded(cbs)!=0) return -1;
        vkResetCommandBuffer(cb,0);
        for(uint32_t i=0;i<count;++i){
            auto* I=instances[i];
            std::memcpy(outputs[i],I->output_stg_map,rows[i]*I->N*4);
        }
        return 0;
    }catch(...){ return -1; }
}

int q4_fused_run_chains_silu(void** first_handles, void** second_handles, const float** inputs, uint32_t rows, float** outputs, uint32_t count) {
    const bool dbg=std::getenv("PARAKEET_VULKAN_Q4_DEBUG")!=nullptr;
    if(!first_handles||!second_handles||!inputs||!outputs||rows==0||count==0) { if(dbg) std::fprintf(stderr,"q4_chain bad args\n"); return -1; }
    auto& vk=g_ctx;
    try{
        std::vector<Instance*> firsts; firsts.reserve(count);
        std::vector<Instance*> seconds; seconds.reserve(count);
        for(uint32_t i=0;i<count;++i){
            if(!first_handles[i]||!second_handles[i]||!inputs[i]||!outputs[i]) { if(dbg) std::fprintf(stderr,"q4_chain null at %u\n",i); return -1; }
            auto* A=static_cast<Instance*>(first_handles[i]);
            auto* B=static_cast<Instance*>(second_handles[i]);
            if(rows>A->rows||rows>B->rows||A->N!=B->K) { if(dbg) std::fprintf(stderr,"q4_chain shape at %u rows=%u Arows=%u Brows=%u AN=%u BK=%u\n",i,rows,A->rows,B->rows,A->N,B->K); return -1; }
            std::memcpy(A->input_stg_map,inputs[i],rows*A->K*4);
            update_input_descriptor(B,A->output_buf.buf);
            firsts.push_back(A);
            seconds.push_back(B);
        }
        VkCommandBuffer cb=firsts[0]->cb;
        vkResetCommandBuffer(cb,0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; bi.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VkResult br=vkBeginCommandBuffer(cb,&bi); if(br!=VK_SUCCESS) { if(dbg) std::fprintf(stderr,"q4_chain begin failed %d\n",br); return -1; }
        for(uint32_t i=0;i<count;++i) append_chain_silu_commands(cb,firsts[i],seconds[i],rows);
        VkResult er=vkEndCommandBuffer(cb); if(er!=VK_SUCCESS) { if(dbg) std::fprintf(stderr,"q4_chain end failed %d\n",er); return -1; }
        std::vector<VkCommandBuffer> cbs{cb};
        if(submit_recorded(cbs)!=0) { if(dbg) std::fprintf(stderr,"q4_chain submit failed\n"); return -1; }
        vkResetCommandBuffer(cb,0);
        for(uint32_t i=0;i<count;++i){
            auto* B=seconds[i];
            std::memcpy(outputs[i],B->output_stg_map,rows*B->N*4);
        }
        return 0;
    }catch(...){ return -1; }
}

} // extern "C"
