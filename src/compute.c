#include "compute.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_TIMESTAMPS 8192

typedef struct { uint64_t device; uint32_t bytes, host; } TransferSpan;

/* Device memory that several arenas use in turn (the residency design's
 * shared region): one arena wholly, or a page-aligned range of others.
 * Their contents alias, so a user restores what it needs before running. */
struct CitriRegion {
    VkDevice device;
    VkDeviceMemory memory;  // VK_NULL_HANDLE while released
    VkDeviceSize bytes;
    uint32_t type, user_count;
    Compute **users;        // the arenas placed in it, for rebinding
};

/* One host-visible storage arena. The caller owns offsets (in 32-bit words)
 * and records its dispatch sequence once, then updates inputs and replays it. */
struct Compute {
    int owns_device, wave32, sparse;
    CitriMode profile_mode, recording_mode;
    VkInstance instance;
    VkDevice device;
    VkQueue queue;
    VkPhysicalDevice gpu;
    uint32_t bytes, mapped_bytes, family;
    VkBuffer local_buffer, workspace;
    VkDeviceMemory workspace_memory;
    uint32_t workspace_bytes;
    int owns_workspace, borrows_local;
    uint32_t private_mask, shared_mask;
    VkDeviceMemory local_memory;
    /* With a region, region_count ranges of the arena (byte start and
     * length pairs in region_ranges, ascending) live consecutively in the
     * region from region_offset; one range of the whole size places all of
     * the arena. image keeps host copies of ranges to restore after another
     * user of the region overwrote them. side is a device buffer of the
     * arena's own (the verifier's feature ring). */
    CitriRegion *region;
    VkDeviceSize region_offset, *region_ranges;
    uint32_t region_count;
    uint32_t image_count;
    VkBuffer side;
    VkDeviceMemory side_memory;
    VkBuffer image_buffer;
    VkDeviceMemory image_memory;
    VkBufferCopy *image_copies;
    VkBuffer buffer;
    VkDeviceMemory memory;
    void *mapped;
    TransferSpan *spans;
    uint32_t span_count, host_table_bytes, host_table_offset, bindings;
    int invalid_transfer;
    VkDescriptorSetLayout set_layout;
    VkPipelineLayout layout;
    VkPipeline pipelines[256];
    uint32_t pipeline_count;
    VkDescriptorPool descriptors;
    VkDescriptorSet set;
    VkCommandPool commands;
    /* cmd is the schedule being recorded; decode is the first one. */
    VkCommandBuffer cmd, schedules[CITRI_KINDS][CITRI_SUBTYPES];
    VkQueryPool timers;
    float timestamp_ns;
    uint32_t timed_dispatches;
    char name[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
};

void citri_free(Compute *c) {
    if (!c) return;
    if (c->device) {
        vkDeviceWaitIdle(c->device);
        vkDestroyQueryPool(c->device, c->timers, NULL);
        vkDestroyCommandPool(c->device, c->commands, NULL);
        vkDestroyDescriptorPool(c->device, c->descriptors, NULL);
        for (uint32_t i = 0; i < c->pipeline_count; ++i)
            vkDestroyPipeline(c->device, c->pipelines[i], NULL);
        vkDestroyPipelineLayout(c->device, c->layout, NULL);
        vkDestroyDescriptorSetLayout(c->device, c->set_layout, NULL);
        if (c->mapped) vkUnmapMemory(c->device, c->memory);
        if (c->owns_workspace) {
            vkDestroyBuffer(c->device, c->workspace, NULL);
            vkFreeMemory(c->device, c->workspace_memory, NULL);
        }
        if (!c->borrows_local) vkDestroyBuffer(c->device, c->local_buffer, NULL);
        vkFreeMemory(c->device, c->local_memory, NULL);
        vkDestroyBuffer(c->device, c->image_buffer, NULL);
        vkDestroyBuffer(c->device, c->side, NULL);
        vkFreeMemory(c->device, c->side_memory, NULL);
        vkFreeMemory(c->device, c->image_memory, NULL);
        vkDestroyBuffer(c->device, c->buffer, NULL);
        vkFreeMemory(c->device, c->memory, NULL);
        if (c->owns_device) vkDestroyDevice(c->device, NULL);
    }
    if (c->owns_device && c->instance) vkDestroyInstance(c->instance, NULL);
    free(c->spans);
    free(c->image_copies);
    free(c->region_ranges);
    free(c);
}

void citri_workspace_masks(Compute *c, uint32_t private_mask, uint32_t shared_mask) {
    c->private_mask = private_mask;
    c->shared_mask = shared_mask;
}

static int add_pipeline(Compute *c, const uint32_t *code, size_t length, uint32_t count, const uint32_t *values, int wave32) {
    if (c->pipeline_count == sizeof(c->pipelines)/sizeof(c->pipelines[0]) || count > 2) return VK_ERROR_TOO_MANY_OBJECTS;
    VkSpecializationMapEntry entries[4] = {{0,0,4},{1,4,4}};
    uint32_t data[4] = {0};
    if (count) memcpy(data, values, count*sizeof(*data));
    if (c->workspace_bytes) {
        entries[count] = (VkSpecializationMapEntry){2, count*4, 4};
        data[count++] = c->private_mask;
        entries[count] = (VkSpecializationMapEntry){3, count*4, 4};
        data[count++] = c->shared_mask;
    }
    VkSpecializationInfo spec = {count, entries, count*4, data};
    VkShaderModuleCreateInfo sm = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = length, .pCode = code};
    VkShaderModule shader;
    VkResult rc = vkCreateShaderModule(c->device, &sm, NULL, &shader);
    if (rc != VK_SUCCESS) return rc;
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo wave = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
        .requiredSubgroupSize = 32};
    VkComputePipelineCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .layout = c->layout, .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .pNext = wave32 && c->wave32 ? &wave : NULL, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = shader, .pName = "main", .pSpecializationInfo = count ? &spec : NULL}};
    rc = vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &pi, NULL, &c->pipelines[c->pipeline_count]);
    vkDestroyShaderModule(c->device, shader, NULL);
    if (rc == VK_SUCCESS) ++c->pipeline_count;
    return rc;
}

int citri_add_variant(Compute *c, const uint32_t *code, size_t length, uint32_t count, const uint32_t *values) {
    return add_pipeline(c, code, length, count, values, 0);
}

int citri_add_wave32_variant(Compute *c, const uint32_t *code, size_t length, uint32_t count, const uint32_t *values) {
    return add_pipeline(c, code, length, count, values, 1);
}

int citri_add_matrix_kernel(Compute *c, const uint32_t *code, size_t length, int single_wave) {
    uint32_t size = c->wave32 ? 32 : 64;
    return add_pipeline(c, code, length, single_wave ? 1 : 0, &size, 1);
}

int citri_add_kernel(Compute *c, const uint32_t *code, size_t length) {
    return citri_add_variant(c, code, length, 0, NULL);
}

#define CHECK(call) do { rc = (call); if (rc != VK_SUCCESS) goto fail; } while (0)
// RADV places device-local allocations past the VRAM budget in system
// memory, where the kernels run several times slower; refuse them instead.
static VkResult check_budget(Compute *c, uint32_t type, VkDeviceSize size) {
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
    VkPhysicalDeviceMemoryProperties2 mem = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, .pNext = &budget};
    vkGetPhysicalDeviceMemoryProperties2(c->gpu, &mem);
    uint32_t heap = mem.memoryProperties.memoryTypes[type].heapIndex;
    VkDeviceSize limit = budget.heapBudget[heap] ? budget.heapBudget[heap] : mem.memoryProperties.memoryHeaps[heap].size;
    return budget.heapUsage[heap] + size > limit ? VK_ERROR_OUT_OF_DEVICE_MEMORY : VK_SUCCESS;
}

// CPU-written arenas and readback spans live in system memory: the arena is
// copied to device memory by citri_upload, so staging it in VRAM would hold a
// second copy there while it loads, and the CPU writes cached memory faster.
static VkResult create_mapped_buffer(Compute *c,uint32_t bytes) {
    VkResult rc;
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = bytes,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, .sharingMode = VK_SHARING_MODE_EXCLUSIVE};
    CHECK(vkCreateBuffer(c->device, &bi, NULL, &c->buffer));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(c->device, c->buffer, &req);
    VkPhysicalDeviceMemoryProperties mem;
    vkGetPhysicalDeviceMemoryProperties(c->gpu, &mem);
    VkMemoryPropertyFlags flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t i=mem.memoryTypeCount;
    int best=-1;
    for (uint32_t j=0;j<mem.memoryTypeCount;j++) {
        VkMemoryPropertyFlags properties=mem.memoryTypes[j].propertyFlags;
        if (!(req.memoryTypeBits & (1u<<j)) || (properties & flags)!=flags) continue;
        int local=(properties & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)!=0;
        int cached=(properties & VK_MEMORY_PROPERTY_HOST_CACHED_BIT)!=0;
        int score=2*cached + !local;
        if (score>best) { i=j; best=score; }
    }
    if (i == mem.memoryTypeCount) { rc = VK_ERROR_FEATURE_NOT_PRESENT; goto fail; }
    VkMemoryAllocateInfo alloc = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size, .memoryTypeIndex = i};
    CHECK(vkAllocateMemory(c->device, &alloc, NULL, &c->memory));
    CHECK(vkBindBufferMemory(c->device, c->buffer, c->memory, 0));
    c->mapped_bytes = bytes;
    CHECK(vkMapMemory(c->device, c->memory, 0, bytes, 0, &c->mapped));
    return VK_SUCCESS;
fail:
    return rc;
}

/* Citri's matrix kernels are written for the RDNA3 fragment layout (RDNA4
 * lays fragments out differently, #5). Product names identify RDNA3 under any
 * driver; RADV also names the chip (NAVI3x, or GFX11xx for integrated GPUs). */
static int rdna3(const VkPhysicalDeviceProperties *props) {
    static const char *const names[] = {"RX 7", "PRO W7", "NAVI3", "GFX11"};
    if (props->vendorID != 0x1002) return 0;
    for (size_t i = 0; i < sizeof(names)/sizeof(*names); ++i)
        if (strstr(props->deviceName, names[i])) return 1;
    return 0;
}

/* The GPU at index, or else the most preferred RDNA3 Radeon: an RX 7900 XTX
 * (the target), then another discrete GPU, then an integrated one. */
static VkResult select_gpu(VkInstance instance, int index, VkPhysicalDevice *gpu,
                           VkPhysicalDeviceProperties *props, char *error) {
    uint32_t count = 0;
    VkResult rc = vkEnumeratePhysicalDevices(instance, &count, NULL);
    if (rc != VK_SUCCESS) return rc;
    VkPhysicalDevice *devices = calloc(count ? count : 1, sizeof(*devices));
    if (!devices) return VK_ERROR_OUT_OF_HOST_MEMORY;
    rc = vkEnumeratePhysicalDevices(instance, &count, devices);
    if (rc != VK_SUCCESS && rc != VK_INCOMPLETE) { free(devices); return rc; }
    int best = -1, best_rank = 3;
    for (uint32_t i = 0; i < count; ++i) {
        if (index >= 0 && i != (uint32_t)index) continue;
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(devices[i], &p);
        if (!rdna3(&p)) {
            if (index >= 0)
                snprintf(error, VK_MAX_PHYSICAL_DEVICE_NAME_SIZE + 128,
                         "Vulkan GPU %u is %s. Citri requires an RDNA3 Radeon.", i, p.deviceName);
            continue;
        }
        int rank = strstr(p.deviceName, "7900 XTX") ? 0 : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 1 : 2;
        if (rank < best_rank) { best = (int)i; best_rank = rank; *props = p; }
    }
    if (best >= 0) {
        *gpu = devices[best];
        error[0] = 0;
        free(devices);
        return VK_SUCCESS;
    }
    free(devices);
    if (!error[0]) {
        if (index >= 0)
            snprintf(error, VK_MAX_PHYSICAL_DEVICE_NAME_SIZE + 128, "Vulkan GPU index %d was not found", index);
        else
            strcpy(error, "No RDNA3 Radeon is visible to Vulkan");
    }
    return VK_ERROR_INITIALIZATION_FAILED;
}



/* The device-local memory this process may still allocate on the GPU that
 * citri_create would pick (the memory budget less this process's usage, in
 * the largest device-local heap), before any arena exists. */
int citri_vram_available(int gpu_index, uint64_t *bytes, char error[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE + 128]) {
    error[0] = 0;
    *bytes = 0;
    VkInstance instance;
    VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3};
    VkInstanceCreateInfo info = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
    VkResult rc = vkCreateInstance(&info, NULL, &instance);
    if (rc != VK_SUCCESS) return rc;
    VkPhysicalDevice gpu;
    VkPhysicalDeviceProperties props;
    rc = select_gpu(instance, gpu_index, &gpu, &props, error);
    if (rc == VK_SUCCESS) {
        VkPhysicalDeviceMemoryBudgetPropertiesEXT budget = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
        VkPhysicalDeviceMemoryProperties2 mem = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, .pNext = &budget};
        vkGetPhysicalDeviceMemoryProperties2(gpu, &mem);
        for (uint32_t h = 0; h < mem.memoryProperties.memoryHeapCount; ++h) {
            if (!(mem.memoryProperties.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)) continue;
            VkDeviceSize limit = budget.heapBudget[h] ? budget.heapBudget[h] : mem.memoryProperties.memoryHeaps[h].size;
            VkDeviceSize left = limit > budget.heapUsage[h] ? limit - budget.heapUsage[h] : 0;
            if (left > *bytes) *bytes = left;
        }
    }
    vkDestroyInstance(instance, NULL);
    return rc;
}

int citri_create(Compute **out, uint32_t bytes, const uint32_t *code, size_t length, Compute *parent, int gpu_index, char device_error[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE + 128], int profile_decode, uint32_t host_table_bytes, uint32_t shared_buffers, uint32_t workspace_bytes) {
    device_error[0] = 0;
    Compute *c = calloc(1, sizeof(*c));
    if (!c) return VK_ERROR_OUT_OF_HOST_MEMORY;
    VkResult rc;
    VkPhysicalDevice gpu;
    uint32_t family = 0;
    int timestamps = 0;
    VkPhysicalDeviceProperties props;
    c->bytes = bytes;
    c->workspace_bytes = workspace_bytes;
    c->host_table_bytes = host_table_bytes;
    if (parent) {
        c->gpu = gpu = parent->gpu;
        c->device = parent->device;
        c->wave32 = parent->wave32;
        c->sparse = parent->sparse;
        c->queue = parent->queue;
        family = parent->family;
        timestamps = parent->timestamp_ns > 0;
        vkGetPhysicalDeviceProperties(gpu, &props);
        memcpy(c->name, parent->name, sizeof(c->name));
    } else {
        c->owns_device = 1;
        VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3};
        VkInstanceCreateInfo instance = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
        CHECK(vkCreateInstance(&instance, NULL, &c->instance));
        CHECK(select_gpu(c->instance, gpu_index, &gpu, &props, device_error));
        c->gpu = gpu;
        uint32_t n = 0;
        memcpy(c->name, props.deviceName, sizeof(c->name));
        if (bytes > props.limits.maxStorageBufferRange) { rc = VK_ERROR_FEATURE_NOT_PRESENT; goto fail; }
        vkGetPhysicalDeviceQueueFamilyProperties(gpu, &n, NULL);
        VkQueueFamilyProperties *families = calloc(n, sizeof(*families));
        if (!families) { rc = VK_ERROR_OUT_OF_HOST_MEMORY; goto fail; }
        vkGetPhysicalDeviceQueueFamilyProperties(gpu, &n, families);
        while (family < n && !(families[family].queueFlags & VK_QUEUE_COMPUTE_BIT)) ++family;
        timestamps = family < n && families[family].timestampValidBits == 64;
        int sparse_queue = family < n && (families[family].queueFlags & VK_QUEUE_SPARSE_BINDING_BIT);
        free(families);
        if (family == n) { rc = VK_ERROR_FEATURE_NOT_PRESENT; goto fail; }
        float priority = 1;
        VkDeviceQueueCreateInfo qi = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            .queueFamilyIndex = family, .queueCount = 1, .pQueuePriorities = &priority};
        VkPhysicalDeviceVulkan13Features v13 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        VkPhysicalDeviceFeatures2 features = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &v13};
        vkGetPhysicalDeviceFeatures2(gpu, &features);
        if (!v13.shaderIntegerDotProduct) { rc = VK_ERROR_FEATURE_NOT_PRESENT; goto fail; }
        VkPhysicalDeviceSubgroupSizeControlProperties subgroup = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES};
        VkPhysicalDeviceProperties2 props2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &subgroup};
        vkGetPhysicalDeviceProperties2(gpu, &props2);
        c->wave32 = v13.subgroupSizeControl && subgroup.minSubgroupSize <= 32 && subgroup.maxSubgroupSize >= 32 &&
                    (subgroup.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT);
        v13 = (VkPhysicalDeviceVulkan13Features){.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
            .shaderIntegerDotProduct = VK_TRUE, .subgroupSizeControl = c->wave32};
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR matrix = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
        VkPhysicalDeviceVulkan12Features v12 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = &matrix};
        VkPhysicalDeviceVulkan11Features v11 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, .pNext = &v12};
        features.pNext = &v11;
        vkGetPhysicalDeviceFeatures2(gpu, &features);
        if (workspace_bytes && !v12.shaderStorageBufferArrayNonUniformIndexing) { rc = VK_ERROR_FEATURE_NOT_PRESENT; goto fail; }
        int cooperative = matrix.cooperativeMatrix && v12.shaderFloat16 && v11.storageBuffer16BitAccess;
        matrix.cooperativeMatrixRobustBufferAccess = VK_FALSE;
        v12 = (VkPhysicalDeviceVulkan12Features){.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
            .shaderFloat16 = cooperative, .shaderInt8 = v12.shaderInt8,
            .shaderStorageBufferArrayNonUniformIndexing = workspace_bytes != 0,
            .vulkanMemoryModel = v12.vulkanMemoryModel, .pNext = &matrix};
        v11 = (VkPhysicalDeviceVulkan11Features){.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
            .storageBuffer16BitAccess = cooperative, .pNext = &v12};
        if (!cooperative) v12.pNext = NULL;
        v13.pNext = &v11;
        const char *extensions[] = {VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME};
        // Shared regions bind arena tails sparsely, aliasing another arena.
        c->sparse = sparse_queue && features.features.sparseBinding && features.features.sparseResidencyBuffer &&
                    features.features.sparseResidencyAliased;
        VkPhysicalDeviceFeatures2 enabled = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &v13};
        enabled.features.sparseBinding = enabled.features.sparseResidencyBuffer =
            enabled.features.sparseResidencyAliased = c->sparse ? VK_TRUE : VK_FALSE;
        VkDeviceCreateInfo di = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            .queueCreateInfoCount = 1, .pQueueCreateInfos = &qi, .pNext = &enabled,
            .enabledExtensionCount = cooperative ? 1u : 0u, .ppEnabledExtensionNames = extensions};
        CHECK(vkCreateDevice(gpu, &di, NULL, &c->device));
        vkGetDeviceQueue(c->device, family, 0, &c->queue);
    }
    c->family = family;
    if (bytes > props.limits.maxStorageBufferRange) { rc = VK_ERROR_FEATURE_NOT_PRESENT; goto fail; }
    CHECK(create_mapped_buffer(c,bytes));
    if (shared_buffers>6) { rc=VK_ERROR_INITIALIZATION_FAILED; goto fail; }
    uint32_t bindings = c->bindings = (host_table_bytes ? 2 : 1) + shared_buffers;
    VkDescriptorSetLayoutBinding binding[8];
    for (uint32_t i=0; i<bindings; ++i)
        binding[i] = (VkDescriptorSetLayoutBinding){.binding=i, .descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount=1, .stageFlags=VK_SHADER_STAGE_COMPUTE_BIT};
    if (workspace_bytes) binding[0].descriptorCount = 2;
    VkDescriptorSetLayoutCreateInfo sl = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = bindings, .pBindings = binding};
    CHECK(vkCreateDescriptorSetLayout(c->device, &sl, NULL, &c->set_layout));
    VkPushConstantRange push = {.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .size = 64};
    VkPipelineLayoutCreateInfo pl = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1, .pSetLayouts = &c->set_layout, .pushConstantRangeCount = 1, .pPushConstantRanges = &push};
    CHECK(vkCreatePipelineLayout(c->device, &pl, NULL, &c->layout));
    CHECK(citri_add_kernel(c, code, length));
    VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, bindings + (workspace_bytes != 0)};
    VkDescriptorPoolCreateInfo dp = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &ps};
    CHECK(vkCreateDescriptorPool(c->device, &dp, NULL, &c->descriptors));
    VkDescriptorSetAllocateInfo sa = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = c->descriptors, .descriptorSetCount = 1, .pSetLayouts = &c->set_layout};
    CHECK(vkAllocateDescriptorSets(c->device, &sa, &c->set));
    VkDescriptorBufferInfo db = {c->buffer, 0, bytes};
    VkWriteDescriptorSet write = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = c->set, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &db};
    vkUpdateDescriptorSets(c->device, 1, &write, 0, NULL);
    if (workspace_bytes) {
        if (parent) {
            if (parent->workspace_bytes != workspace_bytes) { rc = VK_ERROR_INITIALIZATION_FAILED; goto fail; }
            c->workspace = parent->workspace;
        } else {
            c->owns_workspace = 1;
            VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = workspace_bytes,
                .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT};
            CHECK(vkCreateBuffer(c->device, &bi, NULL, &c->workspace));
            VkMemoryRequirements req;
            VkPhysicalDeviceMemoryProperties mem;
            vkGetBufferMemoryRequirements(c->device, c->workspace, &req);
            vkGetPhysicalDeviceMemoryProperties(c->gpu, &mem);
            uint32_t i = 0;
            while (i < mem.memoryTypeCount && (!(req.memoryTypeBits & (1u << i)) ||
                   !(mem.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))) ++i;
            if (i == mem.memoryTypeCount) { rc = VK_ERROR_FEATURE_NOT_PRESENT; goto fail; }
            CHECK(check_budget(c, i, req.size));
            VkMemoryAllocateInfo alloc = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = req.size, .memoryTypeIndex = i};
            CHECK(vkAllocateMemory(c->device, &alloc, NULL, &c->workspace_memory));
            CHECK(vkBindBufferMemory(c->device, c->workspace, c->workspace_memory, 0));
        }
        db = (VkDescriptorBufferInfo){c->workspace, 0, workspace_bytes};
        write.dstArrayElement = 1;
        vkUpdateDescriptorSets(c->device, 1, &write, 0, NULL);
    }
    VkCommandPoolCreateInfo cp = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = family};
    CHECK(vkCreateCommandPool(c->device, &cp, NULL, &c->commands));
    VkCommandBufferAllocateInfo ca = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c->commands, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    CHECK(vkAllocateCommandBuffers(c->device, &ca, &c->cmd));
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    CHECK(vkBeginCommandBuffer(c->cmd, &begin));
    c->schedules[CITRI_PREFILL][0] = c->cmd;
    c->recording_mode = CITRI_MODE(CITRI_PREFILL, 0);
    // CITRI_PROFILE_PROMPT times the prompt batch, which citri_begin_prompt
    // names; otherwise decode, unless a verification width is chosen.
    c->profile_mode = getenv("CITRI_PROFILE_PROMPT") ? CITRI_MODE(CITRI_NONE, 0) : CITRI_MODE(CITRI_PREFILL, 0);
    const char *width = getenv("CITRI_PROFILE_VERIFY_WIDTH");
    if (width) {
        if (width[0] < '2' || width[0] > '8' || width[1]) { rc = VK_ERROR_INITIALIZATION_FAILED; goto fail; }
        c->profile_mode = CITRI_MODE(CITRI_VERIFY, width[0] - '0');
    }
    c->timestamp_ns = timestamps ? props.limits.timestampPeriod : 0;
    if (timestamps && (profile_decode || getenv("CITRI_PROFILE") || getenv("CITRI_PROFILE_PROMPT") || width)) {
        VkQueryPoolCreateInfo query = {.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = MAX_TIMESTAMPS};
        CHECK(vkCreateQueryPool(c->device, &query, NULL, &c->timers));
        if (c->profile_mode == c->recording_mode) vkCmdResetQueryPool(c->cmd, c->timers, 0, MAX_TIMESTAMPS);
    }
    vkCmdBindPipeline(c->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipelines[0]);
    *out = c;
    return VK_SUCCESS;
fail:
    citri_free(c);
    return rc;
}

uint32_t citri_mapped_bytes(Compute *c) { return c->mapped_bytes; }
void *citri_mapped(Compute *c) { return c->mapped; }
const char *citri_device_name(Compute *c) { return c->name; }

static void barrier(Compute *c, VkPipelineStageFlags dst, VkAccessFlags access) {
    VkMemoryBarrier b = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = access};
    vkCmdPipelineBarrier(c->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, dst, 0, 1, &b, 0, NULL, 0, NULL);
}

void citri_dispatch(Compute *c, const uint32_t params[4], uint32_t groups) {
    vkCmdBindDescriptorSets(c->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->layout, 0, 1, &c->set, 0, NULL);
    vkCmdPushConstants(c->cmd, c->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, params);
    vkCmdDispatch(c->cmd, groups, 1, 1);
    barrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
}

static void record_grid(Compute *c, uint32_t kernel, const uint32_t params[16], uint32_t groups, uint32_t batch, uint32_t depth, int join) {
    int timed = c->profile_mode == c->recording_mode && c->timers && c->timed_dispatches < MAX_TIMESTAMPS / 2;
    if (timed) vkCmdWriteTimestamp(c->cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, c->timers, 2*c->timed_dispatches);
    vkCmdBindPipeline(c->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipelines[kernel]);
    vkCmdBindDescriptorSets(c->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->layout, 0, 1, &c->set, 0, NULL);
    vkCmdPushConstants(c->cmd, c->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 64, params);
    vkCmdDispatch(c->cmd, groups, batch, depth);
    if (join) barrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    if (timed) vkCmdWriteTimestamp(c->cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, c->timers, 2*c->timed_dispatches++ + 1);
}

void citri_record_grid(Compute *c, uint32_t kernel, const uint32_t params[16], uint32_t groups, uint32_t batch, uint32_t depth) {
    record_grid(c,kernel,params,groups,batch,depth,1);
}

// The following independent dispatch provides the barrier for both grids.
void citri_record_grid_unjoined(Compute *c, uint32_t kernel, const uint32_t params[16], uint32_t groups, uint32_t batch, uint32_t depth) {
    record_grid(c,kernel,params,groups,batch,depth,0);
}

void citri_record(Compute *c, uint32_t kernel, const uint32_t params[16], uint32_t groups) {
    citri_record_grid(c, kernel, params, groups, 1, 1);
}

static void memory_barrier(VkCommandBuffer cmd, VkPipelineStageFlags src, VkAccessFlags src_access,
                           VkPipelineStageFlags dst, VkAccessFlags dst_access) {
    VkMemoryBarrier b = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = src_access,
        .dstAccessMask = dst_access};
    vkCmdPipelineBarrier(cmd, src, dst, 0, 1, &b, 0, NULL, 0, NULL);
}

// Upload the initialized arena once. Only the per-token input and output ranges
// cross the host bus on replay. The other callers can still use a mapped arena.
static int allocate_local(Compute *c) {
    VkResult rc;
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = c->bytes,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT};
    // Arenas in a region are always bound sparsely, so that the region's
    // memory can be freed and replaced without touching the buffer.
    int sparse = c->region != NULL;
    if (sparse)
        bi.flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT |
                   VK_BUFFER_CREATE_SPARSE_ALIASED_BIT;
    CHECK(vkCreateBuffer(c->device, &bi, NULL, &c->local_buffer));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(c->device, c->local_buffer, &req);
    if (c->region) {
        CitriRegion *r = c->region;
        if (!(req.memoryTypeBits & (1u << r->type)) || c->region_offset % req.alignment)
            return VK_ERROR_INITIALIZATION_FAILED;
        VkDeviceSize shared = 0, end = 0;
        // A range to the arena's end covers the buffer's rounded size.
        if (c->region_ranges[2*c->region_count-2] + c->region_ranges[2*c->region_count-1] == c->bytes)
            c->region_ranges[2*c->region_count-1] = req.size - c->region_ranges[2*c->region_count-2];
        for (uint32_t k = 0; k < c->region_count; ++k) {
            VkDeviceSize start = c->region_ranges[2*k], length = c->region_ranges[2*k+1];
            if (start < end || start % req.alignment || length % req.alignment || start + length > req.size)
                return VK_ERROR_INITIALIZATION_FAILED;
            shared += length;
            end = start + length;
        }
        if (c->region_offset + shared > r->bytes) return VK_ERROR_INITIALIZATION_FAILED;
        // The arena's own memory holds the bytes around the ranges, in order.
        VkDeviceSize own = req.size - shared;
        if (own) {
            CHECK(check_budget(c, r->type, own));
            VkMemoryAllocateInfo alloc = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                .allocationSize = own, .memoryTypeIndex = r->type};
            CHECK(vkAllocateMemory(c->device, &alloc, NULL, &c->local_memory));
        }
        VkSparseMemoryBind *binds = calloc(2*c->region_count + 1, sizeof(*binds));
        if (!binds) return VK_ERROR_OUT_OF_HOST_MEMORY;
        uint32_t n = 0;
        VkDeviceSize at = 0, own_at = 0, region_at = c->region_offset;
        for (uint32_t k = 0; k <= c->region_count; ++k) {
            VkDeviceSize start = k < c->region_count ? c->region_ranges[2*k] : req.size;
            if (start > at) {
                binds[n++] = (VkSparseMemoryBind){.resourceOffset = at, .size = start - at, .memory = c->local_memory,
                                                  .memoryOffset = own_at};
                own_at += start - at;
            }
            if (k == c->region_count) break;
            VkDeviceSize length = c->region_ranges[2*k+1];
            binds[n++] = (VkSparseMemoryBind){.resourceOffset = start, .size = length, .memory = r->memory,
                                              .memoryOffset = region_at};
            region_at += length;
            at = start + length;
        }
        VkSparseBufferMemoryBindInfo buffer = {.buffer = c->local_buffer, .bindCount = n, .pBinds = binds};
        VkBindSparseInfo bind = {.sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO, .bufferBindCount = 1, .pBufferBinds = &buffer};
        VkFenceCreateInfo fi = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VkFence fence;
        rc = vkCreateFence(c->device, &fi, NULL, &fence);
        if (rc == VK_SUCCESS) {
            rc = vkQueueBindSparse(c->queue, 1, &bind, fence);
            if (rc == VK_SUCCESS) rc = vkWaitForFences(c->device, 1, &fence, VK_TRUE, UINT64_MAX);
            vkDestroyFence(c->device, fence, NULL);
        }
        free(binds);
        return rc;
    }
    VkPhysicalDeviceMemoryProperties mem;
    vkGetPhysicalDeviceMemoryProperties(c->gpu, &mem);
    uint32_t i = 0;
    while (i < mem.memoryTypeCount && (!(req.memoryTypeBits & (1u << i)) ||
           !(mem.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))) ++i;
    if (i == mem.memoryTypeCount) return VK_ERROR_FEATURE_NOT_PRESENT;
    CHECK(check_budget(c, i, req.size));
    VkMemoryAllocateInfo alloc = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size, .memoryTypeIndex = i};
    CHECK(vkAllocateMemory(c->device, &alloc, NULL, &c->local_memory));
    CHECK(vkBindBufferMemory(c->device, c->local_buffer, c->local_memory, 0));
    return VK_SUCCESS;
fail:
    return rc;
}

/* A region for arenas of c's device, checked against the VRAM budget. Its
 * memory type suits plain and sparse arenas; alignment() gives the page that
 * placements must respect. */
int citri_region_create(Compute *c, uint64_t bytes, CitriRegion **out) {
    VkResult rc;
    *out = NULL;
    if (!c->sparse) return VK_ERROR_FEATURE_NOT_PRESENT;
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = 1 << 20,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT};
    VkBuffer probe[2];
    VkMemoryRequirements req[2];
    for (int k = 0; k < 2; ++k) {
        bi.flags = k ? VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT |
                       VK_BUFFER_CREATE_SPARSE_ALIASED_BIT : 0;
        if ((rc = vkCreateBuffer(c->device, &bi, NULL, &probe[k])) != VK_SUCCESS) return rc;
        vkGetBufferMemoryRequirements(c->device, probe[k], &req[k]);
        vkDestroyBuffer(c->device, probe[k], NULL);
    }
    VkPhysicalDeviceMemoryProperties mem;
    vkGetPhysicalDeviceMemoryProperties(c->gpu, &mem);
    uint32_t bits = req[0].memoryTypeBits & req[1].memoryTypeBits, i = 0;
    while (i < mem.memoryTypeCount && (!(bits & (1u << i)) ||
           !(mem.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))) ++i;
    if (i == mem.memoryTypeCount) return VK_ERROR_FEATURE_NOT_PRESENT;
    if ((rc = check_budget(c, i, bytes)) != VK_SUCCESS) return rc;
    CitriRegion *r = calloc(1, sizeof(*r));
    if (!r) return VK_ERROR_OUT_OF_HOST_MEMORY;
    VkMemoryAllocateInfo alloc = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = bytes, .memoryTypeIndex = i};
    if ((rc = vkAllocateMemory(c->device, &alloc, NULL, &r->memory)) != VK_SUCCESS) { free(r); return rc; }
    r->device = c->device;
    r->bytes = bytes;
    r->type = i;
    *out = r;
    return VK_SUCCESS;
}

void citri_region_free(CitriRegion *r) {
    if (!r) return;
    vkFreeMemory(r->device, r->memory, NULL);
    free(r->users);
    free(r);
}

// Binds every user's ranges to memory (VK_NULL_HANDLE unbinds them).
static VkResult bind_region_users(CitriRegion *r, VkDeviceMemory memory) {
    VkResult rc = VK_SUCCESS;
    uint32_t total = 0;
    for (uint32_t u = 0; u < r->user_count; ++u) total += r->users[u]->region_count;
    VkSparseMemoryBind *binds = calloc(total ? total : 1, sizeof(*binds));
    VkSparseBufferMemoryBindInfo *infos = calloc(r->user_count ? r->user_count : 1, sizeof(*infos));
    if (!binds || !infos) { free(binds); free(infos); return VK_ERROR_OUT_OF_HOST_MEMORY; }
    uint32_t n = 0;
    for (uint32_t u = 0; u < r->user_count; ++u) {
        Compute *c = r->users[u];
        VkDeviceSize at = c->region_offset;
        infos[u] = (VkSparseBufferMemoryBindInfo){.buffer = c->local_buffer, .bindCount = c->region_count, .pBinds = binds + n};
        for (uint32_t k = 0; k < c->region_count; ++k) {
            binds[n++] = (VkSparseMemoryBind){.resourceOffset = c->region_ranges[2*k], .size = c->region_ranges[2*k+1],
                                              .memory = memory, .memoryOffset = memory ? at : 0};
            at += c->region_ranges[2*k+1];
        }
    }
    VkBindSparseInfo bind = {.sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO, .bufferBindCount = r->user_count, .pBufferBinds = infos};
    VkFenceCreateInfo fi = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence;
    if (r->user_count && (rc = vkCreateFence(r->device, &fi, NULL, &fence)) == VK_SUCCESS) {
        rc = vkQueueBindSparse(r->users[0]->queue, 1, &bind, fence);
        if (rc == VK_SUCCESS) rc = vkWaitForFences(r->device, 1, &fence, VK_TRUE, UINT64_MAX);
        vkDestroyFence(r->device, fence, NULL);
    }
    free(binds);
    free(infos);
    return rc;
}

/* Frees the region's memory once the queue is idle; its users must not run
 * until citri_region_acquire gives it memory again. */
int citri_region_release(CitriRegion *r) {
    if (!r->memory || !r->user_count) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult rc = vkQueueWaitIdle(r->users[0]->queue);
    if (rc == VK_SUCCESS) rc = bind_region_users(r, VK_NULL_HANDLE);
    if (rc != VK_SUCCESS) return rc;
    vkFreeMemory(r->device, r->memory, NULL);
    r->memory = VK_NULL_HANDLE;
    return VK_SUCCESS;
}

/* New memory for a released region, checked against the VRAM budget and
 * bound where the old was. Its contents are undefined: users restore them. */
int citri_region_acquire(CitriRegion *r) {
    if (r->memory || !r->user_count) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult rc = check_budget(r->users[0], r->type, r->bytes);
    if (rc != VK_SUCCESS) return rc;
    VkMemoryAllocateInfo alloc = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = r->bytes, .memoryTypeIndex = r->type};
    VkDeviceMemory memory;
    if ((rc = vkAllocateMemory(r->device, &alloc, NULL, &memory)) != VK_SUCCESS) return rc;
    if ((rc = bind_region_users(r, memory)) != VK_SUCCESS) { vkFreeMemory(r->device, memory, NULL); return rc; }
    r->memory = memory;
    return VK_SUCCESS;
}

// The GPU's PCI address as "domain:bus:device.function", in lower case.
int citri_pci_address(Compute *c, char out[16]) {
    VkPhysicalDevicePCIBusInfoPropertiesEXT pci = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT};
    VkPhysicalDeviceProperties2 props = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &pci};
    vkGetPhysicalDeviceProperties2(c->gpu, &props);
    if (!pci.pciBus && !pci.pciDevice && !pci.pciDomain) return VK_ERROR_FEATURE_NOT_PRESENT;
    snprintf(out, 16, "%04x:%02x:%02x.%x", pci.pciDomain, pci.pciBus, pci.pciDevice, pci.pciFunction);
    return VK_SUCCESS;
}

// The sparse page: arena splits and region offsets are multiples of it.
uint64_t citri_region_alignment(Compute *c) {
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = 1 << 20,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT | VK_BUFFER_CREATE_SPARSE_ALIASED_BIT};
    VkBuffer probe;
    if (!c->sparse || vkCreateBuffer(c->device, &bi, NULL, &probe) != VK_SUCCESS) return 0;
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(c->device, probe, &req);
    vkDestroyBuffer(c->device, probe, NULL);
    return req.alignment;
}

/* Place count ranges of the arena (byte start and length pairs, ascending
 * and page-aligned) consecutively in the region from offset, before the
 * upload; one range of the arena's whole size places all of it. */
int citri_place_in_region(Compute *c, CitriRegion *r, uint64_t offset, const uint64_t *ranges, uint32_t count) {
    if (c->local_buffer || c->region || !r || r->device != c->device || !count) return VK_ERROR_INITIALIZATION_FAILED;
    for (uint32_t k = 0; k < count; ++k)
        if (!ranges[2*k+1] || ranges[2*k] + ranges[2*k+1] > c->bytes) return VK_ERROR_INITIALIZATION_FAILED;
    c->region_ranges = malloc(2 * count * sizeof(*c->region_ranges));
    if (!c->region_ranges) return VK_ERROR_OUT_OF_HOST_MEMORY;
    memcpy(c->region_ranges, ranges, 2 * count * sizeof(*c->region_ranges));
    Compute **users = realloc(r->users, (r->user_count + 1) * sizeof(*users));
    if (!users) return VK_ERROR_OUT_OF_HOST_MEMORY;
    users[r->user_count++] = c;
    r->users = users;
    c->region_count = count;
    c->region = r;
    c->region_offset = offset;
    return VK_SUCCESS;
}

// A device buffer of the arena's own, outside any region.
int citri_side_create(Compute *c, uint64_t bytes) {
    VkResult rc;
    if (c->side || !bytes) return VK_ERROR_INITIALIZATION_FAILED;
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = bytes,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT};
    CHECK(vkCreateBuffer(c->device, &bi, NULL, &c->side));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(c->device, c->side, &req);
    VkPhysicalDeviceMemoryProperties mem;
    vkGetPhysicalDeviceMemoryProperties(c->gpu, &mem);
    uint32_t i = 0;
    while (i < mem.memoryTypeCount && (!(req.memoryTypeBits & (1u << i)) ||
           !(mem.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))) ++i;
    if (i == mem.memoryTypeCount) return VK_ERROR_FEATURE_NOT_PRESENT;
    CHECK(check_budget(c, i, req.size));
    VkMemoryAllocateInfo alloc = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = req.size, .memoryTypeIndex = i};
    CHECK(vkAllocateMemory(c->device, &alloc, NULL, &c->side_memory));
    CHECK(vkBindBufferMemory(c->device, c->side, c->side_memory, 0));
    return VK_SUCCESS;
fail:
    return rc;
}

/* Copy between the arena and its side buffer: triples of arena byte
 * offset, side byte offset and length, into the side buffer when to_side.
 * Runs after the queue's earlier work and before its later work. */
int citri_side_copy(Compute *c, const uint64_t *triples, uint32_t count, int to_side) {
    VkResult rc;
    if (!c->side || !c->local_buffer || !count) return VK_ERROR_INITIALIZATION_FAILED;
    VkBufferCopy *copies = calloc(count, sizeof(*copies));
    if (!copies) return VK_ERROR_OUT_OF_HOST_MEMORY;
    for (uint32_t i = 0; i < count; ++i)
        copies[i] = to_side ? (VkBufferCopy){triples[3*i], triples[3*i+1], triples[3*i+2]}
                            : (VkBufferCopy){triples[3*i+1], triples[3*i], triples[3*i+2]};
    VkCommandBuffer tmp;
    VkCommandBufferAllocateInfo ca = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c->commands, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    if ((rc = vkAllocateCommandBuffers(c->device, &ca, &tmp)) != VK_SUCCESS) { free(copies); return rc; }
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    CHECK(vkBeginCommandBuffer(tmp, &begin));
    memory_barrier(tmp, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                   VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    vkCmdCopyBuffer(tmp, to_side ? c->local_buffer : c->side, to_side ? c->side : c->local_buffer, count, copies);
    memory_barrier(tmp, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
    CHECK(vkEndCommandBuffer(tmp));
    VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &tmp};
    CHECK(vkQueueSubmit(c->queue, 1, &submit, VK_NULL_HANDLE));
    rc = vkQueueWaitIdle(c->queue);
fail:
    vkFreeCommandBuffers(c->device, c->commands, 1, &tmp);
    free(copies);
    return rc;
}

/* Keep host copies of the arena ranges (byte offset and length pairs) that
 * another user of the region overwrites, from the uploaded image; call it
 * after upload and before compaction frees that image. */
int citri_keep_image(Compute *c, const uint64_t *ranges, uint32_t count) {
    VkResult rc;
    if (!c->local_buffer || !c->mapped || c->image_buffer || !count) return VK_ERROR_INITIALIZATION_FAILED;
    VkDeviceSize total = 0;
    for (uint32_t i = 0; i < count; ++i) {
        if (ranges[2*i] + ranges[2*i+1] > c->bytes || !ranges[2*i+1]) return VK_ERROR_INITIALIZATION_FAILED;
        total += ranges[2*i+1];
    }
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = total, .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT};
    CHECK(vkCreateBuffer(c->device, &bi, NULL, &c->image_buffer));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(c->device, c->image_buffer, &req);
    VkPhysicalDeviceMemoryProperties mem;
    vkGetPhysicalDeviceMemoryProperties(c->gpu, &mem);
    VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t i = 0;
    while (i < mem.memoryTypeCount && (!(req.memoryTypeBits & (1u << i)) ||
           (mem.memoryTypes[i].propertyFlags & want) != want ||
           (mem.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))) ++i;
    if (i == mem.memoryTypeCount) return VK_ERROR_FEATURE_NOT_PRESENT;
    VkMemoryAllocateInfo alloc = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = req.size, .memoryTypeIndex = i};
    CHECK(vkAllocateMemory(c->device, &alloc, NULL, &c->image_memory));
    CHECK(vkBindBufferMemory(c->device, c->image_buffer, c->image_memory, 0));
    uint8_t *host;
    CHECK(vkMapMemory(c->device, c->image_memory, 0, total, 0, (void **)&host));
    c->image_copies = calloc(count, sizeof(*c->image_copies));
    if (!c->image_copies) { vkUnmapMemory(c->device, c->image_memory); return VK_ERROR_OUT_OF_HOST_MEMORY; }
    VkDeviceSize at = 0;
    for (uint32_t k = 0; k < count; ++k) {
        memcpy(host + at, (const uint8_t *)c->mapped + ranges[2*k], ranges[2*k+1]);
        c->image_copies[k] = (VkBufferCopy){.srcOffset = at, .dstOffset = ranges[2*k], .size = ranges[2*k+1]};
        at += ranges[2*k+1];
    }
    vkUnmapMemory(c->device, c->image_memory);
    c->image_count = count;
    return VK_SUCCESS;
fail:
    return rc;
}

// Copy the kept ranges back into the arena, ready for its schedules.
int citri_restore_image(Compute *c) {
    VkResult rc;
    if (!c->image_count) return VK_ERROR_INITIALIZATION_FAILED;
    VkCommandBuffer tmp;
    VkCommandBufferAllocateInfo ca = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c->commands, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    CHECK(vkAllocateCommandBuffers(c->device, &ca, &tmp));
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    CHECK(vkBeginCommandBuffer(tmp, &begin));
    memory_barrier(tmp, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                   VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    vkCmdCopyBuffer(tmp, c->image_buffer, c->local_buffer, c->image_count, c->image_copies);
    memory_barrier(tmp, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    CHECK(vkEndCommandBuffer(tmp));
    VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &tmp};
    CHECK(vkQueueSubmit(c->queue, 1, &submit, VK_NULL_HANDLE));
    rc = vkQueueWaitIdle(c->queue);
    vkFreeCommandBuffers(c->device, c->commands, 1, &tmp);
    return rc;
fail:
    return rc;
}

// Recurrent-depth passes share weights in the owner's buffer. Each pass
// initializes only its disjoint region for state, parameters, and scratch.
int citri_upload_region(Compute *c, Compute *owner, uint32_t offset) {
    VkResult rc;
    if (offset >= c->bytes || c->local_buffer) return VK_ERROR_INITIALIZATION_FAILED;
    if (owner) {
        if (!owner->local_buffer || owner->device != c->device || c->bytes > owner->bytes)
            return VK_ERROR_INITIALIZATION_FAILED;
        c->local_buffer = owner->local_buffer;
        c->borrows_local = 1;
    } else {
        CHECK(allocate_local(c));
    }
    VkDescriptorBufferInfo db = {c->local_buffer, 0, c->bytes};
    VkWriteDescriptorSet write = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = c->set, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &db};
    vkUpdateDescriptorSets(c->device, 1, &write, 0, NULL);
    VkCommandBuffer tmp;
    VkCommandBufferAllocateInfo ca = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c->commands, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    CHECK(vkAllocateCommandBuffers(c->device, &ca, &tmp));
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    CHECK(vkBeginCommandBuffer(tmp, &begin));
    VkBufferCopy copy = {offset, offset, c->bytes-offset};
    vkCmdCopyBuffer(tmp, c->buffer, c->local_buffer, 1, &copy);
    memory_barrier(tmp, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    CHECK(vkEndCommandBuffer(tmp));
    VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &tmp};
    CHECK(vkQueueSubmit(c->queue, 1, &submit, VK_NULL_HANDLE));
    CHECK(vkQueueWaitIdle(c->queue));
    vkFreeCommandBuffers(c->device, c->commands, 1, &tmp);
    return VK_SUCCESS;
fail:
    return rc;
}

int citri_upload(Compute *c) { return citri_upload_region(c, NULL, 0); }

// Once the device copy is ready, replace the upload allocation with just
// the host-visible ranges used by the recorded command buffers.
int citri_compact_staging(Compute *c,const uint64_t *ranges,uint32_t count) {
    if (!count || !c->local_buffer || c->spans) return VK_ERROR_INITIALIZATION_FAILED;
    TransferSpan *spans=calloc(count,sizeof(*spans));
    if (!spans) return VK_ERROR_OUT_OF_HOST_MEMORY;
    c->spans=spans;
    uint32_t bytes=0;
    for (uint32_t i=0;i<count;i++) {
        uint64_t start=ranges[2*i],length=ranges[2*i+1];
        uint32_t limit=start>>32 ? c->workspace_bytes : c->bytes;
        uint32_t offset=(uint32_t)start;
        if (start>>33 || !length || offset>limit || length>limit-offset || length>UINT32_MAX-bytes ||
            (i && start<spans[i-1].device+spans[i-1].bytes)) return VK_ERROR_INITIALIZATION_FAILED;
        spans[i]=(TransferSpan){start,length,bytes};
        bytes+=length;
    }
    if (c->host_table_bytes > UINT32_MAX-bytes) return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    c->host_table_offset=bytes;
    VkBuffer upload=c->buffer;
    VkDeviceMemory allocation=c->memory;
    void *mapped=c->mapped;
    c->buffer=VK_NULL_HANDLE;
    c->memory=VK_NULL_HANDLE;
    c->mapped=NULL;
    VkResult rc=create_mapped_buffer(c,bytes+c->host_table_bytes);
    if (rc==VK_SUCCESS)
        for (uint32_t i=0;i<count;i++)
            if (!(spans[i].device>>32))
                memcpy((char *)c->mapped+spans[i].host,(char *)mapped+spans[i].device,spans[i].bytes);
    vkUnmapMemory(c->device,allocation);
    vkDestroyBuffer(c->device,upload,NULL);
    vkFreeMemory(c->device,allocation,NULL);
    if (rc==VK_SUCCESS && c->host_table_bytes) {
        VkDescriptorBufferInfo db={c->buffer,0,bytes+c->host_table_bytes};
        VkWriteDescriptorSet write={.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,.dstSet=c->set,.dstBinding=1,
            .descriptorCount=1,.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,.pBufferInfo=&db};
        vkUpdateDescriptorSets(c->device,1,&write,0,NULL);
    }
    c->span_count=count;
    return rc;
}

uint32_t citri_host_table_offset(Compute *c) { return c->host_table_offset; }

static uint32_t transfer_offset(Compute *c,uint64_t offset,uint32_t bytes) {
    if (!c->spans) return offset;
    for (uint32_t i=0;i<c->span_count;i++) {
        TransferSpan r=c->spans[i];
        uint64_t delta=offset-r.device;
        if (delta<=r.bytes && bytes<=r.bytes-delta) return r.host+delta;
    }
    return UINT32_MAX;
}

void *citri_transfer_address(Compute *c,uint64_t offset,uint32_t bytes) {
    if (!c->spans && (offset > c->mapped_bytes || bytes > c->mapped_bytes - offset)) return NULL;
    uint32_t host=transfer_offset(c,offset,bytes);
    return host==UINT32_MAX ? NULL : (char *)c->mapped+host;
}

// Copy one chunk of occupied KV rows between the device and mapped staging.
int citri_transfer_kv(Compute *c, uint32_t offset, uint32_t scratch, uint32_t n, int upload) {
    uint32_t host = transfer_offset(c, scratch, n);
    if (host == UINT32_MAX || !n || ((n | offset) & 3) ||
        offset > c->bytes || n > c->bytes - offset) return VK_ERROR_INITIALIZATION_FAILED;
    VkCommandBuffer cmd;
    VkCommandBufferAllocateInfo alloc = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c->commands, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    VkResult rc = vkAllocateCommandBuffers(c->device, &alloc, &cmd);
    if (rc != VK_SUCCESS) return rc;
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    rc = vkBeginCommandBuffer(cmd, &begin);
    if (rc == VK_SUCCESS) {
        memory_barrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                       VK_ACCESS_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
        VkBufferCopy copy = {upload ? host : offset, upload ? offset : host, n};
        vkCmdCopyBuffer(cmd, upload ? c->buffer : c->local_buffer, upload ? c->local_buffer : c->buffer, 1, &copy);
        memory_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_MEMORY_READ_BIT);
        rc = vkEndCommandBuffer(cmd);
    }
    VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd};
    if (rc == VK_SUCCESS) rc = vkQueueSubmit(c->queue, 1, &submit, VK_NULL_HANDLE);
    if (rc == VK_SUCCESS) rc = vkQueueWaitIdle(c->queue);
    vkFreeCommandBuffers(c->device, c->commands, 1, &cmd);
    return rc;
}

// Upload n input ranges with one barrier on each side, rather than one per
// range: a run's inputs (tokens, positions, PLE rows, rotary positions...)
// are recorded together.
void citri_inputs(Compute *c, const uint64_t *offsets, const uint32_t *bytes, unsigned n) {
    VkBufferCopy local[16], shared[16];
    unsigned nlocal = 0, nshared = 0;
    if (n > 16) { c->invalid_transfer=1; return; }
    for (unsigned i = 0; i < n; ++i) {
        uint32_t host=transfer_offset(c,offsets[i],bytes[i]);
        if (host==UINT32_MAX) { c->invalid_transfer=1; return; }
        VkBufferCopy copy = {host, (uint32_t)offsets[i], bytes[i]};
        if (offsets[i] >> 32) shared[nshared++] = copy; else local[nlocal++] = copy;
    }
    // A shared input may reuse bytes just read by the preceding group's
    // compute dispatches or residual copy. Order the overwrite after both.
    if (nshared)
        memory_barrier(c->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    if (nlocal) vkCmdCopyBuffer(c->cmd, c->buffer, c->local_buffer, nlocal, local);
    if (nshared) vkCmdCopyBuffer(c->cmd, c->buffer, c->workspace, nshared, shared);
    memory_barrier(c->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
}

void citri_input(Compute *c, uint64_t offset, uint32_t bytes) { citri_inputs(c, &offset, &bytes, 1); }

void citri_output(Compute *c, uint64_t offset, uint32_t bytes) {
    uint32_t host=transfer_offset(c,offset,bytes);
    if (host==UINT32_MAX) { c->invalid_transfer=1; return; }
    VkBufferCopy copy = {(uint32_t)offset, host, bytes};
    memory_barrier(c->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                   VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    vkCmdCopyBuffer(c->cmd, offset>>32 ? c->workspace : c->local_buffer, c->buffer, 1, &copy);
    memory_barrier(c->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
}

int citri_finish(Compute *c) {
    if (c->invalid_transfer) return VK_ERROR_INITIALIZATION_FAILED;
    barrier(c, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    return vkEndCommandBuffer(c->cmd);
}

int citri_run(Compute *c) {
    VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &c->cmd};
    VkResult rc = vkQueueSubmit(c->queue, 1, &submit, VK_NULL_HANDLE);
    return rc == VK_SUCCESS ? vkQueueWaitIdle(c->queue) : rc;
}

int citri_last_times(Compute *c, double *ms, uint32_t capacity) {
    uint64_t ticks[MAX_TIMESTAMPS];
    uint32_t n = c->timed_dispatches;
    if (!n || n > capacity) return 0;
    if (vkGetQueryPoolResults(c->device, c->timers, 0, 2*n, sizeof(ticks), ticks, sizeof(*ticks),
                              VK_QUERY_RESULT_64_BIT) != VK_SUCCESS) return 0;
    for (uint32_t i = 0; i < n; ++i) ms[i] = (ticks[2*i+1]-ticks[2*i]) * (double)c->timestamp_ns / 1e6;
    return n;
}

// Absolute device times in ns: start and end of each timed dispatch.
int citri_last_ticks(Compute *c, double *ns, uint32_t capacity) {
    uint64_t ticks[MAX_TIMESTAMPS];
    uint32_t n = c->timed_dispatches;
    if (!n || n > capacity) return 0;
    if (vkGetQueryPoolResults(c->device, c->timers, 0, 2*n, sizeof(ticks), ticks, sizeof(*ticks),
                              VK_QUERY_RESULT_64_BIT) != VK_SUCCESS) return 0;
    for (uint32_t i = 0; i < 2*n; ++i) ns[i] = ticks[i] * (double)c->timestamp_ns;
    return n;
}

// Bind another arena on the same device for read-only shader access.
int citri_bind_shared_buffer(Compute *dst, uint32_t binding, Compute *src) {
    if (binding < (dst->host_table_bytes ? 2u : 1u) || binding >= dst->bindings ||
        dst->device != src->device || !src->local_buffer) return VK_ERROR_INITIALIZATION_FAILED;
    VkDescriptorBufferInfo db = {src->local_buffer, 0, src->bytes};
    VkWriteDescriptorSet write = {.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet=dst->set,
        .dstBinding=binding, .descriptorCount=1, .descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo=&db};
    vkUpdateDescriptorSets(dst->device,1,&write,0,NULL);
    return VK_SUCCESS;
}

void citri_link(Compute *dst, Compute *src, uint64_t input, uint64_t output, uint32_t bytes) {
    memory_barrier(dst->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                   VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    VkBuffer source = output >> 32 ? src->workspace : src->local_buffer;
    VkBuffer target = input >> 32 ? dst->workspace : dst->local_buffer;
    uint32_t from=(uint32_t)output, to=(uint32_t)input;
    if (source == target && from == to) {
        memory_barrier(dst->cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        return;
    }
    // Overlapping tensor lifetimes are packed independently in adjacent
    // groups. Vulkan copies may not overlap, so move toward the free end.
    uint32_t step = source != target ? bytes : (from > to ? from-to : to-from);
    for (uint32_t done=0; done<bytes;) {
        uint32_t count=bytes-done < step ? bytes-done : step;
        uint32_t offset=to>from ? bytes-done-count : done;
        VkBufferCopy copy = {from+offset,to+offset,count};
        vkCmdCopyBuffer(dst->cmd, source, target, 1, &copy);
        done+=count;
        if (done<bytes)
            memory_barrier(dst->cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                           VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    }
    memory_barrier(dst->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
}

static VkCommandBuffer *schedule(Compute *c, CitriMode mode) {
    uint32_t kind = CITRI_MODE_KIND(mode), subtype = CITRI_MODE_SUBTYPE(mode);
    return kind < CITRI_KINDS && subtype < CITRI_SUBTYPES ? &c->schedules[kind][subtype] : NULL;
}

// Further schedules share the resident arena (prompt tails, verification
// widths and state copies). Each chain submission selects the same mode in
// every group.
int citri_begin_extra(Compute *c, CitriMode mode) {
    VkCommandBuffer *slot = schedule(c, mode);
    if (!slot || *slot) return VK_ERROR_INITIALIZATION_FAILED;
    VkCommandBufferAllocateInfo ca = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c->commands, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    VkResult rc = vkAllocateCommandBuffers(c->device, &ca, slot);
    if (rc != VK_SUCCESS) return rc;
    c->cmd = *slot;
    c->recording_mode = mode;
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    rc = vkBeginCommandBuffer(c->cmd, &begin);
    if (rc == VK_SUCCESS && c->profile_mode == c->recording_mode && c->timers)
        vkCmdResetQueryPool(c->cmd, c->timers, 0, MAX_TIMESTAMPS);
    return rc;
}

// The prompt batch: a prefill mode that CITRI_PROFILE_PROMPT times.
int citri_begin_prompt(Compute *c, CitriMode mode) {
    if (CITRI_MODE_KIND(mode) != CITRI_PREFILL) return VK_ERROR_INITIALIZATION_FAILED;
    if (getenv("CITRI_PROFILE_PROMPT")) c->profile_mode = mode;
    return citri_begin_extra(c, mode);
}

// The verifier copies disjoint live/saved state ranges under one dependency.
void citri_local_copies(Compute *c, const VkBufferCopy *copies, uint32_t count) {
    if (!count) return;
    memory_barrier(c->cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT,
                   VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    vkCmdCopyBuffer(c->cmd, c->local_buffer, c->local_buffer, count, copies);
    memory_barrier(c->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
}

// Submit complete device-side schedules in order, with a single host wait for
// the result. A speculative round can restore, checkpoint and verify here.
static int run_sequence(Compute **groups, uint32_t count, const uint32_t *steps, uint32_t n) {
    if (!count || !n || n > 3) return VK_ERROR_INITIALIZATION_FAILED;
    VkCommandBuffer cmds[n * count];
    uint32_t total = 0;
    for (uint32_t s = 0; s < n; ++s) {
        uint32_t length = steps[2*s];
        CitriMode mode = steps[2*s+1];
        if (!length || length > count) return VK_ERROR_INITIALIZATION_FAILED;
        for (uint32_t i = 0; i < length; ++i) {
            VkCommandBuffer *cmd = schedule(groups[i], mode);
            if (!cmd || !*cmd) return VK_ERROR_INITIALIZATION_FAILED;
            cmds[total++] = *cmd;
        }
    }
    VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = total, .pCommandBuffers = cmds};
    VkResult rc = vkQueueSubmit(groups[0]->queue, 1, &submit, VK_NULL_HANDLE);
    return rc == VK_SUCCESS ? vkQueueWaitIdle(groups[0]->queue) : rc;
}

int citri_run_chain(Compute **groups, uint32_t count, CitriMode mode) {
    uint32_t step[] = {count,mode};
    return run_sequence(groups,count,step,1);
}

// Feature injection writes committed K/V. Queue it immediately before the
// forecast, so the CPU only waits for the completed candidate lattice.
int citri_run_draft(Compute *c, CitriMode inject) {
    if (CITRI_MODE_KIND(inject) != CITRI_INJECT) return VK_ERROR_INITIALIZATION_FAILED;
    uint32_t steps[]={1,inject,1,CITRI_MODE(CITRI_PREFILL,0)};
    return run_sequence(&c,1,steps,2);
}

// Prefix restoration is optional and belongs to the next target read. The
// selected experts themselves are discovered entirely inside the FFN shaders.
int citri_run_target(Compute **groups, uint32_t count, int head, CitriMode mode, CitriMode restore, int checkpoint) {
    uint32_t kind = CITRI_MODE_KIND(restore);
    if (count < 2 || (kind != CITRI_NONE && kind != CITRI_RESTORE && kind != CITRI_COMMIT)) return VK_ERROR_INITIALIZATION_FAILED;
    uint32_t steps[6], n = 0, trunk = count-1;
    if (kind != CITRI_NONE) { steps[2*n] = trunk; steps[2*n+1] = restore; ++n; }
    if (checkpoint) { steps[2*n] = trunk; steps[2*n+1] = CITRI_MODE(CITRI_SAVE,0); ++n; }
    steps[2*n] = head ? count : trunk;
    steps[2*n+1] = mode;
    return run_sequence(groups,count,steps,n+1);
}
