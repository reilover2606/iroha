#include "ray_scene.hpp"

#include "iroha/core/log.hpp"
#include "iroha/render/gpu_scene.hpp"

#include <algorithm>
#include <cstring>
#include <memory>

namespace iroha {

namespace {

/// Refits keep the tree of the first pose: build anew after this many.
constexpr u32 kMaxRefits = 60;

u64 alignUp(u64 v, u64 a) { return (v + a - 1) / a * a; }

void buildBarrier(VkCommandBuffer cmd, VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
                  VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess) {
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = srcStage;
    mb.srcAccessMask = srcAccess;
    mb.dstStageMask = dstStage;
    mb.dstAccessMask = dstAccess;
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.memoryBarrierCount = 1;
    di.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(cmd, &di);
}

VkAccelerationStructureGeometryKHR triangles(const RayScene::Geometry& g) {
    VkAccelerationStructureGeometryKHR geo{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    geo.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
    // Not marked opaque: the instance decides, since meshes are shared between materials.
    geo.flags = VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR;
    auto& t = geo.geometry.triangles;
    t = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR};
    t.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
    t.vertexData.deviceAddress = g.vertices;
    t.vertexStride = sizeof(Vertex);
    t.maxVertex = g.vertexCount - 1;
    t.indexType = VK_INDEX_TYPE_UINT32;
    t.indexData.deviceAddress = g.indices;
    return geo;
}

} // namespace

Expected<RayScene::Structure> RayScene::create(VkAccelerationStructureTypeKHR type, u64 size, const char* name) {
    Structure s;
    auto buffer = device_.createBuffer(
        {size, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, MemoryUsage::GpuOnly, name});
    if (!buffer) return Unexpected(buffer.error());
    s.buffer = *buffer;
    VkAccelerationStructureCreateInfoKHR ci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
    ci.buffer = s.buffer.buffer;
    ci.size = size;
    ci.type = type;
    if (vkCreateAccelerationStructureKHR(device_.handle(), &ci, nullptr, &s.handle) != VK_SUCCESS) {
        device_.destroyBuffer(s.buffer);
        return makeError(ErrorCode::OutOfMemory, "acceleration structure of {} bytes", size);
    }
    device_.setDebugName(VK_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR, reinterpret_cast<u64>(s.handle), name);
    VkAccelerationStructureDeviceAddressInfoKHR ai{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
    ai.accelerationStructure = s.handle;
    s.address = vkGetAccelerationStructureDeviceAddressKHR(device_.handle(), &ai);
    stats_.bytes += size;
    return s;
}

void RayScene::destroy(Structure& s) {
    if (s.handle) {
        device_.defer([dev = device_.handle(), h = s.handle] { vkDestroyAccelerationStructureKHR(dev, h, nullptr); });
        stats_.bytes -= s.buffer.size;
    }
    device_.destroyBuffer(s.buffer);
    s = {};
}

void RayScene::remove(u64 key) {
    if (auto it = bottom_.find(key); it != bottom_.end()) {
        destroy(it->second);
        bottom_.erase(it);
    }
}

void RayScene::reset() {
    for (auto& [key, s] : bottom_) destroy(s);
    bottom_.clear();
    destroy(top_);
    topCapacity_ = 0;
    device_.destroyBuffer(scratch_);
    for (Buffer& b : instanceBuffers_) device_.destroyBuffer(b);
    instanceBuffers_.clear();
    stats_ = {};
}

bool RayScene::ensureBuffer(Buffer& buffer, u64 size, VkBufferUsageFlags usage, MemoryUsage memory, const char* name) {
    if (buffer.valid() && buffer.size >= size) return true;
    auto made = device_.createBuffer({size, usage, memory, name});
    if (!made) {
        log::error("GpuScene: {}: {}", name, made.error().message);
        return false;
    }
    device_.destroyBuffer(buffer);
    buffer = *made;
    return true;
}

Expected<std::function<void(VkCommandBuffer)>> RayScene::update(u32 frameSlot, const std::vector<Instance>& instances,
                                                                u64 trianglesPerFrame) {
    struct Build {
        VkAccelerationStructureGeometryKHR geometry;
        VkAccelerationStructureBuildGeometryInfoKHR info;
        VkAccelerationStructureBuildRangeInfoKHR range;
    };
    struct Work {
        std::vector<Build> builds;
        Build top;
    };
    auto work = std::make_shared<Work>();
    const u64 alignment = device_.info().accelerationScratchAlignment;
    u64 scratchSize = 0;
    u64 budget = std::max<u64>(trianglesPerFrame, 1);
    std::unordered_map<u64, bool> visited;
    stats_.builds = 0;
    stats_.pending = 0;

    // -- Bottom level: geometries without a structure, and poses that changed.
    std::vector<VkAccelerationStructureInstanceKHR> top;
    top.reserve(instances.size());
    for (const Instance& in : instances) {
        const Geometry& g = in.geometry;
        if (g.indexCount < 3 || g.vertexCount == 0) continue;
        auto it = bottom_.find(g.key);
        const bool first = visited.emplace(g.key, true).second;
        const u32 triangleCount = g.indexCount / 3;
        const bool missing = it == bottom_.end();
        if (first && (missing || (g.deforms && g.changed)) && (budget > 0 || !missing)) {
            Build b{};
            b.geometry = triangles(g);
            b.info = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
            b.info.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
            b.info.flags = g.deforms ? VkBuildAccelerationStructureFlagsKHR(VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR |
                                                                            VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR)
                                     : VkBuildAccelerationStructureFlagsKHR(VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR);
            b.info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
            b.info.geometryCount = 1;
            b.info.pGeometries = &b.geometry;
            b.range.primitiveCount = triangleCount;
            VkAccelerationStructureBuildSizesInfoKHR sizes{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
            vkGetAccelerationStructureBuildSizesKHR(device_.handle(), VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                                    &b.info, &triangleCount, &sizes);
            if (missing) {
                auto made = create(VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, sizes.accelerationStructureSize,
                                   "scene blas");
                if (!made) return Unexpected(made.error());
                it = bottom_.emplace(g.key, *made).first;
                budget -= std::min<u64>(budget, triangleCount);
            } else if (it->second.refits < kMaxRefits) {
                b.info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
                b.info.srcAccelerationStructure = it->second.handle;
                ++it->second.refits;
            } else {
                it->second.refits = 0;
            }
            b.info.dstAccelerationStructure = it->second.handle;
            b.info.scratchData.deviceAddress = scratchSize; // relative until the buffer is known
            const u64 need = b.info.mode == VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR ? sizes.updateScratchSize
                                                                                           : sizes.buildScratchSize;
            scratchSize += alignUp(std::max<u64>(need, 1), alignment);
            work->builds.push_back(b);
            ++stats_.builds;
        }
        if (it == bottom_.end()) {
            ++stats_.pending;
            continue;
        }
        VkAccelerationStructureInstanceKHR out{};
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 4; ++c) out.transform.matrix[r][c] = in.transform[r][c];
        }
        out.instanceCustomIndex = in.id & 0x00FFFFFFu;
        out.mask = (kMaskVisible | (in.castsShadows ? kMaskShadow : 0u)) & 0xFFu;
        out.flags = (VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR |
                     (in.opaque ? VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR : VK_GEOMETRY_INSTANCE_FORCE_NO_OPAQUE_BIT_KHR)) &
                    0xFFu;
        out.accelerationStructureReference = it->second.address;
        top.push_back(out);
    }
    stats_.geometries = static_cast<u32>(bottom_.size());
    stats_.instances = static_cast<u32>(top.size());

    // -- Top level.
    if (instanceBuffers_.size() <= frameSlot) instanceBuffers_.resize(frameSlot + 1);
    Buffer& instanceBuffer = instanceBuffers_[frameSlot];
    const u64 instanceBytes = std::max<u64>(top.size(), 1) * sizeof(VkAccelerationStructureInstanceKHR);
    if (instanceBuffer.size < instanceBytes &&
        !ensureBuffer(instanceBuffer, instanceBytes * 3 / 2,
                      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR, MemoryUsage::CpuToGpu,
                      "scene tlas instances"))
        return makeError(ErrorCode::OutOfMemory, "acceleration structure instances");
    if (!top.empty()) std::memcpy(instanceBuffer.mapped, top.data(), top.size() * sizeof(top[0]));
    vmaFlushAllocation(device_.allocator(), instanceBuffer.allocation, 0, VK_WHOLE_SIZE);

    Build& t = work->top;
    t.geometry = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    t.geometry.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    t.geometry.geometry.instances = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR};
    t.geometry.geometry.instances.data.deviceAddress = instanceBuffer.address;
    t.info = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    t.info.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    t.info.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    t.info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    t.info.geometryCount = 1;
    t.info.pGeometries = &t.geometry;
    t.range.primitiveCount = static_cast<u32>(top.size());
    const u32 wanted = static_cast<u32>(std::max<usize>(top.size(), 1));
    const u32 capacity = std::max(topCapacity_, wanted > topCapacity_ ? std::max(wanted * 3 / 2, 64u) : 0u);
    VkAccelerationStructureBuildSizesInfoKHR sizes{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    vkGetAccelerationStructureBuildSizesKHR(device_.handle(), VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &t.info,
                                            &capacity, &sizes);
    if (capacity != topCapacity_) {
        auto made = create(VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, sizes.accelerationStructureSize, "scene tlas");
        if (!made) return Unexpected(made.error());
        destroy(top_);
        top_ = *made;
        topCapacity_ = capacity;
    }
    t.info.dstAccelerationStructure = top_.handle;

    // The scratch memory: one part per bottom-level build; the top level, after them, reuses it.
    const u64 scratchNeed = std::max(scratchSize, alignUp(sizes.buildScratchSize, alignment)) + alignment;
    if (scratch_.size < scratchNeed &&
        !ensureBuffer(scratch_, scratchNeed * 5 / 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemoryUsage::GpuOnly,
                      "acceleration structure scratch"))
        return makeError(ErrorCode::OutOfMemory, "acceleration structure scratch");
    const u64 scratch = alignUp(scratch_.address, alignment);
    for (Build& b : work->builds) b.info.scratchData.deviceAddress += scratch;
    t.info.scratchData.deviceAddress = scratch;

    return std::function<void(VkCommandBuffer)>([work](VkCommandBuffer cmd) {
        constexpr VkPipelineStageFlags2 kBuild = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
        constexpr VkAccessFlags2 kRead = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;
        constexpr VkAccessFlags2 kWrite = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
        // Earlier frames' builds and ray queries, and this frame's skinning.
        buildBarrier(cmd, kBuild | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, kWrite | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                     kBuild, kRead | kWrite | VK_ACCESS_2_SHADER_READ_BIT);
        std::vector<VkAccelerationStructureBuildGeometryInfoKHR> infos;
        std::vector<const VkAccelerationStructureBuildRangeInfoKHR*> ranges;
        for (Build& b : work->builds) {
            b.info.pGeometries = &b.geometry; // the vector may have moved it
            infos.push_back(b.info);
            ranges.push_back(&b.range);
        }
        if (!infos.empty()) {
            vkCmdBuildAccelerationStructuresKHR(cmd, static_cast<u32>(infos.size()), infos.data(), ranges.data());
            buildBarrier(cmd, kBuild, kWrite, kBuild, kRead | kWrite);
        }
        Build& tlas = work->top;
        tlas.info.pGeometries = &tlas.geometry;
        const VkAccelerationStructureBuildRangeInfoKHR* range = &tlas.range;
        vkCmdBuildAccelerationStructuresKHR(cmd, 1, &tlas.info, &range);
        buildBarrier(cmd, kBuild, kWrite, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | kBuild, kRead);
    });
}

} // namespace iroha
