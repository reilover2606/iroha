#pragma once
// The scene's acceleration structures for ray queries (internal to GpuScene).
//
// One bottom-level structure (BLAS) per mesh, built once from the scene's vertex and index
// buffers, and one per skinned or morphed instance, refitted when its pose changes. One
// top-level structure (TLAS) over the instances, rebuilt when any of them changed. Builds
// are recorded into the frame's command buffer; meshes wait their turn within a budget of
// triangles per frame, and join the TLAS once built.

#include "iroha/core/types.hpp"
#include "iroha/render/device.hpp"

#include <glm/vec4.hpp>

#include <functional>
#include <unordered_map>
#include <vector>

namespace iroha {

class RayScene {
public:
    // Which rays meet an instance (MASK_... in iroha/rays.slang).
    static constexpr u32 kMaskVisible = 1;         ///< those of global illumination
    static constexpr u32 kMaskShadow = 2;          ///< its shadow rays
    static constexpr u32 kMaskReflected = 4;       ///< those of reflections
    static constexpr u32 kMaskReflectedShadow = 8; ///< their shadow rays

    /// A triangle mesh in the scene's buffers.
    struct Geometry {
        u64 key = 0;            ///< identifies its BLAS (see remove)
        u64 vertices = 0;       ///< device address of the first Vertex (position first)
        u32 vertexCount = 0;
        u64 indices = 0;        ///< device address of its first u32 index
        u32 indexCount = 0;
        u32 order = 0;          ///< changes with the order of the triangles: hits tell their numbers
        bool deforms = false;   ///< refitted when `changed`
        bool changed = false;   ///< its vertices moved this frame
    };
    struct Instance {
        Geometry geometry;
        glm::vec4 transform[3]; ///< rows, object to world
        u32 id = 0;             ///< what CandidateInstanceID reads (24 bits)
        bool opaque = true;     ///< false: hits are candidates for the shader's alpha test
        u32 mask = kMaskVisible | kMaskShadow; ///< kMask...
    };
    struct Stats {
        u32 geometries = 0;     ///< bottom-level structures
        u32 instances = 0;      ///< in the top-level structure
        u32 pending = 0;        ///< instances waiting for their geometry's build
        u64 bytes = 0;          ///< of all structures
        u32 builds = 0;         ///< bottom-level builds and refits last frame
    };

    explicit RayScene(Device& device) : device_(device) {}
    ~RayScene() { reset(); }
    RayScene(const RayScene&) = delete;
    RayScene& operator=(const RayScene&) = delete;

    /// Plan this frame's work for `instances` (all of them, every time something changed).
    /// Returns what to record before any ray query of the frame.
    [[nodiscard]] Expected<std::function<void(VkCommandBuffer)>> update(u32 frameSlot, const std::vector<Instance>& instances,
                                                                        u64 trianglesPerFrame);
    /// Some instances still wait for their geometry: call update again next frame.
    [[nodiscard]] bool pending() const { return stats_.pending > 0; }
    /// The geometry is gone (its last user was a frame already recorded).
    void remove(u64 key);
    /// Free everything (deferred until the GPU is done).
    void reset();

    [[nodiscard]] u64 address() const { return top_.address; } ///< of the TLAS, 0 = none
    [[nodiscard]] const Stats& stats() const { return stats_; }

private:
    struct Structure {
        VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
        Buffer buffer;
        u64 address = 0;
        u32 refits = 0;
        u32 order = 0; ///< Geometry::order when built
        u64 turn = 0; ///< the update that last met it
    };
    Expected<Structure> create(VkAccelerationStructureTypeKHR type, u64 size, const char* name);
    void destroy(Structure& s);
    bool ensureBuffer(Buffer& buffer, u64 size, VkBufferUsageFlags usage, MemoryUsage memory, const char* name);

    Device& device_;
    std::unordered_map<u64, Structure> bottom_;
    Structure top_;
    u32 topCapacity_ = 0;
    Buffer scratch_;
    std::vector<VkAccelerationStructureInstanceKHR> topInstances_; ///< scratch of update
    u64 turn_ = 0;
    std::vector<Buffer> instanceBuffers_; ///< per frame slot
    Stats stats_;
};

} // namespace iroha
