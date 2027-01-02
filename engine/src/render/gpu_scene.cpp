#include "iroha/render/gpu_scene.hpp"

#include "cloud_renderer.hpp"
#include "geometry_buffer.hpp"
#include "global_illumination.hpp"
#include "gpu_scene_types.hpp"
#include "ray_scene.hpp"
#include "shadow_cache.hpp"
#include "iroha/core/log.hpp"
#include "iroha/render/device.hpp"
#include "iroha/render/renderer.hpp"
#include "sheen_lut.inc"

#include <glm/common.hpp>
#include <glm/geometric.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/matrix_access.hpp>
#include <glm/matrix.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <limits>
#include <map>
#include <mutex>
#include <numbers>
#include <thread>
#include <tuple>

namespace iroha {

namespace {

constexpr u32 kFrames = Renderer::kFramesInFlight;
constexpr u32 kMaxCascades = 4;
constexpr VkFormat kOitAccumFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
constexpr VkFormat kOitWeightFormat = VK_FORMAT_R16_SFLOAT;
constexpr VkFormat kSubsurfaceScatterFormat = VK_FORMAT_R16G16B16A16_SFLOAT; // rgb: light to spread
constexpr VkFormat kSubsurfaceDrawFormat = VK_FORMAT_R32_SFLOAT;             // draw index + 1, exact to 2^24
constexpr VkFormat kReflectionNormalFormat = VK_FORMAT_A2B10G10R10_UNORM_PACK32; // shading normal x 0.5 + 0.5
constexpr VkFormat kReflectionWeightFormat = VK_FORMAT_R16G16B16A16_SFLOAT;     // reflectance, roughness
constexpr VkFormat kReflectionFormat = VK_FORMAT_R16G16B16A16_SFLOAT;           // premultiplied radiance, confidence
constexpr VkFormat kDepthPyramidFormat = VK_FORMAT_R32_SFLOAT;
constexpr VkFormat kProbeFormat = VK_FORMAT_R16G16B16A16_SFLOAT; // reflection probe cubes (pre-exposed radiance)
constexpr u32 kMaxPyramidLevels = 12; // the depth buffer included
constexpr VkFormat kCausticNormalFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
constexpr VkFormat kCausticTintFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
constexpr VkFormat kCausticDrawFormat = VK_FORMAT_R32_SFLOAT; ///< draw index + 1, exact up to 2^24
constexpr VkFormat kCausticMapFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
constexpr u32 kBrdfLutSize = 128;

/// Slot array with generations and a free list.
template <class T, class Tag>
class Pool {
public:
    using H = Handle<Tag>;
    H add(T value) {
        u32 index;
        if (!free_.empty()) {
            index = free_.back();
            free_.pop_back();
        } else {
            index = static_cast<u32>(slots_.size());
            slots_.emplace_back();
        }
        Slot& s = slots_[index];
        s.value = std::move(value);
        s.alive = true;
        ++live_;
        return {index, s.generation};
    }
    T* get(H h) {
        if (!h.valid() || h.index >= slots_.size()) return nullptr;
        Slot& s = slots_[h.index];
        return s.alive && s.generation == h.generation ? &s.value : nullptr;
    }
    const T* get(H h) const { return const_cast<Pool*>(this)->get(h); }
    bool remove(H h) {
        if (!get(h)) return false;
        Slot& s = slots_[h.index];
        s.alive = false;
        s.value = T{};
        ++s.generation;
        free_.push_back(h.index);
        --live_;
        return true;
    }
    [[nodiscard]] u32 size() const { return live_; }
    [[nodiscard]] u32 slotCount() const { return static_cast<u32>(slots_.size()); }
    [[nodiscard]] u32 freeSlots() const { return static_cast<u32>(free_.size()); }
    template <class F>
    void forEach(F&& f) {
        for (u32 i = 0; i < slots_.size(); ++i) {
            if (slots_[i].alive) f(H{i, slots_[i].generation}, slots_[i].value);
        }
    }
    template <class F>
    void forEach(F&& f) const {
        for (u32 i = 0; i < slots_.size(); ++i) {
            if (slots_[i].alive) f(H{i, slots_[i].generation}, slots_[i].value);
        }
    }

private:
    struct Slot {
        T value{};
        u32 generation = 0;
        bool alive = false;
    };
    std::vector<Slot> slots_;
    std::vector<u32> free_;
    u32 live_ = 0;
};

struct MeshRecord {
    std::string name;
    u64 firstVertex = 0, vertexCount = 0;
    u64 firstIndex = 0, indexCount = 0;
    Aabb bounds;
    Sphere sphere{0.f};
    // Skinned meshes: joint influences stored in the vertex buffer, two SkinVertex per
    // 48-byte vertex slot.
    u64 firstSkinSlot = 0, skinSlots = 0;
    u32 jointCount = 0;               ///< 1 + the largest weighted joint index; 0 = not skinned
    std::vector<Sphere> jointSpheres; ///< bind-space bounds of each joint's vertices (w < 0: none)
    Sphere unweightedSphere{-1.f};    ///< vertices without weights (they keep their bind pose)
    // Morph targets, in the vertex buffer: a run of MorphBlocks per target that moves anything,
    // then the MorphDeltas of the vertices they move.
    u64 firstMorphSlot = 0, morphSlots = 0;
    u32 morphBlocks = 0;                ///< in all runs
    std::vector<u32> morphFirstBlock;   ///< per target, kNoMorph = moves nothing
    std::vector<MorphTargetInfo> morphTargets;
    u64 firstClusterSlot = 0, clusterSlots = 0;    ///< a ClusterHeader and the MeshClusters, in the vertex buffer
    u32 clusterCount = 0;                          ///< of all levels
    /// The triangles of all levels, cluster by cluster. Level 0 comes first and is the mesh: `firstIndex` is then
    /// the same place, and no other copy is kept.
    u64 firstClusterIndex = 0, clusterIndices = 0;
    // Strand meshes (createStrandMesh): ribbon widths, root and tip; 0 = not strands.
    f32 strandRootWidth = 0.f, strandTipWidth = 0.f;

    std::vector<Vertex> supplied; ///< createDynamicMesh: what new instances start with
    std::vector<InstanceHandle> users; ///< its instances, in no order (InstanceRecord::userSlot)

    [[nodiscard]] bool deformable() const { return jointCount > 0 || !morphTargets.empty() || !supplied.empty(); }
};

constexpr u32 kNoMorph = 0xFFFFFFFFu;

/// Which of 32 vertices in a row a morph target moves, and where their offsets start. Matches
/// MorphBlock in passes/skinning.slang.
struct MorphBlock {
    u32 moved = 0;
    u32 first = 0;
};
static_assert(sizeof(MorphBlock) == 8);

/// One vertex's offsets in one morph target. Matches MorphDelta in passes/skinning.slang.
struct MorphDelta {
    glm::vec3 position{0.f};
    glm::vec3 normal{0.f};
    glm::vec3 tangent{0.f};
};
static_assert(sizeof(MorphDelta) == 36);

struct TextureRecord {
    Image image;
    u64 bytes = 0;
    bool compressed = false;
    bool external = false; ///< importTexture: the caller owns the image
};

struct InstanceRecord {
    MeshHandle mesh;
    MaterialHandle material;
    glm::mat4 transform{1.f};
    glm::mat4 prevTransform{1.f}; ///< transform at the last rendered frame (velocity)
    bool moving = false;          ///< transform changed since the last rendered frame
    bool visible = true;
    bool castShadows = true;
    bool visibleToCamera = true;
    bool visibleInReflections = true;
    u32 drawSlot = 0xFFFFFFFFu; ///< index into Impl::draws, when visible
    u32 userSlot = 0;           ///< index into MeshRecord::users
    ModelHandle owner;
    // Skinned or morphed instances: posed vertices, then last frame's positions (2 x vertexCount).
    u64 skinnedVertex = kNoSkin;
    std::vector<glm::mat4> pose, prevPose; ///< joint matrices, mesh space to posed object space
    std::vector<f32> weights, prevWeights; ///< morph target weights
    std::vector<Vertex> own;               ///< of a dynamic mesh: its vertices, and where they were
    std::vector<glm::vec3> ownBefore;
    Sphere skinnedSphere{0.f};             ///< object-space bounds of the current pose
    u32 skinFrames = 0; ///< frames left to skin: 2 after a change (the change, then prev = current)
    bool posed = false; ///< pose or weights changed since the last rendered frame
    bool rayPosed = false; ///< the last frame's skinning pass posed it (its acceleration structure follows)
    u64 shapeFrame = 0;     ///< when its shape or place in the shadow maps last changed (frame value)
    u32 shapeChanges = 0;   ///< frames with such a change, one soon after another
    bool mover = false;     ///< it keeps changing: drawn over the resting casters (ShadowCache)
    bool drawnPose = false; ///< a skinning pass has run (until then there is no previous pose)

    static constexpr u64 kNoSkin = ~u64{0};
    [[nodiscard]] bool deformed() const { return skinnedVertex != kNoSkin; }
};

/// Splits meshes into clusters on threads of its own, a mesh each. They start when there is something to do.
class ClusterBuilder {
public:
    struct Job {
        MeshHandle mesh;
        std::vector<Vertex> vertices;
        std::vector<u32> indices;
        MeshClusters clusters; ///< the result
    };

    ~ClusterBuilder() {
        {
            const std::scoped_lock lock(mutex_);
            stop_ = true;
        }
        wake_.notify_all();
        for (std::thread& t : threads_) t.join();
    }

    void add(Job job) {
        {
            const std::scoped_lock lock(mutex_);
            waiting_.push_back(std::move(job));
        }
        ++pending_;
        // Some of the processor is the game's.
        const u32 most = std::clamp(std::thread::hardware_concurrency() / 4, 1u, 4u);
        if (threads_.size() < std::min(most, pending_)) threads_.emplace_back([this] { run(); });
        wake_.notify_one();
    }

    /// Up to `triangles` of them, but at least one mesh. The others wait.
    std::vector<Job> takeDone(u64 triangles) {
        if (pending_ == 0) return {};
        std::vector<Job> out;
        {
            const std::scoped_lock lock(mutex_);
            usize n = 0;
            for (u64 sum = 0; n < done_.size() && (n == 0 || sum + done_[n].indices.size() / 3 <= triangles); ++n) sum += done_[n].indices.size() / 3;
            out.assign(std::make_move_iterator(done_.begin()), std::make_move_iterator(done_.begin() + static_cast<std::ptrdiff_t>(n)));
            done_.erase(done_.begin(), done_.begin() + static_cast<std::ptrdiff_t>(n));
        }
        pending_ -= static_cast<u32>(out.size());
        return out;
    }

    [[nodiscard]] u32 pending() const { return pending_; }

private:
    void run() {
        std::unique_lock lock(mutex_);
        while (true) {
            wake_.wait(lock, [this] { return stop_ || !waiting_.empty(); });
            if (stop_) return;
            Job job = std::move(waiting_.front());
            waiting_.pop_front();
            lock.unlock();
            job.clusters = buildMeshClusters(job.vertices, job.indices);
            job.vertices = {};
            job.indices = {};
            lock.lock();
            done_.push_back(std::move(job));
        }
    }

    std::mutex mutex_;
    std::condition_variable wake_;
    std::deque<Job> waiting_;
    std::vector<Job> done_;
    bool stop_ = false;
    u32 pending_ = 0; ///< of the main thread
    std::vector<std::thread> threads_;
};

struct ModelRecord {
    ModelInfo info;
    struct Placement {
        u32 mesh;
        u32 node;
        glm::mat4 world;
    };
    std::vector<Placement> placements;
};

struct PendingRangeFree {
    u64 frameValue;
    bool vertices;
    u64 offset;
    u64 size;
};

u32 packTexture(BindlessIndex image, BindlessIndex sampler) {
    return (image & 0x00FFFFFFu) | (sampler << 24);
}

/// Influence radius: the explicit range, or where inverse-square falloff of the
/// brightest channel drops below 1/50 after pre-exposure (so the automatic range follows
/// the camera's exposure: a lamp reaches farther at night than in daylight).
f32 effectiveRange(const LightDesc& l, f32 preExposure) {
    if (l.range > 0.f) return l.range;
    const f32 peak = std::max(0.f, l.intensity * std::max(l.color.r, std::max(l.color.g, l.color.b)));
    return std::clamp(std::sqrt(peak * preExposure / 0.02f), 0.1f, 10000.f);
}

glm::vec3 safeDirection(const glm::vec3& d) {
    const f32 len = glm::length(d);
    return len > 1e-6f ? d / len : glm::vec3(0.f, 0.f, -1.f);
}

gpu::Light toGpuLight(const LightDesc& l, f32 preExposure) {
    gpu::Light g{};
    g.position = l.position;
    g.range = effectiveRange(l, preExposure);
    g.direction = safeDirection(l.direction);
    g.type = l.type == LightType::Directional ? gpu::kLightDirectional
             : l.type == LightType::Spot      ? gpu::kLightSpot
                                              : gpu::kLightPoint;
    g.color = l.color * l.intensity;
    g.shadow = -1;
    g.sourceRadius = l.type == LightType::Directional ? 0.f : std::max(l.sourceRadius, 0.f);
    if (l.type == LightType::Spot) {
        const f32 outer = std::clamp(l.outerConeAngle, 0.001f, 1.5707f);
        const f32 inner = std::clamp(l.innerConeAngle, 0.f, outer - 0.0005f);
        const f32 cosOuter = std::cos(outer);
        g.spotScale = 1.f / std::max(1e-3f, std::cos(inner) - cosOuter);
        g.spotOffset = -cosOuter * g.spotScale;
    }
    return g;
}

/// CPU twin of lightBounds() in shaders/iroha/lighting.slang.
// Cube face order and orientation as Vulkan samples them (+X, -X, +Y, -Y, +Z, -Z). With
// these up vectors and a projection whose y is flipped (proj[1][1] negated), each face's
// render lands in the texel layout cube sampling expects.
constexpr glm::vec3 kCubeFaceDir[6] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
constexpr glm::vec3 kCubeFaceUp[6] = {{0, -1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}, {0, -1, 0}, {0, -1, 0}};

Sphere lightBounds(const gpu::Light& l) {
    if (l.type != gpu::kLightSpot) return Sphere(l.position, l.range);
    const f32 cosA = std::clamp(-l.spotOffset / std::max(l.spotScale, 1e-6f), 0.f, 1.f);
    if (cosA < 0.70710678f) {
        const f32 sinA = std::sqrt(1.f - cosA * cosA);
        return Sphere(l.position + l.direction * (l.range * cosA), l.range * sinA);
    }
    const f32 r = l.range / (2.f * cosA);
    return Sphere(l.position + l.direction * r, r);
}

/// Halton low-discrepancy sequence (fog froxel jitter).
f32 halton(u32 index, u32 base) {
    f32 f = 1.f, r = 0.f;
    while (index > 0) {
        f /= static_cast<f32>(base);
        r += f * static_cast<f32>(index % base);
        index /= base;
    }
    return r;
}

/// World-to-unit-shape rows and a bounding sphere of a fog volume.
gpu::FogVolume toGpuFogVolume(const FogVolumeDesc& v, f32 preExposure) {
    gpu::FogVolume g{};
    const glm::mat4 inv = glm::inverse(v.transform);
    for (int r = 0; r < 3; ++r) g.worldToLocal[r] = glm::vec4(inv[0][r], inv[1][r], inv[2][r], inv[3][r]);
    const f32 density = std::max(v.density, 0.f);
    g.extinction = density;
    g.scattering = glm::clamp(v.albedo, 0.f, 1.f) * density;
    g.emission = glm::max(v.emission, glm::vec3(0.f)) * preExposure;
    g.shape = v.shape == FogVolumeShape::Ellipsoid ? gpu::kFogVolumeEllipsoid : gpu::kFogVolumeBox;
    g.edgeFade = std::clamp(v.edgeFade, 0.f, 1.f);
    return g;
}

Sphere fogVolumeBounds(const FogVolumeDesc& v) {
    // The unit cube's corners reach sqrt(3) x the largest axis; the unit sphere's 1 x.
    const f32 r = maxScale(v.transform) * (v.shape == FogVolumeShape::Box ? 1.7320508f : 1.f);
    return Sphere(glm::vec3(v.transform[3]), r);
}

glm::vec3 upFor(const glm::vec3& dir) {
    return std::abs(dir.y) > 0.99f ? glm::vec3(1.f, 0.f, 0.f) : glm::vec3(0.f, 1.f, 0.f);
}

// -- Shadow anchors ---------------------------------------------------------------------
// A shadow map's matrices map (world position - anchor), its anchor being a point near
// the camera (sun cascades) or light (spot), rounded to kShadowAnchorStep metres. Far from
// the world origin, a matrix applied to world positions directly holds large terms that
// cancel in float: depths in the map then move by millimetres whenever the fit moves
// (50 km out: up to 4 mm, flickering at shadow edges). The rounding keeps the anchor
// exact in float and the matrices unchanged while the fit is unchanged.
constexpr f64 kShadowAnchorStep = 16.0;

glm::dvec3 shadowAnchor(const glm::dvec3& p) {
    return glm::floor(p / kShadowAnchorStep + 0.5) * kShadowAnchorStep;
}

/// Matrices of an anchored shadow view.
struct AnchoredViewProj {
    glm::mat4 vp{1.f}; ///< (world - anchor) to clip space (GpuShadow / GpuView viewProj)
    glm::mat4 cullVp{1.f}; ///< world to clip space, for the culling planes
    glm::vec4 origin{0.f}; ///< the anchor (w = 0)
};

/// An orthographic view along `lightRot` (a rotation) covering light-space x and y in
/// center.xy +- radius and depths -center.z +- radius, relative to `anchor`.
AnchoredViewProj anchoredOrtho(const glm::mat4& lightRot, const glm::dvec3& center, f64 radius,
                               const glm::dvec3& anchor) {
    const glm::dvec3 c = center - glm::dmat3(glm::mat3(lightRot)) * anchor; // small: near the anchor
    const glm::mat4 proj = orthographicReverseZ(
        static_cast<f32>(c.x - radius), static_cast<f32>(c.x + radius), static_cast<f32>(c.y - radius),
        static_cast<f32>(c.y + radius), static_cast<f32>(-c.z - radius), static_cast<f32>(-c.z + radius));
    AnchoredViewProj r;
    r.vp = proj * lightRot;
    r.cullVp = glm::mat4(glm::dmat4(r.vp) * glm::translate(glm::dmat4(1.0), -anchor));
    r.origin = glm::vec4(glm::vec3(anchor), 0.f);
    return r;
}

/// View-space point at NDC (x, y) and view depth d (matches clusters.slang).
glm::vec3 viewPoint(const glm::mat4& proj, glm::vec2 ndc, f32 d) {
    if (proj[3][3] == 1.f) return {(ndc.x - proj[3][0]) / proj[0][0], (ndc.y - proj[3][1]) / proj[1][1], -d};
    return {ndc.x * d / proj[0][0], ndc.y * d / proj[1][1], -d};
}

} // namespace

struct GpuScene::Impl {
    Renderer& renderer;
    Device& device;
    GpuSceneConfig config;

    Pool<MeshRecord, MeshTag> meshes;
    Pool<TextureRecord, TextureTag> textures;
    Pool<Material, MaterialTag> materials;
    Pool<InstanceRecord, InstanceTag> instances;
    Pool<ModelRecord, ModelTag> models;
    Pool<LightDesc, LightTag> lightPool;
    Pool<FogVolumeDesc, FogVolumeTag> fogPool;

    // Geometry.
    GeometryBuffer vertexBuffer{device}, indexBuffer{device};
    ClusterBuilder clusterBuilder;
    Buffer clusterWork;                     ///< passes/cull.slang: ClusterWork x 2, then ClusterTasks
    std::array<u64, 4> bucketClusters{};    ///< clusters of the draws in the first four buckets
    u64 clusteredDraws = 0;
    u32 vertexMoves = 0; ///< GeometryBuffer::moves of the vertex buffer, as last seen
    std::vector<PendingRangeFree> pendingFrees;

    // Samplers.
    std::vector<std::pair<SamplerDesc, Sampler>> samplers;

    // Dense array of draw records for visible instances (swap-remove).
    std::vector<gpu::Draw> draws;
    std::vector<InstanceHandle> drawOwners;
    std::vector<InstanceHandle> movingInstances; ///< prevTransform != transform until the next frame
    std::vector<InstanceHandle> skinnedInstances;
    u32 skinnedLastFrame = 0;   ///< instances posed by the last frame's skinning pass
    u32 subsurfaceDraws = 0;    ///< draw records with subsurface materials (updateBucketLayout)
    u32 hairDraws = 0;          ///< draw records with hair materials (updateBucketLayout)
    u32 strandDraws = 0;        ///< draw records of strand meshes (updateBucketLayout)
    bool subsurfaceLastFrame = false;
    bool opaquePrepassLastFrame = false;
    bool maskedPrepassLastFrame = false;
    // Screen-space reflections: the accumulated result (ping-pong with the previous
    // frame) at the trace resolution, created when reflections first run.
    Image reflectionHistory[2];
    u32 reflectionHistoryIndex = 0; ///< the image written next
    glm::uvec2 reflectionHistorySize{0};
    bool reflectionHistoryValid = false;
    f32 reflectionPreExposure = 0.f; ///< pre-exposure of the history
    u64 reflectionFrame = ~0ull;     ///< frame index that last wrote the history
    bool reflectionsLastFrame = false;
    glm::uvec2 reflectionSize{0};
    u32 reflectionLevels = 0;
    bool reflectionsAvailable = true; ///< enough color attachments for the reflection targets
    u64 skinnedVerticesLastFrame = 0;
    u32 morphTargetsLastFrame = 0;
    std::optional<glm::mat4> prevViewProj;        ///< last frame's unjittered camera viewProj
    std::optional<glm::vec4> prevWind;            ///< last frame's SceneGlobals::wind (vegetation's velocity)
    f32 prevTime = 0.f;                           ///< last frame's SceneView::time
    u64 drawsVersion = 1;
    u64 materialsVersion = 1;

    struct FrameBuffers {
        Buffer globals, draws, materials, readback, views, lights, shadows, fog, caustics, ocean;
        Buffer gi;            ///< gpu::Gi x 3 (shading's, the rays', one that is off), then the rays' light list
        Buffer probes;        ///< gpu::Probe x maxReflectionProbes: the probes blended this frame
        Buffer probeGlobals;  ///< per capture: SceneGlobals and its shadows (probeGlobalsStride); then a Fog that is off
        Buffer supplied;          ///< vertices the application set since the last frame
        Buffer skinPalette;       ///< joint matrices of the instances skinned this frame
        u64 skinPaletteRows = 0;  ///< capacity in vec4 rows
        u64 drawsVersion = 0, materialsVersion = 0;
        bool readbackGi = false;     ///< readback holds global illumination counts
        u32 readbackViews = 0;       ///< views counted by the readback (0 = none yet)
        u32 readbackLateView = 0;    ///< of them, the camera's late draws (0 = none)
        u32 readbackShadowViews = 0; ///< of which shadow views (1 .. readbackShadowViews)
    };
    FrameBuffers frames[kFrames];
    Buffer commands, counts;
    Buffer clusterLights, clusterCounts;
    u64 commandCapacity = 0; ///< in commands
    u64 commandsRoomySince = 0; ///< the frame since when less than half of them was asked for (0: more is)
    u64 commandsWanted = 0;     ///< the most asked for since then

    PipelineHandle cullPso, cullLatePso, cullClustersPso, occlusionPyramidPso, clusterPso, skyPso;
    /// The mesh draw pipelines of one surface module (createMeshPipelines).
    struct MeshPipelines {
        PipelineHandle drawPso[GpuScene::kBucketCount];
        /// Opaque and masked buckets (0..3) with the two subsurface targets.
        PipelineHandle subsurfaceDrawPso[4];
        /// The same with the two reflection targets (after the subsurface ones, if any).
        PipelineHandle reflectionDrawPso[4];
        PipelineHandle subsurfaceReflectionDrawPso[4];
        PipelineHandle oitPso[2];
        PipelineHandle probePso[4]; ///< reflection probe captures (opaque and masked buckets, layered)
        /// Depth prepass (buckets 0 to 3), depth only: vsMesh, masked ones with psMaskedDepth.
        PipelineHandle depthPso[4];
        /// After the prepass, opaque and masked buckets alike: the opaque fragment shaders (no
        /// discard) at depth EQUAL without writes; plain, subsurface, reflections, both, each
        /// single- and double-sided.
        PipelineHandle equalPso[4][2];
    };
    MeshPipelines meshPsos;
    std::string surfaceModule = "passes/mesh"; ///< setSurfaceShader
    /// The sky with the subsurface targets, the reflection targets, or both; and the
    /// subsurface and reflection passes.
    PipelineHandle subsurfaceSkyPso, subsurfacePso;
    PipelineHandle reflectionSkyPso, subsurfaceReflectionSkyPso;
    PipelineHandle depthPyramidPso, reflectionTracePso, reflectionTemporalPso, reflectionCompositePso;
    PipelineHandle rayReflectionPso[3];       ///< trace, filter, accumulate; created on first use
    PipelineHandle rayReflectionComposite[2]; ///< and for the debug view
    bool rayReflectionsFailed = false;
    PipelineHandle reflectionDebugPso; ///< the composite without blending (SceneDebugView::Reflections)
    Image sheenLut; ///< Charlie sheen directional albedo (sheen_lut.inc), R16F
    PipelineHandle shadowPso, shadowMaskedPso;
    PipelineHandle shadowLayeredPso, shadowMaskedLayeredPso; ///< cube faces (point lights)
    PipelineHandle fogColumnsPso, fogTilesPso, fogLightPso, fogScatterPso, fogIntegratePso;
    PipelineHandle oitCompositePso;
    PipelineHandle sunShaftMaskPso, sunShaftBlurPso, sunShaftCompositePso;
    PipelineHandle depthCopyPso;
    PipelineHandle windPso;
    static constexpr u32 kWindMapSize = 512;
    static constexpr f32 kWindMapTexels = 24.f; ///< per gustSize: the finest eddies are a third of it wide
    Image windMap[2];              ///< the wind's field this frame and last
    u32 windMapIndex = 0;          ///< written next
    glm::vec4 windWindow{0.f};     ///< SceneGlobals::windWindow of the last one written
    bool windMapValid = false;     ///< the last frame wrote one
    u32 windDraws = 0;             ///< draws the wind moves or ripples
    PipelineHandle skinPso;
    PipelineHandle lightSourcePso;
    PipelineHandle causticDepthPso, causticDepthMaskedPso, causticEmitPso[2], causticBackPso;
    PipelineHandle causticPhotonPso, causticResolveMapPso, causticResolveVolumePso;
    PipelineHandle envCapturePso, envDownsamplePso, envPrefilterPso, envShPso, envLutPso;
    PipelineHandle probeCopyPso;
    Sampler shadowSampler;

    // Image-based lighting: the sky captured into a cube (full mip chain), its GGX-
    // prefiltered reflections, its SH irradiance and the split-sum BRDF table, created
    // when first needed and refiltered when the sky changes.
    struct EnvironmentMaps {
        Image source, specular, brdfLut;
        Buffer sh;                                   ///< vec4 x 9
        Buffer skySh;                                ///< the same of the sky without clouds, while they are in the maps
        bool withClouds = false, skyShValid = false;
        std::vector<ImageView> sourceMips, specularMips; ///< storage, one per mip
        bool lutReady = false;
        bool valid = false;                          ///< the maps hold `key`'s sky
        u64 key = 0;
    } env;
    u32 environmentUpdates = 0;
    bool lastEnvironmentLighting = false;

    // Reflection probes: each has its prefiltered cube and an SH slot (its handle's
    // index); captures share one rendered cube, its depth and the source mip chain.
    static constexpr u32 kMaxProbeCaptures = 4; ///< per frame
    struct ProbeRecord {
        ReflectionProbeDesc desc;
        Image specular;
        std::vector<ImageView> specularMips; ///< storage, one per mip
        bool ready = false;   ///< captured at least once
        bool queued = false;  ///< waiting in probeQueue
        f32 capturePre = 1.f; ///< pre-exposure the capture was rendered with
    };
    Pool<ProbeRecord, ReflectionProbeTag> probePool;
    std::deque<ReflectionProbeHandle> probeQueue;
    struct ProbeImages {
        Image capture, depth, source;
        std::vector<ImageView> sourceMips; ///< storage, one per mip
        Buffer sh;                         ///< vec4 x 9 per slot
    } probeImages;
    std::vector<Image> probeShadowMaps;
    u32 probeCaptures = 0, lastProbeCaptures = 0, lastVisibleProbes = 0;
    bool lastSunShafts = false;
    u32 lastLightSources = 0;

    // Ray-traced global illumination: the acceleration structures and the probe grids,
    // created when it first runs, freed when it is turned off.
    std::unique_ptr<RayScene> rayScene;
    std::unique_ptr<GlobalIllumination> gi;
    std::unique_ptr<CloudRenderer> clouds; ///< from the first frame with clouds on
    bool cloudsLastFrame = false;
    f32 probeSunlight = 1.f; ///< CloudRenderer::sunlight() when the probes were last sent for
    u64 rayDrawsVersion = 0, rayMaterialsVersion = 0; ///< tables the instances were gathered from
    bool rayFor[2] = {};         ///< global illumination, reflections: whom the instances were gathered for
    bool rayVegetation[2] = {};  ///< whether their rays meet vegetation
    bool rayUnknown = false;     ///< there are surfaces on screen that the rays do not know
    bool rayFailed = false;
    bool rayPosesMissed = false; ///< poses may have changed while the structures did not follow
    bool lastGi = false;
    u32 lastGiLights = 0;
    bool lastRayReflections = false;

    static u64 meshRayKey(MeshHandle h) { return (u64(h.generation) << 32) | u64(h.index) << 1; }
    static u64 instanceRayKey(InstanceHandle h) { return (u64(h.generation) << 32) | u64(h.index) << 1 | 1u; }

    /// Every drawn instance that blocks, bounces and reflects light: opaque and masked surfaces, but
    /// not the ocean, strands (ribbons turned to the camera) or, unless asked, vegetation.
    /// For the rays of global illumination and of reflections (`rayFor`, `rayVegetation`).
    /// `posed`: this frame's skinning posed some; `all`: refit every posed instance.
    [[nodiscard]] std::vector<RayScene::Instance> gatherRayInstances(bool posed, bool all) {
        rayUnknown = false;
        std::vector<RayScene::Instance> out;
        out.reserve(draws.size());
        for (usize i = 0; i < draws.size(); ++i) {
            const gpu::Draw& d = draws[i];
            const gpu::Material& m = gpuMaterials[d.material & gpu::kDrawMaterialMask];
            if (m.alphaMode == static_cast<u32>(AlphaMode::Blend)) continue;
            if (m.flags & (gpu::kMaterialTransmissive | gpu::kMaterialOcean)) continue;
            const bool sways = m.windBend > 0.f || m.windFlutter > 0.f;
            if (d.strandRootWidth > 0.f || m.displacementTexture != gpu::kNoTexture || (sways && !rayVegetation[1])) rayUnknown = true;
            if (d.strandRootWidth > 0.f) continue;
            const InstanceRecord* inst = instances.get(drawOwners[i]);
            const bool casts = (d.material & gpu::kDrawNoShadow) == 0;
            u32 mask = 0;
            if (rayFor[0] && (!sways || rayVegetation[0])) mask |= RayScene::kMaskVisible | (casts ? RayScene::kMaskShadow : 0u);
            if (rayFor[1] && (!sways || rayVegetation[1])) {
                if (inst && inst->visibleInReflections) mask |= RayScene::kMaskReflected;
                if (casts) mask |= RayScene::kMaskReflectedShadow;
            }
            if (mask == 0) continue;
            const MeshRecord* mesh = inst ? meshes.get(inst->mesh) : nullptr;
            if (!mesh) continue;
            RayScene::Instance r;
            r.geometry.key = inst->deformed() ? instanceRayKey(drawOwners[i]) : meshRayKey(inst->mesh);
            r.geometry.vertices = vertexBuffer.address() + u64(d.baseVertex) * sizeof(Vertex);
            r.geometry.vertexCount = static_cast<u32>(mesh->vertexCount);
            r.geometry.indices = indexBuffer.address() + u64(d.firstIndex) * sizeof(u32);
            r.geometry.indexCount = d.indexCount;
            r.geometry.order = inst->deformed() ? 0 : d.firstIndex;
            r.geometry.deforms = inst->deformed();
            r.geometry.changed = inst->deformed() && (all || (posed && inst->rayPosed));
            for (int k = 0; k < 3; ++k) r.transform[k] = d.model[k];
            r.id = static_cast<u32>(i);
            r.opaque = m.alphaMode != static_cast<u32>(AlphaMode::Mask);
            r.mask = mask;
            out.push_back(r);
        }
        return out;
    }

    // Caustics: the light's views, the photon sums and the results, created when caustics
    // first run.
    Buffer causticAccumMap, causticAccumVolume;
    struct CausticImages {
        Image depthOpaque, depthFront, depthBack;  ///< D32, nearest opaque / front / back face
        Image frontNormal, frontTint, frontDraw;   ///< emitters (front faces)
        Image backNormal;                          ///< back faces
        Image map, volume;                         ///< results
    } causticImages;
    f32 lastCausticExtent = 0.f;
    OceanWaves oceanWaves;
    bool lastOceanActive = false;

    // Volumetric fog: lit froxels (ping-pong with the previous frame) and the integrated
    // result, created when fog is first enabled.
    Image fogScatter[2];
    Buffer fogColumns[2];          ///< slices in use per column, written with the fogScatter image of the same index
    bool fogColumnsValid = false; ///< last frame used them
    Image fogIntegrated;
    Image fogLightGrid;           ///< the probe grids' light at half the froxels' resolution
    u32 giCounts[2]{};            ///< probes lit and placed in a recent frame
    u32 fogWrite = 0;             ///< fogScatter image written this frame
    bool fogHistoryValid = false;
    glm::mat4 fogPrevView{1.f};
    f32 fogPrevRange = 0.f;
    f32 fogPrevPreExposure = 0.f;
    u32 lastFogVolumes = 0;
    std::vector<Image> cascadeMaps;
    std::vector<Image> spotMaps;
    std::vector<Image> pointMaps; ///< cube depth maps

    std::vector<Image> cascadeBases, spotBases, pointBases; ///< their resting casters (ShadowCache), where split
    std::vector<InstanceHandle> movers;                     ///< instances with InstanceRecord::mover
    /// Where a sun cascade was last placed; it stays there for as long as it serves.
    struct CascadePlace {
        glm::vec3 direction{0.f}; ///< the sun's
        f32 radius = 0.f;         ///< half the side of what it covers; 0 = not placed
        f32 texel = 0.f;
        glm::dmat3 lightRot{1.0};
        glm::dvec3 center{0.0};   ///< in light space (lightRot * world)
        AnchoredViewProj matrices;
        gpu::View view{};
    };
    std::array<CascadePlace, kMaxCascades> cascadePlaces;
    u32 cascadeTurn = 0; ///< counts frames, for the cascades that take turns

    // What those maps hold, so that they are drawn again only when that changed.
    ShadowCache shadowCache;
    bool animatedCastersChanged = true; ///< the casters that move by themselves must be gathered again
    std::vector<u8> materialExternal;   ///< per material: its shape samples a texture the application may write
    u32 shadowShaderReloads = 0;        ///< PipelineManager::Stats::reloads the maps were drawn with

    // Occlusion culling (passes/cull.slang): the farthest depths of the last frame's prepass,
    // and the camera they were seen from.
    Buffer occlusionPyramid;
    glm::uvec2 occlusionSize{0};    ///< the depth buffer's
    bool occlusionValid = false;    ///< it holds the last frame
    gpu::CullPush occlusionCamera{};
    bool occlusionLastFrame = false;
    u32 occludedDraws = 0;
    u32 lateDraws = 0;

    // Bucket layout of the draw table (recomputed when draws or materials change).
    std::array<u32, 10> bucketOffset{};
    bool blendedTransmission = false; ///< a drawn blended material has transmission (needs the background)
    u64 bucketDrawsVersion = 0, bucketMaterialsVersion = 0;

    std::array<u32, GpuScene::kBucketCount> visible{};
    u32 shadowDraws = 0;
    u32 clustersTested = 0, clustersDrawn = 0;
    u64 trianglesDrawn = 0, shadowTriangles = 0;
    u32 lastShadowMaps = 0;
    u32 lastShadowViews = 0;
    u32 lastShadowViewsDrawn = 0;
    u32 lastShadowViewsSplit = 0;
    u32 lastPointShadowMaps = 0;
    u32 lastVisibleLights = 0;
    u64 textureBytes = 0;
    u32 compressedTextures = 0;

    /// The camera, the sun cascades, the spot shadows, six faces per point shadow, the
    /// caustic view and probe captures; then the camera's late draws and a row of counters for
    /// occlusion culling.
    [[nodiscard]] u32 maxViews() const {
        // Twice the shadow views: a face can draw its resting and its moving casters.
        return 1 + 2 * (kMaxCascades + config.maxSpotShadows + 6 * config.maxPointShadows) + 1 + 7 * kMaxProbeCaptures + 2;
    }

    /// One capture's block of FrameBuffers::probeGlobals: its globals, its shadows, then
    /// its one light cluster (a count and the light indices).
    [[nodiscard]] u64 probeShadowsOffset() const { return sizeof(gpu::SceneGlobals); }
    [[nodiscard]] u64 probeClusterOffset() const {
        return probeShadowsOffset() + u64(maxViews()) * sizeof(gpu::Shadow);
    }
    [[nodiscard]] u64 probeGlobalsStride() const {
        const u64 bytes = probeClusterOffset() + (1 + u64(gpu::kClusterMaxLights)) * sizeof(u32);
        return (bytes + 255) & ~u64(255);
    }

    Impl(Renderer& r, const GpuSceneConfig& c) : renderer(r), device(r.device()), config(c) {}

    ~Impl() {
        for (auto& f : frames) {
            device.destroyBuffer(f.globals);
            device.destroyBuffer(f.draws);
            device.destroyBuffer(f.materials);
            device.destroyBuffer(f.readback);
            device.destroyBuffer(f.views);
            device.destroyBuffer(f.lights);
            device.destroyBuffer(f.shadows);
            device.destroyBuffer(f.fog);
            device.destroyBuffer(f.caustics);
            device.destroyBuffer(f.ocean);
            device.destroyBuffer(f.gi);
            device.destroyBuffer(f.skinPalette);
            device.destroyBuffer(f.supplied);
            device.destroyBuffer(f.probes);
            device.destroyBuffer(f.probeGlobals);
        }
        gi.reset();
        clouds.reset();
        rayScene.reset();
        probePool.forEach([&](ReflectionProbeHandle, ProbeRecord& p) { destroyProbeMaps(p); });
        destroyProbeImages();
        for (auto& img : probeShadowMaps) device.destroyImage(img);
        for (Image& img : fogScatter) device.destroyImage(img);
        for (Buffer& b : fogColumns) device.destroyBuffer(b);
        device.destroyImage(fogIntegrated);
        device.destroyImage(fogLightGrid);
        device.destroyBuffer(causticAccumMap);
        device.destroyBuffer(causticAccumVolume);
        destroyCausticImages();
        destroyEnvironmentMaps();
        device.destroyImage(sheenLut);
        for (Image& img : reflectionHistory) device.destroyImage(img);
        device.destroyBuffer(commands);
        device.destroyBuffer(counts);
        if (occlusionPyramid.valid()) device.destroyBuffer(occlusionPyramid);
        device.destroyBuffer(clusterLights);
        device.destroyBuffer(clusterCounts);
        for (auto& img : cascadeMaps) device.destroyImage(img);
        for (auto* maps : {&cascadeBases, &spotBases, &pointBases}) {
            for (auto& img : *maps) device.destroyImage(img);
        }
        for (auto& img : spotMaps) device.destroyImage(img);
        for (auto& img : pointMaps) device.destroyImage(img);
        device.destroySampler(shadowSampler);
        vertexBuffer.destroy();
        indexBuffer.destroy();
        device.destroyBuffer(clusterWork);
        textures.forEach([&](TextureHandle, TextureRecord& t) {
            if (!t.external) device.destroyImage(t.image);
        });
        for (auto& [desc, s] : samplers) device.destroySampler(s);
        auto& pm = renderer.pipelines();
        pm.destroy(cullPso);
        pm.destroy(cullLatePso);
        pm.destroy(cullClustersPso);
        pm.destroy(occlusionPyramidPso);
        pm.destroy(clusterPso);
        pm.destroy(skyPso);
        pm.destroy(shadowPso);
        pm.destroy(shadowMaskedPso);
        pm.destroy(shadowLayeredPso);
        pm.destroy(shadowMaskedLayeredPso);
        pm.destroy(fogColumnsPso);
        pm.destroy(fogTilesPso);
        pm.destroy(fogScatterPso);
        pm.destroy(fogLightPso);
        pm.destroy(fogIntegratePso);
        pm.destroy(oitCompositePso);
        pm.destroy(sunShaftMaskPso);
        pm.destroy(depthCopyPso);
        pm.destroy(windPso);
        for (Image& img : windMap) device.destroyImage(img);
        pm.destroy(skinPso);
        pm.destroy(sunShaftBlurPso);
        pm.destroy(sunShaftCompositePso);
        pm.destroy(lightSourcePso);
        pm.destroy(causticDepthPso);
        pm.destroy(causticDepthMaskedPso);
        for (auto& p : causticEmitPso) pm.destroy(p);
        pm.destroy(causticBackPso);
        pm.destroy(causticPhotonPso);
        pm.destroy(causticResolveMapPso);
        pm.destroy(causticResolveVolumePso);
        for (PipelineHandle* p : {&envCapturePso, &envDownsamplePso, &envPrefilterPso, &envShPso, &envLutPso,
                                  &probeCopyPso})
            pm.destroy(*p);
        destroyMeshPipelines(meshPsos);
        pm.destroy(subsurfaceSkyPso);
        pm.destroy(subsurfacePso);
        for (PipelineHandle* p : {&reflectionSkyPso, &subsurfaceReflectionSkyPso, &depthPyramidPso, &reflectionTracePso,
                                  &reflectionTemporalPso, &reflectionCompositePso, &reflectionDebugPso, &rayReflectionPso[0],
                                  &rayReflectionPso[1], &rayReflectionPso[2], &rayReflectionComposite[0], &rayReflectionComposite[1]})
            pm.destroy(*p);
    }

    /// The pipelines of ray-traced reflections. False if they could not be made (logged once).
    bool ensureRayReflections() {
        if (rayReflectionComposite[1].valid()) return true;
        if (rayReflectionsFailed) return false;
        PipelineManager& pm = renderer.pipelines();
        auto keep = [&](PipelineHandle& to, Expected<PipelineHandle> made) {
            if (made) to = *made;
            else {
                log::error("GpuScene: ray-traced reflections: {}", made.error().message);
                rayReflectionsFailed = true;
            }
        };
        static constexpr const char* kEntries[] = {"csTrace", "csFilter", "csAccumulate"};
        static constexpr const char* kNames[] = {"scene reflection rays", "scene reflection filter", "scene reflection accumulate"};
        for (int k = 0; k < 3 && !rayReflectionsFailed; ++k)
            keep(rayReflectionPso[k], pm.createCompute({.compute = {"passes/ray_reflections", kEntries[k]}, .debugName = kNames[k]}));
        for (int k = 0; k < 2 && !rayReflectionsFailed; ++k) {
            GraphicsPipelineDesc desc;
            desc.vertex = {"passes/fullscreen", "vsMain"};
            desc.fragment = {"passes/ray_reflections", "psComposite"};
            desc.colorFormats = {config.colorFormat};
            desc.blend = {k == 1 ? BlendState::opaque() : BlendState::additive()};
            desc.debugName = k == 1 ? "scene ray-traced reflections (debug view)" : "scene ray-traced reflections";
            keep(rayReflectionComposite[k], pm.createGraphics(desc));
        }
        return !rayReflectionsFailed;
    }

    /// The reflection history at the trace resolution.
    Expected<void> ensureReflectionHistory(glm::uvec2 size) {
        if (reflectionHistorySize == size && reflectionHistory[0].valid()) return {};
        for (Image& img : reflectionHistory) device.destroyImage(img);
        for (Image& img : reflectionHistory) {
            auto made = device.createImage({.format = kReflectionFormat,
                                            .width = size.x,
                                            .height = size.y,
                                            .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
                                            .debugName = "scene reflection history"});
            if (!made) return Unexpected(made.error());
            img = *made;
        }
        reflectionHistorySize = size;
        reflectionHistoryValid = false;
        return {};
    }

    /// The scene's mesh draw pipelines from `module` (passes/mesh, or an application's
    /// surface shader that includes it): every bucket and target variant, and OIT. On
    /// failure, those created are destroyed and `out` is left as it was.
    Expected<void> createMeshPipelines(const std::string& module, MeshPipelines& result) {
        PipelineManager& pm = renderer.pipelines();
        MeshPipelines out;
        auto fail = [&](const Error& e) -> Expected<void> {
            destroyMeshPipelines(out);
            return Unexpected(e);
        };
        // Opaque and masked buckets after the depth prepass: `desc` with the opaque fragment
        // shader `fragment` (no discard), depth EQUAL and no depth writes.
        auto afterPrepass = [&](GraphicsPipelineDesc desc, const char* fragment, u32 variant, u32 b) -> Expected<void> {
            desc.fragment = {module, fragment};
            desc.depthCompare = VK_COMPARE_OP_EQUAL;
            desc.depthWrite = false;
            desc.debugName += " (after prepass)";
            auto pso = renderer.pipelines().createGraphics(desc);
            if (!pso) return Unexpected(pso.error());
            out.equalPso[variant][b] = *pso;
            return {};
        };
        for (u32 b = 0; b < kBucketCount; ++b) {
            const u32 alpha = b < 6 ? b / 2 : 0; // transmissive buckets draw like opaque ones
            const bool doubleSided = (b % 2) != 0;
            GraphicsPipelineDesc desc;
            desc.vertex = {module, "vsMesh"};
            desc.fragment = {module, b >= 6 ? "psTransmission" : alpha == 1 ? "psMasked" : "psOpaque"};
            desc.colorFormats = {config.colorFormat, config.velocityFormat};
            desc.depthFormat = GpuScene::kDepthFormat;
            desc.cullMode = doubleSided ? VK_CULL_MODE_NONE : VK_CULL_MODE_BACK_BIT;
            desc.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
            desc.depthTest = true;
            desc.depthWrite = alpha != 2;
            // Blended surfaces keep the velocity of what is behind them.
            BlendState velocityBlend = BlendState::opaque();
            if (alpha == 2) velocityBlend.writeMask = 0;
            desc.blend = {alpha == 2 ? BlendState::alphaBlend() : BlendState::opaque(), velocityBlend};
            static constexpr const char* kNames[] = {
                "scene opaque", "scene opaque 2-sided", "scene masked",       "scene masked 2-sided",
                "scene blend",  "scene blend 2-sided",  "scene transmission", "scene transmission 2-sided"};
            desc.debugName = kNames[b];
            auto pso = pm.createGraphics(desc);
            if (!pso) return fail(pso.error());
            out.drawPso[b] = *pso;
            if (b < 4) {
                if (alpha == 0) {
                    if (auto r = afterPrepass(desc, "psOpaque", 0, b); !r) return fail(r.error());
                }
                // The prepass: the same vertex shader, depth only, masked ones alpha tested.
                GraphicsPipelineDesc depthDesc = desc;
                depthDesc.fragment = alpha == 1 ? ShaderRef{module, "psMaskedDepth"} : ShaderRef{};
                depthDesc.colorFormats.clear();
                depthDesc.blend.clear();
                depthDesc.debugName += " (depth prepass)";
                auto dp = pm.createGraphics(depthDesc);
                if (!dp) return fail(dp.error());
                out.depthPso[b] = *dp;
            }
            if (b < 4) {
                // Frames with subsurface materials: two more targets for passes/subsurface.
                desc.fragment = {module, alpha == 1 ? "psMaskedSubsurface" : "psOpaqueSubsurface"};
                desc.colorFormats = {config.colorFormat, config.velocityFormat, kSubsurfaceScatterFormat,
                                     kSubsurfaceDrawFormat};
                desc.blend = {BlendState::opaque(), BlendState::opaque(), BlendState::opaque(), BlendState::opaque()};
                static constexpr const char* kSubsurfaceNames[] = {
                    "scene opaque (subsurface)", "scene opaque 2-sided (subsurface)", "scene masked (subsurface)",
                    "scene masked 2-sided (subsurface)"};
                desc.debugName = kSubsurfaceNames[b];
                auto sss = pm.createGraphics(desc);
                if (!sss) return fail(sss.error());
                out.subsurfaceDrawPso[b] = *sss;
                if (alpha == 0) {
                    if (auto r = afterPrepass(desc, "psOpaqueSubsurface", 1, b); !r) return fail(r.error());
                }
                if (reflectionsAvailable) {
                    // Frames with screen-space reflections: two more targets for
                    // passes/reflections, after the subsurface ones if both run.
                    desc.fragment = {module, alpha == 1 ? "psMaskedReflections" : "psOpaqueReflections"};
                    desc.colorFormats = {config.colorFormat, config.velocityFormat, kReflectionNormalFormat,
                                         kReflectionWeightFormat};
                    desc.blend = {BlendState::opaque(), BlendState::opaque(), BlendState::opaque(),
                                  BlendState::opaque()};
                    static constexpr const char* kReflectionNames[] = {
                        "scene opaque (reflections)", "scene opaque 2-sided (reflections)",
                        "scene masked (reflections)", "scene masked 2-sided (reflections)"};
                    desc.debugName = kReflectionNames[b];
                    auto refl = pm.createGraphics(desc);
                    if (!refl) return fail(refl.error());
                    out.reflectionDrawPso[b] = *refl;
                    if (alpha == 0) {
                        if (auto r = afterPrepass(desc, "psOpaqueReflections", 2, b); !r) return fail(r.error());
                    }
                    desc.fragment = {module,
                                     alpha == 1 ? "psMaskedSubsurfaceReflections" : "psOpaqueSubsurfaceReflections"};
                    desc.colorFormats = {config.colorFormat,    config.velocityFormat,   kSubsurfaceScatterFormat,
                                         kSubsurfaceDrawFormat, kReflectionNormalFormat, kReflectionWeightFormat};
                    desc.blend = {BlendState::opaque(), BlendState::opaque(), BlendState::opaque(),
                                  BlendState::opaque(), BlendState::opaque(), BlendState::opaque()};
                    static constexpr const char* kBothNames[] = {
                        "scene opaque (subsurface, reflections)", "scene opaque 2-sided (subsurface, reflections)",
                        "scene masked (subsurface, reflections)", "scene masked 2-sided (subsurface, reflections)"};
                    desc.debugName = kBothNames[b];
                    auto both = pm.createGraphics(desc);
                    if (!both) return fail(both.error());
                    out.subsurfaceReflectionDrawPso[b] = *both;
                    if (alpha == 0) {
                        if (auto r = afterPrepass(desc, "psOpaqueSubsurfaceReflections", 3, b); !r) return fail(r.error());
                    }
                }
            }
        }
        for (u32 b = 0; b < 4; ++b) {
            // Reflection probe captures: the six faces in one layered pass. The faces'
            // projections flip y (as point shadows do), which turns the winding over.
            GraphicsPipelineDesc desc;
            desc.vertex = {module, "vsProbe"};
            desc.fragment = {module, b >= 2 ? "psProbeMasked" : "psProbe"};
            desc.colorFormats = {kProbeFormat};
            desc.depthFormat = GpuScene::kDepthFormat;
            desc.cullMode = (b % 2) != 0 ? VK_CULL_MODE_NONE : VK_CULL_MODE_BACK_BIT;
            desc.frontFace = VK_FRONT_FACE_CLOCKWISE;
            desc.depthTest = true;
            desc.depthWrite = true;
            desc.blend = {BlendState::opaque()};
            static constexpr const char* kProbeNames[] = {"scene probe capture", "scene probe capture 2-sided",
                                                          "scene probe capture masked",
                                                          "scene probe capture masked 2-sided"};
            desc.debugName = kProbeNames[b];
            auto pso = pm.createGraphics(desc);
            if (!pso) return fail(pso.error());
            out.probePso[b] = *pso;
        }
        for (u32 k = 0; k < 2; ++k) {
            GraphicsPipelineDesc desc;
            desc.vertex = {module, "vsMesh"};
            desc.fragment = {module, "psOit"};
            desc.colorFormats = {kOitAccumFormat, kOitWeightFormat};
            desc.depthFormat = GpuScene::kDepthFormat;
            desc.cullMode = k == 1 ? VK_CULL_MODE_NONE : VK_CULL_MODE_BACK_BIT;
            desc.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
            desc.depthTest = true;
            desc.depthWrite = false;
            BlendState oit;
            oit.enable = true;
            oit.srcColor = oit.dstColor = VK_BLEND_FACTOR_ONE;
            oit.srcAlpha = VK_BLEND_FACTOR_ZERO;
            oit.dstAlpha = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            desc.blend = {oit, oit};
            desc.debugName = k == 1 ? "scene oit 2-sided" : "scene oit";
            auto pso = pm.createGraphics(desc);
            if (!pso) return fail(pso.error());
            out.oitPso[k] = *pso;
        }
        result = out;
        return {};
    }

    void destroyMeshPipelines(MeshPipelines& p) {
        PipelineManager& pm = renderer.pipelines();
        for (auto& h : p.drawPso) pm.destroy(h);
        for (auto& h : p.subsurfaceDrawPso) pm.destroy(h);
        for (auto& h : p.reflectionDrawPso) pm.destroy(h);
        for (auto& h : p.subsurfaceReflectionDrawPso) pm.destroy(h);
        for (auto& h : p.oitPso) pm.destroy(h);
        for (auto& h : p.probePso) pm.destroy(h);
        for (auto& h : p.depthPso) pm.destroy(h);
        for (auto& v : p.equalPso)
            for (auto& h : v) pm.destroy(h);
        p = {};
    }

    Expected<void> init() {
        auto made = createGeometryBuffers();
        if (!made) return made;

        for (u32 i = 0; i < kFrames; ++i) {
            auto g = device.createBuffer({sizeof(gpu::SceneGlobals), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                          MemoryUsage::CpuToGpu, "scene globals"});
            auto d = device.createBuffer({u64(config.maxInstances) * sizeof(gpu::Draw),
                                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemoryUsage::CpuToGpu, "scene draws"});
            auto m = device.createBuffer({u64(config.maxMaterials) * sizeof(gpu::Material),
                                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemoryUsage::CpuToGpu,
                                          "scene materials"});
            auto rb = device.createBuffer({giCountsOffset() + GlobalIllumination::kCountsBytes,
                                           VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemoryUsage::GpuToCpu,
                                           "scene stats readback"});
            auto v = device.createBuffer({u64(maxViews()) * sizeof(gpu::View), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                          MemoryUsage::CpuToGpu, "scene views"});
            auto l = device.createBuffer({u64(std::max(1u, config.maxLights)) * sizeof(gpu::Light),
                                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemoryUsage::CpuToGpu, "scene lights"});
            auto sh = device.createBuffer({u64(maxViews()) * sizeof(gpu::Shadow), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                           MemoryUsage::CpuToGpu, "scene shadows"});
            auto fg = device.createBuffer({sizeof(gpu::Fog) + u64(std::max(1u, config.maxFogVolumes)) * sizeof(gpu::FogVolume),
                                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemoryUsage::CpuToGpu, "scene fog"});
            auto ca = device.createBuffer({sizeof(gpu::Caustics), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                           MemoryUsage::CpuToGpu, "scene caustics"});
            auto oc = device.createBuffer({sizeof(gpu::Ocean), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                           MemoryUsage::CpuToGpu, "scene ocean"});
            auto pr = device.createBuffer({u64(std::max(1u, config.maxReflectionProbes)) * sizeof(gpu::Probe),
                                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemoryUsage::CpuToGpu, "scene probes"});
            auto pg = device.createBuffer({kMaxProbeCaptures * probeGlobalsStride() + sizeof(gpu::Fog),
                                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemoryUsage::CpuToGpu,
                                           "scene probe capture globals"});
            auto gb = device.createBuffer({3 * sizeof(gpu::Gi) + sizeof(gpu::GiScreen) + u64(std::max(1u, config.maxLights)) * sizeof(u32),
                                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemoryUsage::CpuToGpu,
                                           "scene global illumination"});
            if (!gb || !g || !d || !m || !rb || !v || !l || !sh || !fg || !ca || !oc || !pr || !pg) {
                return makeError(ErrorCode::OutOfMemory, "GpuScene: per-frame buffers");
            }
            frames[i].globals = *g;
            frames[i].gi = *gb;
            frames[i].draws = *d;
            frames[i].materials = *m;
            frames[i].readback = *rb;
            frames[i].views = *v;
            frames[i].lights = *l;
            frames[i].shadows = *sh;
            frames[i].fog = *fg;
            frames[i].caustics = *ca;
            frames[i].ocean = *oc;
            frames[i].probes = *pr;
            frames[i].probeGlobals = *pg;
            // The Fog after the capture blocks stays off.
            std::memset(static_cast<u8*>(frames[i].probeGlobals.mapped) + kMaxProbeCaptures * probeGlobalsStride(), 0,
                        sizeof(gpu::Fog));
            vmaFlushAllocation(device.allocator(), frames[i].probeGlobals.allocation, 0, VK_WHOLE_SIZE);
        }
        if (auto r = ensureCommandCapacity(1024); !r) return r;
        // The sheen albedo table, precomputed offline (tools/assets/make_sheen_lut.py):
        // every shading path reads it, with or without the image-based environment.
        auto lut = device.createImage({.format = VK_FORMAT_R16_SFLOAT,
                                       .width = kSheenLutSize,
                                       .height = kSheenLutSize,
                                       .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                       .debugName = "sheen albedo lut"});
        if (!lut) return Unexpected(lut.error());
        sheenLut = *lut;
        if (auto r = device.uploadImage(sheenLut, kSheenLut, sizeof(kSheenLut)); !r) return r;
        auto cnt = device.createBuffer({u64(maxViews()) * gpu::kCountStride * sizeof(u32),
                                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                                            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                        MemoryUsage::GpuOnly, "scene draw counts"});
        auto cl = device.createBuffer({u64(gpu::kClusterCount) * gpu::kClusterMaxLights * sizeof(u32),
                                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemoryUsage::GpuOnly, "scene cluster lights"});
        auto cc = device.createBuffer({u64(gpu::kClusterCount) * sizeof(u32), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                       MemoryUsage::GpuOnly, "scene cluster counts"});
        if (!cnt || !cl || !cc) return makeError(ErrorCode::OutOfMemory, "GpuScene: indirect and cluster buffers");
        counts = *cnt;
        clusterLights = *cl;
        clusterCounts = *cc;

        SamplerDesc cmp = SamplerDesc::withAddressMode(VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);
        cmp.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        cmp.maxAnisotropy = 1.f;
        cmp.compareEnable = true;
        cmp.compareOp = VK_COMPARE_OP_GREATER_OR_EQUAL; // reverse-Z: lit when the receiver is at least as close
        cmp.debugName = "shadow comparison";
        auto smp = device.createSampler(cmp);
        if (!smp) return Unexpected(smp.error());
        shadowSampler = *smp;

        auto& pm = renderer.pipelines();
        auto cull = pm.createCompute({.compute = {"passes/cull", "csCull"}, .debugName = "scene cull"});
        if (!cull) return Unexpected(cull.error());
        cullPso = *cull;
        auto late = pm.createCompute({.compute = {"passes/cull", "csCullLate"}, .debugName = "scene cull (late)"});
        if (!late) return Unexpected(late.error());
        cullLatePso = *late;
        auto cullClusters = pm.createCompute({.compute = {"passes/cull", "csClusters"}, .debugName = "scene cull clusters"});
        if (!cullClusters) return Unexpected(cullClusters.error());
        cullClustersPso = *cullClusters;
        auto pyramid = pm.createCompute({.compute = {"passes/cull", "csPyramid"}, .debugName = "scene occlusion pyramid"});
        if (!pyramid) return Unexpected(pyramid.error());
        occlusionPyramidPso = *pyramid;
        auto clusters = pm.createCompute({.compute = {"passes/clusters", "csClusterLights"},
                                          .debugName = "scene light clusters"});
        if (!clusters) return Unexpected(clusters.error());
        clusterPso = *clusters;
        auto fogColumnsMade = pm.createCompute({.compute = {"passes/fog", "csColumns"}, .debugName = "scene fog columns"});
        if (!fogColumnsMade) return Unexpected(fogColumnsMade.error());
        fogColumnsPso = *fogColumnsMade;
        auto fogTilesMade = pm.createCompute({.compute = {"passes/fog", "csColumnTiles"}, .debugName = "scene fog column tiles"});
        if (!fogTilesMade) return Unexpected(fogTilesMade.error());
        fogTilesPso = *fogTilesMade;
        auto fogScatterMade = pm.createCompute({.compute = {"passes/fog", "csScatter"}, .debugName = "scene fog scatter"});
        if (!fogScatterMade) return Unexpected(fogScatterMade.error());
        fogScatterPso = *fogScatterMade;
        auto fogLightMade = pm.createCompute({.compute = {"passes/fog", "csLightGrid"}, .debugName = "scene fog light grid"});
        if (!fogLightMade) return Unexpected(fogLightMade.error());
        fogLightPso = *fogLightMade;
        auto fogIntegrateMade =
            pm.createCompute({.compute = {"passes/fog", "csIntegrate"}, .debugName = "scene fog integrate"});
        if (!fogIntegrateMade) return Unexpected(fogIntegrateMade.error());
        fogIntegratePso = *fogIntegrateMade;

        GraphicsPipelineDesc shadow;
        shadow.vertex = {"passes/shadow", "vsShadow"};
        shadow.depthFormat = GpuScene::kDepthFormat;
        shadow.cullMode = VK_CULL_MODE_NONE; // both faces cast: no leaks through single-sided geometry
        shadow.depthTest = true;
        shadow.depthWrite = true;
        shadow.depthClamp = true;            // casters in front of a cascade still land in it
        shadow.depthBiasConstant = -1.f;     // reverse-Z: negative pushes casters away from the light
        shadow.depthBiasSlope = -1.75f;
        shadow.debugName = "scene shadow";
        auto sp = pm.createGraphics(shadow);
        if (!sp) return Unexpected(sp.error());
        shadowPso = *sp;
        shadow.vertex = {"passes/shadow", "vsShadowMasked"};
        shadow.fragment = {"passes/shadow", "psShadowMasked"};
        shadow.debugName = "scene shadow masked";
        auto spm = pm.createGraphics(shadow);
        if (!spm) return Unexpected(spm.error());
        shadowMaskedPso = *spm;
        // Point lights: all six cube faces in one layered pass (the vertex shader picks the face).
        GraphicsPipelineDesc layered = shadow;
        layered.vertex = {"passes/shadow", "vsShadowLayered"};
        layered.fragment = {};
        layered.debugName = "scene shadow layered";
        auto sl = pm.createGraphics(layered);
        if (!sl) return Unexpected(sl.error());
        shadowLayeredPso = *sl;
        layered.vertex = {"passes/shadow", "vsShadowMaskedLayered"};
        layered.fragment = {"passes/shadow", "psShadowMasked"};
        layered.debugName = "scene shadow masked layered";
        auto sml = pm.createGraphics(layered);
        if (!sml) return Unexpected(sml.error());
        shadowMaskedLayeredPso = *sml;

        GraphicsPipelineDesc sky;
        sky.vertex = {"passes/sky", "vsSky"};
        sky.fragment = {"passes/sky", "psSky"};
        sky.colorFormats = {config.colorFormat, config.velocityFormat};
        sky.depthFormat = GpuScene::kDepthFormat;
        sky.depthTest = true; // only where depth is still 0 (nothing drawn)
        sky.depthWrite = false;
        sky.debugName = "scene sky";
        auto skp = pm.createGraphics(sky);
        if (!skp) return Unexpected(skp.error());
        skyPso = *skp;
        // The sky leaves the subsurface targets as cleared (nothing scatters there).
        BlendState untouched = BlendState::opaque();
        untouched.writeMask = 0;
        sky.colorFormats = {config.colorFormat, config.velocityFormat, kSubsurfaceScatterFormat,
                            kSubsurfaceDrawFormat};
        sky.blend = {BlendState::opaque(), BlendState::opaque(), untouched, untouched};
        sky.debugName = "scene sky (subsurface)";
        auto sks = pm.createGraphics(sky);
        if (!sks) return Unexpected(sks.error());
        subsurfaceSkyPso = *sks;
        // Screen-space reflections need two more targets: 4 with the color and velocity, 6
        // with the subsurface ones too.
        reflectionsAvailable = device.info().limits.maxColorAttachments >= 6;
        if (reflectionsAvailable) {
            sky.colorFormats = {config.colorFormat, config.velocityFormat, kReflectionNormalFormat,
                                kReflectionWeightFormat};
            sky.blend = {BlendState::opaque(), BlendState::opaque(), untouched, untouched};
            sky.debugName = "scene sky (reflections)";
            auto skr = pm.createGraphics(sky);
            if (!skr) return Unexpected(skr.error());
            reflectionSkyPso = *skr;
            sky.colorFormats = {config.colorFormat,     config.velocityFormat,   kSubsurfaceScatterFormat,
                                kSubsurfaceDrawFormat,  kReflectionNormalFormat, kReflectionWeightFormat};
            sky.blend = {BlendState::opaque(), BlendState::opaque(), untouched, untouched, untouched, untouched};
            sky.debugName = "scene sky (subsurface, reflections)";
            auto sksr = pm.createGraphics(sky);
            if (!sksr) return Unexpected(sksr.error());
            subsurfaceReflectionSkyPso = *sksr;
        } else {
            log::warn("GpuScene: {} color attachments, screen-space reflections need 6: off",
                      device.info().limits.maxColorAttachments);
        }

        GraphicsPipelineDesc subsurface;
        subsurface.vertex = {"passes/fullscreen", "vsMain"};
        subsurface.fragment = {"passes/subsurface", "psSubsurface"};
        subsurface.colorFormats = {config.colorFormat};
        BlendState add;
        add.enable = true;
        add.srcColor = add.dstColor = VK_BLEND_FACTOR_ONE;
        add.srcAlpha = VK_BLEND_FACTOR_ZERO;
        add.dstAlpha = VK_BLEND_FACTOR_ONE;
        subsurface.blend = {add};
        subsurface.debugName = "scene subsurface";
        auto ssp = pm.createGraphics(subsurface);
        if (!ssp) return Unexpected(ssp.error());
        subsurfacePso = *ssp;
        if (reflectionsAvailable) {
            GraphicsPipelineDesc composite = subsurface;
            composite.fragment = {"passes/reflections", "psComposite"};
            composite.debugName = "scene reflections";
            auto rc = pm.createGraphics(composite);
            if (!rc) return Unexpected(rc.error());
            reflectionCompositePso = *rc;
            composite.blend = {BlendState::opaque()};
            composite.debugName = "scene reflections (debug view)";
            auto rd = pm.createGraphics(composite);
            if (!rd) return Unexpected(rd.error());
            reflectionDebugPso = *rd;
            for (auto [pso, entry, name] : {std::tuple{&depthPyramidPso, "csDepthPyramid", "scene depth pyramid"},
                                            std::tuple{&reflectionTracePso, "csTrace", "scene reflection trace"},
                                            std::tuple{&reflectionTemporalPso, "csTemporal", "scene reflection temporal"}}) {
                auto pipe = pm.createCompute({.compute = {"passes/reflections", entry}, .debugName = name});
                if (!pipe) return Unexpected(pipe.error());
                *pso = *pipe;
            }
        }

        // Weighted blended OIT. Both targets share one blend state, so drivers without
        // (or with broken) independent blending work too: color channels add up, the
        // alpha channel multiplies by (1 - source alpha). Target 0 holds the weighted
        // premultiplied colors (rgb) and the revealage (a), target 1 the weights.
        if (!config.surfaceShader.empty()) surfaceModule = config.surfaceShader;
        if (auto mesh = createMeshPipelines(surfaceModule, meshPsos); !mesh) return Unexpected(mesh.error());

        GraphicsPipelineDesc composite;
        composite.vertex = {"passes/fullscreen", "vsMain"};
        composite.fragment = {"passes/oit", "psComposite"};
        composite.colorFormats = {config.colorFormat};
        composite.blend = {BlendState::alphaBlend()};
        composite.debugName = "scene oit composite";
        auto cp = pm.createGraphics(composite);
        if (!cp) return Unexpected(cp.error());
        oitCompositePso = *cp;

        auto depthCopy =
            pm.createCompute({.compute = {"passes/depth_copy", "csCopyDepth"}, .debugName = "scene depth copy"});
        if (!depthCopy) return Unexpected(depthCopy.error());
        depthCopyPso = *depthCopy;
        auto wind = pm.createCompute({.compute = {"passes/wind", "csField"}, .debugName = "scene wind"});
        if (!wind) return Unexpected(wind.error());
        windPso = *wind;
        auto skin = pm.createCompute({.compute = {"passes/skinning", "csSkin"}, .debugName = "scene skinning"});
        if (!skin) return Unexpected(skin.error());
        skinPso = *skin;
        auto shaftMask = pm.createCompute({.compute = {"passes/sun_shafts", "csMask"}, .debugName = "sun shaft mask"});
        if (!shaftMask) return Unexpected(shaftMask.error());
        sunShaftMaskPso = *shaftMask;
        auto shaftBlur = pm.createCompute({.compute = {"passes/sun_shafts", "csBlur"}, .debugName = "sun shaft blur"});
        if (!shaftBlur) return Unexpected(shaftBlur.error());
        sunShaftBlurPso = *shaftBlur;
        GraphicsPipelineDesc shaftComposite;
        shaftComposite.vertex = {"passes/fullscreen", "vsMain"};
        shaftComposite.fragment = {"passes/sun_shafts", "psComposite"};
        shaftComposite.colorFormats = {config.colorFormat};
        shaftComposite.blend = {BlendState::additive()};
        shaftComposite.debugName = "sun shaft composite";
        auto sc = pm.createGraphics(shaftComposite);
        if (!sc) return Unexpected(sc.error());
        sunShaftCompositePso = *sc;

        GraphicsPipelineDesc sources;
        sources.vertex = {"passes/light_sources", "vsSource"};
        sources.fragment = {"passes/light_sources", "psSource"};
        sources.colorFormats = {config.colorFormat};
        sources.depthFormat = GpuScene::kDepthFormat;
        sources.cullMode = VK_CULL_MODE_NONE;
        sources.depthTest = true;
        sources.depthWrite = false;
        sources.blend = {BlendState::additive()};
        sources.debugName = "scene light sources";
        auto ls = pm.createGraphics(sources);
        if (!ls) return Unexpected(ls.error());
        lightSourcePso = *ls;

        // Caustics: the light's view of opaque depth (no bias: it is compared with exact
        // depths), of transmissive front and back faces, and the photon compute passes.
        GraphicsPipelineDesc causticDepth = shadow;
        causticDepth.vertex = {"passes/shadow", "vsShadow"};
        causticDepth.fragment = {};
        causticDepth.depthBiasConstant = 0.f;
        causticDepth.depthBiasSlope = 0.f;
        causticDepth.debugName = "scene caustic depth";
        auto cd = pm.createGraphics(causticDepth);
        if (!cd) return Unexpected(cd.error());
        causticDepthPso = *cd;
        causticDepth.vertex = {"passes/shadow", "vsShadowMasked"};
        causticDepth.fragment = {"passes/shadow", "psShadowMasked"};
        causticDepth.debugName = "scene caustic depth masked";
        auto cdm = pm.createGraphics(causticDepth);
        if (!cdm) return Unexpected(cdm.error());
        causticDepthMaskedPso = *cdm;
        for (u32 k = 0; k < 2; ++k) {
            GraphicsPipelineDesc emit;
            emit.vertex = {"passes/caustics", "vsCaustic"};
            emit.fragment = {"passes/caustics", "psCausticEmit"};
            emit.colorFormats = {kCausticNormalFormat, kCausticTintFormat, kCausticDrawFormat};
            emit.depthFormat = GpuScene::kDepthFormat;
            emit.cullMode = k == 1 ? VK_CULL_MODE_NONE : VK_CULL_MODE_BACK_BIT;
            emit.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
            emit.depthTest = true;
            emit.depthWrite = true;
            emit.depthClamp = true;
            emit.debugName = k == 1 ? "scene caustic emitters 2-sided" : "scene caustic emitters";
            auto e = pm.createGraphics(emit);
            if (!e) return Unexpected(e.error());
            causticEmitPso[k] = *e;
        }
        GraphicsPipelineDesc back;
        back.vertex = {"passes/caustics", "vsCaustic"};
        back.fragment = {"passes/caustics", "psCausticBack"};
        back.colorFormats = {kCausticNormalFormat};
        back.depthFormat = GpuScene::kDepthFormat;
        back.cullMode = VK_CULL_MODE_FRONT_BIT;
        back.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        back.depthTest = true;
        back.depthWrite = true;
        back.depthClamp = true;
        back.debugName = "scene caustic back faces";
        auto bp = pm.createGraphics(back);
        if (!bp) return Unexpected(bp.error());
        causticBackPso = *bp;
        auto photons = pm.createCompute({.compute = {"passes/caustics", "csPhotons"}, .debugName = "scene caustic photons"});
        if (!photons) return Unexpected(photons.error());
        causticPhotonPso = *photons;
        auto rm = pm.createCompute({.compute = {"passes/caustics", "csResolveMap"}, .debugName = "scene caustic map"});
        if (!rm) return Unexpected(rm.error());
        causticResolveMapPso = *rm;
        auto rv = pm.createCompute({.compute = {"passes/caustics", "csResolveVolume"},
                                    .debugName = "scene caustic volume"});
        if (!rv) return Unexpected(rv.error());
        causticResolveVolumePso = *rv;

        const std::pair<PipelineHandle*, const char*> envPsos[] = {
            {&envCapturePso, "csCapture"}, {&envDownsamplePso, "csDownsample"}, {&envPrefilterPso, "csPrefilter"},
            {&envShPso, "csSH"},           {&envLutPso, "csBrdfLut"},     {&probeCopyPso, "csProbeCopy"},
        };
        for (const auto& [pso, entry] : envPsos) {
            auto envPso = pm.createCompute({.compute = {"passes/environment", entry}, .debugName = "scene environment"});
            if (!envPso) return Unexpected(envPso.error());
            *pso = *envPso;
        }
        return {};
    }

    void destroyEnvironmentMaps() {
        for (ImageView& v : env.sourceMips) device.destroyImageView(v);
        for (ImageView& v : env.specularMips) device.destroyImageView(v);
        device.destroyImage(env.source);
        device.destroyImage(env.specular);
        device.destroyImage(env.brdfLut);
        device.destroyBuffer(env.sh);
        device.destroyBuffer(env.skySh);
        env = EnvironmentMaps{};
    }

    /// Mips of the prefiltered reflections: down to 4 texels (at most 8 roughness steps).
    [[nodiscard]] u32 specularMipCount() const {
        const u32 res = std::max(config.environmentResolution, 4u);
        return std::min(fullMipCount(res, res) - 2u, 8u);
    }

    /// Create the environment maps on first use. False if they could not be made.
    bool ensureEnvironmentMaps() {
        if (env.source.valid()) return true;
        const u32 res = std::max(config.environmentResolution, 4u);
        const VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        auto fail = [&](const Error& e) {
            log::error("GpuScene: environment maps: {}", e.message);
            destroyEnvironmentMaps();
            return false;
        };
        auto source = device.createImage({.dimension = ImageDimension::Cube,
                                          .format = VK_FORMAT_R16G16B16A16_SFLOAT,
                                          .width = res,
                                          .height = res,
                                          .mipLevels = 0,
                                          .usage = usage,
                                          .debugName = "environment sky capture"});
        if (!source) return fail(source.error());
        env.source = *source;
        auto specular = device.createImage({.dimension = ImageDimension::Cube,
                                            .format = VK_FORMAT_R16G16B16A16_SFLOAT,
                                            .width = res,
                                            .height = res,
                                            .mipLevels = specularMipCount(),
                                            .usage = usage,
                                            .debugName = "environment specular"});
        if (!specular) return fail(specular.error());
        env.specular = *specular;
        auto lut = device.createImage({.format = VK_FORMAT_R16G16B16A16_SFLOAT,
                                       .width = kBrdfLutSize,
                                       .height = kBrdfLutSize,
                                       .usage = usage,
                                       .debugName = "environment brdf lut"});
        if (!lut) return fail(lut.error());
        env.brdfLut = *lut;
        auto sh = device.createBuffer({9 * sizeof(glm::vec4), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemoryUsage::GpuOnly,
                                       "environment sh"});
        if (!sh) return fail(sh.error());
        env.sh = *sh;
        auto skySh = device.createBuffer({9 * sizeof(glm::vec4), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemoryUsage::GpuOnly,
                                          "environment sky sh"});
        if (!skySh) return fail(skySh.error());
        env.skySh = *skySh;
        for (auto [image, views] : {std::pair{&env.source, &env.sourceMips}, std::pair{&env.specular, &env.specularMips}}) {
            for (u32 m = 0; m < image->mipLevels; ++m) {
                auto v = device.createImageView(*image, {.baseMip = m, .mipCount = 1, .usage = ImageViewUsage::Storage});
                if (!v) return fail(v.error());
                views->push_back(*v);
            }
        }
        return true;
    }

    void destroyProbeImages() {
        ProbeImages& p = probeImages;
        for (ImageView& v : p.sourceMips) device.destroyImageView(v);
        device.destroyImage(p.capture);
        device.destroyImage(p.depth);
        device.destroyImage(p.source);
        device.destroyBuffer(p.sh);
        p = ProbeImages{};
    }

    void destroyProbeMaps(ProbeRecord& p) {
        for (ImageView& v : p.specularMips) device.destroyImageView(v);
        device.destroyImage(p.specular);
        p.specularMips.clear();
        p.specular = {};
    }

    [[nodiscard]] u32 probeResolution() const { return std::max(config.reflectionProbeResolution, 4u); }

    /// Mips of a probe's prefiltered cube: down to 4 texels (at most 8 roughness steps).
    [[nodiscard]] u32 probeMipCount() const {
        const u32 res = probeResolution();
        return std::min(fullMipCount(res, res) - 2u, 8u);
    }

    /// The images every capture shares, on first use. False if they could not be made.
    bool ensureProbeImages() {
        if (probeImages.capture.valid()) return true;
        const u32 res = probeResolution();
        auto fail = [&](const Error& e) {
            log::error("GpuScene: reflection probe images: {}", e.message);
            destroyProbeImages();
            return false;
        };
        ProbeImages& p = probeImages;
        auto capture = device.createImage({.dimension = ImageDimension::Cube,
                                           .format = kProbeFormat,
                                           .width = res,
                                           .height = res,
                                           .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                                           .debugName = "reflection probe capture"});
        if (!capture) return fail(capture.error());
        p.capture = *capture;
        auto depth = device.createImage({.dimension = ImageDimension::Cube,
                                         .format = GpuScene::kDepthFormat,
                                         .width = res,
                                         .height = res,
                                         .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                                         .debugName = "reflection probe capture depth"});
        if (!depth) return fail(depth.error());
        p.depth = *depth;
        auto source = device.createImage({.dimension = ImageDimension::Cube,
                                          .format = kProbeFormat,
                                          .width = res,
                                          .height = res,
                                          .mipLevels = 0,
                                          .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                                          .debugName = "reflection probe source"});
        if (!source) return fail(source.error());
        p.source = *source;
        for (u32 m = 0; m < p.source.mipLevels; ++m) {
            auto v = device.createImageView(p.source, {.baseMip = m, .mipCount = 1, .usage = ImageViewUsage::Storage});
            if (!v) return fail(v.error());
            p.sourceMips.push_back(*v);
        }
        auto sh = device.createBuffer({u64(std::max(1u, config.maxReflectionProbes)) * 9 * sizeof(glm::vec4),
                                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemoryUsage::GpuOnly, "reflection probe sh"});
        if (!sh) return fail(sh.error());
        p.sh = *sh;
        return true;
    }

    /// A probe's prefiltered cube, on its first capture. False if it could not be made.
    bool ensureProbeMaps(ProbeRecord& p) {
        if (p.specular.valid()) return true;
        const u32 res = probeResolution();
        auto specular = device.createImage({.dimension = ImageDimension::Cube,
                                            .format = kProbeFormat,
                                            .width = res,
                                            .height = res,
                                            .mipLevels = probeMipCount(),
                                            .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                                            .debugName = "reflection probe"});
        if (!specular) {
            log::error("GpuScene: reflection probe: {}", specular.error().message);
            return false;
        }
        p.specular = *specular;
        for (u32 m = 0; m < p.specular.mipLevels; ++m) {
            auto v = device.createImageView(p.specular, {.baseMip = m, .mipCount = 1, .usage = ImageViewUsage::Storage});
            if (!v) {
                log::error("GpuScene: reflection probe: {}", v.error().message);
                destroyProbeMaps(p);
                return false;
            }
            p.specularMips.push_back(*v);
        }
        return true;
    }

    void queueProbe(ReflectionProbeHandle h) {
        ProbeRecord* p = probePool.get(h);
        if (!p || p->queued) return;
        p->queued = true;
        probeQueue.push_back(h);
    }

    void destroyCausticImages() {
        CausticImages& c = causticImages;
        for (Image* img : {&c.depthOpaque, &c.depthFront, &c.depthBack, &c.frontNormal, &c.frontTint, &c.frontDraw,
                           &c.backNormal, &c.map, &c.volume}) {
            device.destroyImage(*img);
            *img = Image{};
        }
    }

    /// Create the caustic images and photon buffers on first use. False if they could not
    /// be made.
    bool ensureCausticResources() {
        if (causticAccumMap.valid()) return true;
        const u32 r = std::max(config.causticResolution, 1u);
        const glm::uvec3 vg = glm::max(config.causticVolumeGrid, glm::uvec3(1));
        CausticImages& c = causticImages;
        const VkImageUsageFlags depthUsage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                             VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        const VkImageUsageFlags colorUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        const VkImageUsageFlags resultUsage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        struct Spec {
            Image* image;
            VkFormat format;
            VkImageUsageFlags usage;
            const char* name;
        };
        const Spec specs[] = {
            {&c.depthOpaque, GpuScene::kDepthFormat, depthUsage, "caustic opaque depth"},
            {&c.depthFront, GpuScene::kDepthFormat, depthUsage, "caustic front depth"},
            {&c.depthBack, GpuScene::kDepthFormat, depthUsage, "caustic back depth"},
            {&c.frontNormal, kCausticNormalFormat, colorUsage, "caustic front normals"},
            {&c.frontTint, kCausticTintFormat, colorUsage, "caustic front tint"},
            {&c.frontDraw, kCausticDrawFormat, colorUsage, "caustic front draws"},
            {&c.backNormal, kCausticNormalFormat, colorUsage, "caustic back normals"},
            {&c.map, kCausticMapFormat, resultUsage, "caustic map"},
        };
        for (const Spec& sp : specs) {
            auto made = device.createImage(
                {.format = sp.format, .width = r, .height = r, .usage = sp.usage, .debugName = sp.name});
            if (!made) {
                log::error("GpuScene: caustics: {}", made.error().message);
                destroyCausticImages();
                return false;
            }
            *sp.image = *made;
        }
        auto vol = device.createImage({.dimension = ImageDimension::Tex3D,
                                       .format = kCausticMapFormat,
                                       .width = vg.x,
                                       .height = vg.y,
                                       .depth = vg.z,
                                       .usage = resultUsage,
                                       .debugName = "caustic volume"});
        if (!vol) {
            log::error("GpuScene: caustics: {}", vol.error().message);
            destroyCausticImages();
            return false;
        }
        c.volume = *vol;
        const u64 res = r;
        const glm::u64vec3 grid(vg);
        const VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        auto map = device.createBuffer({3 * res * res * sizeof(u32), usage, MemoryUsage::GpuOnly, "caustic photon sums"});
        auto volSums = device.createBuffer(
            {3 * grid.x * grid.y * grid.z * sizeof(u32), usage, MemoryUsage::GpuOnly, "caustic volume photon sums"});
        if (!map || !volSums) {
            log::error("GpuScene: caustic buffers: {}", (!map ? map.error() : volSums.error()).message);
            if (map) device.destroyBuffer(*map);
            if (volSums) device.destroyBuffer(*volSums);
            destroyCausticImages();
            return false;
        }
        causticAccumMap = *map;
        causticAccumVolume = *volSums;
        return true;
    }

    /// Make room for `count` indirect commands (all views together).
    static constexpr u64 kRoomyFrames = 240;
    Expected<void> ensureCommandCapacity(u64 count) {
        // A third more than is asked for. Far too large for a while (a place with many shadowed lights was
        // left): a smaller one.
        const u64 now = device.currentFrameValue();
        if (count <= commandCapacity) {
            if (count > commandCapacity / 2) {
                commandsRoomySince = 0;
                return {};
            }
            if (commandsRoomySince == 0) commandsRoomySince = now, commandsWanted = 0;
            commandsWanted = std::max(commandsWanted, count);
            if (now - commandsRoomySince < kRoomyFrames) return {};
            count = commandsWanted;
        }
        commandsRoomySince = 0;
        const u64 capacity = count + count / 3;
        auto cmds = device.createBuffer({capacity * sizeof(gpu::DrawCommand),
                                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                                         MemoryUsage::GpuOnly, "scene draw commands"});
        if (!cmds) return Unexpected(cmds.error());
        device.destroyBuffer(commands); // deferred: in-flight frames may still read it
        commands = *cmds;
        commandCapacity = capacity;
        return {};
    }

    /// Make room for `tasks` ClusterTasks.
    Expected<void> ensureClusterWork(u64 tasks) {
        const u64 bytes = 2 * sizeof(gpu::ClusterWork) + tasks * sizeof(gpu::ClusterTask);
        if (clusterWork.buffer != VK_NULL_HANDLE && bytes <= clusterWork.size) return {};
        auto made = device.createBuffer({std::max<u64>(bytes, clusterWork.size * 2),
                                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                                             VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                         MemoryUsage::GpuOnly, "scene cluster tasks"});
        if (!made) return Unexpected(made.error());
        if (clusterWork.buffer != VK_NULL_HANDLE) device.destroyBuffer(clusterWork); // deferred
        clusterWork = *made;
        return {};
    }

    /// Lazily create shadow map `index` of `maps` at `resolution` (a cube map with `cube`).
    const Image* shadowMap(std::vector<Image>& maps, u32 index, u32 resolution, const char* name, bool cube = false) {
        if (maps.size() <= index) maps.resize(index + 1);
        Image& img = maps[index];
        if (!img.valid()) {
            auto made = device.createImage({.dimension = cube ? ImageDimension::Cube : ImageDimension::Tex2D,
                                            .format = GpuScene::kDepthFormat,
                                            .width = resolution,
                                            .height = resolution,
                                            .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                                                     VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                                     VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                            .debugName = name});
            if (!made) {
                log::error("GpuScene: shadow map: {}", made.error().message);
                return nullptr;
            }
            img = *made;
        }
        return &img;
    }

    /// Create the froxel images on first use. False if they could not be made.
    bool ensureFogImages() {
        if (fogIntegrated.valid()) return true;
        const glm::uvec3 grid = glm::max(config.fogGrid, glm::uvec3(1));
        const char* names[] = {"fog scatter 0", "fog scatter 1", "fog integrated"};
        Image* targets[] = {&fogScatter[0], &fogScatter[1], &fogIntegrated};
        for (u32 i = 0; i < 3; ++i) {
            auto made = device.createImage({.dimension = ImageDimension::Tex3D,
                                            .format = VK_FORMAT_R16G16B16A16_SFLOAT,
                                            .width = grid.x,
                                            .height = grid.y,
                                            .depth = grid.z,
                                            .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                                            .debugName = names[i]});
            if (!made) {
                log::error("GpuScene: fog froxels: {}", made.error().message);
                for (Image& img : fogScatter) device.destroyImage(img);
                fogScatter[0] = fogScatter[1] = Image{};
                return false;
            }
            *targets[i] = *made;
        }
        fogHistoryValid = false;
        return true;
    }

    /// The wind maps, on first use. Without them every vertex computes the wind.
    bool ensureWindMaps() {
        for (Image& img : windMap) {
            if (img.valid()) continue;
            auto made = device.createImage({.format = VK_FORMAT_R16G16B16A16_SFLOAT,
                                            .width = kWindMapSize,
                                            .height = kWindMapSize,
                                            .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                                            .debugName = "wind map"});
            if (!made) {
                log::error("GpuScene: wind map: {}", made.error().message);
                return false;
            }
            img = *made;
        }
        return true;
    }

    /// The columns' slice counts, on first use. Without them all fog is computed.
    /// Levels of the occlusion pyramid: 4 x 4 pixels, then halves up to one texel. Calls
    /// `each(level, size, offset)`; returns the floats they take.
    template <class Each>
    static u64 occlusionLevels(glm::uvec2 depthSize, Each&& each) {
        glm::uvec2 size = (depthSize + 3u) / 4u;
        u64 offset = 0;
        for (u32 level = 0;; ++level) {
            each(level, size, static_cast<u32>(offset));
            offset += u64(size.x) * size.y;
            if (size.x <= 1 && size.y <= 1) return offset;
            size = (size + 1u) / 2u;
        }
    }

    bool ensureOcclusionPyramid(glm::uvec2 size) {
        if (occlusionPyramid.valid() && occlusionSize == size) return true;
        const u64 floats = occlusionLevels(size, [](u32, glm::uvec2, u32) {});
        auto made = device.createBuffer({floats * sizeof(f32), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemoryUsage::GpuOnly,
                                         "occlusion pyramid"});
        occlusionValid = false;
        if (!made) {
            log::error("GpuScene: occlusion pyramid: {}", made.error().message);
            return false;
        }
        if (occlusionPyramid.valid()) device.destroyBuffer(occlusionPyramid);
        occlusionPyramid = *made;
        occlusionSize = size;
        return true;
    }

    bool ensureFogColumns() {
        const glm::uvec3 grid = glm::max(config.fogGrid, glm::uvec3(1));
        for (Buffer& b : fogColumns) {
            if (b.valid()) continue;
            auto made = device.createBuffer({(u64(grid.x) * grid.y + u64((grid.x + 7) / 8) * ((grid.y + 7) / 8)) * sizeof(u32), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                             MemoryUsage::GpuOnly, "fog columns"});
            if (!made) {
                log::error("GpuScene: fog columns: {}", made.error().message);
                return false;
            }
            b = *made;
        }
        return true;
    }

    /// Where FrameBuffers::readback holds the global illumination's counts.
    [[nodiscard]] u64 giCountsOffset() const { return u64(maxViews()) * gpu::kCountStride * sizeof(u32); }

    [[nodiscard]] glm::uvec3 fogLightGridSize() const { return glm::max((config.fogGrid + 1u) / 2u, glm::uvec3(1)); }

    /// The grid of the probe grids' light in the fog, on first use. Without it the fog is lit
    /// by the plain ambient light.
    bool ensureFogLightGrid() {
        if (fogLightGrid.valid()) return true;
        const glm::uvec3 grid = fogLightGridSize();
        auto made = device.createImage({.dimension = ImageDimension::Tex3D,
                                        .format = VK_FORMAT_R16G16B16A16_SFLOAT,
                                        .width = grid.x,
                                        .height = grid.y,
                                        .depth = grid.z,
                                        .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                                        .debugName = "fog light grid"});
        if (!made) {
            log::error("GpuScene: fog light grid: {}", made.error().message);
            return false;
        }
        fogLightGrid = *made;
        return true;
    }

    /// Recompute where each bucket starts inside a view's command region.
    void updateBucketLayout() {
        if (bucketDrawsVersion == drawsVersion && bucketMaterialsVersion == materialsVersion) return;
        std::array<u32, GpuScene::kBucketCount> sizes{};
        blendedTransmission = false;
        subsurfaceDraws = 0;
        hairDraws = 0;
        strandDraws = 0;
        windDraws = 0;
        bucketClusters = {};
        clusteredDraws = 0;
        for (usize i = 0; i < draws.size(); ++i) {
            const gpu::Draw& d = draws[i];
            const u32 mi = d.material & gpu::kDrawMaterialMask;
            const gpu::Material& m = gpuMaterials[mi < gpuMaterials.size() ? mi : defaultMaterialIndex];
            // Same rule as passes/cull.slang.
            const u32 base = (m.flags & gpu::kMaterialTransmissive) ? 6u : m.alphaMode * 2;
            const u32 bucket = base + ((m.flags & gpu::kMaterialDoubleSided) ? 1u : 0u);
            ++sizes[bucket];
            if (d.clusters != 0 && bucket < 4) {
                const InstanceRecord* inst = instances.get(drawOwners[i]);
                const MeshRecord* mesh = inst ? meshes.get(inst->mesh) : nullptr;
                if (mesh) bucketClusters[bucket] += mesh->clusterCount;
                ++clusteredDraws;
            }
            if (m.alphaMode == static_cast<u32>(AlphaMode::Blend) && m.transmission > 0.f) blendedTransmission = true;
            if (m.flags & gpu::kMaterialSubsurface) ++subsurfaceDraws;
            if (m.flags & gpu::kMaterialHair) ++hairDraws;
            if (d.strandRootWidth > 0.f) ++strandDraws;
            if (m.windBend > 0.f || m.windFlutter > 0.f || m.windRipples > 0.f) ++windDraws;
        }
        u32 offset = 0;
        for (u32 b = 0; b < GpuScene::kBucketCount; ++b) {
            bucketOffset[b] = offset;
            offset += sizes[b];
        }
        bucketOffset[8] = bucketOffset[9] = offset;
        bucketDrawsVersion = drawsVersion;
        bucketMaterialsVersion = materialsVersion;
    }

    /// Usage of the vertex and index buffers: acceleration structures build from them.
    [[nodiscard]] VkBufferUsageFlags geometryUsage(bool isVertex) const {
        return VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
               (isVertex ? 0u : VkBufferUsageFlags(VK_BUFFER_USAGE_INDEX_BUFFER_BIT)) |
               (device.info().rayQuery
                    ? VkBufferUsageFlags(VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR)
                    : 0u);
    }

    Expected<void> createGeometryBuffers() {
        auto made = vertexBuffer.create({sizeof(Vertex), geometryUsage(true), "scene vertices", config.initialVertexCapacity, config.sparseGeometry});
        if (made) made = indexBuffer.create({sizeof(u32), geometryUsage(false), "scene indices", config.initialIndexCapacity, config.sparseGeometry});
        return made;
    }

    Expected<u64> allocateRange(bool isVertex, u64 count) {
        GeometryBuffer& buffer = isVertex ? vertexBuffer : indexBuffer;
        // What finished frames gave back comes first. Those in flight are not waited for: an
        // application that streams meshes would wait for the GPU every frame.
        processPendingFrees();
        auto range = buffer.allocate(count);
        if (isVertex) followVertices();
        return range;
    }

    /// The vertex buffer may have been replaced.
    void followVertices() {
        if (vertexMoves == vertexBuffer.moves()) return;
        vertexMoves = vertexBuffer.moves();
        // A skinning pass already recorded this frame writes the retired buffer:
        // pose every skinned instance again into the new one.
        for (InstanceHandle h : skinnedInstances) {
            if (InstanceRecord* inst = instances.get(h)) inst->skinFrames = 2;
        }
        shadowCache.invalidate();
    }

    /// Free geometry ranges whose last possible reader has finished.
    void processPendingFrees() {
        if (pendingFrees.empty()) return;
        const u64 done = device.completedFrameValue();
        std::erase_if(pendingFrees, [&](const PendingRangeFree& p) {
            if (p.frameValue > done) return false;
            (p.vertices ? vertexBuffer : indexBuffer).release(p.offset, p.size);
            return true;
        });
    }

    // -- Mesh clusters ------------------------------------------------------------

    /// Whether level 0 is all `indexCount` indices of the mesh in another order, in one piece at the front.
    static bool replacesIndices(const MeshClusters& clusters, u64 indexCount) {
        if (clusters.levels.empty() || clusters.levels[0].firstCluster != 0 || clusters.levels[0].clusterCount > clusters.clusters.size()) return false;
        u64 next = 0;
        for (const MeshCluster& c : std::span(clusters.clusters).first(clusters.levels[0].clusterCount)) {
            if (c.firstIndex != next) return false;
            next += c.indexCount;
        }
        return next == indexCount && next <= clusters.indices.size();
    }

    /// Give back the indices of a mesh.
    void freeIndices(const MeshRecord& rec) {
        const u64 value = device.currentFrameValue();
        if (rec.clusterIndices == 0 || rec.firstClusterIndex != rec.firstIndex) pendingFrees.push_back({value, false, rec.firstIndex, rec.indexCount});
        if (rec.clusterIndices) pendingFrees.push_back({value, false, rec.firstClusterIndex, rec.clusterIndices});
    }

    /// Upload the clusters of a mesh. It is drawn by them from the next frame on, and keeps its triangles
    /// only in their order. `uploaded`: createMesh put clusters.indices at firstIndex.
    Expected<void> attachClusters(MeshHandle handle, const MeshClusters& clusters, bool uploaded = false) {
        MeshRecord* rec = meshes.get(handle);
        if (!rec || clusters.empty()) return {};
        const bool replaces = uploaded || replacesIndices(clusters, rec->indexCount);
        // Each kind begins in a slot of its own.
        static_assert(sizeof(MeshCluster) == sizeof(Vertex) && sizeof(gpu::ClusterHeader) == sizeof(Vertex));
        constexpr u64 kSlot = sizeof(Vertex);
        const u64 firstCluster = 1 + (std::span(clusters.levels).size_bytes() + kSlot - 1) / kSlot;
        const u64 firstGroup = firstCluster + clusters.clusters.size();
        const u64 slots = firstGroup + (std::span(clusters.groups).size_bytes() + kSlot - 1) / kSlot;
        auto slot = allocateRange(true, slots);
        if (!slot) return Unexpected(slot.error());
        auto index = uploaded ? Expected<u64>(rec->firstIndex) : allocateRange(false, clusters.indices.size());
        if (!index) {
            vertexBuffer.release(*slot, slots);
            return Unexpected(index.error());
        }
        gpu::ClusterHeader header{};
        header.levels = static_cast<u32>(clusters.levels.size());
        header.firstCluster = static_cast<u32>(firstCluster);
        header.firstGroup = static_cast<u32>(firstGroup);
        header.sphere = glm::vec4(glm::vec3(rec->sphere), 0.f);
        for (const MeshClusterGroup& g : clusters.groups) {
            if (&g - clusters.groups.data() < 2) continue; // the original triangles, and none
            header.sphere.w = std::max(header.sphere.w, glm::distance(glm::vec3(header.sphere), g.center) + g.radius);
        }
        std::vector<MeshCluster> list = clusters.clusters;
        // From the mesh's first index on; may wrap around, and the sum in the shader back.
        if (!replaces) for (MeshCluster& c : list) c.firstIndex += static_cast<u32>(*index) - static_cast<u32>(rec->firstIndex);
        std::vector<u8> packed(slots * kSlot);
        std::memcpy(packed.data(), &header, sizeof(header));
        std::memcpy(packed.data() + kSlot, clusters.levels.data(), std::span(clusters.levels).size_bytes());
        std::memcpy(packed.data() + firstCluster * kSlot, list.data(), std::span(list).size_bytes());
        std::memcpy(packed.data() + firstGroup * kSlot, clusters.groups.data(), std::span(clusters.groups).size_bytes());
        auto up = device.uploadBuffer(vertexBuffer.buffer(), packed.data(), packed.size(), *slot * kSlot);
        if (up && !uploaded) up = device.uploadBuffer(indexBuffer.buffer(), clusters.indices.data(), clusters.indices.size() * sizeof(u32), *index * sizeof(u32));
        if (!up) {
            vertexBuffer.release(*slot, slots);
            if (!uploaded) indexBuffer.release(*index, clusters.indices.size());
            return Unexpected(up.error());
        }
        rec->firstClusterSlot = *slot;
        rec->clusterSlots = slots;
        rec->clusterCount = static_cast<u32>(clusters.clusters.size());
        if (replaces && !uploaded) {
            freeIndices(*rec);
            rec->firstIndex = *index;
        }
        rec->firstClusterIndex = *index;
        rec->clusterIndices = clusters.indices.size();
        return {};
    }

    /// Take the meshes that the background thread has split. Before the draws are uploaded.
    void takeClusters() {
        const std::vector<ClusterBuilder::Job> done = clusterBuilder.takeDone(rayScene ? config.rayTrianglesPerFrame : ~u64{0}); // see RayScene: built again
        std::vector<MeshHandle> split;
        for (const ClusterBuilder::Job& job : done) {
            const auto r = attachClusters(job.mesh, job.clusters);
            if (!r) log::warn("GpuScene: a mesh stays without clusters: {}", r.error().message);
            else if (meshes.get(job.mesh) && !job.clusters.empty()) split.push_back(job.mesh);
        }
        if (split.empty()) return;
        for (usize i = 0; i < draws.size(); ++i) {
            const InstanceRecord* inst = instances.get(drawOwners[i]);
            if (!inst || std::ranges::find(split, inst->mesh) == split.end()) continue;
            const MeshRecord& mesh = *meshes.get(inst->mesh);
            draws[i].clusters = clustersOf(*inst, mesh);
            draws[i].firstIndex = static_cast<u32>(mesh.firstIndex);
        }
        ++drawsVersion;
    }

    /// gpu::Draw::clusters.
    [[nodiscard]] static u32 clustersOf(const InstanceRecord& inst, const MeshRecord& mesh) {
        return mesh.clusterSlots > 0 && !inst.deformed() ? static_cast<u32>(mesh.firstClusterSlot + 1) : 0;
    }

    // -- Draw records -------------------------------------------------------------

    void writeDraw(gpu::Draw& d, const InstanceRecord& inst, const MeshRecord& mesh) {
        const glm::mat4& m = inst.transform;
        for (int r = 0; r < 3; ++r) d.model[r] = glm::vec4(m[0][r], m[1][r], m[2][r], m[3][r]);
        const glm::mat4& pm = inst.prevTransform;
        for (int r = 0; r < 3; ++r) d.prevModel[r] = glm::vec4(pm[0][r], pm[1][r], pm[2][r], pm[3][r]);
        const glm::mat3 n = glm::transpose(glm::inverse(glm::mat3(m)));
        for (int r = 0; r < 3; ++r) d.normalMatrix[r] = glm::vec4(n[0][r], n[1][r], n[2][r], 0.f);
        d.boundsSphere = inst.deformed() ? inst.skinnedSphere : mesh.sphere;
        d.baseVertex = static_cast<u32>(inst.deformed() ? inst.skinnedVertex : mesh.firstVertex);
        d.prevBaseVertex = static_cast<u32>(inst.deformed() ? inst.skinnedVertex + mesh.vertexCount : mesh.firstVertex);
        d.firstIndex = static_cast<u32>(mesh.firstIndex);
        d.indexCount = static_cast<u32>(mesh.indexCount);
        d.strandRootWidth = mesh.strandRootWidth;
        d.strandTipWidth = mesh.strandTipWidth;
        d.clusters = clustersOf(inst, mesh);
        const Material* mat = materials.get(inst.material);
        const u32 material = mat ? inst.material.index : defaultMaterialIndex;
        d.material = material | (inst.castShadows ? 0u : gpu::kDrawNoShadow) |
                     (inst.visibleToCamera ? 0u : gpu::kDrawNoCamera) |
                     (inst.mover || materialMoves(material) ? gpu::kDrawMoving : 0u);
    }

    // -- Shadow casters (ShadowCache) ------------------------------------------------

    /// Same rule as passes/cull.slang.
    static bool drawCastsShadows(const gpu::Draw& d, const gpu::Material& m) {
        return (d.material & gpu::kDrawNoShadow) == 0 && m.alphaMode != static_cast<u32>(AlphaMode::Blend) &&
               (m.flags & gpu::kMaterialTransmissive) == 0;
    }
    static bool swaysInWind(const gpu::Material& m) { return m.windBend > 0.f || m.windFlutter > 0.f; }

    /// The material's surfaces move without anyone changing them.
    [[nodiscard]] bool materialMoves(u32 index) const {
        if (index >= gpuMaterials.size()) return false;
        const gpu::Material& m = gpuMaterials[index];
        return swaysInWind(m) || (m.flags & gpu::kMaterialOcean) != 0 ||
               (index < materialExternal.size() && materialExternal[index] != 0);
    }

    /// World-space bounds, widened as passes/cull.slang does (iroha.scene windBound).
    static Sphere casterBounds(const gpu::Draw& d, const gpu::Material& m) {
        f32 radius = d.boundsSphere.w + m.displacementBound;
        if (swaysInWind(m)) {
            const f32 top = d.boundsSphere.y + d.boundsSphere.w;
            const f32 height = m.windHeight > 0.f ? m.windHeight : std::max(top, 1e-3f);
            const f32 lean = m.windBend * 3.f * 2.f * 1.7f * 1.25f * 1.25f * height;
            radius += std::min(lean, std::max(top, 0.f) * 1.25f) + m.windFlutter * 3.f * 3.f;
        }
        const glm::vec4 c(glm::vec3(d.boundsSphere), 1.f);
        f32 scale2 = 0.f;
        for (int k = 0; k < 3; ++k) {
            const glm::vec3 axis(d.model[0][k], d.model[1][k], d.model[2][k]);
            scale2 = std::max(scale2, glm::dot(axis, axis));
        }
        return Sphere(glm::dot(d.model[0], c), glm::dot(d.model[1], c), glm::dot(d.model[2], c), radius * std::sqrt(scale2));
    }

    [[nodiscard]] const gpu::Material& drawMaterial(const gpu::Draw& d) const {
        const u32 index = d.material & gpu::kDrawMaterialMask;
        return gpuMaterials[index < gpuMaterials.size() ? index : defaultMaterialIndex];
    }

    /// The shape of draw `d` under material `m` appears in, or leaves, the shadow maps.
    void casterChanged(const gpu::Draw& d, const gpu::Material& m) {
        if (!drawCastsShadows(d, m)) return;
        shadowCache.casterChanged(casterBounds(d, m), (d.material & gpu::kDrawMoving) == 0);
        animatedCastersChanged = true;
    }
    void casterChanged(const gpu::Draw& d) { casterChanged(d, drawMaterial(d)); }

    /// Whether the two draw the same shape (last frame's transform and vertices aside).
    static bool sameShape(const gpu::Draw& a, const gpu::Draw& b) {
        return a.model[0] == b.model[0] && a.model[1] == b.model[1] && a.model[2] == b.model[2] &&
               a.boundsSphere == b.boundsSphere && a.baseVertex == b.baseVertex && a.firstIndex == b.firstIndex &&
               a.indexCount == b.indexCount && ((a.material ^ b.material) & ~gpu::kDrawMoving) == 0 && a.strandRootWidth == b.strandRootWidth &&
               a.strandTipWidth == b.strandTipWidth;
    }
    /// Whether the two give the shadow passes the same shape.
    static bool sameShape(const gpu::Material& a, const gpu::Material& b) {
        constexpr u32 kFlags = gpu::kMaterialTransmissive | gpu::kMaterialOcean | gpu::kMaterialWindWhole;
        return (a.flags & kFlags) == (b.flags & kFlags) && a.alphaMode == b.alphaMode && a.alphaCutoff == b.alphaCutoff &&
               a.baseColorFactor.a == b.baseColorFactor.a && a.baseColorTexture == b.baseColorTexture &&
               a.displacementTexture == b.displacementTexture && a.displacementScale == b.displacementScale &&
               a.displacementBound == b.displacementBound && a.windBend == b.windBend && a.windFlutter == b.windFlutter &&
               a.windFrequency == b.windFrequency && a.windHeight == b.windHeight && a.windGroup == b.windGroup;
    }

    /// Tell the shadow cache which casters move without anyone changing them.
    void gatherAnimatedCasters() {
        if (!animatedCastersChanged) return;
        animatedCastersChanged = false;
        std::vector<Sphere> vegetation, displaced;
        for (const gpu::Draw& d : draws) {
            const gpu::Material& m = drawMaterial(d);
            const u32 index = d.material & gpu::kDrawMaterialMask;
            const bool written = (m.flags & gpu::kMaterialOcean) != 0 ||
                                 (index < materialExternal.size() && materialExternal[index] != 0);
            if ((!written && !swaysInWind(m)) || !drawCastsShadows(d, m)) continue;
            (written ? displaced : vegetation).push_back(casterBounds(d, m));
        }
        shadowCache.setAnimated(vegetation, displaced);
    }

    /// The shape or place of a drawn instance changes this frame. One that keeps changing
    /// becomes a mover; a single change (a wall is built, a chair pushed) does not make one.
    void noteShapeChange(InstanceHandle h, InstanceRecord& inst) {
        constexpr u64 kSoon = 30;
        const u64 now = device.currentFrameValue();
        if (inst.shapeFrame == now) return;
        inst.shapeChanges = inst.shapeFrame != 0 && now - inst.shapeFrame <= kSoon ? inst.shapeChanges + 1 : 1;
        inst.shapeFrame = now;
        if (inst.mover || inst.shapeChanges < 3) return;
        inst.mover = true;
        movers.push_back(h);
    }

    /// Movers that have not changed for a while rest again. Before the draws are uploaded.
    void settleMovers() {
        constexpr u64 kRest = 120;
        const u64 now = device.currentFrameValue();
        std::erase_if(movers, [&](InstanceHandle h) {
            InstanceRecord* inst = instances.get(h);
            if (!inst) return true;
            if (now - inst->shapeFrame <= kRest) return false;
            inst->mover = false;
            inst->shapeChanges = 0;
            if (inst->drawSlot != 0xFFFFFFFFu) {
                gpu::Draw& d = draws[inst->drawSlot];
                const gpu::Material& m = drawMaterial(d);
                if (!materialMoves(d.material & gpu::kDrawMaterialMask)) {
                    d.material &= ~gpu::kDrawMoving;
                    ++drawsVersion;
                    if (drawCastsShadows(d, m)) shadowCache.casterSettled(casterBounds(d, m));
                }
            }
            return true;
        });
    }

    static u64 lightKey(LightHandle h) { return ((u64(h.generation) << 32) | u64(h.index)) + 1; }

    void addDraw(InstanceHandle h, InstanceRecord& inst) {
        const MeshRecord* mesh = meshes.get(inst.mesh);
        if (!mesh || !inst.visible || inst.drawSlot != 0xFFFFFFFFu) return;
        inst.drawSlot = static_cast<u32>(draws.size());
        draws.emplace_back();
        drawOwners.push_back(h);
        writeDraw(draws.back(), inst, *mesh);
        casterChanged(draws.back());
        ++drawsVersion;
    }

    void removeDraw(InstanceRecord& inst) {
        if (inst.drawSlot == 0xFFFFFFFFu) return;
        const u32 slot = inst.drawSlot;
        const u32 last = static_cast<u32>(draws.size() - 1);
        casterChanged(draws[slot]);
        if (slot != last) {
            draws[slot] = draws[last];
            drawOwners[slot] = drawOwners[last];
            if (InstanceRecord* moved = instances.get(drawOwners[slot])) moved->drawSlot = slot;
        }
        draws.pop_back();
        drawOwners.pop_back();
        inst.drawSlot = 0xFFFFFFFFu;
        ++drawsVersion;
    }

    /// `posed`: the vertices change too.
    void refreshDraw(InstanceRecord& inst, bool posed = false) {
        if (inst.drawSlot == 0xFFFFFFFFu) return;
        if (const MeshRecord* mesh = meshes.get(inst.mesh)) {
            gpu::Draw& d = draws[inst.drawSlot];
            const gpu::Draw before = d;
            writeDraw(d, inst, *mesh);
            ++drawsVersion;
            if (posed || !sameShape(before, d)) {
                noteShapeChange(drawOwners[inst.drawSlot], inst);
                if (inst.mover) d.material |= gpu::kDrawMoving;
                casterChanged(before);
                casterChanged(d);
            }
        }
    }

    // -- Skinning ---------------------------------------------------------------------

    /// Object-space bounds of a skinned or morphed instance. Morphing moves a vertex by at
    /// most the sum of |weight| x the target's largest offset, which widens every bind-space
    /// sphere; each joint's widened sphere is then moved by its joint matrix. A blended
    /// vertex lies in the convex hull of its joints' moved spheres, so their union bounds it.
    static Sphere skinnedBounds(const MeshRecord& mesh, const std::vector<glm::mat4>& pose,
                                const std::vector<f32>& weights) {
        f32 grow = 0.f;
        for (usize t = 0; t < mesh.morphTargets.size() && t < weights.size(); ++t) {
            grow += std::abs(weights[t]) * mesh.morphTargets[t].maxOffset;
        }
        if (mesh.jointCount == 0) return Sphere(glm::vec3(mesh.sphere), mesh.sphere.w + grow);
        std::vector<Sphere> moved;
        moved.reserve(mesh.jointSpheres.size() + 1);
        for (usize j = 0; j < mesh.jointSpheres.size() && j < pose.size(); ++j) {
            const Sphere& b = mesh.jointSpheres[j];
            if (b.w < 0.f) continue;
            const glm::vec3 c(pose[j] * glm::vec4(glm::vec3(b), 1.f));
            moved.emplace_back(c, (b.w + grow) * maxScale(pose[j]));
        }
        if (mesh.unweightedSphere.w >= 0.f) moved.emplace_back(glm::vec3(mesh.unweightedSphere), mesh.unweightedSphere.w + grow);
        if (moved.empty()) return Sphere(glm::vec3(mesh.sphere), mesh.sphere.w + grow);
        Aabb box;
        for (const Sphere& m : moved) {
            box.expand(glm::vec3(m) - glm::vec3(m.w));
            box.expand(glm::vec3(m) + glm::vec3(m.w));
        }
        const glm::vec3 center = box.center();
        f32 radius = 0.f;
        for (const Sphere& m : moved) radius = std::max(radius, glm::distance(center, glm::vec3(m)) + m.w);
        return Sphere(center, radius);
    }

    static void keepOwn(InstanceRecord& inst) {
        for (usize v = 0; v < inst.own.size(); ++v) inst.ownBefore[v] = inst.own[v].position;
    }

    static Sphere boundsOf(const std::vector<Vertex>& vertices) {
        Aabb box;
        for (const Vertex& v : vertices) box.expand(v.position);
        const glm::vec3 center = box.center();
        f32 r2 = 0.f;
        for (const Vertex& v : vertices) r2 = std::max(r2, glm::dot(v.position - center, v.position - center));
        return Sphere(center, std::sqrt(r2));
    }

    /// Before a pose or weight change: what was drawn last frame becomes the previous
    /// state (velocity), once per frame.
    void beginDeform(InstanceRecord& inst) {
        if (inst.posed) return;
        inst.prevPose = inst.pose;
        inst.prevWeights = inst.weights;
        keepOwn(inst);
        inst.posed = true;
    }

    /// After it: skin on the next two frames and update the bounds.
    void endDeform(InstanceRecord& inst) {
        if (!inst.drawnPose) {
            // No motion from a state never shown.
            inst.prevPose = inst.pose;
            inst.prevWeights = inst.weights;
            keepOwn(inst);
        }
        inst.skinFrames = 2;
        if (!inst.own.empty()) inst.skinnedSphere = boundsOf(inst.own);
        else if (const MeshRecord* mesh = meshes.get(inst.mesh)) inst.skinnedSphere = skinnedBounds(*mesh, inst.pose, inst.weights);
        refreshDraw(inst, true);
    }

    // -- Materials ------------------------------------------------------------------

    u32 defaultMaterialIndex = 0;
    std::vector<gpu::Material> gpuMaterials;

    u32 resolveTexture(const TextureBinding& b) const {
        const TextureRecord* t = textures.get(b.texture);
        if (!t || t->image.sampledIndex == kInvalidBindlessIndex) return gpu::kNoTexture;
        return packTexture(t->image.sampledIndex, b.sampler);
    }

    /// `unused`: a new material, on no draw yet.
    void writeMaterial(u32 index, const Material& m, bool unused = false) {
        if (gpuMaterials.size() <= index) gpuMaterials.resize(index + 1);
        gpu::Material& g = gpuMaterials[index];
        const gpu::Material before = g;
        g.baseColorFactor = m.baseColorFactor;
        g.emissive = m.emissiveFactor * m.emissiveStrength;
        g.alphaCutoff = m.alphaCutoff;
        g.metallic = m.metallicFactor;
        g.roughness = m.roughnessFactor;
        g.normalScale = m.normalScale;
        g.occlusionStrength = m.occlusionStrength;
        g.baseColorTexture = resolveTexture(m.baseColorTexture);
        g.metallicRoughnessTexture = resolveTexture(m.metallicRoughnessTexture);
        g.normalTexture = resolveTexture(m.normalTexture);
        g.occlusionTexture = resolveTexture(m.occlusionTexture);
        g.emissiveTexture = resolveTexture(m.emissiveTexture);
        g.alphaMode = static_cast<u32>(m.alphaMode);
        const f32 transmission = std::clamp(m.transmissionFactor, 0.f, 1.f);
        const bool transmissive = transmission > 0.f && m.alphaMode != AlphaMode::Blend && !m.unlit;
        g.flags = (m.doubleSided ? gpu::kMaterialDoubleSided : 0u) | (m.unlit ? gpu::kMaterialUnlit : 0u) |
                  (transmissive ? gpu::kMaterialTransmissive : 0u) | (m.oceanSurface ? gpu::kMaterialOcean : 0u) |
                  (m.windWhole ? gpu::kMaterialWindWhole : 0u);
        g.transmissionTexture = resolveTexture(m.transmissionTexture);
        g.ior = std::max(m.ior, 1.f);
        g.transmission = transmission;
        g.thickness = std::max(m.thicknessFactor, 0.f);
        g.attenuationDistance = std::max(m.attenuationDistance, 0.f);
        g.attenuationColor = glm::clamp(m.attenuationColor, 0.f, 1.f);
        g.thicknessTexture = resolveTexture(m.thicknessTexture);
        g.dispersion = std::max(m.dispersion, 0.f);
        g.displacementTexture = resolveTexture(m.displacementTexture);
        g.displacementScale = m.displacementScale;
        g.displacementBound = g.displacementTexture != gpu::kNoTexture || m.oceanSurface
                                  ? std::max(m.displacementBound, 0.f)
                                  : 0.f;
        g.subsurface = std::clamp(m.subsurface, 0.f, 1.f);
        g.subsurfaceRadius = glm::max(m.subsurfaceRadius, glm::vec3(1e-6f));
        if (g.subsurface > 0.f && !transmissive && m.alphaMode != AlphaMode::Blend && !m.unlit && !m.oceanSurface) {
            g.flags |= gpu::kMaterialSubsurface;
        }
        g.diffuseTransmission = std::clamp(m.diffuseTransmission, 0.f, 1.f);
        g.diffuseTransmissionColor = glm::clamp(m.diffuseTransmissionColor, 0.f, 1.f);
        g.diffuseTransmissionTexture = resolveTexture(m.diffuseTransmissionTexture);
        g.diffuseTransmissionColorTexture = resolveTexture(m.diffuseTransmissionColorTexture);
        g.sheenColor = glm::clamp(m.sheenColor, 0.f, 1.f);
        g.sheenRoughness = std::clamp(m.sheenRoughness, 0.f, 1.f);
        g.sheenColorTexture = resolveTexture(m.sheenColorTexture);
        g.sheenRoughnessTexture = resolveTexture(m.sheenRoughnessTexture);
        g.anisotropyStrength = std::clamp(m.anisotropyStrength, 0.f, 1.f);
        g.anisotropyRotation = m.anisotropyRotation;
        g.anisotropyTexture = resolveTexture(m.anisotropyTexture);
        g.clearcoat = std::clamp(m.clearcoat, 0.f, 1.f);
        g.clearcoatRoughness = std::clamp(m.clearcoatRoughness, 0.f, 1.f);
        g.clearcoatTexture = resolveTexture(m.clearcoatTexture);
        g.clearcoatRoughnessTexture = resolveTexture(m.clearcoatRoughnessTexture);
        g.clearcoatNormalTexture = resolveTexture(m.clearcoatNormalTexture);
        g.clearcoatNormalScale = m.clearcoatNormalScale;
        g.windBend = std::max(m.windBend, 0.f);
        g.windFlutter = std::max(m.windFlutter, 0.f);
        g.windFrequency = std::max(m.windFrequency, 0.f);
        g.windHeight = std::max(m.windHeight, 0.f);
        g.windGroup = m.windGroup;
        g.windRipples = std::max(m.windRipples, 0.f);
        if (m.hair && !m.unlit && !m.oceanSurface) {
            g.flags |= gpu::kMaterialHair;
            g.flags &= ~gpu::kMaterialSubsurface;
        }
        g.hairShift = m.hairShift;
        g.hairScatter = std::clamp(m.hairScatter, 0.f, 1.f);
        g.hairSpecular = std::max(m.hairSpecular, 0.f);
        g.customShader = m.customShader;
        for (u32 k = 0; k < 4; ++k) g.customTextures[k] = resolveTexture(m.customTextures[k]);
        g.customParams[0] = m.customParams[0];
        g.customParams[1] = m.customParams[1];
        g.flowTexture = resolveTexture(m.flowTexture);
        ++materialsVersion;

        auto external = [&](const TextureBinding& b) {
            const TextureRecord* t = textures.get(b.texture);
            return t && t->external;
        };
        const bool written = external(m.displacementTexture) || (m.alphaMode == AlphaMode::Mask && external(m.baseColorTexture));
        if (materialExternal.size() <= index) materialExternal.resize(index + 1, 0);
        const bool wasWritten = materialExternal[index] != 0;
        materialExternal[index] = written ? 1 : 0;
        if (!unused && (written != wasWritten || !sameShape(before, g))) {
            const bool moves = materialMoves(index);
            for (usize i = 0; i < draws.size(); ++i) {
                gpu::Draw& d = draws[i];
                if ((d.material & gpu::kDrawMaterialMask) != index) continue;
                casterChanged(d, before);
                const InstanceRecord* owner = instances.get(drawOwners[i]);
                d.material &= ~gpu::kDrawMoving;
                if (moves || (owner && owner->mover)) d.material |= gpu::kDrawMoving;
                casterChanged(d, g);
            }
            ++drawsVersion;
        }
    }
};

// -- GpuScene ---------------------------------------------------------------------------

GpuScene::GpuScene(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

GpuScene::~GpuScene() = default;

Expected<std::unique_ptr<GpuScene>> GpuScene::create(Renderer& renderer, const GpuSceneConfig& config) {
    auto impl = std::make_unique<Impl>(renderer, config);
    if (auto r = impl->init(); !r) return Unexpected(r.error());
    std::unique_ptr<GpuScene> scene(new GpuScene(std::move(impl)));

    Material def;
    def.name = "default";
    auto m = scene->createMaterial(def);
    if (!m) return Unexpected(m.error());
    scene->defaultMaterial_ = *m;
    scene->impl_->defaultMaterialIndex = m->index;
    return scene;
}

// -- Meshes -------------------------------------------------------------------------------

Expected<MeshHandle> GpuScene::createGridMesh(glm::uvec2 vertices, glm::vec2 size, glm::vec2 uvMin, glm::vec2 uvMax,
                                              std::string_view name) {
    if (vertices.x < 2 || vertices.y < 2)
        return makeError(ErrorCode::InvalidArgument, "createGridMesh('{}'): need at least 2 x 2 vertices", name);
    std::vector<Vertex> verts;
    verts.reserve(static_cast<usize>(vertices.x) * vertices.y);
    for (u32 j = 0; j < vertices.y; ++j) {
        for (u32 i = 0; i < vertices.x; ++i) {
            const glm::vec2 t(static_cast<f32>(i) / static_cast<f32>(vertices.x - 1),
                              static_cast<f32>(j) / static_cast<f32>(vertices.y - 1));
            Vertex v;
            v.position = glm::vec3((t.x - 0.5f) * size.x, 0.f, (t.y - 0.5f) * size.y);
            v.normal = glm::vec3(0.f, 1.f, 0.f);
            v.tangent = glm::vec4(1.f, 0.f, 0.f, 1.f);
            v.uv = uvMin + t * (uvMax - uvMin);
            verts.push_back(v);
        }
    }
    std::vector<u32> indices;
    indices.reserve(static_cast<usize>(vertices.x - 1) * (vertices.y - 1) * 6);
    for (u32 j = 0; j + 1 < vertices.y; ++j) {
        for (u32 i = 0; i + 1 < vertices.x; ++i) {
            const u32 a = j * vertices.x + i; // (i, j)
            const u32 b = a + vertices.x;     // (i, j + 1): +Z
            const u32 c = a + 1;              // (i + 1, j): +X
            const u32 d = b + 1;
            // Counter-clockwise seen from +Y.
            indices.insert(indices.end(), {a, b, c, c, b, d});
        }
    }
    const MeshClusters whole; // displaced, as a rule
    return createMesh(verts, indices, name, {}, {}, &whole);
}

Expected<MeshHandle> GpuScene::createDynamicMesh(std::span<const Vertex> vertices, std::span<const u32> indices, std::string_view name) {
    const MeshClusters whole;
    auto mesh = createMesh(vertices, indices, name, {}, {}, &whole);
    if (mesh) impl_->meshes.get(*mesh)->supplied.assign(vertices.begin(), vertices.end());
    return mesh;
}

Expected<MeshHandle> GpuScene::createMesh(std::span<const Vertex> vertices, std::span<const u32> indices,
                                          std::string_view name, std::span<const SkinVertex> skin,
                                          std::span<const MorphTarget> morphTargets, const MeshClusters* clusters) {
    Impl& s = *impl_;
    if (vertices.empty() || indices.empty() || indices.size() % 3 != 0) {
        return makeError(ErrorCode::InvalidArgument, "createMesh('{}'): need vertices and a triangle list", name);
    }
    if (!skin.empty() && skin.size() != vertices.size()) {
        return makeError(ErrorCode::InvalidArgument, "createMesh('{}'): {} skin entries for {} vertices", name,
                         skin.size(), vertices.size());
    }
    if (vertices.size() > 0x7FFFFFFFu) {
        return makeError(ErrorCode::InvalidArgument, "createMesh('{}'): too many vertices", name);
    }
    for (const MorphTarget& t : morphTargets) {
        const usize expected = t.vertices.empty() ? vertices.size() : t.vertices.size();
        for (usize n : {t.positions.size(), t.normals.size(), t.tangents.size()}) {
            if (n != 0 && n != expected) {
                return makeError(ErrorCode::InvalidArgument, "createMesh('{}'): morph target '{}' has {} offsets for {} vertices",
                                 name, t.name, n, expected);
            }
        }
        for (usize i = 0; i < t.vertices.size(); ++i) {
            if (t.vertices[i] >= vertices.size() || (i > 0 && t.vertices[i] <= t.vertices[i - 1])) {
                return makeError(ErrorCode::InvalidArgument,
                                 "createMesh('{}'): morph target '{}': vertices must ascend and be in the mesh", name, t.name);
            }
        }
    }
    u32 jointCount = 0;
    for (const SkinVertex& sv : skin) {
        for (int k = 0; k < 4; ++k) {
            if (sv.weights[k] > 0.f) jointCount = std::max(jointCount, u32(sv.joints[k]) + 1);
        }
    }
    const bool splits = jointCount == 0 && morphTargets.empty() && indices.size() / 3 >= kMinClusteredTriangles && s.config.maxClusterCommands > 0;
    const bool given = splits && clusters && (clusters->empty() || clusters->matches(vertices, indices));
    // Clusters made beforehand hold the triangles: no need for them in the order given.
    const bool clustered = given && Impl::replacesIndices(*clusters, indices.size());
    const std::span<const u32> stored = clustered ? std::span<const u32>(clusters->indices) : indices;

    auto firstVertex = s.allocateRange(true, vertices.size());
    if (!firstVertex) return Unexpected(firstVertex.error());
    auto firstIndex = s.allocateRange(false, stored.size());
    if (!firstIndex) {
        s.vertexBuffer.release(*firstVertex, vertices.size());
        return Unexpected(firstIndex.error());
    }
    auto up = s.device.uploadBuffer(s.vertexBuffer.buffer(), vertices.data(), vertices.size_bytes(), *firstVertex * sizeof(Vertex));
    if (up) up = s.device.uploadBuffer(s.indexBuffer.buffer(), stored.data(), stored.size_bytes(), *firstIndex * sizeof(u32));
    if (!up) {
        s.vertexBuffer.release(*firstVertex, vertices.size());
        s.indexBuffer.release(*firstIndex, stored.size());
        return Unexpected(up.error());
    }

    MeshRecord rec;
    rec.name = name;
    rec.firstVertex = *firstVertex;
    rec.vertexCount = vertices.size();
    rec.firstIndex = *firstIndex;
    rec.indexCount = indices.size();
    for (const Vertex& v : vertices) rec.bounds.expand(v.position);
    rec.sphere = boundingSphere(rec.bounds);

    // Joint influences: per-joint bounds for culling, and the stream for the skinning pass.
    rec.jointCount = jointCount;
    if (rec.jointCount > 0) {
        std::vector<Aabb> jointBoxes(rec.jointCount);
        Aabb unweighted;
        for (usize i = 0; i < skin.size(); ++i) {
            bool any = false;
            for (int k = 0; k < 4; ++k) {
                if (skin[i].weights[k] <= 0.f) continue;
                jointBoxes[skin[i].joints[k]].expand(vertices[i].position);
                any = true;
            }
            if (!any) unweighted.expand(vertices[i].position);
        }
        rec.jointSpheres.resize(rec.jointCount, Sphere(0.f, 0.f, 0.f, -1.f));
        for (u32 j = 0; j < rec.jointCount; ++j) {
            if (!jointBoxes[j].empty()) rec.jointSpheres[j] = boundingSphere(jointBoxes[j]);
        }
        if (!unweighted.empty()) rec.unweightedSphere = boundingSphere(unweighted);

        rec.skinSlots = (skin.size() * sizeof(SkinVertex) + sizeof(Vertex) - 1) / sizeof(Vertex);
        auto slot = s.allocateRange(true, rec.skinSlots);
        if (slot) {
            rec.firstSkinSlot = *slot;
            up = s.device.uploadBuffer(s.vertexBuffer.buffer(), skin.data(), skin.size_bytes(), *slot * sizeof(Vertex));
            if (!up) s.vertexBuffer.release(*slot, rec.skinSlots);
        }
        if (!slot || !up) {
            s.vertexBuffer.release(rec.firstVertex, rec.vertexCount);
            s.indexBuffer.release(rec.firstIndex, stored.size());
            return Unexpected(slot ? up.error() : slot.error());
        }
    }

    // Morph targets: only the vertices each moves. Exporters write rounding noise for the others,
    // so offsets too small to see (a millionth of the mesh's size) count as none.
    if (!morphTargets.empty()) {
        const f32 still = 1e-6f * rec.sphere.w;
        const usize runLength = (vertices.size() + 31) / 32;
        std::vector<MorphBlock> blocks;
        std::vector<MorphDelta> deltas;
        for (const MorphTarget& src : morphTargets) {
            MorphTargetInfo info{src.name, src.defaultWeight, 0.f, 0};
            const usize firstBlock = blocks.size();
            blocks.resize(firstBlock + runLength);
            const usize entries = std::max({src.positions.size(), src.normals.size(), src.tangents.size()});
            for (usize i = 0; i < entries; ++i) {
                MorphDelta d;
                if (!src.positions.empty()) d.position = src.positions[i];
                if (!src.normals.empty()) d.normal = src.normals[i];
                if (!src.tangents.empty()) d.tangent = src.tangents[i];
                if (glm::length(d.position) <= still && glm::length(d.normal) <= 1e-4f && glm::length(d.tangent) <= 1e-4f) continue;
                const usize v = src.vertices.empty() ? i : src.vertices[i];
                MorphBlock& block = blocks[firstBlock + v / 32];
                if (block.moved == 0) block.first = static_cast<u32>(deltas.size());
                block.moved |= 1u << (v % 32);
                deltas.push_back(d);
                info.maxOffset = std::max(info.maxOffset, glm::length(d.position));
                ++info.vertices;
            }
            if (info.vertices == 0) blocks.resize(firstBlock);
            rec.morphFirstBlock.push_back(info.vertices > 0 ? static_cast<u32>(firstBlock) : kNoMorph);
            rec.morphTargets.push_back(std::move(info));
        }
        rec.morphBlocks = static_cast<u32>(blocks.size());
        const usize blockBytes = blocks.size() * sizeof(MorphBlock);
        std::vector<std::byte> packed(blockBytes + deltas.size() * sizeof(MorphDelta));
        if (!deltas.empty()) {
            std::memcpy(packed.data(), blocks.data(), blockBytes);
            std::memcpy(packed.data() + blockBytes, deltas.data(), deltas.size() * sizeof(MorphDelta));
        }
        // At least one slot: a mesh whose targets all rest stays a morphed one.
        rec.morphSlots = std::max<u64>((packed.size() + sizeof(Vertex) - 1) / sizeof(Vertex), 1);
        auto slot = s.allocateRange(true, rec.morphSlots);
        if (slot) {
            rec.firstMorphSlot = *slot;
            if (!packed.empty()) {
                up = s.device.uploadBuffer(s.vertexBuffer.buffer(), packed.data(), packed.size(), *slot * sizeof(Vertex));
            }
            if (!up) s.vertexBuffer.release(*slot, rec.morphSlots);
        }
        if (!slot || !up) {
            s.vertexBuffer.release(rec.firstVertex, rec.vertexCount);
            s.indexBuffer.release(rec.firstIndex, stored.size());
            if (rec.skinSlots) s.vertexBuffer.release(rec.firstSkinSlot, rec.skinSlots);
            return Unexpected(slot ? up.error() : slot.error());
        }
    }
    if (clustered) {
        rec.firstClusterIndex = rec.firstIndex;
        rec.clusterIndices = stored.size();
    }
    const MeshHandle handle = s.meshes.add(std::move(rec));
    if (given) {
        if (auto r = s.attachClusters(handle, *clusters, clustered); !r) {
            destroyMesh(handle);
            return Unexpected(r.error());
        }
    } else if (splits) {
        s.clusterBuilder.add({handle, {vertices.begin(), vertices.end()}, {indices.begin(), indices.end()}, {}});
    }
    return handle;
}

void GpuScene::destroyMesh(MeshHandle mesh) {
    Impl& s = *impl_;
    const MeshRecord* rec = s.meshes.get(mesh);
    if (!rec) return;
    const std::vector<InstanceHandle> users = rec->users; // copy: removeInstance edits it
    for (InstanceHandle h : users) removeInstance(h);
    const u64 value = s.device.currentFrameValue();
    s.pendingFrees.push_back({value, true, rec->firstVertex, rec->vertexCount});
    s.freeIndices(*rec);
    if (rec->skinSlots) s.pendingFrees.push_back({value, true, rec->firstSkinSlot, rec->skinSlots});
    if (rec->morphSlots) s.pendingFrees.push_back({value, true, rec->firstMorphSlot, rec->morphSlots});
    if (rec->clusterSlots) s.pendingFrees.push_back({value, true, rec->firstClusterSlot, rec->clusterSlots});
    if (s.rayScene) s.rayScene->remove(Impl::meshRayKey(mesh));
    s.meshes.remove(mesh);
}

Expected<void> GpuScene::reclaim() {
    Impl& s = *impl_;
    if (auto r = s.device.finishAll(); !r) return r;
    for (const PendingRangeFree& p : s.pendingFrees) (p.vertices ? s.vertexBuffer : s.indexBuffer).release(p.offset, p.size);
    s.pendingFrees.clear();
    return {};
}

u32 GpuScene::meshJointCount(MeshHandle mesh) const {
    const MeshRecord* rec = impl_->meshes.get(mesh);
    return rec ? rec->jointCount : 0;
}

std::span<const MorphTargetInfo> GpuScene::meshMorphTargets(MeshHandle mesh) const {
    const MeshRecord* rec = impl_->meshes.get(mesh);
    return rec ? std::span<const MorphTargetInfo>(rec->morphTargets) : std::span<const MorphTargetInfo>();
}

Expected<MeshHandle> GpuScene::createStrandMesh(const StrandMeshDesc& desc) {
    usize total = 0;
    for (u32 n : desc.pointCounts) {
        if (n < 2) return makeError(ErrorCode::InvalidArgument, "createStrandMesh('{}'): a strand has {} points", desc.name, n);
        total += n;
    }
    if (desc.pointCounts.empty() || total != desc.points.size()) {
        return makeError(ErrorCode::InvalidArgument, "createStrandMesh('{}'): {} points for strands of {} points",
                         desc.name, desc.points.size(), total);
    }
    if (!(desc.rootWidth > 0.f) || desc.tipWidth < 0.f) {
        return makeError(ErrorCode::InvalidArgument, "createStrandMesh('{}'): widths must be positive", desc.name);
    }
    std::vector<Vertex> verts;
    std::vector<u32> indices;
    verts.reserve(total * 2);
    indices.reserve((total - desc.pointCounts.size()) * 6);
    usize first = 0;
    for (u32 n : desc.pointCounts) {
        const glm::vec3* p = desc.points.data() + first;
        // Arc length for the taper.
        std::vector<f32> along(n, 0.f);
        for (u32 i = 1; i < n; ++i) along[i] = along[i - 1] + glm::length(p[i] - p[i - 1]);
        const f32 length = std::max(along[n - 1], 1e-9f);
        glm::vec3 lastDir(0.f, 1.f, 0.f);
        for (u32 i = 0; i < n; ++i) {
            glm::vec3 dir = p[std::min(i + 1, n - 1)] - p[i > 0 ? i - 1 : 0];
            const f32 len = glm::length(dir);
            dir = len > 1e-12f ? dir / len : lastDir;
            lastDir = dir;
            const u32 base = static_cast<u32>(verts.size());
            for (f32 side : {-1.f, 1.f}) {
                Vertex v;
                v.position = p[i];
                v.normal = glm::vec3(0.f, 1.f, 0.f); // the vertex shaders face the ribbon to the viewer
                v.tangent = glm::vec4(dir, side);
                v.uv = glm::vec2(side > 0.f ? 1.f : 0.f, along[i] / length);
                verts.push_back(v);
            }
            // Counter-clockwise as the vertex shaders turn the ribbon (side = tangent x toward the eye).
            if (i + 1 < n) indices.insert(indices.end(), {base, base + 1, base + 2, base + 1, base + 3, base + 2});
        }
        first += n;
    }
    const MeshClusters whole; // the ribbons turn
    auto mesh = createMesh(verts, indices, desc.name, {}, {}, &whole);
    if (!mesh) return mesh;
    MeshRecord* rec = impl_->meshes.get(*mesh);
    rec->strandRootWidth = desc.rootWidth;
    rec->strandTipWidth = desc.tipWidth;
    rec->bounds.min -= glm::vec3(0.5f * std::max(desc.rootWidth, desc.tipWidth));
    rec->bounds.max += glm::vec3(0.5f * std::max(desc.rootWidth, desc.tipWidth));
    rec->sphere = boundingSphere(rec->bounds);
    return mesh;
}

std::optional<glm::vec2> GpuScene::meshStrandWidth(MeshHandle mesh) const {
    const MeshRecord* rec = impl_->meshes.get(mesh);
    if (!rec || rec->strandRootWidth <= 0.f) return std::nullopt;
    return glm::vec2(rec->strandRootWidth, rec->strandTipWidth);
}

std::optional<Aabb> GpuScene::meshBounds(MeshHandle mesh) const {
    const MeshRecord* rec = impl_->meshes.get(mesh);
    return rec ? std::optional<Aabb>(rec->bounds) : std::nullopt;
}

// -- Textures -----------------------------------------------------------------------------

Expected<TextureHandle> GpuScene::createTexture(const ImageData& image, bool srgb, bool generateMips) {
    Impl& s = *impl_;
    if (!image.valid()) return makeError(ErrorCode::InvalidArgument, "createTexture('{}'): empty image", image.name);
    const bool gpuData = image.format == PixelFormat::Gpu;
    if (gpuData && image.mips.empty())
        return makeError(ErrorCode::InvalidArgument, "createTexture('{}'): no mip levels", image.name);
    VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
    if (gpuData) {
        format = withColorSpace(static_cast<VkFormat>(image.vkFormat), srgb);
    } else if (image.format == PixelFormat::Rgba32F) {
        format = VK_FORMAT_R32G32B32A32_SFLOAT;
    } else if (srgb) {
        format = VK_FORMAT_R8G8B8A8_SRGB;
    }
    VkFormatProperties props{};
    vkGetPhysicalDeviceFormatProperties(s.device.physicalDevice(), format, &props);
    if (!(props.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT))
        return makeError(ErrorCode::Unsupported, "createTexture('{}'): the GPU cannot sample VkFormat {}", image.name,
                         static_cast<i32>(format));
    // Mip generation blits with linear filtering, which not every format supports (and no
    // block-compressed one does).
    const VkFormatFeatureFlags needed = VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT |
                                        VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    const u32 levels = gpuData ? static_cast<u32>(image.mips.size()) : 1u;
    const bool mips = generateMips && levels == 1 && (props.optimalTilingFeatures & needed) == needed;

    auto img = s.device.createImage({
        .format = format,
        .width = image.width,
        .height = image.height,
        .mipLevels = mips ? 0u : levels,
        .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        .debugName = image.name.empty() ? "texture" : image.name.c_str(),
    });
    if (!img) return Unexpected(img.error());
    Expected<void> up{};
    if (gpuData && !mips) {
        std::vector<ImageLevelUpload> uploads;
        uploads.reserve(levels);
        for (u32 m = 0; m < levels; ++m) {
            const ImageMip& mip = image.mips[m];
            if (mip.offset + mip.size > image.pixels.size()) {
                up = makeError(ErrorCode::InvalidArgument, "createTexture('{}'): mip {} out of range", image.name, m);
                break;
            }
            uploads.push_back({m, image.pixels.data() + mip.offset, mip.size});
        }
        if (up) up = s.device.uploadImageLevels(*img, uploads);
    } else {
        const u64 size = gpuData ? image.mips[0].size : image.pixels.size();
        up = s.device.uploadImage(*img, image.pixels.data(), size, mips);
    }
    if (!up) {
        Image dead = *img;
        s.device.destroyImage(dead);
        return Unexpected(up.error());
    }
    TextureRecord rec;
    rec.image = *img;
    rec.bytes = image.pixels.size() * (mips ? 4 : 3) / 3; // a full mip chain adds about a third
    rec.compressed = gpuData && isBlockCompressed(format);
    s.textureBytes += rec.bytes;
    if (rec.compressed) ++s.compressedTextures;
    return s.textures.add(std::move(rec));
}

Expected<TextureHandle> GpuScene::importTexture(const Image& image) {
    if (image.sampledIndex == kInvalidBindlessIndex)
        return makeError(ErrorCode::InvalidArgument, "importTexture: the image has no sampled bindless index");
    TextureRecord rec;
    rec.image = image;
    rec.external = true;
    return impl_->textures.add(std::move(rec));
}

TextureCompression GpuScene::textureCompression() const {
    const GpuInfo& info = impl_->device.info();
    if (info.textureCompressionBC) return TextureCompression::Bc;
    if (info.textureCompressionASTC) return TextureCompression::Astc;
    if (info.textureCompressionETC2) return TextureCompression::Etc2;
    return TextureCompression::None;
}

void GpuScene::destroyTexture(TextureHandle texture) {
    Impl& s = *impl_;
    TextureRecord* rec = s.textures.get(texture);
    if (!rec) return;
    s.textureBytes -= rec->bytes;
    if (rec->compressed) --s.compressedTextures;
    if (!rec->external) s.device.destroyImage(rec->image);
    s.textures.remove(texture);
    // Drop references so materials never sample a slot that gets reused.
    s.materials.forEach([&](MaterialHandle h, Material& m) {
        bool touched = false;
        for (TextureBinding* b : {&m.baseColorTexture, &m.metallicRoughnessTexture, &m.normalTexture,
                                  &m.occlusionTexture, &m.emissiveTexture, &m.transmissionTexture,
                                  &m.thicknessTexture, &m.flowTexture, &m.displacementTexture, &m.diffuseTransmissionTexture,
                                  &m.diffuseTransmissionColorTexture, &m.sheenColorTexture,
                                  &m.sheenRoughnessTexture, &m.anisotropyTexture, &m.clearcoatTexture,
                                  &m.clearcoatRoughnessTexture, &m.clearcoatNormalTexture}) {
            if (b->texture == texture) {
                b->texture = {};
                touched = true;
            }
        }
        if (touched) s.writeMaterial(h.index, m);
    });
}

BindlessIndex GpuScene::sampler(const SamplerDesc& desc) {
    Impl& s = *impl_;
    for (const auto& [d, smp] : s.samplers) {
        if (d == desc) return smp.index;
    }
    auto smp = s.device.createSampler(desc);
    if (!smp) {
        log::error("GpuScene: sampler creation failed ({}); using linear repeat", smp.error().message);
        return static_cast<BindlessIndex>(DefaultSampler::LinearRepeat);
    }
    s.samplers.emplace_back(desc, *smp);
    return smp->index;
}

// -- Materials ----------------------------------------------------------------------------

Expected<MaterialHandle> GpuScene::createMaterial(const Material& material) {
    Impl& s = *impl_;
    if (s.materials.size() >= s.config.maxMaterials && s.materials.freeSlots() == 0) {
        return makeError(ErrorCode::OutOfMemory, "GpuScene: more than {} materials", s.config.maxMaterials);
    }
    MaterialHandle h = s.materials.add(material);
    if (h.index >= s.config.maxMaterials) {
        s.materials.remove(h);
        return makeError(ErrorCode::OutOfMemory, "GpuScene: more than {} materials", s.config.maxMaterials);
    }
    s.writeMaterial(h.index, material, true);
    return h;
}

bool GpuScene::updateMaterial(MaterialHandle handle, const Material& material) {
    Impl& s = *impl_;
    Material* m = s.materials.get(handle);
    if (!m) return false;
    *m = material;
    s.writeMaterial(handle.index, material);
    return true;
}

const Material* GpuScene::material(MaterialHandle handle) const { return impl_->materials.get(handle); }

void GpuScene::destroyMaterial(MaterialHandle handle) {
    Impl& s = *impl_;
    if (handle == defaultMaterial_ || !s.materials.get(handle)) return;
    s.materials.remove(handle);
    s.instances.forEach([&](InstanceHandle, InstanceRecord& inst) {
        if (inst.material == handle) {
            inst.material = defaultMaterial_;
            s.refreshDraw(inst);
        }
    });
}

std::vector<MaterialHandle> GpuScene::materials() const {
    std::vector<MaterialHandle> out;
    impl_->materials.forEach([&](MaterialHandle h, const Material&) { out.push_back(h); });
    return out;
}

// -- Instances ----------------------------------------------------------------------------

Expected<InstanceHandle> GpuScene::addInstance(MeshHandle mesh, MaterialHandle material, const glm::mat4& transform) {
    Impl& s = *impl_;
    if (!s.meshes.get(mesh)) return makeError(ErrorCode::InvalidArgument, "addInstance: invalid mesh");
    if (s.draws.size() >= s.config.maxInstances) {
        return makeError(ErrorCode::OutOfMemory, "GpuScene: more than {} visible instances", s.config.maxInstances);
    }
    InstanceRecord rec;
    rec.mesh = mesh;
    rec.material = s.materials.get(material) ? material : defaultMaterial_;
    rec.transform = transform;
    rec.prevTransform = transform;
    const MeshRecord& m = *s.meshes.get(mesh);
    if (m.deformable()) {
        // Its own posed vertices, starting in the bind pose (identity joint matrices) with
        // the mesh's default morph weights.
        auto range = s.allocateRange(true, m.vertexCount * 2);
        if (!range) return Unexpected(range.error());
        rec.skinnedVertex = *range;
        rec.pose.assign(m.jointCount, glm::mat4(1.f));
        rec.prevPose = rec.pose;
        for (const MorphTargetInfo& t : m.morphTargets) rec.weights.push_back(t.defaultWeight);
        rec.prevWeights = rec.weights;
        rec.skinnedSphere = Impl::skinnedBounds(m, rec.pose, rec.weights);
        rec.own = m.supplied;
        rec.ownBefore.resize(rec.own.size());
        Impl::keepOwn(rec);
        rec.skinFrames = 2;
    }
    std::vector<InstanceHandle>& users = s.meshes.get(mesh)->users;
    rec.userSlot = static_cast<u32>(users.size());
    InstanceHandle h = s.instances.add(rec);
    users.push_back(h);
    if (rec.deformed()) s.skinnedInstances.push_back(h);
    s.addDraw(h, *s.instances.get(h));
    return h;
}

bool GpuScene::setSkinPose(InstanceHandle instance, std::span<const glm::mat4> joints) {
    Impl& s = *impl_;
    InstanceRecord* inst = s.instances.get(instance);
    if (!inst || !inst->deformed() || inst->pose.empty()) return false;
    const usize n = std::min(joints.size(), inst->pose.size());
    if (std::equal(joints.begin(), joints.begin() + static_cast<std::ptrdiff_t>(n), inst->pose.begin())) return true;
    s.beginDeform(*inst);
    std::copy_n(joints.begin(), n, inst->pose.begin());
    s.endDeform(*inst);
    return true;
}

bool GpuScene::setMorphWeights(InstanceHandle instance, std::span<const f32> weights) {
    Impl& s = *impl_;
    InstanceRecord* inst = s.instances.get(instance);
    if (!inst || !inst->deformed() || inst->weights.empty()) return false;
    const usize n = std::min(weights.size(), inst->weights.size());
    if (std::equal(weights.begin(), weights.begin() + static_cast<std::ptrdiff_t>(n), inst->weights.begin())) return true;
    s.beginDeform(*inst);
    std::copy_n(weights.begin(), n, inst->weights.begin());
    s.endDeform(*inst);
    return true;
}

bool GpuScene::setVertices(InstanceHandle instance, std::span<const glm::vec3> positions, std::span<const glm::vec3> normals,
                           std::span<const glm::vec4> tangents) {
    Impl& s = *impl_;
    InstanceRecord* inst = s.instances.get(instance);
    if (!inst || inst->own.empty() || positions.size() != inst->own.size()) return false;
    s.beginDeform(*inst);
    for (usize v = 0; v < positions.size(); ++v) inst->own[v].position = positions[v];
    for (usize v = 0; v < std::min(normals.size(), inst->own.size()); ++v) inst->own[v].normal = normals[v];
    for (usize v = 0; v < std::min(tangents.size(), inst->own.size()); ++v) inst->own[v].tangent = tangents[v];
    s.endDeform(*inst);
    return true;
}

bool GpuScene::overrideVertices(InstanceHandle instance, std::span<const Vertex> vertices) {
    Impl& s = *impl_;
    InstanceRecord* inst = s.instances.get(instance);
    const MeshRecord* mesh = inst ? s.meshes.get(inst->mesh) : nullptr;
    if (!mesh || !inst->deformed() || !mesh->supplied.empty() || vertices.size() != mesh->vertexCount) return false;
    if (inst->own.empty()) { // no motion from the pose to these
        inst->own.assign(vertices.begin(), vertices.end());
        inst->ownBefore.resize(inst->own.size());
        Impl::keepOwn(*inst);
    }
    s.beginDeform(*inst);
    inst->own.assign(vertices.begin(), vertices.end());
    s.endDeform(*inst);
    return true;
}

void GpuScene::releaseVertices(InstanceHandle instance) {
    Impl& s = *impl_;
    InstanceRecord* inst = s.instances.get(instance);
    const MeshRecord* mesh = inst ? s.meshes.get(inst->mesh) : nullptr;
    if (!mesh || inst->own.empty() || !mesh->supplied.empty()) return;
    s.beginDeform(*inst);
    inst->own.clear();
    inst->ownBefore.clear();
    s.endDeform(*inst);
}

std::span<const f32> GpuScene::morphWeights(InstanceHandle instance) const {
    const InstanceRecord* inst = impl_->instances.get(instance);
    return inst ? std::span<const f32>(inst->weights) : std::span<const f32>();
}

std::span<const glm::mat4> GpuScene::skinPose(InstanceHandle instance) const {
    const InstanceRecord* inst = impl_->instances.get(instance);
    return inst ? std::span<const glm::mat4>(inst->pose) : std::span<const glm::mat4>();
}

std::optional<Sphere> GpuScene::instanceBounds(InstanceHandle instance) const {
    const InstanceRecord* inst = impl_->instances.get(instance);
    if (!inst) return std::nullopt;
    if (inst->deformed()) return inst->skinnedSphere;
    const MeshRecord* mesh = impl_->meshes.get(inst->mesh);
    return mesh ? std::optional<Sphere>(mesh->sphere) : std::nullopt;
}

void GpuScene::setTransform(InstanceHandle instance, const glm::mat4& transform) {
    Impl& s = *impl_;
    if (InstanceRecord* inst = s.instances.get(instance)) {
        if (!inst->moving) {
            // The transform rendered last frame becomes the previous one (velocity).
            inst->prevTransform = inst->transform;
            inst->moving = true;
            s.movingInstances.push_back(instance);
        }
        inst->transform = transform;
        s.refreshDraw(*inst);
    }
}

std::optional<glm::mat4> GpuScene::transform(InstanceHandle instance) const {
    const InstanceRecord* inst = impl_->instances.get(instance);
    return inst ? std::optional<glm::mat4>(inst->transform) : std::nullopt;
}

void GpuScene::setMaterial(InstanceHandle instance, MaterialHandle material) {
    Impl& s = *impl_;
    if (InstanceRecord* inst = s.instances.get(instance)) {
        inst->material = s.materials.get(material) ? material : defaultMaterial_;
        s.refreshDraw(*inst);
    }
}

void GpuScene::setVisible(InstanceHandle instance, bool visible) {
    Impl& s = *impl_;
    InstanceRecord* inst = s.instances.get(instance);
    if (!inst || inst->visible == visible) return;
    inst->visible = visible;
    if (visible) {
        if (s.draws.size() >= s.config.maxInstances) {
            log::warn("GpuScene: instance limit reached; instance stays hidden");
            inst->visible = false;
            return;
        }
        s.addDraw(instance, *inst);
    } else {
        s.removeDraw(*inst);
    }
}

void GpuScene::setCastShadows(InstanceHandle instance, bool castShadows) {
    Impl& s = *impl_;
    InstanceRecord* inst = s.instances.get(instance);
    if (!inst || inst->castShadows == castShadows) return;
    inst->castShadows = castShadows;
    s.refreshDraw(*inst);
}

void GpuScene::setVisibleToCamera(InstanceHandle instance, bool visible) {
    Impl& s = *impl_;
    InstanceRecord* inst = s.instances.get(instance);
    if (!inst || inst->visibleToCamera == visible) return;
    inst->visibleToCamera = visible;
    s.refreshDraw(*inst);
}

void GpuScene::setVisibleInReflections(InstanceHandle instance, bool visible) {
    Impl& s = *impl_;
    InstanceRecord* inst = s.instances.get(instance);
    if (!inst || inst->visibleInReflections == visible) return;
    inst->visibleInReflections = visible;
    s.refreshDraw(*inst);
}

void GpuScene::removeInstance(InstanceHandle instance) {
    Impl& s = *impl_;
    InstanceRecord* inst = s.instances.get(instance);
    if (!inst) return;
    s.removeDraw(*inst);
    if (ModelRecord* model = s.models.get(inst->owner)) std::erase(model->info.instances, instance);
    if (inst->deformed()) {
        if (const MeshRecord* mesh = s.meshes.get(inst->mesh)) {
            s.pendingFrees.push_back({s.device.currentFrameValue(), true, inst->skinnedVertex, mesh->vertexCount * 2});
        }
        std::erase(s.skinnedInstances, instance);
        if (s.rayScene) s.rayScene->remove(Impl::instanceRayKey(instance));
    }
    if (MeshRecord* mesh = s.meshes.get(inst->mesh)) {
        const InstanceHandle last = mesh->users.back();
        mesh->users[inst->userSlot] = last;
        s.instances.get(last)->userSlot = inst->userSlot;
        mesh->users.pop_back();
    }
    s.instances.remove(instance);
}

// -- Lights -------------------------------------------------------------------------------

Expected<LightHandle> GpuScene::addLight(const LightDesc& light) {
    Impl& s = *impl_;
    if (s.lightPool.size() >= s.config.maxLights) {
        return makeError(ErrorCode::OutOfMemory, "GpuScene: more than {} lights", s.config.maxLights);
    }
    return s.lightPool.add(light);
}

bool GpuScene::updateLight(LightHandle handle, const LightDesc& light) {
    LightDesc* l = impl_->lightPool.get(handle);
    if (!l) return false;
    *l = light;
    return true;
}

const LightDesc* GpuScene::light(LightHandle handle) const { return impl_->lightPool.get(handle); }

void GpuScene::removeLight(LightHandle handle) { impl_->lightPool.remove(handle); }

std::vector<LightHandle> GpuScene::lights() const {
    std::vector<LightHandle> out;
    impl_->lightPool.forEach([&](LightHandle h, const LightDesc&) { out.push_back(h); });
    return out;
}

// -- Fog volumes --------------------------------------------------------------------------

Expected<FogVolumeHandle> GpuScene::addFogVolume(const FogVolumeDesc& volume) {
    return impl_->fogPool.add(volume);
}

bool GpuScene::updateFogVolume(FogVolumeHandle handle, const FogVolumeDesc& volume) {
    FogVolumeDesc* v = impl_->fogPool.get(handle);
    if (!v) return false;
    *v = volume;
    return true;
}

const FogVolumeDesc* GpuScene::fogVolume(FogVolumeHandle handle) const { return impl_->fogPool.get(handle); }

void GpuScene::removeFogVolume(FogVolumeHandle handle) { impl_->fogPool.remove(handle); }

std::vector<FogVolumeHandle> GpuScene::fogVolumes() const {
    std::vector<FogVolumeHandle> out;
    impl_->fogPool.forEach([&](FogVolumeHandle h, const FogVolumeDesc&) { out.push_back(h); });
    return out;
}

// -- Reflection probes ----------------------------------------------------------------------

Expected<ReflectionProbeHandle> GpuScene::addReflectionProbe(const ReflectionProbeDesc& probe) {
    Impl& s = *impl_;
    if (s.probePool.size() >= s.config.maxReflectionProbes) {
        return makeError(ErrorCode::OutOfMemory, "GpuScene: reflection probe limit reached");
    }
    const ReflectionProbeHandle h = s.probePool.add(Impl::ProbeRecord{.desc = probe});
    s.queueProbe(h);
    return h;
}

bool GpuScene::updateReflectionProbe(ReflectionProbeHandle handle, const ReflectionProbeDesc& probe) {
    Impl& s = *impl_;
    Impl::ProbeRecord* p = s.probePool.get(handle);
    if (!p) return false;
    const bool recapture = p->desc.transform != probe.transform || p->desc.captureOffset != probe.captureOffset ||
                           p->desc.captureDistance != probe.captureDistance;
    p->desc = probe;
    if (recapture) s.queueProbe(handle);
    return true;
}

const ReflectionProbeDesc* GpuScene::reflectionProbe(ReflectionProbeHandle handle) const {
    const Impl::ProbeRecord* p = impl_->probePool.get(handle);
    return p ? &p->desc : nullptr;
}

void GpuScene::removeReflectionProbe(ReflectionProbeHandle handle) {
    Impl& s = *impl_;
    Impl::ProbeRecord* p = s.probePool.get(handle);
    if (!p) return;
    s.destroyProbeMaps(*p); // deferred: in-flight frames may still read it
    std::erase(s.probeQueue, handle);
    s.probePool.remove(handle);
}

std::vector<ReflectionProbeHandle> GpuScene::reflectionProbes() const {
    std::vector<ReflectionProbeHandle> out;
    impl_->probePool.forEach([&](ReflectionProbeHandle h, const Impl::ProbeRecord&) { out.push_back(h); });
    return out;
}

void GpuScene::captureReflectionProbe(ReflectionProbeHandle handle) { impl_->queueProbe(handle); }

void GpuScene::captureReflectionProbes() {
    Impl& s = *impl_;
    s.probePool.forEach([&](ReflectionProbeHandle h, const Impl::ProbeRecord&) { s.queueProbe(h); });
}

bool GpuScene::reflectionProbeReady(ReflectionProbeHandle handle) const {
    const Impl::ProbeRecord* p = impl_->probePool.get(handle);
    return p && p->ready;
}

// -- Models -------------------------------------------------------------------------------

namespace {

/// Per skin and joint, the outermost vertices of those that move mostly with it, in 26 directions of its space.
std::vector<std::vector<std::vector<glm::vec3>>> skinOutlines(const ModelData& data) {
    std::vector<glm::vec3> ways;
    for (int x = -1; x <= 1; ++x)
        for (int y = -1; y <= 1; ++y)
            for (int z = -1; z <= 1; ++z)
                if (x != 0 || y != 0 || z != 0) ways.push_back(glm::normalize(glm::vec3(x, y, z)));
    struct Extreme {
        f32 reach = -std::numeric_limits<f32>::max();
        glm::vec3 point{0.f};
    };
    std::vector<std::vector<std::vector<glm::vec3>>> out(data.skins.size());
    std::vector<std::vector<Extreme>> found(data.skins.size());
    for (usize s = 0; s < data.skins.size(); ++s) found[s].resize(data.skins[s].joints.size() * ways.size());
    for (const NodeData& node : data.nodes) {
        if (node.skin < 0 || static_cast<usize>(node.skin) >= data.skins.size()) continue;
        const SkinData& skin = data.skins[static_cast<usize>(node.skin)];
        std::vector<Extreme>& extremes = found[static_cast<usize>(node.skin)];
        for (const u32 m : node.meshes) {
            if (m >= data.meshes.size() || data.meshes[m].skin.size() != data.meshes[m].vertices.size()) continue;
            const MeshData& mesh = data.meshes[m];
            for (usize v = 0; v < mesh.vertices.size(); ++v) {
                const SkinVertex& sv = mesh.skin[v];
                int most = 0;
                for (int k = 1; k < 4; ++k) {
                    if (sv.weights[k] > sv.weights[most]) most = k;
                }
                const usize j = sv.joints[most];
                if (sv.weights[most] <= 0.f || j >= skin.joints.size()) continue;
                const glm::mat4 bind = j < skin.inverseBindMatrices.size() ? skin.inverseBindMatrices[j] : glm::mat4(1.f);
                const glm::vec3 p(bind * glm::vec4(mesh.vertices[v].position, 1.f));
                for (usize w = 0; w < ways.size(); ++w) {
                    Extreme& e = extremes[j * ways.size() + w];
                    if (const f32 reach = glm::dot(p, ways[w]); reach > e.reach) e = {reach, p};
                }
            }
        }
    }
    for (usize s = 0; s < found.size(); ++s) {
        out[s].resize(data.skins[s].joints.size());
        for (usize k = 0; k < found[s].size(); ++k) {
            const Extreme& e = found[s][k];
            std::vector<glm::vec3>& points = out[s][k / ways.size()];
            if (e.reach > -std::numeric_limits<f32>::max() && std::ranges::find(points, e.point) == points.end()) points.push_back(e.point);
        }
    }
    return out;
}

} // namespace

Expected<ModelHandle> GpuScene::uploadModel(const ModelData& data) {
    ModelRecord rec;
    ModelInfo& info = rec.info;
    info.name = data.name;
    info.bounds = data.bounds;

    auto fail = [&](const Error& e) -> Expected<ModelHandle> {
        for (auto h : info.meshes) destroyMesh(h);
        for (auto h : info.materials) destroyMaterial(h);
        for (auto h : info.textures) destroyTexture(h);
        return Unexpected(e);
    };

    // Which images are color data (sRGB) and which are linear data.
    std::vector<u8> usage(data.images.size(), 0); // bit 0: sRGB use, bit 1: linear use
    auto mark = [&](const TextureRef& ref, bool srgb) {
        if (!ref.valid() || ref.texture >= static_cast<i32>(data.textures.size())) return;
        const i32 image = data.textures[ref.texture].image;
        if (image >= 0 && image < static_cast<i32>(usage.size())) usage[image] |= srgb ? 1 : 2;
    };
    for (const auto& m : data.materials) {
        mark(m.baseColorTexture, true);
        mark(m.emissiveTexture, true);
        mark(m.metallicRoughnessTexture, false);
        mark(m.normalTexture, false);
        mark(m.occlusionTexture, false);
        mark(m.transmissionTexture, false);
        mark(m.thicknessTexture, false);
        mark(m.diffuseTransmissionTexture, false);
        mark(m.diffuseTransmissionColorTexture, true);
        mark(m.sheenColorTexture, true);
        mark(m.sheenRoughnessTexture, false);
        mark(m.anisotropyTexture, false);
        mark(m.clearcoatTexture, false);
        mark(m.clearcoatRoughnessTexture, false);
        mark(m.clearcoatNormalTexture, false);
    }

    // Upload each (image, color space) pair once.
    std::vector<TextureHandle> srgbImages(data.images.size()), linearImages(data.images.size());
    for (usize i = 0; i < data.images.size(); ++i) {
        for (const bool srgb : {true, false}) {
            if (!(usage[i] & (srgb ? 1 : 2))) continue;
            auto t = createTexture(data.images[i], srgb);
            if (!t && t.error().code == ErrorCode::Unsupported) {
                // e.g. a pre-compressed ASTC KTX2 on a desktop GPU: drop the texture, keep the model.
                log::warn("GpuScene: model '{}': {} (texture skipped)", data.name, t.error().message);
                continue;
            }
            if (!t) return fail(t.error());
            (srgb ? srgbImages : linearImages)[i] = *t;
            info.textures.push_back(*t);
        }
    }

    auto binding = [&](const TextureRef& ref, bool srgb) {
        TextureBinding b;
        if (!ref.valid() || ref.texture >= static_cast<i32>(data.textures.size())) return b;
        const TextureData& tex = data.textures[ref.texture];
        if (tex.image < 0 || tex.image >= static_cast<i32>(data.images.size())) return b;
        b.texture = (srgb ? srgbImages : linearImages)[tex.image];
        b.sampler = sampler(tex.sampler);
        return b;
    };

    for (const auto& m : data.materials) {
        Material mat;
        mat.name = m.name;
        mat.baseColorFactor = m.baseColorFactor;
        mat.baseColorTexture = binding(m.baseColorTexture, true);
        mat.metallicFactor = m.metallicFactor;
        mat.roughnessFactor = m.roughnessFactor;
        mat.metallicRoughnessTexture = binding(m.metallicRoughnessTexture, false);
        mat.normalTexture = binding(m.normalTexture, false);
        mat.normalScale = m.normalScale;
        mat.occlusionTexture = binding(m.occlusionTexture, false);
        mat.occlusionStrength = m.occlusionStrength;
        mat.emissiveTexture = binding(m.emissiveTexture, true);
        mat.emissiveFactor = m.emissiveFactor;
        mat.emissiveStrength = m.emissiveStrength;
        mat.alphaMode = m.alphaMode;
        mat.alphaCutoff = m.alphaCutoff;
        mat.doubleSided = m.doubleSided;
        mat.unlit = m.unlit;
        mat.ior = m.ior;
        mat.transmissionFactor = m.transmissionFactor;
        mat.transmissionTexture = binding(m.transmissionTexture, false);
        mat.thicknessFactor = m.thicknessFactor;
        mat.thicknessTexture = binding(m.thicknessTexture, false);
        mat.attenuationColor = m.attenuationColor;
        mat.attenuationDistance = m.attenuationDistance;
        mat.dispersion = m.dispersion;
        mat.subsurface = m.subsurface;
        mat.subsurfaceRadius = m.subsurfaceRadius;
        mat.diffuseTransmission = m.diffuseTransmissionFactor;
        mat.diffuseTransmissionTexture = binding(m.diffuseTransmissionTexture, false);
        mat.diffuseTransmissionColor = m.diffuseTransmissionColorFactor;
        mat.diffuseTransmissionColorTexture = binding(m.diffuseTransmissionColorTexture, true);
        mat.sheenColor = m.sheenColorFactor;
        mat.sheenColorTexture = binding(m.sheenColorTexture, true);
        mat.sheenRoughness = m.sheenRoughnessFactor;
        mat.sheenRoughnessTexture = binding(m.sheenRoughnessTexture, false);
        mat.anisotropyStrength = m.anisotropyStrength;
        mat.anisotropyRotation = m.anisotropyRotation;
        mat.anisotropyTexture = binding(m.anisotropyTexture, false);
        mat.clearcoat = m.clearcoatFactor;
        mat.clearcoatTexture = binding(m.clearcoatTexture, false);
        mat.clearcoatRoughness = m.clearcoatRoughnessFactor;
        mat.clearcoatRoughnessTexture = binding(m.clearcoatRoughnessTexture, false);
        mat.clearcoatNormalTexture = binding(m.clearcoatNormalTexture, false);
        mat.clearcoatNormalScale = m.clearcoatNormalScale;
        mat.hair = m.hair;
        mat.hairShift = m.hairShift;
        mat.hairScatter = m.hairScatter;
        mat.hairSpecular = m.hairSpecular;
        mat.windBend = m.windBend;
        mat.windFlutter = m.windFlutter;
        mat.windFrequency = m.windFrequency;
        mat.windHeight = m.windHeight;
        mat.windGroup = m.windGroup;
        auto h = createMaterial(mat);
        if (!h) return fail(h.error());
        info.materials.push_back(*h);
    }

    for (const auto& mesh : data.meshes) {
        const bool hasMaterial = mesh.material >= 0 && mesh.material < static_cast<i32>(info.materials.size());
        // Blended meshes are drawn in the order of their triangles.
        const MeshClusters whole;
        const bool blended = hasMaterial && data.materials[mesh.material].alphaMode == AlphaMode::Blend;
        auto h = createMesh(mesh.vertices, mesh.indices, mesh.name, mesh.skin, mesh.morphTargets,
                            blended ? &whole : mesh.clusters.empty() ? nullptr : &mesh.clusters);
        if (!h) return fail(h.error());
        info.meshes.push_back(*h);
        info.meshMaterials.push_back(hasMaterial ? info.materials[mesh.material] : defaultMaterial_);
        info.triangles += mesh.indices.size() / 3;
    }

    for (u32 n = 0; n < data.nodes.size(); ++n) {
        const NodeData& node = data.nodes[n];
        if (!node.inScene) continue;
        for (u32 m : node.meshes) rec.placements.push_back({m, n, node.world});
    }
    info.nodes = data.nodes;
    info.skinOutlines = skinOutlines(data);
    info.skins = data.skins;
    for (const AnimationClip& clip : data.animations) info.animations.push_back(std::make_shared<const AnimationClip>(clip));
    info.roots = data.roots;
    info.lights = data.lights;
    info.cameras = data.cameras;
    return impl_->models.add(std::move(rec));
}

std::vector<InstanceHandle> GpuScene::instantiate(ModelHandle handle, const glm::mat4& transform) {
    std::vector<InstanceHandle> created;
    ModelRecord* rec = impl_->models.get(handle);
    if (!rec) return created;
    for (const auto& [mesh, node, world] : rec->placements) {
        if (mesh >= rec->info.meshes.size()) continue;
        auto inst = addInstance(rec->info.meshes[mesh], rec->info.meshMaterials[mesh], transform * world);
        if (!inst) {
            log::warn("instantiate('{}'): {}", rec->info.name, inst.error().message);
            break;
        }
        impl_->instances.get(*inst)->owner = handle;
        created.push_back(*inst);
        // Skinned meshes take the pose of their joints in the default scene.
        const i32 skin = rec->info.nodes[node].skin;
        if (skin >= 0 && meshJointCount(rec->info.meshes[mesh]) > 0) {
            const SkinData& sd = rec->info.skins[static_cast<usize>(skin)];
            const glm::mat4 toMesh = glm::inverse(world);
            std::vector<glm::mat4> pose(sd.joints.size(), glm::mat4(1.f));
            for (usize j = 0; j < sd.joints.size(); ++j) {
                const NodeData& joint = rec->info.nodes[sd.joints[j]];
                if (joint.inScene) pose[j] = toMesh * joint.world * sd.inverseBindMatrices[j];
            }
            setSkinPose(*inst, pose);
        }
        // Node weights override the mesh's default morph weights.
        if (const auto& w = rec->info.nodes[node].morphWeights; !w.empty()) setMorphWeights(*inst, w);
    }
    rec->info.instances.insert(rec->info.instances.end(), created.begin(), created.end());
    return created;
}

const ModelInfo* GpuScene::model(ModelHandle handle) const {
    const ModelRecord* rec = impl_->models.get(handle);
    return rec ? &rec->info : nullptr;
}

void GpuScene::destroyModel(ModelHandle handle) {
    ModelRecord* rec = impl_->models.get(handle);
    if (!rec) return;
    const ModelInfo info = rec->info; // copy: removeInstance edits rec->info.instances
    for (auto h : info.instances) removeInstance(h);
    for (auto h : info.meshes) destroyMesh(h);
    for (auto h : info.materials) destroyMaterial(h);
    for (auto h : info.textures) destroyTexture(h);
    impl_->models.remove(handle);
}

std::vector<ModelHandle> GpuScene::models() const {
    std::vector<ModelHandle> out;
    impl_->models.forEach([&](ModelHandle h, const ModelRecord&) { out.push_back(h); });
    return out;
}

// -- Rendering ----------------------------------------------------------------------------

Expected<void> GpuScene::setSurfaceShader(std::string_view module) {
    Impl& s = *impl_;
    const std::string name = module.empty() ? std::string("passes/mesh") : std::string(module);
    if (name == s.surfaceModule) return {};
    Impl::MeshPipelines made;
    if (auto r = s.createMeshPipelines(name, made); !r) return Unexpected(r.error());
    s.destroyMeshPipelines(s.meshPsos); // deferred: frames in flight keep theirs
    s.meshPsos = made;
    s.surfaceModule = name;
    log::info("GpuScene: meshes drawn with '{}'", name);
    return {};
}

const std::string& GpuScene::surfaceShader() const { return impl_->surfaceModule; }

void GpuScene::addPasses(FrameContext& frame, const SceneView& view, GraphImage color, GraphImage depth) {
    const GraphImageDesc& d = frame.graph.desc(color);
    const GraphImage velocity = frame.graph.createImage(
        "scene velocity", {.format = impl_->config.velocityFormat, .width = d.width, .height = d.height});
    addPasses(frame, view, color, depth, velocity);
}

void GpuScene::addPasses(FrameContext& frame, const SceneView& view, GraphImage color, GraphImage depth,
                         GraphImage velocity) {
    Impl& s = *impl_;
    s.processPendingFrees();
    s.vertexBuffer.trim();
    s.indexBuffer.trim();
    s.followVertices();
    Impl::FrameBuffers& fb = s.frames[frame.frameSlot];
    RenderGraph& graph = frame.graph;

    // Statistics written by this slot's previous frame (its GPU work has completed: the
    // renderer waited for it in beginFrame).
    if (fb.readbackViews > 0) {
        vmaInvalidateAllocation(s.device.allocator(), fb.readback.allocation, 0, VK_WHOLE_SIZE);
        const auto* c = static_cast<const u32*>(fb.readback.mapped);
        if (fb.readbackGi) std::memcpy(s.giCounts, static_cast<const u8*>(fb.readback.mapped) + s.giCountsOffset(), sizeof(s.giCounts));
        for (u32 b = 0; b < kBucketCount; ++b) s.visible[b] = c[gpu::kCountDraws + b];
        s.trianglesDrawn = c[gpu::kCountTriangles];
        s.clustersDrawn = c[gpu::kCountClusters];
        s.clustersTested = 0;
        for (u32 b = 0; b < 4; ++b) s.clustersTested += c[gpu::kCountReserved + b];
        s.occludedDraws = s.lateDraws = 0;
        if (fb.readbackLateView != 0) {
            const u32* late = c + fb.readbackLateView * gpu::kCountStride;
            for (u32 b = 0; b < kBucketCount; ++b) s.visible[b] += late[gpu::kCountDraws + b];
            for (u32 b = 0; b < 4; ++b) s.lateDraws += late[gpu::kCountDraws + b];
            s.trianglesDrawn += late[gpu::kCountTriangles];
            s.clustersDrawn += late[gpu::kCountClusters];
            s.occludedDraws = late[gpu::kCountStride];
        }
        s.shadowDraws = 0;
        s.shadowTriangles = 0;
        for (u32 v = 1; v < fb.readbackShadowViews; ++v) {
            for (u32 b = 0; b < 4; ++b) s.shadowDraws += c[v * gpu::kCountStride + gpu::kCountDraws + b];
            s.shadowTriangles += c[v * gpu::kCountStride + gpu::kCountTriangles];
        }
    }

    s.settleMovers();
    s.takeClusters();
    // Upload the CPU tables to this slot's copies when they changed.
    if (fb.drawsVersion != s.drawsVersion) {
        if (!s.draws.empty()) std::memcpy(fb.draws.mapped, s.draws.data(), s.draws.size() * sizeof(gpu::Draw));
        vmaFlushAllocation(s.device.allocator(), fb.draws.allocation, 0, VK_WHOLE_SIZE);
        fb.drawsVersion = s.drawsVersion;
    }
    if (fb.materialsVersion != s.materialsVersion) {
        std::memcpy(fb.materials.mapped, s.gpuMaterials.data(), s.gpuMaterials.size() * sizeof(gpu::Material));
        vmaFlushAllocation(s.device.allocator(), fb.materials.allocation, 0, VK_WHOLE_SIZE);
        fb.materialsVersion = s.materialsVersion;
    }
    s.updateBucketLayout();
    // This frame's draws carry last frame's transforms; from the next frame on, the
    // current ones are "previous" (until the instance moves again).
    for (InstanceHandle h : s.movingInstances) {
        if (InstanceRecord* inst = s.instances.get(h)) {
            inst->prevTransform = inst->transform;
            inst->moving = false;
            s.refreshDraw(*inst);
        }
    }
    s.movingInstances.clear();

    // Skinning jobs: instances whose pose changed this frame or last frame (the second
    // run makes the previous positions equal the current ones). Joint matrices go to this
    // slot's palette buffer as 3x4 rows: this frame's, then last frame's.
    std::vector<gpu::SkinPush> skinJobs;
    std::vector<VkBufferCopy> supplied; // and the vertices of dynamic meshes, as they are
    {
        u64 rows = 0, own = 0;
        for (InstanceHandle h : s.skinnedInstances) {
            const InstanceRecord* inst = s.instances.get(h);
            if (inst && inst->skinFrames > 0) rows += inst->pose.size() * 6 + inst->weights.size();
            if (inst && inst->skinFrames > 0) own += inst->own.size() * 2 * sizeof(Vertex);
        }
        if (own > fb.supplied.size) {
            auto made = s.device.createBuffer({own + own / 2, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, MemoryUsage::CpuToGpu, "scene supplied vertices"});
            if (made) {
                s.device.destroyBuffer(fb.supplied);
                fb.supplied = *made;
            } else {
                log::warn("GpuScene: vertices of dynamic meshes: {}", made.error().message);
            }
        }
        if (rows > fb.skinPaletteRows) {
            const u64 capacity = std::max<u64>(rows * 2, 6 * 256);
            auto made = s.device.createBuffer({capacity * sizeof(glm::vec4), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                               MemoryUsage::CpuToGpu, "scene skin palette"});
            if (made) {
                s.device.destroyBuffer(fb.skinPalette);
                fb.skinPalette = *made;
                fb.skinPaletteRows = capacity;
            } else {
                log::warn("GpuScene: skin palette: {}", made.error().message);
            }
        }
        s.skinnedVerticesLastFrame = 0;
        s.morphTargetsLastFrame = 0;
        if (own > 0 && own <= fb.supplied.size) {
            auto* out = static_cast<Vertex*>(fb.supplied.mapped);
            u64 at = 0;
            for (InstanceHandle h : s.skinnedInstances) {
                InstanceRecord* inst = s.instances.get(h);
                if (!inst || inst->own.empty()) continue;
                inst->rayPosed = inst->skinFrames > 0;
                if (inst->skinFrames == 0) continue;
                const u64 count = inst->own.size();
                supplied.push_back({at * sizeof(Vertex), inst->skinnedVertex * sizeof(Vertex), 2 * count * sizeof(Vertex)});
                std::memcpy(out + at, inst->own.data(), count * sizeof(Vertex));
                for (u64 v = 0; v < count; ++v) {
                    Vertex before;
                    before.position = inst->ownBefore[v];
                    out[at + count + v] = before;
                }
                at += 2 * count;
                s.skinnedVerticesLastFrame += count;
                Impl::keepOwn(*inst);
                inst->posed = false;
                inst->drawnPose = true;
                --inst->skinFrames;
            }
            vmaFlushAllocation(s.device.allocator(), fb.supplied.allocation, 0, VK_WHOLE_SIZE);
        }
        if (rows > 0 && rows <= fb.skinPaletteRows) {
            auto* out = static_cast<glm::vec4*>(fb.skinPalette.mapped);
            u32 row = 0;
            auto put = [&](const std::vector<glm::mat4>& pose) {
                const u32 first = row;
                for (const glm::mat4& m : pose) {
                    for (int r = 0; r < 3; ++r) out[row++] = glm::vec4(m[0][r], m[1][r], m[2][r], m[3][r]);
                }
                return first;
            };
            for (InstanceHandle h : s.skinnedInstances) {
                InstanceRecord* inst = s.instances.get(h);
                const MeshRecord* mesh = inst ? s.meshes.get(inst->mesh) : nullptr;
                if (inst && !inst->own.empty()) continue;
                if (inst) inst->rayPosed = false;
                if (!inst || !mesh || inst->skinFrames == 0) continue;
                inst->rayPosed = true;
                gpu::SkinPush job{};
                job.vertices = s.vertexBuffer.address();
                job.skin = s.vertexBuffer.address() + mesh->firstSkinSlot * sizeof(Vertex);
                job.palette = fb.skinPalette.address;
                job.source = static_cast<u32>(mesh->firstVertex);
                job.target = static_cast<u32>(inst->skinnedVertex);
                job.prevTarget = static_cast<u32>(inst->skinnedVertex + mesh->vertexCount);
                job.count = static_cast<u32>(mesh->vertexCount);
                job.pose = put(inst->pose);
                job.prevPose = put(inst->prevPose);
                job.jointCount = static_cast<u32>(inst->pose.size());
                job.blocks = s.vertexBuffer.address() + mesh->firstMorphSlot * sizeof(Vertex);
                job.morph = job.blocks + u64(mesh->morphBlocks) * sizeof(MorphBlock);
                job.targets = row;
                for (usize t = 0; t < inst->weights.size(); ++t) {
                    const f32 weight = inst->weights[t], before = inst->prevWeights[t];
                    if (mesh->morphFirstBlock[t] == kNoMorph || (weight == 0.f && before == 0.f)) continue;
                    out[row++] = glm::vec4(std::bit_cast<f32>(mesh->morphFirstBlock[t]), weight, before, 0.f);
                }
                job.targetCount = row - job.targets;
                s.morphTargetsLastFrame += job.targetCount;
                skinJobs.push_back(job);
                s.skinnedVerticesLastFrame += mesh->vertexCount;
                // From the next frame on, this pose is the previous one.
                inst->prevPose = inst->pose;
                inst->prevWeights = inst->weights;
                inst->posed = false;
                inst->drawnPose = true;
                --inst->skinFrames;
            }
            vmaFlushAllocation(s.device.allocator(), fb.skinPalette.allocation, 0, VK_WHOLE_SIZE);
        }
        s.skinnedLastFrame = static_cast<u32>(skinJobs.size() + supplied.size());
    }

    if (view.resetHistory) {
        // A cut: no instance moved since "last frame". (Draws uploaded above keep their
        // previous transforms for this one frame; TAA resets its history anyway.)
        s.prevViewProj.reset();
        s.prevWind.reset();
    }

    const glm::mat4 viewProj = view.proj * view.view;
    // Inverses in double: far from the world origin, a float inverse of a matrix with a
    // large translation gets its rotation part wrong by about a milliradian (the sky and
    // sun drawn from invViewProj then sit pixels off).
    const glm::mat4 invView(glm::inverse(glm::dmat4(view.view)));
    const glm::vec3 cameraPos(invView[3]);
    const bool ortho = view.proj[3][3] == 1.f;
    const auto cameraPlanes = frustumPlanes(viewProj);
    const SceneEnvironment& env = view.environment;
    const ShadowSettings& sh = view.shadows;

    // Pre-exposure: every light, sky and ambient radiance is scaled on the CPU, so the
    // shaders write exposed values that fit in FP16.
    const f32 pre = view.preExposure > 0.f ? view.preExposure : 1.f;

    // -- Lights: directional lights first, then point and spot lights that reach the view.
    std::vector<gpu::Light> lights;
    std::vector<LightHandle> lightHandles;
    const usize lightCap = s.config.maxLights;
    s.lightPool.forEach([&](LightHandle h, const LightDesc& l) {
        if (l.type != LightType::Directional || lights.size() >= lightCap) return;
        lights.push_back(toGpuLight(l, pre));
        lightHandles.push_back(h);
    });
    const u32 directionalCount = static_cast<u32>(lights.size());
    // -- The sun and the moon. With a moon, one of them lights the scene at a time: there is one set of
    // sun shadows. Around the moment they change places, when both are as bright, the light is gone,
    // which at dusk nobody misses, and so nothing jumps. `skyLights`: as they are in the sky.
    CloudRenderer::FrameInput::Light skyLights[2];
    i32 sunIndex = -1, moonIndex = -1;
    for (u32 i = 0; i < directionalCount; ++i) {
        if (lightHandles[i] == env.sunLight) sunIndex = static_cast<i32>(i);
        else if (lightHandles[i] == env.moonLight) moonIndex = static_cast<i32>(i);
    }
    for (u32 i = 0; i < directionalCount && sunIndex < 0; ++i) {
        if (static_cast<i32>(i) != moonIndex) sunIndex = static_cast<i32>(i);
    }
    if (sunIndex >= 0) skyLights[0] = {-lights[static_cast<usize>(sunIndex)].direction, lights[static_cast<usize>(sunIndex)].color * pre};
    if (moonIndex >= 0) skyLights[1] = {-lights[static_cast<usize>(moonIndex)].direction, lights[static_cast<usize>(moonIndex)].color * pre};
    i32 mainLight = sunIndex;
    if (moonIndex >= 0) {
        std::array<f32, 2> up{}, bright{};
        for (usize i = 0; i < 2; ++i) {
            up[i] = glm::smoothstep(-0.01f, 0.05f, skyLights[i].toward.y);
            bright[i] = up[i] * glm::dot(skyLights[i].color, glm::vec3(0.2126f, 0.7152f, 0.0722f));
        }
        const usize main = sunIndex >= 0 && bright[0] >= bright[1] ? 0 : 1;
        mainLight = main == 0 ? sunIndex : moonIndex;
        const f32 lead = bright[main] / std::max(bright[1 - main], 1e-20f);
        lights[static_cast<usize>(mainLight)].color *= up[main] * glm::smoothstep(1.f, 3.f, lead);
        if (sunIndex >= 0) lights[static_cast<usize>(main == 0 ? moonIndex : sunIndex)].color = glm::vec3(0.f);
    }
    s.lightPool.forEach([&](LightHandle h, const LightDesc& l) {
        if (l.type == LightType::Directional || lights.size() >= lightCap) return;
        const gpu::Light gl = toGpuLight(l, pre);
        if (!sphereInFrustum(cameraPlanes, lightBounds(gl))) return;
        lights.push_back(gl);
        lightHandles.push_back(h);
    });

    // -- Views: the camera, then shadow views.
    // `eye`: where the view looks from (w = 1), or the direction toward it (w = 0,
    // orthographic); strand meshes turn their ribbons toward it.
    // `origin`: viewProj maps (world position - origin), see shadowAnchor.
    const f32 minCasterTexels = std::max(view.shadows.minCasterTexels, 0.f);
    const f32 viewDetail = std::max(view.detailError, 0.f), shadowDetail = std::max(view.shadows.detailError, 0.f);
    auto makeView = [minCasterTexels, viewDetail, shadowDetail](const glm::mat4& vp, const std::array<glm::vec4, 6>& planes, u32 flags, const glm::vec4& eye,
                       f32 texelSize = 0.f, const glm::vec4& origin = glm::vec4(0.f)) {
        gpu::View v{};
        v.viewProj = vp;
        for (int i = 0; i < 6; ++i) v.frustum[i] = planes[i];
        v.eye = eye;
        v.flags = flags;
        v.texelSize = texelSize;
        v.origin = glm::vec4(glm::vec3(origin), (flags & gpu::kViewShadow) != 0 ? minCasterTexels : 0.f);
        v.detail = texelSize * ((flags & gpu::kViewShadow) != 0 ? shadowDetail : viewDetail);
        return v;
    };
    const glm::vec4 cameraEye = ortho ? glm::vec4(glm::normalize(glm::vec3(invView[2])), 0.f) : glm::vec4(cameraPos, 1.f);
    std::vector<gpu::View> views;
    views.push_back(makeView(viewProj, view.cullViewProj ? frustumPlanes(*view.cullViewProj) : cameraPlanes,
                             view.frustumCulling ? 0u : gpu::kViewNoCull, cameraEye,
                             2.f / (std::abs(view.proj[1][1]) * static_cast<f32>(std::max(graph.desc(depth).height, 1u)))));
    std::vector<gpu::Shadow> shadows;
    // One entry per shadow map: a cascade or spot map has one view, a point light's cube
    // map six (one per face, layered).
    struct ShadowPass {
        struct Face {
            u32 view = 0;
            u32 layer = 0;
        };
        Image image;
        Image base;              ///< the resting casters, where the map is split
        u32 layers = 1;
        const char* name = "";
        ShadowCache::Work work;
        std::vector<Face> baseFaces; ///< to draw into the base
        std::vector<Face> faces;     ///< to draw into the map
    };
    std::vector<ShadowPass> shadowPasses;
    // Maps are drawn again only when what they show changed (ShadowCache).
    const u32 shaderReloads = frame.renderer.pipelines().stats().reloads;
    if (!sh.reuse || shaderReloads != s.shadowShaderReloads) s.shadowCache.invalidate();
    s.shadowShaderReloads = shaderReloads;
    s.gatherAnimatedCasters();
    s.shadowCache.applyChanges();
    ShadowCache::WindState windState;
    if (view.wind.speed > 0.f) {
        const glm::vec2 w = view.wind.vector();
        windState.wind = glm::vec4(w.x, w.y, view.wind.speed, view.wind.gustStrength);
        windState.eye = glm::vec4(cameraPos, view.wind.detailDistance);
        windState.gustSize = view.wind.gustSize;
        windState.turbulence = view.wind.turbulence;
        windState.time = view.time;
    }
    const u64 shadowFrame = s.device.currentFrameValue();
    u32 shadowViews = 0;
    u32 shadowViewsDrawn = 0;
    u32 shadowViewsSplit = 0;
    /// Add the pass of `map`, held by `image`, with the views of what is to be drawn. Its
    /// base goes to `bases[slot]`.
    auto addShadowPass = [&](ShadowCache::Map& map, const Image& image, std::vector<Image>& bases, u32 slot,
                             std::span<const gpu::View> faceViews, const char* name, bool holds = false,
                             ShadowCache::Defer defer = ShadowCache::Defer::No) {
        ShadowPass pass;
        pass.image = image;
        pass.layers = static_cast<u32>(faceViews.size());
        pass.name = name;
        pass.work = s.shadowCache.update(map, faceViews, windState, shadowFrame, sh.splitMoving, holds, defer);
        if (pass.work.over != 0) {
            const Image* base = s.shadowMap(bases, slot, image.extent.width, "shadow base", pass.layers > 1);
            if (base) pass.base = *base;
            else ShadowCache::dropBase(map, pass.work);
        }
        auto addView = [&](std::vector<ShadowPass::Face>& to, u32 face, u32 flags) {
            to.push_back({static_cast<u32>(views.size()), face});
            views.push_back(faceViews[face]);
            views.back().flags |= flags;
        };
        for (u32 f = 0; f < pass.layers; ++f) {
            if ((pass.work.base >> f) & 1u) addView(pass.baseFaces, f, gpu::kViewResting);
            if ((pass.work.over >> f) & 1u) addView(pass.faces, f, gpu::kViewMoving);
            else if ((pass.work.whole >> f) & 1u) addView(pass.faces, f, 0);
        }
        shadowViews += pass.layers;
        shadowViewsDrawn += static_cast<u32>(std::popcount(pass.work.whole | pass.work.base));
        shadowViewsSplit += static_cast<u32>(std::popcount(pass.work.over & ~pass.work.base));
        shadowPasses.push_back(std::move(pass));
    };
    // The far plane of a light's shadow map. An automatic range follows the exposure: in
    // steps, so that the map is not drawn anew with every small change of it.
    auto shadowRange = [](const LightDesc& desc, f32 range) {
        return desc.range > 0.f ? range : std::exp2(std::ceil(std::log2(range) * 4.f) * 0.25f);
    };

    i32 sunShadowLight = -1;
    u32 cascadeCount = 0;
    glm::vec4 splits(1e30f);
    if (sh.enabled) {
        for (u32 i = 0; i < directionalCount; ++i) {
            if (s.lightPool.get(lightHandles[i])->castShadows) {
                sunShadowLight = static_cast<i32>(i);
                break;
            }
        }
        if (moonIndex >= 0 && mainLight >= 0 && s.lightPool.get(lightHandles[static_cast<usize>(mainLight)])->castShadows) sunShadowLight = mainLight;
    }
    if (sunShadowLight >= 0) {
        // Cascaded shadow maps fitted to slices of the camera frustum. Each cascade is a
        // bounding sphere (stable under camera rotation) whose center is snapped to the
        // shadow-map texel grid (stable under camera translation). The grid is fixed in
        // the world: one that moved with the camera would slide under the scene and
        // shimmer. Far from the origin the fit is computed from camera-relative corners
        // (from absolute ones, float rounding could step the radius, rescaling the whole
        // cascade), the snap in double precision, and the matrices are anchored near
        // the camera (shadowAnchor).
        //
        // With a margin, a cascade covers more than its slice needs and stays in place until
        // a corner of the slice leaves it: the camera moves, the map does not change. One
        // cascade a frame is moved early, when little of its margin is left, so that they do
        // not all run out in the same frame.
        const u32 n = std::clamp(sh.cascadeCount, 1u, kMaxCascades);
        const f32 zNear = std::max(view.zNear, 1e-3f);
        f32 zFar = view.zFar > 0.f ? std::min(sh.distance, view.zFar) : sh.distance;
        zFar = std::max(zFar, zNear * 2.f);
        const u32 res = s.config.sunShadowResolution;
        const glm::vec3 sunDirection = lights[sunShadowLight].direction;
        const f32 margin = std::max(sh.cascadeMargin, 0.f);
        // A sun that creeps across the sky would have every cascade drawn anew each frame:
        // they follow it in steps, one cascade a frame.
        const f32 sunStep = sh.reuse ? glm::radians(std::max(sh.sunStepDegrees, 0.f)) : 0.f;
        bool movedEarly = false; // one a frame, for the sun or the margin
        const u32 turn = s.cascadeTurn++;
        const glm::mat3 cameraRot(invView);
        const glm::dvec3 cameraPosD(cameraPos);
        const glm::dvec3 anchor = shadowAnchor(cameraPosD);
        f32 d0 = zNear;
        for (u32 c = 0; c < n; ++c) {
            const f32 t = static_cast<f32>(c + 1) / static_cast<f32>(n);
            const f32 d1 = sh.splitLambda * zNear * std::pow(zFar / zNear, t) +
                           (1.f - sh.splitLambda) * (zNear + (zFar - zNear) * t);
            // Corners relative to the camera: small numbers wherever the camera is.
            glm::vec3 corners[8];
            glm::vec3 center(0.f);
            for (u32 k = 0; k < 8; ++k) {
                const glm::vec2 ndc((k & 1) ? 1.f : -1.f, (k & 2) ? 1.f : -1.f);
                corners[k] = cameraRot * viewPoint(view.proj, ndc, (k & 4) ? d1 : d0);
                center += corners[k] * 0.125f;
            }
            f32 radius = 0.f;
            for (const auto& p : corners) radius = std::max(radius, glm::length(p - center));
            radius = std::ceil(radius * 16.f) / 16.f;
            const f32 covered = margin > 0.f ? std::ceil(radius * (1.f + margin) * 16.f) / 16.f : radius;
            auto place = [&](const glm::vec3& dir) {
                Impl::CascadePlace p;
                p.direction = dir;
                p.radius = covered;
                p.texel = 2.f * covered / static_cast<f32>(res);
                const glm::mat4 lightRot = glm::lookAt(glm::vec3(0.f), dir, upFor(dir));
                p.lightRot = glm::dmat3(glm::mat3(lightRot));
                p.center = p.lightRot * (cameraPosD + glm::dvec3(center));
                p.center.x = std::floor(p.center.x / p.texel) * p.texel;
                p.center.y = std::floor(p.center.y / p.texel) * p.texel;
                p.matrices = anchoredOrtho(lightRot, p.center, covered, anchor);
                p.view = makeView(p.matrices.vp, frustumPlanes(p.matrices.cullVp), gpu::kViewShadow | gpu::kViewNoNear,
                                  glm::vec4(-dir, 0.f), p.texel, p.matrices.origin);
                return p;
            };
            const Image* img = s.shadowMap(s.cascadeMaps, c, res, "sun shadow cascade");
            if (!img) break;
            if (s.shadowCache.cascades.size() <= c) s.shadowCache.cascades.resize(c + 1);
            Impl::CascadePlace& held = s.cascadePlaces[c];
            const f32 behind = glm::length(sunDirection - held.direction);
            const bool sunLeft = behind > 2.f * sunStep;
            const bool sunDue = behind > sunStep;
            if (margin > 0.f) {
                // How far the slice reaches from the middle of the map, in light space.
                f64 reach = 0.0;
                for (const auto& p : corners) {
                    const glm::dvec3 d = glm::abs(held.lightRot * (cameraPosD + glm::dvec3(p)) - held.center);
                    reach = std::max(reach, std::max({d.x, d.y, d.z}));
                }
                // The filter and the normal offset look a few texels past it.
                const f64 room = f64(held.radius) - f64(2.f + sh.filterRadius + sh.normalBias) * held.texel;
                const bool fits = held.radius > 0.f && reach <= room &&
                                  held.radius <= covered * 1.1f && // zoomed in: finer texels
                                  held.texel == 2.f * held.radius / static_cast<f32>(res) &&
                                  held.view.origin.w == sh.minCasterTexels && held.view.detail == shadowDetail * held.texel;
                const bool due = sunDue || reach > room - 0.15 * f64(held.radius - radius);
                if (!fits || sunLeft || (due && !movedEarly)) {
                    movedEarly |= fits && !sunLeft;
                    held = place(sunDirection);
                }
            } else {
                const bool step = sunLeft || (sunDue && !movedEarly);
                movedEarly |= step && !sunLeft;
                Impl::CascadePlace p = place(step || held.radius <= 0.f ? sunDirection : held.direction);
                // Drawn anew anyway (the camera moved): then with the sun where it is.
                if (!step && std::memcmp(&p.view, &held.view, sizeof(p.view)) != 0) p = place(sunDirection);
                held = p;
            }
            shadows.push_back({held.matrices.vp, img->sampledIndex, held.texel, gpu::kShadowOrthographic, 0.f,
                               held.matrices.origin});
            // The far cascades take turns with what moves in them, never two in one frame.
            const bool wait = sh.staggerCascades && ((c == 2 && turn % 2 != 0) || (c == 3 && turn % 4 != 1));
            const auto defer = wait ? ShadowCache::Defer::Moving : ShadowCache::Defer::No;
            addShadowPass(s.shadowCache.cascades[c], *img, s.cascadeBases, c, {&held.view, 1},
                          "scene: sun shadow cascade", margin > 0.f, defer);
            splits[static_cast<int>(c)] = d1;
            ++cascadeCount;
            d0 = d1;
        }
        if (cascadeCount > 0) {
            lights[sunShadowLight].shadow = 0;
        } else {
            sunShadowLight = -1;
        }
    }
    if (sh.enabled && s.config.maxSpotShadows > 0) {
        // The nearest visible casting spot lights get shadow maps.
        std::vector<u32> spots;
        for (u32 i = directionalCount; i < lights.size(); ++i) {
            if (lights[i].type == gpu::kLightSpot && s.lightPool.get(lightHandles[i])->castShadows) spots.push_back(i);
        }
        std::sort(spots.begin(), spots.end(), [&](u32 a, u32 b) {
            return glm::length(lights[a].position - cameraPos) < glm::length(lights[b].position - cameraPos);
        });
        if (spots.size() > s.config.maxSpotShadows) spots.resize(s.config.maxSpotShadows);
        const u32 res = s.config.spotShadowResolution;
        std::vector<u64> keys;
        for (u32 i : spots) keys.push_back(Impl::lightKey(lightHandles[i]));
        const std::vector<u32> slots = ShadowCache::assign(s.shadowCache.spots, keys, s.config.maxSpotShadows);
        for (u32 k = 0; k < spots.size(); ++k) {
            gpu::Light& l = lights[spots[k]];
            const LightDesc* desc = s.lightPool.get(lightHandles[spots[k]]);
            const f32 fov = std::min(2.f * std::clamp(desc->outerConeAngle, 0.01f, 1.5707f) + 0.1f, glm::radians(170.f));
            const f32 range = shadowRange(*desc, l.range);
            const f32 zNear = std::max(0.02f, range * 0.002f);
            const glm::mat4 proj = perspectiveReverseZ(fov, 1.f, zNear, range);
            // Anchored near the light (shadowAnchor).
            const glm::dvec3 anchor = shadowAnchor(glm::dvec3(l.position));
            const glm::vec3 local(glm::dvec3(l.position) - anchor);
            const glm::mat4 lightView = glm::lookAt(local, local + l.direction, upFor(l.direction));
            const Image* img = s.shadowMap(s.spotMaps, slots[k], res, "spot shadow");
            if (!img) break;
            const glm::mat4 vp = proj * lightView;
            const glm::mat4 cullVp(glm::dmat4(vp) * glm::translate(glm::dmat4(1.0), -anchor));
            const glm::vec4 origin(glm::vec3(anchor), 0.f);
            const gpu::View spotView = makeView(vp, frustumPlanes(cullVp), gpu::kViewShadow, glm::vec4(l.position, 1.f),
                                                2.f * std::tan(fov * 0.5f) / static_cast<f32>(res), origin);
            shadows.push_back({vp, img->sampledIndex, 2.f * std::tan(fov * 0.5f) / static_cast<f32>(res),
                               gpu::kShadowPerspective, 0.f, origin});
            addShadowPass(s.shadowCache.spots[slots[k]], *img, s.spotBases, slots[k], {&spotView, 1}, "scene: spot shadow");
            l.shadow = static_cast<i32>(shadows.size() - 1);
        }
    }
    u32 pointShadowMaps = 0;
    if (sh.enabled && s.config.maxPointShadows > 0) {
        // The nearest visible casting point lights get cube shadow maps: six 90-degree
        // views (each culled on its own), drawn into the cube's faces in one layered pass.
        std::vector<u32> points;
        for (u32 i = directionalCount; i < lights.size(); ++i) {
            if (lights[i].type == gpu::kLightPoint && s.lightPool.get(lightHandles[i])->castShadows) points.push_back(i);
        }
        std::sort(points.begin(), points.end(), [&](u32 a, u32 b) {
            return glm::length(lights[a].position - cameraPos) < glm::length(lights[b].position - cameraPos);
        });
        if (points.size() > s.config.maxPointShadows) points.resize(s.config.maxPointShadows);
        const u32 res = s.config.pointShadowResolution;
        std::vector<u64> keys;
        for (u32 i : points) keys.push_back(Impl::lightKey(lightHandles[i]));
        const std::vector<u32> slots = ShadowCache::assign(s.shadowCache.points, keys, s.config.maxPointShadows);
        for (u32 k = 0; k < points.size(); ++k) {
            gpu::Light& l = lights[points[k]];
            const f32 range = shadowRange(*s.lightPool.get(lightHandles[points[k]]), l.range);
            const f32 zNear = std::max(0.02f, range * 0.002f);
            const f32 zFar = std::max(range, zNear * 2.f);
            glm::mat4 proj = perspectiveReverseZ(glm::radians(90.f), 1.f, zNear, zFar);
            proj[1][1] = -proj[1][1];
            const Image* img = s.shadowMap(s.pointMaps, slots[k], res, "point shadow", true);
            if (!img) break;
            std::array<gpu::View, 6> faceViews;
            for (u32 f = 0; f < 6; ++f) {
                const glm::mat4 vp = proj * glm::lookAt(l.position, l.position + kCubeFaceDir[f], kCubeFaceUp[f]);
                faceViews[f] = makeView(vp, frustumPlanes(vp), gpu::kViewShadow, glm::vec4(l.position, 1.f),
                                        2.f / static_cast<f32>(res));
            }
            // Depth stored for distance m along a face's axis: proj[2][2] * -m + proj[3][2], over m.
            glm::mat4 params(0.f);
            params[0] = glm::vec4(-proj[2][2], proj[3][2], zNear, zFar);
            shadows.push_back(
                {params, img->sampledIndex, 2.f / static_cast<f32>(res), gpu::kShadowCube, 0.f, glm::vec4(0.f)});
            addShadowPass(s.shadowCache.points[slots[k]], *img, s.pointBases, slots[k], faceViews, "scene: point shadow",
                          false, sh.staggerPoints && k >= 4 && (shadowFrame + slots[k]) % 4 != 0
                                     ? ShadowCache::Defer::Wind : ShadowCache::Defer::No);
            l.shadow = static_cast<i32>(shadows.size() - 1);
            ++pointShadowMaps;
        }
    }

    // -- Caustics: one more view, an orthographic box along the caustic light around the
    // transmissive draws near the camera.
    const u32 shadowViewCount = static_cast<u32>(views.size());
    const CausticSettings& cs = view.caustics;
    i32 causticLight = -1;
    gpu::Caustics caustics{};
    s.lastCausticExtent = 0.f;
    const bool causticView = view.debugView == SceneDebugView::Lit || view.debugView == SceneDebugView::Caustics;
    if (cs.enabled && causticView && directionalCount > 0 && s.bucketOffset[8] > s.bucketOffset[6]) {
        // The sun if it is a directional light, else the first casting directional light.
        for (u32 i = 0; i < directionalCount; ++i) {
            if (lightHandles[i] == env.sunLight) causticLight = static_cast<i32>(i);
        }
        if (moonIndex >= 0) causticLight = mainLight;
        for (u32 i = 0; i < directionalCount && causticLight < 0; ++i) {
            if (s.lightPool.get(lightHandles[i])->castShadows) causticLight = static_cast<i32>(i);
        }
    }
    if (causticLight >= 0) {
        const glm::vec3 dir = lights[causticLight].direction;
        const glm::mat4 lightRot = glm::lookAt(glm::vec3(0.f), dir, upFor(dir));
        const f32 distance = std::max(cs.distance, 0.1f);
        const f32 depthRange = std::max(cs.depthRange, 0.1f);
        // Light-space bounds of the transmissive draws within `distance` of the camera.
        glm::vec3 lo(1e30f), hi(-1e30f);
        for (const gpu::Draw& d : s.draws) {
            const u32 mi = d.material & gpu::kDrawMaterialMask;
            if (mi >= s.gpuMaterials.size() || !(s.gpuMaterials[mi].flags & gpu::kMaterialTransmissive)) continue;
            glm::mat4 model(1.f);
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 4; ++c) model[c][r] = d.model[r][c];
            }
            const glm::vec3 center(model * glm::vec4(glm::vec3(d.boundsSphere), 1.f));
            const f32 radius = (d.boundsSphere.w + s.gpuMaterials[mi].displacementBound) * maxScale(model);
            if (glm::length(center - cameraPos) > distance + radius) continue;
            const glm::vec3 lc(lightRot * glm::vec4(center, 1.f));
            lo = glm::min(lo, lc - radius);
            hi = glm::max(hi, lc + radius);
        }
        // Refracted light lands a little outside the surfaces' footprint.
        const f32 margin = 0.1f * depthRange;
        lo -= glm::vec3(margin, margin, 0.f);
        hi += glm::vec3(margin, margin, 0.f);
        // Only where the camera can see: the frustum out to `distance`, widened by the
        // depth range (light reaching the visible surfaces from outside it).
        {
            const f32 zNear = std::max(view.zNear, 1e-3f);
            const f32 zFar = std::max(view.zFar > 0.f ? std::min(distance, view.zFar) : distance, zNear * 2.f);
            glm::vec2 flo(1e30f), fhi(-1e30f);
            for (u32 k = 0; k < 8; ++k) {
                const glm::vec2 ndc((k & 1) ? 1.f : -1.f, (k & 2) ? 1.f : -1.f);
                const glm::vec3 w(invView * glm::vec4(viewPoint(view.proj, ndc, (k & 4) ? zFar : zNear), 1.f));
                const glm::vec2 l(lightRot * glm::vec4(w, 1.f));
                flo = glm::min(flo, l);
                fhi = glm::max(fhi, l);
            }
            lo = glm::vec3(glm::max(glm::vec2(lo), flo - depthRange), lo.z);
            hi = glm::vec3(glm::min(glm::vec2(hi), fhi + depthRange), hi.z);
        }
        const u32 res = std::max(s.config.causticResolution, 1u);
        if (glm::all(glm::lessThan(lo, hi)) && s.ensureCausticResources()) {
            // A square region; its size in steps of 0.5 m and its center on the texel grid
            // keep the photons still while the camera moves.
            const f32 extent = std::ceil(std::max(hi.x - lo.x, hi.y - lo.y) * 2.f) / 2.f;
            const f32 texel = extent / static_cast<f32>(res);
            glm::vec2 center = 0.5f * (glm::vec2(lo) + glm::vec2(hi));
            center = glm::floor(center / texel) * texel;
            const f32 zNear = -hi.z - 1.f;
            const f32 zFar = -lo.z + depthRange;
            const glm::mat4 proj = orthographicReverseZ(center.x - 0.5f * extent, center.x + 0.5f * extent,
                                                        center.y - 0.5f * extent, center.y + 0.5f * extent, zNear, zFar);
            const glm::mat4 vp = proj * lightRot;
            views.push_back(makeView(vp, frustumPlanes(vp), gpu::kViewCaustic | gpu::kViewNoNear, glm::vec4(-dir, 0.f),
                                     texel));
            const Impl::CausticImages& ci = s.causticImages;
            const glm::uvec3 grid = glm::max(s.config.causticVolumeGrid, glm::uvec3(1));
            // About 16 photons per volume texel and layer.
            const u32 stride = std::max(1u, res / (4 * grid.x));
            caustics.viewProj = vp;
            caustics.invViewProj = glm::mat4(glm::inverse(glm::dmat4(vp)));
            caustics.lightDir = dir;
            caustics.intensity = std::max(cs.intensity, 0.f);
            caustics.volumeGrid = grid;
            caustics.flags = gpu::kCausticsEnabled | (cs.volumetric && view.fog.enabled ? gpu::kCausticsVolumetric : 0u);
            caustics.resolution = res;
            caustics.depthOpaque = ci.depthOpaque.sampledIndex;
            caustics.depthFront = ci.depthFront.sampledIndex;
            caustics.depthBack = ci.depthBack.sampledIndex;
            caustics.frontNormal = ci.frontNormal.sampledIndex;
            caustics.frontTint = ci.frontTint.sampledIndex;
            caustics.frontDraw = ci.frontDraw.sampledIndex;
            caustics.backNormal = ci.backNormal.sampledIndex;
            caustics.mapOut = ci.map.storageIndex;
            caustics.map = ci.map.sampledIndex;
            caustics.volumeOut = ci.volume.storageIndex;
            caustics.volume = ci.volume.sampledIndex;
            caustics.depthRange = zFar - zNear;
            caustics.texelSize = texel;
            caustics.volumeRatio = static_cast<f32>(grid.x * grid.y) / (static_cast<f32>(res) * static_cast<f32>(res)) *
                                   static_cast<f32>(stride * stride);
            caustics.volumeStride = stride;
            caustics.accumMap = s.causticAccumMap.address;
            caustics.accumVolume = s.causticAccumVolume.address;
            s.lastCausticExtent = extent;
        } else {
            causticLight = -1;
        }
    }
    const bool causticsOn = causticLight >= 0;

    // -- Reflection probes: this frame's captures (queued probes, up to capturesPerFrame),
    // each six face views and an orthographic sun shadow view of its own around the capture
    // point; the lights that reach them join the light list after the camera's.
    const u32 cameraLightCount = static_cast<u32>(lights.size());
    struct ProbeCapture {
        ReflectionProbeHandle handle;
        glm::vec3 position{0.f};
        glm::mat4 proj{1.f};
        u32 firstView = 0;
        bool hasShadow = false;
        gpu::Shadow shadow{};
    };
    std::vector<ProbeCapture> probeCaptures;
    const ReflectionProbeSettings& ps = view.probes;
    if (ps.enabled) {
        const u32 budget = std::min(ps.capturesPerFrame, Impl::kMaxProbeCaptures);
        while (probeCaptures.size() < budget && !s.probeQueue.empty() && s.ensureProbeImages()) {
            const ReflectionProbeHandle h = s.probeQueue.front();
            s.probeQueue.pop_front();
            Impl::ProbeRecord* p = s.probePool.get(h);
            if (!p) continue;
            p->queued = false;
            if (!s.ensureProbeMaps(*p)) continue;
            // Blended from this frame on: the capture is filtered before the scene is drawn.
            p->ready = true;
            p->capturePre = pre;
            ProbeCapture c;
            c.handle = h;
            c.position = glm::vec3(p->desc.transform[3]) + p->desc.captureOffset;
            const f32 distance = std::max(p->desc.captureDistance, 1.f);
            c.proj = perspectiveReverseZ(glm::radians(90.f), 1.f, 0.05f, distance);
            c.proj[1][1] = -c.proj[1][1];
            probeCaptures.push_back(c);
        }
    }
    if (!probeCaptures.empty()) {
        std::vector<char> included(s.lightPool.slotCount(), 0);
        for (LightHandle h : lightHandles) included[h.index] = 1;
        s.lightPool.forEach([&](LightHandle h, const LightDesc& l) {
            if (l.type == LightType::Directional || included[h.index] || lights.size() >= lightCap) return;
            const gpu::Light gl = toGpuLight(l, pre);
            const Sphere b = lightBounds(gl);
            for (const ProbeCapture& c : probeCaptures) {
                if (glm::length(glm::vec3(b) - c.position) <= b.w + std::max(s.probePool.get(c.handle)->desc.captureDistance, 1.f)) {
                    lights.push_back(gl);
                    lightHandles.push_back(h);
                    return;
                }
            }
        });
        const u32 res = s.probeResolution();
        const u32 shadowRes = std::max(s.config.reflectionProbeShadowResolution, 16u);
        for (usize k = 0; k < probeCaptures.size(); ++k) {
            ProbeCapture& c = probeCaptures[k];
            c.firstView = static_cast<u32>(views.size());
            for (u32 f = 0; f < 6; ++f) {
                const glm::mat4 vp = c.proj * glm::lookAt(c.position, c.position + kCubeFaceDir[f], kCubeFaceUp[f]);
                views.push_back(makeView(vp, frustumPlanes(vp), gpu::kViewProbe, glm::vec4(c.position, 1.f),
                                         2.f / static_cast<f32>(res)));
            }
            if (sunShadowLight < 0) continue;
            const Image* img = s.shadowMap(s.probeShadowMaps, static_cast<u32>(k), shadowRes, "probe sun shadow");
            if (!img) continue;
            // A box around the capture's reach, along the sun.
            const f32 radius = std::max(s.probePool.get(c.handle)->desc.captureDistance, 1.f);
            const glm::vec3 dir = lights[sunShadowLight].direction;
            const glm::mat4 lightRot = glm::lookAt(glm::vec3(0.f), dir, upFor(dir));
            const glm::dvec3 position(c.position);
            const AnchoredViewProj a =
                anchoredOrtho(lightRot, glm::dmat3(glm::mat3(lightRot)) * position, radius, shadowAnchor(position));
            const f32 texel = 2.f * radius / static_cast<f32>(shadowRes);
            views.push_back(makeView(a.vp, frustumPlanes(a.cullVp), gpu::kViewShadow | gpu::kViewNoNear,
                                     glm::vec4(-dir, 0.f), texel, a.origin));
            c.shadow = {a.vp, img->sampledIndex, texel, gpu::kShadowOrthographic, 0.f, a.origin};
            c.hasShadow = true;
            ShadowPass pass;
            pass.image = *img;
            pass.name = "scene: probe sun shadow";
            pass.work.whole = 1;
            pass.faces.push_back({static_cast<u32>(views.size() - 1), 0});
            shadowPasses.push_back(std::move(pass));
        }
    }

    // -- Ray-traced global illumination: the acceleration structures follow the scene, and
    // the lights nearest and brightest around the grids join the light list, whether in view
    // or not.
    const GlobalIlluminationSettings& gis = view.globalIllumination;
    bool giOn = gis.enabled && s.device.info().rayQuery && !s.rayFailed && env.ambient == AmbientMode::Environment &&
                (env.sky == SkyMode::Procedural || (env.sky == SkyMode::Texture && s.textures.get(env.skyTexture)));
    // Reflections trace the same acceleration structures (and the same lights).
    bool rayReflections = view.reflections.enabled && view.reflections.rayTraced && s.reflectionsAvailable && !s.draws.empty() &&
                          s.device.info().rayQuery && !s.rayFailed && s.ensureRayReflections() &&
                          (view.debugView == SceneDebugView::Lit || view.debugView == SceneDebugView::Reflections);
    std::function<void(VkCommandBuffer)> buildRayScene;
    std::vector<u32> giLights; // gpu::Gi::lights
    u32 giLocalLights = 0;
    if (giOn) {
        if (!s.gi) s.gi = std::make_unique<GlobalIllumination>(s.renderer, s.config.giProbes, s.config.colorFormat);
        giOn = s.gi->ensure();
    }
    if (giOn || rayReflections) {
        if (!s.rayScene) s.rayScene = std::make_unique<RayScene>(s.device);
        const bool for2[2] = {giOn, rayReflections};
        const bool vegetation[2] = {gis.vegetation, view.reflections.vegetation};
        const bool same = for2[0] == s.rayFor[0] && for2[1] == s.rayFor[1] && vegetation[0] == s.rayVegetation[0] &&
                          vegetation[1] == s.rayVegetation[1];
        const bool posed = !skinJobs.empty() || !supplied.empty();
        if (s.rayScene->address() == 0 || s.rayScene->pending() || s.rayScene->compactable() || posed || s.rayPosesMissed ||
            s.rayDrawsVersion != s.drawsVersion || s.rayMaterialsVersion != s.materialsVersion || !same) {
            std::copy(for2, for2 + 2, s.rayFor);
            std::copy(vegetation, vegetation + 2, s.rayVegetation);
            auto work = s.rayScene->update(frame.frameSlot, s.gatherRayInstances(posed, s.rayPosesMissed),
                                           s.config.rayTrianglesPerFrame);
            if (work) {
                buildRayScene = std::move(*work);
                s.rayDrawsVersion = s.drawsVersion;
                s.rayMaterialsVersion = s.materialsVersion;
                s.rayPosesMissed = false;
            } else {
                log::error("GpuScene: ray tracing turned off: {}", work.error().message);
                s.rayFailed = true;
                giOn = rayReflections = false;
            }
        }
    }
    if (giOn || rayReflections) {
        auto casts = [&](LightHandle h) {
            return sh.enabled && s.lightPool.get(h)->castShadows ? gpu::kGiLightCasts : 0u;
        };
        for (u32 i = 0; i < directionalCount; ++i) giLights.push_back(i | casts(lightHandles[i]));
        // As far as the coarsest grid reaches; for reflections alone, as far as rays see lamps well.
        const f32 reach = !giOn ? 100.f : 0.5f * std::max(gis.spacing, 0.05f) *
                          static_cast<f32>(1u << (std::clamp(gis.cascades, 1u, gpu::kGiMaxCascades) - 1)) *
                          static_cast<f32>(std::max(s.config.giProbes.x, s.config.giProbes.z));
        std::vector<u32> slot(s.lightPool.slotCount(), gpu::kNoIndex);
        for (u32 i = 0; i < lights.size(); ++i) slot[lightHandles[i].index] = i;
        struct Candidate {
            f32 importance;
            LightHandle handle;
            gpu::Light light;
        };
        std::vector<Candidate> candidates;
        s.lightPool.forEach([&](LightHandle h, const LightDesc& l) {
            if (l.type == LightType::Directional) return;
            const gpu::Light gl = toGpuLight(l, pre);
            const f32 peak = std::max(gl.color.r, std::max(gl.color.g, gl.color.b));
            const f32 d = glm::length(gl.position - cameraPos);
            if (peak <= 0.f || d - gl.range > reach) return;
            candidates.push_back({peak / std::max(d * d, 1.f), h, gl});
        });
        const usize count = std::min<usize>({candidates.size(), gis.maxLights, s.config.maxLights - directionalCount});
        std::partial_sort(candidates.begin(), candidates.begin() + static_cast<std::ptrdiff_t>(count), candidates.end(),
                          [](const Candidate& a, const Candidate& b) { return a.importance > b.importance; });
        for (usize i = 0; i < count; ++i) {
            u32 index = slot[candidates[i].handle.index];
            if (index == gpu::kNoIndex) {
                if (lights.size() >= lightCap) continue;
                index = static_cast<u32>(lights.size());
                lights.push_back(candidates[i].light);
                lightHandles.push_back(candidates[i].handle);
            }
            giLights.push_back(index | casts(candidates[i].handle));
            ++giLocalLights;
        }
    }
    if (!gis.enabled) s.gi.reset();
    if (!gis.enabled && !(view.reflections.enabled && view.reflections.rayTraced)) {
        s.rayScene.reset();
        s.rayFailed = false;
    }
    if (!giOn && !rayReflections) s.rayPosesMissed = s.rayScene != nullptr;
    s.lastGi = giOn;
    s.lastGiLights = giOn ? giLocalLights : 0;
    s.lastRayReflections = rayReflections;

    const u32 drawCount = static_cast<u32>(s.draws.size());
    // The depth prepass, below, tells where the light of the probe grids is needed, how far
    // the fog can be seen and which draws are hidden.
    const bool opaquePrepass = view.opaqueDepthPrepass && drawCount > 0 && s.bucketOffset[2] > s.bucketOffset[0];
    const bool maskedPrepass = view.maskedDepthPrepass && drawCount > 0 && s.bucketOffset[4] > s.bucketOffset[2];
    const bool prepass = opaquePrepass || maskedPrepass;
    const glm::uvec2 depthSize(graph.desc(depth).width, graph.desc(depth).height);
    const bool occlusion = view.occlusionCulling && !view.cullViewProj && prepass && s.ensureOcclusionPyramid(depthSize);
    // The camera's draws that csCull leaves to csCullLate: the last view.
    const u32 lateView = occlusion ? static_cast<u32>(views.size()) : 0;
    if (occlusion) views.push_back(gpu::View(views[0]));
    const u32 viewCount = static_cast<u32>(views.size());
    // Each view has room for every draw as a whole and for some commands of clusters.
    // Of the views that are neither the camera's nor a cascade's there can be hundreds (six per shadowed point
    // light), each of a small place: with more than eight, they share what eight have.
    const u32 smallViews = static_cast<u32>(std::ranges::count_if(views, [](const gpu::View& v) { return (v.flags & (gpu::kViewNoNear | gpu::kViewNoCull | gpu::kViewCaustic)) == 0; }));
    const u64 smallRoom = std::max<u64>((s.config.maxClusterCommands >> 3) * u64(8) / std::max(smallViews, 8u), s.config.maxClusterCommands >> 6);
    const bool clusterCulling = view.clusterCulling && s.config.maxClusterCommands > 0 &&
                                std::any_of(s.bucketClusters.begin(), s.bucketClusters.end(), [](u64 n) { return n > 0; });
    u64 commandCount = 0;
    u64 clusterTasks = 0, lateClusterTasks = 0; // a task is of 64 clusters or the rest of a draw
    for (u32 v = 0; v < viewCount; ++v) {
        const bool camera = v == 0 || (occlusion && v == lateView);
        u64 room = 0;
        if (clusterCulling && (views[v].flags & (gpu::kViewNoCull | gpu::kViewCaustic)) == 0) {
            const u64 most = camera ? s.config.maxClusterCommands : (views[v].flags & gpu::kViewNoNear) != 0 ? s.config.maxClusterCommands >> 1 : smallRoom;
            for (u32 b = 0; b < 4; ++b) {
                views[v].clusterCommands[static_cast<int>(b)] = static_cast<u32>(std::min(s.bucketClusters[b], most));
                room += views[v].clusterCommands[static_cast<int>(b)];
            }
        }
        views[v].commandBase = static_cast<u32>(commandCount);
        views[v].countBase = v * gpu::kCountStride;
        commandCount += drawCount + room;
        const u64 tasks = std::min(room, room / 64 + s.clusteredDraws) + 1;
        if (v == 0) lateClusterTasks = tasks;
        if (v == 0 || !camera) clusterTasks += tasks;
    }
    const u32 occlusionMarks = static_cast<u32>(commandCount);
    auto room = s.ensureCommandCapacity(std::max<u64>(commandCount + (occlusion ? drawCount : 0), 1));
    if (room && clusterCulling) room = s.ensureClusterWork(clusterTasks + lateClusterTasks);
    if (const auto& r = room; !r) {
        log::error("GpuScene: {}", r.error().message);
        s.shadowCache.invalidate(); // no map is drawn after all
        return;
    }
    s.lastShadowMaps = static_cast<u32>(shadowPasses.size());
    s.lastPointShadowMaps = pointShadowMaps;
    s.lastShadowViews = shadowViews;
    s.lastShadowViewsDrawn = shadowViewsDrawn;
    s.lastShadowViewsSplit = shadowViewsSplit;
    s.lastVisibleLights = cameraLightCount;

    auto upload = [&](Buffer& dst, const void* src, usize bytes) {
        if (bytes) std::memcpy(dst.mapped, src, bytes);
        vmaFlushAllocation(s.device.allocator(), dst.allocation, 0, VK_WHOLE_SIZE);
    };
    for (gpu::Light& l : lights) l.color *= pre;
    upload(fb.views, views.data(), views.size() * sizeof(gpu::View));
    upload(fb.lights, lights.data(), lights.size() * sizeof(gpu::Light));
    upload(fb.shadows, shadows.data(), shadows.size() * sizeof(gpu::Shadow));

    // -- Globals.
    const GraphImageDesc& target = graph.desc(color);
    gpu::SceneGlobals g{};
    // TAA jitter: a sub-pixel translation in NDC applied after projection, for
    // rasterization only (culling, clusters, shadows and velocity use the plain matrices).
    const glm::vec2 jitterNdc(2.f * view.jitter.x / static_cast<f32>(target.width),
                              2.f * view.jitter.y / static_cast<f32>(target.height));
    const glm::mat4 jitterMatrix = glm::translate(glm::mat4(1.f), glm::vec3(jitterNdc, 0.f));
    g.viewProj = jitterMatrix * viewProj;
    g.view = view.view;
    g.proj = view.proj;
    g.invViewProj = glm::mat4(glm::inverse(glm::dmat4(g.viewProj)));
    g.viewProjNoJitter = viewProj;
    g.prevViewProj = s.prevViewProj.value_or(viewProj);
    s.prevViewProj = viewProj;
    g.cameraPosition = glm::vec4(cameraPos, 1.f);
    g.viewport = glm::vec4(static_cast<f32>(target.width), static_cast<f32>(target.height),
                           1.f / static_cast<f32>(target.width), 1.f / static_cast<f32>(target.height));
    {
        const f32 zNear = std::max(view.zNear, 1e-3f);
        f32 zFar = view.zFar > 0.f ? std::min(view.zFar, s.config.clusterDepthRange) : s.config.clusterDepthRange;
        zFar = std::max(zFar, zNear * 2.f);
        const f32 logRatio = std::log(zFar / zNear);
        const f32 slices = static_cast<f32>(gpu::kClusterZ);
        g.clusterParams = glm::vec4(zNear, zFar, slices / logRatio, -slices * std::log(zNear) / logRatio);
    }
    g.projParams = glm::vec4(view.proj[0][0], view.proj[1][1], view.proj[3][0], view.proj[3][1]);
    g.cascadeSplits = splits;
    const f32 sky = env.skyIntensity * pre;
    g.skyZenith = glm::vec4(env.zenithColor * sky, sky);
    g.skyHorizon = glm::vec4(env.horizonColor * sky, std::cos(env.sunDiskAngle));
    g.skyGround = glm::vec4(env.groundColor * sky, 0.f);
    g.ambientSky = glm::vec4(env.ambientSkyColor * env.ambientIntensity * pre, 0.f);
    g.ambientGround = glm::vec4(env.ambientGroundColor * env.ambientIntensity * pre, 0.f);
    g.exposure = glm::vec4(pre, env.emissiveLuminance * pre, 0.f, 0.f);
    g.shadowParams = glm::vec4(sh.normalBias, sh.filterRadius, std::clamp(sh.cascadeFade, 0.f, 1.f), 0.f);
    g.vertices = s.vertexBuffer.address();
    g.draws = fb.draws.address;
    g.materials = fb.materials.address;
    g.commands = s.commands.address;
    g.counts = s.counts.address;
    g.views = fb.views.address;
    g.lights = fb.lights.address;
    g.shadows = fb.shadows.address;
    g.clusterLights = s.clusterLights.address;
    g.clusterCounts = s.clusterCounts.address;
    g.drawCount = drawCount;
    g.viewCount = viewCount;
    g.lightCount = cameraLightCount; // the clusters' lights; captures add theirs after
    g.directionalCount = directionalCount;
    g.cascadeCount = cascadeCount;
    g.sunShadowLight = sunShadowLight;
    g.flags = ortho ? gpu::kSceneOrthographic : 0u;
    g.debugView = static_cast<u32>(view.debugView);
    const TextureRecord* skyTex = s.textures.get(env.skyTexture);
    g.skyMode = env.sky == SkyMode::None         ? gpu::kSkyNone
                : env.sky == SkyMode::Texture && skyTex ? gpu::kSkyTexture
                                                         : gpu::kSkyProcedural;
    g.skyTexture = skyTex ? packTexture(skyTex->image.sampledIndex, static_cast<BindlessIndex>(DefaultSampler::LinearRepeat))
                          : gpu::kNoTexture;
    g.shadowSampler = s.shadowSampler.index;
    g.sunLight = mainLight >= 0 ? static_cast<u32>(mainLight) : gpu::kNoIndex;
    // What the sky shows. (With a moon, neither is seen through the ground.)
    if (sunIndex >= 0 && (moonIndex < 0 || skyLights[0].toward.y > -0.03f)) {
        g.sunDiskColor = glm::vec4(skyLights[0].color, 0.f);
    }
    g.sunDisk = glm::vec4(glm::normalize(skyLights[0].toward), sunIndex >= 0 ? 1.f : 0.f);
    g.moonDisk = glm::vec4(glm::normalize(skyLights[1].toward),
                           moonIndex >= 0 && skyLights[1].toward.y > -0.03f ? std::cos(std::clamp(env.moonDiskAngle, 1e-4f, 1.f)) : 2.f);
    g.moonDiskColor = glm::vec4(skyLights[1].color, std::max(env.moonEarthshine, 0.f));
    const TextureRecord* moonTex = s.textures.get(env.moonTexture);
    g.moonTexture = moonTex ? packTexture(moonTex->image.sampledIndex, static_cast<BindlessIndex>(DefaultSampler::LinearClamp)) : gpu::kNoTexture;
    std::copy(s.bucketOffset.begin(), s.bucketOffset.end(), g.bucketOffset);

    // -- Image-based lighting. The maps hold the sky relative to its intensity, so they
    // are refiltered only when its colors or texture change.
    const bool environmentOn =
        env.ambient == AmbientMode::Environment && g.skyMode != gpu::kSkyNone && s.ensureEnvironmentMaps();
    bool refilterEnvironment = false;
    f32 panoramaLod = 0.f;
    if (environmentOn) {
        const u32 res = s.env.source.extent.width;
        u64 key = 0;
        auto mix = [&key](u64 v) { key ^= v + 0x9e3779b97f4a7c15ull + (key << 6) + (key >> 2); };
        auto mixFloat = [&mix](f32 f) {
            u32 bits = 0;
            std::memcpy(&bits, &f, sizeof(bits));
            mix(bits);
        };
        mix(g.skyMode);
        if (g.skyMode == gpu::kSkyTexture) {
            // The panorama level whose texels match the capture's (a face spans a
            // quarter of the panorama's width).
            panoramaLod = std::max(0.f, std::log2(static_cast<f32>(skyTex->image.extent.width) / (4.f * res)));
            mix(skyTex->image.id);
            mixFloat(panoramaLod);
        } else {
            for (const glm::vec3& c : {env.zenithColor, env.horizonColor, env.groundColor}) {
                mixFloat(c.x);
                mixFloat(c.y);
                mixFloat(c.z);
            }
        }
        refilterEnvironment = !s.env.valid || s.env.key != key;
        // The probes captured this sky's light: capture them again with the new one.
        if (refilterEnvironment && s.env.valid && view.probes.recaptureOnSkyChange) {
            s.probePool.forEach([&](ReflectionProbeHandle h, const Impl::ProbeRecord&) { s.queueProbe(h); });
        }
        s.env.skyShValid = s.env.skyShValid && !refilterEnvironment;
        s.env.key = key;
        s.env.valid = true;
    }
    const u32 specularMips = environmentOn ? s.env.specular.mipLevels : 1u;
    g.environment = glm::vec4(env.skyIntensity * pre * std::max(env.environmentIntensity, 0.f),
                              static_cast<f32>(specularMips - 1), 0.f, 0.f);
    g.environmentSH = environmentOn ? s.env.sh.address : 0;
    g.environmentCube = environmentOn ? s.env.specular.sampledIndex : gpu::kNoIndex;
    g.brdfLut = environmentOn ? s.env.brdfLut.sampledIndex : gpu::kNoIndex;
    g.ambientMode = environmentOn ? gpu::kAmbientEnvironment : gpu::kAmbientHemisphere;
    g.sheenLut = s.sheenLut.sampledIndex;
    g.time = view.time;
    s.lastEnvironmentLighting = environmentOn;

    // -- Reflection probes to blend: captured ones whose volume reaches into the view, by
    // priority, then smaller volumes first (the first takes its weight, the next what is
    // left). They replace the environment, so they need it on.
    s.lastVisibleProbes = 0;
    if (view.probes.enabled && environmentOn && s.probeImages.sh.valid()) {
        struct Candidate {
            i32 priority;
            f32 volume;
            gpu::Probe probe;
        };
        std::vector<Candidate> candidates;
        const f32 probeLod = static_cast<f32>(s.probeMipCount() - 1);
        s.probePool.forEach([&](ReflectionProbeHandle h, const Impl::ProbeRecord& p) {
            if (!p.ready) return;
            const glm::mat4& t = p.desc.transform;
            const glm::vec3 axes(glm::length(glm::vec3(t[0])), glm::length(glm::vec3(t[1])), glm::length(glm::vec3(t[2])));
            if (glm::any(glm::lessThanEqual(axes, glm::vec3(1e-6f)))) return;
            const f32 blend = std::max(p.desc.blendDistance, 0.f);
            if (!sphereInFrustum(cameraPlanes, Sphere(glm::vec3(t[3]), glm::length(axes) + blend))) return;
            const glm::mat4 inv = glm::inverse(t);
            gpu::Probe gp{};
            for (int r = 0; r < 3; ++r) gp.worldToLocal[r] = glm::vec4(inv[0][r], inv[1][r], inv[2][r], inv[3][r]);
            gp.extent = glm::vec4(axes, blend);
            gp.capture = glm::vec4(glm::vec3(t[3]) + p.desc.captureOffset,
                                   std::max(p.desc.intensity, 0.f) * pre / std::max(p.capturePre, 1e-30f));
            gp.cube = p.specular.sampledIndex;
            gp.flags = (p.desc.shape == ReflectionProbeShape::Ellipsoid ? gpu::kProbeSphere : 0u) |
                       (p.desc.parallax ? gpu::kProbeParallax : 0u);
            gp.lodScale = probeLod;
            gp.sh = h.index;
            candidates.push_back({p.desc.priority, axes.x * axes.y * axes.z, gp});
        });
        std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
            return a.priority != b.priority ? a.priority > b.priority : a.volume < b.volume;
        });
        if (candidates.size() > s.config.maxReflectionProbes) candidates.resize(s.config.maxReflectionProbes);
        auto* out = static_cast<gpu::Probe*>(fb.probes.mapped);
        for (usize i = 0; i < candidates.size(); ++i) out[i] = candidates[i].probe;
        vmaFlushAllocation(s.device.allocator(), fb.probes.allocation, 0, VK_WHOLE_SIZE);
        s.lastVisibleProbes = static_cast<u32>(candidates.size());
    }
    g.probes = fb.probes.address;
    g.probeSH = s.probeImages.sh.valid() ? s.probeImages.sh.address : 0;
    g.probeCount = s.lastVisibleProbes;

    // -- Global illumination: what shading reads, what the rays read, and one that is off.
    const bool giScreenOn = giOn && gis.halfResolution && prepass && s.gi->ensureScreen({target.width, target.height});
    {
        gpu::Gi blocks[3]{};
        const u64 list = fb.gi.address + sizeof(blocks) + sizeof(gpu::GiScreen);
        if (giOn || rayReflections) {
            std::memcpy(static_cast<u8*>(fb.gi.mapped) + sizeof(blocks) + sizeof(gpu::GiScreen), giLights.data(), giLights.size() * sizeof(u32));
        }
        if (giOn) {
            s.gi->prepare({.settings = gis,
                           .camera = glm::dvec3(cameraPos),
                           .preExposure = pre,
                           .indices = s.indexBuffer.address(),
                           .lights = list,
                           .localLights = giLocalLights,
                           .tlas = s.rayScene->address(),
                           .frame = static_cast<u32>(frame.frameIndex)},
                          blocks);
            // Reflection probes captured before the grids held light show rooms lit by the
            // sky's ambient light: capture them again.
            if (s.gi->takeSettled()) {
                s.probePool.forEach([&](ReflectionProbeHandle h, const Impl::ProbeRecord&) { s.queueProbe(h); });
            }
        }
        if (rayReflections) {
            // Without global illumination, too: cascadeCount stays 0.
            blocks[0].indices = s.indexBuffer.address();
            blocks[0].lights = list;
            blocks[0].localLightCount = giLocalLights;
            blocks[0].tlas = s.rayScene->address();
            blocks[0].vegetation = view.reflections.vegetation ? 1u : 0u;
        }
        std::memcpy(fb.gi.mapped, blocks, sizeof(blocks));
        if (giScreenOn) {
            const gpu::GiScreen screen = s.gi->screen();
            std::memcpy(static_cast<u8*>(fb.gi.mapped) + sizeof(blocks), &screen, sizeof(screen));
            g.giScreen = fb.gi.address + sizeof(blocks);
        }
        vmaFlushAllocation(s.device.allocator(), fb.gi.allocation, 0, VK_WHOLE_SIZE);
        g.gi = fb.gi.address;
    }

    // -- Volumetric fog.
    const VolumetricFogSettings& fs = view.fog;
    const bool fogView = view.debugView == SceneDebugView::Lit || view.debugView == SceneDebugView::FogTransmittance;
    const bool fogOn = fs.enabled && fogView && s.ensureFogImages();
    const bool fogGridOn = fogOn && giOn && s.ensureFogLightGrid();
    const bool fogColumnsOn = fogOn && fs.skipHidden && prepass && s.ensureFogColumns();
    gpu::Fog fog{};
    const glm::uvec3 fogGrid = glm::max(s.config.fogGrid, glm::uvec3(1));
    s.lastFogVolumes = 0;
    if (fogOn) {
        f32 range = std::max(fs.range, 0.1f);
        if (view.zFar > 0.f) range = std::min(range, std::max(view.zFar, 0.1f));
        // Fog volumes that reach into the froxel range, nearest first.
        std::vector<std::pair<f32, gpu::FogVolume>> candidates;
        s.fogPool.forEach([&](FogVolumeHandle, const FogVolumeDesc& v) {
            if (v.density <= 0.f && glm::all(glm::lessThanEqual(v.emission, glm::vec3(0.f)))) return;
            const Sphere b = fogVolumeBounds(v);
            if (!sphereInFrustum(cameraPlanes, b)) return;
            const glm::vec3 center(b);
            const f32 viewZ = -(view.view * glm::vec4(center, 1.f)).z;
            if (viewZ - b.w > range) return;
            candidates.emplace_back(glm::length(center - cameraPos) - b.w, toGpuFogVolume(v, pre));
        });
        std::sort(candidates.begin(), candidates.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        if (candidates.size() > s.config.maxFogVolumes) candidates.resize(s.config.maxFogVolumes);
        s.lastFogVolumes = static_cast<u32>(candidates.size());
        auto* volumes = reinterpret_cast<gpu::FogVolume*>(static_cast<u8*>(fb.fog.mapped) + sizeof(gpu::Fog));
        for (usize i = 0; i < candidates.size(); ++i) volumes[i] = candidates[i].second;

        const u32 write = s.fogWrite;
        const u32 read = write ^ 1u;
        const f32 blend = std::clamp(fs.temporalBlend, 0.f, 0.98f);
        fog.invView = invView;
        fog.prevView = s.fogPrevView;
        fog.albedo = glm::clamp(fs.albedo, 0.f, 1.f);
        fog.density = std::max(fs.density, 0.f);
        fog.baseHeight = fs.baseHeight;
        fog.heightFalloff = std::max(fs.heightFalloff, 0.f);
        fog.anisotropy = std::clamp(fs.anisotropy, -0.99f, 0.99f);
        fog.ambientScale = std::max(fs.ambientScale, 0.f);
        // A new point inside each froxel every frame (Halton 2, 3, 5); the history blend
        // integrates them. Without history, sample the centers.
        const u32 j = static_cast<u32>(frame.frameIndex % 16) + 1;
        fog.jitter = blend > 0.f ? glm::vec3(halton(j, 2), halton(j, 3), halton(j, 5)) : glm::vec3(0.5f);
        fog.range = range;
        fog.prevRange = s.fogPrevRange;
        fog.historyWeight = s.fogHistoryValid && !view.resetHistory ? blend : 0.f;
        fog.historyScale = s.fogPrevPreExposure > 0.f ? pre / s.fogPrevPreExposure : 1.f;
        fog.maxDistance = std::max(fs.maxDistance, range);
        fog.grid = fogGrid;
        fog.flags = gpu::kFogEnabled | (fs.shadows ? gpu::kFogShadows : 0u) |
                    (fs.localLights ? gpu::kFogLocalLights : 0u);
        fog.scatterOut = s.fogScatter[write].storageIndex;
        fog.historyIn = s.fogScatter[read].sampledIndex;
        fog.scatterIn = s.fogScatter[write].sampledIndex;
        fog.integratedOut = s.fogIntegrated.storageIndex;
        fog.integrated = s.fogIntegrated.sampledIndex;
        fog.volumeCount = static_cast<u32>(candidates.size());
        fog.lightGrid = fogGridOn ? s.fogLightGrid.sampledIndex : gpu::kNoIndex;
        fog.lightGridOut = fogGridOn ? s.fogLightGrid.storageIndex : gpu::kNoIndex;
        fog.volumes = fb.fog.address + sizeof(gpu::Fog);
        fog.columns = fogColumnsOn ? s.fogColumns[write].address : 0;
        fog.prevColumns = s.fogColumnsValid ? s.fogColumns[read].address : 0;
        fog.depthParams = {view.proj[2][2], view.proj[2][3], view.proj[3][2], view.proj[3][3]};
        s.fogColumnsValid = fogColumnsOn;

        s.fogPrevView = view.view;
        s.fogPrevRange = range;
        s.fogPrevPreExposure = pre;
        s.fogHistoryValid = true;
    } else {
        s.fogHistoryValid = false;
    }
    std::memcpy(fb.fog.mapped, &fog, sizeof(fog));
    vmaFlushAllocation(s.device.allocator(), fb.fog.allocation, 0, VK_WHOLE_SIZE);
    g.fog = fb.fog.address;
    std::memcpy(fb.caustics.mapped, &caustics, sizeof(caustics));
    vmaFlushAllocation(s.device.allocator(), fb.caustics.allocation, 0, VK_WHOLE_SIZE);
    g.caustics = fb.caustics.address;
    g.causticLight = causticLight;

    // -- Wind and ocean.
    bool windMapOn = false;
    Image windMapWritten;
    {
        const glm::vec2 w = view.wind.vector();
        g.wind = glm::vec4(w.x, w.y, std::max(view.wind.speed, 0.f), std::clamp(view.wind.gustStrength, 0.f, 1.f));
        g.gustSize = std::max(view.wind.gustSize, 0.1f);
        g.windTurbulence = std::clamp(view.wind.turbulence, 0.f, 1.f);
        g.windDetailDistance = std::max(view.wind.detailDistance, 0.f);
        g.windEye = glm::vec4(cameraPos, 1.f);
        // Last frame's wind and time, for the motion vectors of swaying vegetation.
        g.prevWind = s.prevWind.value_or(g.wind);
        g.prevTime = s.prevWind ? s.prevTime : view.time;
        // The map of its field. It moves by whole texels, so that a point reads the same between
        // the same texels while the camera moves.
        g.windMap = g.prevWindMap = gpu::kNoIndex;
        windMapOn = view.wind.map && g.wind.z > 0.f && s.windDraws > 0 && s.ensureWindMaps();
        if (windMapOn) {
            const f64 texel = static_cast<f64>(g.gustSize) / Impl::kWindMapTexels;
            const f64 half = 0.5 * Impl::kWindMapSize;
            const glm::dvec2 corner = (glm::floor(glm::dvec2(cameraPos.x, cameraPos.z) / texel) - half) * texel;
            g.windWindow = glm::vec4(glm::vec2(corner), static_cast<f32>(1.0 / (texel * Impl::kWindMapSize)), 0.f);
            const u32 write = s.windMapIndex;
            g.windMap = s.windMap[write].sampledIndex;
            if (!s.prevWind) { // nothing before: as if it had been the same
                g.prevWindMap = g.windMap;
                g.prevWindWindow = g.windWindow;
            } else if (s.windMapValid) {
                g.prevWindMap = s.windMap[write ^ 1u].sampledIndex;
                g.prevWindWindow = s.windWindow;
            }
            windMapWritten = s.windMap[write];
            s.windMapIndex ^= 1u;
            s.windWindow = g.windWindow;
        }
        s.windMapValid = windMapOn;
        s.prevWind = g.wind;
        s.prevTime = view.time;
        const OceanWaves& ow = s.oceanWaves;
        gpu::Ocean ocean{};
        ocean.cascadeCount = std::min(ow.cascadeCount, gpu::kOceanMaxCascades);
        for (u32 c = 0; c < ocean.cascadeCount; ++c) {
            ocean.patchSize[c] = std::max(ow.patchSize[c], 1e-3f);
            ocean.displacement[c] = s.resolveTexture(ow.displacement[c]);
            ocean.derivatives[c] = s.resolveTexture(ow.derivatives[c]);
            if (ocean.displacement[c] == gpu::kNoTexture || ocean.derivatives[c] == gpu::kNoTexture) {
                ocean.cascadeCount = 0; // a texture is gone: draw the surface plain
                break;
            }
        }
        ocean.absorption = glm::max(ow.absorption, glm::vec3(0.f));
        ocean.level = ow.level;
        ocean.scattering = glm::max(ow.scattering, glm::vec3(0.f));
        ocean.foamColor = glm::max(ow.foamColor, glm::vec3(0.f));
        ocean.texels = static_cast<f32>(std::max(ow.texels, 1u));
        ocean.lodSpacing = std::max(ow.lodSpacing, 1e-3f);
        ocean.lodGrowth = std::max(ow.lodGrowth, 0.f);
        ocean.crestGlow = std::max(ow.crestGlow, 0.f);
        const OceanShoreWaves& sw = ow.shore;
        ocean.shoreField = ocean.cascadeCount > 0 ? s.resolveTexture(sw.field) : gpu::kNoTexture;
        ocean.shoreDisplacement = s.resolveTexture(sw.displacement);
        ocean.shoreDerivatives = s.resolveTexture(sw.derivatives);
        if (ocean.shoreDisplacement == gpu::kNoTexture || ocean.shoreDerivatives == gpu::kNoTexture)
            ocean.shoreField = gpu::kNoTexture;
        ocean.shoreRegion = {sw.fieldMin, 1.f / glm::max(sw.fieldSize, glm::vec2(1e-3f))};
        ocean.shoreWindow = {sw.windowCenter, 1.f / std::max(sw.windowSize, 1e-3f), 0.f};
        for (int c = 0; c < 4; ++c) ocean.shoreDepth[c] = std::max(sw.fadeDepth[c], 1e-3f);
        ocean.shoreFoamScale = std::max(sw.foamScale, 1e-2f);
        s.lastOceanActive = ocean.cascadeCount > 0;
        std::memcpy(fb.ocean.mapped, &ocean, sizeof(ocean));
        vmaFlushAllocation(s.device.allocator(), fb.ocean.allocation, 0, VK_WHOLE_SIZE);
        g.ocean = fb.ocean.address;
    }

    // -- Clouds.
    bool cloudsOn = false;
    if (view.clouds.enabled && view.debugView == SceneDebugView::Lit) {
        if (!s.clouds) s.clouds = std::make_unique<CloudRenderer>(s.renderer, s.config.colorFormat, s.config.velocityFormat);
        const TextureRecord* map = s.textures.get(view.clouds.map.texture);
        std::array<CloudRenderer::FrameInput::Light, 2> cloudLights;
        u32 cloudLightCount = 0;
        if (mainLight >= 0) cloudLights[cloudLightCount++] = skyLights[mainLight == sunIndex ? 0 : 1];
        if (sunIndex >= 0 && moonIndex >= 0) cloudLights[cloudLightCount++] = skyLights[mainLight == sunIndex ? 1 : 0];
        g.clouds = s.clouds->prepare({.settings = view.clouds,
                                      .wind = view.wind,
                                      .invViewProjNoJitter = glm::mat4(glm::inverse(glm::dmat4(viewProj))),
                                      .camera = cameraPos,
                                      .screen = {target.width, target.height},
                                      .time = view.time,
                                      .preExposure = pre,
                                      .frame = static_cast<u32>(frame.frameIndex),
                                      .slot = frame.frameSlot,
                                      .map = map ? map->image.sampledIndex : gpu::kNoIndex,
                                      .cut = view.resetHistory,
                                      .lights = cloudLights,
                                      .lightCount = cloudLightCount,
                                      .light = g.sunLight,
                                      .skySH = !environmentOn ? 0 : view.clouds.lightEnvironment ? s.env.skySh.address : s.env.sh.address,
                                      .environment = environmentOn && view.clouds.lightEnvironment});
        cloudsOn = g.clouds != 0;
    } else if (s.clouds) {
        s.clouds->skipped();
    }
    s.cloudsLastFrame = cloudsOn;
    // The ambient light with the clouds in it: computed anew each time a turn around the camera is
    // complete. The sky alone is kept beside it, for the light inside the clouds.
    const bool cloudsInEnvironment = cloudsOn && environmentOn && view.clouds.lightEnvironment;
    bool filterSky = false;
    if (environmentOn) {
        refilterEnvironment |= cloudsInEnvironment != s.env.withClouds || (cloudsInEnvironment && s.clouds->cubeDue());
        s.env.withClouds = cloudsInEnvironment;
        filterSky = cloudsInEnvironment && !s.env.skyShValid;
        refilterEnvironment |= filterSky;
        s.env.skyShValid |= filterSky;
        // Probes captured under another sky.
        if (cloudsInEnvironment && view.probes.recaptureOnSkyChange && std::abs(s.clouds->sunlight() - s.probeSunlight) > 0.15f) {
            s.probeSunlight = s.clouds->sunlight();
            s.probePool.forEach([&](ReflectionProbeHandle h, const Impl::ProbeRecord&) { s.queueProbe(h); });
        }
    }

    // -- Reflection probe captures: the camera's globals seen from the capture point, with
    // one light cluster that every pixel reads (the local lights nearest the capture
    // point that reach it), its own sun shadow in place of the cascades, the sky's
    // ambient light (no probes), and no fog or caustics.
    const u64 probeStride = s.probeGlobalsStride();
    if (!probeCaptures.empty()) {
        const f32 res = static_cast<f32>(s.probeResolution());
        for (usize k = 0; k < probeCaptures.size(); ++k) {
            const ProbeCapture& c = probeCaptures[k];
            const u64 offset = k * probeStride;
            gpu::SceneGlobals cg = g;
            cg.view = glm::translate(glm::mat4(1.f), -c.position);
            cg.proj = c.proj;
            cg.viewProj = cg.viewProjNoJitter = cg.prevViewProj = views[c.firstView].viewProj;
            cg.invViewProj = glm::mat4(glm::inverse(glm::dmat4(cg.viewProj)));
            cg.cameraPosition = glm::vec4(c.position, 1.f);
            // viewport.zw and the slice scale and bias at 0: every fragment is in cluster 0.
            cg.viewport = glm::vec4(res, res, 0.f, 0.f);
            cg.clusterParams = glm::vec4(1.f, 2.f, 0.f, 0.f);
            cg.projParams = glm::vec4(c.proj[0][0], c.proj[1][1], 0.f, 0.f);
            cg.cascadeSplits = glm::vec4(1e30f);
            cg.flags = gpu::kSceneCapture;
            cg.debugView = 0;
            cg.lightCount = static_cast<u32>(lights.size());
            cg.fog = fb.probeGlobals.address + Impl::kMaxProbeCaptures * probeStride;
            cg.causticLight = -1;
            cg.probes = 0;
            cg.probeCount = 0;
            cg.giScreen = 0;
            cg.shadows = fb.probeGlobals.address + offset + s.probeShadowsOffset();
            cg.clusterCounts = fb.probeGlobals.address + offset + s.probeClusterOffset();
            cg.clusterLights = cg.clusterCounts + sizeof(u32);
            const f32 reach = std::max(s.probePool.get(c.handle)->desc.captureDistance, 1.f);
            std::vector<std::pair<f32, u32>> near;
            for (u32 i = directionalCount; i < lights.size(); ++i) {
                const Sphere b = lightBounds(lights[i]);
                const f32 d = glm::length(glm::vec3(b) - c.position);
                if (d <= b.w + reach) near.emplace_back(d, i);
            }
            std::sort(near.begin(), near.end());
            if (near.size() > gpu::kClusterMaxLights) near.resize(gpu::kClusterMaxLights);
            std::vector<gpu::Shadow> captureShadows = shadows;
            if (c.hasShadow && !captureShadows.empty()) {
                captureShadows[0] = c.shadow; // the sun's light owns entry 0 (the first cascade)
                cg.cascadeCount = 1;
            } else {
                cg.cascadeCount = 0;
                cg.sunShadowLight = -1;
            }
            auto* base = static_cast<u8*>(fb.probeGlobals.mapped) + offset;
            std::memcpy(base, &cg, sizeof(cg));
            if (!captureShadows.empty()) {
                std::memcpy(base + s.probeShadowsOffset(), captureShadows.data(),
                            captureShadows.size() * sizeof(gpu::Shadow));
            }
            auto* cluster = reinterpret_cast<u32*>(base + s.probeClusterOffset());
            cluster[0] = static_cast<u32>(near.size());
            for (usize i = 0; i < near.size(); ++i) cluster[1 + i] = near[i].second;
        }
        vmaFlushAllocation(s.device.allocator(), fb.probeGlobals.allocation, 0, VK_WHOLE_SIZE);
    }

    std::memcpy(fb.globals.mapped, &g, sizeof(g));
    vmaFlushAllocation(s.device.allocator(), fb.globals.allocation, 0, VK_WHOLE_SIZE);

    // -- Passes.
    const GraphBuffer counts = graph.importBuffer("scene counts", s.counts);
    const GraphBuffer commands = graph.importBuffer("scene commands", s.commands);
    const GraphBuffer readback = graph.importBuffer("scene readback", fb.readback);
    const GraphBuffer clusterLights = graph.importBuffer("scene cluster lights", s.clusterLights);
    const GraphBuffer clusterCounts = graph.importBuffer("scene cluster counts", s.clusterCounts);
    std::vector<GraphImage> shadowTargets;
    for (const ShadowPass& sp : shadowPasses) shadowTargets.push_back(graph.importImage("shadow map", sp.image));

    const gpu::ScenePush basePush{fb.globals.address, 0, 0, gpu::kNoIndex, 0};
    const VkBuffer countsBuffer = s.counts.buffer;
    const VkBuffer commandsBuffer = s.commands.buffer;
    const VkBuffer indexBuffer = s.indexBuffer.buffer().buffer;
    const std::array<u32, 10> bucketOffset = s.bucketOffset;
    // Where a bucket's commands start in each view, and how many there can be.
    struct BucketCommands {
        std::array<u32, kBucketCount> start, room;
    };
    const auto layout = std::make_shared<std::vector<BucketCommands>>(viewCount);
    for (u32 v = 0; v < viewCount; ++v) {
        u32 clusterRoom = 0;
        for (u32 b = 0; b < kBucketCount; ++b) {
            const u32 own = b < 4 ? views[v].clusterCommands[static_cast<int>(b)] : 0;
            (*layout)[v].start[b] = views[v].commandBase + bucketOffset[b] + clusterRoom;
            (*layout)[v].room[b] = bucketOffset[b + 1] - bucketOffset[b] + own;
            clusterRoom += own;
        }
    }
    const u32 countBytes = (viewCount + (occlusion ? 1 : 0)) * gpu::kCountStride * sizeof(u32);

    // -- Occlusion culling: the cameras to test from, last frame's and this one's.
    gpu::CullPush cullPush{}, cullLatePush{};
    GraphBuffer occlusionPyramid;
    s.occlusionLastFrame = occlusion;
    if (occlusion) {
        occlusionPyramid = graph.importBuffer("scene occlusion pyramid", s.occlusionPyramid);
        gpu::CullPush& now = cullLatePush;
        for (int r = 0; r < 3; ++r) now.viewRows[r] = glm::row(view.view, r);
        now.proj = glm::vec4(view.proj[0][0], view.proj[1][1], jitterNdc.x, jitterNdc.y);
        now.proj.z += ortho ? view.proj[3][0] : -view.proj[2][0];
        now.proj.w += ortho ? view.proj[3][1] : -view.proj[2][1];
        now.depth = glm::vec2(view.proj[2][2], view.proj[3][2]);
        now.size = depthSize;
        now.levels = 0;
        Impl::occlusionLevels(depthSize, [&](u32, glm::uvec2, u32) { ++now.levels; });
        now.flags = gpu::kCullOcclusion | (ortho ? gpu::kCullOrthographic : 0u);
        now.pyramid = s.occlusionPyramid.address;
        cullPush = s.occlusionValid && !view.resetHistory ? s.occlusionCamera : now;
        cullPush.flags |= (s.occlusionValid && !view.resetHistory ? gpu::kCullHistory : 0u) |
                          (opaquePrepass ? gpu::kCullOpaque : 0u) | (maskedPrepass ? gpu::kCullMasked : 0u);
        s.occlusionCamera = now;
        now.lateView = lateView;
        now.globals = fb.globals.address;
    }
    s.occlusionValid = occlusion;
    cullPush.globals = fb.globals.address;
    cullPush.marks = cullLatePush.marks = occlusionMarks;
    GraphBuffer clusterWork;
    if (clusterCulling) {
        clusterWork = graph.importBuffer("scene cluster tasks", s.clusterWork);
        for (gpu::CullPush* p : {&cullPush, &cullLatePush}) {
            p->flags |= gpu::kCullClusters;
            p->clusterWork = s.clusterWork.address;
            p->lateTasks = static_cast<u32>(clusterTasks);
            p->lateView = lateView;
        }
        cullLatePush.flags |= gpu::kCullLate;
    }
    // The tasks that csCull or csCullLate left.
    auto addClusterPass = [&, pso = s.cullClustersPso, buffer = s.clusterWork.buffer](const char* name, const gpu::CullPush& push) {
        const bool late = (push.flags & gpu::kCullLate) != 0;
        graph.addComputePass(
            name,
            [&](PassBuilder& b) {
                b.buffer(clusterWork, BufferAccess::StorageReadWrite, ShaderStages::Compute);
                b.buffer(clusterWork, BufferAccess::Indirect);
                b.buffer(counts, BufferAccess::StorageReadWrite, ShaderStages::Compute);
                b.buffer(commands, BufferAccess::StorageReadWrite, ShaderStages::Compute);
                if (occlusion) b.buffer(occlusionPyramid, BufferAccess::StorageRead, ShaderStages::Compute);
            },
            [pso, buffer, push, late](PassContext& ctx) {
                ctx.bindPipeline(pso);
                ctx.pushConstants(push);
                vkCmdDispatchIndirect(ctx.cmd(), buffer, late ? sizeof(gpu::ClusterWork) : 0);
            });
    };

    for (const bool skyOnly : {true, false}) {
        // First the sky alone, for the light inside the clouds; then they are computed; then all of it.
        if (!skyOnly && cloudsOn) s.clouds->addLightPasses(graph, fb.globals.address);
        if (skyOnly ? !filterSky : !refilterEnvironment) continue;
        // The maps live outside the graph: this pass orders its own work and leaves them
        // readable by every later fragment and compute shader.
        if (!skyOnly) ++s.environmentUpdates;
        struct EnvWork {
            VkImage source, specular, lut;
            u32 sourceMips, specularMips, res, samples, shLevel;
            BindlessIndex sourceSampled, lutStorage;
            std::vector<BindlessIndex> sourceStorage, specularStorage;
            bool makeLut;
            f32 panoramaLod;
            bool sky;
            BindlessIndex cloudCube;
            PipelineHandle capture, downsample, prefilter, sh, brdf;
            u64 globals, shAddress;
        };
        auto w = std::make_shared<EnvWork>();
        w->source = s.env.source.image;
        w->specular = s.env.specular.image;
        w->lut = s.env.brdfLut.image;
        w->sourceMips = s.env.source.mipLevels;
        w->specularMips = s.env.specular.mipLevels;
        w->res = s.env.source.extent.width;
        w->samples = std::max(s.config.environmentSamples, 1u);
        w->shLevel = 0;
        while ((w->res >> w->shLevel) > 32 && w->shLevel + 1 < w->sourceMips) ++w->shLevel; // SH reads <= 32^2 per face
        w->sourceSampled = s.env.source.sampledIndex;
        w->lutStorage = s.env.brdfLut.storageIndex;
        for (const ImageView& v : s.env.sourceMips) w->sourceStorage.push_back(v.index);
        for (const ImageView& v : s.env.specularMips) w->specularStorage.push_back(v.index);
        w->makeLut = !s.env.lutReady;
        s.env.lutReady = true;
        w->panoramaLod = panoramaLod;
        w->capture = s.envCapturePso;
        w->downsample = s.envDownsamplePso;
        w->prefilter = s.envPrefilterPso;
        w->sh = s.envShPso;
        w->brdf = s.envLutPso;
        w->globals = fb.globals.address;
        w->shAddress = skyOnly ? s.env.skySh.address : s.env.sh.address;
        w->sky = skyOnly;
        w->cloudCube = !skyOnly && cloudsInEnvironment ? s.clouds->cube() : gpu::kNoIndex;
        graph.addComputePass("scene: environment", [](PassBuilder&) {}, [w](PassContext& ctx) {
            const EnvWork& e = *w;
            VkCommandBuffer cmd = ctx.cmd();
            constexpr VkPipelineStageFlags2 kCompute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            constexpr VkPipelineStageFlags2 kReaders = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | kCompute;
            constexpr VkAccessFlags2 kWrite = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            constexpr VkAccessFlags2 kSampled = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
            auto barrier = [cmd](VkImage image, u32 baseMip, u32 mips, u32 layers, VkImageLayout from, VkImageLayout to,
                                 VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess, VkPipelineStageFlags2 dstStage,
                                 VkAccessFlags2 dstAccess) {
                VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
                b.srcStageMask = srcStage;
                b.srcAccessMask = srcAccess;
                b.dstStageMask = dstStage;
                b.dstAccessMask = dstAccess;
                b.oldLayout = from;
                b.newLayout = to;
                b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b.image = image;
                b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, baseMip, mips, 0, layers};
                VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                di.imageMemoryBarrierCount = 1;
                di.pImageMemoryBarriers = &b;
                vkCmdPipelineBarrier2(cmd, &di);
            };
            gpu::EnvironmentPush push{};
            push.globals = e.globals;
            push.sh = e.shAddress;

            if (e.makeLut) {
                barrier(e.lut, 0, 1, 1, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_NONE, 0,
                        kCompute, kWrite);
                ctx.bindPipeline(e.brdf);
                push.target = e.lutStorage;
                push.size = kBrdfLutSize;
                ctx.pushConstants(push);
                ctx.dispatchFor(kBrdfLutSize, kBrdfLutSize, 1, 8, 8, 1);
                barrier(e.lut, 0, 1, 1, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, kCompute,
                        kWrite, kReaders, kSampled);
            }

            // The sky into mip 0, then the mip chain. Earlier frames may still read the
            // maps: wait for their shaders before overwriting.
            barrier(e.source, 0, e.sourceMips, 6, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, kReaders, 0,
                    kCompute, kWrite | VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
            ctx.bindPipeline(e.capture);
            push.target = e.sourceStorage[0];
            push.size = e.res;
            push.lod = e.panoramaLod;
            push.source = e.cloudCube;
            ctx.pushConstants(push);
            ctx.dispatchFor(e.res, e.res, 6, 8, 8, 1);
            ctx.bindPipeline(e.downsample);
            for (u32 m = 1; m < e.sourceMips; ++m) {
                barrier(e.source, m - 1, 1, 6, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, kCompute, kWrite,
                        kCompute, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
                push.source = e.sourceStorage[m - 1];
                push.target = e.sourceStorage[m];
                push.size = std::max(e.res >> m, 1u);
                ctx.pushConstants(push);
                ctx.dispatchFor(push.size, push.size, 6, 8, 8, 1);
            }
            barrier(e.source, 0, e.sourceMips, 6, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    kCompute, kWrite, kCompute, kSampled);

            // Reflections, one roughness step per mip, and the SH irradiance.
            push.source = e.sourceSampled;
            if (!e.sky) {
                barrier(e.specular, 0, e.specularMips, 6, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, kReaders, 0,
                        kCompute, kWrite);
                ctx.bindPipeline(e.prefilter);
                push.sourceSize = e.res;
                push.sampleCount = e.samples;
                for (u32 m = 0; m < e.specularMips; ++m) {
                    push.target = e.specularStorage[m];
                    push.size = std::max(e.res >> m, 1u);
                    push.roughness = e.specularMips > 1 ? static_cast<f32>(m) / static_cast<f32>(e.specularMips - 1) : 0.f;
                    ctx.pushConstants(push);
                    ctx.dispatchFor(push.size, push.size, 6, 8, 8, 1);
                }
            }
            ctx.bindPipeline(e.sh);
            push.size = std::max(e.res >> e.shLevel, 1u);
            push.lod = static_cast<f32>(e.shLevel);
            ctx.pushConstants(push);
            ctx.dispatch(1);
            if (!e.sky) {
                barrier(e.specular, 0, e.specularMips, 6, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        kCompute, kWrite, kReaders, kSampled);
            }
            VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            mb.srcStageMask = kCompute;
            mb.srcAccessMask = kWrite;
            mb.dstStageMask = kReaders;
            mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
            VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            di.memoryBarrierCount = 1;
            di.pMemoryBarriers = &mb;
            vkCmdPipelineBarrier2(cmd, &di);
        });
    }

    graph.addTransferPass(
        "scene: reset counts", [&](PassBuilder& b) { b.buffer(counts, BufferAccess::TransferDst); },
        [countsBuffer, countBytes](PassContext& ctx) { vkCmdFillBuffer(ctx.cmd(), countsBuffer, 0, countBytes, 0); });
    if (clusterCulling) {
        graph.addTransferPass(
            "scene: reset counts", [&](PassBuilder& b) { b.buffer(clusterWork, BufferAccess::TransferDst); },
            [buffer = s.clusterWork.buffer](PassContext& ctx) {
                const std::array<gpu::ClusterWork, 2> none{{{{gpu::kClusterTaskRow, 0, 1}, 0}, {{gpu::kClusterTaskRow, 0, 1}, 0}}};
                vkCmdUpdateBuffer(ctx.cmd(), buffer, 0, sizeof(none), none.data());
            });
    }

    if (windMapOn) {
        // Like the skinned vertices, read by every pass that places vertices: it lives outside the
        // graph, and this pass orders its own write.
        graph.addComputePass("scene: wind", [](PassBuilder&) {},
                             [image = windMapWritten.image, target = windMapWritten.storageIndex, pso = s.windPso,
                              globals = fb.globals.address](PassContext& ctx) {
            auto barrier = [&](VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess, VkPipelineStageFlags2 dstStage,
                               VkAccessFlags2 dstAccess, VkImageLayout from, VkImageLayout to) {
                VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
                b.srcStageMask = srcStage;
                b.srcAccessMask = srcAccess;
                b.dstStageMask = dstStage;
                b.dstAccessMask = dstAccess;
                b.oldLayout = from;
                b.newLayout = to;
                b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b.image = image;
                b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                di.imageMemoryBarrierCount = 1;
                di.pImageMemoryBarriers = &b;
                vkCmdPipelineBarrier2(ctx.cmd(), &di);
            };
            constexpr VkPipelineStageFlags2 kReaders = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
                                                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                                                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            barrier(kReaders, 0, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
            ctx.bindPipeline(pso);
            ctx.pushConstants(gpu::WindPush{globals, target, Impl::kWindMapSize});
            ctx.dispatchFor(Impl::kWindMapSize, Impl::kWindMapSize);
            barrier(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, kReaders,
                    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        });
    }

    if (!skinJobs.empty() || !supplied.empty()) {
        // The posed ranges live outside the graph, read by every pass that pulls vertices:
        // this pass orders its own writes against earlier frames' readers and later ones.
        graph.addComputePass("scene: skinning", [](PassBuilder&) {}, [jobs = std::move(skinJobs), copies = std::move(supplied), from = fb.supplied.buffer, to = s.vertexBuffer.buffer().buffer, pso = s.skinPso](
                                                                         PassContext& ctx) {
            auto barrier = [&ctx](VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess, VkPipelineStageFlags2 dstStage,
                                  VkAccessFlags2 dstAccess) {
                VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
                mb.srcStageMask = srcStage;
                mb.srcAccessMask = srcAccess;
                mb.dstStageMask = dstStage;
                mb.dstAccessMask = dstAccess;
                VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                di.memoryBarrierCount = 1;
                di.pMemoryBarriers = &mb;
                vkCmdPipelineBarrier2(ctx.cmd(), &di);
            };
            constexpr VkPipelineStageFlags2 kCompute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            constexpr VkAccessFlags2 kReadWrite = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            constexpr VkPipelineStageFlags2 kCopy = VK_PIPELINE_STAGE_2_COPY_BIT;
            barrier(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT, kCompute | kCopy,
                    kReadWrite | VK_ACCESS_2_TRANSFER_WRITE_BIT);
            if (!copies.empty()) vkCmdCopyBuffer(ctx.cmd(), from, to, static_cast<u32>(copies.size()), copies.data());
            if (!jobs.empty()) ctx.bindPipeline(pso);
            for (const gpu::SkinPush& job : jobs) {
                ctx.pushConstants(job);
                ctx.dispatch((job.count + 63) / 64);
            }
            barrier(kCompute | kCopy, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT);
        });
    }

    if (buildRayScene) {
        // After the skinning, whose vertices it reads; orders its own work.
        graph.addComputePass("scene: acceleration structures", [](PassBuilder&) {},
                             [build = std::move(buildRayScene)](PassContext& ctx) { build(ctx.cmd()); });
    }
    if (giOn) s.gi->addPasses(graph, fb.globals.address, fb.readback.buffer, s.giCountsOffset());

    if (drawCount > 0) {
        const PipelineHandle cull = s.cullPso;
        graph.addComputePass(
            "scene: cull",
            [&](PassBuilder& b) {
                b.buffer(counts, BufferAccess::StorageReadWrite, ShaderStages::Compute);
                b.buffer(commands, BufferAccess::StorageWrite, ShaderStages::Compute);
                if (clusterCulling) b.buffer(clusterWork, BufferAccess::StorageReadWrite, ShaderStages::Compute);
                if (occlusion) b.buffer(occlusionPyramid, BufferAccess::StorageRead, ShaderStages::Compute);
            },
            [cull, cullPush, drawCount, rows = occlusion ? lateView : viewCount](PassContext& ctx) {
                ctx.bindPipeline(cull);
                ctx.pushConstants(cullPush);
                ctx.dispatch((drawCount + 63) / 64, rows);
            });
        if (clusterCulling) addClusterPass("scene: cull clusters", cullPush);
    }

    const PipelineHandle clusterPso = s.clusterPso;
    graph.addComputePass(
        "scene: light clusters",
        [&](PassBuilder& b) {
            b.buffer(clusterLights, BufferAccess::StorageWrite, ShaderStages::Compute);
            b.buffer(clusterCounts, BufferAccess::StorageWrite, ShaderStages::Compute);
        },
        [clusterPso, basePush](PassContext& ctx) {
            ctx.bindPipeline(clusterPso);
            ctx.pushConstants(basePush);
            ctx.dispatch((gpu::kClusterCount + 63) / 64);
        });

    // Indirect-count draws of one view's buckets [first, last). `background` is the
    // sampled index of the refraction background, or kNoIndex.
    auto drawBuckets = [=](PassContext& ctx, u32 viewIndex, u32 first, u32 last, auto&& pipelineFor,
                           u32 background = gpu::kNoIndex, u32 layer = 0, u32 backgroundDepth = gpu::kNoIndex,
                           u64 globals = 0) {
        for (u32 bucket = first; bucket < last; ++bucket) {
            if (bucketOffset[bucket + 1] == bucketOffset[bucket]) continue;
            ctx.bindPipeline(pipelineFor(bucket));
            gpu::ScenePush push = basePush;
            if (globals != 0) push.globals = globals;
            push.bucket = bucket;
            push.view = viewIndex;
            push.background = background;
            push.layer = layer;
            push.backgroundDepth = backgroundDepth;
            push.clouds = cloudsOn && globals == 0 && first >= 4 ? 1u : 0u; // drawn after the clouds
            ctx.pushConstants(push);
            vkCmdDrawIndexedIndirectCount(
                ctx.cmd(), commandsBuffer, u64((*layout)[viewIndex].start[bucket]) * sizeof(gpu::DrawCommand), countsBuffer,
                (viewIndex * gpu::kCountStride + bucket) * sizeof(u32), (*layout)[viewIndex].room[bucket], sizeof(gpu::DrawCommand));
        }
    };

    // The camera's draws: those of view 0, then the late ones.
    auto drawCameraBuckets = [=](PassContext& ctx, u32 first, u32 last, auto&& pipelineFor, u32 background = gpu::kNoIndex,
                                 u32 backgroundDepth = gpu::kNoIndex) {
        // Blended and transmissive draws are all late ones.
        if (!occlusion || first < 4) drawBuckets(ctx, 0, first, last, pipelineFor, background, 0, backgroundDepth);
        if (occlusion) drawBuckets(ctx, lateView, first, last, pipelineFor, background, 0, backgroundDepth);
    };

    // Draw `faces` of a shadow map into `into`; those in `cleared` start empty, the others
    // keep what they hold.
    auto drawShadowFaces = [&](const ShadowPass& pass, GraphImage into, const std::vector<ShadowPass::Face>& faces, u32 cleared) {
        const bool layered = pass.layers > 1;
        const bool clearAll = cleared == (1u << pass.layers) - 1u;
        const VkExtent2D extent{pass.image.extent.width, pass.image.extent.height};
        const PipelineHandle pso = layered ? s.shadowLayeredPso : s.shadowPso;
        const PipelineHandle maskedPso = layered ? s.shadowMaskedLayeredPso : s.shadowMaskedPso;
        graph.addGraphicsPass(
            pass.name,
            [&](PassBuilder& b) {
                b.depth(into, clearAll ? LoadOp::Clear : LoadOp::Load, 0.f, true);
                b.buffer(commands, BufferAccess::Indirect);
                b.buffer(counts, BufferAccess::Indirect);
            },
            [=](PassContext& ctx) {
                if (!clearAll && cleared != 0) {
                    VkClearAttachment clear{VK_IMAGE_ASPECT_DEPTH_BIT, 0, {}};
                    clear.clearValue.depthStencil = {0.f, 0};
                    std::array<VkClearRect, 6> rects;
                    u32 count = 0;
                    for (u32 f = 0; f < 6; ++f) {
                        if ((cleared >> f) & 1u) rects[count++] = {{{0, 0}, extent}, f, 1};
                    }
                    vkCmdClearAttachments(ctx.cmd(), 1, &clear, count, rects.data());
                }
                if (drawCount == 0) return;
                vkCmdBindIndexBuffer(ctx.cmd(), indexBuffer, 0, VK_INDEX_TYPE_UINT32);
                // Opaque and masked buckets only; the cull pass skipped blended and
                // transmissive draws. A cube map draws each face's view into its layer.
                for (const ShadowPass::Face& face : faces) {
                    drawBuckets(ctx, face.view, 0, 4, [&](u32 bucket) { return bucket < 2 ? pso : maskedPso; },
                                gpu::kNoIndex, face.layer);
                }
            });
    };
    for (usize p = 0; p < shadowPasses.size(); ++p) {
        const ShadowPass& pass = shadowPasses[p];
        if (pass.faces.empty()) continue; // what it holds is up to date
        if (pass.work.over != 0) {
            const GraphImage base = graph.importImage("shadow base", pass.base);
            if (!pass.baseFaces.empty()) drawShadowFaces(pass, base, pass.baseFaces, pass.work.base);
            graph.addTransferPass(
                pass.name,
                [&](PassBuilder& b) {
                    b.transferSrc(base);
                    b.transferDst(shadowTargets[p]);
                },
                [from = pass.base.image, to = pass.image.image, over = pass.work.over,
                 extent = pass.image.extent](PassContext& ctx) {
                    std::array<VkImageCopy, 6> regions{};
                    u32 count = 0;
                    for (u32 f = 0; f < 6; ++f) {
                        if (((over >> f) & 1u) == 0) continue;
                        VkImageCopy& r = regions[count++];
                        r.srcSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, f, 1};
                        r.dstSubresource = r.srcSubresource;
                        r.extent = extent;
                    }
                    vkCmdCopyImage(ctx.cmd(), from, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, to,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, count, regions.data());
                });
        }
        drawShadowFaces(pass, shadowTargets[p], pass.faces, pass.work.whole);
    }

    // Reflection probe captures, after the shadow maps they read: the six faces in one
    // layered pass, then filtered like the sky (passes/environment.slang) into the probe's
    // cube and SH slot, before anything shades with them.
    if (!probeCaptures.empty()) {
        const GraphImage probeColor = graph.importImage("reflection probe capture", s.probeImages.capture);
        const GraphImage probeDepth = graph.importImage("reflection probe capture depth", s.probeImages.depth);
        const u32 res = s.probeResolution();
        f32 probePanoramaLod = 0.f;
        if (g.skyMode == gpu::kSkyTexture && skyTex) {
            probePanoramaLod = std::max(0.f, std::log2(static_cast<f32>(skyTex->image.extent.width) / (4.f * res)));
        }
        for (usize k = 0; k < probeCaptures.size(); ++k) {
            const ProbeCapture& c = probeCaptures[k];
            const Impl::ProbeRecord* rec = s.probePool.get(c.handle);
            const u64 captureGlobals = fb.probeGlobals.address + k * probeStride;
            const u32 firstView = c.firstView;
            const auto psos = s.meshPsos.probePso;
            const std::array<PipelineHandle, 4> probePsos{psos[0], psos[1], psos[2], psos[3]};
            graph.addGraphicsPass(
                "scene: probe capture",
                [&](PassBuilder& b) {
                    b.color(probeColor, LoadOp::Clear, glm::vec4(0.f));
                    b.depth(probeDepth, LoadOp::Clear, 0.f, true);
                    b.buffer(commands, BufferAccess::Indirect);
                    b.buffer(counts, BufferAccess::Indirect);
                    for (GraphImage img : shadowTargets) b.sampled(img, ShaderStages::Fragment);
                },
                [=](PassContext& ctx) {
                    if (drawCount == 0) return;
                    vkCmdBindIndexBuffer(ctx.cmd(), indexBuffer, 0, VK_INDEX_TYPE_UINT32);
                    for (u32 f = 0; f < 6; ++f) {
                        drawBuckets(ctx, firstView + f, 0, 4, [&](u32 bucket) { return probePsos[bucket]; },
                                    gpu::kNoIndex, f, gpu::kNoIndex, captureGlobals);
                    }
                });

            struct ProbeWork {
                VkImage source, specular;
                u32 sourceMips, specularMips, res, samples, shLevel;
                BindlessIndex capture, depth, sourceSampled;
                std::vector<BindlessIndex> sourceStorage, specularStorage;
                f32 panoramaLod;
                PipelineHandle copy, downsample, prefilter, sh;
                u64 globals, shAddress;
            };
            auto w = std::make_shared<ProbeWork>();
            w->source = s.probeImages.source.image;
            w->specular = rec->specular.image;
            w->sourceMips = s.probeImages.source.mipLevels;
            w->specularMips = rec->specular.mipLevels;
            w->res = res;
            w->samples = std::max(s.config.environmentSamples, 1u);
            w->shLevel = 0;
            while ((w->res >> w->shLevel) > 32 && w->shLevel + 1 < w->sourceMips) ++w->shLevel;
            w->capture = s.probeImages.capture.sampledIndex;
            w->depth = s.probeImages.depth.sampledIndex;
            w->sourceSampled = s.probeImages.source.sampledIndex;
            for (const ImageView& v : s.probeImages.sourceMips) w->sourceStorage.push_back(v.index);
            for (const ImageView& v : rec->specularMips) w->specularStorage.push_back(v.index);
            w->panoramaLod = probePanoramaLod;
            w->copy = s.probeCopyPso;
            w->downsample = s.envDownsamplePso;
            w->prefilter = s.envPrefilterPso;
            w->sh = s.envShPso;
            w->globals = fb.globals.address;
            w->shAddress = s.probeImages.sh.address + u64(c.handle.index) * 9 * sizeof(glm::vec4);
            graph.addComputePass(
                "scene: probe filter",
                [&](PassBuilder& b) {
                    b.sampled(probeColor, ShaderStages::Compute);
                    b.sampled(probeDepth, ShaderStages::Compute);
                },
                [w](PassContext& ctx) {
                    // The source and the probe's cube live outside the graph: this pass
                    // orders its own work, like the environment's.
                    const ProbeWork& e = *w;
                    VkCommandBuffer cmd = ctx.cmd();
                    constexpr VkPipelineStageFlags2 kCompute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                    constexpr VkPipelineStageFlags2 kReaders = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | kCompute;
                    constexpr VkAccessFlags2 kWrite = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                    constexpr VkAccessFlags2 kRead = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
                    constexpr VkAccessFlags2 kSampled = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
                    auto barrier = [cmd](VkImage image, u32 baseMip, u32 mips, VkImageLayout from, VkImageLayout to,
                                         VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
                                         VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess) {
                        VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
                        b.srcStageMask = srcStage;
                        b.srcAccessMask = srcAccess;
                        b.dstStageMask = dstStage;
                        b.dstAccessMask = dstAccess;
                        b.oldLayout = from;
                        b.newLayout = to;
                        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                        b.image = image;
                        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, baseMip, mips, 0, 6};
                        VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                        di.imageMemoryBarrierCount = 1;
                        di.pImageMemoryBarriers = &b;
                        vkCmdPipelineBarrier2(cmd, &di);
                    };
                    gpu::EnvironmentPush push{};
                    push.globals = e.globals;
                    push.sh = e.shAddress;

                    // The capture (and the sky where nothing was drawn) into mip 0, then the chain.
                    barrier(e.source, 0, e.sourceMips, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, kCompute, 0,
                            kCompute, kWrite | kRead);
                    ctx.bindPipeline(e.copy);
                    push.source = e.capture;
                    push.depth = e.depth;
                    push.target = e.sourceStorage[0];
                    push.size = e.res;
                    push.lod = e.panoramaLod;
                    ctx.pushConstants(push);
                    ctx.dispatchFor(e.res, e.res, 6, 8, 8, 1);
                    ctx.bindPipeline(e.downsample);
                    for (u32 m = 1; m < e.sourceMips; ++m) {
                        barrier(e.source, m - 1, 1, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, kCompute, kWrite,
                                kCompute, kRead);
                        push.source = e.sourceStorage[m - 1];
                        push.target = e.sourceStorage[m];
                        push.size = std::max(e.res >> m, 1u);
                        ctx.pushConstants(push);
                        ctx.dispatchFor(push.size, push.size, 6, 8, 8, 1);
                    }
                    barrier(e.source, 0, e.sourceMips, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                            kCompute, kWrite, kCompute, kSampled);

                    // The reflections, one roughness step per mip, and the SH irradiance.
                    // Earlier frames may still read the cube: wait for their shaders.
                    barrier(e.specular, 0, e.specularMips, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, kReaders,
                            0, kCompute, kWrite);
                    ctx.bindPipeline(e.prefilter);
                    push.source = e.sourceSampled;
                    push.sourceSize = e.res;
                    push.sampleCount = e.samples;
                    push.lod = 0.f;
                    for (u32 m = 0; m < e.specularMips; ++m) {
                        push.target = e.specularStorage[m];
                        push.size = std::max(e.res >> m, 1u);
                        push.roughness =
                            e.specularMips > 1 ? static_cast<f32>(m) / static_cast<f32>(e.specularMips - 1) : 0.f;
                        ctx.pushConstants(push);
                        ctx.dispatchFor(push.size, push.size, 6, 8, 8, 1);
                    }
                    ctx.bindPipeline(e.sh);
                    push.size = std::max(e.res >> e.shLevel, 1u);
                    push.lod = static_cast<f32>(e.shLevel);
                    ctx.pushConstants(push);
                    ctx.dispatch(1);
                    barrier(e.specular, 0, e.specularMips, VK_IMAGE_LAYOUT_GENERAL,
                            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, kCompute, kWrite, kReaders, kSampled);
                    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
                    mb.srcStageMask = kCompute;
                    mb.srcAccessMask = kWrite;
                    mb.dstStageMask = kReaders;
                    mb.dstAccessMask = kRead;
                    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                    di.memoryBarrierCount = 1;
                    di.pMemoryBarriers = &mb;
                    vkCmdPipelineBarrier2(cmd, &di);
                });
        }
        s.probeCaptures += static_cast<u32>(probeCaptures.size());
    }
    s.lastProbeCaptures = static_cast<u32>(probeCaptures.size());

    // Caustics: the light's depth maps, its view of the transmissive surfaces, then the
    // photons and their resolve.
    GraphImage causticDepthOpaque, causticDepthFront, causticMap, causticVolume;
    if (causticsOn) {
        const Impl::CausticImages& ci = s.causticImages;
        causticDepthOpaque = graph.importImage("caustic opaque depth", ci.depthOpaque);
        causticDepthFront = graph.importImage("caustic front depth", ci.depthFront);
        const GraphImage depthBack = graph.importImage("caustic back depth", ci.depthBack);
        const GraphImage frontNormal = graph.importImage("caustic front normals", ci.frontNormal);
        const GraphImage frontTint = graph.importImage("caustic front tint", ci.frontTint);
        const GraphImage frontDraw = graph.importImage("caustic front draws", ci.frontDraw);
        const GraphImage backNormal = graph.importImage("caustic back normals", ci.backNormal);
        causticMap = graph.importImage("caustic map", ci.map);
        causticVolume = graph.importImage("caustic volume", ci.volume);
        const GraphBuffer accumMap = graph.importBuffer("caustic photon sums", s.causticAccumMap);
        const GraphBuffer accumVolume = graph.importBuffer("caustic volume photon sums", s.causticAccumVolume);
        const u32 cv = shadowViewCount; // the caustic view
        const PipelineHandle depthPso = s.causticDepthPso;
        const PipelineHandle depthMaskedPso = s.causticDepthMaskedPso;
        const PipelineHandle emitPso[2] = {s.causticEmitPso[0], s.causticEmitPso[1]};
        const PipelineHandle backPso = s.causticBackPso;
        const PipelineHandle photonPso = s.causticPhotonPso;
        const PipelineHandle resolveMapPso = s.causticResolveMapPso;
        const PipelineHandle resolveVolumePso = s.causticResolveVolumePso;
        const bool volumetric = (caustics.flags & gpu::kCausticsVolumetric) != 0;
        const u32 res = caustics.resolution;
        const glm::uvec3 grid = caustics.volumeGrid;
        graph.addGraphicsPass(
            "scene: caustic depth",
            [&](PassBuilder& b) {
                b.depth(causticDepthOpaque, LoadOp::Clear, 0.f, true);
                b.buffer(commands, BufferAccess::Indirect);
                b.buffer(counts, BufferAccess::Indirect);
            },
            [=](PassContext& ctx) {
                vkCmdBindIndexBuffer(ctx.cmd(), indexBuffer, 0, VK_INDEX_TYPE_UINT32);
                drawBuckets(ctx, cv, 0, 4, [&](u32 bucket) { return bucket < 2 ? depthPso : depthMaskedPso; });
            });
        const VkImage opaqueImage = ci.depthOpaque.image;
        const VkImage frontImage = ci.depthFront.image;
        const VkImage backImage = ci.depthBack.image;
        graph.addTransferPass(
            "scene: caustic depth copy",
            [&](PassBuilder& b) {
                b.transferSrc(causticDepthOpaque);
                b.transferDst(causticDepthFront);
                b.transferDst(depthBack);
            },
            [=](PassContext& ctx) {
                VkImageCopy region{};
                region.srcSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
                region.dstSubresource = region.srcSubresource;
                region.extent = {res, res, 1};
                for (VkImage dst : {frontImage, backImage}) {
                    vkCmdCopyImage(ctx.cmd(), opaqueImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
                }
            });
        graph.addGraphicsPass(
            "scene: caustic emitters",
            [&](PassBuilder& b) {
                b.color(frontNormal, LoadOp::Clear, glm::vec4(0.f));
                b.color(frontTint, LoadOp::Clear, glm::vec4(0.f));
                b.color(frontDraw, LoadOp::Clear, glm::vec4(0.f));
                b.depth(causticDepthFront, LoadOp::Load, 0.f, true);
                b.buffer(commands, BufferAccess::Indirect);
                b.buffer(counts, BufferAccess::Indirect);
            },
            [=](PassContext& ctx) {
                vkCmdBindIndexBuffer(ctx.cmd(), indexBuffer, 0, VK_INDEX_TYPE_UINT32);
                drawBuckets(ctx, cv, 6, 8, [&](u32 bucket) { return emitPso[bucket - 6]; });
            });
        graph.addGraphicsPass(
            "scene: caustic back faces",
            [&](PassBuilder& b) {
                b.color(backNormal, LoadOp::Clear, glm::vec4(0.f));
                b.depth(depthBack, LoadOp::Load, 0.f, true);
                b.buffer(commands, BufferAccess::Indirect);
                b.buffer(counts, BufferAccess::Indirect);
            },
            [=](PassContext& ctx) {
                vkCmdBindIndexBuffer(ctx.cmd(), indexBuffer, 0, VK_INDEX_TYPE_UINT32);
                // Single-sided volumes only: a double-sided surface has no inside.
                drawBuckets(ctx, cv, 6, 7, [&](u32) { return backPso; });
            });
        const VkBuffer accumMapBuffer = s.causticAccumMap.buffer;
        const VkBuffer accumVolumeBuffer = s.causticAccumVolume.buffer;
        graph.addTransferPass(
            "scene: caustic clear",
            [&](PassBuilder& b) {
                b.buffer(accumMap, BufferAccess::TransferDst);
                b.buffer(accumVolume, BufferAccess::TransferDst);
            },
            [=](PassContext& ctx) {
                vkCmdFillBuffer(ctx.cmd(), accumMapBuffer, 0, VK_WHOLE_SIZE, 0);
                if (volumetric) vkCmdFillBuffer(ctx.cmd(), accumVolumeBuffer, 0, VK_WHOLE_SIZE, 0);
            });
        graph.addComputePass(
            "scene: caustic photons",
            [&](PassBuilder& b) {
                b.sampled(causticDepthOpaque, ShaderStages::Compute);
                b.sampled(causticDepthFront, ShaderStages::Compute);
                b.sampled(depthBack, ShaderStages::Compute);
                b.sampled(frontNormal, ShaderStages::Compute);
                b.sampled(frontTint, ShaderStages::Compute);
                b.sampled(frontDraw, ShaderStages::Compute);
                b.sampled(backNormal, ShaderStages::Compute);
                b.buffer(accumMap, BufferAccess::StorageReadWrite, ShaderStages::Compute);
                b.buffer(accumVolume, BufferAccess::StorageReadWrite, ShaderStages::Compute);
            },
            [=](PassContext& ctx) {
                ctx.bindPipeline(photonPso);
                ctx.pushConstants(basePush);
                ctx.dispatchFor(res, res, 1, 8, 8, 1);
            });
        graph.addComputePass(
            "scene: caustic resolve",
            [&](PassBuilder& b) {
                b.sampled(causticDepthOpaque, ShaderStages::Compute);
                b.buffer(accumMap, BufferAccess::StorageRead, ShaderStages::Compute);
                b.buffer(accumVolume, BufferAccess::StorageRead, ShaderStages::Compute);
                b.storageWrite(causticMap, ShaderStages::Compute);
                b.storageWrite(causticVolume, ShaderStages::Compute);
            },
            [=](PassContext& ctx) {
                ctx.bindPipeline(resolveMapPso);
                ctx.pushConstants(basePush);
                ctx.dispatchFor(res, res, 1, 8, 8, 1);
                if (volumetric) {
                    ctx.bindPipeline(resolveVolumePso);
                    ctx.pushConstants(basePush);
                    ctx.dispatchFor(grid.x, grid.y, grid.z, 8, 8, 1);
                }
            });
    }

    // Subsurface scattering: opaque and masked subsurface materials write the light they
    // scatter (and their draw index) to two more targets, spread by the subsurface pass.
    // Debug views other than Lit and Subsurface show no scattered light.
    const bool subsurfaceOn = view.subsurface.enabled && s.subsurfaceDraws > 0 && drawCount > 0 &&
                              (view.debugView == SceneDebugView::Lit || view.debugView == SceneDebugView::Subsurface);
    s.subsurfaceLastFrame = subsurfaceOn;
    GraphImage subsurfaceScatter, subsurfaceDraw;
    if (subsurfaceOn) {
        const GraphImageDesc& cd = graph.desc(color);
        subsurfaceScatter = graph.createImage(
            "scene subsurface scatter", {.format = kSubsurfaceScatterFormat, .width = cd.width, .height = cd.height});
        subsurfaceDraw = graph.createImage("scene subsurface draws",
                                           {.format = kSubsurfaceDrawFormat, .width = cd.width, .height = cd.height});
    }
    // Screen-space reflections: opaque and masked surfaces write their normal and the
    // reflectance of their ambient specular term (with their roughness) to two more
    // targets, for the reflection passes after the subsurface pass.
    const bool reflectionsOn = s.reflectionsAvailable && view.reflections.enabled && drawCount > 0 &&
                               (view.debugView == SceneDebugView::Lit || view.debugView == SceneDebugView::Reflections);
    GraphImage reflectionNormal, reflectionWeight;
    if (reflectionsOn) {
        const GraphImageDesc& cd = graph.desc(color);
        reflectionNormal = graph.createImage("scene reflection normal",
                                             {.format = kReflectionNormalFormat, .width = cd.width, .height = cd.height});
        reflectionWeight = graph.createImage("scene reflection weight",
                                             {.format = kReflectionWeightFormat, .width = cd.width, .height = cd.height});
    }
    std::array<PipelineHandle, kBucketCount> psos;
    std::copy(std::begin(s.meshPsos.drawPso), std::end(s.meshPsos.drawPso), psos.begin());
    std::array<PipelineHandle, kBucketCount> opaquePsos = psos;
    const PipelineHandle* opaqueVariant = subsurfaceOn && reflectionsOn ? s.meshPsos.subsurfaceReflectionDrawPso
                                          : reflectionsOn               ? s.meshPsos.reflectionDrawPso
                                          : subsurfaceOn                ? s.meshPsos.subsurfaceDrawPso
                                                                        : nullptr;
    if (opaqueVariant) std::copy(opaqueVariant, opaqueVariant + 4, opaquePsos.begin());
    // The depth prepass: the vertex shader (and the masked buckets' alpha test) only, then
    // shading at depth EQUAL without discard, so hidden layers are rejected before shading.
    {
        const u32 variant = subsurfaceOn && reflectionsOn ? 3 : reflectionsOn ? 2 : subsurfaceOn ? 1 : 0;
        const auto& equal = s.meshPsos.equalPso[variant];
        if (opaquePrepass) std::copy(equal, equal + 2, opaquePsos.begin());
        if (maskedPrepass) std::copy(equal, equal + 2, opaquePsos.begin() + 2);
    }
    const PipelineHandle skyPso = subsurfaceOn && reflectionsOn ? s.subsurfaceReflectionSkyPso
                                  : reflectionsOn               ? s.reflectionSkyPso
                                  : subsurfaceOn                ? s.subsurfaceSkyPso
                                                                : s.skyPso;
    const bool drawSky = g.skyMode != gpu::kSkyNone;
    const std::optional<glm::vec4> clearColor = view.clearColor;
    const bool clearDepth = view.clearDepth;
    auto bucketsUsed = [&](u32 first, u32 last) { return drawCount > 0 && bucketOffset[last] > bucketOffset[first]; };
    GraphImage fogIntegrated; // made after the depth prepass, below
    std::array<GraphImage, 7> giScreen; // likewise
    auto giScreenReads = [&](PassBuilder& b) {
        if (giScreenOn)
            for (GraphImage img : giScreen) b.sampled(img, ShaderStages::Fragment);
    };
    // Fragment-stage reads every shading pass makes.
    auto shadingReads = [&](PassBuilder& b) {
        b.buffer(commands, BufferAccess::Indirect);
        b.buffer(counts, BufferAccess::Indirect);
        b.buffer(clusterLights, BufferAccess::StorageRead, ShaderStages::Fragment);
        b.buffer(clusterCounts, BufferAccess::StorageRead, ShaderStages::Fragment);
        for (GraphImage img : shadowTargets) b.sampled(img, ShaderStages::Fragment);
        if (fogIntegrated.valid()) b.sampled(fogIntegrated, ShaderStages::Fragment);
        giScreenReads(b);
        if (causticsOn) {
            b.sampled(causticDepthOpaque, ShaderStages::Fragment);
            b.sampled(causticDepthFront, ShaderStages::Fragment);
            b.sampled(causticMap, ShaderStages::Fragment);
        }
    };
    s.opaquePrepassLastFrame = opaquePrepass;
    s.maskedPrepassLastFrame = maskedPrepass;
    if (prepass) {
        std::array<PipelineHandle, 4> depthPsos;
        std::copy(std::begin(s.meshPsos.depthPso), std::end(s.meshPsos.depthPso), depthPsos.begin());
        auto addPrepass = [&](const char* name, u32 viewIndex, bool clear) {
            graph.addGraphicsPass(
                name,
                [&](PassBuilder& b) {
                    b.depth(depth, clear ? LoadOp::Clear : LoadOp::Load, 0.f, true);
                    b.buffer(commands, BufferAccess::Indirect);
                    b.buffer(counts, BufferAccess::Indirect);
                },
                [=](PassContext& ctx) {
                    vkCmdBindIndexBuffer(ctx.cmd(), indexBuffer, 0, VK_INDEX_TYPE_UINT32);
                    drawBuckets(ctx, viewIndex, opaquePrepass ? 0 : 2, maskedPrepass ? 4 : 2,
                                [&](u32 bucket) { return depthPsos[bucket]; });
                });
        };
        addPrepass("scene: depth prepass", 0, clearDepth);
        if (occlusion) {
            graph.addComputePass(
                "scene: occlusion pyramid",
                [&](PassBuilder& b) {
                    b.sampled(depth, ShaderStages::Compute);
                    b.buffer(occlusionPyramid, BufferAccess::StorageReadWrite, ShaderStages::Compute);
                },
                [=, pso = s.occlusionPyramidPso, address = s.occlusionPyramid.address](PassContext& ctx) {
                    ctx.bindPipeline(pso);
                    gpu::OcclusionPyramidPush p{};
                    p.pyramid = address;
                    p.source = ctx.sampledIndex(depth);
                    p.sourceSize = depthSize;
                    Impl::occlusionLevels(depthSize, [&](u32 level, glm::uvec2 size, u32 offset) {
                        if (level > 0) { // each level reads the one before
                            VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
                            mb.srcStageMask = mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                            mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                            mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
                            VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                            di.memoryBarrierCount = 1;
                            di.pMemoryBarriers = &mb;
                            vkCmdPipelineBarrier2(ctx.cmd(), &di);
                        }
                        p.level = level;
                        p.targetSize = size;
                        p.targetOffset = offset;
                        ctx.pushConstants(p);
                        ctx.dispatchFor(size.x, size.y);
                        p.sourceSize = size;
                        p.sourceOffset = offset;
                    });
                });
            graph.addComputePass(
                "scene: cull hidden",
                [&](PassBuilder& b) {
                    b.buffer(occlusionPyramid, BufferAccess::StorageRead, ShaderStages::Compute);
                    b.buffer(counts, BufferAccess::StorageReadWrite, ShaderStages::Compute);
                    b.buffer(commands, BufferAccess::StorageReadWrite, ShaderStages::Compute);
                    if (clusterCulling) b.buffer(clusterWork, BufferAccess::StorageReadWrite, ShaderStages::Compute);
                },
                [pso = s.cullLatePso, cullLatePush, drawCount](PassContext& ctx) {
                    ctx.bindPipeline(pso);
                    ctx.pushConstants(cullLatePush);
                    ctx.dispatch((drawCount + 63) / 64);
                });
            if (clusterCulling) addClusterPass("scene: cull hidden clusters", cullLatePush);
            addPrepass("scene: depth prepass (late)", lateView, false);
        }
    }

    if (giScreenOn) giScreen = s.gi->addScreenPass(graph, fb.globals.address, depth);

    // -- Fog: after the prepass, which tells how much of it can be seen.
    if (fogOn) {
        const u32 write = s.fogWrite;
        s.fogWrite ^= 1u;
        const GraphImage scatter = graph.importImage("fog scatter", s.fogScatter[write]);
        const GraphImage history = graph.importImage("fog history", s.fogScatter[write ^ 1u]);
        fogIntegrated = graph.importImage("fog integrated", s.fogIntegrated);
        // How far each column of froxels is seen: the fog behind that is left out.
        GraphBuffer columns, prevColumns;
        if (fogColumnsOn) {
            columns = graph.importBuffer("fog columns", s.fogColumns[write]);
            graph.addComputePass(
                "scene: fog columns",
                [&](PassBuilder& b) {
                    b.sampled(depth, ShaderStages::Compute);
                    b.buffer(columns, BufferAccess::StorageWrite, ShaderStages::Compute);
                },
                [pso = s.fogColumnsPso, basePush, fogGrid, depth](PassContext& ctx) {
                    gpu::ScenePush push = basePush;
                    push.backgroundDepth = ctx.sampledIndex(depth);
                    ctx.bindPipeline(pso);
                    ctx.pushConstants(push);
                    ctx.dispatchFor(fogGrid.x, fogGrid.y, 1, 8, 8, 1);
                });
            graph.addComputePass(
                "scene: fog column tiles",
                [&](PassBuilder& b) { b.buffer(columns, BufferAccess::StorageReadWrite, ShaderStages::Compute); },
                [tiles = s.fogTilesPso, basePush, fogGrid](PassContext& ctx) {
                    ctx.bindPipeline(tiles);
                    ctx.pushConstants(basePush);
                    ctx.dispatchFor((fogGrid.x + 7) / 8, (fogGrid.y + 7) / 8, 1, 8, 8, 1);
                });
        }
        if (fog.prevColumns != 0) prevColumns = graph.importBuffer("fog columns before", s.fogColumns[write ^ 1u]);
        const PipelineHandle scatterPso = s.fogScatterPso;
        const PipelineHandle integratePso = s.fogIntegratePso;
        GraphImage lightGrid;
        if (fogGridOn) {
            lightGrid = graph.importImage("fog light grid", s.fogLightGrid);
            graph.addComputePass(
                "scene: fog light grid", [&](PassBuilder& b) {
                    b.storageWrite(lightGrid, ShaderStages::Compute);
                    if (columns.valid()) b.buffer(columns, BufferAccess::StorageRead, ShaderStages::Compute);
                },
                [pso = s.fogLightPso, basePush, grid = s.fogLightGridSize()](PassContext& ctx) {
                    ctx.bindPipeline(pso);
                    ctx.pushConstants(basePush);
                    ctx.dispatchFor(grid.x, grid.y, grid.z, 4, 4, 4);
                });
        }
        graph.addComputePass(
            "scene: fog scatter",
            [&](PassBuilder& b) {
                b.storageWrite(scatter, ShaderStages::Compute);
                b.sampled(history, ShaderStages::Compute);
                if (columns.valid()) b.buffer(columns, BufferAccess::StorageRead, ShaderStages::Compute);
                if (prevColumns.valid()) b.buffer(prevColumns, BufferAccess::StorageRead, ShaderStages::Compute);
                if (lightGrid.valid()) b.sampled(lightGrid, ShaderStages::Compute);
                b.buffer(clusterLights, BufferAccess::StorageRead, ShaderStages::Compute);
                b.buffer(clusterCounts, BufferAccess::StorageRead, ShaderStages::Compute);
                for (GraphImage img : shadowTargets) b.sampled(img, ShaderStages::Compute);
                if (causticsOn) {
                    b.sampled(causticDepthOpaque, ShaderStages::Compute);
                    b.sampled(causticDepthFront, ShaderStages::Compute);
                    b.sampled(causticVolume, ShaderStages::Compute);
                }
            },
            [scatterPso, basePush, fogGrid](PassContext& ctx) {
                ctx.bindPipeline(scatterPso);
                ctx.pushConstants(basePush);
                ctx.dispatchFor(fogGrid.x, fogGrid.y, fogGrid.z, 8, 8, 1);
            });
        graph.addComputePass(
            "scene: fog integrate",
            [&](PassBuilder& b) {
                b.sampled(scatter, ShaderStages::Compute);
                if (columns.valid()) b.buffer(columns, BufferAccess::StorageRead, ShaderStages::Compute);
                b.storageWrite(fogIntegrated, ShaderStages::Compute);
            },
            [integratePso, basePush, fogGrid](PassContext& ctx) {
                ctx.bindPipeline(integratePso);
                ctx.pushConstants(basePush);
                ctx.dispatchFor(fogGrid.x, fogGrid.y, 1, 8, 8, 1);
            });
    }
    graph.addGraphicsPass(
        "scene: draw",
        [&](PassBuilder& b) {
            if (clearColor) {
                b.color(color, LoadOp::Clear, *clearColor);
            } else {
                b.color(color, LoadOp::Load);
            }
            b.color(velocity, LoadOp::Clear, glm::vec4(0.f));
            if (subsurfaceOn) {
                b.color(subsurfaceScatter, LoadOp::Clear, glm::vec4(0.f));
                b.color(subsurfaceDraw, LoadOp::Clear, glm::vec4(0.f));
            }
            if (reflectionsOn) {
                b.color(reflectionNormal, LoadOp::Clear, glm::vec4(0.5f, 0.5f, 1.f, 0.f));
                b.color(reflectionWeight, LoadOp::Clear, glm::vec4(0.f));
            }
            b.depth(depth, clearDepth && !prepass ? LoadOp::Clear : LoadOp::Load, 0.f, true);
            shadingReads(b);
        },
        [=](PassContext& ctx) {
            auto pipelineFor = [&](u32 bucket) { return opaquePsos[bucket]; };
            if (drawCount > 0) {
                vkCmdBindIndexBuffer(ctx.cmd(), indexBuffer, 0, VK_INDEX_TYPE_UINT32);
                // Opaque, then masked (after the prepass: depth EQUAL, writes off).
                drawCameraBuckets(ctx, 0, 4, pipelineFor);
            }
            if (drawSky) {
                ctx.bindPipeline(skyPso);
                ctx.pushConstants(basePush);
                vkCmdDraw(ctx.cmd(), 3, 1, 0, 0);
            }
        });

    if (subsurfaceOn) {
        const u32 samples = std::clamp(view.subsurface.samples, 4u, 128u);
        // Rotate the sample pattern per frame only when TAA (jitter) averages frames.
        const u32 rotation = view.jitter != glm::vec2(0.f) ? static_cast<u32>(frame.frameIndex) : 0u;
        graph.addGraphicsPass(
            "scene: subsurface",
            [&](PassBuilder& b) {
                b.color(color, LoadOp::Load);
                b.sampled(subsurfaceScatter, ShaderStages::Fragment);
                b.sampled(subsurfaceDraw, ShaderStages::Fragment);
                b.sampled(depth, ShaderStages::Fragment);
            },
            [=, globals = fb.globals.address, pso = s.subsurfacePso](PassContext& ctx) {
                gpu::SubsurfacePush p{};
                p.globals = globals;
                p.scatter = ctx.sampledIndex(subsurfaceScatter);
                p.draws = ctx.sampledIndex(subsurfaceDraw);
                p.depth = ctx.sampledIndex(depth);
                p.samples = samples;
                p.frame = rotation;
                ctx.bindPipeline(pso);
                ctx.pushConstants(p);
                ctx.drawFullscreen();
            });
    }

    // -- Clouds, over the opaque scene and the sky. What is drawn later puts them in front of
    // itself (iroha/clouds.slang).
    std::array<GraphImage, 2> cloudImages{};
    if (cloudsOn) {
        s.clouds->addPasses(graph, fb.globals.address, color, velocity, depth, fogIntegrated);
        cloudImages = s.clouds->images();
    }
    auto cloudReads = [&](PassBuilder& b, ShaderStages stages) {
        if (!cloudsOn) return;
        for (GraphImage img : cloudImages) b.sampled(img, stages);
    };

    // -- Application passes after the opaque scene (Renderer::passHooks): before the
    // reflections, the refraction background and transparency, which all see them.
    if (PassHooks& hooks = frame.renderer.passHooks(); !hooks.empty(PassHookPoint::AfterOpaque)) {
        const GraphImageDesc& cd = graph.desc(color);
        PassHookContext hc{frame,       view, PassHookPoint::AfterOpaque, color, depth, velocity, {cd.width, cd.height},
                           cd.format,   frame.display, fb.globals.address};
        hooks.run(hc);
    }

    // -- Transparency. Transmissive surfaces refract a mipmapped copy of the opaque scene
    // and sky (the background; rougher surfaces read blurrier levels), then blended
    // surfaces go on top, weighted blended (order-independent) or alpha blended.
    const bool transmissive = bucketsUsed(6, 8);
    const bool blended = bucketsUsed(4, 6);
    const TransparencySettings& ts = view.transparency;
    GraphImage background;
    const bool refractionBackground = ts.refraction && (transmissive || (blended && s.blendedTransmission));
    // Reflections read the same mipmapped copy (rougher surfaces, blurrier levels).
    const auto copyBackground = [&] {
        const GraphImageDesc cd = graph.desc(color);
        const u32 mips = fullMipCount(cd.width, cd.height);
        background = graph.createImage("scene refraction background", {.format = cd.format,
                                                                         .width = cd.width,
                                                                         .height = cd.height,
                                                                         .mipLevels = mips});
        graph.addTransferPass(
            "scene: refraction background",
            [&](PassBuilder& b) {
                b.transferSrc(color);
                b.transferDst(background);
            },
            [color, background, mips](PassContext& ctx) {
                const Image& src = ctx.image(color);
                const Image& dst = ctx.image(background);
                VkCommandBuffer cmd = ctx.cmd();
                // Layout change of levels [base, base + count) between transfers.
                auto barrier = [&](u32 base, u32 count, VkImageLayout from, VkImageLayout to,
                                   VkAccessFlags2 srcAccess, VkAccessFlags2 dstAccess) {
                    VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
                    b.srcStageMask = b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
                    b.srcAccessMask = srcAccess;
                    b.dstAccessMask = dstAccess;
                    b.oldLayout = from;
                    b.newLayout = to;
                    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    b.image = dst.image;
                    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, base, count, 0, 1};
                    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                    di.imageMemoryBarrierCount = 1;
                    di.pImageMemoryBarriers = &b;
                    vkCmdPipelineBarrier2(cmd, &di);
                };
                i32 w = static_cast<i32>(dst.extent.width), h = static_cast<i32>(dst.extent.height);
                VkImageBlit copy{};
                copy.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                copy.srcOffsets[1] = {w, h, 1};
                copy.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                copy.dstOffsets[1] = {w, h, 1};
                vkCmdBlitImage(cmd, src.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst.image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy, VK_FILTER_NEAREST);
                for (u32 m = 1; m < mips; ++m) {
                    barrier(m - 1, 1, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                            VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
                    const i32 nw = std::max(1, w / 2), nh = std::max(1, h / 2);
                    VkImageBlit blit{};
                    blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m - 1, 0, 1};
                    blit.srcOffsets[1] = {w, h, 1};
                    blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, 1};
                    blit.dstOffsets[1] = {nw, nh, 1};
                    vkCmdBlitImage(cmd, dst.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst.image,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);
                    w = nw;
                    h = nh;
                }
                // The graph tracks the whole image as TRANSFER_DST: move the levels read
                // above (all but the last) back.
                if (mips > 1) {
                    barrier(0, mips - 1, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                            VK_ACCESS_2_NONE, VK_ACCESS_2_NONE);
                }
            });
    };
    if (refractionBackground || reflectionsOn) copyBackground();
    const bool hasBackground = background.valid() && refractionBackground;

    // -- Screen-space reflections (passes/reflections.slang): a closest-depth pyramid, a
    // hierarchical march per pixel of the trace resolution, temporal accumulation, then a
    // roughness-aware gather that swaps the environment's share of the ambient specular
    // term for what the rays found.
    s.reflectionsLastFrame = reflectionsOn;
    if (reflectionsOn) {
        const ReflectionSettings& rs = view.reflections;
        const GraphImageDesc& cd = graph.desc(color);
        const glm::uvec2 full{cd.width, cd.height};
        const glm::uvec2 traceSize = rs.halfResolution && !rayReflections ? glm::max((full + 1u) / 2u, glm::uvec2(1u)) : full;
        std::array<GraphImage, kMaxPyramidLevels> pyramid{};
        glm::uvec2 levelSize = full;
        pyramid[0] = depth;
        u32 levels = 1;
        while (levels < kMaxPyramidLevels && (levelSize.x > 1 || levelSize.y > 1)) {
            const glm::uvec2 next = (levelSize + 1u) / 2u;
            const GraphImage src = pyramid[levels - 1];
            const GraphImage dst = graph.createImage("scene depth pyramid",
                                                     {.format = kDepthPyramidFormat, .width = next.x, .height = next.y});
            pyramid[levels] = dst;
            graph.addComputePass(
                "scene: depth pyramid",
                [&](PassBuilder& b) {
                    b.sampled(src, ShaderStages::Compute);
                    b.storageWrite(dst, ShaderStages::Compute);
                },
                [src, dst, srcSize = levelSize, next, pso = s.depthPyramidPso](PassContext& ctx) {
                    gpu::DepthPyramidPush p{};
                    p.source = ctx.sampledIndex(src);
                    p.target = ctx.storageIndex(dst);
                    p.sourceSize = srcSize;
                    p.targetSize = next;
                    ctx.bindPipeline(pso);
                    ctx.pushConstants(p);
                    ctx.dispatchFor(next.x, next.y);
                });
            levelSize = next;
            ++levels;
        }
        s.reflectionSize = traceSize;
        s.reflectionLevels = levels;

        gpu::ReflectionPush base{};
        base.globals = fb.globals.address;
        base.levels = levels;
        base.colorLevels = graph.desc(background).mipLevels;
        base.size = traceSize;
        // Under TAA a different pixel of each 2 x 2 is traced each frame.
        base.frame = view.jitter != glm::vec2(0.f) ? static_cast<u32>(frame.frameIndex) : 0u;
        base.steps = std::clamp(rs.steps, 8u, 256u);
        base.thickness = std::max(rs.thickness, 0.f);
        base.maxRoughness = std::clamp(rs.maxRoughness, 0.05f, 1.f);

        const GraphImage trace = graph.createImage("scene reflection trace",
                                                   {.format = kReflectionFormat, .width = traceSize.x, .height = traceSize.y});
        // Once per frame (a second view in the same frame uses its trace as it is).
        bool temporal = rs.temporal && frame.frameIndex != s.reflectionFrame;
        // Ray traced: passes/ray_reflections.slang, with the distance of what is reflected. Its
        // noise changes every frame where something averages it.
        GraphImage distance, accumulated = trace;
        gpu::RayReflectionFilterPush filter{};
        if (rayReflections) {
            const u32 noise = temporal || view.jitter != glm::vec2(0.f) ? static_cast<u32>(frame.frameIndex) : 0u;
            gpu::RayReflectionPush rp{};
            rp.globals = base.globals;
            rp.levels = levels;
            rp.colorLevels = base.colorLevels;
            rp.size = traceSize;
            rp.frame = noise;
            rp.steps = base.steps;
            rp.thickness = base.thickness;
            rp.maxRoughness = base.maxRoughness;
            rp.rayRoughness = std::max(rs.rayRoughness, 1e-3f);
            rp.flags = std::clamp(rs.bounces, 1u, 8u) | std::min(rs.shadowRays, 15u) << 4 |
                       (rs.halfResolution ? gpu::kRayReflectionHalf : 0u) | (rs.reuseScreen ? gpu::kRayReflectionReuse : 0u) |
                       (s.rayUnknown ? gpu::kRayReflectionUnknown : 0u);
            rp.rayDistance = std::max(rs.rayDistance, 0.1f);
            filter.globals = rp.globals;
            filter.maxRoughness = rp.maxRoughness;
            filter.rayRoughness = rp.rayRoughness;
            filter.frame = noise;
            filter.flags = rp.flags;
            filter.size = traceSize;
            const GraphImageDesc distanceDesc{.format = VK_FORMAT_R16_SFLOAT, .width = traceSize.x, .height = traceSize.y};
            const GraphImage traceDistance = graph.createImage("scene reflection trace distance", distanceDesc);
            graph.addComputePass(
                "scene: reflection rays",
                [&](PassBuilder& b) {
                    for (u32 l = 0; l < levels; ++l) b.sampled(pyramid[l], ShaderStages::Compute);
                    b.sampled(background, ShaderStages::Compute);
                    b.sampled(reflectionNormal, ShaderStages::Compute);
                    b.sampled(reflectionWeight, ShaderStages::Compute);
                    for (GraphImage img : shadowTargets) b.sampled(img, ShaderStages::Compute);
                    if (fogIntegrated.valid()) b.sampled(fogIntegrated, ShaderStages::Compute);
                    b.storageWrite(trace, ShaderStages::Compute);
                    b.storageWrite(traceDistance, ShaderStages::Compute);
                },
                [=, pso = s.rayReflectionPso[0]](PassContext& ctx) {
                    gpu::RayReflectionPush p = rp;
                    for (u32 l = 0; l < levels; ++l) p.pyramid[l] = ctx.sampledIndex(pyramid[l]);
                    p.color = ctx.sampledIndex(background);
                    p.depth = ctx.sampledIndex(depth);
                    p.normal = ctx.sampledIndex(reflectionNormal);
                    p.weight = ctx.sampledIndex(reflectionWeight);
                    p.target = ctx.storageIndex(trace);
                    p.distanceOut = ctx.storageIndex(traceDistance);
                    ctx.bindPipeline(pso);
                    ctx.pushConstants(p);
                    ctx.dispatchFor(traceSize.x, traceSize.y);
                });
            distance = graph.createImage("scene reflection distance", distanceDesc);
            accumulated = graph.createImage("scene reflection filtered",
                                            {.format = kReflectionFormat, .width = traceSize.x, .height = traceSize.y});
            graph.addComputePass(
                "scene: reflection filter",
                [&](PassBuilder& b) {
                    b.sampled(trace, ShaderStages::Compute);
                    b.sampled(traceDistance, ShaderStages::Compute);
                    b.sampled(depth, ShaderStages::Compute);
                    b.sampled(reflectionNormal, ShaderStages::Compute);
                    b.sampled(reflectionWeight, ShaderStages::Compute);
                    b.storageWrite(accumulated, ShaderStages::Compute);
                    b.storageWrite(distance, ShaderStages::Compute);
                },
                [=, pso = s.rayReflectionPso[1]](PassContext& ctx) {
                    gpu::RayReflectionFilterPush p = filter;
                    p.depth = ctx.sampledIndex(depth);
                    p.normal = ctx.sampledIndex(reflectionNormal);
                    p.weight = ctx.sampledIndex(reflectionWeight);
                    p.source = ctx.sampledIndex(trace);
                    p.distanceIn = ctx.sampledIndex(traceDistance);
                    p.target = ctx.storageIndex(accumulated);
                    p.distanceOut = ctx.storageIndex(distance);
                    ctx.bindPipeline(pso);
                    ctx.pushConstants(p);
                    ctx.dispatchFor(traceSize.x, traceSize.y);
                });
        } else {
        graph.addComputePass(
            "scene: reflection trace",
            [&](PassBuilder& b) {
                for (u32 l = 0; l < levels; ++l) b.sampled(pyramid[l], ShaderStages::Compute);
                b.sampled(background, ShaderStages::Compute);
                b.sampled(reflectionNormal, ShaderStages::Compute);
                b.sampled(reflectionWeight, ShaderStages::Compute);
                b.storageWrite(trace, ShaderStages::Compute);
            },
            [=, pso = s.reflectionTracePso](PassContext& ctx) {
                gpu::ReflectionPush p = base;
                for (u32 l = 0; l < levels; ++l) p.pyramid[l] = ctx.sampledIndex(pyramid[l]);
                p.color = ctx.sampledIndex(background);
                p.depth = ctx.sampledIndex(depth);
                p.normal = ctx.sampledIndex(reflectionNormal);
                p.weight = ctx.sampledIndex(reflectionWeight);
                p.target = ctx.storageIndex(trace);
                ctx.bindPipeline(pso);
                ctx.pushConstants(p);
                ctx.dispatchFor(traceSize.x, traceSize.y);
            });

        }
        // Temporal accumulation.
        if (temporal) {
            if (auto r = s.ensureReflectionHistory(traceSize); !r) {
                log::error("GpuScene: {}", r.error().message);
                temporal = false;
            }
        }
        if (temporal) {
            const u32 write = s.reflectionHistoryIndex;
            const GraphImage historyIn = graph.importImage("scene reflection history", s.reflectionHistory[1 - write]);
            const GraphImage historyOut = graph.importImage("scene reflections", s.reflectionHistory[write]);
            const bool continuous = s.reflectionHistoryValid && !view.resetHistory &&
                                    frame.frameIndex == s.reflectionFrame + 1 && s.reflectionPreExposure > 0.f;
            gpu::ReflectionPush tp = base;
            tp.feedback = continuous ? std::clamp(rs.feedback, 0.f, 0.98f) : 0.f;
            tp.historyScale = continuous ? pre / s.reflectionPreExposure : 1.f;
            graph.addComputePass(
                "scene: reflection temporal",
                [&](PassBuilder& b) {
                    if (rayReflections) {
                        b.sampled(distance, ShaderStages::Compute);
                        b.sampled(depth, ShaderStages::Compute);
                        b.sampled(reflectionWeight, ShaderStages::Compute);
                    }
                    b.sampled(accumulated, ShaderStages::Compute);
                    b.sampled(velocity, ShaderStages::Compute);
                    b.sampled(historyIn, ShaderStages::Compute);
                    b.storageWrite(historyOut, ShaderStages::Compute);
                },
                [=, source = accumulated, pso = rayReflections ? s.rayReflectionPso[2] : s.reflectionTemporalPso](PassContext& ctx) {
                    if (rayReflections) {
                        gpu::RayReflectionFilterPush f = filter;
                        f.feedback = tp.feedback;
                        f.historyScale = tp.historyScale;
                        f.depth = ctx.sampledIndex(depth);
                        f.weight = ctx.sampledIndex(reflectionWeight);
                        f.source = ctx.sampledIndex(source);
                        f.distanceIn = ctx.sampledIndex(distance);
                        f.velocity = ctx.sampledIndex(velocity);
                        f.history = ctx.sampledIndex(historyIn);
                        f.target = ctx.storageIndex(historyOut);
                        ctx.bindPipeline(pso);
                        ctx.pushConstants(f);
                        ctx.dispatchFor(traceSize.x, traceSize.y);
                        return;
                    }
                    gpu::ReflectionPush p = tp;
                    p.source = ctx.sampledIndex(source);
                    p.velocity = ctx.sampledIndex(velocity);
                    p.history = ctx.sampledIndex(historyIn);
                    p.target = ctx.storageIndex(historyOut);
                    ctx.bindPipeline(pso);
                    ctx.pushConstants(p);
                    ctx.dispatchFor(traceSize.x, traceSize.y);
                });
            accumulated = historyOut;
            s.reflectionHistoryIndex = 1 - write;
            s.reflectionHistoryValid = true;
            s.reflectionPreExposure = pre;
            s.reflectionFrame = frame.frameIndex;
        }

        graph.addGraphicsPass(
            "scene: reflections",
            [&](PassBuilder& b) {
                b.color(color, LoadOp::Load);
                b.sampled(accumulated, ShaderStages::Fragment);
                giScreenReads(b);
                b.sampled(depth, ShaderStages::Fragment);
                b.sampled(reflectionNormal, ShaderStages::Fragment);
                b.sampled(reflectionWeight, ShaderStages::Fragment);
            },
            [=, debug = view.debugView == SceneDebugView::Reflections, composite = s.reflectionCompositePso,
             debugComposite = s.reflectionDebugPso, rays = s.rayReflectionComposite[0], debugRays = s.rayReflectionComposite[1]](
                PassContext& ctx) {
                if (rayReflections) {
                    gpu::RayReflectionFilterPush f = filter;
                    f.source = ctx.sampledIndex(accumulated);
                    f.depth = ctx.sampledIndex(depth);
                    f.normal = ctx.sampledIndex(reflectionNormal);
                    f.weight = ctx.sampledIndex(reflectionWeight);
                    ctx.bindPipeline(debug ? debugRays : rays);
                    ctx.pushConstants(f);
                    ctx.drawFullscreen();
                    return;
                }
                const PipelineHandle pso = debug ? debugComposite : composite;
                gpu::ReflectionPush p = base;
                p.source = ctx.sampledIndex(accumulated);
                p.depth = ctx.sampledIndex(depth);
                p.normal = ctx.sampledIndex(reflectionNormal);
                p.weight = ctx.sampledIndex(reflectionWeight);
                ctx.bindPipeline(pso);
                ctx.pushConstants(p);
                ctx.drawFullscreen();
            });
        // Mirrors behind glass and water show what they reflect: copied again with it.
        if (refractionBackground) copyBackground();
    }
    // Refracting surfaces must tell what is behind them from what stands in front, and the
    // ocean measures the water between its surface and what lies under it: a copy of the
    // depth so far (the opaque scene) for their fragments to read.
    GraphImage backgroundDepth;
    if (refractionBackground || (transmissive && s.lastOceanActive)) {
        const GraphImageDesc& dd = graph.desc(depth);
        const glm::uvec2 size(dd.width, dd.height);
        backgroundDepth = graph.createImage("scene refraction depth",
                                            {.format = VK_FORMAT_R32_SFLOAT, .width = size.x, .height = size.y});
        graph.addComputePass(
            "scene: refraction depth",
            [&](PassBuilder& b) {
                b.sampled(depth, ShaderStages::Compute);
                b.storageWrite(backgroundDepth, ShaderStages::Compute);
            },
            [depth, backgroundDepth, size, pso = s.depthCopyPso](PassContext& ctx) {
                const gpu::DepthCopyPush p{ctx.sampledIndex(depth), ctx.storageIndex(backgroundDepth), size};
                ctx.bindPipeline(pso);
                ctx.pushConstants(p);
                ctx.dispatchFor(size.x, size.y);
            });
    }
    const bool hasBackgroundDepth = backgroundDepth.valid();

    if (transmissive) {
        graph.addGraphicsPass(
            "scene: transmission",
            [&](PassBuilder& b) {
                b.color(color, LoadOp::Load);
                b.color(velocity, LoadOp::Load);
                b.depth(depth, LoadOp::Load, 0.f, true);
                shadingReads(b);
                cloudReads(b, ShaderStages::Fragment);
                if (hasBackground) b.sampled(background, ShaderStages::Fragment);
                if (hasBackgroundDepth) b.sampled(backgroundDepth, ShaderStages::Fragment);
            },
            [=](PassContext& ctx) {
                const u32 bg = hasBackground ? ctx.sampledIndex(background) : gpu::kNoIndex;
                const u32 bgDepth = hasBackgroundDepth ? ctx.sampledIndex(backgroundDepth) : gpu::kNoIndex;
                vkCmdBindIndexBuffer(ctx.cmd(), indexBuffer, 0, VK_INDEX_TYPE_UINT32);
                drawCameraBuckets(ctx, 6, 8, [&](u32 bucket) { return psos[bucket]; }, bg, bgDepth);
            });
    }

    if (blended && ts.orderIndependent) {
        const GraphImageDesc& cd = graph.desc(color);
        const GraphImage accum =
            graph.createImage("scene oit accum", {.format = kOitAccumFormat, .width = cd.width, .height = cd.height});
        const GraphImage weight =
            graph.createImage("scene oit weight", {.format = kOitWeightFormat, .width = cd.width, .height = cd.height});
        const std::array<PipelineHandle, 2> oit = {s.meshPsos.oitPso[0], s.meshPsos.oitPso[1]};
        graph.addGraphicsPass(
            "scene: oit accumulate",
            [&](PassBuilder& b) {
                b.color(accum, LoadOp::Clear, glm::vec4(0.f, 0.f, 0.f, 1.f)); // revealage starts at 1
                b.color(weight, LoadOp::Clear, glm::vec4(0.f));
                b.depth(depth, LoadOp::Load, 0.f, false);
                shadingReads(b);
                cloudReads(b, ShaderStages::Fragment);
                if (hasBackground) b.sampled(background, ShaderStages::Fragment);
                if (hasBackgroundDepth) b.sampled(backgroundDepth, ShaderStages::Fragment);
            },
            [=](PassContext& ctx) {
                const u32 bg = hasBackground ? ctx.sampledIndex(background) : gpu::kNoIndex;
                const u32 bgDepth = hasBackgroundDepth ? ctx.sampledIndex(backgroundDepth) : gpu::kNoIndex;
                vkCmdBindIndexBuffer(ctx.cmd(), indexBuffer, 0, VK_INDEX_TYPE_UINT32);
                drawCameraBuckets(ctx, 4, 6, [&](u32 bucket) { return oit[bucket - 4]; }, bg, bgDepth);
            });
        const PipelineHandle compositePso = s.oitCompositePso;
        graph.addGraphicsPass(
            "scene: oit composite",
            [&](PassBuilder& b) {
                b.color(color, LoadOp::Load);
                b.sampled(accum, ShaderStages::Fragment);
                b.sampled(weight, ShaderStages::Fragment);
            },
            [=](PassContext& ctx) {
                ctx.bindPipeline(compositePso);
                ctx.pushConstants(gpu::OitCompositePush{ctx.sampledIndex(accum), ctx.sampledIndex(weight)});
                ctx.drawFullscreen();
            });
    } else if (blended) {
        graph.addGraphicsPass(
            "scene: blend",
            [&](PassBuilder& b) {
                b.color(color, LoadOp::Load);
                b.color(velocity, LoadOp::Load);
                b.depth(depth, LoadOp::Load, 0.f, false);
                shadingReads(b);
                cloudReads(b, ShaderStages::Fragment);
                if (hasBackground) b.sampled(background, ShaderStages::Fragment);
                if (hasBackgroundDepth) b.sampled(backgroundDepth, ShaderStages::Fragment);
            },
            [=](PassContext& ctx) {
                const u32 bg = hasBackground ? ctx.sampledIndex(background) : gpu::kNoIndex;
                const u32 bgDepth = hasBackgroundDepth ? ctx.sampledIndex(backgroundDepth) : gpu::kNoIndex;
                vkCmdBindIndexBuffer(ctx.cmd(), indexBuffer, 0, VK_INDEX_TYPE_UINT32);
                drawCameraBuckets(ctx, 4, 6, [&](u32 bucket) { return psos[bucket]; }, bg, bgDepth);
            });
    }

    // -- Application passes after transparency (Renderer::passHooks).
    if (PassHooks& hooks = frame.renderer.passHooks(); !hooks.empty(PassHookPoint::AfterTransparency)) {
        const GraphImageDesc cd = graph.desc(color);
        PassHookContext hc{frame,     view,          PassHookPoint::AfterTransparency, color, depth, velocity, {cd.width, cd.height},
                           cd.format, frame.display, fb.globals.address};
        hooks.run(hc);
    }

    if (giOn && gis.showProbes) s.gi->addDebugPass(graph, fb.globals.address, color, depth);

    // -- Light sources: the visible emitters of point and spot lights (light_sources.slang).
    s.lastLightSources = 0;
    if (view.debugView == SceneDebugView::Lit) {
        u32 sources = 0;
        for (usize i = directionalCount; i < cameraLightCount; ++i) {
            if (lights[i].sourceRadius > 0.f) ++sources;
        }
        const u32 localCount = cameraLightCount - directionalCount;
        if (sources > 0) {
            s.lastLightSources = sources;
            const gpu::LightSourcePush lp{fb.globals.address, directionalCount, 1.f, 30000.f, 0u};
            const PipelineHandle pso = s.lightSourcePso;
            graph.addGraphicsPass(
                "scene: light sources",
                [&](PassBuilder& b) {
                    b.color(color, LoadOp::Load);
                    b.depth(depth, LoadOp::Load, 0.f, false);
                },
                [=](PassContext& ctx) {
                    ctx.bindPipeline(pso);
                    ctx.pushConstants(lp);
                    vkCmdDraw(ctx.cmd(), 6, localCount, 0, 0);
                });
        }
    }

    // -- Sun shafts: haze in front of the sun, lit where the screen ray toward the sun sees
    // open sky (sun_shafts.slang).
    s.lastSunShafts = false;
    const SunShaftSettings& ss = view.sunShafts;
    if (ss.enabled && ss.intensity > 0.f && !ortho && g.sunLight != gpu::kNoIndex &&
        view.debugView == SceneDebugView::Lit) {
        const glm::vec3 toSun = -glm::normalize(lights[g.sunLight].direction);
        // The sun is a point at infinity: w = 0.
        const glm::vec4 clip = viewProj * glm::vec4(toSun, 0.f);
        const glm::vec2 sunUv = clip.w > 1e-6f ? glm::vec2(clip) / clip.w * 0.5f + 0.5f : glm::vec2(0.f);
        // Fade as the sun sets and as it moves off screen (rays toward it leave the
        // screen sooner, and the sky beyond the edge is unknown).
        const glm::vec2 outside = glm::max(glm::max(-sunUv, sunUv - 1.f), glm::vec2(0.f));
        const f32 horizonFade = glm::smoothstep(-0.02f, 0.06f, toSun.y);
        const f32 screenFade = std::clamp(1.f - glm::length(outside) / 0.6f, 0.f, 1.f);
        const f32 fade = horizonFade * screenFade;
        if (clip.w > 1e-6f && fade > 0.f) {
            s.lastSunShafts = true;
            const glm::uvec2 half{std::max(target.width / 2, 1u), std::max(target.height / 2, 1u)};
            const GraphImage mask =
                graph.createImage("sun shaft mask", {.format = VK_FORMAT_R16_SFLOAT, .width = half.x, .height = half.y});
            const GraphImage blur0 =
                graph.createImage("sun shaft blur", {.format = VK_FORMAT_R16_SFLOAT, .width = half.x, .height = half.y});
            const GraphImage blur1 =
                graph.createImage("sun shafts", {.format = VK_FORMAT_R16_SFLOAT, .width = half.x, .height = half.y});
            gpu::SunShaftPush sp{};
            sp.globals = fb.globals.address;
            sp.sunUv = sunUv;
            sp.size = half;
            sp.length = std::clamp(ss.length, 0.f, 1.f);
            sp.frame = static_cast<u32>(frame.frameIndex);
            sp.samples = std::clamp(ss.samples, 1u, 64u);
            sp.intensity = ss.intensity;
            sp.anisotropy = std::clamp(ss.anisotropy, -0.95f, 0.95f);
            sp.fade = fade;
            const PipelineHandle maskPso = s.sunShaftMaskPso;
            const PipelineHandle blurPso = s.sunShaftBlurPso;
            const PipelineHandle compositePso = s.sunShaftCompositePso;
            graph.addComputePass(
                "scene: sun shaft mask",
                [&](PassBuilder& b) {
                    b.sampled(depth, ShaderStages::Compute);
                    cloudReads(b, ShaderStages::Compute);
                    b.storageWrite(mask, ShaderStages::Compute);
                },
                [=](PassContext& ctx) {
                    gpu::SunShaftPush p = sp;
                    p.source = ctx.sampledIndex(depth);
                    p.target = ctx.storageIndex(mask);
                    ctx.bindPipeline(maskPso);
                    ctx.pushConstants(p);
                    ctx.dispatchFor(half.x, half.y);
                });
            const std::array<std::pair<GraphImage, GraphImage>, 2> blurs = {{{mask, blur0}, {blur0, blur1}}};
            for (u32 pass = 0; pass < 2; ++pass) {
                const auto [src, dst] = blurs[pass];
                graph.addComputePass(
                    pass == 0 ? "scene: sun shaft blur" : "scene: sun shaft blur (fine)",
                    [&](PassBuilder& b) {
                        b.sampled(src, ShaderStages::Compute);
                        b.storageWrite(dst, ShaderStages::Compute);
                    },
                    [=](PassContext& ctx) {
                        gpu::SunShaftPush p = sp;
                        p.source = ctx.sampledIndex(src);
                        p.target = ctx.storageIndex(dst);
                        p.pass = pass;
                        ctx.bindPipeline(blurPso);
                        ctx.pushConstants(p);
                        ctx.dispatchFor(half.x, half.y);
                    });
            }
            graph.addGraphicsPass(
                "scene: sun shafts",
                [&](PassBuilder& b) {
                    b.color(color, LoadOp::Load);
                    b.sampled(blur1, ShaderStages::Fragment);
                },
                [=](PassContext& ctx) {
                    gpu::SunShaftPush p = sp;
                    p.source = ctx.sampledIndex(blur1);
                    ctx.bindPipeline(compositePso);
                    ctx.pushConstants(p);
                    ctx.drawFullscreen();
                });
        }
    }

    const VkBuffer readbackBuffer = fb.readback.buffer;
    graph.addTransferPass(
        "scene: stats readback",
        [&](PassBuilder& b) {
            b.buffer(counts, BufferAccess::TransferSrc);
            b.buffer(readback, BufferAccess::TransferDst);
        },
        [countsBuffer, readbackBuffer, countBytes](PassContext& ctx) {
            VkBufferCopy region{0, 0, countBytes};
            vkCmdCopyBuffer(ctx.cmd(), countsBuffer, readbackBuffer, 1, &region);
            VkMemoryBarrier2 toHost{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            toHost.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
            toHost.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            toHost.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
            toHost.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
            VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dep.memoryBarrierCount = 1;
            dep.pMemoryBarriers = &toHost;
            vkCmdPipelineBarrier2(ctx.cmd(), &dep);
        });
    fb.readbackGi = giOn;
    fb.readbackViews = viewCount;
    fb.readbackLateView = lateView;
    fb.readbackShadowViews = shadowViewCount;
}

glm::vec2 Wind::vector() const {
    const f32 a = direction * (3.14159265358979f / 180.f);
    return {std::cos(a), std::sin(a)};
}

// The CPU's copy of windFieldAt in shaders/iroha/scene.slang: keep them alike.
namespace {

f32 windHash(glm::vec3 p) {
    p = glm::fract(p * glm::vec3(0.1031f, 0.1030f, 0.0973f));
    p += glm::dot(p, glm::vec3(p.y, p.x, p.z) + 33.33f);
    return glm::fract((p.x + p.y) * p.z);
}

f32 windNoise(glm::vec2 x) {
    const glm::vec2 i = glm::floor(x), f = x - i;
    const glm::vec2 u = f * f * f * (f * (f * 6.f - 15.f) + 10.f);
    f32 r[4];
    for (int k = 0; k < 4; ++k) {
        const glm::vec2 c(static_cast<f32>(k & 1), static_cast<f32>(k >> 1));
        const glm::vec2 grad = glm::vec2(windHash(glm::vec3(i + c, 0.f)), windHash(glm::vec3(i + c, 7.31f))) * 2.f - 1.f;
        r[k] = glm::dot(grad, f - c);
    }
    return 1.4f * glm::mix(glm::mix(r[0], r[1], u.x), glm::mix(r[2], r[3], u.x), u.y);
}

} // namespace

WindSample windAt(const Wind& wind, glm::vec2 xz, f32 time) {
    constexpr f32 kTurn = 2.f * std::numbers::pi_v<f32>;
    const glm::vec2 dir = wind.vector(), side(-dir.y, dir.x);
    const f32 size = std::max(wind.gustSize, 0.1f);
    const f32 travel = std::max(wind.speed, 0.f) * time / size;
    const glm::vec2 q(glm::dot(xz, dir) / size - travel, glm::dot(xz, side) / (2.f * size));
    const f32 region = std::clamp(0.5f + 0.6f * windNoise(q * 0.19f + glm::vec2(17.3f, 5.1f + 0.05f * travel)), 0.f, 1.f);
    const f32 curl = std::clamp(wind.turbulence, 0.f, 1.f) * (0.25f + 1.5f * region);
    const glm::vec2 e(q.x * 0.5f + 3.7f + 0.3f * travel, q.y * 1.3f + 9.2f - 0.15f * travel);
    const glm::vec2 warp(windNoise(e), windNoise(e + glm::vec2(11.7f, 4.3f)));
    const glm::vec2 r = q + curl * 0.7f * warp;
    const f32 strength = std::clamp(0.55f + 1.1f * windNoise({r.x * 0.45f + 31.f, r.y * 0.9f + 3.f}), 0.05f, 1.5f);
    const f32 front = 0.7f * std::sin(kTurn * r.x) + 0.3f * std::sin(kTurn * (2.1f * r.x + 0.8f * r.y));
    const f32 fine = 0.3f * windNoise(glm::vec2(0.8f * r.x - 0.6f * r.y, 0.6f * r.x + 0.8f * r.y) * 2.9f + glm::vec2(7.f, 61.f));
    const f32 angle = curl * 0.35f * std::clamp(warp.y, -1.f, 1.f);
    return {.gust = std::clamp(1.f + std::clamp(wind.gustStrength, 0.f, 1.f) * (0.85f * strength * front + fine), 0.05f, 3.f),
            .direction = dir * std::cos(angle) + side * std::sin(angle)};
}

void GpuScene::setOceanWaves(const OceanWaves& waves) { impl_->oceanWaves = waves; }

const OceanWaves& GpuScene::oceanWaves() const { return impl_->oceanWaves; }

bool GpuScene::globalIlluminationSupported() const { return impl_->device.info().rayQuery; }
bool GpuScene::rayTracingSupported() const { return impl_->device.info().rayQuery; }

bool GpuScene::cloudsKnown() const { return impl_->clouds && impl_->clouds->field().active(); }
f32 GpuScene::cloudDensity(const glm::vec3& position) const { return impl_->clouds ? impl_->clouds->field().density(position) : 0.f; }
f32 GpuScene::cloudTransmittance(const glm::vec3& from, const glm::vec3& to) const {
    return impl_->clouds ? impl_->clouds->field().transmittance(from, to) : 1.f;
}
f32 GpuScene::cloudSunlight(const glm::vec3& position) const { return impl_->clouds ? impl_->clouds->field().sunlight(position) : 1.f; }

GpuSceneStats GpuScene::stats() const {
    const Impl& s = *impl_;
    GpuSceneStats st;
    st.meshes = s.meshes.size();
    st.textures = s.textures.size();
    st.materials = s.materials.size();
    st.instances = s.instances.size();
    st.drawRecords = static_cast<u32>(s.draws.size());
    st.models = s.models.size();
    st.skinnedInstances = static_cast<u32>(s.skinnedInstances.size());
    st.skinnedLastFrame = s.skinnedLastFrame;
    st.skinnedVertices = s.skinnedVerticesLastFrame;
    st.morphTargetsLastFrame = s.morphTargetsLastFrame;
    s.meshes.forEach([&](MeshHandle, const MeshRecord& m) { st.morphBytes += m.morphSlots * sizeof(Vertex); });
    st.subsurfaceDraws = s.subsurfaceDraws;
    st.hairDraws = s.hairDraws;
    st.strandDraws = s.strandDraws;
    st.subsurfaceLastFrame = s.subsurfaceLastFrame;
    st.opaquePrepassLastFrame = s.opaquePrepassLastFrame;
    st.maskedPrepassLastFrame = s.maskedPrepassLastFrame;
    st.reflectionsLastFrame = s.reflectionsLastFrame;
    st.rayTracedReflections = s.reflectionsLastFrame && s.lastRayReflections;
    st.reflectionSize = s.reflectionSize;
    st.reflectionLevels = s.reflectionLevels;
    st.reflectionProbes = s.probePool.size();
    s.probePool.forEach([&](ReflectionProbeHandle, const Impl::ProbeRecord& p) {
        if (p.ready) ++st.readyReflectionProbes;
    });
    st.visibleReflectionProbes = s.lastVisibleProbes;
    st.probeCapturesLastFrame = s.lastProbeCaptures;
    st.probeCaptures = s.probeCaptures;
    st.globalIllumination = s.lastGi;
    if (s.lastGi) {
        st.giProbesUpdated = s.gi->updatedProbes();
        st.giRaysPerProbe = s.gi->raysPerProbe();
        st.giRays = u64(s.giCounts[0]) * (s.gi->raysPerProbe() - GlobalIllumination::kFixedRays) +
                    u64(s.giCounts[1]) * GlobalIllumination::kFixedRays;
        st.giProbesLit = s.giCounts[0];
        st.giLights = s.lastGiLights;
    }
    if (s.rayScene) {
        const RayScene::Stats& rs = s.rayScene->stats();
        st.rayGeometries = rs.geometries;
        st.rayInstances = rs.instances;
        st.rayPending = rs.pending;
        st.rayBytes = rs.bytes;
    }
    s.meshes.forEach([&](MeshHandle, const MeshRecord& m) { st.clusteredMeshes += m.clusterSlots > 0 ? 1 : 0; });
    st.clustersPending = s.clusterBuilder.pending();
    for (const u64 n : s.bucketClusters) st.clusters += n;
    st.clustersTested = s.clustersTested;
    st.clustersDrawn = s.clustersDrawn;
    st.trianglesDrawn = s.trianglesDrawn;
    st.shadowTriangles = s.shadowTriangles;
    st.verticesUsed = s.vertexBuffer.used();
    st.vertexCapacity = s.vertexBuffer.capacity();
    st.indicesUsed = s.indexBuffer.used();
    st.indexCapacity = s.indexBuffer.capacity();
    st.sparseGeometry = s.vertexBuffer.sparse() && s.indexBuffer.sparse();
    st.geometryBytes = s.vertexBuffer.memory() + s.indexBuffer.memory();
    st.geometryBytesUsed = st.verticesUsed * sizeof(Vertex) + st.indicesUsed * sizeof(u32);
    st.textureBytes = s.textureBytes;
    st.compressedTextures = s.compressedTextures;
    for (u32 b = 0; b < kBucketCount; ++b) {
        st.visibleDraws[b] = std::min(s.visible[b], st.drawRecords);
        st.totalVisibleDraws += st.visibleDraws[b];
    }
    st.occlusionLastFrame = s.occlusionLastFrame;
    st.occludedDraws = s.occludedDraws;
    st.lateDraws = s.lateDraws;
    st.lights = s.lightPool.size();
    st.visibleLights = s.lastVisibleLights;
    st.shadowMaps = s.lastShadowMaps;
    st.pointShadowMaps = s.lastPointShadowMaps;
    st.shadowViews = s.lastShadowViews;
    st.shadowViewsDrawn = s.lastShadowViewsDrawn;
    st.shadowViewsSplit = s.lastShadowViewsSplit;
    st.shadowDraws = s.shadowDraws;
    st.fogVolumes = s.fogPool.size();
    st.visibleFogVolumes = s.lastFogVolumes;
    st.causticExtent = s.lastCausticExtent;
    st.environmentLighting = s.lastEnvironmentLighting;
    st.environmentUpdates = s.environmentUpdates;
    st.sunShafts = s.lastSunShafts;
    if (s.cloudsLastFrame) {
        st.cloudLayers = s.clouds->layers();
        st.cloudSize = s.clouds->size();
        st.cloudSunlight = s.clouds->sunlight();
    }
    st.lightSources = s.lastLightSources;
    return st;
}

} // namespace iroha
