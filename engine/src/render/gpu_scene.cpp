#include "iroha/render/gpu_scene.hpp"

#include "gpu_scene_types.hpp"
#include "iroha/core/log.hpp"
#include "iroha/render/device.hpp"
#include "iroha/render/renderer.hpp"

#include <glm/geometric.hpp>
#include <glm/matrix.hpp>

#include <algorithm>
#include <cstring>
#include <map>

namespace iroha {

namespace {

constexpr u32 kFrames = Renderer::kFramesInFlight;

/// First-fit allocator of [offset, offset + size) ranges in element units.
class RangeAllocator {
public:
    void reset(u64 capacity) {
        free_.clear();
        capacity_ = capacity;
        used_ = 0;
        if (capacity) free_[0] = capacity;
    }
    std::optional<u64> allocate(u64 size) {
        if (size == 0) return u64{0};
        for (auto it = free_.begin(); it != free_.end(); ++it) {
            if (it->second < size) continue;
            const u64 offset = it->first;
            const u64 rest = it->second - size;
            free_.erase(it);
            if (rest) free_[offset + size] = rest;
            used_ += size;
            return offset;
        }
        return std::nullopt;
    }
    void release(u64 offset, u64 size) {
        if (size == 0) return;
        used_ -= size;
        auto [it, inserted] = free_.emplace(offset, size);
        IROHA_ASSERT(inserted, "double free of range {}", offset);
        // Merge with the next and previous free ranges.
        if (auto next = std::next(it); next != free_.end() && it->first + it->second == next->first) {
            it->second += next->second;
            free_.erase(next);
        }
        if (it != free_.begin()) {
            auto prev = std::prev(it);
            if (prev->first + prev->second == it->first) {
                prev->second += it->second;
                free_.erase(it);
            }
        }
    }
    /// Extend the capacity; the new space is free.
    void grow(u64 newCapacity) {
        if (newCapacity <= capacity_) return;
        release(capacity_, newCapacity - capacity_);
        used_ += newCapacity - capacity_; // release() subtracted it
        capacity_ = newCapacity;
    }
    [[nodiscard]] u64 capacity() const { return capacity_; }
    [[nodiscard]] u64 used() const { return used_; }

private:
    std::map<u64, u64> free_;
    u64 capacity_ = 0;
    u64 used_ = 0;
};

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
};

struct TextureRecord {
    Image image;
    u64 bytes = 0;
};

struct InstanceRecord {
    MeshHandle mesh;
    MaterialHandle material;
    glm::mat4 transform{1.f};
    bool visible = true;
    u32 drawSlot = 0xFFFFFFFFu; ///< index into Impl::draws, when visible
    ModelHandle owner;
};

struct ModelRecord {
    ModelInfo info;
    std::vector<std::pair<u32, glm::mat4>> placements; ///< (mesh index, node world matrix)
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

    // Geometry.
    Buffer vertexBuffer, indexBuffer;
    RangeAllocator vertexRanges, indexRanges;
    std::vector<PendingRangeFree> pendingFrees;

    // Samplers.
    std::vector<std::pair<SamplerDesc, Sampler>> samplers;

    // Dense array of draw records for visible instances (swap-remove).
    std::vector<gpu::Draw> draws;
    std::vector<InstanceHandle> drawOwners;
    u64 drawsVersion = 1;
    u64 materialsVersion = 1;

    struct FrameBuffers {
        Buffer globals, draws, materials, readback;
        u64 drawsVersion = 0, materialsVersion = 0;
        bool readbackValid = false;
    };
    FrameBuffers frames[kFrames];
    Buffer commands, counts;

    PipelineHandle cullPso;
    PipelineHandle drawPso[GpuScene::kBucketCount];

    std::array<u32, 6> visible{};
    u64 textureBytes = 0;

    Impl(Renderer& r, const GpuSceneConfig& c) : renderer(r), device(r.device()), config(c) {}

    ~Impl() {
        for (auto& f : frames) {
            device.destroyBuffer(f.globals);
            device.destroyBuffer(f.draws);
            device.destroyBuffer(f.materials);
            device.destroyBuffer(f.readback);
        }
        device.destroyBuffer(commands);
        device.destroyBuffer(counts);
        device.destroyBuffer(vertexBuffer);
        device.destroyBuffer(indexBuffer);
        textures.forEach([&](TextureHandle, TextureRecord& t) { device.destroyImage(t.image); });
        for (auto& [desc, s] : samplers) device.destroySampler(s);
        auto& pm = renderer.pipelines();
        pm.destroy(cullPso);
        for (auto& p : drawPso) pm.destroy(p);
    }

    Expected<void> init() {
        auto made = createGeometryBuffers(config.initialVertexCapacity, config.initialIndexCapacity);
        if (!made) return made;

        for (u32 i = 0; i < kFrames; ++i) {
            auto g = device.createBuffer({sizeof(gpu::SceneGlobals), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                          MemoryUsage::CpuToGpu, "scene globals"});
            auto d = device.createBuffer({u64(config.maxInstances) * sizeof(gpu::Draw),
                                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemoryUsage::CpuToGpu, "scene draws"});
            auto m = device.createBuffer({u64(config.maxMaterials) * sizeof(gpu::Material),
                                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemoryUsage::CpuToGpu,
                                          "scene materials"});
            auto rb = device.createBuffer({kBucketCount * sizeof(u32), VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                           MemoryUsage::GpuToCpu, "scene stats readback"});
            if (!g || !d || !m || !rb) return makeError(ErrorCode::OutOfMemory, "GpuScene: per-frame buffers");
            frames[i].globals = *g;
            frames[i].draws = *d;
            frames[i].materials = *m;
            frames[i].readback = *rb;
        }
        auto cmds = device.createBuffer({u64(kBucketCount) * config.maxInstances * sizeof(gpu::DrawCommand),
                                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                                         MemoryUsage::GpuOnly, "scene draw commands"});
        auto cnt = device.createBuffer({kBucketCount * sizeof(u32),
                                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                                            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                        MemoryUsage::GpuOnly, "scene draw counts"});
        if (!cmds || !cnt) return makeError(ErrorCode::OutOfMemory, "GpuScene: indirect buffers");
        commands = *cmds;
        counts = *cnt;

        auto& pm = renderer.pipelines();
        auto cull = pm.createCompute({.compute = {"passes/cull", "csCull"}, .debugName = "scene cull"});
        if (!cull) return Unexpected(cull.error());
        cullPso = *cull;

        for (u32 b = 0; b < kBucketCount; ++b) {
            const u32 alpha = b / 2;
            const bool doubleSided = (b % 2) != 0;
            GraphicsPipelineDesc desc;
            desc.vertex = {"passes/mesh", "vsMesh"};
            desc.fragment = {"passes/mesh", alpha == 1 ? "psMasked" : "psOpaque"};
            desc.colorFormats = {config.colorFormat};
            desc.depthFormat = GpuScene::kDepthFormat;
            desc.cullMode = doubleSided ? VK_CULL_MODE_NONE : VK_CULL_MODE_BACK_BIT;
            desc.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
            desc.depthTest = true;
            desc.depthWrite = alpha != 2;
            desc.blend = {alpha == 2 ? BlendState::alphaBlend() : BlendState::opaque()};
            static constexpr const char* kNames[] = {"scene opaque",  "scene opaque 2-sided", "scene masked",
                                                     "scene masked 2-sided", "scene blend", "scene blend 2-sided"};
            desc.debugName = kNames[b];
            auto pso = pm.createGraphics(desc);
            if (!pso) return Unexpected(pso.error());
            drawPso[b] = *pso;
        }
        return {};
    }

    Expected<void> createGeometryBuffers(u64 vertexCapacity, u64 indexCapacity) {
        auto vb = device.createBuffer({vertexCapacity * sizeof(Vertex),
                                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                       MemoryUsage::GpuOnly, "scene vertices"});
        auto ib = device.createBuffer({indexCapacity * sizeof(u32),
                                       VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                           VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                       MemoryUsage::GpuOnly, "scene indices"});
        if (!vb || !ib) return makeError(ErrorCode::OutOfMemory, "GpuScene: geometry buffers");
        vertexBuffer = *vb;
        indexBuffer = *ib;
        vertexRanges.reset(vertexCapacity);
        indexRanges.reset(indexCapacity);
        return {};
    }

    /// Replace `buffer` with a larger one holding the same contents.
    Expected<void> growBuffer(Buffer& buffer, u64 newSize, VkBufferUsageFlags usage, const char* name) {
        auto bigger = device.createBuffer({newSize, usage, MemoryUsage::GpuOnly, name});
        if (!bigger) return Unexpected(bigger.error());
        const Buffer old = buffer;
        auto copied = device.immediateSubmit([&](VkCommandBuffer cmd) {
            VkBufferCopy region{0, 0, old.size};
            vkCmdCopyBuffer(cmd, old.buffer, bigger->buffer, 1, &region);
            VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            mb.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
            mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            mb.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
            VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dep.memoryBarrierCount = 1;
            dep.pMemoryBarriers = &mb;
            vkCmdPipelineBarrier2(cmd, &dep);
        });
        if (!copied) {
            device.destroyBuffer(*bigger);
            return copied;
        }
        Buffer retired = old;
        device.destroyBuffer(retired); // frames in flight may still read it
        buffer = *bigger;
        return {};
    }

    Expected<u64> allocateRange(bool isVertex, u64 count) {
        RangeAllocator& ranges = isVertex ? vertexRanges : indexRanges;
        if (auto r = ranges.allocate(count)) return *r;
        processPendingFrees(true);
        if (auto r = ranges.allocate(count)) return *r;

        const u64 newCapacity = std::max(ranges.capacity() * 2, ranges.capacity() + count);
        Buffer& buf = isVertex ? vertexBuffer : indexBuffer;
        const VkBufferUsageFlags usage =
            isVertex ? (VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT)
                     : (VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                        VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        const u64 elementSize = isVertex ? sizeof(Vertex) : sizeof(u32);
        if (auto g = growBuffer(buf, newCapacity * elementSize, usage, isVertex ? "scene vertices" : "scene indices");
            !g) {
            return Unexpected(g.error());
        }
        log::info("GpuScene: {} buffer grown to {} elements", isVertex ? "vertex" : "index", newCapacity);
        ranges.grow(newCapacity);
        if (auto r = ranges.allocate(count)) return *r;
        return makeError(ErrorCode::OutOfMemory, "GpuScene: geometry allocation failed");
    }

    /// Free geometry ranges whose last possible reader has finished.
    void processPendingFrees(bool waitForAll) {
        if (pendingFrees.empty()) return;
        if (waitForAll) {
            // Only called when allocation fails: wait for the frames that could use them.
            u64 newest = 0;
            for (const auto& p : pendingFrees) newest = std::max(newest, p.frameValue);
            if (newest < device.currentFrameValue()) device.waitFrameValue(newest);
        }
        const u64 done = device.completedFrameValue();
        std::erase_if(pendingFrees, [&](const PendingRangeFree& p) {
            if (p.frameValue > done) return false;
            (p.vertices ? vertexRanges : indexRanges).release(p.offset, p.size);
            return true;
        });
    }

    // -- Draw records -------------------------------------------------------------

    void writeDraw(gpu::Draw& d, const InstanceRecord& inst, const MeshRecord& mesh) {
        const glm::mat4& m = inst.transform;
        for (int r = 0; r < 3; ++r) d.model[r] = glm::vec4(m[0][r], m[1][r], m[2][r], m[3][r]);
        const glm::mat3 n = glm::transpose(glm::inverse(glm::mat3(m)));
        for (int r = 0; r < 3; ++r) d.normalMatrix[r] = glm::vec4(n[0][r], n[1][r], n[2][r], 0.f);
        d.boundsSphere = mesh.sphere;
        d.baseVertex = static_cast<u32>(mesh.firstVertex);
        d.firstIndex = static_cast<u32>(mesh.firstIndex);
        d.indexCount = static_cast<u32>(mesh.indexCount);
        const Material* mat = materials.get(inst.material);
        d.material = mat ? inst.material.index : defaultMaterialIndex;
    }

    void addDraw(InstanceHandle h, InstanceRecord& inst) {
        const MeshRecord* mesh = meshes.get(inst.mesh);
        if (!mesh || !inst.visible || inst.drawSlot != 0xFFFFFFFFu) return;
        inst.drawSlot = static_cast<u32>(draws.size());
        draws.emplace_back();
        drawOwners.push_back(h);
        writeDraw(draws.back(), inst, *mesh);
        ++drawsVersion;
    }

    void removeDraw(InstanceRecord& inst) {
        if (inst.drawSlot == 0xFFFFFFFFu) return;
        const u32 slot = inst.drawSlot;
        const u32 last = static_cast<u32>(draws.size() - 1);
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

    void refreshDraw(const InstanceRecord& inst) {
        if (inst.drawSlot == 0xFFFFFFFFu) return;
        if (const MeshRecord* mesh = meshes.get(inst.mesh)) {
            writeDraw(draws[inst.drawSlot], inst, *mesh);
            ++drawsVersion;
        }
    }

    // -- Materials ------------------------------------------------------------------

    u32 defaultMaterialIndex = 0;
    std::vector<gpu::Material> gpuMaterials;

    u32 resolveTexture(const TextureBinding& b) const {
        const TextureRecord* t = textures.get(b.texture);
        if (!t || t->image.sampledIndex == kInvalidBindlessIndex) return gpu::kNoTexture;
        return packTexture(t->image.sampledIndex, b.sampler);
    }

    void writeMaterial(u32 index, const Material& m) {
        if (gpuMaterials.size() <= index) gpuMaterials.resize(index + 1);
        gpu::Material& g = gpuMaterials[index];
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
        g.flags = (m.doubleSided ? gpu::kMaterialDoubleSided : 0u) | (m.unlit ? gpu::kMaterialUnlit : 0u);
        g.pad0 = 0;
        g.ior = m.ior;
        g.transmission = m.transmissionFactor;
        g.thickness = m.thicknessFactor;
        g.pad1 = 0.f;
        ++materialsVersion;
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

Expected<MeshHandle> GpuScene::createMesh(std::span<const Vertex> vertices, std::span<const u32> indices,
                                          std::string_view name) {
    Impl& s = *impl_;
    if (vertices.empty() || indices.empty() || indices.size() % 3 != 0) {
        return makeError(ErrorCode::InvalidArgument, "createMesh('{}'): need vertices and a triangle list", name);
    }
    auto firstVertex = s.allocateRange(true, vertices.size());
    if (!firstVertex) return Unexpected(firstVertex.error());
    auto firstIndex = s.allocateRange(false, indices.size());
    if (!firstIndex) {
        s.vertexRanges.release(*firstVertex, vertices.size());
        return Unexpected(firstIndex.error());
    }
    auto up = s.device.uploadBuffer(s.vertexBuffer, vertices.data(), vertices.size_bytes(), *firstVertex * sizeof(Vertex));
    if (up) up = s.device.uploadBuffer(s.indexBuffer, indices.data(), indices.size_bytes(), *firstIndex * sizeof(u32));
    if (!up) {
        s.vertexRanges.release(*firstVertex, vertices.size());
        s.indexRanges.release(*firstIndex, indices.size());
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
    return s.meshes.add(std::move(rec));
}

void GpuScene::destroyMesh(MeshHandle mesh) {
    Impl& s = *impl_;
    const MeshRecord* rec = s.meshes.get(mesh);
    if (!rec) return;
    std::vector<InstanceHandle> users;
    s.instances.forEach([&](InstanceHandle h, const InstanceRecord& inst) {
        if (inst.mesh == mesh) users.push_back(h);
    });
    for (InstanceHandle h : users) removeInstance(h);
    const u64 value = s.device.currentFrameValue();
    s.pendingFrees.push_back({value, true, rec->firstVertex, rec->vertexCount});
    s.pendingFrees.push_back({value, false, rec->firstIndex, rec->indexCount});
    s.meshes.remove(mesh);
}

std::optional<Aabb> GpuScene::meshBounds(MeshHandle mesh) const {
    const MeshRecord* rec = impl_->meshes.get(mesh);
    return rec ? std::optional<Aabb>(rec->bounds) : std::nullopt;
}

// -- Textures -----------------------------------------------------------------------------

Expected<TextureHandle> GpuScene::createTexture(const ImageData& image, bool srgb, bool generateMips) {
    Impl& s = *impl_;
    if (!image.valid()) return makeError(ErrorCode::InvalidArgument, "createTexture('{}'): empty image", image.name);
    const VkFormat format = image.format == PixelFormat::Rgba32F ? VK_FORMAT_R32G32B32A32_SFLOAT
                            : srgb                                ? VK_FORMAT_R8G8B8A8_SRGB
                                                                  : VK_FORMAT_R8G8B8A8_UNORM;
    // Mip generation blits with linear filtering, which not every format supports.
    VkFormatProperties props{};
    vkGetPhysicalDeviceFormatProperties(s.device.physicalDevice(), format, &props);
    const VkFormatFeatureFlags needed = VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT |
                                        VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    const bool mips = generateMips && (props.optimalTilingFeatures & needed) == needed;

    auto img = s.device.createImage({
        .format = format,
        .width = image.width,
        .height = image.height,
        .mipLevels = mips ? 0u : 1u,
        .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        .debugName = image.name.empty() ? "texture" : image.name.c_str(),
    });
    if (!img) return Unexpected(img.error());
    if (auto up = s.device.uploadImage(*img, image.pixels.data(), image.pixels.size(), mips); !up) {
        Image dead = *img;
        s.device.destroyImage(dead);
        return Unexpected(up.error());
    }
    TextureRecord rec;
    rec.image = *img;
    rec.bytes = image.pixels.size() * (mips ? 4 : 3) / 3; // a full mip chain adds about a third
    s.textureBytes += rec.bytes;
    return s.textures.add(std::move(rec));
}

void GpuScene::destroyTexture(TextureHandle texture) {
    Impl& s = *impl_;
    TextureRecord* rec = s.textures.get(texture);
    if (!rec) return;
    s.textureBytes -= rec->bytes;
    s.device.destroyImage(rec->image);
    s.textures.remove(texture);
    // Drop references so materials never sample a slot that gets reused.
    s.materials.forEach([&](MaterialHandle h, Material& m) {
        bool touched = false;
        for (TextureBinding* b : {&m.baseColorTexture, &m.metallicRoughnessTexture, &m.normalTexture,
                                  &m.occlusionTexture, &m.emissiveTexture}) {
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
    s.writeMaterial(h.index, material);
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
    InstanceHandle h = s.instances.add(rec);
    s.addDraw(h, *s.instances.get(h));
    return h;
}

void GpuScene::setTransform(InstanceHandle instance, const glm::mat4& transform) {
    Impl& s = *impl_;
    if (InstanceRecord* inst = s.instances.get(instance)) {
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

void GpuScene::removeInstance(InstanceHandle instance) {
    Impl& s = *impl_;
    InstanceRecord* inst = s.instances.get(instance);
    if (!inst) return;
    s.removeDraw(*inst);
    if (ModelRecord* model = s.models.get(inst->owner)) std::erase(model->info.instances, instance);
    s.instances.remove(instance);
}

// -- Models -------------------------------------------------------------------------------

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
    }

    // Upload each (image, color space) pair once.
    std::vector<TextureHandle> srgbImages(data.images.size()), linearImages(data.images.size());
    for (usize i = 0; i < data.images.size(); ++i) {
        for (const bool srgb : {true, false}) {
            if (!(usage[i] & (srgb ? 1 : 2))) continue;
            auto t = createTexture(data.images[i], srgb);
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
        mat.thicknessFactor = m.thicknessFactor;
        auto h = createMaterial(mat);
        if (!h) return fail(h.error());
        info.materials.push_back(*h);
    }

    for (const auto& mesh : data.meshes) {
        auto h = createMesh(mesh.vertices, mesh.indices, mesh.name);
        if (!h) return fail(h.error());
        info.meshes.push_back(*h);
        const bool hasMaterial = mesh.material >= 0 && mesh.material < static_cast<i32>(info.materials.size());
        info.meshMaterials.push_back(hasMaterial ? info.materials[mesh.material] : defaultMaterial_);
        info.triangles += mesh.indices.size() / 3;
    }

    for (const auto& node : data.nodes) {
        if (!node.inScene) continue;
        for (u32 m : node.meshes) rec.placements.emplace_back(m, node.world);
    }
    return impl_->models.add(std::move(rec));
}

std::vector<InstanceHandle> GpuScene::instantiate(ModelHandle handle, const glm::mat4& transform) {
    std::vector<InstanceHandle> created;
    ModelRecord* rec = impl_->models.get(handle);
    if (!rec) return created;
    for (const auto& [mesh, world] : rec->placements) {
        if (mesh >= rec->info.meshes.size()) continue;
        auto inst = addInstance(rec->info.meshes[mesh], rec->info.meshMaterials[mesh], transform * world);
        if (!inst) {
            log::warn("instantiate('{}'): {}", rec->info.name, inst.error().message);
            break;
        }
        impl_->instances.get(*inst)->owner = handle;
        created.push_back(*inst);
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

void GpuScene::addPasses(FrameContext& frame, const SceneView& view, GraphImage color, GraphImage depth) {
    Impl& s = *impl_;
    s.processPendingFrees(false);
    Impl::FrameBuffers& fb = s.frames[frame.frameSlot];

    // Statistics written by this slot's previous frame (its GPU work has completed:
    // the renderer waited for it in beginFrame).
    if (fb.readbackValid) {
        vmaInvalidateAllocation(s.device.allocator(), fb.readback.allocation, 0, VK_WHOLE_SIZE);
        std::memcpy(s.visible.data(), fb.readback.mapped, sizeof(u32) * kBucketCount);
    }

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

    const SceneEnvironment& env = view.environment;
    gpu::SceneGlobals g{};
    g.view = view.view;
    g.proj = view.proj;
    g.viewProj = view.proj * view.view;
    g.cameraPosition = glm::vec4(glm::vec3(glm::inverse(view.view)[3]), 1.f);
    const auto planes = frustumPlanes(view.cullViewProj ? *view.cullViewProj : g.viewProj);
    for (int i = 0; i < 6; ++i) g.frustum[i] = planes[i];
    const f32 sunLen = glm::length(env.sunDirection);
    g.sunDirection = glm::vec4(sunLen > 0.f ? env.sunDirection / sunLen : glm::vec3(0, -1, 0), env.sunIntensity);
    g.sunColor = glm::vec4(env.sunColor, 1.f);
    g.skyColor = glm::vec4(env.skyColor * env.ambientIntensity, 1.f);
    g.groundColor = glm::vec4(env.groundColor * env.ambientIntensity, 1.f);
    g.vertices = s.vertexBuffer.address;
    g.draws = fb.draws.address;
    g.materials = fb.materials.address;
    g.commands = s.commands.address;
    g.counts = s.counts.address;
    g.drawCount = static_cast<u32>(s.draws.size());
    g.bucketCapacity = s.config.maxInstances;
    g.flags = view.frustumCulling ? gpu::kSceneCulling : 0u;
    g.debugView = static_cast<u32>(view.debugView);
    std::memcpy(fb.globals.mapped, &g, sizeof(g));
    vmaFlushAllocation(s.device.allocator(), fb.globals.allocation, 0, VK_WHOLE_SIZE);

    RenderGraph& graph = frame.graph;
    const GraphBuffer counts = graph.importBuffer("scene counts", s.counts);
    const GraphBuffer commands = graph.importBuffer("scene commands", s.commands);
    const GraphBuffer readback = graph.importBuffer("scene readback", fb.readback);
    const gpu::ScenePush basePush{fb.globals.address, 0, 0};
    const u32 drawCount = g.drawCount;
    const u32 capacity = s.config.maxInstances;
    const VkBuffer countsBuffer = s.counts.buffer;
    const VkBuffer commandsBuffer = s.commands.buffer;
    const VkBuffer indexBuffer = s.indexBuffer.buffer;

    graph.addTransferPass(
        "scene: reset counts", [&](PassBuilder& b) { b.buffer(counts, BufferAccess::TransferDst); },
        [countsBuffer](PassContext& ctx) { vkCmdFillBuffer(ctx.cmd(), countsBuffer, 0, kBucketCount * sizeof(u32), 0); });

    if (drawCount > 0) {
        const PipelineHandle cull = s.cullPso;
        graph.addComputePass(
            "scene: cull",
            [&](PassBuilder& b) {
                b.buffer(counts, BufferAccess::StorageReadWrite, ShaderStages::Compute);
                b.buffer(commands, BufferAccess::StorageWrite, ShaderStages::Compute);
            },
            [cull, basePush, drawCount](PassContext& ctx) {
                ctx.bindPipeline(cull);
                ctx.pushConstants(basePush);
                ctx.dispatch((drawCount + 63) / 64);
            });
    }

    std::array<PipelineHandle, kBucketCount> psos;
    std::copy(std::begin(s.drawPso), std::end(s.drawPso), psos.begin());
    const std::optional<glm::vec4> clearColor = view.clearColor;
    const bool clearDepth = view.clearDepth;
    graph.addGraphicsPass(
        "scene: draw",
        [&](PassBuilder& b) {
            if (clearColor) {
                b.color(color, LoadOp::Clear, *clearColor);
            } else {
                b.color(color, LoadOp::Load);
            }
            b.depth(depth, clearDepth ? LoadOp::Clear : LoadOp::Load, 0.f, true);
            b.buffer(commands, BufferAccess::Indirect);
            b.buffer(counts, BufferAccess::Indirect);
        },
        [psos, basePush, drawCount, capacity, countsBuffer, commandsBuffer, indexBuffer](PassContext& ctx) {
            if (drawCount == 0) return;
            vkCmdBindIndexBuffer(ctx.cmd(), indexBuffer, 0, VK_INDEX_TYPE_UINT32);
            // Opaque and masked first (depth writes on), blended last.
            for (u32 bucket = 0; bucket < kBucketCount; ++bucket) {
                ctx.bindPipeline(psos[bucket]);
                gpu::ScenePush push = basePush;
                push.bucket = bucket;
                ctx.pushConstants(push);
                vkCmdDrawIndexedIndirectCount(ctx.cmd(), commandsBuffer,
                                              u64(bucket) * capacity * sizeof(gpu::DrawCommand), countsBuffer,
                                              bucket * sizeof(u32), capacity, sizeof(gpu::DrawCommand));
            }
        });

    const VkBuffer readbackBuffer = fb.readback.buffer;
    graph.addTransferPass(
        "scene: stats readback",
        [&](PassBuilder& b) {
            b.buffer(counts, BufferAccess::TransferSrc);
            b.buffer(readback, BufferAccess::TransferDst);
        },
        [countsBuffer, readbackBuffer](PassContext& ctx) {
            VkBufferCopy region{0, 0, kBucketCount * sizeof(u32)};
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
    fb.readbackValid = true;
}

GpuSceneStats GpuScene::stats() const {
    const Impl& s = *impl_;
    GpuSceneStats st;
    st.meshes = s.meshes.size();
    st.textures = s.textures.size();
    st.materials = s.materials.size();
    st.instances = s.instances.size();
    st.drawRecords = static_cast<u32>(s.draws.size());
    st.models = s.models.size();
    st.verticesUsed = s.vertexRanges.used();
    st.vertexCapacity = s.vertexRanges.capacity();
    st.indicesUsed = s.indexRanges.used();
    st.indexCapacity = s.indexRanges.capacity();
    st.textureBytes = s.textureBytes;
    for (u32 b = 0; b < kBucketCount; ++b) {
        st.visibleDraws[b] = std::min(s.visible[b], s.config.maxInstances);
        st.totalVisibleDraws += st.visibleDraws[b];
    }
    return st;
}

} // namespace iroha
