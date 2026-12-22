#include "iroha/render/render_graph.hpp"

#include "iroha/core/log.hpp"
#include "iroha/render/bindless.hpp"
#include "iroha/render/device.hpp"
#include "iroha/render/pipeline.hpp"

#include <algorithm>
#include <optional>
#include <unordered_map>
#include <vector>

namespace iroha {

namespace {

/// Synchronization state of one resource, carried between passes (and frames).
struct SyncState {
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkPipelineStageFlags2 writeStages = 0; ///< stages of the last write (and later layout transitions)
    VkAccessFlags2 writeAccess = 0;        ///< accesses of the last write
    VkPipelineStageFlags2 readStages = 0;  ///< stages that read since the last write
    VkPipelineStageFlags2 syncedReads = 0; ///< read stages already made dependent on the last write
};

struct Use {
    u32 resource = 0;
    VkPipelineStageFlags2 stages = 0;
    VkAccessFlags2 access = 0;
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    bool write = false;
    VkImageUsageFlags usage = 0; ///< image usage flag this use requires
};

struct Attachment {
    u32 image = 0;
    LoadOp load = LoadOp::Load;
    VkClearValue clear{};
};

enum class PassType : u8 { Graphics, Compute, Transfer };

struct Pass {
    std::string name;
    PassType type = PassType::Graphics;
    std::vector<Use> images;
    std::vector<Use> buffers;
    std::vector<Attachment> colors;
    std::optional<Attachment> depth;
    bool depthWrite = true;
    PassExecute execute;
};

struct ImageRecord {
    std::string name;
    GraphImageDesc desc;
    bool transient = false;
    bool swapchain = false;
    Image physical;              ///< filled at execute for transients
    VkImageLayout layoutIfUnknown = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImageLayout finalLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImageUsageFlags usage = 0; ///< union over all uses this frame
    bool written = false;
    SyncState* state = nullptr;  ///< points into pool / persistent map / local storage
    bool firstUseThisFrame = true;
};

struct BufferRecord {
    std::string name;
    Buffer physical;
    SyncState* state = nullptr;
};

struct PoolEntry {
    GraphImageDesc desc;
    VkImageUsageFlags usage = 0;
    Image image;
    SyncState state;
    u64 lastFrame = 0;
    bool inUse = false;
};

bool sameDesc(const GraphImageDesc& a, const GraphImageDesc& b) {
    return a.dimension == b.dimension && a.format == b.format && a.width == b.width && a.height == b.height &&
           a.depth == b.depth && a.mipLevels == b.mipLevels && a.arrayLayers == b.arrayLayers;
}

VkPipelineStageFlags2 shaderStages(ShaderStages s) {
    VkPipelineStageFlags2 out = 0;
    const auto bits = static_cast<u8>(s);
    if (bits & static_cast<u8>(ShaderStages::Vertex)) out |= VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;
    if (bits & static_cast<u8>(ShaderStages::Fragment)) out |= VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
    if (bits & static_cast<u8>(ShaderStages::Compute)) out |= VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    return out;
}

VkAttachmentLoadOp toVk(LoadOp op) {
    switch (op) {
    case LoadOp::Clear: return VK_ATTACHMENT_LOAD_OP_CLEAR;
    case LoadOp::DontCare: return VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    case LoadOp::Load:
    default: return VK_ATTACHMENT_LOAD_OP_LOAD;
    }
}

u64 bytesPerPixel(VkFormat f) {
    switch (f) {
    case VK_FORMAT_R16G16B16A16_SFLOAT: return 8;
    case VK_FORMAT_R32G32B32A32_SFLOAT: return 16;
    case VK_FORMAT_R8_UNORM: return 1;
    case VK_FORMAT_R16_SFLOAT:
    case VK_FORMAT_R8G8_UNORM: return 2;
    case VK_FORMAT_R16G16_SFLOAT: return 4;
    default: return 4;
    }
}

} // namespace

/// Passes past this many are not timed (their time goes to nobody).
constexpr usize kMaxTimedPasses = 255;

struct RenderGraph::Impl {
    explicit Impl(Device& d) : device(d) {
        u32 count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(d.physicalDevice(), &count, nullptr);
        std::vector<VkQueueFamilyProperties> families(count);
        vkGetPhysicalDeviceQueueFamilyProperties(d.physicalDevice(), &count, families.data());
        timestampBits = d.graphicsQueueFamily() < count ? families[d.graphicsQueueFamily()].timestampValidBits : 0;
    }

    /// One frame in flight's timestamps: the frame's start, then the end of each pass.
    struct TimerSlot {
        VkQueryPool pool = VK_NULL_HANDLE;
        std::vector<std::string> names; ///< written by the last frame recorded in this slot
        VkQueryPool counters = VK_NULL_HANDLE; ///< vertex and fragment shader runs, per pass index
        std::vector<bool> counted;             ///< which of `names` have them
    };
    std::vector<TimerSlot> timers;
    u32 timestampBits = 0;

    TimerSlot* beginTimings(VkCommandBuffer cmd, u32 slot, bool counters) {
        if (timestampBits == 0) return nullptr;
        if (timers.size() <= slot) timers.resize(slot + 1);
        TimerSlot& t = timers[slot];
        if (!t.pool) {
            VkQueryPoolCreateInfo ci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            ci.queryType = VK_QUERY_TYPE_TIMESTAMP;
            ci.queryCount = static_cast<u32>(kMaxTimedPasses) + 1;
            if (vkCreateQueryPool(device.handle(), &ci, nullptr, &t.pool) != VK_SUCCESS) {
                log::warn("Render graph: no timestamp queries, passes are not timed");
                timestampBits = 0;
                return nullptr;
            }
        }
        if (counters && !t.counters && device.info().pipelineStatistics) {
            VkQueryPoolCreateInfo ci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            ci.queryType = VK_QUERY_TYPE_PIPELINE_STATISTICS;
            ci.queryCount = static_cast<u32>(kMaxTimedPasses);
            ci.pipelineStatistics = VK_QUERY_PIPELINE_STATISTIC_VERTEX_SHADER_INVOCATIONS_BIT |
                                    VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT;
            if (vkCreateQueryPool(device.handle(), &ci, nullptr, &t.counters) != VK_SUCCESS) t.counters = VK_NULL_HANDLE;
        }
        t.names.clear();
        t.counted.clear();
        if (counters && t.counters) vkCmdResetQueryPool(cmd, t.counters, 0, static_cast<u32>(kMaxTimedPasses));
        vkCmdResetQueryPool(cmd, t.pool, 0, static_cast<u32>(kMaxTimedPasses) + 1);
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, t.pool, 0);
        return &t;
    }

    void readTimings(u32 slot, std::vector<PassTiming>& out) {
        if (slot >= timers.size() || timers[slot].names.empty()) return;
        TimerSlot& t = timers[slot];
        std::vector<u64> ticks(t.names.size() + 1);
        const VkResult r = vkGetQueryPoolResults(device.handle(), t.pool, 0, static_cast<u32>(ticks.size()),
                                                 ticks.size() * sizeof(u64), ticks.data(), sizeof(u64),
                                                 VK_QUERY_RESULT_64_BIT);
        if (r != VK_SUCCESS) return;
        const u64 mask = timestampBits >= 64 ? ~u64{0} : (u64{1} << timestampBits) - 1;
        const f64 toMs = static_cast<f64>(device.info().limits.timestampPeriod) * 1e-6;
        std::vector<PassTiming> now;
        for (usize i = 0; i < t.names.size(); ++i) {
            const u64 passed = (ticks[i + 1] - ticks[i]) & mask;
            // A step back (possible where stages report out of order) counts as nothing.
            const f64 ms = passed > mask / 2 ? 0.0 : static_cast<f64>(passed) * toMs;
            u64 runs[2] = {0, 0};
            if (t.counted[i] &&
                vkGetQueryPoolResults(device.handle(), t.counters, static_cast<u32>(i), 1, sizeof(runs), runs,
                                      sizeof(runs), VK_QUERY_RESULT_64_BIT) != VK_SUCCESS)
                runs[0] = runs[1] = 0;
            auto same = std::ranges::find(now, t.names[i], &PassTiming::name);
            if (same == now.end()) same = now.insert(now.end(), {.name = t.names[i]});
            same->ms += ms;
            same->vertices += runs[0];
            same->fragments += runs[1];
        }
        for (PassTiming& p : now) {
            const auto before = std::ranges::find(out, p.name, &PassTiming::name);
            p.meanMs = before == out.end() ? p.ms : before->meanMs + (p.ms - before->meanMs) / 30.0;
        }
        out = std::move(now);
        t.names.clear();
    }

    Device& device;
    std::vector<ImageRecord> images;
    std::vector<BufferRecord> buffers;
    std::vector<Pass> passes;

    // Persistent across frames.
    std::vector<std::unique_ptr<PoolEntry>> pool; // unique_ptr: SyncState pointers stay valid
    std::unordered_map<u64, SyncState> importedImageStates; // by Image::id
    std::unordered_map<u64, u64> importedImageLastFrame;
    std::unordered_map<u64, SyncState> importedBufferStates; // by Buffer::id
    std::vector<SyncState> localStates; // swapchain images (fresh each frame)
    u64 frame = 0;
    u32 barrierCount = 0;

    void addImageUse(u32 pass, GraphImage img, VkPipelineStageFlags2 stages, VkAccessFlags2 access,
                     VkImageLayout layout, bool write, VkImageUsageFlags usage) {
        IROHA_ASSERT(img.valid() && img.index < images.size(), "invalid GraphImage in pass '{}'", passes[pass].name);
        auto& p = passes[pass];
        for (const auto& u : p.images) {
            IROHA_ASSERT(u.resource != img.index, "pass '{}' declares image '{}' twice", p.name,
                         images[img.index].name);
        }
        p.images.push_back({img.index, stages, access, layout, write, usage});
        images[img.index].usage |= usage;
        if (write) images[img.index].written = true;
    }

    void addBufferUse(u32 pass, GraphBuffer buf, VkPipelineStageFlags2 stages, VkAccessFlags2 access, bool write) {
        IROHA_ASSERT(buf.valid() && buf.index < buffers.size(), "invalid GraphBuffer in pass '{}'", passes[pass].name);
        passes[pass].buffers.push_back({buf.index, stages, access, VK_IMAGE_LAYOUT_UNDEFINED, write, 0});
    }

    void realizeTransients() {
        for (auto& e : pool) e->inUse = false;
        for (auto& rec : images) {
            if (!rec.transient) continue;
            if (rec.usage == 0) rec.usage = VK_IMAGE_USAGE_SAMPLED_BIT; // declared but unused
            PoolEntry* found = nullptr;
            for (auto& e : pool) {
                if (!e->inUse && e->usage == rec.usage && sameDesc(e->desc, rec.desc)) {
                    found = e.get();
                    break;
                }
            }
            if (!found) {
                ImageDesc d;
                d.dimension = rec.desc.dimension;
                d.format = rec.desc.format;
                d.width = rec.desc.width;
                d.height = rec.desc.height;
                d.depth = rec.desc.depth;
                d.mipLevels = rec.desc.mipLevels;
                d.arrayLayers = rec.desc.arrayLayers;
                d.usage = rec.usage;
                d.debugName = rec.name.c_str();
                auto img = device.createImage(d);
                if (!img) {
                    log::error("Render graph: cannot create transient '{}': {}", rec.name, img.error().message);
                    continue;
                }
                auto e = std::make_unique<PoolEntry>();
                e->desc = rec.desc;
                e->usage = rec.usage;
                e->image = *img;
                found = e.get();
                pool.push_back(std::move(e));
            }
            found->inUse = true;
            found->lastFrame = frame;
            rec.physical = found->image;
            rec.state = &found->state;
        }

        // Release entries unused for a few frames (deferred: a frame in flight may use them).
        std::erase_if(pool, [&](std::unique_ptr<PoolEntry>& e) {
            if (e->inUse || frame - e->lastFrame <= 3) return false;
            device.destroyImage(e->image);
            return true;
        });
    }

    // Append the barrier needed before `use` and update the resource state.
    void syncImage(ImageRecord& rec, const Use& use, std::vector<VkImageMemoryBarrier2>& out) {
        SyncState& s = *rec.state;
        // Transient contents never carry over between frames: discard on first use.
        const VkImageLayout oldLayout =
            (rec.transient && rec.firstUseThisFrame) ? VK_IMAGE_LAYOUT_UNDEFINED : s.layout;
        rec.firstUseThisFrame = false;

        const bool layoutChange = oldLayout != use.layout;
        bool needBarrier = false;
        VkPipelineStageFlags2 srcStages = 0;
        VkAccessFlags2 srcAccess = 0;

        if (use.write || layoutChange) {
            srcStages = s.writeStages | s.readStages;
            srcAccess = s.writeAccess;
            needBarrier = srcStages != 0 || oldLayout != use.layout;
        } else if (s.writeStages != 0 && (use.stages & ~s.syncedReads) != 0) {
            // Read after write in the same layout: one barrier per new reader stage.
            srcStages = s.writeStages;
            srcAccess = s.writeAccess;
            needBarrier = true;
        }

        if (needBarrier) {
            VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
            b.srcStageMask = srcStages ? srcStages : VK_PIPELINE_STAGE_2_NONE;
            b.srcAccessMask = srcAccess;
            b.dstStageMask = use.stages;
            b.dstAccessMask = use.access;
            b.oldLayout = oldLayout;
            b.newLayout = use.layout;
            b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.image = rec.physical.image;
            b.subresourceRange = {rec.physical.aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
            out.push_back(b);
        }

        if (use.write) {
            s.writeStages = use.stages;
            s.writeAccess = use.access;
            s.readStages = 0;
            s.syncedReads = 0;
        } else {
            if (layoutChange) {
                // The transition is a write that happens before use.stages; later readers
                // must chain from here, and still see the previous write's data.
                s.writeStages |= use.stages;
                s.syncedReads = use.stages;
            } else {
                s.syncedReads |= use.stages;
            }
            s.readStages |= use.stages;
        }
        s.layout = use.layout;
    }

    void syncBuffer(BufferRecord& rec, const Use& use, std::vector<VkBufferMemoryBarrier2>& out) {
        SyncState& s = *rec.state;
        bool needBarrier = false;
        VkPipelineStageFlags2 srcStages = 0;
        VkAccessFlags2 srcAccess = 0;
        if (use.write) {
            srcStages = s.writeStages | s.readStages;
            srcAccess = s.writeAccess;
            needBarrier = srcStages != 0;
        } else if (s.writeStages != 0 && (use.stages & ~s.syncedReads) != 0) {
            srcStages = s.writeStages;
            srcAccess = s.writeAccess;
            needBarrier = true;
        }
        if (needBarrier) {
            VkBufferMemoryBarrier2 b{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
            b.srcStageMask = srcStages;
            b.srcAccessMask = srcAccess;
            b.dstStageMask = use.stages;
            b.dstAccessMask = use.access;
            b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.buffer = rec.physical.buffer;
            b.offset = 0;
            b.size = VK_WHOLE_SIZE;
            out.push_back(b);
        }
        if (use.write) {
            s.writeStages = use.stages;
            s.writeAccess = use.access;
            s.readStages = 0;
            s.syncedReads = 0;
        } else {
            s.readStages |= use.stages;
            s.syncedReads |= use.stages;
        }
    }

    void emit(VkCommandBuffer cmd, std::vector<VkImageMemoryBarrier2>& ib, std::vector<VkBufferMemoryBarrier2>& bb) {
        if (ib.empty() && bb.empty()) return;
        VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di.imageMemoryBarrierCount = static_cast<u32>(ib.size());
        di.pImageMemoryBarriers = ib.data();
        di.bufferMemoryBarrierCount = static_cast<u32>(bb.size());
        di.pBufferMemoryBarriers = bb.data();
        vkCmdPipelineBarrier2(cmd, &di);
        barrierCount += static_cast<u32>(ib.size() + bb.size());
        ib.clear();
        bb.clear();
    }
};

// -- PassBuilder ----------------------------------------------------------------------------------

PassBuilder& PassBuilder::color(GraphImage image, LoadOp load, glm::vec4 clear) {
    auto& impl = *graph_.impl_;
    VkAccessFlags2 access = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    if (load == LoadOp::Load) access |= VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT;
    impl.addImageUse(pass_, image, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, access,
                     VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, true, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
    Attachment a;
    a.image = image.index;
    a.load = load;
    a.clear.color = {{clear.r, clear.g, clear.b, clear.a}};
    impl.passes[pass_].colors.push_back(a);
    return *this;
}

PassBuilder& PassBuilder::depth(GraphImage image, LoadOp load, f32 clearDepth, bool write) {
    auto& impl = *graph_.impl_;
    const bool stencil = hasStencil(impl.images[image.index].desc.format);
    VkAccessFlags2 access = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
    if (write) access |= VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    VkImageLayout layout = write ? (stencil ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                                            : VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL)
                                 : (stencil ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
                                            : VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL);
    impl.addImageUse(pass_, image,
                     VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                     access, layout, write || load == LoadOp::Clear, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
    Attachment a;
    a.image = image.index;
    a.load = load;
    a.clear.depthStencil = {clearDepth, 0};
    impl.passes[pass_].depth = a;
    impl.passes[pass_].depthWrite = write;
    return *this;
}

PassBuilder& PassBuilder::sampled(GraphImage image, ShaderStages stages) {
    graph_.impl_->addImageUse(pass_, image, shaderStages(stages), VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                              VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, false, VK_IMAGE_USAGE_SAMPLED_BIT);
    return *this;
}

PassBuilder& PassBuilder::storageRead(GraphImage image, ShaderStages stages) {
    graph_.impl_->addImageUse(pass_, image, shaderStages(stages), VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
                              VK_IMAGE_LAYOUT_GENERAL, false, VK_IMAGE_USAGE_STORAGE_BIT);
    return *this;
}

PassBuilder& PassBuilder::storageWrite(GraphImage image, ShaderStages stages) {
    graph_.impl_->addImageUse(pass_, image, shaderStages(stages), VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                              VK_IMAGE_LAYOUT_GENERAL, true, VK_IMAGE_USAGE_STORAGE_BIT);
    return *this;
}

PassBuilder& PassBuilder::storageReadWrite(GraphImage image, ShaderStages stages) {
    graph_.impl_->addImageUse(pass_, image, shaderStages(stages),
                              VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                              VK_IMAGE_LAYOUT_GENERAL, true, VK_IMAGE_USAGE_STORAGE_BIT);
    return *this;
}

PassBuilder& PassBuilder::transferSrc(GraphImage image) {
    graph_.impl_->addImageUse(pass_, image, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                              VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, false, VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    return *this;
}

PassBuilder& PassBuilder::transferDst(GraphImage image) {
    graph_.impl_->addImageUse(pass_, image, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                              VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, true, VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    return *this;
}

PassBuilder& PassBuilder::buffer(GraphBuffer buffer, BufferAccess access, ShaderStages stages) {
    VkPipelineStageFlags2 st = shaderStages(stages);
    VkAccessFlags2 ac = 0;
    bool write = false;
    switch (access) {
    case BufferAccess::StorageRead: ac = VK_ACCESS_2_SHADER_STORAGE_READ_BIT; break;
    case BufferAccess::StorageWrite: ac = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT; write = true; break;
    case BufferAccess::StorageReadWrite:
        ac = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        write = true;
        break;
    case BufferAccess::Uniform: ac = VK_ACCESS_2_UNIFORM_READ_BIT; break;
    case BufferAccess::Vertex:
        st = VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT;
        ac = VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT;
        break;
    case BufferAccess::Index:
        st = VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT;
        ac = VK_ACCESS_2_INDEX_READ_BIT;
        break;
    case BufferAccess::Indirect:
        st = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
        ac = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
        break;
    case BufferAccess::TransferSrc:
        st = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        ac = VK_ACCESS_2_TRANSFER_READ_BIT;
        break;
    case BufferAccess::TransferDst:
        st = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        ac = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        write = true;
        break;
    }
    graph_.impl_->addBufferUse(pass_, buffer, st, ac, write);
    return *this;
}

// -- PassContext ------------------------------------------------------------------------------------

const Image& PassContext::image(GraphImage image) const { return graph_.impl_->images[image.index].physical; }

BindlessIndex PassContext::sampledIndex(GraphImage image) const {
    const auto& rec = graph_.impl_->images[image.index];
    IROHA_ASSERT(rec.physical.sampledIndex != kInvalidBindlessIndex, "image '{}' has no sampled slot", rec.name);
    return rec.physical.sampledIndex;
}

BindlessIndex PassContext::storageIndex(GraphImage image) const {
    const auto& rec = graph_.impl_->images[image.index];
    IROHA_ASSERT(rec.physical.storageIndex != kInvalidBindlessIndex, "image '{}' has no storage slot", rec.name);
    return rec.physical.storageIndex;
}

const Buffer& PassContext::buffer(GraphBuffer buffer) const { return graph_.impl_->buffers[buffer.index].physical; }

void PassContext::bindPipeline(PipelineHandle pipeline) {
    vkCmdBindPipeline(cmd_, pipelines_.bindPoint(pipeline), pipelines_.pipeline(pipeline));
}

void PassContext::pushConstantsRaw(const void* data, u32 size) {
    vkCmdPushConstants(cmd_, device_.bindless().pipelineLayout(), VK_SHADER_STAGE_ALL, 0, size, data);
}

void PassContext::drawFullscreen() { vkCmdDraw(cmd_, 3, 1, 0, 0); }

void PassContext::dispatch(u32 x, u32 y, u32 z) { vkCmdDispatch(cmd_, x, y, z); }

void PassContext::dispatchFor(u32 width, u32 height, u32 depth, u32 gx, u32 gy, u32 gz) {
    vkCmdDispatch(cmd_, (width + gx - 1) / gx, (height + gy - 1) / gy, (depth + gz - 1) / gz);
}

// -- RenderGraph ---------------------------------------------------------------------------------------

RenderGraph::RenderGraph(Device& device) : impl_(std::make_unique<Impl>(device)) {}

RenderGraph::~RenderGraph() { releaseAll(); }

void RenderGraph::releaseAll() {
    for (auto& e : impl_->pool) impl_->device.destroyImage(e->image);
    impl_->pool.clear();
    for (Impl::TimerSlot& t : impl_->timers) {
        vkDestroyQueryPool(impl_->device.handle(), t.pool, nullptr);
        vkDestroyQueryPool(impl_->device.handle(), t.counters, nullptr);
    }
    impl_->timers.clear();
}

GraphImage RenderGraph::createImage(std::string_view name, const GraphImageDesc& desc) {
    ImageRecord rec;
    rec.name = name;
    rec.desc = desc;
    rec.desc.width = std::max(desc.width, 1u);
    rec.desc.height = std::max(desc.height, 1u);
    rec.transient = true;
    impl_->images.push_back(std::move(rec));
    return GraphImage{static_cast<u32>(impl_->images.size() - 1)};
}

GraphImage RenderGraph::importImage(std::string_view name, const Image& image, VkImageLayout layoutIfUnknown,
                                    VkImageLayout finalLayout) {
    IROHA_ASSERT(image.valid(), "importImage('{}'): invalid image", name);
    ImageRecord rec;
    rec.name = name;
    rec.desc = {image.dimension, image.format,          image.extent.width, image.extent.height,
                image.extent.depth, image.mipLevels,    image.arrayLayers};
    rec.physical = image;
    rec.layoutIfUnknown = layoutIfUnknown;
    rec.finalLayout = finalLayout;
    impl_->images.push_back(std::move(rec));
    return GraphImage{static_cast<u32>(impl_->images.size() - 1)};
}

GraphImage RenderGraph::importSwapchainImage(VkImage image, VkImageView view, VkFormat format, VkExtent2D extent) {
    ImageRecord rec;
    rec.name = "backbuffer";
    rec.desc = {ImageDimension::Tex2D, format, extent.width, extent.height, 1, 1, 1};
    rec.physical.image = image;
    rec.physical.view = view;
    rec.physical.format = format;
    rec.physical.extent = {extent.width, extent.height, 1};
    rec.physical.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    rec.swapchain = true;
    rec.finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    impl_->images.push_back(std::move(rec));
    return GraphImage{static_cast<u32>(impl_->images.size() - 1)};
}

GraphBuffer RenderGraph::importBuffer(std::string_view name, const Buffer& buffer) {
    IROHA_ASSERT(buffer.valid(), "importBuffer('{}'): invalid buffer", name);
    BufferRecord rec;
    rec.name = name;
    rec.physical = buffer;
    impl_->buffers.push_back(std::move(rec));
    return GraphBuffer{static_cast<u32>(impl_->buffers.size() - 1)};
}

void RenderGraph::addGraphicsPass(std::string_view name, const PassSetup& setup, PassExecute execute) {
    Pass p;
    p.name = name;
    p.type = PassType::Graphics;
    p.execute = std::move(execute);
    impl_->passes.push_back(std::move(p));
    PassBuilder b(*this, static_cast<u32>(impl_->passes.size() - 1));
    if (setup) setup(b);
    IROHA_ASSERT(!impl_->passes.back().colors.empty() || impl_->passes.back().depth,
                 "graphics pass '{}' has no attachments", name);
}

void RenderGraph::addComputePass(std::string_view name, const PassSetup& setup, PassExecute execute) {
    Pass p;
    p.name = name;
    p.type = PassType::Compute;
    p.execute = std::move(execute);
    impl_->passes.push_back(std::move(p));
    PassBuilder b(*this, static_cast<u32>(impl_->passes.size() - 1));
    if (setup) setup(b);
}

void RenderGraph::addTransferPass(std::string_view name, const PassSetup& setup, PassExecute execute) {
    Pass p;
    p.name = name;
    p.type = PassType::Transfer;
    p.execute = std::move(execute);
    impl_->passes.push_back(std::move(p));
    PassBuilder b(*this, static_cast<u32>(impl_->passes.size() - 1));
    if (setup) setup(b);
}

const GraphImageDesc& RenderGraph::desc(GraphImage image) const { return impl_->images[image.index].desc; }

bool RenderGraph::isWritten(GraphImage image) const {
    return image.valid() && image.index < impl_->images.size() && impl_->images[image.index].written;
}

void RenderGraph::reset() {
    impl_->images.clear();
    impl_->buffers.clear();
    impl_->passes.clear();
    impl_->localStates.clear();
}

void RenderGraph::execute(VkCommandBuffer cmd, PipelineManager& pipelines, u32 slot) {
    auto& impl = *impl_;
    impl.readTimings(slot, timings_);
    Impl::TimerSlot* timer = timingsOn_ ? impl.beginTimings(cmd, slot, countersOn_) : nullptr;
    if (!timingsOn_) timings_.clear();
    ++impl.frame;
    impl.barrierCount = 0;

    impl.realizeTransients();

    // Bind every record to its synchronization state.
    impl.localStates.resize(impl.images.size());
    for (usize i = 0; i < impl.images.size(); ++i) {
        auto& rec = impl.images[i];
        rec.firstUseThisFrame = true;
        if (rec.transient) continue; // set by realizeTransients
        if (rec.swapchain) {
            // The acquire semaphore is waited at COLOR_ATTACHMENT_OUTPUT; chain from it.
            impl.localStates[i] = SyncState{};
            impl.localStates[i].writeStages = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
            rec.state = &impl.localStates[i];
            continue;
        }
        auto [it, inserted] = impl.importedImageStates.try_emplace(rec.physical.id);
        if (inserted) it->second.layout = rec.layoutIfUnknown;
        impl.importedImageLastFrame[rec.physical.id] = impl.frame;
        rec.state = &it->second;
    }
    for (auto& rec : impl.buffers) {
        rec.state = &impl.importedBufferStates[rec.physical.id];
    }

    std::vector<VkImageMemoryBarrier2> imageBarriers;
    std::vector<VkBufferMemoryBarrier2> bufferBarriers;
    const auto& heap = impl.device.bindless();

    for (auto& pass : impl.passes) {
        impl.device.beginLabel(cmd, pass.name.c_str(),
                               pass.type == PassType::Compute ? glm::vec4(0.4f, 0.7f, 1.f, 1.f)
                                                              : glm::vec4(1.f, 0.7f, 0.4f, 1.f));
        for (const auto& use : pass.images) {
            auto& rec = impl.images[use.resource];
            if (!rec.physical.valid() || !rec.state) continue;
            impl.syncImage(rec, use, imageBarriers);
        }
        for (const auto& use : pass.buffers) impl.syncBuffer(impl.buffers[use.resource], use, bufferBarriers);
        impl.emit(cmd, imageBarriers, bufferBarriers);

        heap.bind(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
        heap.bind(cmd, VK_PIPELINE_BIND_POINT_COMPUTE);

        PassContext ctx(*this, impl.device, pipelines, cmd);

        const bool rendering = pass.type == PassType::Graphics && (!pass.colors.empty() || pass.depth);
        const bool counting =
            rendering && countersOn_ && timer && timer->counters && timer->names.size() < kMaxTimedPasses;
        if (rendering) {
            std::vector<VkRenderingAttachmentInfo> colors;
            VkExtent2D extent{0, 0};
            // Layered images (Image::attachmentView) are rendered with every layer at once.
            u32 layers = 0;
            auto attachmentView = [&](const Image& img) {
                if (img.attachmentView) {
                    layers = layers == 0 ? img.arrayLayers : std::min(layers, img.arrayLayers);
                    return img.attachmentView;
                }
                layers = 1;
                return img.view;
            };
            for (const auto& a : pass.colors) {
                const auto& img = impl.images[a.image].physical;
                VkRenderingAttachmentInfo ai{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                ai.imageView = attachmentView(img);
                ai.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                ai.loadOp = toVk(a.load);
                ai.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                ai.clearValue = a.clear;
                colors.push_back(ai);
                if (extent.width == 0) extent = {img.extent.width, img.extent.height};
            }
            VkRenderingAttachmentInfo depth{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            if (pass.depth) {
                const auto& img = impl.images[pass.depth->image].physical;
                const bool stencil = hasStencil(img.format);
                depth.imageView = attachmentView(img);
                depth.imageLayout = pass.depthWrite
                                        ? (stencil ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                                                   : VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL)
                                        : (stencil ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
                                                   : VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL);
                depth.loadOp = toVk(pass.depth->load);
                depth.storeOp = pass.depthWrite ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_NONE;
                depth.clearValue = pass.depth->clear;
                if (extent.width == 0) extent = {img.extent.width, img.extent.height};
            }

            VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
            ri.renderArea = {{0, 0}, extent};
            ri.layerCount = std::max(layers, 1u);
            ri.colorAttachmentCount = static_cast<u32>(colors.size());
            ri.pColorAttachments = colors.data();
            ri.pDepthAttachment = pass.depth ? &depth : nullptr;
            if (counting) vkCmdBeginQuery(cmd, timer->counters, static_cast<u32>(timer->names.size()), 0);
            vkCmdBeginRendering(cmd, &ri);

            const VkViewport vp{0.f, 0.f, static_cast<f32>(extent.width), static_cast<f32>(extent.height), 0.f, 1.f};
            const VkRect2D sc{{0, 0}, extent};
            vkCmdSetViewport(cmd, 0, 1, &vp);
            vkCmdSetScissor(cmd, 0, 1, &sc);
            ctx.extent_ = extent;
        }

        if (pass.execute) pass.execute(ctx);

        if (rendering) vkCmdEndRendering(cmd);
        if (counting) vkCmdEndQuery(cmd, timer->counters, static_cast<u32>(timer->names.size()));
        impl.device.endLabel(cmd);
        if (timer && timer->names.size() < kMaxTimedPasses) {
            timer->names.push_back(pass.name);
            timer->counted.push_back(counting);
            vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, timer->pool,
                                 static_cast<u32>(timer->names.size()));
        }
    }

    // Final layouts (e.g. PRESENT_SRC for the backbuffer).
    for (auto& rec : impl.images) {
        if (rec.finalLayout == VK_IMAGE_LAYOUT_UNDEFINED || !rec.state || !rec.physical.valid()) continue;
        SyncState& s = *rec.state;
        if (s.layout != rec.finalLayout) {
            VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
            b.srcStageMask = (s.writeStages | s.readStages) ? (s.writeStages | s.readStages)
                                                            : VK_PIPELINE_STAGE_2_NONE;
            b.srcAccessMask = s.writeAccess;
            b.dstStageMask = VK_PIPELINE_STAGE_2_NONE;
            b.dstAccessMask = VK_ACCESS_2_NONE;
            b.oldLayout = s.layout;
            b.newLayout = rec.finalLayout;
            b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.image = rec.physical.image;
            b.subresourceRange = {rec.physical.aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
            imageBarriers.push_back(b);
            s.layout = rec.finalLayout;
            // A later frame's first use must wait for everything up to here.
            s.writeStages = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            s.writeAccess = 0;
            s.readStages = 0;
            s.syncedReads = 0;
        }
    }
    impl.emit(cmd, imageBarriers, bufferBarriers);

    // Forget imported images that have not been seen for a while.
    for (auto it = impl.importedImageLastFrame.begin(); it != impl.importedImageLastFrame.end();) {
        if (impl.frame - it->second > 240) {
            impl.importedImageStates.erase(it->first);
            it = impl.importedImageLastFrame.erase(it);
        } else {
            ++it;
        }
    }

    stats_.passes = static_cast<u32>(impl.passes.size());
    stats_.barriers = impl.barrierCount;
    stats_.transientImages = static_cast<u32>(impl.pool.size());
    stats_.transientBytes = 0;
    for (const auto& e : impl.pool) {
        stats_.transientBytes += static_cast<u64>(e->desc.width) * e->desc.height * e->desc.depth *
                                 e->desc.arrayLayers * bytesPerPixel(e->desc.format);
    }
}

} // namespace iroha
