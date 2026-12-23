#pragma once

/// @file render_graph.hpp
/// @brief A lightweight per-frame render graph: declares passes and their resource
/// usage, and places barriers, layout transitions and transient images automatically.
///
/// @code
/// void onRender(FrameContext& f) override {
///     auto& g = f.graph;
///     auto hdr = g.createImage("hdr", {.format = VK_FORMAT_R16G16B16A16_SFLOAT,
///                                      .width = f.extent.x, .height = f.extent.y});
///     g.addGraphicsPass("scene",
///         [&](PassBuilder& b) { b.color(hdr, LoadOp::Clear, {0, 0, 0, 1}); },
///         [=](PassContext& ctx) {
///             ctx.bindPipeline(scenePso);
///             ctx.pushConstants(params);
///             ctx.drawFullscreen();
///         });
///     f.renderer.addBlitPass(g, "present", hdr, f.backbuffer);
/// }
/// @endcode
///
/// Rules and limits ("lightweight"):
/// - Passes run in the order they are added. Nothing is reordered or culled.
/// - A pass declares each resource once. Combine reads and writes with *ReadWrite.
/// - Transient images (createImage) come from a pool that persists across frames,
///   reuse their bindless slots, and are matched by description and usage. Their
///   contents are undefined at the first use each frame.
/// - Imported images keep their tracked layout and access across frames, keyed by
///   Image::id. Import only images whose layout changes (render targets, storage
///   images). Static textures are read through their bindless index and never need importing.
/// - Graphics passes with attachments begin and end dynamic rendering automatically,
///   and set a full-target viewport and scissor.
/// - Exec callbacks run during RenderGraph::execute, after onRender returns. Capture
///   by value whatever they need.

#include "iroha/core/types.hpp"
#include "iroha/render/pipeline.hpp"
#include "iroha/render/resources.hpp"
#include "iroha/render/vulkan.hpp"

#include <glm/vec4.hpp>

#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace iroha {

class Device;
class PipelineManager;
class RenderGraph;

struct GraphImage {
    static constexpr u32 kInvalid = 0xFFFFFFFFu;
    u32 index = kInvalid;
    [[nodiscard]] bool valid() const { return index != kInvalid; }
    bool operator==(const GraphImage&) const = default;
};

struct GraphBuffer {
    static constexpr u32 kInvalid = 0xFFFFFFFFu;
    u32 index = kInvalid;
    [[nodiscard]] bool valid() const { return index != kInvalid; }
    bool operator==(const GraphBuffer&) const = default;
};

struct GraphImageDesc {
    ImageDimension dimension = ImageDimension::Tex2D;
    VkFormat format = VK_FORMAT_R16G16B16A16_SFLOAT;
    u32 width = 1;
    u32 height = 1;
    u32 depth = 1;
    u32 mipLevels = 1;
    u32 arrayLayers = 1;
};

enum class LoadOp : u8 { Load, Clear, DontCare };

/// @brief Shader stages that access a resource (bit flags).
enum class ShaderStages : u8 {
    Vertex = 1 << 0,
    Fragment = 1 << 1,
    Compute = 1 << 2,
    AllGraphics = Vertex | Fragment,
    All = Vertex | Fragment | Compute,
};

enum class BufferAccess : u8 {
    StorageRead,
    StorageWrite,
    StorageReadWrite,
    Uniform,
    Vertex,
    Index,
    Indirect,
    TransferSrc,
    TransferDst,
};

/// @brief Declares how one pass uses resources. Passed to the setup callback.
class PassBuilder {
public:
    /// Color attachment, in the order of the pipeline's colorFormats.
    PassBuilder& color(GraphImage image, LoadOp load = LoadOp::Load, glm::vec4 clear = glm::vec4(0.f));
    /// Depth attachment. Reverse-Z convention: clear to 0 (far).
    PassBuilder& depth(GraphImage image, LoadOp load = LoadOp::Load, f32 clearDepth = 0.f, bool write = true);
    PassBuilder& sampled(GraphImage image, ShaderStages stages = ShaderStages::All);
    PassBuilder& storageRead(GraphImage image, ShaderStages stages = ShaderStages::All);
    PassBuilder& storageWrite(GraphImage image, ShaderStages stages = ShaderStages::All);
    PassBuilder& storageReadWrite(GraphImage image, ShaderStages stages = ShaderStages::All);
    PassBuilder& transferSrc(GraphImage image);
    PassBuilder& transferDst(GraphImage image);
    PassBuilder& buffer(GraphBuffer buffer, BufferAccess access, ShaderStages stages = ShaderStages::All);

private:
    friend class RenderGraph;
    PassBuilder(RenderGraph& graph, u32 pass) : graph_(graph), pass_(pass) {}
    RenderGraph& graph_;
    u32 pass_;
};

/// @brief Everything a pass's execute callback needs while recording.
class PassContext {
public:
    [[nodiscard]] VkCommandBuffer cmd() const { return cmd_; }
    [[nodiscard]] Device& device() const { return device_; }
    [[nodiscard]] PipelineManager& pipelines() const { return pipelines_; }

    [[nodiscard]] const Image& image(GraphImage image) const;
    [[nodiscard]] BindlessIndex sampledIndex(GraphImage image) const;
    [[nodiscard]] BindlessIndex storageIndex(GraphImage image) const;
    [[nodiscard]] const Buffer& buffer(GraphBuffer buffer) const;
    /// Size of the pass's attachments (graphics passes).
    [[nodiscard]] VkExtent2D renderExtent() const { return extent_; }

    /// Bind a pipeline (the bindless set is already bound for both bind points).
    void bindPipeline(PipelineHandle pipeline);

    /// Push up to 128 bytes, visible to every stage, at offset 0.
    template <class T>
    void pushConstants(const T& data) {
        static_assert(sizeof(T) <= 128, "push constants are limited to 128 bytes");
        pushConstantsRaw(&data, static_cast<u32>(sizeof(T)));
    }
    void pushConstantsRaw(const void* data, u32 size);

    /// vkCmdDraw(3, 1, 0, 0) for a fullscreen-triangle pipeline.
    void drawFullscreen();
    void dispatch(u32 groupsX, u32 groupsY = 1, u32 groupsZ = 1);
    /// Dispatch enough groups of `groupSize` to cover width x height x depth.
    void dispatchFor(u32 width, u32 height, u32 depth = 1, u32 groupX = 8, u32 groupY = 8, u32 groupZ = 1);

private:
    friend class RenderGraph;
    PassContext(RenderGraph& graph, Device& device, PipelineManager& pipelines, VkCommandBuffer cmd)
        : graph_(graph), device_(device), pipelines_(pipelines), cmd_(cmd) {}
    RenderGraph& graph_;
    Device& device_;
    PipelineManager& pipelines_;
    VkCommandBuffer cmd_;
    VkExtent2D extent_{0, 0};
};

using PassSetup = std::function<void(PassBuilder&)>;
using PassExecute = std::function<void(PassContext&)>;

class RenderGraph {
public:
    explicit RenderGraph(Device& device);
    ~RenderGraph();
    RenderGraph(const RenderGraph&) = delete;
    RenderGraph& operator=(const RenderGraph&) = delete;

    /// @brief A transient image for this frame. Usage flags are inferred from the passes.
    GraphImage createImage(std::string_view name, const GraphImageDesc& desc);

    /// @brief Bring a persistent image into the graph.
    /// @param layoutIfUnknown layout to assume the first time this image is seen
    ///        (e.g. SHADER_READ_ONLY_OPTIMAL after Device::uploadImage)
    /// @param finalLayout     if not UNDEFINED, transition to this layout at the end of the frame
    GraphImage importImage(std::string_view name, const Image& image,
                           VkImageLayout layoutIfUnknown = VK_IMAGE_LAYOUT_UNDEFINED,
                           VkImageLayout finalLayout = VK_IMAGE_LAYOUT_UNDEFINED);

    GraphBuffer importBuffer(std::string_view name, const Buffer& buffer);

    void addGraphicsPass(std::string_view name, const PassSetup& setup, PassExecute execute);
    void addComputePass(std::string_view name, const PassSetup& setup, PassExecute execute);
    void addTransferPass(std::string_view name, const PassSetup& setup, PassExecute execute);

    /// By value: images created later move the graph's own.
    [[nodiscard]] GraphImageDesc desc(GraphImage image) const;
    /// @brief True if any pass added so far writes `image`.
    [[nodiscard]] bool isWritten(GraphImage image) const;

    struct Stats {
        u32 passes = 0;
        u32 barriers = 0;          ///< image + buffer barriers emitted last execute
        u32 transientImages = 0;   ///< images in the transient pool
        u64 transientBytes = 0;
    };
    [[nodiscard]] const Stats& stats() const { return stats_; }

    /// @brief What the GPU spent on one pass (passes that share a name are added up).
    struct PassTiming {
        std::string name;
        f64 ms = 0.0;     ///< of the latest frame read back
        f64 meanMs = 0.0; ///< smoothed over about 30 frames
        u64 vertices = 0;  ///< vertex shader runs (graphics passes, with setCountersEnabled)
        u64 fragments = 0; ///< fragment shader runs, likewise (what counts is up to the driver)
    };
    /// @brief GPU time per pass, in the order they ran, a few frames late. Each pass gets the
    /// time from the end of the one before it to its own end, so overlapping work counts
    /// once and the sum is the frame's GPU time. Empty without timestamp support or when off.
    [[nodiscard]] const std::vector<PassTiming>& timings() const { return timings_; }
    void setTimingsEnabled(bool on) { timingsOn_ = on; }
    [[nodiscard]] bool timingsEnabled() const { return timingsOn_; }
    /// @brief Also count the shader runs of graphics passes (pipeline statistics; off by
    /// default, needs timings and GpuInfo::pipelineStatistics).
    void setCountersEnabled(bool on) { countersOn_ = on; }
    [[nodiscard]] bool countersEnabled() const { return countersOn_; }

    // -- Engine internal ---------------------------------------------------------
    GraphImage importSwapchainImage(VkImage image, VkImageView view, VkFormat format, VkExtent2D extent);
    /// `slot`: which frame in flight this is; the GPU must have finished its last use.
    void execute(VkCommandBuffer cmd, PipelineManager& pipelines, u32 slot);
    void reset();
    /// Destroy the transient pool now (device must be idle).
    void releaseAll();

private:
    friend class PassBuilder;
    friend class PassContext;
    struct Impl;
    std::unique_ptr<Impl> impl_;
    Stats stats_;
    std::vector<PassTiming> timings_;
    bool timingsOn_ = true;
    bool countersOn_ = false;
};

[[nodiscard]] constexpr ShaderStages operator|(ShaderStages a, ShaderStages b) {
    return static_cast<ShaderStages>(static_cast<u8>(a) | static_cast<u8>(b));
}

} // namespace iroha
