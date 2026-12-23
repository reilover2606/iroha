#pragma once

/// @file pass_hooks.hpp
/// @brief Application passes inserted at fixed points of the frame (Renderer::passHooks).
///
/// GpuScene::addPasses and PostProcess::addPasses call the hooks registered for their
/// points while they build the frame's graph. A hook adds its own graph passes (compute
/// or full-screen, with the application's pipelines) that change `color` in place:
/// storageReadWrite for compute passes, or a color attachment with LoadOp::Load for
/// graphics passes. To read the color while writing it, take a copy first (copyColor).
///
/// @code
///   const u32 id = renderer.passHooks().add(PassHookPoint::BeforeTonemap, [pso](PassHookContext& c) {
///       c.frame.graph.addComputePass("my pass",
///           [&](PassBuilder& b) { b.storageReadWrite(c.color, ShaderStages::Compute); },
///           [pso, color = c.color, size = c.size](PassContext& ctx) {
///               ctx.bindPipeline(pso);
///               ctx.pushConstants(MyPush{ctx.storageIndex(color), size});
///               ctx.dispatchFor(size.x, size.y);
///           });
///   });
///   ...
///   renderer.passHooks().remove(id);
/// @endcode

#include "iroha/core/types.hpp"
#include "iroha/render/display.hpp"
#include "iroha/render/render_graph.hpp"

#include <glm/vec2.hpp>

#include <functional>
#include <string_view>
#include <vector>

namespace iroha {

struct FrameContext;
struct SceneView;

/// @brief Where in the frame a hook runs.
enum class PassHookPoint : u8 {
    /// GpuScene: after the opaque scene (opaque and masked geometry, the sky, subsurface
    /// scattering and screen-space reflections), before transmissive and blended surfaces
    /// and sun shafts. color: the HDR scene target (pre-exposed radiance).
    AfterOpaque,
    /// PostProcess: after depth of field, TAA and motion blur, before bloom, lens flare,
    /// spikes and tonemapping. color: HDR (pre-exposed radiance, kWorkFormat RGBA16F).
    /// Lit view only.
    BeforeTonemap,
    /// PostProcess: after tonemapping, Oklab grading, FXAA and quantization. color: the
    /// post output, encoded for `display` (sRGB in SDR). Every view.
    AfterTonemap,
    /// GpuScene: after transmissive and blended surfaces, before light sources and sun
    /// shafts. color: the HDR scene target. For particles and other late transparent things.
    AfterTransparency,
};
inline constexpr u32 kPassHookPointCount = 4;

/// @brief What a hook gets: the frame, the view and the images at its point.
struct PassHookContext {
    FrameContext& frame;
    const SceneView& view;
    PassHookPoint point;
    GraphImage color;    ///< change in place
    GraphImage depth;    ///< reverse-Z scene depth (read it; do not write)
    GraphImage velocity; ///< UV-space motion
    glm::uvec2 size;     ///< of color, depth and velocity
    VkFormat colorFormat;
    DisplayOutput display; ///< how AfterTonemap's color is encoded
    /// Points of GpuScene: the view's SceneGlobals (iroha.scene) for the hook's shaders:
    /// camera, lights, shadows, fog. Read images through it in fragment shaders only. Else 0.
    VkDeviceAddress sceneGlobals = 0;

    /// @brief Add a pass that copies `color` into a new image of the same format and
    /// size (Renderer::addBlitPass), and return it: sample it while writing `color`.
    [[nodiscard]] GraphImage copyColor(std::string_view name = "pass hook color copy") const;
};

using PassHook = std::function<void(PassHookContext&)>;

/// @brief The hooks of each point, run in the order they were added.
class PassHooks {
public:
    /// @return an id for remove().
    u32 add(PassHookPoint point, PassHook hook);
    void remove(u32 id);
    void clear();
    [[nodiscard]] bool empty(PassHookPoint point) const;
    [[nodiscard]] u32 count(PassHookPoint point) const;
    /// @brief Run every hook of `context.point` (GpuScene and PostProcess call this).
    void run(PassHookContext& context) const;

private:
    struct Entry {
        u32 id;
        PassHookPoint point;
        PassHook hook;
    };
    std::vector<Entry> entries_;
    u32 nextId_ = 1;
};

} // namespace iroha
