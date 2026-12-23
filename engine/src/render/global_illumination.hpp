#pragma once
// The probe grids of ray-traced global illumination (internal to GpuScene): their
// atlases, the windows that follow the camera, and the passes of passes/gi.slang.

#include "iroha/render/gpu_scene.hpp"
#include "iroha/render/renderer.hpp"

#include "gpu_scene_types.hpp"

#include <array>
#include <vector>

namespace iroha {

class GlobalIllumination {
public:
    static constexpr u32 kFixedRays = 32;
    static constexpr u64 kCountsBytes = 8; ///< u32 probes lit, u32 probes placed, of one frame

    GlobalIllumination(Renderer& renderer, glm::uvec3 probes, VkFormat colorFormat)
        : renderer_(renderer), device_(renderer.device()), counts_(glm::max(probes, glm::uvec3(4))),
          colorFormat_(colorFormat) {}
    ~GlobalIllumination();
    GlobalIllumination(const GlobalIllumination&) = delete;
    GlobalIllumination& operator=(const GlobalIllumination&) = delete;

    struct FrameInput {
        const GlobalIlluminationSettings& settings;
        glm::dvec3 camera{0.0};
        f32 preExposure = 1.f;
        u64 indices = 0;     ///< the scene's index buffer
        u64 lights = 0;      ///< the light list (gpu::Gi::lights)
        u32 localLights = 0;
        u64 tlas = 0;
        u32 frame = 0;
    };
    /// Pipelines and atlases, on first use. False if they could not be made (logged once).
    bool ensure();
    /// Plan this frame's update: `out[0]` is what shading and the update read, `out[1]` what
    /// the rays do (the grids as the last frame left them).
    void prepare(const FrameInput& in, gpu::Gi out[2]);
    /// Record it (after the acceleration structures are built). `readback` receives the
    /// frame's counts (kCountsBytes) at `readbackOffset`.
    void addPasses(RenderGraph& graph, u64 globals, VkBuffer readback, u64 readbackOffset);
    /// Images of the grids' light on screen, `full` pixels large. False if they could not be made.
    bool ensureScreen(glm::uvec2 full);
    [[nodiscard]] gpu::GiScreen screen() const;
    /// Record the lookup of that light (SceneGlobals::giScreen), once the depth prepass is in
    /// `depth`. Returns the images, for the shading passes to declare.
    std::array<GraphImage, 7> addScreenPass(RenderGraph& graph, u64 globals, GraphImage depth);
    /// Draw the probes as spheres.
    void addDebugPass(RenderGraph& graph, u64 globals, GraphImage color, GraphImage depth);
    /// Free the atlases and forget the light.
    void reset();

    /// True once, when the grids have gathered enough light after starting.
    [[nodiscard]] bool takeSettled();
    [[nodiscard]] u32 probeCount() const { return counts_.x * counts_.y * counts_.z; }
    [[nodiscard]] glm::uvec3 counts() const { return counts_; }
    [[nodiscard]] u32 cascadeCount() const { return cascadeCount_; }
    [[nodiscard]] u32 updatedProbes() const { return static_cast<u32>(updates_.size()) * probeCount(); }
    [[nodiscard]] u32 raysPerProbe() const { return rayCount_ + kFixedRays; }

private:
    struct Cascade {
        glm::ivec3 cell{0}; ///< lattice cell of the window's first probe
        bool valid = false; ///< holds light
        f32 preExposure = 1.f; ///< that the stored light is in
        u32 turn = 0;
    };

    Renderer& renderer_;
    Device& device_;
    glm::uvec3 counts_;
    VkFormat colorFormat_;
    PipelineHandle tracePso_, irradiancePso_, distancePso_, classifyPso_, probeLightPso_, screenPso_, debugPso_;
    Image irradiance_, distance_;
    Buffer probes_, stats_, rays_, probeLight_;
    std::array<Image, 7> screen_; ///< GiScreen::light, surface
    glm::uvec2 screenSize_{0};
    bool screenFailed_ = false;
    bool cleared_ = false; ///< the atlases have a defined layout
    bool failed_ = false;
    std::array<Cascade, gpu::kGiMaxCascades> cascades_;
    u32 cascadeCount_ = 0;
    f32 spacing_ = 0.f;
    u32 rayCount_ = 0;
    u32 next_ = 1;              ///< coarser cascade updated next
    std::vector<u32> updates_;  ///< cascades updated this frame
    bool settledTaken_ = false;
};

} // namespace iroha
