#pragma once
// Draws the clouds of a view (internal to GpuScene): their noise textures, the images that gather
// light over frames, how far they have drifted, and the passes of passes/clouds.slang.

#include "iroha/render/clouds.hpp"
#include "iroha/render/gpu_scene.hpp"
#include "iroha/render/renderer.hpp"

#include "gpu_scene_types.hpp"

#include <glm/vec2.hpp>

#include <array>

namespace iroha {

class CloudRenderer {
public:
    CloudRenderer(Renderer& renderer, VkFormat colorFormat, VkFormat velocityFormat)
        : renderer_(renderer), device_(renderer.device()), colorFormat_(colorFormat), velocityFormat_(velocityFormat) {}
    ~CloudRenderer();
    CloudRenderer(const CloudRenderer&) = delete;
    CloudRenderer& operator=(const CloudRenderer&) = delete;

    struct FrameInput {
        const CloudSettings& settings;
        const Wind& wind;
        glm::mat4 invViewProjNoJitter{1.f};
        glm::vec3 camera{0.f};
        glm::uvec2 screen{0};
        f32 time = 0.f;
        f32 preExposure = 1.f;
        u32 frame = 0;
        u32 slot = 0;
        u32 map = gpu::kNoIndex; ///< sampled index of CloudMap::texture
        bool cut = false;        ///< the last frame's images are of no use
    };
    /// Plan the frame: the address of its gpu::Clouds, or 0 if there is nothing to draw.
    u64 prepare(const FrameInput& in);
    /// Record it, after the opaque scene and the sky. `fog`: the integrated fog, if there is any.
    void addPasses(RenderGraph& graph, u64 globals, GraphImage color, GraphImage velocity, GraphImage depth, GraphImage fog);
    /// The images of the frame, for later passes that read them to declare.
    [[nodiscard]] std::array<GraphImage, 2> images() const { return {color_, place_}; }
    /// Nothing was drawn this frame: what is known of the last is out of date.
    void skipped() { historyValid_ = false; }

    [[nodiscard]] u32 layers() const { return layers_; }
    [[nodiscard]] glm::uvec2 size() const { return size_; }

private:
    bool ensure();
    bool ensureImages(glm::uvec2 size);
    void drift(const FrameInput& in);
    void addNoise(RenderGraph& graph, u64 globals);

    static constexpr u32 kShapeSize = 128, kDetailSize = 32, kWeatherSize = 512;

    Renderer& renderer_;
    Device& device_;
    VkFormat colorFormat_, velocityFormat_;
    PipelineHandle weatherPso_, shapePso_, detailPso_, tracePso_, resolvePso_, compositePso_;
    Image weather_, shape_, detail_;
    bool noiseMade_ = false;
    std::array<Image, 2> history_, historyPlace_;
    std::array<Buffer, Renderer::kFramesInFlight> params_;
    bool failed_ = false;
    glm::uvec2 size_{0}, traceSize_{0};
    u32 write_ = 0;
    bool historyValid_ = false;
    f32 lastPreExposure_ = 1.f;
    u32 layers_ = 0;
    // How far (m) the wind has blown the clouds, and how much their shapes have changed.
    f64 lastTime_ = 0.0;
    bool timeKnown_ = false;
    glm::dvec2 step_{0.0};     ///< the wind's way in this frame, at windScale 1
    f64 age_ = 0.0;            ///< seconds of change, times evolution
    // By type, and by which of that type it is: a layer that comes or goes leaves the others in place.
    std::array<std::array<glm::dvec2, CloudSettings::kMaxLayers>, kCloudTypeCount> layerDrift_{};
    std::array<std::array<glm::dvec2, CloudSettings::kMaxSheets>, kCloudSheetTypeCount> sheetDrift_{};
    GraphImage color_, place_;
};

} // namespace iroha
