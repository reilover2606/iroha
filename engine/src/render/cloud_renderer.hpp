#pragma once
// Draws the clouds of a view (internal to GpuScene): their noise textures, the images that gather
// light over frames, how far they have drifted, and the passes of passes/clouds.slang.

#include "iroha/render/clouds.hpp"
#include "iroha/render/gpu_scene.hpp"
#include "iroha/render/renderer.hpp"

#include "cloud_field.hpp"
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
        struct Light {
            glm::vec3 toward{0.f, 1.f, 0.f}; ///< unit
            glm::vec3 color{0.f};            ///< pre-exposed lux
        };
        std::array<Light, 2> lights{}; ///< the sun and the moon, the one that lights the scene first
        u32 lightCount = 0;
        u32 light = gpu::kNoIndex; ///< the first one's index among the scene's lights
        u64 skySH = 0;             ///< the sky's ambient light without clouds, 0 = none
        bool environment = false;  ///< the clouds are wanted for the ambient light
    };
    /// Plan the frame: the address of its gpu::Clouds, or 0 if there is nothing to draw.
    u64 prepare(const FrameInput& in);
    /// Record what lights the rest of the scene: before anything is shaded.
    void addLightPasses(RenderGraph& graph, u64 globals);
    /// The clouds around the camera for the ambient light, a sampled cube map (light over the sky's
    /// intensity, transmittance); and whether this frame completes it.
    [[nodiscard]] u32 cube() const { return cube_.sampledIndex; }
    [[nodiscard]] bool cubeDue() const { return cubeDue_; }
    [[nodiscard]] const CloudField& field() const { return field_; }
    /// GpuSceneStats::cloudSunlight.
    [[nodiscard]] f32 sunlight() const { return sunlight_; }
    /// Record it, after the opaque scene and the sky. `fog`: the integrated fog, if there is any.
    void addPasses(RenderGraph& graph, u64 globals, GraphImage color, GraphImage velocity, GraphImage depth, GraphImage fog);
    /// The images of the frame, for later passes that read them to declare.
    [[nodiscard]] std::array<GraphImage, 2> images() const { return {color_, place_}; }
    /// Nothing was drawn this frame: what is known of the last is out of date.
    void skipped() {
        historyValid_ = shadowValid_ = cubeValid_ = false;
        sunlight_ = 1.f;
        field_.clear();
    }

    [[nodiscard]] u32 layers() const { return layers_; }
    [[nodiscard]] glm::uvec2 size() const { return size_; }

private:
    bool ensure();
    bool ensureImages(glm::uvec2 size);
    bool ensureLight(u32 shadowSize);
    void planLight(const FrameInput& in, gpu::Clouds& c);
    void readBack(u32 slot);
    void drift(const FrameInput& in);
    void addNoise(RenderGraph& graph, u64 globals);

    static constexpr u32 kShapeSize = 128, kDetailSize = 32, kWeatherSize = 512;
    static constexpr u32 kCubeSize = 48;

    Renderer& renderer_;
    Device& device_;
    VkFormat colorFormat_, velocityFormat_;
    PipelineHandle weatherPso_, shapePso_, detailPso_, tracePso_, resolvePso_, compositePso_, shadowPso_, statePso_, mapPso_, cubePso_;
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

    // Light on the scene. These live outside of the graph, like the environment maps: any pass may
    // read them, and addLightPasses orders its own writes.
    std::array<Image, 2> shadow_;
    std::array<bool, 2> shadowReady_{}; ///< in a layout that can be read
    u32 shadowSize_ = 0, shadowWrite_ = 0;
    bool shadowValid_ = false, shadowOn_ = false;
    glm::i64vec2 shadowCorner_[2]{};
    glm::vec2 shadowSlope_{0.f};
    f32 shadowSide_ = 0.f;
    u32 shadowLight_ = gpu::kNoIndex;
    Image cube_;
    ImageView cubeView_;
    bool cubeOn_ = false, cubeValid_ = false, cubeReady_ = false, cubeDue_ = false;
    u32 cubeFace_ = 0, cubeFaces_ = 0;
    Buffer state_;
    std::array<Buffer, Renderer::kFramesInFlight> readback_; ///< CloudState, then the map's texels
    std::array<bool, Renderer::kFramesInFlight> readbackHasState_{}, readbackHasMap_{};
    u32 slot_ = 0;
    u32 map_ = gpu::kNoIndex;
    f32 sunlight_ = 1.f;
    CloudField field_;
    Buffer noiseCopy_;
    u32 noiseAge_ = 0; ///< frames since its copy was recorded
};

} // namespace iroha
