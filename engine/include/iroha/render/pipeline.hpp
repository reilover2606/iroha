#pragma once

/// @file pipeline.hpp
/// @brief Graphics and compute pipelines built from Slang modules, with hot reload.
///
/// Every pipeline uses the bindless pipeline layout (see bindless.hpp), so a
/// description only names shaders and fixed-function state:
///
/// @code
/// auto pso = renderer.pipelines().createGraphics({
///     .vertex = {"passes/fullscreen", "vsMain"},
///     .fragment = {"passes/tonemap", "psTonemap"},
///     .colorFormats = {VK_FORMAT_B8G8R8A8_UNORM},
///     .debugName = "tonemap",
/// });
/// @endcode
///
/// A module name is a path relative to the shader folder, without extension. At
/// startup the SPIR-V is loaded from `paths::shaderDir()/<module>.spv`. With hot
/// reload on, the manager watches `<sourceDir>/<module>.slang` and everything it
/// imports, recompiles on change, and rebuilds the affected pipelines. Handles stay
/// valid across reloads, and the old VkPipeline goes to the deletion queue.

#include "iroha/core/expected.hpp"
#include "iroha/core/types.hpp"
#include "iroha/render/vulkan.hpp"

#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace iroha {

class Device;

struct ShaderRef {
    std::string module; ///< e.g. "passes/fullscreen"
    std::string entry;  ///< e.g. "vsMain"
};

struct BlendState {
    bool enable = false;
    VkBlendFactor srcColor = VK_BLEND_FACTOR_ONE;
    VkBlendFactor dstColor = VK_BLEND_FACTOR_ZERO;
    VkBlendOp colorOp = VK_BLEND_OP_ADD;
    VkBlendFactor srcAlpha = VK_BLEND_FACTOR_ONE;
    VkBlendFactor dstAlpha = VK_BLEND_FACTOR_ZERO;
    VkBlendOp alphaOp = VK_BLEND_OP_ADD;
    VkColorComponentFlags writeMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                      VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;

    static BlendState opaque() { return {}; }
    /// Premultiplied-alpha "over".
    static BlendState premultipliedAlpha();
    /// Straight alpha "over".
    static BlendState alphaBlend();
    static BlendState additive();
};

struct GraphicsPipelineDesc {
    ShaderRef vertex;
    ShaderRef fragment; ///< may be empty for depth-only pipelines
    std::vector<VkFormat> colorFormats;
    VkFormat depthFormat = VK_FORMAT_UNDEFINED;
    VkPrimitiveTopology topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPolygonMode polygonMode = VK_POLYGON_MODE_FILL;
    VkCullModeFlags cullMode = VK_CULL_MODE_NONE;
    VkFrontFace frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    bool depthTest = false;
    bool depthWrite = false;
    /// Reverse-Z is the engine convention: near = 1, far = 0, so "closer" is GREATER.
    VkCompareOp depthCompare = VK_COMPARE_OP_GREATER_OR_EQUAL;
    bool depthClamp = false;
    /// Rasterizer depth bias (enabled when either factor is non-zero). With reverse-Z,
    /// negative values push depth away from the viewer (e.g. shadow casters from the light).
    f32 depthBiasConstant = 0.f;
    f32 depthBiasSlope = 0.f;
    f32 depthBiasClamp = 0.f;
    /// One entry per color attachment; missing entries mean opaque.
    std::vector<BlendState> blend;
    std::string debugName;
};

struct ComputePipelineDesc {
    ShaderRef compute;
    std::string debugName;
};

struct PipelineHandle {
    static constexpr u32 kInvalid = 0xFFFFFFFFu;
    u32 index = kInvalid;
    [[nodiscard]] bool valid() const { return index != kInvalid; }
    bool operator==(const PipelineHandle&) const = default;
};

/// @brief Sent to reload listeners after every hot-reload attempt.
struct ShaderReloadEvent {
    std::vector<std::string> modules; ///< modules that were recompiled
    u32 pipelinesRebuilt = 0;
    bool success = true;
    std::string diagnostics;          ///< compiler output (errors when !success)
};

class PipelineManager {
public:
    explicit PipelineManager(Device& device);
    ~PipelineManager();
    PipelineManager(const PipelineManager&) = delete;
    PipelineManager& operator=(const PipelineManager&) = delete;

    [[nodiscard]] Expected<PipelineHandle> createGraphics(const GraphicsPipelineDesc& desc);
    [[nodiscard]] Expected<PipelineHandle> createCompute(const ComputePipelineDesc& desc);
    /// @brief Destroy (deferred). The handle becomes invalid immediately.
    void destroy(PipelineHandle handle);

    [[nodiscard]] VkPipeline pipeline(PipelineHandle handle) const;
    [[nodiscard]] VkPipelineBindPoint bindPoint(PipelineHandle handle) const;

    // -- Shader search paths -----------------------------------------------------
    // A module name is a path without extension, e.g. "passes/mesh" or "game/water". Its
    // SPIR-V is `<module>.spv` in the engine's shader folder (paths::shaderDir, where
    // iroha_add_shaders writes by default), else in the first search path that has it.
    // Without SPIR-V, engines built with runtime Slang compile `<module>.slang` from the
    // first source path that has it, with every source path (and the engine's shader
    // sources, in development builds) as import and #include folders.

    /// @brief Also look for compiled modules in `dir` (after the engine's folder and the
    /// paths added before). Modules already loaded keep their code. False if `dir` is not
    /// a folder.
    bool addSearchPath(const std::filesystem::path& dir);
    /// @brief Also look for module sources in `dir`, and import from it; watched by hot
    /// reload. False if `dir` is not a folder.
    bool addSourcePath(const std::filesystem::path& dir);
    [[nodiscard]] const std::vector<std::filesystem::path>& searchPaths() const;
    [[nodiscard]] const std::vector<std::filesystem::path>& sourcePaths() const;
    /// @brief The file a module loads from: its SPIR-V, else its source, else empty.
    [[nodiscard]] std::filesystem::path findModule(std::string_view module) const;

    // -- Hot reload ------------------------------------------------------------
    /// @brief True if the engine was built with runtime Slang (IROHA_SHADER_HOT_RELOAD).
    [[nodiscard]] static bool hotReloadSupported();
    /// @brief Enable watching. `sourceDirs` are added to the source paths
    /// (addSourcePath); every source path is watched.
    void setHotReload(bool enabled, std::vector<std::filesystem::path> sourceDirs);
    [[nodiscard]] bool hotReloadEnabled() const;
    /// @brief Check for changed sources (rate limited to every ~0.25 s). Called by the
    /// renderer once per frame.
    void poll();
    /// @brief Recompile every loaded module now, whether or not it changed.
    ShaderReloadEvent reloadAll();

    using ReloadListener = std::function<void(const ShaderReloadEvent&)>;
    u32 addReloadListener(ReloadListener listener);
    void removeReloadListener(u32 id);

    struct Stats {
        u32 pipelines = 0;
        u32 modules = 0;
        u32 reloads = 0;
        u32 failedReloads = 0;
    };
    [[nodiscard]] Stats stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace iroha
