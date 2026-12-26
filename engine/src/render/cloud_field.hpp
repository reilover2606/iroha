#pragma once
// The clouds as the CPU sees them (internal to GpuScene): the density of shaders/iroha/cloud_density.slang
// in C++, on copies of the noise that the graphics card made.

#include "iroha/core/types.hpp"

#include "iroha/render/gpu_scene.hpp" // Vulkan's types

#include "gpu_scene_types.hpp"

#include <glm/vec2.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

#include <vector>

namespace iroha {

class CloudField {
public:
    static constexpr u32 kMapSize = 64;

    /// The noise images' texels as copied from them: R8 128³, RG8 32³, RGBA16F 512².
    void setNoise(const u8* shape, u32 shapeSize, const u8* detail, u32 detailSize, const u16* weather, u32 weatherSize);
    [[nodiscard]] bool ready() const { return !weather_.empty(); }

    /// The frame's clouds, as its shaders get them. `map`: kMapSize² texels of the weather map (RGB8 in
    /// the low bytes), null = none.
    void setFrame(const gpu::Clouds& clouds, const glm::vec3& camera, const u32* map);
    void clear() { active_ = false; }
    [[nodiscard]] bool active() const { return active_ && ready(); }

    /// Extinction (1/m) at a world position.
    [[nodiscard]] f32 density(const glm::vec3& position) const;
    /// Share of the light that gets through from one point to the other.
    [[nodiscard]] f32 transmittance(const glm::vec3& from, const glm::vec3& to) const;
    /// From a point toward the light (unit vector) through everything above.
    [[nodiscard]] f32 transmittanceToward(const glm::vec3& from, const glm::vec3& direction) const;
    /// Toward the light the clouds are lit by: 1 without one.
    [[nodiscard]] f32 sunlight(const glm::vec3& position) const;

private:
    [[nodiscard]] f32 layerAt(const gpu::CloudLayerData& l, const glm::vec3& rel, f32 altitude, f32 width) const;
    [[nodiscard]] f32 extinction(const glm::vec3& rel, f32 width) const;
    [[nodiscard]] f32 sheet(const gpu::CloudSheetData& s, const glm::vec3& rel) const;
    [[nodiscard]] glm::vec4 weather(glm::vec2 uv) const;
    [[nodiscard]] glm::vec2 noise(const std::vector<glm::u8vec2>& texels, u32 size, glm::vec3 uvw) const;
    [[nodiscard]] f32 march(const glm::vec3& rel, const glm::vec3& direction, f32 length) const;

    std::vector<glm::u8vec2> shape_, detail_;
    std::vector<glm::vec4> weather_;
    u32 shapeSize_ = 0, detailSize_ = 0, weatherSize_ = 0;
    std::vector<glm::vec3> map_;
    gpu::Clouds clouds_{};
    glm::vec3 camera_{0.f};
    bool active_ = false;
};

} // namespace iroha
