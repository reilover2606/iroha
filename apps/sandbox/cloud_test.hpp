#pragma once

// --cloud-test: do the clouds cover, light, hide and hold still as they should?
// --cloud-gallery DIR: a picture of every kind of sky, from below, from above and from inside.

#include <iroha/iroha.hpp>

#include <filesystem>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace sandbox {

class CloudTest {
public:
    /// What the test needs moved.
    struct Stage {
        std::function<void(const glm::vec3& eye, const glm::vec3& target)> look;
        std::function<void(iroha::f32 azimuth, iroha::f32 elevation)> sun; ///< degrees
        std::function<void(iroha::f32 azimuth, iroha::f32 elevation, iroha::f32 lux)> moon; ///< 0 lux = none
    };

    /// `gallery`: where the pictures go; empty = test.
    CloudTest(iroha::Renderer& renderer, iroha::Scene& scene, Stage stage, std::filesystem::path gallery, iroha::CloudQuality quality);
    ~CloudTest();
    CloudTest(const CloudTest&) = delete;
    CloudTest& operator=(const CloudTest&) = delete;

    /// Once per frame, before it is drawn.
    void step();
    [[nodiscard]] bool done() const { return round_ >= rounds_.size(); }
    [[nodiscard]] iroha::u32 failures() const { return failures_; }

private:
    static constexpr iroha::u32 kWide = 64, kHigh = 36;

    /// What the camera sees of the clouds.
    struct Seen {
        iroha::f32 covered = 0.f;   ///< mean opacity
        iroha::f32 luminance = 0.f; ///< mean cd/m² of what is nearly opaque
        iroha::f32 first = 0.f;     ///< km to the nearest
        iroha::f32 middle = 0.f;    ///< mean km
        iroha::f32 rough = 0.f;     ///< mean difference of neighbors' opacity
        std::vector<glm::vec4> points;
        std::vector<glm::vec4> light; ///< share of the sunlight at the ground, at 1500 m and at 6000 m
        iroha::f32 lux = 0.f;         ///< of all directional lights
        iroha::f32 shining = 0.f;     ///< how many of them have any
        iroha::f32 ambient = 0.f;     ///< cd/m² of a white surface facing up in the light of the sky
        iroha::f32 moon = 0.f, besideMoon = 0.f; ///< cd/m² in the sky
    };
    struct Round {
        std::string name;
        std::function<void()> begin;
        iroha::u32 frames = 9;
        std::function<void(const Seen&)> end; ///< may be empty
        std::function<void(iroha::u32)> every; ///< may be empty: before each frame, counted from 0
    };
    void check(bool ok, std::string_view what);
    void addTests();
    void addGallery();
    [[nodiscard]] Seen read() const;
    /// Mean difference of the opacity.
    [[nodiscard]] static iroha::f32 difference(const Seen& a, const Seen& b);
    /// Mean difference of the light on the ground.
    [[nodiscard]] static iroha::f32 lightDifference(const Seen& a, const Seen& b);
    [[nodiscard]] static glm::vec3 lightPoint(iroha::usize i, iroha::f32 height);

    iroha::Renderer& renderer_;
    iroha::Scene& scene_;
    Stage stage_;
    std::filesystem::path gallery_;
    iroha::CloudQuality quality_;
    iroha::PipelineHandle pipeline_;
    iroha::Buffer points_;
    iroha::u32 hook_ = 0;
    std::vector<Round> rounds_;
    iroha::usize round_ = 0;
    iroha::u32 frame_ = 0, failures_ = 0;
    Seen kept_;
    iroha::f32 clearAmbient_ = 0.f, lastLux_ = 0.f, darkest_ = 0.f, largestStep_ = 0.f;
    bool both_ = false, moonLed_ = false;
    iroha::TextureHandle map_;
};

} // namespace sandbox
