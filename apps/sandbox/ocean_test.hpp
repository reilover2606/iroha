#pragma once

// --ocean-test: is the sea on the CPU (Ocean::surfaceAt) the one the graphics card draws, and does it carry things?

#include "float_demo.hpp"

#include <iroha/iroha.hpp>

#include <optional>
#include <string_view>
#include <vector>

namespace sandbox {

class OceanTest {
public:
    static constexpr iroha::u32 kFrames = 105;

    OceanTest(iroha::Renderer& renderer, iroha::Scene& scene, const glm::vec2& shore);
    ~OceanTest();
    OceanTest(const OceanTest&) = delete;
    OceanTest& operator=(const OceanTest&) = delete;

    /// Once per frame, before it is drawn. Returns where to look from when that changes.
    std::optional<glm::mat4> step(iroha::Ocean& ocean, const iroha::WaterPhysics& water, const FloatDemo& things);
    [[nodiscard]] bool done() const { return done_; }
    [[nodiscard]] iroha::u32 failures() const { return failures_; }

private:
    void check(bool ok, std::string_view what);
    void compare(const iroha::Ocean& ocean);

    iroha::Renderer& renderer_;
    iroha::Scene& scene_;
    glm::vec2 shore_;
    iroha::PipelineHandle pipeline_;
    iroha::Buffer points_;
    iroha::u32 hook_ = 0;
    glm::vec2 origin_{0.f};
    iroha::u32 frame_ = 0, failures_ = 0;
    bool done_ = false;

    // A look ahead, checked when that time has come.
    iroha::f64 aheadTime_ = 0.0;
    std::vector<iroha::OceanSurfacePoint> aheadPoints_;
    // The things' distance from the water, over the last frames.
    std::vector<iroha::f32> offMean_, offMost_, lowest_, highest_;
    iroha::u32 watched_ = 0;
};

} // namespace sandbox
