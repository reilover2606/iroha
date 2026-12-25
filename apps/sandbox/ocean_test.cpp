#include "ocean_test.hpp"

#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>

namespace sandbox {

using namespace iroha;

namespace {

constexpr u32 kSide = 48;
constexpr f32 kSpacing = 0.83f;

struct Params {
    VkDeviceAddress globals = 0;
    VkDeviceAddress points = 0;
    glm::vec2 origin{0.f};
    f32 spacing = 0.f;
    u32 side = 0;
};

struct Round {
    const char* name;
    glm::vec2 at; ///< from the shore's center
    f32 wind;
    f32 mostError; ///< root mean square, of the root mean square of the heights
};
constexpr u32 kEach = 16, kPause = 11;
constexpr std::array<Round, 5> kRounds = {{{"open sea", {-300.f, -40.f}, 12.f, 0.15f},
                                           {"storm", {-300.f, 220.f}, 20.f, 0.15f},
                                           {"shallows", {-60.f, -30.f}, 12.f, 0.25f},
                                           {"surf", {-22.f, -45.f}, 12.f, 0.25f},
                                           {"cliffs", {-45.f, 55.f}, 12.f, 0.25f}}};

} // namespace

OceanTest::OceanTest(Renderer& renderer, Scene& scene, const glm::vec2& shore) : renderer_(renderer), scene_(scene), shore_(shore) {
    auto pso = renderer.pipelines().createCompute({.compute = {"sandbox/ocean_test", "csOceanTest"}, .debugName = "ocean test"});
    auto buffer = renderer.device().createBuffer({kSide * kSide * sizeof(glm::vec4), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemoryUsage::GpuToCpu, "ocean test points"});
    if (pso) pipeline_ = *pso;
    if (buffer) points_ = *buffer;
    check(pso && buffer, "a pass that reads the sea");
    hook_ = renderer.passHooks().add(PassHookPoint::AfterOpaque, [this](PassHookContext& c) {
        const GraphBuffer points = c.frame.graph.importBuffer("ocean test points", points_);
        c.frame.graph.addComputePass(
            "sandbox: ocean test", [&](PassBuilder& b) { b.buffer(points, BufferAccess::StorageWrite, ShaderStages::Compute); },
            [this, globals = c.sceneGlobals](PassContext& ctx) {
                ctx.bindPipeline(pipeline_);
                ctx.pushConstants(Params{globals, points_.address, origin_, kSpacing, kSide});
                ctx.dispatchFor(kSide, kSide);
                const VkMemoryBarrier2 toHost{.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                                              .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                              .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                                              .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
                                              .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT};
                const VkDependencyInfo info{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &toHost};
                vkCmdPipelineBarrier2(ctx.cmd(), &info);
            });
    });
}

OceanTest::~OceanTest() {
    renderer_.passHooks().remove(hook_);
    renderer_.pipelines().destroy(pipeline_);
    renderer_.device().destroyBuffer(points_);
}

void OceanTest::check(bool ok, std::string_view what) {
    if (ok) return;
    ++failures_;
    log::error("Ocean test failed: {}", what);
}

void OceanTest::compare(const Ocean& ocean) {
    const Round& round = kRounds[frame_ / kEach];
    const auto* drawn = static_cast<const glm::vec4*>(points_.mapped);
    f64 squares = 0.0, errors = 0.0, sidewise = 0.0;
    f32 most = 0.f;
    u32 count = 0, dry = 0;
    const auto start = std::chrono::steady_clock::now();
    for (u32 j = 0; j < kSide; ++j) {
        for (u32 i = 0; i < kSide; ++i) {
            const glm::vec3 d(drawn[j * kSide + i]);
            const glm::vec2 rest = origin_ + glm::vec2(i, j) * kSpacing;
            const OceanSurfacePoint p = ocean.surfaceAt(rest + glm::vec2(d.x, d.z));
            if (!p.wet || p.depth < 0.3f) {
                ++dry;
                continue;
            }
            const f32 height = p.height - ocean.level(), off = height - d.y;
            squares += static_cast<f64>(d.y) * d.y;
            sidewise += static_cast<f64>(d.x) * d.x + static_cast<f64>(d.z) * d.z;
            errors += static_cast<f64>(off) * off;
            most = std::max(most, std::abs(off));
            ++count;
        }
    }
    const f64 took = std::chrono::duration<f64, std::micro>(std::chrono::steady_clock::now() - start).count();
    if (count == 0) return check(false, "water in every place");
    const f64 rms = std::sqrt(squares / count), error = std::sqrt(errors / count);
    log::info("Ocean test, {}: heights {:.3f} m rms (sideways {:.3f}), the CPU's {:.3f} m off ({:.1f} %), at most {:.3f} m; {} points, {} dry, {:.2f} µs each",
              round.name, rms, std::sqrt(sidewise / count), error, 100.0 * error / rms, most, count, dry, took / (kSide * kSide));
    check(rms > 0.03, "there are waves");
    check(error < round.mostError * rms, "the CPU's waves are the drawn ones");
    check(count > kSide * kSide / 3, "enough water");
}

std::optional<glm::mat4> OceanTest::step(Ocean& ocean, const WaterPhysics& water, const FloatDemo& things) {
    std::optional<glm::mat4> look;
    const u32 index = frame_ / kEach, at = frame_ % kEach;
    if (index < kRounds.size()) {
        const Round& round = kRounds[index];
        if (at == 0) {
            scene_.settings.wind.speed = round.wind;
            ocean.settings.windResponse = 0.f;
            ocean.settings.paused = false;
            const glm::vec2 middle = shore_ + round.at;
            origin_ = middle - 0.5f * static_cast<f32>(kSide - 1) * kSpacing;
            const glm::vec3 eye(middle.x, ocean.level() + 4.f, middle.y);
            look = glm::inverse(glm::lookAt(eye, eye + glm::vec3(-10.f, -3.f, 4.f), glm::vec3(0.f, 1.f, 0.f)));
        }
        if (index == 0 && at == 4) {
            // Where the water will be in a quarter of a second, or a little more.
            aheadTime_ = ocean.stats().time + 0.25;
            for (u32 i = 0; i < 50; ++i) aheadPoints_.push_back(ocean.surfaceAt(origin_ + glm::vec2(i, 2 * i) * 0.4f, 0.25f));
        }
        if (!aheadPoints_.empty() && ocean.stats().time >= aheadTime_ - 1e-3) {
            const f32 back = static_cast<f32>(aheadTime_ - ocean.stats().time);
            f32 worst = 0.f, fastest = 0.f, velocityOff = 0.f;
            for (u32 i = 0; i < aheadPoints_.size(); ++i) {
                const glm::vec2 xz = origin_ + glm::vec2(i, 2 * i) * 0.4f;
                const OceanSurfacePoint now = ocean.surfaceAt(xz, back);
                worst = std::max(worst, std::abs(now.height - aheadPoints_[i].height));
                // Following the water for a moment ends on the water.
                constexpr f32 kMoment = 0.02f;
                const glm::vec2 moved = xz + glm::vec2(now.velocity.x, now.velocity.z) * kMoment;
                const f32 rise = (ocean.surfaceAt(moved, back + kMoment).height - now.height) / kMoment;
                velocityOff = std::max(velocityOff, std::abs(rise - now.velocity.y));
                fastest = std::max(fastest, glm::length(now.velocity));
            }
            log::info("Ocean test: looking 0.25 s ahead was {:.4f} m off; the water moves at up to {:.2f} m/s, {:.3f} m/s off", worst, fastest, velocityOff);
            check(worst < 0.02f, "the look ahead comes true");
            check(fastest > 0.2f && velocityOff < 0.05f + 0.05f * fastest, "the water's velocity");
            aheadPoints_.clear();
        }
        if (at == kPause) ocean.settings.paused = true; // what the graphics card wrote is then of this moment
        if (at == kEach - 1) {
            compare(ocean);
            if (index == 0) check(aheadPoints_.empty(), "a quarter of a second goes by");
            ocean.settings.paused = false;
        }
    }
    if (frame_ >= kEach && !done_) {
        // The things have been afloat for a while.
        const auto entities = things.things();
        offMean_.resize(entities.size(), 0.f);
        offMost_.resize(entities.size(), 0.f);
        lowest_.resize(entities.size(), 1e9f);
        highest_.resize(entities.size(), -1e9f);
        for (usize i = 0; i < entities.size(); ++i) {
            const BodyHandle b = scene_.body(entities[i]);
            const glm::vec3 p = scene_.physics()->pose(b).position;
            const f32 off = std::abs(p.y - ocean.surfaceAt({p.x, p.z}).height);
            offMean_[i] += off;
            offMost_[i] = std::max(offMost_[i], off);
            lowest_[i] = std::min(lowest_[i], p.y);
            highest_[i] = std::max(highest_[i], p.y);
        }
        ++watched_;
        if (frame_ + 1 >= kFrames) {
            for (usize i = 0; i < entities.size(); ++i) {
                const BodyHandle b = scene_.body(entities[i]);
                offMean_[i] /= static_cast<f32>(watched_);
                log::info("Ocean test: thing {} went up and down by {:.2f} m, {:.2f} m from the water on average, {:.2f} m at most", i,
                          highest_[i] - lowest_[i], offMean_[i], offMost_[i]);
                check(offMean_[i] < 0.6f && offMost_[i] < 1.5f, "things stay on the water");
                check(water.depth(b) > 0.f || i == 2, "things are in the water"); // 2 rides on the raft
            }
            check(highest_[0] - lowest_[0] > 0.1f, "the waves lift the boat");
            done_ = true;
            if (failures_ == 0) log::info("Ocean test: passed");
        }
    }
    ++frame_;
    return look;
}

} // namespace sandbox
