#include "cloud_test.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>

namespace sandbox {

using namespace iroha;

namespace {

struct Params {
    VkDeviceAddress globals = 0;
    VkDeviceAddress points = 0;
    glm::uvec2 grid{0};
    glm::uvec2 pad{0};
};

constexpr f32 kSunLux = 110000.f;
constexpr f32 kSpacing = 170.f; ///< as in the shader

} // namespace

CloudTest::CloudTest(Renderer& renderer, Scene& scene, Stage stage, std::filesystem::path gallery, CloudQuality quality)
    : renderer_(renderer), scene_(scene), stage_(std::move(stage)), gallery_(std::move(gallery)), quality_(quality) {
    if (!gallery_.empty()) {
        addGallery();
        return;
    }
    auto pso = renderer.pipelines().createCompute({.compute = {"sandbox/cloud_test", "csCloudTest"}, .debugName = "cloud test"});
    auto buffer = renderer.device().createBuffer({(2 * kWide * kHigh + 2) * sizeof(glm::vec4), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemoryUsage::GpuToCpu, "cloud test points"});
    if (pso) pipeline_ = *pso;
    if (buffer) points_ = *buffer;
    check(pso && buffer, "a pass that reads the clouds");
    if (failures_ > 0) return;
    hook_ = renderer.passHooks().add(PassHookPoint::AfterOpaque, [this](PassHookContext& c) {
        const GraphBuffer points = c.frame.graph.importBuffer("cloud test points", points_);
        c.frame.graph.addComputePass(
            "sandbox: cloud test", [&](PassBuilder& b) { b.buffer(points, BufferAccess::StorageWrite, ShaderStages::Compute); },
            [this, globals = c.sceneGlobals](PassContext& ctx) {
                ctx.bindPipeline(pipeline_);
                ctx.pushConstants(Params{globals, points_.address, {kWide, kHigh}, {}});
                ctx.dispatchFor(kWide, kHigh);
                const VkMemoryBarrier2 toHost{.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                                              .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                              .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                                              .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
                                              .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT};
                const VkDependencyInfo info{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &toHost};
                vkCmdPipelineBarrier2(ctx.cmd(), &info);
            });
    });
    addTests();
}

CloudTest::~CloudTest() {
    if (!pipeline_.valid()) return;
    renderer_.passHooks().remove(hook_);
    renderer_.pipelines().destroy(pipeline_);
    renderer_.device().destroyBuffer(points_);
}

void CloudTest::check(bool ok, std::string_view what) {
    if (ok) return;
    ++failures_;
    log::error("Cloud test failed{}: {}", round_ < rounds_.size() ? " (" + rounds_[round_].name + ")" : std::string(), what);
}

CloudTest::Seen CloudTest::read() const {
    Seen s;
    const auto* p = static_cast<const glm::vec4*>(points_.mapped);
    vmaInvalidateAllocation(renderer_.device().allocator(), points_.allocation, 0, VK_WHOLE_SIZE);
    s.points.assign(p, p + static_cast<usize>(kWide) * kHigh);
    s.light.assign(p + static_cast<usize>(kWide) * kHigh, p + 2 * static_cast<usize>(kWide) * kHigh);
    const glm::vec4 all = p[2 * static_cast<usize>(kWide) * kHigh], sky = p[2 * static_cast<usize>(kWide) * kHigh + 1];
    s.lux = all.x;
    s.shining = all.y;
    s.ambient = all.w;
    s.moon = sky.x;
    s.besideMoon = sky.y;
    s.first = 1e9f;
    f32 opaque = 0.f, far = 0.f;
    for (u32 y = 0; y < kHigh; ++y) {
        for (u32 x = 0; x < kWide; ++x) {
            const glm::vec4& v = s.points[static_cast<usize>(y) * kWide + x];
            const f32 opacity = 1.f - v.y;
            s.covered += opacity;
            if (x > 0) s.rough += std::abs(v.y - s.points[static_cast<usize>(y) * kWide + x - 1].y);
            if (opacity > 0.05f) s.first = std::min(s.first, v.z);
            if (opacity > 0.95f) {
                s.luminance += v.x / opacity;
                opaque += 1.f;
            }
            s.middle += v.w * opacity;
            far += opacity;
        }
    }
    const f32 count = static_cast<f32>(kWide * kHigh);
    s.covered /= count;
    s.rough /= count;
    s.luminance = opaque > 0.f ? s.luminance / opaque : 0.f;
    s.middle = far > 0.f ? s.middle / far : 0.f;
    return s;
}

void CloudTest::addGallery() {
    scene_.settings.fog.enabled = false;
    struct Shot {
        const char* name;
        CloudSky sky;
        glm::vec3 eye, along;
        glm::vec2 sun;
        glm::vec2 offset{0.f};
    };
    const glm::vec3 ground(0.f, 40.f, 0.f);
    for (const Shot& shot : std::array<Shot, 16>{{{"clear", CloudSky::Clear, ground, {0.f, 0.5f, -1.f}, {150.f, 45.f}},
                                                  {"fair", CloudSky::Fair, ground, {0.f, 0.35f, -1.f}, {60.f, 45.f}},
                                                  {"scattered", CloudSky::Scattered, ground, {0.f, 0.35f, -1.f}, {60.f, 45.f}},
                                                  {"scattered_sun", CloudSky::Scattered, ground, {0.f, 0.45f, -1.f}, {180.f, 28.f}},
                                                  {"broken", CloudSky::Broken, ground, {0.f, 0.4f, -1.f}, {60.f, 45.f}},
                                                  {"overcast", CloudSky::Overcast, ground, {0.f, 0.4f, -1.f}, {60.f, 45.f}},
                                                  {"rain", CloudSky::Rain, ground, {0.f, 0.4f, -1.f}, {60.f, 45.f}},
                                                  {"storm", CloudSky::Storm, ground, {0.f, 0.3f, -1.f}, {60.f, 45.f}},
                                                  {"mackerel", CloudSky::Mackerel, ground, {0.f, 0.6f, -1.f}, {100.f, 45.f}},
                                                  {"veiled", CloudSky::Veiled, ground, {0.f, 0.5f, -1.f}, {180.f, 30.f}},
                                                  {"scattered_low_sun", CloudSky::Scattered, ground, {0.f, 0.25f, -1.f}, {165.f, 6.f}},
                                                  {"storm_afar", CloudSky::Storm, {0.f, 4000.f, 0.f}, {0.f, 0.05f, -1.f}, {80.f, 30.f}, {9000.f, 26000.f}},
                                                  {"scattered_above", CloudSky::Scattered, {0.f, 4500.f, 0.f}, {0.f, -0.25f, -1.f}, {60.f, 35.f}},
                                                  {"broken_above", CloudSky::Broken, {0.f, 2500.f, 0.f}, {0.f, -0.15f, -1.f}, {110.f, 25.f}},
                                                  {"scattered_among", CloudSky::Scattered, {0.f, 2000.f, 0.f}, {0.f, 0.f, -1.f}, {60.f, 45.f}, {16000.f, 9000.f}},
                                                  {"fair_side", CloudSky::Fair, {0.f, 1500.f, 0.f}, {1.f, 0.f, 0.f}, {60.f, 45.f}}}}) {
        rounds_.push_back({shot.name,
                           [this, shot] {
                               CloudSettings s = CloudSettings::sky(shot.sky);
                               s.offset = shot.offset;
                               s.setQuality(quality_);
                               scene_.settings.clouds = std::move(s);
                               stage_.sun(shot.sun.x, shot.sun.y);
                               stage_.look(shot.eye, shot.eye + shot.along);
                           },
                           12,
                           {},
                           {}});
    }
}

void CloudTest::addTests() {
    scene_.settings.fog.enabled = false;
    const glm::vec3 ground(0.f, 40.f, 0.f), up(0.f, 1.f, 0.02f);
    auto start = [this](CloudSettings s, f32 sunHeight, const glm::vec3& eye, const glm::vec3& along) {
        s.interleaved = false; // every pixel counts from the first frame on
        s.hazeDistance = 0.f;
        s.timeScale = 0.f;
        scene_.settings.clouds = std::move(s);
        stage_.sun(60.f, sunHeight);
        stage_.look(eye, eye + along);
    };

    // Straight up, over many places: the coverage asked for is about the coverage there is.
    for (const f32 coverage : {0.25f, 0.5f, 0.8f}) {
        rounds_.push_back({"coverage " + std::to_string(static_cast<int>(100.f * coverage)) + " %",
                           [=] {
                               CloudSettings s = CloudSettings::sky(CloudSky::Fair);
                               s.layers = {CloudLayer::of(CloudType::Cumulus)};
                               s.layers[0].coverage = coverage;
                               s.layers[0].variation = 0.f;
                               s.layers[0].size = 200.f; // many in sight, and flat and high: their sides do not count
                               s.layers[0].thickness = 250.f;
                               s.layers[0].density = 0.1f;
                               s.layers[0].base = 3000.f;
                               start(s, 50.f, ground, up);
                           },
                           5,
                           [this, coverage](const Seen& seen) {
                               log::info("Cloud test: coverage {:.2f} covers {:.2f} of the sky", coverage, seen.covered);
                               check(std::abs(seen.covered - coverage) < 0.17f, "about the coverage asked for");
                           },
                           {}});
    }
    // Every kind of cloud can be seen, from where it is meant to be.
    for (u32 t = 0; t < kCloudTypeCount; ++t) {
        rounds_.push_back({"type " + std::to_string(t),
                           [=] {
                               CloudSettings s = CloudSettings::sky(CloudSky::Fair);
                               s.layers = {CloudLayer::of(static_cast<CloudType>(t))};
                               start(s, 50.f, ground, {0.f, 0.6f, -1.f});
                           },
                           4,
                           [this, t](const Seen& seen) {
                               const CloudLayer l = CloudLayer::of(static_cast<CloudType>(t));
                               log::info("Cloud test: type {}: covers {:.2f}, {:.0f} cd/m2, from {:.1f} km on", t, seen.covered, seen.luminance, seen.first);
                               check(seen.covered > 0.03f, "it can be seen");
                               check(seen.first * 1000.f > (l.base - 40.f) * 0.98f, "it is above its base");
                           },
                           {}});
    }
    // Light: a sunlit cumulus deck from above is about as bright as a white wall; under a closed
    // sheet some of the light comes through.
    rounds_.push_back({"deck from above",
                       [=] {
                           CloudSettings s = CloudSettings::sky(CloudSky::Overcast);
                           s.layers[0].density = 0.08f;
                           start(s, 60.f, {0.f, 4000.f, 0.f}, {0.f, -1.f, 0.02f});
                       },
                       5,
                       [this](const Seen& seen) {
                           const f32 wall = kSunLux * std::sin(glm::radians(60.f)) / 3.14159f;
                           log::info("Cloud test: a deck from above has {:.0f} cd/m2, a white wall {:.0f}", seen.luminance, wall);
                           check(seen.covered > 0.98f, "it is closed");
                           check(seen.luminance > 0.45f * wall && seen.luminance < 1.2f * wall, "as bright as clouds are");
                       },
                       {}});
    rounds_.push_back({"overcast from below", [=] { start(CloudSettings::sky(CloudSky::Overcast), 60.f, ground, up); }, 5,
                       [this](const Seen& seen) {
                           log::info("Cloud test: under it {:.0f} cd/m2", seen.luminance);
                           check(seen.covered > 0.97f, "it is closed");
                           check(seen.luminance > 1000.f && seen.luminance < 12000.f, "gray, not black");
                       },
                       {}});
    rounds_.push_back({"rain from below", [=] { start(CloudSettings::sky(CloudSky::Rain), 60.f, ground, up); }, 5,
                       [this](const Seen& seen) {
                           log::info("Cloud test: under rain clouds {:.0f} cd/m2", seen.luminance);
                           check(seen.covered > 0.99f, "it is closed");
                           check(seen.luminance > 300.f && seen.luminance < 5000.f, "dark, not black");
                       },
                       {}});
    // Inside: what is near stays in sight, what is far does not.
    rounds_.push_back({"inside", [=] { start(CloudSettings::sky(CloudSky::Overcast), 60.f, {0.f, 720.f, 0.f}, {0.f, 0.f, -1.f}); }, 5,
                       [this](const Seen& seen) {
                           log::info("Cloud test: inside, covered {:.2f}, from {:.3f} km on, the middle at {:.3f} km", seen.covered, seen.first, seen.middle);
                           check(seen.covered > 0.99f && seen.first < 0.03f, "the camera is in the cloud");
                           check(seen.middle > 0.008f && seen.middle < 0.2f, "and sees some of it"); // 17 m is the mean free path
                       },
                       {}});
    // The ground hides what is below the horizon, and clouds behind a wall are not in front of it.
    rounds_.push_back({"down", [=] { start(CloudSettings::sky(CloudSky::Overcast), 60.f, ground, {0.f, -1.f, 0.02f}); }, 4,
                       [this](const Seen& seen) { check(seen.covered < 0.001f, "no clouds under the ground"); },
                       {}});
    // A map: clouds on one side only.
    rounds_.push_back({"map",
                       [=, this] {
                           CloudSettings s = CloudSettings::sky(CloudSky::Overcast);
                           ImageData image;
                           image.width = 64;
                           image.height = 2;
                           for (u32 i = 0; i < 128; ++i) {
                               const u8 cloudy = i % 64 < 32 ? 255 : 0;
                               image.pixels.insert(image.pixels.end(), {cloudy, 255, 0, 255});
                           }
                           if (auto made = scene_.gpu().createTexture(image, false)) map_ = *made;
                           check(map_.valid(), "a texture for the map");
                           s.map = {map_, {0.f, 0.f}, {8000.f, 8000.f}};
                           start(s, 60.f, ground, {0.f, 1.f, -0.02f}); // the top of the screen is +z, right is +x
                       },
                       4,
                       [this](const Seen& seen) {
                           f32 left = 0.f, right = 0.f;
                           for (u32 y = 0; y < kHigh; ++y) {
                               for (u32 x = 0; x < 8; ++x) {
                                   left += (1.f - seen.points[static_cast<usize>(y) * kWide + x].y) / (8.f * kHigh);
                                   right += (1.f - seen.points[static_cast<usize>(y) * kWide + kWide - 1 - x].y) / (8.f * kHigh);
                               }
                           }
                           log::info("Cloud test: with a map {:.2f} on the left, {:.2f} on the right", left, right);
                           check(left > 0.8f && right < 0.2f, "the map says where the clouds are");
                           scene_.settings.clouds.map = {};
                       },
                       {}});
    // At rest the picture stands still, also with one pixel in four computed per frame.
    rounds_.push_back({"at rest, before",
                       [=, this] {
                           if (map_.valid()) scene_.gpu().destroyTexture(std::exchange(map_, {}));
                           start(CloudSettings::sky(CloudSky::Scattered), 45.f, ground, {0.f, 0.5f, -1.f});
                           scene_.settings.clouds.interleaved = true;
                       },
                       24, [this](const Seen& seen) { kept_ = seen; }, {}});
    rounds_.push_back({"at rest", {}, 6,
                       [this](const Seen& seen) {
                           const f32 off = difference(seen, kept_);
                           log::info("Cloud test: at rest the opacity changes by {:.4f} on average in 6 frames", off);
                           check(off < 0.012f, "the picture stands still");
                       },
                       {}});
    // After turning quickly the picture is what it is without a past.
    rounds_.push_back({"turning", {}, 10, [this](const Seen& seen) { kept_ = seen; },
                       [=, this](u32 frame) {
                           const f32 a = 0.05f * static_cast<f32>(std::min(frame, 8u));
                           stage_.look(ground, ground + glm::vec3(std::sin(a), 0.5f, -std::cos(a)));
                       }});
    rounds_.push_back({"turned", {}, 30,
                       [this](const Seen& seen) {
                           const f32 off = difference(seen, kept_);
                           log::info("Cloud test: after turning by 23 degrees in 8 frames the opacity is {:.4f} off", off);
                           check(off < 0.04f, "no trails");
                       },
                       {}});
    // And after flying quickly (250 m/s at 60 frames per second).
    rounds_.push_back({"flying",
                       [this] {
                           scene_.settings.clouds.layers = {CloudLayer::of(CloudType::FairCumulus)};
                           scene_.settings.clouds.layers[0].coverage = 0.5f;
                       },
                       16, [this](const Seen& seen) { kept_ = seen; },
                       [=, this](u32 frame) {
                           const glm::vec3 eye(0.f, 2050.f, -4.2f * static_cast<f32>(std::min(frame, 14u)));
                           stage_.look(eye, eye + glm::vec3(0.f, -0.2f, -1.f));
                       }});
    rounds_.push_back({"flown", {}, 30,
                       [this](const Seen& seen) {
                           const f32 off = difference(seen, kept_);
                           log::info("Cloud test: after flying at 250 m/s the opacity is {:.4f} off, {:.2f} covered", off, seen.covered);
                           check(seen.covered > 0.1f && seen.covered < 0.95f, "there is something to see in flight");
                           check(off < 0.05f, "no trails in flight");
                       },
                       {}});
    // -- On the rest of the scene. The light on the ground as the map has it, and as the CPU finds it
    // on its own: through each cloud on the way.
    rounds_.push_back({"shadows", [=] { start(CloudSettings::sky(CloudSky::Scattered), 40.f, ground, up); }, 12,
                       [this](const Seen& seen) {
                           const GpuScene& gpu = scene_.gpu();
                           check(gpu.cloudsKnown(), "the CPU knows the clouds");
                           f32 off = 0.f, mean = 0.f, above = 0.f, lit = 0.f, dark = 0.f, count = 0.f;
                           for (usize i = 0; i < seen.light.size(); i += 7) {
                               const f32 cpu = gpu.cloudSunlight(lightPoint(i, 0.f)), high = gpu.cloudSunlight(lightPoint(i, 1500.f));
                               off += 0.5f * (std::abs(cpu - seen.light[i].x) + std::abs(high - seen.light[i].y));
                               mean += seen.light[i].x;
                               above += seen.light[i].z;
                               lit += seen.light[i].x > 0.6f ? 1.f : 0.f;
                               dark += seen.light[i].x < 0.2f ? 1.f : 0.f;
                               count += 1.f;
                           }
                           log::info("Cloud test: {:.2f} of the sunlight reaches the ground ({:.0f} % in the light, {:.0f} % in shadow), {:.2f} gets to 6 km; "
                                     "the CPU finds {:.3f} off",
                                     mean / count, 100.f * lit / count, 100.f * dark / count, above / count, off / count);
                           check(lit / count > 0.1f && dark / count > 0.1f, "patches of light and shadow");
                           check(above / count > 0.8f, "above the clouds the sun shines");
                           check(off / count < 0.08f, "the map and the CPU agree");
                       },
                       {}});
    // What the picture shows, asked for ray by ray.
    rounds_.push_back({"questions", {}, 2,
                       [=, this](const Seen& seen) {
                           const GpuScene& gpu = scene_.gpu();
                           const Entity camera = scene_.activeCamera();
                           const glm::mat4 world = scene_.worldMatrix(camera);
                           const f32 tall = std::tan(0.5f * scene_.registry().get<Camera>(camera).fovY), wide = tall * 16.f / 9.f;
                           f32 off = 0.f, count = 0.f;
                           for (u32 y = 2; y < kHigh; y += 5) {
                               for (u32 x = 2; x < kWide; x += 5) {
                                   const glm::vec2 ndc = (glm::vec2(x, y) + 0.5f) / glm::vec2(kWide, kHigh) * 2.f - 1.f;
                                   const glm::vec3 along = glm::normalize(glm::vec3(world * glm::vec4(ndc.x * wide, -ndc.y * tall, -1.f, 0.f)));
                                   const f32 cpu = gpu.cloudTransmittance(ground, ground + along * 60000.f);
                                   off += std::abs(cpu - seen.points[static_cast<usize>(y) * kWide + x].y);
                                   count += 1.f;
                               }
                           }
                           log::info("Cloud test: along rays into the picture the CPU finds {:.3f} off", off / count);
                           check(off / count < 0.08f, "the CPU sees the clouds that are drawn");
                           check(gpu.cloudDensity({0.f, 20.f, 0.f}) == 0.f && gpu.cloudDensity({0.f, 30000.f, 0.f}) == 0.f, "none on the ground or in space");
                       },
                       {}});
    // Updated a sixteenth at a time while the wind blows and the camera flies, the shadows are what they
    // are when computed at once.
    rounds_.push_back({"shadows in motion",
                       [this] {
                           scene_.settings.clouds.interleaved = true;
                           scene_.settings.clouds.timeScale = 1.f;
                       },
                       40, [this](const Seen& seen) { kept_ = seen; },
                       [=, this](u32 frame) {
                           const glm::vec3 eye(3.f * static_cast<f32>(std::min(frame, 38u)), 40.f, 0.f);
                           stage_.look(eye, eye + up);
                       }});
    rounds_.push_back({"shadows at once",
                       [this] {
                           scene_.settings.clouds.interleaved = false;
                           scene_.settings.clouds.timeScale = 0.f;
                       },
                       3,
                       [this](const Seen& seen) {
                           const f32 off = lightDifference(seen, kept_);
                           log::info("Cloud test: shadows gathered in flight are {:.4f} off", off);
                           check(off < 0.02f && off > 0.f, "they keep up");
                       },
                       {}});
    // Ambient light: as bright as the clouds are.
    rounds_.push_back({"ambient, clear", [=] { start(CloudSettings::sky(CloudSky::Clear), 50.f, ground, up); }, 8,
                       [this](const Seen& seen) { clearAmbient_ = seen.ambient; }, {}});
    rounds_.push_back({"ambient, overcast", [=] { start(CloudSettings::sky(CloudSky::Overcast), 50.f, ground, up); }, 30,
                       [this](const Seen& seen) {
                           const f32 sun = scene_.gpu().stats().cloudSunlight;
                           log::info("Cloud test: a white surface has {:.0f} cd/m2 in the light of a clear sky, {:.0f} under overcast, with {:.3f} of the sun",
                                     clearAmbient_, seen.ambient, sun);
                           check(seen.ambient > 1000.f && std::abs(seen.ambient - clearAmbient_) > 0.1f * clearAmbient_, "the ambient light has the clouds in it");
                           check(sun < 0.1f, "no sunlight under a closed sky");
                       },
                       {}});
    rounds_.push_back({"ambient, rain", [=] { start(CloudSettings::sky(CloudSky::Rain), 50.f, ground, up); }, 40,
                       [this](const Seen& seen) {
                           log::info("Cloud test: and {:.0f} in the rain", seen.ambient);
                           check(seen.ambient < 0.5f * clearAmbient_, "dark in the rain");
                       },
                       {}});
    // The sun goes down in the west, the moon is up in the south: one takes over from the other without
    // a jump.
    rounds_.push_back({"dusk",
                       [=, this] {
                           start(CloudSettings::sky(CloudSky::Fair), 3.f, ground, {0.f, 0.3f, -1.f});
                           stage_.moon(170.f, 35.f, 2000.f); // brighter than any moon, to see it take over
                           lastLux_ = -1.f;
                       },
                       61, [this](const Seen&) {
                           log::info("Cloud test: at dusk the light changes by at most {:.0f} lux in a step of 0.1 degrees; at its darkest {:.0f}", largestStep_, darkest_);
                           check(!both_, "one light at a time");
                           check(moonLed_, "the moon takes over");
                           check(darkest_ < 100.f, "with nothing between them");
                           check(largestStep_ < 9000.f, "without a jump");
                       },
                       [this](u32 frame) {
                           stage_.sun(60.f, 3.f - 0.1f * static_cast<f32>(frame));
                           if (frame < 2) return;
                           renderer_.device().waitIdle();
                           const Seen seen = read(); // the last frame's
                           both_ |= seen.shining > 1.5f;
                           moonLed_ |= seen.shining > 0.5f && seen.lux > 1500.f && seen.lux < 2000.f;
                           if (lastLux_ >= 0.f) {
                               largestStep_ = std::max(largestStep_, std::abs(seen.lux - lastLux_));
                               darkest_ = std::min(darkest_, seen.lux);
                           } else {
                               darkest_ = seen.lux;
                           }
                           lastLux_ = seen.lux;
                       }});
    // At night: the moon in the sky, and clouds in its light.
    rounds_.push_back({"moonlit",
                       [=, this] {
                           start(CloudSettings::sky(CloudSky::Overcast), -40.f, {0.f, 2500.f, 0.f}, {0.f, -0.4f, -1.f});
                           stage_.moon(-120.f, 40.f, 2000.f);
                       },
                       8,
                       [this](const Seen& seen) {
                           log::info("Cloud test: the moon has {:.0f} cd/m2 beside a sky of {:.0f}, a deck in its light {:.0f}", seen.moon, seen.besideMoon, seen.luminance);
                           check(seen.moon > 4.f * seen.besideMoon, "a bright disk");
                           check(seen.luminance > 100.f, "clouds in the moonlight");
                           stage_.moon(0.f, 0.f, 0.f);
                       },
                       {}});
    rounds_.push_back({"off", [this] { scene_.settings.clouds.enabled = false; }, 3,
                       [this](const Seen& seen) { check(seen.covered == 0.f && scene_.gpu().stats().cloudLayers == 0, "off means none"); },
                       {}});
}

glm::vec3 CloudTest::lightPoint(usize i, f32 height) {
    return {(static_cast<f32>(i % kWide) + 0.5f - 0.5f * kWide) * kSpacing, height, (static_cast<f32>(i / kWide) + 0.5f - 0.5f * kHigh) * kSpacing};
}

f32 CloudTest::lightDifference(const Seen& a, const Seen& b) {
    f32 sum = 0.f;
    for (usize i = 0; i < std::min(a.light.size(), b.light.size()); ++i) sum += std::abs(a.light[i].x - b.light[i].x);
    return sum / static_cast<f32>(std::max<usize>(a.light.size(), 1));
}

f32 CloudTest::difference(const Seen& a, const Seen& b) {
    f32 sum = 0.f;
    for (usize i = 0; i < std::min(a.points.size(), b.points.size()); ++i) sum += std::abs(a.points[i].y - b.points[i].y);
    return sum / static_cast<f32>(std::max<usize>(a.points.size(), 1));
}

void CloudTest::step() {
    if (done()) return;
    if (frame_ == rounds_[round_].frames) {
        // Everything up to the last frame is on the graphics card; that one has been waited for.
        if (rounds_[round_].end) {
            renderer_.device().waitIdle();
            rounds_[round_].end(read());
        }
        frame_ = 0;
        if (++round_ == rounds_.size()) {
            if (failures_ == 0) log::info("Cloud test: passed");
            return;
        }
    }
    Round& r = rounds_[round_];
    if (frame_ == 0 && r.begin) r.begin();
    if (r.every) r.every(frame_);
    if (!gallery_.empty() && frame_ + 1 == r.frames) {
        if (auto shot = renderer_.requestScreenshot({.path = gallery_ / (r.name + ".png")}); !shot) check(false, shot.error().message);
    }
    ++frame_;
}

} // namespace sandbox
