// iroha sandbox: a small app that exercises the engine hooks.
//
// M1 frame:
//   scene (graphics)  checker texture via bindless -> transient RGBA16F HDR target
//   tonemap (compute) HDR -> transient RGBA8 storage image (Reinhard + sRGB encode)
//   present (blit)    RGBA8 -> swapchain, then the engine draws the debug UI on top
//
// Controls:
//   Esc      quit
//   F11      toggle fullscreen
//   P        pause / resume simulation time
//   F5       recompile every shader now
//
// Command line:
//   --frames N   quit after N frames (smoke tests / CI)
//   --strict     exit with code 3 if the Vulkan validation layer reported errors
//   --no-gui     disable the Dear ImGui debug UI
//   --capture F  read back the tonemapped image of frame 30 (or the last frame of a
//                shorter --frames run) and write it to F as a binary PPM

#include <iroha/iroha.hpp>

#include <imgui.h>

#include <array>
#include <charconv>
#include <cstdio>
#include <filesystem>
#include <string_view>
#include <vector>

using namespace iroha;

namespace {

constexpr VkFormat kHdrFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
constexpr VkFormat kLdrFormat = VK_FORMAT_R8G8B8A8_UNORM;

struct SceneParams {
    BindlessIndex checker;
    BindlessIndex sampler;
    f32 time;
    f32 intensity;
    f32 aspect;
};

struct TonemapParams {
    BindlessIndex source;
    BindlessIndex target;
    f32 exposure;
    u32 op;
};

const char* presentModeName(PresentMode m) {
    switch (m) {
    case PresentMode::Fifo: return "FIFO (vsync)";
    case PresentMode::Mailbox: return "Mailbox";
    case PresentMode::Immediate: return "Immediate";
    }
    return "?";
}

const char* deviceTypeName(VkPhysicalDeviceType t) {
    switch (t) {
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return "discrete";
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return "integrated";
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return "virtual";
    case VK_PHYSICAL_DEVICE_TYPE_CPU: return "cpu";
    default: return "other";
    }
}

} // namespace

class Sandbox final : public Application {
public:
    Sandbox(ApplicationConfig config, std::filesystem::path capturePath)
        : Application(std::move(config)), capturePath_(std::move(capturePath)) {}

protected:
    bool onInit() override {
        Renderer& r = *renderer();
        Device& device = r.device();
        const GpuInfo& gpu = device.info();
        log::info("GPU: {} ({}), Vulkan {}.{}.{}", gpu.name, deviceTypeName(gpu.type),
                  VK_API_VERSION_MAJOR(gpu.apiVersion), VK_API_VERSION_MINOR(gpu.apiVersion),
                  VK_API_VERSION_PATCH(gpu.apiVersion));

        if (!createCheckerTexture(device)) return false;

        auto scene = r.pipelines().createGraphics({
            .vertex = {"passes/fullscreen", "vsMain"},
            .fragment = {"sandbox/scene", "psScene"},
            .colorFormats = {kHdrFormat},
            .debugName = "sandbox scene",
        });
        auto tonemap = r.pipelines().createCompute({
            .compute = {"sandbox/tonemap", "csTonemap"},
            .debugName = "sandbox tonemap",
        });
        if (!scene || !tonemap) {
            log::error("Pipeline creation failed: {}", !scene ? scene.error().message : tonemap.error().message);
            return false;
        }
        scenePso_ = *scene;
        tonemapPso_ = *tonemap;

        // Shader hot-reload hook: runs on the main thread after every reload attempt.
        reloadListener_ = r.pipelines().addReloadListener([this](const ShaderReloadEvent& e) {
            lastReload_ = e.success ? std::format("{} module(s), {} pipeline(s) rebuilt", e.modules.size(),
                                                  e.pipelinesRebuilt)
                                    : "failed: " + e.diagnostics;
        });

        // Typed listener hook: runs after onEvent unless that marked the event handled.
        events().on<KeyEvent>([this](const KeyEvent& k) {
            if (!k.pressed || k.repeat) return;
            if (k.key == Key::F11) window().setFullscreen(!window().isFullscreen());
            if (k.key == Key::P) togglePause();
            if (k.key == Key::F5) renderer()->pipelines().reloadAll();
        });
        events().on<FileDropEvent>([](const FileDropEvent& f) { log::info("File dropped: {}", f.path); });
        return true;
    }

    void onEvent(Event& e) override {
        if (const auto* k = e.as<KeyEvent>(); k && k->pressed && k->key == Key::Escape) {
            requestQuit();
            e.handled = true;
        }
    }

    void onFixedUpdate(f64 dt) override { simulatedSeconds_ += dt; }

    void onUpdate(f64) override {
        fpsAccum_ += time().unscaledDelta;
        ++fpsFrames_;
        if (fpsAccum_ >= 0.5) {
            fps_ = static_cast<f64>(fpsFrames_) / fpsAccum_;
            fpsAccum_ = 0.0;
            fpsFrames_ = 0;
        }
        frameMs_[frameMsCursor_] = static_cast<f32>(time().unscaledDelta * 1000.0);
        frameMsCursor_ = (frameMsCursor_ + 1) % frameMs_.size();
    }

    void onGui() override {
        Renderer& r = *renderer();
        Device& device = r.device();
        const GpuInfo& gpu = device.info();
        const RendererStats& stats = r.stats();

        ImGui::SetNextWindowPos(ImVec2(12, 12), ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowSize(ImVec2(380, 0), ImGuiCond_FirstUseEver);
        ImGui::Begin("iroha sandbox");

        ImGui::Text("%s (%s)", gpu.name.c_str(), deviceTypeName(gpu.type));
        ImGui::Text("Vulkan %u.%u.%u  |  %ux%u", VK_API_VERSION_MAJOR(gpu.apiVersion),
                    VK_API_VERSION_MINOR(gpu.apiVersion), VK_API_VERSION_PATCH(gpu.apiVersion),
                    r.swapchain().extent().width, r.swapchain().extent().height);
        ImGui::Text("%.0f fps  |  CPU record %.2f ms", fps_, stats.cpuRecordMs);
        ImGui::PlotLines("frame ms", frameMs_.data(), static_cast<int>(frameMs_.size()),
                         static_cast<int>(frameMsCursor_), nullptr, 0.f, 50.f, ImVec2(0, 40));

        if (ImGui::BeginCombo("present", presentModeName(r.presentMode()))) {
            for (PresentMode m : {PresentMode::Fifo, PresentMode::Mailbox, PresentMode::Immediate}) {
                if (ImGui::Selectable(presentModeName(m), m == r.presentMode())) r.setPresentMode(m);
            }
            ImGui::EndCombo();
        }

        if (ImGui::CollapsingHeader("Scene", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::SliderFloat("light", &intensity_, 0.f, 50.f);
            ImGui::SliderFloat("exposure", &exposure_, 0.05f, 8.f, "%.2f", ImGuiSliderFlags_Logarithmic);
            const char* ops[] = {"clamp", "Reinhard (luminance)", "Reinhard (per channel)"};
            ImGui::Combo("tonemap", &tonemapOp_, ops, 3);
            if (ImGui::Checkbox("paused (P)", &paused_)) setTimeScale(paused_ ? 0.0 : 1.0);
            ImGui::Text("simulation %.1f s", simulatedSeconds_);
        }

        if (ImGui::CollapsingHeader("Render graph", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::Text("%u passes, %u barriers", stats.passes, stats.barriers);
            ImGui::Text("%u transient images, %.1f MiB", stats.transientImages,
                        static_cast<f64>(stats.transientBytes) / (1024.0 * 1024.0));
            ImGui::Text("swapchain recreated %u times", stats.swapchainRecreations);
        }

        if (ImGui::CollapsingHeader("Bindless and deletion queue", ImGuiTreeNodeFlags_DefaultOpen)) {
            const BindlessCapacity cap = device.bindless().capacity();
            ImGui::Text("sampled %u / %u", stats.bindlessUsed.sampledImages, cap.sampledImages);
            ImGui::Text("storage %u / %u", stats.bindlessUsed.storageImages, cap.storageImages);
            ImGui::Text("samplers %u / %u", stats.bindlessUsed.samplers, cap.samplers);
            ImGui::Text("pending deletions %zu  |  frame value %llu (GPU at %llu)", stats.pendingDeletions,
                        static_cast<unsigned long long>(device.currentFrameValue()),
                        static_cast<unsigned long long>(device.completedFrameValue()));
            if (ImGui::Button("Allocate 8 x 1 MiB")) allocateTestBuffers(device, 8);
            ImGui::SameLine();
            if (ImGui::Button("Free all")) freeTestBuffers(device);
            ImGui::Text("%zu test buffers alive", testBuffers_.size());
        }

        if (ImGui::CollapsingHeader("Shaders", ImGuiTreeNodeFlags_DefaultOpen)) {
            const auto ps = r.pipelines().stats();
            ImGui::Text("%u pipelines, %u modules", ps.pipelines, ps.modules);
            if (PipelineManager::hotReloadSupported()) {
                ImGui::Text("hot reload %s  |  %u reloads, %u failed",
                            r.pipelines().hotReloadEnabled() ? "on" : "off", ps.reloads, ps.failedReloads);
                if (ImGui::Button("Reload all (F5)")) r.pipelines().reloadAll();
                if (!lastReload_.empty()) ImGui::TextWrapped("last: %s", lastReload_.c_str());
            } else {
                ImGui::TextUnformatted("hot reload not compiled in");
            }
            ImGui::Text("validation errors: %u", device.validationErrorCount());
        }
        ImGui::End();
    }

    void onRender(FrameContext& f) override {
        RenderGraph& g = f.graph;
        const u32 w = f.extent.x;
        const u32 h = f.extent.y;

        const GraphImage hdr = g.createImage("hdr", {.format = kHdrFormat, .width = w, .height = h});
        const GraphImage ldr = g.createImage("ldr", {.format = kLdrFormat, .width = w, .height = h});

        const SceneParams scene{
            .checker = checker_.sampledIndex,
            .sampler = static_cast<BindlessIndex>(DefaultSampler::LinearRepeat),
            .time = static_cast<f32>(time().elapsed),
            .intensity = intensity_,
            .aspect = static_cast<f32>(w) / static_cast<f32>(h),
        };
        g.addGraphicsPass(
            "scene", [&](PassBuilder& b) { b.color(hdr, LoadOp::DontCare); },
            [pso = scenePso_, scene](PassContext& ctx) {
                ctx.bindPipeline(pso);
                ctx.pushConstants(scene);
                ctx.drawFullscreen();
            });

        const f32 exposure = exposure_;
        const u32 op = static_cast<u32>(tonemapOp_);
        g.addComputePass(
            "tonemap",
            [&](PassBuilder& b) {
                b.sampled(hdr, ShaderStages::Compute);
                b.storageWrite(ldr, ShaderStages::Compute);
            },
            [pso = tonemapPso_, hdr, ldr, w, h, exposure, op](PassContext& ctx) {
                ctx.bindPipeline(pso);
                ctx.pushConstants(TonemapParams{ctx.sampledIndex(hdr), ctx.storageIndex(ldr), exposure, op});
                ctx.dispatchFor(w, h);
            });

        if (!capturePath_.empty() && !captureRecorded_ && f.frameIndex == captureFrame()) addCapturePass(f, ldr);

        f.renderer.addBlitPass(g, "present", ldr, f.backbuffer);
    }

    void onShutdown() override {
        Renderer& r = *renderer();
        // run() waits for the GPU before onShutdown, so the readback is complete.
        if (captureRecorded_) writeCapture(r.device());
        if (capture_.valid()) r.device().destroyBuffer(capture_);
        r.pipelines().removeReloadListener(reloadListener_);
        freeTestBuffers(r.device());
        r.device().destroyImage(checker_);
        r.pipelines().destroy(scenePso_);
        r.pipelines().destroy(tonemapPso_);
        log::info("Sandbox ran {:.2f} s of simulation time", simulatedSeconds_);
    }

private:
    bool createCheckerTexture(Device& device) {
        constexpr u32 kSize = 256;
        constexpr u32 kCell = 32;
        std::vector<u8> pixels(kSize * kSize * 4);
        for (u32 y = 0; y < kSize; ++y) {
            for (u32 x = 0; x < kSize; ++x) {
                const bool odd = ((x / kCell) + (y / kCell)) % 2 != 0;
                u8* p = &pixels[(y * kSize + x) * 4];
                p[0] = odd ? 230 : 40;
                p[1] = odd ? 220 : 60;
                p[2] = odd ? 200 : 90;
                p[3] = 255;
            }
        }
        auto image = device.createImage({
            .format = VK_FORMAT_R8G8B8A8_SRGB,
            .width = kSize,
            .height = kSize,
            .mipLevels = 0,
                        .debugName = "checker",
        });
        if (!image) {
            log::error("Checker texture: {}", image.error().message);
            return false;
        }
        checker_ = *image;
        if (auto up = device.uploadImage(checker_, pixels.data(), pixels.size(), true); !up) {
            log::error("Checker upload: {}", up.error().message);
            return false;
        }
        return true;
    }

    void allocateTestBuffers(Device& device, u32 count) {
        for (u32 i = 0; i < count; ++i) {
            auto b = device.createBuffer({.size = 1u << 20, .debugName = "sandbox test buffer"});
            if (!b) {
                log::warn("Test buffer: {}", b.error().message);
                return;
            }
            testBuffers_.push_back(*b);
        }
    }

    void freeTestBuffers(Device& device) {
        // Deferred: the memory is released once in-flight frames have finished.
        for (Buffer& b : testBuffers_) device.destroyBuffer(b);
        testBuffers_.clear();
    }

    [[nodiscard]] u64 captureFrame() const {
        const u64 last = config().maxFrames ? config().maxFrames - 1 : 30;
        return std::min<u64>(30, last);
    }

    // Copies `ldr` into a host-visible buffer inside the frame's render graph.
    void addCapturePass(FrameContext& f, GraphImage ldr) {
        Device& device = f.renderer.device();
        auto buffer = device.createBuffer({.size = u64(f.extent.x) * f.extent.y * 4,
                                           .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                           .memory = MemoryUsage::GpuToCpu,
                                           .debugName = "sandbox capture"});
        if (!buffer) {
            log::error("Capture buffer: {}", buffer.error().message);
            return;
        }
        capture_ = *buffer;
        captureExtent_ = f.extent;
        captureRecorded_ = true;

        const GraphBuffer target = f.graph.importBuffer("capture", capture_);
        const glm::uvec2 extent = f.extent;
        f.graph.addTransferPass(
            "capture",
            [&](PassBuilder& b) {
                b.transferSrc(ldr);
                b.buffer(target, BufferAccess::TransferDst);
            },
            [ldr, target, extent](PassContext& ctx) {
                VkBufferImageCopy region{};
                region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                region.imageExtent = {extent.x, extent.y, 1};
                vkCmdCopyImageToBuffer(ctx.cmd(), ctx.image(ldr).image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       ctx.buffer(target).buffer, 1, &region);
                // Make the copy visible to the host once the frame's timeline value is reached.
                VkMemoryBarrier2 toHost{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
                toHost.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
                toHost.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                toHost.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
                toHost.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
                VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                dep.memoryBarrierCount = 1;
                dep.pMemoryBarriers = &toHost;
                vkCmdPipelineBarrier2(ctx.cmd(), &dep);
            });
    }

    void writeCapture(Device& device) {
        vmaInvalidateAllocation(device.allocator(), capture_.allocation, 0, VK_WHOLE_SIZE);
        std::FILE* file = std::fopen(capturePath_.string().c_str(), "wb");
        if (!file) {
            log::error("Cannot write '{}'", capturePath_.string());
            return;
        }
        std::fprintf(file, "P6\n%u %u\n255\n", captureExtent_.x, captureExtent_.y);
        const auto* rgba = static_cast<const u8*>(capture_.mapped);
        std::vector<u8> row(usize(captureExtent_.x) * 3);
        for (u32 y = 0; y < captureExtent_.y; ++y) {
            for (u32 x = 0; x < captureExtent_.x; ++x) {
                const u8* p = rgba + (usize(y) * captureExtent_.x + x) * 4;
                row[x * 3 + 0] = p[0];
                row[x * 3 + 1] = p[1];
                row[x * 3 + 2] = p[2];
            }
            std::fwrite(row.data(), 1, row.size(), file);
        }
        std::fclose(file);
        log::info("Captured frame {} to '{}'", captureFrame(), capturePath_.string());
    }

    void togglePause() {
        paused_ = !paused_;
        setTimeScale(paused_ ? 0.0 : 1.0);
        log::info("Simulation {}", paused_ ? "paused" : "resumed");
    }

    std::filesystem::path capturePath_;
    Buffer capture_;
    glm::uvec2 captureExtent_{0, 0};
    bool captureRecorded_ = false;

    Image checker_;
    PipelineHandle scenePso_;
    PipelineHandle tonemapPso_;
    u32 reloadListener_ = 0;
    std::string lastReload_;
    std::vector<Buffer> testBuffers_;

    f32 intensity_ = 12.f;
    f32 exposure_ = 1.f;
    int tonemapOp_ = 1;

    f64 simulatedSeconds_ = 0.0;
    f64 fpsAccum_ = 0.0;
    u32 fpsFrames_ = 0;
    f64 fps_ = 0.0;
    std::array<f32, 120> frameMs_{};
    usize frameMsCursor_ = 0;
    bool paused_ = false;
};

int main(int argc, char** argv) {
    ApplicationConfig config;
    std::filesystem::path capturePath;
    config.window.title = "iroha sandbox";
#ifdef SANDBOX_SHADER_SOURCE_DIR
    config.renderer.shaderSourceDirs.emplace_back(SANDBOX_SHADER_SOURCE_DIR);
#endif

    for (int i = 1; i < argc; ++i) {
        std::string_view arg = argv[i];
        if (arg == "--frames" && i + 1 < argc) {
            std::string_view v = argv[++i];
            std::from_chars(v.data(), v.data() + v.size(), config.maxFrames);
        } else if (arg == "--strict") {
            config.failOnValidationErrors = true;
        } else if (arg == "--capture" && i + 1 < argc) {
            capturePath = argv[++i];
        } else if (arg == "--no-gui") {
            config.renderer.enableGui = false;
        }
    }

    Sandbox app(config, capturePath);
    return app.run();
}
