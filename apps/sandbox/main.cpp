// iroha sandbox: a small app that exercises the engine hooks.
//
// M2 frame:
//   scene: reset counts (transfer) -> cull (compute) -> draw (6 indirect-count draws)
//          into a transient RGBA16F HDR target + D32 depth
//   tonemap (compute)  HDR -> RGBA8 (Reinhard + sRGB encode)
//   present (blit)     RGBA8 -> swapchain, then the engine draws the debug UI on top
//
// Controls:
//   right mouse + WASD/QE   fly (Shift = faster, wheel = speed)
//   F                       frame everything
//   Esc                     quit
//   F11                     toggle fullscreen
//   P                       pause / resume simulation time
//   F5                      recompile every shader now
//   drop a .gltf / .glb     load it (decoded on a worker thread)
//
// Command line:
//   --model PATH    load a glTF model (repeatable; default: assets/test_scene.glb)
//   --grid N        place an N x N grid of copies of every loaded model
//   --frames N      quit after N frames (smoke tests / CI)
//   --strict        exit with code 3 if the Vulkan validation layer reported errors
//   --no-gui        disable the Dear ImGui debug UI
//   --capture F     read back the tonemapped image of frame 30 (or the last frame of a
//                   shorter --frames run) and write it to F as a binary PPM
//   --debug-view N  start with a debug view (0 lit, 1 base color, 2 normals, ... 9)
//   --no-cull       start with GPU frustum culling off
//   --self-test     load, remove and re-instance models at runtime (with tiny initial
//                   geometry buffers, so they grow); for CI together with --strict

#include "fly_camera.hpp"

#include <iroha/assets/model.hpp>
#include <iroha/iroha.hpp>
#include <iroha/render/gpu_scene.hpp>

#include <imgui.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <future>
#include <optional>
#include <string_view>
#include <vector>

using namespace iroha;

namespace {

constexpr VkFormat kHdrFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
constexpr VkFormat kLdrFormat = VK_FORMAT_R8G8B8A8_UNORM;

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

constexpr const char* kDebugViews[] = {"lit",       "base color", "normals", "metallic", "roughness",
                                       "occlusion", "emissive",   "uv",      "draw id",  "material id"};
constexpr const char* kBuckets[] = {"opaque",         "opaque 2-sided", "masked",
                                    "masked 2-sided", "blend",          "blend 2-sided"};

struct SandboxOptions {
    std::vector<std::filesystem::path> models;
    u32 grid = 1;
    std::filesystem::path capturePath;
    u32 debugView = 0;
    bool culling = true;
    bool selfTest = false;
};

struct LoadedModel {
    ModelHandle handle;
    std::string name;
    Aabb bounds;                         ///< model space
    std::vector<glm::mat4> placements;   ///< one per instantiate() call
    usize lightCount = 0;                ///< glTF punctual lights (used from M3)
    usize cameraCount = 0;
    std::optional<glm::mat4> camera;     ///< world transform of the first glTF camera node
    f32 cameraFov = 0.8f;
};

} // namespace

class Sandbox final : public Application {
public:
    Sandbox(ApplicationConfig config, SandboxOptions options)
        : Application(std::move(config)), options_(std::move(options)) {}

protected:
    bool onInit() override {
        Renderer& r = *renderer();
        const GpuInfo& gpu = r.device().info();
        log::info("GPU: {} ({}), Vulkan {}.{}.{}", gpu.name, deviceTypeName(gpu.type),
                  VK_API_VERSION_MAJOR(gpu.apiVersion), VK_API_VERSION_MINOR(gpu.apiVersion),
                  VK_API_VERSION_PATCH(gpu.apiVersion));

        GpuSceneConfig sceneConfig{.colorFormat = kHdrFormat};
        if (options_.selfTest) {
            // Tiny geometry buffers force the grow-and-copy path on the first upload.
            sceneConfig.initialVertexCapacity = 1024;
            sceneConfig.initialIndexCapacity = 2048;
        }
        auto scene = GpuScene::create(r, sceneConfig);
        if (!scene) {
            log::error("GpuScene: {}", scene.error().message);
            return false;
        }
        scene_ = std::move(*scene);

        auto tonemap = r.pipelines().createCompute({
            .compute = {"sandbox/tonemap", "csTonemap"},
            .debugName = "sandbox tonemap",
        });
        if (!tonemap) {
            log::error("Pipeline creation failed: {}", tonemap.error().message);
            return false;
        }
        tonemapPso_ = *tonemap;
        view_.debugView = static_cast<SceneDebugView>(std::min(options_.debugView, 9u));
        view_.frustumCulling = options_.culling;

        // Load the requested models synchronously so the first frame shows them.
        for (const auto& path : options_.models) {
            auto data = assets::loadGltf(path);
            if (!data) {
                log::error("{}", data.error().message);
                return false;
            }
            addModel(*data, options_.grid);
        }
        // Start from the first model's own camera when it has one (F frames everything).
        if (!models_.empty() && models_.front().camera) {
            camera_.setFromTransform(*models_.front().camera, models_.front().cameraFov);
        } else {
            frameAll();
        }

        // Shader hot-reload hook: runs on the main thread after every reload attempt.
        reloadListener_ = r.pipelines().addReloadListener([this](const ShaderReloadEvent& e) {
            lastReload_ = e.success ? std::format("{} module(s), {} pipeline(s) rebuilt", e.modules.size(),
                                                  e.pipelinesRebuilt)
                                    : "failed: " + e.diagnostics;
        });

        // Typed listener hooks: they run after onEvent unless that marked the event handled.
        events().on<KeyEvent>([this](const KeyEvent& k) {
            if (!k.pressed || k.repeat) return;
            if (k.key == Key::F11) window().setFullscreen(!window().isFullscreen());
            if (k.key == Key::P) togglePause();
            if (k.key == Key::F5) renderer()->pipelines().reloadAll();
            if (k.key == Key::F) frameAll();
        });
        events().on<FileDropEvent>([this](const FileDropEvent& f) { startLoad(f.path); });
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
        const f32 dt = static_cast<f32>(time().unscaledDelta); // the camera ignores pause
        camera_.update(input(), dt);
        pollPendingLoads();
        if (options_.selfTest) runSelfTestStep();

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
        ImGui::SetNextWindowPos(ImVec2(12, 12), ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowSize(ImVec2(420, 0), ImGuiCond_FirstUseEver);
        ImGui::Begin("iroha sandbox");
        guiRenderer();
        guiView();
        guiScene();
        guiMaterials();
        guiShaders();
        ImGui::End();
    }

    void onRender(FrameContext& f) override {
        RenderGraph& g = f.graph;
        const u32 w = f.extent.x;
        const u32 h = f.extent.y;

        const GraphImage hdr = g.createImage("hdr", {.format = kHdrFormat, .width = w, .height = h});
        const GraphImage depth =
            g.createImage("depth", {.format = GpuScene::kDepthFormat, .width = w, .height = h});
        const GraphImage ldr = g.createImage("ldr", {.format = kLdrFormat, .width = w, .height = h});

        view_.view = camera_.view();
        view_.proj = camera_.projection(static_cast<f32>(w) / static_cast<f32>(h));
        if (freezeCulling_) {
            if (!view_.cullViewProj) view_.cullViewProj = view_.proj * view_.view;
        } else {
            view_.cullViewProj.reset();
        }
        const glm::vec3 sky = view_.environment.skyColor * view_.environment.ambientIntensity;
        view_.clearColor = glm::vec4(sky, 1.f);
        scene_->addPasses(f, view_, hdr, depth);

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

        if (!options_.capturePath.empty() && !captureRecorded_ && f.frameIndex == captureFrame()) {
            addCapturePass(f, ldr);
        }
        f.renderer.addBlitPass(g, "present", ldr, f.backbuffer);
    }

    void onShutdown() override {
        Renderer& r = *renderer();
        // run() waits for the GPU before onShutdown, so the readback is complete.
        if (captureRecorded_) writeCapture(r.device());
        if (capture_.valid()) r.device().destroyBuffer(capture_);
        for (auto& p : pending_) p.wait();
        r.pipelines().removeReloadListener(reloadListener_);
        r.pipelines().destroy(tonemapPso_);
        scene_.reset(); // GPU resources go back to the device before the renderer shuts down
        log::info("Sandbox ran {:.2f} s of simulation time", simulatedSeconds_);
    }

private:
    // -- Models -----------------------------------------------------------------------

    void addModel(const ModelData& data, u32 grid) {
        auto handle = scene_->uploadModel(data);
        if (!handle) {
            log::error("Upload of '{}' failed: {}", data.name, handle.error().message);
            return;
        }
        LoadedModel m;
        m.handle = *handle;
        m.name = data.name;
        m.bounds = data.bounds;
        m.lightCount = data.lights.size();
        m.cameraCount = data.cameras.size();
        for (const NodeData& node : data.nodes) {
            if (!node.inScene || node.camera < 0) continue;
            const CameraData& c = data.cameras[static_cast<usize>(node.camera)];
            if (!c.perspective) continue;
            m.camera = node.world;
            m.cameraFov = c.yfov;
            break;
        }
        models_.push_back(std::move(m));
        placeGrid(models_.back(), grid);
        log::info("Loaded '{}': {} meshes, {} materials, {} textures, {} triangles", data.name, data.meshes.size(),
                  data.materials.size(), data.textures.size(), data.triangleCount());
    }

    /// Instantiate `grid` x `grid` copies of a model side by side.
    void placeGrid(LoadedModel& m, u32 grid) {
        const glm::vec3 size = m.bounds.empty() ? glm::vec3(1.f) : m.bounds.extent();
        const f32 spacing = std::max(size.x, size.z) * 1.1f;
        const f32 half = static_cast<f32>(grid - 1) * 0.5f;
        for (u32 z = 0; z < grid; ++z) {
            for (u32 x = 0; x < grid; ++x) {
                const glm::vec3 offset((static_cast<f32>(x) - half) * spacing, 0.f,
                                       (static_cast<f32>(z) - half) * spacing);
                const glm::mat4 placement = glm::translate(glm::mat4(1.f), offset);
                scene_->instantiate(m.handle, placement);
                m.placements.push_back(placement);
            }
        }
    }

    void removeModel(usize index) {
        scene_->destroyModel(models_[index].handle);
        models_.erase(models_.begin() + static_cast<std::ptrdiff_t>(index));
        selectedMaterial_ = 0;
    }

    void startLoad(const std::filesystem::path& path) {
        std::string ext = path.extension().string();
        std::ranges::transform(ext, ext.begin(), [](char c) { return static_cast<char>(std::tolower(c)); });
        if (ext != ".gltf" && ext != ".glb") {
            log::warn("Not a glTF file: {}", path.string());
            return;
        }
        log::info("Loading '{}' in the background", path.string());
        // Decoding is CPU-only and thread-safe; the upload happens on the main thread.
        pending_.push_back(std::async(std::launch::async, [path] { return assets::loadGltf(path); }));
    }

    void pollPendingLoads() {
        for (auto it = pending_.begin(); it != pending_.end();) {
            if (it->wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
                ++it;
                continue;
            }
            auto data = it->get();
            it = pending_.erase(it);
            if (!data) {
                log::error("{}", data.error().message);
                continue;
            }
            addModel(*data, 1);
            frameAll();
        }
    }

    [[nodiscard]] Aabb sceneBounds() const {
        Aabb all;
        for (const auto& m : models_) {
            if (m.bounds.empty()) continue;
            for (const glm::mat4& p : m.placements) all.expand(m.bounds.transformed(p));
        }
        return all;
    }

    void frameAll() { camera_.frame(sceneBounds()); }

    /// --self-test: exercise the runtime paths a static scene never hits (async load,
    /// model removal with deferred frees, re-instancing, material edits). Run it with
    /// --strict and a --frames count of at least 40.
    void runSelfTestStep() {
        ++selfTestFrame_;
        switch (selfTestFrame_) {
        case 5:
            if (!options_.models.empty()) startLoad(options_.models.front());
            break;
        case 15:
            if (models_.size() > 1) removeModel(0);
            break;
        case 20:
            if (!models_.empty()) placeGrid(models_.front(), 2);
            if (auto mats = scene_->materials(); !mats.empty()) {
                Material m = *scene_->material(mats.back());
                m.baseColorFactor = glm::vec4(1.f, 0.2f, 0.2f, 1.f);
                scene_->updateMaterial(mats.back(), m);
            }
            break;
        case 25: {
            const GpuSceneStats st = scene_->stats();
            log::info("Self-test: {} models, {} instances, {} meshes, {} materials, {} textures, "
                      "{} / {} vertices", st.models, st.instances, st.meshes, st.materials, st.textures,
                      st.verticesUsed, st.vertexCapacity);
            break;
        }
        default: break;
        }
        // Keep the async load from racing the frame limit.
        while (selfTestFrame_ == 6 && !pending_.empty()) {
            pending_.front().wait();
            pollPendingLoads();
        }
    }

    // -- GUI ----------------------------------------------------------------------------

    void guiRenderer() {
        Renderer& r = *renderer();
        const GpuInfo& gpu = r.device().info();
        const RendererStats& stats = r.stats();
        ImGui::Text("%s (%s)", gpu.name.c_str(), deviceTypeName(gpu.type));
        ImGui::Text("%.0f fps  |  CPU record %.2f ms  |  %ux%u", fps_, stats.cpuRecordMs,
                    r.swapchain().extent().width, r.swapchain().extent().height);
        ImGui::PlotLines("frame ms", frameMs_.data(), static_cast<int>(frameMs_.size()),
                         static_cast<int>(frameMsCursor_), nullptr, 0.f, 50.f, ImVec2(0, 40));
        if (ImGui::BeginCombo("present", presentModeName(r.presentMode()))) {
            for (PresentMode m : {PresentMode::Fifo, PresentMode::Mailbox, PresentMode::Immediate}) {
                if (ImGui::Selectable(presentModeName(m), m == r.presentMode())) r.setPresentMode(m);
            }
            ImGui::EndCombo();
        }
        if (ImGui::CollapsingHeader("Renderer")) {
            ImGui::Text("%u passes, %u barriers, %u transient images (%.1f MiB)", stats.passes, stats.barriers,
                        stats.transientImages, static_cast<f64>(stats.transientBytes) / (1024.0 * 1024.0));
            const BindlessCapacity cap = r.device().bindless().capacity();
            ImGui::Text("bindless: %u/%u sampled, %u/%u storage, %u/%u samplers", stats.bindlessUsed.sampledImages,
                        cap.sampledImages, stats.bindlessUsed.storageImages, cap.storageImages,
                        stats.bindlessUsed.samplers, cap.samplers);
            ImGui::Text("pending deletions %zu  |  validation errors %u", stats.pendingDeletions,
                        r.device().validationErrorCount());
        }
    }

    void guiView() {
        if (!ImGui::CollapsingHeader("Camera and view", ImGuiTreeNodeFlags_DefaultOpen)) return;
        ImGui::Text("pos %.2f %.2f %.2f  |  speed %.1f m/s", camera_.position.x, camera_.position.y,
                    camera_.position.z, camera_.speed);
        f32 fov = glm::degrees(camera_.fovY);
        if (ImGui::SliderFloat("fov", &fov, 20.f, 110.f, "%.0f deg")) camera_.fovY = glm::radians(fov);
        int dv = static_cast<int>(view_.debugView);
        if (ImGui::Combo("debug view", &dv, kDebugViews, IM_ARRAYSIZE(kDebugViews))) {
            view_.debugView = static_cast<SceneDebugView>(dv);
        }
        ImGui::Checkbox("frustum culling", &view_.frustumCulling);
        ImGui::SameLine();
        ImGui::Checkbox("freeze frustum", &freezeCulling_);
        ImGui::SliderFloat("exposure", &exposure_, 0.05f, 8.f, "%.2f", ImGuiSliderFlags_Logarithmic);
        const char* ops[] = {"clamp", "Reinhard (luminance)", "Reinhard (per channel)"};
        ImGui::Combo("tonemap", &tonemapOp_, ops, 3);

        SceneEnvironment& env = view_.environment;
        ImGui::SeparatorText("Preview lighting (scene lights arrive in M3)");
        bool sunChanged = ImGui::SliderFloat("sun azimuth", &sunAzimuth_, -180.f, 180.f, "%.0f deg");
        sunChanged |= ImGui::SliderFloat("sun elevation", &sunElevation_, 1.f, 90.f, "%.0f deg");
        if (sunChanged) {
            const f32 az = glm::radians(sunAzimuth_);
            const f32 el = glm::radians(sunElevation_);
            env.sunDirection = -glm::vec3(std::cos(el) * std::sin(az), std::sin(el), std::cos(el) * std::cos(az));
        }
        ImGui::SliderFloat("sun intensity", &env.sunIntensity, 0.f, 10.f);
        ImGui::ColorEdit3("sun color", &env.sunColor.x);
        ImGui::SliderFloat("ambient", &env.ambientIntensity, 0.f, 2.f);
        ImGui::ColorEdit3("sky", &env.skyColor.x);
        ImGui::ColorEdit3("ground", &env.groundColor.x);
    }

    void guiScene() {
        if (!ImGui::CollapsingHeader("Scene", ImGuiTreeNodeFlags_DefaultOpen)) return;
        const GpuSceneStats st = scene_->stats();
        ImGui::Text("%u instances (%u draw records), %u meshes, %u materials, %u textures", st.instances,
                    st.drawRecords, st.meshes, st.materials, st.textures);
        ImGui::Text("geometry: %.2f / %.2f M vertices, %.2f / %.2f M indices",
                    static_cast<f64>(st.verticesUsed) / 1e6, static_cast<f64>(st.vertexCapacity) / 1e6,
                    static_cast<f64>(st.indicesUsed) / 1e6, static_cast<f64>(st.indexCapacity) / 1e6);
        ImGui::Text("textures: %.1f MiB", static_cast<f64>(st.textureBytes) / (1024.0 * 1024.0));
        ImGui::Text("GPU culling: %u of %u draws visible", st.totalVisibleDraws, st.drawRecords);
        if (ImGui::TreeNode("per bucket")) {
            for (u32 b = 0; b < GpuScene::kBucketCount; ++b) ImGui::Text("%-16s %u", kBuckets[b], st.visibleDraws[b]);
            ImGui::TreePop();
        }

        ImGui::SeparatorText("Models");
        ImGui::TextDisabled("Drop a .gltf / .glb on the window to load it.");
        for (usize i = 0; i < models_.size(); ++i) {
            ImGui::PushID(static_cast<int>(i));
            const ModelInfo* info = scene_->model(models_[i].handle);
            ImGui::Text("%s: %zu instances, %zu triangles, %zu lights, %zu cameras", models_[i].name.c_str(),
                        info ? info->instances.size() : 0, info ? info->triangles : 0, models_[i].lightCount,
                        models_[i].cameraCount);
            if (ImGui::SmallButton("+ 8x8 grid")) placeGrid(models_[i], 8);
            if (models_[i].camera) {
                ImGui::SameLine();
                if (ImGui::SmallButton("view from its camera")) {
                    camera_.setFromTransform(*models_[i].camera, models_[i].cameraFov);
                }
            }
            ImGui::SameLine();
            if (ImGui::SmallButton("remove")) {
                removeModel(i);
                ImGui::PopID();
                break;
            }
            ImGui::PopID();
        }
        if (!pending_.empty()) ImGui::Text("loading %zu model(s)...", pending_.size());
    }

    void guiMaterials() {
        if (!ImGui::CollapsingHeader("Material editor")) return;
        const std::vector<MaterialHandle> mats = scene_->materials();
        if (mats.empty()) return;
        selectedMaterial_ = std::min(selectedMaterial_, mats.size() - 1);
        const Material* current = scene_->material(mats[selectedMaterial_]);
        if (ImGui::BeginCombo("material", current ? current->name.c_str() : "?")) {
            for (usize i = 0; i < mats.size(); ++i) {
                const Material* m = scene_->material(mats[i]);
                ImGui::PushID(static_cast<int>(i));
                if (m && ImGui::Selectable(m->name.empty() ? "(unnamed)" : m->name.c_str(), i == selectedMaterial_)) {
                    selectedMaterial_ = i;
                }
                ImGui::PopID();
            }
            ImGui::EndCombo();
        }
        if (!current) return;
        Material m = *current;
        bool changed = ImGui::ColorEdit4("base color", &m.baseColorFactor.x);
        changed |= ImGui::SliderFloat("metallic", &m.metallicFactor, 0.f, 1.f);
        changed |= ImGui::SliderFloat("roughness", &m.roughnessFactor, 0.f, 1.f);
        changed |= ImGui::SliderFloat("normal scale", &m.normalScale, 0.f, 2.f);
        changed |= ImGui::SliderFloat("occlusion", &m.occlusionStrength, 0.f, 1.f);
        changed |= ImGui::ColorEdit3("emissive", &m.emissiveFactor.x);
        changed |= ImGui::SliderFloat("emissive strength", &m.emissiveStrength, 0.f, 20.f);
        int alpha = static_cast<int>(m.alphaMode);
        const char* modes[] = {"opaque", "mask", "blend"};
        if (ImGui::Combo("alpha mode", &alpha, modes, 3)) {
            m.alphaMode = static_cast<AlphaMode>(alpha);
            changed = true;
        }
        changed |= ImGui::SliderFloat("alpha cutoff", &m.alphaCutoff, 0.f, 1.f);
        changed |= ImGui::Checkbox("double sided", &m.doubleSided);
        ImGui::SameLine();
        changed |= ImGui::Checkbox("unlit", &m.unlit);
        ImGui::TextDisabled("textures: %s%s%s%s%s", m.baseColorTexture.texture.valid() ? "base " : "",
                            m.metallicRoughnessTexture.texture.valid() ? "mr " : "",
                            m.normalTexture.texture.valid() ? "normal " : "",
                            m.occlusionTexture.texture.valid() ? "occlusion " : "",
                            m.emissiveTexture.texture.valid() ? "emissive" : "");
        if (changed) scene_->updateMaterial(mats[selectedMaterial_], m);
    }

    void guiShaders() {
        if (!ImGui::CollapsingHeader("Shaders and time")) return;
        Renderer& r = *renderer();
        const auto ps = r.pipelines().stats();
        ImGui::Text("%u pipelines, %u modules", ps.pipelines, ps.modules);
        if (PipelineManager::hotReloadSupported()) {
            ImGui::Text("hot reload %s  |  %u reloads, %u failed", r.pipelines().hotReloadEnabled() ? "on" : "off",
                        ps.reloads, ps.failedReloads);
            if (ImGui::Button("Reload all (F5)")) r.pipelines().reloadAll();
            if (!lastReload_.empty()) ImGui::TextWrapped("last: %s", lastReload_.c_str());
        } else {
            ImGui::TextUnformatted("hot reload not compiled in");
        }
        if (ImGui::Checkbox("paused (P)", &paused_)) setTimeScale(paused_ ? 0.0 : 1.0);
        ImGui::Text("simulated %.1f s", simulatedSeconds_);
    }

    // -- Frame capture --------------------------------------------------------------------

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
        std::FILE* file = std::fopen(options_.capturePath.string().c_str(), "wb");
        if (!file) {
            log::error("Cannot write '{}'", options_.capturePath.string());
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
        const GpuSceneStats st = scene_->stats();
        log::info("Captured frame {} to '{}' ({} of {} draws visible)", captureFrame(),
                  options_.capturePath.string(), st.totalVisibleDraws, st.drawRecords);
    }

    void togglePause() {
        paused_ = !paused_;
        setTimeScale(paused_ ? 0.0 : 1.0);
        log::info("Simulation {}", paused_ ? "paused" : "resumed");
    }

    SandboxOptions options_;
    std::unique_ptr<GpuScene> scene_;
    std::vector<LoadedModel> models_;
    std::vector<std::future<Expected<ModelData>>> pending_;
    FlyCamera camera_;
    SceneView view_;
    bool freezeCulling_ = false;
    f32 sunAzimuth_ = 50.f;
    f32 sunElevation_ = 55.f;
    usize selectedMaterial_ = 0;
    u32 selfTestFrame_ = 0;

    Buffer capture_;
    glm::uvec2 captureExtent_{0, 0};
    bool captureRecorded_ = false;

    PipelineHandle tonemapPso_;
    u32 reloadListener_ = 0;
    std::string lastReload_;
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
    SandboxOptions options;
    config.window.title = "iroha sandbox";
#ifdef SANDBOX_SHADER_SOURCE_DIR
    config.renderer.shaderSourceDirs.emplace_back(SANDBOX_SHADER_SOURCE_DIR);
#endif

    auto parseUnsigned = [](std::string_view v, auto& out) { std::from_chars(v.data(), v.data() + v.size(), out); };
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--frames" && i + 1 < argc) {
            parseUnsigned(argv[++i], config.maxFrames);
        } else if (arg == "--model" && i + 1 < argc) {
            options.models.emplace_back(argv[++i]);
        } else if (arg == "--grid" && i + 1 < argc) {
            parseUnsigned(argv[++i], options.grid);
            options.grid = std::clamp(options.grid, 1u, 200u);
        } else if (arg == "--debug-view" && i + 1 < argc) {
            parseUnsigned(argv[++i], options.debugView);
        } else if (arg == "--self-test") {
            options.selfTest = true;
        } else if (arg == "--no-cull") {
            options.culling = false;
        } else if (arg == "--strict") {
            config.failOnValidationErrors = true;
        } else if (arg == "--capture" && i + 1 < argc) {
            options.capturePath = argv[++i];
        } else if (arg == "--no-gui") {
            config.renderer.enableGui = false;
        } else {
            log::warn("Unknown argument '{}'", arg);
        }
    }
#ifdef SANDBOX_ASSET_DIR
    if (options.models.empty()) {
        options.models.emplace_back(std::filesystem::path(SANDBOX_ASSET_DIR) / "test_scene.glb");
    }
#endif

    Sandbox app(config, options);
    return app.run();
}
