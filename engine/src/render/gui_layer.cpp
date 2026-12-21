#include "gui_layer.hpp"

#include "iroha/core/log.hpp"
#include "iroha/platform/window.hpp"
#include "iroha/render/device.hpp"

#include <SDL3/SDL.h>
#include <imgui.h>
#include <imgui_impl_sdl3.h>
#include <imgui_impl_vulkan.h>

namespace iroha {

namespace {
// The backend reports results only through this callback; addTexture reads the last one.
VkResult gLastResult = VK_SUCCESS;
bool gQuiet = false;
void checkVk(VkResult r) {
    gLastResult = r;
    if (r != VK_SUCCESS && !gQuiet) log::error("Dear ImGui Vulkan backend: {}", toString(r));
}
// Sampled-image descriptors kept for ImGui's own font atlas textures, beyond maxTextures.
// VkDescriptorSet is a pointer or a 64-bit integer depending on the platform (as ImGui casts it).
u64 toId(VkDescriptorSet set) { return (u64)set; }
VkDescriptorSet toSet(u64 id) { return (VkDescriptorSet)id; }
constexpr u32 kAtlasDescriptors = 2 * IMGUI_IMPL_VULKAN_MINIMUM_SAMPLED_IMAGE_POOL_SIZE;
} // namespace

Expected<std::unique_ptr<GuiLayer>> GuiLayer::create(Device& device, Window& window, VkFormat colorFormat,
                                                     u32 imageCount, u32 maxTextures) {
    std::unique_ptr<GuiLayer> gui(new GuiLayer());
    gui->device_ = &device;
    gui->maxTextures_ = maxTextures;

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    io.IniFilename = "iroha_imgui.ini";

    ImGui::StyleColorsDark();
    const f32 scale = window.displayScale();
    if (scale > 1.f) {
        ImGui::GetStyle().ScaleAllSizes(scale);
        io.FontGlobalScale = scale;
    }

    if (!ImGui_ImplSDL3_InitForVulkan(static_cast<SDL_Window*>(window.nativeHandle()))) {
        ImGui::DestroyContext();
        return makeError(ErrorCode::PlatformError, "ImGui_ImplSDL3_InitForVulkan failed");
    }

    ImGui_ImplVulkan_InitInfo info{};
    info.ApiVersion = VK_API_VERSION_1_3;
    info.Instance = device.instance();
    info.PhysicalDevice = device.physicalDevice();
    info.Device = device.handle();
    info.QueueFamily = device.graphicsQueueFamily();
    info.Queue = device.graphicsQueue();
    // Backend-owned pool: application textures (addTexture) plus ImGui's font atlases.
    info.DescriptorPoolSize = maxTextures + kAtlasDescriptors;
    info.MinImageCount = 2;
    // The backend rotates per-frame vertex buffers by ImageCount; it must exceed the
    // number of frames in flight.
    info.ImageCount = std::max(imageCount, 3u);
    info.UseDynamicRendering = true;
    info.PipelineInfoMain.PipelineRenderingCreateInfo = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    info.PipelineInfoMain.PipelineRenderingCreateInfo.colorAttachmentCount = 1;
    gui->colorFormat_ = colorFormat;
    info.PipelineInfoMain.PipelineRenderingCreateInfo.pColorAttachmentFormats = &gui->colorFormat_;
    info.CheckVkResultFn = &checkVk;

    if (!ImGui_ImplVulkan_Init(&info)) {
        ImGui_ImplSDL3_Shutdown();
        ImGui::DestroyContext();
        return makeError(ErrorCode::VulkanError, "ImGui_ImplVulkan_Init failed");
    }
    return gui;
}

GuiLayer::~GuiLayer() {
    if (frameOpen_) ImGui::EndFrame();
    // The GPU is idle (Renderer waits); the pool and its sets go with the backend.
    for (const Removed& r : removed_) ImGui_ImplVulkan_RemoveTexture(r.set);
    for (u64 id : textures_) ImGui_ImplVulkan_RemoveTexture(toSet(id));
    ImGui_ImplVulkan_Shutdown();
    ImGui_ImplSDL3_Shutdown();
    ImGui::DestroyContext();
}

bool GuiLayer::processEvent(const SDL_Event& e) {
    ImGui_ImplSDL3_ProcessEvent(&e);
    const ImGuiIO& io = ImGui::GetIO();
    switch (e.type) {
    case SDL_EVENT_MOUSE_MOTION:
    case SDL_EVENT_MOUSE_BUTTON_DOWN:
    case SDL_EVENT_MOUSE_BUTTON_UP:
    case SDL_EVENT_MOUSE_WHEEL:
        return io.WantCaptureMouse;
    case SDL_EVENT_KEY_DOWN:
    case SDL_EVENT_KEY_UP:
    case SDL_EVENT_TEXT_INPUT:
        return io.WantCaptureKeyboard;
    default:
        return false;
    }
}

void GuiLayer::beginFrame() {
    if (frameOpen_) return;
    ImGui_ImplVulkan_NewFrame();
    ImGui_ImplSDL3_NewFrame();
    ImGui::NewFrame();
    frameOpen_ = true;
    rendered_ = false;
}

void GuiLayer::endFrame() {
    if (!frameOpen_) return;
    ImGui::Render();
    frameOpen_ = false;
    rendered_ = true;
}

bool GuiLayer::hasDrawData() const {
    const ImDrawData* dd = ImGui::GetDrawData();
    return rendered_ && dd && dd->Valid;
}

Expected<u64> GuiLayer::addTexture(VkImageView view, VkImageLayout layout) {
    if (view == VK_NULL_HANDLE) return makeError(ErrorCode::InvalidArgument, "GUI texture: no image view");
    if (textureCount() >= maxTextures_) {
        return makeError(ErrorCode::OutOfMemory,
                         "GUI texture: all {} slots are in use ({} removed, waiting for the GPU); raise "
                         "RendererConfig::guiMaxTextures or remove textures",
                         maxTextures_, removed_.size());
    }
    gLastResult = VK_SUCCESS;
    gQuiet = true;
    const VkDescriptorSet set = ImGui_ImplVulkan_AddTexture(view, layout);
    gQuiet = false;
    if (gLastResult != VK_SUCCESS || set == VK_NULL_HANDLE) {
        return makeError(ErrorCode::VulkanError, "GUI texture: descriptor set allocation failed ({})",
                         toString(gLastResult));
    }
    const u64 id = toId(set);
    textures_.insert(id);
    return id;
}

bool GuiLayer::removeTexture(u64 id) {
    if (textures_.erase(id) == 0) return false;
    removed_.push_back({toSet(id), device_->currentFrameValue()});
    return true;
}

void GuiLayer::collect(u64 completedFrameValue) {
    std::erase_if(removed_, [&](const Removed& r) {
        if (r.frameValue > completedFrameValue) return false;
        ImGui_ImplVulkan_RemoveTexture(r.set);
        return true;
    });
}

void GuiLayer::record(VkCommandBuffer cmd) {
    if (!hasDrawData()) return;
    ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), cmd);
}

} // namespace iroha
