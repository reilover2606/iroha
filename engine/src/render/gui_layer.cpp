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
void checkVk(VkResult r) {
    if (r != VK_SUCCESS) log::error("Dear ImGui Vulkan backend: {}", toString(r));
}
} // namespace

Expected<std::unique_ptr<GuiLayer>> GuiLayer::create(Device& device, Window& window, VkFormat colorFormat,
                                                     u32 imageCount) {
    std::unique_ptr<GuiLayer> gui(new GuiLayer());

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
    info.DescriptorPoolSize = 64; // backend-owned pool for ImGui textures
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

void GuiLayer::record(VkCommandBuffer cmd) {
    if (!hasDrawData()) return;
    ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), cmd);
}

} // namespace iroha
