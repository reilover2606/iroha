#pragma once

// Engine-internal Dear ImGui integration (SDL3 platform backend + Vulkan renderer backend).

#include "iroha/core/expected.hpp"
#include "iroha/render/vulkan.hpp"

#include <memory>

union SDL_Event;

namespace iroha {

class Device;
class Window;

class GuiLayer {
public:
    static Expected<std::unique_ptr<GuiLayer>> create(Device& device, Window& window, VkFormat colorFormat,
                                                      u32 imageCount);
    ~GuiLayer();
    GuiLayer(const GuiLayer&) = delete;
    GuiLayer& operator=(const GuiLayer&) = delete;

    /// Feed a raw SDL event. Returns true if ImGui wants to consume it (the cursor is
    /// over a window, or a text field has focus).
    bool processEvent(const SDL_Event& event);
    void beginFrame();
    void endFrame();
    /// Record the frame's draw data. Call inside a rendering scope on the backbuffer.
    void record(VkCommandBuffer cmd);
    [[nodiscard]] bool hasDrawData() const;

private:
    GuiLayer() = default;
    VkFormat colorFormat_ = VK_FORMAT_UNDEFINED;
    bool frameOpen_ = false;
    bool rendered_ = false;
};

} // namespace iroha
