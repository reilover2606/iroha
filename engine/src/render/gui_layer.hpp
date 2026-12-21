#pragma once

// Engine-internal Dear ImGui integration (SDL3 platform backend + Vulkan renderer backend).

#include "iroha/core/expected.hpp"
#include "iroha/render/vulkan.hpp"

#include <memory>
#include <unordered_set>
#include <vector>

union SDL_Event;

namespace iroha {

class Device;
class Window;

class GuiLayer {
public:
    static Expected<std::unique_ptr<GuiLayer>> create(Device& device, Window& window, VkFormat colorFormat,
                                                      u32 imageCount, u32 maxTextures);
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

    /// Register an image view for ImGui::Image (an ImTextureID). Refused when
    /// `maxTextures` are registered (removals count until the GPU is done with them) or
    /// the descriptor set cannot be allocated.
    Expected<u64> addTexture(VkImageView view, VkImageLayout layout);
    /// Free once the frame now being recorded is done on the GPU. False if unknown.
    bool removeTexture(u64 id);
    /// Free removed textures whose last frame (timeline value) has completed.
    void collect(u64 completedFrameValue);
    [[nodiscard]] u32 textureCount() const { return static_cast<u32>(textures_.size() + removed_.size()); }
    [[nodiscard]] u32 maxTextures() const { return maxTextures_; }

private:
    GuiLayer() = default;
    Device* device_ = nullptr;
    u32 maxTextures_ = 0;
    std::unordered_set<u64> textures_;
    struct Removed {
        VkDescriptorSet set;
        u64 frameValue;
    };
    std::vector<Removed> removed_;
    VkFormat colorFormat_ = VK_FORMAT_UNDEFINED;
    bool frameOpen_ = false;
    bool rendered_ = false;
};

} // namespace iroha
