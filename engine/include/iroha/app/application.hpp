#pragma once

/// @file application.hpp
/// @brief The Application base class: owns the main loop and exposes the engine hooks.
///
/// Derive from Application, override the hooks you need, and call run():
///
/// @code
/// class Game : public iroha::Application {
/// public:
///     using Application::Application;
/// protected:
///     bool onInit() override { ...; return true; }
///     void onFixedUpdate(iroha::f64 dt) override { physics.step(dt); }
///     void onUpdate(iroha::f64 dt) override { camera.update(input(), dt); }
/// };
///
/// int main() {
///     iroha::ApplicationConfig cfg;
///     cfg.window.title = "My Game";
///     return Game(cfg).run();
/// }
/// @endcode
///
/// Frame order (see docs/hooks.md for the full contract):
///   poll events -> onEvent / listeners -> onFixedUpdate x N -> onUpdate -> onLateUpdate
///   -> onGui -> onRender(FrameContext&) -> submit + present -> sound update

#include "iroha/audio/audio.hpp"
#include "iroha/core/time.hpp"
#include "iroha/core/types.hpp"
#include "iroha/platform/event.hpp"
#include "iroha/platform/input.hpp"
#include "iroha/platform/window.hpp"
#include "iroha/render/renderer.hpp"

#include <memory>

namespace iroha {

struct ApplicationConfig {
    WindowDesc window;

    /// Simulation step for onFixedUpdate, in seconds.
    f64 fixedTimestep = 1.0 / 60.0;
    /// Upper bound of fixed steps per frame. When the simulation falls further behind,
    /// the remaining time is dropped instead of spiralling.
    u32 maxFixedStepsPerFrame = 8;
    /// Frame deltas are clamped to this (seconds), e.g. after a breakpoint or a drag.
    f64 maxFrameDelta = 0.25;
    /// Stop after this many frames (0 = run until quit). Useful for smoke tests and CI.
    u64 maxFrames = 0;
    /// Skip update and render while the window is minimized.
    bool pauseWhenMinimized = true;

    /// Create the Vulkan renderer. Without it, onGui/onRender are never called.
    bool enableRenderer = true;
    RendererConfig renderer;
    /// Sound. A machine without a sound device plays silently.
    AudioConfig audio;
    /// Make run() return 3 if the validation layer reported any error (for CI).
    bool failOnValidationErrors = false;
};

class Application {
public:
    explicit Application(ApplicationConfig config = {});
    virtual ~Application();

    Application(const Application&) = delete;
    Application& operator=(const Application&) = delete;

    /// @brief Initialize the platform, create the window, run the main loop until quit.
    /// @return process exit code (0 on success, the code given to requestQuit, or 1 on init failure)
    int run();

    /// @brief Ask the main loop to stop after the current frame.
    void requestQuit(int exitCode = 0);
    [[nodiscard]] bool isQuitRequested() const { return quitRequested_; }

    [[nodiscard]] Window& window() { return *window_; }
    /// @brief The renderer, or nullptr when ApplicationConfig::enableRenderer is false.
    [[nodiscard]] Renderer* renderer() { return renderer_.get(); }
    /// @brief Sound, or nullptr when AudioConfig::enabled is false (or the mixer could not start).
    /// Valid from onInit to onShutdown.
    [[nodiscard]] Audio* audio() { return audio_.get(); }
    [[nodiscard]] Input& input() { return input_; }
    [[nodiscard]] EventBus& events() { return events_; }
    [[nodiscard]] const FrameTime& time() const { return time_; }
    [[nodiscard]] const ApplicationConfig& config() const { return config_; }

    /// @brief Scale simulation time (0 pauses fixed updates and scaled deltas).
    void setTimeScale(f64 scale);

protected:
    /// @brief Called once after the window exists. Return false to abort run() with exit code 1.
    virtual bool onInit() { return true; }
    /// @brief Called once after the loop ends (also after a failed onInit).
    virtual void onShutdown() {}
    /// @brief Called for every platform event before EventBus listeners.
    virtual void onEvent(Event& /*event*/) {}
    /// @brief Fixed-rate simulation step; called 0..maxFixedStepsPerFrame times per frame.
    virtual void onFixedUpdate(f64 /*dt*/) {}
    /// @brief Once per frame, with the scaled frame delta.
    virtual void onUpdate(f64 /*dt*/) {}
    /// @brief Once per frame after onUpdate (e.g. camera follow after objects moved).
    virtual void onLateUpdate(f64 /*dt*/) {}
    /// @brief Once per frame, between ImGui::NewFrame and ImGui::Render: build debug UI
    /// with the Dear ImGui API (#include <imgui.h>). Called only when the renderer has
    /// the debug UI enabled.
    virtual void onGui() {}
    /// @brief Once per frame after the updates: add passes to `frame.graph`. Anything
    /// written to `frame.backbuffer` is presented. If nothing writes it, it is cleared.
    /// Skipped on frames where no swapchain image could be acquired (e.g. while resizing).
    virtual void onRender(FrameContext& /*frame*/) {}

private:
    void pumpEvents();
    void deliver(Event& event);

    ApplicationConfig config_;
    std::unique_ptr<Window> window_;
    std::unique_ptr<Renderer> renderer_;
    std::unique_ptr<Audio> audio_;
    Input input_;
    EventBus events_;
    FrameTime time_;
    bool quitRequested_ = false;
    int exitCode_ = 0;
    bool minimized_ = false;
    bool asleep_ = false; // minimized and paused, sound too
};

} // namespace iroha
