#include "iroha/app/application.hpp"

#include "iroha/core/log.hpp"
#include "iroha/version.hpp"
#include "platform/sdl_platform.hpp"

#include <SDL3/SDL_events.h>
#include <SDL3/SDL_video.h>

#include <algorithm>
#include <cmath>

namespace iroha {

Application::Application(ApplicationConfig config) : config_(std::move(config)) {
    if (config_.fixedTimestep <= 0.0) config_.fixedTimestep = 1.0 / 60.0;
    if (config_.maxFixedStepsPerFrame == 0) config_.maxFixedStepsPerFrame = 1;
    time_.fixedDelta = config_.fixedTimestep;
}

Application::~Application() = default;

void Application::requestQuit(int exitCode) {
    quitRequested_ = true;
    exitCode_ = exitCode;
}

void Application::setTimeScale(f64 scale) { time_.timeScale = std::max(0.0, scale); }

void Application::deliver(Event& event) {
    input_.process(event);

    onEvent(event);
    if (!event.handled) events_.dispatch(event);

    if (event.is<WindowMinimizedEvent>()) minimized_ = true;
    if (event.is<WindowRestoredEvent>()) minimized_ = false;
    if (event.is<WindowCloseRequestedEvent>() && !event.handled) requestQuit(0);
}

void Application::pumpEvents() {
    const u32 windowId = SDL_GetWindowID(static_cast<SDL_Window*>(window_->nativeHandle()));
    SDL_Event e;
    while (SDL_PollEvent(&e)) {
        // The debug UI gets first refusal on input.
        const bool captured = renderer_ && renderer_->guiProcessEvent(e);
        auto ev = platform::translate(e, windowId);
        if (!ev) continue;
        if (captured) {
            // Releases still reach Input so that keys and buttons never stick.
            const auto* k = ev->as<KeyEvent>();
            const auto* m = ev->as<MouseButtonEvent>();
            if ((k && !k->pressed) || (m && !m->pressed)) input_.process(*ev);
            continue;
        }
        deliver(*ev);
    }
}

int Application::run() {
    log::info("iroha {} starting", kVersionString);

    if (auto r = platform::initialize(); !r) {
        log::fatal("{}", r.error().message);
        return 1;
    }

    auto window = Window::create(config_.window);
    if (!window) {
        log::fatal("{}", window.error().message);
        platform::shutdown();
        return 1;
    }
    window_ = std::move(*window);
    input_.attach(window_.get());
    minimized_ = window_->isMinimized();

    const auto fb = window_->framebufferSize();
    log::info("Window '{}' created: {}x{} pixels (scale {:.2f})", config_.window.title, fb.x, fb.y,
              window_->displayScale());

    if (config_.enableRenderer) {
        RendererConfig rc = config_.renderer;
        if (rc.device.applicationName == DeviceConfig{}.applicationName) rc.device.applicationName = config_.window.title;
        auto renderer = Renderer::create(rc, *window_);
        if (!renderer) {
            log::fatal("Renderer initialization failed: {}", renderer.error().message);
            window_.reset();
            platform::shutdown();
            return 1;
        }
        renderer_ = std::move(*renderer);
    }

    if (config_.audio.enabled) {
        // A game without sound still runs.
        if (auto audio = Audio::create(config_.audio)) audio_ = std::move(*audio);
        else log::error("Sound is off: {}", audio.error().message);
    }

    bool initialized = onInit();
    if (!initialized) {
        log::error("Application::onInit returned false; shutting down");
        exitCode_ = 1;
    }

    f64 accumulator = 0.0;
    f64 previous = monotonicSeconds();
    const f64 start = previous;

    while (initialized && !quitRequested_) {
        input_.beginFrame();
        pumpEvents();
        if (quitRequested_) break;

        const f64 now = monotonicSeconds();
        const f64 rawDelta = std::min(now - previous, config_.maxFrameDelta);
        previous = now;

        const bool asleep = minimized_ && config_.pauseWhenMinimized;
        if (audio_ && asleep != asleep_) audio_->setSuspended(asleep);
        asleep_ = asleep;
        if (asleep) {
            platform::sleepMilliseconds(16);
            continue;
        }

        time_.unscaledDelta = rawDelta;
        time_.unscaledElapsed = now - start;
        time_.delta = rawDelta * time_.timeScale;
        time_.elapsed += time_.delta;

        // Fixed-step simulation.
        accumulator += time_.delta;
        u32 steps = 0;
        while (accumulator >= config_.fixedTimestep && steps < config_.maxFixedStepsPerFrame) {
            onFixedUpdate(config_.fixedTimestep);
            accumulator -= config_.fixedTimestep;
            ++steps;
        }
        if (steps == config_.maxFixedStepsPerFrame && accumulator >= config_.fixedTimestep) {
            log::debug("Simulation fell behind; dropping {:.1f} ms", accumulator * 1000.0);
            accumulator = std::fmod(accumulator, config_.fixedTimestep);
        }
        time_.fixedStepsThisFrame = steps;
        time_.interpolationAlpha = accumulator / config_.fixedTimestep;

        onUpdate(time_.delta);
        onLateUpdate(time_.delta);

        if (renderer_) {
            if (renderer_->guiEnabled()) {
                renderer_->guiBeginFrame();
                onGui();
                renderer_->guiEndFrame();
            }
            if (renderer_->beginFrame()) {
                FrameContext frame = renderer_->frameContext();
                onRender(frame);
                renderer_->endFrame();
            }
        }

        // Last, so that everything has moved.
        if (audio_) audio_->update(rawDelta);

        ++time_.frameIndex;
        if (config_.maxFrames != 0 && time_.frameIndex >= config_.maxFrames) {
            log::info("Reached maxFrames ({}), quitting", config_.maxFrames);
            requestQuit(exitCode_);
        }
    }

    // Let onShutdown destroy GPU resources without worrying about frames in flight.
    if (renderer_) {
        renderer_->device().waitIdle();
        renderer_->flushScreenshots(); // deliver screenshots of the last frames
    }
    onShutdown();
    audio_.reset();

    if (renderer_ && config_.failOnValidationErrors) {
        const u32 errors = renderer_->device().validationErrorCount();
        if (errors > 0) {
            log::error("{} Vulkan validation error(s) were reported", errors);
            exitCode_ = 3;
        }
    }
    renderer_.reset();
    input_.attach(nullptr);
    window_.reset();
    platform::shutdown();
    log::info("iroha shut down after {} frames (exit code {})", time_.frameIndex, exitCode_);
    return exitCode_;
}

} // namespace iroha
