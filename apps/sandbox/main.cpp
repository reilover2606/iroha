// iroha sandbox: a small app that exercises the engine hooks.
//
// Controls (M0):
//   Esc      quit
//   F11      toggle fullscreen
//   P        pause / resume simulation time
//
// Command line:
//   --frames N   quit after N frames (smoke tests / CI)

#include <iroha/iroha.hpp>

#include <charconv>
#include <cstring>
#include <string_view>

using namespace iroha;

class Sandbox final : public Application {
public:
    using Application::Application;

protected:
    bool onInit() override {
        // Verify that the build-time Slang pipeline produced SPIR-V we can load.
        const auto spvPath = paths::shaderPath("passes/fullscreen.spv");
        auto spv = paths::readBinaryFile(spvPath);
        if (!spv) {
            log::error("Shader check failed: {}", spv.error().message);
            return false;
        }
        constexpr u32 kSpirvMagic = 0x07230203;
        u32 magic = 0;
        if (spv->size() >= 4) std::memcpy(&magic, spv->data(), 4);
        if (magic != kSpirvMagic) {
            log::error("'{}' is not SPIR-V", spvPath.string());
            return false;
        }
        log::info("Loaded {} ({} bytes of SPIR-V)", spvPath.string(), spv->size());

        // Typed listener hook: runs after onEvent unless that marked the event handled.
        events().on<KeyEvent>([this](const KeyEvent& k) {
            if (!k.pressed || k.repeat) return;
            if (k.key == Key::F11) window().setFullscreen(!window().isFullscreen());
            if (k.key == Key::P) {
                paused_ = !paused_;
                setTimeScale(paused_ ? 0.0 : 1.0);
                log::info("Simulation {}", paused_ ? "paused" : "resumed");
            }
        });
        events().on<FramebufferResizedEvent>([](const FramebufferResizedEvent& r) {
            log::debug("Framebuffer resized to {}x{}", r.width, r.height);
        });
        events().on<FileDropEvent>([](const FileDropEvent& f) {
            log::info("File dropped: {}", f.path);
        });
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
        // Window title doubles as a tiny stats overlay until the debug UI exists.
        fpsAccum_ += time().unscaledDelta;
        ++fpsFrames_;
        if (fpsAccum_ >= 0.5) {
            const f64 fps = static_cast<f64>(fpsFrames_) / fpsAccum_;
            window().setTitle(std::format("iroha sandbox | {:.0f} fps | sim {:.1f} s{}", fps,
                                          simulatedSeconds_, paused_ ? " (paused)" : ""));
            fpsAccum_ = 0.0;
            fpsFrames_ = 0;
        }
    }

    void onShutdown() override {
        log::info("Sandbox ran {:.2f} s of simulation time", simulatedSeconds_);
    }

private:
    f64 simulatedSeconds_ = 0.0;
    f64 fpsAccum_ = 0.0;
    u32 fpsFrames_ = 0;
    bool paused_ = false;
};

int main(int argc, char** argv) {
    ApplicationConfig config;
    config.window.title = "iroha sandbox";

    for (int i = 1; i < argc; ++i) {
        std::string_view arg = argv[i];
        if (arg == "--frames" && i + 1 < argc) {
            std::string_view v = argv[++i];
            std::from_chars(v.data(), v.data() + v.size(), config.maxFrames);
        }
    }

    Sandbox app(config);
    return app.run();
}
