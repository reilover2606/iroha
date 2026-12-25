from conan import ConanFile
from conan.tools.cmake import CMakeToolchain, CMakeDeps, cmake_layout


class IrohaConan(ConanFile):
    """Third-party dependencies of the iroha engine.

    Slang is not on ConanCenter; it is resolved by cmake/IrohaSlang.cmake instead.
    """

    name = "iroha"
    settings = "os", "compiler", "build_type", "arch"
    # iroha::lua, the engine's functions for Lua scripts (see IROHA_LUA in docs/building.md).
    options = {"with_lua": [True, False]}
    default_options = {"with_lua": True}

    def requirements(self):
        # Vulkan stack. Versions are kept in lock-step on the same SDK release.
        self.requires("vulkan-headers/1.4.350.0", override=True)
        self.requires("volk/1.4.350.0")
        self.requires("vk-bootstrap/1.4.350")
        self.requires("vulkan-memory-allocator/3.3.0")

        # Platform / math / scene / UI.
        self.requires("sdl/3.4.16")
        self.requires("glm/1.0.3")
        self.requires("entt/3.16.0")
        self.requires("imgui/1.93.1")
        self.requires("tl-expected/1.2.0")
        self.requires("fastgltf/1.0.1")
        # fastgltf's JSON parser, also used directly for glTF extras (morph target names);
        # the version fastgltf requires.
        self.requires("simdjson/5.1.1")
        self.requires("stb/cci.20240531")
        # Sound devices, decoding, mixing.
        self.requires("miniaudio/0.11.26")
        # Rigid bodies and collisions. Built for CPUs with AVX2.
        self.requires("joltphysics/5.6.0")
        if self.options.with_lua:
            self.requires("lua/5.4.8")
        # Splits meshes into clusters (cluster culling).
        self.requires("meshoptimizer/1.3")
        # KTX2 textures and the Basis Universal transcoder.
        self.requires("ktx/4.4.2")

    def configure(self):
        # SDL is used for windowing, input and the Vulkan surface only.
        self.options["sdl"].shared = False
        if self.settings.os == "Linux":
            # Audio is out of scope for now; dropping the Linux audio backends
            # removes a large chunk of the dependency graph.
            self.options["sdl"].pulseaudio = False
            self.options["sdl"].alsa = False
            self.options["sdl"].sndio = False
            self.options["sdl"].opengles = False
        if self.settings.os == "Windows":
            # The engine links only libktx. The ktx command-line tools (used offline by
            # tools/assets/make_test_scene.py) refuse to build above C++17, and ConanCenter
            # has no prebuilt Windows binary with them for every MSVC version, so build
            # the library alone there. Linux keeps the defaults, which have prebuilt binaries.
            self.options["ktx"].tools = False

    def layout(self):
        cmake_layout(self)

    def generate(self):
        deps = CMakeDeps(self)
        deps.generate()
        tc = CMakeToolchain(self)
        tc.generate()
