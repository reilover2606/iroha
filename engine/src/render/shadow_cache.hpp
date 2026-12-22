#pragma once
// Which shadow maps still hold what this frame needs (internal to GpuScene).
//
// Every map (a cascade, a spot map, the six faces of a point light's cube) remembers the
// views it was drawn with. A face is drawn again when its view differs, when a caster that
// it saw or now sees changed (moved, appeared, was posed, got another material), or when it
// sees casters that move by themselves: vegetation in the wind, surfaces displaced by
// textures the application writes. Tests are conservative: a reused face is what drawing
// it again would give.

#include "iroha/render/vulkan.hpp"

#include "gpu_scene_types.hpp"

#include "iroha/core/math.hpp"
#include "iroha/core/types.hpp"

#include <array>
#include <span>
#include <vector>

namespace iroha {

class ShadowCache {
public:
    /// All that moves vegetation, apart from its materials. All zero in still air.
    struct WindState {
        glm::vec4 wind{0.f}; ///< SceneGlobals::wind
        glm::vec4 eye{0.f};  ///< xyz where the detail fades around, w its distance
        f32 gustSize = 0.f;
        f32 turbulence = 0.f;
        f32 time = 0.f;
        bool operator==(const WindState&) const = default;
    };

    struct Map {
        std::array<gpu::View, 6> views{};
        u32 valid = 0; ///< a bit per face
        WindState wind;
        u64 lastUsed = 0;
        u64 light = 0; ///< whose map it is (spot and point lights)
    };

    std::vector<Map> cascades, spots, points;

    /// The bounds (world space) of a caster that changed: as it was, as it is, or both.
    void casterChanged(const Sphere& bounds);
    /// Every map may be out of date.
    void invalidate();

    /// The casters that never rest, of the current draw table.
    void setAnimated(std::span<const Sphere> vegetation, std::span<const Sphere> displaced);

    /// Forget the faces that saw a changed caster. Call once before update().
    void applyChanges();

    /// Which of the map's faces (bits) must be drawn for `views`; they count as drawn from
    /// then on. `frame`: a counter that rises at least once per rendered frame.
    [[nodiscard]] u32 update(Map& map, std::span<const gpu::View> views, const WindState& wind, u64 frame);

    /// Give each light one of `capacity` maps: the one it had, else an unused one, else the
    /// one unused for longest. `lights` holds at most `capacity` keys, none of them 0.
    [[nodiscard]] static std::vector<u32> assign(std::vector<Map>& maps, std::span<const u64> lights, u32 capacity);

private:
    /// Nearby casters, tested as one.
    struct Cell {
        glm::vec3 center{0.f};
        glm::vec3 half{0.f};
        f32 largest = 0.f; ///< radius of its largest caster
    };
    static std::vector<Cell> gather(std::span<const Sphere> casters);
    static bool sees(const gpu::View& view, const Cell& cell);

    std::vector<Cell> vegetation_, displaced_;
    std::vector<Sphere> changed_;
    bool allChanged_ = false;
};

} // namespace iroha
