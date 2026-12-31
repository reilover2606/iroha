#pragma once
// Which shadow maps still hold what this frame needs (internal to GpuScene).
//
// Every map (a cascade, a spot map, the six faces of a point light's cube) remembers the
// views it was drawn with. A face is drawn again when its view differs, when a caster that
// it saw or now sees changed (moved, appeared, was posed, got another material), or when it
// sees casters that move by themselves: vegetation in the wind, surfaces displaced by
// textures the application writes. Tests are conservative: a reused face is what drawing
// it again would give.
//
// A face drawn again and again from the same place (a character in a room) is split: the
// casters that rest go to a second map, the base, drawn when one of them changes; each
// frame then copies it and draws only the moving ones over it.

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
        u32 valid = 0;     ///< a bit per face
        u32 stale = 0;     ///< a bit per face: moving casters moved since it was drawn (see `defer`)
        u32 moved = 0;     ///< of the stale ones: by more than plants in the wind
        u32 baseValid = 0; ///< a bit per face: the base holds the resting casters of `views`
        std::array<u32, 6> age{};    ///< frames since the face's view changed
        std::array<u32, 6> streak{}; ///< of which the latest ones that drew it
        WindState wind;
        u64 lastUsed = 0;
        u64 baseLastUsed = 0;
        u64 light = 0; ///< whose map it is (spot and point lights)
    };

    std::vector<Map> cascades, spots, points;

    /// What to draw of a map, a bit per face.
    struct Work {
        u32 whole = 0; ///< every caster, into the map
        u32 base = 0;  ///< the resting casters, into the base
        u32 over = 0;  ///< copy the base, then the moving casters over it
        [[nodiscard]] u32 faces() const { return whole | over; }
    };

    /// The bounds (world space) of a caster that changed: as it was, as it is, or both.
    /// `resting`: it is (or was) one of the base's.
    void casterChanged(const Sphere& bounds, bool resting);
    /// A moving caster counts as resting from now on.
    void casterSettled(const Sphere& bounds);
    /// Every map may be out of date.
    void invalidate();

    /// The casters that never rest, of the current draw table.
    void setAnimated(std::span<const Sphere> vegetation, std::span<const Sphere> displaced);

    /// Forget the faces that saw a changed caster. Call once before update().
    void applyChanges();

    /// Which changes may wait for the map's next turn: none, plants in the wind, or all moving casters.
    enum class Defer : u8 { No, Wind, Moving };

    /// What must be drawn for the map to show `views`; it counts as drawn from then on.
    /// `split`: use the base. `frame`: a counter that rises at least once per rendered frame.
    /// `holds`: the views stay for a while once they changed (so that a base pays off at
    /// once). `defer`: not this map's turn: leave it as it is if only moving casters moved
    /// (`Wind`: if only plants swayed. A character in its own old shadow would flicker).
    [[nodiscard]] Work update(Map& map, std::span<const gpu::View> views, const WindState& wind, u64 frame, bool split,
                              bool holds = false, Defer defer = Defer::No);
    /// The map has no base after all: draw what `work` meant to take from it whole.
    static void dropBase(Map& map, Work& work);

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
    struct Change {
        Sphere bounds;
        bool map, base; ///< what it makes out of date
    };
    void add(const Change& change);
    std::vector<Change> changed_;
    bool allChanged_ = false;     ///< every map
    bool allBaseChanged_ = false; ///< every base
};

} // namespace iroha
