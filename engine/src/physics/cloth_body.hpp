#pragma once

// A body that moves by its vertices (a posed skin), for cloth to lie on: a tree over its triangles that is refitted to
// every pose, and the closest point to a particle, with its side. Knows nothing of Jolt.

#include "iroha/core/types.hpp"

#include <glm/geometric.hpp>
#include <glm/vec3.hpp>

#include <array>
#include <span>
#include <vector>

namespace iroha {

class ClothBodyData {
public:
    struct Pose {
        std::vector<glm::vec3> at, normals; ///< of each point
        std::vector<glm::vec3> low, high;   ///< of each node
    };
    struct Hit {
        glm::vec3 point{0.f};  ///< the closest point of the surface
        glm::vec3 normal{0.f}; ///< away from the body
        f32 distance = 0.f;    ///< negative inside
        u32 triangle = 0;
        glm::vec3 part{0.f};   ///< of its corners
    };

    /// False if there is no triangle, or an index is out of range.
    bool build(std::span<const glm::vec3> vertices, std::span<const u32> indices);
    /// Where the vertices are now. Where they were becomes `before`.
    void move(std::span<const glm::vec3> vertices);
    /// The poses on the way from before to now, for `closest`. Once per move, before threads ask.
    void prepare();

    [[nodiscard]] usize vertexCount() const { return pointOf_.size(); }
    [[nodiscard]] u32 pointOf(u32 vertex) const { return pointOf_[vertex]; }
    [[nodiscard]] std::array<u32, 3> corners(u32 triangle) const { return triangles_[triangle]; } ///< points
    [[nodiscard]] u64 version() const { return version_; }
    /// How many `poses` there are: more when it moves fast. The last one is now.
    [[nodiscard]] u32 poseCount() const { return static_cast<u32>(poses_.size()); }
    /// Beyond the edge of an open surface there is none.
    /// The closest point within `reach`; `hint`: a triangle to look at first, which makes it fast.
    [[nodiscard]] bool closest(u32 pose, const glm::vec3& p, f32 reach, u32 hint, Hit& out) const;
    /// Now, and before the last move.
    [[nodiscard]] glm::vec3 now(const Hit& h) const { return mix(now_, h); }
    [[nodiscard]] glm::vec3 before(const Hit& h) const { return mix(before_, h); }

private:
    struct Node {
        u32 first = 0; ///< triangle, or the second child (the first one follows the node)
        u32 count = 0; ///< of triangles; 0 = it has children
    };
    [[nodiscard]] glm::vec3 mix(const std::vector<glm::vec3>& at, const Hit& h) const {
        const std::array<u32, 3>& t = triangles_[h.triangle];
        return at[t[0]] * h.part.x + at[t[1]] * h.part.y + at[t[2]] * h.part.z;
    }
    void split(u32 first, u32 count, std::vector<glm::vec3>& centers);
    void fit(Pose& pose) const;

    std::vector<u32> pointOf_; ///< of each vertex: those at one place are one
    std::vector<std::array<u32, 3>> triangles_;
    std::vector<u8> border_;   ///< of each triangle: bit k = nothing else has its edge from corner k to the next
    std::vector<Node> nodes_;
    std::vector<glm::vec3> before_, now_;
    std::vector<Pose> poses_;
    u64 version_ = 1, prepared_ = 0;
};

} // namespace iroha
