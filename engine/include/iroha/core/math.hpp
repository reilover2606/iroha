#pragma once

/// @file math.hpp
/// @brief Engine math conventions and helpers on top of glm.
///
/// Conventions:
/// - Right-handed world, +Y up, cameras look down -Z (the glTF convention).
/// - Matrices are column-major and multiply column vectors: `clip = proj * view * world`.
/// - Projections use **reverse-Z** (near plane at depth 1, far at 0) and Vulkan clip space
///   (+Y down in NDC, depth 0..1). `perspectiveReverseZ` and `orthographicReverseZ` take
///   care of both, so view matrices stay ordinary `glm::lookAt`-style matrices.

#include "iroha/core/types.hpp"

#include <glm/mat4x4.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

#include <array>
#include <limits>

namespace iroha {

/// @brief Axis-aligned bounding box. Default-constructed boxes are empty (min > max).
struct Aabb {
    glm::vec3 min{std::numeric_limits<f32>::max()};
    glm::vec3 max{std::numeric_limits<f32>::lowest()};

    [[nodiscard]] bool empty() const { return min.x > max.x || min.y > max.y || min.z > max.z; }
    [[nodiscard]] glm::vec3 center() const { return (min + max) * 0.5f; }
    [[nodiscard]] glm::vec3 extent() const { return max - min; }
    void expand(const glm::vec3& p);
    void expand(const Aabb& other);
    /// @brief The box enclosing this box after transforming it by `m`.
    [[nodiscard]] Aabb transformed(const glm::mat4& m) const;
};

/// @brief Bounding sphere: xyz center, w radius.
using Sphere = glm::vec4;
[[nodiscard]] Sphere boundingSphere(const Aabb& box);

/// @brief Infinite reverse-Z perspective projection for Vulkan.
/// @param fovY vertical field of view in radians
/// @param aspect width / height
/// @param zNear distance to the near plane (> 0)
[[nodiscard]] glm::mat4 perspectiveReverseZ(f32 fovY, f32 aspect, f32 zNear);

/// @brief Reverse-Z perspective projection with a far plane.
[[nodiscard]] glm::mat4 perspectiveReverseZ(f32 fovY, f32 aspect, f32 zNear, f32 zFar);

/// @brief Reverse-Z orthographic projection for Vulkan (+Y up in the view volume).
[[nodiscard]] glm::mat4 orthographicReverseZ(f32 left, f32 right, f32 bottom, f32 top, f32 zNear, f32 zFar);

/// @brief Six normalized frustum planes (the four side planes in clip -x, +x, -y, +y order,
/// then near and far) as
/// (normal, distance) with normals pointing inwards: a point p is inside when
/// `dot(plane.xyz, p) + plane.w >= 0` for all planes. Extracted from a world-to-clip
/// matrix built with the projections above. Degenerate planes (the far plane of an
/// infinite projection) become (0, 0, 0, 1), which never rejects anything.
[[nodiscard]] std::array<glm::vec4, 6> frustumPlanes(const glm::mat4& viewProj);

/// @brief True if the sphere is at least partly inside the planes.
[[nodiscard]] bool sphereInFrustum(const std::array<glm::vec4, 6>& planes, const Sphere& sphere);

/// @brief Largest scale factor of the upper 3x3 of `m` (for transforming radii).
[[nodiscard]] f32 maxScale(const glm::mat4& m);

// -- Photometric exposure ---------------------------------------------------------------
// Physical camera model (as in Frostbite / Filament): EV100 is the exposure value at
// ISO 100; the exposure factor maps scene luminance (cd/m²) to a display value where
// 1 is the sensor's saturation point.

/// @brief EV100 of a camera: log2(N² / t * 100 / S) for f-stop N, shutter time t (s), ISO S.
[[nodiscard]] f32 ev100FromCamera(f32 aperture, f32 shutterSeconds, f32 iso);
/// @brief EV100 that exposes an average scene luminance (cd/m²) as middle grey
/// (reflected-light meter calibration K = 12.5).
[[nodiscard]] f32 ev100FromLuminance(f32 averageLuminance);
/// @brief Exposure factor 1 / (1.2 * 2^EV100) (saturation-based sensitivity).
[[nodiscard]] f32 exposureFromEv100(f32 ev100);

} // namespace iroha
