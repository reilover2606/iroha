#include "iroha/core/math.hpp"

#include <glm/geometric.hpp>

#include <algorithm>
#include <cmath>

namespace iroha {

void Aabb::expand(const glm::vec3& p) {
    min = glm::min(min, p);
    max = glm::max(max, p);
}

void Aabb::expand(const Aabb& other) {
    if (other.empty()) return;
    expand(other.min);
    expand(other.max);
}

Aabb Aabb::transformed(const glm::mat4& m) const {
    if (empty()) return {};
    // Arvo's method: transform the center and accumulate the absolute axis extents.
    const glm::vec3 c = center();
    const glm::vec3 e = extent() * 0.5f;
    const glm::vec3 wc = glm::vec3(m * glm::vec4(c, 1.f));
    glm::vec3 we(0.f);
    for (int axis = 0; axis < 3; ++axis) we += glm::abs(glm::vec3(m[axis])) * e[axis];
    return {wc - we, wc + we};
}

Sphere boundingSphere(const Aabb& box) {
    if (box.empty()) return Sphere(0.f);
    return Sphere(box.center(), glm::length(box.extent()) * 0.5f);
}

glm::mat4 perspectiveReverseZ(f32 fovY, f32 aspect, f32 zNear) {
    const f32 f = 1.f / std::tan(fovY * 0.5f);
    glm::mat4 m(0.f);
    m[0][0] = f / aspect;
    m[1][1] = -f;    // Vulkan NDC has +Y down
    m[2][3] = -1.f;  // w = -z_view
    m[3][2] = zNear; // z_ndc = near / -z_view: 1 at the near plane, 0 at infinity
    return m;
}

glm::mat4 perspectiveReverseZ(f32 fovY, f32 aspect, f32 zNear, f32 zFar) {
    const f32 f = 1.f / std::tan(fovY * 0.5f);
    glm::mat4 m(0.f);
    m[0][0] = f / aspect;
    m[1][1] = -f;
    m[2][2] = zNear / (zFar - zNear);
    m[2][3] = -1.f;
    m[3][2] = zNear * zFar / (zFar - zNear);
    return m;
}

glm::mat4 orthographicReverseZ(f32 left, f32 right, f32 bottom, f32 top, f32 zNear, f32 zFar) {
    glm::mat4 m(1.f);
    m[0][0] = 2.f / (right - left);
    m[1][1] = -2.f / (top - bottom);
    m[2][2] = 1.f / (zFar - zNear);
    m[3][0] = -(right + left) / (right - left);
    m[3][1] = (top + bottom) / (top - bottom);
    m[3][2] = zFar / (zFar - zNear);
    return m;
}

std::array<glm::vec4, 6> frustumPlanes(const glm::mat4& vp) {
    auto row = [&](int r) { return glm::vec4(vp[0][r], vp[1][r], vp[2][r], vp[3][r]); };
    const glm::vec4 r0 = row(0), r1 = row(1), r2 = row(2), r3 = row(3);
    // Vulkan clip volume: -w <= x,y <= w and 0 <= z <= w. With reverse-Z, z = w is the
    // near plane and z = 0 the far plane.
    std::array<glm::vec4, 6> planes{r3 + r0, r3 - r0, r3 + r1, r3 - r1, r3 - r2, r2};
    for (auto& p : planes) {
        const f32 len = glm::length(glm::vec3(p));
        p = len > 1e-6f ? p / len : glm::vec4(0.f, 0.f, 0.f, 1.f);
    }
    return planes;
}

bool sphereInFrustum(const std::array<glm::vec4, 6>& planes, const Sphere& s) {
    for (const auto& p : planes) {
        if (glm::dot(glm::vec3(p), glm::vec3(s)) + p.w < -s.w) return false;
    }
    return true;
}

f32 maxScale(const glm::mat4& m) {
    return std::sqrt(std::max({glm::dot(glm::vec3(m[0]), glm::vec3(m[0])), glm::dot(glm::vec3(m[1]), glm::vec3(m[1])),
                               glm::dot(glm::vec3(m[2]), glm::vec3(m[2]))}));
}

f32 ev100FromCamera(f32 aperture, f32 shutterSeconds, f32 iso) {
    const f32 n = std::max(aperture, 1e-3f);
    const f32 t = std::max(shutterSeconds, 1e-6f);
    const f32 sensitivity = std::max(iso, 1e-3f);
    return std::log2(n * n / t * 100.f / sensitivity);
}

f32 ev100FromLuminance(f32 averageLuminance) {
    return std::log2(std::max(averageLuminance, 1e-6f) * 100.f / 12.5f);
}

f32 exposureFromEv100(f32 ev100) { return 1.f / (1.2f * std::exp2(ev100)); }

} // namespace iroha
