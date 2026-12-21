#pragma once

// Free-fly controls for the sandbox. The controller holds a pose (position, yaw, pitch)
// and the sandbox writes it to the active camera entity with Scene::setWorldMatrix.
//
//   hold right mouse   look around (relative mouse mode)
//   W A S D            move, Q / E down / up, Shift x4 speed
//   mouse wheel        change speed

#include <iroha/iroha.hpp>

#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cmath>

class FlyCamera {
public:
    glm::vec3 position{0.f, 2.f, 8.f};
    float yaw = 0.f;    // radians, 0 looks down -Z
    float pitch = -0.2f;
    float speed = 4.f;  // m/s

    [[nodiscard]] glm::vec3 forward() const {
        return {-std::sin(yaw) * std::cos(pitch), std::sin(pitch), -std::cos(yaw) * std::cos(pitch)};
    }
    [[nodiscard]] glm::vec3 right() const { return glm::normalize(glm::cross(forward(), glm::vec3(0, 1, 0))); }
    // The orientation is built from the direction alone: lookAt(position, position +
    // forward) would round the direction far from the world origin (by about a
    // milliradian at 300 km).
    [[nodiscard]] glm::mat4 view() const {
        glm::mat4 v = glm::lookAt(glm::vec3(0.f), forward(), glm::vec3(0, 1, 0));
        v[3] = glm::vec4(-(glm::mat3(v) * position), 1.f);
        return v;
    }
    /// Camera-to-world matrix (looking down its local -Z).
    [[nodiscard]] glm::mat4 worldMatrix() const {
        glm::mat4 w(glm::transpose(glm::mat3(glm::lookAt(glm::vec3(0.f), forward(), glm::vec3(0, 1, 0)))));
        w[3] = glm::vec4(position, 1.f);
        return w;
    }

    void lookAt(const glm::vec3& target) { lookAlong(target - position); }
    void lookAlong(const glm::vec3& direction) {
        const glm::vec3 d = glm::normalize(direction);
        pitch = std::asin(std::clamp(d.y, -1.f, 1.f));
        yaw = std::atan2(-d.x, -d.z);
    }

    /// Take the pose of a camera-to-world matrix (cameras look down their local -Z).
    void setFromTransform(const glm::mat4& world) {
        position = glm::vec3(world[3]);
        const glm::vec3 z(world[2]);
        if (glm::dot(z, z) > 1e-12f) lookAlong(-z);
    }

    /// Place the camera so that `box` fills most of a view with vertical FOV `fovY`.
    void frame(const iroha::Aabb& box, float fovY) {
        if (box.empty()) return;
        const float radius = glm::length(box.extent()) * 0.5f;
        const float distance = radius / std::sin(fovY * 0.5f) * 0.9f;
        position = box.center() + glm::normalize(glm::vec3(0.f, 0.45f, 1.f)) * distance;
        lookAt(box.center());
        speed = std::max(1.f, radius * 0.75f);
    }

    /// @return true if the pose changed
    bool update(iroha::Input& input, float dt) {
        using iroha::Key;
        bool changed = false;
        const bool looking = input.isMouseDown(iroha::MouseButton::Right);
        if (looking != input.relativeMouseMode()) input.setRelativeMouseMode(looking);
        if (looking) {
            const glm::vec2 d = input.mouseDelta() * 0.0025f;
            if (d.x != 0.f || d.y != 0.f) changed = true;
            yaw -= d.x;
            pitch = std::clamp(pitch - d.y, -1.55f, 1.55f);
        }
        if (input.wheelDelta().y != 0.f) speed = std::clamp(speed * std::pow(1.2f, input.wheelDelta().y), 0.1f, 500.f);

        glm::vec3 move(0.f);
        if (input.isKeyDown(Key::W)) move += forward();
        if (input.isKeyDown(Key::S)) move -= forward();
        if (input.isKeyDown(Key::D)) move += right();
        if (input.isKeyDown(Key::A)) move -= right();
        if (input.isKeyDown(Key::E)) move.y += 1.f;
        if (input.isKeyDown(Key::Q)) move.y -= 1.f;
        if (glm::dot(move, move) > 0.f) {
            const float boost = input.isKeyDown(Key::LeftShift) ? 4.f : 1.f;
            position += glm::normalize(move) * speed * boost * dt;
            changed = true;
        }
        return changed;
    }
};
