#pragma once

// A free-flying debug camera for the sandbox. (Engine cameras arrive in M3.)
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
    float fovY = glm::radians(60.f);
    float zNear = 0.05f;
    float speed = 4.f;  // m/s

    [[nodiscard]] glm::vec3 forward() const {
        return {-std::sin(yaw) * std::cos(pitch), std::sin(pitch), -std::cos(yaw) * std::cos(pitch)};
    }
    [[nodiscard]] glm::vec3 right() const { return glm::normalize(glm::cross(forward(), glm::vec3(0, 1, 0))); }
    [[nodiscard]] glm::mat4 view() const { return glm::lookAt(position, position + forward(), glm::vec3(0, 1, 0)); }
    [[nodiscard]] glm::mat4 projection(float aspect) const { return iroha::perspectiveReverseZ(fovY, aspect, zNear); }

    void lookAt(const glm::vec3& target) {
        const glm::vec3 d = glm::normalize(target - position);
        pitch = std::asin(std::clamp(d.y, -1.f, 1.f));
        yaw = std::atan2(-d.x, -d.z);
    }

    /// Take the pose of a node transform (glTF cameras look down their local -Z).
    void setFromTransform(const glm::mat4& world, float yfov) {
        position = glm::vec3(world[3]);
        lookAt(position - glm::normalize(glm::vec3(world[2])));
        fovY = yfov;
    }

    /// Place the camera so that `box` fills most of the view.
    void frame(const iroha::Aabb& box) {
        if (box.empty()) return;
        const float radius = glm::length(box.extent()) * 0.5f;
        const float distance = radius / std::sin(fovY * 0.5f) * 0.9f;
        position = box.center() + glm::normalize(glm::vec3(0.f, 0.45f, 1.f)) * distance;
        lookAt(box.center());
        speed = std::max(1.f, radius * 0.75f);
    }

    /// @return true while the camera owns the mouse
    bool update(iroha::Input& input, float dt) {
        using iroha::Key;
        const bool looking = input.isMouseDown(iroha::MouseButton::Right);
        if (looking != input.relativeMouseMode()) input.setRelativeMouseMode(looking);
        if (looking) {
            const glm::vec2 d = input.mouseDelta() * 0.0025f;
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
        }
        return looking;
    }
};
