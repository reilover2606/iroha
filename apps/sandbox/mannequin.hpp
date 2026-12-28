#pragma once

#include <iroha/iroha.hpp>

#include <array>
#include <vector>

namespace sandbox {

/// A person made of code, 1.75 m tall, facing -Z, feet at the origin: a skeleton, a smooth skin around it, and clothes. For
/// the clothing test and the demo.
struct Mannequin {
    enum Joint : iroha::u32 { Hips, Spine, Chest, Neck, Head, ArmL, ForearmL, HandL, ArmR, ForearmR, HandR, ThighL, ShinL, FootL, ThighR, ShinR, FootR, JointCount };
    /// Nodes: the joints in this order, then "body", "shirt", "skirt" and "cape" (skinned). Morph target 0 of the body: a belly.
    iroha::ModelData model;
    enum Mesh : iroha::u32 { Body, Shirt, Skirt, Cape };

    [[nodiscard]] static Mannequin make(iroha::f32 cell = 0.022f);
    /// How far each vertex of a garment may stray, m.
    [[nodiscard]] static std::vector<iroha::f32> loose(const iroha::MeshData& mesh, Mesh kind);
};

enum class Act { Stand, Walk, Run, Spin, Bend, Wave, Sit, Count };

/// Local transforms of the joints at a time; `root`: where the feet are, and which way it faces.
struct Pose {
    std::array<iroha::Transform, Mannequin::JointCount> joints;
};
[[nodiscard]] Pose act(Act what, iroha::f32 time);

/// Joints in the world, times the inverse bind matrices.
[[nodiscard]] std::vector<glm::mat4> skinMatrices(const Mannequin& m, const Pose& pose, const glm::mat4& root);
void skinned(const iroha::MeshData& mesh, const std::vector<glm::mat4>& joints, std::vector<glm::vec3>& out);

} // namespace sandbox
