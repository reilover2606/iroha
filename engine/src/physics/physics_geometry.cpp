#include "iroha/physics/physics.hpp"

#include "iroha/assets/model.hpp"

#include <glm/geometric.hpp>
#include <glm/mat3x3.hpp>
#include <glm/mat4x4.hpp>
#include <glm/matrix.hpp>

#include <algorithm>
#include <utility>

namespace iroha {

namespace {

void append(const MeshData& mesh, const glm::mat4& world, std::vector<glm::vec3>& vertices, std::vector<u32>& indices) {
    const u32 base = static_cast<u32>(vertices.size());
    vertices.reserve(vertices.size() + mesh.vertices.size());
    for (const Vertex& v : mesh.vertices) vertices.push_back(glm::vec3(world * glm::vec4(v.position, 1.f)));
    const bool mirrored = glm::determinant(glm::mat3(world)) < 0.f;
    for (usize i = 0; i + 2 < mesh.indices.size(); i += 3) {
        indices.push_back(base + mesh.indices[i]);
        indices.push_back(base + mesh.indices[mirrored ? i + 2 : i + 1]);
        indices.push_back(base + mesh.indices[mirrored ? i + 1 : i + 2]);
    }
}

} // namespace

Expected<CollisionGeometryHandle> Physics::createMesh(const MeshData& mesh) {
    std::vector<glm::vec3> vertices;
    std::vector<u32> indices;
    append(mesh, glm::mat4(1.f), vertices, indices);
    return createMesh(vertices, indices);
}

Expected<CollisionGeometryHandle> Physics::createMesh(const ModelData& model) {
    std::vector<glm::vec3> vertices;
    std::vector<u32> indices;
    for (const NodeData& node : model.nodes) {
        if (!node.inScene) continue;
        for (const u32 m : node.meshes) {
            if (m < model.meshes.size()) append(model.meshes[m], node.world, vertices, indices);
        }
    }
    return createMesh(vertices, indices);
}

std::function<f32(const glm::vec3&, const glm::vec3&)> soundOcclusion(const Physics& physics, QueryFilter filter) {
    return [&physics, filter](const glm::vec3& sound, const glm::vec3& listener) {
        const glm::vec3 way = sound - listener;
        const f32 distance = glm::length(way);
        if (distance < 0.2f) return 0.f;
        // To the sound, and past it on four sides: at the edge of a wall it is half muffled.
        const glm::vec3 forward = way / distance;
        const glm::vec3 side = glm::normalize(glm::cross(forward, std::abs(forward.y) < 0.9f ? glm::vec3(0.f, 1.f, 0.f) : glm::vec3(1.f, 0.f, 0.f)));
        const glm::vec3 up = glm::cross(side, forward);
        const f32 spread = std::min(0.6f, 0.2f * distance);
        const glm::vec3 offsets[5] = {glm::vec3(0.f), side * spread, -side * spread, up * spread, -up * spread};
        u32 blocked = 0;
        for (const glm::vec3& o : offsets) {
            const glm::vec3 to = way + o;
            // Stop a little short: the sound may come from a body itself.
            if (physics.raycast(listener, to, std::max(glm::length(to) - 0.3f, 0.05f), filter)) ++blocked;
        }
        return static_cast<f32>(blocked) / 5.f;
    };
}

} // namespace iroha
