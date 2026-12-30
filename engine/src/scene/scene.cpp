#include "iroha/scene/scene.hpp"

#include "iroha/core/log.hpp"
#include "iroha/core/math.hpp"

#include "physics_tags.hpp"

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/gtx/quaternion.hpp>

#include <algorithm>
#include <cmath>
#include <string>
#include <unordered_set>

namespace iroha {

namespace {

// Change-tracking tags (empty components).
struct TransformDirty {};
struct MeshDirty {};
struct LightDirty {};
struct FogDirty {};
struct ProbeDirty {};

const std::string kEmptyName;

/// Rotation and translation of a matrix, without scale.
glm::mat4 rigid(const glm::mat4& m) {
    glm::mat4 r(1.f);
    for (int c = 0; c < 3; ++c) {
        const glm::vec3 axis(m[c]);
        const f32 len = glm::length(axis);
        r[c] = glm::vec4(len > 1e-12f ? axis / len : glm::vec3(c == 0, c == 1, c == 2), 0.f);
    }
    r[3] = m[3];
    return r;
}

} // namespace

// -- Components ------------------------------------------------------------------------

glm::mat4 Transform::matrix() const {
    return glm::translate(glm::mat4(1.f), position) * glm::mat4_cast(rotation) * glm::scale(glm::mat4(1.f), scale);
}

Transform Transform::fromMatrix(const glm::mat4& m) {
    Transform t;
    t.position = glm::vec3(m[3]);
    glm::vec3 axes[3] = {glm::vec3(m[0]), glm::vec3(m[1]), glm::vec3(m[2])};
    t.scale = glm::vec3(glm::length(axes[0]), glm::length(axes[1]), glm::length(axes[2]));
    if (glm::determinant(glm::mat3(m)) < 0.f) t.scale.x = -t.scale.x; // mirrored
    glm::mat3 r(1.f);
    for (int c = 0; c < 3; ++c) {
        if (std::abs(t.scale[c]) > 1e-12f) r[c] = axes[c] / t.scale[c];
    }
    t.rotation = glm::normalize(glm::quat_cast(r));
    return t;
}

glm::quat Transform::fromEuler(const glm::vec3& pitchYawRoll) {
    const glm::quat yaw = glm::angleAxis(pitchYawRoll.y, glm::vec3(0.f, 1.f, 0.f));
    const glm::quat pitch = glm::angleAxis(pitchYawRoll.x, glm::vec3(1.f, 0.f, 0.f));
    const glm::quat roll = glm::angleAxis(pitchYawRoll.z, glm::vec3(0.f, 0.f, 1.f));
    return glm::normalize(yaw * pitch * roll);
}

f32 Camera::ev100() const { return ev100FromCamera(aperture, shutterSpeed, iso); }

f32 Camera::focalLength() const { return sensorHeight / (2.f * std::tan(std::max(fovY, 1e-4f) * 0.5f)); }

CameraLens Camera::lens() const {
    CameraLens l;
    l.focalLength = focalLength();
    l.aperture = projection == Projection::Perspective ? aperture : 0.f;
    l.focusDistance = focusDistance;
    l.sensorHeight = sensorHeight;
    l.shutterSpeed = shutterSpeed;
    return l;
}

void Camera::setFocalLength(f32 meters) {
    fovY = 2.f * std::atan(sensorHeight / (2.f * std::max(meters, 1e-5f)));
}

glm::vec3 Transform::toEuler(const glm::quat& rotation) {
    // R = Ry(yaw) * Rx(pitch) * Rz(roll); m[col][row].
    const glm::mat3 m = glm::mat3_cast(glm::normalize(rotation));
    const f32 pitch = std::asin(std::clamp(-m[2][1], -1.f, 1.f));
    if (std::abs(m[2][1]) > 0.9999f) {
        // Gimbal lock: fold roll into yaw.
        return {pitch, std::atan2(-m[0][2], m[0][0]), 0.f};
    }
    return {pitch, std::atan2(m[2][0], m[2][2]), std::atan2(m[0][1], m[1][1])};
}

glm::mat4 Camera::projectionMatrix(f32 targetAspect) const {
    const f32 a = aspect > 0.f ? aspect : (targetAspect > 0.f ? targetAspect : 1.f);
    const f32 n = std::max(zNear, 1e-4f);
    if (projection == Projection::Orthographic) {
        const f32 h = orthoHeight * 0.5f;
        const f32 w = h * a;
        return orthographicReverseZ(-w, w, -h, h, n, zFar > n ? zFar : 1000.f);
    }
    return zFar > n ? perspectiveReverseZ(fovY, a, n, zFar) : perspectiveReverseZ(fovY, a, n);
}

// -- Scene ---------------------------------------------------------------------------------

Scene::Scene(GpuScene& gpu) : gpu_(gpu) {
    registry_.on_construct<Transform>().connect<&Scene::onTransformChanged>(*this);
    registry_.on_update<Transform>().connect<&Scene::onTransformChanged>(*this);
    registry_.on_construct<MeshRenderer>().connect<&Scene::onMeshChanged>(*this);
    registry_.on_update<MeshRenderer>().connect<&Scene::onMeshChanged>(*this);
    registry_.on_destroy<MeshRenderer>().connect<&Scene::onMeshDestroyed>(*this);
    registry_.on_construct<Light>().connect<&Scene::onLightChanged>(*this);
    registry_.on_update<Light>().connect<&Scene::onLightChanged>(*this);
    registry_.on_destroy<Light>().connect<&Scene::onLightDestroyed>(*this);
    registry_.on_construct<FogVolume>().connect<&Scene::onFogChanged>(*this);
    registry_.on_update<FogVolume>().connect<&Scene::onFogChanged>(*this);
    registry_.on_destroy<FogVolume>().connect<&Scene::onFogDestroyed>(*this);
    registry_.on_construct<ReflectionProbe>().connect<&Scene::onProbeChanged>(*this);
    registry_.on_update<ReflectionProbe>().connect<&Scene::onProbeChanged>(*this);
    registry_.on_destroy<ReflectionProbe>().connect<&Scene::onProbeDestroyed>(*this);
    registry_.on_destroy<SoundSource>().connect<&Scene::onSoundDestroyed>(*this);
    registry_.on_destroy<RigidBody>().connect<&Scene::onRigidBodyDestroyed>(*this);
    registry_.on_destroy<CharacterController>().connect<&Scene::onCharacterDestroyed>(*this);
    registry_.on_destroy<Vehicle>().connect<&Scene::onVehicleDestroyed>(*this);
    registry_.on_destroy<RailCar>().connect<&Scene::onRailCarDestroyed>(*this);
    registry_.on_destroy<OwnMesh>().connect<&Scene::onOwnMeshDestroyed>(*this);
    registry_.on_destroy<VehicleLights>().connect<&Scene::onVehicleLightsDestroyed>(*this);
    registry_.on_destroy<Damage>().connect<&Scene::onDamageDestroyed>(*this);
    registry_.on_destroy<Dentable>().connect<&Scene::onDentableDestroyed>(*this);
    registry_.on_destroy<Ragdoll>().connect<&Scene::onRagdollDestroyed>(*this);
    registry_.on_destroy<Cloth>().connect<&Scene::onClothDestroyed>(*this);
    registry_.on_destroy<Garment>().connect<&Scene::onGarmentDestroyed>(*this);
    registry_.on_destroy<ClothSurface>().connect<&Scene::onClothSurfaceDestroyed>(*this);
    registry_.on_construct<Camera>().connect<&Scene::onCameraCreated>(*this);
    registry_.on_destroy<Camera>().connect<&Scene::onCameraDestroyed>(*this);
}

Scene::~Scene() {
    // Return GPU objects explicitly, then destroy the registry without callbacks.
    for (auto [e, mr] : registry_.view<MeshRenderer>().each()) {
        if (mr.instance.valid()) gpu_.removeInstance(mr.instance);
    }
    for (auto [e, l] : registry_.view<Light>().each()) {
        if (l.handle.valid()) gpu_.removeLight(l.handle);
    }
    for (auto [e, f] : registry_.view<FogVolume>().each()) {
        if (f.handle.valid()) gpu_.removeFogVolume(f.handle);
    }
    for (auto [e, p] : registry_.view<ReflectionProbe>().each()) {
        if (p.handle.valid()) gpu_.removeReflectionProbe(p.handle);
    }
    setAudio(nullptr);
    setRailway(nullptr);
    setPhysics(nullptr);
    for (auto [e, m] : registry_.view<OwnMesh>().each()) gpu_.destroyMesh(m.mesh);
    for (auto [e, c] : registry_.view<Cloth>().each()) {
        if (c.ownMesh.valid()) gpu_.destroyMesh(c.ownMesh);
    }
    for (auto [e, d] : registry_.view<Dentable>().each()) {
        if (d.own.valid()) gpu_.destroyMesh(d.own);
    }
    for (auto [e, l] : registry_.view<VehicleLights>().each()) {
        for (const VehicleLights::Glowing& g : l.glowing) {
            gpu_.destroyMaterial(g.dim);
            gpu_.destroyMaterial(g.lit);
        }
    }
    registry_.on_destroy<Cloth>().disconnect<&Scene::onClothDestroyed>(*this);
    registry_.on_destroy<Garment>().disconnect<&Scene::onGarmentDestroyed>(*this);
    registry_.on_destroy<ClothSurface>().disconnect<&Scene::onClothSurfaceDestroyed>(*this);
    registry_.on_destroy<RigidBody>().disconnect<&Scene::onRigidBodyDestroyed>(*this);
    registry_.on_destroy<CharacterController>().disconnect<&Scene::onCharacterDestroyed>(*this);
    registry_.on_destroy<Vehicle>().disconnect<&Scene::onVehicleDestroyed>(*this);
    registry_.on_destroy<RailCar>().disconnect<&Scene::onRailCarDestroyed>(*this);
    registry_.on_destroy<OwnMesh>().disconnect<&Scene::onOwnMeshDestroyed>(*this);
    registry_.on_destroy<VehicleLights>().disconnect<&Scene::onVehicleLightsDestroyed>(*this);
    registry_.on_destroy<Damage>().disconnect<&Scene::onDamageDestroyed>(*this);
    registry_.on_destroy<Dentable>().disconnect<&Scene::onDentableDestroyed>(*this);
    registry_.on_destroy<Ragdoll>().disconnect<&Scene::onRagdollDestroyed>(*this);
    registry_.on_destroy<SoundSource>().disconnect<&Scene::onSoundDestroyed>(*this);
    registry_.on_destroy<FogVolume>().disconnect<&Scene::onFogDestroyed>(*this);
    registry_.on_destroy<ReflectionProbe>().disconnect<&Scene::onProbeDestroyed>(*this);
    registry_.on_destroy<MeshRenderer>().disconnect<&Scene::onMeshDestroyed>(*this);
    registry_.on_destroy<Light>().disconnect<&Scene::onLightDestroyed>(*this);
    registry_.on_destroy<Camera>().disconnect<&Scene::onCameraDestroyed>(*this);
}

// -- Signals ---------------------------------------------------------------------------------

void Scene::onTransformChanged(entt::registry& r, Entity e) { r.emplace_or_replace<TransformDirty>(e); }
void Scene::onMeshChanged(entt::registry& r, Entity e) { r.emplace_or_replace<MeshDirty>(e); }
void Scene::onLightChanged(entt::registry& r, Entity e) { r.emplace_or_replace<LightDirty>(e); }
void Scene::onFogChanged(entt::registry& r, Entity e) { r.emplace_or_replace<FogDirty>(e); }

void Scene::onProbeChanged(entt::registry& r, Entity e) { r.emplace_or_replace<ProbeDirty>(e); }

void Scene::onProbeDestroyed(entt::registry& r, Entity e) {
    const ReflectionProbe& p = r.get<ReflectionProbe>(e);
    if (p.handle.valid()) gpu_.removeReflectionProbe(p.handle);
}

void Scene::onFogDestroyed(entt::registry& r, Entity e) {
    const FogVolume& f = r.get<FogVolume>(e);
    if (f.handle.valid()) gpu_.removeFogVolume(f.handle);
}

void Scene::onMeshDestroyed(entt::registry& r, Entity e) {
    const MeshRenderer& mr = r.get<MeshRenderer>(e);
    if (mr.instance.valid()) gpu_.removeInstance(mr.instance);
}

void Scene::onLightDestroyed(entt::registry& r, Entity e) {
    const Light& l = r.get<Light>(e);
    if (l.handle.valid()) gpu_.removeLight(l.handle);
}

void Scene::onCameraCreated(entt::registry&, Entity e) {
    cameraOrder_.push_back(e);
    if (activeCamera_ == kNullEntity) activeCamera_ = e;
}

void Scene::onCameraDestroyed(entt::registry&, Entity e) {
    std::erase(cameraOrder_, e);
    if (activeCamera_ == e) activeCamera_ = cameraOrder_.empty() ? kNullEntity : cameraOrder_.front();
}

// -- Entities --------------------------------------------------------------------------------

Entity Scene::createEntity(std::string_view name, Entity parent, const Transform& transform) {
    const Entity e = registry_.create();
    registry_.emplace<Name>(e, std::string(name));
    registry_.emplace<Hierarchy>(e);
    registry_.emplace<WorldTransform>(e);
    registry_.emplace<Transform>(e, transform);
    if (valid(parent)) {
        registry_.get<Hierarchy>(e).parent = parent;
        registry_.get<Hierarchy>(parent).children.push_back(e);
    }
    return e;
}

void Scene::destroyEntity(Entity entity) {
    if (!valid(entity)) return;
    const std::vector<Entity> kids = registry_.get<Hierarchy>(entity).children; // copy: recursion edits it
    for (Entity child : kids) destroyEntity(child);
    if (const Damage* d = registry_.try_get<Damage>(entity)) { // what fell off lies somewhere
        std::vector<Entity> lost;
        for (usize k = 0; k < d->parts.size(); ++k) {
            if (d->parts[k].lost) lost.push_back(d->desc.parts[k].entity);
        }
        for (usize k = 0; k < d->wheels.size(); ++k) {
            if (d->wheels[k].lost) lost.push_back(d->wheelEntities[k]);
        }
        for (const Entity e : lost) destroyEntity(e);
    }
    const Entity p = registry_.get<Hierarchy>(entity).parent;
    if (valid(p)) std::erase(registry_.get<Hierarchy>(p).children, entity);
    registry_.destroy(entity);
}

bool Scene::valid(Entity entity) const {
    return entity != kNullEntity && registry_.valid(entity) && registry_.all_of<Hierarchy>(entity);
}

Entity Scene::find(std::string_view name) const {
    Entity found = kNullEntity;
    for (auto [e, n] : registry_.view<Name>().each()) {
        if (n.value == name && (found == kNullEntity || entt::to_integral(e) < entt::to_integral(found))) found = e;
    }
    return found;
}

const std::string& Scene::name(Entity entity) const {
    return valid(entity) ? registry_.get<Name>(entity).value : kEmptyName;
}

void Scene::setName(Entity entity, std::string_view name) {
    if (valid(entity)) registry_.get<Name>(entity).value = name;
}

usize Scene::entityCount() const { return registry_.view<Hierarchy>().size(); }

// -- Hierarchy -------------------------------------------------------------------------------

bool Scene::setParent(Entity child, Entity newParent, bool keepWorldTransform) {
    if (!valid(child)) return false;
    if (newParent != kNullEntity && !valid(newParent)) return false;
    for (Entity p = newParent; p != kNullEntity; p = registry_.get<Hierarchy>(p).parent) {
        if (p == child) {
            log::warn("Scene::setParent: '{}' cannot become a child of its descendant '{}'", name(child),
                      name(newParent));
            return false;
        }
    }
    const glm::mat4 world = worldMatrix(child);
    Hierarchy& h = registry_.get<Hierarchy>(child);
    if (valid(h.parent)) std::erase(registry_.get<Hierarchy>(h.parent).children, child);
    h.parent = newParent;
    if (newParent != kNullEntity) registry_.get<Hierarchy>(newParent).children.push_back(child);
    if (keepWorldTransform) {
        setWorldMatrix(child, world);
    } else {
        registry_.emplace_or_replace<TransformDirty>(child);
    }
    return true;
}

Entity Scene::parent(Entity entity) const {
    return valid(entity) ? registry_.get<Hierarchy>(entity).parent : kNullEntity;
}

std::span<const Entity> Scene::children(Entity entity) const {
    if (!valid(entity)) return {};
    return registry_.get<Hierarchy>(entity).children;
}

std::vector<Entity> Scene::roots() const {
    std::vector<Entity> out;
    for (auto [e, h] : registry_.view<Hierarchy>().each()) {
        if (h.parent == kNullEntity) out.push_back(e);
    }
    std::sort(out.begin(), out.end(), [](Entity a, Entity b) { return entt::to_integral(a) < entt::to_integral(b); });
    return out;
}

// -- Transforms ------------------------------------------------------------------------------

const Transform& Scene::transform(Entity entity) const {
    static const Transform kIdentity;
    return valid(entity) ? registry_.get<Transform>(entity) : kIdentity;
}

void Scene::setTransform(Entity entity, const Transform& transform) {
    if (valid(entity)) registry_.replace<Transform>(entity, transform);
}

void Scene::setPosition(Entity entity, const glm::vec3& position) {
    if (valid(entity)) registry_.patch<Transform>(entity, [&](Transform& t) { t.position = position; });
}

void Scene::setRotation(Entity entity, const glm::quat& rotation) {
    if (valid(entity)) registry_.patch<Transform>(entity, [&](Transform& t) { t.rotation = glm::normalize(rotation); });
}

void Scene::setScale(Entity entity, const glm::vec3& scale) {
    if (valid(entity)) registry_.patch<Transform>(entity, [&](Transform& t) { t.scale = scale; });
}

void Scene::lookAt(Entity entity, const glm::vec3& target, const glm::vec3& up) {
    if (!valid(entity)) return;
    const glm::vec3 dir = target - worldPosition(entity);
    const f32 len = glm::length(dir);
    if (len < 1e-6f) return;
    const glm::vec3 d = dir / len;
    const glm::vec3 u = std::abs(glm::dot(d, glm::normalize(up))) > 0.999f ? glm::vec3(1.f, 0.f, 0.f) : up;
    const glm::quat worldRot = glm::quatLookAtRH(d, u);
    const Entity p = parent(entity);
    const glm::quat parentRot = valid(p) ? Transform::fromMatrix(worldMatrix(p)).rotation : glm::quat(1.f, 0.f, 0.f, 0.f);
    setRotation(entity, glm::inverse(parentRot) * worldRot);
}

glm::mat4 Scene::worldMatrix(Entity entity) const {
    if (!valid(entity)) return glm::mat4(1.f);
    glm::mat4 m = registry_.get<Transform>(entity).matrix();
    for (Entity p = registry_.get<Hierarchy>(entity).parent; p != kNullEntity; p = registry_.get<Hierarchy>(p).parent) {
        m = registry_.get<Transform>(p).matrix() * m;
    }
    return m;
}

glm::vec3 Scene::worldPosition(Entity entity) const { return glm::vec3(worldMatrix(entity)[3]); }

void Scene::setWorldMatrix(Entity entity, const glm::mat4& world) {
    if (!valid(entity)) return;
    const Entity p = parent(entity);
    const glm::mat4 local = valid(p) ? glm::inverse(worldMatrix(p)) * world : world;
    setTransform(entity, Transform::fromMatrix(local));
}

// -- Components ------------------------------------------------------------------------------

void Scene::setMesh(Entity entity, MeshHandle mesh, MaterialHandle material) {
    if (!valid(entity)) return;
    if (registry_.all_of<MeshRenderer>(entity)) {
        registry_.patch<MeshRenderer>(entity, [&](MeshRenderer& mr) {
            mr.mesh = mesh;
            mr.material = material;
        });
    } else {
        registry_.emplace<MeshRenderer>(entity, MeshRenderer{.mesh = mesh, .material = material});
    }
}

void Scene::removeMesh(Entity entity) {
    if (valid(entity)) registry_.remove<MeshRenderer>(entity);
}

void Scene::setLight(Entity entity, const Light& light) {
    if (!valid(entity)) return;
    if (registry_.all_of<Light>(entity)) {
        registry_.patch<Light>(entity, [&](Light& l) {
            const LightHandle handle = l.handle;
            l = light;
            l.handle = handle;
        });
    } else {
        Light l = light;
        l.handle = {};
        registry_.emplace<Light>(entity, l);
    }
}

void Scene::removeLight(Entity entity) {
    if (valid(entity)) registry_.remove<Light>(entity);
}

Entity Scene::createLight(std::string_view name, const Light& light, const Transform& transform, Entity parent) {
    const Entity e = createEntity(name, parent, transform);
    setLight(e, light);
    return e;
}

void Scene::setFogVolume(Entity entity, const FogVolume& volume) {
    if (!valid(entity)) return;
    if (registry_.all_of<FogVolume>(entity)) {
        registry_.patch<FogVolume>(entity, [&](FogVolume& f) {
            const FogVolumeHandle handle = f.handle;
            f = volume;
            f.handle = handle;
        });
    } else {
        FogVolume f = volume;
        f.handle = {};
        registry_.emplace<FogVolume>(entity, f);
    }
}

void Scene::removeFogVolume(Entity entity) {
    if (valid(entity)) registry_.remove<FogVolume>(entity);
}

Entity Scene::createFogVolume(std::string_view name, const FogVolume& volume, const Transform& transform,
                              Entity parent) {
    const Entity e = createEntity(name, parent, transform);
    setFogVolume(e, volume);
    return e;
}

void Scene::setReflectionProbe(Entity entity, const ReflectionProbe& probe) {
    if (!valid(entity)) return;
    if (registry_.all_of<ReflectionProbe>(entity)) {
        registry_.patch<ReflectionProbe>(entity, [&](ReflectionProbe& p) {
            const ReflectionProbeHandle handle = p.handle;
            p = probe;
            p.handle = handle;
        });
    } else {
        ReflectionProbe p = probe;
        p.handle = {};
        registry_.emplace<ReflectionProbe>(entity, p);
    }
}

void Scene::removeReflectionProbe(Entity entity) {
    if (valid(entity)) registry_.remove<ReflectionProbe>(entity);
}

Entity Scene::createReflectionProbe(std::string_view name, const ReflectionProbe& probe, const Transform& transform,
                                    Entity parent) {
    const Entity e = createEntity(name, parent, transform);
    setReflectionProbe(e, probe);
    return e;
}

// -- Cameras ---------------------------------------------------------------------------------

Entity Scene::createCamera(std::string_view name, const Camera& camera, const Transform& transform, Entity parent) {
    const Entity e = createEntity(name, parent, transform);
    registry_.emplace<Camera>(e, camera);
    return e;
}

void Scene::setActiveCamera(Entity camera) {
    if (valid(camera) && registry_.all_of<Camera>(camera)) activeCamera_ = camera;
}

std::vector<Entity> Scene::cameras() const { return cameraOrder_; }

// -- Models ----------------------------------------------------------------------------------

Entity Scene::instantiate(ModelHandle model, const Transform& transform, Entity parentEntity) {
    const ModelInfo* info = gpu_.model(model);
    if (!info) return kNullEntity;
    const Entity root = createEntity(info->name, parentEntity, transform);

    std::unordered_set<u32> visited;
    std::vector<Entity> nodeEntities(info->nodes.size(), kNullEntity);
    std::vector<std::pair<Entity, i32>> skinned; // (mesh entity, skin index)
    Animator animator;
    if (!info->animations.empty()) {
        animator.clips = info->animations;
        animator.nodes.resize(info->nodes.size());
    }
    auto build = [&](auto&& self, u32 index, Entity parentNode) -> void {
        if (index >= info->nodes.size() || !visited.insert(index).second) return; // cycle guard
        const NodeData& node = info->nodes[index];
        const std::string nodeName = node.name.empty() ? "node " + std::to_string(index) : node.name;
        const Entity e = createEntity(nodeName, parentNode, Transform::fromMatrix(node.local));
        nodeEntities[index] = e;
        Animator::Node* animated = animator.nodes.empty() ? nullptr : &animator.nodes[index];
        if (animated) {
            animated->entity = e;
            animated->rest = registry_.get<Transform>(e);
        }

        for (usize k = 0; k < node.meshes.size(); ++k) {
            const u32 m = node.meshes[k];
            if (m >= info->meshes.size() || !info->meshes[m].valid()) continue;
            // An entity holds one mesh: extra glTF primitives become child entities.
            const Entity target = k == 0 ? e : createEntity(nodeName + "#" + std::to_string(k), e);
            setMesh(target, info->meshes[m], info->meshMaterials[m]);
            if (node.skin >= 0 && gpu_.meshJointCount(info->meshes[m]) > 0) skinned.emplace_back(target, node.skin);
            if (const auto targets = gpu_.meshMorphTargets(info->meshes[m]); !targets.empty()) {
                MorphWeights mw;
                for (usize t = 0; t < targets.size(); ++t) {
                    mw.weights.push_back(t < node.morphWeights.size() ? node.morphWeights[t] : targets[t].defaultWeight);
                }
                if (animated) {
                    animated->morphs.push_back(target);
                    animated->restWeights = mw.weights;
                }
                registry_.emplace_or_replace<MorphWeights>(target, std::move(mw));
            }
        }
        if (node.light >= 0 && static_cast<usize>(node.light) < info->lights.size()) {
            const LightData& ld = info->lights[static_cast<usize>(node.light)];
            setLight(e, Light{.type = ld.type,
                              .color = ld.color,
                              .intensity = ld.intensity,
                              .range = ld.range,
                              .innerConeAngle = ld.innerConeAngle,
                              .outerConeAngle = ld.outerConeAngle});
        }
        if (node.camera >= 0 && static_cast<usize>(node.camera) < info->cameras.size()) {
            const CameraData& cd = info->cameras[static_cast<usize>(node.camera)];
            registry_.emplace<Camera>(e, Camera{.projection = cd.perspective ? Projection::Perspective
                                                                              : Projection::Orthographic,
                                                .fovY = cd.yfov,
                                                .orthoHeight = cd.ymag * 2.f,
                                                .zNear = cd.znear,
                                                .zFar = cd.zfar,
                                                .aspect = cd.aspectRatio});
        }
        for (u32 child : node.children) self(self, child, e);
    };
    for (u32 r : info->roots) build(build, r, root);

    // Skins, once every joint has its entity.
    for (const auto& [target, skinIndex] : skinned) {
        if (static_cast<usize>(skinIndex) >= info->skins.size()) continue;
        const SkinData& sd = info->skins[static_cast<usize>(skinIndex)];
        Skin skin;
        skin.inverseBindMatrices = sd.inverseBindMatrices;
        if (static_cast<usize>(skinIndex) < info->skinOutlines.size()) skin.outlines = info->skinOutlines[static_cast<usize>(skinIndex)];
        for (u32 j : sd.joints) skin.joints.push_back(j < nodeEntities.size() ? nodeEntities[j] : kNullEntity);
        setSkin(target, std::move(skin));
    }
    if (!animator.nodes.empty()) registry_.emplace<Animator>(root, std::move(animator));
    return root;
}

void Scene::setSkin(Entity entity, Skin skin) {
    if (!valid(entity)) return;
    registry_.emplace_or_replace<Skin>(entity, std::move(skin));
}

void Scene::removeSkin(Entity entity) {
    if (!valid(entity) || !registry_.all_of<Skin>(entity)) return;
    registry_.remove<Skin>(entity);
    if (const MeshRenderer* mr = registry_.try_get<MeshRenderer>(entity); mr && mr->instance.valid()) {
        const std::vector<glm::mat4> bind(gpu_.skinPose(mr->instance).size(), glm::mat4(1.f));
        gpu_.setSkinPose(mr->instance, bind);
    }
}

void Scene::setMorphWeights(Entity entity, std::vector<f32> weights) {
    if (!valid(entity)) return;
    registry_.emplace_or_replace<MorphWeights>(entity, MorphWeights{std::move(weights)});
}

// -- Frame -----------------------------------------------------------------------------------

// -- Sound -------------------------------------------------------------------------------------

void Scene::setAudio(Audio* audio) {
    if (audio == audio_) return;
    for (auto [e, s] : registry_.view<SoundSource>().each()) {
        if (audio_) audio_->stop(s.voice);
        s.voice = {};
    }
    audio_ = audio;
}

void Scene::setSoundSource(Entity entity, const SoundSource& source) {
    if (!valid(entity)) return;
    removeSoundSource(entity);
    SoundSource s = source;
    s.voice = {};
    s.syncedSound = {};
    registry_.emplace<SoundSource>(entity, s);
}

void Scene::removeSoundSource(Entity entity) {
    if (valid(entity)) registry_.remove<SoundSource>(entity);
}

Entity Scene::createSoundSource(std::string_view name, const SoundSource& source, const Transform& transform, Entity parent) {
    const Entity e = createEntity(name, parent, transform);
    setSoundSource(e, source);
    return e;
}

void Scene::setReverbZone(Entity entity, const ReverbZone& zone) {
    if (valid(entity)) registry_.emplace_or_replace<ReverbZone>(entity, zone);
}

void Scene::removeReverbZone(Entity entity) {
    if (valid(entity)) registry_.remove<ReverbZone>(entity);
}

Entity Scene::createReverbZone(std::string_view name, const ReverbZone& zone, const Transform& transform, Entity parent) {
    const Entity e = createEntity(name, parent, transform);
    setReverbZone(e, zone);
    return e;
}

ReverbSettings Scene::reverbAt(const glm::vec3& position) const {
    struct Heard {
        const ReverbZone* zone;
        f32 weight;
        f32 volume;
    };
    std::vector<Heard> heard;
    for (auto [e, zone, world] : registry_.view<const ReverbZone, const WorldTransform>().each()) {
        if (!zone.enabled) continue;
        const glm::mat4& m = world.matrix;
        const glm::vec3 size(glm::length(glm::vec3(m[0])), glm::length(glm::vec3(m[1])), glm::length(glm::vec3(m[2])));
        if (std::min({size.x, size.y, size.z}) <= 0.f) continue;
        const glm::vec3 to = position - glm::vec3(m[3]);
        // Meters along the zone's axes, from its center.
        const glm::vec3 p(glm::dot(to, glm::vec3(m[0])) / size.x, glm::dot(to, glm::vec3(m[1])) / size.y, glm::dot(to, glm::vec3(m[2])) / size.z);
        f32 outside = 0.f;
        if (zone.shape == ReverbZoneShape::Box) {
            outside = glm::length(glm::max(glm::abs(p) - 0.5f * size, glm::vec3(0.f)));
        } else if (const f32 r = glm::length(p / (0.5f * size)); r > 1.f) {
            outside = glm::length(p) * (1.f - 1.f / r); // along the line to the center
        }
        const f32 weight = zone.blendDistance > 0.f ? 1.f - outside / zone.blendDistance : (outside > 0.f ? 0.f : 1.f);
        if (weight > 0.f) heard.push_back({&zone, weight, size.x * size.y * size.z});
    }
    std::ranges::sort(heard, [](const Heard& a, const Heard& b) {
        return a.zone->priority != b.zone->priority ? a.zone->priority < b.zone->priority : a.volume > b.volume;
    });
    ReverbSettings result = settings.reverb;
    for (const Heard& h : heard) result = mix(result, h.zone->reverb, h.weight);
    return result;
}

void Scene::onSoundDestroyed(entt::registry& r, Entity e) {
    const SoundSource& s = r.get<SoundSource>(e);
    if (audio_) audio_->stop(s.voice, s.fade);
}

void Scene::updateSounds() {
    if (!audio_) return;
    const Entity ears = valid(listener_) ? listener_ : activeCamera_;
    if (valid(ears)) {
        const glm::mat4& m = registry_.get<WorldTransform>(ears).matrix;
        audio_->setListener({.position = glm::vec3(m[3]), .forward = -glm::vec3(m[2]), .up = glm::vec3(m[1])});
    }
    audio_->setReverb(reverbAt(audio_->listener().position));
    for (auto [e, s, world] : registry_.view<SoundSource, WorldTransform>().each()) {
        const glm::vec3 position(world.matrix[3]);
        const bool started = s.voice.valid();
        bool alive = audio_->playing(s.voice);
        if (started && (!s.playing || s.sound != s.syncedSound)) { // turned off, or another sound
            audio_->stop(s.voice, s.fade);
            s.voice = {};
            alive = false;
        } else if (started && !alive) {
            s.voice = {};
            if (!s.loop) s.playing = false; // it ended; a loop gave way to other voices and tries again
        }
        if (alive) {
            audio_->setPosition(s.voice, position);
            audio_->setVolume(s.voice, s.volume);
            audio_->setPitch(s.voice, s.pitch);
            audio_->setDistances(s.voice, s.minDistance, s.maxDistance, s.rolloff);
        } else if (s.playing && audio_->valid(s.sound)) {
            s.syncedSound = s.sound;
            s.voice = audio_->play(s.sound, {.bus = s.bus,
                                             .volume = s.volume,
                                             .pitch = s.pitch,
                                             .loop = s.loop,
                                             .fadeIn = s.fade,
                                             .position = position,
                                             .minDistance = s.minDistance,
                                             .maxDistance = s.maxDistance,
                                             .rolloff = s.rolloff,
                                             .reverb = s.reverb,
                                             .doppler = s.doppler,
                                             .priority = s.priority});
        }
    }
}

void Scene::applyMorphWeights() {
    for (auto [e, mw, mr] : registry_.view<MorphWeights, MeshRenderer>().each()) {
        if (mr.instance.valid()) gpu_.setMorphWeights(mr.instance, mw.weights); // unchanged: no work
    }
}

void Scene::poseSkins() {
    std::vector<glm::mat4> pose;
    for (auto [e, skin, mr] : registry_.view<Skin, MeshRenderer>().each()) {
        if (!mr.instance.valid()) continue;
        const glm::mat4 toMesh = glm::inverse(registry_.get<WorldTransform>(e).matrix);
        pose.assign(skin.joints.size(), glm::mat4(1.f));
        for (usize j = 0; j < skin.joints.size(); ++j) {
            const Entity joint = skin.joints[j];
            if (!registry_.valid(joint) || !registry_.all_of<WorldTransform>(joint)) continue;
            const glm::mat4 ibm = j < skin.inverseBindMatrices.size() ? skin.inverseBindMatrices[j] : glm::mat4(1.f);
            pose[j] = toMesh * registry_.get<WorldTransform>(joint).matrix * ibm;
        }
        gpu_.setSkinPose(mr.instance, pose); // an unchanged pose costs nothing
    }
}

void Scene::refreshWorld(Entity e, const glm::mat4& parentWorld) {
    const glm::mat4 world = parentWorld * registry_.get<Transform>(e).matrix();
    registry_.get<WorldTransform>(e).matrix = world;
    if (const MeshRenderer* mr = registry_.try_get<MeshRenderer>(e); mr && mr->instance.valid()) {
        gpu_.setTransform(mr->instance, world);
    }
    if (registry_.all_of<Light>(e)) registry_.emplace_or_replace<LightDirty>(e);
    if (registry_.all_of<FogVolume>(e)) registry_.emplace_or_replace<FogDirty>(e);
    if (registry_.all_of<ReflectionProbe>(e)) registry_.emplace_or_replace<ProbeDirty>(e);
    if (registry_.all_of<RigidBody>(e)) registry_.emplace_or_replace<BodyMoved>(e);
    for (Entity child : registry_.get<Hierarchy>(e).children) refreshWorld(child, world);
}

void Scene::syncMesh(Entity e) {
    if (!registry_.all_of<MeshRenderer>(e)) return;
    MeshRenderer& mr = registry_.get<MeshRenderer>(e); // managed fields: written without signals
    const glm::mat4& world = registry_.get<WorldTransform>(e).matrix;
    if (mr.instance.valid() && (mr.syncedMesh != mr.mesh || !gpu_.transform(mr.instance))) {
        gpu_.removeInstance(mr.instance);
        mr.instance = {};
    }
    mr.syncedMesh = mr.mesh;
    if (!mr.instance.valid()) {
        if (!gpu_.meshBounds(mr.mesh)) return; // no (or a destroyed) mesh
        auto inst = gpu_.addInstance(mr.mesh, mr.material, world);
        if (!inst) {
            log::warn("Scene: '{}': {}", name(e), inst.error().message);
            return;
        }
        mr.instance = *inst;
    } else {
        gpu_.setMaterial(mr.instance, mr.material);
        gpu_.setTransform(mr.instance, world);
    }
    gpu_.setVisible(mr.instance, mr.visible);
    gpu_.setCastShadows(mr.instance, mr.castShadows);
    gpu_.setVisibleToCamera(mr.instance, mr.visibleToCamera);
    gpu_.setVisibleInReflections(mr.instance, mr.visibleInReflections);
}

void Scene::syncLight(Entity e) {
    if (!registry_.all_of<Light>(e)) return;
    Light& l = registry_.get<Light>(e);
    const glm::mat4& world = registry_.get<WorldTransform>(e).matrix;
    const LightDesc desc{.type = l.type,
                         .position = glm::vec3(world[3]),
                         .direction = -glm::vec3(world[2]),
                         .color = l.color,
                         .intensity = l.intensity,
                         .range = l.range,
                         .innerConeAngle = l.innerConeAngle,
                         .outerConeAngle = l.outerConeAngle,
                         .castShadows = l.castShadows,
                         .sourceRadius = l.sourceRadius};
    if (l.handle.valid() && gpu_.updateLight(l.handle, desc)) return;
    auto handle = gpu_.addLight(desc);
    if (!handle) {
        log::warn("Scene: light '{}': {}", name(e), handle.error().message);
        l.handle = {};
        return;
    }
    l.handle = *handle;
}

void Scene::syncFogVolume(Entity e) {
    if (!registry_.all_of<FogVolume>(e)) return;
    FogVolume& f = registry_.get<FogVolume>(e);
    if (!f.visible) {
        if (f.handle.valid()) gpu_.removeFogVolume(f.handle);
        f.handle = {};
        return;
    }
    // Size 1 at scale 1: the unit shapes span [-1, 1], so halve them.
    const glm::mat4 world = registry_.get<WorldTransform>(e).matrix * glm::scale(glm::mat4(1.f), glm::vec3(0.5f));
    const FogVolumeDesc desc{.shape = f.shape,
                             .transform = world,
                             .density = f.density,
                             .albedo = f.albedo,
                             .emission = f.emission,
                             .edgeFade = f.edgeFade};
    if (f.handle.valid() && gpu_.updateFogVolume(f.handle, desc)) return;
    auto handle = gpu_.addFogVolume(desc);
    f.handle = handle ? *handle : FogVolumeHandle{};
}

void Scene::syncReflectionProbe(Entity e) {
    if (!registry_.all_of<ReflectionProbe>(e)) return;
    ReflectionProbe& p = registry_.get<ReflectionProbe>(e);
    if (!p.visible) {
        if (p.handle.valid()) gpu_.removeReflectionProbe(p.handle);
        p.handle = {};
        return;
    }
    // Size 1 at scale 1: the unit shapes span [-1, 1], so halve them.
    const glm::mat4 world = registry_.get<WorldTransform>(e).matrix * glm::scale(glm::mat4(1.f), glm::vec3(0.5f));
    const ReflectionProbeDesc desc{.shape = p.shape,
                                   .transform = world,
                                   .captureOffset = p.captureOffset,
                                   .blendDistance = p.blendDistance,
                                   .intensity = p.intensity,
                                   .captureDistance = p.captureDistance,
                                   .priority = p.priority,
                                   .parallax = p.parallax};
    if (p.handle.valid() && gpu_.updateReflectionProbe(p.handle, desc)) return;
    auto handle = gpu_.addReflectionProbe(desc);
    if (!handle) log::warn("Scene: reflection probe '{}': {}", name(e), handle.error().message);
    p.handle = handle ? *handle : ReflectionProbeHandle{};
}

/// Recompute each dirty subtree once, from its topmost dirty entity.
void Scene::updateTransforms() {
    std::vector<Entity> dirtyRoots;
    for (Entity e : registry_.view<TransformDirty>()) {
        bool ancestorDirty = false;
        for (Entity p = registry_.get<Hierarchy>(e).parent; p != kNullEntity; p = registry_.get<Hierarchy>(p).parent) {
            if (registry_.all_of<TransformDirty>(p)) {
                ancestorDirty = true;
                break;
            }
        }
        if (!ancestorDirty) dirtyRoots.push_back(e);
    }
    for (Entity e : dirtyRoots) {
        const Entity p = registry_.get<Hierarchy>(e).parent;
        refreshWorld(e, p != kNullEntity ? registry_.get<WorldTransform>(p).matrix : glm::mat4(1.f));
    }
    registry_.clear<TransformDirty>();
}

void Scene::update() {
    // 1. Transforms. Ragdolls once more, over what an Animator wrote since applyPhysics.
    poseRagdolls();
    lightVehicles();
    updateTransforms();
    trackRagdolls();

    // 2. Meshes and lights whose component changed (or whose transform did).
    std::vector<Entity> pending(registry_.view<MeshDirty>().begin(), registry_.view<MeshDirty>().end());
    for (Entity e : pending) syncMesh(e);
    registry_.clear<MeshDirty>();
    pending.assign(registry_.view<LightDirty>().begin(), registry_.view<LightDirty>().end());
    for (Entity e : pending) syncLight(e);
    registry_.clear<LightDirty>();
    pending.assign(registry_.view<FogDirty>().begin(), registry_.view<FogDirty>().end());
    for (Entity e : pending) syncFogVolume(e);
    registry_.clear<FogDirty>();
    pending.assign(registry_.view<ProbeDirty>().begin(), registry_.view<ProbeDirty>().end());
    for (Entity e : pending) syncReflectionProbe(e);
    registry_.clear<ProbeDirty>();

    // 3. Skinned meshes follow their joints; morphed meshes take their weights; cloth hangs as it does.
    poseSkins();
    applyMorphWeights();
    drawDents();
    drawCloths();
    const f64 time = drawnTime();
    wearGarments(static_cast<f32>(std::max(time - wornTime_, 0.0)));
    wornTime_ = time;

    // 4. Sound: the listener and the sources.
    updateSounds();
    forgetDamage(); // what the last update left for the app to read
    damageSeen_ = damageEvents_.size();
}

SceneView Scene::view(f32 aspect) const { return view(activeCamera_, aspect); }

SceneView Scene::view(Entity camera, f32 aspect) const {
    SceneView v;
    v.environment = settings.environment;
    v.shadows = settings.shadows;
    v.fog = settings.fog;
    v.transparency = settings.transparency;
    v.subsurface = settings.subsurface;
    v.reflections = settings.reflections;
    v.probes = settings.probes;
    v.globalIllumination = settings.globalIllumination;
    v.caustics = settings.caustics;
    v.sunShafts = settings.sunShafts;
    v.clouds = settings.clouds;
    v.wind = settings.wind;
    if (!valid(camera) || !registry_.all_of<Camera>(camera)) {
        v.proj = perspectiveReverseZ(glm::radians(60.f), aspect, v.zNear);
        return v;
    }
    const Camera& c = registry_.get<Camera>(camera);
    v.view = glm::inverse(rigid(worldMatrix(camera)));
    v.ev100 = c.ev100();
    v.lens = c.lens();
    v.proj = c.projectionMatrix(aspect);
    v.zNear = std::max(c.zNear, 1e-4f);
    v.zFar = c.projection == Projection::Orthographic ? (c.zFar > v.zNear ? c.zFar : 1000.f) : c.zFar;
    return v;
}

} // namespace iroha
