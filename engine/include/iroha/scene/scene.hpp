#pragma once

/// @file scene.hpp
/// @brief The ECS scene: entities with a transform hierarchy, meshes, lights, fog
/// volumes and cameras, kept in sync with a GpuScene.
///
/// @code
/// iroha::Scene scene(*gpuScene);
/// auto model = gpuScene->uploadModel(*iroha::assets::loadGltf("level.glb"));
/// iroha::Entity level = scene.instantiate(*model);
///
/// iroha::Entity sun = scene.createLight("sun", {.type = iroha::LightType::Directional,
///                                                .intensity = 3.f, .castShadows = true});
/// scene.lookAt(sun, {-0.4f, -1.f, -0.3f}); // point it (from the origin) along a direction
///
/// iroha::Entity cam = scene.createCamera("main", {.fovY = glm::radians(70.f)});
/// scene.setPosition(cam, {0, 2, 8});
/// scene.setActiveCamera(cam);
///
/// // Each frame:
/// scene.animate(dt); // if animations play
/// scene.update();
/// iroha::SceneView view = scene.view(aspect);
/// gpuScene->addPasses(frame, view, hdr, depth);
/// @endcode
///
/// Destroy the Scene before the GpuScene it uses (it removes its instances and lights).
/// Main thread only.

#include "iroha/render/gpu_scene.hpp"
#include "iroha/scene/animation.hpp"
#include "iroha/scene/components.hpp"

#include <entt/entity/registry.hpp>

#include <span>
#include <string_view>
#include <vector>

namespace iroha {

/// @brief Per-scene render settings, copied into every SceneView.
struct SceneSettings {
    SceneEnvironment environment;
    ShadowSettings shadows;
    VolumetricFogSettings fog;
    TransparencySettings transparency;
    SubsurfaceSettings subsurface;
    ReflectionSettings reflections;
    ReflectionProbeSettings probes;
    GlobalIlluminationSettings globalIllumination;
    CausticSettings caustics;
    SunShaftSettings sunShafts;
    Wind wind;
    ReverbSettings reverb; ///< the echo outside every ReverbZone
};

class Scene {
public:
    explicit Scene(GpuScene& gpu);
    ~Scene();
    Scene(const Scene&) = delete;
    Scene& operator=(const Scene&) = delete;

    [[nodiscard]] GpuScene& gpu() { return gpu_; }
    /// @brief The EnTT registry, for app components and views. Engine components must be
    /// changed through the Scene (see components.hpp).
    [[nodiscard]] entt::registry& registry() { return registry_; }
    [[nodiscard]] const entt::registry& registry() const { return registry_; }

    // -- Entities -------------------------------------------------------------------
    /// @brief New entity with Name, Transform, Hierarchy and WorldTransform.
    Entity createEntity(std::string_view name = {}, Entity parent = kNullEntity, const Transform& transform = {});
    /// @brief Destroy the entity and all of its descendants.
    void destroyEntity(Entity entity);
    [[nodiscard]] bool valid(Entity entity) const;
    /// @brief An entity with this name (the first one created, if several), or kNullEntity.
    [[nodiscard]] Entity find(std::string_view name) const;
    [[nodiscard]] const std::string& name(Entity entity) const;
    void setName(Entity entity, std::string_view name);
    [[nodiscard]] usize entityCount() const;

    // -- Hierarchy ------------------------------------------------------------------
    /// @brief Re-parent `child` (kNullEntity makes it a root). With `keepWorldTransform`,
    /// its local transform is adjusted so it does not move. Cycles are refused.
    bool setParent(Entity child, Entity parent, bool keepWorldTransform = true);
    [[nodiscard]] Entity parent(Entity entity) const;
    [[nodiscard]] std::span<const Entity> children(Entity entity) const;
    [[nodiscard]] std::vector<Entity> roots() const;

    // -- Transforms -----------------------------------------------------------------
    [[nodiscard]] const Transform& transform(Entity entity) const;
    void setTransform(Entity entity, const Transform& transform);
    void setPosition(Entity entity, const glm::vec3& position);
    void setRotation(Entity entity, const glm::quat& rotation);
    void setScale(Entity entity, const glm::vec3& scale);
    /// @brief Rotate so that -Z points at `target` (world space), keeping the position.
    void lookAt(Entity entity, const glm::vec3& target, const glm::vec3& up = {0.f, 1.f, 0.f});
    /// @brief Current local-to-world matrix (computed from the hierarchy if needed).
    [[nodiscard]] glm::mat4 worldMatrix(Entity entity) const;
    [[nodiscard]] glm::vec3 worldPosition(Entity entity) const;
    /// @brief Set the world transform; the local transform is derived from the parent's.
    void setWorldMatrix(Entity entity, const glm::mat4& world);

    // -- Components -----------------------------------------------------------------
    /// @brief Modify an engine component in place and mark it changed:
    /// `scene.patch<iroha::Light>(e, [](iroha::Light& l) { l.intensity = 5.f; });`
    template <class T, class... Func>
    decltype(auto) patch(Entity entity, Func&&... func) {
        return registry_.patch<T>(entity, std::forward<Func>(func)...);
    }

    /// @brief Add or replace the entity's MeshRenderer.
    void setMesh(Entity entity, MeshHandle mesh, MaterialHandle material = {});
    void removeMesh(Entity entity);
    /// @brief Add or replace the entity's Skin (it deforms the entity's skinned mesh).
    void setSkin(Entity entity, Skin skin);
    /// @brief Remove the entity's Skin; its mesh returns to the bind pose.
    void removeSkin(Entity entity);
    /// @brief Add or replace the entity's MorphWeights.
    void setMorphWeights(Entity entity, std::vector<f32> weights);
    /// @brief Add or replace the entity's Light.
    void setLight(Entity entity, const Light& light);
    void removeLight(Entity entity);
    /// @brief New entity with a Light.
    Entity createLight(std::string_view name, const Light& light, const Transform& transform = {},
                       Entity parent = kNullEntity);
    /// @brief Add or replace the entity's FogVolume.
    void setFogVolume(Entity entity, const FogVolume& volume);
    void removeFogVolume(Entity entity);
    /// @brief Add or replace the entity's ReflectionProbe.
    void setReflectionProbe(Entity entity, const ReflectionProbe& probe);
    void removeReflectionProbe(Entity entity);
    /// @brief New entity with a ReflectionProbe; the transform's scale is its size in meters.
    Entity createReflectionProbe(std::string_view name, const ReflectionProbe& probe, const Transform& transform = {},
                                 Entity parent = kNullEntity);
    /// @brief New entity with a FogVolume; the transform's scale is its size in meters.
    Entity createFogVolume(std::string_view name, const FogVolume& volume, const Transform& transform = {},
                           Entity parent = kNullEntity);

    // -- Sound ----------------------------------------------------------------------
    /// @brief Play the scene's SoundSources with this Audio and hear it from the listener
    /// (nullptr: silent). It must outlive the Scene, or be taken away first.
    void setAudio(Audio* audio);
    [[nodiscard]] Audio* audio() const { return audio_; }
    /// @brief The entity that hears (ears toward its -Z, like a camera). kNullEntity, the
    /// default: the active camera.
    void setListener(Entity entity) { listener_ = entity; }
    [[nodiscard]] Entity listener() const { return listener_; }
    /// @brief Add or replace the entity's SoundSource.
    void setSoundSource(Entity entity, const SoundSource& source);
    void removeSoundSource(Entity entity);
    /// @brief New entity with a SoundSource.
    Entity createSoundSource(std::string_view name, const SoundSource& source, const Transform& transform = {},
                             Entity parent = kNullEntity);

    /// @brief Add or replace the entity's ReverbZone.
    void setReverbZone(Entity entity, const ReverbZone& zone);
    void removeReverbZone(Entity entity);
    /// @brief New entity with a ReverbZone; the transform's scale is its size in meters.
    Entity createReverbZone(std::string_view name, const ReverbZone& zone, const Transform& transform = {},
                            Entity parent = kNullEntity);
    /// @brief The echo at a point (world space), blended from the zones there.
    [[nodiscard]] ReverbSettings reverbAt(const glm::vec3& position) const;

    // -- Physics --------------------------------------------------------------------
    /// @brief Make the scene's RigidBodies and CharacterControllers solid with this Physics
    /// (nullptr: no more). It must outlive the Scene, or be taken away first.
    void setPhysics(Physics* physics);
    [[nodiscard]] Physics* physics() const { return physics_; }
    /// @brief Add or replace the entity's RigidBody. It becomes solid in the next stepPhysics.
    void setRigidBody(Entity entity, const BodyDesc& desc);
    void removeRigidBody(Entity entity);
    /// @brief Add or replace the entity's CharacterController.
    void setCharacter(Entity entity, const CharacterDesc& desc);
    void removeCharacter(Entity entity);
    /// @brief What the character of this entity does now (nullptr: it has none).
    [[nodiscard]] CharacterInput* characterInput(Entity entity);
    /// @brief Add or replace the entity's Vehicle: it needs a Dynamic RigidBody too. `wheels`: the entities
    /// that show its wheels, which then steer, roll and spring.
    void setVehicle(Entity entity, const VehicleDesc& desc, std::vector<Entity> wheels = {});
    /// @brief The body stays, and the wheels go back to where they were at rest.
    void removeVehicle(Entity entity);
    /// @brief What the driver of this vehicle does now (nullptr: it is none).
    [[nodiscard]] VehicleInput* vehicleInput(Entity entity);
    /// @brief Its vehicle, once made by stepPhysics: for Physics::state and wheel.
    [[nodiscard]] VehicleHandle vehicle(Entity entity) const;
    /// @brief Position, radius and width of a wheel, from the meshes of `wheel` and all below it; the
    /// rest as in WheelDesc. `wheel` is an entity below `vehicle`, e.g. a node of its model.
    [[nodiscard]] WheelDesc measureWheel(Entity vehicle, Entity wheel) const;
    /// @brief Its body, once made: for forces, joints and queries. Of a character, too.
    [[nodiscard]] BodyHandle body(Entity entity) const;
    /// @brief The entity with this body, or kNullEntity: for contacts and ray hits.
    [[nodiscard]] Entity entityOf(BodyHandle body) const;
    /// @brief Bring entities you moved to the Physics and step it. Call from onFixedUpdate.
    void stepPhysics(f32 dt);
    /// @brief Move the entities to where their bodies are, between the last two steps
    /// (alpha = time().interpolationAlpha). Once per frame, before update().
    void applyPhysics(f32 alpha = 1.f);

    // -- Cameras --------------------------------------------------------------------
    Entity createCamera(std::string_view name, const Camera& camera = {}, const Transform& transform = {},
                        Entity parent = kNullEntity);
    /// @brief The camera Scene::view renders from. The first camera created becomes active.
    void setActiveCamera(Entity camera);
    [[nodiscard]] Entity activeCamera() const { return activeCamera_; }
    /// @brief Every entity with a Camera, in creation order.
    [[nodiscard]] std::vector<Entity> cameras() const;

    // -- Models ---------------------------------------------------------------------
    /// @brief Create entities for a model uploaded with GpuScene::uploadModel: a root
    /// entity (named after the model, with `transform`) and one child per glTF node, with
    /// MeshRenderer, Skin, MorphWeights, Light and Camera components (joints are the
    /// entities of the skin's joint nodes). If the model has animations, the root gets an
    /// Animator (see playAnimation). Returns the root. Destroy the root
    /// before calling GpuScene::destroyModel.
    Entity instantiate(ModelHandle model, const Transform& transform = {}, Entity parent = kNullEntity);

    // -- Animation (see animation.hpp) ----------------------------------------------------
    /// @brief Play a clip on an instance of a model (the root `instantiate` returned),
    /// cross-fading from what plays now. Already playing: it goes on, taking over loop, speed and
    /// weight. False if the entity has no Animator or the model no such clip.
    bool playAnimation(Entity entity, std::string_view clip, const AnimationPlay& how = {});
    /// @brief The same with a clip of your own (channels name the model's nodes by index).
    bool playAnimation(Entity entity, std::shared_ptr<const AnimationClip> clip, const AnimationPlay& how = {});
    /// @brief Fade a clip (empty = all) out, back to the others or the rest pose. False if it
    /// was not playing.
    bool stopAnimation(Entity entity, std::string_view clip = {}, f32 fadeSeconds = 0.2f);
    /// @brief A playing clip's state, to read or edit (time, speed, weight), or nullptr. Valid until
    /// the next call that plays, stops or animates.
    [[nodiscard]] AnimationState* animation(Entity entity, std::string_view clip);
    /// @brief Advance every Animator by `dt` seconds and pose its entities. Call before
    /// update(), after your own changes to the same transforms. With 0, edits of the states show.
    void animate(f32 dt);

    // -- Frame ------------------------------------------------------------------------
    /// @brief Propagate changed transforms, push changed meshes, lights and fog volumes to
    /// the GpuScene, pose skinned and morphed meshes from their joints and weights, and move
    /// the listener and the sound sources. Call once per frame before rendering.
    void update();
    /// @brief A SceneView from the active camera (identity when there is none), with the
    /// scene's settings. Adjust it (debug view, culling) before GpuScene::addPasses.
    [[nodiscard]] SceneView view(f32 aspect) const;
    /// @brief view() for a specific camera entity.
    [[nodiscard]] SceneView view(Entity camera, f32 aspect) const;

    SceneSettings settings;

private:
    void onTransformChanged(entt::registry& r, Entity e);
    void onMeshChanged(entt::registry& r, Entity e);
    void onMeshDestroyed(entt::registry& r, Entity e);
    void onLightChanged(entt::registry& r, Entity e);
    void onLightDestroyed(entt::registry& r, Entity e);
    void onFogChanged(entt::registry& r, Entity e);
    void onFogDestroyed(entt::registry& r, Entity e);
    void onProbeChanged(entt::registry& r, Entity e);
    void onProbeDestroyed(entt::registry& r, Entity e);
    void onCameraCreated(entt::registry& r, Entity e);
    void onCameraDestroyed(entt::registry& r, Entity e);
    void refreshWorld(Entity e, const glm::mat4& parentWorld);
    void syncMesh(Entity e);
    void syncLight(Entity e);
    void syncFogVolume(Entity e);
    void syncReflectionProbe(Entity e);
    void onSoundDestroyed(entt::registry& r, Entity e);
    void updateSounds();
    void onRigidBodyDestroyed(entt::registry& r, Entity e);
    void onCharacterDestroyed(entt::registry& r, Entity e);
    void onVehicleDestroyed(entt::registry& r, Entity e);
    void syncVehicles();
    void poseWheels(f32 alpha);
    [[nodiscard]] glm::mat4 matrixBelow(Entity ancestor, Entity e) const;
    void updateTransforms();
    [[nodiscard]] BodyPose bodyPose(Entity e, glm::vec3& scale) const;
    void placeInWorld(Entity e, const BodyPose& pose, bool rotate);
    void syncRigidBody(Entity e, f32 dt);
    void poseSkins();
    void applyMorphWeights();
    void applyAnimator(Animator& animator);

    GpuScene& gpu_;
    entt::registry registry_;
    Entity activeCamera_ = kNullEntity;
    Audio* audio_ = nullptr;
    Physics* physics_ = nullptr;
    Entity listener_ = kNullEntity;
    std::vector<Entity> cameraOrder_;
};

} // namespace iroha
