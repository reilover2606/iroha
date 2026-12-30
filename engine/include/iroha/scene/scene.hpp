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
#include "iroha/scene/damage.hpp"
#include "iroha/scene/garment.hpp"
#include "iroha/scene/ragdoll.hpp"
#include "iroha/scene/rail.hpp"

#include <entt/entity/registry.hpp>

#include <functional>
#include <initializer_list>
#include <memory>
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
    CloudSettings clouds;
    Wind wind;
    ReverbSettings reverb; ///< the echo outside every ReverbZone
    /// The wind on Cloths, m/s at a point in the world, in place of `wind` with its gusts: for lee sides, fans, and rooms (return 0),
    /// or to keep gusts in step with SceneView::time: windAt(wind, {p.x, p.z}, time).
    std::function<glm::vec3(const glm::vec3& point)> windField;
};

class GroundEffects;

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
    /// @brief Destroy the entity and all of its descendants, and what fell off of it (setDamage).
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
    /// @brief Add or replace the vehicle's lamps. Switch them with vehicleLights(entity)->on, highBeam and
    /// indicator; brake and reverse lights follow the Vehicle. update() shows it.
    void setVehicleLights(Entity vehicle, std::vector<VehicleLamp> lamps);
    void removeVehicleLights(Entity vehicle);
    [[nodiscard]] VehicleLights* vehicleLights(Entity vehicle);
    /// @brief Crashes damage this entity, whose RigidBody is Dynamic, from the next stepPhysics on. See Damage; of a
    /// Vehicle, its wheels, engine and VehicleLights break, too. What bends is Dentable.
    void setDamage(Entity entity, DamageDesc desc = {});
    void removeDamage(Entity entity);
    [[nodiscard]] const Damage* damage(Entity entity) const;
    /// @brief The mesh that this entity draws can be dented. The data is kept: share it among cars of a kind.
    void setDentable(Entity entity, std::shared_ptr<const MeshData> mesh);
    /// @brief All meshes of an instance of `model` that are neither skinned nor morphed. Returns how many.
    u32 setDentable(Entity root, const ModelData& model);
    /// @brief As new: dents out, parts back on.
    void repair(Entity entity);
    /// @brief A blow by hand, e.g. of an explosion: `depth` meters of dent at a point in the world, pushed along `into`.
    void hitDamage(Entity entity, const glm::vec3& point, const glm::vec3& into, f32 depth, f32 radius = 0.3f);
    /// @brief What broke in the steps before the last update(), or since it.
    [[nodiscard]] std::span<const DamageEvent> damageEvents() const { return damageEvents_; }
    /// @brief Of these, the ones of the last stepPhysics (and of hitDamage before it): to read after each step.
    [[nodiscard]] std::span<const DamageEvent> stepDamageEvents() const { return std::span(damageEvents_).subspan(damageStep_, damageStepEnd_ - damageStep_); }
    /// @brief Sparks, bits of glass and paint, and the smoke of weak engines: once per frame, after update().
    void showDamage(GroundEffects& effects, f32 deltaTime) const;

    // -- Trains (see railway.hpp and rail.hpp) ----------------------------------------------
    /// @brief The tracks that RailCars run on (nullptr: no more). It must have been made with this scene's Physics and outlive
    /// the Scene, or be taken away first. stepPhysics steps it.
    void setRailway(Railway* railway);
    [[nodiscard]] Railway* railway() const { return railway_; }
    /// @brief Add or replace the entity's RailCar: from the next stepPhysics on it stands at `place`. Give it a Kinematic RigidBody
    /// first if it should be solid. `parts` are entities below it that turn.
    void setRailCar(Entity entity, const RailCarDesc& desc, const RailPosition& place, RailCarParts parts = {});
    void removeRailCar(Entity entity);
    /// @brief What the driver in this car does now (nullptr: it is no rail car).
    [[nodiscard]] RailInput* railInput(Entity entity);
    /// @brief Its car, once made by stepPhysics: for Railway::state, train, couple.
    [[nodiscard]] RailCarHandle railCar(Entity entity) const;
    [[nodiscard]] Entity entityOf(RailCarHandle car) const;
    /// @brief Length, width, height of the rails, bogies and size of the wheels, from the meshes below `car` and of its
    /// `wheels` (each wheel or axle an entity); the rest as in RailCarDesc.
    [[nodiscard]] RailCarDesc measureRailCar(Entity car, std::span<const Entity> wheels, const glm::vec3& forward = {0.f, 0.f, -1.f}) const;
    /// @brief New entities that show a track, with the blades of its switches: make those first. kNullEntity if there is no such track.
    /// The meshes go with the entities; the track does not.
    Entity createTrack(std::string_view name, TrackHandle track, const RailTrackLook& look = {}, Entity parent = kNullEntity);

    // -- Cloth ----------------------------------------------------------------------
    /// @brief New entity with a Cloth of this mesh, drawn with `material` (a double-sided one). `desc.vertices` and `desc.indices`
    /// come from the mesh: clothSheet(), or any other.
    Entity createCloth(std::string_view name, const MeshData& mesh, ClothDesc desc, MaterialHandle material = {}, const Transform& transform = {},
                       Entity parent = kNullEntity, std::vector<ClothTie> ties = {});
    /// @brief Add or replace the entity's Cloth. It hangs from the next stepPhysics on. To be seen, the entity needs a mesh from
    /// GpuScene::createDynamicMesh with the same vertices.
    void setCloth(Entity entity, const ClothDesc& desc, std::vector<ClothTie> ties = {});
    void removeCloth(Entity entity);
    /// @brief Its cloth, once made by stepPhysics: for Physics::pin, state and so on.
    [[nodiscard]] ClothHandle cloth(Entity entity) const;
    /// @brief The entity with this cloth, or kNullEntity: for RayHit::cloth.
    [[nodiscard]] Entity entityOf(ClothHandle cloth) const;

    // -- Clothes (see garment.hpp) ----------------------------------------------------------
    /// @brief The mesh of the node `garment` of a model becomes cloth, worn over those of the nodes `bodies`. `root` is what instantiate
    /// returned for the same model. Bodies may be clothes that were dressed before, too. Returns how many meshes (glTF primitives) it is; 0, with a log, if there is none of that name.
    u32 dress(Entity root, const ModelData& model, std::string_view garment, std::span<const std::string_view> bodies, const GarmentDesc& desc = {});
    u32 dress(Entity root, const ModelData& model, std::string_view garment, std::initializer_list<std::string_view> bodies, const GarmentDesc& desc = {}) {
        return dress(root, model, garment, std::span<const std::string_view>(bodies.begin(), bodies.size()), desc);
    }
    /// @brief The same for any entity that draws `mesh`, which must have a skin or morph targets in the GpuScene. Its surfaces are in `desc.on`.
    void setGarment(Entity entity, std::shared_ptr<const MeshData> mesh, GarmentDesc desc = {});
    void removeGarment(Entity entity);
    /// @brief Let Garments lie on this entity's mesh, as it is posed and morphed. Null: no longer.
    void setClothSurface(Entity entity, std::shared_ptr<const MeshData> mesh);
    /// @brief Its cloth, while it is stepped: for Physics::state, setCollide, addClothImpulse.
    [[nodiscard]] ClothHandle garmentCloth(Entity entity) const;
    /// @brief Step clothes by yourself, for editors: `steps` times `dt` seconds on the pose of now. Before update(), which draws them, and
    /// steps them only by what stepPhysics went on.
    void stepGarments(f32 dt, u32 steps = 1);

    // -- Ragdolls (see ragdoll.hpp) ---------------------------------------------------------
    /// @brief Let this model (the root `instantiate` returned) go limp when told to. Without `desc.parts` they are
    /// measured now, from its skeleton at rest and its skin. False (with a log) if it has no bones.
    bool setRagdoll(Entity entity, RagdollDesc desc = {});
    void removeRagdoll(Entity entity);
    /// @brief `how` with its parts filled in: hips, back, head, arms and legs by the usual names of bones, anything else by
    /// size. Reuse it for other instances of the model, or change it: parts, limits, masses.
    [[nodiscard]] RagdollDesc measureRagdoll(Entity entity, RagdollDesc how = {}) const;
    /// @brief From animation to falling, at once: the bodies are there when it returns, for impulses. Again, for another
    /// bone: more of it. False if it has no Ragdoll, no such part, or there is no Physics.
    bool goLimp(Entity entity, const RagdollFall& how = {});
    /// @brief Back to the animation within `seconds`. If all of it was limp, the entity stands where the hips lie,
    /// turned to RagdollState::facing. False if it was not limp.
    bool recover(Entity entity, f32 seconds = 0.5f);
    [[nodiscard]] RagdollState ragdollState(Entity entity) const;
    /// @brief The body of a bone, while there is one (empty: of the hips). A bone too small for one of its own, like
    /// a finger, stands for the part it belongs to, here and in RagdollFall.
    [[nodiscard]] BodyHandle ragdollBody(Entity entity, std::string_view bone = {}) const;
    /// @brief All of them, e.g. for QueryFilter::ignoreAlso.
    [[nodiscard]] std::vector<BodyHandle> ragdollBodies(Entity entity) const;
    /// @brief The bone with this body, or kNullEntity. entityOf gives the model it belongs to.
    [[nodiscard]] Entity boneOf(BodyHandle body) const;

    /// @brief Its body, once made: for forces, joints and queries. Of a character, too, and the hips' of a ragdoll.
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
    void onRagdollDestroyed(entt::registry& r, Entity e);
    void onClothDestroyed(entt::registry& r, Entity e);
    [[nodiscard]] BodyHandle bodyAbove(Entity e) const;
    void onGarmentDestroyed(entt::registry& r, Entity e);
    void onClothSurfaceDestroyed(entt::registry& r, Entity e);
    [[nodiscard]] std::vector<glm::mat4> jointsOf(Entity e) const;
    [[nodiscard]] std::vector<ClothBodyHandle> bodiesUnder(const Garment& g) const;
    void makeGarment(Entity e, Garment& g, std::vector<glm::vec3> start);
    void wearGarments(f32 dt);
    void askWind();
    void makeCloth(Entity e, Cloth& c);
    void syncCloths(f32 dt);
    void drawCloths();
    void dropRagdollBodies(Ragdoll& r);
    bool makeRagdollBodies(Entity e, Ragdoll& r);
    void makeRagdollJoint(Ragdoll& r, Ragdoll::Bone& bone);
    void readRagdoll(Ragdoll& r);
    void driveRagdoll(Ragdoll& r);
    void syncRagdolls();
    void settleRagdolls(f32 dt);
    void poseRagdolls();
    void poseRagdoll(Entity e, Ragdoll& r);
    void trackRagdolls();
    [[nodiscard]] i32 ragdollPart(const Ragdoll& r, std::string_view bone) const;
    [[nodiscard]] bool wholeLimp(Entity e) const;
    [[nodiscard]] f64 drawnTime() const { return physicsTime_ - (1.0 - physicsAlpha_) * physicsStep_; }
    void syncVehicles();
    void poseWheels(f32 alpha);
    void onRailCarDestroyed(entt::registry& r, Entity e);
    void onOwnMeshDestroyed(entt::registry& r, Entity e);
    void forgetRailCars();
    void readyRailCar(Entity e, RailCar& c);
    void stepRailway(f32 dt);
    void poseRailCars(f32 alpha);
    void onVehicleLightsDestroyed(entt::registry& r, Entity e);
    void makeVehicleLights(Entity e, VehicleLights& l);
    void lightVehicles();
    void onDamageDestroyed(entt::registry& r, Entity e);
    void onDentableDestroyed(entt::registry& r, Entity e);
    void forgetDamage();
    void readyDamage();
    void takeDamage(f32 dt);
    void strikeDamage(Entity e, const glm::vec3& at, const glm::vec3& into, f32 depth, f32 radius, StepSurface surface);
    void loseDamagePart(Entity e, Entity part, Damage::Part& state, const BodyDesc& desc);
    void undent(Entity e);
    [[nodiscard]] glm::vec3 enginePlace(Entity e) const;
    void drawDents();
    [[nodiscard]] bool boxBelow(Entity e, const glm::mat4& to, glm::vec3& low, glm::vec3& high) const;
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
    Railway* railway_ = nullptr;
    std::vector<CollisionGeometryHandle> trackShapes_; ///< until their bodies are made
    f64 wornTime_ = 0.0;     ///< drawnTime that clothes were stepped to
    bool clothWind_ = false; ///< the Physics asks this scene for the wind
    f64 physicsTime_ = 0.0;   ///< s stepped so far
    f32 physicsStep_ = 0.f, physicsAlpha_ = 1.f; ///< of the last stepPhysics and applyPhysics
    Entity listener_ = kNullEntity;
    std::vector<Entity> cameraOrder_;
    std::vector<DamageEvent> damageEvents_;
    usize damageSeen_ = 0;                 ///< how many there were at the last update(): the next step forgets them
    usize damageStep_ = 0, damageStepEnd_ = 0; ///< those of the last step
};

} // namespace iroha
