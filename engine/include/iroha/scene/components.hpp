#pragma once

/// @file components.hpp
/// @brief The engine's ECS components. Entities are EnTT entities; Scene creates them
/// with Name, Transform, Hierarchy and WorldTransform, and keeps MeshRenderer, Skin,
/// MorphWeights, Light, FogVolume and ReflectionProbe in sync with the GpuScene,
/// SoundSource with the Audio, and RigidBody, CharacterController and Vehicle with the Physics.
///
/// Edit Transform, MeshRenderer, Light, FogVolume, ReflectionProbe and Camera through Scene's setters or
/// `Scene::patch<T>(entity, fn)`, so the scene sees the change. Writing to a component
/// reference from `registry().get<T>()` bypasses change tracking.

#include "iroha/audio/audio.hpp"
#include "iroha/core/types.hpp"
#include "iroha/physics/physics.hpp"
#include "iroha/render/gpu_scene.hpp"

#include <entt/entity/entity.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/mat4x4.hpp>
#include <glm/vec3.hpp>

#include <limits>
#include <string>
#include <vector>

namespace iroha {

using Entity = entt::entity;
inline constexpr Entity kNullEntity = entt::null;

struct Name {
    std::string value;
};

/// @brief Local transform, relative to the parent entity (or the world for roots).
struct Transform {
    glm::vec3 position{0.f};
    glm::quat rotation{1.f, 0.f, 0.f, 0.f}; ///< w, x, y, z
    glm::vec3 scale{1.f};

    [[nodiscard]] glm::mat4 matrix() const;
    /// @brief Decompose a TRS matrix (shear is dropped).
    [[nodiscard]] static Transform fromMatrix(const glm::mat4& m);
    /// @brief Rotation from Euler angles in radians (pitch about X, yaw about Y, roll
    /// about Z, applied in Y-X-Z order: yaw, then pitch, then roll).
    [[nodiscard]] static glm::quat fromEuler(const glm::vec3& pitchYawRoll);
    /// @brief Inverse of fromEuler: (pitch, yaw, roll) in radians.
    [[nodiscard]] static glm::vec3 toEuler(const glm::quat& rotation);
    [[nodiscard]] glm::vec3 forward() const { return rotation * glm::vec3(0.f, 0.f, -1.f); }
    [[nodiscard]] glm::vec3 right() const { return rotation * glm::vec3(1.f, 0.f, 0.f); }
    [[nodiscard]] glm::vec3 up() const { return rotation * glm::vec3(0.f, 1.f, 0.f); }
};

/// @brief Parent and children. Maintained by Scene (use Scene::setParent).
struct Hierarchy {
    Entity parent = kNullEntity;
    std::vector<Entity> children;
};

/// @brief Local-to-world matrix. Maintained by Scene::update (read-only for apps).
struct WorldTransform {
    glm::mat4 matrix{1.f};
};

/// @brief Draws a mesh at the entity's world transform.
struct MeshRenderer {
    MeshHandle mesh;
    MaterialHandle material; ///< invalid = the GpuScene's default material
    bool visible = true;
    bool castShadows = true;
    bool visibleToCamera = true;      ///< false: only its shadow, and in mirrors (GpuScene::setVisibleToCamera)
    bool visibleInReflections = true; ///< in ray-traced reflections

    // Managed by Scene.
    InstanceHandle instance;
    MeshHandle syncedMesh;
};

/// @brief Deforms the entity's skinned mesh (its MeshRenderer) by joint entities.
/// Scene::update poses the mesh's instance from the joints' world transforms every frame:
/// joint j's matrix is inverse(entity world) * world(joints[j]) * inverseBindMatrices[j],
/// so moving the whole rig moves the instance without re-skinning, and turning a joint
/// re-poses the vertices on the GPU. Scene::instantiate adds one to each skinned mesh of a
/// glTF model; animate by editing the joints' Transforms.
struct Skin {
    std::vector<Entity> joints;                 ///< kNullEntity = the joint keeps its bind pose
    std::vector<glm::mat4> inverseBindMatrices; ///< one per joint (missing = identity)
    /// Per joint, the outermost of the vertices that move with it, in its space: for ragdolls. May be empty.
    std::vector<std::vector<glm::vec3>> outlines;
};

/// @brief Weights of the morph targets (blend shapes) of the entity's mesh, one per target
/// (GpuScene::meshMorphTargets lists them). Scene::update hands them to the mesh's
/// instance every frame (unchanged weights cost nothing), so edit them freely, through
/// `patch` or the registry. Scene::instantiate adds one to each glTF mesh with targets,
/// holding the node's weights or the mesh's defaults.
struct MorphWeights {
    std::vector<f32> weights;
};

/// @brief A light at the entity's position. Spot and directional lights shine along
/// the entity's forward axis (-Z), like glTF lights.
struct Light {
    LightType type = LightType::Point;
    glm::vec3 color{1.f};
    f32 intensity = 10.f;           ///< candela (point, spot) or lux (directional)
    f32 range = 0.f;                ///< 0 = derived from intensity
    f32 innerConeAngle = 0.f;       ///< spot, radians
    f32 outerConeAngle = 0.785398f; ///< spot, radians
    bool castShadows = false;
    f32 sourceRadius = 0.f;         ///< visible emitter radius, meters (LightDesc::sourceRadius)

    // Managed by Scene.
    LightHandle handle;
};

/// @brief A local fog volume (see FogVolumeDesc): a box or ellipsoid of size 1 m at the
/// entity's world transform, so the entity's scale is the volume's size in meters.
/// Drawn while the view's volumetric fog (SceneSettings::fog) is enabled.
struct FogVolume {
    FogVolumeShape shape = FogVolumeShape::Box;
    f32 density = 0.5f;       ///< extinction coefficient (1/m)
    glm::vec3 albedo{1.f};
    glm::vec3 emission{0.f};  ///< cd/m² added per meter
    f32 edgeFade = 0.25f;     ///< fraction of the size over which density fades out
    bool visible = true;

    // Managed by Scene.
    FogVolumeHandle handle;
};

/// @brief A sound at the entity's position, moving with it. Played by Scene::update once the
/// scene has an Audio (Scene::setAudio). Edit it freely, through `patch` or the registry:
/// volume, pitch and distances follow while it plays; bus and loop count from the next start.
struct SoundSource {
    SoundHandle sound;
    AudioBus bus = AudioBus::Effects;
    f32 volume = 1.f;
    f32 pitch = 1.f;
    bool loop = true;
    /// Set it to start or stop. A sound that does not loop sets it back to false at its end.
    bool playing = true;
    f32 fade = 0.05f;         ///< seconds, at start and stop
    f32 minDistance = 1.f;    ///< as in SoundPlay
    f32 maxDistance = 60.f;
    f32 rolloff = 1.f;
    f32 reverb = 1.f;
    f32 doppler = 1.f;
    i32 priority = 0;

    // Managed by Scene.
    VoiceHandle voice;
    SoundHandle syncedSound;
};

enum class ReverbZoneShape : u8 { Box, Ellipsoid };

/// @brief A space with an echo of its own, for a scene with an Audio: a box or ellipsoid of size
/// 1 m at the entity's world transform, so the entity's scale is its size in meters. Heard while
/// the listener is inside; outside all zones, SceneSettings::reverb is.
struct ReverbZone {
    ReverbSettings reverb = ReverbSettings::hall();
    ReverbZoneShape shape = ReverbZoneShape::Box;
    f32 blendDistance = 1.f; ///< meters outside it over which it fades
    i32 priority = 0;        ///< higher over lower; equal: smaller over larger
    bool enabled = true;
};

/// @brief The entity is solid, for a scene with a Physics. A Dynamic one is moved by it; a
/// Static or Kinematic one goes where you put the entity. Setting a Dynamic entity's transform puts
/// it there at once. The entity's scale is the body's. To change `desc`, call Scene::setRigidBody
/// again, or the Physics with `body`.
struct RigidBody {
    /// Its position, rotation, scale and userData come from the entity. No shapes = a box around
    /// the entity's mesh.
    BodyDesc desc;

    // Managed by Scene.
    BodyHandle body;
    BodyPose synced;
    glm::vec3 syncedScale{1.f};
    bool failed = false; ///< the body could not be made (see the log)
};

/// @brief The entity walks, for a scene with a Physics: its position is that of the feet, its
/// rotation is yours. Setting the position puts it there at once.
struct CharacterController {
    CharacterDesc desc;   ///< its position and userData come from the entity
    CharacterInput input; ///< what it does; edit it freely. `jump` returns to 0 once taken

    // Managed by Scene.
    CharacterHandle character;
    glm::vec3 synced{0.f};
    bool failed = false;
};

/// @brief The entity drives, for a scene with a Physics: beside a Dynamic RigidBody, whose shapes are the
/// chassis without the wheels.
struct Vehicle {
    VehicleDesc desc;
    VehicleInput input;         ///< what the driver does; edit it freely
    /// What to draw as the wheels, in the order of desc.wheels: entities below this one, standing
    /// as at rest when the vehicle is made. kNullEntity (or a shorter list): none.
    std::vector<Entity> wheels;

    // Managed by Scene.
    VehicleHandle vehicle;
    std::vector<BodyPose> rest;  ///< of each wheel entity, in the vehicle's space
    std::vector<BodyPose> drawn; ///< the wheels' poses as last applied
    bool failed = false;
};

enum class VehicleLampKind : u8 { Head, Tail, Reverse, Left, Right };

/// @brief One lamp of a vehicle: something of its model that lights up, and the light it gives.
struct VehicleLamp {
    VehicleLampKind kind = VehicleLampKind::Head;
    Entity entity = kNullEntity; ///< below the vehicle; it and the meshes below it glow. kNullEntity: see `position`
    glm::vec3 position{0.f};     ///< in the vehicle's space, for a lamp that is no entity of its own: gives light, does not glow
    glm::vec3 color{-1.f};       ///< below 0 = as usual for the kind: white, red, amber
    f32 glow = -1.f;             ///< emissive strength of the lit lamp; below 0 = by kind
    f32 intensity = -1.f;        ///< candela it throws; 0 = only glows, below 0 = by kind (a low beam 4000)
    bool castShadows = false;    ///< of its beam: for the headlights of the player's car
    bool broken = false;         ///< stays dark
};

enum class VehicleIndicator : u8 { Off, Left, Right, Hazard };

/// @brief The lamps of a vehicle. Tail lamps brighten with its brakes and reverse lamps follow the gear by themselves.
struct VehicleLights {
    std::vector<VehicleLamp> lamps;
    bool on = false;       ///< head and tail lamps
    bool highBeam = false;
    VehicleIndicator indicator = VehicleIndicator::Off;

    // Managed by Scene.
    struct Glowing {
        Entity entity = kNullEntity;
        MaterialHandle off, dim, lit;
        u32 lamp = 0;
    };
    std::vector<Glowing> glowing;
    std::vector<Entity> beams; ///< one per lamp, or kNullEntity
    std::vector<f32> levels;   ///< of each lamp, as last shown
    bool made = false;
};

/// @brief A vertex of a Cloth that another entity holds.
struct ClothTie {
    u32 vertex = 0;
    Entity entity = kNullEntity;
    f32 breakForce = std::numeric_limits<f32>::infinity(); ///< N
};

/// @brief The entity is cloth, for a scene with a Physics. Its mesh, a dynamic one with the same vertices, follows;
/// Scene::createCloth makes both. The entity itself stays where it is: what the cloth hangs on goes with it. Its scale counts
/// when the cloth is made. To change `desc`, call Scene::setCloth again, or the Physics with `cloth`.
struct Cloth {
    /// Its position, rotation, scale and userData come from the entity. Pins without a body are held by the RigidBody
    /// of the entity or of one above it (a sail pulls its ship), and else go with the entity.
    ClothDesc desc;
    std::vector<ClothTie> ties;  ///< held by others: by their bodies in the same way, else they go with them (the bone of a hand)
    std::vector<glm::vec2> uvs;  ///< of each vertex, for the tangents that normal maps need. Empty: none
    bool pulls = true;           ///< false: it goes with bodies without pulling on them

    // Managed by Scene.
    ClothHandle cloth;
    struct Follow {
        u32 vertex = 0;
        Entity entity = kNullEntity;
        glm::vec3 at{0.f}; ///< in its space
    };
    std::vector<Follow> follows;
    BodyPose synced;
    MeshHandle ownMesh;
    InstanceHandle instance;   ///< drawn last, and where the entity was
    glm::mat4 drawnFrom{0.f};
    bool resting = false;      ///< asleep, and drawn so
    bool failed = false;
};

/// @brief A local reflection probe (see ReflectionProbeDesc): a box or ellipsoid of size
/// 1 m at the entity's world transform, so the entity's scale is the volume's size in
/// meters. Captured from the volume's center plus `captureOffset`; captured again when the
/// entity moves (or through GpuScene::captureReflectionProbe with `handle`).
struct ReflectionProbe {
    ReflectionProbeShape shape = ReflectionProbeShape::Box;
    glm::vec3 captureOffset{0.f}; ///< meters, world axes
    f32 blendDistance = 0.5f;     ///< meters outside the volume over which the weight fades
    f32 intensity = 1.f;
    f32 captureDistance = 100.f;  ///< meters: far plane, sun shadow and light reach of the capture
    i32 priority = 0;             ///< higher first; equal: smaller first
    bool parallax = true;
    bool visible = true;          ///< false: removed from the GpuScene

    // Managed by Scene.
    ReflectionProbeHandle handle;
};

enum class Projection : u8 { Perspective, Orthographic };

/// @brief A camera looking down the entity's -Z axis. Scene::setActiveCamera picks the
/// one Scene::view renders from.
///
/// It is a physical camera: aperture, shutter speed and ISO give its exposure (EV100),
/// which PostProcess uses in manual exposure mode; aperture, focal length and focus
/// distance also drive its depth of field, and the shutter speed its motion blur. The defaults are the "sunny 16" rule:
/// f/16, 1/125 s, ISO 100 (EV100 ~ 15), right for a sunlit scene.
struct Camera {
    Projection projection = Projection::Perspective;
    f32 fovY = 1.0471976f;  ///< vertical field of view, radians (perspective)
    f32 orthoHeight = 10.f; ///< height of the view volume (orthographic)
    f32 zNear = 0.05f;
    f32 zFar = 0.f;         ///< 0 = infinite (perspective); orthographic uses 1000 when 0
    f32 aspect = 0.f;       ///< 0 = the render target's

    f32 aperture = 16.f;              ///< f-stop (N)
    f32 shutterSpeed = 1.f / 125.f;   ///< exposure time, seconds
    f32 iso = 100.f;                  ///< sensor sensitivity
    f32 sensorHeight = 0.024f;        ///< meters (24 mm: full frame); links fovY and focal length
    f32 focusDistance = 10.f;         ///< meters: the plane in focus (depth of field)

    /// @brief Reverse-Z projection for a target with this aspect ratio.
    [[nodiscard]] glm::mat4 projectionMatrix(f32 targetAspect) const;
    /// @brief Exposure value at ISO 100 from aperture, shutter speed and ISO.
    [[nodiscard]] f32 ev100() const;
    /// @brief Focal length in meters for the current fovY and sensorHeight.
    [[nodiscard]] f32 focalLength() const;
    /// @brief Set fovY from a focal length in meters (e.g. 0.05 for a 50 mm lens).
    void setFocalLength(f32 meters);
    /// @brief Lens parameters for SceneView::lens (focal length from fovY, f-stop, focus,
    /// sensor, shutter). Orthographic cameras get a lens with no depth of field.
    [[nodiscard]] CameraLens lens() const;
};

} // namespace iroha
