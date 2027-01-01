#pragma once

/// @file gpu_scene.hpp
/// @brief GPU-resident scene: meshes, textures, materials and instances, drawn with
/// GPU culling and indirect draws, lit by clustered Forward+ lights with shadows.
///
/// All geometry lives in one vertex buffer and one index buffer (sub-allocated, grown on
/// demand). Materials and per-instance draw records are tables in GPU memory, indexed by
/// shaders through buffer device addresses. Every frame:
///
///   0. when the sky has changed, compute passes capture it into a cube map and filter
///      it for image-based ambient light (SH irradiance, prefiltered reflections);
///   1. a compute pass frustum-culls every instance against every view (the camera, the
///      sun's shadow cascades and shadowed spot lights) and appends a
///      VkDrawIndexedIndirectCommand to one of six buckets (opaque, alpha-masked and
///      blended, each single- or double-sided) of that view; with occlusion culling, the
///      camera's draws hidden behind others are left out after the depth prepass;
///   2. a compute pass assigns the visible point and spot lights to a 16 x 9 x 24 grid
///      of view-space clusters;
///   3. each shadow map is drawn with indirect-count draws from its view's commands;
///   4. with volumetric fog on, a compute pass lights a 160 x 90 x 128 froxel grid
///      (height fog and fog volumes, lit by the sun, the cluster lights and their
///      shadows, blended with the reprojected previous frame) and a second pass
///      integrates it along each view ray;
///   5. the camera view draws opaque and masked buckets, the sky, then blended buckets,
///      each fragment shading the lights of its cluster and applying the fog, into an
///      HDR color target (pre-exposed radiance) and a velocity target (for TAA and
///      motion blur).
///
/// The CPU never issues per-object draw calls: 10 or 100 000 instances cost the same
/// few draws per view.
///
/// @code
/// auto scene = iroha::GpuScene::create(*renderer());
/// auto model = iroha::assets::loadGltf("helmet.glb");
/// auto handle = (*scene)->uploadModel(*model);
/// (*scene)->instantiate(*handle, glm::translate(glm::mat4(1.f), {0, 1, 0}));
///
/// void onRender(iroha::FrameContext& f) override {
///     auto hdr = f.graph.createImage("hdr", {.format = VK_FORMAT_R16G16B16A16_SFLOAT, ...});
///     auto depth = f.graph.createImage("depth", {.format = iroha::GpuScene::kDepthFormat, ...});
///     scene_->addPasses(f, view, hdr, depth);
/// }
/// @endcode
///
/// Handles are generational: using a handle after its object was destroyed is detected
/// (the call is ignored or fails) instead of touching a reused slot.

#include "iroha/assets/model.hpp"
#include "iroha/core/expected.hpp"
#include "iroha/core/math.hpp"
#include "iroha/core/types.hpp"
#include "iroha/render/clouds.hpp"
#include "iroha/render/handles.hpp"
#include "iroha/render/render_graph.hpp"
#include "iroha/render/resources.hpp"

#include <glm/mat4x4.hpp>
#include <glm/vec2.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

#include <array>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace iroha {

class Renderer;
struct FrameContext;

/// @brief A texture plus the bindless sampler it is read with.
struct TextureBinding {
    TextureHandle texture;
    BindlessIndex sampler = static_cast<BindlessIndex>(DefaultSampler::LinearRepeat);
};

/// @brief Runtime material (glTF metallic-roughness). Edit with GpuScene::updateMaterial;
/// changes show up on the next frame.
struct Material {
    std::string name;
    glm::vec4 baseColorFactor{1.f};
    TextureBinding baseColorTexture;         ///< sRGB texture
    f32 metallicFactor = 0.f;
    f32 roughnessFactor = 0.5f;
    TextureBinding metallicRoughnessTexture; ///< G = roughness, B = metallic
    TextureBinding normalTexture;
    f32 normalScale = 1.f;
    TextureBinding occlusionTexture;         ///< R channel
    f32 occlusionStrength = 1.f;
    TextureBinding emissiveTexture;          ///< sRGB texture
    glm::vec3 emissiveFactor{0.f};
    f32 emissiveStrength = 1.f;
    AlphaMode alphaMode = AlphaMode::Opaque;
    f32 alphaCutoff = 0.5f;
    bool doubleSided = false;
    bool unlit = false;
    /// Index of refraction of the volume (KHR_materials_ior): bends refracted rays and sets
    /// the reflectance at normal incidence ((ior - 1) / (ior + 1))^2 of transmissive surfaces.
    f32 ior = 1.5f;
    /// Fraction of light that passes through the surface instead of being diffused
    /// (KHR_materials_transmission): glass, water, thin plastic. Above 0, the material
    /// is drawn after the opaque scene and shows it, refracted, through itself.
    f32 transmissionFactor = 0.f;
    TextureBinding transmissionTexture;      ///< R channel, multiplies transmissionFactor
    /// Thickness of the volume under the surface in mesh units, scaled by the instance
    /// (KHR_materials_volume); 0 = thin-walled (no bending, no absorption).
    f32 thicknessFactor = 0.f;
    TextureBinding thicknessTexture;         ///< G channel, multiplies thicknessFactor
    /// Light that travels attenuationDistance through the volume turns this color
    /// (Beer-Lambert absorption). attenuationDistance 0 = no absorption.
    glm::vec3 attenuationColor{1.f};
    f32 attenuationDistance = 0.f;
    /// Chromatic dispersion of the volume (KHR_materials_dispersion), as 20 / Abbe number:
    /// 0 = none, about 0.33 for crown glass, 1 for flint glass. Red, green and blue refract
    /// with slightly different iors, which splits refractions and caustics into rainbows.
    /// Only bending volumes (thickness > 0) disperse.
    f32 dispersion = 0.f;
    /// Vector displacement map (not a glTF feature): each vertex moves by the texture's
    /// RGB (an object-space offset) times displacementScale, sampled at the vertex's UV
    /// (mip 0) in every pass that draws it: camera, shadows and caustics. For surfaces
    /// rewritten on the GPU every frame, such as ShallowWater's water and bed (see
    /// GpuScene::importTexture). Use a float format and a clamping sampler; detail finer
    /// than the mesh's vertices is lost, so pair it with a normal map. Velocity (motion
    /// blur, TAA) follows the instance's motion only, not the displacement's.
    TextureBinding displacementTexture;
    f32 displacementScale = 1.f;
    /// The longest offset the map can produce, in object units after displacementScale:
    /// widens the mesh's bounds for culling. Too small and displaced parts vanish at the
    /// screen's edges.
    f32 displacementBound = 0.f;
    /// The ocean's surface (see Ocean and GpuScene::setOceanWaves): every vertex moves by
    /// the ocean's waves at its world position (x, z) instead of a displacement map, and
    /// fragments take the waves' normal and foam, and the water's absorption and
    /// scattering, at that point. For transmissive materials with an ior of about 1.33.
    /// Without ocean waves set, it draws as a plain material.
    bool oceanSurface = false;

    /// Subsurface scattering (not a glTF feature; see docs/hooks.md): the share of the
    /// diffuse light that enters the surface and leaves it nearby, spread over the screen
    /// by a Burley diffusion profile (skin, wax, marble, leaves, milk). 0 = off, 1 = all
    /// of the diffuse lobe. Opaque and masked materials only (transmissive and blended
    /// ones shade without it); needs SubsurfaceSettings::enabled.
    f32 subsurface = 0.f;
    /// How far light travels under the surface, per color channel: the profile's scatter
    /// distance d, in mesh units scaled by the instance (the light spreads over a few d).
    /// Red travels furthest in skin. Also sets how much light gets through thick
    /// translucent objects (see diffuseTransmission).
    glm::vec3 subsurfaceRadius{0.008f, 0.003f, 0.0015f};
    /// Diffuse transmission (KHR_materials_diffuse_transmission): the share of the diffuse
    /// lobe that leaves the other side of the surface instead (leaves, paper, lamp shades,
    /// ears). Thin-walled materials (thicknessFactor 0) pass it straight through; thick
    /// ones (thicknessFactor > 0) dim it by the distance light travels inside them,
    /// measured in the light's shadow map (else thicknessFactor) against
    /// subsurfaceRadius. Transmissive materials ignore it (transmission overrides it).
    f32 diffuseTransmission = 0.f;
    TextureBinding diffuseTransmissionTexture;      ///< A channel, multiplies diffuseTransmission
    glm::vec3 diffuseTransmissionColor{1.f};        ///< color of the light that gets through
    TextureBinding diffuseTransmissionColorTexture; ///< sRGB, RGB multiplies diffuseTransmissionColor
    /// Sheen (KHR_materials_sheen): a soft, view-dependent glow of fibers at grazing
    /// angles over the base material (velvet, satin, felt, peach fuzz). A Charlie lobe
    /// (Estevez and Kulla 2017) of this color; black = no sheen. The base material
    /// below loses what the sheen reflects, so it never gains energy.
    glm::vec3 sheenColor{0.f};
    TextureBinding sheenColorTexture;     ///< sRGB, RGB multiplies sheenColor
    /// Perceptual roughness of the sheen: low = a thin rim at grazing angles (satin),
    /// high = a broad glow (velvet, felt). Clamped to 0.07.
    f32 sheenRoughness = 0.f;
    TextureBinding sheenRoughnessTexture; ///< A channel, multiplies sheenRoughness
    /// Anisotropy (KHR_materials_anisotropy): highlights stretched along a direction on the
    /// surface (brushed metal, satin weaves, vinyl records). The GGX roughness along that
    /// direction rises to 1 with strength^2; across it stays roughnessFactor.
    f32 anisotropyStrength = 0.f;
    /// The direction, counterclockwise from the tangent (radians), then turned by the
    /// texture's direction. Also the strand direction of hair materials.
    f32 anisotropyRotation = 0.f;
    TextureBinding anisotropyTexture; ///< linear: RG = direction in tangent space (-1..1), B multiplies the strength
    /// Clear coat (KHR_materials_clearcoat): a thin, clear dielectric layer (ior 1.5) over
    /// the whole material, with its own roughness and normal: car paint, lacquered wood,
    /// varnish, polished stone, wet surfaces. Its weight (0 = none, 1 = a full coat) scales
    /// a second GGX lobe; everything under it (diffuse, specular, sheen, transmission,
    /// emission) loses what the coat reflects toward the eye (its Fresnel term).
    f32 clearcoat = 0.f;
    TextureBinding clearcoatTexture;          ///< R channel, multiplies clearcoat
    f32 clearcoatRoughness = 0.f;             ///< perceptual roughness of the coat
    TextureBinding clearcoatRoughnessTexture; ///< G channel, multiplies clearcoatRoughness
    /// Normal map of the coat (tangent space), e.g. orange peel. None: the coat follows the
    /// geometry, not the base's normal map (a smooth varnish over a bumpy material).
    TextureBinding clearcoatNormalTexture;
    f32 clearcoatNormalScale = 1.f;
    /// Wind (not a glTF feature; see docs/hooks.md): vegetation that sways with the global
    /// wind (SceneView::wind) in every pass that draws it, shadows included. The mesh bends
    /// over its root (the object's origin, +Y up): a vertex at windHeight above it leans
    /// downwind by windBend of that height at 10 m/s (growing with the wind's square, like
    /// drag, up to 3 times that), on an arc, so it also sinks a little. Gusts drift across
    /// the scene with the wind and curl as they go (Wind::turbulence), and the lean sways
    /// at windFrequency, out of step between instances (and between stems, windGroup):
    /// the top lags behind the base and a second, faster mode with a node part way up
    /// whips the tip, so stems curve instead of tilting like a board, and near the camera
    /// (Wind::detailDistance) they also sway across the wind. 0 = no bend (the default; no
    /// cost but a material read per vertex). Pieces of one plant (trunk, leaves) that share
    /// these values and the instance's transform bend together.
    f32 windBend = 0.f;
    /// Leaves and blade tips fluttering along their normal: amplitude in mesh units at
    /// 10 m/s (linear in the wind speed), at 8 times windFrequency, out of step along the
    /// mesh. 0 = none.
    f32 windFlutter = 0.f;
    f32 windFrequency = 1.f; ///< sway in Hz: about 0.3 for trees, 1 for shrubs, 2 for grass
    /// Height above the root (mesh units) at which the bend is windBend: 0 = the top of
    /// the mesh's bounds. Vertices below lean less (by the square of their height), above
    /// more (up to 1.25 times the height).
    f32 windHeight = 0.f;
    /// Stems: runs of this many consecutive vertices (a blade of grass, a leaf card) sway
    /// on their own, each with its own phase, pace and stiffness, though gusts still move
    /// neighbors together. 0 = the whole mesh is one stem (a tree, or the pieces of one
    /// plant, which must keep 0 to bend together).
    u32 windGroup = 0;
    /// The whole instance feels the wind where its root stands. Otherwise each vertex feels
    /// it where it is itself: right for a field of grass in one mesh, but across a trunk the
    /// gusts differ a little, and it grows thicker and thinner. For single trees and shrubs;
    /// all the parts of one plant alike.
    bool windWhole = false;
    /// Water: ripples the global wind raises on a level surface (up to 50 cm long, finer
    /// than any mesh), tilting its normal in the shading and in the caustics it casts.
    /// They run downwind, rougher in gusts and where the wind is stronger, smoother in
    /// shallow water (thicknessTexture, if set, is the depth) and gone in films; those too
    /// fine for a pixel widen the reflections instead. Scales their steepness: 1 = as wind
    /// does on a pond, 0 = none (the default). Not for the ocean, whose waves have their own.
    f32 windRipples = 0.f;
    /// Water: how it flows, from a linear texture over the surface: R, G = velocity along
    /// the object's +X and +Z (m/s), B = density of foam (0 to 1). Small ripples and lace of
    /// foam are then carried along by the current, in the shading and in the caustics, and
    /// wind ripples fade where it runs fast. ShallowWater writes one for its surface.
    TextureBinding flowTexture;
    /// Hair: shade with a hair fiber model instead (Marschner's three lobes in the
    /// approximation of Karis 2016): a white primary highlight shifted toward the root, a
    /// secondary highlight tinted by the base color shifted toward the tip, light through
    /// the hair when it is lit from behind, and a diffuse term for light scattered between
    /// strands. The base color is the fiber's color, roughnessFactor its longitudinal
    /// roughness, and the strand runs along the anisotropy direction (the tangent by
    /// default). For strand meshes (GpuScene::createStrandMesh) and hair cards. Metallic,
    /// transmission, sheen, clear coat, subsurface and anisotropyStrength are ignored.
    bool hair = false;
    f32 hairShift = 0.035f;   ///< tilt of the fiber's cuticle scales (radians): how far the highlights shift
    f32 hairScatter = 0.5f;   ///< light scattered between strands (the diffuse term), 0..1
    f32 hairSpecular = 1.f;   ///< scale of the primary highlight
    /// Custom shading (GpuScene::setSurfaceShader): which of the application's surface
    /// functions shades this material, 0 = none (the engine's shading alone). The
    /// application's module receives the id with the parameters and textures below, and
    /// may change the surface before lighting and the color after it. Ignored while no
    /// surface shader is set.
    u32 customShader = 0;
    std::array<glm::vec4, 2> customParams{}; ///< free for the custom shader
    std::array<TextureBinding, 4> customTextures{}; ///< free for the custom shader (sampled as given)
};

/// @brief Strands for GpuScene::createStrandMesh: polylines from root to tip.
///
/// Each point becomes two vertices (the ribbon's edges), each segment two triangles.
/// The vertices hold the strand's centerline (position), its direction (tangent.xyz, root
/// to tip), the side of the ribbon (tangent.w, -1 or +1), and uv = (side 0 or 1, distance
/// along the strand 0..1); the vertex shaders spread the edges apart.
struct StrandMeshDesc {
    std::span<const glm::vec3> points; ///< every strand's points, root first, strand after strand
    std::span<const u32> pointCounts;  ///< points per strand (at least 2 each), summing to points.size()
    f32 rootWidth = 0.002f;            ///< ribbon width at the root (mesh units; scaled with the instance)
    f32 tipWidth = 0.0005f;            ///< ribbon width at the tip
    std::string_view name;
};

/// @brief A light in the GPU scene. Position and direction are world space.
///
/// Units are physical and follow glTF KHR_lights_punctual: `intensity` is candela for
/// point and spot lights (inverse-square falloff) and lux for directional lights (direct
/// sunlight is about 100 000 lux, an overcast day about 1 000, a 60 W bulb about 70 cd).
/// The camera's exposure (see PostProcess) maps them to the display.
struct LightDesc {
    LightType type = LightType::Point;
    glm::vec3 position{0.f};
    glm::vec3 direction{0.f, 0.f, -1.f}; ///< the direction the light travels (spot, directional)
    glm::vec3 color{1.f};                ///< linear RGB
    f32 intensity = 1.f;
    /// Influence radius of point and spot lights. 0 = derived each frame from intensity and
    /// SceneView::preExposure (where the exposed falloff drops below 1/50). A tight range
    /// makes clustering cheaper.
    f32 range = 0.f;
    f32 innerConeAngle = 0.f;            ///< spot: full intensity inside this half-angle (radians)
    f32 outerConeAngle = 0.785398f;      ///< spot: zero intensity outside this half-angle
    /// Directional: the first casting directional light gets cascaded shadows.
    /// Spot: up to GpuSceneConfig::maxSpotShadows visible spots get a shadow map.
    /// Point: up to GpuSceneConfig::maxPointShadows visible point lights get a cube shadow
    /// map (the nearest to the camera).
    bool castShadows = false;
    /// Point and spot lights: radius of the visible emitter (a bulb) in meters. A light
    /// with a radius is drawn as a disk facing the camera at its physical radiance
    /// (intensity over the disk's area: a 140 cd bulb of 3 cm is ~50 000 cd/m²), so it
    /// blooms, flares and casts diffraction spikes like the sun. 0 = not drawn (the light
    /// only lights the scene, e.g. when a mesh models the lamp).
    f32 sourceRadius = 0.f;
};

enum class FogVolumeShape : u8 {
    Box,       ///< the cube [-1, 1]^3 of FogVolumeDesc::transform
    Ellipsoid, ///< the unit sphere of FogVolumeDesc::transform
};

/// @brief A local volume of participating media (a patch of mist, smoke, a glowing
/// cloud), added to the height fog. Only drawn while SceneView::fog is enabled.
///
/// Units are physical: `density` is the extinction coefficient in 1/m (light travelling
/// 1 m keeps exp(-density) of its energy; visibility is about 3 / density meters), and
/// `emission` is the luminance (cd/m²) that each meter of the medium adds.
struct FogVolumeDesc {
    FogVolumeShape shape = FogVolumeShape::Box;
    /// Unit shape to world: the volume is the cube [-1, 1]^3 or unit sphere mapped by it.
    glm::mat4 transform{1.f};
    f32 density = 0.5f;       ///< extinction coefficient (1/m)
    glm::vec3 albedo{1.f};    ///< scattered fraction of the extinguished light, per channel
    glm::vec3 emission{0.f};  ///< cd/m² added per meter
    /// Density falls to 0 toward the boundary over this fraction of the size (0 = hard edge).
    f32 edgeFade = 0.25f;
};

/// @brief Froxel volumetric fog of a view: an exponential height fog plus the scene's
/// fog volumes, lit by the lights (with their shadows) and the ambient. Beyond `range`,
/// the height fog continues analytically (sun and ambient, no shadows) to `maxDistance`.
struct VolumetricFogSettings {
    bool enabled = false;
    /// Extinction coefficient (1/m) of the height fog at and below `baseHeight`; 0 = only
    /// fog volumes. 0.001 is a light haze, 0.01 a mist, 0.1 a thick fog.
    f32 density = 0.01f;
    f32 baseHeight = 0.f;      ///< world Y where the height fog is densest
    /// Density above baseHeight is density * exp(-heightFalloff * (y - baseHeight)): it
    /// halves every ln(2) / heightFalloff meters.
    f32 heightFalloff = 0.2f;
    glm::vec3 albedo{0.9f};    ///< scattered fraction of the extinguished light (1 = no absorption)
    /// Henyey-Greenstein anisotropy, -1 to 1: positive scatters forward (bright halos
    /// looking toward a light), 0 is isotropic.
    f32 anisotropy = 0.6f;
    f32 ambientScale = 1.f;    ///< multiplier of the scene ambient lighting the fog
    f32 range = 100.f;         ///< view depth covered by the froxel grid (meters)
    f32 maxDistance = 5000.f;  ///< the analytic height fog (and the sky's fog) ends here
    /// Weight of the reprojected previous frame (0 = none; more is smoother but lags).
    f32 temporalBlend = 0.9f;
    bool shadows = true;       ///< shadow maps darken the fog (light shafts)
    bool localLights = true;   ///< point and spot lights light the fog
    /// Compute no fog behind the surfaces of the depth prepass (SceneView::opaqueDepthPrepass,
    /// maskedDepthPrepass), where nothing can show it. The image is the same.
    bool skipHidden = true;
};

enum class SkyMode : u8 {
    None,       ///< keep SceneView::clearColor (or the target's contents)
    Procedural, ///< zenith / horizon / ground gradient with a sun disk
    Texture,    ///< equirectangular (latitude-longitude) texture, e.g. an .hdr panorama
};

/// @brief Where a surface's ambient light (everything but the lights) comes from.
enum class AmbientMode : u8 {
    /// Image-based lighting from the sky without its sun (the sun is a light): diffuse
    /// light from the sky's spherical-harmonic irradiance, reflections from a
    /// GGX-prefiltered cube map. Falls back to Hemisphere when the sky is None.
    Environment,
    /// ambientSkyColor from above, ambientGroundColor from below.
    Hemisphere,
};

/// @brief Sky, ambient and emissive light, in physical units (cd/m²) so they sit
/// correctly next to the lights. The defaults suit a sunny day (a sun of ~100 000 lux,
/// EV100 around 15).
struct SceneEnvironment {
    SkyMode sky = SkyMode::Procedural;
    glm::vec3 zenithColor{0.25f, 0.45f, 0.85f};
    glm::vec3 horizonColor{0.7f, 0.8f, 0.92f};
    glm::vec3 groundColor{0.28f, 0.25f, 0.22f};
    /// Luminance (cd/m²) of a sky color of 1, or of a texture texel of 1.
    f32 skyIntensity = 12000.f;
    TextureHandle skyTexture;      ///< for SkyMode::Texture (upload it with srgb = false for .hdr)
    /// Light drawn as the sun disk: the first directional light when invalid.
    LightHandle sunLight;
    f32 sunDiskAngle = 0.0093f;    ///< angular radius of the sun disk (radians)
    /// The moon: a second directional light, drawn as a disk whose lit side faces the sun. With one,
    /// GpuScene hands over between the two: only the brighter lights the scene and casts the sun's
    /// shadows, a light below the horizon does not count, and it fades to nothing around the
    /// moment they change places. The clouds get light from both.
    LightHandle moonLight;
    f32 moonDiskAngle = 0.0093f;   ///< angular radius of its disk (radians). Really half of that
    f32 moonEarthshine = 0.01f;    ///< brightness of its dark side, over the lit one's
    TextureHandle moonTexture;     ///< its face, filling the square; unset = built-in seas
    AmbientMode ambient = AmbientMode::Environment;
    /// Multiplier of the image-based ambient light (1 = the sky's own radiance).
    f32 environmentIntensity = 1.f;
    /// Hemispheric ambient (AmbientMode::Hemisphere, or no sky): sky color from above,
    /// ground color from below.
    glm::vec3 ambientSkyColor{0.45f, 0.6f, 0.85f};
    glm::vec3 ambientGroundColor{0.25f, 0.22f, 0.2f};
    f32 ambientIntensity = 15000.f; ///< luminance (cd/m²) of an ambient color of 1
    /// Luminance (cd/m²) of a material emissive value of 1 (emissiveFactor x strength).
    f32 emissiveLuminance = 10000.f;
};

/// @brief Shadow quality settings, per frame.
struct ShadowSettings {
    bool enabled = true;
    f32 distance = 60.f;       ///< sun shadows end this far from the camera
    u32 cascadeCount = 4;      ///< 1 to 4
    f32 splitLambda = 0.75f;   ///< 0 = uniform cascade splits, 1 = logarithmic
    f32 normalBias = 1.f;      ///< receiver offset along the normal, in shadow-map texels
    f32 filterRadius = 1.f;    ///< PCF footprint in texels
    f32 cascadeFade = 0.1f;    ///< fraction of the last cascade over which shadows fade out
    /// Skip casters whose bounding sphere is less than this many shadow-map texels across
    /// (sun cascades, spot and point lights): they would leave a speck at most, and far
    /// cascades are full of them. 0 = draw every caster.
    f32 minCasterTexels = 2.f;
    /// Like SceneView::detailError, for shadow maps: in texels of the map.
    f32 detailError = 1.f;
    /// Keep each shadow map (each face of a point light's) until its light or a caster it
    /// sees changes, instead of drawing all of them every frame. The image is the same.
    bool reuse = true;
    /// Where a map must be drawn again and again from the same place, keep its resting
    /// casters in a second map and draw only the moving ones over a copy of it. The engine
    /// tells them apart by what changes. Takes memory for the second maps, once needed.
    bool splitMoving = true;
    /// While a cascade stays in place, its shadows follow the sun in steps of this many degrees, so
    /// that a day and night cycle does not draw them anew every frame (with `reuse`). 0 =
    /// follow it exactly.
    f32 sunStepDegrees = 0.1f;
    /// Sun cascades cover this fraction more than the camera needs and stay where they are
    /// until it moves or turns out of that, instead of following it every frame. Their
    /// texels grow by as much. 0 = follow the camera.
    f32 cascadeMargin = 0.2f;
    /// With `reuse`, the third and the fourth sun cascade follow moving casters (vegetation,
    /// characters) every second and every fourth frame.
    bool staggerCascades = true;
    /// With `reuse`, the maps of all but the four nearest point lights follow vegetation in the wind every
    /// fourth frame, taking turns. Characters and other things that move show at once.
    bool staggerPoints = true;
};

enum class SceneDebugView : u32 {
    Lit,
    BaseColor,
    Normals,
    Metallic,
    Roughness,
    Occlusion,
    Emissive,
    UV,
    DrawId,
    MaterialId,
    LightCount,     ///< lights per cluster (heat map)
    ShadowCascades, ///< tinted by sun cascade
    Clusters,       ///< one color per light cluster
    FogTransmittance, ///< fraction of the surface's light that reaches the camera through the fog
    Caustics,       ///< sun light reaching the surface through transmissive surfaces, x 0.5 (grey = unaffected)
    Ambient,        ///< the ambient light alone (image-based or hemispheric)
    Subsurface,     ///< the light scattered under surfaces (after diffusion) and diffuse transmission alone
    Sheen,          ///< the sheen lobe alone (direct and ambient light)
    Direction,      ///< the anisotropy (and hair strand) direction, as a color: xyz * 0.5 + 0.5
    Reflections,    ///< screen-space reflections alone (what they see, times their confidence)
    ReflectionProbes, ///< what a mirror would reflect of the reflection probes and the environment (black without image-based ambient)
    Clearcoat,      ///< the clear coat lobe alone (direct and ambient light; black where there is none)
    GlobalIllumination, ///< the light of the ray-traced probe grids alone, on white (black outside them)
};

/// @brief Caustics: sunlight focused by transmissive surfaces (water, glass), per frame.
///
/// Photons are traced from the sun through the transmissive surfaces near the camera
/// and splatted where they land (a light-space caustic map) and in the air on the way
/// (a caustic volume read by the volumetric fog). Behind a transmissive surface, the
/// sun reaches surfaces and fog only through this light.
struct CausticSettings {
    bool enabled = true;
    /// Transmissive surfaces up to this far from the camera (meters) cast caustics. The
    /// caustic map covers them, clipped to this part of the view.
    f32 distance = 40.f;
    /// How far past the transmissive surfaces, along the light, photons are followed and
    /// the caustic volume reaches (meters): the deepest water or the longest throw.
    f32 depthRange = 15.f;
    f32 intensity = 1.f; ///< multiplier of the caustic light (1 = physical)
    /// The caustic light lights the volumetric fog behind transmissive surfaces: light
    /// shafts under water. Needs VolumetricFogSettings::enabled.
    bool volumetric = true;
};

/// @brief Sun shafts (crepuscular rays): sunlight scattered toward the camera by haze in
/// front of the sun, shaded by whatever stands between the haze and the sun. Per frame.
///
/// A screen-space effect: the share of each pixel's screen ray toward the sun that sees
/// open sky decides how much of the haze along it is lit. It scales with the sun's own
/// light (bright by day, faint by moonlight) and fades as the sun reaches the horizon or
/// leaves the screen. Needs a perspective camera and a sun (SceneEnvironment::sunLight or
/// the first directional light). The volumetric fog's shafts are physical but as coarse
/// as its froxels; these add the sharp ones close to the sun.
struct SunShaftSettings {
    bool enabled = true;
    /// Optical depth of the scattering haze in front of the sun: the fraction of the sun's
    /// light a full-strength ray sends toward the camera, before the phase function.
    f32 intensity = 0.05f;
    /// Henyey-Greenstein anisotropy of the haze: closer to 1 gathers the glow and the
    /// shafts more tightly around the sun.
    f32 anisotropy = 0.8f;
    /// Fraction of the on-screen distance to the sun each pixel's ray covers (0..1):
    /// shorter rays give shorter, crisper shafts.
    f32 length = 0.9f;
    /// Coverage samples per ray in each of the two blur passes (the second refines
    /// between the first's samples: samples² steps in all).
    u32 samples = 16;
};

/// @brief The global wind, per frame (SceneView::wind): what the ocean's waves grow from,
/// and what vegetation sways with (Material::windBend). Shaders read it from
/// SceneGlobals::wind.
struct Wind {
    f32 speed = 5.f;     ///< m/s, 10 m above the surface (a breeze: 3-5, a gale: 15-20)
    /// Degrees: the direction the wind blows toward, around +Y, 0 = toward +X, 90 = toward
    /// +Z.
    f32 direction = 0.f;
    /// Gusts: how much the wind's push on vegetation varies, 0 = steady, 1 = from calm to
    /// about twice the mean. They are patches of noise carried downwind at the wind's
    /// speed, wider across the wind than along it.
    f32 gustStrength = 0.4f;
    f32 gustSize = 20.f; ///< meters between gusts along the wind
    /// How much the gusts behave like a fluid: their fronts bend, curl and split as they
    /// drift, and the wind's direction wanders in eddies (up to about 25 degrees at 1). It
    /// varies across the scene, calmer in some places than others. 0 = straight fronts.
    f32 turbulence = 0.5f;
    /// Meters from the camera within which vegetation sways in full detail (each stem's
    /// second mode, sway across the wind, flutter, and the gusts' finer eddies); fading
    /// out over the last quarter, so distant vertices skip that work. 0 = everywhere.
    f32 detailDistance = 40.f;
    /// Compute the gusts once per frame into a map around the camera (about 21 gustSize wide)
    /// that vertices read, instead of per vertex and pass. Outside it, and off: per vertex.
    bool map = true;
    /// Unit vector (x, z) the wind blows toward.
    [[nodiscard]] glm::vec2 vector() const;
};

/// @brief The wind at a point, gusts included.
struct WindSample {
    f32 gust = 1.f;           ///< its push there, 1 = the mean
    glm::vec2 direction{1.f, 0.f}; ///< unit vector (x, z) it blows toward there
};
/// @brief The wind that vegetation feels at world x, z, for the CPU: sounds, sails, cloth, smoke.
/// `time`: as in SceneView::time.
[[nodiscard]] WindSample windAt(const Wind& wind, glm::vec2 xz, f32 time);

/// @brief The coast of an ocean (part of OceanWaves): what a solid seabed does to the waves.
/// Ocean::setSeabed makes it.
struct OceanShoreWaves {
    /// Over the seabed (clamped): (still water depth in m; height gain of waves against a
    /// steep shore, or -1 where the sea does not reach; x and z of the direction toward
    /// that shore, times the share of the motion it stops). Unset = open sea everywhere.
    TextureBinding field;
    glm::vec2 fieldMin{0.f};  ///< world x, z where the field's uv is 0
    glm::vec2 fieldSize{1.f}; ///< m
    /// The waves near the shore, as one more cascade tiling every windowSize meters, shown
    /// within windowSize / 2 of windowCenter (x, z).
    TextureBinding displacement;
    TextureBinding derivatives;
    glm::vec2 windowCenter{0.f};
    f32 windowSize = 1.f;
    /// Water depth (m) under which each cascade of the open sea fades out.
    glm::vec4 fadeDepth{1.f};
    f32 foamScale = 0.6f; ///< size of the cells in the shore foam's pattern (m)
};

/// @brief World-space wave cascades for ocean materials (Material::oceanSurface). The
/// Ocean class sets them every frame; one ocean per scene.
struct OceanWaves {
    u32 cascadeCount = 0; ///< 0 = no ocean
    /// Per cascade: (dx, dy, dz, foam) and (dh/dx, dh/dz, dDx/dx, dDz/dz), tiling every
    /// patchSize meters (sampled with repeat, mipmapped).
    std::array<TextureBinding, 4> displacement{};
    std::array<TextureBinding, 4> derivatives{};
    std::array<f32, 4> patchSize{};
    u32 texels = 256;            ///< texels per side of each cascade
    f32 level = 0.f;             ///< height of the sea at rest
    glm::vec3 absorption{0.f};   ///< 1/m
    glm::vec3 scattering{0.f};   ///< 1/m
    glm::vec3 foamColor{0.9f};
    f32 crestGlow = 0.f;
    /// The ocean mesh's vertex spacing at the camera and its growth per meter of distance:
    /// cascades are read at the mip that spacing resolves.
    f32 lodSpacing = 0.1f;
    f32 lodGrowth = 0.05f;
    OceanShoreWaves shore;
};

/// @brief How transparent surfaces are drawn, per frame.
struct TransparencySettings {
    /// Blended materials (AlphaMode::Blend): weighted blended order-independent
    /// transparency (McGuire and Bavoil 2013), so they need no sorting. False = plain
    /// alpha blending in draw order, which is only right for non-overlapping surfaces.
    bool orderIndependent = true;
    /// Transmissive materials (Material::transmissionFactor > 0) show the opaque scene
    /// behind them, refracted by their ior and thickness and blurred by their roughness.
    /// False = they are shaded as opaque.
    bool refraction = true;
};

/// @brief Subsurface scattering (Material::subsurface), per frame.
///
/// Opaque and masked materials with subsurface > 0 write the scattering share of their
/// diffuse light to a separate target; a fullscreen pass then spreads it over the screen
/// by each material's Burley diffusion profile (disk samples, importance sampled by the
/// profile, rotated per pixel and per frame so TAA averages them) and adds it back.
/// The pass and its two targets only exist on frames that draw such materials.
struct SubsurfaceSettings {
    bool enabled = true;  ///< false = subsurface materials shade with plain (local) diffuse
    u32 samples = 32;     ///< disk samples per pixel (4..128); fewer are noisier without TAA
};

/// @brief Screen-space reflections, per frame.
///
/// The ambient specular term of opaque and masked surfaces reflects what is on screen
/// instead of the environment wherever a ray marched through the depth buffer finds it;
/// elsewhere (off screen, behind objects, the sky) the environment stays. Rough surfaces
/// read a blurrier copy of the scene. Anisotropic, hair, transmissive and blended
/// surfaces keep the environment alone. Lit and Reflections debug views only.
///
/// With `rayTraced` (needs a GPU with ray queries, see GpuScene::rayTracingSupported), rays
/// into the scene find what is off screen, behind the camera or hidden: true mirrors.
struct ReflectionSettings {
    bool enabled = true;
    bool halfResolution = true; ///< trace a quarter of the pixels (a different one of each 2 x 2 per frame under TAA)
    u32 steps = 48;             ///< march iterations per ray (8..256): more find hits further away
    /// Rougher surfaces keep the environment (reflections fade out over the last quarter).
    f32 maxRoughness = 0.6f;
    /// How far behind its depth a surface is taken to extend (meters, plus 2 % of its
    /// distance): rays that pass further behind it miss it.
    f32 thickness = 0.15f;
    bool temporal = true;       ///< blend with earlier frames (steadier, slower to react)
    f32 feedback = 0.85f;       ///< weight of the earlier frames (0..0.98)

    // Ray tracing. Smooth surfaces trace every pixel; with halfResolution, rougher ones a
    // quarter of theirs. The settings above then apply to rough surfaces.
    bool rayTraced = false;
    /// Rougher surfaces march through the depth buffer alone (they blend over the last quarter).
    f32 rayRoughness = 0.4f;
    u32 bounces = 2;            ///< 1 = a mirror in a mirror shows the environment; up to 8 mirrors deep
    u32 shadowRays = 4;         ///< per hit: point and spot lights without a shadow map that get one (0..15)
    f32 rayDistance = 1000.f;   ///< rays end here and see the sky (meters)
    /// Take the color of what the camera sees, too, from the screen: cheaper, with everything
    /// that only shows there (custom shaders). Off: shade every hit anew.
    bool reuseScreen = true;
    /// Materials that sway in the wind are reflected, in their rest pose. Dense grass slows the
    /// rays down. (GlobalIlluminationSettings::vegetation is about its own rays.)
    bool vegetation = true;
};

enum class ReflectionProbeShape : u8 {
    Box,    ///< the cube [-1, 1]^3 of ReflectionProbeDesc::transform
    Ellipsoid, ///< the unit sphere of ReflectionProbeDesc::transform
};

/// @brief A local reflection probe: the scene around a point captured into a cube map,
/// prefiltered like the sky, that replaces the sky's reflections and diffuse ambient
/// light inside its volume (a room, a courtyard, a tunnel).
///
/// The volume is also the stand-in for the surroundings in parallax correction: a
/// reflected ray is followed to where it leaves the volume and the cube is read toward
/// that point from the capture point, so reflections line up with the walls when the
/// volume matches them. Overlapping probes blend: the first in priority order takes its
/// weight, the next ones what is left, and the sky the rest. Probes apply when the
/// ambient light is image-based (AmbientMode::Environment), and are the fallback of
/// screen-space reflections where those miss.
struct ReflectionProbeDesc {
    ReflectionProbeShape shape = ReflectionProbeShape::Box;
    /// Unit shape to world: the volume is the cube [-1, 1]^3 or unit sphere mapped by it.
    glm::mat4 transform{1.f};
    /// Where the cube is captured from, relative to the volume's center (meters, world
    /// axes). Keep it inside the volume, away from surfaces.
    glm::vec3 captureOffset{0.f};
    /// The weight is 1 inside the volume and falls to 0 over this distance outside it
    /// (meters; 0 = a hard edge). Fit the volume to the room: its walls, floor and
    /// ceiling are then fully inside, and the blend spills a little past them.
    f32 blendDistance = 0.5f;
    f32 intensity = 1.f;          ///< scales the probe's light
    /// Far plane of the capture (meters): the sky shows beyond it. Also the radius around
    /// the capture point that the capture's sun shadow covers and in which lights are
    /// gathered.
    f32 captureDistance = 100.f;
    /// Higher priorities blend first; at equal priority, smaller volumes first.
    i32 priority = 0;
    bool parallax = true;         ///< parallax-correct the reflections against the volume
};

/// @brief Reflection probes in a view. Captures render the scene from each probe that
/// needs one (added, moved or asked to recapture): six faces with the opaque and masked
/// geometry lit by the lights (a sun shadow of their own, the spot and point shadows the
/// camera has) and the sky's ambient light, then filtered like the sky. Blended and
/// transmissive surfaces are not captured.
struct ReflectionProbeSettings {
    bool enabled = true;
    /// Captures per frame (0..4): a scene's probes are captured over several frames.
    u32 capturesPerFrame = 1;
    /// Capture every probe again when the sky's environment maps are refiltered (its
    /// colors or texture changed). Light changes do not recapture: call
    /// GpuScene::captureReflectionProbes.
    bool recaptureOnSkyChange = true;
};

/// @brief Ray-traced global illumination: light bounced between surfaces, the sky's light
/// blocked by them, and the light of emissive ones, all following moving objects and
/// lights. Nested grids of probes around the camera trace rays into the scene every
/// frame. They replace the sky's (and the reflection probes') diffuse ambient light on every
/// surface and in the fog, and dim the sky's reflections where it is hidden.
///
/// Needs a GPU with ray queries (GpuScene::globalIlluminationSupported) and image-based
/// ambient light (AmbientMode::Environment with a sky); without them it has no effect.
/// Blended, transmissive, ocean and strand surfaces receive its light but do not block or
/// bounce any.
struct GlobalIlluminationSettings {
    bool enabled = false;
    f32 intensity = 1.f;       ///< scales the grids' light on surfaces and fog (bounces stay physical)
    /// Distance between probes in the finest grid (meters); each further grid doubles it.
    /// Rooms need at least two or three probes across, and walls thinner than about a quarter
    /// of it let some light through at their edges. GpuSceneConfig::giProbes sets how
    /// many there are, so the finest grid spans about giProbes x spacing.
    f32 spacing = 1.f;
    u32 cascades = 4;          ///< grids (1..6)
    u32 cascadesPerFrame = 2;  ///< grids updated per frame: the finest, and the others in turn
    u32 raysPerProbe = 64;     ///< per update (32..512, in steps of 32); more finds small bright things better
    /// Weight of earlier updates (0..0.995): higher is steadier and slower to follow changes.
    /// Lasting changes are followed faster than that, and probes whose light is noisy (small
    /// flames in a dark room) take up to four times as long. One ray never brings more than
    /// twice the light a probe already has, so give small bright things a light of their own.
    f32 hysteresis = 0.97f;
    f32 rayDistance = 500.f;   ///< geometry beyond it is not seen (meters)
    f32 normalBias = 0.2f;     ///< how far from the surface light is looked up, in probe spacings
    f32 viewBias = 0.15f;      ///< the same, toward the camera
    bool specularOcclusion = true; ///< dim the sky's reflections where geometry hides it
    /// Look the grids up once per 2 x 2 pixels, after the depth prepass, and share that between
    /// everything shaded there (thin things that no such lookup hit take their own). Off:
    /// several full lookups per pixel; slightly sharper in the shapes of the light.
    bool halfResolution = true;
    /// Materials that bend in the wind block and bounce light too, in their rest pose (dense
    /// grass slows the rays down).
    bool vegetation = false;
    u32 maxLights = 64;        ///< point and spot lights that reach the rays' hits (most important first)
    bool showProbes = false;   ///< draw the probes as spheres lit by what they hold (red: inside geometry)
};

/// @brief Physical lens and shutter of the view's camera, read by PostProcess for depth
/// of field and motion blur (GpuScene ignores it). Camera::lens() fills it.
struct CameraLens {
    f32 focalLength = 0.05f;       ///< meters
    f32 aperture = 16.f;           ///< f-stop (N); 0 = pinhole (no depth of field)
    f32 focusDistance = 10.f;      ///< meters
    f32 sensorHeight = 0.024f;     ///< meters
    f32 shutterSpeed = 1.f / 125.f;///< seconds the shutter is open
};

/// @brief Per-frame camera and options for GpuScene::addPasses. Scene::view builds one
/// from the active camera.
struct SceneView {
    glm::mat4 view{1.f};             ///< world to view (right-handed, looking down -Z)
    glm::mat4 proj{1.f};             ///< perspectiveReverseZ or orthographicReverseZ, no off-center terms
    f32 zNear = 0.05f;               ///< near plane distance used to build `proj` (light clusters, cascades)
    f32 zFar = 0.f;                  ///< far plane distance, 0 = infinite
    bool frustumCulling = true;
    /// Opaque surfaces: a depth prepass (vertex shader only), then shading at depth EQUAL, so
    /// each pixel is lit once however many surfaces overlap in it (grass, forests, rooms
    /// behind walls). Off: one pass; saves the second run of the vertex shader where
    /// little overlaps.
    bool opaqueDepthPrepass = true;
    /// Alpha-masked surfaces: a depth prepass (vertex shader and alpha test), then shading
    /// at depth EQUAL without discard, so only the visible layer is lit. Off: one pass
    /// with discard and depth writes (hidden layers drawn front to back still get lit).
    bool maskedDepthPrepass = true;
    /// Leave out what is hidden behind other objects, before its vertices are run: each object's
    /// bounds are tested against the depth prepass (needs opaqueDepthPrepass or
    /// maskedDepthPrepass, and no cullViewProj). The image is the same. Saves most in towns,
    /// interiors and forests; costs a little where nothing hides anything.
    bool occlusionCulling = true;
    /// Large static meshes are split into clusters of about 128 triangles (MeshClusters); draw only
    /// the clusters that the view sees (the camera, each shadow map and probe capture): not those
    /// outside it, facing away or, for the camera, hidden. The image is the same.
    bool clusterCulling = true;
    /// Draw parts of those meshes with fewer triangles where that moves nothing on screen by more
    /// than about this many pixels. 0 = always all triangles. Not for materials that move vertices (wind, displacement).
    f32 detailError = 1.f;
    /// Cull against this world-to-clip matrix instead of proj * view (to inspect culling
    /// from outside the frustum).
    std::optional<glm::mat4> cullViewProj;
    SceneDebugView debugView = SceneDebugView::Lit;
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
    /// Clear the color target to this before drawing (nullopt = keep its contents). The
    /// sky, when on, covers every pixel that geometry does not.
    std::optional<glm::vec4> clearColor = glm::vec4(0.f, 0.f, 0.f, 1.f);
    bool clearDepth = true;
    /// Seconds, for shaders that animate (custom surface shaders read it as
    /// SceneGlobals.time). The engine does not advance it: set it each frame.
    f32 time = 0.f;

    /// Exposure value of the camera at ISO 100 (Camera::ev100). Used by PostProcess in
    /// manual exposure mode; GpuScene ignores it.
    f32 ev100 = 14.97f;
    /// Lens and shutter of the camera: depth of field and motion blur (PostProcess).
    CameraLens lens;
    /// Factor applied to all radiance written to the color target, so that bright scenes
    /// stay inside FP16 range. Use the exposure the frame will be displayed with (or one
    /// close to it); PostProcess::prepare sets it. 1 = absolute luminance.
    f32 preExposure = 1.f;
    /// Sub-pixel offset of the projection, in pixels (TAA jitter). Set by
    /// PostProcess::prepare; velocity ignores it.
    glm::vec2 jitter{0.f};
    /// Treat this frame as a cut: previous-frame camera and object positions equal the
    /// current ones, so velocity is zero (camera switches, teleports).
    bool resetHistory = false;
};

struct GpuSceneConfig {
    /// Color attachment format of the targets passed to addPasses.
    VkFormat colorFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
    /// Format of the velocity target (two channels: UV-space motion since last frame).
    VkFormat velocityFormat = VK_FORMAT_R16G16_SFLOAT;
    /// The application's surface shader from the start (see GpuScene::setSurfaceShader), "" = the engine's.
    /// Setting it later compiles every mesh shader a second time. create() fails if it cannot be loaded.
    std::string surfaceShader;
    u32 maxInstances = 65536;
    u32 maxMaterials = 8192;
    u64 initialVertexCapacity = 1u << 18; ///< vertices (48 bytes each) that have memory from the start and keep it; more as needed
    u64 initialIndexCapacity = 2u << 20;  ///< the same for indices (4 bytes each)
    /// Give the vertex and index buffers memory in blocks of 8 MiB, where the GPU can (GpuInfo::sparseBuffers): they
    /// grow without a copy, and blocks that stay empty are freed. Off, or without: the buffers are copied to larger
    /// ones, by a quarter each time, and to smaller ones when more than half is empty.
    bool sparseGeometry = true;
    u32 maxLights = 4096;                 ///< lights of every type
    u32 sunShadowResolution = 2048;       ///< per cascade
    u32 spotShadowResolution = 1024;
    u32 maxSpotShadows = 8;               ///< spot shadow maps per frame (nearest visible casting spots)
    u32 pointShadowResolution = 512;      ///< per cube face
    /// Point-light cube shadow maps per frame (nearest visible casting point lights). Each
    /// costs six culled views and one layered depth pass.
    u32 maxPointShadows = 4;
    /// Depth range covered by the exponential cluster slices (the camera's far plane when
    /// closer). The last slice extends to infinity.
    f32 clusterDepthRange = 500.f;
    /// Froxels of the volumetric fog: screen tiles across and down, and depth slices
    /// (quadratically spaced up to VolumetricFogSettings::range). The grid's three 3D
    /// RGBA16F images (8 bytes per froxel each) are created when fog is first enabled.
    glm::uvec3 fogGrid{160, 90, 128};
    u32 maxFogVolumes = 256;              ///< fog volumes drawn per frame (nearest first)
    /// Photons per side of the caustic map: one photon leaves each texel of the sun's
    /// view of the transmissive surfaces, and the caustic map has the same size.
    u32 causticResolution = 1024;
    /// Caustic light in the air for the volumetric fog: texels across, down (in the sun's
    /// view) and depth layers along the light.
    glm::uvec3 causticVolumeGrid{128, 128, 32};
    /// Face size of the environment cube maps (image-based lighting): the sky capture
    /// (full mip chain) and the prefiltered reflections (one mip per roughness step,
    /// down to 4 texels). Both are RGBA16F, created when first needed and refiltered
    /// when the sky changes.
    u32 environmentResolution = 256;
    /// GGX samples per texel when prefiltering the reflections.
    u32 environmentSamples = 64;
    /// Face size of each reflection probe's cube (RGBA16F, one mip per roughness step
    /// down to 4 texels; about 0.5 MB at 128).
    u32 reflectionProbeResolution = 128;
    u32 maxReflectionProbes = 64;            ///< probes in the scene, and blended per frame
    u32 reflectionProbeShadowResolution = 1024; ///< the sun shadow map of each capture
    /// Probes of each global illumination grid (x, height, z; at least 4). Each probe takes
    /// about 1.6 KB per grid, for 6 grids: 38 MB at the default. Created when it first runs.
    glm::uvec3 giProbes{20, 10, 20};
    /// Triangles whose acceleration structures are built per frame (at least one mesh):
    /// spreads the work of loading a scene. Meshes not built yet block and bounce no light.
    u32 rayTrianglesPerFrame = 2'000'000;
    /// Most draw commands of mesh clusters per view and material kind: the camera; a sun cascade
    /// gets half as many, any other view an eighth (fewer when there are many). Meshes beyond that are drawn as a whole. 20 bytes
    /// each, taken only as far as the scene has clusters.
    u32 maxClusterCommands = 1u << 18;
};

struct GpuSceneStats {
    u32 meshes = 0;
    u32 textures = 0;
    u32 materials = 0;
    u32 instances = 0;           ///< including hidden ones
    u32 drawRecords = 0;         ///< visible instances sent to the culling pass
    u32 models = 0;
    u64 verticesUsed = 0, vertexCapacity = 0; ///< in vertices; the capacity is what has memory
    u64 indicesUsed = 0, indexCapacity = 0;
    u64 geometryBytesUsed = 0;   ///< of both buffers
    u64 geometryBytes = 0;       ///< the memory they have
    bool sparseGeometry = false; ///< they grow and shrink in blocks (GpuSceneConfig::sparseGeometry)
    u64 textureBytes = 0;
    u32 compressedTextures = 0;  ///< block-compressed (BCn / ASTC / ETC2) textures
    u32 clusteredMeshes = 0;     ///< meshes split into clusters (SceneView::clusterCulling)
    u32 clustersPending = 0;     ///< meshes that the background thread is still to split: drawn as a whole until then
    u64 clusters = 0;            ///< of all visible instances
    u32 clustersTested = 0;      ///< of the draws the camera sees (two frames late, as all below)
    u32 clustersDrawn = 0;       ///< for the camera
    u64 trianglesDrawn = 0;      ///< for the camera: once, though the prepass and the shading pass each draw them
    u64 shadowTriangles = 0;     ///< in the shadow views drawn
    /// Draws that survived culling, per bucket, read back from the GPU two frames late.
    std::array<u32, 8> visibleDraws{};
    u32 totalVisibleDraws = 0;
    bool occlusionLastFrame = false; ///< the last frame ran occlusion culling (SceneView::occlusionCulling)
    u32 occludedDraws = 0;       ///< draws in the frustum left out because others hide them (two frames late)
    u32 lateDraws = 0;           ///< opaque and masked draws that came into sight in that frame: drawn by the second depth prepass (and those that have no prepass)
    u32 lights = 0;              ///< all lights
    u32 visibleLights = 0;       ///< directional lights plus point / spot lights in the view
    u32 shadowMaps = 0;          ///< cascades, spot maps and point-light cube maps used last frame
    u32 pointShadowMaps = 0;     ///< of which point-light cube maps (six views each)
    u32 shadowViews = 0;         ///< views of those maps: one each, six per cube map
    u32 shadowViewsDrawn = 0;    ///< of which drawn with all their casters last frame (ShadowSettings::reuse)
    u32 shadowViewsSplit = 0;    ///< of which drew only their moving casters (ShadowSettings::splitMoving); the rest were up to date
    u32 shadowDraws = 0;         ///< draws in the shadow views drawn (two frames late)
    u32 fogVolumes = 0;          ///< all fog volumes
    u32 visibleFogVolumes = 0;   ///< fog volumes inside the fog range of the view, last frame
    f32 causticExtent = 0.f;     ///< side of the caustic map's square in meters last frame, 0 = no caustics
    bool environmentLighting = false; ///< last frame's ambient light was image-based
    u32 environmentUpdates = 0;  ///< times the environment maps were refiltered since creation
    u32 cloudLayers = 0;         ///< layers and sheets of clouds drawn last frame
    glm::uvec2 cloudSize{0};     ///< resolution of their image
    f32 cloudSunlight = 1.f;     ///< share of the sun's or the moon's light that they let through to the ground, on average around the camera (some frames late)
    bool sunShafts = false;      ///< sun shafts were drawn last frame (on, sun in front of the camera)
    u32 lightSources = 0;        ///< point and spot lights in view drawn as emitters (sourceRadius > 0)
    u32 skinnedInstances = 0;    ///< instances of skinned or morphed meshes
    u32 skinnedLastFrame = 0;    ///< of which the last frame's skinning pass posed (pose or weights changed recently)
    u64 skinnedVertices = 0;     ///< vertices posed by the last frame's skinning pass
    u32 morphTargetsLastFrame = 0; ///< morph targets it blended, over all instances (those with a weight)
    u64 morphBytes = 0;          ///< memory of all meshes' morph targets
    u32 subsurfaceDraws = 0;     ///< draw records whose material scatters under the surface
    bool subsurfaceLastFrame = false; ///< the last frame ran the subsurface pass
    bool opaquePrepassLastFrame = false; ///< the last frame ran the opaque depth prepass (SceneView::opaqueDepthPrepass)
    bool maskedPrepassLastFrame = false; ///< the last frame ran the masked depth prepass (SceneView::maskedDepthPrepass)
    u32 hairDraws = 0;           ///< draw records with hair materials
    u32 strandDraws = 0;         ///< draw records of strand meshes (createStrandMesh)
    bool rayTracedReflections = false; ///< the last frame's reflections were ray traced
    bool reflectionsLastFrame = false; ///< the last frame traced screen-space reflections
    glm::uvec2 reflectionSize{0};      ///< their trace resolution
    u32 reflectionLevels = 0;          ///< depth pyramid levels they marched (the depth buffer included)
    u32 reflectionProbes = 0;          ///< all reflection probes
    u32 readyReflectionProbes = 0;     ///< of which captured at least once
    u32 visibleReflectionProbes = 0;   ///< probes blended last frame (ready, in the view)
    u32 probeCapturesLastFrame = 0;    ///< probes captured last frame
    u32 probeCaptures = 0;             ///< probe captures since creation
    bool globalIllumination = false;   ///< last frame used ray-traced global illumination
    u32 giProbesUpdated = 0;           ///< probes updated last frame (at most: see giProbesLit)
    u32 giRaysPerProbe = 0;            ///< including the 32 that place it
    u64 giRays = 0;                    ///< rays traced in a recent frame, without the shadow rays at their hits
    u32 giProbesLit = 0;               ///< probes whose light was updated in that frame
    u32 giLights = 0;                  ///< point and spot lights the rays' hits could pick from
    u32 rayGeometries = 0;             ///< meshes and posed instances with an acceleration structure
    u32 rayInstances = 0;              ///< instances rays can hit
    u32 rayPending = 0;                ///< instances whose mesh waits for its build
    u64 rayBytes = 0;                  ///< memory of the acceleration structures
};

/// @brief A morph target of a mesh, as GpuScene keeps it.
struct MorphTargetInfo {
    std::string name;
    f32 defaultWeight = 0.f; ///< the weight new instances start with
    f32 maxOffset = 0.f;     ///< largest position offset (object units), for bounds
    u32 vertices = 0;        ///< vertices it moves; only their offsets are stored and blended
};

/// @brief What uploadModel created.
struct ModelInfo {
    std::string name;
    std::vector<MeshHandle> meshes;        ///< one per ModelData::meshes entry (invalid if skipped)
    std::vector<MaterialHandle> meshMaterials;
    std::vector<MaterialHandle> materials; ///< one per ModelData::materials entry
    std::vector<TextureHandle> textures;
    std::vector<InstanceHandle> instances; ///< live instances created by instantiate()
    Aabb bounds;                           ///< default-scene bounds in model space
    usize triangles = 0;
    /// The model's node hierarchy, lights and cameras (copied from ModelData), used by
    /// Scene::instantiate to build entities. NodeData::meshes index `meshes` above.
    std::vector<NodeData> nodes;
    std::vector<u32> roots;
    std::vector<LightData> lights;
    std::vector<CameraData> cameras;
    std::vector<SkinData> skins;
    std::vector<std::vector<std::vector<glm::vec3>>> skinOutlines; ///< per skin and joint: Skin::outlines
    std::vector<std::shared_ptr<const AnimationClip>> animations; ///< shared with every Animator that plays them
};

class GpuScene {
public:
    static constexpr VkFormat kDepthFormat = VK_FORMAT_D32_SFLOAT;
    /// Draw buckets: opaque, masked, blended and transmissive, each single- and double-sided.
    static constexpr u32 kBucketCount = 8;

    [[nodiscard]] static Expected<std::unique_ptr<GpuScene>> create(Renderer& renderer, const GpuSceneConfig& config = {});
    ~GpuScene();
    GpuScene(const GpuScene&) = delete;
    GpuScene& operator=(const GpuScene&) = delete;

    // -- Meshes ---------------------------------------------------------------------
    /// @brief Upload a triangle list (blocking). Indices are relative to `vertices`.
    /// `skin`, when given, holds the joint influences of each vertex (one per vertex): the
    /// mesh is skinned, and each of its instances is posed by setSkinPose. `morphTargets`
    /// (each array empty or one per vertex, or per MorphTarget::vertices entry) make each
    /// instance blend them by its weights (setMorphWeights), before skinning. Only the vertices a
    /// target moves are kept.
    /// `clusters`: the mesh in clusters, made beforehand (buildMeshClusters). Without them (or if they
    /// are of another mesh) they are made in the background if the mesh is large, not skinned and has no
    /// morph targets. Empty ones: always draw it as a whole.
    [[nodiscard]] Expected<MeshHandle> createMesh(std::span<const Vertex> vertices, std::span<const u32> indices,
                                                  std::string_view name = {},
                                                  std::span<const SkinVertex> skin = {},
                                                  std::span<const MorphTarget> morphTargets = {},
                                                  const MeshClusters* clusters = nullptr);
    /// @brief A mesh whose vertices the application moves: cloth, or what it computes itself. Each instance has vertices of its
    /// own, which start as these and are set by setVertices; the triangles and UVs stay. Motion blur, TAA, shadows and ray-traced
    /// light follow, as with skinning. Always drawn as a whole.
    [[nodiscard]] Expected<MeshHandle> createDynamicMesh(std::span<const Vertex> vertices, std::span<const u32> indices, std::string_view name = {});
    /// @brief A flat grid in the XZ plane facing +Y: vertices.x by vertices.y vertices
    /// (at least 2 each) spanning `size` meters, centered on the origin, with UVs from
    /// uvMin to uvMax (u along +X, v along +Z) and tangents along +X. For displacement-
    /// mapped surfaces: put uvMin and uvMax at the centers of the map's first and last
    /// texels and every vertex samples exactly one texel.
    [[nodiscard]] Expected<MeshHandle> createGridMesh(glm::uvec2 vertices, glm::vec2 size,
                                                      glm::vec2 uvMin = glm::vec2(0.f),
                                                      glm::vec2 uvMax = glm::vec2(1.f), std::string_view name = {});
    /// @brief Hair, fur or grass strands: each strand a polyline, drawn as a ribbon that
    /// turns toward the camera (and toward the light in shadow maps), tapering from
    /// `rootWidth` to `tipWidth`, at least about a pixel wide on screen. Give it a hair
    /// material (Material::hair) for strand shading; the strand direction is the hair's.
    /// Instances, materials, skinning and morph targets work as for any mesh.
    [[nodiscard]] Expected<MeshHandle> createStrandMesh(const StrandMeshDesc& desc);
    /// @brief A strand mesh's root and tip widths, or nullopt (not a strand mesh, stale handle).
    [[nodiscard]] std::optional<glm::vec2> meshStrandWidth(MeshHandle mesh) const;
    /// @brief Free the mesh (deferred until in-flight frames finish). Instances that use it are removed.
    void destroyMesh(MeshHandle mesh);
    /// @brief Wait for the GPU and take back at once the memory of everything destroyed so far, so that
    /// what is created next goes in its place instead of beside it: when a large part of a scene is
    /// replaced (a teleport). Only between frames (not from beginFrame to endFrame); it stalls.
    Expected<void> reclaim();
    [[nodiscard]] std::optional<Aabb> meshBounds(MeshHandle mesh) const;
    /// @brief Joint matrices a skinned mesh's instances take: 1 + its largest weighted
    /// joint index (0 = not skinned, or a stale handle).
    [[nodiscard]] u32 meshJointCount(MeshHandle mesh) const;
    /// @brief The mesh's morph targets (names, default weights), empty if it has none.
    [[nodiscard]] std::span<const MorphTargetInfo> meshMorphTargets(MeshHandle mesh) const;

    // -- Textures -------------------------------------------------------------------
    /// @brief Upload an image (blocking). `srgb` selects an _SRGB format for color data
    /// (base color, emissive); use false for normal, metallic-roughness and occlusion maps.
    /// PixelFormat::Gpu images (KTX2) keep their format and mip levels; formats with an sRGB
    /// twin take the color space from `srgb`. Mips are generated (`generateMips`) only for a
    /// single-level image in a blittable format. Fails with ErrorCode::Unsupported if the GPU
    /// cannot sample the format.
    [[nodiscard]] Expected<TextureHandle> createTexture(const ImageData& image, bool srgb, bool generateMips = true);
    /// @brief The best block-compressed family this GPU samples (BC, then ASTC, then ETC2,
    /// else None): pass it as ImageLoadOptions::compression when loading KTX2 files.
    [[nodiscard]] TextureCompression textureCompression() const;
    /// @brief Use an image you own as a material texture, e.g. one a compute pass rewrites
    /// every frame. It must be sampled-usage and, whenever scene passes draw, in
    /// SHADER_READ_ONLY_OPTIMAL layout with its writes made visible to the vertex and
    /// fragment shaders (end the passes that write it with a render-graph pass that
    /// declares it sampled). destroyTexture forgets it without destroying the image;
    /// destroy the image after that, and only once the frames in flight are done with it
    /// (Device::destroyImage defers).
    [[nodiscard]] Expected<TextureHandle> importTexture(const Image& image);
    /// @brief Free the texture (deferred). Materials that reference it lose the reference.
    void destroyTexture(TextureHandle texture);
    /// @brief Bindless index of a sampler with this description (created once, then cached).
    [[nodiscard]] BindlessIndex sampler(const SamplerDesc& desc);

    // -- Materials ------------------------------------------------------------------
    [[nodiscard]] Expected<MaterialHandle> createMaterial(const Material& material);
    /// @return false if the handle is stale
    bool updateMaterial(MaterialHandle handle, const Material& material);
    [[nodiscard]] const Material* material(MaterialHandle handle) const;
    /// @brief Instances that use it switch to defaultMaterial().
    void destroyMaterial(MaterialHandle handle);
    /// @brief Plain white dielectric used when none is given. Cannot be destroyed.
    [[nodiscard]] MaterialHandle defaultMaterial() const { return defaultMaterial_; }
    /// @brief Every live material, in slot order (for editors).
    [[nodiscard]] std::vector<MaterialHandle> materials() const;

    // -- Instances ------------------------------------------------------------------
    /// @brief Place a mesh in the world. An invalid `material` means defaultMaterial().
    [[nodiscard]] Expected<InstanceHandle> addInstance(MeshHandle mesh, MaterialHandle material,
                                                       const glm::mat4& transform);
    void setTransform(InstanceHandle instance, const glm::mat4& transform);
    [[nodiscard]] std::optional<glm::mat4> transform(InstanceHandle instance) const;
    void setMaterial(InstanceHandle instance, MaterialHandle material);
    /// @brief Hidden instances keep their data but are not sent to the GPU.
    void setVisible(InstanceHandle instance, bool visible);
    /// @brief Whether the instance is drawn into shadow maps (default true).
    void setCastShadows(InstanceHandle instance, bool castShadows);
    /// Whether the camera sees the instance (it does by default). One that it does not still
    /// casts shadows and shows in reflection probes and ray-traced reflections: the body of
    /// a player who looks out of its eyes.
    void setVisibleToCamera(InstanceHandle instance, bool visible);
    /// Whether ray-traced reflections show the instance (they do by default): off for arms and
    /// tools drawn for a first-person view.
    void setVisibleInReflections(InstanceHandle instance, bool visible);
    void removeInstance(InstanceHandle instance);
    /// @brief Pose a skinned instance: joint j's matrix takes the mesh's bind-pose vertices
    /// to the instance's object space (for glTF: inverse(meshNodeWorld) * jointWorld *
    /// inverseBindMatrix[j]). Matrices past meshJointCount are ignored; missing ones keep
    /// their value (a new instance starts in the bind pose: identity). The vertices are
    /// re-posed on the GPU the next frame and the instance's bounds follow; an unchanged
    /// pose costs nothing. Returns false for an instance of an unskinned mesh.
    bool setSkinPose(InstanceHandle instance, std::span<const glm::mat4> joints);
    /// @brief The instance's joint matrices (empty if it is not skinned).
    [[nodiscard]] std::span<const glm::mat4> skinPose(InstanceHandle instance) const;
    /// @brief Set the morph target weights of an instance of a mesh with morph targets
    /// (usually 0 to 1; any value extrapolates). Extra weights are ignored; missing ones
    /// keep their value (a new instance starts with the targets' default weights). Blended
    /// on the GPU the next frame, before skinning; an unchanged set costs nothing. Returns
    /// false for an instance of a mesh without morph targets.
    bool setMorphWeights(InstanceHandle instance, std::span<const f32> weights);
    /// @brief Move the vertices of an instance of a dynamic mesh: one position for each, in object space, and as many normals
    /// and tangents (w = bitangent sign) or none, which leaves them as they are. Uploaded with the next frame; an
    /// instance that is not set again costs nothing. Returns false for another number of positions or another kind of mesh.
    bool setVertices(InstanceHandle instance, std::span<const glm::vec3> positions, std::span<const glm::vec3> normals = {},
                     std::span<const glm::vec4> tangents = {});
    /// @brief Draw an instance of a skinned or morphed mesh with these vertices (one for each of the mesh's, in object space) instead of its pose, from
    /// the next frame on, until they are released: for skins that the application computes. As setVertices for the rest.
    bool overrideVertices(InstanceHandle instance, std::span<const Vertex> vertices);
    void releaseVertices(InstanceHandle instance);
    /// @brief The instance's morph weights (empty if its mesh has no morph targets).
    [[nodiscard]] std::span<const f32> morphWeights(InstanceHandle instance) const;
    /// @brief Object-space bounding sphere the instance is culled with (skinned: its current pose).
    [[nodiscard]] std::optional<Sphere> instanceBounds(InstanceHandle instance) const;

    // -- Lights ---------------------------------------------------------------------
    [[nodiscard]] Expected<LightHandle> addLight(const LightDesc& light);
    /// @return false if the handle is stale
    bool updateLight(LightHandle handle, const LightDesc& light);
    [[nodiscard]] const LightDesc* light(LightHandle handle) const;
    void removeLight(LightHandle handle);
    [[nodiscard]] std::vector<LightHandle> lights() const;

    // -- Fog volumes ----------------------------------------------------------------
    [[nodiscard]] Expected<FogVolumeHandle> addFogVolume(const FogVolumeDesc& volume);
    /// @return false if the handle is stale
    bool updateFogVolume(FogVolumeHandle handle, const FogVolumeDesc& volume);
    [[nodiscard]] const FogVolumeDesc* fogVolume(FogVolumeHandle handle) const;
    void removeFogVolume(FogVolumeHandle handle);
    [[nodiscard]] std::vector<FogVolumeHandle> fogVolumes() const;

    // -- Reflection probes ------------------------------------------------------------
    /// @brief Add a probe; it is captured in a coming frame (SceneView::probes).
    /// Fails when GpuSceneConfig::maxReflectionProbes are in the scene.
    [[nodiscard]] Expected<ReflectionProbeHandle> addReflectionProbe(const ReflectionProbeDesc& probe);
    /// @brief Change a probe. It is captured again when its capture changes (transform,
    /// capture offset or distance); blending and intensity apply at once.
    /// @return false if the handle is stale
    bool updateReflectionProbe(ReflectionProbeHandle handle, const ReflectionProbeDesc& probe);
    [[nodiscard]] const ReflectionProbeDesc* reflectionProbe(ReflectionProbeHandle handle) const;
    void removeReflectionProbe(ReflectionProbeHandle handle);
    [[nodiscard]] std::vector<ReflectionProbeHandle> reflectionProbes() const;
    /// @brief Capture the probe again in a coming frame (after the scene or lights changed).
    void captureReflectionProbe(ReflectionProbeHandle handle);
    /// @brief Capture every probe again, over the coming frames.
    void captureReflectionProbes();
    /// @brief The probe has been captured at least once (it lights the scene).
    [[nodiscard]] bool reflectionProbeReady(ReflectionProbeHandle handle) const;

    // -- Models ---------------------------------------------------------------------
    /// @brief Upload every mesh, texture and material of a loaded model (blocking).
    /// Images used as base color or emissive are uploaded as sRGB, others as linear.
    [[nodiscard]] Expected<ModelHandle> uploadModel(const ModelData& model);
    /// @brief Create one instance per mesh of each node in the model's default scene,
    /// at `transform * node.world`. Skinned meshes are posed by their joints' default-scene
    /// transforms (once: Scene::instantiate keeps them following the joint entities).
    std::vector<InstanceHandle> instantiate(ModelHandle model, const glm::mat4& transform = glm::mat4(1.f));
    [[nodiscard]] const ModelInfo* model(ModelHandle handle) const;
    /// @brief Remove the model's instances and free its meshes, materials and textures.
    void destroyModel(ModelHandle handle);
    [[nodiscard]] std::vector<ModelHandle> models() const;

    // -- Ocean ----------------------------------------------------------------------
    /// @brief The wave cascades that materials with oceanSurface draw with (Ocean calls
    /// this every frame). cascadeCount 0 turns them off.
    void setOceanWaves(const OceanWaves& waves);
    [[nodiscard]] const OceanWaves& oceanWaves() const;

    // -- Custom shading ---------------------------------------------------------------
    /// @brief Draw the scene's meshes with an application's surface shader: a Slang
    /// module that defines customSurface and/or customColor and includes passes/mesh.slang
    /// (see shaders/iroha/custom.slang). Its hooks shade the materials whose
    /// Material::customShader is not 0; the others look as before. Every draw pipeline is
    /// rebuilt from the module; on failure (missing module or entry point, compile error)
    /// the current ones stay and the error is returned. An application that always uses the same one
    /// starts twice as fast with GpuSceneConfig::surfaceShader. An empty name returns to the
    /// engine's passes/mesh. Hot reload recompiles the module like any other.
    [[nodiscard]] Expected<void> setSurfaceShader(std::string_view module);
    /// @brief The module the meshes are drawn with ("passes/mesh" unless set).
    [[nodiscard]] const std::string& surfaceShader() const;

    // -- Rendering ------------------------------------------------------------------
    /// @brief Add the scene passes to this frame's graph: reset counters, cull, assign
    /// lights to clusters, render shadow maps, light and integrate the fog froxels (when
    /// SceneView::fog is enabled), draw (opaque, masked, sky, then blended), and read
    /// back statistics. `color` must have GpuSceneConfig::colorFormat, `depth`
    /// kDepthFormat and `velocity` GpuSceneConfig::velocityFormat, all the same size.
    /// Velocity is cleared to 0 and written by opaque and masked geometry and the sky.
    void addPasses(FrameContext& frame, const SceneView& view, GraphImage color, GraphImage depth,
                   GraphImage velocity);
    /// @brief addPasses with a transient velocity target, for when nothing needs velocity.
    void addPasses(FrameContext& frame, const SceneView& view, GraphImage color, GraphImage depth);

    /// @brief The GPU can run ray-traced global illumination (GpuInfo::rayQuery).
    [[nodiscard]] bool globalIlluminationSupported() const;
    /// The GPU has the ray queries that ReflectionSettings::rayTraced needs.
    [[nodiscard]] bool rayTracingSupported() const;

    [[nodiscard]] GpuSceneStats stats() const;

    // -- Where the clouds are (SceneView::clouds), for the application: the same clouds that are drawn,
    // as of the last frame. For a few questions a frame: each costs some microseconds to tens of them.

    /// @brief Whether the three below know: a few frames after clouds are first drawn. Until then,
    /// and without clouds, they answer as for a clear sky.
    [[nodiscard]] bool cloudsKnown() const;
    /// @brief How thick the cloud is at a point: extinction in 1/m, 0 = in the clear. One sees about
    /// 3 / density meters far.
    [[nodiscard]] f32 cloudDensity(const glm::vec3& position) const;
    /// @brief Share of the light (0..1) that the clouds let through between two points.
    [[nodiscard]] f32 cloudTransmittance(const glm::vec3& from, const glm::vec3& to) const;
    /// @brief Share of the sun's (or at night the moon's) light that gets through to a point: 0 = in a thick
    /// cloud's shadow. Geometry does not count.
    [[nodiscard]] f32 cloudSunlight(const glm::vec3& position) const;

private:
    struct Impl;
    explicit GpuScene(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
    MaterialHandle defaultMaterial_;
};

} // namespace iroha
