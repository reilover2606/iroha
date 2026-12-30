#pragma once

// C++ mirrors of the structs in shaders/iroha/scene.slang (scalar layout). Keep the two
// files in sync; the static_asserts catch size drift.

#include "iroha/core/types.hpp"

#include <glm/mat4x4.hpp>
#include <glm/vec2.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

namespace iroha::gpu {

inline constexpr u32 kNoTexture = 0xFFFFFFFFu;
inline constexpr u32 kNoIndex = 0xFFFFFFFFu;
inline constexpr u32 kMaterialDoubleSided = 1u << 0;
inline constexpr u32 kMaterialUnlit = 1u << 1;
inline constexpr u32 kMaterialTransmissive = 1u << 2; ///< transmission > 0 and not blended: own bucket
inline constexpr u32 kMaterialOcean = 1u << 3;        ///< Material::oceanSurface
inline constexpr u32 kMaterialSubsurface = 1u << 4;   ///< subsurface > 0 (opaque or masked)
inline constexpr u32 kMaterialHair = 1u << 5;         ///< Material::hair: the hair BSDF
inline constexpr u32 kMaterialWindWhole = 1u << 6;    ///< Material::windWhole
inline constexpr u32 kOceanMaxCascades = 4;

// SceneGlobals::flags
inline constexpr u32 kSceneOrthographic = 1u << 0;
inline constexpr u32 kSceneCapture = 1u << 1; ///< a reflection probe's picture

// GpuView::flags
inline constexpr u32 kViewShadow = 1u << 0;  ///< no blended draws, no non-casters
inline constexpr u32 kViewNoCull = 1u << 1;  ///< frustum culling off
inline constexpr u32 kViewNoNear = 1u << 2;  ///< ignore the near plane (depth-clamped shadow cascades)
inline constexpr u32 kViewCaustic = 1u << 3; ///< caustic view: no blended draws, transmissive draws kept
inline constexpr u32 kViewProbe = 1u << 4;   ///< reflection probe face: no blended or transmissive draws
inline constexpr u32 kViewResting = 1u << 5; ///< shadow view: no kDrawMoving draws
inline constexpr u32 kViewMoving = 1u << 6;  ///< shadow view: kDrawMoving draws only

// Probe::flags
inline constexpr u32 kProbeSphere = 1u << 0;   ///< the unit sphere of the transform (else the cube [-1, 1]^3)
inline constexpr u32 kProbeParallax = 1u << 1; ///< reflections are parallax-corrected against the volume

// Caustics::flags
inline constexpr u32 kCausticsEnabled = 1u << 0;
inline constexpr u32 kCausticsVolumetric = 1u << 1;
inline constexpr u32 kCausticFixedScale = 1024; ///< accumulation buffers hold irradiance ratio x this

// Draw::material
inline constexpr u32 kDrawMaterialMask = 0x00FFFFFFu;
inline constexpr u32 kDrawNoShadow = 1u << 31;
inline constexpr u32 kDrawNoCamera = 1u << 29; ///< the camera does not see it
inline constexpr u32 kDrawMoving = 1u << 30; ///< drawn over the resting casters in split shadow maps

inline constexpr u32 kLightDirectional = 0;
inline constexpr u32 kLightPoint = 1;
inline constexpr u32 kLightSpot = 2;

inline constexpr u32 kShadowOrthographic = 0; ///< Shadow::kind: a sun cascade
inline constexpr u32 kShadowPerspective = 1;  ///< a spot light's map
inline constexpr u32 kShadowCube = 2;         ///< a point light's cube map

inline constexpr u32 kClusterX = 16;
inline constexpr u32 kClusterY = 9;
inline constexpr u32 kClusterZ = 24;
inline constexpr u32 kClusterCount = kClusterX * kClusterY * kClusterZ;
inline constexpr u32 kClusterMaxLights = 128;

inline constexpr u32 kSkyNone = 0;
inline constexpr u32 kSkyProcedural = 1;
inline constexpr u32 kSkyTexture = 2;

inline constexpr u32 kAmbientHemisphere = 0;
inline constexpr u32 kAmbientEnvironment = 1;

// Counters per view: the commands in each bucket, then those below.
inline constexpr u32 kCountStride = 24;
inline constexpr u32 kCountReserved = 8;   ///< + bucket (of the first four): commands promised to clustered draws
inline constexpr u32 kCountTriangles = 12; ///< drawn
inline constexpr u32 kCountClusters = 13;  ///< drawn
inline constexpr u32 kCountDraws = 16;     ///< + bucket: draws, whatever number of commands each has

// Fog::flags
inline constexpr u32 kFogEnabled = 1u << 0;
inline constexpr u32 kFogShadows = 1u << 1;
inline constexpr u32 kFogLocalLights = 1u << 2;

inline constexpr u32 kFogVolumeBox = 0;
inline constexpr u32 kFogVolumeEllipsoid = 1;

struct Material {
    glm::vec4 baseColorFactor;
    glm::vec3 emissive;
    f32 alphaCutoff;
    f32 metallic;
    f32 roughness;
    f32 normalScale;
    f32 occlusionStrength;
    u32 baseColorTexture;
    u32 metallicRoughnessTexture;
    u32 normalTexture;
    u32 occlusionTexture;
    u32 emissiveTexture;
    u32 alphaMode;
    u32 flags;
    u32 transmissionTexture;
    f32 ior;
    f32 transmission;
    f32 thickness;
    f32 attenuationDistance; ///< 0 = no absorption
    glm::vec3 attenuationColor;
    u32 thicknessTexture;
    f32 dispersion;          ///< 20 / Abbe number, 0 = none
    u32 displacementTexture; ///< RGB: object-space offset
    f32 displacementScale;
    f32 displacementBound;   ///< largest offset length (object units)
    f32 subsurface;          ///< share of the diffuse lobe that scatters (0 = off)
    glm::vec3 subsurfaceRadius; ///< Burley scatter distance per channel (mesh units)
    f32 diffuseTransmission;
    glm::vec3 diffuseTransmissionColor;
    u32 diffuseTransmissionTexture;      ///< A channel
    u32 diffuseTransmissionColorTexture; ///< sRGB RGB
    u32 sheenColorTexture;     ///< sRGB RGB
    u32 sheenRoughnessTexture; ///< A channel
    glm::vec3 sheenColor;      ///< KHR_materials_sheen color, 0 = no sheen
    f32 sheenRoughness;        ///< perceptual
    f32 anisotropyStrength;    ///< KHR_materials_anisotropy
    f32 anisotropyRotation;    ///< radians, counterclockwise from the tangent
    u32 anisotropyTexture;     ///< RG: direction in tangent space (-1..1), B: strength
    f32 hairShift;             ///< cuticle tilt (radians)
    f32 hairScatter;           ///< multiple scattering (diffuse) amount
    f32 hairSpecular;          ///< primary highlight (R lobe) scale
    u32 customShader;          ///< Material::customShader (0 = none)
    u32 customTextures[4];     ///< packed, NO_TEXTURE = none
    u32 flowTexture;           ///< RG: velocity along object X, Z (m/s), B: foam
    glm::vec4 customParams[2];
    u32 clearcoatTexture;          ///< R channel
    u32 clearcoatRoughnessTexture; ///< G channel
    u32 clearcoatNormalTexture;
    f32 clearcoat;                 ///< KHR_materials_clearcoat weight, 0 = no coat
    f32 clearcoatRoughness;        ///< perceptual
    f32 clearcoatNormalScale;
    f32 windBend;                  ///< lean (fraction of windHeight) at 10 m/s, 0 = none
    f32 windFlutter;               ///< flutter amplitude (mesh units) at 10 m/s
    f32 windFrequency;             ///< sway (Hz)
    f32 windHeight;                ///< mesh units, 0 = the top of the mesh's bounds
    u32 windGroup;                 ///< vertices per stem, 0 = one stem
    f32 windRipples;               ///< strength of wind ripples (water), 0 = none
};
static_assert(sizeof(Material) == 320);

struct Draw {
    glm::vec4 model[3];
    glm::vec4 normalMatrix[3];
    glm::vec4 boundsSphere;
    u32 baseVertex;
    u32 firstIndex;
    u32 indexCount;
    u32 material; ///< material index | kDraw...
    glm::vec4 prevModel[3]; ///< model matrix rows of the previous frame (velocity)
    u32 prevBaseVertex;     ///< vertices of the previous frame (skinned draws), else baseVertex
    f32 strandRootWidth;    ///< strand meshes: ribbon width at the root (mesh units), 0 = not strands
    f32 strandTipWidth;     ///< at the tip
    u32 clusters;           ///< 1 + the slot of its ClusterHeader in the vertex buffer, 0 = drawn as a whole
};
static_assert(sizeof(Draw) == 192);

/// Before a mesh's MeshClusters, in the vertex buffer, each in the place of a vertex.
/// Then its MeshClusterLevels, MeshClusters and MeshClusterGroups, each kind from a slot of its own on.
struct ClusterHeader {
    glm::vec4 sphere;  ///< around those of all groups
    u32 levels;
    u32 firstCluster;  ///< in slots from the header
    u32 firstGroup;
    u32 pad[5];
};
static_assert(sizeof(ClusterHeader) == 48);

/// passes/cull.slang: up to 64 clusters of a draw, to be tested for a view.
struct ClusterTask {
    u32 draw;
    u32 view;
    u32 first;
    u32 mask[2];
};
static_assert(sizeof(ClusterTask) == 20);

/// The head of the task buffer: for each of the two steps, the groups to dispatch and the tasks there are.
struct ClusterWork {
    u32 groups[3];
    u32 count;
};
static_assert(sizeof(ClusterWork) == 16);
inline constexpr u32 kClusterTaskRow = 128;

struct DrawCommand {
    u32 indexCount;
    u32 instanceCount;
    u32 firstIndex;
    i32 vertexOffset;
    u32 firstInstance;
};
static_assert(sizeof(DrawCommand) == 20);

struct View {
    glm::mat4 viewProj;
    glm::vec4 frustum[6];
    glm::vec4 eye; ///< w = 1: the viewer's position; w = 0: the unit direction toward it (orthographic)
    u32 commandBase;
    u32 countBase;
    u32 flags;
    f32 texelSize; ///< shadow and caustic views: a texel's world size (w = 1 eyes: at unit distance)
    /// viewProj maps (world position - origin.xyz), so that it holds small numbers far from
    /// the world origin (shadow views: anchored near the camera or light). w: shadow views
    /// skip draws fewer texels across (ShadowSettings::minCasterTexels).
    glm::vec4 origin;
    glm::uvec4 clusterCommands; ///< room for commands of clusters in each of the first four buckets
    f32 detail; ///< errors of clusters up to this go unseen, world size (w = 1 eyes: at unit distance)
    u32 pad[3];
};
static_assert(sizeof(View) == 240);

struct Light {
    glm::vec3 position;
    f32 range;
    glm::vec3 direction; ///< the direction the light travels
    u32 type;
    glm::vec3 color;     ///< color * intensity
    i32 shadow;          ///< index into SceneGlobals::shadows, -1 = none
    f32 spotScale;
    f32 spotOffset;
    f32 sourceRadius; ///< radius of the visible emitter (m), 0 = not drawn
    f32 pad1;
};
static_assert(sizeof(Light) == 64);

struct Shadow {
    /// (World position - origin.xyz) to clip space. kShadowCube: column 0 holds
    /// (a, b, near, far), the depth stored for a point at distance m along a face's axis
    /// being a + b / m.
    glm::mat4 viewProj;
    u32 texture;     ///< bindless sampled index of the depth map (a cube for kShadowCube)
    f32 texelScale;  ///< world size of a texel (orthographic) or per unit of distance (perspective, cube)
    u32 kind;        ///< kShadow*
    f32 pad;
    /// The map's anchor near the camera (sun) or light (spot), keeping viewProj's numbers
    /// small and precise far from the world origin. w unused; zero for kShadowCube.
    glm::vec4 origin;
};
static_assert(sizeof(Shadow) == 96);

struct FogVolume {
    glm::vec4 worldToLocal[3]; ///< rows: world to the unit shape ([-1, 1]^3 or the unit sphere)
    glm::vec3 scattering;      ///< albedo * density (1/m)
    f32 extinction;            ///< density (1/m)
    glm::vec3 emission;        ///< pre-exposed radiance added per meter
    u32 shape;
    f32 edgeFade;
    f32 pad[3];
};
static_assert(sizeof(FogVolume) == 96);

struct Fog {
    glm::mat4 invView;
    glm::mat4 prevView;       ///< last frame's view (reprojection)
    glm::vec3 albedo;
    f32 density;
    f32 baseHeight;
    f32 heightFalloff;
    f32 anisotropy;
    f32 ambientScale;
    glm::vec3 jitter;         ///< this frame's sample offset inside each froxel, 0..1
    f32 range;
    f32 prevRange;
    f32 historyWeight;        ///< 0 = no usable history
    f32 historyScale;         ///< this frame's pre-exposure / last frame's
    f32 maxDistance;
    glm::uvec3 grid;
    u32 flags;
    u32 scatterOut;           ///< storage index: this frame's lit froxels
    u32 historyIn;            ///< sampled index: last frame's lit froxels
    u32 scatterIn;            ///< sampled index: this frame's lit froxels (integration)
    u32 integratedOut;        ///< storage index: integrated fog
    u32 integrated;           ///< sampled index: integrated fog
    u32 volumeCount;
    u32 lightGrid;            ///< sampled index: the probe grids' light, coarser (kNoIndex without them)
    u32 lightGridOut;         ///< storage index
    u64 volumes;              ///< FogVolume array
    u64 columns;              ///< u32 per froxel column: slices in use, then per 8 x 8 columns (0 = all slices)
    glm::vec4 depthParams;    ///< proj[2][2], proj[2][3], proj[3][2], proj[3][3]
    u64 prevColumns;          ///< last frame's `columns` (0 = it had all slices)
    u64 pad2;
};
static_assert(sizeof(Fog) == 288);

/// Caustics of the frame: the light-space region, its images and accumulation buffers.
struct Caustics {
    glm::mat4 viewProj;    ///< world to the caustic light's clip space (orthographic, reverse-Z)
    glm::mat4 invViewProj; ///< caustic clip space to world
    glm::vec3 lightDir;    ///< direction the light travels
    f32 intensity;
    glm::uvec3 volumeGrid;
    u32 flags;             ///< kCaustics*
    u32 resolution;        ///< photons and caustic map texels per side
    u32 depthOpaque;       ///< sampled: opaque depth from the light
    u32 depthFront;        ///< sampled: nearest of opaque and transmissive front faces
    u32 depthBack;         ///< sampled: nearest of opaque and transmissive back faces
    u32 frontNormal;       ///< sampled: front-face shading normal (xyz)
    u32 frontTint;         ///< sampled: transmitted color of the front face (rgb)
    u32 frontDraw;         ///< sampled: draw index + 1 of the front face (r), 0 = none
    u32 backNormal;        ///< sampled: back-face outward normal (xyz)
    u32 mapOut;            ///< storage: caustic map (rgb irradiance ratio)
    u32 map;               ///< sampled: caustic map
    u32 volumeOut;         ///< storage: caustic volume
    u32 volume;            ///< sampled: caustic volume
    f32 depthRange;        ///< meters between the near and far planes of the light's box
    f32 texelSize;         ///< meters per caustic map texel
    f32 volumeRatio;       ///< weight of a volume photon relative to its ratio in the map
    u32 volumeStride;      ///< every volumeStride-th photon in x and y also lights the volume
    u64 accumMap;          ///< u32 x 3 planes x resolution^2
    u64 accumVolume;       ///< u32 x 3 planes x volume texels
};
static_assert(sizeof(Caustics) == 240);

struct Ocean {
    glm::vec4 patchSize;
    glm::uvec4 displacement; ///< packed texture references
    glm::uvec4 derivatives;
    glm::vec3 absorption;
    f32 level;
    glm::vec3 scattering;
    u32 cascadeCount; ///< 0 = no ocean
    glm::vec3 foamColor;
    f32 texels;
    f32 lodSpacing;
    f32 lodGrowth;
    f32 crestGlow;
    u32 shoreField;   ///< packed texture reference, kNoTexture = no seabed
    glm::vec4 shoreRegion;
    glm::vec4 shoreWindow;
    glm::vec4 shoreDepth;
    u32 shoreDisplacement;
    u32 shoreDerivatives;
    f32 shoreFoamScale;
    f32 pad;
};
static_assert(sizeof(Ocean) == 176);

inline constexpr u32 kGiMaxCascades = 6;
inline constexpr u32 kGiLightCasts = 1u << 31;

/// One global illumination probe.
struct GiProbe {
    glm::vec3 offset; ///< from its grid point (m)
    u32 state;        ///< GI_PROBE_* and the age
};
static_assert(sizeof(GiProbe) == 16);
inline constexpr u64 kGiStatsSize = 16; ///< GiStats in shaders/iroha/scene.slang

/// Ray-traced global illumination; see GpuGi in shaders/iroha/scene.slang.
struct Gi {
    glm::vec4 origin[kGiMaxCascades];
    glm::ivec4 cell[kGiMaxCascades];
    glm::ivec4 oldCell[kGiMaxCascades];
    glm::vec4 scale[kGiMaxCascades];
    glm::uvec4 turn[kGiMaxCascades];
    glm::uvec3 counts;
    u32 cascadeCount;
    u32 irradiance, distance, irradianceOut, distanceOut;
    glm::vec2 irradianceTexel, distanceTexel;
    u64 probes, indices, lights, rays, stats, tlas;
    u32 rayCount, fixedRayCount, localLightCount, frame;
    f32 intensity, hysteresis, rayDistance, normalBias, viewBias, maxRadiance;
    u32 specularOcclusion;
    u32 vegetation;
    u64 probeLight;
    u64 pad1;
};
static_assert(sizeof(Gi) == 80 * kGiMaxCascades + 16 * 3 + 48 + 48 + 16);
constexpr u32 kGiProbeLightSize = 48;

/// The grids' light on screen at half resolution (GpuGiScreen).
struct GiScreen {
    u32 light[6];
    u32 surface, surfaceOut;
    u32 lightOut[6];
    glm::uvec2 size;
};
static_assert(sizeof(GiScreen) == 64);

/// Push constants of passes/wind.slang.
struct WindPush {
    u64 globals;
    u32 target;
    u32 size;
};

/// Push constants of passes/gi.slang.
struct GiPush {
    u64 globals;
    u32 cascade;
    u32 depth; ///< csScreen: sampled depth buffer
};

// -- Clouds (iroha/clouds.slang, passes/clouds.slang); scene.slang explains the fields ----

struct CloudLayerData {
    glm::vec4 shape, form, detail, pattern, cells, regions, billow, fine, motion, lean;
};

struct CloudSheetData {
    glm::vec4 shape, pattern, cells, regions, motion;
};

struct Clouds {
    glm::mat4 invViewProjNoJitter;
    CloudLayerData layers[4];
    CloudSheetData sheets[3];
    glm::vec4 shells[4];
    glm::vec4 mapRegion;
    glm::vec4 albedo; ///< a: multiplier of the sunlight
    f32 ambientScale, anisotropy, invHaze, maxDistance;
    f32 invDiameter, groundLevel, stepGrowth, response;
    u32 layerCount, sheetCount, shellCount, map;
    u32 shapeNoise, detailNoise, weather, steps;
    u32 lightSteps, frame, phase, interleaved;
    glm::uvec2 size, traceSize;
    glm::uvec2 fullSize;
    u32 divisor, historyValid;
    f32 historyScale;
    u32 color, place, colorOut;
    u32 placeOut, prevColor, prevPlace, lightCount;
    glm::vec4 toLight[2];
    glm::vec4 lightColor[2];
    glm::vec4 shadowPlane;
    glm::vec4 shadowWindow[2];
    glm::ivec4 shadowShift;
    glm::uvec4 shadowAnchor;
    u32 shadowMap, shadowBefore, shadowOut, shadowSize;
    u32 shadowPhases, shadowPhase, shadowValid, shadowLight;
    f32 shadowSheets;
    u32 cubeOut, cubeSize, cubeFace;
    u64 skySH; ///< vec4 x 9
    u64 state; ///< CloudState
};
static_assert(sizeof(Clouds) == 64 + 4 * 160 + 3 * 80 + 64 + 32 + 16 * 9 + 16 * 9 + 16 * 4);

struct CloudState {
    f32 sun, ground, valid, pad;
};

struct CloudPush {
    u64 globals;
    u32 depth;
    u32 color, place;
    u32 target;
    u32 size;
    u32 pad;
    u64 clouds;   ///< csCube: the clouds with fewer steps
    u64 readback; ///< csState: CloudState; csMap: u32 x size²
};
static_assert(sizeof(CloudPush) == 48);

struct SceneGlobals {
    glm::mat4 viewProj;
    glm::mat4 view;
    glm::mat4 proj;
    glm::mat4 invViewProj;
    glm::mat4 viewProjNoJitter; ///< viewProj without the TAA jitter
    glm::mat4 prevViewProj;     ///< last frame's viewProjNoJitter
    glm::vec4 cameraPosition;
    glm::vec4 viewport;      ///< width, height, 1 / width, 1 / height
    glm::vec4 clusterParams; ///< near, far, slice scale, slice bias
    glm::vec4 projParams;    ///< proj[0][0], proj[1][1], proj[3][0], proj[3][1]
    glm::vec4 cascadeSplits; ///< view depth where each cascade ends
    glm::vec4 skyZenith;
    glm::vec4 skyHorizon;
    glm::vec4 skyGround;
    glm::vec4 ambientSky;
    glm::vec4 ambientGround;
    glm::vec4 shadowParams;  ///< normal bias (texels), filter radius (texels), cascade fade fraction, unused
    glm::vec4 exposure;      ///< pre-exposure, emissive scale (luminance per unit * pre-exposure), unused, unused
    glm::vec4 environment;   ///< radiance scale of the environment maps, last specular mip, unused, unused
    glm::vec4 wind;          ///< x, z of the unit direction the wind blows toward, speed (m/s), gust strength
    u64 vertices;
    u64 draws;
    u64 materials;
    u64 commands;
    u64 counts;
    u64 views;
    u64 lights;
    u64 shadows;
    u64 clusterLights;
    u64 clusterCounts;
    u64 fog;                ///< Fog
    u64 caustics;           ///< Caustics
    u64 environmentSH;      ///< vec4 x 9: L2 SH of the environment's irradiance / pi (unscaled)
    u64 ocean;              ///< Ocean
    u32 drawCount;
    u32 viewCount;
    u32 lightCount;
    u32 directionalCount;
    u32 cascadeCount;
    i32 sunShadowLight; ///< index of the directional light that owns the cascades, -1 = none
    u32 flags;
    u32 debugView;
    u32 skyMode;
    u32 skyTexture;     ///< packed texture reference
    u32 shadowSampler;  ///< bindless index of the comparison sampler
    u32 sunLight;       ///< light drawn as the sun disk, kNoIndex = none
    u32 bucketOffset[10];///< start of each bucket inside a view's command region; [8] = total
    i32 causticLight;   ///< directional light whose light the caustics carry, -1 = none
    u32 environmentCube;///< sampled cube: GGX-prefiltered environment
    u32 brdfLut;        ///< sampled 2D: split-sum scale and bias
    u32 ambientMode;    ///< kAmbient*
    u32 sheenLut;       ///< sampled 2D: Charlie sheen directional albedo by (NoV, sheen roughness)
    f32 time;           ///< SceneView::time (seconds)
    u64 probes;         ///< Probe x probeCount, in blending order
    u64 probeSH;        ///< vec4 x 9 per probe slot: L2 SH of each probe's irradiance / pi
    u32 probeCount;
    u32 pad0;
    glm::vec4 prevWind;      ///< `wind` last frame (vegetation's motion vectors)
    f32 prevTime;            ///< `time` last frame
    f32 gustSize;            ///< meters between gusts
    f32 windTurbulence;      ///< Wind::turbulence
    f32 windDetailDistance;  ///< Wind::detailDistance, 0 = everywhere
    glm::vec4 windEye;       ///< xyz: the camera vegetation's detail is measured from (kept by probe captures)
    u64 gi;                  ///< Gi x 3: shading's, the one the rays read, one that is off
    u64 giScreen;            ///< GiScreen (0 = none)
    glm::vec4 windWindow;     ///< the wind map: world xz of its first corner, 1 / its side (m)
    glm::vec4 prevWindWindow; ///< last frame's
    u32 windMap;              ///< sampled, kNoIndex = none
    u32 prevWindMap;
    u64 clouds;               ///< Clouds (0 = none)
    glm::vec4 sunDisk;
    glm::vec4 sunDiskColor;
    glm::vec4 moonDisk;
    glm::vec4 moonDiskColor;
    u32 moonTexture;
    u32 pad1[3];
};
static_assert(sizeof(SceneGlobals) == 64 * 6 + 16 * 14 + 8 * 16 + 4 * 12 + 4 * 10 + 32 + 48 + 16 + 48 + 80);

/// A local reflection probe as shading reads it (lighting.slang, ambientRadiance).
struct Probe {
    glm::vec4 worldToLocal[3]; ///< rows of the world to unit-volume transform
    glm::vec4 extent;          ///< half lengths of the volume's axes (m), blend distance outside it (m)
    glm::vec4 capture;         ///< capture position, radiance scale (intensity x pre-exposure ratio)
    u32 cube;                  ///< sampled cube: the prefiltered capture
    u32 flags;                 ///< kProbe*
    f32 lodScale;              ///< last mip of the cube (roughness 1)
    u32 sh;                    ///< slot in SceneGlobals::probeSH
};
static_assert(sizeof(Probe) == 96);

/// Push constants of the environment passes (passes/environment.slang).
struct EnvironmentPush {
    u64 globals;
    u64 sh;            ///< vec4 x 9 output
    u32 source;        ///< capture: unused; downsample: storage, previous mip; prefilter / SH: sampled cube
    u32 target;        ///< storage: the mip written
    u32 size;          ///< face size of the mip written
    u32 sourceSize;    ///< face size of the source's mip 0
    f32 roughness;     ///< prefilter
    f32 lod;           ///< capture: panorama level; SH: source level read
    u32 sampleCount;   ///< prefilter
    u32 depth;         ///< probe copy: sampled depth cube of the capture
};
static_assert(sizeof(EnvironmentPush) == 48);

struct ScenePush {
    u64 globals;
    u32 bucket;
    u32 view;
    u32 background; ///< sampled index of the refraction background (mipmapped), kNoIndex = none
    u32 layer;      ///< layered shadow passes: the cube face drawn
    u32 backgroundDepth = kNoIndex; ///< sampled depth of the opaque scene behind refracting surfaces, kNoIndex = none
    u32 clouds = 0; ///< 1 = drawn after the clouds: apply them
};
static_assert(sizeof(ScenePush) == 32);

// passes/cull.slang
inline constexpr u32 kCullOcclusion = 1u << 0;    ///< split the camera's draws
inline constexpr u32 kCullHistory = 1u << 1;      ///< the pyramid holds the last frame
inline constexpr u32 kCullOrthographic = 1u << 2;
inline constexpr u32 kCullOpaque = 1u << 3;       ///< the depth prepass has the opaque buckets
inline constexpr u32 kCullMasked = 1u << 4;       ///< and the masked ones
inline constexpr u32 kCullClusters = 1u << 5; ///< cluster by cluster (SceneView::clusterCulling)
inline constexpr u32 kCullLate = 1u << 6;     ///< csClusters: the tasks of the late step

struct CullPush {
    u64 globals;
    u64 pyramid;
    glm::vec4 viewRows[3]; ///< world to view
    glm::vec4 proj;        ///< ndc = xy * (view xy / distance, or view xy if orthographic) + zw, jittered
    glm::vec2 depth;       ///< depth = y / distance - x, orthographic: y - x * distance
    glm::uvec2 size;       ///< the depth buffer's
    u32 levels;
    u32 flags;             ///< kCull*
    u32 lateView;
    u32 marks;             ///< where the marks of occlusion culling are, in commands
    u64 clusterWork;       ///< two ClusterWork, then the ClusterTasks
    u32 lateTasks;         ///< the first ClusterTask of the late step
    u32 pad;
};
static_assert(sizeof(CullPush) == 128);

struct OcclusionPyramidPush {
    u64 pyramid;
    u32 source; ///< level 0: the sampled depth buffer
    u32 level;
    glm::uvec2 sourceSize;
    glm::uvec2 targetSize;
    u32 sourceOffset; ///< of the level above, in floats
    u32 targetOffset;
};
static_assert(sizeof(OcclusionPyramidPush) == 40);

// passes/light_sources.slang
struct LightSourcePush {
    VkDeviceAddress globals;
    u32 firstLight;
    f32 minRadiusPixels;
    f32 maxRadiance;
    u32 pad;
};
static_assert(sizeof(LightSourcePush) == 24);

struct DepthCopyPush {
    u32 source; ///< sampled: the depth buffer
    u32 target; ///< storage: R32F
    glm::uvec2 size;
};
static_assert(sizeof(DepthCopyPush) == 16);

struct SubsurfacePush {
    u64 globals;
    u32 scatter; ///< sampled: rgb scattering light
    u32 draws;   ///< sampled R32F: draw index + 1 of subsurface materials, 0 = none
    u32 depth;   ///< sampled: scene depth
    u32 samples; ///< disk samples per pixel
    u32 frame;   ///< rotates the sample pattern (0 = fixed)
    u32 pad[3];
};
static_assert(sizeof(SubsurfacePush) == 40);

// passes/reflections.slang
struct DepthPyramidPush {
    u32 source; ///< sampled: the depth buffer or the level above
    u32 target; ///< storage R32F
    glm::uvec2 sourceSize;
    glm::uvec2 targetSize;
    u32 pad[2];
};
static_assert(sizeof(DepthPyramidPush) == 32);

struct ReflectionPush {
    u32 pyramid[12];   ///< sampled: level 0 = the depth buffer, level n = 1 / 2^n of it
    u64 globals;
    u32 levels;        ///< pyramid levels, the depth buffer included
    u32 color;         ///< sampled: the scene color, mipmapped
    u32 colorLevels;
    u32 depth;         ///< sampled: scene depth
    u32 normal;        ///< sampled: shading normal x 0.5 + 0.5
    u32 weight;        ///< sampled: reflectance (rgb), roughness (a)
    u32 velocity;      ///< sampled: screen-space velocity
    u32 source;        ///< sampled: the trace (temporal) or the accumulated result (composite)
    u32 history;       ///< sampled: last frame's accumulated result
    u32 target;        ///< storage: output
    glm::uvec2 size;   ///< trace resolution
    u32 frame;         ///< traced pixel of each 2 x 2 at half resolution (0 = fixed)
    u32 steps;         ///< iterations per ray
    f32 thickness;     ///< meters
    f32 maxRoughness;
    f32 feedback;      ///< history weight (0 = none)
    f32 historyScale;  ///< pre-exposure change since last frame
};
static_assert(sizeof(ReflectionPush) == 128);

/// Ray-traced reflections (passes/ray_reflections.slang), csTrace.
struct RayReflectionPush {
    u32 pyramid[12];   ///< as in ReflectionPush
    u64 globals;
    u32 levels;
    u32 color;
    u32 colorLevels;
    u32 depth;
    u32 normal;        ///< a: 0 = the acceleration structure does not know this surface
    u32 weight;
    u32 target;        ///< storage: radiance and confidence
    u32 distanceOut;   ///< storage: how far away what is reflected is (m)
    glm::uvec2 size;
    u32 frame;
    u32 steps;         ///< of the march through the depth buffer
    f32 thickness;
    f32 maxRoughness;
    f32 rayRoughness;  ///< rougher surfaces march alone
    u32 flags;         ///< bits 0-3: bounces, 4-7: shadow rays per hit, then kRayReflection...
    f32 rayDistance;
    u32 pad;
};
static_assert(sizeof(RayReflectionPush) == 128);
inline constexpr u32 kRayReflectionHalf = 1u << 8;     ///< rough surfaces trace one pixel of each 2 x 2
inline constexpr u32 kRayReflectionReuse = 1u << 9;    ///< take what is on screen from there
inline constexpr u32 kRayReflectionUnknown = 1u << 10; ///< there are surfaces the rays do not know

/// The same file's csFilter, csAccumulate and psComposite.
struct RayReflectionFilterPush {
    u64 globals;
    u32 depth;
    u32 normal;
    u32 weight;
    u32 source;        ///< sampled: radiance and confidence
    u32 distanceIn;    ///< sampled
    u32 target;        ///< storage
    u32 distanceOut;   ///< storage (csFilter)
    u32 velocity;      ///< sampled (csAccumulate)
    u32 history;       ///< sampled (csAccumulate)
    f32 feedback;
    f32 historyScale;
    f32 maxRoughness;
    f32 rayRoughness;
    u32 frame;
    u32 flags;
    u32 pad;
    glm::uvec2 size;
    glm::uvec2 pad1;
};
static_assert(sizeof(RayReflectionFilterPush) == 88);

struct SkinPush {
    u64 vertices;   ///< the scene vertex buffer
    u64 skin;       ///< the mesh's SkinVertex stream (unused without joints)
    u64 blocks;     ///< the mesh's MorphBlock runs, one per target (unused without targets)
    u64 morph;      ///< its MorphDeltas: offsets of the vertices the targets move
    u64 palette;    ///< this frame's joint matrices (three vec4 rows each) and morph targets in use (a row each)
    u32 source;     ///< first bind-pose vertex
    u32 target;     ///< first posed vertex
    u32 prevTarget; ///< first previous-frame vertex (positions only)
    u32 count;
    u32 pose;       ///< first row of this frame's joint matrices
    u32 prevPose;   ///< first row of last frame's
    u32 jointCount; ///< 0 = not skinned
    u32 targetCount;///< morph targets with a weight, this frame or last
    u32 targets;    ///< first row of theirs: (first block as uint bits, weight, last frame's weight, 0)
    u32 pad0;
};
static_assert(sizeof(SkinPush) == 80);

struct SunShaftPush {
    u64 globals;
    u32 source, target;
    glm::vec2 sunUv;
    glm::uvec2 size;
    f32 length;
    u32 frame, samples, pass;
    f32 intensity, anisotropy, fade;
    u32 pad;
};
static_assert(sizeof(SunShaftPush) == 64);

struct OitCompositePush {
    u32 accum;  ///< sampled: sum of weighted premultiplied colors (rgb), revealage = product of (1 - alpha) (a)
    u32 weight; ///< sampled: sum of the weights (r)
};

} // namespace iroha::gpu
