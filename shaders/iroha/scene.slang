// GPU scene data shared by the scene passes (GpuScene in C++).
// Every struct uses scalar layout and mirrors engine/src/render/gpu_scene_types.hpp.
module scene;

import iroha.bindless;

public static const uint DRAW_BUCKET_COUNT = 8; // (opaque, mask, blend, transmissive) x doubleSided
public static const uint BUCKET_TRANSMISSIVE = 6;

// Counters per view: the commands in each bucket, then those below.
public static const uint COUNT_STRIDE = 24;
public static const uint COUNT_RESERVED = 8;   // + bucket (of the first four): commands promised to clustered draws
public static const uint COUNT_TRIANGLES = 12; // drawn
public static const uint COUNT_CLUSTERS = 13;  // drawn
public static const uint COUNT_DRAWS = 16;     // + bucket: draws, whatever number of commands each has

public static const uint ALPHA_OPAQUE = 0;
public static const uint ALPHA_MASK = 1;
public static const uint ALPHA_BLEND = 2;

public static const uint MATERIAL_DOUBLE_SIDED = 1u << 0;
public static const uint MATERIAL_UNLIT = 1u << 1;
public static const uint MATERIAL_TRANSMISSIVE = 1u << 2; // transmission > 0 and not blended
public static const uint MATERIAL_OCEAN = 1u << 3;        // Material::oceanSurface: GpuOcean waves, world-space UVs
public static const uint MATERIAL_SUBSURFACE = 1u << 4;   // subsurface > 0, opaque or masked: scattered on screen
public static const uint MATERIAL_HAIR = 1u << 5;         // Material::hair: shaded by the hair BSDF
public static const uint MATERIAL_WIND_WHOLE = 1u << 6;   // Material::windWhole: the wind at the root for every vertex

public static const uint SCENE_ORTHOGRAPHIC = 1u << 0; // SceneGlobals.flags
public static const uint SCENE_CAPTURE = 1u << 1;      // a reflection probe's picture

public static const uint VIEW_SHADOW = 1u << 0;  // shadow view: skips blended draws and non-casters
public static const uint VIEW_NO_CULL = 1u << 1; // frustum culling off
public static const uint VIEW_NO_NEAR = 1u << 2; // ignore the near plane (depth-clamped cascades)
public static const uint VIEW_CAUSTIC = 1u << 3; // caustic view: skips blended draws, keeps transmissive ones
public static const uint VIEW_PROBE = 1u << 4;   // reflection probe face: skips blended and transmissive draws
public static const uint VIEW_RESTING = 1u << 5; // shadow view: no DRAW_MOVING draws
public static const uint VIEW_MOVING = 1u << 6;  // shadow view: DRAW_MOVING draws only

public static const uint PROBE_SPHERE = 1u << 0;   // GpuProbe.flags: the unit sphere (else the cube [-1, 1]^3)
public static const uint PROBE_PARALLAX = 1u << 1; // reflections parallax-corrected against the volume

public static const uint CAUSTICS_ENABLED = 1u << 0;    // GpuCaustics.flags
public static const uint CAUSTICS_VOLUMETRIC = 1u << 1;
public static const float CAUSTIC_FIXED_SCALE = 1024.0; // accumulation buffers: irradiance ratio x this

public static const uint DRAW_MATERIAL_MASK = 0x00FFFFFF;
public static const uint DRAW_NO_SHADOW = 1u << 31;
public static const uint DRAW_NO_CAMERA = 1u << 29; // the camera does not see it (shadows, probes and reflections do)
public static const uint DRAW_MOVING = 1u << 30;    // drawn over the resting casters in split shadow maps

public static const uint LIGHT_DIRECTIONAL = 0;
public static const uint LIGHT_POINT = 1;
public static const uint LIGHT_SPOT = 2;

public static const uint SHADOW_ORTHOGRAPHIC = 0; // GpuShadow.kind: a sun cascade
public static const uint SHADOW_PERSPECTIVE = 1;  // a spot light's map
public static const uint SHADOW_CUBE = 2;         // a point light's cube map

// Light clusters: CLUSTER_X x CLUSTER_Y screen tiles, CLUSTER_Z exponential depth slices.
public static const uint CLUSTER_X = 16;
public static const uint CLUSTER_Y = 9;
public static const uint CLUSTER_Z = 24;
public static const uint CLUSTER_COUNT = CLUSTER_X * CLUSTER_Y * CLUSTER_Z;
public static const uint CLUSTER_MAX_LIGHTS = 128;

public static const uint FOG_ENABLED = 1u << 0;      // GpuFog.flags
public static const uint FOG_SHADOWS = 1u << 1;
public static const uint FOG_LOCAL_LIGHTS = 1u << 2;
public static const uint FOG_VOLUME_BOX = 0;
public static const uint FOG_VOLUME_ELLIPSOID = 1;

public static const uint SKY_NONE = 0;
public static const uint SKY_PROCEDURAL = 1;
public static const uint SKY_TEXTURE = 2;

public static const uint AMBIENT_HEMISPHERE = 0;  // ambientSky / ambientGround
public static const uint AMBIENT_ENVIRONMENT = 1; // image-based: environmentSH and environmentCube

public static const uint OCEAN_MAX_CASCADES = 4;

public static const uint GI_MAX_CASCADES = 6;
public static const uint GI_PROBE_SOLID = 1u << 8;  // GiProbe.state: inside geometry, not used
public static const uint GI_PROBE_AIR = 1u << 9;    // no geometry near: updated less often
public static const uint GI_PROBE_CALM = 1u << 10;  // its light is steady: updated every other turn
public static const uint GI_PROBE_AGE = 0xFF;       // updates since the probe entered the window (saturates)

/// Packed texture reference: bindless sampled-image index in bits 0-23, bindless
/// sampler index in bits 24-31. 0xFFFFFFFF = no texture.
public static const uint NO_TEXTURE = 0xFFFFFFFF;
public static const uint NO_INDEX = 0xFFFFFFFF;

public struct Vertex {
    public float3 position;
    public float3 normal;
    public float4 tangent; // w = bitangent sign
    public float2 uv;
};

public struct GpuMaterial {
    public float4 baseColorFactor;
    public float3 emissive;       // emissiveFactor * emissiveStrength
    public float alphaCutoff;
    public float metallic;
    public float roughness;
    public float normalScale;
    public float occlusionStrength;
    public uint baseColorTexture; // packed texture references (see NO_TEXTURE)
    public uint metallicRoughnessTexture;
    public uint normalTexture;
    public uint occlusionTexture;
    public uint emissiveTexture;
    public uint alphaMode;
    public uint flags;
    public uint transmissionTexture;  // packed, R channel
    public float ior;
    public float transmission;    // KHR_materials_transmission factor
    public float thickness;       // KHR_materials_volume thickness (mesh units; 0 = thin-walled)
    public float attenuationDistance; // 0 = no absorption
    public float3 attenuationColor;
    public uint thicknessTexture;     // packed, G channel
    public float dispersion;          // KHR_materials_dispersion: 20 / Abbe number
    public uint displacementTexture;  // packed, RGB: object-space offset (NO_TEXTURE = none)
    public float displacementScale;
    public float displacementBound;   // largest offset length (object units), widens culling
    public float subsurface;          // share of the diffuse lobe that scatters under the surface
    public float3 subsurfaceRadius;   // Burley scatter distance per channel (mesh units)
    public float diffuseTransmission; // KHR_materials_diffuse_transmission factor
    public float3 diffuseTransmissionColor;
    public uint diffuseTransmissionTexture;      // packed, A channel
    public uint diffuseTransmissionColorTexture; // packed, sRGB RGB
    public uint sheenColorTexture;     // packed, sRGB RGB
    public uint sheenRoughnessTexture; // packed, A channel
    public float3 sheenColor;          // KHR_materials_sheen color (0 = no sheen)
    public float sheenRoughness;       // perceptual
    public float anisotropyStrength;   // KHR_materials_anisotropy
    public float anisotropyRotation;   // radians, counterclockwise from the tangent
    public uint anisotropyTexture;     // packed, RG: direction in tangent space (-1..1), B: strength
    public float hairShift;            // cuticle tilt (radians)
    public float hairScatter;          // multiple scattering (diffuse) amount
    public float hairSpecular;         // primary highlight scale
    public uint customShader;          // Material::customShader, 0 = none (iroha/custom.slang)
    public uint customTextures[4];     // packed, NO_TEXTURE = none
    public uint flowTexture;           // packed, RG: velocity along object X, Z (m/s), B: foam (water)
    public float4 customParams[2];
    public uint clearcoatTexture;          // packed, R channel
    public uint clearcoatRoughnessTexture; // packed, G channel
    public uint clearcoatNormalTexture;    // packed, tangent space
    public float clearcoat;                // KHR_materials_clearcoat weight (0 = no coat)
    public float clearcoatRoughness;       // perceptual
    public float clearcoatNormalScale;
    public float windBend;                 // lean (fraction of windHeight) at 10 m/s, 0 = none
    public float windFlutter;              // flutter amplitude (mesh units) at 10 m/s
    public float windFrequency;            // sway (Hz)
    public float windHeight;               // mesh units, 0 = the top of the mesh's bounds
    public uint windGroup;                 // vertices per stem, 0 = one stem
    public float windRipples;              // strength of wind ripples (water), 0 = none
};

public struct GpuDraw {
    public float4 model[3];       // rows of the object-to-world 3x4 matrix
    public float4 normalMatrix[3];// rows of the inverse-transpose 3x3 (w unused)
    public float4 boundsSphere;   // object space: xyz center, w radius
    public uint baseVertex;       // first vertex in SceneGlobals.vertices
    public uint firstIndex;
    public uint indexCount;
    public uint material;         // material index (DRAW_MATERIAL_MASK) | DRAW_*
    public float4 prevModel[3];   // rows of the previous frame's object-to-world matrix
    public uint prevBaseVertex;   // the previous frame's vertices (skinned draws), else baseVertex
    public float strandRootWidth; // strand meshes: ribbon width at the root (mesh units), 0 = not strands
    public float strandTipWidth;  // at the tip
    public uint clusters;         // 1 + the slot of its GpuClusterHeader in SceneGlobals.vertices, 0 = drawn as a whole
};

// Clusters of a mesh's triangles (MeshClusters in C++), among the vertices: a header, the levels, the clusters
// level by level, and the groups, each kind beginning in the place of a vertex.
public struct GpuClusterHeader {
    public float4 sphere;         // around those of all groups, object space
    public uint levels;
    public uint firstCluster;     // in vertices from the header
    public uint firstGroup;
    public uint pad[5];
};

public struct GpuClusterLevel {
    public uint firstCluster;
    public uint clusterCount;
    public float minError;        // the least error of its clusters' `group`
    public float maxError;        // the largest of their `coarser`
    public float minShadingError;
    public float maxShadingError;
    public float pad[2];
};

public struct GpuClusterGroup {   // simplified together
    public float4 sphere;
    public float error;           // of the shape, object space: for shadow maps
    public float shadingError;    // of normals and UVs, too: for all other views
    public float pad[2];
};

public struct GpuCluster {
    public float3 center;         // bounding sphere, object space
    public float radius;
    public float3 coneAxis;       // see MeshCluster::coneAxis
    public float coneCutoff;
    public uint firstIndex;       // from GpuDraw.firstIndex
    public uint indexCount;
    public uint group;            // the simplified triangles it is of, 0 = original ones
    public uint coarser;          // the group that takes its place farther away
};

public struct DrawCommand {       // VkDrawIndexedIndirectCommand
    public uint indexCount;
    public uint instanceCount;
    public uint firstIndex;
    public int vertexOffset;
    public uint firstInstance;    // = draw index, read back as SV_StartInstanceLocation
};

/// One culling view: the camera (view 0), a sun cascade or a spot light.
public struct GpuView {
    public float4x4 viewProj;
    public float4 frustum[6];
    public float4 eye;            // w = 1: the viewer's position; w = 0: unit direction toward it (orthographic)
    public uint commandBase;      // first command of this view in SceneGlobals.commands
    public uint countBase;        // first of its COUNT_STRIDE counters in SceneGlobals.counts
    public uint flags;            // VIEW_*
    public float texelSize;       // shadow and caustic views: a texel's world size (perspective: at unit distance)
    public float4 origin;         // viewProj maps (world position - origin.xyz): small numbers far from the world origin; w: shadow views skip draws fewer texels across
    public uint4 clusterCommands; // room for commands of clusters in each of the first four buckets, before those of whole draws
    public float detail;          // errors of clusters up to this go unseen, world size (perspective: at unit distance)
    public uint pad[3];
};

public struct GpuLight {
    public float3 position;
    public float range;           // influence radius (point, spot)
    public float3 direction;      // the direction the light travels (directional, spot)
    public uint type;             // LIGHT_*
    public float3 color;          // color * intensity
    public int shadow;            // index into SceneGlobals.shadows, -1 = none
    public float spotScale;       // glTF cone attenuation: saturate(cos * scale + offset)^2
    public float spotOffset;
    public float sourceRadius;    // radius of the visible emitter (m), 0 = not drawn (light_sources.slang)
    public float pad1;
};

public struct GpuShadow {
    // (World position - origin.xyz) to the shadow map's clip space: use shadowClip.
    // SHADOW_CUBE: column 0 holds (a, b, near, far), the depth stored for a point at
    // distance m along a face's axis being a + b / m.
    public float4x4 viewProj;
    public uint texture;          // bindless sampled index of the depth map (cube for SHADOW_CUBE)
    public float texelScale;      // world size of a texel (ortho) or per unit distance (perspective, cube)
    public uint kind;             // SHADOW_*
    public float pad;
    public float4 origin;         // the map's anchor near the camera or light (xyz)
};

/// A world position in a shadow map's clip space. Subtracting the anchor first keeps the
/// numbers small: far from the world origin, mul(viewProj, worldPos) would cancel large
/// terms and the shadow would shimmer as the camera moves.
public float4 shadowClip(GpuShadow s, float3 worldPos) {
    return mul(s.viewProj, float4(worldPos - s.origin.xyz, 1.0));
}

/// A world position in a view's clip space (see shadowClip).
public float4 viewClip(GpuView v, float3 worldPos) {
    return mul(v.viewProj, float4(worldPos - v.origin.xyz, 1.0));
}

/// A local fog volume (GpuScene::addFogVolume).
public struct GpuFogVolume {
    public float4 worldToLocal[3]; // rows: world to the unit shape ([-1, 1]^3 or unit sphere)
    public float3 scattering;      // albedo * density (1/m)
    public float extinction;       // density (1/m)
    public float3 emission;        // pre-exposed radiance added per meter
    public uint shape;             // FOG_VOLUME_*
    public float edgeFade;
    public float pad[3];
};

/// Volumetric fog of the frame (VolumetricFogSettings and the froxel images).
public struct GpuFog {
    public float4x4 invView;
    public float4x4 prevView;      // last frame's view (reprojection)
    public float3 albedo;
    public float density;          // height fog extinction at baseHeight (1/m)
    public float baseHeight;
    public float heightFalloff;
    public float anisotropy;       // Henyey-Greenstein g
    public float ambientScale;
    public float3 jitter;          // sample offset inside each froxel this frame, 0..1
    public float range;            // view depth covered by the froxels
    public float prevRange;
    public float historyWeight;    // 0 = no usable history
    public float historyScale;     // pre-exposure change since last frame
    public float maxDistance;      // the analytic height fog ends here
    public uint3 grid;
    public uint flags;             // FOG_*
    public uint scatterOut;        // storage: this frame's lit froxels (rgb in-scattering per meter, a extinction)
    public uint historyIn;         // sampled: last frame's lit froxels
    public uint scatterIn;         // sampled: this frame's lit froxels
    public uint integratedOut;     // storage: integrated fog (rgb in-scattered light, a transmittance)
    public uint integrated;        // sampled: integrated fog
    public uint volumeCount;
    public uint lightGrid;         // sampled: the probe grids' light on a coarser grid (NO_TEXTURE without them)
    public uint lightGridOut;      // storage
    public GpuFogVolume* volumes;
    public uint* columns;          // slices in use per froxel column (behind them, geometry hides the fog), then
                                   // the same per 8 x 8 columns, see passes/fog.slang (null = all slices)
    public float4 depthParams;     // proj[2][2], proj[2][3], proj[3][2], proj[3][3]: depth buffer to view depth, see passes/fog.slang
    public uint* prevColumns;      // last frame's `columns` (null = it had all slices)
    public uint64_t pad2;
};

/// Caustics of the frame (CausticSettings, the light-space region and its images).
public struct GpuCaustics {
    public float4x4 viewProj;      // world to the caustic light's clip space (orthographic, reverse-Z)
    public float4x4 invViewProj;
    public float3 lightDir;        // direction the light travels
    public float intensity;
    public uint3 volumeGrid;
    public uint flags;             // CAUSTICS_*
    public uint resolution;        // photons and caustic map texels per side
    public uint depthOpaque;       // sampled depth: opaque surfaces from the light
    public uint depthFront;        // sampled depth: nearest of opaque and transmissive front faces
    public uint depthBack;         // sampled depth: nearest of opaque and transmissive back faces
    public uint frontNormal;       // sampled: front-face shading normal
    public uint frontTint;         // sampled: transmitted color of the front face
    public uint frontDraw;         // sampled: draw index + 1 of the front face, 0 = none
    public uint backNormal;        // sampled: back-face outward normal
    public uint mapOut;            // storage: caustic map
    public uint map;               // sampled: caustic map (rgb irradiance ratio)
    public uint volumeOut;         // storage: caustic volume
    public uint volume;            // sampled: caustic volume
    public float depthRange;       // meters between the light box's near and far planes
    public float texelSize;        // meters per caustic map texel
    public float volumeRatio;      // weight of a volume photon relative to the map
    public uint volumeStride;      // every volumeStride-th photon in x and y lights the volume
    public uint* accumMap;         // 3 planes x resolution^2 fixed-point sums
    public uint* accumVolume;      // 3 planes x volume texels
};

/// The ocean's wave cascades (GpuScene::setOceanWaves), for MATERIAL_OCEAN draws.
public struct GpuOcean {
    public float4 patchSize;       // meters per tile of each cascade
    public uint4 displacement;     // packed: (dx, dy, dz, foam) of each cascade, mipmapped, repeating
    public uint4 derivatives;      // packed: (dh/dx, dh/dz, dDx/dx, dDz/dz) of each cascade
    public float3 absorption;      // 1/m
    public float level;            // height of the sea at rest
    public float3 scattering;      // 1/m
    public uint cascadeCount;      // 0 = no ocean
    public float3 foamColor;
    public float texels;           // texels per side of each cascade
    public float lodSpacing;       // ocean mesh: vertex spacing at the camera (m)
    public float lodGrowth;        // ocean mesh: added spacing per meter of distance
    public float crestGlow;        // light scattered through wave crests toward the camera
    // The coast (Ocean::setSeabed). Packed, over the seabed: (still water depth, height gain
    // against a steep shore or -1 where the sea does not reach, the direction toward that
    // shore x the share of the motion it stops); NO_TEXTURE = open sea everywhere.
    public uint shoreField;
    public float4 shoreRegion;     // seabed: uv = (xz - xy) * zw
    public float4 shoreWindow;     // shore waves: xy = the window's center, z = 1 / its size (m)
    public float4 shoreDepth;      // depth (m) under which each cascade fades out
    public uint shoreDisplacement; // packed: (dx, dy, dz, foam) of the shore waves, repeating every window
    public uint shoreDerivatives;  // packed, as derivatives
    public float shoreFoamScale;   // size of the shore foam's cells (m)
    public float pad;
};

/// One global illumination probe (its light is in the atlases of GpuGi).
public struct GiProbe {
    public float3 offset;          // from its grid point, away from geometry (m)
    public uint state;             // GI_PROBE_*
};

/// How the light around a probe behaves over its updates (passes/gi.slang): the mean
/// luminance over all its rays, in the units of the stored light.
public struct GiStats {
    public float recent;           // over the last few updates
    public float settled;          // over as many as the irradiance holds
    public float variance;         // of one update's about `recent`
    public uint calm;              // 1 = hardly any noise
};

/// Ray-traced global illumination (iroha/gi.slang): nested grids of probes around the
/// camera, each a window onto a world-aligned lattice addressed toroidally.
/// SceneGlobals.gi[0] is what shading reads.
/// A probe's light (stored exposure) for GiField: halves, rgb and sky, of `even` and `odd`.
public struct GiProbeLight {
    public uint2 axes[6];
};

public struct GpuGi {
    public float4 origin[GI_MAX_CASCADES];   // xyz: world position of the window's first grid point, w: probe spacing (m)
    public int4 cell[GI_MAX_CASCADES];       // xyz: its lattice cell, w: 1 = the cascade holds light
    public int4 oldCell[GI_MAX_CASCADES];    // the same before this frame's update (probes outside it are new)
    public float4 scale[GI_MAX_CASCADES];    // x: stored light to this frame's pre-exposure; during the update,
                                             // y: rescales the history, z: 1 = no probe may rest (y is not 1),
                                             // w: this frame's light to stored
    public uint4 turn[GI_MAX_CASCADES];      // x: updates so far, y: first ray of the cascade in `rays`
    public uint3 counts;                     // probes per cascade
    public uint cascadeCount;                // 0 = off
    public uint irradiance;                  // sampled: rgb irradiance / pi, a = share of it that is open sky
    public uint distance;                    // sampled: mean distance to geometry and its square
    public uint irradianceOut;               // storage
    public uint distanceOut;                 // storage
    public float2 irradianceTexel;           // 1 / size of the atlas
    public float2 distanceTexel;
    public GiProbe* probes;
    public uint* indices;                    // the scene's index buffer
    public uint* lights;                     // light indices (| 1 << 31: casts shadows): directional, then local
    public uint2* rays;                      // this frame's ray results (packed, see passes/gi.slang)
    public GiStats* stats;                   // one per probe, then this frame's counts
    public uint64_t tlas;                    // device address of the scene's acceleration structure
    public uint rayCount;                    // lit rays per probe
    public uint fixedRayCount;               // rays that only place and classify probes, traced first
    public uint localLightCount;             // local lights in `lights`
    public uint frame;
    public float intensity;
    public float hysteresis;                 // weight of the history
    public float rayDistance;                // rays end here and see the sky (m)
    public float normalBias;                 // shading offsets, in probe spacings
    public float viewBias;
    public float maxRadiance;                // pre-exposed clamp of a ray's light (fireflies)
    public uint specularOcclusion;           // the sky's reflections are dimmed by its visibility
    public uint vegetation;                  // 1 = reflection rays meet what sways in the wind (in its rest pose)
    public GiProbeLight* probeLight;         // per probe: its irradiance along the axes
    public uint64_t pad1;
};

public struct SceneGlobals {
    public float4x4 viewProj;
    public float4x4 view;
    public float4x4 proj;
    public float4x4 invViewProj;
    public float4x4 viewProjNoJitter; // viewProj without the TAA jitter
    public float4x4 prevViewProj;  // last frame's viewProjNoJitter
    public float4 cameraPosition;  // xyz world position
    public float4 viewport;        // width, height, 1 / width, 1 / height
    public float4 clusterParams;   // near, far, slice scale, slice bias
    public float4 projParams;      // proj[0][0], proj[1][1], proj[3][0], proj[3][1] (glm indexing)
    public float4 cascadeSplits;   // view depth at which each cascade ends
    public float4 skyZenith;       // procedural sky colors (already scaled by intensity)
    public float4 skyHorizon;
    public float4 skyGround;
    public float4 ambientSky;      // hemispheric ambient (already scaled)
    public float4 ambientGround;
    public float4 shadowParams;    // normal bias (texels), filter radius (texels), cascade fade, unused
    public float4 exposure;        // pre-exposure, emissive scale, unused, unused
    public float4 environment;     // radiance scale of the environment maps, last specular mip, unused, unused
    public float4 wind;            // the global wind: x, z of the unit direction it blows toward, speed (m/s), gust strength
    public Vertex* vertices;
    public GpuDraw* draws;
    public GpuMaterial* materials;
    public DrawCommand* commands;
    public uint* counts;
    public GpuView* views;
    public GpuLight* lights;       // directional lights first, then visible point and spot lights
    public GpuShadow* shadows;     // sun cascades first, then spot shadows, then point (cube) shadows
    public uint* clusterLights;    // CLUSTER_MAX_LIGHTS light indices per cluster
    public uint* clusterCounts;    // lights per cluster
    public GpuFog* fog;
    public GpuCaustics* caustics;
    public float4* environmentSH;  // 9 L2 SH coefficients (rgb): irradiance / pi of the environment, unscaled
    public GpuOcean* ocean;
    public uint drawCount;
    public uint viewCount;
    public uint lightCount;
    public uint directionalCount;
    public uint cascadeCount;
    public int sunShadowLight;     // directional light that owns the cascades, -1 = none
    public uint flags;
    public uint debugView;
    public uint skyMode;           // SKY_*
    public uint skyTexture;        // packed equirectangular texture
    public uint shadowSampler;     // comparison sampler
    public uint sunLight;          // light shown as the sky's sun disk, NO_INDEX = none
    public uint bucketOffset[10];  // start of each bucket in a view's command region; [8] = total
    public int causticLight;       // directional light carried by the caustics, -1 = none
    public uint environmentCube;   // sampled cube: GGX-prefiltered environment, roughness = mip / last mip
    public uint brdfLut;           // sampled 2D: split-sum scale (r) and bias (g) by (NoV, roughness)
    public uint ambientMode;       // AMBIENT_*
    public uint sheenLut;          // sampled 2D: Charlie sheen directional albedo by (NoV, sheen roughness)
    public float time;             // SceneView::time (seconds), for custom shaders
    public GpuProbe* probes;       // local reflection probes in blending order (first takes its weight first)
    public float4* probeSH;        // 9 SH coefficients per probe slot (GpuProbe.sh), like environmentSH
    public uint probeCount;
    public uint pad0;
    public float4 prevWind;        // `wind` last frame (vegetation's motion vectors)
    public float prevTime;         // `time` last frame
    public float gustSize;         // meters between gusts
    public float windTurbulence;   // Wind::turbulence
    public float windDetailDistance; // Wind::detailDistance, 0 = everywhere
    public float4 windEye;         // xyz: the camera vegetation's detail is measured from (kept by probe captures)
    public GpuGi* gi;              // ray-traced global illumination (cascadeCount 0 = off)
    public GpuGiScreen* giScreen;  // its light at half resolution (null = none: look it up in the grids)
    public float4 windWindow;      // the wind's field in windMap: world xz of its first corner, 1 / its side (m)
    public float4 prevWindWindow;  // the same for prevWindMap, last frame's
    public uint windMap;           // sampled (passes/wind.slang): WindParts, NO_INDEX = none (compute it)
    public uint prevWindMap;
    public GpuClouds* clouds;      // of this view; null = none
    public float4 sunDisk;         // what the sky shows: xyz toward the sun, w: 1 = there is one (its size: skyHorizon.w)
    public float4 sunDiskColor;    // its light (pre-exposed lux)
    public float4 moonDisk;        // xyz toward the moon, w: cosine of its angular radius (> 1 = none)
    public float4 moonDiskColor;   // rgb its light, a: earthshine
    public uint moonTexture;       // packed, NO_TEXTURE = the built-in one
    public uint pad1;
    public uint pad2;
    public uint pad3;
};

/// A layer of volumetric clouds (iroha/clouds.slang). Patterns are read from tiling textures at
/// `origin + offset from the camera x scale`, the origins wrapped on the CPU, so that they stay
/// precise anywhere in the world. "Pattern meters": meters along and across the layer's streaks.
public struct GpuCloudLayer {
    public float4 shape;    // base, thickness (m), coverage, extinction (1/m)
    public float4 form;     // relief, bottom fade, top fade, softness
    public float4 detail;   // billows, detail, wisps, anvil
    public float4 pattern;  // rows of the 2x2 matrix from meters (x, z) to pattern meters
    public float4 cells;    // xy: weather uv at the camera, z: uv per pattern meter, w: variation
    public float4 regions;  // xy: uv of the larger pattern at the camera, z: uv per pattern meter, w: rain
    public float4 billow;   // xyz: shape uvw at the camera (y: at height 0), w: uvw per meter
    public float4 fine;     // the same of the detail texture
    public float4 motion;   // xyz: meters moved since last frame, w: 1 = follows the map
    public float4 lean;     // xy: meters (x, z) the top is ahead of the base
};

/// A thin sheet of high clouds.
public struct GpuCloudSheet {
    public float4 shape;    // height, coverage, optical thickness, channel of the weather texture
    public float4 pattern;
    public float4 cells;    // xy: uv at the camera, z: uv per pattern meter
    public float4 regions;
    public float4 motion;
};

/// The clouds of a view. The images hold, per pixel, the light they send to the camera (rgb,
/// pre-exposed) and the light they let through (a), up to the farthest surface of the pixel; and
/// where they are: distances (km) to the first of them, to their middle and to that surface.
public struct GpuClouds {
    public float4x4 invViewProjNoJitter;
    public GpuCloudLayer layers[4];
    public GpuCloudSheet sheets[3];
    public float4 shells[4];       // xy: heights between which there are layers, disjoint and rising
    public float4 mapRegion;       // xy: world xz of the map's first corner, zw: 1 / its size
    public float4 albedo;          // rgb; a: multiplier of the sunlight
    public float ambientScale;
    public float anisotropy;
    public float invHaze;          // 1 / m
    public float maxDistance;
    public float invDiameter;      // 1 / (2 x the planet's radius)
    public float groundLevel;
    public float stepGrowth;
    public float response;
    public uint layerCount;
    public uint sheetCount;
    public uint shellCount;
    public uint map;               // sampled, NO_INDEX = none
    public uint shapeNoise;        // sampled 3D: billows
    public uint detailNoise;       // sampled 3D: r = round, g = wispy
    public uint weather;           // sampled: r = cells, g = regions, b = streaks, a = ripples
    public uint steps;
    public uint lightSteps;
    public uint frame;
    public uint phase;             // which pixel of each 2x2 is computed this frame (interleaved)
    public uint interleaved;
    public uint2 size;             // of the images
    public uint2 traceSize;
    public uint2 fullSize;         // of the screen
    public uint divisor;
    public uint historyValid;
    public float historyScale;     // this frame's pre-exposure over the last one's
    public uint color;             // sampled: this frame's images
    public uint place;
    public uint colorOut;          // storage
    public uint placeOut;
    public uint prevColor;         // sampled: last frame's
    public uint prevPlace;
    public uint lightCount;        // the sun and the moon, 0 to 2
    public float4 toLight[2];      // xyz: unit, the brighter first
    public float4 lightColor[2];   // rgb: pre-exposed lux in the clouds
    // Shadows (iroha/cloud_shadows.slang).
    public float4 shadowPlane;     // xy: how far light moves in x and z per meter up, z: the plane's height, w: strength
    public float4 shadowWindow[2]; // near and far. xy: first corner in the plane, from the camera, z: 1 / side, w: texel (m)
    public int4 shadowShift;       // texels each has moved since the last frame
    public uint4 shadowAnchor;     // world texel of each window's first, modulo 4
    public uint shadowMap;         // sampled: r = light through the layers, gb = km of their top and bottom, a = through the sheets
    public uint shadowBefore;
    public uint shadowOut;         // storage
    public uint shadowSize;        // side of a window
    public uint shadowPhases;      // a texel is computed every so many frames: 1, 4 or 16
    public uint shadowPhase;
    public uint shadowValid;       // shadowBefore holds the last frame's
    public uint shadowLight;       // directional light it is for, NO_INDEX = none
    public float shadowSheets;     // height of the lowest sheet
    public uint cubeOut;           // storage, 2D array: the clouds all around, for ambient light
    public uint cubeSize;
    public uint cubeFace;          // the first face of this frame's
    public float4* skySH;          // like SceneGlobals.environmentSH, of the sky without clouds; null = none
    public GpuCloudState* state;
};

/// The weather on average around the camera, over some frames (csState in passes/clouds.slang).
public struct GpuCloudState {
    public float sun;              // share of the sun's or the moon's light that reaches the ground
    public float ground;           // light on the ground, over that under a clear sky
    public float valid;
    public float pad;
};

/// The probe grids' light on the surfaces of the depth prepass at half resolution, from every
/// direction (written by passes/gi.slang, read with giScreenField).
public struct GpuGiScreen {
    public uint light[6];          // sampled: GiField::even, odd
    public uint surface;           // sampled: view depth, weight, probe spacing, giPackNormal
    public uint surfaceOut;        // storage
    public uint lightOut[6];
    public uint2 size;
};

/// A local reflection probe: a prefiltered cube captured in the scene, applied inside a
/// box or sphere and parallax-corrected against it.
public struct GpuProbe {
    public float4 worldToLocal[3]; // rows: world to the unit volume
    public float4 extent;          // half lengths of the volume's axes (m), blend distance outside it (m)
    public float4 capture;         // capture position, radiance scale
    public uint cube;              // sampled cube, roughness = mip / lodScale
    public uint flags;             // PROBE_*
    public float lodScale;
    public uint sh;                // slot in SceneGlobals.probeSH
};

/// Mean radiance of the ambient light over the sphere (what isotropic fog scatters).
public float3 ambientAverage(SceneGlobals* g) {
    if (g.ambientMode == AMBIENT_ENVIRONMENT) return max(g.environmentSH[0].rgb, float3(0.0)) * (0.2820948 * g.environment.x);
    return 0.5 * (g.ambientSky.rgb + g.ambientGround.rgb);
}

public struct ScenePush {
    public SceneGlobals* globals;
    public uint bucket;
    public uint view;
    public uint background;        // sampled: the refraction background (mipmapped), NO_INDEX = none
    public uint layer;             // layered shadow passes: the cube face drawn
    public uint backgroundDepth;   // sampled: depth of the opaque scene behind refracting surfaces, NO_INDEX = none
    public uint clouds;            // 1 = surfaces drawn after the clouds: they are in front of them, too
};

public float3 transformPoint(GpuDraw d, float3 p) {
    float4 h = float4(p, 1.0);
    return float3(dot(d.model[0], h), dot(d.model[1], h), dot(d.model[2], h));
}

public float3 transformPointPrev(GpuDraw d, float3 p) {
    float4 h = float4(p, 1.0);
    return float3(dot(d.prevModel[0], h), dot(d.prevModel[1], h), dot(d.prevModel[2], h));
}

public float3 transformNormal(GpuDraw d, float3 n) {
    return float3(dot(d.normalMatrix[0].xyz, n), dot(d.normalMatrix[1].xyz, n), dot(d.normalMatrix[2].xyz, n));
}

public float3 transformDirection(GpuDraw d, float3 v) {
    return float3(dot(d.model[0].xyz, v), dot(d.model[1].xyz, v), dot(d.model[2].xyz, v));
}

public float maxScale(GpuDraw d) {
    float3 c0 = float3(d.model[0].x, d.model[1].x, d.model[2].x);
    float3 c1 = float3(d.model[0].y, d.model[1].y, d.model[2].y);
    float3 c2 = float3(d.model[0].z, d.model[1].z, d.model[2].z);
    return sqrt(max(dot(c0, c0), max(dot(c1, c1), dot(c2, c2))));
}

public uint materialIndex(GpuDraw d) { return d.material & DRAW_MATERIAL_MASK; }
public uint textureIndex(uint packed) { return packed & 0x00FFFFFF; }
public uint samplerIndex(uint packed) { return packed >> 24; }

/// The vertex's object-space position, moved by its material's displacement map (sampled
/// at the vertex's UV, mip 0). Not for ocean draws (see displacedWorldPosition).
public float3 displacedPosition(SceneGlobals* g, GpuDraw draw, Vertex v) {
    GpuMaterial* m = g.materials + materialIndex(draw);
    uint packed = m.displacementTexture;
    if (packed == NO_TEXTURE) return v.position;
    float3 d = sampleTexture2DLevel(textureIndex(packed), samplerIndex(packed), v.uv, 0.0).xyz;
    return v.position + d * m.displacementScale;
}

public bool isOcean(SceneGlobals* g, GpuDraw draw) {
    return (g.materials[materialIndex(draw)].flags & MATERIAL_OCEAN) != 0 && g.ocean.cascadeCount > 0;
}

/// The coast at world point xz: how much of each cascade is left, and what the shore does.
public struct OceanShore {
    public float4 cascades; // share of each cascade
    public float gain;      // height gain against a steep shore
    public float2 blocked;  // direction toward it x the share of the motion it stops
    public float2 uv;       // of the shore waves
    public float waves;     // share of the shore waves (fades out at the window's edge)
    public bool dry;        // the sea does not reach this point
};

public bool hasShore(SceneGlobals* g) { return g.ocean.shoreField != NO_TEXTURE; }

/// Only with hasShore.
public OceanShore oceanShore(SceneGlobals* g, float2 xz) {
    GpuOcean* o = g.ocean;
    float2 uv = (xz - o.shoreRegion.xy) * o.shoreRegion.zw;
    float4 field = sampleTexture2DLevel(textureIndex(o.shoreField), samplerIndex(o.shoreField), uv, 0.0);
    // Past the seabed's edge the ground falls away, 1 in 10, from the depth at the edge.
    float2 beyond = max(abs(uv - 0.5) - 0.5, 0.0) / o.shoreRegion.zw;
    float depth = field.x > 0.0 ? field.x + 0.1 * length(beyond) : field.x;
    OceanShore r;
    r.cascades = smoothstep(float4(0.0), o.shoreDepth, float4(depth));
    r.gain = max(field.y, 0.0);
    r.blocked = field.zw;
    r.dry = field.y < -0.5;
    r.uv = xz * o.shoreWindow.z;
    float2 fromCenter = abs(xz - o.shoreWindow.xy) * o.shoreWindow.z; // 0.5 at the edge
    r.waves = 1.0 - smoothstep(0.4, 0.49, max(fromCenter.x, fromCenter.y));
    return r;
}

/// Sum of the ocean's cascades at world point xz (its position at rest): the offset of
/// the water there. Each cascade is read at the mip whose texels match the ocean mesh's
/// vertex spacing at that distance, so waves shorter than the mesh resolves fade out
/// instead of aliasing. At a coast, the cascades fade out over the shallows and the shore
/// waves take over.
public float3 oceanDisplacement(SceneGlobals* g, float2 xz) {
    GpuOcean* o = g.ocean;
    float spacing = o.lodSpacing + o.lodGrowth * length(xz - g.cameraPosition.xz);
    bool coast = hasShore(g);
    OceanShore shore;
    if (coast) shore = oceanShore(g, xz);
    float3 d = float3(0.0);
    for (uint c = 0; c < o.cascadeCount; ++c) {
        float size = o.patchSize[c];
        float lod = log2(max(spacing * o.texels / size, 1.0));
        uint packed = o.displacement[c];
        float3 wave = sampleTexture2DLevel(textureIndex(packed), samplerIndex(packed), xz / size, lod).xyz;
        if (coast) wave *= shore.cascades[c];
        d += wave;
    }
    if (coast) {
        // Solid shores: the water rises against them instead of moving through them.
        d.y *= 1.0 + shore.gain;
        float share = length(shore.blocked);
        if (share > 1e-4) d.xz -= shore.blocked * (dot(d.xz, shore.blocked) / share);
        uint packed = o.shoreDisplacement;
        float texel = 1.0 / (o.shoreWindow.z * float(textureSize2D(textureIndex(packed)).x));
        float lod = log2(max(spacing / texel, 1.0));
        d += sampleTexture2DLevel(textureIndex(packed), samplerIndex(packed), shore.uv, lod).xyz * shore.waves;
    }
    return d;
}

/// Largest push of the wind on vegetation (the drag at 10 m/s, times this), and the
/// highest relative height that bends further.
static const float kWindMaxForce = 3.0;
static const float kWindMaxHeight = 1.25;
static const float kWindMaxGust = 3.0;
static const float kWindTwoPi = 6.28318530717958647692;

/// Height above the root (mesh units) at which the material's bend is windBend.
public float windHeight(GpuMaterial* m, GpuDraw draw) {
    return m.windHeight > 0.0 ? m.windHeight : max(draw.boundsSphere.y + draw.boundsSphere.w, 1e-3);
}

/// How far (mesh units) the wind can move the draw's vertices: widens its bounds for culling.
public float windBound(GpuMaterial* m, GpuDraw draw) {
    if (m.windBend <= 0.0 && m.windFlutter <= 0.0) return 0.0;
    float top = max(draw.boundsSphere.y + draw.boundsSphere.w, 0.0);
    // The mean lean and its sway (1.42), the second mode (0.22) and the sway across (0.27).
    float lean = m.windBend * kWindMaxForce * 2.0 * 1.7 * kWindMaxHeight * kWindMaxHeight * windHeight(m, draw);
    return min(lean, top * kWindMaxHeight) + m.windFlutter * kWindMaxForce * kWindMaxGust;
}

float windHash(float3 p) {
    p = frac(p * float3(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yxz + 33.33);
    return frac((p.x + p.y) * p.z);
}

/// Gradient noise in 2D, about -1..1 (quintic fade): smooth, without value noise's
/// grid-aligned blocks.
public float windNoise(float2 x) {
    float2 i = floor(x);
    float2 f = x - i;
    float2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float r[4];
    [unroll]
    for (int k = 0; k < 4; ++k) {
        float2 c = float2(float(k & 1), float(k >> 1));
        float2 grad = float2(windHash(float3(i + c, 0.0)), windHash(float3(i + c, 7.31))) * 2.0 - 1.0;
        r[k] = dot(grad, f - c);
    }
    return 1.4 * lerp(lerp(r[0], r[1], u.x), lerp(r[2], r[3], u.x), u.y);
}

/// The wind at a point: how hard it gusts there (the push's factor) and the direction it
/// blows toward.
public struct WindSample {
    public float gust;
    public float2 dir;
};

/// What makes up a WindSample but for the distance's detail, as passes/wind.slang stores it.
public struct WindParts {
    public float fronts; // the gust fronts' push, about -1..1
    public float fine;   // the finer octave's
    public float2 dir;
};

/// (Copied for the CPU: windAt in gpu_scene.cpp. Change both.)
/// The global wind `w` at world `xz` and time `t`: gust fronts across the wind, a
/// gustSize apart, carried downwind at the wind's speed (frozen turbulence), laid out in
/// coordinates warped by a noise field that drifts more slowly, so the fronts bend, curl
/// and break instead of marching in straight lines, and keep changing shape. A second
/// field sets how strong the fronts are where (patchy), a large, slow one how turbulent
/// each area is, and the warp also swirls the direction. `fine`: compute the finer, noisier
/// octave too.
/// `gustSize`: meters between fronts, `turbulence`: how much they curl.
public WindParts windFieldParts(float4 w, float gustSize, float turbulence, float t, float2 xz, bool fine) {
    float2 dir = w.xy;
    float2 side = float2(-dir.y, dir.x);
    float size = max(gustSize, 0.1);
    float travel = w.z * t / size;
    // Wind-aligned, in gust sizes, moving with the air; features twice as wide across it.
    float2 q = float2(dot(xz, dir) / size - travel, dot(xz, side) / (2.0 * size));
    // Uneven areas: calmer, straighter fronts in some, churning eddies in others.
    float region = saturate(0.5 + 0.6 * windNoise(q * 0.19 + float2(17.3, 5.1 + 0.05 * travel)));
    float curl = turbulence * (0.25 + 1.5 * region);
    // Eddies: a warp that drifts against the air, so the pattern keeps changing shape.
    float2 e = float2(q.x * 0.5 + 3.7 + 0.3 * travel, q.y * 1.3 + 9.2 - 0.15 * travel);
    float2 warp = float2(windNoise(e), windNoise(e + float2(11.7, 4.3)));
    float2 r = q + curl * 0.7 * warp;
    // Fronts, strong in some stretches and faint in others.
    float strength = clamp(0.55 + 1.1 * windNoise(float2(r.x * 0.45 + 31.0, r.y * 0.9 + 3.0)), 0.05, 1.5);
    float front = 0.7 * sin(kWindTwoPi * r.x) + 0.3 * sin(kWindTwoPi * (2.1 * r.x + 0.8 * r.y));
    WindParts o;
    o.fronts = 0.85 * strength * front;
    o.fine = 0.0;
    if (fine) {
        // A finer octave of noise, turned so its grid does not line up with the others'.
        o.fine = 0.3 * windNoise(float2(0.8 * r.x - 0.6 * r.y, 0.6 * r.x + 0.8 * r.y) * 2.9 + float2(7.0, 61.0));
    }
    // The direction wanders with the eddies (radians, up to about 0.3 at full turbulence).
    float angle = curl * 0.35 * clamp(warp.y, -1.0, 1.0);
    float c = cos(angle), sn = sin(angle);
    o.dir = dir * c + side * sn;
    return o;
}

/// The wind with `detail` (0..1) of the finer octave.
WindSample windSampleOf(float4 w, WindParts p, float detail) {
    WindSample o;
    o.gust = clamp(1.0 + w.w * (p.fronts + detail * p.fine), 0.05, kWindMaxGust);
    o.dir = p.dir;
    return o;
}

/// windFieldParts and windSampleOf in one.
public WindSample windFieldAt(float4 w, float gustSize, float turbulence, float t, float2 xz, float detail) {
    return windSampleOf(w, windFieldParts(w, gustSize, turbulence, t, xz, detail > 0.0), detail);
}

/// The scene's wind at a point, now or last frame: from the frame's map of it near the
/// camera, computed outside.
WindSample windField(SceneGlobals* g, bool previous, float2 xz, float detail) {
    float4 w = previous ? g.prevWind : g.wind;
    float4 window = previous ? g.prevWindWindow : g.windWindow;
    uint map = previous ? g.prevWindMap : g.windMap;
    float2 uv = (xz - window.xy) * window.z;
    if (map != NO_INDEX && all(uv > 0.002) && all(uv < 0.998)) {
        float4 v = sampleTexture2DLevel(map, SAMPLER_LINEAR_CLAMP, uv, 0.0);
        WindParts p;
        p.fronts = v.x;
        p.fine = v.y;
        p.dir = v.zw;
        return windSampleOf(w, p, detail);
    }
    return windFieldAt(w, g.gustSize, g.windTurbulence, previous ? g.prevTime : g.time, xz, detail);
}

static const uint kRippleWaves = 32;
static const float kRippleLongest = 0.5;   // meters
static const float kRippleShortest = 0.025;

/// Ripples the global wind raises on water (Material::windRipples) at world `xz`: xy =
/// slope of the surface along world x and z, z = the mean square slope of the ripples too
/// fine for the pixel (`dx`, `dy`: change of xz across it), which the caller adds to the
/// surface's roughness. `depth`: meters of water.
/// A fixed set of small waves traveling every way, each at its own speed (gravity and
/// surface tension); the wind picks those going with it. So the pattern never jumps when
/// the wind turns or changes.
[noinline]
public float3 windRipples(SceneGlobals* g, float strength, float2 xz, float2 dx, float2 dy, float depth) {
    float4 w = g.wind;
    if (strength <= 0.0 || w.z <= 0.0) return float3(0.0);
    // Gusts roughen patches of the water as they pass; below about 1 m/s it stays smooth.
    float local = min(w.z * windField(g, false, xz, 0.0).gust, 20.0);
    // About half the slopes Cox and Munk (1954) measured at sea, where longer waves add theirs.
    float slopes = strength * strength * 0.003 * local * smoothstep(0.8, 3.0, local);
    slopes *= smoothstep(0.002, 0.04, depth); // films hold still
    if (slopes < 1e-7) return float3(0.0);
    // Uneven spacing, drifting with the wind, so that the sum does not look regular.
    float2 q = (xz - w.xy * (0.1 * g.time)) * 1.1;
    float2 p = xz + 0.09 * float2(windNoise(q), windNoise(q + float2(23.1, 7.7)));

    float2 slope = float2(0.0);
    float total = 0.0; // twice the mean square slope of all waves, of unit strength
    float lost = 0.0;
    float k = kWindTwoPi / kRippleLongest;
    const float ratio = pow(kRippleLongest / kRippleShortest, 1.0 / float(kRippleWaves - 1));
    for (uint i = 0; i < kRippleWaves; ++i) {
        float angle = 2.39996323 * float(i); // the golden angle: every way, evenly
        float2 d = float2(cos(angle), sin(angle));
        float c = max(dot(d, w.xy), 0.0);
        float a = c * c;
        total += a * a;
        a *= tanh(k * depth); // the bed holds back waves long against the depth
        // Phase per pixel: fade a wave out before it aliases.
        float across = k * max(abs(dot(d, dx)), abs(dot(d, dy)));
        float shown = 1.0 - smoothstep(0.8, 2.4, across);
        lost += a * a * (1.0 - shown * shown);
        if (a * shown > 0.0) {
            float omega = sqrt(9.81 * k + 7.3e-5 * k * k * k);
            // Waves come in groups, a few crests long and wide, that travel at half the speed.
            float seed = 1.7 * float(i);
            float group = 1.0 + 0.45 * (sin(0.13 * (k * dot(d, p) - 0.5 * omega * g.time) + seed) +
                                        sin(0.17 * k * (d.x * p.y - d.y * p.x) + 2.3 * seed));
            slope += d * (a * group * shown * cos(k * dot(d, p) - omega * g.time + 2.4 * float(i * i)));
        }
        k *= ratio;
    }
    float norm = 2.0 * slopes / max(total, 1e-4);
    return float3(slope * sqrt(norm), 0.5 * lost * norm);
}

/// Wind ripples (Material::windRipples) on the normal `N` of a water surface: tilts it, and
/// returns the mean square slope of the ripples too fine to show.
public float applyWindRipples(SceneGlobals* g, GpuMaterial m, inout float3 N, float3 worldPos, float2 dx, float2 dy,
                              float depth) {
    float3 r = windRipples(g, m.windRipples, worldPos.xz, dx, dy, depth);
    float up = N.y < 0.0 ? -1.0 : 1.0; // seen from below, the normal points down
    float level = saturate(2.0 * abs(N.y) - 0.5); // none on steep faces
    N = normalize(N - up * level * float3(r.x, 0.0, r.y));
    return r.z * level;
}

/// How water flows at a point (Material::flowTexture).
public struct WaterFlow {
    public float2 velocity; // world x, z (m/s)
    public float foam;      // density, 0..1
};

public WaterFlow waterFlow(GpuMaterial m, GpuDraw draw, float2 uv) {
    float4 t = sampleTexture2D(textureIndex(m.flowTexture), samplerIndex(m.flowTexture), uv);
    WaterFlow f;
    f.velocity = float2(dot(draw.model[0].xz, t.xy), dot(draw.model[2].xz, t.xy));
    f.foam = saturate(t.z);
    return f;
}

/// A pattern carried by a current: two copies of it, each dragged along for `period`
/// seconds and then put back while it does not show, take turns (Vlachos 2010).
/// k = 0 or 1: the copy's offset from the point (m) and its share.
float3 carriedOffset(float2 velocity, float time, float period, uint k) {
    float turns = time / period + 0.5 * float(k);
    float turn = floor(turns);
    float t = turns - turn;
    // Another piece of the pattern each time.
    float2 piece = float2(3.7, 1.9) * float(k) + 7.3 * float2(fmod(turn, 13.0), fmod(turn, 7.0));
    return float3(piece - velocity * ((t - 0.5) * period), 1.0 - abs(2.0 * t - 1.0));
}

/// Ripples and small boils a current raises: like windRipples, its slope (world x, z) and the
/// mean square slope of what is too fine for the pixel.
[noinline]
public float3 currentRipples(SceneGlobals* g, float2 velocity, float2 xz, float2 dx, float2 dy, float depth) {
    float speed = length(velocity);
    float slopes = 0.016 * smoothstep(0.1, 1.3, speed) * smoothstep(0.003, 0.05, depth);
    if (slopes < 1e-6) return float3(0.0);
    float2 slope = float2(0.0);
    float lost = 0.0;
    float norm = 0.0;
    for (uint c = 0; c < 2; ++c) {
        float3 o = carriedOffset(velocity, g.time, 1.4, c);
        float2 p = xz + o.xy;
        p += 0.06 * float2(windNoise(p * 2.3), windNoise(p * 2.3 + float2(17.3, 5.1)));
        norm += o.z * o.z;
        float k = kWindTwoPi / 0.55;
        for (uint i = 0; i < 9; ++i) {
            float angle = 2.39996323 * float(i) + 0.4;
            float2 d = float2(cos(angle), sin(angle));
            float across = k * max(abs(dot(d, dx)), abs(dot(d, dy)));
            float shown = 1.0 - smoothstep(0.8, 2.4, across);
            lost += o.z * o.z * (1.0 - shown * shown);
            // They also change as they go: slow standing sways.
            slope += d * (o.z * shown * cos(k * dot(d, p) + 2.4 * float(i * i)) *
                          (0.75 + 0.5 * sin(2.0 * g.time + 1.9 * float(i))));
            k *= 1.42;
        }
    }
    norm = 2.0 * slopes / (9.0 * max(norm, 1e-3));
    return float3(slope * sqrt(norm), 0.5 * lost * norm);
}

/// How much of the water at world `xz` foam covers, in a lace carried by the current.
/// `footprint`: the pixel's size there (m).
[noinline]
public float currentFoam(SceneGlobals* g, WaterFlow flow, float2 xz, float footprint) {
    if (flow.foam <= 0.01) return 0.0;
    float foam = 0.0;
    for (uint c = 0; c < 2; ++c) {
        float3 o = carriedOffset(flow.velocity, g.time, 2.2, c);
        foam += o.z * foamPattern(xz + o.xy, flow.foam, 0.16, footprint);
    }
    return saturate(foam);
}

/// The current's ripples (currentRipples) on the normal `N` of a water surface, as
/// applyWindRipples; returns the mean square slope of those too fine to show.
public float applyCurrentRipples(SceneGlobals* g, float2 velocity, inout float3 N, float3 worldPos, float2 dx,
                                 float2 dy, float depth) {
    float3 r = currentRipples(g, velocity, worldPos.xz, dx, dy, depth);
    float up = N.y < 0.0 ? -1.0 : 1.0;
    float level = saturate(2.0 * abs(N.y) - 0.5);
    N = normalize(N - up * level * float3(r.x, 0.0, r.y));
    return r.z * level;
}

/// Wind ripples on water that runs at `velocity`: a fast current breaks them up.
public float windRippleShare(float2 velocity) { return 1.0 - 0.9 * smoothstep(0.1, 0.9, length(velocity)); }

/// The wind's offset (world) of a vegetation vertex (Material::windBend, windFlutter): `p`
/// its object-space position, `rest` its world position before the wind, `normal` its
/// world normal, `vertexId` its index in the mesh (Material::windGroup's stems);
/// `previous`: last frame's (for motion vectors). The mesh bends over its root, the
/// object's origin, along an arc, pushed by the wind field (windField) where the vertex
/// is (at the root for all of them with Material::windWhole). Each stem sways at the
/// material's frequency (its own phase, pace and stiffness),
/// the top lagging behind the base, with a faster second mode that whips the tip and,
/// near the camera, a sway across the wind; leaves flutter along their normal.
public float3 windOffset(SceneGlobals* g, GpuDraw draw, float3 p, float3 rest, float3 normal, uint vertexId,
                         bool previous) {
    GpuMaterial* m = g.materials + materialIndex(draw);
    if (m.windBend <= 0.0 && m.windFlutter <= 0.0) return float3(0.0);
    float4 w = previous ? g.prevWind : g.wind;
    float t = previous ? g.prevTime : g.time;
    float speed = w.z;
    if (speed <= 0.0) return float3(0.0);
    float3 root = previous ? float3(draw.prevModel[0].w, draw.prevModel[1].w, draw.prevModel[2].w)
                           : float3(draw.model[0].w, draw.model[1].w, draw.model[2].w);
    float scale = maxScale(draw);
    float H = windHeight(m, draw);
    float h = clamp(p.y / H, 0.0, kWindMaxHeight);

    // Where it feels the wind: gusts that differ across a trunk would squeeze it.
    float3 felt = (m.flags & MATERIAL_WIND_WHOLE) != 0 ? root : rest;

    // Full detail near the camera, fading out over the last quarter of the distance.
    float detail = 1.0;
    if (g.windDetailDistance > 0.0) {
        float d = length(felt - g.windEye.xyz);
        detail = saturate((g.windDetailDistance - d) / (0.25 * g.windDetailDistance));
    }
    WindSample field = windField(g, previous, felt.xz, detail);
    float2 dir = field.dir;
    float2 side = float2(-dir.y, dir.x);

    // The stem: the instance, and the run of vertices it belongs to.
    float seed = windHash(root);
    if (m.windGroup > 0) {
        float stem = float(vertexId / m.windGroup);
        seed = frac(seed + windHash(float3(stem, stem * 0.37 + 5.1, 2.9)));
    }
    float pace = 0.8 + 0.45 * frac(seed * 7.13);
    float stiffness = 0.8 + 0.4 * frac(seed * 13.7);
    float phase = seed * kWindTwoPi;
    float omega = kWindTwoPi * m.windFrequency * pace;
    float force = min(speed * speed * 0.01 * field.gust * stiffness, kWindMaxForce);
    float reach = m.windBend * force * H * scale; // the mean lean at windHeight

    // Along the wind: the mean lean, swaying with the top lagging behind the base.
    float s2 = h * h;
    float along = s2 * (1.0 + 0.3 * sin(omega * t + phase - 1.2 * h)
                            + 0.12 * sin(2.7 * omega * t + 1.7 * phase - 2.0 * h));
    float across = 0.0;
    if (detail > 0.0) {
        // The second mode, with a node about two thirds up, and a sway across the wind.
        float hc = min(h, 1.0);
        along += detail * 0.22 * (hc * hc * (hc - 0.65) / 0.35) * sin(3.1 * omega * t + 2.3 * phase);
        across = detail * (0.08 + 0.12 * g.windTurbulence) * s2 * sin(1.37 * omega * t + 0.6 * phase + 1.1);
    }
    float above = max(rest.y - root.y, 0.0);
    float2 bend = (dir * along + side * across) * reach;
    float lean = length(bend);
    float limit = 0.95 * above;
    if (lean > limit) {
        bend *= limit / lean;
        lean = limit;
    }
    float3 o = float3(bend.x, sqrt(max(above * above - lean * lean, 0.0)) - above, bend.y);

    // Flutter: fast, small, along the normal, out of step between stems and along the mesh.
    if (m.windFlutter > 0.0 && detail > 0.0) {
        float flutterPhase = (m.windGroup > 0 ? 0.0 : dot(rest, float3(3.1, 1.9, 2.7)) * kWindTwoPi) + 3.0 * phase;
        float amplitude = m.windFlutter * scale * min(speed * 0.1, kWindMaxForce) * field.gust * saturate(h);
        o += normal * (detail * amplitude * sin(8.0 * omega * t + flutterPhase));
    }
    return o;
}

/// World position of a vertex as every scene pass places it: the object's transform of
/// its displaced position moved by the wind, or for ocean draws, the transformed point
/// moved by the waves at its world xz (`rest` receives that xz, the UV of ocean fragments).
/// `vertexId`: the vertex's index in its mesh (SV_VertexID), for the wind's stems.
public float3 displacedWorldPosition(SceneGlobals* g, GpuDraw draw, Vertex v, uint vertexId, out float2 rest) {
    if (isOcean(g, draw)) {
        float3 p = transformPoint(draw, v.position);
        rest = p.xz;
        return p + oceanDisplacement(g, p.xz);
    }
    rest = v.uv;
    float3 p = displacedPosition(g, draw, v);
    float3 world = transformPoint(draw, p);
    float3 n = transformNormal(draw, v.normal);
    n *= rsqrt(max(dot(n, n), 1e-12));
    return world + windOffset(g, draw, p, world, n, vertexId, false);
}

/// Last frame's world position of a vertex (`v` holds its previous pose for skinned
/// draws): for motion vectors. Not for ocean draws.
public float3 previousWorldPosition(SceneGlobals* g, GpuDraw draw, Vertex v, uint vertexId) {
    float3 p = displacedPosition(g, draw, v);
    float3 world = transformPointPrev(draw, p);
    float3 n = transformNormal(draw, v.normal);
    n *= rsqrt(max(dot(n, n), 1e-12));
    return world + windOffset(g, draw, p, world, n, vertexId, true);
}

public float3 displacedWorldPosition(SceneGlobals* g, GpuDraw draw, Vertex v, uint vertexId) {
    float2 rest;
    return displacedWorldPosition(g, draw, v, vertexId, rest);
}

/// The draw is a strand mesh (GpuScene::createStrandMesh).
public bool isStrand(GpuDraw d) { return d.strandRootWidth > 0.0; }

/// Strand meshes: the offset from the strand's centerline (world `center`) to this ribbon
/// edge, the ribbon turned toward `eye` (GpuView::eye: w = 1 a position, w = 0 the
/// direction toward the viewer), tapering from root to tip (uv.y) and at least
/// `minWidth.x` x the distance to the eye + `minWidth.y` wide. `normal`: the ribbon's,
/// facing the eye.
public float3 strandOffset(GpuDraw draw, Vertex v, float3 center, float4 eye, float2 minWidth, out float3 normal) {
    float3 T = normalize(transformDirection(draw, v.tangent.xyz));
    float3 toEye = eye.w > 0.5 ? eye.xyz - center : eye.xyz;
    float distance = length(toEye);
    float3 side = cross(T, toEye);
    float sideLength = length(side);
    if (sideLength > 1e-6 * max(distance, 1e-6)) {
        side /= sideLength;
    } else {
        // Seen along the strand: any side will do.
        side = normalize(cross(T, abs(T.y) < 0.9 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0)));
    }
    normal = normalize(cross(side, T));
    float width = lerp(draw.strandRootWidth, draw.strandTipWidth, v.uv.y) * maxScale(draw);
    width = max(width, minWidth.x * (eye.w > 0.5 ? distance : 1.0) + minWidth.y);
    return side * (0.5 * width * (v.tangent.w < 0.0 ? -1.0 : 1.0));
}

public struct OceanSurface {
    public float3 normal;
    public float foam;     // 0..1 whitecap and shore foam coverage
    public float jacobian; // < 1 where the surface is compressed (crests)
    public bool dry;       // ground below the sea's level that it does not reach: no water here
};

float2 foamHash(int2 p) {
    uint h = uint(p.x) * 0x8da6b343u ^ uint(p.y) * 0xd8163841u;
    h = (h ^ (h >> 15)) * 0x2c1b3c6du;
    h = (h ^ (h >> 12)) * 0x297a2d39u;
    h ^= h >> 15;
    return float2(float(h & 0xFFFFu), float(h >> 16)) / 65535.0;
}

/// Distance to the borders of random cells of size 1, 0 at a border: the lace foam makes.
float foamCells(float2 p) {
    int2 cell = int2(floor(p));
    float2 f = p - floor(p);
    float nearest = 8.0;
    float second = 8.0;
    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            float2 r = float2(int2(i, j)) + foamHash(cell + int2(i, j)) - f;
            float d = dot(r, r);
            if (d < nearest) {
                second = nearest;
                nearest = d;
            } else {
                second = min(second, d);
            }
        }
    }
    return sqrt(second) - sqrt(nearest);
}

/// Smooth noise, 0..1 in each of two channels.
float2 foamNoise(float2 p) {
    int2 i = int2(floor(p));
    float2 t = p - floor(p);
    t = t * t * (3.0 - 2.0 * t);
    return lerp(lerp(foamHash(i), foamHash(i + int2(1, 0)), t.x),
                lerp(foamHash(i + int2(0, 1)), foamHash(i + int2(1, 1)), t.x), t.y);
}

/// What foam of the given density (0..1) looks like at xz: solid when fresh, then patches
/// of lace that thin out and break up as it fades. `footprint`: the pixel's size there (m);
/// the pattern gives way to its average where it is finer than that.
float foamPattern(float2 xz, float density, float scale, float footprint) {
    if (density <= 0.01) return 0.0;
    float2 p = xz / scale;
    float2 wide = foamNoise(p * 0.13);
    float2 middle = foamNoise(p * 0.41 + 7.7);
    // Thicker and thinner patches of several sizes.
    float d = saturate(density * (0.35 + 0.75 * wide.x + 0.65 * middle.x));
    float2 q = p + 1.6 * (middle - 0.5) + 0.7 * (foamNoise(p * 1.3 + 3.1) - 0.5);
    float large = foamCells(q * 0.6);
    float small = foamCells(q * 1.9 + 5.3);
    float width = d * d * 1.1;
    float lace = max(1.0 - smoothstep(width, width + 0.16, large), 0.8 * (1.0 - smoothstep(0.8 * width, 0.8 * width + 0.2, small)));
    float pattern = lace * smoothstep(0.02, 0.5, d) * (1.0 - 0.3 * smoothstep(0.1, 0.5, small)); // bubbles
    return lerp(pattern, 0.8 * d, saturate(footprint / scale * 1.2 - 0.2));
}

/// The ocean's shading normal and foam at world point xz (fragment shaders: the
/// cascades are filtered by their screen-space footprint, anisotropically).
public OceanSurface oceanSurface(SceneGlobals* g, float2 xz) {
    GpuOcean* o = g.ocean;
    float4 deriv = float4(0.0);
    float foam = 0.0;
    bool coast = hasShore(g);
    OceanShore shore;
    if (coast) shore = oceanShore(g, xz);
    for (uint c = 0; c < o.cascadeCount; ++c) {
        float2 uv = xz / o.patchSize[c];
        uint dp = o.derivatives[c];
        float4 dc = sampleTexture2D(textureIndex(dp), samplerIndex(dp), uv);
        uint fp = o.displacement[c];
        float fc = sampleTexture2D(textureIndex(fp), samplerIndex(fp), uv).w;
        if (coast) {
            dc *= shore.cascades[c];
            fc *= shore.cascades[c];
        }
        deriv += dc;
        foam += fc;
    }
    OceanSurface r;
    r.dry = false;
    if (coast) {
        deriv.xy *= 1.0 + shore.gain;
        uint dp = o.shoreDerivatives;
        uint fp = o.shoreDisplacement;
        float footprint = max(length(ddx(xz)), length(ddy(xz)));
        deriv += sampleTexture2D(textureIndex(dp), samplerIndex(dp), shore.uv) * shore.waves;
        float density = sampleTexture2D(textureIndex(fp), samplerIndex(fp), shore.uv).w * shore.waves;
        foam = max(foam, foamPattern(xz, density, o.shoreFoamScale, footprint));
        r.dry = shore.dry;
    }
    // The surface (x + Dx, Dy, z + Dz): its slope along x is (dDy/dx) / (1 + dDx/dx).
    float2 slope = float2(deriv.x / max(1.0 + deriv.z, 0.05), deriv.y / max(1.0 + deriv.w, 0.05));
    r.normal = normalize(float3(-slope.x, 1.0, -slope.y));
    r.foam = saturate(foam);
    r.jacobian = (1.0 + deriv.z) * (1.0 + deriv.w);
    return r;
}
