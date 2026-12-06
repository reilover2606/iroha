// GPU scene data shared by the culling and mesh passes (GpuScene in C++).
// Every struct uses scalar layout and mirrors engine/src/render/gpu_scene_types.hpp.
module scene;

public static const uint DRAW_BUCKET_COUNT = 6; // alphaMode (opaque, mask, blend) x doubleSided

public static const uint ALPHA_OPAQUE = 0;
public static const uint ALPHA_MASK = 1;
public static const uint ALPHA_BLEND = 2;

public static const uint MATERIAL_DOUBLE_SIDED = 1u << 0;
public static const uint MATERIAL_UNLIT = 1u << 1;

public static const uint SCENE_CULLING = 1u << 0; // SceneGlobals.flags: frustum culling on

/// Packed texture reference: bindless sampled-image index in bits 0-23, bindless
/// sampler index in bits 24-31. 0xFFFFFFFF = no texture.
public static const uint NO_TEXTURE = 0xFFFFFFFF;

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
    public uint pad0;
    public float ior;             // M7
    public float transmission;    // M7
    public float thickness;       // M7
    public float pad1;
};

public struct GpuDraw {
    public float4 model[3];       // rows of the object-to-world 3x4 matrix
    public float4 normalMatrix[3];// rows of the inverse-transpose 3x3 (w unused)
    public float4 boundsSphere;   // object space: xyz center, w radius
    public uint baseVertex;       // first vertex in SceneGlobals.vertices
    public uint firstIndex;
    public uint indexCount;
    public uint material;         // index into SceneGlobals.materials
};

public struct DrawCommand {       // VkDrawIndexedIndirectCommand
    public uint indexCount;
    public uint instanceCount;
    public uint firstIndex;
    public int vertexOffset;
    public uint firstInstance;    // = draw index, read back as SV_StartInstanceLocation
};

public struct SceneGlobals {
    public float4x4 viewProj;
    public float4x4 view;
    public float4x4 proj;
    public float4 cameraPosition;  // xyz world position
    public float4 frustum[6];      // culling planes (may be frozen while the camera moves)
    public float4 sunDirection;    // xyz: direction the light travels; w: illuminance
    public float4 sunColor;
    public float4 skyColor;        // rgb ambient from above (already scaled)
    public float4 groundColor;     // rgb ambient from below
    public Vertex* vertices;
    public GpuDraw* draws;
    public GpuMaterial* materials;
    public DrawCommand* commands;  // DRAW_BUCKET_COUNT regions of bucketCapacity commands
    public uint* counts;           // DRAW_BUCKET_COUNT draw counts
    public uint drawCount;
    public uint bucketCapacity;
    public uint flags;
    public uint debugView;
};

public struct ScenePush {
    public SceneGlobals* globals;
    public uint bucket;
    public uint pad;
};

public float3 transformPoint(GpuDraw d, float3 p) {
    float4 h = float4(p, 1.0);
    return float3(dot(d.model[0], h), dot(d.model[1], h), dot(d.model[2], h));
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

public uint textureIndex(uint packed) { return packed & 0x00FFFFFF; }
public uint samplerIndex(uint packed) { return packed >> 24; }
