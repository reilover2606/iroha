// Scene mesh pass, drawn with vkCmdDrawIndexedIndirectCount from the culling output.
// Vertices are pulled from SceneGlobals.vertices; SV_StartInstanceLocation (the command's
// firstInstance) is the draw index.
//
// Entry points:
//   vsMesh      vertex shader for every bucket
//   psOpaque    opaque and blended materials (blended ones output alpha)
//   psMasked    alpha-tested materials (discard below alphaCutoff)

import iroha.common;
import iroha.bindless;
import iroha.scene;
import iroha.pbr;

[[vk::push_constant]] ConstantBuffer<ScenePush> gPush;

struct MeshVaryings {
    float4 position : SV_Position;
    float3 worldPos : POSITION0;
    float3 normal : NORMAL0;
    float4 tangent : TANGENT0;
    float2 uv : TEXCOORD0;
    nointerpolation uint drawIndex : DRAW_INDEX;
};

[shader("vertex")]
MeshVaryings vsMesh(uint vertexId: SV_VertexID, uint drawIndex: SV_StartInstanceLocation) {
    SceneGlobals* g = gPush.globals;
    GpuDraw draw = g.draws[drawIndex];
    Vertex v = g.vertices[draw.baseVertex + vertexId];

    MeshVaryings o;
    o.worldPos = transformPoint(draw, v.position);
    o.position = mul(g.viewProj, float4(o.worldPos, 1.0));
    o.normal = transformNormal(draw, v.normal);
    o.tangent = float4(transformDirection(draw, v.tangent.xyz), v.tangent.w);
    o.uv = v.uv;
    o.drawIndex = drawIndex;
    return o;
}

float4 sampleOr(uint packed, float2 uv, float4 fallback) {
    if (packed == NO_TEXTURE) return fallback;
    return sampleTexture2D(textureIndex(packed), samplerIndex(packed), uv);
}

float3 hashColor(uint x) {
    x = (x ^ 61u) ^ (x >> 16);
    x *= 9u;
    x = x ^ (x >> 4);
    x *= 0x27d4eb2du;
    x = x ^ (x >> 15);
    return float3(float(x & 255u), float((x >> 8) & 255u), float((x >> 16) & 255u)) / 255.0;
}

float4 shade(MeshVaryings i, bool frontFace, bool masked) {
    SceneGlobals* g = gPush.globals;
    GpuDraw draw = g.draws[i.drawIndex];
    GpuMaterial m = g.materials[draw.material];

    float4 baseColor = m.baseColorFactor * sampleOr(m.baseColorTexture, i.uv, float4(1.0));
    if (masked && baseColor.a < m.alphaCutoff) discard;

    float4 mr = sampleOr(m.metallicRoughnessTexture, i.uv, float4(1.0));
    SurfaceData s;
    s.albedo = baseColor.rgb;
    s.metallic = saturate(m.metallic * mr.b);
    s.roughness = clamp(m.roughness * mr.g, 0.045, 1.0);
    s.occlusion = 1.0 + m.occlusionStrength * (sampleOr(m.occlusionTexture, i.uv, float4(1.0)).r - 1.0);
    s.emissive = m.emissive * sampleOr(m.emissiveTexture, i.uv, float4(1.0)).rgb;

    // Normal: geometric, flipped for back faces of double-sided materials, then the normal map.
    float3 N = normalize(i.normal);
    float3 T = i.tangent.xyz;
    if (!frontFace) {
        N = -N;
        T = -T;
    }
    if (m.normalTexture != NO_TEXTURE) {
        float3 tn = sampleOr(m.normalTexture, i.uv, float4(0.5, 0.5, 1.0, 1.0)).xyz * 2.0 - 1.0;
        tn.xy *= m.normalScale;
        T = normalize(T - N * dot(N, T));
        float3 B = cross(N, T) * (i.tangent.w < 0.0 ? -1.0 : 1.0);
        N = normalize(tn.x * T + tn.y * B + tn.z * N);
    }
    s.normal = N;

    switch (g.debugView) {
    case 1: return float4(s.albedo, 1.0);
    case 2: return float4(N * 0.5 + 0.5, 1.0);
    case 3: return float4(s.metallic.xxx, 1.0);
    case 4: return float4(s.roughness.xxx, 1.0);
    case 5: return float4(s.occlusion.xxx, 1.0);
    case 6: return float4(s.emissive, 1.0);
    case 7: return float4(frac(i.uv), 0.0, 1.0);
    case 8: return float4(hashColor(i.drawIndex), 1.0);
    case 9: return float4(hashColor(draw.material), 1.0);
    default: break;
    }

    float3 color;
    if ((m.flags & MATERIAL_UNLIT) != 0) {
        color = s.albedo;
    } else {
        float3 V = normalize(g.cameraPosition.xyz - i.worldPos);
        float3 L = -normalize(g.sunDirection.xyz);
        color = evaluateLight(s, V, L, g.sunColor.rgb * g.sunDirection.w);
        color += evaluateAmbient(s, V, g.skyColor.rgb, g.groundColor.rgb);
    }
    color += s.emissive;
    return float4(color, baseColor.a);
}

[shader("fragment")]
float4 psOpaque(MeshVaryings i, bool frontFace: SV_IsFrontFace) : SV_Target0 {
    return shade(i, frontFace, false);
}

[shader("fragment")]
float4 psMasked(MeshVaryings i, bool frontFace: SV_IsFrontFace) : SV_Target0 {
    return shade(i, frontFace, true);
}
