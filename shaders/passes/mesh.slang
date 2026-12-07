// Scene mesh pass, drawn with vkCmdDrawIndexedIndirectCount from the culling output.
// Vertices are pulled from SceneGlobals.vertices; SV_StartInstanceLocation (the command's
// firstInstance) is the draw index. Lighting is clustered Forward+: directional lights
// (with cascaded shadows for one of them), then the point and spot lights of the
// fragment's cluster, then hemispheric ambient. Radiance is pre-exposed (the CPU scales
// light, sky and ambient colors by SceneGlobals.exposure.x) so it stays in FP16 range.
// Volumetric fog (iroha/fog.slang) is applied to the shaded color in the Lit view.
// Target 1 receives screen-space velocity (UV units, current minus previous position)
// for temporal anti-aliasing and motion blur.
//
// Entry points:
//   vsMesh      vertex shader for every bucket
//   psOpaque    opaque and blended materials (blended ones output alpha)
//   psMasked    alpha-tested materials (discard below alphaCutoff)

import iroha.common;
import iroha.bindless;
import iroha.scene;
import iroha.pbr;
import iroha.lighting;
import iroha.fog;

[[vk::push_constant]] ConstantBuffer<ScenePush> gPush;

struct MeshVaryings {
    float4 position : SV_Position;
    float3 worldPos : POSITION0;
    float3 normal : NORMAL0;
    float4 tangent : TANGENT0;
    float2 uv : TEXCOORD0;
    float4 currClip : TEXCOORD1; // unjittered clip position, this frame
    float4 prevClip : TEXCOORD2; // clip position last frame
    nointerpolation uint drawIndex : DRAW_INDEX;
};

struct SceneOutput {
    float4 color : SV_Target0;
    float2 velocity : SV_Target1;
};

float2 velocityOf(MeshVaryings i) {
    float2 curr = i.currClip.xy / i.currClip.w;
    float2 prev = i.prevClip.xy / i.prevClip.w;
    return (curr - prev) * 0.5; // NDC -> UV (both flip y the same way)
}

[shader("vertex")]
MeshVaryings vsMesh(uint vertexId: SV_VertexID, uint drawIndex: SV_StartInstanceLocation) {
    SceneGlobals* g = gPush.globals;
    GpuDraw draw = g.draws[drawIndex];
    Vertex v = g.vertices[draw.baseVertex + vertexId];

    MeshVaryings o;
    o.worldPos = transformPoint(draw, v.position);
    o.position = mul(g.viewProj, float4(o.worldPos, 1.0));
    o.currClip = mul(g.viewProjNoJitter, float4(o.worldPos, 1.0));
    o.prevClip = mul(g.prevViewProj, float4(transformPointPrev(draw, v.position), 1.0));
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

float3 heatColor(float t) {
    // "Jet" ramp: dark blue -> blue -> cyan -> yellow -> red -> dark red.
    t = saturate(t);
    return saturate(float3(1.5 - abs(4.0 * t - 3.0), 1.5 - abs(4.0 * t - 2.0), 1.5 - abs(4.0 * t - 1.0)));
}

float4 shade(MeshVaryings i, bool frontFace, bool masked) {
    SceneGlobals* g = gPush.globals;
    GpuDraw draw = g.draws[i.drawIndex];
    GpuMaterial m = g.materials[materialIndex(draw)];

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
    float3 geometricNormal = N;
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
    case 9: return float4(hashColor(materialIndex(draw)), 1.0);
    default: break;
    }

    float viewDepth = -mul(g.view, float4(i.worldPos, 1.0)).z;
    if ((g.flags & SCENE_ORTHOGRAPHIC) != 0) viewDepth = max(viewDepth, 0.0);
    switch (g.debugView) {
    case 10: {
        uint c = clusterIndex(g, i.position.xy, viewDepth);
        uint n = g.clusterCounts[c];
        // Log scale: 1 light is dark blue, CLUSTER_MAX_LIGHTS is red.
        return float4(n == 0 ? float3(0.02) : heatColor(log2(float(n) + 1.0) / log2(float(CLUSTER_MAX_LIGHTS) + 1.0)), 1.0);
    }
    case 11: {
        uint c = cascadeIndex(g, viewDepth);
        const float3 tints[5] = { float3(1, 0.3, 0.3), float3(0.3, 1, 0.3), float3(0.3, 0.3, 1), float3(1, 1, 0.3),
                                  float3(1) };
        return float4(s.albedo * 0.3 + tints[min(c, 4u)] * 0.7, 1.0);
    }
    case 12: return float4(hashColor(clusterIndex(g, i.position.xy, viewDepth)), 1.0);
    case 13: return float4(fogAtPoint(g, i.worldPos, i.position.xy, viewDepth).aaa, 1.0);
    default: break;
    }

    float3 color;
    if ((m.flags & MATERIAL_UNLIT) != 0) {
        color = s.albedo;
    } else {
        float3 V = (g.flags & SCENE_ORTHOGRAPHIC) != 0 ? normalize(float3(g.view[2].xyz))
                                                       : normalize(g.cameraPosition.xyz - i.worldPos);
        color = evaluateLights(g, s, i.worldPos, geometricNormal, V, i.position.xy, viewDepth);
        color += evaluateAmbient(s, V, g.ambientSky.rgb, g.ambientGround.rgb);
    }
    color += s.emissive * g.exposure.y;
    float4 fog = fogAtPoint(g, i.worldPos, i.position.xy, viewDepth);
    color = color * fog.a + fog.rgb;
    return float4(color, baseColor.a);
}

[shader("fragment")]
SceneOutput psOpaque(MeshVaryings i, bool frontFace: SV_IsFrontFace) {
    SceneOutput o;
    o.color = shade(i, frontFace, false);
    o.velocity = velocityOf(i);
    return o;
}

[shader("fragment")]
SceneOutput psMasked(MeshVaryings i, bool frontFace: SV_IsFrontFace) {
    SceneOutput o;
    o.color = shade(i, frontFace, true);
    o.velocity = velocityOf(i);
    return o;
}
