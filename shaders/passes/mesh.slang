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
// Transmissive materials (KHR_materials_transmission / volume) replace part of their
// diffuse lobe with the opaque scene behind them: ScenePush.background is a mipmapped
// copy of it, sampled where the refracted view ray leaves the volume (bent by the ior,
// offset by the thickness), at a blurrier mip for rougher surfaces, and tinted by
// Beer-Lambert absorption and the base color.
//
// Entry points:
//   vsMesh          vertex shader for every bucket
//   psOpaque        opaque materials, and blended ones without OIT (they output alpha)
//   psMasked        alpha-tested materials (discard below alphaCutoff)
//   psTransmission  transmissive materials (alpha-tested if their alpha mode is mask)
//   psOit           blended materials, weighted blended OIT: target 0 sums weighted
//                   premultiplied colors (rgb) and multiplies the revealage (a),
//                   target 1 sums the weights

import iroha.common;
import iroha.bindless;
import iroha.scene;
import iroha.pbr;
import iroha.lighting;
import iroha.fog;
import iroha.caustics;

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
    // Displacement maps move the vertex now; velocity follows the object's motion only.
    float3 p = displacedPosition(g, draw, v);

    MeshVaryings o;
    o.worldPos = transformPoint(draw, p);
    o.position = mul(g.viewProj, float4(o.worldPos, 1.0));
    o.currClip = mul(g.viewProjNoJitter, float4(o.worldPos, 1.0));
    o.prevClip = mul(g.prevViewProj, float4(transformPointPrev(draw, p), 1.0));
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

/// The background where the ray refracted with `ior` leaves a volume `thickness` thick.
float3 backgroundAlong(SceneGlobals* g, float3 worldPos, float3 V, float3 N, float ior, float thickness, float lod) {
    float3 rd = refract(-V, N, 1.0 / ior);
    if (dot(rd, rd) < 1e-6) rd = -V; // total internal reflection cannot happen entering; guard anyway
    float3 exitPos = worldPos + normalize(rd) * thickness;
    float4 clip = mul(g.viewProj, float4(exitPos, 1.0));
    if (clip.w <= 1e-6) clip = mul(g.viewProj, float4(worldPos, 1.0));
    float2 screen = clip.xy / clip.w * 0.5 + 0.5;
    return sampleTexture2DLevel(gPush.background, SAMPLER_LINEAR_CLAMP, screen, lod).rgb;
}

/// The opaque scene seen through a transmissive surface: the background sampled where
/// the refracted ray leaves the volume (per channel for dispersive materials),
/// attenuated by absorption inside it.
float3 refractedBackground(SceneGlobals* g, GpuDraw draw, GpuMaterial m, SurfaceData s, float3 worldPos, float3 V,
                           float2 uv) {
    float ior = max(m.ior, 1.0);
    float thickness = m.thickness * sampleOr(m.thicknessTexture, uv, float4(1.0)).g * maxScale(draw);
    // Rough surfaces blur what is behind them (Khronos glTF sample viewer's mip choice).
    float lod = log2(g.viewport.x) * s.roughness * saturate(ior * 2.0 - 2.0);
    float3 behind;
    if (m.dispersion > 0.0 && thickness > 0.0) {
        // KHR_materials_dispersion: each channel refracts with its own ior.
        float halfSpread = (ior - 1.0) * 0.025 * m.dispersion;
        behind.r = backgroundAlong(g, worldPos, V, s.normal, max(ior - halfSpread, 1.0), thickness, lod).r;
        behind.g = backgroundAlong(g, worldPos, V, s.normal, ior, thickness, lod).g;
        behind.b = backgroundAlong(g, worldPos, V, s.normal, ior + halfSpread, thickness, lod).b;
    } else {
        behind = backgroundAlong(g, worldPos, V, s.normal, ior, thickness, lod);
    }
    if (m.attenuationDistance > 0.0 && thickness > 0.0) {
        behind *= pow(max(m.attenuationColor, float3(1e-4)), float3(thickness / m.attenuationDistance));
    }
    return behind;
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
    s.f0 = dielectricF0(max(m.ior, 1.0));
    s.transmission = 0.0;
    if (gPush.background != NO_INDEX && m.transmission > 0.0 && (m.flags & MATERIAL_UNLIT) == 0) {
        s.transmission = saturate(m.transmission * sampleOr(m.transmissionTexture, i.uv, float4(1.0)).r);
    }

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
    case 14: {
        // The caustic light's visibility without shadow maps, halved: grey = unaffected.
        float3 v = g.causticLight >= 0 ? causticSurfaceLight(g, i.worldPos, geometricNormal, 1.0) : float3(1.0);
        return float4(v * 0.5, 1.0);
    }
    default: break;
    }

    float3 color;
    float3 V = (g.flags & SCENE_ORTHOGRAPHIC) != 0 ? normalize(float3(g.view[2].xyz))
                                                   : normalize(g.cameraPosition.xyz - i.worldPos);
    if ((m.flags & MATERIAL_UNLIT) != 0) {
        color = s.albedo;
    } else {
        float3 ambient = evaluateAmbientLight(g, s, V);
        if (g.debugView == 15) return float4(ambient, 1.0);
        color = evaluateLights(g, s, i.worldPos, geometricNormal, V, i.position.xy, viewDepth) + ambient;
    }
    if (g.debugView == 15) return float4(0.0, 0.0, 0.0, 1.0);
    color += s.emissive * g.exposure.y;
    float4 fog = fogAtPoint(g, i.worldPos, i.position.xy, viewDepth);
    color = color * fog.a + fog.rgb;
    if (s.transmission > 0.0) {
        // Light from behind, through the surface: what the specular lobe does not reflect
        // of the transmitted share, tinted by the base color. The background already holds
        // the fog in front of it, so this part is not fogged again (and the fog's own light
        // is counted once).
        float NoV = max(dot(N, V), 1e-4);
        float3 f0 = lerp(float3(s.f0), s.albedo, s.metallic);
        float3 share = s.transmission * (1.0 - s.metallic) * (1.0 - envBRDFApprox(f0, s.roughness, NoV));
        color -= fog.rgb * share;
        color += refractedBackground(g, draw, m, s, i.worldPos, V, i.uv) * share * s.albedo;
    }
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
SceneOutput psTransmission(MeshVaryings i, bool frontFace: SV_IsFrontFace) {
    SceneGlobals* g = gPush.globals;
    bool masked = g.materials[materialIndex(g.draws[i.drawIndex])].alphaMode == ALPHA_MASK;
    SceneOutput o;
    o.color = float4(shade(i, frontFace, masked).rgb, 1.0);
    o.velocity = velocityOf(i);
    return o;
}

struct OitOutput {
    float4 accum : SV_Target0;  // rgb added: premultiplied color x weight; a multiplied by (1 - alpha)
    float4 weight : SV_Target1; // r added: alpha x weight
};

[shader("fragment")]
OitOutput psOit(MeshVaryings i, bool frontFace: SV_IsFrontFace) {
    SceneGlobals* g = gPush.globals;
    float4 c = shade(i, frontFace, false);
    float a = saturate(c.a);
    // Depth weight of McGuire and Bavoil (2013), eq. 9, scaled by 1/100 so that bright
    // pre-exposed colors stay inside FP16: nearer surfaces count more.
    float z = abs(mul(g.view, float4(i.worldPos, 1.0)).z);
    float w = a * clamp(10.0 / (1e-5 + pow(z / 5.0, 2.0) + pow(z / 200.0, 6.0)), 1e-2, 3e3) * 0.01;
    OitOutput o;
    o.accum = float4(min(c.rgb, float3(1000.0)) * a * w, a);
    o.weight = float4(a * w);
    return o;
}

[shader("fragment")]
SceneOutput psMasked(MeshVaryings i, bool frontFace: SV_IsFrontFace) {
    SceneOutput o;
    o.color = shade(i, frontFace, true);
    o.velocity = velocityOf(i);
    return o;
}
