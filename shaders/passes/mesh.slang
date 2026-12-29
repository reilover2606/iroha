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
//   psMasked        alpha-tested materials (discard below alphaCutoff): probe captures and
//                   custom pipelines; the scene pass draws masked buckets after
//                   psMaskedDepth (the depth prepass) with psOpaque at depth EQUAL
//   psMaskedDepth   depth prepass of masked materials: the alpha test only, depth writes
//                   (opaque ones run vsMesh alone)
//   psTransmission  transmissive materials (alpha-tested if their alpha mode is mask)
//   psOit           blended materials, weighted blended OIT: target 0 sums weighted
//                   premultiplied colors (rgb) and multiplies the revealage (a),
//                   target 1 sums the weights
//   psOpaqueSubsurface, psMaskedSubsurface
//                   psOpaque and psMasked on frames with subsurface materials: targets
//                   2 and 3 receive the scattering share of subsurface materials' diffuse
//                   light and their draw index + 1, for passes/subsurface
//   psOpaqueReflections, psMaskedReflections
//                   psOpaque and psMasked on frames with screen-space reflections:
//                   targets 2 and 3 receive the shading normal and the reflectance of the
//                   ambient specular term with the roughness, for passes/reflections
//   psOpaqueSubsurfaceReflections, psMaskedSubsurfaceReflections
//                   both: subsurface targets 2 and 3, reflection targets 4 and 5
//
// Applications shade their own materials by including this file after defining
// IROHA_CUSTOM_SURFACE and/or IROHA_CUSTOM_COLOR and their hook functions (see
// iroha/custom.slang): customSurface changes the surface before lighting, customColor the
// lit color before emission and fog, for materials with a custom shader id.

import iroha.common;
import iroha.bindless;
import iroha.scene;
import iroha.cloud_shadows;
import iroha.pbr;
import iroha.lighting;
import iroha.fog;
import iroha.clouds;
import iroha.caustics;
import iroha.gi;
#if defined(IROHA_CUSTOM_SURFACE) || defined(IROHA_CUSTOM_COLOR)
import iroha.custom; // an application's surface shader includes this file (iroha/custom.slang)
#endif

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

/// A vertex of draw `drawIndex` seen through `viewProj` (applied to world position -
/// `origin`, as GpuView.origin) from `eye` (GpuView.eye).
MeshVaryings meshVertex(SceneGlobals* g, uint vertexId, uint drawIndex, float4x4 viewProj, float3 origin, float4 eye) {
    GpuDraw draw = g.draws[drawIndex];
    Vertex v = g.vertices[draw.baseVertex + vertexId];
    // Displacement maps move the vertex now; velocity follows the object's motion and the
    // wind's (vegetation), not the map's.
    MeshVaryings o;
    o.worldPos = displacedWorldPosition(g, draw, v, vertexId, o.uv);
    o.normal = transformNormal(draw, v.normal);
    // Strand meshes: ribbons turned toward the camera, at least about a pixel wide.
    float3 strand = float3(0.0);
    if (isStrand(draw)) {
        float pixel = 2.0 / max(g.viewport.y * abs(g.projParams.y), 1e-6);
        float2 minWidth = (g.flags & SCENE_ORTHOGRAPHIC) != 0 ? float2(0.0, pixel) : float2(pixel, 0.0);
        strand = strandOffset(draw, v, o.worldPos, eye, minWidth, o.normal);
        o.worldPos += strand;
    }
    o.position = mul(viewProj, float4(o.worldPos - origin, 1.0));
    o.currClip = mul(g.viewProjNoJitter, float4(o.worldPos, 1.0));
    // The ocean's mesh follows the camera, but the water it shows stays in place.
    // Skinned draws keep last frame's posed positions in a range of their own.
    Vertex pv = v;
    if (draw.prevBaseVertex != draw.baseVertex) pv.position = g.vertices[draw.prevBaseVertex + vertexId].position;
    float3 prev = isOcean(g, draw) ? o.worldPos : previousWorldPosition(g, draw, pv, vertexId) + strand;
    o.prevClip = mul(g.prevViewProj, float4(prev, 1.0));
    // Strands keep a positive tangent sign (w is the ribbon's side).
    o.tangent = float4(transformDirection(draw, v.tangent.xyz), isStrand(draw) ? 1.0 : v.tangent.w);
    o.drawIndex = drawIndex;
    return o;
}

[shader("vertex")]
MeshVaryings vsMesh(uint vertexId: SV_VertexID, uint drawIndex: SV_StartInstanceLocation) {
    SceneGlobals* g = gPush.globals;
    return meshVertex(g, vertexId, drawIndex, g.viewProj, float3(0.0), g.views[0].eye);
}

/// Reflection probe captures: the six faces of a cube in one layered pass, view
/// gPush.view drawn into layer gPush.layer.
struct ProbeVaryings {
    MeshVaryings mesh;
    uint layer : SV_RenderTargetArrayIndex;
};

[shader("vertex")]
ProbeVaryings vsProbe(uint vertexId: SV_VertexID, uint drawIndex: SV_StartInstanceLocation) {
    SceneGlobals* g = gPush.globals;
    GpuView view = g.views[gPush.view];
    ProbeVaryings o;
    o.mesh = meshVertex(g, vertexId, drawIndex, view.viewProj, view.origin.xyz, view.eye);
    o.layer = gPush.layer;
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

/// Whether the opaque scene at `pixel` (and in a footprint of mip `lod` around it) lies
/// behind the plane through `worldPos` facing the viewer (`plane`: its normal). What
/// stands in front of the surface cannot be seen through it, though it is on screen.
bool backgroundBehind(SceneGlobals* g, float3 worldPos, float3 plane, float2 pixel, float lod) {
    float reach = 0.5 * exp2(lod); // at mip 0, the four texels of a bilinear lookup
    int2 last = int2(g.viewport.xy) - 1;
    // How far in front still counts as behind: waves, normals and depth are not exact.
    float slack = 0.01 + 0.002 * length(g.cameraPosition.xyz - worldPos);
    bool behind = true;
    for (uint k = 0; k < 4; ++k) {
        float2 corner = pixel + float2((k & 1u) != 0u ? reach : -reach, (k & 2u) != 0u ? reach : -reach);
        int2 texel = clamp(int2(floor(corner)), int2(0), last);
        float d = loadTexture2D(gPush.backgroundDepth, texel).r;
        // Homogeneous: the sky (depth 0) is a direction, w near 0.
        float4 h = mul(g.invViewProj, float4((float2(texel) + 0.5) * g.viewport.zw * 2.0 - 1.0, d, 1.0));
        if (dot(h.xyz - worldPos * h.w, plane) > slack * h.w) behind = false;
    }
    return behind;
}

/// The background where the ray refracted with `ior` leaves a volume `thickness` thick.
/// `plane`: the surface's own normal (without waves or a normal map), facing the viewer.
float3 backgroundAlong(SceneGlobals* g, float3 worldPos, float3 V, float3 N, float3 plane, float ior, float thickness,
                       float lod) {
    float3 rd = refract(-V, N, 1.0 / ior);
    if (dot(rd, rd) < 1e-6) rd = -V; // total internal reflection cannot happen entering; guard anyway
    float3 exitPos = worldPos + normalize(rd) * thickness;
    float4 clip = mul(g.viewProj, float4(exitPos, 1.0));
    if (clip.w <= 1e-6) clip = mul(g.viewProj, float4(worldPos, 1.0));
    float2 screen = clip.xy / clip.w * 0.5 + 0.5;
    float4 own = mul(g.viewProj, float4(worldPos, 1.0));
    float2 straight = saturate(own.xy / own.w * 0.5 + 0.5);
    float2 bend = screen - straight;
    // Nothing is known past the screen's edge: bend only up to it, or its last pixels smear.
    float2 room = float2(bend.x > 0.0 ? 1.0 - straight.x : straight.x, bend.y > 0.0 ? 1.0 - straight.y : straight.y);
    float2 used = room / max(abs(bend), 1e-6);
    bend *= min(1.0, min(used.x, used.y));
    screen = straight + bend;
    if (gPush.backgroundDepth != NO_INDEX) {
        // The screen may show something nearer there (a person in front of the water): bend
        // the ray less until it lands behind the surface, in the end not at all.
        float share = 1.0;
        for (uint k = 0; k < 4; ++k) {
            if (backgroundBehind(g, worldPos, plane, (straight + bend * share) * g.viewport.xy, lod)) break;
            share = k == 3 ? 0.0 : share * 0.6;
        }
        screen = straight + bend * share;
        // Straight through, a blurred lookup would still mix in what stands beside.
        if (share == 0.0 && lod > 0.0 && !backgroundBehind(g, worldPos, plane, screen * g.viewport.xy, lod)) lod = 0.0;
    }
    return sampleTexture2DLevel(gPush.background, SAMPLER_LINEAR_CLAMP, screen, lod).rgb;
}

/// The opaque scene seen through a transmissive surface: the background sampled where
/// the refracted ray leaves the volume (per channel for dispersive materials),
/// attenuated by absorption inside it.
float3 refractedBackground(SceneGlobals* g, GpuDraw draw, GpuMaterial m, SurfaceData s, float3 worldPos, float3 V,
                           float3 plane, float2 uv) {
    float ior = max(m.ior, 1.0);
    float thickness = m.thickness * sampleOr(m.thicknessTexture, uv, float4(1.0)).g * maxScale(draw);
    // Rough surfaces blur what is behind them (Khronos glTF sample viewer's mip choice).
    float lod = log2(g.viewport.x) * s.roughness * saturate(ior * 2.0 - 2.0);
    float3 behind;
    if (m.dispersion > 0.0 && thickness > 0.0) {
        // KHR_materials_dispersion: each channel refracts with its own ior.
        float halfSpread = (ior - 1.0) * 0.025 * m.dispersion;
        behind.r = backgroundAlong(g, worldPos, V, s.normal, plane, max(ior - halfSpread, 1.0), thickness, lod).r;
        behind.g = backgroundAlong(g, worldPos, V, s.normal, plane, ior, thickness, lod).g;
        behind.b = backgroundAlong(g, worldPos, V, s.normal, plane, ior + halfSpread, thickness, lod).b;
    } else {
        behind = backgroundAlong(g, worldPos, V, s.normal, plane, ior, thickness, lod);
    }
    if (m.attenuationDistance > 0.0 && thickness > 0.0) {
        behind *= pow(max(m.attenuationColor, float3(1e-4)), float3(thickness / m.attenuationDistance));
    }
    return behind;
}

/// Sun cascade visibility of the water under an ocean surface point: one comparison, as
/// for fog (the light scatters through the water). Without early returns: after one that
/// leaves no lane active (a block of distant sea beyond the cascades), llvmpipe still
/// runs the loads that follow, through a null pointer.
float oceanSunShadow(SceneGlobals* g, float3 worldPos, float viewDepth) {
    if (g.cascadeCount == 0) return 1.0;
    uint c = cascadeIndex(g, viewDepth);
    uint last = g.cascadeCount - 1;
    GpuShadow s = g.shadows[min(c, last)];
    float4 clip = shadowClip(s, worldPos);
    float3 p = clip.xyz / max(abs(clip.w), 1e-6);
    float2 uv = p.xy * 0.5 + 0.5;
    bool inside = c <= last && clip.w > 0.0 && all(uv >= 0.0) && all(uv <= 1.0) && p.z >= 0.0;
    float visible = sampleDepthCompare(s.texture, g.shadowSampler, saturate(uv), saturate(p.z));
    // Fade out over the last part of the last cascade.
    float end = g.cascadeSplits[last];
    float fadeStart = end * (1.0 - g.shadowParams.z);
    float fade = c == last ? saturate((viewDepth - fadeStart) / max(end - fadeStart, 1e-4)) : 0.0;
    return inside ? lerp(visible, 1.0, fade) : 1.0;
}

/// Distance from an ocean surface point through the water to the opaque scene under this
/// pixel (from the depth copy; nothing under it = deep).
float oceanPathLength(SceneGlobals* g, float3 worldPos, float2 pixel) {
    if (gPush.backgroundDepth == NO_INDEX) return 1e6;
    float d = loadTexture2D(gPush.backgroundDepth, int2(pixel)).r;
    if (d <= 0.0) return 1e6; // reverse-Z: 0 = sky
    float2 ndc = pixel * g.viewport.zw * 2.0 - 1.0;
    float4 h = mul(g.invViewProj, float4(ndc, d, 1.0));
    return distance(worldPos, h.xyz / h.w);
}

/// Light reaching the eye from the ocean's water body under a surface point: the opaque
/// scene under the water, absorbed and scattered over the distance to it (`pathLength`),
/// plus the sun and sky light the water scatters back up
/// (single scattering in a homogeneous medium lit from above) and the glow of sunlight
/// through wave crests. `fog` is the fog between the camera and the surface.
float3 oceanBody(SceneGlobals* g, GpuMaterial m, SurfaceData s, float3 worldPos, float3 V, float pathLength,
                 float viewDepth, float4 fog) {
    GpuOcean* o = g.ocean;
    float ior = max(m.ior, 1.0);
    float3 sigmaS = o.scattering;
    float3 sigmaT = max(o.absorption + sigmaS, float3(1e-5));
    float3 transmittance = exp(-sigmaT * pathLength);
    float3 behind = float3(0.0);
    if (gPush.background != NO_INDEX && any(transmittance > 1e-3)) {
        float3 plane = float3(0.0, V.y < 0.0 ? -1.0 : 1.0, 0.0); // the sea's level, from either side
        behind = backgroundAlong(g, worldPos, V, s.normal, plane, ior, min(pathLength, 4.0), 0.0);
    }

    // Scattered light: E / (4 pi) x sigmaS / (sigmaT (1 + muV / muL)) for light of
    // irradiance E entering at cosine muL and a view ray going down at cosine muV.
    float3 rv = refract(-V, s.normal, 1.0 / ior);
    float muV = clamp(-rv.y, 0.05, 1.0);
    float3 albedo = sigmaS / sigmaT;
    float3 inscatter = float3(0.0);
    float3 up = float3(0.0, 1.0, 0.0);
    float3 sky = g.ambientMode == AMBIENT_ENVIRONMENT ? environmentIrradiance(g, up) : g.ambientSky.rgb;
    inscatter += sky * 0.25 / (1.0 + muV / 0.75); // irradiance / pi from the sky: pi E / (4 pi)
    uint sunIndex = g.sunLight != NO_INDEX ? g.sunLight : 0u;
    if (g.directionalCount > 0) {
        GpuLight sun = g.lights[sunIndex];
        float3 L = -sun.direction;
        float cosL = L.y;
        if (cosL > 0.0) {
            float shadow = int(sunIndex) == g.sunShadowLight ? oceanSunShadow(g, worldPos, viewDepth) : 1.0;
            shadow *= cloudShadow(g, sunIndex, worldPos);
            float sinT2 = (1.0 - cosL * cosL) / (ior * ior);
            float muL = sqrt(max(1.0 - sinT2, 0.0));
            float entering = 1.0 - F_Schlick(float3(s.f0), cosL).x;
            float3 E = sun.color * cosL * entering * shadow;
            inscatter += E * INV_PI * 0.25 / (1.0 + muV / muL);
            // Crests lit from behind: sunlight crossing the thin top of a wave toward the eye.
            float crest = max(worldPos.y - o.level, 0.0);
            float toward = pow(saturate(dot(sun.direction, V)), 4.0);
            inscatter += o.crestGlow * sun.color * crest * toward * saturate(1.0 - dot(s.normal, V)) * entering * shadow;
        }
    }
    inscatter *= albedo;
    return behind * transmittance + (inscatter * fog.a + fog.rgb) * (1.0 - transmittance);
}

/// A shaded fragment: its color, the light that scatters under its surface (for the
/// subsurface pass to spread; not in the color), and what screen-space reflections need:
/// the shading normal, the roughness and the reflectance of the ambient specular term in
/// the color (fogged; 0 where they do not apply).
struct Shaded {
    float4 color;
    float3 subsurface;
    float3 normal;
    float3 reflectance;
    float roughness;
};

Shaded shaded(float4 color, float3 subsurface = float3(0.0)) {
    Shaded r;
    r.color = color;
    r.subsurface = subsurface;
    r.normal = float3(0.0, 0.0, 1.0);
    r.reflectance = float3(0.0);
    r.roughness = 0.0;
    return r;
}

/// The material's base color at `uv` (factor times texture), as the alpha test sees it.
float4 materialBaseColor(GpuMaterial m, float2 uv) {
    return m.baseColorFactor * sampleOr(m.baseColorTexture, uv, float4(1.0));
}

/// Alpha mask: the fragment is cut away. The masked depth prepass and every discarding
/// entry point use this one test.
bool alphaTestFails(GpuMaterial m, float4 baseColor) {
    return baseColor.a < m.alphaCutoff;
}

/// `scatter`: the pass has subsurface targets, so subsurface materials keep the
/// scattering share of their diffuse light apart (else it stays in the color, unspread).
Shaded shadeSurface(MeshVaryings i, bool frontFace, bool masked, bool scatter) {
    SceneGlobals* g = gPush.globals;
    GpuDraw draw = g.draws[i.drawIndex];
    GpuMaterial m = g.materials[materialIndex(draw)];

    float4 baseColor = materialBaseColor(m, i.uv);
    if (masked && alphaTestFails(m, baseColor)) discard;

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
    // Diffuse transmission. Thin-walled without a volume thickness; thick ones dim the
    // light that crosses them by the subsurface profile.
    s.scatterRadius = m.subsurfaceRadius * maxScale(draw);
    s.diffuseTransmission = 0.0;
    s.foliage = m.windBend > 0.0 || m.windFlutter > 0.0;
    s.diffuseTransmissionColor = float3(1.0);
    s.backTransmittance = float3(1.0);
    bool thin = true;
    if (m.diffuseTransmission > 0.0 && (m.flags & MATERIAL_UNLIT) == 0) {
        s.diffuseTransmission = saturate(m.diffuseTransmission * sampleOr(m.diffuseTransmissionTexture, i.uv, float4(1.0)).a);
        s.diffuseTransmissionColor = m.diffuseTransmissionColor * sampleOr(m.diffuseTransmissionColorTexture, i.uv, float4(1.0)).rgb;
        float thickness = m.thickness * sampleOr(m.thicknessTexture, i.uv, float4(1.0)).g * maxScale(draw);
        thin = thickness <= 0.0;
        if (!thin) s.backTransmittance = burleyTransmittance(s.scatterRadius, thickness);
    }
    // Sheen (KHR_materials_sheen): fibers glowing at grazing angles over the base.
    s.sheenColor = float3(0.0);
    s.sheenRoughness = kMinSheenRoughness;
    s.sheenLut = g.sheenLut;
    s.sheenAlbedoV = 0.0;
    if (any(m.sheenColor > 0.0) && (m.flags & MATERIAL_UNLIT) == 0) {
        s.sheenColor = m.sheenColor * sampleOr(m.sheenColorTexture, i.uv, float4(1.0)).rgb;
        s.sheenRoughness = clamp(m.sheenRoughness * sampleOr(m.sheenRoughnessTexture, i.uv, float4(1.0)).a,
                                 kMinSheenRoughness, 1.0);
    }
    // Clear coat (KHR_materials_clearcoat): a clear layer over everything.
    s.clearcoat = 0.0;
    s.clearcoatRoughness = 0.045;
    s.clearcoatFresnelV = 0.0;
    if (m.clearcoat > 0.0 && (m.flags & MATERIAL_UNLIT) == 0) {
        s.clearcoat = saturate(m.clearcoat * sampleOr(m.clearcoatTexture, i.uv, float4(1.0)).r);
        s.clearcoatRoughness = clamp(m.clearcoatRoughness * sampleOr(m.clearcoatRoughnessTexture, i.uv, float4(1.0)).g,
                                     0.045, 1.0);
    }
    // The ocean: waves and foam from its cascades at the fragment's world xz (its UV). Its
    // water body is shaded below even without the refraction background; foam is a rough
    // white layer that covers it.
    bool ocean = isOcean(g, draw);
    OceanSurface waves;
    if (ocean) {
        waves = oceanSurface(g, i.uv);
        s.albedo = g.ocean.foamColor;
        s.transmission = (m.flags & MATERIAL_UNLIT) == 0 ? saturate(m.transmission) * (1.0 - waves.foam) : 0.0;
        s.roughness = lerp(s.roughness, 0.7, waves.foam);
        s.diffuseTransmission = 0.0;
        s.sheenColor = float3(0.0);
        s.clearcoat = 0.0;
    }

    // Normal: geometric, flipped for back faces of double-sided materials, then the normal map.
    float3 N = normalize(i.normal);
    float3 T = i.tangent.xyz;
    if (!frontFace) {
        N = -N;
        T = -T;
    }
    float3 geometricNormal = N;
    if (ocean) {
        N = frontFace ? waves.normal : -waves.normal;
        geometricNormal = N;
    } else if (m.normalTexture != NO_TEXTURE) {
        float3 tn = sampleOr(m.normalTexture, i.uv, float4(0.5, 0.5, 1.0, 1.0)).xyz * 2.0 - 1.0;
        tn.xy *= m.normalScale;
        T = normalize(T - N * dot(N, T));
        float3 B = cross(N, T) * (i.tangent.w < 0.0 ? -1.0 : 1.0);
        N = normalize(tn.x * T + tn.y * B + tn.z * N);
    }
    bool flowing = m.flowTexture != NO_TEXTURE && !ocean;
    if ((m.windRipples > 0.0 || flowing) && !ocean) {
        float depth = m.thicknessTexture != NO_TEXTURE
            ? m.thickness * sampleOr(m.thicknessTexture, i.uv, float4(1.0)).g * maxScale(draw) : 1e3;
        float2 dx = ddx(i.worldPos.xz), dy = ddy(i.worldPos.xz);
        float fine = 0.0;
        if (flowing) {
            // The current: its ripples, and foam, a rough white layer over the water.
            WaterFlow flow = waterFlow(m, draw, i.uv);
            m.windRipples *= windRippleShare(flow.velocity);
            fine += applyCurrentRipples(g, flow.velocity, N, i.worldPos, dx, dy, depth);
            float foam = currentFoam(g, flow, i.worldPos.xz, max(length(dx), length(dy)));
            s.albedo = lerp(s.albedo, float3(0.9), foam);
            s.transmission *= 1.0 - foam;
            s.roughness = lerp(s.roughness, 0.7, foam);
        }
        if (m.windRipples > 0.0) fine += applyWindRipples(g, m, N, i.worldPos, dx, dy, depth);
        // alpha^2 = roughness^4 is the mean square slope of the microfacets.
        float r2 = s.roughness * s.roughness;
        s.roughness = min(sqrt(sqrt(r2 * r2 + fine)), 1.0);
    }
    s.normal = N;
    // The clear coat follows the geometry, or its own normal map (in the same tangent frame).
    s.clearcoatNormal = geometricNormal;
    if (s.clearcoat > 0.0 && m.clearcoatNormalTexture != NO_TEXTURE) {
        float3 tn = sampleOr(m.clearcoatNormalTexture, i.uv, float4(0.5, 0.5, 1.0, 1.0)).xyz * 2.0 - 1.0;
        tn.xy *= m.clearcoatNormalScale;
        float3 Tc = frontFace ? i.tangent.xyz : -i.tangent.xyz;
        Tc = Tc - geometricNormal * dot(geometricNormal, Tc);
        if (dot(Tc, Tc) > 1e-12) {
            Tc = normalize(Tc);
            float3 Bc = cross(geometricNormal, Tc) * (i.tangent.w < 0.0 ? -1.0 : 1.0);
            s.clearcoatNormal = normalize(tn.x * Tc + tn.y * Bc + tn.z * geometricNormal);
        }
    }

    // The tangent frame around the shading normal, and in it the anisotropy direction
    // (KHR_materials_anisotropy), which is also the strand direction of hair.
    float3 frameT = T - N * dot(N, T);
    frameT = dot(frameT, frameT) > 1e-12 ? normalize(frameT)
                                         : normalize(cross(N, abs(N.y) < 0.9 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0)));
    float3 frameB = cross(N, frameT) * (i.tangent.w < 0.0 ? -1.0 : 1.0);
    float2 direction = float2(1.0, 0.0);
    s.anisotropy = m.anisotropyStrength;
    if (m.anisotropyTexture != NO_TEXTURE) {
        float3 at = sampleOr(m.anisotropyTexture, i.uv, float4(1.0, 0.5, 1.0, 1.0)).rgb;
        float2 d = at.rg * 2.0 - 1.0;
        direction = dot(d, d) > 1e-8 ? normalize(d) : float2(1.0, 0.0);
        s.anisotropy *= at.b;
    }
    float cr = cos(m.anisotropyRotation);
    float sr = sin(m.anisotropyRotation);
    direction = float2(cr * direction.x - sr * direction.y, sr * direction.x + cr * direction.y);
    s.anisotropicT = normalize(frameT * direction.x + frameB * direction.y);
    s.anisotropicB = normalize(cross(N, s.anisotropicT));
    s.anisotropy = (m.flags & MATERIAL_UNLIT) == 0 && !ocean ? saturate(s.anisotropy) : 0.0;
    // Hair: its own BSDF along the strand; the metallic-roughness extras do not apply.
    s.hair = (m.flags & MATERIAL_HAIR) != 0;
    s.hairShift = m.hairShift;
    s.hairScatter = m.hairScatter;
    s.hairSpecular = m.hairSpecular;
    if (s.hair) {
        s.anisotropy = 0.0;
        s.metallic = 0.0;
        s.transmission = 0.0;
        s.diffuseTransmission = 0.0;
        s.sheenColor = float3(0.0);
        s.clearcoat = 0.0;
    }

#if defined(IROHA_CUSTOM_SURFACE) || defined(IROHA_CUSTOM_COLOR)
    // An application's surface shader (GpuScene::setSurfaceShader): its hooks see the
    // surface as the engine filled it in.
    CustomSurface custom;
    custom.shader = m.customShader;
    custom.params = m.customParams;
    custom.textures = m.customTextures;
    custom.uv = i.uv;
    custom.worldPos = i.worldPos;
    custom.geometricNormal = geometricNormal;
    custom.toEye = (g.flags & SCENE_ORTHOGRAPHIC) != 0 ? normalize(float3(g.view[2].xyz))
                                                       : normalize(g.cameraPosition.xyz - i.worldPos);
    custom.pixel = i.position.xy;
    custom.frontFace = frontFace;
    custom.drawIndex = i.drawIndex;
    custom.materialIndex = materialIndex(draw);
    custom.time = g.time;
    custom.globals = g;
#endif
#ifdef IROHA_CUSTOM_SURFACE
    if (m.customShader != 0) {
        customSurface(s, custom);
        s.normal = normalize(s.normal);
        s.clearcoatNormal = normalize(s.clearcoatNormal);
        s.clearcoat = saturate(s.clearcoat);
        s.clearcoatRoughness = clamp(s.clearcoatRoughness, 0.045, 1.0);
        N = s.normal;
    }
#endif

    switch (g.debugView) {
    case 1: return shaded(float4(s.albedo, 1.0));
    case 2: return shaded(float4(N * 0.5 + 0.5, 1.0));
    case 3: return shaded(float4(s.metallic.xxx, 1.0));
    case 4: return shaded(float4(s.roughness.xxx, 1.0));
    case 5: return shaded(float4(s.occlusion.xxx, 1.0));
    case 6: return shaded(float4(s.emissive, 1.0));
    case 7: return shaded(float4(frac(i.uv), 0.0, 1.0));
    case 8: return shaded(float4(hashColor(i.drawIndex), 1.0));
    case 9: return shaded(float4(hashColor(materialIndex(draw)), 1.0));
    case 18: return shaded(float4(s.anisotropicT * 0.5 + 0.5, 1.0));
    default: break;
    }

    float viewDepth = -mul(g.view, float4(i.worldPos, 1.0)).z;
    if ((g.flags & SCENE_ORTHOGRAPHIC) != 0) viewDepth = max(viewDepth, 0.0);
    switch (g.debugView) {
    case 10: {
        uint c = clusterIndex(g, i.position.xy, viewDepth);
        uint n = g.clusterCounts[c];
        // Log scale: 1 light is dark blue, CLUSTER_MAX_LIGHTS is red.
        return shaded(float4(n == 0 ? float3(0.02) : heatColor(log2(float(n) + 1.0) / log2(float(CLUSTER_MAX_LIGHTS) + 1.0)), 1.0));
    }
    case 11: {
        uint c = cascadeIndex(g, viewDepth);
        const float3 tints[5] = { float3(1, 0.3, 0.3), float3(0.3, 1, 0.3), float3(0.3, 0.3, 1), float3(1, 1, 0.3),
                                  float3(1) };
        return shaded(float4(s.albedo * 0.3 + tints[min(c, 4u)] * 0.7, 1.0));
    }
    case 12: return shaded(float4(hashColor(clusterIndex(g, i.position.xy, viewDepth)), 1.0));
    case 13: return shaded(float4(fogAtPoint(g, i.worldPos, i.position.xy, viewDepth).aaa, 1.0));
    case 14: {
        // The caustic light's visibility without shadow maps, halved: grey = unaffected.
        float3 v = g.causticLight >= 0 ? causticSurfaceLight(g, i.worldPos, geometricNormal, 1.0) : float3(1.0);
        return shaded(float4(v * 0.5, 1.0));
    }
    default: break;
    }

    float3 color;
    float3 scattered = float3(0.0);
    float3 reflectance = float3(0.0);
    float3 reflectionNormal = N;
    float reflectionRoughness = s.roughness;
    float3 V = (g.flags & SCENE_ORTHOGRAPHIC) != 0 ? normalize(float3(g.view[2].xyz))
                                                   : normalize(g.cameraPosition.xyz - i.worldPos);
    if ((m.flags & MATERIAL_UNLIT) != 0) {
        color = s.albedo;
    } else {
        prepareLayers(s, V);
        GiField field = giScreenField(g, i.position.xy, viewDepth, N, V);
        if (g.debugView == 20) {
            // What a mirror reflects from the probes and the environment.
            float3 mirror = g.ambientMode == AMBIENT_ENVIRONMENT
                                ? ambientRadiance(g, i.worldPos, N, reflect(-V, N), 0.0, g.probeCount > 0 || giEnabled(g), field)
                                : float3(0.0);
            return shaded(float4(mirror, 1.0));
        }
        if (g.debugView == 22) {
            // The light the global illumination's probe grids bring (black outside them).
            float3 light = float3(0.0);
            if (giEnabled(g)) light = gridLight(g, field, i.worldPos, N, N).irradiance * g.gi.intensity;
            return shaded(float4(light, 1.0));
        }
        Lighting ambient = evaluateAmbientLight(g, s, i.worldPos, V, ocean, field);
        if (g.debugView == 15)
            return shaded(float4(ambient.diffuse + ambient.specular + ambient.transmitted + ambient.sheen +
                                     ambient.clearcoat, 1.0));
        Lighting direct = evaluateLights(g, s, i.worldPos, geometricNormal, V, i.position.xy, viewDepth, thin);
        // Screen-space reflections replace the environment in the ambient specular term of
        // isotropic surfaces (ambientReflection); anisotropic, hair and ocean surfaces keep it.
        if (!ocean && !s.hair && s.anisotropy == 0.0) reflectance = ambient.reflectance;
        // They follow one lobe per pixel: the clear coat's where it reflects more.
        if (max3(ambient.clearcoatReflectance) > max3(reflectance)) {
            reflectance = ambient.clearcoatReflectance;
            reflectionNormal = s.clearcoatNormal;
            reflectionRoughness = s.clearcoatRoughness;
        }
        // Subsurface: the scattering share of the diffuse light goes to the subsurface
        // pass, which spreads it by the material's profile and adds it back.
        float share = scatter && (m.flags & MATERIAL_SUBSURFACE) != 0 ? m.subsurface : 0.0;
        float3 under = direct.diffuse + ambient.diffuse + direct.transmitted + ambient.transmitted;
        scattered = under * share;
        color = direct.specular + ambient.specular + direct.sheen + ambient.sheen + direct.clearcoat +
                ambient.clearcoat + under * (1.0 - share);
        // What travelled under or through the surface, alone.
        if (g.debugView == 16) color = (direct.transmitted + ambient.transmitted) * (1.0 - share);
        if (g.debugView == 17) return shaded(float4(direct.sheen + ambient.sheen, 1.0));
        if (g.debugView == 21) return shaded(float4(direct.clearcoat + ambient.clearcoat, 1.0));
    }
    if (g.debugView == 15 || g.debugView == 17 || g.debugView == 21) return shaded(float4(0.0, 0.0, 0.0, 1.0));
    if (g.debugView == 16) return shaded(float4(color, 1.0), scattered);
#ifdef IROHA_CUSTOM_COLOR
    if (m.customShader != 0) color = customColor(color, s, custom);
#endif
    color += s.emissive * (g.exposure.y * clearcoatScaling(s)); // emission is under the coat too
    float4 fog = fogAtPoint(g, i.worldPos, i.position.xy, viewDepth);
    if (gPush.clouds != 0) fog = withClouds(g, fog, i.worldPos, viewDepth); // both are between the camera and here
    color = color * fog.a + fog.rgb;
    scattered *= fog.a;
    reflectance *= fog.a;
    if (s.transmission > 0.0) {
        // Light from behind, through the surface: what the specular lobe does not reflect
        // of the transmitted share, tinted by the base color. The background already holds
        // the fog in front of it, so this part is not fogged again (and the fog's own light
        // is counted once).
        float NoV = max(dot(N, V), 1e-4);
        float3 f0 = lerp(float3(s.f0), s.albedo, s.metallic);
        float3 share = s.transmission * (1.0 - s.metallic) * (1.0 - envBRDFApprox(f0, s.roughness, NoV)) *
                       (1.0 - max3(s.sheenColor) * s.sheenAlbedoV) * clearcoatScaling(s); // under the sheen and coat
        color -= fog.rgb * share;
        if (ocean) {
            float pathLength = oceanPathLength(g, i.worldPos, i.position.xy);
            color += oceanBody(g, m, s, i.worldPos, V, pathLength, viewDepth, fog) * share;
            // At a shore the last centimeters of water thin out into the ground.
            if (hasShore(g) && gPush.background != NO_INDEX) {
                float shown = smoothstep(0.0, 0.015, pathLength * max(abs(V.y), 0.1));
                float2 screen = i.position.xy * g.viewport.zw;
                color = lerp(sampleTexture2DLevel(gPush.background, SAMPLER_LINEAR_CLAMP, screen, 0.0).rgb, color, shown);
                reflectance *= shown;
            }
        } else {
            float3 plane = dot(geometricNormal, V) < 0.0 ? -geometricNormal : geometricNormal;
            color += refractedBackground(g, draw, m, s, i.worldPos, V, plane, i.uv) * share * s.albedo;
        }
    }
    Shaded r = shaded(float4(color, baseColor.a), scattered);
    r.normal = reflectionNormal;
    r.reflectance = reflectance;
    r.roughness = any(reflectance > 0.0) ? reflectionRoughness : 0.0;
    return r;
}

float4 shade(MeshVaryings i, bool frontFace, bool masked) {
    return shadeSurface(i, frontFace, masked, false).color;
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
    GpuDraw draw = g.draws[i.drawIndex];
    bool masked = g.materials[materialIndex(draw)].alphaMode == ALPHA_MASK;
    // Ground below the sea's level that it does not reach stays dry. (Here, not in
    // shadeSurface: the opaque entry points must not contain a discard.)
    bool dry = isOcean(g, draw) && hasShore(g) && oceanShore(g, i.uv).dry;
    SceneOutput o;
    o.color = float4(shade(i, frontFace, masked).rgb, 1.0);
    if (dry) discard;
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

/// Reflection probe captures: radiance only (pre-exposed), clamped below the FP16 limit.
float4 probeColor(MeshVaryings i, bool frontFace, bool masked) {
    float3 c = shade(i, frontFace, masked).rgb;
    return float4(clamp(c, float3(0.0), float3(65000.0)), 1.0);
}

[shader("fragment")]
float4 psProbe(MeshVaryings i, bool frontFace: SV_IsFrontFace) : SV_Target0 {
    return probeColor(i, frontFace, false);
}

[shader("fragment")]
float4 psProbeMasked(MeshVaryings i, bool frontFace: SV_IsFrontFace) : SV_Target0 {
    return probeColor(i, frontFace, true);
}

/// Masked depth prepass: the alpha test alone, writing depth only. Drawn with vsMesh
/// from the same module as the shading pipelines, whose masked buckets then test depth
/// EQUAL without discard (SV_Position is Invariant, so both passes get the same depth).
[shader("fragment")]
void psMaskedDepth(MeshVaryings i) {
    SceneGlobals* g = gPush.globals;
    GpuMaterial m = g.materials[materialIndex(g.draws[i.drawIndex])];
    if (alphaTestFails(m, materialBaseColor(m, i.uv))) discard;
}

[shader("fragment")]
SceneOutput psMasked(MeshVaryings i, bool frontFace: SV_IsFrontFace) {
    SceneOutput o;
    o.color = shade(i, frontFace, true);
    o.velocity = velocityOf(i);
    return o;
}

struct SubsurfaceOutput {
    float4 color : SV_Target0;
    float2 velocity : SV_Target1;
    float4 scatter : SV_Target2; // rgb: the light that scatters under the surface (spread by passes/subsurface)
    float draw : SV_Target3;     // draw index + 1 of subsurface materials, 0 = none
};

SubsurfaceOutput subsurfaceOutput(MeshVaryings i, bool frontFace, bool masked) {
    SceneGlobals* g = gPush.globals;
    Shaded r = shadeSurface(i, frontFace, masked, true);
    bool scatters = (g.materials[materialIndex(g.draws[i.drawIndex])].flags & MATERIAL_SUBSURFACE) != 0;
    SubsurfaceOutput o;
    o.color = r.color;
    o.velocity = velocityOf(i);
    o.scatter = float4(r.subsurface, 0.0);
    o.draw = scatters ? float(i.drawIndex + 1) : 0.0;
    return o;
}

[shader("fragment")]
SubsurfaceOutput psOpaqueSubsurface(MeshVaryings i, bool frontFace: SV_IsFrontFace) {
    return subsurfaceOutput(i, frontFace, false);
}

[shader("fragment")]
SubsurfaceOutput psMaskedSubsurface(MeshVaryings i, bool frontFace: SV_IsFrontFace) {
    return subsurfaceOutput(i, frontFace, true);
}

// -- Screen-space reflections: the shading normal (target 2 or 4, unorm) and the
// reflectance of the ambient specular term with the roughness (target 3 or 5; roughness 0
// = no reflections here).

/// Alpha 0: the acceleration structure holds this surface in another shape or not at all, so
/// ray-traced reflections look for it on screen.
float4 reflectionNormal(Shaded r, uint drawIndex) {
    SceneGlobals* g = gPush.globals;
    GpuDraw draw = g.draws[drawIndex];
    GpuMaterial* m = g.materials + materialIndex(draw);
    bool sways = m.windBend > 0.0 || m.windFlutter > 0.0;
    bool unknown = m.displacementTexture != NO_TEXTURE || draw.strandRootWidth > 0.0 || (sways && g.gi.vegetation == 0);
    return float4(r.normal * 0.5 + 0.5, unknown ? 0.0 : 1.0);
}

float4 reflectionWeight(Shaded r) {
    return float4(r.reflectance, r.roughness);
}

struct ReflectionOutput {
    float4 color : SV_Target0;
    float2 velocity : SV_Target1;
    float4 normal : SV_Target2;
    float4 weight : SV_Target3;
};

ReflectionOutput reflectionOutput(MeshVaryings i, bool frontFace, bool masked) {
    Shaded r = shadeSurface(i, frontFace, masked, false);
    ReflectionOutput o;
    o.color = r.color;
    o.velocity = velocityOf(i);
    o.normal = reflectionNormal(r, i.drawIndex);
    o.weight = reflectionWeight(r);
    return o;
}

[shader("fragment")]
ReflectionOutput psOpaqueReflections(MeshVaryings i, bool frontFace: SV_IsFrontFace) {
    return reflectionOutput(i, frontFace, false);
}

[shader("fragment")]
ReflectionOutput psMaskedReflections(MeshVaryings i, bool frontFace: SV_IsFrontFace) {
    return reflectionOutput(i, frontFace, true);
}

struct SubsurfaceReflectionOutput {
    float4 color : SV_Target0;
    float2 velocity : SV_Target1;
    float4 scatter : SV_Target2;
    float draw : SV_Target3;
    float4 normal : SV_Target4;
    float4 weight : SV_Target5;
};

SubsurfaceReflectionOutput subsurfaceReflectionOutput(MeshVaryings i, bool frontFace, bool masked) {
    SceneGlobals* g = gPush.globals;
    Shaded r = shadeSurface(i, frontFace, masked, true);
    bool scatters = (g.materials[materialIndex(g.draws[i.drawIndex])].flags & MATERIAL_SUBSURFACE) != 0;
    SubsurfaceReflectionOutput o;
    o.color = r.color;
    o.velocity = velocityOf(i);
    o.scatter = float4(r.subsurface, 0.0);
    o.draw = scatters ? float(i.drawIndex + 1) : 0.0;
    o.normal = reflectionNormal(r, i.drawIndex);
    o.weight = reflectionWeight(r);
    return o;
}

[shader("fragment")]
SubsurfaceReflectionOutput psOpaqueSubsurfaceReflections(MeshVaryings i, bool frontFace: SV_IsFrontFace) {
    return subsurfaceReflectionOutput(i, frontFace, false);
}

[shader("fragment")]
SubsurfaceReflectionOutput psMaskedSubsurfaceReflections(MeshVaryings i, bool frontFace: SV_IsFrontFace) {
    return subsurfaceReflectionOutput(i, frontFace, true);
}
