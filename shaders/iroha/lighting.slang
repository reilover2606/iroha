// Scene lighting: punctual light attenuation, light clusters (Forward+), shadow lookups
// and the procedural sky. Used by passes/mesh.slang, passes/clusters.slang,
// passes/sky.slang and passes/fog.slang.
module lighting;

import iroha.common;
import iroha.bindless;
import iroha.scene;
import iroha.pbr;
import iroha.caustics;

// -- Attenuation ----------------------------------------------------------------------

/// Inverse-square falloff with a smooth window that reaches 0 at `range` (glTF
/// KHR_lights_punctual recommendation).
public float distanceAttenuation(float distanceSq, float range) {
    float f = distanceSq / (range * range);
    float window = saturate(1.0 - f * f);
    return window * window / max(distanceSq, 1e-4);
}

/// glTF spot cone falloff. `L` points from the surface to the light.
public float spotAttenuation(GpuLight light, float3 L) {
    float a = saturate(dot(light.direction, -L) * light.spotScale + light.spotOffset);
    return a * a;
}

/// Sphere that bounds the light's influence (xyz center, w radius).
public float4 lightBounds(GpuLight light) {
    if (light.type != LIGHT_SPOT) return float4(light.position, light.range);
    // Bounding sphere of a cone of slant length `range` (Wronski, "Cull that cone!").
    float cosA = saturate(-light.spotOffset / max(light.spotScale, 1e-6)); // cos(outer angle)
    if (cosA < 0.70710678) {
        float sinA = sqrt(1.0 - cosA * cosA);
        return float4(light.position + light.direction * (light.range * cosA), light.range * sinA);
    }
    float r = light.range / (2.0 * cosA);
    return float4(light.position + light.direction * r, r);
}

// -- Clusters -------------------------------------------------------------------------

/// Depth slice of a view-space depth (distance along the view direction).
public uint clusterSlice(SceneGlobals* g, float viewDepth) {
    float s = log(max(viewDepth, g.clusterParams.x)) * g.clusterParams.z + g.clusterParams.w;
    return min(uint(max(s, 0.0)), CLUSTER_Z - 1);
}

/// View depth where slice `z` begins.
public float sliceDepth(SceneGlobals* g, uint z) {
    return exp((float(z) - g.clusterParams.w) / g.clusterParams.z);
}

public uint clusterIndex(SceneGlobals* g, float2 pixel, float viewDepth) {
    uint x = min(uint(pixel.x * g.viewport.z * float(CLUSTER_X)), CLUSTER_X - 1);
    uint y = min(uint(pixel.y * g.viewport.w * float(CLUSTER_Y)), CLUSTER_Y - 1);
    return x + CLUSTER_X * (y + CLUSTER_Y * clusterSlice(g, viewDepth));
}

// -- Shadows --------------------------------------------------------------------------

/// Filtered shadow-map lookup: 1 = lit, 0 = shadowed. Uses a 3x3 grid of bilinear
/// comparisons (a tent filter) scaled by `radius` texels.
public float sampleShadow(SceneGlobals* g, GpuShadow s, float3 worldPos, float radius) {
    float4 clip = mul(s.viewProj, float4(worldPos, 1.0));
    float3 p = clip.xyz / clip.w;
    float2 uv = p.xy * 0.5 + 0.5;
    if (any(uv < 0.0) || any(uv > 1.0) || p.z < 0.0) return 1.0;
    float reference = min(p.z, 1.0); // depth-clamped casters sit at 1 (nearest)

    uint2 size = textureSize2D(s.texture);
    float2 texel = 1.0 / float2(size);
    float sum = 0.0;
    float weight = 0.0;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            float w = (2.0 - abs(float(x))) * (2.0 - abs(float(y)));
            sum += w * sampleDepthCompare(s.texture, g.shadowSampler, uv + float2(x, y) * texel * radius, reference);
            weight += w;
        }
    }
    return sum / weight;
}

/// The cascade covering `viewDepth`, or cascadeCount when it is beyond the last one.
public uint cascadeIndex(SceneGlobals* g, float viewDepth) {
    for (uint c = 0; c < g.cascadeCount; ++c) {
        if (viewDepth < g.cascadeSplits[c]) return c;
    }
    return g.cascadeCount;
}

/// Sun shadow from the cascades. `normal` is the geometric normal, used for the
/// normal-offset bias.
public float sunShadow(SceneGlobals* g, float3 worldPos, float3 normal, float3 L, float viewDepth) {
    uint c = cascadeIndex(g, viewDepth);
    if (c >= g.cascadeCount) return 1.0;
    GpuShadow s = g.shadows[c];
    float NoL = saturate(dot(normal, L));
    float3 p = worldPos + normal * (s.texelScale * g.shadowParams.x * (1.5 - NoL));
    float shadow = sampleShadow(g, s, p, g.shadowParams.y);
    // Fade out over the last part of the last cascade.
    if (c == g.cascadeCount - 1) {
        float end = g.cascadeSplits[c];
        float fadeStart = end * (1.0 - g.shadowParams.z);
        shadow = lerp(shadow, 1.0, saturate((viewDepth - fadeStart) / max(end - fadeStart, 1e-4)));
    }
    return shadow;
}

public float spotShadow(SceneGlobals* g, GpuLight light, float3 worldPos, float3 normal, float3 L) {
    GpuShadow s = g.shadows[light.shadow];
    float distance = length(light.position - worldPos);
    float NoL = saturate(dot(normal, L));
    float3 p = worldPos + normal * (s.texelScale * distance * g.shadowParams.x * (1.5 - NoL));
    return sampleShadow(g, s, p, g.shadowParams.y);
}

/// One bilinear comparison (no filter, no bias): shadows in participating media, where
/// the many samples along a ray do the filtering. 1 = lit.
public float shadowVisibility(SceneGlobals* g, GpuShadow s, float3 worldPos) {
    float4 clip = mul(s.viewProj, float4(worldPos, 1.0));
    float3 p = clip.xyz / clip.w;
    float2 uv = p.xy * 0.5 + 0.5;
    if (clip.w <= 0.0 || any(uv < 0.0) || any(uv > 1.0) || p.z < 0.0) return 1.0;
    return sampleDepthCompare(s.texture, g.shadowSampler, uv, min(p.z, 1.0));
}

/// Sun cascade visibility of a point in the air (see shadowVisibility).
public float sunShadowVolume(SceneGlobals* g, float3 worldPos, float viewDepth) {
    uint c = cascadeIndex(g, viewDepth);
    if (c >= g.cascadeCount) return 1.0;
    float shadow = shadowVisibility(g, g.shadows[c], worldPos);
    if (c == g.cascadeCount - 1) {
        float end = g.cascadeSplits[c];
        float fadeStart = end * (1.0 - g.shadowParams.z);
        shadow = lerp(shadow, 1.0, saturate((viewDepth - fadeStart) / max(end - fadeStart, 1e-4)));
    }
    return shadow;
}

// -- Direct lighting ------------------------------------------------------------------

/// Sum of every light reaching the surface: directional lights, then the point and spot
/// lights of the fragment's cluster.
public float3 evaluateLights(SceneGlobals* g, SurfaceData s, float3 worldPos, float3 geometricNormal, float3 V,
                             float2 pixel, float viewDepth) {
    float3 color = float3(0.0);
    for (uint i = 0; i < g.directionalCount; ++i) {
        GpuLight light = g.lights[i];
        float3 L = -light.direction;
        float shadow = int(i) == g.sunShadowLight ? sunShadow(g, worldPos, geometricNormal, L, viewDepth) : 1.0;
        // Behind water and glass, the caustics carry this light (focused, tinted).
        float3 visibility = int(i) == g.causticLight ? causticSurfaceLight(g, worldPos, geometricNormal, shadow)
                                                     : float3(shadow);
        if (any(visibility > 0.0)) color += evaluateLight(s, V, L, light.color) * visibility;
    }

    uint cluster = clusterIndex(g, pixel, viewDepth);
    uint count = min(g.clusterCounts[cluster], CLUSTER_MAX_LIGHTS);
    for (uint j = 0; j < count; ++j) {
        GpuLight light = g.lights[g.clusterLights[cluster * CLUSTER_MAX_LIGHTS + j]];
        float3 toLight = light.position - worldPos;
        float d2 = dot(toLight, toLight);
        float3 L = toLight * rsqrt(max(d2, 1e-8));
        float attenuation = distanceAttenuation(d2, light.range);
        if (light.type == LIGHT_SPOT) attenuation *= spotAttenuation(light, L);
        if (attenuation <= 0.0) continue;
        if (light.shadow >= 0) attenuation *= spotShadow(g, light, worldPos, geometricNormal, L);
        color += evaluateLight(s, V, L, light.color * attenuation);
    }
    return color;
}

// -- Sky ------------------------------------------------------------------------------

/// Radiance of the sky in direction `dir` (procedural gradient plus sun disk, or an
/// equirectangular texture).
public float3 skyRadiance(SceneGlobals* g, float3 dir) {
    float3 color;
    if (g.skyMode == SKY_TEXTURE && g.skyTexture != NO_TEXTURE) {
        float2 uv = float2(atan2(dir.x, -dir.z) * (0.5 * INV_PI) + 0.5, acos(clamp(dir.y, -1.0, 1.0)) * INV_PI);
        color = sampleTexture2DLevel(textureIndex(g.skyTexture), samplerIndex(g.skyTexture), uv, 0.0).rgb *
                g.skyZenith.w;
    } else {
        float h = dir.y;
        if (h >= 0.0) {
            color = lerp(g.skyHorizon.rgb, g.skyZenith.rgb, pow(saturate(h), 0.45));
        } else {
            color = lerp(g.skyHorizon.rgb, g.skyGround.rgb, saturate(-h * 6.0));
        }
    }
    if (g.sunLight != NO_INDEX) {
        GpuLight sun = g.lights[g.sunLight];
        float cosAngle = dot(dir, -sun.direction);
        float diskCos = g.skyHorizon.w; // cos(sun angular radius)
        if (cosAngle > diskCos) color += sun.color * 25.0;
        color += sun.color * 0.08 * pow(saturate(cosAngle), 256.0); // glow
    }
    return color;
}
