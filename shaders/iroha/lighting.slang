// Scene lighting: punctual light attenuation, light clusters (Forward+), shadow lookups
// and the procedural sky. Used by passes/mesh.slang, passes/clusters.slang,
// passes/sky.slang and passes/fog.slang.
module lighting;

import iroha.common;
import iroha.bindless;
import iroha.scene;
import iroha.cloud_shadows;
import iroha.pbr;
import iroha.caustics;
import iroha.gi;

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
    float4 clip = shadowClip(s, worldPos);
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

/// Depth stored in a point light's cube map for `d` (light to point): a + b / m, m being
/// the distance along the major axis (the cube face's view axis).
float cubeShadowDepth(GpuShadow s, float3 d) {
    float3 a = abs(d);
    float m = max(a.x, max(a.y, a.z));
    return s.viewProj[0][0] + s.viewProj[1][0] / max(m, 1e-6);
}

/// Point-light shadow from its cube map: 1 = lit. The same 3x3 tent filter as
/// sampleShadow, with the offsets in the plane facing the light; seamless cube filtering
/// handles the face edges.
public float pointShadow(SceneGlobals* g, GpuLight light, float3 worldPos, float3 normal, float3 L) {
    GpuShadow s = g.shadows[light.shadow];
    float distance = length(light.position - worldPos);
    float NoL = saturate(dot(normal, L));
    float3 p = worldPos + normal * (s.texelScale * distance * g.shadowParams.x * (1.5 - NoL));
    float3 d = p - light.position;
    float reference = cubeShadowDepth(s, d);
    if (reference <= 0.0) return 1.0; // beyond the far plane (the light's range)
    reference = min(reference, 1.0);
    float3 dir = d / max(max(abs(d.x), max(abs(d.y), abs(d.z))), 1e-6); // on the unit cube
    float3 t = normalize(cross(abs(dir.y) < 0.99 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0), dir));
    float3 b = cross(dir, t);
    float step = s.texelScale * g.shadowParams.y; // a texel at unit distance along the axis
    float sum = 0.0;
    float weight = 0.0;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            float w = (2.0 - abs(float(x))) * (2.0 - abs(float(y)));
            float3 o = dir + (t * float(x) + b * float(y)) * step;
            sum += w * sampleDepthCubeCompare(s.texture, g.shadowSampler, o, reference);
            weight += w;
        }
    }
    return sum / weight;
}

/// Shadow of a point or spot light at a surface (light.shadow must be valid).
public float localLightShadow(SceneGlobals* g, GpuLight light, float3 worldPos, float3 normal, float3 L) {
    return light.type == LIGHT_POINT ? pointShadow(g, light, worldPos, normal, L)
                                     : spotShadow(g, light, worldPos, normal, L);
}

/// One bilinear comparison (no filter, no bias): shadows in participating media, where
/// the many samples along a ray do the filtering. 1 = lit.
public float shadowVisibility(SceneGlobals* g, GpuShadow s, float3 worldPos) {
    float4 clip = shadowClip(s, worldPos);
    float3 p = clip.xyz / clip.w;
    float2 uv = p.xy * 0.5 + 0.5;
    if (clip.w <= 0.0 || any(uv < 0.0) || any(uv > 1.0) || p.z < 0.0) return 1.0;
    return sampleDepthCompare(s.texture, g.shadowSampler, uv, min(p.z, 1.0));
}

/// Point-light (cube) visibility of a point in the air (see shadowVisibility).
public float cubeShadowVisibility(SceneGlobals* g, GpuShadow s, float3 lightPos, float3 worldPos) {
    float3 d = worldPos - lightPos;
    float reference = cubeShadowDepth(s, d);
    if (reference <= 0.0) return 1.0;
    return sampleDepthCubeCompare(s.texture, g.shadowSampler, d, min(reference, 1.0));
}

/// Visibility of a point in the air from a shadowed point or spot light.
public float localLightShadowVolume(SceneGlobals* g, GpuLight light, float3 worldPos) {
    GpuShadow s = g.shadows[light.shadow];
    return s.kind == SHADOW_CUBE ? cubeShadowVisibility(g, s, light.position, worldPos)
                                 : shadowVisibility(g, s, worldPos);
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

// -- Thickness from shadow maps --------------------------------------------------------
// How far light travels from the first surface a shadow map saw to a point: the
// thickness of the object it crosses to reach the point's far side (plus any gap and
// other casters on the way). -1 = the map does not cover the point. Raw depth, nearest
// texel: the shadow passes' depth bias shortens it slightly.

/// A sun cascade (orthographic: depth is linear along the light).
public float orthoShadowThickness(GpuShadow s, float3 worldPos, float3 L) {
    float4 c = shadowClip(s, worldPos);
    float2 uv = c.xy * 0.5 + 0.5;
    if (any(uv < 0.0) || any(uv > 1.0) || c.z < 0.0) return -1.0;
    float occluder = gDepthTextures2D[NonUniformResourceIndex(s.texture)].SampleLevel(gSamplers[SAMPLER_NEAREST_CLAMP], uv, 0.0);
    float perMeter = shadowClip(s, worldPos + L).z - c.z; // reverse-Z: grows toward the light
    return max(occluder - c.z, 0.0) / max(perMeter, 1e-8);
}

/// A spot light's map (perspective: reverse-Z depth = A + B / w along a ray from the light).
public float perspectiveShadowThickness(GpuShadow s, float3 worldPos, float3 lightPos) {
    float4 c = shadowClip(s, worldPos);
    if (c.w <= 1e-6) return -1.0;
    float3 p = c.xyz / c.w;
    float2 uv = p.xy * 0.5 + 0.5;
    if (any(uv < 0.0) || any(uv > 1.0) || p.z < 0.0) return -1.0;
    float occluder = gDepthTextures2D[NonUniformResourceIndex(s.texture)].SampleLevel(gSamplers[SAMPLER_NEAREST_CLAMP], uv, 0.0);
    if (occluder <= 0.0) return 0.0; // nothing drawn there
    // A and B from a second point on the same ray, halfway to the light.
    float4 h = shadowClip(s, lerp(lightPos, worldPos, 0.5));
    float b = (p.z - h.z / h.w) / (1.0 / c.w - 1.0 / h.w);
    float a = p.z - b / c.w;
    float wOccluder = b / max(occluder - a, 1e-8);
    return distance(worldPos, lightPos) * saturate(1.0 - wOccluder / c.w);
}

/// A point light's cube map (depth a + b / m, m along the face's axis).
public float cubeShadowThickness(GpuShadow s, float3 worldPos, float3 lightPos) {
    float3 d = worldPos - lightPos;
    float3 ad = abs(d);
    float m = max(ad.x, max(ad.y, ad.z));
    float occluder = gDepthTexturesCube[NonUniformResourceIndex(s.texture)].SampleLevel(gSamplers[SAMPLER_NEAREST_CLAMP], d, 0.0);
    if (occluder <= 0.0) return 0.0;
    float mOccluder = s.viewProj[1][0] / max(occluder - s.viewProj[0][0], 1e-8);
    return length(d) * saturate(1.0 - mOccluder / max(m, 1e-6));
}

// -- Direct lighting ------------------------------------------------------------------

/// Light from behind a diffusely transmitting surface (radiance `lightColor` before
/// what it crosses), arriving from L. Thin-walled surfaces let it through where the
/// shadow map sees past them: `farShadow` is the light's shadow looked up with the
/// normal offset toward the light. Thick ones dim it by the distance the light travels
/// inside, measured in the shadow map (`thickness`, -1 = unknown).
float3 transmittedLight(SurfaceData s, float3 L, float3 lightColor, float farShadow, float thickness, bool thin) {
    float3 through;
    if (thin) {
        through = float3(farShadow) * s.backTransmittance;
    } else {
        through = thickness >= 0.0 ? burleyTransmittance(s.scatterRadius, thickness) : s.backTransmittance;
    }
    return evaluateTransmittedLight(s, L, lightColor * through);
}

/// Every light reaching the surface: directional lights, then the point and spot lights
/// of the fragment's cluster. `thin`: thin-walled diffuse transmission (else thick).
/// The light from behind a transmitting surface is added on top of the usual (front)
/// lighting, which is zero for it; no branch skips the front lighting, since llvmpipe
/// mishandles the loads in the shadow and caustic lookups when lanes diverge there.
public Lighting evaluateLights(SceneGlobals* g, SurfaceData s, float3 worldPos, float3 geometricNormal, float3 V,
                               float2 pixel, float viewDepth, bool thin = true) {
    Lighting result = lighting(float3(0.0), float3(0.0));
    bool transmits = s.diffuseTransmission > 0.0;
    // Lamps behind such a surface add nothing: no shadow map needs to be filtered for them.
    // (Hair, the clear coat with its own normal and diffuse transmission take light from there.)
    bool frontOnly = !transmits && !s.hair && !hasClearcoat(s);
    for (uint i = 0; i < g.directionalCount; ++i) {
        GpuLight light = g.lights[i];
        float3 L = -light.direction;
        bool shadowed = int(i) == g.sunShadowLight;
        float clouds = cloudShadow(g, i, worldPos);
        float shadow = (shadowed ? sunShadow(g, worldPos, geometricNormal, L, viewDepth) : 1.0) * clouds;
        // Behind water and glass, the caustics carry this light (focused, tinted).
        float3 visibility = int(i) == g.causticLight ? causticSurfaceLight(g, worldPos, geometricNormal, shadow)
                                                     : float3(shadow);
        if (any(visibility > 0.0)) {
            Lighting l = evaluateLight(s, V, L, light.color);
            result.diffuse += l.diffuse * visibility;
            result.specular += l.specular * visibility;
            result.sheen += l.sheen * visibility;
            result.clearcoat += l.clearcoat * visibility;
        }
        if (transmits) {
            // Lit from behind (zero otherwise).
            float far = 1.0;
            float thickness = -1.0;
            if (shadowed && dot(geometricNormal, L) < 0.0) {
                if (thin) {
                    far = sunShadow(g, worldPos, -geometricNormal, L, viewDepth);
                } else if (g.cascadeCount > 0) {
                    // Clamped; the last cascade reports -1 for points it does not cover.
                    uint c = min(cascadeIndex(g, viewDepth), g.cascadeCount - 1);
                    thickness = orthoShadowThickness(g.shadows[c], worldPos, L);
                }
            }
            result.transmitted += transmittedLight(s, L, light.color * clouds, far, thickness, thin);
        }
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
        if (attenuation <= 0.0 || (frontOnly && dot(s.normal, L) <= 0.0)) continue;
        float3 radiance = light.color * attenuation;
        float shadow = light.shadow >= 0 ? localLightShadow(g, light, worldPos, geometricNormal, L) : 1.0;
        Lighting l = evaluateLight(s, V, L, radiance * shadow);
        result.diffuse += l.diffuse;
        result.specular += l.specular;
        result.sheen += l.sheen;
        result.clearcoat += l.clearcoat;
        if (transmits) {
            float far = 1.0;
            float thickness = -1.0;
            if (light.shadow >= 0 && dot(geometricNormal, L) < 0.0) {
                if (thin) {
                    far = localLightShadow(g, light, worldPos, -geometricNormal, L);
                } else {
                    GpuShadow sm = g.shadows[light.shadow];
                    thickness = sm.kind == SHADOW_CUBE ? cubeShadowThickness(sm, worldPos, light.position)
                                                       : perspectiveShadowThickness(sm, worldPos, light.position);
                }
            }
            result.transmitted += transmittedLight(s, L, radiance, far, thickness, thin);
        }
    }
    return result;
}

// -- Sky ------------------------------------------------------------------------------

/// Radiance of the sky in direction `dir` without the sun, the moon and the clouds (procedural
/// gradient, or an equirectangular texture read at level `lod`).
public float3 skyClear(SceneGlobals* g, float3 dir, float lod = 0.0) {
    if (g.skyMode == SKY_TEXTURE && g.skyTexture != NO_TEXTURE) {
        float2 uv = float2(atan2(dir.x, -dir.z) * (0.5 * INV_PI) + 0.5, acos(clamp(dir.y, -1.0, 1.0)) * INV_PI);
        return sampleTexture2DLevel(textureIndex(g.skyTexture), samplerIndex(g.skyTexture), uv, lod).rgb *
               g.skyZenith.w;
    }
    float h = dir.y;
    if (h >= 0.0) return lerp(g.skyHorizon.rgb, g.skyZenith.rgb, pow(saturate(h), 0.45));
    return lerp(g.skyHorizon.rgb, g.skyGround.rgb, saturate(-h * 6.0));
}

/// The same behind the clouds: they are not in it, but the ground below is as bright as they let it be.
public float3 skyBackground(SceneGlobals* g, float3 dir, float lod = 0.0) {
    float3 sky = skyClear(g, dir, lod);
    if (dir.y < 0.0 && uint64_t(g.clouds) != 0) sky *= lerp(1.0, g.clouds.state.ground, saturate(-dir.y * 6.0));
    return sky;
}

/// The disk of the moon at `d`, from its middle (x right, y up, 1 = the edge): its brightness over that
/// of an even disk of the same light, with dark seas or a texture, lit by the sun from `toSun`.
float3 moonSurface(SceneGlobals* g, float2 d, float3 right, float3 up, float3 toMoon) {
    float r2 = dot(d, d);
    float3 n = right * d.x + up * d.y - toMoon * sqrt(max(1.0 - r2, 0.0));
    float lit = 1.0;
    float share = 1.0;
    if (g.sunDisk.w > 0.0) {
        // Dust scatters light back where it came from: the lit side is nearly even, to its edge.
        lit = smoothstep(0.0, 0.3, dot(n, g.sunDisk.xyz));
        share = max(0.5 - 0.5 * dot(toMoon, g.sunDisk.xyz), 0.04);
    }
    float3 albedo;
    if (g.moonTexture != NO_TEXTURE) {
        albedo = sampleTexture2DLevel(textureIndex(g.moonTexture), samplerIndex(g.moonTexture), float2(d.x, -d.y) * 0.5 + 0.5, 0.0).rgb;
    } else {
        // Seas: a few blots where the eye expects them.
        const float4 seas[6] = {float4(-0.35, 0.45, 0.33, 0.9), float4(0.17, 0.42, 0.22, 0.8), float4(0.38, 0.15, 0.25, 0.85),
                                float4(-0.6, 0.05, 0.32, 0.7), float4(-0.2, -0.3, 0.25, 0.6), float4(0.62, 0.38, 0.12, 0.8)};
        float dark = 0.0;
        for (uint i = 0; i < 6; ++i) dark = max(dark, seas[i].w * (1.0 - smoothstep(0.55, 1.15, length(d - seas[i].xy) / seas[i].z)));
        albedo = float3(1.15 - 0.5 * dark);
    }
    float edge = 1.0 - smoothstep(0.9, 1.0, r2);
    return albedo * ((lit / share + g.moonDiskColor.a) * edge);
}

/// Radiance of the sky in direction `dir`: the background, the sun and the moon with their glow.
public float3 skyRadiance(SceneGlobals* g, float3 dir) {
    float3 color = skyBackground(g, dir);
    if (g.moonDisk.w <= 1.0) {
        float3 toMoon = g.moonDisk.xyz;
        float cosAngle = dot(dir, toMoon);
        if (cosAngle > g.moonDisk.w) {
            float3 right = normalize(cross(toMoon, abs(toMoon.y) < 0.999 ? float3(0.0, 1.0, 0.0) : float3(0.0, 0.0, 1.0)));
            float3 up = cross(right, toMoon);
            float radius = sqrt(max(1.0 - g.moonDisk.w * g.moonDisk.w, 1e-12));
            float2 d = float2(dot(dir, right), dot(dir, up)) / radius;
            float3 even = g.moonDiskColor.rgb / (TWO_PI * max(1.0 - g.moonDisk.w, 1e-6));
            color += min(even * moonSurface(g, d, right, up, toMoon), 30000.0);
        }
        color += g.moonDiskColor.rgb * 0.08 * pow(saturate(cosAngle), 256.0);
    }
    if (g.sunDisk.w > 0.0) {
        float cosAngle = dot(dir, g.sunDisk.xyz);
        float diskCos = g.skyHorizon.w; // cos(sun angular radius)
        // The disk's radiance gives the sun's illuminance over its solid angle (thousands
        // of times scene white, so bloom, lens flare and spikes see a real highlight);
        // clamped below the FP16 limit.
        if (cosAngle > diskCos) color += min(g.sunDiskColor.rgb / (TWO_PI * max(1.0 - diskCos, 1e-6)), 30000.0);
        color += g.sunDiskColor.rgb * 0.08 * pow(saturate(cosAngle), 256.0); // glow
    }
    return color;
}

// -- Ambient light --------------------------------------------------------------------

/// Irradiance / pi from 9 L2 SH coefficients, facing `n` (unscaled).
public float3 shIrradiance(float4* c, float3 n) {
    float3 e = c[0].rgb * 0.2820948;
    e += c[1].rgb * (0.4886025 * n.y) + c[2].rgb * (0.4886025 * n.z) + c[3].rgb * (0.4886025 * n.x);
    e += c[4].rgb * (1.0925484 * n.x * n.y) + c[5].rgb * (1.0925484 * n.y * n.z);
    e += c[6].rgb * (0.3153916 * (3.0 * n.z * n.z - 1.0)) + c[7].rgb * (1.0925484 * n.x * n.z);
    e += c[8].rgb * (0.5462742 * (n.x * n.x - n.y * n.y));
    return max(e, float3(0.0));
}

/// Irradiance / pi of the environment arriving at a surface facing `n` (pre-exposed):
/// the diffuse light of a white Lambertian surface.
public float3 environmentIrradiance(SceneGlobals* g, float3 n) {
    return shIrradiance(g.environmentSH, n) * g.environment.x;
}

// -- Reflection probes ----------------------------------------------------------------

/// `worldPos` in the probe's unit volume.
public float3 probeLocal(GpuProbe p, float3 worldPos) {
    float4 w = float4(worldPos, 1.0);
    return float3(dot(p.worldToLocal[0], w), dot(p.worldToLocal[1], w), dot(p.worldToLocal[2], w));
}

/// The probe's weight at a point (unit-volume position `local`): 1 inside the volume,
/// falling to 0 over the blend distance outside it.
public float probeWeight(GpuProbe p, float3 local) {
    float inside;
    if ((p.flags & PROBE_SPHERE) != 0) {
        inside = (1.0 - length(local)) * min(p.extent.x, min(p.extent.y, p.extent.z));
    } else {
        float3 d = (1.0 - abs(local)) * p.extent.xyz;
        inside = min(d.x, min(d.y, d.z));
    }
    return p.extent.w > 0.0 ? saturate(1.0 + inside / p.extent.w) : (inside >= 0.0 ? 1.0 : 0.0);
}

/// The direction to look up in the probe's cube for a ray from `worldPos` along `R`: with
/// parallax correction, toward where the ray leaves the volume as seen from the capture
/// point (the volume stands in for the surroundings), else R.
public float3 probeDirection(GpuProbe p, float3 local, float3 worldPos, float3 R) {
    if ((p.flags & PROBE_PARALLAX) == 0) return R;
    float3 d = float3(dot(p.worldToLocal[0].xyz, R), dot(p.worldToLocal[1].xyz, R), dot(p.worldToLocal[2].xyz, R));
    float t;
    if ((p.flags & PROBE_SPHERE) != 0) {
        // The far root of |local + t d| = 1.
        float a = max(dot(d, d), 1e-12);
        float b = dot(local, d);
        float c = dot(local, local) - 1.0;
        t = (-b + sqrt(max(b * b - a * c, 0.0))) / a;
    } else {
        float3 safe = select(abs(d) < 1e-6, float3(1e-6), d);
        float3 inv = 1.0 / safe;
        float3 far = max((1.0 - local) * inv, (-1.0 - local) * inv);
        t = min(far.x, min(far.y, far.z));
    }
    return worldPos + max(t, 0.0) * R - p.capture.xyz;
}

/// Direction from a world position toward the camera.
public float3 towardCamera(SceneGlobals* g, float3 worldPos) {
    if ((g.flags & SCENE_ORTHOGRAPHIC) != 0) return normalize(g.view[2].xyz);
    float3 d = g.cameraPosition.xyz - worldPos;
    return d * rsqrt(max(dot(d, d), 1e-12));
}

/// The sky's prefiltered radiance `sky` along R as it reaches a surface among the scene's
/// geometry (ray-traced global illumination): dimmed by how much of the sky the probe grids
/// see that way (`l`, their light around R), plus the light that geometry sends instead
/// (without detail: screen-space reflections and reflection probes have that).
float3 occludedSky(SceneGlobals* g, GiLight l, float3 R, float3 sky) {
    if (l.weight <= 0.0) return sky;
    float seen = l.sky / l.weight;
    float3 bounced = max(l.irradiance / l.weight - environmentIrradiance(g, R) * seen, float3(0.0)) * g.gi.intensity;
    return lerp(sky, sky * seen + bounced, l.weight);
}

/// Whether the sky's reflections need the probe grids' light around the reflected direction.
bool skyIsOccluded(SceneGlobals* g) { return giEnabled(g) && g.gi.specularOcclusion != 0; }

/// The probe grids' light on a surface facing `N` from the hemisphere around `dir`: from
/// `field` where there is one (giScreenField).
public GiLight gridLight(SceneGlobals* g, GiField field, float3 worldPos, float3 N, float3 dir) {
    if (field.weight >= 0.0) return giFieldLight(field, dir);
    return giSample(g.gi, worldPos, N, towardCamera(g, worldPos), dir);
}

/// ambientRadiance with the probe grids' light around R at hand (`l`, used if `occluded`).
float3 ambientRadianceWith(SceneGlobals* g, float3 worldPos, float3 R, float roughness, bool probes, bool occluded, GiLight l) {
    float3 sum = float3(0.0);
    float remaining = 1.0;
    if (probes) {
        for (uint i = 0; i < g.probeCount; ++i) {
            GpuProbe p = g.probes[i];
            float3 local = probeLocal(p, worldPos);
            float w = probeWeight(p, local) * remaining;
            if (w <= 0.0) continue;
            float3 dir = probeDirection(p, local, worldPos, R);
            sum += sampleTextureCubeLevel(p.cube, SAMPLER_LINEAR_CLAMP, dir, roughness * p.lodScale).rgb * (p.capture.w * w);
            remaining -= w;
            if (remaining <= 1e-3) break;
        }
    }
    if (remaining > 1e-3) {
        float3 sky = gTexturesCube[g.environmentCube].SampleLevel(gSamplers[SAMPLER_LINEAR_CLAMP], R,
                                                                  roughness * g.environment.y).rgb * g.environment.x;
        if (occluded) sky = occludedSky(g, l, R, sky);
        sum += sky * remaining;
    }
    return sum;
}

/// Prefiltered radiance arriving at `worldPos`, on a surface facing `N`, along R at a
/// perceptual roughness (pre-exposed): the local reflection probes around the point, each
/// taking its weight of what the ones before it left, then the environment for the rest,
/// as far as the global illumination's probe grids see it (occludedSky). `probes` false:
/// the environment alone, unoccluded. `field`: the grids' light there, if known.
public float3 ambientRadiance(SceneGlobals* g, float3 worldPos, float3 N, float3 R, float roughness, bool probes = true,
                              GiField field = giNoField()) {
    bool occluded = probes && skyIsOccluded(g);
    GiLight l;
    l.irradiance = float3(0.0);
    l.sky = 0.0;
    l.weight = 0.0;
    if (occluded) l = gridLight(g, field, worldPos, N, R);
    return ambientRadianceWith(g, worldPos, R, roughness, probes, occluded, l);
}

/// ambientIrradiance with the probe grids' light around `n` at hand (`l`, weight 0 = none).
float3 ambientIrradianceWith(SceneGlobals* g, float3 worldPos, float3 n, bool probes, GiLight l) {
    float3 sum = l.irradiance * g.gi.intensity;
    float remaining = 1.0 - l.weight;
    if (remaining <= 1e-3) return sum;
    if (probes) {
        for (uint i = 0; i < g.probeCount; ++i) {
            GpuProbe p = g.probes[i];
            float w = probeWeight(p, probeLocal(p, worldPos)) * remaining;
            if (w <= 0.0) continue;
            sum += shIrradiance(g.probeSH + p.sh * 9, n) * (p.capture.w * w);
            remaining -= w;
            if (remaining <= 1e-3) break;
        }
    }
    if (remaining > 1e-3) sum += environmentIrradiance(g, n) * remaining;
    return sum;
}

/// Irradiance / pi at `worldPos` facing `n` (pre-exposed): the ray-traced global
/// illumination where its probe grids reach, then blended like ambientRadiance.
public float3 ambientIrradiance(SceneGlobals* g, float3 worldPos, float3 n, bool probes = true,
                                GiField field = giNoField()) {
    GiLight l;
    l.irradiance = float3(0.0);
    l.sky = 0.0;
    l.weight = 0.0;
    if (probes && giEnabled(g)) l = gridLight(g, field, worldPos, n, n);
    return ambientIrradianceWith(g, worldPos, n, probes, l);
}

/// Light reflected toward V from the ambient light: image-based (the SH irradiance and
/// GGX-prefiltered cubes of the reflection probes around `worldPos` and of the sky, with
/// the split-sum BRDF) or hemispheric.
/// With ray-traced global illumination, its probe grids give the irradiance and dim the sky.
/// `skyOnly`: reflections that point below the horizon are mirrored up (a water surface,
/// whose downward reflections meet more water, which reflects the sky), and the probes
/// are not used. `field`: the probe grids' light at the point, if known (giScreenField).
public Lighting evaluateAmbientLight(SceneGlobals* g, SurfaceData s, float3 worldPos, float3 V, bool skyOnly = false,
                                     GiField field = giNoField()) {
    if (g.ambientMode != AMBIENT_ENVIRONMENT)
        return evaluateAmbient(s, V, g.ambientSky.rgb, skyOnly ? g.ambientSky.rgb : g.ambientGround.rgb);
    bool probes = !skyOnly && (g.probeCount > 0 || giEnabled(g));
    if (s.hair) return evaluateHairAmbient(s, V, ambientIrradiance(g, worldPos, hairNormal(s, V), probes, field));
    float3 N = s.normal;
    float NoV = max(dot(N, V), 1e-4);
    float a = s.roughness * s.roughness;
    // Rough lobes lean toward the normal (Lagarde and de Rousiers 2014); anisotropic ones
    // reflect about a normal bent across their direction.
    float3 R = normalize(lerp(reflectionVector(s, V), N, a * a));
    if (skyOnly) R.y = abs(R.y);
    float3 f0 = lerp(float3(s.f0), s.albedo, s.metallic);
    float2 ab = sampleTexture2DLevel(g.brdfLut, SAMPLER_LINEAR_CLAMP, float2(NoV, s.roughness), 0.0).rg;
    float3 specularAlbedo = f0 * ab.x + ab.y;
    // The probe grids' light around the normal and the reflected direction in one lookup.
    bool occluded = probes && skyIsOccluded(g);
    GiPair grids;
    grids.first.irradiance = float3(0.0);
    grids.first.sky = 0.0;
    grids.first.weight = 0.0;
    grids.second = grids.first;
    GiLight behind = grids.first;
    // Leaves and blades take the light behind them from the same probes, which do not see
    // them (GlobalIlluminationSettings::vegetation); a curtain's far side needs its own.
    bool back = s.foliage && s.diffuseTransmission > 0.0;
    if (probes && giEnabled(g) && field.weight >= 0.0) {
        grids.first = giFieldLight(field, N);
        if (occluded) grids.second = giFieldLight(field, R);
        if (back) behind = giFieldLight(field, -N);
    } else if (back && probes && giEnabled(g)) {
        // Their second direction is the far side; how much sky a blade's faint reflection
        // sees is taken from the normal's hemisphere.
        GiPair sides = giSamplePair(g.gi, worldPos, N, towardCamera(g, worldPos), N, -N);
        grids.first = sides.first;
        grids.second = sides.first;
        behind = sides.second;
    } else if (occluded) grids = giSamplePair(g.gi, worldPos, N, towardCamera(g, worldPos), N, R);
    else if (probes && giEnabled(g)) grids.first = giSample(g.gi, worldPos, N, towardCamera(g, worldPos), N);
    float3 prefiltered = ambientRadianceWith(g, worldPos, R, s.roughness, probes, occluded, grids.second);
    float3 specular = prefiltered * specularAlbedo;
    // The diffuse lobe gets what the specular lobe does not reflect.
    float3 diffuse = ambientIrradianceWith(g, worldPos, N, probes, grids.first) * s.albedo * diffuseWeight(s) *
                     (1.0 - s.diffuseTransmission) * (1.0 - specularAlbedo);
    float3 transmitted = float3(0.0);
    if (s.diffuseTransmission > 0.0) {
        // Diffuse transmission: the environment behind the surface, through it.
        float3 light = back ? ambientIrradianceWith(g, worldPos, -N, probes, behind)
                            : ambientIrradiance(g, worldPos, -N, probes, field);
        transmitted = light * s.diffuseTransmissionColor * s.backTransmittance *
                      diffuseWeight(s) * s.diffuseTransmission * (1.0 - specularAlbedo);
    }
    // Specular occlusion from ambient occlusion (Lagarde and de Rousiers 2014).
    float ao = s.occlusion;
    float specularAO = saturate(pow(NoV + ao, exp2(-16.0 * a - 1.0)) - 1.0 + ao);
    Lighting l = lighting(diffuse * ao, specular * specularAO, transmitted * ao);
    l.reflectance = specularAlbedo * specularAO;
    if (hasSheen(s)) {
        // The sheen lobe from the prefiltered environment at the sheen's roughness (as
        // Filament does) times its directional albedo; the base keeps the rest.
        float sa = s.sheenRoughness * s.sheenRoughness;
        float3 Rs = normalize(lerp(reflect(-V, N), N, sa * sa));
        if (skyOnly) Rs.y = abs(Rs.y);
        float3 sheenLight = ambientRadiance(g, worldPos, N, Rs, s.sheenRoughness, probes, field);
        float keep = 1.0 - max3(s.sheenColor) * s.sheenAlbedoV;
        l.diffuse *= keep;
        l.specular *= keep;
        l.transmitted *= keep;
        l.reflectance *= keep;
        l.sheen = sheenLight * s.sheenColor * s.sheenAlbedoV * ao;
    }
    if (hasClearcoat(s)) {
        // The clear coat: its own normal and roughness, a dielectric of ior 1.5. Its lookup
        // matches ambientReflection, so screen-space reflections can swap it out.
        float keep = clearcoatScaling(s);
        l.diffuse *= keep;
        l.specular *= keep;
        l.transmitted *= keep;
        l.reflectance *= keep;
        l.sheen *= keep;
        float3 Nc = s.clearcoatNormal;
        float NcV = max(dot(Nc, V), 1e-4);
        float ca = s.clearcoatRoughness * s.clearcoatRoughness;
        float3 Rc = normalize(lerp(reflect(-V, Nc), Nc, ca * ca));
        if (skyOnly) Rc.y = abs(Rc.y);
        float2 abc = sampleTexture2DLevel(g.brdfLut, SAMPLER_LINEAR_CLAMP, float2(NcV, s.clearcoatRoughness), 0.0).rg;
        float coatAO = saturate(pow(NcV + ao, exp2(-16.0 * ca - 1.0)) - 1.0 + ao);
        float3 coatReflectance = float3(s.clearcoat * (kClearcoatF0 * abc.x + abc.y) * coatAO);
        l.clearcoat = ambientRadiance(g, worldPos, Nc, Rc, s.clearcoatRoughness, probes, field) * coatReflectance;
        l.clearcoatReflectance = coatReflectance;
    }
    return l;
}

/// The ambient radiance that the ambient light's specular term reflects toward V off an
/// isotropic surface at `worldPos` (normal N, perceptual roughness): `Lighting.reflectance`
/// times this is that term (and `Lighting.clearcoatReflectance` times this, with the
/// coat's normal and roughness, the clear coat's). Must match evaluateAmbientLight and evaluateAmbient, which
/// screen-space reflections rely on to swap it for what they see (and to fall back to it,
/// the probes included, where they miss).
public float3 ambientReflection(SceneGlobals* g, float3 worldPos, float3 N, float3 V, float roughness,
                                GiField field = giNoField()) {
    if (g.ambientMode != AMBIENT_ENVIRONMENT) {
        float3 R = reflect(-V, N);
        float3 irradiance = lerp(g.ambientGround.rgb, g.ambientSky.rgb, N.y * 0.5 + 0.5);
        return lerp(lerp(g.ambientGround.rgb, g.ambientSky.rgb, R.y * 0.5 + 0.5), irradiance, roughness * roughness);
    }
    float a = roughness * roughness;
    float3 R = normalize(lerp(reflect(-V, N), N, a * a));
    return ambientRadiance(g, worldPos, N, R, roughness, g.probeCount > 0 || giEnabled(g), field);
}
