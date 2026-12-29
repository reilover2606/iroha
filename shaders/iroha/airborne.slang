// What flies in the air as many small quads: passes/water_spray.slang and passes/ground_puffs.slang.
module airborne;

import iroha.common;
import iroha.scene;
import iroha.cloud_shadows;
import iroha.lighting;
import iroha.fog;

/// The next random number of a sequence, 0 to 1.
public float next(inout uint s) {
    s = s * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return float((w >> 22u) ^ w) * (1.0 / 4294967296.0);
}

/// Light scattered toward the eye by a white drop or puff at `p`, for all of it that arrives.
public float3 airborneLight(SceneGlobals* g, float3 p, float2 pixel, float viewDepth, float forward) {
    float3 toEye = towardCamera(g, p);
    float3 light = g.ambientMode == AMBIENT_ENVIRONMENT
                       ? 0.5 * (ambientIrradiance(g, p, float3(0.0, 1.0, 0.0)) + ambientIrradiance(g, p, toEye))
                       : 0.65 * g.ambientSky.rgb + 0.35 * g.ambientGround.rgb;
    light *= 0.9;
    for (uint i = 0; i < g.directionalCount; ++i) {
        GpuLight l = g.lights[i];
        float shadow = int(i) == g.sunShadowLight ? sunShadowVolume(g, p, viewDepth) : 1.0;
        shadow *= cloudShadow(g, i, p);
        light += l.color * (shadow * (0.12 + forward * henyeyGreenstein(dot(l.direction, toEye), 0.6)));
    }
    uint cluster = clusterIndex(g, pixel, viewDepth);
    uint count = min(g.clusterCounts[cluster], CLUSTER_MAX_LIGHTS);
    for (uint j = 0; j < count; ++j) {
        GpuLight l = g.lights[g.clusterLights[cluster * CLUSTER_MAX_LIGHTS + j]];
        float3 d = l.position - p;
        float d2 = dot(d, d);
        float3 L = d * rsqrt(max(d2, 1e-8));
        float reach = distanceAttenuation(d2, l.range);
        if (l.type == LIGHT_SPOT) reach *= spotAttenuation(l, L);
        if (reach <= 0.0) continue;
        float shadow = l.shadow >= 0 ? localLightShadowVolume(g, l, p) : 1.0;
        light += l.color * (reach * shadow * (0.12 + forward * henyeyGreenstein(dot(-L, toEye), 0.6)));
    }
    return light;
}
