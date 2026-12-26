// The light of the sun (or the moon) that gets through the clouds to a point (iroha::CloudSettings),
// from a map that CloudRenderer keeps up to date (csShadow in passes/clouds.slang). For everything
// that a directional light shines on: multiply it by cloudShadow.
//
// The map lies in a level plane at the clouds' feet, seen along the light: a texel stands for one ray
// of light through all clouds. It holds how much of the light is left behind the volumetric layers,
// where on the way they begin and end (so that a mountain or an airplane between them gets its part),
// and how much the thin sheets above let through. Two windows around the camera, near and far.
module cloud_shadows;

import iroha.common;
import iroha.bindless;
import iroha.scene;

/// Height above y = 0, over a round planet, of a point `rel` from the camera.
public float cloudAltitude(SceneGlobals* g, GpuClouds* c, float3 rel) {
    return g.cameraPosition.y + rel.y + dot(rel.xz, rel.xz) * c.invDiameter;
}

/// The light left at height `altitude` on a ray of light with these values of the map.
float lightAt(GpuClouds* c, float4 v, float altitude) {
    float share = saturate((v.y * 1000.0 - altitude) / max((v.y - v.z) * 1000.0, 1.0));
    float under = saturate((c.shadowSheets - altitude) * 0.002);
    return pow(clamp(v.x, 1e-5, 1.0), share) * lerp(1.0, v.w, under);
}

/// What the clouds let through to `worldPos`, 0..1, of the light they were computed for.
public float cloudLightThrough(SceneGlobals* g, GpuClouds* c, float3 worldPos) {
    float3 rel = worldPos - g.cameraPosition.xyz;
    float altitude = cloudAltitude(g, c, rel);
    float2 q = rel.xz - c.shadowPlane.xy * (altitude - c.shadowPlane.z);
    float2 nearUv = (q - c.shadowWindow[0].xy) * c.shadowWindow[0].z;
    float2 farUv = (q - c.shadowWindow[1].xy) * c.shadowWindow[1].z;
    float2 a = abs(nearUv * 2.0 - 1.0), b = abs(farUv * 2.0 - 1.0);
    float nearWeight = 1.0 - smoothstep(0.8, 0.96, max(a.x, a.y));
    float farWeight = 1.0 - smoothstep(0.8, 0.96, max(b.x, b.y));
    float edge = 0.5 / float(c.shadowSize);
    nearUv = clamp(nearUv, edge, 1.0 - edge);
    farUv = clamp(farUv, edge, 1.0 - edge);
    float far = lerp(c.state.sun, lightAt(c, sampleTexture2DLevel(c.shadowMap, SAMPLER_LINEAR_CLAMP, float2((farUv.x + 1.0) * 0.5, farUv.y), 0.0), altitude), farWeight);
    float near = lightAt(c, sampleTexture2DLevel(c.shadowMap, SAMPLER_LINEAR_CLAMP, float2(nearUv.x * 0.5, nearUv.y), 0.0), altitude);
    return lerp(1.0, lerp(far, near, nearWeight), c.shadowPlane.w);
}

/// What the clouds let through to `worldPos` of directional light `light` (its index): 1 without
/// clouds, and for lights that they are not in the way of (all but the sun or the moon).
public float cloudShadow(SceneGlobals* g, uint light, float3 worldPos) {
    if (uint64_t(g.clouds) == 0) return 1.0;
    GpuClouds* c = g.clouds;
    if (c.shadowLight != light) return 1.0;
    // A reflection probe keeps its picture for long: it gets the light of the usual place.
    if ((g.flags & SCENE_CAPTURE) != 0) return lerp(1.0, c.state.sun, c.shadowPlane.w);
    return cloudLightThrough(g, c, worldPos);
}

/// The same on average around the camera.
public float cloudShadowMean(SceneGlobals* g, uint light) {
    if (uint64_t(g.clouds) == 0) return 1.0;
    GpuClouds* c = g.clouds;
    return c.shadowLight == light ? lerp(1.0, c.state.sun, c.shadowPlane.w) : 1.0;
}
