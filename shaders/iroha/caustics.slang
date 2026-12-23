// Caustics shared by passes/caustics.slang (photon tracing), the forward shaders and the
// volumetric fog (reading the result).
//
// The caustic light sees the transmissive surfaces near the camera through an
// orthographic box along its direction. Its depth maps (reverse-Z, linear in distance)
// hold the nearest opaque surface and the nearest transmissive-or-opaque front face per
// texel. Photons leave each transmissive texel, refract, and are splatted where they land
// (the caustic map) and where they cross the depth layers of the caustic volume. Both
// hold irradiance as a ratio of the light's unobstructed irradiance, per channel.
//
// Behind a transmissive surface the light reaches surfaces and fog only as caustic light;
// the shadow maps do not see transmissive casters.
module caustics;

import iroha.bindless;
import iroha.scene;

/// Caustic light-space coordinate of a world point: xy in 0..1 over the map, z the
/// reverse-Z depth (1 at the box's near plane, toward the light; 0 at its far plane).
public float3 causticCoord(GpuCaustics* c, float3 p) {
    float4 clip = mul(c.viewProj, float4(p, 1.0));
    return float3(clip.xy * 0.5 + 0.5, clip.z);
}

/// World point of a caustic light-space coordinate (see causticCoord).
public float3 causticWorld(GpuCaustics* c, float2 uv, float depth) {
    return mul(c.invViewProj, float4(uv * 2.0 - 1.0, depth, 1.0)).xyz;
}

/// Texel of the caustic map (and the light's depth maps) under a coordinate.
public int2 causticTexel(GpuCaustics* c, float2 uv) {
    return clamp(int2(uv * float(c.resolution)), int2(0), int2(int(c.resolution) - 1));
}

/// 0 at the edge of the caustic map, 1 inside: the caustic light fades into the plain
/// shadowed light over the outer 5 %.
float causticEdgeFade(float2 uv) {
    float2 e = min(uv, 1.0 - uv);
    return saturate(min(e.x, e.y) * 20.0);
}

public bool insideBox(float3 q) { return all(q.xy > 0.0) && all(q.xy < 1.0) && q.z > 0.0 && q.z < 1.0; }

/// True when a transmissive surface lies between the light and the point, in front of
/// the nearest opaque surface. `slack` is in depth units.
bool behindTransmissive(GpuCaustics* c, int2 t, float depth, float slack) {
    float opaque = loadTexture2D(c.depthOpaque, t).r;
    float front = loadTexture2D(c.depthFront, t).r;
    return front > opaque + slack && depth < front - slack;
}

/// behindTransmissive over the 2 x 2 texels around a coordinate, bilinearly weighted: 0
/// in front of every transmissive surface, 1 behind them (soft edges instead of texel
/// steps).
float behindTransmissiveFiltered(GpuCaustics* c, float3 q, float slack) {
    float2 f = q.xy * float(c.resolution) - 0.5;
    int2 b = int2(floor(f));
    float2 w = f - float2(b);
    int last = int(c.resolution) - 1;
    float r = 0.0;
    for (uint k = 0; k < 4; ++k) {
        int2 o = int2(k & 1, k >> 1);
        int2 t = clamp(b + o, int2(0), int2(last));
        float weight = (o.x == 1 ? w.x : 1.0 - w.x) * (o.y == 1 ? w.y : 1.0 - w.y);
        if (behindTransmissive(c, t, q.z, slack)) r += weight;
    }
    return r;
}

/// Visibility (rgb) of the caustic light at a surface point, given its shadow-map
/// visibility: behind transmissive surfaces the direct light is replaced by the caustic
/// light that lands there. Outside the caustic map, the shadow-map visibility.
public float3 causticSurfaceLight(SceneGlobals* g, float3 worldPos, float3 normal, float shadow) {
    GpuCaustics* c = g.caustics;
    if ((c.flags & CAUSTICS_ENABLED) == 0) return float3(shadow);
    // A small offset along the normal keeps the depth tests off the surface itself.
    float3 q = causticCoord(c, worldPos + normal * (c.texelSize * 1.5));
    if (!insideBox(q)) return float3(shadow);
    float slack = (0.02 + 2.0 * c.texelSize) / c.depthRange;
    // Across one texel a surface slanted to the light spans more depth than the slack (a
    // bank rising out of the water would otherwise find itself behind the water surface in
    // the neighboring texels).
    float NoL = abs(dot(normal, c.lightDir));
    float slope = c.texelSize * min(sqrt(max(1.0 - NoL * NoL, 0.0)) / max(NoL, 1e-3), 8.0) / c.depthRange;
    float tolerance = slack + 1.5 * slope;
    float film = 0.002 / c.depthRange; // thinner than this, nothing transmissive is there
    float3 light = float3(0.0);
    // Photons landed on the nearest opaque surface: points behind it, and points in front
    // of it (the transmissive surfaces themselves), get none. Bilinear over the texels whose
    // opaque depth is this point's, so the light on one surface does not bleed onto another
    // at its silhouette (a bank seen edge-on from the light) and the test fades between
    // texels instead of switching per texel.
    float2 f = q.xy * float(c.resolution) - 0.5;
    int2 b = int2(floor(f));
    float2 w = f - float2(b);
    int last = int(c.resolution) - 1;
    for (uint k = 0; k < 4; ++k) {
        int2 o = int2(k & 1, k >> 1);
        int2 tk = clamp(b + o, int2(0), int2(last));
        float opaque = loadTexture2D(c.depthOpaque, tk).r;
        float front = loadTexture2D(c.depthFront, tk).r;
        float weight = (o.x == 1 ? w.x : 1.0 - w.x) * (o.y == 1 ? w.y : 1.0 - w.y);
        // Either in front of what is transmissive there, lit directly, or behind it, lit by what
        // came through: never both. In water shallower than the tolerance, the nearer of its
        // surface and its bed decides.
        bool transmissive = front > opaque + film;
        bool behind = transmissive && q.z < front - min(tolerance, 0.5 * (front - opaque));
        if (!behind) light += weight * shadow;
        if ((behind || !transmissive) && abs(q.z - opaque) <= tolerance)
            light += weight * loadTexture2D(c.map, tk).rgb * c.intensity;
    }
    return lerp(float3(shadow), light, causticEdgeFade(q.xy));
}

/// Visibility (rgb) of the caustic light at a point in the air (volumetric fog), given
/// its shadow-map visibility: behind transmissive surfaces, the caustic volume.
public float3 causticVolumeLight(SceneGlobals* g, float3 p, float shadow) {
    GpuCaustics* c = g.caustics;
    if ((c.flags & CAUSTICS_ENABLED) == 0 || (c.flags & CAUSTICS_VOLUMETRIC) == 0) return float3(shadow);
    float3 q = causticCoord(c, p);
    if (!insideBox(q)) return float3(shadow);
    float slack = (0.02 + 2.0 * c.texelSize) / c.depthRange;
    float behind = behindTransmissiveFiltered(c, q, slack);
    if (behind <= 0.0) return float3(shadow);
    float3 light = sampleTexture3DLevel(c.volume, SAMPLER_LINEAR_CLAMP, float3(q.xy, 1.0 - q.z), 0.0).rgb * c.intensity;
    return lerp(float3(shadow), lerp(float3(shadow), light, behind), causticEdgeFade(q.xy));
}
