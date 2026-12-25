// The clouds in front of a point, from the clouds' image (iroha::CloudSettings, passes/clouds.slang).
// For what is drawn after them: passes/mesh.slang, and any shader of an application's.
// Where clouds are, in the world: iroha/cloud_density.slang.
module clouds;

import iroha.common;
import iroha.bindless;
import iroha.scene;
import iroha.lighting;
import iroha.fog;

public bool cloudsEnabled(SceneGlobals* g) { return uint64_t(g.clouds) != 0; }

public struct CloudView {
    public float3 light;        // toward the camera, pre-exposed
    public float transmittance;
    public float distance;      // to the middle of the clouds, m
};

/// The clouds between the camera and a point `distance` away (m), at screen position `uv` (0..1,
/// without the jitter of temporal anti-aliasing): from the clouds' image, which is smaller than the
/// screen.
public CloudView cloudsInFront(GpuClouds* c, float2 uv, float distance) {
    CloudView r;
    r.light = float3(0.0);
    r.transmittance = 1.0;
    r.distance = 0.0;
    float km = min(distance, c.maxDistance) * 0.001;
    float2 p = uv * float2(c.size) - 0.5;
    int2 base = int2(floor(p));
    float2 f = p - float2(base);
    float4 sum = float4(0.0);
    float weights = 0.0, dist = 0.0, distWeights = 0.0;
    for (uint i = 0; i < 4; ++i) {
        int2 o = int2(i & 1, i >> 1);
        int2 t = clamp(base + o, int2(0), int2(c.size) - 1);
        float w = (o.x == 1 ? f.x : 1.0 - f.x) * (o.y == 1 ? f.y : 1.0 - f.y) + 1e-4;
        float4 color = loadTexture2D(c.color, t);
        float4 place = loadTexture2D(c.place, t); // first, middle, end
        // A texel that ends at a nearer surface knows nothing of the clouds behind it.
        if (place.z < km * 0.95) w *= 1e-3;
        float a = color.a;
        if (a < 0.9999 && km < place.z * 0.98) {
            // This point is nearer than where the texel ends: the share of the clouds before it,
            // as if they were even from their first to their last.
            float last = min(max(2.0 * place.y - place.x, place.x + 1e-3), max(place.z, place.x + 1e-3));
            float share = saturate((km - place.x) / (last - place.x));
            float t2 = pow(max(a, 1e-4), share);
            color.rgb *= (1.0 - t2) / (1.0 - a);
            a = t2;
        }
        sum += float4(color.rgb, a) * w;
        weights += w;
        dist += place.y * w * (1.0 - a);
        distWeights += w * (1.0 - a);
    }
    r.light = sum.rgb / weights;
    r.transmittance = saturate(sum.a / weights);
    r.distance = distWeights > 0.0 ? dist / distWeights * 1000.0 : distance;
    return r;
}

/// The same with the haze and the fog in front of the clouds: rgb the light toward the camera, a the
/// transmittance. `dir`: the view ray's direction; `origin`: where it starts.
public float4 hazyClouds(SceneGlobals* g, float2 uv, float3 origin, float3 dir, float distance) {
    GpuClouds* c = g.clouds;
    CloudView v = cloudsInFront(c, uv, distance);
    float opacity = 1.0 - v.transmittance;
    if (opacity <= 1e-4) return float4(v.light, v.transmittance);
    float haze = 1.0 - exp(-v.distance * c.invHaze);
    float3 light = lerp(v.light, skyBackground(g, float3(dir.x, max(dir.y, 0.0), dir.z)) * opacity, haze);
    float3 forward = -normalize(g.view[2].xyz);
    float4 fog = evaluateFog(g, uv, origin, dir, v.distance, v.distance * max(dot(dir, forward), 1e-3));
    return float4(light * fog.a + fog.rgb * opacity, v.transmittance);
}

/// The fog between the camera and a surface point (fogAtPoint), and the clouds there: applied the
/// same way.
public float4 withClouds(SceneGlobals* g, float4 fog, float3 worldPos, float viewDepth) {
    if (!cloudsEnabled(g)) return fog;
    float4 clip = mul(g.viewProjNoJitter, float4(worldPos, 1.0));
    float2 uv = clip.xy / clip.w * 0.5 + 0.5;
    float3 origin = g.cameraPosition.xyz;
    if ((g.flags & SCENE_ORTHOGRAPHIC) != 0) origin = worldPos + normalize(g.view[2].xyz) * viewDepth;
    float3 d = worldPos - origin;
    float len = length(d);
    float4 clouds = hazyClouds(g, uv, origin, d / max(len, 1e-6), len);
    return float4(fog.rgb * clouds.a + clouds.rgb, fog.a * clouds.a);
}
