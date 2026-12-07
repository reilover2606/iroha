// Visible emitters of point and spot lights (LightDesc::sourceRadius > 0), used by
// iroha::GpuScene: one camera-facing disk per light, drawn additively into the HDR target
// after transparency, depth-tested against the scene (no depth writes).
//
// A disk's radiance is the light's intensity over its area (cd / m² = nits), pre-exposed
// like every light. Disks smaller than `minRadiusPixels` are drawn at that size with the
// radiance lowered to keep their energy, so distant bulbs stay single bright points
// rather than vanishing between pixels. Spot lights are dimmed by their cone toward the
// camera, and every disk by the volumetric fog in front of it.

import iroha.scene;
import iroha.fog;
import iroha.common;

struct LightSourcePush {
    SceneGlobals* globals;
    uint firstLight;       // index of the first point / spot light in globals.lights
    float minRadiusPixels;
    float maxRadiance;     // pre-exposed clamp, below the FP16 limit
    uint pad;
};

[[vk::push_constant]] ConstantBuffer<LightSourcePush> gPush;

struct SourceVaryings {
    float4 position : SV_Position;
    float2 corner : TEXCOORD0;                         // -1..1 across the disk
    nointerpolation float3 radiance : TEXCOORD1;
    nointerpolation float3 center : TEXCOORD2;          // world position of the light
};

static const float2 CORNERS[6] = {
    float2(-1.0, -1.0), float2(1.0, -1.0), float2(1.0, 1.0),
    float2(-1.0, -1.0), float2(1.0, 1.0), float2(-1.0, 1.0),
};

[shader("vertex")]
SourceVaryings vsSource(uint vertexId: SV_VertexID, uint instanceId: SV_InstanceID) {
    SceneGlobals* g = gPush.globals;
    GpuLight l = g.lights[gPush.firstLight + instanceId];
    SourceVaryings o;
    o.corner = CORNERS[vertexId];
    o.radiance = float3(0.0);
    o.center = l.position;
    o.position = float4(0.0, 0.0, 0.0, 1.0); // degenerate: nothing drawn

    float3 viewPos = mul(g.view, float4(l.position, 1.0)).xyz;
    bool ortho = (g.flags & SCENE_ORTHOGRAPHIC) != 0;
    float depth = -viewPos.z;
    if (l.sourceRadius <= 0.0 || l.type == LIGHT_DIRECTIONAL || depth <= 1e-4) return o;

    // Pixels per meter at the light's distance.
    float scale = g.proj[1][1] * g.viewport.y * 0.5;
    float pixelsPerMeter = ortho ? scale : scale / depth;
    float radius = max(l.sourceRadius, gPush.minRadiusPixels / pixelsPerMeter);
    float energy = (l.sourceRadius * l.sourceRadius) / (radius * radius);

    float3 radiance = l.color / (PI * l.sourceRadius * l.sourceRadius) * energy;
    if (l.type == LIGHT_SPOT) {
        float3 toCamera = ortho ? normalize(g.view[2].xyz) : normalize(g.cameraPosition.xyz - l.position);
        float cone = saturate(dot(l.direction, toCamera) * l.spotScale + l.spotOffset);
        radiance *= cone * cone;
    }
    float peak = max(radiance.r, max(radiance.g, radiance.b));
    if (peak > gPush.maxRadiance) radiance *= gPush.maxRadiance / peak;
    o.radiance = radiance;

    // Camera right and up in world space: rows 0 and 1 of the view matrix.
    float3 right = g.view[0].xyz;
    float3 up = g.view[1].xyz;
    float3 world = l.position + (right * o.corner.x + up * o.corner.y) * radius;
    o.position = mul(g.viewProj, float4(world, 1.0));
    return o;
}

[shader("fragment")]
float4 psSource(SourceVaryings i) : SV_Target0 {
    if (dot(i.corner, i.corner) > 1.0) discard;
    SceneGlobals* g = gPush.globals;
    float3 radiance = i.radiance;
    // Fog between the camera and the light.
    float2 uv = i.position.xy * g.viewport.zw;
    bool ortho = (g.flags & SCENE_ORTHOGRAPHIC) != 0;
    float3 forward = -normalize(g.view[2].xyz);
    float3 origin = ortho ? i.center - forward * dot(i.center - g.cameraPosition.xyz, forward) : g.cameraPosition.xyz;
    float3 toLight = i.center - origin;
    float dist = length(toLight);
    if (dist > 1e-4) {
        float3 dir = toLight / dist;
        radiance *= evaluateFog(g, uv, origin, dir, dist, dist * max(dot(dir, forward), 1e-3)).a;
    }
    return float4(radiance, 0.0);
}
