// Sandbox app shader for --cloud-test: what the clouds' image holds, for the CPU to check.

import iroha.bindless;
import iroha.scene;
import iroha.common;
import iroha.lighting;
import iroha.cloud_shadows;

/// Where the light on the ground is asked for: a grid of this spacing (m) around the origin.
static const float kSpacing = 170.0;

struct CloudTestParams {
    SceneGlobals* globals;
    float4* points; // luminance of the clouds' light (cd/m^2), transmittance, distance to the first and the middle of them (km)
    uint2 grid;
    uint2 pad;
};

[[vk::push_constant]] ConstantBuffer<CloudTestParams> gPush;

[shader("compute")]
[numthreads(8, 8, 1)]
void csCloudTest(uint3 id: SV_DispatchThreadID) {
    SceneGlobals* g = gPush.globals;
    if (any(id.xy >= gPush.grid)) return;
    float4 r = float4(0.0, 1.0, 0.0, 0.0);
    if (uint64_t(g.clouds) != 0) {
        int2 at = int2((float2(id.xy) + 0.5) / float2(gPush.grid) * float2(g.clouds.size));
        float4 color = loadTexture2D(g.clouds.color, at);
        float4 place = loadTexture2D(g.clouds.place, at);
        r = float4(luminance(color.rgb) / g.exposure.x, color.a, place.x, place.y);
    }
    uint at = id.y * gPush.grid.x + id.x;
    uint count = gPush.grid.x * gPush.grid.y;
    gPush.points[at] = r;
    // The light that gets through to the ground, and to points in the middle of the clouds and above.
    float2 xz = (float2(id.xy) + 0.5 - 0.5 * float2(gPush.grid)) * kSpacing;
    uint light = g.sunLight;
    gPush.points[count + at] = float4(cloudShadow(g, light, float3(xz.x, 0.0, xz.y)), cloudShadow(g, light, float3(xz.x, 1500.0, xz.y)),
                                      cloudShadow(g, light, float3(xz.x, 6000.0, xz.y)), 0.0);
    if (at == 0) {
        float3 sum = float3(0.0);
        float shining = 0.0;
        for (uint i = 0; i < g.directionalCount; ++i) {
            sum += g.lights[i].color;
            shining += any(g.lights[i].color > 0.0) ? 1.0 : 0.0;
        }
        float up = g.ambientMode == AMBIENT_ENVIRONMENT ? luminance(environmentIrradiance(g, float3(0.0, 1.0, 0.0))) / g.exposure.x : 0.0;
        gPush.points[2 * count] = float4(luminance(sum) / g.exposure.x, shining, float(g.sunLight), up);
        // The middle of the moon, and just beside it.
        float3 toMoon = g.moonDisk.xyz;
        float3 beside = normalize(toMoon + float3(0.0, 0.05, 0.0));
        gPush.points[2 * count + 1] = float4(luminance(skyRadiance(g, toMoon)), luminance(skyRadiance(g, beside)), 0.0, 0.0) / g.exposure.x;
    }
}
