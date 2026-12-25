// Sandbox app shader for --cloud-test: what the clouds' image holds, for the CPU to check.

import iroha.bindless;
import iroha.scene;
import iroha.common;

struct CloudTestParams {
    SceneGlobals* globals;
    float4* points; // luminance of the clouds' light (cd/m^2), transmittance, distance to the first and the middle of them (km)
    uint2 grid;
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
    gPush.points[id.y * gPush.grid.x + id.x] = r;
}
