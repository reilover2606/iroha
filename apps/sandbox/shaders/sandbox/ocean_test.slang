// Sandbox app shader for --ocean-test: writes where the sea's vertices are drawn, for the CPU to compare with
// Ocean::surfaceAt.

import iroha.scene;

struct OceanTestParams {
    SceneGlobals* globals;
    float4* points; // xyz = the displacement of the water at rest at `origin` + texel * spacing
    float2 origin;
    float spacing;
    uint side;
};

[[vk::push_constant]] ConstantBuffer<OceanTestParams> gPush;

[shader("compute")]
[numthreads(8, 8, 1)]
void csOceanTest(uint3 id: SV_DispatchThreadID) {
    if (any(id.xy >= gPush.side)) return;
    float2 xz = gPush.origin + float2(id.xy) * gPush.spacing;
    gPush.points[id.y * gPush.side + id.x] = float4(oceanDisplacement(gPush.globals, xz), 1.0);
}
