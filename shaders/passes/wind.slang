// The global wind's field around the camera, once per frame (GpuScene's "scene: wind"): every
// vertex of vegetation, in every pass that draws it, then reads one texel instead of computing
// the gusts' noise (windField in iroha/scene.slang, which also still computes it outside).
//
//   csField   one thread per texel: windFieldParts at the texel's world xz

import iroha.bindless;
import iroha.scene;

struct WindPush {
    SceneGlobals* globals;
    uint target; // storage RGBA16F
    uint size;   // texels per side
};

[[vk::push_constant]] ConstantBuffer<WindPush> gPush;

[shader("compute")]
[numthreads(8, 8, 1)]
void csField(uint3 id: SV_DispatchThreadID) {
    SceneGlobals* g = gPush.globals;
    float4 window = g.windWindow;
    float2 xz = window.xy + (float2(id.xy) + 0.5) / (window.z * float(gPush.size));
    WindParts p = windFieldParts(g.wind, g.gustSize, g.windTurbulence, g.time, xz, true);
    storeImage2D(gPush.target, id.xy, float4(p.fronts, p.fine, p.dir));
}
