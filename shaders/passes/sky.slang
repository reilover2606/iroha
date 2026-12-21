// Sky background: a fullscreen triangle at the far plane (depth 0 with reverse-Z), drawn
// after opaque geometry with a GREATER_OR_EQUAL depth test, so it only covers pixels no
// geometry wrote. Volumetric fog is applied as at an infinite distance (up to the fog's
// maxDistance).

import iroha.scene;
import iroha.lighting;
import iroha.fog;

[[vk::push_constant]] ConstantBuffer<ScenePush> gPush;

struct SkyVaryings {
    float4 position : SV_Position;
    float2 ndc : TEXCOORD0;
};

[shader("vertex")]
SkyVaryings vsSky(uint vertexId: SV_VertexID) {
    float2 uv = float2((vertexId << 1) & 2, vertexId & 2);
    SkyVaryings o;
    o.ndc = uv * 2.0 - 1.0;
    o.position = float4(o.ndc, 0.0, 1.0);
    return o;
}

struct SkyOutput {
    float4 color : SV_Target0;
    float2 velocity : SV_Target1;
};

[shader("fragment")]
SkyOutput psSky(SkyVaryings i) {
    SceneGlobals* g = gPush.globals;
    // Two points along the pixel's ray: the near plane and, with reverse-Z, depth 1e-4
    // (10000 times as far away). Works for perspective and orthographic cameras. The far
    // point must be far: far from the origin, both points carry float rounding errors of
    // the camera position's size, and the direction between two close points then
    // wobbles (the sun disc and sky smeared or jumping).
    float4 a = mul(g.invViewProj, float4(i.ndc, 1.0, 1.0));
    float4 b = mul(g.invViewProj, float4(i.ndc, 1e-4, 1.0));
    float3 dir = normalize(b.xyz / b.w - a.xyz / a.w);
    SkyOutput o;
    float3 color = skyRadiance(g, dir);
    if (g.debugView == 0 || g.debugView == 13) {
        float3 origin = (g.flags & SCENE_ORTHOGRAPHIC) != 0 ? a.xyz / a.w : g.cameraPosition.xyz;
        float3 forward = -normalize(g.view[2].xyz);
        const float far = 1e8;
        float4 fog = evaluateFog(g, i.ndc * 0.5 + 0.5, origin, dir, far, far * max(dot(dir, forward), 1e-3));
        color = g.debugView == 0 ? color * fog.a + fog.rgb : fog.aaa;
    }
    o.color = float4(color, 1.0);
    // The sky is infinitely far away: only camera rotation moves it (w = 0 drops translation).
    float4 curr = mul(g.viewProjNoJitter, float4(dir, 0.0));
    float4 prev = mul(g.prevViewProj, float4(dir, 0.0));
    o.velocity = (curr.w > 1e-6 && prev.w > 1e-6) ? (curr.xy / curr.w - prev.xy / prev.w) * 0.5 : float2(0.0);
    return o;
}
