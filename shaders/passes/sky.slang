// Sky background: a fullscreen triangle at the far plane (depth 0 with reverse-Z), drawn
// after opaque geometry with a GREATER_OR_EQUAL depth test, so it only covers pixels no
// geometry wrote.

import iroha.scene;
import iroha.lighting;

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

[shader("fragment")]
float4 psSky(SkyVaryings i) : SV_Target0 {
    SceneGlobals* g = gPush.globals;
    // Two points along the pixel's ray (near plane and twice as far): works for
    // perspective and orthographic cameras.
    float4 a = mul(g.invViewProj, float4(i.ndc, 1.0, 1.0));
    float4 b = mul(g.invViewProj, float4(i.ndc, 0.5, 1.0));
    float3 dir = normalize(b.xyz / b.w - a.xyz / a.w);
    return float4(skyRadiance(g, dir), 1.0);
}
