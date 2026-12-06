// Fullscreen triangle used by every full-screen pass (tonemap, composites, debug views).
// Draw with vkCmdDraw(cmd, 3, 1, 0, 0) and no vertex buffers.
//
// Entry points:
//   vsMain     - fullscreen triangle, outputs uv in [0,1] with (0,0) at the top-left
//   psDebugUV  - visualizes the uv gradient (pipeline bring-up check)

import iroha.common;

struct FullscreenVaryings {
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
};

[shader("vertex")]
FullscreenVaryings vsMain(uint vertexId: SV_VertexID) {
    FullscreenVaryings o;
    // (0,0), (2,0), (0,2): one triangle that covers the whole viewport.
    float2 uv = float2(float((vertexId << 1) & 2), float(vertexId & 2));
    o.uv = uv;
    o.position = float4(uv * 2.0 - 1.0, 0.0, 1.0);
    return o;
}

[shader("fragment")]
float4 psDebugUV(FullscreenVaryings i) : SV_Target0 {
    float3 linear = float3(i.uv, 0.25 + 0.25 * sin(i.uv.x * TWO_PI));
    return float4(linearToSrgb(linear), 1.0);
}
