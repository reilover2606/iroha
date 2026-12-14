// Sandbox app shaders: passes run at the engine's pass hook points (Renderer::passHooks).
//
//   csOutline     AfterOpaque: dark lines where the depth jumps (HDR color, in place)
//   csFringe      BeforeTonemap: chromatic fringes toward the edges, reading a copy of
//                 the color (PassHookContext::copyColor) and writing the color
//   csVignette    AfterTonemap: darkens the corners of the display-encoded output

import iroha.common;
import iroha.bindless;

struct HookParams {
    uint color;    // storage: the image to change in place
    uint source;   // sampled: depth (csOutline) or the color copy (csFringe)
    uint2 size;
    float strength;
    float pad0;
    float pad1;
    float pad2;
};

[[vk::push_constant]] ConstantBuffer<HookParams> gPush;

[shader("compute")]
[numthreads(8, 8, 1)]
void csOutline(uint3 id: SV_DispatchThreadID) {
    if (any(id.xy >= gPush.size)) return;
    int2 p = int2(id.xy);
    int2 last = int2(gPush.size) - 1;
    // Reverse-Z: compare 1 / depth (proportional to view distance) across neighbors.
    float d = loadTexture2D(gPush.source, p).r;
    if (d <= 0.0) return; // sky
    float z = 1.0 / d;
    float edge = 0.0;
    const int2 offsets[4] = { int2(1, 0), int2(-1, 0), int2(0, 1), int2(0, -1) };
    for (int k = 0; k < 4; ++k) {
        float n = loadTexture2D(gPush.source, clamp(p + offsets[k], int2(0), last)).r;
        float zn = n > 0.0 ? 1.0 / n : z * 4.0;
        edge = max(edge, saturate((zn - z) / (0.05 * z) - 0.5));
    }
    float4 c = loadImage2D(gPush.color, id.xy);
    storeImage2D(gPush.color, id.xy, float4(c.rgb * (1.0 - edge * gPush.strength), c.a));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csFringe(uint3 id: SV_DispatchThreadID) {
    if (any(id.xy >= gPush.size)) return;
    float2 size = float2(gPush.size);
    float2 uv = (float2(id.xy) + 0.5) / size;
    float2 offset = (uv - 0.5) * gPush.strength / size.x * 8.0;
    float r = sampleTexture2DLevel(gPush.source, SAMPLER_LINEAR_CLAMP, uv + offset, 0.0).r;
    float4 g = sampleTexture2DLevel(gPush.source, SAMPLER_LINEAR_CLAMP, uv, 0.0);
    float b = sampleTexture2DLevel(gPush.source, SAMPLER_LINEAR_CLAMP, uv - offset, 0.0).b;
    storeImage2D(gPush.color, id.xy, float4(r, g.g, b, g.a));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csVignette(uint3 id: SV_DispatchThreadID) {
    if (any(id.xy >= gPush.size)) return;
    float2 uv = (float2(id.xy) + 0.5) / float2(gPush.size);
    float2 d = (uv - 0.5) * float2(float(gPush.size.x) / float(gPush.size.y), 1.0);
    float v = 1.0 - gPush.strength * smoothstep(0.35, 0.95, length(d));
    float4 c = loadImage2D(gPush.color, id.xy);
    storeImage2D(gPush.color, id.xy, float4(c.rgb * v, c.a));
}
