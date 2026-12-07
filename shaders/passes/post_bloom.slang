// Bloom for iroha::PostProcess, after Jorge Jimenez, "Next Generation Post Processing in
// Call of Duty: Advanced Warfare" (SIGGRAPH 2014): a chain of 13-tap downsamples (with a
// Karis average on the first to suppress fireflies) and 3x3 tent upsamples that add each
// level back. No threshold: the whole image blooms a little, as a lens does, and the
// result is blended in by PostProcess's tonemap pass.
//
// Entry points (compute):
//   csDownsample   source level -> next (half size) level
//   csUpsample     tent(lower up level) + this down level -> this up level

import iroha.common;
import iroha.bindless;
import iroha.postfx;

struct DownPush {
    uint source;       // sampled
    uint target;       // storage
    uint linearClamp;
    uint karis;        // 1 on the first downsample
    float2 sourceTexel;// 1 / source size
    uint2 size;        // target size
};

[[vk::push_constant]] ConstantBuffer<DownPush> gDown;

float3 tap(DownPush pc, float2 uv, float2 offset) {
    float3 c = sampleTexture2DLevel(pc.source, pc.linearClamp, uv + offset * pc.sourceTexel, 0.0).rgb;
    return clamp(c, 0.0, 65000.0); // no infinities or NaNs into the chain
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csDownsample(uint3 id: SV_DispatchThreadID) {
    DownPush pc = gDown;
    if (any(id.xy >= pc.size)) return;
    float2 uv = (float2(id.xy) + 0.5) / float2(pc.size);
    float3 a = tap(pc, uv, float2(-2, -2)), b = tap(pc, uv, float2(0, -2)), c = tap(pc, uv, float2(2, -2));
    float3 d = tap(pc, uv, float2(-1, -1)), e = tap(pc, uv, float2(1, -1));
    float3 f = tap(pc, uv, float2(-2, 0)), g = tap(pc, uv, float2(0, 0)), h = tap(pc, uv, float2(2, 0));
    float3 i = tap(pc, uv, float2(-1, 1)), j = tap(pc, uv, float2(1, 1));
    float3 k = tap(pc, uv, float2(-2, 2)), l = tap(pc, uv, float2(0, 2)), m = tap(pc, uv, float2(2, 2));

    // Five overlapping 2x2 boxes: the center one weighs 0.5, the corner ones 0.125 each.
    float3 boxes[5] = { (d + e + i + j) * 0.25, (a + b + f + g) * 0.25, (b + c + g + h) * 0.25,
                        (f + g + k + l) * 0.25, (g + h + l + m) * 0.25 };
    const float weights[5] = { 0.5, 0.125, 0.125, 0.125, 0.125 };
    float3 sum = float3(0.0);
    float total = 0.0;
    for (uint n = 0; n < 5; ++n) {
        float w = weights[n] * (pc.karis != 0u ? karisWeight(boxes[n]) : 1.0);
        sum += boxes[n] * w;
        total += w;
    }
    storeImage2D(pc.target, id.xy, float4(sum / total, 1.0));
}

struct UpPush {
    uint lower;        // sampled: the next smaller up (or last down) level
    uint current;      // sampled: the down level of this size
    uint target;       // storage
    uint linearClamp;
    float2 lowerTexel; // 1 / lower size
    float radius;      // tent radius in lower-level texels
    float pad;
    uint2 size;
};

[[vk::push_constant]] ConstantBuffer<UpPush> gUp;

[shader("compute")]
[numthreads(8, 8, 1)]
void csUpsample(uint3 id: SV_DispatchThreadID) {
    UpPush pc = gUp;
    if (any(id.xy >= pc.size)) return;
    float2 uv = (float2(id.xy) + 0.5) / float2(pc.size);
    float2 o = pc.lowerTexel * pc.radius;
    float3 sum = float3(0.0);
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            float w = float((x == 0 ? 2 : 1) * (y == 0 ? 2 : 1)); // 1 2 1 / 2 4 2 / 1 2 1
            sum += sampleTexture2DLevel(pc.lower, pc.linearClamp, uv + float2(x, y) * o, 0.0).rgb * w;
        }
    }
    float3 c = sum / 16.0 + loadTexture2D(pc.current, int2(id.xy)).rgb;
    storeImage2D(pc.target, id.xy, float4(c, 1.0));
}
