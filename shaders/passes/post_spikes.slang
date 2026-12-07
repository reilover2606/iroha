// Diffraction spikes, used by iroha::PostProcess (compute).
//
// Light passing an aperture's straight blade edges is spread perpendicular to each edge,
// so a point source becomes a star: one spike per edge direction, on both sides (an
// aperture with 2 pairs of parallel edges gives 4 points, with 3 pairs (a hexagon) 6).
// Image-based, with no threshold: every pixel streaks a small share of its light, so only
// very bright sources show spikes (the sun, especially a sliver of it at an edge, and
// bulbs at night).
//
//   csDownsample  half resolution: 2x2 box average of the HDR image (energy kept)
//   csStreak      one pass of a streak along a line: 7 taps at -3..3 steps, weighted by an
//                 exponential falloff per channel (red reaches farther than blue:
//                 diffraction scales with wavelength). Passes with steps 1, 4, 16, ...
//                 compose into a long, smooth streak (Kawase).
//   csCombine     sums the lines' streaks without their center (the source itself),
//                 normalized to a share of the light

import iroha.common;
import iroha.bindless;

// Vectors of three are kept in float4s on 16-byte offsets: push constants do not use the
// scalar layout everywhere.
struct SpikePush {
    uint source;        // sampled
    uint target;        // storage
    uint2 size;         // target size
    float2 texel;       // 1 / size
    float2 direction;   // csStreak: unit step along the line, in pixels
    float step;         // csStreak: pixels between taps
    uint lines;         // csCombine: number of streaks
    float weight;       // csCombine: share of the light per line
    uint pad;
    float4 decay;       // csStreak: 1 / falloff length in pixels, per channel (rgb)
    float4 center;      // csCombine: weight of the source pixel in a streak, per channel (rgb)
    uint4 streaks;      // csCombine: sampled
};

[[vk::push_constant]] ConstantBuffer<SpikePush> gPush;

static const uint SAMPLER = SAMPLER_LINEAR_CLAMP;

[shader("compute")]
[numthreads(8, 8, 1)]
void csDownsample(uint3 id: SV_DispatchThreadID) {
    SpikePush pc = gPush;
    if (any(id.xy >= pc.size)) return;
    // One bilinear tap at the corner shared by the 2x2 source block = its average.
    float2 uv = (float2(id.xy) + 0.5) * pc.texel;
    float3 c = sampleTexture2DLevel(pc.source, SAMPLER, uv, 0.0).rgb;
    storeImage2D(pc.target, id.xy, float4(clamp(c, 0.0, 65000.0), 1.0));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csStreak(uint3 id: SV_DispatchThreadID) {
    SpikePush pc = gPush;
    if (any(id.xy >= pc.size)) return;
    float2 pixel = float2(id.xy) + 0.5;
    float3 sum = float3(0.0);
    float3 weights = float3(0.0);
    for (int s = -3; s <= 3; ++s) {
        float3 w = exp(-abs(float(s)) * pc.step * pc.decay.rgb);
        weights += w;
        float2 p = pixel + pc.direction * (float(s) * pc.step);
        // Outside the image is black (not the clamped edge).
        if (any(p < 0.0) || any(p > float2(pc.size))) continue;
        sum += sampleTexture2DLevel(pc.source, SAMPLER, p * pc.texel, 0.0).rgb * w;
    }
    storeImage2D(pc.target, id.xy, float4(sum / weights, 1.0));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csCombine(uint3 id: SV_DispatchThreadID) {
    SpikePush pc = gPush;
    if (any(id.xy >= pc.size)) return;
    float3 source = loadTexture2D(pc.source, int2(id.xy)).rgb;
    float3 spikes = float3(0.0);
    for (uint i = 0; i < pc.lines; ++i) {
        float3 streak = loadTexture2D(pc.streaks[i], int2(id.xy)).rgb;
        // The streak kernel sums to 1; without its center it holds the spread light only.
        spikes += max(streak - source * pc.center.rgb, 0.0) / max(1.0 - pc.center.rgb, 1e-4);
    }
    storeImage2D(pc.target, id.xy, float4(spikes * pc.weight, 1.0));
}
