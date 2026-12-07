// Motion blur for iroha::PostProcess, after McGuire et al., "A Reconstruction Filter for
// Plausible Motion Blur" (I3D 2012). The blur of each pixel is its screen-space motion
// over the time the shutter is open: velocity * shutter speed / frame time.
//
// Entry points (compute):
//   csTiles      one thread per 16x16 tile: the longest blur vector in the tile
//   csNeighbor   3x3 max of the tiles (a moving object blurs over its neighbors)
//   csBlur       full res: gather along the neighborhood's dominant blur direction

import iroha.common;
import iroha.bindless;
import iroha.tonemap;
import iroha.postfx;

static const uint TILE = 16;

/// Half the blur vector of a pixel, in pixels, clamped to `maxRadius`.
float2 blurOf(uint velocity, int2 p, float2 scale, float maxRadius) {
    float2 v = loadTexture2D(velocity, p).xy * scale; // scale = size * shutter fraction * 0.5
    float len = length(v);
    return len > maxRadius ? v * (maxRadius / len) : v;
}

struct TilePush {
    uint velocity;     // sampled: UV-space motion (current - previous)
    uint source;       // sampled: tiles (csNeighbor)
    uint target;       // storage: tiles, xy = longest half blur vector in pixels
    uint pad;
    float2 scale;
    float maxRadius;
    float pad2;
    uint2 size;        // full res
    uint2 tileCount;
};

[[vk::push_constant]] ConstantBuffer<TilePush> gTile;

[shader("compute")]
[numthreads(8, 8, 1)]
void csTiles(uint3 id: SV_DispatchThreadID) {
    TilePush pc = gTile;
    if (any(id.xy >= pc.tileCount)) return;
    int2 last = int2(pc.size) - 1;
    float2 best = float2(0.0);
    float bestLen = 0.0;
    for (uint y = 0; y < TILE; ++y) {
        for (uint x = 0; x < TILE; ++x) {
            float2 v = blurOf(pc.velocity, min(int2(id.xy * TILE + uint2(x, y)), last), pc.scale, pc.maxRadius);
            float len = dot(v, v);
            if (len > bestLen) {
                bestLen = len;
                best = v;
            }
        }
    }
    storeImage2D(pc.target, id.xy, float4(best, 0.0, 0.0));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csNeighbor(uint3 id: SV_DispatchThreadID) {
    TilePush pc = gTile;
    if (any(id.xy >= pc.tileCount)) return;
    int2 last = int2(pc.tileCount) - 1;
    float2 best = float2(0.0);
    float bestLen = 0.0;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            float2 v = loadTexture2D(pc.source, clamp(int2(id.xy) + int2(x, y), int2(0), last)).xy;
            float len = dot(v, v);
            if (len > bestLen) {
                bestLen = len;
                best = v;
            }
        }
    }
    storeImage2D(pc.target, id.xy, float4(best, 0.0, 0.0));
}

struct BlurPush {
    uint color;        // sampled: full-res HDR
    uint velocity;     // sampled
    uint depth;        // sampled
    uint neighbor;     // sampled: neighborhood max tiles
    uint target;       // storage: full-res result
    uint samples;      // even
    float2 scale;
    float maxRadius;
    float p22;
    float p32;
    uint frame;
    uint2 size;
};

[[vk::push_constant]] ConstantBuffer<BlurPush> gBlur;

float cone(float distance, float halfLength) { return saturate(1.0 - distance / max(halfLength, 1e-3)); }
float cylinder(float distance, float halfLength) {
    return 1.0 - smoothstep(0.95 * halfLength, 1.05 * halfLength + 1e-3, distance);
}
/// 1 when `a` is in front of (or at) `b`, fading out over `extent` meters.
float softDepthCompare(float a, float b, float extent) { return saturate(1.0 - (a - b) / extent); }

[shader("compute")]
[numthreads(8, 8, 1)]
void csBlur(uint3 id: SV_DispatchThreadID) {
    BlurPush pc = gBlur;
    if (any(id.xy >= pc.size)) return;
    int2 p = int2(id.xy);
    float3 center = loadTexture2D(pc.color, p).rgb;
    float2 vmax = loadTexture2D(pc.neighbor, p / int(TILE)).xy;
    float vmaxLen = length(vmax);
    if (vmaxLen < 0.5) {
        storeImage2D(pc.target, id.xy, float4(center, 1.0));
        return;
    }

    int2 last = int2(pc.size) - 1;
    float2 vc = blurOf(pc.velocity, p, pc.scale, pc.maxRadius);
    float vcLen = max(length(vc), 0.5);
    float zc = viewDistance(loadTexture2D(pc.depth, p).r, pc.p22, pc.p32);
    float extent = max(0.02 * zc, 0.05);

    float weight = 1.0 / vcLen;
    float3 sum = center * weight;
    float jitter = interleavedGradientNoise(float2(id.xy), pc.frame) - 0.5;
    uint n = max(pc.samples, 2u);
    for (uint i = 0; i < n; ++i) {
        // Spread the samples over [-1, 1] along the dominant blur direction.
        float t = lerp(-1.0, 1.0, (float(i) + jitter + 0.5) / float(n));
        int2 q = clamp(int2(round(float2(p) + vmax * t)), int2(0), last);
        if (all(q == p)) continue;
        float distance = abs(t) * vmaxLen;
        float zs = viewDistance(loadTexture2D(pc.depth, q).r, pc.p22, pc.p32);
        float vsLen = max(length(blurOf(pc.velocity, q, pc.scale, pc.maxRadius)), 0.5);
        float foreground = softDepthCompare(zs, zc, extent); // the sample is in front
        float background = softDepthCompare(zc, zs, extent); // this pixel is in front
        float w = foreground * cone(distance, vsLen) + background * cone(distance, vcLen) +
                  2.0 * cylinder(distance, vsLen) * cylinder(distance, vcLen);
        sum += loadTexture2D(pc.color, q).rgb * w;
        weight += w;
    }
    storeImage2D(pc.target, id.xy, float4(sum / weight, 1.0));
}
