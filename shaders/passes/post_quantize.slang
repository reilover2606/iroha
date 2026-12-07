// Color quantization, used by iroha::PostProcess (compute), after the tonemap pass (and
// FXAA): the display image reduced to evenly spaced levels per channel or to a palette,
// with or without ordered dithering.
//
// Works in the sRGB encoding at paper white: the display values are decoded to
// display-linear light (1 = paper white), clamped to 0..1 and sRGB-encoded, quantized,
// and encoded back for the display mode. Ordered dithering adds a per-pixel threshold
// (a Bayer matrix or a void-and-cluster blue-noise map, -0.5..0.5) times one step before
// rounding, so a value between two colors becomes a pattern of both in proportion.

import iroha.common;
import iroha.bindless;
import iroha.display;
import iroha.oklab;

struct PaletteEntry {
    float4 srgb;  // sRGB-encoded color
    float4 oklab; // the same color in Oklab
};

static const uint QUANTIZE_LEVELS = 1u;
static const uint QUANTIZE_PALETTE = 2u;
static const uint DITHER_NONE = 0u;
static const uint DITHER_BAYER = 1u;
static const uint DITHER_VOID_AND_CLUSTER = 2u;
static const uint METRIC_OKLAB = 0u;

// Vectors are kept on 16-byte offsets (see post_spikes.slang).
struct QuantizePush {
    PaletteEntry* palette;
    uint source;        // sampled: display-encoded image
    uint target;        // storage
    uint2 size;
    uint mode;          // QUANTIZE_*
    uint count;         // palette colors
    uint dither;        // DITHER_*
    uint display;       // DISPLAY_*
    uint metric;        // METRIC_*
    uint bayerBits;     // log2 of the Bayer matrix size
    float4 levels;      // xyz: levels - 1 per channel, w: dither strength
    float spread;       // palette: dither amplitude in sRGB units (times the strength)
    float paperWhiteNits;
    uint noise;         // sampled: void-and-cluster threshold map
    uint noiseSize;
    uint2 noiseOffset;  // animated dither
};

[[vk::push_constant]] ConstantBuffer<QuantizePush> gPush;

/// Bayer matrix threshold in [0, 1): the bits of x ^ y and y interleaved and reversed.
float bayer(uint2 p, uint bits) {
    uint v = 0u;
    uint x = p.x ^ p.y;
    for (uint i = 0u; i < bits; ++i) {
        uint shift = 2u * (bits - 1u - i);
        v |= (((x >> i) & 1u) << (shift + 1u)) | (((p.y >> i) & 1u) << shift);
    }
    float n = float(1u << (2u * bits));
    return (float(v) + 0.5) / n;
}

float threshold(QuantizePush pc, uint2 p) {
    if (pc.dither == DITHER_BAYER) return bayer(p, pc.bayerBits);
    if (pc.dither == DITHER_VOID_AND_CLUSTER) {
        uint2 q = (p + pc.noiseOffset) % pc.noiseSize;
        return loadTexture2D(pc.noise, int2(q)).r;
    }
    return 0.5;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csQuantize(uint3 id: SV_DispatchThreadID) {
    QuantizePush pc = gPush;
    if (any(id.xy >= pc.size)) return;
    float3 e = loadTexture2D(pc.source, int2(id.xy)).rgb;
    float3 s = linearToSrgb(saturate(decodeDisplay(e, pc.display, pc.paperWhiteNits)));
    float t = threshold(pc, id.xy) - 0.5; // -0.5..0.5, 0 without dithering

    if (pc.mode == QUANTIZE_LEVELS) {
        float3 n = pc.levels.xyz;
        s = saturate(floor(s * n + 0.5 + t * pc.levels.w) / n);
    } else if (pc.mode == QUANTIZE_PALETTE && pc.count > 0u) {
        float3 q = saturate(s + t * pc.spread);
        float3 key = pc.metric == METRIC_OKLAB ? linearSrgbToOklab(srgbToLinear(q)) : q;
        float best = 1e30;
        uint index = 0u;
        for (uint i = 0u; i < pc.count; ++i) {
            PaletteEntry entry = pc.palette[i];
            float3 d = key - (pc.metric == METRIC_OKLAB ? entry.oklab.xyz : entry.srgb.xyz);
            float dist = dot(d, d);
            if (dist < best) {
                best = dist;
                index = i;
            }
        }
        s = pc.palette[index].srgb.rgb;
    }
    storeImage2D(pc.target, id.xy, float4(encodeDisplay(srgbToLinear(s), pc.display, pc.paperWhiteNits), 1.0));
}
