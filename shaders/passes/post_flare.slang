// Lens flare, used by iroha::PostProcess (compute).
//
// Light reflected back and forth between lens surfaces lands as out-of-focus copies of
// bright sources ("ghosts"), mirrored or scaled through the image center, and as a ring
// (the halo). Each ghost carries a small share of the light (coated lens surfaces reflect
// a few tenths of a percent each, and a ghost takes two reflections), so only very bright
// sources leave visible ghosts: no threshold. Occluded sources are simply not in the
// image, so a sun behind a wall casts no flare.
//
//   csDownsample  quarter resolution: 4x4 box average of the HDR image (energy kept);
//                 PostProcess then halves it three times (post_bloom's csDownsample) for
//                 blurrier copies
//   csGhosts      quarter resolution: ghosts (scaled copies, tinted, with chromatic
//                 aberration, each taken from the copy whose blur gives its defocus size)
//                 and the halo, gathered per pixel
//   csBlur        quarter resolution, separable Gaussian (run horizontally, then
//                 vertically): smooths the coarse copies

import iroha.common;
import iroha.bindless;

struct FlarePush {
    uint source;               // sampled (csDownsample, csBlur)
    uint target;               // storage
    uint2 size;                // target size
    float2 texel;              // source texel size (csDownsample, csBlur)
    uint levels[4];            // csGhosts: sampled, 1/4, 1/8, 1/16 and 1/32 resolution
    float aspect;              // width / height of the image
    float ghostIntensity;      // share of a source's light in a ghost of weight 1
    float haloIntensity;       // brightness of the halo relative to its source
    float haloRadius;          // fraction of the image height
    float chromaticAberration; // relative scale difference between the red and blue copies
    uint direction;            // csBlur: 0 = horizontal, 1 = vertical
};

[[vk::push_constant]] ConstantBuffer<FlarePush> gPush;

static const uint SAMPLER = SAMPLER_LINEAR_CLAMP;

[shader("compute")]
[numthreads(8, 8, 1)]
void csDownsample(uint3 id: SV_DispatchThreadID) {
    FlarePush pc = gPush;
    if (any(id.xy >= pc.size)) return;
    // The 4x4 source block under this texel, as four bilinear taps at 2x2 block centers.
    float2 center = (float2(id.xy) * 4.0 + 2.0) * pc.texel;
    float3 c = float3(0.0);
    c += sampleTexture2DLevel(pc.source, SAMPLER, center + float2(-1.0, -1.0) * pc.texel, 0.0).rgb;
    c += sampleTexture2DLevel(pc.source, SAMPLER, center + float2(1.0, -1.0) * pc.texel, 0.0).rgb;
    c += sampleTexture2DLevel(pc.source, SAMPLER, center + float2(-1.0, 1.0) * pc.texel, 0.0).rgb;
    c += sampleTexture2DLevel(pc.source, SAMPLER, center + float2(1.0, 1.0) * pc.texel, 0.0).rgb;
    storeImage2D(pc.target, id.xy, float4(c * 0.25, 1.0));
}

// Ghosts: scale through the image center (negative = mirrored), tint (the color the
// lens coating reflects), weight (share of the light), defocus radius (fraction of the
// image height).
static const uint GHOSTS = 8;
static const float GHOST_SCALE[GHOSTS] = { -0.2, -0.45, -0.75, -1.1, -1.7, -2.6, 0.35, 0.6 };
static const float3 GHOST_TINT[GHOSTS] = {
    float3(0.9, 0.6, 1.0), float3(0.5, 1.0, 0.6), float3(1.0, 0.75, 0.4), float3(0.45, 0.85, 1.0),
    float3(1.0, 0.5, 0.85), float3(0.6, 1.0, 0.85), float3(1.0, 0.9, 0.55), float3(0.55, 0.65, 1.0),
};
static const float GHOST_WEIGHT[GHOSTS] = { 0.5, 1.0, 1.5, 1.0, 2.0, 2.5, 0.6, 1.2 };
static const float GHOST_RADIUS[GHOSTS] = { 0.012, 0.025, 0.04, 0.03, 0.06, 0.09, 0.02, 0.035 };
static const float HALO_RADIUS_BLUR = 0.02;

/// How strongly a source at `p` (UV) flares: lenses flare less for light from the edges,
/// and nothing comes from outside the image.
float sourceWeight(float2 p, float aspect) {
    if (any(p < 0.0) || any(p > 1.0)) return 0.0;
    float2 d = (p - 0.5) * float2(aspect, 1.0);
    return saturate(1.0 - length(d) / (0.5 * sqrt(aspect * aspect + 1.0)));
}

/// The image at `p`, blurred to radius `blur` (fraction of the height): blends the two
/// copies whose blur brackets it. Copy k blurs by about 2^k quarter-resolution texels.
float3 sampleBlurred(FlarePush pc, float2 p, float blur) {
    float w = sourceWeight(p, pc.aspect);
    if (w <= 0.0) return float3(0.0);
    float lod = clamp(log2(max(blur * float(pc.size.y), 1.0)), 0.0, 3.0);
    uint lo = uint(lod);
    uint hi = min(lo + 1u, 3u);
    float3 a = sampleTexture2DLevel(pc.levels[lo], SAMPLER, p, 0.0).rgb;
    float3 b = sampleTexture2DLevel(pc.levels[hi], SAMPLER, p, 0.0).rgb;
    return lerp(a, b, lod - float(lo)) * w;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csGhosts(uint3 id: SV_DispatchThreadID) {
    FlarePush pc = gPush;
    if (any(id.xy >= pc.size)) return;
    float2 uv = (float2(id.xy) + 0.5) / float2(pc.size);
    float2 fromCenter = uv - 0.5;
    float3 flare = float3(0.0);

    // A ghost of scale s puts the image of a source at p at 0.5 + s (p - 0.5): this pixel
    // shows the source at 0.5 + (uv - 0.5) / s, blurred to the ghost's defocus radius
    // (divided by |s| in source space). The ghost's light is spread over s² as much area.
    // Red and blue are scaled slightly differently (chromatic aberration).
    for (uint i = 0; i < GHOSTS; ++i) {
        float s = GHOST_SCALE[i];
        float3 scale = 1.0 / (s * float3(1.0 - pc.chromaticAberration, 1.0, 1.0 + pc.chromaticAberration));
        float blur = GHOST_RADIUS[i] / abs(s);
        float3 c;
        c.r = sampleBlurred(pc, 0.5 + fromCenter * scale.r, blur).r;
        c.g = sampleBlurred(pc, 0.5 + fromCenter * scale.g, blur).g;
        c.b = sampleBlurred(pc, 0.5 + fromCenter * scale.b, blur).b;
        flare += c * GHOST_TINT[i] * (GHOST_WEIGHT[i] / (s * s));
    }
    flare *= pc.ghostIntensity;

    // Halo: a source near the center lights a ring of haloRadius around it, so this pixel
    // shows the source haloRadius closer to the center (in square, aspect-corrected units).
    float2 d = fromCenter * float2(pc.aspect, 1.0);
    float len = length(d);
    if (len > 1e-4 && pc.haloIntensity > 0.0) {
        float2 dir = d / len;
        float3 radius = pc.haloRadius * float3(1.0 - pc.chromaticAberration, 1.0, 1.0 + pc.chromaticAberration);
        float2 toUv = 1.0 / float2(pc.aspect, 1.0);
        float3 halo;
        halo.r = sampleBlurred(pc, 0.5 + (d - dir * radius.r) * toUv, HALO_RADIUS_BLUR).r;
        halo.g = sampleBlurred(pc, 0.5 + (d - dir * radius.g) * toUv, HALO_RADIUS_BLUR).g;
        halo.b = sampleBlurred(pc, 0.5 + (d - dir * radius.b) * toUv, HALO_RADIUS_BLUR).b;
        flare += halo * pc.haloIntensity;
    }
    storeImage2D(pc.target, id.xy, float4(flare, 1.0));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csBlur(uint3 id: SV_DispatchThreadID) {
    FlarePush pc = gPush;
    if (any(id.xy >= pc.size)) return;
    float2 uv = (float2(id.xy) + 0.5) / float2(pc.size);
    float2 axis = pc.direction == 0u ? float2(pc.texel.x, 0.0) : float2(0.0, pc.texel.y);
    // 13-tap Gaussian (sigma ~ 3 texels) as 7 bilinear taps.
    static const float offsets[4] = { 0.0, 1.4117647, 3.2941176, 5.1764706 };
    static const float weights[4] = { 0.1964825, 0.2969069, 0.0944703, 0.0103813 };
    float3 c = sampleTexture2DLevel(pc.source, SAMPLER, uv, 0.0).rgb * weights[0];
    for (int i = 1; i < 4; ++i) {
        c += sampleTexture2DLevel(pc.source, SAMPLER, uv + axis * offsets[i], 0.0).rgb * weights[i];
        c += sampleTexture2DLevel(pc.source, SAMPLER, uv - axis * offsets[i], 0.0).rgb * weights[i];
    }
    storeImage2D(pc.target, id.xy, float4(c, 1.0));
}
