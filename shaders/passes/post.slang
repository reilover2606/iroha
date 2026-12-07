// Post-processing passes used by iroha::PostProcess. All are compute shaders.
//
// Entry points:
//   csTaa        temporal anti-aliasing resolve (8x8)
//   csHistogram  log2-luminance histogram of the HDR image (16x16)
//   csExposure   percentile-filtered average, auto-exposure adaptation (1 group of 256)
//   csTonemap    bloom blend, lens flare, spikes and dirt, exposure, tonemapping curve, display encoding (sRGB, HDR10
//                PQ or scRGB), dithering (8x8)
//   csFxaa       FXAA 3.11-style edge anti-aliasing on the display-encoded image (8x8)

import iroha.common;
import iroha.bindless;
import iroha.tonemap;
import iroha.display;
import iroha.postfx;

static const uint HISTOGRAM_BINS = 256;

typealias ExposureState = PostState;

// -- TAA ------------------------------------------------------------------------------

struct TaaPush {
    uint color;        // sampled: this frame's pre-exposed HDR color
    uint velocity;     // sampled: UV-space motion (current - previous)
    uint depth;        // sampled: reverse-Z depth
    uint history;      // sampled: last frame's TAA output
    uint output;       // storage: this frame's TAA output (next frame's history)
    uint linearClamp;  // sampler
    float feedback;    // weight of the history
    float historyScale;// this frame's pre-exposure / last frame's
    float clipGamma;
    uint reset;        // 1 = ignore the history
    uint2 size;
};

// A reversible tonemap: blending and clipping in this space keeps bright outliers from
// dominating (less flicker and ghosting around highlights).
float3 squash(float3 c) { return c / (1.0 + max(c.r, max(c.g, c.b))); }
float3 unsquash(float3 c) { return c / max(1.0 - max(c.r, max(c.g, c.b)), 1e-4); }

float3 rgbToYCoCg(float3 c) {
    return float3(dot(c, float3(0.25, 0.5, 0.25)), dot(c, float3(0.5, 0.0, -0.5)), dot(c, float3(-0.25, 0.5, -0.25)));
}
float3 yCoCgToRgb(float3 c) {
    return float3(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z);
}

/// Catmull-Rom filtered history from 5 bilinear taps (Jimenez); sharper than bilinear.
float3 sampleHistory(uint tex, uint smp, float2 uv, float2 size) {
    float2 pos = uv * size;
    float2 t1 = floor(pos - 0.5) + 0.5;
    float2 f = pos - t1;
    float2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    float2 w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    float2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    float2 w3 = f * f * (-0.5 + 0.5 * f);
    float2 w12 = w1 + w2;
    float2 t12 = (t1 + w2 / w12) / size;
    float2 t0 = (t1 - 1.0) / size;
    float2 t3 = (t1 + 2.0) / size;
    float3 sum = float3(0.0);
    float weight = 0.0;
    float w;
    w = w12.x * w0.y;  sum += sampleTexture2DLevel(tex, smp, float2(t12.x, t0.y), 0.0).rgb * w;  weight += w;
    w = w0.x * w12.y;  sum += sampleTexture2DLevel(tex, smp, float2(t0.x, t12.y), 0.0).rgb * w;  weight += w;
    w = w12.x * w12.y; sum += sampleTexture2DLevel(tex, smp, float2(t12.x, t12.y), 0.0).rgb * w; weight += w;
    w = w3.x * w12.y;  sum += sampleTexture2DLevel(tex, smp, float2(t3.x, t12.y), 0.0).rgb * w;  weight += w;
    w = w12.x * w3.y;  sum += sampleTexture2DLevel(tex, smp, float2(t12.x, t3.y), 0.0).rgb * w;  weight += w;
    return max(sum / weight, 0.0);
}

/// Move `history` toward the box center until it is inside the box (Playdead's clip).
float3 clipToBox(float3 boxMin, float3 boxMax, float3 history) {
    float3 center = 0.5 * (boxMax + boxMin);
    float3 extent = 0.5 * (boxMax - boxMin) + 1e-5;
    float3 v = history - center;
    float3 units = abs(v / extent);
    float m = max(units.x, max(units.y, units.z));
    return m > 1.0 ? center + v / m : history;
}

[[vk::push_constant]] ConstantBuffer<TaaPush> gTaa;

[shader("compute")]
[numthreads(8, 8, 1)]
void csTaa(uint3 id: SV_DispatchThreadID) {
    TaaPush pc = gTaa;
    if (any(id.xy >= pc.size)) return;
    int2 p = int2(id.xy);
    int2 last = int2(pc.size) - 1;

    // 3x3 neighborhood: color statistics and the closest depth (reverse-Z: largest).
    float3 current = float3(0.0);
    float3 m1 = float3(0.0);
    float3 m2 = float3(0.0);
    float3 boxMin = float3(1e9);
    float3 boxMax = float3(-1e9);
    float closest = -1.0;
    int2 closestPixel = p;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            int2 q = clamp(p + int2(x, y), int2(0), last);
            float3 c = rgbToYCoCg(squash(loadTexture2D(pc.color, q).rgb));
            if (x == 0 && y == 0) current = c;
            m1 += c;
            m2 += c * c;
            boxMin = min(boxMin, c);
            boxMax = max(boxMax, c);
            float d = loadTexture2D(pc.depth, q).r;
            if (d > closest) {
                closest = d;
                closestPixel = q;
            }
        }
    }

    float3 result = current;
    float2 size = float2(pc.size);
    float2 uv = (float2(p) + 0.5) / size;
    float2 prevUv = uv - loadTexture2D(pc.velocity, closestPixel).xy;
    if (pc.reset == 0u && all(prevUv >= 0.0) && all(prevUv <= 1.0)) {
        float3 mean = m1 / 9.0;
        float3 sigma = sqrt(max(m2 / 9.0 - mean * mean, 0.0));
        // Variance box, kept inside the min / max box of the neighborhood.
        float3 lo = max(mean - pc.clipGamma * sigma, boxMin);
        float3 hi = min(mean + pc.clipGamma * sigma, boxMax);
        float3 history = sampleHistory(pc.history, pc.linearClamp, prevUv, size) * pc.historyScale;
        history = clipToBox(lo, hi, rgbToYCoCg(squash(history)));
        result = lerp(current, history, pc.feedback);
    }
    float3 rgb = unsquash(max(yCoCgToRgb(result), 0.0));
    storeImage2D(pc.output, id.xy, float4(rgb, 1.0));
}

// -- Histogram and exposure -------------------------------------------------------------

struct HistogramPush {
    uint* histogram;      // HISTOGRAM_BINS counters
    uint source;          // sampled: pre-exposed HDR color
    float invPreExposure;
    float minLog2;        // luminance range of bins 1..255
    float rangeLog2;
    uint2 size;
};

[[vk::push_constant]] ConstantBuffer<HistogramPush> gHistogram;

groupshared uint gBins[HISTOGRAM_BINS];

uint binOf(float luminance, float minLog2, float rangeLog2) {
    if (luminance < exp2(minLog2)) return 0u;
    float t = saturate((log2(luminance) - minLog2) / rangeLog2);
    return 1u + uint(t * float(HISTOGRAM_BINS - 2));
}

[shader("compute")]
[numthreads(16, 16, 1)]
void csHistogram(uint3 id: SV_DispatchThreadID, uint index: SV_GroupIndex) {
    HistogramPush pc = gHistogram;
    gBins[index] = 0u;
    GroupMemoryBarrierWithGroupSync();
    if (all(id.xy < pc.size)) {
        float3 c = loadTexture2D(pc.source, int2(id.xy)).rgb * pc.invPreExposure;
        uint bin = binOf(luminance(max(c, 0.0)), pc.minLog2, pc.rangeLog2);
        InterlockedAdd(gBins[bin], 1u);
    }
    GroupMemoryBarrierWithGroupSync();
    uint count = gBins[index];
    if (count > 0u) InterlockedAdd(pc.histogram[index], count);
}

struct ExposurePush {
    ExposureState* state;
    uint* histogram;      // accumulated by csHistogram; cleared here for the next frame
    uint* lastHistogram;  // copy of this frame's counts (CPU readback)
    float minLog2;
    float rangeLog2;
    float lowPercentile;
    float highPercentile;
    float manualEv100;    // manual mode: camera EV100 minus compensation
    float compensation;
    float minEv100;
    float maxEv100;
    float deltaTime;      // seconds since the last frame
    float speedBrighter;
    float speedDarker;
    uint mode;            // 0 manual, 1 auto
    uint reset;           // 1 = jump to the target
};

[[vk::push_constant]] ConstantBuffer<ExposurePush> gExposure;

groupshared uint gCounts[HISTOGRAM_BINS];

[shader("compute")]
[numthreads(HISTOGRAM_BINS, 1, 1)]
void csExposure(uint index: SV_GroupIndex) {
    ExposurePush pc = gExposure;
    uint count = pc.histogram[index];
    gCounts[index] = count;
    pc.lastHistogram[index] = count;
    pc.histogram[index] = 0u; // ready for the next frame
    GroupMemoryBarrierWithGroupSync();
    if (index != 0u) return;

    float total = 0.0;
    for (uint b = 0; b < HISTOGRAM_BINS; ++b) total += float(gCounts[b]);
    // Average log2 luminance over the pixels between the two percentiles.
    float low = total * saturate(pc.lowPercentile);
    float high = total * saturate(max(pc.highPercentile, pc.lowPercentile));
    float below = 0.0;
    float sum = 0.0;
    float weight = 0.0;
    for (uint b = 0; b < HISTOGRAM_BINS; ++b) {
        float count = float(gCounts[b]);
        float lo = max(below, low);
        float hi = min(below + count, high);
        if (hi > lo) {
            float center = b == 0u ? pc.minLog2
                                   : pc.minLog2 + (float(b - 1u) + 0.5) / float(HISTOGRAM_BINS - 2) * pc.rangeLog2;
            sum += (hi - lo) * center;
            weight += hi - lo;
        }
        below += count;
    }
    float averageLuminance = weight > 0.0 ? exp2(sum / weight) : exp2(pc.minLog2);

    ExposureState* s = pc.state;
    float ev;
    if (pc.mode == 0u) {
        ev = pc.manualEv100;
    } else {
        // EV100 that exposes the average as middle grey (meter calibration K = 12.5).
        float target = clamp(log2(averageLuminance * 100.0 / 12.5), pc.minEv100, pc.maxEv100) - pc.compensation;
        if (pc.reset != 0u || s.initialized == 0u) {
            ev = target;
        } else {
            float previous = s.ev100;
            float speed = target > previous ? pc.speedBrighter : pc.speedDarker;
            ev = previous + (target - previous) * (1.0 - exp(-pc.deltaTime * speed));
        }
    }
    s.ev100 = ev;
    s.exposure = 1.0 / (1.2 * exp2(ev));
    s.averageLuminance = averageLuminance;
    s.initialized = 1u;
}

// -- Tonemap ------------------------------------------------------------------------------

static const uint TONEMAP_FLAG_DITHER = 1u;
static const uint TONEMAP_FLAG_PASSTHROUGH = 2u; // debug views: no exposure, no curve
static const uint TONEMAP_FLAG_BLOOM = 4u;
static const uint TONEMAP_FLAG_FLARE = 8u;
static const uint TONEMAP_FLAG_DIRT = 16u;
static const uint TONEMAP_FLAG_SPIKES = 32u;

struct TonemapPush {
    ExposureState* state;
    uint source;         // sampled: HDR (TAA output or scene color)
    uint target;         // storage: receives values encoded for `display` (display.slang)
    float invPreExposure;
    uint tonemapper;
    uint flags;
    uint frame;
    uint2 size;
    uint bloom;          // sampled: half-res bloom (sum of bloomLevels blurred levels)
    uint linearClamp;
    float bloomWeight;   // intensity / bloomLevels
    float bloomIntensity;
    uint display;        // DISPLAY_SDR, DISPLAY_HDR10 or DISPLAY_SCRGB
    float paperWhiteNits;
    float headroom;      // peak / paper white (1 in SDR)
    float ditherScale;   // one step of the target's quantization (0: no dither)
    uint flare;          // sampled: quarter-res lens flare (ghosts and halo)
    uint dirt;           // sampled: lens dirt mask (red channel)
    float dirtIntensity;
    float dirtThreshold; // exposed brightness above which bloom lights the dirt
    uint spikes;         // sampled: half-res diffraction spikes
    uint pad;
};

[[vk::push_constant]] ConstantBuffer<TonemapPush> gTonemap;

[shader("compute")]
[numthreads(8, 8, 1)]
void csTonemap(uint3 id: SV_DispatchThreadID) {
    TonemapPush pc = gTonemap;
    if (any(id.xy >= pc.size)) return;
    float3 c = loadTexture2D(pc.source, int2(id.xy)).rgb;
    if ((pc.flags & TONEMAP_FLAG_PASSTHROUGH) != 0u) {
        c = saturate(c);
    } else {
        float exposure = pc.state.exposure * pc.invPreExposure;
        float2 uv = (float2(id.xy) + 0.5) / float2(pc.size);
        float3 scattered = float3(0.0); // light that lights the lens dirt
        if ((pc.flags & TONEMAP_FLAG_BLOOM) != 0u) {
            // Energy-conserving blend: a little of every pixel's light is spread around.
            float3 bloom = sampleTexture2DLevel(pc.bloom, pc.linearClamp, uv, 0.0).rgb * pc.bloomWeight;
            c = c * (1.0 - pc.bloomIntensity) + bloom;
            // Only bloom from highlights (blurred brightness above the threshold) lights
            // the dirt, so a plain bright scene does not show the smudges.
            float l = luminance(bloom) * exposure;
            float limit = pc.dirtThreshold * pc.bloomIntensity;
            scattered = l > limit ? bloom * (1.0 - limit / l) : float3(0.0);
        }
        if ((pc.flags & TONEMAP_FLAG_FLARE) != 0u) {
            float3 flare = sampleTexture2DLevel(pc.flare, pc.linearClamp, uv, 0.0).rgb;
            c += flare;
            scattered += flare;
        }
        if ((pc.flags & TONEMAP_FLAG_SPIKES) != 0u) {
            float3 spikes = sampleTexture2DLevel(pc.spikes, pc.linearClamp, uv, 0.0).rgb;
            c += spikes;
            scattered += spikes;
        }
        if ((pc.flags & TONEMAP_FLAG_DIRT) != 0u) {
            float dirt = sampleTexture2DLevel(pc.dirt, pc.linearClamp, uv, 0.0).r;
            c += scattered * (dirt * pc.dirtIntensity);
        }
        c = tonemapHdr(c * exposure, pc.tonemapper, pc.headroom);
    }
    float3 e = encodeDisplay(c, pc.display, pc.paperWhiteNits);
    if ((pc.flags & TONEMAP_FLAG_DITHER) != 0u && pc.ditherScale > 0.0) {
        e += (interleavedGradientNoise(float2(id.xy), pc.frame) - 0.5) * pc.ditherScale;
    }
    e = pc.display == DISPLAY_SCRGB ? max(e, 0.0) : saturate(e);
    storeImage2D(pc.target, id.xy, float4(e, 1.0));
}

// -- FXAA -------------------------------------------------------------------------------

struct FxaaPush {
    uint source;      // sampled: display-encoded image (csTonemap output)
    uint target;      // storage
    uint linearClamp; // sampler
    uint display;     // DISPLAY_*: how to get a perceptual luma from the source
    uint2 size;
};

[[vk::push_constant]] ConstantBuffer<FxaaPush> gFxaa;

float lumaAt(FxaaPush pc, float2 uv) {
    return perceptualLuma(sampleTexture2DLevel(pc.source, pc.linearClamp, uv, 0.0).rgb, pc.display);
}

float lumaAtPixel(FxaaPush pc, int2 p) {
    return perceptualLuma(loadTexture2D(pc.source, clamp(p, int2(0), int2(pc.size) - 1)).rgb, pc.display);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csFxaa(uint3 id: SV_DispatchThreadID) {
    FxaaPush pc = gFxaa;
    if (any(id.xy >= pc.size)) return;
    int2 p = int2(id.xy);
    float2 inv = 1.0 / float2(pc.size);
    float2 uv = (float2(p) + 0.5) * inv;
    float4 center = loadTexture2D(pc.source, p);

    float lumaM = perceptualLuma(center.rgb, pc.display);
    float lumaN = lumaAtPixel(pc, p + int2(0, -1));
    float lumaS = lumaAtPixel(pc, p + int2(0, 1));
    float lumaW = lumaAtPixel(pc, p + int2(-1, 0));
    float lumaE = lumaAtPixel(pc, p + int2(1, 0));
    float rangeMax = max(max(lumaN, lumaS), max(lumaW, max(lumaE, lumaM)));
    float rangeMin = min(min(lumaN, lumaS), min(lumaW, min(lumaE, lumaM)));
    float range = rangeMax - rangeMin;
    if (range < max(0.0312, rangeMax * 0.125)) {
        storeImage2D(pc.target, id.xy, center);
        return;
    }

    float lumaNW = lumaAtPixel(pc, p + int2(-1, -1));
    float lumaNE = lumaAtPixel(pc, p + int2(1, -1));
    float lumaSW = lumaAtPixel(pc, p + int2(-1, 1));
    float lumaSE = lumaAtPixel(pc, p + int2(1, 1));

    // Sub-pixel aliasing amount from the 3x3 average.
    float average = (2.0 * (lumaN + lumaS + lumaW + lumaE) + (lumaNW + lumaNE + lumaSW + lumaSE)) / 12.0;
    float subpix = saturate(abs(average - lumaM) / range);
    subpix = (-2.0 * subpix + 3.0) * subpix * subpix;
    subpix = subpix * subpix * 0.75;

    // Edge orientation.
    float edgeH = abs(-2.0 * lumaW + lumaNW + lumaSW) + 2.0 * abs(-2.0 * lumaM + lumaN + lumaS) +
                  abs(-2.0 * lumaE + lumaNE + lumaSE);
    float edgeV = abs(-2.0 * lumaS + lumaSW + lumaSE) + 2.0 * abs(-2.0 * lumaM + lumaW + lumaE) +
                  abs(-2.0 * lumaN + lumaNW + lumaNE);
    bool horizontal = edgeH >= edgeV; // the edge runs along x: step across it in y

    float luma1 = horizontal ? lumaN : lumaW;
    float luma2 = horizontal ? lumaS : lumaE;
    float gradient1 = abs(luma1 - lumaM);
    float gradient2 = abs(luma2 - lumaM);
    bool towards1 = gradient1 >= gradient2;
    float stepLength = horizontal ? inv.y : inv.x;
    float lumaLocalAverage;
    if (towards1) {
        stepLength = -stepLength;
        lumaLocalAverage = 0.5 * (luma1 + lumaM);
    } else {
        lumaLocalAverage = 0.5 * (luma2 + lumaM);
    }
    float gradientScaled = 0.25 * max(gradient1, gradient2);

    // Walk along the edge in both directions until its end.
    float2 edgeUv = uv;
    if (horizontal) edgeUv.y += stepLength * 0.5; else edgeUv.x += stepLength * 0.5;
    float2 offset = horizontal ? float2(inv.x, 0.0) : float2(0.0, inv.y);
    const float steps[6] = { 1.0, 1.5, 2.0, 2.0, 4.0, 12.0 };
    float2 uvN = edgeUv - offset * steps[0];
    float2 uvP = edgeUv + offset * steps[0];
    float endN = lumaAt(pc, uvN) - lumaLocalAverage;
    float endP = lumaAt(pc, uvP) - lumaLocalAverage;
    bool doneN = abs(endN) >= gradientScaled;
    bool doneP = abs(endP) >= gradientScaled;
    for (int i = 1; i < 6 && !(doneN && doneP); ++i) {
        if (!doneN) {
            uvN -= offset * steps[i];
            endN = lumaAt(pc, uvN) - lumaLocalAverage;
            doneN = abs(endN) >= gradientScaled;
        }
        if (!doneP) {
            uvP += offset * steps[i];
            endP = lumaAt(pc, uvP) - lumaLocalAverage;
            doneP = abs(endP) >= gradientScaled;
        }
    }
    float distN = horizontal ? uv.x - uvN.x : uv.y - uvN.y;
    float distP = horizontal ? uvP.x - uv.x : uvP.y - uv.y;
    bool closerN = distN < distP;
    float dist = min(distN, distP);
    float spanLength = distN + distP;
    bool centerBelow = lumaM - lumaLocalAverage < 0.0;
    bool goodSpan = ((closerN ? endN : endP) < 0.0) != centerBelow;
    float pixelOffset = goodSpan ? 0.5 - dist / spanLength : 0.0;
    pixelOffset = max(pixelOffset, subpix);

    float2 finalUv = uv;
    if (horizontal) finalUv.y += pixelOffset * stepLength; else finalUv.x += pixelOffset * stepLength;
    float3 color = sampleTexture2DLevel(pc.source, pc.linearClamp, finalUv, 0.0).rgb;
    storeImage2D(pc.target, id.xy, float4(color, 1.0));
}
