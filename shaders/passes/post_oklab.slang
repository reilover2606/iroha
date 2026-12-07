// Color grading in Oklab, used by iroha::PostProcess (compute), right after the tonemap
// pass (before FXAA and color quantization).
//
// The tonemapped image (display-encoded, in an FP16 intermediate so grading does not
// stretch 8-bit steps into bands) is decoded to display-linear Rec.709 (1 = paper white),
// converted to Oklab and adjusted there: lightness and contrast on L, chroma, vibrance
// and hue in LCh, tints on a and b. Because Oklab separates lightness from color
// perceptually, raising chroma does not brighten or darken a color and turning the hue
// keeps its lightness, which RGB/HSV adjustments do not.
//
// Colors pushed outside what the display can show (above its peak, or outside the sRGB
// gamut) are brought back by lowering chroma at the same lightness and hue, or clipped per
// channel if gamut mapping is off. The result is encoded for the display again, with the
// anti-banding dither the tonemap pass would otherwise have added.

import iroha.common;
import iroha.bindless;
import iroha.display;
import iroha.oklab;
import iroha.tonemap;

static const uint OKLAB_FLAG_DITHER = 1u;
static const uint OKLAB_FLAG_GAMUT_MAP = 2u;

// Vectors are kept on 16-byte offsets (see post_spikes.slang).
struct OklabPush {
    uint source;          // sampled: display-encoded tonemapped image (FP16)
    uint target;          // storage
    uint2 size;
    uint display;         // DISPLAY_*
    uint flags;           // OKLAB_FLAG_*
    uint frame;
    float paperWhiteNits;
    float lightness;      // L multiplier
    float contrast;       // power around the pivot
    float pivot;          // L that contrast keeps
    float chroma;         // C multiplier
    float vibrance;       // extra chroma for muted colors
    float hueShift;       // radians
    float maxValue;       // brightest display-linear value (peak / paper white; 1 in SDR)
    float ditherScale;    // one step of the target's quantization (0: no dither)
    float4 tint;          // xy: a, b offset everywhere (times L)
    float4 splitTone;     // xy: a, b in the shadows, zw: in the highlights (times L)
};

[[vk::push_constant]] ConstantBuffer<OklabPush> gPush;

bool inGamut(float3 rgb, float maxValue) {
    return all(rgb >= -1e-4) && all(rgb <= maxValue * (1.0 + 1e-4));
}

/// Oklab -> linear Rec.709 inside [0, maxValue]: lightness clamped to the display's
/// range, then chroma lowered (bisection) until the color fits, keeping lightness and
/// hue. A grey of any lightness in range always fits, so the search always ends inside.
float3 gamutMap(float3 lab, float maxValue) {
    lab.x = clamp(lab.x, 0.0, pow(maxValue, 1.0 / 3.0));
    float3 rgb = oklabToLinearSrgb(lab);
    if (inGamut(rgb, maxValue)) return rgb;
    float lo = 0.0;
    float hi = 1.0;
    for (uint i = 0u; i < 12u; ++i) {
        float mid = 0.5 * (lo + hi);
        if (inGamut(oklabToLinearSrgb(float3(lab.x, lab.yz * mid)), maxValue)) lo = mid;
        else hi = mid;
    }
    return clamp(oklabToLinearSrgb(float3(lab.x, lab.yz * lo)), 0.0, maxValue);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csOklab(uint3 id: SV_DispatchThreadID) {
    OklabPush pc = gPush;
    if (any(id.xy >= pc.size)) return;
    float3 e = loadTexture2D(pc.source, int2(id.xy)).rgb;
    float3 c = decodeDisplay(e, pc.display, pc.paperWhiteNits);
    float3 lch = oklabToLch(linearSrgbToOklab(c));

    // Lightness: scale, then a power curve through the pivot (black stays black).
    float l = max(lch.x * pc.lightness, 0.0);
    if (pc.contrast != 1.0) l = pc.pivot * pow(l / pc.pivot, pc.contrast);
    // Chroma: scale, plus vibrance, which favors colors that were muted to begin with.
    float muted = 1.0 - saturate(lch.y / 0.25);
    float chroma = max(lch.y * pc.chroma * (1.0 + pc.vibrance * muted), 0.0);
    float3 lab = lchToOklab(float3(l, chroma, lch.z + pc.hueShift));
    // Tints, in proportion to lightness so black stays neutral; shadows and highlights
    // blend over the display's lightness range.
    float t = smoothstep(0.0, 1.0, l / pow(pc.maxValue, 1.0 / 3.0));
    lab.yz += l * (pc.tint.xy + lerp(pc.splitTone.xy, pc.splitTone.zw, t));

    c = (pc.flags & OKLAB_FLAG_GAMUT_MAP) != 0u ? gamutMap(lab, pc.maxValue)
                                                : clamp(oklabToLinearSrgb(lab), 0.0, pc.maxValue);
    e = encodeDisplay(c, pc.display, pc.paperWhiteNits);
    if ((pc.flags & OKLAB_FLAG_DITHER) != 0u && pc.ditherScale > 0.0) {
        e += (interleavedGradientNoise(float2(id.xy), pc.frame) - 0.5) * pc.ditherScale;
    }
    e = pc.display == DISPLAY_SCRGB ? max(e, 0.0) : saturate(e);
    storeImage2D(pc.target, id.xy, float4(e, 1.0));
}
