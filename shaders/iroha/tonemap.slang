// Display transforms: tonemapping curves from exposed scene-referred linear Rec.709 to
// display-referred linear Rec.709 in [0, 1] (SDR), or in [0, headroom] for HDR displays,
// where 1.0 is paper white and headroom = peak / paper white. Used by passes/post.slang.
module tonemap;

import iroha.common;

public static const uint TONEMAP_NONE = 0;
public static const uint TONEMAP_REINHARD = 1;
public static const uint TONEMAP_ACES = 2;
public static const uint TONEMAP_AGX = 3;
public static const uint TONEMAP_KHRONOS_NEUTRAL = 4;

/// Reinhard on luminance (keeps hue and saturation).
public float3 tonemapReinhard(float3 c) {
    return c / (1.0 + luminance(c));
}

/// ACES RRT + ODT for an sRGB display, Stephen Hill's fit ("BakingLab").
public float3 tonemapAces(float3 c) {
    // sRGB -> XYZ -> D65_2_D60 -> AP1 -> RRT_SAT
    const float3x3 inputMat = float3x3(0.59719, 0.35458, 0.04823,
                                       0.07600, 0.90834, 0.01566,
                                       0.02840, 0.13383, 0.83777);
    // ODT_SAT -> XYZ -> D60_2_D65 -> sRGB
    const float3x3 outputMat = float3x3(1.60475, -0.53108, -0.07367,
                                        -0.10208, 1.10813, -0.00605,
                                        -0.00327, -0.07276, 1.07602);
    c = mul(inputMat, c);
    float3 a = c * (c + 0.0245786) - 0.000090537;
    float3 b = c * (0.983729 * c + 0.4329510) + 0.238081;
    return saturate(mul(outputMat, a / b));
}

// AgX (Troy Sobotka), with Benjamin Wrensch's 6th-order fit of the base contrast curve.
float3 agxContrast(float3 x) {
    float3 x2 = x * x;
    float3 x4 = x2 * x2;
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}

public float3 tonemapAgx(float3 c) {
    // Rows of these matrices are the columns of the reference (GLSL) ones, hence mul(v, M).
    const float3x3 inset = float3x3(0.842479062253094, 0.0423282422610123, 0.0423756549057051,
                                    0.0784335999999992, 0.878468636469772, 0.0784336,
                                    0.0792237451477643, 0.0791661274605434, 0.879142973793104);
    const float3x3 outset = float3x3(1.19687900512017, -0.0528968517574562, -0.0529716355144438,
                                     -0.0980208811401368, 1.15190312990417, -0.0980434501171241,
                                     -0.0990297440797205, -0.0989611768448433, 1.15107367264116);
    const float minEv = -12.47393;
    const float maxEv = 4.026069;
    c = mul(max(c, 1e-10), inset);
    c = clamp(log2(c), minEv, maxEv);
    c = (c - minEv) / (maxEv - minEv);
    c = agxContrast(c);
    c = mul(c, outset);
    return saturate(pow(max(c, 0.0), 2.2)); // the curve outputs display-encoded values
}

/// Khronos PBR Neutral (https://github.com/KhronosGroup/ToneMapping), compressing toward
/// `white` instead of 1.0 for HDR displays (white = 1 is the reference curve).
public float3 tonemapKhronosNeutral(float3 c, float white = 1.0) {
    const float startCompression = 0.8 - 0.04;
    const float desaturation = 0.15;
    float x = min(c.r, min(c.g, c.b));
    float offset = x < 0.08 ? x - 6.25 * x * x : 0.04;
    c -= offset;
    float peak = max(c.r, max(c.g, c.b));
    if (peak < startCompression) return c;
    float d = white - startCompression;
    float newPeak = white - d * d / (peak + d - startCompression);
    c *= newPeak / peak;
    float g = 1.0 - 1.0 / (desaturation * (peak - newPeak) + 1.0);
    return lerp(c, float3(newPeak), g);
}

public float3 tonemap(float3 c, uint op) {
    c = max(c, 0.0);
    switch (op) {
    case TONEMAP_REINHARD: return tonemapReinhard(c);
    case TONEMAP_ACES: return tonemapAces(c);
    case TONEMAP_AGX: return tonemapAgx(c);
    case TONEMAP_KHRONOS_NEUTRAL: return saturate(tonemapKhronosNeutral(c));
    default: return saturate(c);
    }
}

/// Range-aware tonemapping for HDR displays: like tonemap() but with output up to
/// `headroom` (peak / paper white, >= 1). Reinhard, Khronos Neutral and None have exact
/// peak-aware forms that equal the SDR curves at headroom 1. ACES and AgX are fits of SDR
/// curves: their result is kept, and luminance above scene white (1.0) is expanded
/// smoothly into the extra range, so mid-tones look the same as in SDR and highlights get
/// brighter instead of clipping.
public float3 tonemapHdr(float3 c, uint op, float headroom) {
    c = max(c, 0.0);
    if (headroom <= 1.0001) return tonemap(c, op);
    switch (op) {
    case TONEMAP_NONE: return min(c, headroom);
    case TONEMAP_REINHARD: return min(c / (1.0 + luminance(c) / headroom), headroom);
    case TONEMAP_KHRONOS_NEUTRAL: return clamp(tonemapKhronosNeutral(c, headroom), 0.0, headroom);
    default: break;
    }
    float3 sdr = tonemap(c, op);
    float ySdr = luminance(sdr);
    float x = max(luminance(c) - 1.0, 0.0);
    float h = headroom - 1.0;
    // 0 at scene white with zero slope, approaching 1 for very bright highlights.
    float expansion = h * x * x / (x * x + headroom * x + headroom);
    if (ySdr <= 1e-6) return sdr;
    return min(sdr * ((ySdr + expansion) / ySdr), headroom);
}

/// Interleaved gradient noise (Jimenez) in [0, 1), varied per frame.
public float interleavedGradientNoise(float2 pixel, uint frame) {
    pixel += 5.588238 * float(frame & 63u);
    return frac(52.9829189 * frac(dot(pixel, float2(0.06711056, 0.00583715))));
}
