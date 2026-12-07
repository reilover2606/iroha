// Display encodings (see engine/include/iroha/render/display.hpp): from display-linear
// Rec.709, where 1.0 is paper white, to the values a swapchain of each mode expects.
module display;

import iroha.common;

public static const uint DISPLAY_SDR = 0;   // sRGB-encoded Rec.709, 0..1
public static const uint DISPLAY_HDR10 = 1; // PQ-encoded Rec.2020, 0..1 = 0..10000 nits
public static const uint DISPLAY_SCRGB = 2; // linear Rec.709, 1.0 = 80 nits

/// Rec.709 -> Rec.2020 primaries (linear, D65), BT.2087.
public float3 rec709ToRec2020(float3 c) {
    const float3x3 m = float3x3(0.627403896, 0.329283039, 0.043313065,
                                0.069097289, 0.919540395, 0.011362316,
                                0.016391439, 0.088013308, 0.895595253);
    return mul(m, c);
}

/// Rec.2020 -> Rec.709 primaries (linear, D65).
public float3 rec2020ToRec709(float3 c) {
    const float3x3 m = float3x3(1.660491002, -0.587641138, -0.072849864,
                                -0.124550474, 1.132899897, -0.008349423,
                                -0.018150763, -0.100578898, 1.118729661);
    return mul(m, c);
}

static const float PQ_M1 = 2610.0 / 16384.0;
static const float PQ_M2 = 2523.0 / 4096.0 * 128.0;
static const float PQ_C1 = 3424.0 / 4096.0;
static const float PQ_C2 = 2413.0 / 4096.0 * 32.0;
static const float PQ_C3 = 2392.0 / 4096.0 * 32.0;

/// SMPTE ST 2084 inverse EOTF: linear light (1.0 = 10000 nits) -> PQ signal 0..1.
public float3 pqEncode(float3 y) {
    float3 p = pow(saturate(y), PQ_M1);
    return pow((PQ_C1 + PQ_C2 * p) / (1.0 + PQ_C3 * p), PQ_M2);
}

/// SMPTE ST 2084 EOTF: PQ signal 0..1 -> linear light (1.0 = 10000 nits).
public float3 pqDecode(float3 e) {
    float3 p = pow(saturate(e), 1.0 / PQ_M2);
    return pow(max(p - PQ_C1, 0.0) / (PQ_C2 - PQ_C3 * p), 1.0 / PQ_M1);
}

/// Display-linear Rec.709 (1.0 = paper white) -> the encoding of `mode`.
public float3 encodeDisplay(float3 c, uint mode, float paperWhiteNits) {
    c = max(c, 0.0);
    switch (mode) {
    case DISPLAY_HDR10: return pqEncode(rec709ToRec2020(c) * (paperWhiteNits / 10000.0));
    case DISPLAY_SCRGB: return c * (paperWhiteNits / 80.0);
    default: return linearToSrgb(saturate(c));
    }
}

/// The encoding of `mode` -> display-linear Rec.709 (1.0 = paper white; may exceed 1).
public float3 decodeDisplay(float3 e, uint mode, float paperWhiteNits) {
    switch (mode) {
    case DISPLAY_HDR10: return max(rec2020ToRec709(pqDecode(e) * (10000.0 / paperWhiteNits)), 0.0);
    case DISPLAY_SCRGB: return max(e * (80.0 / paperWhiteNits), 0.0);
    default: return srgbToLinear(saturate(e));
    }
}

/// A perceptual luma (0..1) of encoded values, for edge detection (FXAA): the encoded
/// value itself for SDR and HDR10, PQ of the luminance for linear scRGB.
public float perceptualLuma(float3 e, uint mode) {
    if (mode == DISPLAY_SCRGB) return pqEncode(float3(luminance(max(e, 0.0)) * (80.0 / 10000.0))).x;
    return dot(e, float3(0.299, 0.587, 0.114));
}
