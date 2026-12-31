// iroha shader library: shared constants and helpers.
// Import from any shader with:  import iroha.common;

module common;

public static const float PI = 3.14159265358979323846;
public static const float TWO_PI = 6.28318530717958647692;
public static const float INV_PI = 0.31830988618379067154;

/// Linear [0,1] -> sRGB transfer function (per channel).
public float3 linearToSrgb(float3 c) {
    float3 lo = c * 12.92;
    float3 hi = 1.055 * pow(max(c, 0.0), 1.0 / 2.4) - 0.055;
    return select(c <= 0.0031308, lo, hi);
}

/// sRGB -> linear transfer function (per channel).
public float3 srgbToLinear(float3 c) {
    float3 lo = c / 12.92;
    float3 hi = pow((max(c, 0.0) + 0.055) / 1.055, 2.4);
    return select(c <= 0.04045, lo, hi);
}

/// Largest component.
public float max3(float3 v) {
    return max(v.x, max(v.y, v.z));
}

/// `v` modulo `n` (> 0): 0 to n - 1, for negative `v` too. Not `%` alone: Vulkan leaves its result
/// undefined where a side is negative, and NVIDIA's is then the remainder of the unsigned number.
public int3 wrapped(int3 v, int3 n) {
    int3 m = select(v < 0, -1 - v, v) % n;
    return select(v < 0, n - 1 - m, m);
}

/// Rec.709 luminance of a linear color.
public float luminance(float3 c) {
    return dot(c, float3(0.2126, 0.7152, 0.0722));
}
