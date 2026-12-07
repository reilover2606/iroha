// Oklab (Björn Ottosson, 2020): a perceptual color space where Euclidean distances and
// straight lines match how different colors look much better than in RGB. L is
// lightness (0 black, 1 white), a and b are the green-red and blue-yellow axes. LCh is
// its cylindrical form (lightness, chroma, hue angle in radians).
module oklab;

/// Linear sRGB (Rec.709 primaries, D65) -> Oklab.
public float3 linearSrgbToOklab(float3 c) {
    float l = 0.4122214708 * c.r + 0.5363325363 * c.g + 0.0514459929 * c.b;
    float m = 0.2119034982 * c.r + 0.6806995451 * c.g + 0.1073969566 * c.b;
    float s = 0.0883024619 * c.r + 0.2817188376 * c.g + 0.6299787005 * c.b;
    float3 lms = sign(float3(l, m, s)) * pow(abs(float3(l, m, s)), 1.0 / 3.0);
    return float3(0.2104542553 * lms.x + 0.7936177850 * lms.y - 0.0040720468 * lms.z,
                  1.9779984951 * lms.x - 2.4285922050 * lms.y + 0.4505937099 * lms.z,
                  0.0259040371 * lms.x + 0.7827717662 * lms.y - 0.8086757660 * lms.z);
}

/// Oklab -> linear sRGB (may leave [0, 1] for colors outside the sRGB gamut).
public float3 oklabToLinearSrgb(float3 c) {
    float l = c.x + 0.3963377774 * c.y + 0.2158037573 * c.z;
    float m = c.x - 0.1055613458 * c.y - 0.0638541728 * c.z;
    float s = c.x - 0.0894841775 * c.y - 1.2914855480 * c.z;
    l = l * l * l;
    m = m * m * m;
    s = s * s * s;
    return float3(4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
                  -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
                  -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s);
}

/// Oklab -> LCh (lightness, chroma, hue in radians).
public float3 oklabToLch(float3 c) { return float3(c.x, length(c.yz), atan2(c.z, c.y)); }

/// LCh -> Oklab.
public float3 lchToOklab(float3 c) { return float3(c.x, c.y * cos(c.z), c.y * sin(c.z)); }
