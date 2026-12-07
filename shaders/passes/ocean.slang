// FFT ocean (Ocean in C++): Tessendorf's statistical waves in cascades of square tiles.
//
// Frequency space is indexed with the zero frequency in the middle: texel (i, j) holds
// wavevector k = 2 pi (i - N/2, j - N/2) / patchSize. Every cascade keeps only the
// wavenumbers in its [cutLow, cutHigh) band.
//
// Entry points (OceanPush; z of the dispatch = cascade, or layer for the FFT):
//   csSpectrum  initial amplitudes h0(k) from the JONSWAP spectrum with directional
//               spreading around the wind (Horvath 2015), times Gaussian noise; and the
//               angular frequency of each k (finite depth dispersion, rounded to the
//               repeat period). Run when the wind or the spectrum's settings change.
//   csEvolve    the spectrum at time t, h(k) = h0(k) e^(-i w t) + conj(h0(-k)) e^(i w t),
//               and the spectra of the displacement and derivative fields, packed two
//               real fields per complex number (A + iB) in two RGBA32F layers per cascade
//   csFft       inverse FFT of one row (direction 0) or column (1) of one layer: radix 2,
//               in groupshared memory, both complex numbers of each texel at once
//   csAssemble  the fields from the transformed layers: displacement (dx, dy, dz) and
//               derivatives, the Jacobian of the horizontal displacement, and foam that
//               builds where it drops below the threshold and decays over time

import iroha.common;
import iroha.bindless;

public struct OceanParams {
    float4 patchSize;
    float4 cutLow;       // wavenumbers (rad/m) each cascade keeps: [cutLow, cutHigh)
    float4 cutHigh;
    uint4 displacement;  // storage: (dx, dy, dz, foam) per cascade
    uint4 derivatives;   // storage: (dh/dx, dh/dz, dDx/dx, dDz/dz) per cascade
    float windSpeed;     // m/s
    float windAngle;     // radians, direction the wind blows toward (atan2(z, x))
    float fetch;         // m
    float depth;         // m
    float gravity;
    float alpha;         // JONSWAP energy scale
    float peakOmega;     // JONSWAP peak angular frequency
    float gamma;         // peak enhancement
    float swell;
    float shortWavesFade; // m
    float amplitude;
    float choppiness;
    float time;          // seconds, wrapped to the repeat period
    float dt;            // seconds since the last frame (foam decay)
    float omegaQuantum;  // 2 pi / repeat period
    uint seed;
    float foamThreshold;
    float foamDecay;     // 1/s
    float foamIntensity;
    uint size;           // N
    uint logSize;        // log2(N)
    uint cascadeCount;
    uint spectrum;       // storage RGBA32F array (one layer per cascade): h0 (xy), w (z)
    uint fft;            // storage RGBA32F array (two layers per cascade)
    float tailOmega;     // above it the spectrum falls as w^-4 (Toba), not w^-5
    uint pad0, pad1, pad2;
};

struct OceanPush {
    OceanParams* params;
    uint direction;      // csFft: 0 = rows, 1 = columns
    uint pad;
};

[[vk::push_constant]] ConstantBuffer<OceanPush> gPush;

float2 cmul(float2 a, float2 b) { return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
float2 conj(float2 a) { return float2(a.x, -a.y); }

uint hash(uint x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

/// Two independent standard normal numbers for a texel (Box-Muller).
float2 gaussian(uint2 texel, uint cascade, uint seed) {
    uint h = hash(texel.x + hash(texel.y + hash(cascade + hash(seed))));
    uint h2 = hash(h ^ 0x9e3779b9u);
    float u1 = (float(h >> 8) + 1.0) / 16777217.0; // (0, 1]
    float u2 = float(h2 >> 8) / 16777216.0;
    float r = sqrt(-2.0 * log(u1));
    return float2(r * cos(TWO_PI * u2), r * sin(TWO_PI * u2));
}

/// Kitaigorodskii depth attenuation (the TMA correction of JONSWAP).
float tmaCorrection(float omega, float g, float depth) {
    float omegaH = omega * sqrt(depth / g);
    if (omegaH <= 1.0) return 0.5 * omegaH * omegaH;
    if (omegaH < 2.0) return 1.0 - 0.5 * (2.0 - omegaH) * (2.0 - omegaH);
    return 1.0;
}

/// JONSWAP frequency spectrum (TMA-corrected for depth), with Toba's w^-4 range for the
/// short waves past tailOmega, where the wind sets their energy.
float jonswap(OceanParams p, float omega) {
    float sigma = omega <= p.peakOmega ? 0.07 : 0.09;
    float d = omega - p.peakOmega;
    float r = exp(-d * d / (2.0 * sigma * sigma * p.peakOmega * p.peakOmega));
    float inv = 1.0 / omega;
    float ratio = p.peakOmega * inv;
    return tmaCorrection(omega, p.gravity, p.depth) * p.alpha * p.gravity * p.gravity * pow(inv, 5.0) *
           exp(-1.25 * ratio * ratio * ratio * ratio) * pow(max(p.gamma, 1.0), r) * max(1.0, omega / p.tailOmega);
}

/// Normalization of the cosine-2s spread, so that it integrates to 1 over the circle
/// (polynomial fits of Gamma(s + 1) / (2 sqrt(pi) Gamma(s + 1/2)), Horvath 2015).
float spreadNormalization(float s) {
    float s2 = s * s, s3 = s2 * s, s4 = s3 * s;
    if (s < 5.0) return -0.000564 * s4 + 0.00776 * s3 - 0.044 * s2 + 0.192 * s + 0.163;
    return -4.80e-08 * s4 + 1.07e-05 * s3 - 9.53e-04 * s2 + 5.90e-02 * s + 3.93e-01;
}

/// Directional spread around the wind: narrow near the spectral peak, wider away from
/// it (Mitsuyasu / Hasselmann), narrowed further by swell.
float directionalSpread(OceanParams p, float theta, float omega) {
    float ratio = omega / p.peakOmega;
    float s = omega > p.peakOmega ? 9.77 * pow(ratio, -2.5) : 6.97 * pow(ratio, 5.0);
    s += 16.0 * tanh(min(ratio, 20.0)) * p.swell * p.swell;
    return spreadNormalization(s) * pow(abs(cos(0.5 * theta)), 2.0 * s);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csSpectrum(uint3 id: SV_DispatchThreadID) {
    OceanParams p = *gPush.params;
    uint n = p.size;
    if (any(id.xy >= uint2(n)) || id.z >= p.cascadeCount) return;
    uint c = id.z;
    float size = p.patchSize[c];
    float deltaK = TWO_PI / size;
    float2 k = (float2(id.xy) - float(n / 2)) * deltaK;
    float kl = length(k);
    float4 result = float4(0.0);
    if (kl >= p.cutLow[c] && kl < p.cutHigh[c] && kl > 1e-6) {
        // Finite depth dispersion: w = sqrt(g k tanh(k d)).
        float kd = min(kl * p.depth, 20.0);
        float th = tanh(kd);
        float ch = cosh(kd);
        float omega = sqrt(p.gravity * kl * th);
        float dOmegadk = p.gravity * (p.depth * kl / (ch * ch) * (kd < 20.0 ? 1.0 : 0.0) + th) / (2.0 * omega);
        float theta = atan2(k.y, k.x) - p.windAngle;
        float spectrum = jonswap(p, omega) * directionalSpread(p, theta, omega) *
                         exp(-p.shortWavesFade * p.shortWavesFade * kl * kl);
        // The wavenumber spectrum S(k) = S(w) dw/dk / k over a cell of deltaK²: its share of
        // the height variance. Each mode carries half of it (the conjugate term of -k adds
        // the other half), and the gaussian's two components have unit variance each.
        float amplitude = 0.5 * sqrt(spectrum * abs(dOmegadk) / kl * deltaK * deltaK) * p.amplitude;
        float2 h0 = gaussian(id.xy, c, p.seed) * amplitude;
        // Round the frequency to the repeat period: the sea loops seamlessly.
        float quantized = p.omegaQuantum > 0.0 ? floor(omega / p.omegaQuantum) * p.omegaQuantum : omega;
        result = float4(h0, quantized, 0.0);
    }
    storeImage2DArray(p.spectrum, uint3(id.xy, c), result);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csEvolve(uint3 id: SV_DispatchThreadID) {
    OceanParams p = *gPush.params;
    uint n = p.size;
    if (any(id.xy >= uint2(n)) || id.z >= p.cascadeCount) return;
    uint c = id.z;
    float4 s = loadImage2DArray(p.spectrum, uint3(id.xy, c));
    float4 sm = loadImage2DArray(p.spectrum, uint3((n - id.xy) % n, c)); // -k
    float2 k = (float2(id.xy) - float(n / 2)) * (TWO_PI / p.patchSize[c]);
    float kl = max(length(k), 1e-6);
    float phase = s.z * p.time;
    float2 e = float2(cos(phase), sin(phase));
    // h0(k) e^(-i w t) travels along +k (downwind); the conjugate term keeps the field real.
    float2 h = cmul(s.xy, conj(e)) + cmul(conj(sm.xy), e);
    float2 ih = float2(-h.y, h.x);
    float2 dx = ih * (k.x / kl);   // Dx: horizontal displacement toward crests
    float2 dz = ih * (k.y / kl);
    float2 dydx = ih * k.x;        // slopes
    float2 dydz = ih * k.y;
    float2 dxdx = -h * (k.x * k.x / kl);
    float2 dzdz = -h * (k.y * k.y / kl);
    float2 dxdz = -h * (k.x * k.y / kl);
    // A + iB for two real fields A and B (each Hermitian, so their sum transforms to a + ib).
    float2 a = dx + float2(-dz.y, dz.x);      // Dx + i Dz
    float2 b = h + float2(-dxdz.y, dxdz.x);   // Dy + i dDx/dz
    float2 cc = dydx + float2(-dydz.y, dydz.x); // dDy/dx + i dDy/dz
    float2 d = dxdx + float2(-dzdz.y, dzdz.x);  // dDx/dx + i dDz/dz
    storeImage2DArray(p.fft, uint3(id.xy, 2 * c), float4(a, b));
    storeImage2DArray(p.fft, uint3(id.xy, 2 * c + 1), float4(cc, d));
}

static const uint FFT_THREADS = 128;
static const uint FFT_MAX = 512;
groupshared float4 gLine[FFT_MAX];

[shader("compute")]
[numthreads(FFT_THREADS, 1, 1)]
void csFft(uint3 group: SV_GroupID, uint index: SV_GroupIndex) {
    OceanParams p = *gPush.params;
    uint n = p.size;
    uint line = group.x;
    uint layer = group.y;
    bool rows = gPush.direction == 0;
    // Load in bit-reversed order: the butterflies then run in place.
    for (uint i = index; i < n; i += FFT_THREADS) {
        uint2 texel = rows ? uint2(i, line) : uint2(line, i);
        gLine[reversebits(i) >> (32 - p.logSize)] = loadImage2DArray(p.fft, uint3(texel, layer));
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint stage = 1; stage <= p.logSize; ++stage) {
        uint halfSize = 1u << (stage - 1);
        for (uint j = index; j < n / 2; j += FFT_THREADS) {
            uint pos = j & (halfSize - 1);
            uint i0 = ((j >> (stage - 1)) << stage) + pos;
            uint i1 = i0 + halfSize;
            float angle = PI * float(pos) / float(halfSize); // inverse transform: e^(+2 pi i pos / (2 halfSize))
            float2 w = float2(cos(angle), sin(angle));
            float4 a = gLine[i0];
            float4 b = gLine[i1];
            float4 wb = float4(cmul(w, b.xy), cmul(w, b.zw));
            gLine[i0] = a + wb;
            gLine[i1] = a - wb;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    for (uint i = index; i < n; i += FFT_THREADS) {
        uint2 texel = rows ? uint2(i, line) : uint2(line, i);
        storeImage2DArray(p.fft, uint3(texel, layer), gLine[i]);
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csAssemble(uint3 id: SV_DispatchThreadID) {
    OceanParams p = *gPush.params;
    uint n = p.size;
    if (any(id.xy >= uint2(n)) || id.z >= p.cascadeCount) return;
    uint c = id.z;
    // The zero frequency sits mid-tile, which shifts the transform by (-1)^(x + z).
    float sign = ((id.x + id.y) & 1u) != 0 ? -1.0 : 1.0;
    float4 ab = loadImage2DArray(p.fft, uint3(id.xy, 2 * c)) * sign;
    float4 cd = loadImage2DArray(p.fft, uint3(id.xy, 2 * c + 1)) * sign;
    float lambda = p.choppiness;
    float3 displacement = float3(lambda * ab.x, ab.z, lambda * ab.y);
    float4 derivatives = float4(cd.x, cd.y, lambda * cd.z, lambda * cd.w);
    // Jacobian of (x, z) -> (x + Dx, z + Dz): below 1 the surface is compressed (crests),
    // below 0 it folds over. Whitecaps form there and decay over time.
    float dxdz = lambda * ab.w;
    float jacobian = (1.0 + derivatives.z) * (1.0 + derivatives.w) - dxdz * dxdz;
    // Only the first cascade's: whitecaps are the dominant waves breaking, while the short
    // cascades' compressions are ripples. Their coverage then grows about as U^3.4 with the
    // wind (Monahan and O'Muircheartaigh 1980), through the share of the spectrum's energy
    // in the long waves.
    float previous = loadImage2D(p.displacement[c], id.xy).w;
    float foam = previous * exp(-p.foamDecay * p.dt);
    if (c == 0) foam = max(foam, saturate((p.foamThreshold - jacobian) * 2.0) * p.foamIntensity);
    storeImage2D(p.displacement[c], id.xy, float4(displacement, saturate(foam)));
    storeImage2D(p.derivatives[c], id.xy, derivatives);
}
