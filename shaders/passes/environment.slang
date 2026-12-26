// Image-based lighting: the sky rendered into a cube map and filtered for ambient light.
//
//   csCapture     the sky without the sun (a light) into mip 0 of the source cube, divided
//                 by the sky intensity so the maps hold relative radiance; with clouds, once
//                 without them (for the light inside them) and once with them
//   csDownsample  2 x 2 box filter: source mip k - 1 into mip k
//   csPrefilter   GGX-prefiltered specular cube, one mip per roughness step, by filtered
//                 importance sampling of the source mips (Krivanek and Colbert 2008)
//   csSH          L2 spherical harmonics of the irradiance / pi (one workgroup)
//   csBrdfLut     split-sum scale and bias of the specular BRDF by (NoV, roughness)
//   csProbeCopy   a reflection probe's capture (rendered cube, pre-exposed) into mip 0 of
//                 the source cube, with the sky where nothing was drawn
//
// GpuScene runs these when the sky changes; shading scales the maps by the sky intensity
// and pre-exposure (SceneGlobals::environment.x). Reflection probes run csProbeCopy,
// csDownsample, csPrefilter and csSH on each capture; their maps stay pre-exposed (by the
// exposure of the capture's frame, which GpuProbe.capture.w undoes).

import iroha.common;
import iroha.bindless;
import iroha.scene;
import iroha.pbr;
import iroha.lighting;

struct EnvironmentPush {
    SceneGlobals* globals;
    float4* sh;
    uint source;
    uint target;
    uint size;
    uint sourceSize;
    float roughness;
    float lod;
    uint sampleCount;
    uint depth;
};

[[vk::push_constant]] ConstantBuffer<EnvironmentPush> gPush;

/// Direction through point `st` ([-1, 1]^2, +t down) of cube face `face` (+X, -X, +Y,
/// -Y, +Z, -Z), not normalized: the major axis component is +-1.
float3 cubeDirection(uint face, float2 st) {
    switch (face) {
    case 0: return float3(1.0, -st.y, -st.x);
    case 1: return float3(-1.0, -st.y, st.x);
    case 2: return float3(st.x, 1.0, st.y);
    case 3: return float3(st.x, -1.0, -st.y);
    case 4: return float3(st.x, -st.y, 1.0);
    default: return float3(-st.x, -st.y, -1.0);
    }
}

float3 texelDirection(uint3 texel, uint size) {
    float2 st = (float2(texel.xy) + 0.5) / float(size) * 2.0 - 1.0;
    return cubeDirection(texel.z, st);
}

float2 hammersley(uint i, uint count) {
    return float2((float(i) + 0.5) / float(count), float(reversebits(i)) * 2.3283064365386963e-10);
}

/// GGX-distributed half vector around N (Karis 2013).
float3 importanceSampleGGX(float2 u, float a, float3 N) {
    float phi = 2.0 * PI * u.x;
    float cosTheta = sqrt((1.0 - u.y) / (1.0 + (a * a - 1.0) * u.y));
    float sinTheta = sqrt(1.0 - cosTheta * cosTheta);
    float3 h = float3(sinTheta * cos(phi), sinTheta * sin(phi), cosTheta);
    float3 up = abs(N.z) < 0.999 ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0);
    float3 T = normalize(cross(up, N));
    float3 B = cross(N, T);
    return T * h.x + B * h.y + N * h.z;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csCapture(uint3 id: SV_DispatchThreadID) {
    if (any(id.xy >= gPush.size)) return;
    SceneGlobals* g = gPush.globals;
    float3 dir = normalize(texelDirection(id, gPush.size));
    float3 c;
    if (gPush.source != NO_INDEX) {
        // With the clouds, and the ground below them as bright as they let it be.
        float4 clouds = sampleTextureCubeLevel(gPush.source, SAMPLER_LINEAR_CLAMP, dir, 0.0);
        c = skyBackground(g, dir, gPush.lod) / max(g.skyZenith.w, 1e-20) * clouds.a + clouds.rgb;
    } else {
        c = skyClear(g, dir, gPush.lod) / max(g.skyZenith.w, 1e-20);
    }
    storeImage2DArray(gPush.target, id, float4(min(c, float3(65000.0)), 1.0));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csProbeCopy(uint3 id: SV_DispatchThreadID) {
    if (any(id.xy >= gPush.size)) return;
    SceneGlobals* g = gPush.globals;
    float3 dir = normalize(texelDirection(id, gPush.size));
    // Texel centers, read with the nearest sampler: the capture's own texels.
    float depth = sampleTextureCubeLevel(gPush.depth, SAMPLER_NEAREST_CLAMP, dir, 0.0).r;
    float3 c = depth > 0.0 ? sampleTextureCubeLevel(gPush.source, SAMPLER_NEAREST_CLAMP, dir, 0.0).rgb
                 : uint64_t(g.clouds) != 0 && g.environmentCube != NO_INDEX
                     ? sampleTextureCubeLevel(g.environmentCube, SAMPLER_LINEAR_CLAMP, dir, 0.0).rgb * g.skyZenith.w
                     : skyBackground(g, dir, gPush.lod);
    if (any(isnan(c))) c = float3(0.0);
    storeImage2DArray(gPush.target, id, float4(clamp(c, float3(0.0), float3(65000.0)), 1.0));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csDownsample(uint3 id: SV_DispatchThreadID) {
    if (any(id.xy >= gPush.size)) return;
    uint3 s = uint3(id.xy * 2, id.z);
    float4 c = loadImage2DArray(gPush.source, s) + loadImage2DArray(gPush.source, s + uint3(1, 0, 0)) +
               loadImage2DArray(gPush.source, s + uint3(0, 1, 0)) + loadImage2DArray(gPush.source, s + uint3(1, 1, 0));
    storeImage2DArray(gPush.target, id, c * 0.25);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csPrefilter(uint3 id: SV_DispatchThreadID) {
    if (any(id.xy >= gPush.size)) return;
    float3 N = normalize(texelDirection(id, gPush.size));
    if (gPush.roughness <= 0.0) {
        storeImage2DArray(gPush.target, id, sampleTextureCubeLevel(gPush.source, SAMPLER_LINEAR_CLAMP, N, 0.0));
        return;
    }
    float a = gPush.roughness * gPush.roughness;
    float texelSolidAngle = 4.0 * PI / (6.0 * float(gPush.sourceSize * gPush.sourceSize));
    float3 sum = float3(0.0);
    float weight = 0.0;
    // N = V = R: the lobe is isotropic around the texel's direction.
    for (uint i = 0; i < gPush.sampleCount; ++i) {
        float3 H = importanceSampleGGX(hammersley(i, gPush.sampleCount), a, N);
        float NoH = saturate(dot(N, H));
        float3 L = 2.0 * NoH * H - N;
        float NoL = dot(N, L);
        if (NoL <= 0.0) continue;
        // Read the level whose texels cover the sample's share of the lobe.
        float pdf = D_GGX(NoH, a) * 0.25;
        float sampleSolidAngle = 1.0 / (float(gPush.sampleCount) * pdf + 1e-4);
        float lod = max(0.5 * log2(sampleSolidAngle / texelSolidAngle) + 1.0, 0.0);
        sum += sampleTextureCubeLevel(gPush.source, SAMPLER_LINEAR_CLAMP, L, lod).rgb * NoL;
        weight += NoL;
    }
    storeImage2DArray(gPush.target, id, float4(sum / max(weight, 1e-6), 1.0));
}

static const uint SH_THREADS = 64;
groupshared float3 gSh[SH_THREADS * 9];
groupshared float gShWeight[SH_THREADS];

[shader("compute")]
[numthreads(SH_THREADS, 1, 1)]
void csSH(uint thread: SV_GroupIndex) {
    float3 c[9];
    for (uint k = 0; k < 9; ++k) c[k] = float3(0.0);
    float total = 0.0;
    uint n = gPush.size; // face size of the source level read
    uint texels = 6 * n * n;
    for (uint t = thread; t < texels; t += SH_THREADS) {
        uint3 texel = uint3(t % n, (t / n) % n, t / (n * n));
        float3 d = texelDirection(texel, n);
        float len2 = dot(d, d);
        float w = 1.0 / (len2 * sqrt(len2)); // texel solid angle, up to (2 / n)^2
        float3 dir = d * rsqrt(len2);
        float3 L = sampleTextureCubeLevel(gPush.source, SAMPLER_LINEAR_CLAMP, dir, gPush.lod).rgb * w;
        c[0] += L * 0.2820948;
        c[1] += L * (0.4886025 * dir.y);
        c[2] += L * (0.4886025 * dir.z);
        c[3] += L * (0.4886025 * dir.x);
        c[4] += L * (1.0925484 * dir.x * dir.y);
        c[5] += L * (1.0925484 * dir.y * dir.z);
        c[6] += L * (0.3153916 * (3.0 * dir.z * dir.z - 1.0));
        c[7] += L * (1.0925484 * dir.x * dir.z);
        c[8] += L * (0.5462742 * (dir.x * dir.x - dir.y * dir.y));
        total += w;
    }
    for (uint k = 0; k < 9; ++k) gSh[thread * 9 + k] = c[k];
    gShWeight[thread] = total;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = SH_THREADS / 2; stride > 0; stride /= 2) {
        if (thread < stride) {
            for (uint k = 0; k < 9; ++k) gSh[thread * 9 + k] += gSh[(thread + stride) * 9 + k];
            gShWeight[thread] += gShWeight[thread + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (thread == 0) {
        // Normalize the weights to 4 pi, then convolve with the clamped cosine over pi
        // (Ramamoorthi and Hanrahan 2001): band factors 1, 2/3, 1/4.
        float norm = 4.0 * PI / max(gShWeight[0], 1e-6);
        for (uint k = 0; k < 9; ++k) {
            float band = k == 0 ? 1.0 : k < 4 ? 2.0 / 3.0 : 0.25;
            gPush.sh[k] = float4(gSh[k] * (norm * band), 0.0);
        }
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csBrdfLut(uint3 id: SV_DispatchThreadID) {
    if (any(id.xy >= gPush.size)) return;
    float NoV = (float(id.x) + 0.5) / float(gPush.size);
    float roughness = (float(id.y) + 0.5) / float(gPush.size);
    float a = roughness * roughness;
    float3 V = float3(sqrt(1.0 - NoV * NoV), 0.0, NoV);
    const float3 N = float3(0.0, 0.0, 1.0);
    float2 ab = float2(0.0);
    const uint count = 512;
    for (uint i = 0; i < count; ++i) {
        float3 H = importanceSampleGGX(hammersley(i, count), a, N);
        float VoH = saturate(dot(V, H));
        float3 L = 2.0 * VoH * H - V;
        float NoL = saturate(L.z);
        float NoH = saturate(H.z);
        if (NoL <= 0.0) continue;
        // BRDF x NoL / pdf without the Fresnel term (pdf = D NoH / (4 VoH)).
        float visibility = V_SmithGGXCorrelated(NoV, NoL, a) * 4.0 * NoL * VoH / max(NoH, 1e-6);
        float fc = pow(1.0 - VoH, 5.0);
        ab += float2(1.0 - fc, fc) * visibility;
    }
    storeImage2D(gPush.target, id.xy, float4(ab / float(count), 0.0, 1.0));
}
