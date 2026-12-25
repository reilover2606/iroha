// Sun shafts (crepuscular rays) in screen space, used by GpuScene::addPasses.
//
// Haze in front of the sun scatters its light toward the camera; objects between the
// haze and the sun shade it, leaving darker streaks. Per pixel, the share of the screen
// ray toward the sun that sees unoccluded sky approximates how much of that haze is lit:
//
//   csMask       half resolution: sky coverage of 2x2 depth texels (reverse-Z: 0 = sky)
//   csBlur       half resolution, run twice: average of the coverage along the ray toward
//                the sun (jittered; the second pass refines between the first's samples)
//   psComposite  full resolution, additive: sun light x haze x Henyey-Greenstein phase x
//                the averaged coverage

import iroha.common;
import iroha.bindless;
import iroha.scene;
import iroha.fog;
import iroha.tonemap;
import iroha.clouds;

struct SunShaftPush {
    SceneGlobals* globals;
    uint source;      // sampled: full-res depth (csMask), coverage (csBlur, psComposite)
    uint target;      // storage: R16F half-res coverage (csMask, csBlur)
    float2 sunUv;     // the sun's position on screen (may lie outside 0..1)
    uint2 size;       // half-res size
    float length;     // fraction of the distance to the sun each ray covers (csBlur)
    uint frame;       // jitter seed
    uint samples;     // per blur pass
    uint pass;        // 0 = long steps, 1 = short steps
    float intensity;  // scattering optical depth of the haze (psComposite)
    float anisotropy; // Henyey-Greenstein g (psComposite)
    float fade;       // 0..1: sun near the horizon or off screen
    uint pad;
};

[[vk::push_constant]] ConstantBuffer<SunShaftPush> gPush;

[shader("compute")]
[numthreads(8, 8, 1)]
void csMask(uint3 id: SV_DispatchThreadID) {
    SunShaftPush pc = gPush;
    if (any(id.xy >= pc.size)) return;
    int2 full = int2(pc.globals.viewport.xy) - 1;
    int2 p = int2(id.xy) * 2;
    float sky = 0.0;
    for (int i = 0; i < 4; ++i) {
        float d = loadTexture2D(pc.source, min(p + int2(i & 1, i >> 1), full)).r;
        sky += d <= 0.0 ? 0.25 : 0.0;
    }
    // Clouds are between the sky and the haze.
    if (sky > 0.0 && cloudsEnabled(pc.globals))
        sky *= cloudsInFront(pc.globals.clouds, (float2(id.xy) + 0.5) / float2(pc.size), 1e9).transmittance;
    storeImage2D(pc.target, id.xy, float4(sky, 0.0, 0.0, 0.0));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csBlur(uint3 id: SV_DispatchThreadID) {
    SunShaftPush pc = gPush;
    if (any(id.xy >= pc.size)) return;
    float2 uv = (float2(id.xy) + 0.5) / float2(pc.size);
    float2 toSun = (pc.sunUv - uv) * pc.length;
    float n = float(max(pc.samples, 1u));
    // Pass 0 spans the whole ray; pass 1 spans one step of pass 0, filling the gaps.
    float2 stepUv = toSun / n;
    if (pc.pass == 1u) stepUv /= n;
    float jitter = interleavedGradientNoise(float2(id.xy), pc.frame + pc.pass * 17u);
    float sum = 0.0;
    float weight = 0.0;
    for (uint i = 0; i < max(pc.samples, 1u); ++i) {
        float2 s = uv + stepUv * (float(i) + jitter);
        if (any(s < 0.0) || any(s > 1.0)) break; // off screen: unknown, not counted
        sum += sampleTexture2DLevel(pc.source, SAMPLER_LINEAR_CLAMP, s, 0.0).r;
        weight += 1.0;
    }
    float v = weight > 0.0 ? sum / weight : sampleTexture2DLevel(pc.source, SAMPLER_LINEAR_CLAMP, uv, 0.0).r;
    storeImage2D(pc.target, id.xy, float4(v, 0.0, 0.0, 0.0));
}

struct Varyings {
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
};

[shader("fragment")]
float4 psComposite(Varyings i) : SV_Target0 {
    SunShaftPush pc = gPush;
    SceneGlobals* g = pc.globals;
    GpuLight sun = g.lights[g.sunLight];
    // The view ray through two far-apart points (near plane, reverse-Z depth 1e-4), as in
    // the sky pass: precise far from the origin.
    float4 a = mul(g.invViewProj, float4(i.uv * 2.0 - 1.0, 1.0, 1.0));
    float4 b = mul(g.invViewProj, float4(i.uv * 2.0 - 1.0, 1e-4, 1.0));
    float3 dir = normalize(b.xyz / b.w - a.xyz / a.w);
    float phase = henyeyGreenstein(dot(dir, -sun.direction), pc.anisotropy);
    float lit = sampleTexture2DLevel(pc.source, SAMPLER_LINEAR_CLAMP, i.uv, 0.0).r;
    return float4(sun.color * (pc.intensity * phase * lit * pc.fade), 0.0);
}
