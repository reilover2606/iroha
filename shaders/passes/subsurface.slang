// Screen-space subsurface scattering: spreads the light that subsurface materials sent
// under their surface (passes/mesh.slang's psOpaqueSubsurface, target 2) over the screen
// by each material's Burley normalized diffusion profile (Christensen and Burley 2015),
// in the manner of Golubev's disk sampling (2018), and adds it to the scene color.
//
// Each pixel gathers `samples` points on a disk around it, in the plane facing the
// camera: radii importance sampled from the profile of the material's largest scatter
// distance (an exact inverse of its CDF), angles on a golden-angle spiral rotated per
// pixel and per frame (TAA averages the rotations). A point's weight per channel is that
// channel's profile at the point's 3D distance (the depth difference added) over the
// sampling density; the weights are normalized, so points off subsurface surfaces (or
// off screen) drop out without darkening the result.
//
// Entry points:
//   psSubsurface   fullscreen (with passes/fullscreen vsMain), additive blending

import iroha.common;
import iroha.bindless;
import iroha.scene;

struct SubsurfacePush {
    SceneGlobals* globals;
    uint scatter;  // sampled: rgb scattering light (pre-exposed, fogged)
    uint draws;    // sampled R32F: draw index + 1 of subsurface materials, 0 = none
    uint depth;    // sampled: scene depth (reverse-Z)
    uint samples;  // disk samples per pixel
    uint frame;    // rotates the sample pattern each frame
    uint pad0;
    uint pad1;
    uint pad2;
};

[[vk::push_constant]] ConstantBuffer<SubsurfacePush> gPush;

static const float GOLDEN_ANGLE = 2.39996323;

/// Radius (in units of the scatter distance d) where the profile's CDF leaves `u` of the
/// energy outside: the exact inverse of 1 - 0.25 e^(-x) - 0.75 e^(-x/3) (Golubev 2018).
float burleyRadius(float u) {
    float g = 1.0 + (4.0 * u) * (2.0 * u + sqrt(1.0 + (4.0 * u) * u));
    float n = exp2(log2(g) * (-1.0 / 3.0)); // g^(-1/3)
    float p = (g * n) * n;                   // g^(1/3)
    float c = 1.0 + p + n;
    return 3.0 * log(c / (4.0 * u));
}

/// Radial density of the Burley profile with scatter distance d, R(r) 2 pi r: integrates
/// to 1 over r in [0, inf).
float3 burleyDensity(float r, float3 d) {
    return (exp(-r / d) + exp(-r / (3.0 * d))) / (4.0 * d);
}

float viewDepthAt(SceneGlobals* g, int2 pixel, float depth) {
    float2 ndc = (float2(pixel) + 0.5) * g.viewport.zw * 2.0 - 1.0;
    float4 h = mul(g.invViewProj, float4(ndc, depth, 1.0));
    return -mul(g.view, float4(h.xyz / h.w, 1.0)).z;
}

/// Interleaved gradient noise (Jimenez 2014): per-pixel rotation, well spread.
float gradientNoise(float2 pixel) {
    return frac(52.9829189 * frac(dot(pixel, float2(0.06711056, 0.00583715))));
}

[shader("fragment")]
float4 psSubsurface(float4 position: SV_Position) : SV_Target0 {
    SceneGlobals* g = gPush.globals;
    int2 pixel = int2(position.xy);
    float id = loadTexture2D(gPush.draws, pixel).r;
    if (id < 0.5) discard;
    float3 center = loadTexture2D(gPush.scatter, pixel).rgb;

    // Clamped: llvmpipe runs the loads after a discard that left no lane active.
    GpuDraw draw = g.draws[min(max(uint(id + 0.5), 1u) - 1u, max(g.drawCount, 1u) - 1u)];
    GpuMaterial m = g.materials[materialIndex(draw)];
    float3 d = max(m.subsurfaceRadius * maxScale(draw), float3(1e-6));
    float dMax = max(d.r, max(d.g, d.b));

    float depth = gDepthTextures2D[gPush.depth].Load(int3(pixel, 0));
    float z = viewDepthAt(g, pixel, depth);
    bool ortho = (g.flags & SCENE_ORTHOGRAPHIC) != 0;
    // Pixels per world unit at this depth (projParams.y = proj[1][1], negative with the
    // Vulkan y flip).
    float pixelsPerUnit = 0.5 * g.viewport.y * abs(g.projParams.y) / (ortho ? 1.0 : max(z, 1e-4));
    // Nearly all of the profile within a pixel: nothing to spread.
    float reach = burleyRadius(0.01) * dMax * pixelsPerUnit;
    if (reach < 1.0) return float4(center, 0.0);

    uint count = clamp(gPush.samples, 1u, 128u);
    float rotation = (gradientNoise(position.xy + float(gPush.frame % 64u) * float2(5.588238, 3.13)) +
                      float(gPush.frame) * 0.618034) * TWO_PI;
    float3 sum = float3(0.0);
    float3 weights = float3(0.0);
    for (uint k = 0; k < count; ++k) {
        // Stratified over the CDF, keeping 99.5% of the energy.
        float u = 1.0 - (float(k) + 0.5) / float(count) * 0.995;
        float r = burleyRadius(u) * dMax;
        float angle = float(k) * GOLDEN_ANGLE + rotation;
        float2 offset = float2(cos(angle), sin(angle)) * (r * pixelsPerUnit);
        int2 p = int2(position.xy + offset);
        if (any(p < 0) || any(p >= int2(g.viewport.xy))) continue;
        if (loadTexture2D(gPush.draws, p).r < 0.5) continue;
        float3 light = loadTexture2D(gPush.scatter, p).rgb;
        float dz = viewDepthAt(g, p, gDepthTextures2D[gPush.depth].Load(int3(p, 0))) - z;
        float r3 = sqrt(r * r + dz * dz);
        // Each channel's profile at the 3D distance (the disk's area element taken at r)
        // over the density the radius was drawn from.
        float3 w = burleyDensity(r3, d) * (r / max(r3, 1e-8)) / max(burleyDensity(r, float3(dMax)).r, 1e-8);
        sum += w * light;
        weights += w;
    }
    float3 spread = sum / max(weights, float3(1e-8));
    return float4(any(weights > 0.0) ? spread : center, 0.0);
}
