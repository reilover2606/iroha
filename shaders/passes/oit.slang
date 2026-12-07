// Weighted blended order-independent transparency: composite (McGuire and Bavoil,
// "Weighted Blended Order-Independent Transparency", JCGT 2013). Drawn over the scene
// color with straight alpha blending after passes/mesh.slang's psOit accumulated every
// blended surface.
//
// Entry points:
//   psComposite   fullscreen (with passes/fullscreen vsMain): average color of the
//                 blended layers, with coverage 1 - revealage

import iroha.bindless;

struct CompositePush {
    uint accum;  // sampled: sum of weighted premultiplied colors (rgb), revealage (a)
    uint weight; // sampled: sum of the weights (r)
};

[[vk::push_constant]] ConstantBuffer<CompositePush> gPush;

[shader("fragment")]
float4 psComposite(float4 position: SV_Position) : SV_Target0 {
    int2 p = int2(position.xy);
    float4 accum = loadTexture2D(gPush.accum, p);
    float revealage = accum.a;
    if (revealage >= 0.9999) discard; // nothing blended here
    float weight = loadTexture2D(gPush.weight, p).r;
    // Overflow guard from the paper: an infinite sum still has a usable hue.
    if (any(isinf(accum.rgb))) accum.rgb = float3(weight);
    float3 average = accum.rgb / clamp(weight, 1e-6, 6e4);
    return float4(average, 1.0 - revealage);
}
