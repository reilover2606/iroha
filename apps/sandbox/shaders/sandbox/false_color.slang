// Sandbox app shader: exposure false color. Shows, for every pixel, how many stops its
// exposed luminance sits above or below middle grey (0.18), the way camera monitors do.
// It reads the HDR scene target and replaces the post-processed image.
//
//   < -6.5 EV     black          -0.5 .. +0.5  grey (middle grey)
//   -6.5 .. -4.5  purple         +0.5 .. +2.5  yellow-green
//   -4.5 .. -2.5  blue           +2.5 .. +4.5  orange
//   -2.5 .. -0.5  cyan           > +4.5        red (clipped highlights)

import iroha.common;
import iroha.bindless;

struct FalseColorParams {
    uint source;         // sampled: pre-exposed HDR color
    uint target;         // storage: RGBA8 UNORM (receives sRGB-encoded values)
    float exposureScale; // display exposure / pre-exposure
    uint pad;
    uint2 size;
};

[[vk::push_constant]] ConstantBuffer<FalseColorParams> gPush;

[shader("compute")]
[numthreads(8, 8, 1)]
void csFalseColor(uint3 id: SV_DispatchThreadID) {
    if (any(id.xy >= gPush.size)) return;
    float3 c = loadTexture2D(gPush.source, int2(id.xy)).rgb * gPush.exposureScale;
    float l = luminance(max(c, 0.0));
    float stops = log2(max(l, 1e-6) / 0.18);
    float3 color;
    if (stops < -6.5) color = float3(0.0);
    else if (stops < -4.5) color = float3(0.35, 0.1, 0.5);
    else if (stops < -2.5) color = float3(0.1, 0.25, 0.9);
    else if (stops < -0.5) color = float3(0.2, 0.75, 0.85);
    else if (stops < 0.5) color = float3(0.5);
    else if (stops < 2.5) color = float3(0.7, 0.85, 0.2);
    else if (stops < 4.5) color = float3(1.0, 0.55, 0.1);
    else color = float3(1.0, 0.1, 0.1);
    // Keep some of the image's structure visible.
    color *= 0.75 + 0.5 * saturate(l / (1.0 + l));
    storeImage2D(gPush.target, id.xy, float4(linearToSrgb(saturate(color)), 1.0));
}
