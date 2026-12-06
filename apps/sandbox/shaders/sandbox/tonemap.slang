// Sandbox tonemap: compute pass that maps the HDR target to display-referred sRGB.
// (Placeholder for the engine tonemappers that arrive in M4.)

import iroha.common;
import iroha.bindless;

struct TonemapParams {
    uint source;   // bindless sampled-image index of the HDR target
    uint target;   // bindless storage-image index of the RGBA8 output
    float exposure;
    uint op;       // 0 = clamp, 1 = Reinhard (luminance), 2 = Reinhard (per channel)
};

[[vk::push_constant]] ConstantBuffer<TonemapParams> gPush;

[shader("compute")]
[numthreads(8, 8, 1)]
void csTonemap(uint3 id: SV_DispatchThreadID) {
    uint2 size = imageSize2D(gPush.target);
    if (any(id.xy >= size)) return;

    float3 hdr = loadTexture2D(gPush.source, int2(id.xy)).rgb * gPush.exposure;
    float3 ldr;
    switch (gPush.op) {
    case 0:
        ldr = saturate(hdr);
        break;
    case 1: {
        float l = luminance(hdr);
        ldr = saturate(hdr / (1.0 + l));
        break;
    }
    default:
        ldr = hdr / (1.0 + hdr);
        break;
    }
    storeImage2D(gPush.target, id.xy, float4(linearToSrgb(ldr), 1.0));
}
