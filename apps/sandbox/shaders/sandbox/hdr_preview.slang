// Sandbox app shader: an SDR view of an HDR10 or scRGB image (PostProcess output encoded
// for an HDR display), for SDR screens and captures. Decodes to display-linear light
// (1.0 = paper white), scales it by 2^stops (negative stops bring highlights above paper
// white into view) and encodes sRGB.

import iroha.common;
import iroha.bindless;
import iroha.display;

struct HdrPreviewParams {
    uint source;          // sampled: display-encoded image
    uint target;          // storage: RGBA8 UNORM (receives sRGB-encoded values)
    uint mode;            // DISPLAY_HDR10 or DISPLAY_SCRGB
    float paperWhiteNits;
    float scale;          // 2^stops
    uint pad;
    uint2 size;
};

[[vk::push_constant]] ConstantBuffer<HdrPreviewParams> gPush;

[shader("compute")]
[numthreads(8, 8, 1)]
void csHdrPreview(uint3 id: SV_DispatchThreadID) {
    if (any(id.xy >= gPush.size)) return;
    float3 e = loadTexture2D(gPush.source, int2(id.xy)).rgb;
    float3 c = decodeDisplay(e, gPush.mode, gPush.paperWhiteNits) * gPush.scale;
    storeImage2D(gPush.target, id.xy, float4(linearToSrgb(saturate(c)), 1.0));
}
