// Copies (and rescales) one bindless 2D texture into the bound color attachment.
// Used by Renderer::addBlitPass (psBlit), and by Renderer::addSdrBlitPass and the debug
// UI composite (psBlitSdr). Pairs with fullscreen.slang's vsMain.

import iroha.common;
import iroha.bindless;
import iroha.display;

struct BlitParams {
    uint source;         // bindless sampled-image index
    uint samplerIndex;   // bindless sampler index
    // psBlitSdr only:
    uint mode;           // DISPLAY_* of the target
    float paperWhiteNits;
    uint premultiplied;  // source holds premultiplied color and coverage (blended "over")
};

[[vk::push_constant]] ConstantBuffer<BlitParams> gPush;

struct Varyings {
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
};

[shader("fragment")]
float4 psBlit(Varyings i) : SV_Target0 {
    return sampleTexture2DLevel(gPush.source, gPush.samplerIndex, i.uv, 0.0);
}

/// sRGB-encoded SDR source -> the display encoding, with SDR white at paper white.
[shader("fragment")]
float4 psBlitSdr(Varyings i) : SV_Target0 {
    float4 s = sampleTexture2DLevel(gPush.source, gPush.samplerIndex, i.uv, 0.0);
    if (gPush.premultiplied == 0u) {
        return float4(encodeDisplay(srgbToLinear(s.rgb), gPush.mode, gPush.paperWhiteNits), 1.0);
    }
    if (gPush.mode == DISPLAY_SDR) return s; // already sRGB-encoded and premultiplied
    if (s.a <= 0.0) return float4(0.0);
    float3 straight = saturate(s.rgb / s.a);
    return float4(encodeDisplay(srgbToLinear(straight), gPush.mode, gPush.paperWhiteNits) * s.a, s.a);
}
