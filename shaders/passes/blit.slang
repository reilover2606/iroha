// Copies (and rescales) one bindless 2D texture into the bound color attachment.
// Used by Renderer::addBlitPass. Pairs with fullscreen.slang's vsMain.

import iroha.bindless;

struct BlitParams {
    uint source;       // bindless sampled-image index
    uint samplerIndex; // bindless sampler index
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
