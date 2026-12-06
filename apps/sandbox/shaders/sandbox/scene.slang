// Sandbox scene: an animated HDR pattern built from a bindless texture.
// Writes linear radiance (values well above 1) into the R16G16B16A16_SFLOAT target.

import iroha.common;
import iroha.bindless;

struct SceneParams {
    uint checker;      // bindless sampled-image index of the checker texture
    uint samplerIndex; // bindless sampler index
    float time;        // seconds
    float intensity;   // peak radiance multiplier
    float aspect;      // width / height
};

[[vk::push_constant]] ConstantBuffer<SceneParams> gPush;

struct Varyings {
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
};

[shader("fragment")]
float4 psScene(Varyings i) : SV_Target0 {
    float2 p = (i.uv - 0.5) * float2(gPush.aspect, 1.0);

    // Slowly rotating, zooming texture lookup.
    float a = gPush.time * 0.2;
    float2x2 rot = float2x2(cos(a), -sin(a), sin(a), cos(a));
    float2 uv = mul(rot, p) * (3.0 + sin(gPush.time * 0.5)) + 0.5;
    float3 albedo = sampleTexture2D(gPush.checker, gPush.samplerIndex, uv).rgb;

    // A moving light that overexposes the centre to show the tonemapper at work.
    float2 lightPos = 0.35 * float2(cos(gPush.time * 0.7), sin(gPush.time * 0.9));
    float d = length(p - lightPos);
    float light = gPush.intensity / (1.0 + 40.0 * d * d);
    float3 tint = 0.5 + 0.5 * cos(TWO_PI * (float3(0.0, 0.33, 0.67) + gPush.time * 0.05));

    return float4(albedo * (0.15 + light * tint), 1.0);
}
