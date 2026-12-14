// Sandbox app shader: custom material shading (GpuScene::setSurfaceShader). Two shaders,
// picked per material by Material::customShader:
//
//   1  toon     lit color replaced by cel bands of the sun's light, a rim and an ambient
//               floor (customColor). params[0].rgb: shadow tint, params[0].a: band count
//               (0 = 3).
//   2  stripes  glowing stripes that scroll along world y (customSurface). params[0].rgb:
//               stripe color, params[0].a: stripes per meter (0 = 4); params[1].x: speed
//               (m/s), params[1].y: glow (exposure-independent nits multiplier).
//               Custom texture 0, when set, masks the stripes (R).

#define IROHA_CUSTOM_SURFACE
#define IROHA_CUSTOM_COLOR
import iroha.custom;

static const uint kToon = 1;
static const uint kStripes = 2;

void customSurface(inout SurfaceData s, CustomSurface c) {
    if (c.shader != kStripes) return;
    float density = c.params[0].a > 0.0 ? c.params[0].a : 4.0;
    float phase = frac((c.worldPos.y - c.time * c.params[1].x) * density);
    float stripe = smoothstep(0.0, 0.08, phase) * (1.0 - smoothstep(0.35, 0.43, phase));
    stripe *= customTexture(c, 0, c.uv, float4(1.0)).r;
    s.albedo = lerp(s.albedo, c.params[0].rgb, stripe);
    s.roughness = lerp(s.roughness, 0.25, stripe);
    s.emissive += c.params[0].rgb * stripe * max(c.params[1].y, 0.0);
}

float3 customColor(float3 color, SurfaceData s, CustomSurface c) {
    if (c.shader != kToon) return color;
    float3 toLight, radiance;
    if (!customSunLight(c, toLight, radiance)) return color;
    float bands = c.params[0].a > 0.0 ? c.params[0].a : 3.0;
    float ndl = saturate(dot(s.normal, toLight));
    float band = floor(ndl * bands + 0.5) / bands;
    float3 shadowTint = any(c.params[0].rgb > 0.0) ? c.params[0].rgb : float3(0.25, 0.25, 0.4);
    float3 lit = s.albedo * radiance * lerp(shadowTint * 0.15, float3(1.0), band) / 3.14159265;
    // A rim where the surface turns away from the eye, lit from behind or not.
    float rim = pow(1.0 - saturate(dot(s.normal, c.toEye)), 4.0);
    return lit + s.albedo * radiance * rim * 0.05 + color * 0.05;
}

#include "passes/mesh.slang"
