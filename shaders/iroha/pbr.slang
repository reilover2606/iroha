// Physically based shading: glTF metallic-roughness BRDF (GGX, height-correlated Smith,
// Schlick Fresnel, Lambert diffuse) and a hemispheric ambient term.
module pbr;

import iroha.common;

public struct SurfaceData {
    public float3 albedo;     // linear base color
    public float metallic;
    public float roughness;   // perceptual roughness
    public float occlusion;
    public float3 normal;     // world, normalized
    public float3 emissive;
    public float f0;          // dielectric reflectance at normal incidence: ((ior - 1) / (ior + 1))^2
    public float transmission;// fraction of the diffuse lobe replaced by transmission (0..1)
};

/// Reflectance at normal incidence of a dielectric with index of refraction `ior` (in air).
public float dielectricF0(float ior) {
    float r = (ior - 1.0) / (ior + 1.0);
    return r * r;
}

public float D_GGX(float NoH, float a) {
    float a2 = a * a;
    float f = (NoH * a2 - NoH) * NoH + 1.0;
    return a2 / (PI * f * f);
}

public float V_SmithGGXCorrelated(float NoV, float NoL, float a) {
    float a2 = a * a;
    float lv = NoL * sqrt(NoV * NoV * (1.0 - a2) + a2);
    float ll = NoV * sqrt(NoL * NoL * (1.0 - a2) + a2);
    return 0.5 / max(lv + ll, 1e-5);
}

public float3 F_Schlick(float3 f0, float VoH) {
    float f = pow(1.0 - VoH, 5.0);
    return f0 + (1.0 - f0) * f;
}

/// Outgoing radiance towards V from a light of radiance `lightColor` arriving from L.
public float3 evaluateLight(SurfaceData s, float3 V, float3 L, float3 lightColor) {
    float3 N = s.normal;
    float3 H = normalize(V + L);
    float NoL = saturate(dot(N, L));
    if (NoL <= 0.0) return float3(0.0);
    float NoV = max(dot(N, V), 1e-4);
    float NoH = saturate(dot(N, H));
    float VoH = saturate(dot(V, H));

    float a = max(s.roughness * s.roughness, 0.002);
    float3 f0 = lerp(float3(s.f0), s.albedo, s.metallic);
    float3 F = F_Schlick(f0, VoH);
    float3 specular = D_GGX(NoH, a) * V_SmithGGXCorrelated(NoV, NoL, a) * F;
    float3 diffuse = (1.0 - F) * (1.0 - s.metallic) * (1.0 - s.transmission) * s.albedo * INV_PI;
    return (diffuse + specular) * lightColor * NoL;
}

/// Analytic approximation of the split-sum environment BRDF (Karis, "Physically Based
/// Shading on Mobile").
public float3 envBRDFApprox(float3 f0, float roughness, float NoV) {
    const float4 c0 = float4(-1.0, -0.0275, -0.572, 0.022);
    const float4 c1 = float4(1.0, 0.0425, 1.04, -0.04);
    float4 r = roughness * c0 + c1;
    float a004 = min(r.x * r.x, exp2(-9.28 * NoV)) * r.x + r.y;
    float2 ab = float2(-1.04, 1.04) * a004 + r.zw;
    return f0 * ab.x + ab.y;
}

/// Hemispheric ambient light: `sky` from +Y, `ground` from -Y.
public float3 evaluateAmbient(SurfaceData s, float3 V, float3 sky, float3 ground) {
    float3 N = s.normal;
    float NoV = max(dot(N, V), 1e-4);
    float3 R = reflect(-V, N);
    float3 irradiance = lerp(ground, sky, N.y * 0.5 + 0.5);
    // Rough surfaces see a blurrier environment: fade reflections toward the irradiance.
    float3 reflected = lerp(lerp(ground, sky, R.y * 0.5 + 0.5), irradiance, s.roughness * s.roughness);
    float3 f0 = lerp(float3(s.f0), s.albedo, s.metallic);
    float3 diffuse = irradiance * s.albedo * (1.0 - s.metallic) * (1.0 - s.transmission);
    float3 specular = reflected * envBRDFApprox(f0, s.roughness, NoV);
    return (diffuse + specular) * s.occlusion;
}
