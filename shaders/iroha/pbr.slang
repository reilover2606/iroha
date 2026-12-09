// Physically based shading: glTF metallic-roughness BRDF (GGX, height-correlated Smith,
// Schlick Fresnel, Lambert diffuse), diffuse transmission (KHR_materials_diffuse_
// transmission: a Lambert BTDF on the far side), and a hemispheric ambient term. Diffuse
// and specular light are kept apart so subsurface materials can scatter the diffuse part.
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
    public float diffuseTransmission;       // share of the diffuse lobe leaving the far side (0..1)
    public float3 diffuseTransmissionColor; // color of the light that gets through
    public float3 backTransmittance;        // light left after crossing the object where no shadow map tells (1 = thin)
    public float3 scatterRadius;            // Burley scatter distance per channel (world units)
};

/// Light leaving a surface toward the eye, kept apart: subsurface materials scatter the
/// diffuse and transmitted parts.
public struct Lighting {
    public float3 diffuse;     // diffuse reflection
    public float3 specular;    // specular reflection
    public float3 transmitted; // diffuse transmission: light from the far side
};

public Lighting lighting(float3 diffuse, float3 specular, float3 transmitted = float3(0.0)) {
    Lighting l;
    l.diffuse = diffuse;
    l.specular = specular;
    l.transmitted = transmitted;
    return l;
}

/// Share of light left after crossing `distance` inside a scattering medium of Burley
/// scatter distance `radius`: the profile's own falloff, 0.25 e^(-s/d) + 0.75 e^(-s/3d)
/// (Golubev 2018).
public float3 burleyTransmittance(float3 radius, float distance) {
    float3 x = distance / max(radius, float3(1e-6));
    return 0.25 * exp(-x) + 0.75 * exp(-x / 3.0);
}

/// Weight of the diffuse lobe that is not transmitted, transmitted or metallic.
public float diffuseWeight(SurfaceData s) {
    return (1.0 - s.metallic) * (1.0 - s.transmission);
}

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
public Lighting evaluateLight(SurfaceData s, float3 V, float3 L, float3 lightColor) {
    float3 N = s.normal;
    float3 H = normalize(V + L);
    float NoL = saturate(dot(N, L));
    if (NoL <= 0.0) return lighting(float3(0.0), float3(0.0));
    float NoV = max(dot(N, V), 1e-4);
    float NoH = saturate(dot(N, H));
    float VoH = saturate(dot(V, H));

    float a = max(s.roughness * s.roughness, 0.002);
    float3 f0 = lerp(float3(s.f0), s.albedo, s.metallic);
    float3 F = F_Schlick(f0, VoH);
    float3 specular = D_GGX(NoH, a) * V_SmithGGXCorrelated(NoV, NoL, a) * F;
    float3 diffuse = (1.0 - F) * diffuseWeight(s) * (1.0 - s.diffuseTransmission) * s.albedo * INV_PI;
    return lighting(diffuse * lightColor * NoL, specular * lightColor * NoL);
}

/// Diffuse transmission of a light of radiance `lightColor` arriving from L on the far
/// side of the surface (already dimmed by what it crossed): diffuseTransmissionColor / pi.
public float3 evaluateTransmittedLight(SurfaceData s, float3 L, float3 lightColor) {
    float NoL = saturate(-dot(s.normal, L));
    return diffuseWeight(s) * s.diffuseTransmission * s.diffuseTransmissionColor * INV_PI * lightColor * NoL;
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
public Lighting evaluateAmbient(SurfaceData s, float3 V, float3 sky, float3 ground) {
    float3 N = s.normal;
    float NoV = max(dot(N, V), 1e-4);
    float3 R = reflect(-V, N);
    float3 irradiance = lerp(ground, sky, N.y * 0.5 + 0.5);
    // Rough surfaces see a blurrier environment: fade reflections toward the irradiance.
    float3 reflected = lerp(lerp(ground, sky, R.y * 0.5 + 0.5), irradiance, s.roughness * s.roughness);
    float3 f0 = lerp(float3(s.f0), s.albedo, s.metallic);
    float3 diffuse = irradiance * s.albedo * diffuseWeight(s) * (1.0 - s.diffuseTransmission);
    float3 transmitted = float3(0.0);
    if (s.diffuseTransmission > 0.0) {
        float3 behind = lerp(ground, sky, -N.y * 0.5 + 0.5);
        transmitted = behind * s.diffuseTransmissionColor * s.backTransmittance * diffuseWeight(s) * s.diffuseTransmission;
    }
    float3 specular = reflected * envBRDFApprox(f0, s.roughness, NoV);
    return lighting(diffuse * s.occlusion, specular * s.occlusion, transmitted * s.occlusion);
}
