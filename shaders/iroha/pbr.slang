// Physically based shading: glTF metallic-roughness BRDF (GGX, height-correlated Smith,
// Schlick Fresnel, Lambert diffuse), diffuse transmission (KHR_materials_diffuse_
// transmission: a Lambert BTDF on the far side), sheen (KHR_materials_sheen: a Charlie
// lobe over the base, which loses what the sheen reflects), and a hemispheric ambient
// term. Diffuse and specular light are kept apart so subsurface materials can scatter
// the diffuse part.
module pbr;

import iroha.common;
import iroha.bindless;

/// Sheen roughness floor: the Charlie lobe gets too narrow to shade (and to tabulate)
/// below it. Keep in sync with tools/assets/make_sheen_lut.py.
public static const float kMinSheenRoughness = 0.07;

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
    public float3 sheenColor;               // KHR_materials_sheen color (0 = no sheen)
    public float sheenRoughness;            // perceptual, >= kMinSheenRoughness
    public uint sheenLut;                   // sampled 2D: sheen directional albedo by (NoV, sheen roughness)
    public float sheenAlbedoV;              // the sheen's directional albedo toward the eye (prepareSheen)
};

/// Light leaving a surface toward the eye, kept apart: subsurface materials scatter the
/// diffuse and transmitted parts.
public struct Lighting {
    public float3 diffuse;     // diffuse reflection
    public float3 specular;    // specular reflection
    public float3 transmitted; // diffuse transmission: light from the far side
    public float3 sheen;       // the sheen lobe (the other parts are already dimmed by it)
};

public Lighting lighting(float3 diffuse, float3 specular, float3 transmitted = float3(0.0)) {
    Lighting l;
    l.diffuse = diffuse;
    l.specular = specular;
    l.transmitted = transmitted;
    l.sheen = float3(0.0);
    return l;
}

/// The material has a sheen layer.
public bool hasSheen(SurfaceData s) {
    return max3(s.sheenColor) > 0.0;
}

/// Directional albedo of a white sheen lobe of the surface's roughness at cosine `NoX`
/// (the table made by tools/assets/make_sheen_lut.py).
public float sheenAlbedo(SurfaceData s, float NoX) {
    return sampleTexture2DLevel(s.sheenLut, SAMPLER_LINEAR_CLAMP, float2(NoX, s.sheenRoughness), 0.0).r;
}

/// Share of light the base material keeps under the sheen, seen at cosine NoV and lit
/// at NoL (KHR_materials_sheen albedo scaling: the sheen reflects the rest).
public float sheenScaling(SurfaceData s, float albedoV, float albedoL) {
    float c = max3(s.sheenColor);
    return min(1.0 - c * albedoV, 1.0 - c * albedoL);
}

/// Set the view-dependent sheen term once per fragment, before the evaluate functions.
public void prepareSheen(inout SurfaceData s, float3 V) {
    s.sheenAlbedoV = hasSheen(s) ? sheenAlbedo(s, max(dot(s.normal, V), 1e-4)) : 0.0;
}

/// Charlie sheen distribution (Estevez and Kulla 2017), alpha = roughness^2.
public float D_Charlie(float NoH, float roughness) {
    float invAlpha = 1.0 / (roughness * roughness);
    float sin2h = max(1.0 - NoH * NoH, 0.0078125); // keeps pow() finite
    return (2.0 + invAlpha) * pow(sin2h, invAlpha * 0.5) / (2.0 * PI);
}

float sheenLambdaFit(float x, float alpha) {
    float t = (1.0 - alpha) * (1.0 - alpha);
    float a = lerp(21.5473, 25.3245, t);
    float b = lerp(3.82987, 3.32435, t);
    float c = lerp(0.19823, 0.16801, t);
    float d = lerp(-1.97760, -1.27393, t);
    float e = lerp(-4.32054, -4.85967, t);
    return a / (1.0 + b * pow(max(x, 1e-6), c)) + d * x + e;
}

float sheenLambda(float cosTheta, float alpha) {
    return cosTheta < 0.5 ? exp(sheenLambdaFit(cosTheta, alpha))
                          : exp(2.0 * sheenLambdaFit(0.5, alpha) - sheenLambdaFit(1.0 - cosTheta, alpha));
}

/// Visibility of the Charlie lobe: Estevez and Kulla's shadowing, with the curve fit of
/// the Khronos glTF sample viewer, clamped to 1.
public float V_Sheen(float NoV, float NoL, float roughness) {
    float alpha = roughness * roughness;
    return saturate(1.0 / ((1.0 + sheenLambda(NoV, alpha) + sheenLambda(NoL, alpha)) * (4.0 * NoV * NoL)));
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
    Lighting l = lighting(diffuse * lightColor * NoL, specular * lightColor * NoL);
    if (hasSheen(s)) {
        // The sheen layer on top; the base keeps what it does not reflect.
        float3 sheen = s.sheenColor * D_Charlie(NoH, s.sheenRoughness) * V_Sheen(NoV, NoL, s.sheenRoughness);
        float keep = sheenScaling(s, s.sheenAlbedoV, sheenAlbedo(s, NoL));
        l.diffuse *= keep;
        l.specular *= keep;
        l.sheen = sheen * lightColor * NoL;
    }
    return l;
}

/// Diffuse transmission of a light of radiance `lightColor` arriving from L on the far
/// side of the surface (already dimmed by what it crossed): diffuseTransmissionColor / pi.
public float3 evaluateTransmittedLight(SurfaceData s, float3 L, float3 lightColor) {
    float NoL = saturate(-dot(s.normal, L));
    float keep = 1.0 - max3(s.sheenColor) * s.sheenAlbedoV; // leaving through the sheen
    return diffuseWeight(s) * s.diffuseTransmission * s.diffuseTransmissionColor * INV_PI * lightColor * NoL * keep;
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
    Lighting l = lighting(diffuse * s.occlusion, specular * s.occlusion, transmitted * s.occlusion);
    if (hasSheen(s)) {
        float keep = 1.0 - max3(s.sheenColor) * s.sheenAlbedoV;
        float3 sheenLight = lerp(lerp(ground, sky, R.y * 0.5 + 0.5), irradiance, s.sheenRoughness * s.sheenRoughness);
        l.diffuse *= keep;
        l.specular *= keep;
        l.transmitted *= keep;
        l.sheen = sheenLight * s.sheenColor * s.sheenAlbedoV * s.occlusion;
    }
    return l;
}
