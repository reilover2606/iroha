// Physically based shading: glTF metallic-roughness BRDF (GGX, height-correlated Smith,
// Schlick Fresnel, Lambert diffuse), diffuse transmission (KHR_materials_diffuse_
// transmission: a Lambert BTDF on the far side), sheen (KHR_materials_sheen: a Charlie
// lobe over the base, which loses what the sheen reflects), anisotropic GGX
// (KHR_materials_anisotropy), a hair fiber model (Marschner's lobes as approximated by
// Karis 2016), clear coat (KHR_materials_clearcoat: a second GGX lobe of a clear ior 1.5
// layer over everything, which takes its Fresnel share of the light leaving the layers
// under it), and a hemispheric ambient term. Diffuse and specular light are kept apart so subsurface materials can scatter
// the diffuse part.
module pbr;

import iroha.common;
import iroha.bindless;

/// Sheen roughness floor: the Charlie lobe gets too narrow to shade (and to tabulate)
/// below it. Keep in sync with tools/assets/make_sheen_lut.py.
public static const float kMinSheenRoughness = 0.07;

/// Reflectance at normal incidence of the clear coat (ior 1.5, KHR_materials_clearcoat).
public static const float kClearcoatF0 = 0.04;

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
    public bool foliage;                    // thin vegetation (wind): its two sides see the same probes
    public float3 backTransmittance;        // light left after crossing the object where no shadow map tells (1 = thin)
    public float3 scatterRadius;            // Burley scatter distance per channel (world units)
    public float3 sheenColor;               // KHR_materials_sheen color (0 = no sheen)
    public float sheenRoughness;            // perceptual, >= kMinSheenRoughness
    public uint sheenLut;                   // sampled 2D: sheen directional albedo by (NoV, sheen roughness)
    public float sheenAlbedoV;              // the sheen's directional albedo toward the eye (prepareSheen)
    public float anisotropy;                // KHR_materials_anisotropy strength (0 = isotropic)
    public float3 anisotropicT;             // the anisotropy direction (world, unit, on the surface); hair: the strand
    public float3 anisotropicB;             // normal x anisotropicT
    public bool hair;                       // shade with the hair BSDF (hairBSDF)
    public float hairShift;                 // cuticle tilt (radians)
    public float hairScatter;               // multiple scattering between strands (0..1)
    public float hairSpecular;              // primary highlight scale
    public float clearcoat;                 // KHR_materials_clearcoat weight (0 = no coat)
    public float clearcoatRoughness;        // perceptual
    public float3 clearcoatNormal;          // world, normalized: the geometry's, or the coat's normal map
    public float clearcoatFresnelV;         // the coat's share of the light toward the eye (prepareLayers)
};

/// Light leaving a surface toward the eye, kept apart: subsurface materials scatter the
/// diffuse and transmitted parts.
public struct Lighting {
    public float3 diffuse;     // diffuse reflection
    public float3 specular;    // specular reflection
    public float3 transmitted; // diffuse transmission: light from the far side
    public float3 sheen;       // the sheen lobe (the other parts are already dimmed by it)
    public float3 clearcoat;   // the clear coat lobe (every other part is already dimmed by it)
    // Ambient light only: what the specular part reflects of the environment, so that
    // specular = reflectance x the environment's radiance along the reflection
    // (ambientReflection in iroha.lighting; screen-space reflections replace that radiance).
    public float3 reflectance;
    // Ambient light only: the same for the clear coat's lobe (`clearcoat` = this x the
    // radiance along the coat's reflection, from its own normal and roughness).
    public float3 clearcoatReflectance;
};

public Lighting lighting(float3 diffuse, float3 specular, float3 transmitted = float3(0.0)) {
    Lighting l;
    l.diffuse = diffuse;
    l.specular = specular;
    l.transmitted = transmitted;
    l.sheen = float3(0.0);
    l.clearcoat = float3(0.0);
    l.reflectance = float3(0.0);
    l.clearcoatReflectance = float3(0.0);
    return l;
}

/// The material has a clear coat.
public bool hasClearcoat(SurfaceData s) {
    return s.clearcoat > 0.0;
}

/// Share of the light from the layers under the clear coat that gets out through it
/// toward the eye (KHR_materials_clearcoat: 1 - clearcoat x Fresnel(coat normal, V)).
public float clearcoatScaling(SurfaceData s) {
    return 1.0 - s.clearcoatFresnelV;
}

/// Set the view-dependent clear coat term once per fragment, before the evaluate functions.
public void prepareClearcoat(inout SurfaceData s, float3 V) {
    s.clearcoatFresnelV = hasClearcoat(s)
                              ? s.clearcoat * F_Schlick(float3(kClearcoatF0), max(dot(s.clearcoatNormal, V), 1e-4)).x
                              : 0.0;
}

/// Set every view-dependent layer term (sheen, clear coat) once per fragment.
public void prepareLayers(inout SurfaceData s, float3 V) {
    prepareSheen(s, V);
    prepareClearcoat(s, V);
}

/// The clear coat's GGX lobe toward V for light from L (per unit radiance, with the
/// cosine and the coat's weight).
public float clearcoatLight(SurfaceData s, float3 V, float3 L) {
    float3 N = s.clearcoatNormal;
    float NoL = saturate(dot(N, L));
    if (NoL <= 0.0) return 0.0;
    float3 H = normalize(V + L);
    float NoV = max(dot(N, V), 1e-4);
    float NoH = saturate(dot(N, H));
    float VoH = saturate(dot(V, H));
    float a = max(s.clearcoatRoughness * s.clearcoatRoughness, 0.002);
    return s.clearcoat * D_GGX(NoH, a) * V_SmithGGXCorrelated(NoV, NoL, a) * F_Schlick(float3(kClearcoatF0), VoH).x * NoL;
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

/// Anisotropic GGX (Burley 2012): roughness `at` along T, `ab` along B.
public float D_GGXAnisotropic(float NoH, float ToH, float BoH, float at, float ab) {
    float a2 = at * ab;
    float3 f = float3(ab * ToH, at * BoH, a2 * NoH);
    float w2 = a2 / dot(f, f);
    return a2 * w2 * w2 * INV_PI;
}

/// Height-correlated Smith visibility for anisotropic GGX (Heitz 2014).
public float V_SmithGGXCorrelatedAnisotropic(float NoV, float NoL, float ToV, float BoV, float ToL, float BoL,
                                              float at, float ab) {
    float lv = NoL * length(float3(at * ToV, ab * BoV, NoV));
    float ll = NoV * length(float3(at * ToL, ab * BoL, NoL));
    return saturate(0.5 / max(lv + ll, 1e-5));
}

/// The reflection vector for environment lookups: anisotropic surfaces bend the normal
/// toward the direction across the anisotropy (the glTF sample viewer's bent normal), so
/// the reflection stretches along it.
public float3 reflectionVector(SurfaceData s, float3 V) {
    float3 N = s.normal;
    if (s.anisotropy > 0.0) {
        float3 tangentAcross = cross(s.anisotropicB, V);
        float3 normalAcross = cross(tangentAcross, s.anisotropicB);
        float bend = 1.0 - s.anisotropy * (1.0 - s.roughness);
        bend = bend * bend;
        bend = bend * bend;
        float3 bent = lerp(normalAcross, N, bend);
        N = dot(bent, bent) > 1e-10 ? normalize(bent) : N;
    }
    return reflect(-V, N);
}

float hairGaussian(float width, float x) {
    return exp(-0.5 * x * x / (width * width)) / (sqrt(TWO_PI) * width);
}

float hairFresnel(float cosTheta) {
    const float f0 = 0.04652; // ((1 - 1.55) / (1 + 1.55))^2: keratin
    float m = 1.0 - saturate(cosTheta);
    float m2 = m * m;
    return f0 + (1.0 - f0) * m2 * m2 * m;
}

/// The hair's fake normal: the view direction made perpendicular to the strand.
public float3 hairNormal(SurfaceData s, float3 V) {
    float3 n = V - s.anisotropicT * dot(V, s.anisotropicT);
    return dot(n, n) > 1e-8 ? normalize(n) : s.normal;
}

/// Hair fiber scattering toward V of light from L (no cosine factor: it is part of the
/// model), after Marschner et al. 2003 in Karis's approximation ("Physically Based Hair
/// Shading in Unreal", 2016): `primary` is R, the white reflection off the cuticle,
/// shifted toward the root; `rest` is TT (through the fiber, lit from behind; scaled by
/// `backlit`), TRT (the base-colored secondary highlight, shifted toward the tip) and a
/// Kajiya-Kay-like term for light scattered between strands. `area` widens the lobes for
/// broad light (environment).
public void hairBSDF(SurfaceData s, float3 L, float3 V, float backlit, float area, out float3 primary, out float3 rest) {
    float3 T = s.anisotropicT;
    float VoL = dot(V, L);
    float sinThetaL = clamp(dot(T, L), -1.0, 1.0);
    float sinThetaV = clamp(dot(T, V), -1.0, 1.0);
    float cosThetaD = max(cos(0.5 * abs(asin(sinThetaV) - asin(sinThetaL))), 0.05);
    float3 Lp = L - sinThetaL * T;
    float3 Vp = V - sinThetaV * T;
    float cosPhi = dot(Lp, Vp) * rsqrt(dot(Lp, Lp) * dot(Vp, Vp) + 1e-4);
    float cosHalfPhi = sqrt(saturate(0.5 + 0.5 * cosPhi));
    float nPrime = 1.19 / cosThetaD + 0.36 * cosThetaD;
    float shift = s.hairShift;
    float r2 = s.roughness * s.roughness;

    // R: the cuticle's reflection.
    float sa = sin(-2.0 * shift);
    float ca = cos(-2.0 * shift);
    float rShift = 2.0 * sa * (ca * cosHalfPhi * sqrt(max(1.0 - sinThetaV * sinThetaV, 0.0)) + sa * sinThetaV);
    float mR = hairGaussian(max((area + r2) * sqrt(2.0) * cosHalfPhi, 1e-3), sinThetaL + sinThetaV - rShift);
    float fR = hairFresnel(sqrt(saturate(0.5 + 0.5 * VoL)));
    primary = float3(s.hairSpecular * mR * 0.25 * cosHalfPhi * fR * lerp(1.0, backlit, saturate(-VoL)));

    // TT: through the fiber.
    float mTT = hairGaussian(area + 0.5 * r2, sinThetaL + sinThetaV - shift);
    float a = 1.0 / nPrime;
    float h = cosHalfPhi * (1.0 + a * (0.6 - 0.8 * cosPhi));
    float fTT = hairFresnel(cosThetaD * sqrt(saturate(1.0 - h * h)));
    float3 absorbTT = pow(s.albedo, 0.5 * sqrt(saturate(1.0 - h * h * a * a)) / cosThetaD);
    rest = mTT * exp(-3.65 * cosPhi - 3.98) * (1.0 - fTT) * (1.0 - fTT) * absorbTT * backlit;

    // TRT: in, reflected inside, out.
    float mTRT = hairGaussian(area + 2.0 * r2, sinThetaL + sinThetaV - 4.0 * shift);
    float fTRT = hairFresnel(cosThetaD * 0.5);
    float3 absorbTRT = pow(s.albedo, 0.8 / cosThetaD);
    rest += mTRT * exp(17.0 * cosPhi - 16.78) * (1.0 - fTRT) * (1.0 - fTRT) * fTRT * absorbTRT;

    // Multiple scattering between strands.
    float kajiya = 1.0 - abs(dot(T, L));
    float wrapped = saturate((dot(hairNormal(s, V), L) + 1.0) * 0.25);
    rest += sqrt(s.albedo) * (INV_PI * lerp(wrapped, kajiya, 0.33) * s.hairScatter);
    primary = max(primary, float3(0.0));
    rest = max(rest, float3(0.0));
}

public float3 F_Schlick(float3 f0, float VoH) {
    float f = pow(1.0 - VoH, 5.0);
    return f0 + (1.0 - f0) * f;
}

/// Outgoing radiance towards V from a light of radiance `lightColor` arriving from L.
public Lighting evaluateLight(SurfaceData s, float3 V, float3 L, float3 lightColor) {
    if (s.hair) {
        // Hair: light from any side (through the strands from behind).
        float3 primary, rest;
        hairBSDF(s, L, V, 1.0, 0.0, primary, rest);
        return lighting(rest * lightColor, primary * lightColor);
    }
    // The clear coat has its own normal: it can catch light the base does not.
    float3 coat = hasClearcoat(s) ? clearcoatLight(s, V, L) * lightColor : float3(0.0);
    float3 N = s.normal;
    float3 H = normalize(V + L);
    float NoL = saturate(dot(N, L));
    if (NoL <= 0.0) {
        Lighting none = lighting(float3(0.0), float3(0.0));
        none.clearcoat = coat;
        return none;
    }
    float NoV = max(dot(N, V), 1e-4);
    float NoH = saturate(dot(N, H));
    float VoH = saturate(dot(V, H));

    float a = max(s.roughness * s.roughness, 0.002);
    float3 f0 = lerp(float3(s.f0), s.albedo, s.metallic);
    float3 F = F_Schlick(f0, VoH);
    float3 specular;
    if (s.anisotropy > 0.0) {
        // Rougher along the anisotropy direction (KHR_materials_anisotropy).
        float at = lerp(a, 1.0, s.anisotropy * s.anisotropy);
        float3 T = s.anisotropicT;
        float3 B = s.anisotropicB;
        specular = D_GGXAnisotropic(NoH, dot(T, H), dot(B, H), at, a) *
                   V_SmithGGXCorrelatedAnisotropic(NoV, NoL, dot(T, V), dot(B, V), dot(T, L), dot(B, L), at, a) * F;
    } else {
        specular = D_GGX(NoH, a) * V_SmithGGXCorrelated(NoV, NoL, a) * F;
    }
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
    if (hasClearcoat(s)) {
        // Everything under the coat loses what it reflects toward the eye.
        float keep = clearcoatScaling(s);
        l.diffuse *= keep;
        l.specular *= keep;
        l.sheen *= keep;
        l.clearcoat = coat;
    }
    return l;
}

/// Diffuse transmission of a light of radiance `lightColor` arriving from L on the far
/// side of the surface (already dimmed by what it crossed): diffuseTransmissionColor / pi.
public float3 evaluateTransmittedLight(SurfaceData s, float3 L, float3 lightColor) {
    float NoL = saturate(-dot(s.normal, L));
    // Leaving through the sheen and the clear coat.
    float keep = (1.0 - max3(s.sheenColor) * s.sheenAlbedoV) * clearcoatScaling(s);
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

/// Ambient light on hair, of radiance `radiance` (irradiance / pi) around the hair's fake
/// normal: the hair BSDF lit from that normal with widened lobes, times pi (Karis 2016).
public Lighting evaluateHairAmbient(SurfaceData s, float3 V, float3 radiance) {
    float3 primary, rest;
    hairBSDF(s, hairNormal(s, V), V, 0.0, 0.2, primary, rest);
    return lighting(rest * radiance * (PI * s.occlusion), primary * radiance * (PI * s.occlusion));
}

/// Hemispheric ambient light: `sky` from +Y, `ground` from -Y.
public Lighting evaluateAmbient(SurfaceData s, float3 V, float3 sky, float3 ground) {
    if (s.hair) return evaluateHairAmbient(s, V, lerp(ground, sky, hairNormal(s, V).y * 0.5 + 0.5));
    float3 N = s.normal;
    float NoV = max(dot(N, V), 1e-4);
    float3 R = reflectionVector(s, V);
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
    float3 reflectance = envBRDFApprox(f0, s.roughness, NoV) * s.occlusion;
    Lighting l = lighting(diffuse * s.occlusion, reflected * reflectance, transmitted * s.occlusion);
    l.reflectance = reflectance;
    if (hasSheen(s)) {
        float keep = 1.0 - max3(s.sheenColor) * s.sheenAlbedoV;
        float3 sheenLight = lerp(lerp(ground, sky, R.y * 0.5 + 0.5), irradiance, s.sheenRoughness * s.sheenRoughness);
        l.diffuse *= keep;
        l.specular *= keep;
        l.reflectance *= keep;
        l.transmitted *= keep;
        l.sheen = sheenLight * s.sheenColor * s.sheenAlbedoV * s.occlusion;
    }
    if (hasClearcoat(s)) {
        // The coat's mirror of the hemisphere, as ambientReflection in iroha.lighting
        // computes it (screen-space reflections swap it out).
        float keep = clearcoatScaling(s);
        l.diffuse *= keep;
        l.specular *= keep;
        l.reflectance *= keep;
        l.transmitted *= keep;
        l.sheen *= keep;
        float3 Nc = s.clearcoatNormal;
        float3 Rc = reflect(-V, Nc);
        float3 coatIrradiance = lerp(ground, sky, Nc.y * 0.5 + 0.5);
        float3 coatLight = lerp(lerp(ground, sky, Rc.y * 0.5 + 0.5), coatIrradiance,
                                s.clearcoatRoughness * s.clearcoatRoughness);
        float3 coatReflectance = s.clearcoat *
                                 envBRDFApprox(float3(kClearcoatF0), s.clearcoatRoughness, max(dot(Nc, V), 1e-4)) *
                                 s.occlusion;
        l.clearcoat = coatLight * coatReflectance;
        l.clearcoatReflectance = coatReflectance;
    }
    return l;
}
