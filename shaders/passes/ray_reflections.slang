// Ray-traced reflections (ReflectionSettings::rayTraced): mirrors that show what is off screen,
// behind the camera and behind the things in front. They take the place of csTrace and csTemporal
// of passes/reflections.slang and work at full resolution. Needs VK_KHR_ray_query; the pipelines
// are only created where the GPU has it.
//
//   csTrace       smooth surfaces: one ray per pixel along the mirror direction, noise-free.
//                 Rougher ones: a random direction of their lobe (GGX, visible normals), with
//                 halfResolution at one pixel of each 2 x 2, another one every frame. Over
//                 rayRoughness, the march through the depth buffer alone, as without rays.
//                 Where a ray ends on something the camera sees, too, the color on screen is
//                 taken (its fog removed); elsewhere the hit is shaded like the mesh pass
//                 does it: its textures at the mip a cone of the ray's width asks for, every
//                 light with the shadow maps where they reach and shadow rays where not, and
//                 the ambient light with the probe grids of global illumination. A mirror seen in a
//                 mirror sends the ray on, up to `bounces` times.
//                 Things the acceleration structure holds in another shape than the screen
//                 shows (displacement mapping) are met by the march through the depth buffer.
//                 Out: premultiplied radiance and confidence; and how far away what is
//                 reflected is (< 0 = not traced)
//   csFilter      rough surfaces: gathers the traced pixels around, as far as the lobe is
//                 wide there: little near a contact, more for what is far away
//   csAccumulate  rough surfaces: blends with earlier frames, following the surface or, the
//                 smoother it is, what it reflects
//   psComposite   swaps the environment's share of the ambient specular term for the result

import iroha.common;
import iroha.bindless;
import iroha.scene;
import iroha.cloud_shadows;
import iroha.pbr;
import iroha.lighting;
import iroha.fog;
import iroha.gi;
import iroha.rays;
import iroha.screen_trace;

struct RayReflectionPush {
    uint4 pyramid[3];     // see ReflectionPush in passes/reflections.slang
    SceneGlobals* globals;
    uint levels;
    uint color;           // sampled: the scene color, mipmapped
    uint colorLevels;
    uint depth;
    uint normal;          // sampled: shading normal x 0.5 + 0.5; a: 0 = the rays do not know this surface
    uint weight;
    uint target;          // storage: radiance and confidence
    uint distanceOut;     // storage: how far away what is reflected is (m)
    uint2 size;
    uint frame;
    uint steps;           // of the march through the depth buffer, for rough surfaces
    float thickness;
    float maxRoughness;
    float rayRoughness;   // rougher surfaces march alone
    uint flags;           // bits 0-3: bounces, 4-7: shadow rays per hit, then FLAG_*
    float rayDistance;
    uint pad;
};

struct FilterPush {
    SceneGlobals* globals;
    uint depth;
    uint normal;
    uint weight;
    uint source;          // sampled: radiance and confidence
    uint distanceIn;      // sampled
    uint target;          // storage
    uint distanceOut;     // storage (csFilter)
    uint velocity;        // sampled (csAccumulate)
    uint history;         // sampled (csAccumulate)
    float feedback;       // history weight (0 = none)
    float historyScale;   // pre-exposure change since last frame
    float maxRoughness;
    float rayRoughness;
    uint frame;
    uint flags;
    uint pad;
    uint2 size;
    uint2 pad1;
};

[[vk::push_constant]] ConstantBuffer<RayReflectionPush> gPush;
[[vk::push_constant]] ConstantBuffer<FilterPush> gFilterPush;

static const uint FLAG_HALF = 1u << 8;         // rough surfaces: one pixel of each 2 x 2
static const uint FLAG_REUSE = 1u << 9;        // take what is on screen from there
static const uint FLAG_UNKNOWN = 1u << 10;     // there are surfaces the rays do not know (see `normal`)

/// Up to this roughness a surface is a mirror: one ray tells all there is to see.
static const float MIRROR = 0.12;
/// Smooth and reflective enough for a mirror within a mirror.
static const float MIRROR_IN_MIRROR = 0.3;
static const float SKY_DISTANCE = 30000.0;

/// The pixel of each 2 x 2 that rough surfaces trace this frame.
int2 tracedOffset(uint frame) {
    const int2 pattern[4] = { int2(0, 0), int2(1, 1), int2(1, 0), int2(0, 1) };
    return pattern[frame & 3u];
}

/// A microfacet normal of a GGX surface as seen from `V`, in proportion to how much of it
/// is seen (Dupuy and Benyoub 2023). The tail of the lobe is left out: it is what flickers.
float3 visibleNormal(float3 N, float3 V, float alpha, float2 u) {
    float3 T = normalize(cross(abs(N.y) < 0.99 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0), N));
    float3 B = cross(N, T);
    float3 v = float3(dot(V, T), dot(V, B), dot(V, N));
    float3 vs = normalize(float3(v.xy * alpha, v.z));
    float phi = TWO_PI * u.x;
    float z = (1.0 - 0.85 * u.y) * (1.0 + vs.z) - vs.z;
    float r = sqrt(saturate(1.0 - z * z));
    float3 h = float3(r * cos(phi), r * sin(phi), z) + vs;
    float3 m = normalize(float3(h.xy * alpha, max(h.z, 1e-6)));
    return T * m.x + B * m.y + N * m.z;
}

/// The sky as a ray along `dir` sees it: without the sun, which is a light.
float3 skyAlong(SceneGlobals* g, float3 dir, float roughness) {
    if (g.ambientMode == AMBIENT_ENVIRONMENT && (roughness > MIRROR || uint64_t(g.clouds) != 0)) {
        return gTexturesCube[g.environmentCube].SampleLevel(gSamplers[SAMPLER_LINEAR_CLAMP], dir,
                                                            roughness * g.environment.y).rgb * g.environment.x;
    }
    if (g.skyMode != SKY_NONE) return skyBackground(g, dir);
    return lerp(g.ambientGround.rgb, g.ambientSky.rgb, dir.y * 0.5 + 0.5);
}

/// A texture read at the mip that suits a footprint `width` meters wide on the triangle.
/// `scale`: log2 of the UV units per meter.
float4 sampleCone(uint packed, float2 uv, float scale, float width, float4 fallback) {
    if (packed != NO_TEXTURE) {
        float2 size = float2(textureSize2D(textureIndex(packed)));
        float lod = scale + log2(max(width, 1e-7)) + 0.5 * log2(size.x * size.y);
        fallback = sampleTexture2DLevel(textureIndex(packed), samplerIndex(packed), uv, max(lod, 0.0));
    }
    return fallback;
}

/// The sun's shadow from the first cascade that holds the point; -1 = none does.
float mappedSunShadow(SceneGlobals* g, float3 P, float3 N, float3 L) {
    float NoL = saturate(dot(N, L));
    uint cascade = NO_INDEX;
    for (uint c = 0; c < g.cascadeCount; ++c) {
        GpuShadow s = g.shadows[c];
        float4 clip = shadowClip(s, P + N * (s.texelScale * g.shadowParams.x * (1.5 - NoL)));
        float2 uv = clip.xy * 0.5 + 0.5;
        if (cascade == NO_INDEX && all(uv > 0.01) && all(uv < 0.99) && clip.z > 0.0) cascade = c;
    }
    float shadow = -1.0;
    if (cascade != NO_INDEX) {
        GpuShadow s = g.shadows[cascade];
        shadow = sampleShadow(g, s, P + N * (s.texelScale * g.shadowParams.x * (1.5 - NoL)), g.shadowParams.y);
    }
    return shadow;
}

/// What a point on a surface sends toward the ray.
struct RaySurface {
    float3 position, geometric, normal;
    float3 radiance;      // without what its smooth layer reflects of the surroundings
    float3 specular;      // that part, from the ambient light
    float3 reflectance;   // specular = reflectance x the radiance reflected
    float roughness;
};

/// A point or spot light's light at `P` without shadows, its direction and distance.
float3 localLight(SceneGlobals* g, GpuLight l, float3 P, out float3 L, out float distance) {
    float3 to = l.position - P;
    float d2 = dot(to, to);
    L = to * rsqrt(max(d2, 1e-8));
    distance = sqrt(d2);
    float a = distanceAttenuation(d2, l.range);
    if (l.type == LIGHT_SPOT) a *= spotAttenuation(l, L);
    return l.color * a;
}

/// The light on a hit `t` meters along its ray: `r.radiance`, `specular` and `reflectance`.
void light(SceneGlobals* g, SurfaceData s, float3 V, float t, uint shadowRays, inout RaySurface r) {
    GpuGi* gi = g.gi;
    prepareLayers(s, V);
    Lighting ambient = evaluateAmbientLight(g, s, r.position, V);
    float3 sum = ambient.diffuse + ambient.transmitted + ambient.sheen + ambient.clearcoat;
    r.specular = ambient.specular;
    if (!s.hair && s.anisotropy == 0.0) r.reflectance = ambient.reflectance;

    bool through = s.diffuseTransmission > 0.0 || s.hair; // light from behind counts, too
    float bias = 1e-3 + 2e-6 * max3(abs(r.position)) + 1e-4 * t;
    // Shadow rays go to the lamps that matter: those with a fair share of their light here.
    uint count = g.directionalCount + gi.localLightCount;
    float total = 0.0;
    for (uint j = g.directionalCount; j < count; ++j) {
        float3 L;
        float d;
        total += luminance(localLight(g, g.lights[gi.lights[j] & 0x7FFFFFFFu], r.position, L, d));
    }
    // One loop for all lights: the code of the rays and the BRDF is large, and llvmpipe crashes in
    // a shader with five ray queries.
    uint left = shadowRays;
    for (uint i = 0; i < count; ++i) {
        uint entry = gi.lights[i];
        uint index = entry & 0x7FFFFFFFu;
        GpuLight l = g.lights[index];
        bool sun = i < g.directionalCount;
        float3 L;
        float d;
        float3 color = localLight(g, l, r.position, L, d);
        if (sun) {
            L = -l.direction;
            d = 1e5;
            color = l.color * cloudShadow(g, index, r.position);
        }
        float NoL = dot(r.geometric, L);
        if (max3(color) > 0.0 && (NoL > 0.0 || through)) {
            float3 side = NoL >= 0.0 ? r.geometric : -r.geometric;
            float shadow = -1.0;
            if (sun && int(index) == g.sunShadowLight) shadow = mappedSunShadow(g, r.position, side, L);
            if (!sun && l.shadow >= 0) shadow = localLightShadow(g, l, r.position, side, L);
            if (shadow < 0.0) {
                float share = sun ? 1.0 : saturate(luminance(color) / total * 20.0 - 1.0); // from 5 % on, fully from 10 %
                shadow = 1.0;
                if ((entry >> 31) != 0 && share > 0.0 && (sun || left > 0)) {
                    if (!sun) left -= 1;
                    float open = shadowRay(g, r.position + side * bias, L, max(d - 2.0 * bias, 0.0), MASK_REFLECTED_SHADOW);
                    shadow = lerp(1.0, open, share);
                }
            }
            Lighting e = evaluateLight(s, V, L, color * shadow);
            sum += e.diffuse + e.specular + e.sheen + e.clearcoat;
            if (s.diffuseTransmission > 0.0) sum += evaluateTransmittedLight(s, L, color * shadow * s.backTransmittance);
        }
    }
    r.radiance = sum + s.emissive * (g.exposure.y * clearcoatScaling(s));
}

/// Shade what a ray along `dir` met. `width`: of the ray's cone there (m).
RaySurface shadeHit(SceneGlobals* g, Hit hit, float3 dir, float width, uint shadowRays) {
    GpuDraw draw = g.draws[hit.draw];
    GpuMaterial m = g.materials[materialIndex(draw)];
    Vertex v[3];
    triangleOf(g, draw, hit.primitive, v);
    float3 b = float3(1.0 - hit.bary.x - hit.bary.y, hit.bary);
    float3 p0 = transformPoint(draw, v[0].position);
    float3 e1 = transformPoint(draw, v[1].position) - p0;
    float3 e2 = transformPoint(draw, v[2].position) - p0;
    float3 area = cross(e1, e2);
    float2 d1 = v[1].uv - v[0].uv, d2 = v[2].uv - v[0].uv;
    float worldArea = max(length(area), 1e-20);
    float scale = 0.5 * log2(max(abs(d1.x * d2.y - d1.y * d2.x), 1e-20) / worldArea);
    float2 uv = v[0].uv * b.x + v[1].uv * b.y + v[2].uv * b.z;

    RaySurface r;
    r.position = p0 + e1 * b.y + e2 * b.z;
    r.geometric = area / worldArea;
    float3 V = -dir;
    // Smooth normals point to the same side as the geometry; both toward the viewer.
    float3 N = transformNormal(draw, v[0].normal * b.x + v[1].normal * b.y + v[2].normal * b.z);
    N *= rsqrt(max(dot(N, N), 1e-30));
    if (dot(N, r.geometric) < 0.0) r.geometric = -r.geometric;
    bool front = dot(r.geometric, V) >= 0.0;
    if (!front) {
        N = -N;
        r.geometric = -r.geometric;
    }
    // The cone's footprint is longer on surfaces it grazes (the mean of both axes).
    width *= rsqrt(max(abs(dot(r.geometric, dir)), 0.05));

    float4 baseColor = m.baseColorFactor * sampleCone(m.baseColorTexture, uv, scale, width, float4(1.0));
    float4 mr = sampleCone(m.metallicRoughnessTexture, uv, scale, width, float4(1.0));
    SurfaceData s;
    s.albedo = baseColor.rgb;
    s.metallic = saturate(m.metallic * mr.b);
    s.roughness = clamp(m.roughness * mr.g, 0.045, 1.0);
    s.occlusion = 1.0 + m.occlusionStrength * (sampleCone(m.occlusionTexture, uv, scale, width, float4(1.0)).r - 1.0);
    s.emissive = m.emissive * sampleCone(m.emissiveTexture, uv, scale, width, float4(1.0)).rgb;
    s.f0 = dielectricF0(max(m.ior, 1.0));
    s.transmission = 0.0;
    s.foliage = m.windBend > 0.0 || m.windFlutter > 0.0;
    s.scatterRadius = float3(0.0);
    s.diffuseTransmission = 0.0;
    s.diffuseTransmissionColor = float3(1.0);
    s.backTransmittance = float3(1.0);
    if (m.diffuseTransmission > 0.0 && m.thickness <= 0.0) {
        s.diffuseTransmission = saturate(m.diffuseTransmission *
                                         sampleCone(m.diffuseTransmissionTexture, uv, scale, width, float4(1.0)).a);
        s.diffuseTransmissionColor = m.diffuseTransmissionColor *
                                     sampleCone(m.diffuseTransmissionColorTexture, uv, scale, width, float4(1.0)).rgb;
    }
    s.sheenColor = m.sheenColor;
    if (any(m.sheenColor > 0.0)) s.sheenColor *= sampleCone(m.sheenColorTexture, uv, scale, width, float4(1.0)).rgb;
    s.sheenRoughness = clamp(m.sheenRoughness, kMinSheenRoughness, 1.0);
    s.sheenLut = g.sheenLut;
    s.sheenAlbedoV = 0.0;
    s.clearcoat = 0.0;
    if (m.clearcoat > 0.0) s.clearcoat = saturate(m.clearcoat * sampleCone(m.clearcoatTexture, uv, scale, width, float4(1.0)).r);
    s.clearcoatRoughness = clamp(m.clearcoatRoughness, 0.045, 1.0);
    s.clearcoatNormal = N;
    s.clearcoatFresnelV = 0.0;

    float4 t4 = v[0].tangent * b.x + v[1].tangent * b.y + v[2].tangent * b.z;
    float3 T = float3(dot(draw.model[0].xyz, t4.xyz), dot(draw.model[1].xyz, t4.xyz), dot(draw.model[2].xyz, t4.xyz));
    if (!front) T = -T;
    T -= N * dot(N, T);
    T = dot(T, T) > 1e-12 ? normalize(T) : normalize(cross(N, abs(N.y) < 0.9 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0)));
    float3 B = cross(N, T) * (t4.w < 0.0 ? -1.0 : 1.0);
    if (m.normalTexture != NO_TEXTURE) {
        float3 tn = sampleCone(m.normalTexture, uv, scale, width, float4(0.5, 0.5, 1.0, 1.0)).xyz * 2.0 - 1.0;
        tn.xy *= m.normalScale;
        N = normalize(tn.x * T + tn.y * B + tn.z * N);
    }
    s.normal = N;
    s.hair = (m.flags & MATERIAL_HAIR) != 0;
    s.hairShift = m.hairShift;
    s.hairScatter = m.hairScatter;
    s.hairSpecular = m.hairSpecular;
    s.anisotropy = s.hair ? 0.0 : saturate(m.anisotropyStrength);
    float cr = cos(m.anisotropyRotation), sr = sin(m.anisotropyRotation);
    s.anisotropicT = normalize(T * cr + B * sr);
    s.anisotropicB = normalize(cross(N, s.anisotropicT));
    if (s.hair) s.metallic = 0.0;

    r.normal = N;
    r.roughness = s.roughness;
    r.specular = float3(0.0);
    r.reflectance = float3(0.0);
    if ((m.flags & MATERIAL_UNLIT) != 0) r.radiance = s.albedo;
    else light(g, s, V, hit.t, shadowRays, r);
    return r;
}

/// The height fog over `len` meters from `P`: rgb its light, a the share of what is behind it.
float4 fogAlong(SceneGlobals* g, float3 P, float3 dir, float len) {
    GpuFog* f = g.fog;
    float4 fog = float4(0.0, 0.0, 0.0, 1.0);
    len = min(len, f.maxDistance);
    if ((f.flags & FOG_ENABLED) != 0) fog.a = exp(-heightFogOpticalDepth(f, P.y, P.y + dir.y * len, len));
    if (fog.a < 0.999) {
        // Lit as at its middle.
        float3 middle = P + dir * (0.5 * min(len, 50.0));
        float3 light = ambientAverage(g);
        if (giEnabled(g)) {
            GiLight l = giSample(g.gi, middle, float3(0.0), float3(0.0), dir);
            light = lerp(light, l.irradiance / max(l.weight, 1e-4) * g.gi.intensity, l.weight);
        }
        light *= f.ambientScale;
        for (uint i = 0; i < g.directionalCount; ++i) {
            GpuLight l = g.lights[i];
            float open = 1.0;
            if ((g.gi.lights[i] >> 31) != 0) open = shadowRay(g, middle, -l.direction, 1e5, MASK_REFLECTED_SHADOW);
            light += l.color * (open * cloudShadowMean(g, i) * henyeyGreenstein(-dot(l.direction, dir), f.anisotropy));
        }
        fog.rgb = f.albedo * light * (1.0 - fog.a);
    }
    return fog;
}

struct Seen {
    float3 radiance;
    float distance; // of the first thing met
};

/// The nearest front face (or double-sided one: the others are not drawn, either) along a ray.
Hit nearestVisible(SceneGlobals* g, float3 origin, float3 dir, float tMax) {
    Hit hit;
    hit.t = -1.0;
    hit.draw = hit.primitive = 0;
    hit.bary = float2(0.0);
    float start = 0.0;
    bool found = false;
    for (uint i = 0; i < 7; ++i) {
        if (!found) {
            hit = traceRay(g, origin, dir, start, tMax, MASK_REFLECTED, RAY_FLAG_NONE, 1024.0);
            found = hit.t < 0.0;
            if (!found) {
                GpuDraw draw = g.draws[hit.draw];
                Vertex v[3];
                triangleOf(g, draw, hit.primitive, v);
                float3 p0 = transformPoint(draw, v[0].position);
                float3 n = cross(transformPoint(draw, v[1].position) - p0, transformPoint(draw, v[2].position) - p0);
                found = dot(n, dir) < 0.0 || (g.materials[materialIndex(draw)].flags & MATERIAL_DOUBLE_SIDED) != 0;
                start = hit.t * (1.0 + 1e-5) + 1e-4;
            }
        }
    }
    if (!found) hit.t = -1.0;
    return hit;
}

/// How much what is on screen at a point tells about it (0..1), and its color there.
float4 screenAt(SceneGlobals* g, RayReflectionPush pc, float3 P, float3 dir, float footprint) {
    float4 clip = mul(g.viewProj, float4(P, 1.0));
    float4 seen = float4(0.0);
    float2 uv = clip.xy / max(clip.w, 1e-6) * 0.5 + 0.5;
    float2 edge = min(uv, 1.0 - uv);
    if (clip.w > 0.0 && min(edge.x, edge.y) > 0.0) {
        int2 pixel = clamp(int2(uv * g.viewport.xy), int2(0), int2(g.viewport.xy) - 1);
        float z = viewDepthOf(g, P);
        float there = viewDepthOf(g, worldAt(g, float2(pixel) + 0.5, loadTexture2D(pc.depth, pixel).r));
        float4 w = loadTexture2D(pc.weight, pixel);
        float3 N = normalize(loadTexture2D(pc.normal, pixel).xyz * 2.0 - 1.0);
        // The camera must look at the same surface, and neither of the two along it: there, one
        // sheet of cloth would show through another.
        float3 seenFrom = viewDirection(g, P);
        float facing = dot(N, seenFrom);
        float tolerance = 0.0006 * z / max(facing, 0.1) + 0.001;
        float share = 1.0 - smoothstep(tolerance, 2.0 * tolerance, abs(there - z));
        share *= smoothstep(0.1, 0.25, facing) * smoothstep(0.1, 0.25, -dot(N, dir));
        share *= smoothstep(0.0, 0.05, min(edge.x, edge.y));
        // Another mirror shows the camera something else than the ray.
        if (w.a > 0.0) share *= 1.0 - smoothstep(0.1, 0.3, max3(w.rgb)) * (1.0 - smoothstep(0.2, 0.4, w.a));
        if (share > 0.0) {
            float lod = clamp(log2(max(footprint / giPixelSize(g, z), 1.0)), 0.0, float(pc.colorLevels) - 1.0);
            float3 c = sampleTexture2DLevel(pc.color, SAMPLER_LINEAR_CLAMP, uv, lod).rgb;
            // It is seen through the camera's fog: take that off.
            float4 fog = fogAtPoint(g, P, uv * g.viewport.xy, z);
            share *= smoothstep(0.1, 0.4, fog.a);
            seen = float4(max(c - fog.rgb, float3(0.0)) / max(fog.a, 0.1), share);
        }
    }
    return seen;
}

/// What a ray from `P` sees. `width`: of its cone at the start (m), `spread`: gained per meter.
Seen follow(SceneGlobals* g, RayReflectionPush pc, float3 P, float3 dir, float width, float spread, float roughness) {
    uint bounces = max(pc.flags & 15u, 1u);
    float3 sum = float3(0.0);
    float3 through = float3(1.0);
    Seen seen;
    seen.distance = SKY_DISTANCE;
    bool goes = true;
    for (uint bounce = 0; bounce < bounces; ++bounce) {
        if (goes) {
            Hit hit = nearestVisible(g, P, dir, pc.rayDistance);
            bool met = hit.t >= 0.0;
            float t = met ? hit.t : SKY_DISTANCE;
            if (bounce == 0) seen.distance = min(t, SKY_DISTANCE);
            float4 fog = fogAlong(g, P, dir, t);
            sum += through * fog.rgb;
            through *= fog.a;
            goes = false;
            if (!met) {
                sum += through * skyAlong(g, dir, roughness);
            } else {
                width += spread * hit.t;
                float4 screen = float4(0.0);
                if (bounce == 0 && (pc.flags & FLAG_REUSE) != 0) screen = screenAt(g, pc, P + dir * hit.t, dir, width);
                sum += through * screen.rgb * screen.a;
                through *= 1.0 - screen.a;
                if (screen.a < 0.999) {
                    RaySurface s = shadeHit(g, hit, dir, width, (pc.flags >> 4) & 15u);
                    sum += through * s.radiance;
                    float3 next = reflect(dir, s.normal);
                    goes = bounce + 1 < bounces && s.roughness < MIRROR_IN_MIRROR && max3(s.reflectance) > 0.1 &&
                           dot(next, s.geometric) > 0.0;
                    if (goes) {
                        through *= s.reflectance;
                        spread += 0.5 * s.roughness * s.roughness;
                        P = s.position + s.geometric * (1e-3 + 2e-6 * max3(abs(s.position)) + 1e-4 * hit.t);
                        dir = next;
                    } else {
                        sum += through * s.specular;
                    }
                }
            }
        }
    }
    seen.radiance = min(sum, float3(1e4)); // FP16-safe
    return seen;
}

/// The march through the depth buffer of passes/reflections.slang: premultiplied radiance and
/// confidence. `unknown`: only what the acceleration structure does not know counts.
float4 marched(SceneGlobals* g, RayReflectionPush pc, float3 P, float3 N, float3 R, float roughness, bool unknown,
               out float distance) {
    ScreenTrace trace;
    trace.pyramid = pc.pyramid;
    trace.levels = pc.levels;
    trace.steps = pc.steps;
    trace.thickness = pc.thickness;
    distance = SKY_DISTANCE;
    float3 o, hit;
    if (!traceScreen(g, trace, P, N, R, o, hit)) return float4(0.0);
    int2 pixel = clamp(int2(hit.xy), int2(0), int2(g.viewport.xy) - 1);
    float4 n = loadTexture2D(pc.normal, pixel);
    if (unknown && n.a > 0.5) return float4(0.0);
    distance = length(worldAt(g, hit.xy, hit.z) - P);
    float2 uv = hit.xy * g.viewport.zw;
    float2 edge = min(uv, 1.0 - uv);
    float confidence = smoothstep(0.0, 0.08, min(edge.x, edge.y));
    confidence *= saturate(1.0 - 10.0 * dot(normalize(n.xyz * 2.0 - 1.0), R));
    float footprint = length(hit.xy - o.xy) * roughness * roughness;
    float lod = clamp(log2(max(footprint, 1.0)), 0.0, float(pc.colorLevels) - 1.0);
    float3 radiance = min(sampleTexture2DLevel(pc.color, SAMPLER_LINEAR_CLAMP, uv, lod).rgb, float3(1e4));
    return float4(radiance * confidence, confidence);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csTrace(uint3 id: SV_DispatchThreadID) {
    RayReflectionPush pc = gPush;
    SceneGlobals* g = pc.globals;
    if (any(id.xy >= pc.size)) return;
    int2 pixel = int2(id.xy);
    float4 result = float4(0.0);
    float distance = -1.0;
    float4 w = loadTexture2D(pc.weight, pixel);
    float depth = loadTexture2D(pc.depth, pixel).r;
    float roughness = w.a;
    bool traced = roughness > 0.0 && roughness <= pc.maxRoughness && depth > 0.0;
    if (roughness > MIRROR && (pc.flags & FLAG_HALF) != 0)
        traced = traced && all((pixel & 1) == tracedOffset(pc.frame));
    if (traced) {
        float3 N = normalize(loadTexture2D(pc.normal, pixel).xyz * 2.0 - 1.0);
        float3 P = worldAt(g, float2(pixel) + 0.5, depth);
        float3 V = viewDirection(g, P);
        float z = viewDepthOf(g, P);
        // From rayRoughness on, the march alone.
        float byRay = 1.0 - smoothstep(0.75 * pc.rayRoughness, pc.rayRoughness, roughness);
        float3 R = reflectionDirection(N, V, roughness);
        float alpha = roughness * roughness;
        if (roughness > MIRROR && byRay > 0.0) {
            uint seed = (id.x * 1973u + id.y * 9277u + pc.frame * 26699u) | 1u;
            pcg(seed);
            float2 u;
            u.x = random(seed);
            u.y = random(seed);
            float3 D = reflect(-V, visibleNormal(N, V, alpha, u));
            if (dot(D, N) > 0.0) R = D;
        }
        distance = SKY_DISTANCE;
        if (dot(R, N) > 0.0) {
            float4 ray = float4(0.0);
            float4 screen = float4(0.0);
            float screenDistance = SKY_DISTANCE;
            bool unknown = byRay > 0.0;
            if (byRay < 1.0 || (pc.flags & FLAG_UNKNOWN) != 0)
                screen = marched(g, pc, P, N, R, roughness, unknown && byRay >= 1.0, screenDistance);
            distance = screenDistance;
            if (byRay > 0.0) {
                float pixelSize = giPixelSize(g, z);
                float spread = giPixelSize(g, 1.0) + (roughness > MIRROR ? 0.25 : 0.5) * alpha;
                Seen seen = follow(g, pc, P + N * (0.002 * z + 0.001), R, pixelSize, spread, roughness);
                ray = float4(seen.radiance, 1.0);
                // Single bright rays of a rough surface would sparkle.
                if (roughness > MIRROR) ray.rgb *= min(1.0, 20.0 / max(max3(ray.rgb), 1e-6));
                // Something nearer that the rays do not know.
                if (byRay >= 1.0 && screenDistance < seen.distance) ray = ray * (1.0 - screen.a) + screen;
                else distance = byRay > 0.5 ? seen.distance : screenDistance;
            }
            result = lerp(screen, ray, byRay);
            result *= 1.0 - smoothstep(0.75 * pc.maxRoughness, pc.maxRoughness, roughness);
        }
    }
    storeImage2D(pc.target, id.xy, result);
    storeImage2D(pc.distanceOut, id.xy, float4(distance, 0.0, 0.0, 0.0));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csFilter(uint3 id: SV_DispatchThreadID) {
    FilterPush pc = gFilterPush;
    SceneGlobals* g = pc.globals;
    if (any(id.xy >= pc.size)) return;
    int2 pixel = int2(id.xy);
    int2 last = int2(pc.size) - 1;
    float4 center = loadTexture2D(pc.source, pixel);
    float centerDistance = loadTexture2D(pc.distanceIn, pixel).r;
    float roughness = loadTexture2D(pc.weight, pixel).a;
    if (roughness > MIRROR && roughness <= pc.maxRoughness) {
        bool half = (pc.flags & FLAG_HALF) != 0;
        int2 offset = tracedOffset(pc.frame);
        float3 N = normalize(loadTexture2D(pc.normal, pixel).xyz * 2.0 - 1.0);
        float3 P = worldAt(g, float2(pixel) + 0.5, loadTexture2D(pc.depth, pixel).r);
        float z = viewDepthOf(g, P);
        float pixelSize = giPixelSize(g, z);
        // How far away what is reflected is, from the traced pixels around.
        float near = 0.0;
        float count = 0.0;
        for (int y = -1; y <= 1; ++y) {
            for (int x = -1; x <= 1; ++x) {
                int2 t = clamp(pixel + int2(x, y) * (half ? 2 : 1), int2(0), last);
                if (half) t = min((t & ~1) + offset, last);
                float d = loadTexture2D(pc.distanceIn, t).r;
                if (d >= 0.0) {
                    near += 1.0 / (d + 0.01);
                    count += 1.0;
                }
            }
        }
        float away = count > 0.0 ? count / near : 1.0;
        // The width of the lobe on what is reflected, brought back to the surface.
        float radius = 0.7 * roughness * roughness * away / (away + z) * z / pixelSize;
        radius = clamp(radius, half ? 2.0 : 1.0, 20.0);
        uint seed = (id.x * 7919u + id.y * 6131u + pc.frame * 15013u) | 1u;
        pcg(seed);
        float turn = random(seed) * TWO_PI;
        float4 sum = float4(0.0);
        float total = 0.0;
        float sumDistance = 0.0;
        static const uint TAPS = 12;
        for (uint i = 0; i < TAPS; ++i) {
            float r = sqrt((float(i) + 0.25) / float(TAPS));
            float a = turn + float(i) * 2.39996323;
            int2 t = clamp(pixel + int2(round(float2(cos(a), sin(a)) * (r * radius))), int2(0), last);
            if (half) t = min((t & ~1) + offset, last);
            float d = loadTexture2D(pc.distanceIn, t).r;
            float tr = loadTexture2D(pc.weight, t).a;
            if (d < 0.0 || tr <= MIRROR) continue;
            float3 tn = normalize(loadTexture2D(pc.normal, t).xyz * 2.0 - 1.0);
            float3 tp = worldAt(g, float2(t) + 0.5, loadTexture2D(pc.depth, t).r);
            float weight = exp(-r * r * 1.5);
            weight *= exp(-abs(dot(tp - P, N)) / (0.005 * z + 0.002)); // on the same plane
            weight *= pow(saturate(dot(tn, N)), 32.0);
            weight *= exp(-abs(tr - roughness) * 10.0);
            float4 c = loadTexture2D(pc.source, t);
            weight /= 1.0 + max3(c.rgb); // single bright rays count less
            sum += c * weight;
            sumDistance += d * weight;
            total += weight;
        }
        if (total > 1e-5) {
            center = sum / total;
            centerDistance = sumDistance / total;
        } else if (centerDistance < 0.0) {
            // Nothing alike around: the nearest traced pixel.
            int2 t = min((pixel & ~1) + offset, last);
            center = loadTexture2D(pc.source, t);
            centerDistance = loadTexture2D(pc.distanceIn, t).r;
        }
    }
    storeImage2D(pc.target, id.xy, center);
    storeImage2D(pc.distanceOut, id.xy, float4(centerDistance, 0.0, 0.0, 0.0));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csAccumulate(uint3 id: SV_DispatchThreadID) {
    FilterPush pc = gFilterPush;
    SceneGlobals* g = pc.globals;
    if (any(id.xy >= pc.size)) return;
    int2 pixel = int2(id.xy);
    int2 last = int2(pc.size) - 1;
    float4 result = loadTexture2D(pc.source, pixel);
    float roughness = loadTexture2D(pc.weight, pixel).a;
    // A mirror has no noise to average; what moves in it stays sharp.
    float feedback = pc.feedback * smoothstep(MIRROR, 1.5 * MIRROR, roughness);
    if (feedback > 0.0 && roughness <= pc.maxRoughness) {
        float4 mean = float4(0.0);
        float4 square = float4(0.0);
        for (int y = -1; y <= 1; ++y) {
            for (int x = -1; x <= 1; ++x) {
                float4 v = loadTexture2D(pc.source, clamp(pixel + int2(x, y) * 2, int2(0), last));
                mean += v;
                square += v * v;
            }
        }
        mean /= 9.0;
        float4 spread = sqrt(max(square / 9.0 - mean * mean, float4(0.0))) * 1.5;
        float2 uv = (float2(pixel) + 0.5) / float2(pc.size);
        float2 velocity = loadTexture2D(pc.velocity, pixel).rg;
        // What is reflected moves as if it were behind the surface.
        float away = loadTexture2D(pc.distanceIn, pixel).r;
        if (away >= 0.0) {
            float3 P = worldAt(g, float2(pixel) + 0.5, loadTexture2D(pc.depth, pixel).r);
            float3 image = P - viewDirection(g, P) * away;
            float4 now = mul(g.viewProjNoJitter, float4(image, 1.0));
            float4 before = mul(g.prevViewProj, float4(image, 1.0));
            if (now.w > 0.0 && before.w > 0.0) {
                float2 moved = (now.xy / now.w - before.xy / before.w) * 0.5;
                velocity = lerp(moved, velocity, smoothstep(0.15, 0.5, roughness));
            }
        }
        float2 prevUv = uv - velocity;
        if (all(prevUv >= 0.0) && all(prevUv <= 1.0)) {
            float4 history = sampleTexture2DLevel(pc.history, SAMPLER_LINEAR_CLAMP, prevUv, 0.0);
            history.rgb *= pc.historyScale;
            history = clamp(history, mean - spread, mean + spread);
            result = lerp(result, history, feedback);
        }
    }
    storeImage2D(pc.target, id.xy, result);
}

[shader("fragment")]
float4 psComposite(float4 position: SV_Position) : SV_Target0 {
    FilterPush pc = gFilterPush;
    SceneGlobals* g = pc.globals;
    int2 pixel = int2(position.xy);
    float4 w = loadTexture2D(pc.weight, pixel);
    bool debug = g.debugView == 19; // the reflections alone, over the whole image (no blending)
    if (w.a <= 0.0 || w.a > pc.maxRoughness) {
        if (debug) return float4(0.0, 0.0, 0.0, 1.0);
        discard;
    }
    float4 reflected = loadTexture2D(pc.source, pixel);
    if (debug) return float4(reflected.rgb, 1.0);
    float3 N = normalize(loadTexture2D(pc.normal, pixel).xyz * 2.0 - 1.0);
    float3 P = worldAt(g, float2(pixel) + 0.5, loadTexture2D(pc.depth, pixel).r);
    float3 V = viewDirection(g, P);
    GiField field = giScreenField(g, position.xy, viewDepthOf(g, P), N, V); // as the draw pass had it
    float3 environment = ambientReflection(g, P, N, V, w.a, field);
    return float4(w.rgb * (reflected.rgb - reflected.a * environment), 0.0);
}
