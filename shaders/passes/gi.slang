// Ray-traced global illumination: updates the probe grids that iroha/gi.slang reads
// (GpuScene's "scene: gi trace" and "scene: gi update"). Needs VK_KHR_ray_query; the
// pipelines are only created where the GPU has it.
//
// Entry points (compute, GiPush: one cascade per dispatch):
//   csTrace       one group row per probe: rays into the scene's acceleration structure. The
//                 first fixedRayCount rays never turn; they only measure distances, to
//                 move and classify the probe, while it is new and every eighth turn after.
//                 The others turn every update and are
//                 lit where they hit: emission, the directional lights and one local light
//                 (picked in proportion to its light there) with shadow rays, and the probe
//                 grids' own light of the last update, which adds one bounce per update
//   csIrradiance  one group per probe tile: blends the rays' light into the irradiance atlas,
//                 as much of it as followLight decides
//   csDistance    the same for the distances
//   csClassify    one thread per probe: moves it out of and away from geometry, marks it
//                 solid (inside) or in the air, and counts its age
//   csProbeLight  one thread per probe: its irradiance along the axes, for
//   csScreen      one thread per 2 x 2 pixels, after the depth prepass: the grids' light on the
//                 surface there, from every direction (GpuGiScreen, read with giScreenField)
//   vsProbe, psProbe  debug: the probes as spheres that show their irradiance
//
// Ray results: r and g, b and the distance, as halves in two uints. Distance:
// GI_MISS = sky; negative = the back of a surface (0.2 x the distance: RTXGI's
// shortening, so that light does not leak out of walls).

import iroha.common;
import iroha.bindless;
import iroha.scene;
import iroha.cloud_shadows;
import iroha.lighting;
import iroha.gi;

struct GiPush {
    SceneGlobals* globals;
    uint cascade;
    uint depth; // csScreen: sampled depth buffer
};

[[vk::push_constant]] ConstantBuffer<GiPush> gPush;

static const float GI_MISS = 60000.0;
static const uint MASK_VISIBLE = 1u;
static const uint MASK_SHADOW = 2u;

// -- Helpers ------------------------------------------------------------------------------

uint pcg(inout uint state) {
    state = state * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28) + 4u)) ^ state) * 277803737u;
    return (word >> 22) ^ word;
}

float random(inout uint state) { return float(pcg(state) >> 8) * (1.0 / 16777216.0); }

float3 rotate(float4 q, float3 v) { return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v); }

/// Point i of n spread evenly over the sphere.
float3 sphericalFibonacci(uint i, uint n) {
    float phi = TWO_PI * frac(float(i) * 0.61803398875);
    float y = 1.0 - (2.0 * float(i) + 1.0) / float(n);
    float r = sqrt(saturate(1.0 - y * y));
    return float3(cos(phi) * r, y, sin(phi) * r);
}

/// Placement ray `ray`: always the same.
float3 fixedDirection(GpuGi* gi, uint ray) { return sphericalFibonacci(ray, gi.fixedRayCount); }

/// Lit ray `ray` (from 0) of a probe turned by `rotation`.
float3 litDirection(GpuGi* gi, float4 rotation, uint ray) {
    return normalize(rotate(rotation, sphericalFibonacci(ray, gi.rayCount)));
}

/// How probe `index` turns its rays this update: a random rotation of its own (with one for
/// all, neighbors would err the same way and whole walls would pulse), which over the updates
/// covers all rotations evenly (Roberts' R3 sequence).
float4 probeRotation(GpuGi* gi, uint cascade, uint index) {
    uint seed = index;
    uint3 u;
    u.x = pcg(seed);
    u.y = pcg(seed);
    u.z = pcg(seed);
    u += gi.turn[cascade].x * uint3(3518319155u, 2882110345u, 2360945575u);
    float3 r = float3(u >> 8) * (1.0 / 16777216.0);
    float a = sqrt(1.0 - r.x), b = sqrt(r.x);
    return float4(a * sin(TWO_PI * r.y), a * cos(TWO_PI * r.y), b * sin(TWO_PI * r.z), b * cos(TWO_PI * r.z));
}

struct RayResult {
    float3 radiance;
    float distance;
};

uint2 packRay(RayResult r) {
    return uint2(packHalves(r.radiance.rg), packHalves(float2(r.radiance.b, r.distance)));
}

RayResult unpackRay(uint2 p) {
    float2 rg = unpackHalves(p.x);
    float2 bd = unpackHalves(p.y);
    RayResult r;
    r.radiance = float3(rg, bd.x);
    r.distance = bd.y;
    return r;
}

/// A probe of the cascade being updated: number `index` in the window's storage order.
struct ProbeRef {
    uint3 slot;
    int3 cell;      // on the lattice
    uint index;     // in GpuGi.probes
    GiProbe probe;  // offset 0, state 0 for one that just entered the window
    float3 position;
    uint firstRay;
};

ProbeRef loadProbe(GpuGi* gi, uint cascade, uint index) {
    uint3 n = gi.counts;
    ProbeRef p;
    p.slot = uint3(index % n.x, index / (n.x * n.z), (index / n.x) % n.z);
    // The lattice cell of the window that lives in this slot.
    int3 first = gi.cell[cascade].xyz;
    int3 shift = int3(p.slot) - int3(giSlot(gi, first));
    int3 local = select(shift < 0, shift + int3(n), shift);
    p.cell = first + local;
    p.index = giProbeIndex(gi, cascade, p.slot);
    p.probe = gi.probes[p.index];
    int3 old = p.cell - gi.oldCell[cascade].xyz;
    if (gi.oldCell[cascade].w == 0 || any(old < 0) || any(old >= int3(n))) {
        p.probe.offset = float3(0.0);
        p.probe.state = 0;
    }
    p.position = gi.origin[cascade].xyz + float3(local) * gi.origin[cascade].w + p.probe.offset;
    p.firstRay = gi.turn[cascade].y + index * (gi.fixedRayCount + gi.rayCount);
    return p;
}

/// Whether anything on screen can be lit by the probe directly: its cells reach into the view.
bool probeInView(SceneGlobals* g, float3 position, float spacing) {
    if ((g.flags & SCENE_ORTHOGRAPHIC) != 0) return true;
    float3 v = mul(g.view, float4(position, 1.0)).xyz;
    float reach = 2.2 * spacing; // the cells' diagonal and the probe's offset
    float2 scale = abs(g.projParams.xy);
    return v.z < reach && all(abs(v.xy) * scale + v.z <= reach * sqrt(1.0 + scale * scale));
}

/// Settled probes take every fourth turn in the air and out of view (where they only light
/// what bounces into it), and every other one where the light is steady; unless the stored
/// light is being rescaled.
bool probeRests(GpuGi* gi, uint cascade, ProbeRef p) {
    if (gi.scale[cascade].z != 0.0 || (p.probe.state & GI_PROBE_AGE) < 8) return false;
    uint turn = p.index + gi.turn[cascade].x;
    if ((turn & 3u) == 0) return false;
    if ((p.probe.state & GI_PROBE_AIR) != 0) return true;
    if (!probeInView(gPush.globals, p.position, gi.origin[cascade].w)) return true;
    return (p.probe.state & GI_PROBE_CALM) != 0 && (turn & 1u) != 0;
}

bool probeSolid(ProbeRef p) { return (p.probe.state & GI_PROBE_SOLID) != 0; }

/// Whether the probe is placed and classified this turn: always while it is new, then now and
/// then, since only things that move change the outcome.
bool probePlaces(GpuGi* gi, uint cascade, ProbeRef p) {
    uint turn = p.index + gi.turn[cascade].x;
    if (probeSolid(p)) return (turn & 3u) == 0;
    return (p.probe.state & GI_PROBE_AGE) < 16 || (turn & 7u) == 0;
}

// -- Tracing ------------------------------------------------------------------------------

/// A texture at a mip of about `texels` a side: what a ray sees is a wide average anyway.
float4 sampleCoarse(uint packed, float2 uv, float texels, float4 fallback) {
    if (packed == NO_TEXTURE) return fallback;
    uint2 size = textureSize2D(textureIndex(packed));
    float lod = max(log2(float(max(size.x, size.y)) / texels), 0.0);
    return sampleTexture2DLevel(textureIndex(packed), samplerIndex(packed), uv, lod);
}

/// The three vertices of a triangle of draw `drawIndex`.
void triangleOf(SceneGlobals* g, GpuDraw draw, uint primitive, out Vertex v[3]) {
    uint* indices = g.gi.indices + (draw.firstIndex + primitive * 3);
    [unroll]
    for (uint k = 0; k < 3; ++k) v[k] = g.vertices[draw.baseVertex + indices[k]];
}

/// The alpha test of masked materials.
bool candidateSolid(SceneGlobals* g, uint drawIndex, uint primitive, float2 bary) {
    GpuDraw draw = g.draws[drawIndex];
    GpuMaterial* m = g.materials + materialIndex(draw);
    float alpha = m.baseColorFactor.a;
    if (m.baseColorTexture != NO_TEXTURE) {
        Vertex v[3];
        triangleOf(g, draw, primitive, v);
        float2 uv = v[0].uv * (1.0 - bary.x - bary.y) + v[1].uv * bary.x + v[2].uv * bary.y;
        alpha *= sampleCoarse(m.baseColorTexture, uv, 256.0, float4(1.0)).a;
    }
    return alpha >= m.alphaCutoff;
}

struct Hit {
    float t; // < 0: none
    uint draw;
    uint primitive;
    float2 bary;
};

/// The acceleration structure at a device address. (Slang's own constructor also asks for the
/// ray tracing pipeline extension, which ray queries do not need.)
RaytracingAccelerationStructure accelerationStructure(uint64_t address) {
    return spirv_asm {
        OpExtension "SPV_KHR_ray_query";
        OpCapability RayQueryKHR;
        result:$$RaytracingAccelerationStructure = OpConvertUToAccelerationStructureKHR $address;
    };
}

Hit traceRay(SceneGlobals* g, float3 origin, float3 direction, float tMin, float tMax, uint mask, uint flags) {
    RaytracingAccelerationStructure scene = accelerationStructure(g.gi.tlas);
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = tMin;
    ray.TMax = tMax;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene, flags, mask, ray);
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE &&
            candidateSolid(g, q.CandidateInstanceID(), q.CandidatePrimitiveIndex(), q.CandidateTriangleBarycentrics())) {
            q.CommitNonOpaqueTriangleHit();
        }
    }
    Hit h;
    h.t = -1.0;
    h.draw = 0;
    h.primitive = 0;
    h.bary = float2(0.0);
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        h.t = q.CommittedRayT();
        h.draw = q.CommittedInstanceID();
        h.primitive = q.CommittedPrimitiveIndex();
        h.bary = q.CommittedTriangleBarycentrics();
    }
    return h;
}

float shadowRay(SceneGlobals* g, float3 origin, float3 direction, float distance) {
    return traceRay(g, origin, direction, 0.0, distance, MASK_SHADOW, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH).t < 0.0
               ? 1.0 : 0.0;
}

/// Light arriving at a hit point facing `N` straight from the lights: irradiance / pi.
float3 directLight(SceneGlobals* g, float3 P, float3 N, float3 geometric, float bias, inout uint seed) {
    GpuGi* gi = g.gi;
    float3 from = P + geometric * bias;
    float3 sum = float3(0.0);
    for (uint i = 0; i < g.directionalCount; ++i) {
        uint entry = gi.lights[i];
        GpuLight light = g.lights[entry & 0x7FFFFFFFu];
        float NoL = dot(N, -light.direction);
        if (NoL <= 0.0) continue;
        float visible = (entry >> 31) != 0 ? shadowRay(g, from, -light.direction, 1e5) : 1.0;
        visible *= cloudShadow(g, entry & 0x7FFFFFFFu, P);
        sum += light.color * (NoL * visible * INV_PI);
    }
    // One local light stands in for all of them, picked by how much light it would bring.
    float total = 0.0;
    float pickedWeight = 0.0;
    float3 pickedLight = float3(0.0);
    float3 pickedL = float3(0.0, 1.0, 0.0);
    float pickedDistance = 0.0;
    bool pickedCasts = false;
    for (uint j = 0; j < gi.localLightCount; ++j) {
        uint entry = gi.lights[g.directionalCount + j];
        GpuLight light = g.lights[entry & 0x7FFFFFFFu];
        float3 toLight = light.position - P;
        float d2 = dot(toLight, toLight);
        float3 L = toLight * rsqrt(max(d2, 1e-8));
        float attenuation = distanceAttenuation(d2, light.range) * saturate(dot(N, L));
        if (light.type == LIGHT_SPOT) attenuation *= spotAttenuation(light, L);
        float3 e = light.color * attenuation;
        float w = luminance(e);
        if (w <= 0.0) continue;
        total += w;
        if (random(seed) * total < w) {
            pickedWeight = w;
            pickedLight = e;
            pickedL = L;
            pickedDistance = sqrt(d2);
            pickedCasts = (entry >> 31) != 0;
        }
    }
    if (pickedWeight > 0.0) {
        float visible = pickedCasts ? shadowRay(g, from, pickedL, max(pickedDistance - 2.0 * bias, 0.0)) : 1.0;
        sum += pickedLight * (total / pickedWeight * visible * INV_PI);
    }
    return sum;
}

[shader("compute")]
[numthreads(32, 1, 1)]
void csTrace(uint3 id: SV_DispatchThreadID) {
    SceneGlobals* g = gPush.globals;
    GpuGi* gi = g.gi;
    uint cascade = gPush.cascade;
    uint rayIndex = id.x;
    ProbeRef p = loadProbe(gi, cascade, id.y);
    bool fixedRay = rayIndex < gi.fixedRayCount;
    if (probeRests(gi, cascade, p) || (fixedRay ? !probePlaces(gi, cascade, p) : probeSolid(p))) return;

    float3 dir = fixedRay ? fixedDirection(gi, rayIndex)
                          : litDirection(gi, probeRotation(gi, cascade, p.index), rayIndex - gi.fixedRayCount);
    RayResult r;
    r.radiance = float3(0.0);
    r.distance = GI_MISS;
    Hit hit = traceRay(g, p.position, dir, 0.0, gi.rayDistance, MASK_VISIBLE, RAY_FLAG_NONE);
    if (hit.t < 0.0) {
        // The sky as the ambient light has it: without the sun's disk, which is a light.
        if (!fixedRay)
            r.radiance = gTexturesCube[g.environmentCube].SampleLevel(gSamplers[SAMPLER_LINEAR_CLAMP], dir,
                                                                      0.25 * g.environment.y).rgb * g.environment.x;
    } else {
        GpuDraw draw = g.draws[hit.draw];
        GpuMaterial m = g.materials[materialIndex(draw)];
        Vertex v[3];
        triangleOf(g, draw, hit.primitive, v);
        float3 b = float3(1.0 - hit.bary.x - hit.bary.y, hit.bary);
        float3 p0 = transformPoint(draw, v[0].position);
        float3 p1 = transformPoint(draw, v[1].position);
        float3 p2 = transformPoint(draw, v[2].position);
        float3 geometric = cross(p1 - p0, p2 - p0);
        geometric *= rsqrt(max(dot(geometric, geometric), 1e-30));
        bool front = dot(geometric, dir) < 0.0;
        if (!front && (m.flags & MATERIAL_DOUBLE_SIDED) == 0) {
            r.distance = -0.2 * hit.t;
        } else {
            r.distance = min(hit.t, GI_MISS * 0.5);
            if (!front) geometric = -geometric;
            if (!fixedRay) {
                float3 N = transformNormal(draw, v[0].normal * b.x + v[1].normal * b.y + v[2].normal * b.z);
                N *= rsqrt(max(dot(N, N), 1e-30));
                if (dot(N, geometric) < 0.0) N = -N;
                float2 uv = v[0].uv * b.x + v[1].uv * b.y + v[2].uv * b.z;
                float3 P = p0 * b.x + p1 * b.y + p2 * b.z;
                float3 albedo = m.baseColorFactor.rgb * sampleCoarse(m.baseColorTexture, uv, 64.0, float4(1.0)).rgb;
                if ((m.flags & MATERIAL_UNLIT) != 0) {
                    r.radiance = albedo;
                } else {
                    r.radiance = m.emissive * sampleCoarse(m.emissiveTexture, uv, 64.0, float4(1.0)).rgb * g.exposure.y;
                    uint seed = (p.index * 1973u + rayIndex * 9277u + gi.frame * 26699u) | 1u;
                    pcg(seed);
                    // Clear of the surface, by more where floats are coarser.
                    float bias = 1e-3 + 2e-6 * max3(abs(P)) + 1e-4 * hit.t;
                    float3 light = directLight(g, P, N, geometric, bias, seed);
                    // Earlier bounces: the grids as the last update left them (gi[1]).
                    GiLight bounced = giSample(gi + 1, P, N, -dir, N);
                    light += bounced.irradiance;
                    r.radiance += min(albedo, float3(0.95)) * light;
                }
            }
        }
    }
    float peak = max3(r.radiance);
    if (peak > gi.maxRadiance) r.radiance *= gi.maxRadiance / peak;
    gi.rays[p.firstRay + rayIndex] = packRay(r);
}

// -- Blending -----------------------------------------------------------------------------

/// The direction of texel `texel` of a tile with a border: border texels repeat the interior
/// ones that adjoin them across the octahedron's edges, for bilinear filtering.
float3 tileDirection(uint2 texel, uint texels) {
    int n = int(texels);
    int2 t = int2(texel) - 1;
    bool2 outside = bool2(t.x < 0 || t.x >= n, t.y < 0 || t.y >= n);
    int2 c = clamp(t, int2(0), int2(n - 1));
    // Across an edge the other axis is mirrored.
    if (outside.x) c.y = n - 1 - c.y;
    if (outside.y) c.x = n - 1 - c.x;
    return octDecode((float2(c) + 0.5) / float(n) * 2.0 - 1.0);
}

/// The new samples' weight against the history: an average at first, then exponential.
float blendWeight(GpuGi* gi, ProbeRef p) {
    float age = float(p.probe.state & GI_PROBE_AGE);
    return max(1.0 - gi.hysteresis, 1.0 / (age + 1.0));
}

/// Most lit rays per probe (GlobalIlluminationSettings::raysPerProbe).
static const uint MAX_RAYS = 512;
/// The probe's lit rays, unpacked once for all its texels: direction, and for csIrradiance
/// 1 = sky, 0 = a surface, -1 = the back of one; for csDistance the distance.
groupshared float4 sRays[MAX_RAYS];
groupshared float3 sLight[MAX_RAYS];
groupshared float2 sBlend; // weight of this update, brightest luminance a ray may have

/// Decide how much this update counts, from how the probe's light has behaved: returns the
/// update's weight and the luminance that rays are capped at.
///
/// Rays that find something small and very bright (a flame, the floor right beside a candle)
/// are rare, and each would light the whole probe up for a moment. So one ray may bring at
/// most twice the light the probe has in all, a real change of the light shows in the
/// mean of all rays over several updates, beyond their usual scatter, and probes whose light
/// is noisy average over up to four times as many updates.
float2 followLight(GpuGi* gi, uint cascade, ProbeRef p) {
    float age = float(p.probe.state & GI_PROBE_AGE);
    float rescale = gi.scale[cascade].y;
    GiStats s = gi.stats[p.index];
    s.recent *= rescale;
    s.settled *= rescale;
    s.variance *= rescale * rescale;
    if (age == 0.0) {
        s.recent = 0.0;
        s.settled = 0.0;
        s.variance = 0.0;
    }

    // A mean that single bright rays hardly move.
    float roots = 0.0, count = 0.0;
    for (uint i = 0; i < gi.rayCount; ++i) {
        if (sRays[i].w < 0.0) continue;
        roots += sqrt(max(luminance(sLight[i]), 0.0));
        count += 1.0;
    }
    count = max(count, 1.0);
    float typical = roots / count * (roots / count);
    // A ray's share of a texel is up to 4 / rayCount.
    float cap = max(typical, max(s.recent, s.settled)) * 2.0 * 0.25 * float(gi.rayCount);
    float mean = 0.0;
    for (uint k = 0; k < gi.rayCount; ++k) {
        if (sRays[k].w >= 0.0) mean += min(luminance(sLight[k]), cap);
    }
    mean /= count;

    float first = 1.0 / (age + 1.0);
    float off = mean - s.recent;
    s.recent += off * max(0.25, first);
    s.variance = age == 0.0 ? mean * mean : lerp(s.variance, off * off, max(0.1, first));

    // Noise of the result with weight a: about 2 x sqrt(a / 2) x the relative scatter
    // (a texel sees a part of the rays); keep it under 2%.
    float follow = 1.0 - gi.hysteresis;
    float level = max(max(s.recent, s.settled), 1e-9);
    float steady = 2e-4 * level * level / max(s.variance, 1e-20);
    float alpha = max(first, clamp(steady, 0.25 * follow, follow));
    float expected = 3.0 * sqrt(0.143 * s.variance) + 0.1 * level; // of recent - settled, by chance
    float changed = age >= 4.0 ? smoothstep(1.0, 2.0, abs(s.recent - s.settled) / expected) : 0.0;
    alpha = max(alpha, 0.2 * changed);
    s.settled = lerp(s.settled, mean, alpha);
    s.calm = age >= 32.0 && steady >= follow && changed == 0.0 ? 1 : 0;
    gi.stats[p.index] = s;
    return float2(alpha, cap);
}

/// This frame's counts, after the last probe's stats: probes lit, probes placed.
uint* updateCounts(GpuGi* gi) {
    uint3 n = gi.counts;
    return (uint*)(gi.stats + n.x * n.y * n.z * GI_MAX_CASCADES);
}

uint probeAt(GpuGi* gi, uint2 tile) {
    uint3 n = gi.counts;
    return tile.x + n.x * n.z * tile.y; // giProbeIndex's order: x, then z, then y
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csIrradiance(uint3 group: SV_GroupID, uint3 local: SV_GroupThreadID, uint lane: SV_GroupIndex) {
    GpuGi* gi = gPush.globals.gi;
    uint cascade = gPush.cascade;
    ProbeRef p = loadProbe(gi, cascade, probeAt(gi, group.xy));
    if (probeRests(gi, cascade, p) || probeSolid(p)) return;
    float4 rotation = probeRotation(gi, cascade, p.index);
    for (uint k = lane; k < gi.rayCount; k += 64) {
        RayResult r = unpackRay(gi.rays[p.firstRay + gi.fixedRayCount + k]);
        // The back of a surface: no light there.
        sRays[k] = float4(litDirection(gi, rotation, k),
                          r.distance < 0.0 ? -1.0 : r.distance >= GI_MISS * 0.9 ? 1.0 : 0.0);
        sLight[k] = r.radiance * gi.scale[cascade].w;
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0) {
        sBlend = followLight(gi, cascade, p);
        InterlockedAdd(updateCounts(gi)[0], 1u);
    }
    GroupMemoryBarrierWithGroupSync();

    float3 dir = tileDirection(local.xy, GI_IRRADIANCE_TEXELS);
    float4 sum = float4(0.0);
    float total = 0.0;
    for (uint i = 0; i < gi.rayCount; ++i) {
        float4 ray = sRays[i];
        float w = dot(dir, ray.xyz);
        if (w <= 0.0 || ray.w < 0.0) continue;
        float3 light = sLight[i];
        light *= min(1.0, sBlend.y / max(luminance(light), 1e-20));
        sum += w * float4(light, ray.w);
        total += w;
    }
    uint2 texel = uint2(group.x, group.y + cascade * gi.counts.y) * 8 + local.xy;
    float alpha = sBlend.x;
    float4 old = alpha < 1.0 ? loadImage2D(gi.irradianceOut, texel) : float4(0.0);
    old.rgb *= gi.scale[cascade].y;
    float4 now = total > 1e-4 ? sum / total : old;
    float4 result = min(lerp(old, now, alpha), float4(60000.0));
    // Half floats would swallow small steps: round up or down at random.
    uint seed = (texel.x + texel.y * 8192u) ^ (gi.frame * 26699u);
    pcg(seed);
    storeImage2D(gi.irradianceOut, texel, result * (1.0 + (random(seed) - 0.5) / 1024.0));
}

[shader("compute")]
[numthreads(16, 16, 1)]
void csDistance(uint3 group: SV_GroupID, uint3 local: SV_GroupThreadID, uint lane: SV_GroupIndex) {
    GpuGi* gi = gPush.globals.gi;
    uint cascade = gPush.cascade;
    ProbeRef p = loadProbe(gi, cascade, probeAt(gi, group.xy));
    if (probeRests(gi, cascade, p) || probeSolid(p)) return;
    // Geometry changes less than light: once settled, every other time, counting double.
    bool settled = (p.probe.state & GI_PROBE_AGE) >= 32;
    if (settled && (((p.index + gi.turn[cascade].x) >> 1) & 1u) != 0) return;
    float reach = gi.origin[cascade].w * 1.5 * 1.7320508; // farther makes no difference to the cells around
    float4 rotation = probeRotation(gi, cascade, p.index);
    for (uint k = lane; k < gi.rayCount; k += 256) {
        float d = min(abs(unpackRay(gi.rays[p.firstRay + gi.fixedRayCount + k]).distance), reach);
        sRays[k] = float4(litDirection(gi, rotation, k), d);
    }
    GroupMemoryBarrierWithGroupSync();

    float3 dir = tileDirection(local.xy, GI_DISTANCE_TEXELS);
    float2 sum = float2(0.0);
    float total = 0.0;
    for (uint i = 0; i < gi.rayCount; ++i) {
        float4 ray = sRays[i];
        float w = dot(dir, ray.xyz);
        if (w <= 0.76) continue; // under 1e-6 once raised
        w = pow(w, 50.0);
        sum += w * float2(ray.w, ray.w * ray.w);
        total += w;
    }
    uint2 texel = uint2(group.x, group.y + cascade * gi.counts.y) * 16 + local.xy;
    float alpha = blendWeight(gi, p);
    if (settled) alpha = alpha * (2.0 - alpha);
    float2 old = alpha < 1.0 ? loadImage2D(gi.distanceOut, texel).rg : float2(reach, reach * reach);
    // An update counts by how much its rays point this way (1 = as much as evenly spread
    // rays do on average), or stray ones would blur the lobe.
    float2 now = total > 1e-6 ? sum / total : old;
    float share = min(total * 102.0 / float(gi.rayCount), 4.0);
    alpha = alpha * share / max(1.0 - alpha + alpha * share, 1e-6);
    storeImage2D(gi.distanceOut, texel, float4(lerp(old, now, alpha), 0.0, 0.0));
}

// -- Placement ----------------------------------------------------------------------------

[shader("compute")]
[numthreads(64, 1, 1)]
void csClassify(uint3 id: SV_DispatchThreadID) {
    GpuGi* gi = gPush.globals.gi;
    uint cascade = gPush.cascade;
    uint3 n = gi.counts;
    if (id.x >= n.x * n.y * n.z) return;
    ProbeRef p = loadProbe(gi, cascade, id.x);
    if (probeRests(gi, cascade, p)) return;
    if (!probePlaces(gi, cascade, p)) {
        if (probeSolid(p)) return;
        p.probe.state = min((p.probe.state & GI_PROBE_AGE) + 1, 255u) | (p.probe.state & GI_PROBE_AIR) |
                        (gi.stats[p.index].calm != 0 ? GI_PROBE_CALM : 0u);
        gi.probes[p.index] = p.probe;
        return;
    }
    InterlockedAdd(updateCounts(gi)[1], 1u);
    float spacing = gi.origin[cascade].w;
    float clearance = 0.2 * spacing;

    float backDistance = 1e30, frontDistance = 1e30, farDistance = 0.0;
    float3 backDir = float3(0.0), frontDir = float3(0.0), farDir = float3(0.0);
    uint backs = 0;
    for (uint i = 0; i < gi.fixedRayCount; ++i) {
        float d = unpackRay(gi.rays[p.firstRay + i]).distance;
        float3 dir = fixedDirection(gi, i);
        if (d < 0.0) {
            ++backs;
            d *= -5.0;
            if (d < backDistance) { backDistance = d; backDir = dir; }
        } else {
            if (d < frontDistance) { frontDistance = d; frontDir = dir; }
            if (d > farDistance) { farDistance = d; farDir = dir; }
        }
    }
    // Solid from a quarter of back faces on, until under an eighth: a figure moving about a
    // probe would switch it on and off.
    bool inside = backs * (probeSolid(p) ? 8 : 4) > gi.fixedRayCount;
    float3 offset = p.probe.offset;
    if (inside) {
        // Out through the nearest back face.
        offset += backDir * (backDistance + 0.5 * clearance);
    } else if (frontDistance < clearance) {
        // Too close to a surface: toward the open, if that is not along the surface.
        if (dot(frontDir, farDir) <= 0.0) offset += farDir * min(farDistance * 0.5, clearance - frontDistance);
    } else if (frontDistance > 1.5 * clearance) {
        // Room to go back toward the grid point.
        float away = length(offset);
        if (away > 1e-4) offset -= offset / away * min(frontDistance - 1.5 * clearance, away);
    }
    // At most 0.45 cells from the grid point.
    bool moved = false;
    if (dot(offset, offset) < 0.2025 * spacing * spacing) {
        float3 step = offset - p.probe.offset;
        moved = dot(step, step) > 0.0025 * spacing * spacing;
        p.probe.offset = offset;
    }

    uint age = min((p.probe.state & GI_PROBE_AGE) + 1, 255u);
    bool wasSolid = probeSolid(p);
    uint flags = inside ? GI_PROBE_SOLID : 0u;
    if (!inside && frontDistance > 1.75 * spacing) flags |= GI_PROBE_AIR;
    if (!inside && !wasSolid && gi.stats[p.index].calm != 0) flags |= GI_PROBE_CALM;
    // What it held was seen from elsewhere: a little of it is still right, and keeping it
    // hides the step (someone walking past a probe moves it back and forth).
    if (moved) age = min(age, 8u);
    if (inside || wasSolid) age = 0;
    p.probe.state = age | flags;
    gi.probes[p.index] = p.probe;
}

// -- Light on screen --------------------------------------------------------------------------

[shader("compute")]
[numthreads(64, 1, 1)]
void csProbeLight(uint3 id: SV_DispatchThreadID) {
    GpuGi* gi = gPush.globals.gi;
    uint cascade = gPush.cascade;
    uint3 n = gi.counts;
    if (id.x >= n.x * n.y * n.z) return;
    uint2 tile = uint2(id.x % (n.x * n.z), id.x / (n.x * n.z)); // probeAt
    uint2 origin = uint2(tile.x, tile.y + cascade * n.y) * (GI_IRRADIANCE_TEXELS + 2) + 1;
    GiProbeLight l;
    [unroll]
    for (int axis = 0; axis < 3; ++axis) {
        float4 side[2];
        [unroll]
        for (int k = 0; k < 2; ++k) {
            // The axes point at corners between four texels (the border's among them).
            float3 d = float3(0.0);
            d[axis] = k == 0 ? 1.0 : -1.0;
            uint2 corner = origin - 1 + uint2(round(giTexel(d, GI_IRRADIANCE_TEXELS)));
            side[k] = 0.25 * (loadImage2D(gi.irradianceOut, corner) + loadImage2D(gi.irradianceOut, corner - uint2(1, 0)) +
                              loadImage2D(gi.irradianceOut, corner - uint2(0, 1)) + loadImage2D(gi.irradianceOut, corner - 1));
        }
        float4 even = 0.5 * (side[0] + side[1]), odd = 0.5 * (side[0] - side[1]);
        l.axes[axis] = uint2(packHalves(even.rg), packHalves(even.ba));
        l.axes[axis + 3] = uint2(packHalves(odd.rg), packHalves(odd.ba));
    }
    gi.probeLight[giProbeIndex(gi, cascade, loadProbe(gi, cascade, id.x).slot)] = l;
}

float3 screenPoint(SceneGlobals* g, int2 pixel, float z) {
    float4 h = mul(g.invViewProj, float4((float2(pixel) + 0.5) * g.viewport.zw * 2.0 - 1.0, z, 1.0));
    return h.xyz / h.w;
}

/// The surface's direction along one axis of the screen at `pixel` (depth `z`, position `P`),
/// from the side where it goes on straight: a plane's depth values lie on a line. `sure`: how
/// well they do (0..1).
float3 screenTangent(SceneGlobals* g, int2 pixel, int2 axis, float z, float3 P, out float sure) {
    int2 last = int2(g.viewport.xy) - 1;
    float best = 1e30;
    float3 tangent = float3(0.0);
    [unroll]
    for (int side = -1; side <= 1; side += 2) {
        int2 far = pixel + axis * (2 * side);
        if (any(far < 0) || any(far > last)) continue;
        float z1 = loadTexture2D(gPush.depth, pixel + axis * side).r;
        float straight = 2.0 * z1 - loadTexture2D(gPush.depth, far).r;
        if (z1 <= 0.0 || straight <= 0.0) continue;
        float off = abs(giViewDepth(g, straight) - giViewDepth(g, z));
        if (off < best) {
            best = off;
            tangent = (screenPoint(g, pixel + axis * side, z1) - P) * float(side);
        }
    }
    sure = saturate(1.5 - best / (0.25 * giPixelSize(g, giViewDepth(g, z))));
    return tangent;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csScreen(uint3 id: SV_DispatchThreadID) {
    SceneGlobals* g = gPush.globals;
    GpuGiScreen* screen = g.giScreen;
    if (any(id.xy >= screen.size)) return;
    // One of the four pixels: the nearest and the farthest by turns, so that thin things and
    // what is behind them both find a texel of theirs close by.
    int2 last = int2(g.viewport.xy) - 1;
    bool nearest = ((id.x + id.y) & 1u) != 0;
    int2 pixel = min(int2(id.xy) * 2, last);
    float z = loadTexture2D(gPush.depth, pixel).r;
    [unroll]
    for (int i = 1; i < 4; ++i) {
        int2 p = min(int2(id.xy) * 2 + int2(i & 1, i >> 1), last);
        float other = loadTexture2D(gPush.depth, p).r;
        if (nearest ? other > z : other < z) {
            z = other;
            pixel = p;
        }
    }
    GiField f = giNoField();
    f.weight = 0.0;
    float spacing = 1.0;
    float depth = 60000.0;
    float facing = -1.0;
    if (z > 0.0) {
        float3 P = screenPoint(g, pixel, z);
        float3 V = towardCamera(g, P);
        // Blades and leaves about as fine as the pixels have no normal here: their light is
        // looked up from a little above them, from probes on all sides.
        float sureX, sureY;
        float3 tx = screenTangent(g, pixel, int2(1, 0), z, P, sureX);
        float3 ty = screenTangent(g, pixel, int2(0, 1), z, P, sureY);
        float3 N = cross(tx, ty);
        float size = dot(N, N);
        float sure = size > 1e-30 ? sureX * sureY : 0.0;
        N = sure > 0.0 ? N * rsqrt(size) : float3(0.0);
        if (dot(N, V) < 0.0) N = -N;
        if (sure > 0.5) facing = giPackNormal(N);
        N = lerp(float3(0.0, 0.5, 0.0), N, sure);
        f = giFieldAt(g.gi, P, N, V, spacing);
        depth = giViewDepth(g, z);
    }
    [unroll]
    for (uint k = 0; k < 3; ++k) {
        storeImage2D(screen.lightOut[k], id.xy, f.even[k]);
        storeImage2D(screen.lightOut[k + 3], id.xy, f.odd[k]);
    }
    storeImage2D(screen.surfaceOut, id.xy, float4(depth, f.weight, spacing, facing));
}

// -- Debug: the probes as spheres -------------------------------------------------------------

struct ProbeVaryings {
    float4 position : SV_Position;
    float2 corner : TEXCOORD0;
    nointerpolation uint tile : TEXCOORD1;
    nointerpolation uint state : TEXCOORD2;
    nointerpolation float3 toEye : TEXCOORD3;
};

static const float2 CORNERS[6] = {
    float2(-1.0, -1.0), float2(1.0, -1.0), float2(1.0, 1.0),
    float2(-1.0, -1.0), float2(1.0, 1.0), float2(-1.0, 1.0),
};

[shader("vertex")]
ProbeVaryings vsProbe(uint vertexId: SV_VertexID, uint instanceId: SV_InstanceID) {
    SceneGlobals* g = gPush.globals;
    GpuGi* gi = g.gi;
    uint cascade = gPush.cascade;
    uint3 n = gi.counts;
    int3 local = int3(int(instanceId % n.x), int(instanceId / (n.x * n.z)), int((instanceId / n.x) % n.z));
    uint3 slot = giSlot(gi, gi.cell[cascade].xyz + local);
    GiProbe probe = gi.probes[giProbeIndex(gi, cascade, slot)];
    float spacing = gi.origin[cascade].w;
    float3 center = gi.origin[cascade].xyz + float3(local) * spacing + probe.offset;
    // Where a finer cascade has probes, only those are shown.
    bool hidden = gi.cell[cascade].w == 0;
    if (cascade > 0) {
        float3 rel = (center - gi.origin[cascade - 1].xyz) / gi.origin[cascade - 1].w;
        hidden = hidden || (all(rel > 0.0) && all(rel < float3(n - 1)));
    }
    float2 corner = CORNERS[vertexId];
    float radius = 0.06 * spacing;
    float3 world = center + (g.view[0].xyz * corner.x + g.view[1].xyz * corner.y) * radius;
    ProbeVaryings o;
    o.position = hidden ? float4(0.0, 0.0, 0.0, 1.0) : mul(g.viewProj, float4(world, 1.0));
    o.corner = corner;
    uint2 tile = giTile(gi, cascade, slot);
    o.tile = tile.x | (tile.y << 16);
    o.state = probe.state;
    o.toEye = g.view[2].xyz;
    return o;
}

[shader("fragment")]
float4 psProbe(ProbeVaryings i) : SV_Target0 {
    SceneGlobals* g = gPush.globals;
    GpuGi* gi = g.gi;
    float r2 = dot(i.corner, i.corner);
    if (r2 > 1.0) discard;
    float3 N = g.view[0].xyz * i.corner.x + g.view[1].xyz * i.corner.y + i.toEye * sqrt(max(1.0 - r2, 0.0));
    if ((i.state & GI_PROBE_SOLID) != 0) return float4(0.6, 0.0, 0.0, 1.0); // inside geometry: unused
    float2 uv = giAtlasUv(uint2(i.tile & 0xFFFFu, i.tile >> 16), normalize(N), GI_IRRADIANCE_TEXELS, gi.irradianceTexel);
    return float4(sampleTexture2DLevel(gi.irradiance, SAMPLER_LINEAR_CLAMP, uv, 0.0).rgb * gi.scale[gPush.cascade].x, 1.0);
}
