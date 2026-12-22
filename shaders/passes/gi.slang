// Ray-traced global illumination: updates the probe grids that iroha/gi.slang reads
// (GpuScene's "scene: gi trace" and "scene: gi update"). Needs VK_KHR_ray_query; the
// pipelines are only created where the GPU has it.
//
// Entry points (compute, GiPush: one cascade per dispatch):
//   csTrace       one group row per probe: rays into the scene's acceleration structure. The
//                 first fixedRayCount rays never turn; they only measure distances, to
//                 move and classify the probe. The others turn every update and are
//                 lit where they hit: emission, the directional lights and one local light
//                 (picked in proportion to its light there) with shadow rays, and the probe
//                 grids' own light of the last update, which adds one bounce per update
//   csIrradiance  one group per probe tile: blends the rays' light into the irradiance atlas
//   csDistance    the same for the distances
//   csClassify    one thread per probe: moves it out of and away from geometry, marks it
//                 solid (inside) or in the air, and counts its age
//   vsProbe, psProbe  debug: the probes as spheres that show their irradiance
//
// Ray results: r and g, b and the distance, as halves in two uints. Distance:
// GI_MISS = sky; negative = the back of a surface (0.2 x the distance: RTXGI's
// shortening, so that light does not leak out of walls).

import iroha.common;
import iroha.bindless;
import iroha.scene;
import iroha.lighting;
import iroha.gi;

struct GiPush {
    SceneGlobals* globals;
    uint cascade;
    uint pad;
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

float3 rayDirection(GpuGi* gi, uint cascade, uint ray) {
    if (ray < gi.fixedRayCount) return sphericalFibonacci(ray, gi.fixedRayCount);
    return normalize(rotate(gi.rotation[cascade], sphericalFibonacci(ray - gi.fixedRayCount, gi.rayCount)));
}

struct RayResult {
    float3 radiance;
    float distance;
};

uint packHalves(float2 v) {
    return spirv_asm { result:$$uint = OpExtInst glsl450 PackHalf2x16 $v };
}

float2 unpackHalves(uint v) {
    return spirv_asm { result:$$float2 = OpExtInst glsl450 UnpackHalf2x16 $v };
}

// GLSL's packing rather than f32tof16, which needs 16-bit types from the GPU.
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

/// Probes in the air, once settled, take every fourth turn.
bool probeRests(GpuGi* gi, uint cascade, ProbeRef p) {
    return (p.probe.state & GI_PROBE_AIR) != 0 && (p.probe.state & GI_PROBE_AGE) >= 8 &&
           ((p.index + gi.turn[cascade].x) & 3u) != 0;
}

bool probeSolid(ProbeRef p) { return (p.probe.state & GI_PROBE_SOLID) != 0; }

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
    if (probeRests(gi, cascade, p) || (probeSolid(p) && !fixedRay)) return;

    float3 dir = rayDirection(gi, cascade, rayIndex);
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

uint probeAt(GpuGi* gi, uint2 tile) {
    uint3 n = gi.counts;
    return tile.x + n.x * n.z * tile.y; // giProbeIndex's order: x, then z, then y
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csIrradiance(uint3 id: SV_DispatchThreadID, uint3 group: SV_GroupID, uint3 local: SV_GroupThreadID) {
    GpuGi* gi = gPush.globals.gi;
    uint cascade = gPush.cascade;
    ProbeRef p = loadProbe(gi, cascade, probeAt(gi, group.xy));
    if (probeRests(gi, cascade, p) || probeSolid(p)) return;
    float3 dir = tileDirection(local.xy, GI_IRRADIANCE_TEXELS);
    float4 sum = float4(0.0);
    float total = 0.0;
    for (uint i = 0; i < gi.rayCount; ++i) {
        uint ray = gi.fixedRayCount + i;
        float w = dot(dir, rayDirection(gi, cascade, ray));
        if (w <= 0.0) continue;
        RayResult r = unpackRay(gi.rays[p.firstRay + ray]);
        if (r.distance < 0.0) continue; // the back of a surface: no light there
        sum += w * float4(r.radiance, r.distance >= GI_MISS * 0.9 ? 1.0 : 0.0);
        total += w;
    }
    uint2 texel = uint2(group.x, group.y + cascade * gi.counts.y) * 8 + local.xy;
    float alpha = blendWeight(gi, p);
    float4 old = alpha < 1.0 ? loadImage2D(gi.irradianceOut, texel) : float4(0.0);
    old.rgb *= gi.scale[cascade].y;
    float4 now = total > 1e-4 ? sum / total : old;
    // Lights that went on or off: follow quickly.
    float a = luminance(now.rgb), b = luminance(old.rgb);
    float change = abs(a - b) / max(max(a, b), 1e-6);
    alpha = max(alpha, 0.25 * smoothstep(0.5, 0.9, change));
    storeImage2D(gi.irradianceOut, texel, min(lerp(old, now, alpha), float4(60000.0)));
}

[shader("compute")]
[numthreads(16, 16, 1)]
void csDistance(uint3 id: SV_DispatchThreadID, uint3 group: SV_GroupID, uint3 local: SV_GroupThreadID) {
    GpuGi* gi = gPush.globals.gi;
    uint cascade = gPush.cascade;
    ProbeRef p = loadProbe(gi, cascade, probeAt(gi, group.xy));
    if (probeRests(gi, cascade, p) || probeSolid(p)) return;
    float3 dir = tileDirection(local.xy, GI_DISTANCE_TEXELS);
    float reach = gi.origin[cascade].w * 1.5 * 1.7320508; // farther makes no difference to the cells around
    float2 sum = float2(0.0);
    float total = 0.0;
    for (uint i = 0; i < gi.rayCount; ++i) {
        uint ray = gi.fixedRayCount + i;
        float w = dot(dir, rayDirection(gi, cascade, ray));
        if (w <= 0.0) continue;
        w = pow(w, 50.0);
        if (w < 1e-6) continue;
        float d = min(abs(unpackRay(gi.rays[p.firstRay + ray]).distance), reach);
        sum += w * float2(d, d * d);
        total += w;
    }
    uint2 texel = uint2(group.x, group.y + cascade * gi.counts.y) * 16 + local.xy;
    float alpha = blendWeight(gi, p);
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
    float spacing = gi.origin[cascade].w;
    float clearance = 0.2 * spacing;

    float backDistance = 1e30, frontDistance = 1e30, farDistance = 0.0;
    float3 backDir = float3(0.0), frontDir = float3(0.0), farDir = float3(0.0);
    uint backs = 0;
    for (uint i = 0; i < gi.fixedRayCount; ++i) {
        float d = unpackRay(gi.rays[p.firstRay + i]).distance;
        float3 dir = rayDirection(gi, cascade, i);
        if (d < 0.0) {
            ++backs;
            d *= -5.0;
            if (d < backDistance) { backDistance = d; backDir = dir; }
        } else {
            if (d < frontDistance) { frontDistance = d; frontDir = dir; }
            if (d > farDistance) { farDistance = d; farDir = dir; }
        }
    }
    bool inside = backs * 4 > gi.fixedRayCount;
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
    // What it held was seen from elsewhere, or it held nothing yet.
    if (moved || wasSolid) age = min(age, 2u);
    if (inside || wasSolid) age = 0;
    p.probe.state = age | flags;
    gi.probes[p.index] = p.probe;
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
