// 2D shallow water equations on the GPU, used by iroha::ShallowWater (compute).
//
// The grid is staggered (Arakawa C): water depth h and bed height b live at cell
// centers, the x velocity u on the faces between cells along x, the z velocity v on the
// faces along z. One RGBA32F state image of (N + 1) x (M + 1) texels holds them all:
// texel (i, j) = (h of cell (i, j), u of its left face (i - 1/2, j), v of its back face
// (i, j - 1/2), unused); the extra column and row hold the last faces. The bed is a
// separate R32F image of N x M.
//
// Each substep (Bridson, "Fluid Simulation for Computer Graphics", ch. 13; Chentanez
// and Müller 2010):
//   csAdvect    semi-Lagrangian advection of u and v (the flow carries its momentum)
//   csHeight    h -= dt (div of the flux h u): each face's flux uses the depth of the
//               cell the water comes from (upwind), scaled down so no cell gives more
//               water than it holds; what one cell loses its neighbor gains, so the
//               volume is conserved exactly and depths stay >= 0
//   csVelocity  u -= g dt grad(h + b) (water runs downhill on its own surface), bottom
//               friction, no flow out of dry cells, the domain's walls or open edges
// plus csSources (water added or drained in disks), csSurface and csBed (the textures the
// meshes are drawn with) and csStats (sums for the CPU).

import iroha.common;
import iroha.bindless;
import iroha.scene;

static const uint BOUNDARY_WALL = 0u;
static const uint BOUNDARY_OPEN = 1u;

struct WaterSource {
    float2 center;  // cells (cell (i, j) spans [i, i + 1] x [j, j + 1])
    float radius;   // cells
    float scale;    // meters of depth per unit of the cosine-bump weight
    uint once;      // 1: only in the frame's first substep (an instant addition)
    uint pad[3];
};

struct WaterStats {
    float volume;   // sum of h (times cellSize² on the CPU)
    float maxDepth;
    float maxSpeed;
    float wetCells;
};

/// The global wind over the domain, in world space.
struct WaterWind {
    float4 wind;        // the way it blows (world x, z), speed, gust strength (as SceneGlobals.wind)
    float2 origin;      // world x, z of the domain's center
    float2 axisX;       // world x, z of a meter along the domain's x and z
    float2 axisZ;
    float gustSize;
    float turbulence;
    float time;
    float drag;         // ShallowWaterSettings::windDrag, 0 = no wind
    float2 pad;
};

struct WaterPush {
    WaterSource* sources;
    WaterStats* stats;      // one per 16 x 16 group
    uint source;            // sampled: state in
    uint target;            // storage: state out (or the output image)
    uint bed;               // sampled: bed heights (R32F)
    uint sourceCount;
    uint2 cells;            // N, M
    float dt;
    float cellSize;
    float gravity;
    float friction;         // 1/s
    float dryDepth;         // shallower than this is dry
    float maxSpeed;         // m/s (keeps advection within half a cell per substep)
    uint boundary;          // BOUNDARY_*
    uint first;             // first substep of the frame
    uint normal;            // storage: tangent-space normals (csSurface, csBed)
    uint thickness;         // storage: (speed, depth) (csSurface)
    float hideDepth;        // dry surface vertices away from water sink this far below the bed
    uint coverage;          // storage: (1, 1, 1, coverage) (csSurface)
    WaterWind* wind;        // csVelocity
};

[[vk::push_constant]] ConstantBuffer<WaterPush> gPush;

float4 stateAt(int2 p) {
    return loadTexture2D(gPush.source, clamp(p, int2(0), int2(gPush.cells)));
}

float bedAt(int2 p) {
    return loadTexture2D(gPush.bed, clamp(p, int2(0), int2(gPush.cells) - 1)).r;
}

bool inside(int2 c) { return all(c >= 0) && all(c < int2(gPush.cells)); }

/// Depth of a cell; 0 outside the domain.
float depthAt(int2 c) { return inside(c) ? stateAt(c).x : 0.0; }

// -- Advection ------------------------------------------------------------------------

/// Bilinear u at a point in cell units (u faces sit at (i, j + 0.5)).
float sampleU(float2 p) {
    float2 f = clamp(float2(p.x, p.y - 0.5), float2(0.0), float2(gPush.cells) - float2(0.0, 1.0));
    int2 i = int2(floor(f));
    float2 t = f - float2(i);
    float a = stateAt(i).y, b = stateAt(i + int2(1, 0)).y;
    float c = stateAt(i + int2(0, 1)).y, d = stateAt(i + int2(1, 1)).y;
    return lerp(lerp(a, b, t.x), lerp(c, d, t.x), t.y);
}

/// Bilinear v at a point in cell units (v faces sit at (i + 0.5, j)).
float sampleV(float2 p) {
    float2 f = clamp(float2(p.x - 0.5, p.y), float2(0.0), float2(gPush.cells) - float2(1.0, 0.0));
    int2 i = int2(floor(f));
    float2 t = f - float2(i);
    float a = stateAt(i).z, b = stateAt(i + int2(1, 0)).z;
    float c = stateAt(i + int2(0, 1)).z, d = stateAt(i + int2(1, 1)).z;
    return lerp(lerp(a, b, t.x), lerp(c, d, t.x), t.y);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csAdvect(uint3 id: SV_DispatchThreadID) {
    WaterPush pc = gPush;
    if (any(id.xy > pc.cells)) return;
    int2 p = int2(id.xy);
    float4 s = stateAt(p);
    float k = pc.dt / pc.cellSize; // meters -> cells
    // Interior faces only; the boundary faces are set by csVelocity.
    if (p.y < int(pc.cells.y) && p.x > 0 && p.x < int(pc.cells.x)) {
        float2 at = float2(p.x, p.y + 0.5);
        float2 vel = float2(s.y, sampleV(at));
        s.y = sampleU(at - vel * k);
    }
    if (p.x < int(pc.cells.x) && p.y > 0 && p.y < int(pc.cells.y)) {
        float2 at = float2(p.x + 0.5, p.y);
        float2 vel = float2(sampleU(at), s.z);
        s.z = sampleV(at - vel * k);
    }
    storeImage2D(pc.target, id.xy, s);
}

// -- Height ---------------------------------------------------------------------------

/// The share of its outflow a cell can give this substep (1, or less when its faces
/// would drain more than it holds).
float outflowScale(int2 c) {
    if (!inside(c)) return 0.0;
    float h = stateAt(c).x;
    float out = max(-stateAt(c).y, 0.0) + max(stateAt(c + int2(1, 0)).y, 0.0) + max(-stateAt(c).z, 0.0) +
                max(stateAt(c + int2(0, 1)).z, 0.0);
    out *= h * gPush.dt / gPush.cellSize;
    return out > h && out > 0.0 ? h / out : 1.0;
}

/// Flux (m²/s) through the x face at texel f, between cells f - (1, 0) and f.
float fluxX(int2 f) {
    float u = stateAt(f).y;
    int2 from = u > 0.0 ? f - int2(1, 0) : f;
    return u * depthAt(from) * outflowScale(from);
}

/// Flux through the z face at texel f, between cells f - (0, 1) and f.
float fluxZ(int2 f) {
    float v = stateAt(f).z;
    int2 from = v > 0.0 ? f - int2(0, 1) : f;
    return v * depthAt(from) * outflowScale(from);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csHeight(uint3 id: SV_DispatchThreadID) {
    WaterPush pc = gPush;
    if (any(id.xy > pc.cells)) return;
    int2 c = int2(id.xy);
    float4 s = stateAt(c);
    if (inside(c)) {
        float div = fluxX(c + int2(1, 0)) - fluxX(c) + fluxZ(c + int2(0, 1)) - fluxZ(c);
        s.x = max(s.x - div * pc.dt / pc.cellSize, 0.0);
    }
    storeImage2D(pc.target, id.xy, s);
}

// -- Velocity -------------------------------------------------------------------------

/// The wind at a texel: xy = its velocity along the domain's x and z (m/s), z = the drag it
/// has on the water there, over depth: 1/s per meter of water.
float3 windAt(int2 p) {
    WaterPush pc = gPush;
    WaterWind w = pc.wind[0];
    if (w.drag <= 0.0) return float3(0.0);
    float2 local = (float2(p) + 0.5 - 0.5 * float2(pc.cells)) * pc.cellSize;
    float2 world = w.origin + w.axisX * local.x + w.axisZ * local.y;
    WindSample s = windFieldAt(w.wind, w.gustSize, w.turbulence, w.time, world, 0.0);
    float speed = w.wind.z;
    float2 v = speed * float2(dot(s.dir, normalize(w.axisX)), dot(s.dir, normalize(w.axisZ)));
    // Stress: air density x Cd x speed^2 (Garratt 1977), on water 1000 kg/m^3.
    float cd = min(0.75e-3 + 0.067e-3 * speed, 3e-3);
    return float3(v, w.drag * 1.2e-3 * cd * speed * s.gust);
}

/// Updated velocity of the face between cells a and b (b = a + one step along the axis).
/// `wind`, `drag`: the wind along that axis and its drag (windAt).
float faceVelocity(float vel, int2 a, int2 b, float wind, float drag) {
    WaterPush pc = gPush;
    bool inA = inside(a), inB = inside(b);
    if (!inA && !inB) return 0.0;
    if ((!inA || !inB) && pc.boundary == BOUNDARY_WALL) return 0.0;
    // Open edges: outside is dry ground at the inside cell's bed height, so water leaves
    // freely and none comes in.
    float ha = inA ? stateAt(a).x : 0.0, hb = inB ? stateAt(b).x : 0.0;
    float ba = bedAt(inA ? a : b), bb = bedAt(inB ? b : a);
    vel -= pc.gravity * pc.dt / pc.cellSize * ((hb + bb) - (ha + ba));
    // The wind pulls the whole column toward its own velocity, the harder the shallower it
    // is (never as if under 2 cm: films stick to the ground); implicit, like friction.
    float pull = pc.dt * drag / max(0.5 * (ha + hb), 0.02);
    vel = (vel + pull * wind) / (1.0 + pull + pc.dt * pc.friction);
    // No flow out of a dry cell (or in from outside).
    if ((vel > 0.0 && ha <= pc.dryDepth) || (vel < 0.0 && hb <= pc.dryDepth)) vel = 0.0;
    return clamp(vel, -pc.maxSpeed, pc.maxSpeed);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csVelocity(uint3 id: SV_DispatchThreadID) {
    WaterPush pc = gPush;
    if (any(id.xy > pc.cells)) return;
    int2 p = int2(id.xy);
    float4 s = stateAt(p);
    float3 wind = windAt(p);
    s.y = p.y < int(pc.cells.y) ? faceVelocity(s.y, p - int2(1, 0), p, wind.x, wind.z) : 0.0;
    s.z = p.x < int(pc.cells.x) ? faceVelocity(s.z, p - int2(0, 1), p, wind.y, wind.z) : 0.0;
    storeImage2D(pc.target, id.xy, s);
}

// -- Sources --------------------------------------------------------------------------

/// Cosine bump: 1 at the center, 0 at the radius (the CPU sums the same weights).
float sourceWeight(WaterSource src, int2 c) {
    float d = length(float2(c) + 0.5 - src.center);
    return d < src.radius ? 0.5 + 0.5 * cos(PI * d / src.radius) : 0.0;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csSources(uint3 id: SV_DispatchThreadID) {
    WaterPush pc = gPush;
    if (any(id.xy >= pc.cells)) return;
    int2 c = int2(id.xy);
    float4 s = loadImage2D(pc.target, id.xy);
    for (uint i = 0u; i < pc.sourceCount; ++i) {
        WaterSource src = pc.sources[i];
        if (src.once != 0u && pc.first == 0u) continue;
        s.x += src.scale * sourceWeight(src, c);
    }
    s.x = max(s.x, 0.0);
    storeImage2D(pc.target, id.xy, s);
}

// -- Surface textures -----------------------------------------------------------------

/// Encodes an object-space normal of a +Y-facing grid (tangent +X, bitangent -Z) for a
/// tangent-space normal map.
float4 encodeNormal(float3 n) { return float4(float3(n.x, -n.z, n.y) * 0.5 + 0.5, 1.0); }

/// Slope of a height field along one axis from the heights at -1, 0, +1, using only the
/// neighbors that count (one-sided next to dry cells).
float slope(float lo, float mid, float hi, bool okLo, bool okHi, float dx) {
    if (okLo && okHi) return (hi - lo) / (2.0 * dx);
    if (okHi) return (hi - mid) / dx;
    if (okLo) return (mid - lo) / dx;
    return 0.0;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csSurface(uint3 id: SV_DispatchThreadID) {
    WaterPush pc = gPush;
    if (any(id.xy >= pc.cells)) return;
    int2 c = int2(id.xy);
    float4 s = stateAt(c);
    float h = s.x;
    float b = bedAt(c);
    // Films thinner than visibleDepth are cut away by the material's alpha test: coverage
    // reaches the 0.5 cutoff at visibleDepth, and interpolated between cells it gives a
    // smooth shoreline contour (sinking such vertices under the bed instead leaves combs of
    // triangles poking through it where the film is about that thick).
    float visibleDepth = max(10.0 * pc.dryDepth, 0.005);
    bool visible = h >= visibleDepth;
    float coverage = saturate(0.5 * h / visibleDepth);
    float y = b + h;
    if (h <= pc.dryDepth) {
        // Next to visible water, a dry cell carries the water level on into the bank (the
        // mean level of those neighbors), so the surface stays level up to the contour where
        // the coverage cuts it or the bank hides it. Away from water it hides under the bed.
        float sum = 0.0, count = 0.0;
        for (int dz = -1; dz <= 1; ++dz) {
            for (int dx = -1; dx <= 1; ++dx) {
                int2 n = c + int2(dx, dz);
                float hn = depthAt(n);
                if (inside(n) && hn >= visibleDepth) {
                    sum += hn + bedAt(n);
                    count += 1.0;
                }
            }
        }
        y = count > 0.0 ? sum / count : b - pc.hideDepth;
    }
    float eta[4];
    bool ok[4];
    const int2 offsets[4] = { int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1) };
    for (int k = 0; k < 4; ++k) {
        int2 n = c + offsets[k];
        float hn = depthAt(n);
        ok[k] = inside(n) && hn >= visibleDepth;
        eta[k] = hn + bedAt(n);
    }
    float3 normal = float3(0.0, 1.0, 0.0);
    if (visible) {
        float dx = slope(eta[0], y, eta[1], ok[0], ok[1], pc.cellSize);
        float dz = slope(eta[2], y, eta[3], ok[2], ok[3], pc.cellSize);
        normal = normalize(float3(-dx, 1.0, -dz));
    }
    float2 vel = 0.5 * float2(s.y + stateAt(c + int2(1, 0)).y, s.z + stateAt(c + int2(0, 1)).z);

    storeImage2D(pc.target, id.xy, float4(0.0, y, 0.0, 0.0));
    storeImage2D(pc.normal, id.xy, encodeNormal(normal));
    storeImage2D(pc.thickness, id.xy, float4(length(vel), h, 0.0, 1.0));
    storeImage2D(pc.coverage, id.xy, float4(1.0, 1.0, 1.0, coverage));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csBed(uint3 id: SV_DispatchThreadID) {
    WaterPush pc = gPush;
    if (any(id.xy >= pc.cells)) return;
    int2 c = int2(id.xy);
    float b = bedAt(c);
    float dx = slope(bedAt(c - int2(1, 0)), b, bedAt(c + int2(1, 0)), c.x > 0, c.x + 1 < int(pc.cells.x), pc.cellSize);
    float dz = slope(bedAt(c - int2(0, 1)), b, bedAt(c + int2(0, 1)), c.y > 0, c.y + 1 < int(pc.cells.y), pc.cellSize);
    storeImage2D(pc.target, id.xy, float4(0.0, b, 0.0, 0.0));
    storeImage2D(pc.normal, id.xy, encodeNormal(normalize(float3(-dx, 1.0, -dz))));
}

// -- Statistics -----------------------------------------------------------------------

groupshared float4 gSums[256];

[shader("compute")]
[numthreads(16, 16, 1)]
void csStats(uint3 id: SV_DispatchThreadID, uint3 group: SV_GroupID, uint index: SV_GroupIndex) {
    WaterPush pc = gPush;
    float4 v = float4(0.0);
    if (all(id.xy < pc.cells)) {
        int2 c = int2(id.xy);
        float4 s = stateAt(c);
        float2 vel = 0.5 * float2(s.y + stateAt(c + int2(1, 0)).y, s.z + stateAt(c + int2(0, 1)).z);
        v = float4(s.x, s.x, s.x > pc.dryDepth ? length(vel) : 0.0, s.x > pc.dryDepth ? 1.0 : 0.0);
    }
    gSums[index] = v;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (index < stride) {
            float4 a = gSums[index], b = gSums[index + stride];
            gSums[index] = float4(a.x + b.x, max(a.y, b.y), max(a.z, b.z), a.w + b.w);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (index == 0u) {
        uint groupsX = (pc.cells.x + 15u) / 16u;
        float4 r = gSums[0];
        WaterStats st;
        st.volume = r.x;
        st.maxDepth = r.y;
        st.maxSpeed = r.z;
        st.wetCells = r.w;
        pc.stats[group.y * groupsX + group.x] = st;
    }
}
