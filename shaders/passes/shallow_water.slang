// 2D shallow water equations on the GPU, used by iroha::ShallowWater (compute).
//
// The grid is staggered (Arakawa C): water depth h and bed height b live at cell
// centers, the x velocity u on the faces between cells along x, the z velocity v on the
// faces along z. One RGBA32F state image of (N + 1) x (M + 1) texels holds them all:
// texel (i, j) = (h of cell (i, j), u of its left face (i - 1/2, j), v of its back face
// (i, j - 1/2), foam density 0..1); the extra column and row hold the last faces. The bed is a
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
// meshes are drawn with), csStats (sums for the CPU) and csQuery (the water at given points,
// for the CPU). Foam forms where the flow piles up or shoots along, moves with it and fades.

import iroha.common;
import iroha.bindless;
import iroha.scene;

// WaterPush.openEdges: water leaves there; the others are walls.
static const uint EDGE_MIN_X = 1u, EDGE_MAX_X = 2u, EDGE_MIN_Z = 4u, EDGE_MAX_Z = 8u;

struct WaterSource {
    float2 center;  // cells (cell (i, j) spans [i, i + 1] x [j, j + 1])
    float radius;   // cells
    float scale;    // meters of depth per unit of the cosine-bump weight
    uint once;      // 1: only in the frame's first substep (an instant addition)
    float foam;     // foam density at the center (0..1)
    float2 velocity; // m/s the water comes with
    float spread;    // m/s it runs outward at the rim (a jet from above, turning sideways)
    float pad[3];
};

struct WaterStats {
    float volume;   // sum of h (times cellSize² on the CPU)
    float maxDepth;
    float maxSpeed;
    float wetCells;
    float noise;    // sum of the white water's speed (m/s), for sounds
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
    float foam;         // how readily foam forms (ShallowWaterSettings::foam)
    float foamDecay;    // 1/s
};

/// Water around a point, for the CPU: the mean over the wet cells whose centers lie between
/// `inner` and `outer` cells from `center`.
struct WaterQuery {
    float2 center;      // cells
    float inner;
    float outer;
};

struct WaterAnswer {
    float surface;      // height (m, domain space)
    float depth;
    float2 velocity;
    float wet;          // share of the cells that are wet
    float bed;          // at the center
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
    uint openEdges;         // EDGE_*
    uint first;             // first substep of the frame (csHeight: how many there are)
    uint normal;            // storage: tangent-space normals (csSurface, csBed)
    uint thickness;         // storage: (speed, depth) (csSurface)
    float hideDepth;        // dry surface vertices away from water sink this far below the bed
    uint coverage;          // storage: (1, 1, 1, coverage) (csSurface)
    WaterWind* wind;        // csHeight, csVelocity
    uint motion;            // storage: (velocity x, z, foam, 1) (csSurface); csBodies: their count
    uint bodiesBefore;      // sampled: what the bodies displaced last frame, and now (csBodies);
    uint bodies;            //          NO_INDEX = no bodies
    float bodyBlend;        // from the first to the second at the end of this substep
};

/// A solid object in the water (WaterBody), in the domain's space.
struct WaterSolid {
    float4 rows[3];         // domain space to the body's own (meters, its axes)
    float4 shape;           // half extents, WATER_BALL / BOX / CAPSULE
    float4 velocity;        // m/s, height of the water's surface around it
    float4 cells;           // the cells it may reach: first x, z, last x, z
};

static const uint WATER_BALL = 0u, WATER_BOX = 1u, WATER_CAPSULE = 2u;

[[vk::push_constant]] ConstantBuffer<WaterPush> gPush;

float4 stateAt(int2 p) {
    return loadTexture2D(gPush.source, clamp(p, int2(0), int2(gPush.cells)));
}

float bedAt(int2 p) {
    return loadTexture2D(gPush.bed, clamp(p, int2(0), int2(gPush.cells) - 1)).r;
}

/// What the bodies displace over a cell: thickness (m of water), their velocity along x and z
/// (m/s) and the height of the water around them.
float4 bodyAt(int2 p) {
    if (gPush.bodies == NO_INDEX) return float4(0.0);
    int2 c = clamp(p, int2(0), int2(gPush.cells) - 1);
    return lerp(loadTexture2D(gPush.bodiesBefore, c), loadTexture2D(gPush.bodies, c), gPush.bodyBlend);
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

/// Bilinear foam at a point in cell units (cells' centers sit at (i + 0.5, j + 0.5)).
float sampleFoam(float2 p) {
    float2 f = clamp(p - 0.5, float2(0.0), float2(gPush.cells) - 1.0);
    int2 i = int2(floor(f));
    int2 last = int2(gPush.cells) - 1;
    float2 t = f - float2(i);
    float a = stateAt(i).w, b = stateAt(min(i + int2(1, 0), last)).w;
    float c = stateAt(min(i + int2(0, 1), last)).w, d = stateAt(min(i + int2(1, 1), last)).w;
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
    if (inside(p)) {
        float2 vel = 0.5 * float2(s.y + stateAt(p + int2(1, 0)).y, s.z + stateAt(p + int2(0, 1)).z);
        s.w = sampleFoam(float2(p) + 0.5 - vel * k);
    }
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

/// The foam of a cell after a substep: more where the water runs into slower water (it piles
/// up and breaks) or shoots along faster than its own waves, less with time.
float foamAfter(int2 c, float4 s, float h) {
    WaterPush pc = gPush;
    WaterWind w = pc.wind[0];
    float foam = s.w * exp(-w.foamDecay * pc.dt);
    if (h <= pc.dryDepth) return 0.0;
    float u1 = stateAt(c + int2(1, 0)).y, v1 = stateAt(c + int2(0, 1)).z;
    float2 vel = 0.5 * float2(s.y + u1, s.z + v1);
    float speed = length(vel);
    // Where a body falls in or ploughs through.
    float4 body = bodyAt(c);
    if (body.x > 0.0) {
        float sink = abs(loadTexture2D(pc.bodies, c).x - loadTexture2D(pc.bodiesBefore, c).x) / (pc.dt * float(pc.first));
        float rush = max(sink, 1.3 * length(body.yz - vel));
        foam += pc.dt * 4.0 * w.foam * smoothstep(0.7, 3.0, rush) * (1.0 - foam);
    }
    if (speed < 0.3 || w.foam <= 0.0) return foam;
    float squeeze = -(u1 - s.y + v1 - s.z) / pc.cellSize; // 1/s
    float froude = speed / sqrt(max(pc.gravity * h, 1e-4));
    float rate = smoothstep(1.2, 5.0, squeeze) * smoothstep(0.35, 1.3, speed) +
                 0.35 * smoothstep(1.3, 2.6, froude) * smoothstep(0.9, 2.2, speed);
    rate *= w.foam * smoothstep(0.01, 0.05, h);
    return saturate(foam + pc.dt * 5.0 * rate * (1.0 - foam));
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
        s.w = foamAfter(c, s, s.x);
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
/// `wind`, `drag`: the wind along that axis and its drag (windAt). `minEdge`, `maxEdge`: the
/// domain's edges the axis runs into (EDGE_*).
float faceVelocity(float vel, int2 a, int2 b, float wind, float drag, uint minEdge, uint maxEdge) {
    WaterPush pc = gPush;
    bool inA = inside(a), inB = inside(b);
    if (!inA && !inB) return 0.0;
    if ((!inA && (pc.openEdges & minEdge) == 0u) || (!inB && (pc.openEdges & maxEdge) == 0u)) return 0.0;
    // Open edges: outside is dry ground at the inside cell's bed height, so water leaves
    // freely and none comes in.
    float ha = inA ? stateAt(a).x : 0.0, hb = inB ? stateAt(b).x : 0.0;
    // Water with a body in it stands as if on top of what the body displaces, so it runs off
    // to the sides until the level is even: none is lost.
    float4 bodyA = bodyAt(inA ? a : b), bodyB = bodyAt(inB ? b : a);
    float ba = bedAt(inA ? a : b) + bodyA.x, bb = bedAt(inB ? b : a) + bodyB.x;
    vel -= pc.gravity * pc.dt / pc.cellSize * ((hb + bb) - (ha + ba));
    // The wind pulls the whole column toward its own velocity, the harder the shallower it
    // is (never as if under 2 cm: films stick to the ground); implicit, like friction.
    float pull = pc.dt * drag / max(0.5 * (ha + hb), 0.02);
    vel = (vel + pull * wind) / (1.0 + pull + pc.dt * pc.friction);
    // A body takes the water along with it, by the share of the depth it fills.
    float filled = bodyA.x + bodyB.x;
    if (filled > 0.0) {
        bool alongX = minEdge == EDGE_MIN_X;
        float speed = (bodyA.x * (alongX ? bodyA.y : bodyA.z) + bodyB.x * (alongX ? bodyB.y : bodyB.z)) / filled;
        vel = lerp(vel, speed, 1.0 - exp(-12.0 * pc.dt * filled / (filled + ha + hb + 1e-4)));
    }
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
    s.y = p.y < int(pc.cells.y) ? faceVelocity(s.y, p - int2(1, 0), p, wind.x, wind.z, EDGE_MIN_X, EDGE_MAX_X) : 0.0;
    s.z = p.x < int(pc.cells.x) ? faceVelocity(s.z, p - int2(0, 1), p, wind.y, wind.z, EDGE_MIN_Z, EDGE_MAX_Z) : 0.0;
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
        float weight = sourceWeight(src, c);
        if (weight <= 0.0) continue;
        float added = src.scale * weight;
        if (added > 0.0) { // it brings its momentum
            float share = added / (s.x + added);
            float2 out = (float2(c) + 0.5 - src.center) / src.radius * src.spread; // at the faces, half a cell back
            float2 v = src.velocity + out - 0.5 * src.spread / src.radius;
            if (c.x > 0) s.y = lerp(s.y, v.x, share);
            if (c.y > 0) s.z = lerp(s.z, v.y, share);
        }
        s.x += added;
        s.w = max(s.w, src.foam * min(1.5 * weight, 1.0));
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
    float b = bedAt(c);
    // The water's level goes on through a body. Where one has just moved in, the water it
    // displaces is still running off: that must not show as a spike around it.
    float4 body = bodyAt(c);
    float h = s.x + body.x;
    if (body.x > 0.0) h = min(h, max(body.w + 0.2 * body.x - b, 0.0));
    // Films thinner than visibleDepth are cut away by the material's alpha test: coverage
    // reaches the 0.5 cutoff at visibleDepth, and interpolated between cells it gives a
    // smooth shoreline contour (sinking such vertices under the bed instead leaves combs of
    // triangles poking through it where the film is about that thick).
    float visibleDepth = max(10.0 * pc.dryDepth, min(0.005, 0.1 * pc.cellSize)); // finer in small basins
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
                float hn = depthAt(n) + bodyAt(n).x;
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
        float hn = depthAt(n) + bodyAt(n).x;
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
    // What the shading carries along must bend smoothly: the flow over 3 x 3 cells.
    float3 smooth = float3(0.0);
    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            int2 n = clamp(c + int2(i, j), int2(0), int2(pc.cells) - 1);
            float4 sn = stateAt(n);
            float2 v = 0.5 * float2(sn.y + stateAt(n + int2(1, 0)).y, sn.z + stateAt(n + int2(0, 1)).z);
            smooth += float3(v, sn.w) * (float((2 - abs(i)) * (2 - abs(j))) / 16.0);
        }
    }
    storeImage2D(pc.motion, id.xy, float4(smooth, 1.0));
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

// -- Bodies ---------------------------------------------------------------------------

/// Where the vertical line through a point (domain x, z) runs through a body: lowest and
/// highest height; empty if x > y. Must match solidColumn in shallow_water.cpp.
float2 solidColumn(WaterSolid s, float2 p) {
    float3 o = float3(dot(s.rows[0], float4(p.x, 0.0, p.y, 1.0)), dot(s.rows[1], float4(p.x, 0.0, p.y, 1.0)),
                      dot(s.rows[2], float4(p.x, 0.0, p.y, 1.0)));
    float3 d = float3(s.rows[0].y, s.rows[1].y, s.rows[2].y);
    float2 none = float2(1.0, 0.0);
    uint shape = uint(s.shape.w);
    if (shape == WATER_BOX) {
        float2 r = float2(-1e9, 1e9);
        for (int k = 0; k < 3; ++k) {
            if (abs(d[k]) < 1e-6) {
                if (abs(o[k]) > s.shape[k]) return none;
                continue;
            }
            float a = (-s.shape[k] - o[k]) / d[k], b = (s.shape[k] - o[k]) / d[k];
            r = float2(max(r.x, min(a, b)), min(r.y, max(a, b)));
        }
        return r;
    }
    float radius = s.shape.x;
    float dd = dot(d, d);
    float2 r = none;
    float half = shape == WATER_CAPSULE ? s.shape.y : 0.0;
    // The balls at both ends (the same one for a sphere).
    for (int k = -1; k <= 1; k += 2) {
        float3 q = o - float3(0.0, half * float(k), 0.0);
        float b = dot(q, d);
        float det = b * b - dd * (dot(q, q) - radius * radius);
        if (det < 0.0) continue;
        float root = sqrt(det);
        float2 hit = float2(-b - root, -b + root) / dd;
        r = r.x > r.y ? hit : float2(min(r.x, hit.x), max(r.y, hit.y));
    }
    if (half <= 0.0) return r;
    // The cylinder between them.
    float2 c = float2(-1e9, 1e9);
    float a = d.x * d.x + d.z * d.z;
    float b = o.x * d.x + o.z * d.z;
    float e = o.x * o.x + o.z * o.z - radius * radius;
    if (a < 1e-8) {
        if (e > 0.0) return r;
    } else {
        float det = b * b - a * e;
        if (det < 0.0) return r;
        float root = sqrt(det);
        c = float2(-b - root, -b + root) / a;
    }
    if (abs(d.y) < 1e-6) {
        if (abs(o.y) > half) return r;
    } else {
        float lo = (-half - o.y) / d.y, hi = (half - o.y) / d.y;
        c = float2(max(c.x, min(lo, hi)), min(c.y, max(lo, hi)));
    }
    if (c.x > c.y) return r;
    return r.x > r.y ? c : float2(min(r.x, c.x), max(r.y, c.y));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csBodies(uint3 id: SV_DispatchThreadID) {
    WaterPush pc = gPush;
    if (any(id.xy >= pc.cells)) return;
    WaterSolid* solids = (WaterSolid*)pc.sources;
    float bed = bedAt(int2(id.xy));
    float thickness = 0.0;
    float3 carried = float3(0.0);
    for (uint i = 0u; i < pc.motion; ++i) {
        WaterSolid s = solids[i];
        float2 c = float2(id.xy);
        if (any(c < s.cells.xy) || any(c > s.cells.zw)) continue;
        float sum = 0.0;
        for (uint k = 0u; k < 4u; ++k) {
            float2 at = (c + 0.25 + 0.5 * float2(float(k & 1u), float(k >> 1u)) - 0.5 * float2(pc.cells)) * pc.cellSize;
            float2 column = solidColumn(s, at);
            if (column.x < column.y) sum += max(min(column.y, s.velocity.w) - max(column.x, bed), 0.0);
        }
        thickness += 0.25 * sum;
        carried += 0.25 * sum * float3(s.velocity.x, s.velocity.z, s.velocity.w);
    }
    storeImage2D(pc.target, id.xy, float4(thickness, thickness > 0.0 ? carried / thickness : float3(0.0)));
}

// -- Queries --------------------------------------------------------------------------

[shader("compute")]
[numthreads(1, 1, 1)]
void csQuery(uint3 id: SV_DispatchThreadID) {
    WaterPush pc = gPush;
    WaterQuery q = ((WaterQuery*)pc.sources)[id.x];
    int2 lo = max(int2(floor(q.center - q.outer)), int2(0));
    int2 hi = min(int2(ceil(q.center + q.outer)), int2(pc.cells) - 1);
    // Large areas: every n-th cell.
    int2 span = hi - lo + 1;
    int step = max(max(span.x, span.y) / 24, 1);
    float surface = 0.0, depth = 0.0, wet = 0.0, total = 0.0;
    float2 velocity = float2(0.0);
    for (int j = lo.y; j <= hi.y; j += step) {
        for (int i = lo.x; i <= hi.x; i += step) {
            int2 c = int2(i, j);
            float d = length(float2(c) + 0.5 - q.center);
            if (d < q.inner || d > q.outer) continue;
            total += 1.0;
            float4 s = stateAt(c);
            if (s.x <= max(2.0 * pc.dryDepth, 0.002)) continue;
            wet += 1.0;
            surface += s.x + bedAt(c) + bodyAt(c).x;
            depth += s.x;
            velocity += 0.5 * float2(s.y + stateAt(c + int2(1, 0)).y, s.z + stateAt(c + int2(0, 1)).z);
        }
    }
    WaterAnswer a;
    float n = max(wet, 1.0);
    a.bed = bedAt(int2(floor(q.center)));
    a.surface = wet > 0.0 ? surface / n : a.bed;
    a.depth = depth / max(total, 1.0);
    a.velocity = velocity / n;
    a.wet = wet / max(total, 1.0);
    a.pad = float2(0.0);
    ((WaterAnswer*)pc.stats)[id.x] = a;
}

// -- Statistics -----------------------------------------------------------------------

groupshared float4 gSums[256];
groupshared float gNoise[256];

[shader("compute")]
[numthreads(16, 16, 1)]
void csStats(uint3 id: SV_DispatchThreadID, uint3 group: SV_GroupID, uint index: SV_GroupIndex) {
    WaterPush pc = gPush;
    float4 v = float4(0.0);
    float noise = 0.0;
    if (all(id.xy < pc.cells)) {
        int2 c = int2(id.xy);
        float4 s = stateAt(c);
        float2 vel = 0.5 * float2(s.y + stateAt(c + int2(1, 0)).y, s.z + stateAt(c + int2(0, 1)).z);
        // Foam roars; clear water that runs fast gurgles a little.
        float speed = length(vel);
        if (s.x > pc.dryDepth) noise = min(speed, 10.0) * (s.w + 0.03 * smoothstep(0.3, 1.2, speed));
        v = float4(s.x, s.x, s.x > pc.dryDepth ? length(vel) : 0.0, s.x > pc.dryDepth ? 1.0 : 0.0);
    }
    gSums[index] = v;
    gNoise[index] = noise;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (index < stride) {
            float4 a = gSums[index], b = gSums[index + stride];
            gSums[index] = float4(a.x + b.x, max(a.y, b.y), max(a.z, b.z), a.w + b.w);
            gNoise[index] += gNoise[index + stride];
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
        st.noise = gNoise[0];
        pc.stats[group.y * groupsX + group.x] = st;
    }
}
