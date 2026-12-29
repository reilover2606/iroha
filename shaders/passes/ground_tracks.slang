// Skid marks, tire tracks and ruts (iroha::GroundEffects), projected onto the scene's depth.
//
// Each piece between two points of a band is drawn as a box; a pixel whose surface lies in it finds its
// place across, along and above the band. What the ground sends back is already in the image, so a groove
// is drawn as a ratio: the light on its walls over the light on flat ground. In a rut, the eye's ray is
// followed down to the floor or wall it meets.
// Out = dst x M + the cover's light + the fog in front of what M took away.

import iroha.common;
import iroha.bindless;
import iroha.scene;
import iroha.cloud_shadows;
import iroha.lighting;
import iroha.fog;
import iroha.screen_trace;

struct TrackPoint {
    float3 position;
    float strength;
    float3 across;  // to its right edge
    float along;
    float3 normal;
    float depth;
    float3 color;
    float cover;
    float darken;
    float tread;
    float2 pad;
};

struct TrackPiece {
    uint from;
    uint to;
    float fadeFrom;
    float fadeTo;
};

struct TrackPush {
    SceneGlobals* globals;
    TrackPoint* points;
    TrackPiece* pieces;
    uint depth;
    float reach;
    float distance;
    float grooveDistance;
};

[[vk::push_constant]] ConstantBuffer<TrackPush> gPush;

static const float BERM = 1.6; // half widths the ground is changed

struct TrackVaryings {
    float4 position : SV_Position;
    nointerpolation uint piece : TEXCOORD0;
};

// x: across, y: up, z: along
static const uint BOX[36] = {
    0, 2, 1, 1, 2, 3,  4, 5, 6, 5, 7, 6,  0, 1, 4, 1, 5, 4,
    2, 6, 3, 3, 6, 7,  0, 4, 2, 2, 4, 6,  1, 3, 5, 3, 7, 5,
};

[shader("vertex")]
TrackVaryings vsTrack(uint vertexId: SV_VertexID, uint instanceId: SV_InstanceID) {
    SceneGlobals* g = gPush.globals;
    TrackPiece piece = gPush.pieces[instanceId];
    uint corner = BOX[vertexId];
    TrackPoint p = gPush.points[(corner & 4u) != 0 ? piece.to : piece.from];
    float3 world = p.position + p.across * ((corner & 1u) != 0 ? BERM : -BERM) +
                   p.normal * ((corner & 2u) != 0 ? gPush.reach : -gPush.reach);
    TrackVaryings o;
    o.position = mul(g.viewProj, float4(world, 1.0));
    o.piece = instanceId;
    return o;
}

struct Band {
    float halfWidth;    // meters
    float depth;
    float tread;   // meters its bars stand out
};

/// The pattern of the tire, 0 to 1. `y` in meters along, `x` in half widths.
float bars(float x, float y) {
    float s = sin(6.2831853 * (y / 0.055 + 0.55 * abs(x)));
    float groove = smoothstep(0.05, 0.1, abs(abs(x) - 0.36));
    return smoothstep(-0.25, 0.35, s) * groove;
}

/// Height of the ground across the band (m).
float ground(Band b, float x, float y) {
    float q = abs(x) + 0.05 * windNoise(float2(y * 5.0, x > 0.0 ? 3.7 : 9.1));
    float inside = 1.0 - smoothstep(0.78, 1.02, q);
    float rim = smoothstep(0.95, 1.12, q) * (1.0 - smoothstep(1.12, 1.58, q));
    return b.depth * (0.3 * rim - inside) + b.tread * inside * bars(x, y);
}

/// Irradiance / pi on the plain ground and on the same place in the band.
struct Relight {
    float3 flat;
    float3 bent;
};

Relight relight(SceneGlobals* g, float3 P, float3 N, float3 M, float2 pixel, float viewDepth, Band b, float x, float h, float3 X, float open) {
    Relight r;
    if (g.ambientMode == AMBIENT_ENVIRONMENT) {
        float3 sky = ambientIrradiance(g, P, N);
        r.flat = sky;
        r.bent = sky * open; // the same all around, as good as
    } else {
        r.flat = lerp(g.ambientGround.rgb, g.ambientSky.rgb, 0.5 + 0.5 * N.y);
        r.bent = r.flat * open;
    }
    float scale = b.depth > 0.0 ? 1.0 / b.depth : 0.0;
    for (uint i = 0; i < g.directionalCount; ++i) {
        GpuLight l = g.lights[i];
        float3 L = -l.direction;
        float NoL = dot(N, L);
        if (NoL <= 0.0) continue;
        float shadow = int(i) == g.sunShadowLight ? sunShadow(g, P, N, L, viewDepth) : 1.0;
        shadow *= cloudShadow(g, i, P);
        float3 e = l.color * (shadow * INV_PI);
        // Does the rim toward the light stand in its way?
        float side = dot(L, X);
        float way = (1.05 - x * sign(side)) * b.halfWidth;
        float over = way > 0.0 ? h + way * NoL / max(abs(side), 1e-3) - 0.25 * b.depth : b.depth;
        float lit = scale > 0.0 ? smoothstep(-0.35, 0.35, over * scale) : 1.0;
        r.flat += e * NoL;
        r.bent += e * (saturate(dot(M, L)) * lit);
    }
    uint cluster = clusterIndex(g, pixel, viewDepth);
    uint count = min(g.clusterCounts[cluster], CLUSTER_MAX_LIGHTS);
    for (uint j = 0; j < count; ++j) {
        GpuLight l = g.lights[g.clusterLights[cluster * CLUSTER_MAX_LIGHTS + j]];
        float3 d = l.position - P;
        float d2 = dot(d, d);
        float3 L = d * rsqrt(max(d2, 1e-8));
        float NoL = dot(N, L);
        float e = distanceAttenuation(d2, l.range);
        if (l.type == LIGHT_SPOT) e *= spotAttenuation(l, L);
        if (e <= 0.0 || NoL <= 0.0) continue;
        if (l.shadow >= 0) e *= localLightShadow(g, l, P, N, L);
        r.flat += l.color * (e * NoL * INV_PI);
        r.bent += l.color * (e * saturate(dot(M, L)) * INV_PI);
    }
    return r;
}

[shader("fragment")]
float4 psTrack(TrackVaryings i) : SV_Target0 {
    SceneGlobals* g = gPush.globals;
    float depth = loadTexture2D(gPush.depth, int2(i.position.xy)).r;
    if (depth <= 0.0) discard;
    float3 P = worldAt(g, i.position.xy, depth);
    TrackPiece piece = gPush.pieces[i.piece];
    TrackPoint a = gPush.points[piece.from];
    TrackPoint c = gPush.points[piece.to];

    // Between the planes through both ends: neighbors share theirs, so no pixel is in two.
    float3 ta = cross(a.normal, a.across);
    float3 tc = cross(c.normal, c.across);
    float3 way = c.position - a.position;
    if (dot(ta, way) < 0.0) ta = -ta;
    if (dot(tc, way) < 0.0) tc = -tc;
    float da = dot(P - a.position, normalize(ta));
    float dc = dot(c.position - P, normalize(tc));
    if (da < 0.0 || dc <= 0.0) discard;
    float s = da / max(da + dc, 1e-5);

    float3 across = lerp(a.across, c.across, s);
    float halfWidth = max(length(across), 1e-3);
    float3 X = across / halfWidth;
    float3 N = normalize(lerp(a.normal, c.normal, s));
    float3 rel = P - lerp(a.position, c.position, s);
    float x = dot(rel, X) / halfWidth;
    float z = dot(rel, N);
    if (abs(x) >= BERM || abs(z) >= gPush.reach) discard;
    float y = lerp(a.along, c.along, s);
    float strength = lerp(piece.fadeFrom, piece.fadeTo, s) * (1.0 - smoothstep(0.6, 1.0, abs(z) / gPush.reach));
    if (strength < 0.004) discard;

    float3 V = viewDirection(g, P);
    float viewDepth = max(viewDepthOf(g, P), 1e-3);
    float pixel = viewDepth * 2.0 / (g.proj[1][1] * g.viewport.y) / max(dot(V, N), 0.1); // meters it covers
    float fine = 1.0 - smoothstep(0.012, 0.04, pixel); // the pattern is still to be seen
    float rough = 1.0 - smoothstep(0.35, 1.2, pixel / halfWidth);

    float deep = lerp(a.depth, c.depth, s) * strength;
    float tread = lerp(a.tread, c.tread, s);
    Band b;
    b.halfWidth = halfWidth;
    b.depth = deep;
    b.tread = min(0.35 * deep, 0.012) * tread * fine;

    // -- The eye's ray down into the rut.
    float3 Y = cross(N, X);
    if (dot(Y, way) < 0.0) Y = -Y;
    float h = 0.0;
    float groove = deep * (1.0 - smoothstep(0.7, 1.0, viewDepth / max(gPush.grooveDistance, 1e-3)));
    if (groove > 0.004) {
        float slope = max(dot(V, N), 0.15);
        float2 run = -float2(dot(V, X) / halfWidth, dot(V, Y)) * (groove / slope); // to the depth of the floor
        const uint STEPS = 10;
        float2 at = float2(x, y);
        float2 before = at;
        float last = 0.0;
        float u = 0.0;
        for (uint k = 1; k <= STEPS; ++k) {
            u = float(k) / float(STEPS);
            at = float2(x, y) + run * u;
            float below = ground(b, at.x, at.y) + groove * u; // above 0: the ray is in the ground
            if (below >= 0.0) {
                if (last < 0.0) at = lerp(before, at, last / (last - below));
                break;
            }
            before = at;
            last = below;
        }
        x = clamp(at.x, -BERM, BERM);
        y = at.y;
    }

    // -- What is there.
    float inside = 1.0 - smoothstep(0.82, 1.0, abs(x));
    float3 M = N;
    float open = 1.0;
    if (deep > 1e-4) {
        h = ground(b, x, y);
        float e = max(0.02, 0.35 * pixel / halfWidth);
        float dx = (ground(b, x + e, y) - ground(b, x - e, y)) / (2.0 * e * halfWidth);
        float dy = b.tread > 1e-5 ? (ground(b, x, y + 0.004) - ground(b, x, y - 0.004)) / 0.008 : 0.0;
        M = normalize(N - (X * dx + Y * dy) * rough);
        // The sky a point down there sees: the walls hide the rest.
        open = 1.0 - 0.55 * saturate(-h / max(halfWidth, 1e-3) * 1.8);
    }
    float streaks = 1.0 + 0.35 * windNoise(float2(x * 7.0, y * 0.6)) + 0.2 * windNoise(float2(x * 3.0, y * 9.0)) * fine;
    float pattern = lerp(1.0, lerp(0.35, 1.25, bars(x, y)), tread * fine);
    float darken = saturate(lerp(a.darken, c.darken, s) * strength * inside * streaks);
    float cover = saturate(lerp(a.cover, c.cover, s) * strength * inside * streaks * pattern);

    Relight light = relight(g, P, N, M, i.position.xy, viewDepth, b, x, h, X, open);
    float ratio = deep > 1e-4 ? luminance(light.bent) / max(luminance(light.flat), 1e-9) : 1.0;
    float keep = clamp(ratio, 0.05, 3.0) * (1.0 - darken) * (1.0 - cover);
    float3 color = lerp(a.color, c.color, c.cover / max(a.cover + c.cover, 1e-4));
    float4 fog = fogAtPoint(g, P, i.position.xy, viewDepth);
    // Alpha below 0 brightens: the image holds floats.
    return float4(light.bent * color * (cover * fog.a) + fog.rgb * (1.0 - keep), 1.0 - keep);
}
