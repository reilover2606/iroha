// Smoke, dust, powder, spray, stones and sparks thrown up by wheels (iroha::GroundEffects).
//
// As in water_spray.slang, a burst holds how its puffs start, and puff i is a function of (burst seed, i)
// and the time since: linear drag k toward the velocity u it would settle at. Puffs grow as they thin and
// fade where they touch the scene. The depth is read, not tested, for that.

import iroha.common;
import iroha.bindless;
import iroha.scene;
import iroha.lighting;
import iroha.fog;
import iroha.screen_trace;
import iroha.airborne;

struct PuffBurst {
    float3 origin;
    float age;
    float3 path;      // the source came along this while it threw them, up to origin
    float duration;
    float3 velocity;
    float spread;
    float3 color;
    float opacity;
    float3 wind;
    float life;
    float radius;
    float floor;
    uint seed;
    uint kind;        // PuffKind
};

static const uint SMOKE = 0;
static const uint DUST = 1;
static const uint POWDER = 2;
static const uint SPRAY = 3;
static const uint STONES = 4;
static const uint SPARKS = 5;

struct PuffPush {
    SceneGlobals* globals;
    PuffBurst* bursts;
    uint* list;       // burst << 16 | puff, farthest first
    uint depth;
    uint pad;
};

[[vk::push_constant]] ConstantBuffer<PuffPush> gPush;

struct PuffVaryings {
    float4 position : SV_Position;
    float2 corner : TEXCOORD0;
    nointerpolation float4 center : TEXCOORD1; // world position, alpha
    nointerpolation float4 shape : TEXCOORD2;  // radius, random, age 0 to 1, turn
    nointerpolation uint burst : TEXCOORD3;
};

static const float2 CORNERS[6] = {
    float2(-1.0, -1.0), float2(1.0, -1.0), float2(1.0, 1.0),
    float2(-1.0, -1.0), float2(1.0, 1.0), float2(-1.0, 1.0),
};

[shader("vertex")]
PuffVaryings vsPuff(uint vertexId: SV_VertexID, uint instanceId: SV_InstanceID) {
    SceneGlobals* g = gPush.globals;
    uint entry = gPush.list[instanceId];
    uint burst = entry >> 16;
    PuffBurst b = gPush.bursts[burst];
    PuffVaryings o;
    o.position = float4(0.0, 0.0, 0.0, 1.0); // degenerate: nothing drawn
    o.corner = CORNERS[vertexId];
    o.center = float4(0.0);
    o.shape = float4(0.0);
    o.burst = burst;

    uint s = (b.seed * 1664525u + (entry & 0xFFFFu)) * 26699u + 911u;
    next(s);
    float start = next(s);
    float t = b.age - start * b.duration;
    float grain = next(s);
    bool solid = b.kind >= STONES;
    float life = b.life * (0.6 + 0.4 * next(s));
    if (t < 0.0 || t >= life) return o;

    float3 random = 2.0 * float3(next(s), next(s), next(s)) - 1.0;
    float3 x0 = b.origin - b.path * (1.0 - start) + float3(random.x, 0.3 * abs(random.y), random.z) * (solid ? 0.08 : 0.6 * b.radius);
    float3 jitter = 2.0 * float3(next(s), next(s), next(s)) - 1.0;
    float3 v0 = b.velocity * (0.4 + 0.9 * next(s)) + jitter * b.spread;
    if (solid) v0.y = abs(v0.y);

    float k = 2.2;        // drag
    float sinks = 0.0;    // m/s it settles at, downward
    float grows = 5.0;
    float carried = 1.0;  // by the wind
    switch (b.kind) {
        case SMOKE: k = 2.4; sinks = -0.55; grows = 5.5; break;
        case DUST: k = 2.0; sinks = 0.05; grows = 5.0; break;
        case POWDER: k = 2.2; sinks = 0.9; grows = 2.8; break;
        case SPRAY: k = 3.0; sinks = 1.0; grows = 3.0; break;
        case STONES: k = 0.15; sinks = 9.81 / k; carried = 0.1; break;
        default: k = 1.2; sinks = 7.0 / k; carried = 0.1; break;
    }
    float3 settled = b.wind * carried - float3(0.0, sinks, 0.0);
    float decay = exp(-k * t);
    float3 p = x0 + settled * t + (v0 - settled) * ((1.0 - decay) / k);
    float3 v = settled + (v0 - settled) * decay;
    float a = t / life;
    float radius;
    float alpha = b.opacity;
    if (solid) {
        if (p.y < b.floor) return o;
        radius = b.radius * (0.3 + 0.7 * grain * grain);
        alpha = b.kind == SPARKS ? 1.0 - a * a : saturate(4.0 * (1.0 - a));
    } else {
        radius = b.radius * (0.7 + 0.6 * grain) * (1.0 + (grows - 1.0) * sqrt(a));
        alpha *= smoothstep(0.0, 0.06, a) * (1.0 - a) * (1.0 - a);
        p.y = max(p.y, b.floor + 0.35 * radius);
    }

    float3 viewPos = mul(g.view, float4(p, 1.0)).xyz;
    float depth = -viewPos.z;
    if (depth <= 0.05) return o;
    float3 right = g.view[0].xyz;
    float3 up = g.view[1].xyz;
    float scale = g.proj[1][1] * g.viewport.y * 0.5;
    float pixel = (g.flags & SCENE_ORTHOGRAPHIC) != 0 ? 1.0 / scale : depth / scale; // meters
    float along = radius;
    if (solid) {
        // Smeared along its flight; thinner than a pixel, it covers less of one.
        float2 flight = float2(dot(v, right), dot(v, up)) * (b.kind == SPARKS ? 0.012 : 0.004);
        float reach = length(flight);
        if (reach > 1e-5) {
            float2 d = flight / reach;
            float3 r = right * d.x + up * d.y;
            up = up * d.x - right * d.y;
            right = r;
        }
        float wide = max(radius, 0.6 * pixel);
        along = wide + reach;
        alpha *= radius / wide;
        radius = wide;
    } else {
        alpha *= smoothstep(0.4, 1.8, depth / radius); // not in front of the eye
    }
    if (alpha < 0.003) return o;
    float3 world = p + right * o.corner.x * along + up * o.corner.y * radius;
    o.position = mul(g.viewProj, float4(world, 1.0));
    o.center = float4(p, alpha);
    o.shape = float4(radius, grain, a, 6.2831853 * next(s) + (next(s) - 0.5) * t);
    return o;
}

[shader("fragment")]
float4 psPuff(PuffVaryings i) : SV_Target0 {
    SceneGlobals* g = gPush.globals;
    float d2 = dot(i.corner, i.corner);
    if (d2 >= 1.0) discard;
    PuffBurst b = gPush.bursts[i.burst];
    float viewDepth = max(viewDepthOf(g, i.center.xyz), 1e-3);
    float scene = loadTexture2D(gPush.depth, int2(i.position.xy)).r;
    float behind = 1e6; // meters from the puff's middle to what is behind it
    if (scene > 0.0) behind = viewDepthOf(g, worldAt(g, i.position.xy, scene)) - viewDepth;
    float alpha = i.center.w;
    bool solid = b.kind >= STONES;
    if (solid) {
        if (behind < 0.0) discard;
        alpha *= saturate(3.0 * (1.0 - d2));
    } else {
        // A ball of smoke: thick in the middle, torn at the edge, soft where it meets something.
        float deep = sqrt(1.0 - d2) * i.shape.x;
        alpha *= saturate((behind + deep) / max(2.0 * deep, 1e-4));
        float s, c;
        sincos(i.shape.w, s, c);
        float2 at = float2(c * i.corner.x - s * i.corner.y, s * i.corner.x + c * i.corner.y) + 37.0 * i.shape.y;
        float n = windNoise(at * 1.5 + 0.4 * i.shape.z) + 0.5 * windNoise(at * 3.7 + 11.0);
        alpha *= saturate(1.15 * (1.0 - d2) + 0.75 * n * (1.0 - 0.4 * d2)) * (1.0 - d2 * d2);
    }
    if (alpha < 0.002) discard;
    float3 radiance;
    if (b.kind == SPARKS) {
        radiance = b.color * (g.exposure.y * lerp(60.0, 8.0, i.shape.z));
    } else {
        radiance = airborneLight(g, i.center.xyz, i.position.xy, viewDepth, solid ? 0.1 : 0.3) * b.color * (solid ? 0.7 : 1.0);
        // Rounder than flat: brighter on top, darker below.
        radiance *= 0.82 + 0.25 * i.corner.y * (solid ? 0.6 : 1.0);
    }
    float4 fog = fogAtPoint(g, i.center.xyz, i.position.xy, viewDepth);
    return float4((radiance * fog.a + fog.rgb) * alpha, alpha);
}
