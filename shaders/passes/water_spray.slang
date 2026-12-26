// Drops and mist thrown up by splashes (iroha::WaterSpray).
//
// A burst holds how its drops start: where, which way, how unevenly. Drop i of a burst is a
// function of (burst seed, i) and the time since: with linear drag k toward the velocity
// u = wind + g / k that it would settle at,
//     v(t) = u + (v0 - u) e^(-k t),   x(t) = x0 + u t + (v0 - u) (1 - e^(-k t)) / k.
// Large drops hardly feel the air; mist is stopped by it at once and drifts. Each is a quad
// facing the camera, drops stretched along their way across the screen, blended over the
// scene (premultiplied alpha) and tested against its depth.

import iroha.common;
import iroha.scene;
import iroha.cloud_shadows;
import iroha.lighting;
import iroha.fog;

struct SprayBurst {
    float3 origin;
    float age;
    float3 velocity;  // what every drop has (m/s)
    float radius;     // they start on a ring this large (m)
    float3 across;    // and along this line, both ways
    float outward;    // speed away from the center
    float3 wind;
    float up;         // speed upward, at most
    float2 heading;   // middle of the arc of the ring they start on (world x, z)
    float arc;        // half its angle
    float jitter;     // random speed
    float duration;   // they start over this time (s)
    float size;       // radius of a large drop (m)
    float life;
    float floor;      // height they end at
    uint seed;
    uint count;
    float mistShare;
    float gravity;
};

struct SprayPush {
    SceneGlobals* globals;
    SprayBurst* bursts;
    uint burst;
    float streak;
    float mist;
    uint pad;
};

[[vk::push_constant]] ConstantBuffer<SprayPush> gPush;

struct SprayVaryings {
    float4 position : SV_Position;
    float2 corner : TEXCOORD0;
    nointerpolation float4 center : TEXCOORD1; // world position, alpha
    nointerpolation float mist : TEXCOORD2;    // 0 = drop, else a random number > 0
};

static const float2 CORNERS[6] = {
    float2(-1.0, -1.0), float2(1.0, -1.0), float2(1.0, 1.0),
    float2(-1.0, -1.0), float2(1.0, 1.0), float2(-1.0, 1.0),
};

float next(inout uint s) {
    s = s * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return float((w >> 22u) ^ w) * (1.0 / 4294967296.0);
}

[shader("vertex")]
SprayVaryings vsSpray(uint vertexId: SV_VertexID, uint instanceId: SV_InstanceID) {
    SceneGlobals* g = gPush.globals;
    SprayBurst b = gPush.bursts[gPush.burst];
    SprayVaryings o;
    o.position = float4(0.0, 0.0, 0.0, 1.0); // degenerate: nothing drawn
    o.corner = CORNERS[vertexId];
    o.center = float4(0.0);
    o.mist = 0.0;

    uint s = (b.seed * 1664525u + instanceId) * 26699u + 911u;
    next(s);
    float t = b.age - next(s) * b.duration;
    bool mist = next(s) < b.mistShare;

    // -- How it starts.
    float angle = atan2(b.heading.y, b.heading.x) + b.arc * (2.0 * next(s) - 1.0);
    float3 out = float3(cos(angle), 0.0, sin(angle));
    float power = next(s);
    float3 random = 2.0 * float3(next(s), next(s), next(s)) - 1.0;
    float side = 2.0 * next(s) - 1.0;
    // Jets: the drops of a crown rise in fingers, some much higher than others.
    float finger = 0.55 + 0.45 * sin(angle * 5.0 + float(b.seed % 64u)) * sin(angle * 3.0 + 1.7 * float(b.seed % 64u));
    float3 x0 = b.origin + out * b.radius * (0.75 + 0.35 * next(s)) + b.across * side;
    float3 v0 = b.velocity * (0.5 + 0.8 * next(s)) + out * b.outward * (0.4 + 0.9 * power) +
                float3(0.0, b.up * (0.15 + 0.85 * power * power) * lerp(1.0, finger, 0.6), 0.0) + random * b.jitter;
    float grain = next(s);
    float size = b.size * (0.25 + 0.75 * grain * grain);
    float k = mist ? 3.5 : 0.35;
    float life = mist ? min(0.5 + 0.8 * grain, b.life) : b.life;
    if (mist) v0 *= 0.8;
    if (t <= 0.0 || t >= life) return o;

    // -- Where it is now.
    float3 fall = float3(0.0, -b.gravity * (mist ? 0.25 : 1.0), 0.0);
    float3 settled = b.wind + fall / k;
    float decay = exp(-k * t);
    float3 p = x0 + settled * t + (v0 - settled) * ((1.0 - decay) / k);
    float3 v = settled + (v0 - settled) * decay;
    if (!mist && p.y < b.floor) return o;

    float alpha = 0.85;
    float radius = size;
    if (mist) {
        // A puff: it grows as it thins.
        float puff = (0.25 * b.radius + 0.02 + 0.12 * length(b.across)) * (0.5 + 0.5 * grain);
        radius = puff * (0.5 + 1.8 * sqrt(t / life));
        alpha = 0.13 * gPush.mist * smoothstep(0.0, 0.05, t) * (1.0 - t / life);
        p.y = max(p.y, b.floor + 0.3 * radius);
        if (alpha <= 0.0) return o;
    }

    // -- A quad around it, facing the camera.
    float3 viewPos = mul(g.view, float4(p, 1.0)).xyz;
    float depth = -viewPos.z;
    bool ortho = (g.flags & SCENE_ORTHOGRAPHIC) != 0;
    if (depth <= 0.02) return o;
    float3 right = g.view[0].xyz;
    float3 up = g.view[1].xyz;
    float scale = g.proj[1][1] * g.viewport.y * 0.5;
    float pixel = ortho ? 1.0 / scale : depth / scale; // meters
    float along = radius;
    if (!mist) {
        float2 flight = float2(dot(v, right), dot(v, up)) * gPush.streak * 0.5;
        float reach = length(flight);
        if (reach > 1e-5) {
            float2 d = flight / reach;
            float3 r = right * d.x + up * d.y;
            up = up * d.x - right * d.y;
            right = r;
        }
        // Water smeared over a longer streak covers less of it, and so does a drop thinner than
        // a pixel (drawn a pixel wide).
        float wide = max(radius, 0.6 * pixel);
        along = wide + reach;
        alpha *= (radius / wide) * lerp(1.0, (radius + 0.3 * reach) / (radius + reach), 0.7);
        radius = wide;
    } else {
        // Not in front of the eye.
        alpha *= smoothstep(0.5, 2.0, depth / radius);
    }
    float3 world = p + right * o.corner.x * along + up * o.corner.y * radius;
    o.position = mul(g.viewProj, float4(world, 1.0));
    o.center = float4(p, alpha);
    o.mist = mist ? 0.01 + grain : 0.0;
    return o;
}

/// Light scattered toward the eye by a white drop or puff at `p`, for all of it that arrives.
float3 sprayLight(SceneGlobals* g, float3 p, float2 pixel, float viewDepth, float forward) {
    float3 toEye = towardCamera(g, p);
    float3 light = g.ambientMode == AMBIENT_ENVIRONMENT
                       ? 0.5 * (ambientIrradiance(g, p, float3(0.0, 1.0, 0.0)) + ambientIrradiance(g, p, toEye))
                       : 0.65 * g.ambientSky.rgb + 0.35 * g.ambientGround.rgb;
    light *= 0.9;
    for (uint i = 0; i < g.directionalCount; ++i) {
        GpuLight l = g.lights[i];
        float shadow = int(i) == g.sunShadowLight ? sunShadowVolume(g, p, viewDepth) : 1.0;
        shadow *= cloudShadow(g, i, p);
        light += l.color * (shadow * (0.12 + forward * henyeyGreenstein(dot(l.direction, toEye), 0.6)));
    }
    uint cluster = clusterIndex(g, pixel, viewDepth);
    uint count = min(g.clusterCounts[cluster], CLUSTER_MAX_LIGHTS);
    for (uint j = 0; j < count; ++j) {
        GpuLight l = g.lights[g.clusterLights[cluster * CLUSTER_MAX_LIGHTS + j]];
        float3 d = l.position - p;
        float d2 = dot(d, d);
        float3 L = d * rsqrt(max(d2, 1e-8));
        float reach = distanceAttenuation(d2, l.range);
        if (l.type == LIGHT_SPOT) reach *= spotAttenuation(l, L);
        if (reach <= 0.0) continue;
        float shadow = l.shadow >= 0 ? localLightShadowVolume(g, l, p) : 1.0;
        light += l.color * (reach * shadow * (0.12 + forward * henyeyGreenstein(dot(-L, toEye), 0.6)));
    }
    return light;
}

[shader("fragment")]
float4 psSpray(SprayVaryings i) : SV_Target0 {
    SceneGlobals* g = gPush.globals;
    float d2 = dot(i.corner, i.corner);
    if (d2 >= 1.0) discard;
    float alpha = i.center.w;
    if (i.mist > 0.0) {
        // Soft and uneven.
        float n = windNoise(i.corner * 1.6 + 40.0 * i.mist);
        alpha *= (1.0 - d2) * (1.0 - d2) * saturate(0.75 + 0.9 * n);
    } else {
        alpha *= saturate(2.2 * (1.0 - d2));
    }
    float viewDepth = max(-mul(g.view, float4(i.center.xyz, 1.0)).z, 1e-3);
    float3 light = sprayLight(g, i.center.xyz, i.position.xy, viewDepth, 0.35);
    // A drop is a lens: bright where it bends the sky toward the eye, darker around.
    if (i.mist <= 0.0) light *= 0.65 + 0.7 * saturate(0.5 + 0.5 * i.corner.y) * (1.0 - d2);
    float4 fog = fogAtPoint(g, i.center.xyz, i.position.xy, viewDepth);
    return float4((light * fog.a + fog.rgb) * alpha, alpha);
}
