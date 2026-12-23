// The look of a stream of water in the air, used by iroha::WaterStream (compute): the
// normals, the clear and white parts and the holes of its surface, as textures over the
// mesh (u around it, v down the stream, from the nozzle to where it lands).
//
// What a point looks like depends on when its water left the nozzle, so every pattern
// flies along with the water and stretches as the stream speeds up.

import iroha.bindless;
import iroha.common;

struct StreamRing {
    float left;      // meters of water that had left the nozzle before the water here
    float distance;  // along the stream from the nozzle (m)
    float radius;    // m (sheets: half the thickness)
    float halfWidth; // m (round streams: the radius)
    float age;       // s in the air
    float speed;     // m/s
    float2 pad;
};

struct StreamPush {
    StreamRing* rings;
    uint ringCount;
    uint sheet;
    uint2 size;      // texels
    float turbulence;
    float aeration;
    uint normal;     // storage: tangent-space normals
    // storage: (transmission, thickness (m), -, 1). A round stream is a strong lens that shows
    // what is far to its sides: as if it were 8 times as thick.
    uint look;
    uint coverage;   // storage: (1, 1, 1, alpha)
    uint pad;
};

[[vk::push_constant]] ConstantBuffer<StreamPush> gPush;

float hash3(int3 p) {
    uint h = uint(p.x) * 0x8da6b343u ^ uint(p.y) * 0xd8163841u ^ uint(p.z) * 0xcb1ab31fu;
    h = (h ^ (h >> 15)) * 0x2c1b3c6du;
    h = (h ^ (h >> 12)) * 0x297a2d39u;
    return float((h ^ (h >> 15)) & 0xFFFFFFu) / 16777215.0;
}

/// Smooth noise, 0..1.
float noise3(float3 p) {
    int3 i = int3(floor(p));
    float3 t = p - floor(p);
    t = t * t * (3.0 - 2.0 * t);
    float r = 0.0;
    for (int k = 0; k < 8; ++k) {
        int3 o = int3(k & 1, (k >> 1) & 1, k >> 2);
        float3 w = lerp(1.0 - t, t, float3(o));
        r += w.x * w.y * w.z * hash3(i + o);
    }
    return r;
}

float fractal(float3 p) { return 0.55 * noise3(p) + 0.3 * noise3(p * 2.1 + 5.3) + 0.15 * noise3(p * 4.3 + 11.9); }

struct Place {
    float3 at;     // in noise space: across or around (m), and down the stream (m of flight at the nozzle's pace)
    StreamRing r;
};

StreamRing ringAt(float v, out float slope) {
    StreamPush pc = gPush;
    float f = clamp(v, 0.0, 1.0) * float(pc.ringCount - 1);
    uint i = min(uint(f), pc.ringCount - 2);
    float t = f - float(i);
    StreamRing a = pc.rings[i], b = pc.rings[i + 1];
    StreamRing r;
    r.left = lerp(a.left, b.left, t);
    r.distance = lerp(a.distance, b.distance, t);
    r.radius = lerp(a.radius, b.radius, t);
    r.halfWidth = lerp(a.halfWidth, b.halfWidth, t);
    r.age = lerp(a.age, b.age, t);
    r.speed = lerp(a.speed, b.speed, t);
    r.pad = float2(0.0);
    // How the radius changes along the stream, smoothed over the neighboring rings.
    StreamRing p = pc.rings[i > 0 ? i - 1 : 0], n = pc.rings[min(i + 2, pc.ringCount - 1)];
    float ds = max(n.distance - p.distance, 1e-4);
    float sa = (b.radius - p.radius) / max(b.distance - p.distance, 1e-4);
    float sb = (n.radius - a.radius) / max(n.distance - a.distance, 1e-4);
    slope = ds > 1e-4 ? lerp(sa, sb, t) : 0.0;
    return r;
}

/// Where a texel is in the patterns: `around` and `down` in meters.
float3 patternPoint(float u, StreamRing r) {
    float angle = u * 2.0 * PI;
    float down = r.left;
    if (gPush.sheet != 0) return float3(cos(angle) * r.halfWidth, sin(angle) >= 0.0 ? 0.03 : 0.0, down);
    return float3(cos(angle), sin(angle), 0.0) * 0.012 + float3(0.0, 0.0, down);
}

/// Height of the fine ripples on the surface (m).
float ripple(float u, float v) {
    float slope;
    StreamRing r = ringAt(v, slope);
    float3 p = patternPoint(u, r);
    float scale = gPush.sheet != 0 ? 14.0 : 90.0;
    float amount = gPush.turbulence * (2.5 + 4.0 * smoothstep(0.0, 0.5, r.age));
    // Threads down the stream more than bumps.
    return amount * ((fractal(p * scale * float3(1.0, 1.0, 0.5)) - 0.5) / scale * 1.4);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csStream(uint3 id: SV_DispatchThreadID) {
    StreamPush pc = gPush;
    if (any(id.xy >= pc.size)) return;
    // The first and last columns and rows sit on the mesh's edges.
    float2 uv = float2(id.xy) / float2(pc.size - 1);
    float slope;
    StreamRing r = ringAt(uv.y, slope);
    float girth = pc.sheet != 0 ? 4.0 * max(r.halfWidth, 1e-3) : 2.0 * PI * max(r.radius, 1e-3);
    float du = 1.0 / float(pc.size.x - 1), dv = 1.0 / float(pc.size.y - 1);
    float total = max(pc.rings[pc.ringCount - 1].distance, 1e-3);
    float hu = (ripple(frac(uv.x + du), uv.y) - ripple(frac(uv.x - du + 1.0), uv.y)) / (2.0 * du * girth);
    float v0 = max(uv.y - dv, 0.0), v1 = min(uv.y + dv, 1.0);
    float hv = (ripple(uv.x, v1) - ripple(uv.x, v0)) / max((v1 - v0) * total, 1e-4);
    float2 s = clamp(float2(hu, hv + slope), float2(-1.5), float2(1.5));
    float3 n = normalize(float3(-s.x, -s.y, 1.0)); // tangent around, bitangent down the stream
    storeImage2D(pc.normal, id.xy, float4(n * 0.5 + 0.5, 1.0));

    // White water: streaks of air, more the longer it falls, gathering at the end.
    float3 p = patternPoint(uv.x, r);
    float scale = pc.sheet != 0 ? 9.0 : 40.0;
    float streaks = fractal(p * scale * float3(1.0, 1.0, 0.3));
    float mixed = saturate(pc.aeration + (1.0 - pc.aeration) * pc.turbulence * smoothstep(0.15, 1.0, r.age) * 0.9);
    float white = mixed <= 0.0 ? 0.0 : smoothstep(1.0 - mixed - 0.18, 1.0 - mixed + 0.22, streaks * 1.25);
    white = saturate(white * (0.55 + 0.45 * mixed) + 0.35 * mixed * mixed);

    // Sheets tear open and fray at the sides as they thin out.
    float alpha = 1.0;
    if (pc.sheet != 0) {
        float torn = pc.turbulence * smoothstep(0.1, 0.9, r.age) * 0.62;
        float hole = fractal(p * 7.0 * float3(1.0, 0.0, 0.22) + 31.0);
        alpha = smoothstep(torn - 0.12, torn + 0.12, hole + 0.12);
        float side = (1.0 - abs(cos(uv.x * 2.0 * PI))) * r.halfWidth;                       // m to the edge
        float ragged = 0.25 * pc.turbulence * r.halfWidth * noise3(float3(p.z * 5.0, sign(p.x), 3.0)) * saturate(r.age * 2.0);
        alpha = min(alpha, smoothstep(ragged - 0.02, ragged + 0.02, side + 0.02));
    }
    if (r.radius <= 1e-4) alpha = 0.0;
    storeImage2D(pc.look, id.xy, float4(1.0 - 0.96 * white, 2.0 * r.radius * (pc.sheet != 0 ? 1.0 : 8.0), 0.0, 1.0));
    storeImage2D(pc.coverage, id.xy, float4(float3(lerp(1.0, 0.92, white)), alpha));
}
