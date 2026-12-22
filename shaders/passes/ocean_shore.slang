// The ocean at the coast (Ocean::setSeabed): waves that travel to the shore, turn toward
// it, steepen, break and run up the beach.
//
// Their phase follows the travel time to the shore at the speed sqrt(g x depth), which the
// CPU solved over the seabed: crests are lines of equal travel time, so they bend around
// headlands and arrive nearly parallel to any beach, and bunch up as the water shallows.
// They take over where the FFT cascades fade out (oceanShoreFade in iroha/scene.slang).
//
// The result is one more cascade for the scene, in a window that follows the camera. Its
// texels are addressed modulo the window's size, so they keep their place in the world (and
// their foam) while it moves.
//
// Entry points (ShorePush):
//   csShore        displacement (dx, dy, dz) and foam, which builds up where waves break,
//                  at the edge of the uprush and against rocks, and fades over time
//   csShoreDerive  (dh/dx, dh/dz, dDx/dx, dDz/dz) by central differences

import iroha.common;
import iroha.bindless;

public struct ShoreParams {
    float4 region;       // seabed: uv = (xz - region.xy) * region.zw
    int2 base;           // world texel at the window's low corner
    int2 previousBase;   // last frame's
    float2 wind;         // unit direction the wind blows toward (x, z)
    float2 center;       // seabed's center (x, z)
    float2 lean;         // direction the crests lean with offshore: the wind's, following it slowly
    float texel;         // m
    uint size;           // N, a power of 2
    uint historyValid;   // 0 = the foam starts over
    float phase;         // waves that reached the shore so far, modulo 1024
    float frequency;     // waves per second
    float height;        // m, crest to trough, offshore
    float wavelength;    // m, offshore
    float depth;         // m: the waves take over from the FFT's below this
    float runup;
    float variation;
    float leeExposure;   // share of the wave height on shores the wind blows away from
    float foam;
    float foamDecay;     // 1/s
    float dt;
    uint waves;          // sampled RGBA32F: travel time (s), distance (m), shore slope, depth (m)
    uint surface;        // sampled RGBA32F, as GpuOcean.shoreField
    uint displacement;   // storage
    uint derivatives;    // storage
    uint seaDisplacement; // sampled: the FFT's first cascade
    float seaPatch;      // its tile size (m)
    float seaHeight;     // significant height of the FFT's waves (m)
};

struct ShorePush {
    ShoreParams* params;
};

[[vk::push_constant]] ConstantBuffer<ShorePush> gPush;

static const uint kPhaseWrap = 1024;

float hash21(int2 p) {
    uint h = uint(p.x) * 0x8da6b343u ^ uint(p.y) * 0xd8163841u;
    h ^= h >> 15;
    h *= 0x2c1b3c6du;
    h ^= h >> 12;
    h *= 0x297a2d39u;
    h ^= h >> 15;
    return float(h >> 8) / 16777216.0;
}

/// Smooth value noise, 0..1.
float noise(float2 p) {
    float2 f = floor(p);
    float2 t = p - f;
    t = t * t * (3.0 - 2.0 * t);
    int2 i = int2(f);
    return lerp(lerp(hash21(i), hash21(i + int2(1, 0)), t.x), lerp(hash21(i + int2(0, 1)), hash21(i + int2(1, 1)), t.x), t.y);
}

/// Quadratic B-spline filtering of the wave field, so crests stay smooth between the
/// seabed's samples: four bilinear taps.
float4 smoothField(uint texture, float2 uv, float2 size) {
    float2 q = uv * size;
    float2 f = fract(q);
    float2 c = (f * (f - 1.0) + 0.5) / size;
    float2 w0 = uv - c;
    float2 w1 = uv + c;
    return 0.25 * (sampleTexture2DLevel(texture, SAMPLER_LINEAR_CLAMP, float2(w0.x, w0.y), 0.0) +
                   sampleTexture2DLevel(texture, SAMPLER_LINEAR_CLAMP, float2(w0.x, w1.y), 0.0) +
                   sampleTexture2DLevel(texture, SAMPLER_LINEAR_CLAMP, float2(w1.x, w1.y), 0.0) +
                   sampleTexture2DLevel(texture, SAMPLER_LINEAR_CLAMP, float2(w1.x, w0.y), 0.0));
}

/// Height of wave number `i` relative to the mean: sets of higher and lower waves, and
/// along each crest, higher and lower stretches.
float waveAmplitude(ShoreParams p, int i, float2 xz, float along) {
    int n = i & int(kPhaseWrap - 1);
    float single = hash21(int2(n, 17));
    float2 offset = float2(hash21(int2(n, 5)), hash21(int2(n, 11))) * 512.0;
    float stretch = noise(xz / along + offset);
    return max(1.0 + p.variation * (0.6 * (single - 0.5) + 1.3 * (stretch - 0.5)), 0.05);
}

/// World xz of a texel of the window, and whether last frame's window held it.
float2 texelPosition(ShoreParams p, uint2 id, out bool kept) {
    int mask = int(p.size) - 1;
    int2 cell = p.base + ((int2(id) - p.base) & int2(mask));
    int2 before = cell - p.previousBase;
    kept = p.historyValid != 0 && all(before >= 0) && all(before < int2(int(p.size)));
    return (float2(cell) + 0.5) * p.texel;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csShore(uint3 id: SV_DispatchThreadID) {
    ShoreParams p = *gPush.params;
    if (any(id.xy >= uint2(p.size))) return;
    bool kept;
    float2 xz = texelPosition(p, id.xy, kept);
    float foam = kept ? loadImage2D(p.displacement, id.xy).w * exp(-p.foamDecay * p.dt) : 0.0;

    float2 uv = (xz - p.region.xy) * p.region.zw;
    float2 size = float2(textureSize2D(p.waves));
    float4 field = smoothField(p.waves, uv, size);
    float time = field.x;
    float dist = field.y;
    float slope = field.z;
    float depth = sampleTexture2DLevel(p.waves, SAMPLER_LINEAR_CLAMP, uv, 0.0).w;
    // Steep shores turn waves back: those that travel to one lose their crest just before it,
    // and none runs up it (shore::kReflectStart, kReflectFull).
    float reflecting = smoothstep(0.35, 1.2, slope) * exp(-max(time, 0.0) / 1.5);
    // The steepness right here, small rocks included: 0..1, fading out over 8 m.
    float steepHere = max(sampleTexture2DLevel(p.surface, SAMPLER_LINEAR_CLAMP, uv, 0.0).y, 0.0) / 0.6;

    // Where the waves show: over the shallows, fading out toward the seabed's edges.
    float2 edge = min(uv, 1.0 - uv);
    float weight = (1.0 - smoothstep(0.3 * p.depth, p.depth, depth)) * smoothstep(0.0, 0.08, min(edge.x, edge.y)) *
                   (1.0 - smoothstep(60.0, 120.0, time));
    float3 offset = float3(0.0);
    float source = 0.0;
    float highest = 2.0 * p.runup * p.height; // the run-up never climbs higher
    if (weight > 0.0 && depth > -(highest + 2.0)) {
        // Toward the shore: down the travel time. Shorter than 1 where two shores compete.
        float2 stride = 1.5 / size;
        float2 gradient = float2(smoothField(p.waves, uv + float2(stride.x, 0.0), size).x -
                                     smoothField(p.waves, uv - float2(stride.x, 0.0), size).x,
                                 smoothField(p.waves, uv + float2(0.0, stride.y), size).x -
                                     smoothField(p.waves, uv - float2(0.0, stride.y), size).x);
        gradient *= p.region.zw / (2.0 * stride); // s/m
        float speed = sqrt(9.81 * clamp(depth, 0.25, 20.0));
        float2 toward = -gradient * speed;
        toward /= max(length(toward), 1.0);

        // The phase, in waves: integers are crests. Offshore, crests also lean with the
        // wind; near the shore the travel time wins (refraction).
        float along = 1.3 * 4.4 / max(p.frequency, 0.02); // m: the length of a crest's stretches
        float offshoreSpeed = p.wavelength * p.frequency;
        float lean = 0.6 * dot(xz - p.center, p.lean) / max(offshoreSpeed, 1.0);
        float x = p.phase + p.frequency * (max(time, 0.0) - lean) +
                  0.7 * p.variation * (noise(xz / along + 91.7) + 0.35 * noise(xz * 3.1 / along + 7.3));
        int i = int(floor(x));
        float f = x - float(i);

        float exposure = lerp(p.leeExposure, 1.0, smoothstep(-0.5, 0.6, dot(toward, p.wind)));
        float a0 = waveAmplitude(p, i, xz, along);
        float a1 = waveAmplitude(p, i + 1, xz, along);
        float amplitude = lerp(a0, a1, smoothstep(0.3, 0.7, f));

        // Shoaling (Green's law), and the height at which waves break: 0.78 x depth.
        float water = max(depth, 0.0);
        float unbroken = p.height * exposure * amplitude * clamp(pow(p.depth / max(water, 0.05), 0.25), 1.0, 1.6);
        float limit = 0.78 * water;
        float ratio = unbroken / max(limit, 1e-3);
        float r2 = ratio * ratio;
        float height = unbroken / pow(1.0 + r2 * r2, 0.25);
        float steep = saturate(ratio);

        // Round offshore; narrow crests with a steep front between flat troughs at the shore.
        float sharp = lerp(1.0, 5.0, steep * steep);
        float th = TWO_PI * f;
        float skew = 0.75 * steep;
        float c = 0.5 + 0.5 * cos(th - skew * (1.0 - cos(th)));
        float profile = pow(max(c, 1e-5), sharp);
        float mean = 1.0 / sqrt(PI * (sharp + 0.25));
        float beach = 1.0 - reflecting;
        float standing = 1.0 - 0.5 * reflecting;
        offset.y = height * (profile - mean) * weight * standing;
        // Crests lean forward as they are about to break.
        offset.xz = toward * (height * steep * 0.8 * profile * weight * beach);

        // Swash: every wave runs up the beach (Hunt: slope x sqrt(height x wavelength)), fast
        // up and slowly back. Above the waterline the water is a sheet over the ground, whose
        // edge climbs as the level rises; below it, the level fades into the waves.
        float surf = slope * sqrt(p.wavelength / max(p.height, 0.01));
        float reach = min(p.runup * p.height * exposure * a0 * clamp(surf, 0.25, 1.1), highest);
        float back = (f - 0.35) / 0.65;
        float level = reach * (f < 0.35 ? sin(0.5 * PI * f / 0.35) : 1.0 - back * back);
        const float sheet = 0.5;
        float swash = depth > 0.0 ? sheet * level * (1.0 - smoothstep(0.0, 1.0, depth / (1.5 * reach + 0.05)))
                                  : min((1.0 - sheet) * -depth + sheet * level, reach);
        offset.y += swash * weight * beach;

        // Foam: on breaking crests, left behind by them, and at the advancing edge.
        float grain = noise(xz * 1.7 + float2(float(i & 63) * 3.7, 0.0));
        float breaking = smoothstep(0.7, 1.15, ratio) * smoothstep(0.45, 0.85, profile) * step(0.0, depth);
        float thickness = offset.y + depth;
        float front = f < 0.4 ? 1.0 - smoothstep(0.02, 0.05 + 0.35 * reach, abs(thickness)) : 0.0;
        source = max(breaking * (0.3 + 0.7 * grain), 0.8 * front * step(-0.5 * reach - 0.05, thickness)) *
                 weight * beach * smoothstep(0.02, 0.15, p.height * exposure);
    }

    // Rocks and cliffs: foam where the water rises against them.
    if (steepHere > 0.02 && depth > -1.0) {
        float sea = sampleTexture2DLevel(p.seaDisplacement, SAMPLER_LINEAR_REPEAT, xz / p.seaPatch, 0.0).y;
        float rise = sea * smoothstep(0.0, p.depth, depth) + offset.y;
        float patches = noise(xz * 0.45 + 3.7) * noise(xz * 1.3 + 41.0) * 2.5; // splashes, not a ring
        float hit = smoothstep(0.05, 0.3, rise / max(p.seaHeight, 0.05)) * smoothstep(0.1, 0.6, p.seaHeight);
        source = max(source, steepHere * hit * exp(-max(dist, 0.0) / 0.8) * patches);
    }
    foam = max(foam, saturate(source * p.foam));
    storeImage2D(p.displacement, id.xy, float4(offset, saturate(foam)));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csShoreDerive(uint3 id: SV_DispatchThreadID) {
    ShoreParams p = *gPush.params;
    if (any(id.xy >= uint2(p.size))) return;
    uint mask = p.size - 1;
    float3 l = loadImage2D(p.displacement, uint2((id.x + mask) & mask, id.y)).xyz;
    float3 r = loadImage2D(p.displacement, uint2((id.x + 1) & mask, id.y)).xyz;
    float3 d = loadImage2D(p.displacement, uint2(id.x, (id.y + mask) & mask)).xyz;
    float3 u = loadImage2D(p.displacement, uint2(id.x, (id.y + 1) & mask)).xyz;
    float inverse = 0.5 / p.texel;
    storeImage2D(p.derivatives, id.xy,
                 float4((r.y - l.y) * inverse, (u.y - d.y) * inverse, (r.x - l.x) * inverse, (u.z - d.z) * inverse));
}
