// Clouds (iroha::CloudSettings), used by CloudRenderer:
//
//   csWeather, csShape, csDetail   the tiling noise textures, once
//   csTrace      marches a ray per pixel of a small image (half the screen, and of that one pixel in
//                four by default) through the layers, up to the farthest surface in the pixel
//   csResolve    puts them together with the last frames' into the clouds' image (history)
//   csShadow     the light that gets through to the ground, seen along it (iroha/cloud_shadows.slang)
//   csState      its mean around the camera
//   csMap        the application's weather map, for the CPU
//   csCube       the clouds all around in a small cube map, for the ambient light and reflections
//   psComposite  over the opaque scene and the sky, at full resolution: color, and the motion of
//                the clouds where they cover what is behind them
//
// The light in a cloud: sunlight that gets there straight, dimmed by the cloud on the way (a few
// samples toward the sun), then scattered several times. Many scatterings spread the light and let
// it get deeper, which a few octaves of the same formula imitate, each fainter, dimmed less and
// scattered more evenly (Wrenninge et al. 2013, "Oz: the great and volumetric"). The sky and the
// ground add light from above and below.

import iroha.common;
import iroha.bindless;
import iroha.scene;
import iroha.lighting;
import iroha.fog;
import iroha.clouds;
import iroha.cloud_density;
import iroha.cloud_shadows;
import iroha.tonemap;

struct CloudPush {
    SceneGlobals* globals;
    uint depth;      // sampled: the scene's depth
    uint color;      // storage (trace) or sampled (resolve): the traced image
    uint place;
    uint target;     // storage: the noise written
    uint size;       // its side
    uint pad;
    GpuClouds* clouds; // csCube: the clouds with fewer steps
    uint* readback;    // csState, csMap
};
[[vk::push_constant]] ConstantBuffer<CloudPush> gPush;

// -- Noise ----------------------------------------------------------------------------

uint3 hash3(uint3 v) { // PCG 3D (Jarzynski and Olano 2020)
    v = v * 1664525u + 1013904223u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v ^= v >> 16u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    return v;
}

float3 random3(int3 cell, int3 period, uint seed) {
    int3 w = ((cell % period) + period) % period;
    return float3(hash3(uint3(w) + uint3(seed, seed * 7u, seed * 13u)) >> 8u) * (1.0 / 16777216.0);
}

/// Gradient noise that repeats every `period` cells, about -1..1. `p` in cells.
float perlin(float3 p, int3 period, uint seed) {
    int3 cell = int3(floor(p));
    float3 f = p - float3(cell);
    float3 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float corners[8];
    for (uint i = 0; i < 8; ++i) {
        int3 o = int3(i & 1, (i >> 1) & 1, i >> 2);
        float3 r = random3(cell + o, period, seed) * 2.0 - 1.0;
        corners[i] = dot(r / max(length(r), 1e-3), f - float3(o));
    }
    float4 x = lerp(float4(corners[0], corners[2], corners[4], corners[6]),
                    float4(corners[1], corners[3], corners[5], corners[7]), u.x);
    float2 y = lerp(x.xz, x.yw, u.y);
    return lerp(y.x, y.y, u.z) * 1.6;
}

/// 1 at a cell's point, falling to about 0 between them.
float worley(float3 p, int3 period, uint seed) {
    int3 cell = int3(floor(p));
    float3 f = p - float3(cell);
    float best = 1e9;
    for (int z = -1; z <= 1; ++z)
        for (int y = -1; y <= 1; ++y)
            for (int x = -1; x <= 1; ++x) {
                int3 o = int3(x, y, z);
                float3 d = float3(o) + random3(cell + o, period, seed) - f;
                best = min(best, dot(d, d));
            }
    return saturate(1.0 - sqrt(best));
}

float perlinFbm(float3 uvw, int period, uint octaves, uint seed) {
    float sum = 0.0, a = 0.5, total = 0.0;
    for (uint i = 0; i < octaves; ++i) {
        sum += a * perlin(uvw * float(period), period, seed + i);
        total += a;
        a *= 0.5;
        period *= 2;
    }
    return sum / total;
}

float worleyFbm(float3 uvw, int period, uint seed) {
    return worley(uvw * float(period), period, seed) * 0.625 +
           worley(uvw * float(period * 2), period * 2, seed + 1) * 0.25 +
           worley(uvw * float(period * 4), period * 4, seed + 2) * 0.125;
}

/// A value with this mean and deviation, spread about evenly over 0..1: thresholds are then shares
/// of the area.
float evenly(float v, float mean, float deviation) {
    float x = (v - mean) / deviation;
    return 1.0 / (1.0 + exp(-1.702 * x)); // the normal distribution's integral, within 1 %
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csWeather(uint3 id: SV_DispatchThreadID) {
    if (any(id.xy >= gPush.size)) return;
    float2 uv = (float2(id.xy) + 0.5) / float(gPush.size);
    float3 p = float3(uv, 0.0);
    // Cells: round clouds of all sizes.
    float cells = worley(p * 16.0, 16, 11u) * 0.6 + worley(p * 32.0, 32, 12u) * 0.2 + perlinFbm(p, 8, 4, 13u) * 0.45;
    // Regions.
    float regions = perlinFbm(p, 3, 4, 21u);
    // Streaks along x: a noise much finer across than along, bent by a coarse one.
    float2 bend = float2(perlinFbm(p, 3, 3, 31u), perlinFbm(p, 3, 3, 32u));
    float3 s = float3(uv + bend * 0.09, 0.0);
    float streaks = 0.0;
    float a = 0.5;
    int across = 24;
    for (uint i = 0; i < 4; ++i) {
        streaks += a * (1.0 - abs(perlin(float3(s.x * float(across / 6), s.y * float(across), 0.0), int3(across / 6, across, 1), 33u + i)));
        a *= 0.55;
        across *= 2;
    }
    streaks = streaks * (0.55 + 0.9 * perlinFbm(p, 4, 4, 41u));
    // Ripples.
    float3 r = float3(uv + bend * 0.02, 0.0);
    float ripples = worley(float3(r.x * 48.0, r.y * 48.0, 0.0), 48, 51u) * 0.8 + perlinFbm(p, 5, 3, 52u) * 0.5;
    storeImage2D(gPush.target, id.xy, float4(evenly(cells, 0.379, 0.144), evenly(regions, 0.0, 0.187),
                                             evenly(streaks, 0.42, 0.135), evenly(ripples, 0.377, 0.18)));
}

[shader("compute")]
[numthreads(4, 4, 4)]
void csShape(uint3 id: SV_DispatchThreadID) {
    if (any(id >= gPush.size)) return;
    float3 uvw = (float3(id) + 0.5) / float(gPush.size);
    float billows = worleyFbm(uvw, 4, 61u);
    float soft = perlinFbm(uvw, 4, 4, 64u);
    storeImage3D(gPush.target, id, float4(evenly(billows + 0.25 * soft, 0.483, 0.127), 0.0, 0.0, 0.0));
}

[shader("compute")]
[numthreads(4, 4, 4)]
void csDetail(uint3 id: SV_DispatchThreadID) {
    if (any(id >= gPush.size)) return;
    float3 uvw = (float3(id) + 0.5) / float(gPush.size);
    float round = worleyFbm(uvw, 2, 71u);
    float3 bend = float3(perlinFbm(uvw, 2, 2, 81u), perlinFbm(uvw, 2, 2, 82u), perlinFbm(uvw, 2, 2, 83u));
    float wisps = 1.0 - abs(perlinFbm(uvw + bend * 0.15, 4, 2, 84u)) * 2.5;
    storeImage3D(gPush.target, id, float4(evenly(round, 0.473, 0.123), saturate(wisps), 0.0, 0.0));
}

// -- Tracing --------------------------------------------------------------------------

struct ViewRay {
    float3 origin; // from the camera (0 unless orthographic)
    float3 dir;
    float cosine;  // between the ray and the view's axis
};

ViewRay viewRay(SceneGlobals* g, GpuClouds* c, float2 uv) {
    float2 ndc = uv * 2.0 - 1.0;
    float4 a = mul(c.invViewProjNoJitter, float4(ndc, 1.0, 1.0));
    float4 b = mul(c.invViewProjNoJitter, float4(ndc, 1e-4, 1.0));
    ViewRay r;
    r.dir = normalize(b.xyz / b.w - a.xyz / a.w);
    r.origin = (g.flags & SCENE_ORTHOGRAPHIC) != 0 ? a.xyz / a.w - g.cameraPosition.xyz : float3(0.0);
    r.cosine = max(dot(r.dir, -normalize(g.view[2].xyz)), 1e-3);
    return r;
}

/// Distance along the ray to the farthest surface in the pixel (of the clouds' image).
float pixelEnd(SceneGlobals* g, GpuClouds* c, uint2 pixel, ViewRay ray) {
    int2 first = int2(pixel * c.divisor);
    float d = 1.0;
    for (uint y = 0; y < c.divisor; ++y)
        for (uint x = 0; x < c.divisor; ++x)
            d = min(d, loadTexture2D(gPush.depth, min(first + int2(x, y), int2(c.fullSize) - 1)).r);
    if (d <= 0.0) return c.maxDistance;
    float2 ndc = (float2(pixel) + 0.5) / float2(c.size) * 2.0 - 1.0;
    float4 h = mul(c.invViewProjNoJitter, float4(ndc, d, 1.0));
    return min(dot(h.xyz / h.w - g.cameraPosition.xyz - ray.origin, ray.dir), c.maxDistance);
}

/// Where the ray is lower than `height`: height(t) = y + b t + a t^2.
bool lowerThan(float y, float b, float a, float height, out float2 span) {
    span = float2(0.0);
    float c = y - height;
    float disc = b * b - 4.0 * a * c;
    if (disc <= 0.0) return false;
    float q = -0.5 * (b + (b >= 0.0 ? 1.0 : -1.0) * sqrt(disc));
    float r1 = q / a;
    float r2 = c / (abs(q) > 1e-12 ? q : 1e-12);
    span = float2(min(r1, r2), max(r1, r2));
    return true;
}

/// Sunlight, moonlight and light from above and below, in the cloud.
struct CloudLight {
    uint count;
    float3 to[2];
    float3 color[2];   // pre-exposed illuminance
    float3 above;      // mean radiance of the upper and the lower half
    float3 below;
    float phases[2][4];
};

float cloudPhase(float cosTheta, float g) {
    // Forward, with a little back toward the light.
    return lerp(henyeyGreenstein(cosTheta, g), henyeyGreenstein(cosTheta, -0.35 * g), 0.25);
}

CloudLight cloudLight(SceneGlobals* g, GpuClouds* c, float3 dir) {
    CloudLight l;
    l.count = min(c.lightCount, 2u);
    for (uint k = 0; k < 2; ++k) {
        l.to[k] = c.toLight[k].xyz;
        l.color[k] = c.lightColor[k].rgb;
        float cosTheta = dot(dir, l.to[k]);
        float aniso = c.anisotropy;
        for (uint i = 0; i < 4; ++i) {
            l.phases[k][i] = cloudPhase(cosTheta, aniso);
            aniso *= 0.35;
        }
    }
    float3 up = float3(0.0, 1.0, 0.0);
    if (uint64_t(c.skySH) != 0) {
        // The sky without clouds: how much of it they hide from each other is in the formula below.
        l.above = shIrradiance(c.skySH, up) * g.environment.x;
        l.below = shIrradiance(c.skySH, -up) * g.environment.x;
    } else if (g.skyMode == SKY_PROCEDURAL) {
        l.above = 0.5 * (g.skyZenith.rgb + g.skyHorizon.rgb);
        l.below = g.skyGround.rgb;
    } else {
        l.above = g.ambientSky.rgb;
        l.below = g.ambientGround.rgb;
    }
    l.above *= c.ambientScale;
    l.below *= c.ambientScale * c.state.ground;
    return l;
}

/// Optical depth of the clouds from a point toward the sun.
float sunDepth(SceneGlobals* g, GpuClouds* c, CloudTextures x, float3 rel, float3 toSun, float width, float jitter) {
    float altitude = cloudAltitude(g, c, rel);
    // Steps grow: near samples give the edges their shape, far ones find whole clouds in the way.
    // Together they reach through the layer above, or a few kilometers.
    float top = c.shells[c.shellCount - 1].y;
    float reach = clamp((top - altitude) / max(toSun.y, 0.15), 200.0, 6000.0);
    const float growth = 1.8;
    uint count = c.lightSteps;
    float n = float(count);
    float ds = reach * (growth - 1.0) / (pow(growth, n) - 1.0);
    float t = 0.0;
    float tau = 0.0;
    for (uint i = 0; i < count; ++i) {
        float3 p = rel + toSun * (t + ds * lerp(0.3, 0.7, jitter));
        tau += cloudsAt(g, c, x, p, max(width, ds * 0.5), false, false).extinction * ds;
        t += ds;
        ds *= growth;
        if (tau > 60.0) break;
    }
    return tau;
}

/// Light scattered toward the camera per unit of extinction. `tau`: optical depth toward each light.
float3 scattered(GpuClouds* c, CloudLight l, float2 tau, CloudSample s) {
    float3 direct = float3(0.0);
    for (uint k = 0; k < 2; ++k) {
        float sum = 0.0;
        float a = 1.0, b = 1.0;
        for (uint i = 0; i < 4; ++i) {
            sum += a * l.phases[k][i] * exp(-tau[k] * b);
            a *= 0.9;
            b *= 0.35;
        }
        direct += l.color[k] * sum;
    }
    // Rain: large drops scatter less of it back out.
    direct *= 1.0 - 0.45 * s.rain;
    // The sky reaches the tops, the ground's light the bottoms.
    float3 ambient = 0.5 * (l.above * lerp(0.35, 1.0, s.height) + l.below * lerp(1.0, 0.35, s.height)) * (1.0 - 0.3 * s.rain);
    return c.albedo.rgb * (direct + ambient);
}

struct March {
    float3 light;
    float transmittance;
    float first;     // m
    float weighted;  // sum of distance x opacity
    float weights;
};

void addCloud(inout March m, float3 radiance, float t, float opacity) {
    m.light += m.transmittance * radiance * opacity;
    float w = m.transmittance * opacity;
    if (m.weights <= 0.0) m.first = t;
    m.weighted += w * t;
    m.weights += w;
    m.transmittance *= 1.0 - opacity;
}

/// A thin sheet, crossed at distance t.
void crossSheet(SceneGlobals* g, GpuClouds* c, CloudTextures x, GpuCloudSheet* s, CloudLight light, float3 rel, float3 dir, float t, float pixelWidth, inout March m) {
    float slope = abs(dir.y + 2.0 * c.invDiameter * dot(rel.xz, dir.xz));
    float width = pixelWidth * t / max(slope, 0.05);
    float vertical = sheetDepth(x, s, rel, width);
    if (vertical <= 0.0) return;
    // Fades as the camera goes through, where the sheet would be a line.
    float near = saturate(t / 400.0);
    float tau = vertical * near / max(slope, 0.08);
    CloudSample here;
    here.extinction = 1.0;
    here.height = 0.8;
    here.rain = 0.0;
    float3 radiance = scattered(c, light, vertical * 0.5 / max(abs(float2(light.to[0].y, light.to[1].y)), 0.1), here);
    addCloud(m, radiance, t, 1.0 - exp(-tau));
}

March traceClouds(SceneGlobals* g, GpuClouds* c, CloudTextures x, ViewRay ray, float end, float pixelWidth, float jitter) {
    March m;
    m.light = float3(0.0);
    m.transmittance = 1.0;
    m.first = end;
    m.weighted = 0.0;
    m.weights = 0.0;

    // Height along the ray: y + b t + a t^2.
    float y = cloudAltitude(g, c, ray.origin);
    float b = ray.dir.y + 2.0 * c.invDiameter * dot(ray.origin.xz, ray.dir.xz);
    float a = max(c.invDiameter * dot(ray.dir.xz, ray.dir.xz), 1e-14);
    // Below the horizon, the ground hides what is on the other side of the planet.
    float2 ground;
    if (y > c.groundLevel && lowerThan(y, b, a, c.groundLevel, ground) && ground.x > 0.0) end = min(end, ground.x);

    // The spans inside the layers, in order.
    float2 spans[8] = {};
    uint spanCount = 0;
    for (uint i = 0; i < c.shellCount; ++i) {
        float2 below;
        if (!lowerThan(y, b, a, c.shells[i].y, below)) continue;
        float2 under;
        bool dips = lowerThan(y, b, a, c.shells[i].x, under);
        float2 parts[2] = {float2(below.x, dips ? under.x : below.y), float2(dips ? under.y : 1.0, dips ? below.y : 0.0)};
        for (uint k = 0; k < 2; ++k) {
            float2 s = float2(max(parts[k].x, 0.0), min(parts[k].y, end));
            if (s.y <= s.x) continue;
            // Bubble it to its place. (Fixed loops: indices stay in range even where a driver
            // computes them for pixels that are not in the loop anymore.)
            for (uint at = 0; at < 8; ++at) {
                if (at == spanCount) spans[at] = s;
                else if (at < spanCount && spans[at].x > s.x) {
                    float2 later = spans[at];
                    spans[at] = s;
                    s = later;
                }
            }
            ++spanCount;
        }
    }
    // Where it crosses the sheets.
    float sheetT[MAX_CLOUD_SHEETS] = {};
    uint sheetIndex[MAX_CLOUD_SHEETS] = {};
    uint sheetCount = 0;
    for (uint i = 0; i < c.sheetCount; ++i) {
        float2 below;
        if (!lowerThan(y, b, a, c.sheets[i].shape.x, below)) continue;
        float t = below.x > 0.0 ? below.x : below.y;
        if (t <= 0.0 || t >= end) continue;
        uint index = i;
        for (uint at = 0; at < MAX_CLOUD_SHEETS; ++at) {
            if (at == sheetCount) {
                sheetT[at] = t;
                sheetIndex[at] = index;
            } else if (at < sheetCount && sheetT[at] > t) {
                float laterT = sheetT[at];
                uint laterIndex = sheetIndex[at];
                sheetT[at] = t;
                sheetIndex[at] = index;
                t = laterT;
                index = laterIndex;
            }
        }
        ++sheetCount;
    }
    if (spanCount == 0 && sheetCount == 0) return m;
    CloudLight light = cloudLight(g, c, ray.dir);

    // Samples are ds(t) = near + growth t apart; if that takes more than there are, all are
    // farther apart.
    const float nearStep = 10.0;
    float needed = 0.0;
    for (uint i = 0; i < spanCount; ++i)
        needed += log((nearStep + c.stepGrowth * spans[i].y) / (nearStep + c.stepGrowth * spans[i].x)) / c.stepGrowth;
    // Empty stretches are crossed at twice the speed, and few rays go through nothing but cloud.
    float scale = max(1.0, needed * 0.75 / float(c.steps));

    uint sheet = 0;
    uint budget = c.steps + c.steps / 2;
    for (uint i = 0; i < spanCount && m.transmittance > 0.004; ++i) {
        float t = spans[i].x;
        t += (nearStep + c.stepGrowth * t) * scale * jitter;
        bool inside = false;
        uint empty = 0;
        while (t < spans[i].y && budget > 0 && m.transmittance > 0.004) {
            --budget;
            while (sheet < sheetCount && sheetT[min(sheet, MAX_CLOUD_SHEETS - 1)] <= t) {
                uint k = min(sheet, MAX_CLOUD_SHEETS - 1);
                float at = sheetT[k];
                crossSheet(g, c, x, &c.sheets[min(sheetIndex[k], MAX_CLOUD_SHEETS - 1)], light, ray.origin + ray.dir * at, ray.dir, at, pixelWidth, m);
                ++sheet;
            }
            float ds = (nearStep + c.stepGrowth * t) * scale;
            float3 p = ray.origin + ray.dir * t;
            float width = max(t * pixelWidth, ds * 0.35);
            if (!inside) {
                if (cloudsAt(g, c, x, p, width, false, true).extinction > 0.0) {
                    inside = true;
                    empty = 0;
                    t = max(t - ds, spans[i].x); // the edge is between the last two samples
                } else {
                    t += 2.0 * ds;
                }
                continue;
            }
            CloudSample s = cloudsAt(g, c, x, p, width, true, false);
            if (s.extinction <= 1e-6) {
                if (++empty > 3) inside = false;
            } else {
                empty = 0;
                float2 tau = float2(0.0);
                for (uint k = 0; k < light.count; ++k) tau[k] = sunDepth(g, c, x, p, light.to[k], width, jitter);
                float3 radiance = scattered(c, light, tau, s);
                addCloud(m, radiance, t, 1.0 - exp(-s.extinction * min(ds, spans[i].y - t + 0.5 * ds)));
            }
            t += ds;
        }
    }
    for (; sheet < sheetCount && m.transmittance > 0.004; ++sheet) {
        uint k = min(sheet, MAX_CLOUD_SHEETS - 1);
        float at = sheetT[k];
        crossSheet(g, c, x, &c.sheets[min(sheetIndex[k], MAX_CLOUD_SHEETS - 1)], light, ray.origin + ray.dir * at, ray.dir, at, pixelWidth, m);
    }
    if (m.transmittance <= 0.004) m.transmittance = 0.0;
    return m;
}

int2 phaseOffset(GpuClouds* c) { return c.interleaved != 0 ? int2(c.phase & 1, c.phase >> 1) : int2(0); }

[shader("compute")]
[numthreads(8, 8, 1)]
void csTrace(uint3 id: SV_DispatchThreadID) {
    SceneGlobals* g = gPush.globals;
    GpuClouds* c = g.clouds;
    // No early return for pixels outside the image: their writes are dropped, and llvmpipe then
    // reads through the null pointers of the pixels that left (in loops that all others left).
    uint2 pixel = c.interleaved != 0 ? min(id.xy * 2 + uint2(phaseOffset(c)), c.size - 1) : id.xy;
    ViewRay ray = viewRay(g, c, (float2(pixel) + 0.5) / float2(c.size));
    float end = pixelEnd(g, c, pixel, ray);
    // Meters per meter of distance that a pixel covers.
    float pixelWidth = (g.flags & SCENE_ORTHOGRAPHIC) != 0 ? 0.0 : 2.0 / (abs(g.projParams.y) * float(c.size.y));
    float jitter = interleavedGradientNoise(float2(id.xy), c.frame);
    March m = traceClouds(g, c, cloudTextures(c), ray, end, pixelWidth, jitter);
    float middle = m.weights > 0.0 ? m.weighted / m.weights : end;
    storeImage2D(gPush.color, id.xy, float4(min(m.light, 30000.0), m.transmittance));
    storeImage2D(gPush.place, id.xy, float4(float3(m.weights > 0.0 ? m.first : middle, middle, end) * 0.001, 1.0));
}

// -- Light on the rest of the scene ------------------------------------------------------

/// Whether a texel (of the world) has its turn.
bool hasTurn(GpuClouds* c, uint2 texel) {
    if (c.shadowPhases >= 16) {
        // In an order that leaves no lines.
        uint i = (texel.x & 3) | ((texel.y & 3) << 2);
        return ((i * 7u) & 15u) == (c.shadowPhase & 15u);
    }
    return c.shadowPhases <= 1 || ((texel.x & 1) | ((texel.y & 1) << 1)) == (c.shadowPhase & 3u);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csShadow(uint3 id: SV_DispatchThreadID) {
    SceneGlobals* g = gPush.globals;
    GpuClouds* c = g.clouds;
    CloudTextures x = cloudTextures(c);
    uint n = c.shadowSize;
    uint k = id.x >= n ? 1 : 0;
    uint2 p = uint2(id.x - k * n, id.y);
    int2 shift = k == 0 ? c.shadowShift.xy : c.shadowShift.zw;
    uint2 anchor = k == 0 ? c.shadowAnchor.xy : c.shadowAnchor.zw;
    int2 before = int2(p) + shift;
    bool known = c.shadowValid != 0 && all(before >= 0) && all(before < int(n));
    bool work = !known || hasTurn(c, p + anchor);
    float4 result = float4(1.0, 0.001, 0.0, 1.0);
    float2 slope = c.shadowPlane.xy;
    float4 window = c.shadowWindow[k];
    float2 q = window.xy + (float2(p) + 0.5) * window.w;
    float path = length(float3(slope.x, 1.0, slope.y));
    float cameraY = g.cameraPosition.y;
    uint shellCount = min(c.shellCount, MAX_CLOUD_LAYERS);
    uint sheetCount = min(c.sheetCount, MAX_CLOUD_SHEETS);
    float total = 0.0;
    for (uint i = 0; i < shellCount; ++i) total += c.shells[i].y - c.shells[i].x;
    if (work) {
        // Up through the layers, in steps that are shorter in thin ones.
        const uint steps = 20;
        float ds = total / float(steps);
        float tau = 0.0;
        float top = 0.0, bottom = 1e9;
        uint shell = 0;
        float at = 0.5 * ds; // above the shell's foot
        for (uint i = 0; i < steps && shellCount > 0; ++i) {
            float4 s = c.shells[min(shell, MAX_CLOUD_LAYERS - 1)];
            while (at > s.y - s.x && shell + 1 < shellCount) {
                at -= s.y - s.x;
                ++shell;
                s = c.shells[min(shell, MAX_CLOUD_LAYERS - 1)];
            }
            float altitude = s.x + at;
            float3 rel;
            rel.xz = q + slope * (altitude - c.shadowPlane.z);
            rel.y = altitude - cameraY - dot(rel.xz, rel.xz) * c.invDiameter;
            float e = cloudsAt(g, c, x, rel, max(window.w, ds * 0.35), false, false).extinction;
            if (e > 0.0) {
                tau += e * ds * path;
                top = altitude + 0.5 * ds;
                bottom = min(bottom, altitude - 0.5 * ds);
            }
            at += ds;
        }
        float thin = 0.0;
        for (uint i = 0; i < sheetCount; ++i) {
            float altitude = c.sheets[i].shape.x;
            float3 rel;
            rel.xz = q + slope * (altitude - c.shadowPlane.z);
            rel.y = altitude - cameraY - dot(rel.xz, rel.xz) * c.invDiameter;
            thin += sheetDepth(x, &c.sheets[i], rel, window.w) * min(path, 8.0);
        }
        // Forward scattering keeps most of what thin clouds take on its way.
        if (tau <= 0.0) {
            top = shellCount > 0 ? c.shells[shellCount - 1].y : 1.0;
            bottom = shellCount > 0 ? c.shells[0].x : 0.0;
        }
        result = float4(exp(-tau), top * 0.001, bottom * 0.001, exp(-thin * 0.5));
    } else {
        result = loadTexture2D(c.shadowBefore, int2(before.x + int(k * n), before.y));
    }
    storeImage2D(c.shadowOut, id.xy, result);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void csState() {
    SceneGlobals* g = gPush.globals;
    GpuClouds* c = g.clouds;
    float through = 1.0;
    if (c.shadowLight != NO_INDEX) {
        through = 0.0;
        for (uint i = 0; i < 256; ++i) {
            float2 uv = (float2(i & 15, i >> 4) + 0.5) / 16.0 * 0.6 + 0.2;
            float4 v = sampleTexture2DLevel(c.shadowMap, SAMPLER_LINEAR_CLAMP, float2(uv.x * 0.5, uv.y), 0.0);
            through += v.x * v.w / 256.0;
        }
    }
    GpuCloudState s = c.state[0];
    float rate = s.valid <= 0.0 || c.shadowValid == 0 ? 1.0 : c.shadowPhases <= 1 ? 0.25 : 0.05;
    s.sun = lerp(s.sun, through, rate);
    // The ground under these clouds, over the same under a clear sky.
    float ground = 1.0;
    if (uint64_t(c.skySH) != 0) {
        float3 up = float3(0.0, 1.0, 0.0);
        float direct = c.lightCount > 0 ? luminance(c.lightColor[0].rgb) / max(c.albedo.a, 1e-3) * saturate(c.toLight[0].y) * INV_PI : 0.0;
        float clear = luminance(shIrradiance(c.skySH, up)) * g.environment.x;
        float now = s.valid > 0.0 ? luminance(environmentIrradiance(g, up)) : clear * s.sun;
        ground = clamp((direct * s.sun + now) / max(direct + clear, 1e-9), 0.05, 1.5);
    }
    s.ground = lerp(s.ground, ground, s.valid > 0.0 ? 0.1 : 1.0);
    s.valid = 1.0;
    c.state[0] = s;
    if (uint64_t(gPush.readback) != 0) *(GpuCloudState*)gPush.readback = s;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csMap(uint3 id: SV_DispatchThreadID) {
    uint n = gPush.size;
    if (any(id.xy >= n)) return;
    float4 m = sampleTexture2DLevel(gPush.color, SAMPLER_LINEAR_CLAMP, (float2(id.xy) + 0.5) / float(n), 0.0);
    uint4 b = uint4(saturate(m) * 255.0 + 0.5);
    gPush.readback[id.y * n + id.x] = b.x | (b.y << 8) | (b.z << 16);
}

/// Direction through a texel of a cube map's face (as in passes/environment.slang).
float3 cubeDirection(uint face, float2 st) {
    switch (face) {
    case 0: return float3(1.0, -st.y, -st.x);
    case 1: return float3(-1.0, -st.y, st.x);
    case 2: return float3(st.x, 1.0, st.y);
    case 3: return float3(st.x, -1.0, -st.y);
    case 4: return float3(st.x, -st.y, 1.0);
    default: return float3(-st.x, -st.y, -1.0);
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csCube(uint3 id: SV_DispatchThreadID) {
    SceneGlobals* g = gPush.globals;
    GpuClouds* c = gPush.clouds;
    uint face = min(c.cubeFace + id.z, 5u);
    ViewRay ray;
    ray.origin = float3(0.0);
    ray.dir = normalize(cubeDirection(face, (float2(id.xy) + 0.5) / float(c.cubeSize) * 2.0 - 1.0));
    ray.cosine = 1.0;
    // The same offsets every time: nothing here is averaged over frames.
    March m = traceClouds(g, c, cloudTextures(c), ray, c.maxDistance, 2.0 / float(c.cubeSize), interleavedGradientNoise(float2(id.xy), 0));
    float middle = m.weights > 0.0 ? m.weighted / m.weights : 0.0;
    float opacity = 1.0 - m.transmittance;
    float haze = 1.0 - exp(-middle * c.invHaze);
    float3 light = lerp(m.light, skyBackground(g, float3(ray.dir.x, max(ray.dir.y, 0.0), ray.dir.z)) * opacity, haze);
    // Relative to the sky's intensity, as the environment maps are.
    storeImage2DArray(c.cubeOut, uint3(id.xy, face), float4(min(light / max(g.skyZenith.w, 1e-20), 60000.0), m.transmittance));
}

// -- Putting frames together ------------------------------------------------------------

/// How far (m, world) the clouds seen at `rel` have moved since the last frame.
float3 cloudMotion(SceneGlobals* g, GpuClouds* c, float3 rel) {
    float altitude = cloudAltitude(g, c, rel);
    float best = 1e9;
    float3 motion = float3(0.0);
    for (uint i = 0; i < c.layerCount; ++i) {
        float4 s = c.layers[i].shape;
        float off = max(max(s.x - altitude, altitude - s.x - s.y), 0.0);
        if (off < best) {
            best = off;
            motion = c.layers[i].motion.xyz;
        }
    }
    for (uint i = 0; i < c.sheetCount; ++i) {
        float off = abs(c.sheets[i].shape.x - altitude);
        if (off < best) {
            best = off;
            motion = c.sheets[i].motion.xyz;
        }
    }
    return motion;
}

/// Where the clouds at `middle` km along the ray were on the last frame's screen.
bool cloudBefore(SceneGlobals* g, GpuClouds* c, ViewRay ray, float middle, out float2 uv) {
    float3 rel = ray.origin + ray.dir * (middle * 1000.0);
    float3 world = g.cameraPosition.xyz + rel - cloudMotion(g, c, rel);
    float4 clip = mul(g.prevViewProj, float4(world, 1.0));
    uv = clip.xy / max(clip.w, 1e-6) * 0.5 + 0.5;
    return clip.w > 1e-6 && all(uv > 0.0) && all(uv < 1.0);
}

/// Catmull-Rom from 5 bilinear taps: sharper than bilinear, which would blur the clouds a little
/// more in every frame that moves.
float4 sampleHistory(uint texture, float2 uv, float2 size) {
    float2 p = uv * size;
    float2 center = floor(p - 0.5) + 0.5;
    float2 f = p - center;
    float2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    float2 w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    float2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    float2 w3 = f * f * (-0.5 + 0.5 * f);
    float2 w12 = w1 + w2;
    float2 t0 = (center - 1.0) / size, t3 = (center + 2.0) / size, t12 = (center + w2 / w12) / size;
    float4 sum = float4(0.0);
    float weight = 0.0;
    float2 at[5] = {float2(t12.x, t0.y), float2(t0.x, t12.y), t12, float2(t3.x, t12.y), float2(t12.x, t3.y)};
    float w[5] = {w12.x * w0.y, w0.x * w12.y, w12.x * w12.y, w3.x * w12.y, w12.x * w3.y};
    for (uint i = 0; i < 5; ++i) {
        sum += sampleTexture2DLevel(texture, SAMPLER_LINEAR_CLAMP, at[i], 0.0) * w[i];
        weight += w[i];
    }
    return max(sum / weight, float4(0.0));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csResolve(uint3 id: SV_DispatchThreadID) {
    SceneGlobals* g = gPush.globals;
    GpuClouds* c = g.clouds;
    float2 uv = (float2(id.xy) + 0.5) / float2(c.size);
    ViewRay ray = viewRay(g, c, uv);
    float end = pixelEnd(g, c, id.xy, ray) * 0.001;
    int2 last = int2(c.traceSize) - 1;
    int2 offset = phaseOffset(c);
    bool fresh = c.interleaved == 0 || all((int2(id.xy) & 1) == offset);
    int2 nearest = c.interleaved != 0 ? clamp(int2(round((float2(id.xy) - float2(offset)) * 0.5)), int2(0), last) : int2(id.xy);

    // This frame's best guess: the traced pixel itself, or the ones around it.
    float4 color, place;
    if (fresh) {
        color = loadTexture2D(gPush.color, min(int2(id.xy) / (c.interleaved != 0 ? 2 : 1), last));
        place = loadTexture2D(gPush.place, min(int2(id.xy) / (c.interleaved != 0 ? 2 : 1), last));
    } else {
        float2 p = (float2(id.xy) - float2(offset)) * 0.5;
        int2 base = int2(floor(p));
        float2 f = p - float2(base);
        color = float4(0.0);
        place = float4(0.0);
        float weights = 0.0;
        for (uint i = 0; i < 4; ++i) {
            int2 o = int2(i & 1, i >> 1);
            int2 t = clamp(base + o, int2(0), last);
            float4 where = loadTexture2D(gPush.place, t);
            float w = (o.x == 1 ? f.x : 1.0 - f.x) * (o.y == 1 ? f.y : 1.0 - f.y) + 1e-3;
            w /= 0.02 + abs(where.z - end) / max(max(where.z, end), 1e-3); // that end at a like distance
            color += loadTexture2D(gPush.color, t) * w;
            place += where * w;
            weights += w;
        }
        color /= weights;
        place /= weights;
    }
    // A place with thin or no clouds has no middle to follow: take the neighborhood's thickest.
    float4 lowest = float4(1e9), highest = float4(-1e9), mean = float4(0.0), square = float4(0.0);
    float middle = place.y;
    float thickest = color.a;
    float farthest = 0.0;
    for (int y = -1; y <= 1; ++y)
        for (int x = -1; x <= 1; ++x) {
            int2 t = clamp(nearest + int2(x, y), int2(0), last);
            float4 v = loadTexture2D(gPush.color, t);
            float4 where = loadTexture2D(gPush.place, t);
            lowest = min(lowest, v);
            highest = max(highest, v);
            mean += v / 9.0;
            square += v * v / 9.0;
            if (v.a < thickest) {
                thickest = v.a;
                middle = where.y;
            }
            if (v.a < 0.99) farthest = max(farthest, 2.0 * where.y - where.x);
        }

    float age = 0.0;
    float4 result = color;
    float2 before;
    if (c.historyValid != 0 && cloudBefore(g, c, ray, middle, before)) {
        float4 oldPlace = loadTexture2D(c.prevPlace, clamp(int2(before * float2(c.size)), int2(0), int2(c.size) - 1));
        // What ended at a surface that is no longer there, or that was not there yet, lacks the
        // clouds behind it or has too many.
        float a = min(oldPlace.z, max(farthest, place.x)), b = min(end, max(farthest, place.x));
        bool same = abs(a - b) <= 0.15 * max(a, b) + 0.02;
        if (same) {
            float4 old = sampleHistory(c.prevColor, before, float2(c.size));
            old.rgb *= c.historyScale;
            old.a = saturate(old.a);
            age = oldPlace.w;
            // Keep it within what this frame has around here.
            float4 deviation = sqrt(max(square - mean * mean, 0.0));
            float4 lo = max(min(lowest, color), mean - 2.0 * deviation) - mean * 0.03;
            float4 hi = min(max(highest, color), mean + 2.0 * deviation) + mean * 0.03;
            lo = min(lo, color);
            hi = max(hi, color);
            old = clamp(old, lo, hi);
            float weight = fresh ? max(c.response, 1.0 / (age + 1.0)) : (age >= 1.0 ? 0.0 : 1.0);
            result = lerp(old, color, weight);
        }
    }
    if (fresh) age = min(age + 1.0, 64.0);
    result.a = saturate(result.a);
    storeImage2D(c.colorOut, id.xy, result);
    storeImage2D(c.placeOut, id.xy, float4(min(place.x, end), min(place.y, end), end, age));
}

// -- Drawing them ---------------------------------------------------------------------

struct Varyings {
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
};

struct CompositeOutput {
    float4 color : SV_Target0;    // rgb added, a: what is left of the color behind
    float4 velocity : SV_Target1; // xy, a: how much of it
};

[shader("fragment")]
CompositeOutput psComposite(Varyings i) {
    SceneGlobals* g = gPush.globals;
    GpuClouds* c = g.clouds;
    float d = loadTexture2D(gPush.depth, int2(i.position.xy)).r;
    float4 near = mul(g.invViewProj, float4(i.uv * 2.0 - 1.0, 1.0, 1.0));
    float4 far = mul(g.invViewProj, float4(i.uv * 2.0 - 1.0, max(d, 1e-4), 1.0));
    float3 at = far.xyz / far.w;
    float3 origin = (g.flags & SCENE_ORTHOGRAPHIC) != 0 ? near.xyz / near.w : g.cameraPosition.xyz;
    float3 ray = at - origin;
    float length_ = length(ray);
    float3 dir = d >= 1e-4 || (g.flags & SCENE_ORTHOGRAPHIC) != 0 ? ray / max(length_, 1e-6) : normalize(at - near.xyz / near.w);
    float distance = d > 0.0 ? length_ : 1e9;
    if (d > 0.0 && d < 1e-4) { // farther than the point above
        float4 h = mul(g.invViewProj, float4(i.uv * 2.0 - 1.0, d, 1.0));
        distance = length(h.xyz / h.w - origin);
    }
    // The clouds' image has no jitter: find this ray in it.
    float4 clip = mul(g.viewProjNoJitter, float4(origin + dir * 1000.0, 1.0));
    float2 uv = clip.xy / clip.w * 0.5 + 0.5;
    CompositeOutput o;
    o.color = hazyClouds(g, uv, origin, dir, distance);
    ViewRay view;
    view.origin = origin - g.cameraPosition.xyz;
    view.dir = dir;
    view.cosine = 1.0;
    int2 texel = clamp(int2(uv * float2(c.size)), int2(0), int2(c.size) - 1);
    float2 before;
    bool known = cloudBefore(g, c, view, loadTexture2D(c.place, texel).y, before);
    o.velocity = float4(known ? uv - before : float2(0.0), 0.0, known ? 1.0 - o.color.a : 0.0);
    return o;
}
