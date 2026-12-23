// Screen-space reflections: the ambient specular term of opaque and masked surfaces sees
// the scene on screen instead of the environment where it can.
//
// The draw pass's reflection variants (passes/mesh.slang) write each pixel's shading
// normal and the reflectance of its ambient specular term with its roughness
// (Lighting.reflectance, fogged; roughness 0 = no reflections). Then:
//
//   csDepthPyramid  a closest-depth pyramid (reverse-Z: the largest depth of each 2 x 2),
//                   level 1 from the depth buffer, each level from the one above; the
//                   depth buffer itself is level 0
//   csTrace         per pixel of the trace resolution (half or full): the reflection of
//                   the view ray, leaned toward the normal for rough surfaces as the
//                   ambient light's lookup is, marched through the pyramid in screen space
//                   (hierarchical tracing: up a level while the ray stays in front of a
//                   cell's closest surface, down where it may pass behind it); a hit
//                   behind a surface by less than `thickness` reads the scene color there,
//                   from the mip of its copy that matches the cone of a lobe of that
//                   roughness over that distance (cone tracing in the manner of Uludag
//                   2014). Out: premultiplied radiance and confidence (0 = missed; faded at
//                   the screen's edges, toward maxRoughness and on back faces)
//   csTemporal      blends with last frame's result where the surface was then
//                   (velocity), clamped to the 3 x 3 neighborhood
//   psComposite     full resolution, additive (in the Reflections debug view, opaque:
//                   the reflections alone replace the image): gathers the result around the pixel with
//                   weights for distance (wider for rougher surfaces), depth, normal and
//                   whether the tap reflects at all, then swaps the environment's share
//                   of the ambient specular term for it: reflectance x (reflected -
//                   confidence x environment). Where nothing was hit the environment stays.

import iroha.common;
import iroha.bindless;
import iroha.scene;
import iroha.lighting;
import iroha.gi;

struct DepthPyramidPush {
    uint source;      // sampled: the depth buffer (level 1) or the level above
    uint target;      // storage R32F
    uint2 sourceSize;
    uint2 targetSize;
    uint pad0;
    uint pad1;
};

struct ReflectionPush {
    uint4 pyramid[3];     // sampled: level 0 = the depth buffer, level n = 1 / 2^n of it
    SceneGlobals* globals;
    uint levels;          // pyramid levels, the depth buffer included
    uint color;           // sampled: the scene color, mipmapped
    uint colorLevels;
    uint depth;           // sampled: scene depth (reverse-Z)
    uint normal;          // sampled: shading normal x 0.5 + 0.5
    uint weight;          // sampled: reflectance (rgb), roughness (a; 0 = none)
    uint velocity;        // sampled: screen-space velocity (UV)
    uint source;          // sampled: the trace (csTemporal) or the accumulated result (psComposite)
    uint history;         // sampled: last frame's accumulated result
    uint target;          // storage: output
    uint2 size;           // trace resolution
    uint frame;           // picks the traced pixel of each 2 x 2 at half resolution (0 = fixed)
    uint steps;           // iterations per ray
    float thickness;      // meters a surface is taken to extend behind its depth
    float maxRoughness;   // rougher surfaces keep the environment
    float feedback;       // history weight (0 = none)
    float historyScale;   // pre-exposure change since last frame
};

[[vk::push_constant]] ConstantBuffer<DepthPyramidPush> gPyramidPush;
[[vk::push_constant]] ConstantBuffer<ReflectionPush> gPush;

static const float BIG = 1e30;

[shader("compute")]
[numthreads(8, 8, 1)]
void csDepthPyramid(uint3 id: SV_DispatchThreadID) {
    DepthPyramidPush pc = gPyramidPush;
    if (any(id.xy >= pc.targetSize)) return;
    int2 s = int2(id.xy) * 2;
    int2 last = int2(pc.sourceSize) - 1;
    float d = loadTexture2D(pc.source, min(s, last)).r;
    d = max(d, loadTexture2D(pc.source, min(s + int2(1, 0), last)).r);
    d = max(d, loadTexture2D(pc.source, min(s + int2(0, 1), last)).r);
    d = max(d, loadTexture2D(pc.source, min(s + int2(1, 1), last)).r);
    storeImage2D(pc.target, id.xy, float4(d, 0.0, 0.0, 0.0));
}

/// World position of a pixel (pixel coordinates, not centers) at a depth.
float3 worldAt(SceneGlobals* g, float2 pixel, float depth) {
    float2 ndc = pixel * g.viewport.zw * 2.0 - 1.0;
    float4 h = mul(g.invViewProj, float4(ndc, depth, 1.0));
    return h.xyz / h.w;
}

float viewDepthOf(SceneGlobals* g, float3 world) {
    return -mul(g.view, float4(world, 1.0)).z;
}

float3 viewDirection(SceneGlobals* g, float3 world) {
    return (g.flags & SCENE_ORTHOGRAPHIC) != 0 ? normalize(float3(g.view[2].xyz)) : normalize(g.cameraPosition.xyz - world);
}

/// The reflection direction the ambient light's lookup uses (ambientReflection).
float3 reflectionDirection(float3 N, float3 V, float roughness) {
    float a = roughness * roughness;
    return normalize(lerp(reflect(-V, N), N, a * a));
}

float pyramidDepth(ReflectionPush pc, uint level, int2 cell) {
    SceneGlobals* g = pc.globals;
    uint2 full = uint2(g.viewport.xy);
    int2 last = int2((full + ((1u << level) - 1u)) >> level) - 1;
    uint index = pc.pyramid[level >> 2][level & 3u];
    return loadTexture2D(index, clamp(cell, int2(0), last)).r;
}

/// Hierarchical march of the screen-space segment o + d t (pixels, depth), t in (0, tMax].
/// Returns whether it passed behind a surface by less than the thickness; `hit` is there.
bool traceRay(ReflectionPush pc, float3 o, float3 d, float tMax, out float3 hit) {
    SceneGlobals* g = pc.globals;
    hit = o;
    float lengthPx = max(abs(d.x), abs(d.y)); // pixels per unit t, along the longer axis
    if (lengthPx * tMax < 1.0) return false;
    float nudge = 0.01 / lengthPx;
    int top = int(pc.levels) - 1;
    int level = 0;
    float t = 1.5 / lengthPx; // out of the starting pixel
    float2 dirStep = step(float2(0.0), d.xy);
    for (uint i = 0; i < pc.steps; ++i) {
        if (t > tMax) return false;
        float3 p = o + d * t;
        float cellSize = float(1u << uint(level));
        float2 cell = floor(p.xy / cellSize);
        float2 bound = (cell + dirStep) * cellSize;
        float2 tb = float2(abs(d.x) > 1e-12 ? (bound.x - o.x) / d.x : BIG, abs(d.y) > 1e-12 ? (bound.y - o.y) / d.y : BIG);
        float tCell = min(tb.x, tb.y) + nudge;
        float zCell = pyramidDepth(pc, uint(level), int2(cell));
        if (p.z > zCell) {
            // In front of the cell's closest surface where the ray enters it.
            float zExit = o.z + d.z * min(tCell, tMax);
            if (zExit > zCell) {
                t = tCell;
                level = min(level + 1, top);
                continue;
            }
            // It reaches that depth inside the cell (moving away): go there, look closer.
            t = max((zCell - o.z) / d.z, t);
            level = max(level - 1, 0);
            continue;
        }
        if (level > 0) {
            level -= 1;
            continue;
        }
        // Behind the pixel's surface: a hit if not too far behind it.
        float3 surface = worldAt(g, floor(p.xy) + 0.5, zCell);
        float3 ray = worldAt(g, p.xy, p.z);
        float zs = viewDepthOf(g, surface);
        float behind = viewDepthOf(g, ray) - zs;
        if (behind <= pc.thickness + 0.02 * zs) {
            hit = p;
            return true;
        }
        t = tCell;
    }
    return false;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csTrace(uint3 id: SV_DispatchThreadID) {
    ReflectionPush pc = gPush;
    SceneGlobals* g = pc.globals;
    if (any(id.xy >= pc.size)) return;
    int2 full = int2(g.viewport.xy);
    // Half resolution: one pixel of each 2 x 2, a different one each frame under TAA.
    bool half = pc.size.x * 2u <= uint(full.x) + 1u && pc.size.x < uint(full.x);
    int2 offset = int2(0);
    if (half) {
        const int2 pattern[4] = { int2(0, 0), int2(1, 1), int2(1, 0), int2(0, 1) };
        offset = pattern[pc.frame & 3u];
    }
    int2 pixel = min(int2(id.xy) * (half ? 2 : 1) + offset, full - 1);
    float4 result = float4(0.0);
    float4 w = loadTexture2D(pc.weight, pixel);
    float depth = loadTexture2D(pc.depth, pixel).r;
    float roughness = w.a;
    if (roughness > 0.0 && roughness <= pc.maxRoughness && depth > 0.0) {
        float3 N = normalize(loadTexture2D(pc.normal, pixel).xyz * 2.0 - 1.0);
        float2 start = float2(pixel) + 0.5;
        float3 P = worldAt(g, start, depth);
        float3 V = viewDirection(g, P);
        float3 R = reflectionDirection(N, V, roughness);
        // Start a little off the surface: within a pixel its depth varies, and a ray
        // leaving it at a grazing angle would otherwise meet it again.
        P += N * (0.004 * viewDepthOf(g, P) + 0.002);
        // The segment's far end: a long way along the ray, short of the near plane.
        float L = 1e4;
        bool ortho = (g.flags & SCENE_ORTHOGRAPHIC) != 0;
        float3 Pv = mul(g.view, float4(P, 1.0)).xyz;
        float3 Rv = mul(g.view, float4(R, 0.0)).xyz;
        float near = g.clusterParams.x;
        if (!ortho && Rv.z > 1e-6) L = min(L, (-near * 1.01 - Pv.z) / Rv.z);
        float4 clip = mul(g.viewProj, float4(P + R * max(L, 0.0), 1.0));
        float4 startClip = mul(g.viewProj, float4(P, 1.0));
        float3 o = float3((startClip.xy / startClip.w * 0.5 + 0.5) * g.viewport.xy, startClip.z / startClip.w);
        float3 e = float3((clip.xy / clip.w * 0.5 + 0.5) * g.viewport.xy, clip.z / clip.w);
        float3 d = e - o;
        // Clip to the screen and the depth range.
        float tMax = 1.0;
        if (d.x > 0.0) tMax = min(tMax, (g.viewport.x - o.x) / d.x);
        if (d.x < 0.0) tMax = min(tMax, -o.x / d.x);
        if (d.y > 0.0) tMax = min(tMax, (g.viewport.y - o.y) / d.y);
        if (d.y < 0.0) tMax = min(tMax, -o.y / d.y);
        if (d.z < 0.0) tMax = min(tMax, -o.z / d.z);
        if (d.z > 0.0) tMax = min(tMax, (1.0 - o.z) / d.z);
        float3 hit;
        if (clip.w > 0.0 && dot(R, N) > 0.0 && traceRay(pc, o, d, tMax, hit)) {
            int2 hitPixel = clamp(int2(hit.xy), int2(0), full - 1);
            float3 hitNormal = normalize(loadTexture2D(pc.normal, hitPixel).xyz * 2.0 - 1.0);
            float2 uv = hit.xy * g.viewport.zw;
            float2 edge = min(uv, 1.0 - uv);
            float confidence = smoothstep(0.0, 0.08, min(edge.x, edge.y));
            confidence *= 1.0 - smoothstep(0.75 * pc.maxRoughness, pc.maxRoughness, roughness);
            confidence *= saturate(1.0 - 10.0 * dot(hitNormal, R)); // back faces: what the ray meets is not what is shown
            // The cone of the lobe over the distance travelled, in pixels: the mip to read.
            float a = roughness * roughness;
            float footprint = length(hit.xy - o.xy) * a;
            float lod = clamp(log2(max(footprint, 1.0)), 0.0, float(pc.colorLevels) - 1.0);
            float3 radiance = sampleTexture2DLevel(pc.color, SAMPLER_LINEAR_CLAMP, uv, lod).rgb;
            radiance = min(radiance, float3(1e4)); // FP16-safe
            result = float4(radiance * confidence, confidence);
        }
    }
    storeImage2D(pc.target, id.xy, result);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csTemporal(uint3 id: SV_DispatchThreadID) {
    ReflectionPush pc = gPush;
    SceneGlobals* g = pc.globals;
    if (any(id.xy >= pc.size)) return;
    int2 p = int2(id.xy);
    int2 last = int2(pc.size) - 1;
    float4 current = loadTexture2D(pc.source, p);
    float4 lo = current;
    float4 hi = current;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            float4 v = loadTexture2D(pc.source, clamp(p + int2(x, y), int2(0), last));
            lo = min(lo, v);
            hi = max(hi, v);
        }
    }
    float2 uv = (float2(p) + 0.5) / float2(pc.size);
    float2 velocity = sampleTexture2DLevel(pc.velocity, SAMPLER_NEAREST_CLAMP, uv, 0.0).rg;
    float2 prevUv = uv - velocity;
    float4 result = current;
    if (pc.feedback > 0.0 && all(prevUv >= 0.0) && all(prevUv <= 1.0)) {
        float4 history = sampleTexture2DLevel(pc.history, SAMPLER_LINEAR_CLAMP, prevUv, 0.0);
        history.rgb *= pc.historyScale;
        history = clamp(history, lo, hi);
        result = lerp(current, history, pc.feedback);
    }
    storeImage2D(pc.target, id.xy, result);
}

[shader("fragment")]
float4 psComposite(float4 position: SV_Position) : SV_Target0 {
    ReflectionPush pc = gPush;
    SceneGlobals* g = pc.globals;
    int2 pixel = int2(position.xy);
    float4 w = loadTexture2D(pc.weight, pixel);
    bool debug = g.debugView == 19; // the reflections alone, over the whole image (no blending)
    if (w.a <= 0.0 || w.a > pc.maxRoughness) {
        if (debug) return float4(0.0, 0.0, 0.0, 1.0);
        discard;
    }
    int2 full = int2(g.viewport.xy);
    float depth = loadTexture2D(pc.depth, pixel).r;
    float3 N = normalize(loadTexture2D(pc.normal, pixel).xyz * 2.0 - 1.0);
    float3 P = worldAt(g, float2(pixel) + 0.5, depth);
    float z = viewDepthOf(g, P);

    // Gather around the pixel's position in the trace: 3 x 3 taps, spread wider for
    // rougher surfaces, weighted by distance, depth, normal and whether the tap reflects.
    float2 scale = float2(pc.size) * g.viewport.zw; // trace texels per pixel
    float2 c = (float2(pixel) + 0.5) * scale - 0.5;
    float spread = 1.0 + 2.0 * saturate(w.a / max(pc.maxRoughness, 1e-3));
    int2 last = int2(pc.size) - 1;
    float4 sum = float4(0.0);
    float total = 0.0;
    float4 nearest = loadTexture2D(pc.source, clamp(int2(round(c)), int2(0), last));
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            int2 t = clamp(int2(round(c + float2(x, y) * spread)), int2(0), last);
            int2 tp = clamp(int2((float2(t) + 0.5) / scale), int2(0), full - 1);
            float td = loadTexture2D(pc.depth, tp).r;
            float3 tn = normalize(loadTexture2D(pc.normal, tp).xyz * 2.0 - 1.0);
            float tr = loadTexture2D(pc.weight, tp).a;
            float tz = viewDepthOf(g, worldAt(g, float2(tp) + 0.5, td));
            float2 offset = float2(t) - c;
            float weight = exp(-dot(offset, offset) / (spread * spread));
            weight *= exp(-abs(tz - z) / (0.03 * z + 0.01));
            weight *= pow(saturate(dot(tn, N)), 16.0);
            weight *= tr > 0.0 ? 1.0 : 0.0;
            sum += loadTexture2D(pc.source, t) * weight;
            total += weight;
        }
    }
    float4 reflected = total > 1e-4 ? sum / total : nearest;
    if (debug) return float4(reflected.rgb, 1.0);
    float3 V = viewDirection(g, P);
    GiField field = giScreenField(g, position.xy, z, N, V); // as the draw pass had it
    float3 environment = ambientReflection(g, P, N, V, w.a, field);
    return float4(w.rgb * (reflected.rgb - reflected.a * environment), 0.0);
}
