// Rays through the depth buffer: what passes/reflections.slang and
// passes/ray_reflections.slang share.
module screen_trace;

import iroha.common;
import iroha.bindless;
import iroha.scene;

/// The closest-depth pyramid (passes/reflections.slang, csDepthPyramid) and how to march it.
public struct ScreenTrace {
    public uint4 pyramid[3]; // sampled: level 0 = the depth buffer, level n = 1 / 2^n of it
    public uint levels;      // the depth buffer included
    public uint steps;       // iterations per ray
    public float thickness;  // meters a surface is taken to extend behind its depth
};

static const float BIG = 1e30;

/// World position of a pixel (pixel coordinates, not centers) at a depth.
public float3 worldAt(SceneGlobals* g, float2 pixel, float depth) {
    float2 ndc = pixel * g.viewport.zw * 2.0 - 1.0;
    float4 h = mul(g.invViewProj, float4(ndc, depth, 1.0));
    return h.xyz / h.w;
}

public float viewDepthOf(SceneGlobals* g, float3 world) {
    return -mul(g.view, float4(world, 1.0)).z;
}

public float3 viewDirection(SceneGlobals* g, float3 world) {
    return (g.flags & SCENE_ORTHOGRAPHIC) != 0 ? normalize(float3(g.view[2].xyz)) : normalize(g.cameraPosition.xyz - world);
}

/// The reflection direction the ambient light's lookup uses (ambientReflection).
public float3 reflectionDirection(float3 N, float3 V, float roughness) {
    float a = roughness * roughness;
    return normalize(lerp(reflect(-V, N), N, a * a));
}

float pyramidDepth(SceneGlobals* g, ScreenTrace pc, uint level, int2 cell) {
    uint2 full = uint2(g.viewport.xy);
    int2 last = int2((full + ((1u << level) - 1u)) >> level) - 1;
    uint index = pc.pyramid[level >> 2][level & 3u];
    return loadTexture2D(index, clamp(cell, int2(0), last)).r;
}

/// Hierarchical march of the screen-space segment o + d t (pixels, depth), t in (0, tMax].
/// Returns whether it passed behind a surface by less than the thickness; `hit` is there.
bool march(SceneGlobals* g, ScreenTrace pc, float3 o, float3 d, float tMax, out float3 hit) {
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
        float zCell = pyramidDepth(g, pc, uint(level), int2(cell));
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

/// March from the surface at `P` (normal N) along R: whether that meets something on screen.
/// `o`, `hit`: where it started and what it met (pixels, depth).
public bool traceScreen(SceneGlobals* g, ScreenTrace pc, float3 P, float3 N, float3 R, out float3 o, out float3 hit) {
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
    o = float3((startClip.xy / startClip.w * 0.5 + 0.5) * g.viewport.xy, startClip.z / startClip.w);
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
    hit = o;
    return clip.w > 0.0 && march(g, pc, o, d, tMax, hit);
}
