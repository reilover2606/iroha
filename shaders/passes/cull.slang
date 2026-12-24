// GPU-driven culling: one thread per (draw, view). Dispatched with one group row per
// view (SV_GroupID.y = view index). Visible draws are appended to their bucket inside the
// view's region of SceneGlobals.commands as VkDrawIndexedIndirectCommand, and the bucket's
// counter (read by vkCmdDrawIndexedIndirectCount) is incremented atomically.
//
// Views: 0 is the camera; then shadow maps (sun cascades, spot lights), which skip
// blended and transmissive draws and draws that do not cast shadows (and, in split maps,
// the moving or the resting casters); then, with
// caustics, the caustic view, which skips blended draws and opaque non-casters but keeps
// transmissive draws (the photon emitters); then the faces of reflection probe captures,
// which skip blended and transmissive draws but keep non-casters.
//
// Occlusion culling (SceneView::occlusionCulling) splits the camera's draws in two:
//
//   csCull       draws of the depth prepass whose bounds the depth pyramid of the last frame,
//                seen from where the camera was, does not hide go to view 0. The others in
//                the frustum are marked (occlusionMarks) and wait. The prepass draws view 0
//   csPyramid    the farthest depth of each 4 x 4 pixels of that prepass, then of each 2 x 2 of
//                the level above
//   csCullLate   tests the draws that wait against it, seen from the camera now, and appends
//                those not hidden to the late view, which a second prepass draws; blended
//                and transmissive draws are tested here only
//
// So a draw is left out only when something drawn this frame covers it, however the camera
// or the objects moved.

import iroha.bindless;
import iroha.scene;

static const uint CULL_OCCLUSION = 1u << 0;    // split the camera's draws
static const uint CULL_HISTORY = 1u << 1;      // the pyramid holds the last frame
static const uint CULL_ORTHOGRAPHIC = 1u << 2; // of the camera below
static const uint CULL_OPAQUE = 1u << 3;       // the depth prepass has the opaque buckets
static const uint CULL_MASKED = 1u << 4;       // and the masked ones

/// The camera to test from: the last frame's for csCull, this frame's for csCullLate.
struct CullPush {
    SceneGlobals* globals;
    float* pyramid;
    float4 viewRows[3]; // world to view, without translation in the 4th row
    float4 proj;        // ndc = xy * (view xy / distance, or view xy if orthographic) + zw, jittered
    float2 depth;       // depth = y / distance - x, orthographic: y - x * distance
    uint2 size;         // the depth buffer's
    uint levels;
    uint flags;         // CULL_*
    uint lateView;
    uint pad;
};

struct PyramidPush {
    float* pyramid;
    uint source;        // level 0: the sampled depth buffer
    uint level;
    uint2 sourceSize;
    uint2 targetSize;
    uint sourceOffset;  // of the level above, in floats
    uint targetOffset;
};

[[vk::push_constant]] ConstantBuffer<CullPush> gPush;
[[vk::push_constant]] ConstantBuffer<PyramidPush> gPyramidPush;

[shader("compute")]
[numthreads(8, 8, 1)]
void csPyramid(uint3 id: SV_DispatchThreadID) {
    PyramidPush pc = gPyramidPush;
    if (any(id.xy >= pc.targetSize)) return;
    uint2 last = pc.sourceSize - 1;
    float d = 1.0;
    if (pc.level == 0) {
        for (uint y = 0; y < 4; ++y) {
            for (uint x = 0; x < 4; ++x) d = min(d, loadTexture2D(pc.source, int2(min(id.xy * 4 + uint2(x, y), last))).r);
        }
    } else {
        for (uint k = 0; k < 4; ++k) {
            uint2 p = min(id.xy * 2 + uint2(k & 1, k >> 1), last);
            d = min(d, pc.pyramid[pc.sourceOffset + p.y * pc.sourceSize.x + p.x]);
        }
    }
    pc.pyramid[pc.targetOffset + id.y * pc.targetSize.x + id.x] = d;
}

/// Where a circle at `x` to the side and `d` ahead, radius r < d, begins and ends as seen
/// from the origin: side / ahead of its two tangents.
float2 tangents(float x, float d, float r) {
    float s = r * sqrt(max(x * x + d * d - r * r, 0.0));
    return float2(x * d - s, x * d + s) / (d * d - r * r);
}

/// Whether the pyramid hides a sphere: at every pixel it can touch, something is nearer than its
/// nearest point. False when in doubt (around the camera, off the screen).
bool occluded(float3 center, float radius) {
    CullPush pc = gPush;
    float4 h = float4(center, 1.0);
    float3 v = float3(dot(pc.viewRows[0], h), dot(pc.viewRows[1], h), -dot(pc.viewRows[2], h));
    bool ortho = (pc.flags & CULL_ORTHOGRAPHIC) != 0;
    float ahead = v.z - radius;
    float2 sx, sy;
    float nearest;
    if (ortho) {
        sx = v.x + float2(-radius, radius);
        sy = v.y + float2(-radius, radius);
        nearest = pc.depth.y - pc.depth.x * ahead;
    } else {
        if (ahead <= 1e-3) return false;
        sx = tangents(v.x, v.z, radius);
        sy = tangents(v.y, v.z, radius);
        nearest = pc.depth.y / ahead - pc.depth.x;
    }
    float2 a = float2(sx.x, sy.x) * pc.proj.xy + pc.proj.zw;
    float2 b = float2(sx.y, sy.y) * pc.proj.xy + pc.proj.zw;
    // In pixels, one more on each side for rounding.
    float2 lo = (min(a, b) * 0.5 + 0.5) * float2(pc.size) - 1.0;
    float2 hi = (max(a, b) * 0.5 + 0.5) * float2(pc.size) + 1.0;
    if (any(hi < 0.0) || any(lo >= float2(pc.size)) || !all(isfinite(lo + hi))) return false;
    uint2 last = pc.size - 1;
    uint2 first = min(uint2(max(lo, 0.0)), last) / 4;
    uint2 end = uint2(min(hi, float2(last))) / 4;
    // The finest level where at most 4 x 4 texels cover it.
    uint level = 0, offset = 0;
    uint2 size = (pc.size + 3) / 4;
    while (level + 1 < pc.levels && any((end >> level) - (first >> level) > 3)) {
        offset += size.x * size.y;
        size = (size + 1) / 2;
        ++level;
    }
    first >>= level;
    end >>= level;
    for (uint y = first.y; y <= end.y; ++y) {
        for (uint x = first.x; x <= end.x; ++x) {
            if (nearest * 1.0005 >= pc.pyramid[offset + y * size.x + x]) return false;
        }
    }
    return true;
}

/// One uint per draw after the commands of all views: 1 = the late pass decides.
uint* occlusionMarks(SceneGlobals* g) {
    return (uint*)(g.commands + g.viewCount * g.drawCount);
}

float boundsRadius(GpuDraw draw, GpuMaterial* material) {
    return (draw.boundsSphere.w + material.displacementBound + windBound(material, draw)) * maxScale(draw);
}

uint bucketOf(GpuMaterial* material) {
    return ((material.flags & MATERIAL_TRANSMISSIVE) != 0 ? BUCKET_TRANSMISSIVE : material.alphaMode * 2) +
           ((material.flags & MATERIAL_DOUBLE_SIDED) != 0 ? 1 : 0);
}

void append(SceneGlobals* g, uint commandBase, uint countBase, uint bucket, GpuDraw draw, uint index) {
    uint slot;
    InterlockedAdd(g.counts[countBase + bucket], 1u, slot);
    // Each draw lands in a bucket at most once per view, so slot < bucket size always holds.

    DrawCommand cmd;
    cmd.indexCount = draw.indexCount;
    cmd.instanceCount = 1;
    cmd.firstIndex = draw.firstIndex;
    cmd.vertexOffset = 0;
    cmd.firstInstance = index;
    g.commands[commandBase + g.bucketOffset[bucket] + slot] = cmd;
}

bool sphereVisible(GpuView view, float3 center, float radius) {
    for (uint p = 0; p < 6; ++p) {
        if (p == 4 && (view.flags & VIEW_NO_NEAR) != 0) continue;
        float4 plane = view.frustum[p];
        if (dot(plane.xyz, center) + plane.w < -radius) return false;
    }
    return true;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csCull(uint3 id: SV_DispatchThreadID) {
    SceneGlobals* g = gPush.globals;
    uint index = id.x;
    uint viewIndex = id.y;
    if (index >= g.drawCount || viewIndex >= g.viewCount) return;
    bool split = viewIndex == 0 && (gPush.flags & CULL_OCCLUSION) != 0;
    if (split) occlusionMarks(g)[index] = 0;

    GpuView view = g.views[viewIndex];
    GpuDraw draw = g.draws[index];
    bool shadowView = (view.flags & VIEW_SHADOW) != 0;
    bool causticView = (view.flags & VIEW_CAUSTIC) != 0;
    bool probeView = (view.flags & VIEW_PROBE) != 0;
    GpuMaterial* material = g.materials + materialIndex(draw);
    bool transmissive = (material.flags & MATERIAL_TRANSMISSIVE) != 0;
    if (shadowView && (draw.material & DRAW_NO_SHADOW) != 0) return;
    // Split shadow maps: the resting casters and the moving ones are drawn apart.
    if ((view.flags & ((draw.material & DRAW_MOVING) != 0 ? VIEW_RESTING : VIEW_MOVING)) != 0) return;
    if ((shadowView || probeView) && (material.alphaMode == ALPHA_BLEND || transmissive)) return;
    if (causticView && (material.alphaMode == ALPHA_BLEND || (!transmissive && (draw.material & DRAW_NO_SHADOW) != 0))) {
        return;
    }

    if ((view.flags & VIEW_NO_CULL) == 0) {
        float3 center = transformPoint(draw, draw.boundsSphere.xyz);
        float radius = boundsRadius(draw, material);
        if (!sphereVisible(view, center, radius)) return;
        // Shadow casters too small for the map: narrower than ShadowSettings::minCasterTexels
        // where they are closest to the light (a texel's size grows with distance from a
        // spot or point light).
        if (shadowView) {
            float nearest = view.eye.w > 0.5 ? max(length(center - view.eye.xyz) - radius, 0.0) : 1.0;
            if (2.0 * radius < view.origin.w * view.texelSize * nearest) return;
        }
    }

    uint bucket = bucketOf(material);
    if (split) {
        bool prepass = bucket < 2 ? (gPush.flags & CULL_OPAQUE) != 0 : bucket < 4 && (gPush.flags & CULL_MASKED) != 0;
        if (!prepass || ((gPush.flags & CULL_HISTORY) != 0 &&
                         occluded(transformPoint(draw, draw.boundsSphere.xyz), boundsRadius(draw, material)))) {
            occlusionMarks(g)[index] = 1;
            return;
        }
    }
    append(g, view.commandBase, view.countBase, bucket, draw, index);
}

/// One thread per draw: those csCull left, against what the prepass drew.
[shader("compute")]
[numthreads(64, 1, 1)]
void csCullLate(uint3 id: SV_DispatchThreadID) {
    SceneGlobals* g = gPush.globals;
    uint index = id.x;
    if (index >= g.drawCount || occlusionMarks(g)[index] == 0) return;
    GpuDraw draw = g.draws[index];
    GpuMaterial* material = g.materials + materialIndex(draw);
    uint commandBase = g.views[gPush.lateView].commandBase;
    uint countBase = g.views[gPush.lateView].countBase;
    if (occluded(transformPoint(draw, draw.boundsSphere.xyz), boundsRadius(draw, material))) {
        InterlockedAdd(g.counts[countBase + COUNT_STRIDE], 1u); // statistics, after the last view's counts
        return;
    }
    append(g, commandBase, countBase, bucketOf(material), draw, index);
}
