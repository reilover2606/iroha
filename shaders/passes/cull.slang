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
// Meshes that are split into clusters (GpuDraw.clusters) take one more step, csClusters after each of
// the two: a draw that passes becomes tasks of up to 64 clusters, and each cluster is tested by its
// own bounds and by where its triangles face. Clusters that the last frame hides wait for the late step
// like draws. Visible neighbors go into one command. A bucket has room for so many commands
// of clusters; a draw that finds none left is drawn as a whole, so nothing is ever missing.
//
// Clusters come in detail levels: groups of neighbors, simplified together, are the clusters of the next one.
// A cluster is drawn where the error of its own group goes unseen (GpuView.detail) and that of the group that takes
// its place does not. Both are tested by the group's sphere, not the cluster's, so all its clusters agree, and the
// error of a coarser group is never the smaller one: every place of a mesh is drawn once, without gaps.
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
static const uint CULL_CLUSTERS = 1u << 5;     // cluster by cluster
static const uint CULL_LATE = 1u << 6;         // csClusters: the tasks of the late step

/// Up to 64 clusters of a draw.
struct ClusterTask {
    uint draw;
    uint view;
    uint first;
    uint mask[2]; // of the 64, which ones
};

/// How many tasks there are, and the groups to dispatch for them: rows of TASK_ROW.
struct ClusterWork {
    uint groups[3];
    uint count;
};
static const uint TASK_ROW = 128;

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
    uint marks;         // where the occlusion marks are, in commands
    ClusterWork* work;  // [2], then the tasks
    uint lateTasks;     // the first task of the late step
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
    return (uint*)(g.commands + gPush.marks);
}

float boundsRadius(GpuDraw draw, GpuMaterial* material) {
    return (draw.boundsSphere.w + material.displacementBound + windBound(material, draw)) * maxScale(draw);
}

uint bucketOf(GpuMaterial* material) {
    return ((material.flags & MATERIAL_TRANSMISSIVE) != 0 ? BUCKET_TRANSMISSIVE : material.alphaMode * 2) +
           ((material.flags & MATERIAL_DOUBLE_SIDED) != 0 ? 1 : 0);
}

/// Draw `indexCount` indices of a draw from `firstIndex` on. There is always room: for each draw as a
/// whole, and for as many clusters as were reserved.
void append(SceneGlobals* g, GpuView view, uint bucket, uint index, uint firstIndex, uint indexCount) {
    uint slot;
    InterlockedAdd(g.counts[view.countBase + bucket], 1u, slot);
    InterlockedAdd(g.counts[view.countBase + COUNT_TRIANGLES], indexCount / 3);

    DrawCommand cmd;
    cmd.indexCount = indexCount;
    cmd.instanceCount = 1;
    cmd.firstIndex = firstIndex;
    cmd.vertexOffset = 0;
    cmd.firstInstance = index;
    uint start = view.commandBase + g.bucketOffset[bucket];
    for (uint b = 0; b < min(bucket, 4); ++b) start += view.clusterCommands[b];
    g.commands[start + slot] = cmd;
}

ClusterTask* clusterTasks(bool late) {
    return (ClusterTask*)(gPush.work + 2) + (late ? gPush.lateTasks : 0);
}

void addTask(ClusterTask task, bool late) {
    ClusterWork* work = gPush.work + (late ? 1 : 0);
    uint slot;
    InterlockedAdd(work.count, 1u, slot);
    if (slot % TASK_ROW == 0) InterlockedAdd(work.groups[1], 1u);
    clusterTasks(late)[slot] = task;
}

/// Whether the error of a group goes unseen: it is not larger than `detail` at the place of its sphere that is
/// nearest to the viewer.
bool unseen(GpuView view, GpuDraw draw, float detail, GpuClusterGroup group) {
    float4 sphere = group.sphere;
    float error = (view.flags & VIEW_SHADOW) != 0 ? group.error : group.shadingError;
    float scale = maxScale(draw);
    float d = view.eye.w > 0.5 ? max(length(transformPoint(draw, sphere.xyz) - view.eye.xyz) - sphere.w * scale, 0.0) : 1.0;
    return error * scale <= detail * d;
}

/// How far the material moves vertices. Then only the original triangles will do.
float movedBy(GpuDraw draw, GpuMaterial* material) {
    return material.displacementBound + windBound(material, draw);
}

/// The clusters that a view may need: of all levels where some are neither too coarse nor too fine.
uint2 clusterRange(GpuView view, GpuDraw draw, GpuMaterial* material, GpuClusterHeader* header) {
    GpuClusterLevel* levels = (GpuClusterLevel*)(header + 1);
    float detail = movedBy(draw, material) == 0.0 ? view.detail : 0.0;
    float scale = maxScale(draw);
    bool shape = (view.flags & VIEW_SHADOW) != 0;
    float2 reach = 1.0; // the least and the most distance of a group
    if (view.eye.w > 0.5) {
        float d = length(transformPoint(draw, header.sphere.xyz) - view.eye.xyz);
        float r = header.sphere.w * scale + 1e-4 * d;
        reach = float2(max(d - r, 0.0), d + r);
    }
    uint first = ~0u, end = 0;
    for (uint i = 0; i < header.levels; ++i) {
        float least = shape ? levels[i].minError : levels[i].minShadingError;
        float most = shape ? levels[i].maxError : levels[i].maxShadingError;
        if (least * scale > detail * reach.y || most * scale <= detail * reach.x) continue;
        first = min(first, levels[i].firstCluster);
        end = levels[i].firstCluster + levels[i].clusterCount;
    }
    return uint2(first, end);
}

/// A draw that is visible: as a whole, or as tasks for its clusters if there is room for their commands.
void appendDraw(SceneGlobals* g, GpuView view, uint viewIndex, uint bucket, GpuDraw draw, uint index, bool late) {
    InterlockedAdd(g.counts[view.countBase + COUNT_DRAWS + bucket], 1u);
    uint room = bucket < 4 ? view.clusterCommands[bucket] : 0;
    if (room > 0 && draw.clusters != 0 && (gPush.flags & CULL_CLUSTERS) != 0) {
        uint2 range = clusterRange(view, draw, g.materials + materialIndex(draw), (GpuClusterHeader*)(g.vertices + (draw.clusters - 1)));
        uint count = range.y - range.x;
        // The late view shares the camera's count: a cluster is in one of them.
        uint reserved;
        uint counter = (late ? 0 : view.countBase) + COUNT_RESERVED + bucket;
        InterlockedAdd(g.counts[counter], count, reserved);
        if (reserved < room && count <= room - reserved) {
            for (uint first = 0; first < count; first += 64) {
                uint n = min(count - first, 64);
                ClusterTask task;
                task.draw = index;
                task.view = viewIndex;
                task.first = range.x + first;
                task.mask[0] = n >= 32 ? ~0u : (1u << n) - 1;
                task.mask[1] = n >= 64 ? ~0u : n > 32 ? (1u << (n - 32)) - 1 : 0;
                addTask(task, late);
            }
            return;
        }
        InterlockedAdd(g.counts[counter], 0u - count);
    }
    append(g, view, bucket, index, draw.firstIndex, draw.indexCount);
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
    if (!shadowView && !causticView && !probeView && (draw.material & DRAW_NO_CAMERA) != 0) return;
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
    appendDraw(g, view, viewIndex, bucket, draw, index, false);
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
    GpuView view = g.views[gPush.lateView];
    if (occluded(transformPoint(draw, draw.boundsSphere.xyz), boundsRadius(draw, material))) {
        InterlockedAdd(g.counts[view.countBase + COUNT_STRIDE], 1u); // statistics, after the last view's counts
        return;
    }
    appendDraw(g, view, gPush.lateView, bucketOf(material), draw, index, true);
}

/// The viewer in a draw's object space, scaled: w = 1 its position, w = 0 the direction toward it.
/// Which side of a triangle it is on is the same there, whatever the scale.
float4 objectEye(GpuDraw draw, float4 eye) {
    float3 v = eye.w > 0.5 ? eye.xyz - float3(draw.model[0].w, draw.model[1].w, draw.model[2].w) : eye.xyz;
    return float4(draw.normalMatrix[0].xyz * v.x + draw.normalMatrix[1].xyz * v.y + draw.normalMatrix[2].xyz * v.z, eye.w);
}

/// Whether all triangles of a cluster face away from the viewer. A little is left for rounding.
bool facesAway(GpuCluster c, float4 eye) {
    if (c.coneCutoff >= 1.0) return false;
    float3 d = eye.w > 0.5 ? c.center - eye.xyz : -eye.xyz;
    float reach = eye.w > 0.5 ? c.radius : 0.0;
    return dot(d, c.coneAxis) >= (c.coneCutoff + 1e-3) * length(d) + reach;
}

/// Whether triangles that face away from the viewer are not drawn: not in shadow maps, which draw both
/// sides, nor if the material is double-sided. Mirrored objects turn them round.
bool backFacesCulled(GpuView view, GpuDraw draw, GpuMaterial* material) {
    return (material.flags & MATERIAL_DOUBLE_SIDED) == 0 && (view.flags & (VIEW_SHADOW | VIEW_CAUSTIC)) == 0 &&
           dot(cross(draw.model[0].xyz, draw.model[1].xyz), draw.model[2].xyz) > 0.0;
}

groupshared uint gsVisible[2]; // clusters to draw
groupshared uint gsHidden[2];  // clusters for the late step

bool visibleBit(uint i) {
    return i < 64 && ((gsVisible[i >> 5] >> (i & 31)) & 1) != 0;
}

/// One group per task, one thread per cluster.
[shader("compute")]
[numthreads(64, 1, 1)]
void csClusters(uint3 group: SV_GroupID, uint i: SV_GroupIndex) {
    SceneGlobals* g = gPush.globals;
    bool late = (gPush.flags & CULL_LATE) != 0;
    uint taskIndex = group.y * TASK_ROW + group.x;
    if (taskIndex >= gPush.work[late ? 1 : 0].count) return;
    if (i < 2) {
        gsVisible[i] = 0;
        gsHidden[i] = 0;
    }
    GroupMemoryBarrierWithGroupSync();

    ClusterTask task = clusterTasks(late)[taskIndex];
    GpuView view = g.views[task.view];
    GpuDraw draw = g.draws[task.draw];
    GpuMaterial* material = g.materials + materialIndex(draw);
    uint bucket = bucketOf(material);
    GpuClusterHeader* header = (GpuClusterHeader*)(g.vertices + (draw.clusters - 1));
    GpuCluster* clusters = (GpuCluster*)(header + header.firstCluster) + task.first;
    GpuClusterGroup* groups = (GpuClusterGroup*)(header + header.firstGroup);
    if (((task.mask[i >> 5] >> (i & 31)) & 1) != 0) {
        GpuCluster c = clusters[i];
        float3 center = transformPoint(draw, c.center);
        float moved = movedBy(draw, material);
        float radius = (c.radius + moved) * maxScale(draw);
        float detail = moved == 0.0 ? view.detail : 0.0;
        bool visible = unseen(view, draw, detail, groups[c.group]) && !unseen(view, draw, detail, groups[c.coarser]) &&
                       sphereVisible(view, center, radius);
        if (visible && moved == 0.0 && backFacesCulled(view, draw, material)) visible = !facesAway(c, objectEye(draw, view.eye));
        if (visible) {
            bool camera = late || (task.view == 0 && (gPush.flags & CULL_OCCLUSION) != 0);
            bool hidden = camera && (late || (gPush.flags & CULL_HISTORY) != 0) && occluded(center, radius);
            uint bit = 1u << (i & 31);
            if (!hidden) InterlockedOr(gsVisible[i >> 5], bit);
            else if (!late) InterlockedOr(gsHidden[i >> 5], bit);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // The first cluster of each run of visible ones draws them all: their indices follow one another.
    if (visibleBit(i) && (i == 0 || !visibleBit(i - 1))) {
        uint end = i + 1;
        while (visibleBit(end)) ++end;
        uint first = clusters[i].firstIndex;
        uint last = clusters[end - 1].firstIndex + clusters[end - 1].indexCount;
        append(g, view, bucket, task.draw, draw.firstIndex + first, last - first);
        InterlockedAdd(g.counts[view.countBase + COUNT_CLUSTERS], end - i);
    }
    if (i == 0 && (gsHidden[0] | gsHidden[1]) != 0) {
        task.view = gPush.lateView;
        task.mask[0] = gsHidden[0];
        task.mask[1] = gsHidden[1];
        addTask(task, true);
    }
}
