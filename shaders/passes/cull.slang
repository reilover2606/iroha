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

import iroha.scene;

[[vk::push_constant]] ConstantBuffer<ScenePush> gPush;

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
        float radius = (draw.boundsSphere.w + material.displacementBound + windBound(material, draw)) * maxScale(draw);
        if (!sphereVisible(view, center, radius)) return;
        // Shadow casters too small for the map: narrower than ShadowSettings::minCasterTexels
        // where they are closest to the light (a texel's size grows with distance from a
        // spot or point light).
        if (shadowView) {
            float nearest = view.eye.w > 0.5 ? max(length(center - view.eye.xyz) - radius, 0.0) : 1.0;
            if (2.0 * radius < view.origin.w * view.texelSize * nearest) return;
        }
    }

    uint bucket = (transmissive ? BUCKET_TRANSMISSIVE : material.alphaMode * 2) +
                  ((material.flags & MATERIAL_DOUBLE_SIDED) != 0 ? 1 : 0);
    uint slot;
    InterlockedAdd(g.counts[view.countBase + bucket], 1u, slot);
    // Each draw lands in a bucket at most once per view, so slot < bucket size always holds.

    DrawCommand cmd;
    cmd.indexCount = draw.indexCount;
    cmd.instanceCount = 1;
    cmd.firstIndex = draw.firstIndex;
    cmd.vertexOffset = 0;
    cmd.firstInstance = index;
    g.commands[view.commandBase + g.bucketOffset[bucket] + slot] = cmd;
}
