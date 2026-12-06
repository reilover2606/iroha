// GPU-driven culling: one thread per draw. Visible draws are appended to their bucket's
// region of SceneGlobals.commands as VkDrawIndexedIndirectCommand, and the bucket's count
// (read by vkCmdDrawIndexedIndirectCount) is incremented atomically.

import iroha.scene;

[[vk::push_constant]] ConstantBuffer<ScenePush> gPush;

bool sphereVisible(SceneGlobals* g, float3 center, float radius) {
    for (uint p = 0; p < 6; ++p) {
        float4 plane = g.frustum[p];
        if (dot(plane.xyz, center) + plane.w < -radius) return false;
    }
    return true;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csCull(uint3 id: SV_DispatchThreadID) {
    SceneGlobals* g = gPush.globals;
    uint index = id.x;
    if (index >= g.drawCount) return;

    GpuDraw draw = g.draws[index];
    if ((g.flags & SCENE_CULLING) != 0) {
        float3 center = transformPoint(draw, draw.boundsSphere.xyz);
        float radius = draw.boundsSphere.w * maxScale(draw);
        if (!sphereVisible(g, center, radius)) return;
    }

    GpuMaterial* material = g.materials + draw.material;
    uint bucket = material.alphaMode * 2 + ((material.flags & MATERIAL_DOUBLE_SIDED) != 0 ? 1 : 0);

    uint slot;
    InterlockedAdd(g.counts[bucket], 1u, slot);
    if (slot >= g.bucketCapacity) return;

    DrawCommand cmd;
    cmd.indexCount = draw.indexCount;
    cmd.instanceCount = 1;
    cmd.firstIndex = draw.firstIndex;
    cmd.vertexOffset = 0;
    cmd.firstInstance = index;
    g.commands[bucket * g.bucketCapacity + slot] = cmd;
}
