// Copies a depth buffer into an R32F storage image, for passes that read the depth
// while it is still the bound depth attachment (the ocean's water depth under its
// surface, GpuScene's "scene: refraction depth"). A compute copy rather than a transfer:
// the depth target needs no TRANSFER_SRC usage.

import iroha.common;
import iroha.bindless;

struct DepthCopyPush {
    uint source; // sampled: the depth buffer
    uint target; // storage: R32F, the same size
    uint2 size;
};

[[vk::push_constant]] ConstantBuffer<DepthCopyPush> gPush;

[shader("compute")]
[numthreads(8, 8, 1)]
void csCopyDepth(uint3 id: SV_DispatchThreadID) {
    DepthCopyPush pc = gPush;
    if (any(id.xy >= pc.size)) return;
    float d = loadTexture2D(pc.source, int2(id.xy)).r;
    storeImage2D(pc.target, id.xy, float4(d, 0.0, 0.0, 0.0));
}
