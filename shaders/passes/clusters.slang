// Forward+ light assignment: one thread per cluster (CLUSTER_X x CLUSTER_Y screen tiles x
// CLUSTER_Z exponential depth slices). Each cluster's view-space bounding box is tested
// against the bounding sphere of every visible point and spot light; up to
// CLUSTER_MAX_LIGHTS light indices are stored per cluster.

import iroha.scene;
import iroha.lighting;

[[vk::push_constant]] ConstantBuffer<ScenePush> gPush;

// View-space position of NDC (x, y) at view depth d.
float3 viewPoint(SceneGlobals* g, float2 ndc, float d) {
    float4 p = g.projParams; // proj[0][0], proj[1][1], proj[3][0], proj[3][1]
    if ((g.flags & SCENE_ORTHOGRAPHIC) != 0) return float3((ndc.x - p.z) / p.x, (ndc.y - p.w) / p.y, -d);
    return float3(ndc.x * d / p.x, ndc.y * d / p.y, -d);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csClusterLights(uint3 id: SV_DispatchThreadID) {
    SceneGlobals* g = gPush.globals;
    uint cluster = id.x;
    if (cluster >= CLUSTER_COUNT) return;
    uint x = cluster % CLUSTER_X;
    uint y = (cluster / CLUSTER_X) % CLUSTER_Y;
    uint z = cluster / (CLUSTER_X * CLUSTER_Y);

    float dNear = z == 0 ? 0.0 : sliceDepth(g, z);
    float dFar = z + 1 == CLUSTER_Z ? 1e30 : sliceDepth(g, z + 1); // the last slice runs to infinity
    float2 ndc0 = float2(x, y) / float2(CLUSTER_X, CLUSTER_Y) * 2.0 - 1.0;
    float2 ndc1 = float2(x + 1, y + 1) / float2(CLUSTER_X, CLUSTER_Y) * 2.0 - 1.0;

    float3 lo = float3(1e30);
    float3 hi = float3(-1e30);
    for (uint c = 0; c < 8; ++c) {
        float2 ndc = float2((c & 1) != 0 ? ndc1.x : ndc0.x, (c & 2) != 0 ? ndc1.y : ndc0.y);
        float3 p = viewPoint(g, ndc, (c & 4) != 0 ? min(dFar, 1e6) : dNear);
        lo = min(lo, p);
        hi = max(hi, p);
    }
    lo.z = -dFar;
    hi.z = -dNear;

    uint count = 0;
    for (uint i = g.directionalCount; i < g.lightCount; ++i) {
        float4 sphere = lightBounds(g.lights[i]);
        float3 center = mul(g.view, float4(sphere.xyz, 1.0)).xyz;
        float3 closest = clamp(center, lo, hi);
        float3 d = center - closest;
        if (dot(d, d) > sphere.w * sphere.w) continue;
        if (count < CLUSTER_MAX_LIGHTS) g.clusterLights[cluster * CLUSTER_MAX_LIGHTS + count] = i;
        ++count;
    }
    g.clusterCounts[cluster] = count; // may exceed CLUSTER_MAX_LIGHTS (shown by the light-count view)
}
