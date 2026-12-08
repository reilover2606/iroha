// GPU skinning (GpuScene's "scene: skinning"): poses a skinned instance's vertices with
// its joint matrices and writes them into the instance's own range of the scene vertex
// buffer, which its draw reads instead of the mesh's bind pose. Every scene pass (camera,
// shadow maps, caustics) then sees the posed geometry. A second range receives the
// positions under last frame's joint matrices, for velocity.
//
// Each joint matrix takes a vertex from mesh space to the posed mesh space (the
// instance's object space): inverse(meshWorld) * jointWorld * inverseBindMatrix. A
// vertex blends up to four of them by its weights (linear blend skinning).

import iroha.scene;

struct SkinVertex {     // assets::SkinVertex
    uint joints01;      // joint 0 in the low 16 bits, joint 1 in the high
    uint joints23;
    float4 weights;
};

struct SkinPush {
    Vertex* vertices;   // the scene vertex buffer
    SkinVertex* skin;   // the mesh's joint influences, one per bind-pose vertex
    float4* palette;    // joint matrices, three rows each (3x4, row-major)
    uint source;        // first bind-pose vertex
    uint target;        // first posed vertex
    uint prevTarget;    // first previous-frame vertex (positions only)
    uint count;
    uint pose;          // first row of this frame's joint matrices in `palette`
    uint prevPose;      // first row of last frame's
    uint jointCount;
    uint pad;
};

[[vk::push_constant]] ConstantBuffer<SkinPush> gPush;

/// The weighted sum of the vertex's joint matrices (rows), or identity rows when it has
/// no weight (the vertex keeps its bind pose).
void blendJoints(SkinPush pc, SkinVertex s, uint pose, out float4 r0, out float4 r1, out float4 r2) {
    uint joints[4] = { s.joints01 & 0xFFFF, s.joints01 >> 16, s.joints23 & 0xFFFF, s.joints23 >> 16 };
    r0 = float4(0.0);
    r1 = float4(0.0);
    r2 = float4(0.0);
    float total = 0.0;
    for (uint k = 0; k < 4; ++k) {
        float w = s.weights[k];
        if (w <= 0.0 || joints[k] >= pc.jointCount) continue;
        float4* m = pc.palette + pose + joints[k] * 3;
        r0 += w * m[0];
        r1 += w * m[1];
        r2 += w * m[2];
        total += w;
    }
    if (total <= 1e-6) {
        r0 = float4(1.0, 0.0, 0.0, 0.0);
        r1 = float4(0.0, 1.0, 0.0, 0.0);
        r2 = float4(0.0, 0.0, 1.0, 0.0);
        return;
    }
    // Renormalize (weights of joints the skin lacks were skipped).
    r0 /= total;
    r1 /= total;
    r2 /= total;
}

float3 applyPoint(float4 r0, float4 r1, float4 r2, float3 p) {
    float4 h = float4(p, 1.0);
    return float3(dot(r0, h), dot(r1, h), dot(r2, h));
}

float3 applyDirection(float4 r0, float4 r1, float4 r2, float3 v) {
    return float3(dot(r0.xyz, v), dot(r1.xyz, v), dot(r2.xyz, v));
}

float3 safeNormalize(float3 v, float3 fallback) {
    float len2 = dot(v, v);
    return len2 > 1e-20 ? v * rsqrt(len2) : fallback;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csSkin(uint3 id: SV_DispatchThreadID) {
    SkinPush pc = gPush;
    if (id.x >= pc.count) return;
    Vertex v = pc.vertices[pc.source + id.x];
    SkinVertex s = pc.skin[id.x];

    float4 r0, r1, r2;
    blendJoints(pc, s, pc.pose, r0, r1, r2);
    Vertex o = v;
    o.position = applyPoint(r0, r1, r2, v.position);
    // The blended 3x3 rather than its inverse transpose: exact for rotations and uniform
    // scale, which is what joints carry in practice.
    o.normal = safeNormalize(applyDirection(r0, r1, r2, v.normal), v.normal);
    o.tangent = float4(safeNormalize(applyDirection(r0, r1, r2, v.tangent.xyz), v.tangent.xyz), v.tangent.w);
    pc.vertices[pc.target + id.x] = o;

    float4 p0, p1, p2;
    blendJoints(pc, s, pc.prevPose, p0, p1, p2);
    pc.vertices[pc.prevTarget + id.x].position = applyPoint(p0, p1, p2, v.position);
}
