// Rays into the scene's acceleration structure (GpuGi.tlas): what passes/gi.slang and
// passes/ray_reflections.slang share. Needs VK_KHR_ray_query, so nothing else may import it.
module rays;

import iroha.common;
import iroha.bindless;
import iroha.scene;

// Which instances a ray meets (RayScene::kMask...).
public static const uint MASK_VISIBLE = 1u;           // what the light of global illumination bounces off
public static const uint MASK_SHADOW = 2u;            // the shadow casters of them
public static const uint MASK_REFLECTED = 4u;         // what reflections show
public static const uint MASK_REFLECTED_SHADOW = 8u;  // the shadow casters of them

public uint pcg(inout uint state) {
    state = state * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28) + 4u)) ^ state) * 277803737u;
    return (word >> 22) ^ word;
}

public float random(inout uint state) { return float(pcg(state) >> 8) * (1.0 / 16777216.0); }

/// A texture at a mip of about `texels` a side: what a ray sees is a wide average anyway.
public float4 sampleCoarse(uint packed, float2 uv, float texels, float4 fallback) {
    if (packed == NO_TEXTURE) return fallback;
    uint2 size = textureSize2D(textureIndex(packed));
    float lod = max(log2(float(max(size.x, size.y)) / texels), 0.0);
    return sampleTexture2DLevel(textureIndex(packed), samplerIndex(packed), uv, lod);
}

/// The three vertices of a triangle of draw `drawIndex`.
public void triangleOf(SceneGlobals* g, GpuDraw draw, uint primitive, out Vertex v[3]) {
    uint* indices = g.gi.indices + (draw.firstIndex + primitive * 3);
    [unroll]
    for (uint k = 0; k < 3; ++k) v[k] = g.vertices[draw.baseVertex + indices[k]];
}

/// The alpha test of masked materials.
public bool candidateSolid(SceneGlobals* g, uint drawIndex, uint primitive, float2 bary, float texels) {
    GpuDraw draw = g.draws[drawIndex];
    GpuMaterial* m = g.materials + materialIndex(draw);
    float alpha = m.baseColorFactor.a;
    if (m.baseColorTexture != NO_TEXTURE) {
        Vertex v[3];
        triangleOf(g, draw, primitive, v);
        float2 uv = v[0].uv * (1.0 - bary.x - bary.y) + v[1].uv * bary.x + v[2].uv * bary.y;
        alpha *= sampleCoarse(m.baseColorTexture, uv, texels, float4(1.0)).a;
    }
    return alpha >= m.alphaCutoff;
}

public struct Hit {
    public float t; // < 0: none
    public uint draw;
    public uint primitive;
    public float2 bary;
};

/// The acceleration structure at a device address. (Slang's own constructor also asks for the
/// ray tracing pipeline extension, which ray queries do not need.)
RaytracingAccelerationStructure accelerationStructure(uint64_t address) {
    return spirv_asm {
        OpExtension "SPV_KHR_ray_query";
        OpCapability RayQueryKHR;
        result:$$RaytracingAccelerationStructure = OpConvertUToAccelerationStructureKHR $address;
    };
}

public Hit traceRay(SceneGlobals* g, float3 origin, float3 direction, float tMin, float tMax, uint mask, uint flags,
                    float alphaTexels = 256.0) {
    RaytracingAccelerationStructure scene = accelerationStructure(g.gi.tlas);
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = tMin;
    ray.TMax = tMax;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene, flags, mask, ray);
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE &&
            candidateSolid(g, q.CandidateInstanceID(), q.CandidatePrimitiveIndex(), q.CandidateTriangleBarycentrics(), alphaTexels)) {
            q.CommitNonOpaqueTriangleHit();
        }
    }
    Hit h;
    h.t = -1.0;
    h.draw = 0;
    h.primitive = 0;
    h.bary = float2(0.0);
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        h.t = q.CommittedRayT();
        h.draw = q.CommittedInstanceID();
        h.primitive = q.CommittedPrimitiveIndex();
        h.bary = q.CommittedTriangleBarycentrics();
    }
    return h;
}

public float shadowRay(SceneGlobals* g, float3 origin, float3 direction, float distance, uint mask = MASK_SHADOW) {
    return traceRay(g, origin, direction, 0.0, distance, mask, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH).t < 0.0
               ? 1.0 : 0.0;
}

