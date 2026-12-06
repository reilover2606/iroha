// Shadow-map passes: depth only, drawn per shadow view (gPush.view) from the same
// indirect commands as the camera. Alpha-masked materials run psShadowMasked.

import iroha.bindless;
import iroha.scene;

[[vk::push_constant]] ConstantBuffer<ScenePush> gPush;

[shader("vertex")]
float4 vsShadow(uint vertexId: SV_VertexID, uint drawIndex: SV_StartInstanceLocation) : SV_Position {
    SceneGlobals* g = gPush.globals;
    GpuDraw draw = g.draws[drawIndex];
    Vertex v = g.vertices[draw.baseVertex + vertexId];
    return mul(g.views[gPush.view].viewProj, float4(transformPoint(draw, v.position), 1.0));
}

struct MaskedVaryings {
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
    nointerpolation uint drawIndex : DRAW_INDEX;
};

[shader("vertex")]
MaskedVaryings vsShadowMasked(uint vertexId: SV_VertexID, uint drawIndex: SV_StartInstanceLocation) {
    SceneGlobals* g = gPush.globals;
    GpuDraw draw = g.draws[drawIndex];
    Vertex v = g.vertices[draw.baseVertex + vertexId];
    MaskedVaryings o;
    o.position = mul(g.views[gPush.view].viewProj, float4(transformPoint(draw, v.position), 1.0));
    o.uv = v.uv;
    o.drawIndex = drawIndex;
    return o;
}

[shader("fragment")]
void psShadowMasked(MaskedVaryings i) {
    SceneGlobals* g = gPush.globals;
    GpuMaterial m = g.materials[materialIndex(g.draws[i.drawIndex])];
    float alpha = m.baseColorFactor.a;
    if (m.baseColorTexture != NO_TEXTURE) {
        alpha *= sampleTexture2D(textureIndex(m.baseColorTexture), samplerIndex(m.baseColorTexture), i.uv).a;
    }
    if (alpha < m.alphaCutoff) discard;
}
