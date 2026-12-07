// Shadow-map passes: depth only, drawn per shadow view (gPush.view) from the same
// indirect commands as the camera. Alpha-masked materials run psShadowMasked. Point
// lights render their six cube faces in one layered pass: the *Layered vertex shaders
// write to face gPush.layer, one face's draws (its own culled view) at a time.

import iroha.bindless;
import iroha.scene;

[[vk::push_constant]] ConstantBuffer<ScenePush> gPush;

[shader("vertex")]
float4 vsShadow(uint vertexId: SV_VertexID, uint drawIndex: SV_StartInstanceLocation) : SV_Position {
    SceneGlobals* g = gPush.globals;
    GpuDraw draw = g.draws[drawIndex];
    Vertex v = g.vertices[draw.baseVertex + vertexId];
    return mul(g.views[gPush.view].viewProj, float4(transformPoint(draw, displacedPosition(g, draw, v)), 1.0));
}

struct LayeredVaryings {
    float4 position : SV_Position;
    uint layer : SV_RenderTargetArrayIndex;
};

[shader("vertex")]
LayeredVaryings vsShadowLayered(uint vertexId: SV_VertexID, uint drawIndex: SV_StartInstanceLocation) {
    LayeredVaryings o;
    o.position = vsShadow(vertexId, drawIndex);
    o.layer = gPush.layer;
    return o;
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
    o.position = mul(g.views[gPush.view].viewProj, float4(transformPoint(draw, displacedPosition(g, draw, v)), 1.0));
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

struct MaskedLayeredVaryings {
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
    nointerpolation uint drawIndex : DRAW_INDEX;
    uint layer : SV_RenderTargetArrayIndex;
};

[shader("vertex")]
MaskedLayeredVaryings vsShadowMaskedLayered(uint vertexId: SV_VertexID, uint drawIndex: SV_StartInstanceLocation) {
    MaskedVaryings m = vsShadowMasked(vertexId, drawIndex);
    MaskedLayeredVaryings o;
    o.position = m.position;
    o.uv = m.uv;
    o.drawIndex = m.drawIndex;
    o.layer = gPush.layer;
    return o;
}
