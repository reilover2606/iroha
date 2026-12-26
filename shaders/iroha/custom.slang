// Custom surface shading: what an application's surface shader receives.
//
// An application shades its own materials by writing a module that defines one or both
// hook functions, says which with a define, and then includes the engine's mesh pass:
//
//   #define IROHA_CUSTOM_SURFACE // calls customSurface
//   #define IROHA_CUSTOM_COLOR   // calls customColor
//   import iroha.custom;
//
//   // Before lighting: change the surface (base color, roughness, normal, emissive, ...).
//   void customSurface(inout SurfaceData s, CustomSurface c) { ... }
//   // After lighting, before emission and fog: change the lit color (premultiplied by
//   // nothing; pre-exposed radiance, like the engine's).
//   float3 customColor(float3 color, SurfaceData s, CustomSurface c) { ... }
//
//   #include "passes/mesh.slang"
//
// GpuScene::setSurfaceShader("<that module>") then draws every mesh with it. The hooks run
// only for materials whose Material::customShader is not 0; c.shader tells them which of
// the application's shaders the material asked for. They run in every color pass (opaque,
// masked, blended, transmissive, OIT, and their subsurface and reflection variants), not
// in depth-only passes (shadow maps, caustic depth), so alpha testing and shadows keep
// using the base color's alpha and the geometry.
module custom;

__exported import iroha.common;
__exported import iroha.bindless;
__exported import iroha.scene;
import iroha.cloud_shadows;
__exported import iroha.pbr;

/// Everything the hooks know about the fragment besides the surface.
public struct CustomSurface {
    public uint shader;            // Material::customShader (never 0 here)
    public float4 params[2];       // Material::customParams
    public uint textures[4];       // Material::customTextures, packed (NO_TEXTURE = none)
    public float2 uv;              // texture coordinates (TEXCOORD_0)
    public float3 worldPos;
    public float3 geometricNormal; // world, unit, facing the viewer on double-sided back faces
    public float3 toEye;           // world, unit: from the surface toward the camera
    public float2 pixel;           // render target pixel (SV_Position.xy)
    public bool frontFace;
    public uint drawIndex;         // index into SceneGlobals.draws
    public uint materialIndex;     // index into SceneGlobals.materials
    public float time;             // SceneView::time (seconds)
    public SceneGlobals* globals;  // the frame's scene data (lights, camera, ...)
};

/// Sample custom texture `slot` (0..3) at `uv`, or `fallback` when the material has none.
public float4 customTexture(CustomSurface c, uint slot, float2 uv, float4 fallback = float4(1.0)) {
    uint packed = c.textures[slot];
    if (packed == NO_TEXTURE) return fallback;
    return sampleTexture2D(textureIndex(packed), samplerIndex(packed), uv);
}

/// The first directional light (usually the sun): its direction toward the light (world,
/// unit) and its pre-exposed color x intensity, as clouds let it through. False if the scene has none.
public bool customSunLight(CustomSurface c, out float3 toLight, out float3 radiance) {
    SceneGlobals* g = c.globals;
    toLight = float3(0.0, 1.0, 0.0);
    radiance = float3(0.0);
    if (g.directionalCount == 0) return false;
    GpuLight l = g.lights[0];
    toLight = -normalize(l.direction);
    radiance = l.color * cloudShadow(g, 0, c.worldPos);
    return true;
}
