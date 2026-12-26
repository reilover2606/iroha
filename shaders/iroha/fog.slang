// Volumetric fog shared by passes/fog.slang (froxel lighting and integration),
// passes/mesh.slang and passes/sky.slang (applying it).
//
// The froxel grid covers the view frustum from the camera to GpuFog.range. Depth slices
// are spaced quadratically: slice coordinate t in [0, 1] sits at view depth
// range * t^2, so near slices are thin (sharp shafts close by) and far ones thick.
// The integrated image holds, at slice z, the fog between the camera and the far
// boundary of the slice: rgb the light it scatters toward the camera, a the
// transmittance. Beyond range, the height fog continues analytically.
module fog;

import iroha.common;
import iroha.bindless;
import iroha.scene;
import iroha.cloud_shadows;

/// View depth of slice coordinate t (0..1).
public float fogSliceDepth(GpuFog* f, float t) { return f.range * t * t; }

/// Slice coordinate (0..1) of a view depth.
public float fogSliceCoord(GpuFog* f, float depth) { return sqrt(saturate(depth / f.range)); }

/// Henyey-Greenstein phase function (1/sr). `cosTheta` is the cosine of the scattering
/// angle: 1 when light keeps travelling toward the camera (looking into the light).
public float henyeyGreenstein(float cosTheta, float g) {
    float g2 = g * g;
    float denom = max(1.0 + g2 - 2.0 * g * cosTheta, 1e-4);
    return (1.0 - g2) / (4.0 * PI * denom * sqrt(denom));
}

/// Height fog extinction (1/m) at world height y: constant below baseHeight, then
/// exponential falloff.
public float heightFogDensity(GpuFog* f, float y) {
    return f.density * exp(-f.heightFalloff * max(y - f.baseHeight, 0.0));
}

/// Optical depth of the height fog along a straight segment from height ya to yb, of
/// length `len` meters.
public float heightFogOpticalDepth(GpuFog* f, float ya, float yb, float len) {
    if (f.density <= 0.0 || len <= 0.0) return 0.0;
    float h0 = f.baseHeight;
    float k = max(f.heightFalloff, 0.0);
    // Split at the base height: constant below it, exponential above it.
    float lo = min(ya, yb), hi = max(ya, yb);
    float dy = hi - lo;
    float below = 0.0;  // length below the base height
    float aboveLo = lo; // the part above starts here
    if (hi <= h0) return f.density * len;
    if (lo < h0) {
        float s = (h0 - lo) / max(dy, 1e-6);
        below = len * s;
        aboveLo = h0;
    }
    float aboveLen = len - below;
    float e0 = exp(-k * (aboveLo - h0));
    float x = k * (hi - aboveLo); // exponent range over the part above
    // Mean of exp over the part above: (e0 - e1) / x, with its limit e0 as x -> 0.
    float mean = x > 1e-4 ? e0 * (1.0 - exp(-x)) / x : e0 * (1.0 - 0.5 * x);
    return f.density * (below + aboveLen * mean);
}

/// Light of the directional lights and the ambient scattered toward the camera by a
/// unit of extinction of the height fog, without shadows (the analytic far fog). `dir`
/// is the view ray direction.
public float3 farFogRadiance(SceneGlobals* g, GpuFog* f, float3 dir) {
    float3 light = ambientAverage(g) * f.ambientScale;
    for (uint i = 0; i < g.directionalCount; ++i) {
        GpuLight l = g.lights[i];
        light += l.color * cloudShadowMean(g, i) * henyeyGreenstein(-dot(l.direction, dir), f.anisotropy);
    }
    return f.albedo * light;
}

/// Fog between the camera and a point: rgb the light scattered toward the camera, a
/// the transmittance. The point is at `rayLength` meters from `origin` (the camera, or
/// the pixel's point on the camera plane for orthographic views) along the normalized
/// direction `dir`, at depth `viewDepth` along the view axis and screen position `uv`
/// (0..1). For the sky, pass a huge rayLength and viewDepth. Apply with color * a + rgb.
public float4 evaluateFog(SceneGlobals* g, float2 uv, float3 origin, float3 dir, float rayLength, float viewDepth) {
    GpuFog* f = g.fog;
    if ((f.flags & FOG_ENABLED) == 0) return float4(0.0, 0.0, 0.0, 1.0);
    // Froxels: texel z holds the fog up to the far boundary of slice z, so the texel
    // for slice coordinate c is c - 1. In front of the first boundary, fade from no fog.
    float c = fogSliceCoord(f, viewDepth) * float(f.grid.z);
    float zw = (max(c - 1.0, 0.0) + 0.5) / float(f.grid.z);
    float4 near = sampleTexture3DLevel(f.integrated, SAMPLER_LINEAR_CLAMP, float3(uv, zw), 0.0);
    near = lerp(float4(0.0, 0.0, 0.0, 1.0), near, saturate(c));
    if (viewDepth <= f.range) return near;

    // Beyond the grid: analytic height fog from the end of the grid to the point (or to
    // maxDistance).
    float start = f.range * rayLength / max(viewDepth, 1e-4);
    float end = min(rayLength, f.maxDistance);
    // Seen from high up, the fog lies at the far end of a long way down: count that one's last part.
    if (dir.y < 0.0 && rayLength > f.maxDistance && rayLength < 1e7) {
        end = rayLength;
        start = max(start, rayLength - f.maxDistance);
    }
    if (end <= start) return near;
    float tau = heightFogOpticalDepth(f, origin.y + dir.y * start, origin.y + dir.y * end, end - start);
    float transmittance = exp(-tau);
    float3 scattered = farFogRadiance(g, f, dir) * (1.0 - transmittance);
    return float4(near.rgb + near.a * scattered, near.a * transmittance);
}

/// Fog between the camera and a surface point at `worldPos` (screen position `pixel`,
/// view depth `viewDepth`): see evaluateFog.
public float4 fogAtPoint(SceneGlobals* g, float3 worldPos, float2 pixel, float viewDepth) {
    float2 uv = pixel * g.viewport.zw;
    if ((g.flags & SCENE_ORTHOGRAPHIC) != 0) {
        float3 forward = -normalize(g.view[2].xyz);
        return evaluateFog(g, uv, worldPos - forward * viewDepth, forward, viewDepth, viewDepth);
    }
    float3 d = worldPos - g.cameraPosition.xyz;
    float len = length(d);
    return evaluateFog(g, uv, g.cameraPosition.xyz, d / max(len, 1e-6), len, viewDepth);
}

/// View-space position of NDC (x, y) at view depth d (as in passes/clusters.slang).
public float3 fogViewPoint(SceneGlobals* g, float2 ndc, float d) {
    float4 p = g.projParams; // proj[0][0], proj[1][1], proj[3][0], proj[3][1]
    if ((g.flags & SCENE_ORTHOGRAPHIC) != 0) return float3((ndc.x - p.z) / p.x, (ndc.y - p.w) / p.y, -d);
    return float3(ndc.x * d / p.x, ndc.y * d / p.y, -d);
}
