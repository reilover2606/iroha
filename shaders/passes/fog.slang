// Froxel volumetric fog for GpuScene (see iroha/fog.slang for the grid's layout).
//
// Entry points (compute, ScenePush):
//   csScatter     one thread per froxel: participating media (height fog plus fog
//                 volumes) at a jittered point of the froxel, lit by the directional
//                 lights (sun cascades; the caustic volume behind transmissive
//                 surfaces), the froxel's cluster lights (spot shadows) and the
//                 ambient, then blended with the reprojected previous frame
//   csLightGrid   with ray-traced global illumination: one thread per 2 x 2 x 2 froxels, the
//                 light of the probe grids there, which csScatter interpolates (looking it up
//                 for every froxel would cost more than for every pixel on screen)
//   csIntegrate   one thread per froxel column: accumulates in-scattered light and
//                 transmittance from the camera outward

import iroha.common;
import iroha.bindless;
import iroha.scene;
import iroha.lighting;
import iroha.fog;
import iroha.caustics;
import iroha.gi;

[[vk::push_constant]] ConstantBuffer<ScenePush> gPush;

/// Extinction and scattering of a fog volume at `p` (0 outside it).
void addVolume(GpuFogVolume v, float3 p, inout float extinction, inout float3 scattering, inout float3 emission) {
    float4 h = float4(p, 1.0);
    float3 q = float3(dot(v.worldToLocal[0], h), dot(v.worldToLocal[1], h), dot(v.worldToLocal[2], h));
    float m = v.shape == FOG_VOLUME_BOX ? max(abs(q.x), max(abs(q.y), abs(q.z))) : length(q);
    if (m >= 1.0) return;
    float w = v.edgeFade > 0.0 ? saturate((1.0 - m) / v.edgeFade) : 1.0;
    w = w * w * (3.0 - 2.0 * w); // smooth edge
    extinction += v.extinction * w;
    scattering += v.scattering * w;
    emission += v.emission * w;
}

[shader("compute")]
[numthreads(4, 4, 4)]
void csLightGrid(uint3 id: SV_DispatchThreadID) {
    SceneGlobals* g = gPush.globals;
    GpuFog* f = g.fog;
    uint3 grid = (f.grid + 1) / 2;
    if (any(id >= grid)) return;
    float3 cell = (float3(id) + 0.5) / float3(grid);
    float3 p = mul(f.invView, float4(fogViewPoint(g, cell.xy * 2.0 - 1.0, fogSliceDepth(f, cell.z)), 1.0)).xyz;
    // Among geometry: the mean of the probe grids' light from above and below.
    float3 none = float3(0.0), up = float3(0.0, 1.0, 0.0);
    GiPair l = giSamplePair(g.gi, p, none, none, up, -up);
    float3 light = ambientAverage(g) * (1.0 - l.first.weight) +
                   0.5 * (l.first.irradiance + l.second.irradiance) * g.gi.intensity;
    storeImage3D(f.lightGridOut, id, float4(light, 1.0));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csScatter(uint3 id: SV_DispatchThreadID) {
    SceneGlobals* g = gPush.globals;
    GpuFog* f = g.fog;
    if (any(id >= f.grid)) return;

    // A jittered point inside the froxel (the jitter changes every frame; the history
    // blend averages the samples).
    float3 cell = (float3(id) + f.jitter) / float3(f.grid);
    float depth = fogSliceDepth(f, cell.z);
    float2 ndc = cell.xy * 2.0 - 1.0;
    float3 p = mul(f.invView, float4(fogViewPoint(g, ndc, depth), 1.0)).xyz;
    bool ortho = (g.flags & SCENE_ORTHOGRAPHIC) != 0;
    float3 dir = ortho ? -normalize(g.view[2].xyz) : normalize(p - g.cameraPosition.xyz);

    // Media.
    float extinction = heightFogDensity(f, p.y);
    float3 scattering = f.albedo * extinction;
    float3 emission = float3(0.0);
    for (uint v = 0; v < f.volumeCount; ++v) addVolume(f.volumes[v], p, extinction, scattering, emission);

    // Light scattered toward the camera per meter.
    float3 inscatter = emission;
    if (any(scattering > 0.0)) {
        float3 light = f.lightGrid != NO_TEXTURE ? sampleTexture3DLevel(f.lightGrid, SAMPLER_LINEAR_CLAMP, cell, 0.0).rgb
                                                 : ambientAverage(g);
        light *= f.ambientScale;
        bool shadows = (f.flags & FOG_SHADOWS) != 0;
        for (uint i = 0; i < g.directionalCount; ++i) {
            GpuLight l = g.lights[i];
            float shadow = shadows && int(i) == g.sunShadowLight ? sunShadowVolume(g, p, depth) : 1.0;
            // Under water (behind transmissive surfaces) the caustic volume carries the
            // light: shafts with the caustic pattern.
            float3 visibility = int(i) == g.causticLight ? causticVolumeLight(g, p, shadow) : float3(shadow);
            light += l.color * (visibility * henyeyGreenstein(-dot(l.direction, dir), f.anisotropy));
        }
        if ((f.flags & FOG_LOCAL_LIGHTS) != 0) {
            uint cluster = clusterIndex(g, cell.xy * g.viewport.xy, depth);
            uint count = min(g.clusterCounts[cluster], CLUSTER_MAX_LIGHTS);
            for (uint j = 0; j < count; ++j) {
                GpuLight l = g.lights[g.clusterLights[cluster * CLUSTER_MAX_LIGHTS + j]];
                float3 toLight = l.position - p;
                float d2 = dot(toLight, toLight);
                float3 L = toLight * rsqrt(max(d2, 1e-8));
                float attenuation = distanceAttenuation(d2, l.range);
                if (l.type == LIGHT_SPOT) attenuation *= spotAttenuation(l, L);
                if (attenuation <= 0.0) continue;
                if (shadows && l.shadow >= 0) attenuation *= localLightShadowVolume(g, l, p);
                // The light travels along -L; the scattering angle is between it and -dir.
                light += l.color * (attenuation * henyeyGreenstein(dot(L, dir), f.anisotropy));
            }
        }
        inscatter += scattering * light;
    }
    float4 result = float4(inscatter, extinction);

    // Temporal reprojection: where this point was in last frame's grid.
    if (f.historyWeight > 0.0) {
        float4 clip = mul(g.prevViewProj, float4(p, 1.0));
        float prevDepth = -mul(f.prevView, float4(p, 1.0)).z;
        if (clip.w > 1e-6 && prevDepth >= 0.0 && prevDepth <= f.prevRange) {
            float3 uvw = float3(clip.xy / clip.w * 0.5 + 0.5, sqrt(prevDepth / f.prevRange));
            if (all(uvw.xy >= 0.0) && all(uvw.xy <= 1.0)) {
                float4 history = sampleTexture3DLevel(f.historyIn, SAMPLER_LINEAR_CLAMP, uvw, 0.0);
                history.rgb *= f.historyScale;
                result = lerp(result, history, f.historyWeight);
            }
        }
    }
    storeImage3D(f.scatterOut, id, result);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csIntegrate(uint3 id: SV_DispatchThreadID) {
    SceneGlobals* g = gPush.globals;
    GpuFog* f = g.fog;
    if (any(id.xy >= f.grid.xy)) return;
    // Ray length per unit of view depth through the center of the column.
    float2 ndc = (float2(id.xy) + 0.5) / float2(f.grid.xy) * 2.0 - 1.0;
    float rayScale = (g.flags & SCENE_ORTHOGRAPHIC) != 0 ? 1.0 : length(fogViewPoint(g, ndc, 1.0));

    float3 light = float3(0.0);
    float transmittance = 1.0;
    float d0 = 0.0;
    for (uint z = 0; z < f.grid.z; ++z) {
        float d1 = fogSliceDepth(f, float(z + 1) / float(f.grid.z));
        float4 s = loadTexture3D(f.scatterIn, int3(id.xy, z));
        float extinction = max(s.a, 1e-7);
        float t = exp(-extinction * (d1 - d0) * rayScale);
        // Energy-conserving integration over the slice (Hillaire 2015): the in-scattered
        // light is attenuated inside the slice too.
        light += transmittance * s.rgb * ((1.0 - t) / extinction);
        transmittance *= t;
        storeImage3D(f.integratedOut, uint3(id.xy, z), float4(light, transmittance));
        d0 = d1;
    }
}
