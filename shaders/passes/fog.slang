// Froxel volumetric fog for GpuScene (see iroha/fog.slang for the grid's layout).
//
// Entry points (compute, ScenePush):
//   csColumns     one thread per froxel column: how many slices reach the farthest surface seen
//                 through it (from the depth prepass); fog behind that is never looked up
//   csColumnTiles the largest of each 8 x 8 columns and those around them: the passes below
//                 skip what is behind that, by whole thread groups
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
import iroha.cloud_shadows;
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

uint2 columnTiles(GpuFog* f) { return (f.grid.xy + 7) / 8; }

/// Slices in use in a tile of 8 x 8 columns (`columns` is GpuFog's of this frame or the last;
/// null = all of them). The same for all threads of a group, so that skipping by it does not
/// make them diverge (which saves nothing on GPUs, and which llvmpipe mishandles).
uint tileSlices(GpuFog* f, uint* columns, int2 tile) {
    if (columns == nullptr) return f.grid.z;
    uint2 tiles = columnTiles(f);
    uint2 at = uint2(clamp(tile, int2(0), int2(tiles) - 1));
    return columns[f.grid.x * f.grid.y + at.y * tiles.x + at.x];
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csColumns(uint3 id: SV_DispatchThreadID) {
    SceneGlobals* g = gPush.globals;
    GpuFog* f = g.fog;
    if (any(id.xy >= f.grid.xy)) return;
    // The farthest depth (reverse-Z: the smallest) among the pixels the column touches.
    uint2 size = textureSize2D(gPush.backgroundDepth);
    uint2 lo = id.xy * size / f.grid.xy;
    uint2 hi = min(((id.xy + 1) * size + f.grid.xy - 1) / f.grid.xy, size);
    float farthest = 1.0;
    for (uint y = lo.y; y < hi.y; y += 2) {
        for (uint x = lo.x; x < hi.x; x += 2) {
            float4 z = gDepthTextures2D[NonUniformResourceIndex(gPush.backgroundDepth)].Gather(
                gSamplers[SAMPLER_NEAREST_CLAMP], (float2(x, y) + 1.0) / float2(size));
            farthest = min(farthest, min(min(z.x, z.y), min(z.z, z.w)));
        }
    }
    float4 p = f.depthParams;
    float a = p.z - farthest * p.w, b = p.x - farthest * p.y;
    uint slices = f.grid.z;
    if (abs(b) > 1e-12) { // else infinitely far
        float depth = a / b;
        // Reading at a depth touches the slices on either side of it.
        if (depth < f.range) slices = min(uint(ceil(fogSliceCoord(f, depth) * float(f.grid.z))) + 1, f.grid.z);
    }
    f.columns[id.y * f.grid.x + id.x] = slices;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csColumnTiles(uint3 id: SV_DispatchThreadID) {
    GpuFog* f = gPush.globals.fog;
    uint2 tiles = columnTiles(f);
    if (any(id.xy >= tiles)) return;
    // Two columns and two slices more than the pixels need: one that they interpolate with,
    // and one that its history interpolates with.
    uint slices = 0;
    for (int y = -2; y <= 9; ++y) {
        for (int x = -2; x <= 9; ++x) {
            uint2 c = uint2(clamp(int2(id.xy) * 8 + int2(x, y), int2(0), int2(f.grid.xy) - 1));
            slices = max(slices, f.columns[c.y * f.grid.x + c.x]);
        }
    }
    f.columns[f.grid.x * f.grid.y + id.y * tiles.x + id.x] = min(slices + 2, f.grid.z);
}

[shader("compute")]
[numthreads(4, 4, 4)]
void csLightGrid(uint3 id: SV_DispatchThreadID, uint3 group: SV_GroupID) {
    SceneGlobals* g = gPush.globals;
    GpuFog* f = g.fog;
    uint3 grid = (f.grid + 1) / 2;
    // Only what csScatter interpolates for the froxels in use. A group covers a tile of
    // columns, and is read a little beyond it.
    uint slices = 0;
    for (int y = -1; y <= 1; ++y)
        for (int x = -1; x <= 1; ++x) slices = max(slices, tileSlices(f, f.columns, int2(group.xy) + int2(x, y)));
    if (group.z * 8 > slices + 2) return;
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
void csScatter(uint3 id: SV_DispatchThreadID, uint3 group: SV_GroupID) {
    SceneGlobals* g = gPush.globals;
    GpuFog* f = g.fog;
    if (group.z >= tileSlices(f, f.columns, int2(group.xy))) return; // hidden behind geometry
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
            shadow *= cloudShadow(g, i, p);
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
            bool known = all(uvw.xy >= 0.0) && all(uvw.xy <= 1.0);
            if (f.prevColumns != nullptr) {
                // What geometry hid last frame was not lit then: it starts anew.
                float3 t = uvw * float3(f.grid) - 0.5;
                int2 a = max(int2(floor(t.xy)), 0) / 8, b = max(int2(floor(t.xy)) + 1, 0) / 8;
                uint slices = min(min(tileSlices(f, f.prevColumns, a), tileSlices(f, f.prevColumns, int2(b.x, a.y))),
                                  min(tileSlices(f, f.prevColumns, int2(a.x, b.y)), tileSlices(f, f.prevColumns, b)));
                known = known && min(int(floor(t.z)) + 1, int(f.grid.z) - 1) < int(slices);
            }
            if (known) {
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
    uint slices = tileSlices(f, f.columns, int2(id.xy) / 8);
    for (uint z = 0; z < slices; ++z) {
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
