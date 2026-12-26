// Clouds: where they are (iroha::CloudSettings). Used by passes/clouds.slang, which draws them.
//
// A layer's density at a point is built from the outside in:
//   coverage   how much of a cloud there is over this place: a tiling texture of cells thresholded by
//              the layer's coverage, which a larger pattern (or the application's map) varies
//   profile    that, times how clouds thicken from their base and thin out to their top; the top is
//              lower where there is less of the cloud, which makes domes
//   billows    a 3D noise that eats into the profile from its thin parts
//   detail     a finer 3D noise that does the same to the edges
module cloud_density;

import iroha.common;
import iroha.bindless;
import iroha.scene;
import iroha.cloud_shadows;

public static const uint MAX_CLOUD_LAYERS = 4;
public static const uint MAX_CLOUD_SHEETS = 3;

/// The textures the density is made of: read their indices once per shader, not in its loops.
public struct CloudTextures {
    public uint shape;
    public uint detail;
    public uint weather;
    public uint map;
};

public CloudTextures cloudTextures(GpuClouds* c) {
    CloudTextures t;
    t.shape = c.shapeNoise;
    t.detail = c.detailNoise;
    t.weather = c.weather;
    t.map = c.map;
    return t;
}

// The indices are the same for the whole draw or dispatch, so plain indexing will do.
public float4 sampleWeather(CloudTextures x, float2 uv, float lod) {
    return gTextures2D[x.weather].SampleLevel(gSamplers[SAMPLER_LINEAR_REPEAT], uv, lod);
}
float4 sampleNoise(uint texture, float3 uvw, float lod) {
    return gTextures3D[texture].SampleLevel(gSamplers[SAMPLER_LINEAR_REPEAT], uvw, lod);
}

public struct CloudSample {
    public float extinction; // 1/m
    public float height;     // 0..1 within the cloud, bottom to top
    public float rain;
};

/// How much cloud a layer has over `xz` (offset from the camera, m): 0 = none, 1 = the middle of one.
/// `coverage`, `height` and `rain` as the map has them there. `spread`: more to the sides.
float layerCells(CloudTextures x, GpuCloudLayer* l, float2 q, float width, float coverage, float spread) {
    float lod = log2(max(width * l.cells.z * 512.0, 1.0));
    float cells = sampleWeather(x, l.cells.xy + q * l.cells.z, lod).r;
    float soft = max(l.form.w, 0.02);
    return saturate((cells + spread - (1.0 - coverage - 0.85 * soft * pow(coverage, 0.7))) / soft);
}

/// Extinction of one layer at `rel` (from the camera), at height `altitude`. `width`: the size (m) of
/// what the sample stands for, so that finer patterns are averaged. `detailed`: with the finest
/// noise; without, its mean effect (for light), unless `outline`: then without it, so never less
/// than with it (to find the clouds).
public CloudSample cloudLayerAt(SceneGlobals* g, GpuClouds* c, CloudTextures x, GpuCloudLayer* l, float3 rel, float altitude, float width,
                                bool detailed, bool outline) {
    CloudSample s;
    s.extinction = 0.0;
    s.height = 0.0;
    s.rain = l.regions.w;
    float h = (altitude - l.shape.x) / l.shape.y;
    if (h <= 0.0 || h >= 1.0) return s;
    float2 xz = rel.xz - l.lean.xy * h;
    float2 q = float2(dot(l.pattern.xy, xz), dot(l.pattern.zw, xz));

    // Coverage here: the layer's own, varied from region to region, or the map's.
    float coverage = l.shape.z;
    float tall = 1.0;
    if (l.cells.w > 0.0) {
        float lod = log2(max(width * l.regions.z * 512.0, 1.0));
        float region = sampleWeather(x, l.regions.xy + q * l.regions.z, lod).g;
        coverage += l.cells.w * (region * 2.0 - 1.0) * min(coverage, 1.0 - coverage);
    }
    if (l.motion.w > 0.0 && x.map != NO_INDEX) {
        float2 uv = (g.cameraPosition.xz + rel.xz - c.mapRegion.xy) * c.mapRegion.zw;
        float2 inside = smoothstep(float2(0.0), float2(0.05), 0.5 - abs(uv - 0.5));
        float weight = inside.x * inside.y;
        if (weight > 0.0) {
            float4 m = gTextures2D[x.map].SampleLevel(gSamplers[SAMPLER_LINEAR_CLAMP], uv, 0.0);
            coverage = lerp(coverage, m.r, weight);
            tall = lerp(1.0, m.g, weight);
            s.rain = saturate(s.rain + m.b * weight);
        }
    }
    if (coverage <= 0.0 || tall <= 0.01) return s;
    h /= tall;
    if (h >= 1.0) return s;

    float cells = layerCells(x, l, q, width, coverage, 0.0);
    float top = lerp(1.0, pow(cells, 0.7), l.form.x);
    float hh = h / max(top, 0.02);
    float profile = cells * smoothstep(0.0, l.form.y, h) * saturate((1.0 - hh) / l.form.z);
    float anvil = l.detail.w;
    if (anvil > 0.0) {
        // The top spreads out where it meets warmer air above.
        float lid = smoothstep(0.66, 0.84, h) * (1.0 - smoothstep(0.93, 1.0, h));
        if (lid > 0.0) profile = max(profile, layerCells(x, l, q, width, coverage, 0.3 * anvil * lid) * lid * 0.7);
    }
    if (profile <= 0.0) return s;

    // Billows.
    float3 p = float3(q.x, altitude, q.y);
    float lod = log2(max(width * l.billow.w * 128.0, 1.0));
    float shape = sampleNoise(x.shape, l.billow.xyz + p * l.billow.w, lod).r;
    float cut = (1.0 - shape) * l.detail.x;
    float d = saturate((profile - cut) / max(1.0 - cut, 0.05));
    if (d <= 0.0) return s;

    // Detail, on the edges: torn below, round above.
    float amount = l.detail.y;
    if (!outline && amount > 0.0) {
        float bite = 0.45;
        if (detailed) {
            float fineLod = log2(max(width * l.fine.w * 32.0, 1.0));
            float2 fine = sampleNoise(x.detail, l.fine.xyz + p * l.fine.w, fineLod).rg;
            // Near the camera one more octave: the texture alone would look soft from inside.
            float close = saturate(1.0 - width / (0.012 / l.fine.w));
            if (close > 0.0) {
                float2 finer = sampleNoise(x.detail, l.fine.yzx + p.yzx * (l.fine.w * 5.3), 0.0).rg;
                fine = lerp(fine, saturate(fine + (finer - 0.5) * 0.6), close);
            }
            float torn = saturate(l.detail.z + 0.6 * saturate(1.0 - hh * 4.0));
            bite = lerp(1.0 - fine.r, fine.g, torn);
        }
        bite *= amount * 0.7;
        d = saturate((d - bite) / max(1.0 - bite, 0.05));
    }
    s.height = saturate(hh);
    // Thin toward the bottom, dense at the top, as droplets grow while they rise.
    s.extinction = l.shape.w * d * lerp(0.6, 1.2, s.height) * (1.0 + s.rain);
    return s;
}

/// All layers at a point.
public CloudSample cloudsAt(SceneGlobals* g, GpuClouds* c, CloudTextures x, float3 rel, float width, bool detailed, bool outline) {
    float altitude = cloudAltitude(g, c, rel);
    CloudSample sum;
    sum.extinction = 0.0;
    sum.height = 0.0;
    sum.rain = 0.0;
    uint count = min(c.layerCount, MAX_CLOUD_LAYERS);
    for (uint i = 0; i < count; ++i) {
        CloudSample s = cloudLayerAt(g, c, x, &c.layers[i], rel, altitude, width, detailed, outline);
        sum.extinction += s.extinction;
        sum.height += s.height * s.extinction;
        sum.rain += s.rain * s.extinction;
    }
    if (sum.extinction > 0.0) {
        sum.height /= sum.extinction;
        sum.rain /= sum.extinction;
    }
    return sum;
}

/// Optical depth of a thin sheet straight through, at `rel` on it.
public float sheetDepth(CloudTextures x, GpuCloudSheet* s, float3 rel, float width) {
    float2 q = float2(dot(s.pattern.xy, rel.xz), dot(s.pattern.zw, rel.xz));
    float lod = log2(max(width * s.cells.z * 512.0, 1.0));
    float4 cells = sampleWeather(x, s.cells.xy + q * s.cells.z, lod);
    float regionLod = log2(max(width * s.regions.z * 512.0, 1.0));
    float region = sampleWeather(x, s.regions.xy + q * s.regions.z, regionLod).g;
    uint kind = uint(s.shape.w);
    float coverage = s.shape.y;
    float local = saturate(coverage + (region * 2.0 - 1.0) * min(coverage, 1.0 - coverage) * 1.2);
    float v = kind == 0 ? cells.b : kind == 1 ? cells.a : 0.5 + 0.5 * cells.b;
    float soft = kind == 1 ? 0.45 : 0.8;
    float density = saturate((v - (1.0 - local * (1.0 + soft))) / soft);
    return s.shape.z * density * density;
}
