// Ray-traced global illumination: the light held by the probe grids (dynamic diffuse
// global illumination, after Majercik et al. 2019 and 2021). Updated by passes/gi.slang.
//
// Each cascade is a grid of `counts` probes around the camera with its own spacing. The
// grid is a window onto a world-aligned lattice, so a probe keeps its world position and
// its place in the atlases (its lattice cell modulo the grid's size) while the window
// moves; only the probes that enter it start anew.
//
// A probe is an octahedral tile in two atlases: irradiance / pi from every direction (with
// the share of it that comes from open sky in alpha), and the mean distance to the
// geometry around it with its square, which tells whether the probe sees a point (a
// Chebyshev test, as in variance shadow maps) and so keeps light from leaking through walls.
module gi;

import iroha.common;
import iroha.bindless;
import iroha.scene;

public static const uint GI_IRRADIANCE_TEXELS = 6; // inside the tile's border of one texel
public static const uint GI_DISTANCE_TEXELS = 14;

public bool giEnabled(SceneGlobals* g) { return g.gi.cascadeCount > 0; }

// -- Octahedral directions ----------------------------------------------------------------

/// Unit direction to [-1, 1]^2.
public float2 octEncode(float3 d) {
    d /= abs(d.x) + abs(d.y) + abs(d.z);
    float2 folded = (1.0 - abs(d.zx)) * select(d.xz >= 0.0, float2(1.0), float2(-1.0));
    return d.y >= 0.0 ? d.xz : folded;
}

public float3 octDecode(float2 e) {
    float3 d = float3(e.x, 1.0 - abs(e.x) - abs(e.y), e.y);
    if (d.y < 0.0) d.xz = (1.0 - abs(e.yx)) * select(e >= 0.0, float2(1.0), float2(-1.0));
    return normalize(d);
}

// -- Probes ---------------------------------------------------------------------------------

/// Place of lattice cell `cell` in the grid's storage.
public uint3 giSlot(GpuGi* gi, int3 cell) {
    int3 n = int3(gi.counts);
    return uint3(((cell % n) + n) % n);
}

public uint giProbeIndex(GpuGi* gi, uint cascade, uint3 slot) {
    uint3 n = gi.counts;
    return cascade * n.x * n.y * n.z + slot.x + n.x * (slot.z + n.z * slot.y);
}

/// The atlas tile of a probe.
public uint2 giTile(GpuGi* gi, uint cascade, uint3 slot) {
    return uint2(slot.x + slot.z * gi.counts.x, slot.y + cascade * gi.counts.y);
}

/// Where in its tile a probe holds what it knows about direction `d` (texels).
float2 giTexel(float3 d, uint texels) { return (octEncode(d) * 0.5 + 0.5) * float(texels) + 1.0; }

/// The atlas coordinate of texel `p` (giTexel) of a tile.
float2 giTexelUv(uint2 tile, float2 p, uint texels, float2 atlasTexel) {
    return (float2(tile * (texels + 2)) + p) * atlasTexel;
}

/// Where in an atlas a probe holds what it knows about direction `d`.
public float2 giAtlasUv(uint2 tile, float3 d, uint texels, float2 atlasTexel) {
    return giTexelUv(tile, giTexel(d, texels), texels, atlasTexel);
}

public struct GiLight {
    public float3 irradiance; // irradiance / pi (pre-exposed)
    public float sky;         // the share of the direction's hemisphere that is open sky
    public float weight;      // how much of the grids' light applies here (0 outside them)
};

/// The light from two directions at one point.
public struct GiPair {
    public GiLight first, second;
};

GiLight giNone() {
    GiLight l;
    l.irradiance = float3(0.0);
    l.sky = 0.0;
    l.weight = 0.0;
    return l;
}

/// One cascade's light at `P` from the hemispheres around `dir` and, if `both`, `dir2` (which
/// probes count, the costly part, is the same for both), for a surface facing `N` seen from
/// direction `V` (both 0 = a point in the air); weight 0 where none of its probes know.
GiPair giCascade(GpuGi* gi, uint c, float3 P, float3 N, float3 V, float3 dir, float3 dir2, bool both) {
    float spacing = gi.origin[c].w;
    int3 last = int3(gi.counts) - 1;
    // The test point stands off the surface, so that probes along it see it.
    float3 biased = P + (N * gi.normalBias + V * gi.viewBias) * spacing;
    float3 rel = clamp((biased - gi.origin[c].xyz) / spacing, float3(0.0), float3(last));
    int3 base = min(int3(rel), last - 1);
    float3 t = saturate(rel - float3(base));
    bool surface = dot(N, N) > 0.0;

    // The same for all eight probes: this runs for every pixel, and integer divisions
    // (giSlot) are slow on GPUs.
    uint3 baseSlot = giSlot(gi, gi.cell[c].xyz + base);
    uint3 counts = gi.counts;
    float2 texel = giTexel(dir, GI_IRRADIANCE_TEXELS);
    float2 texel2 = both ? giTexel(dir2, GI_IRRADIANCE_TEXELS) : texel;

    float4 sum = float4(0.0), sum2 = float4(0.0);
    float total = 0.0;
    for (uint i = 0; i < 8; ++i) {
        int3 corner = int3(int(i & 1u), int((i >> 1) & 1u), int(i >> 2));
        int3 local = base + corner;
        uint3 slot = baseSlot + uint3(corner);
        slot = select(slot >= counts, slot - counts, slot); // giSlot of the cell `local`
        GiProbe probe = gi.probes[giProbeIndex(gi, c, slot)];
        if ((probe.state & GI_PROBE_SOLID) != 0 || (probe.state & GI_PROBE_AGE) == 0) continue;
        uint2 tile = giTile(gi, c, slot);
        float3 position = gi.origin[c].xyz + float3(local) * spacing + probe.offset;

        float weight = 1.0;
        if (surface) {
            // Probes behind the surface count less, but smoothly.
            float3 toProbe = position - P;
            float wrap = dot(toProbe * rsqrt(max(dot(toProbe, toProbe), 1e-8)), N) * 0.5 + 0.5;
            weight *= wrap * wrap + 0.05;
        }
        // Does the probe see the point? (Chebyshev's bound from the mean and variance.)
        float3 toPoint = biased - position;
        float d = length(toPoint);
        float2 m = sampleTexture2DLevel(gi.distance, SAMPLER_LINEAR_CLAMP,
                                        giAtlasUv(tile, d > 1e-4 ? toPoint / d : float3(0.0, 1.0, 0.0),
                                                  GI_DISTANCE_TEXELS, gi.distanceTexel), 0.0).rg;
        if (d > m.x) {
            // The stored distances are blurred over a lobe: at least 0.14 cells of
            // uncertainty, or in corners every probe would fail by a little, and at most
            // 0.15, or probes just behind a thin wall would pass (their view of it at a
            // grazing angle varies a lot). The power of six makes the test close to a cut.
            float variance = clamp(abs(m.y - m.x * m.x), 0.02 * spacing * spacing, 0.0225 * spacing * spacing);
            float beyond = d - m.x;
            float visible = variance / (variance + beyond * beyond);
            visible *= visible * visible;
            weight *= max(visible * visible, 1e-3);
        }
        // Crush small weights: a little light through a wall shows in the dark.
        if (weight < 0.2) weight *= weight * weight * 25.0;
        float3 tri = lerp(1.0 - t, t, float3(corner));
        tri = max(tri, float3(0.02)); // a visible probe always outweighs hidden ones
        weight *= tri.x * tri.y * tri.z;
        // One that has just begun knows little yet: it fades in beside those that know more.
        weight *= min(float(probe.state & GI_PROBE_AGE), 8.0) * 0.125;

        sum += weight * sampleTexture2DLevel(gi.irradiance, SAMPLER_LINEAR_CLAMP,
                                             giTexelUv(tile, texel, GI_IRRADIANCE_TEXELS, gi.irradianceTexel), 0.0);
        if (both)
            sum2 += weight * sampleTexture2DLevel(gi.irradiance, SAMPLER_LINEAR_CLAMP,
                                                  giTexelUv(tile, texel2, GI_IRRADIANCE_TEXELS, gi.irradianceTexel), 0.0);
        total += weight;
    }
    GiPair r;
    float norm = 1.0 / max(total, 1e-20);
    r.first.irradiance = max(sum.rgb * norm, float3(0.0)) * gi.scale[c].x;
    r.first.sky = saturate(sum.a * norm);
    r.first.weight = total > 1e-20 ? 1.0 : 0.0;
    r.second.irradiance = max(sum2.rgb * norm, float3(0.0)) * gi.scale[c].x;
    r.second.sky = saturate(sum2.a * norm);
    r.second.weight = r.first.weight;
    return r;
}

GiPair giCascades(GpuGi* gi, float3 P, float3 N, float3 V, float3 dir, float3 dir2, bool both) {
    GiPair sum;
    sum.first = giNone();
    sum.second = giNone();
    float remaining = 1.0;
    for (uint c = 0; c < min(gi.cascadeCount, GI_MAX_CASCADES); ++c) {
        if (gi.cell[c].w == 0) continue;
        float3 rel = (P - gi.origin[c].xyz) / gi.origin[c].w;
        float3 inside = min(rel, float3(gi.counts - 1) - rel);
        float w = remaining * saturate(min(inside.x, min(inside.y, inside.z)));
        if (w <= 0.0) continue;
        GiPair l = giCascade(gi, c, P, N, V, dir, dir2, both);
        w *= l.first.weight;
        sum.first.irradiance += l.first.irradiance * w;
        sum.first.sky += l.first.sky * w;
        sum.second.irradiance += l.second.irradiance * w;
        sum.second.sky += l.second.sky * w;
        sum.first.weight += w;
        remaining -= w;
        if (remaining <= 1e-3) break;
    }
    sum.second.weight = sum.first.weight;
    return sum;
}

/// The grids' light at a point, from the finest cascade that covers it, blending into the
/// next one over the last cell of each (see giCascade). Without gi.intensity.
[noinline] // called from many places of the mesh shader, whose compile time it would add half to
public GiLight giSample(GpuGi* gi, float3 P, float3 N, float3 V, float3 dir) {
    return giCascades(gi, P, N, V, dir, dir, false).first;
}

/// giSample for two directions at once, for much less than twice its cost.
[noinline]
public GiPair giSamplePair(GpuGi* gi, float3 P, float3 N, float3 V, float3 dir, float3 dir2) {
    return giCascades(gi, P, N, V, dir, dir2, true);
}
