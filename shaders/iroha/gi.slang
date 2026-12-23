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
public float2 giTexel(float3 d, uint texels) { return (octEncode(d) * 0.5 + 0.5) * float(texels) + 1.0; }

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

/// The light from every direction at a point: irradiance / pi (rgb) and the share of open sky
/// (a), times `weight`, along the axes: `even` is the mean of the light around +x and -x (y, z),
/// `odd` half the difference.
public struct GiField {
    public float4 even[3], odd[3];
    public float weight; // like GiLight's; < 0 = no field here, look the light up in the grids
};

/// The light from two directions at one point.
public struct GiPair {
    public GiLight first, second;
};

public GiLight giNone() {
    GiLight l;
    l.irradiance = float3(0.0);
    l.sky = 0.0;
    l.weight = 0.0;
    return l;
}

/// What the eight probes around a point have in common.
struct GiCell {
    float3 P, N, biased, t;
    bool surface;
    float spacing;
    int3 base;
    uint3 baseSlot;
};

GiCell giCellAt(GpuGi* gi, uint c, float3 P, float3 N, float3 V) {
    GiCell s;
    s.P = P;
    s.N = N;
    s.spacing = gi.origin[c].w;
    int3 last = int3(gi.counts) - 1;
    // The test point stands off the surface, so that probes along it see it.
    s.biased = P + (N * gi.normalBias + V * gi.viewBias) * s.spacing;
    float3 rel = clamp((s.biased - gi.origin[c].xyz) / s.spacing, float3(0.0), float3(last));
    s.base = min(int3(rel), last - 1);
    s.t = saturate(rel - float3(s.base));
    s.surface = dot(N, N) > 0.0;
    // The same for all eight probes: this may run for every pixel, and integer divisions
    // (giSlot) are slow on GPUs.
    s.baseSlot = giSlot(gi, gi.cell[c].xyz + s.base);
    return s;
}

/// How much probe `i` (0..7) of the cell counts; 0 = not at all. `slot`: where it is stored.
float giProbeWeight(GpuGi* gi, uint c, GiCell s, uint i, out uint3 slot) {
    int3 corner = int3(int(i & 1u), int((i >> 1) & 1u), int(i >> 2));
    int3 local = s.base + corner;
    slot = s.baseSlot + uint3(corner);
    slot = select(slot >= gi.counts, slot - gi.counts, slot); // giSlot of the cell `local`
    GiProbe probe = gi.probes[giProbeIndex(gi, c, slot)];
    if ((probe.state & GI_PROBE_SOLID) != 0 || (probe.state & GI_PROBE_AGE) == 0) return 0.0;
    uint2 tile = giTile(gi, c, slot);
    float3 position = gi.origin[c].xyz + float3(local) * s.spacing + probe.offset;

    float weight = 1.0;
    if (s.surface) {
        // Probes behind the surface count less, but smoothly.
        float3 toProbe = position - s.P;
        float wrap = dot(toProbe * rsqrt(max(dot(toProbe, toProbe), 1e-8)), s.N) * 0.5 + 0.5;
        weight *= wrap * wrap + 0.05;
    }
    // Does the probe see the point? (Chebyshev's bound from the mean and variance.)
    float3 toPoint = s.biased - position;
    float d = length(toPoint);
    float2 m = sampleTexture2DLevel(gi.distance, SAMPLER_LINEAR_CLAMP,
                                    giAtlasUv(tile, d > 1e-4 ? toPoint / d : float3(0.0, 1.0, 0.0),
                                              GI_DISTANCE_TEXELS, gi.distanceTexel), 0.0).rg;
    if (d > m.x) {
        // The stored distances are blurred over a lobe: at least 0.14 cells of
        // uncertainty, or in corners every probe would fail by a little, and at most
        // 0.15, or probes just behind a thin wall would pass (their view of it at a
        // grazing angle varies a lot). The power of six makes the test close to a cut.
        float variance = clamp(abs(m.y - m.x * m.x), 0.02 * s.spacing * s.spacing, 0.0225 * s.spacing * s.spacing);
        float beyond = d - m.x;
        float visible = variance / (variance + beyond * beyond);
        visible *= visible * visible;
        weight *= max(visible * visible, 1e-3);
    }
    // Crush small weights: a little light through a wall shows in the dark.
    if (weight < 0.2) weight *= weight * weight * 25.0;
    float3 tri = lerp(1.0 - s.t, s.t, float3(corner));
    tri = max(tri, float3(0.02)); // a visible probe always outweighs hidden ones
    weight *= tri.x * tri.y * tri.z;
    // One that has just begun knows little yet: it fades in beside those that know more.
    return weight * min(float(probe.state & GI_PROBE_AGE), 8.0) * 0.125;
}

/// One cascade's light at `P` from the hemispheres around `dir` and, if `both`, `dir2` (which
/// probes count, the costly part, is the same for both), for a surface facing `N` seen from
/// direction `V` (both 0 = a point in the air); weight 0 where none of its probes know.
GiPair giCascade(GpuGi* gi, uint c, float3 P, float3 N, float3 V, float3 dir, float3 dir2, bool both) {
    GiCell s = giCellAt(gi, c, P, N, V);
    float2 texel = giTexel(dir, GI_IRRADIANCE_TEXELS);
    float2 texel2 = both ? giTexel(dir2, GI_IRRADIANCE_TEXELS) : texel;
    float4 sum = float4(0.0), sum2 = float4(0.0);
    float total = 0.0;
    for (uint i = 0; i < 8; ++i) {
        uint3 slot;
        float weight = giProbeWeight(gi, c, s, i, slot);
        if (weight <= 0.0) continue;
        uint2 tile = giTile(gi, c, slot);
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

// -- Light from every direction ------------------------------------------------------------

/// Two halves in a uint, by GLSL's packing rather than f32tof16, which needs 16-bit types
/// from the GPU.
public uint packHalves(float2 v) {
    return spirv_asm { result:$$uint = OpExtInst glsl450 PackHalf2x16 $v };
}

public float2 unpackHalves(uint v) {
    return spirv_asm { result:$$float2 = OpExtInst glsl450 UnpackHalf2x16 $v };
}

public GiField giNoField() {
    GiField f;
    [unroll]
    for (uint k = 0; k < 3; ++k) f.even[k] = f.odd[k] = float4(0.0);
    f.weight = -1.0;
    return f;
}

/// A field's light from the hemisphere around `dir`: exact along the axes, and between them
/// for what second-order spherical harmonics hold, but for their mixed terms (xy, yz, zx).
public GiLight giFieldLight(GiField f, float3 dir) {
    float3 d2 = dir * dir;
    float4 e = d2.x * f.even[0] + d2.y * f.even[1] + d2.z * f.even[2] + dir.x * f.odd[0] + dir.y * f.odd[1] +
               dir.z * f.odd[2];
    GiLight l;
    l.irradiance = max(e.rgb, float3(0.0));
    l.sky = clamp(e.a, 0.0, f.weight);
    l.weight = f.weight;
    return l;
}

/// giSample for every direction at once, from what GiProbeLight holds of the probes.
/// `N` may be shorter than 1 where the surface is not known well. `spacing`: of the grid that
/// lights the point most.
public GiField giFieldAt(GpuGi* gi, float3 P, float3 N, float3 V, out float spacing) {
    GiField f = giNoField();
    f.weight = 0.0;
    spacing = 1e4;
    float remaining = 1.0;
    float most = 0.0;
    for (uint c = 0; c < min(gi.cascadeCount, GI_MAX_CASCADES); ++c) {
        if (gi.cell[c].w == 0) continue;
        float3 rel = (P - gi.origin[c].xyz) / gi.origin[c].w;
        float3 inside = min(rel, float3(gi.counts - 1) - rel);
        float w = remaining * saturate(min(inside.x, min(inside.y, inside.z)));
        if (w <= 0.0) continue;
        GiCell s = giCellAt(gi, c, P, N, V);
        GiField sum = giNoField();
        float total = 0.0;
        for (uint i = 0; i < 8; ++i) {
            uint3 slot;
            float weight = giProbeWeight(gi, c, s, i, slot);
            if (weight <= 0.0) continue;
            GiProbeLight l = gi.probeLight[giProbeIndex(gi, c, slot)];
            [unroll]
            for (uint k = 0; k < 3; ++k) {
                sum.even[k] += weight * float4(unpackHalves(l.axes[k].x), unpackHalves(l.axes[k].y));
                sum.odd[k] += weight * float4(unpackHalves(l.axes[k + 3].x), unpackHalves(l.axes[k + 3].y));
            }
            total += weight;
        }
        if (total <= 1e-20) continue;
        float4 scale = float4(float3(gi.scale[c].x), 1.0) * (w / total);
        [unroll]
        for (uint a = 0; a < 3; ++a) {
            f.even[a] += sum.even[a] * scale;
            f.odd[a] += sum.odd[a] * scale;
        }
        f.weight += w;
        if (w > most) {
            most = w;
            spacing = s.spacing;
        }
        remaining -= w;
        if (remaining <= 1e-3) break;
    }
    return f;
}

/// View depth of a value of the depth buffer (0 = infinitely far, with an infinite far plane).
public float giViewDepth(SceneGlobals* g, float z) {
    float a = g.proj[2][3] - z * g.proj[3][3], b = g.proj[2][2] - z * g.proj[3][2];
    return abs(b) > 1e-12 ? min(a / b, 60000.0) : 60000.0;
}

/// Size of a pixel at a view depth (m).
public float giPixelSize(SceneGlobals* g, float viewDepth) {
    bool ortho = (g.flags & SCENE_ORTHOGRAPHIC) != 0;
    return 2.0 * g.viewport.w / abs(g.projParams.y) * (ortho ? 1.0 : viewDepth);
}

/// A direction in 10 bits, which a half holds; -1 = unknown.
public float giPackNormal(float3 n) {
    float2 e = round((octEncode(n) * 0.5 + 0.5) * 31.0);
    return e.x * 32.0 + e.y;
}

float3 giUnpackNormal(float v) {
    float x = floor(v / 32.0);
    return octDecode(float2(x, v - 32.0 * x) / 31.0 * 2.0 - 1.0);
}

/// The half-resolution light (GpuGiScreen) on the surface facing `N` at `pixel` (with its .5)
/// and `viewDepth`, seen from `V`: interpolated where the texels around lie on one surface, the
/// best of them at edges and in corners. None (weight < 0) where they all lie elsewhere:
/// see-through surfaces, mostly.
public GiField giScreenField(SceneGlobals* g, float2 pixel, float viewDepth, float3 N, float3 V) {
    GiField f = giNoField();
    GpuGiScreen* screen = g.giScreen;
    if (screen == nullptr) return f;
    float2 size = float2(screen.size);
    float2 at = pixel * 0.5;
    float2 corner = floor(at - 0.5);
    float2 t = at - 0.5 - corner;
    // Half a quarter of a probe cell to either side is the same light; and along the surface
    // the depth changes by its slope.
    float spacing = loadTexture2D(screen.surface, int2(at)).z;
    float c = max(abs(dot(N, V)), 0.05);
    float slope = sqrt(1.0 - min(c * c, 1.0)) / c;
    float tolerance = 0.25 * spacing + 3.0 * giPixelSize(g, viewDepth) * slope;
    float4 z = gTextures2D[NonUniformResourceIndex(screen.surface)].Gather(gSamplers[SAMPLER_NEAREST_CLAMP],
                                                                            (corner + 1.0) / size); // red
    // Gather's order: (0, 1), (1, 1), (1, 0), (0, 0).
    float4 w = float4((1.0 - t.x) * t.y, t.x * t.y, t.x * (1.0 - t.y), (1.0 - t.x) * (1.0 - t.y)) + 1e-3;
    float4 packed = gTextures2D[NonUniformResourceIndex(screen.surface)].GatherAlpha(gSamplers[SAMPLER_NEAREST_CLAMP],
                                                                                    (corner + 1.0) / size);
    bool4 same = abs(z - viewDepth) <= tolerance;
    float4 facing = float4(1.0);
    float bend = 1.0; // the least that two of the texels face the same way
    float3 first = giUnpackNormal(packed.x);
    [unroll]
    for (int i = 0; i < 4; ++i) {
        float3 n = giUnpackNormal(packed[i]);
        if (packed[i] >= 0.0) facing[i] = dot(n, N);
        if (packed[i] >= 0.0 && packed.x >= 0.0) bend = min(bend, dot(n, first));
    }
    same = same && facing > 0.5;
    if (!any(same)) {
        // A blade between blades: another one within a probe cell does. GPUs shade pixels in
        // groups that all wait for one with a full lookup, so those must be rare.
        same = abs(z - viewDepth) <= spacing + tolerance && facing > 0.1;
        if (!any(same)) return f;
        w /= 0.1 * spacing + abs(z - viewDepth);
    }
    if (!all(same) || bend < 0.9) {
        w = select(same, w * facing * facing, float4(0.0));
        float best = max(max(w.x, w.y), max(w.z, w.w));
        float2 texel = best == w.x ? float2(0.0, 1.0) : best == w.y ? float2(1.0) : best == w.z ? float2(1.0, 0.0) : float2(0.0);
        at = corner + texel + 0.5;
    }
    float2 uv = at / size;
    [unroll]
    for (uint k = 0; k < 3; ++k) {
        f.even[k] = sampleTexture2DLevel(screen.light[k], SAMPLER_LINEAR_CLAMP, uv, 0.0);
        f.odd[k] = sampleTexture2DLevel(screen.light[k + 3], SAMPLER_LINEAR_CLAMP, uv, 0.0);
    }
    f.weight = sampleTexture2DLevel(screen.surface, SAMPLER_LINEAR_CLAMP, uv, 0.0).y;
    return f;
}
