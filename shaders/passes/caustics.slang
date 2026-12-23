// Caustics for GpuScene: light-space caustic mapping with photon splatting (see
// iroha/caustics.slang for the layout).
//
// Entry points (ScenePush; gPush.view = the caustic view):
//   vsCaustic       vertex shader for the light's view of transmissive draws
//   psCausticEmit   transmissive front faces: shading normal (xyz) and thickness (w),
//                   transmitted color, draw index + 1
//   psCausticBack   transmissive back faces (single-sided): outward normal
//   csPhotons       one thread per texel of the light's view: a photon refracts at the
//                   front face (and at the back face of thick volumes), is followed to
//                   the opaque surface it lands on, and is splatted (bilinear, fixed-point
//                   atomics) into the caustic map and, on the way, into the caustic volume.
//                   Dispersive materials trace red, green and blue apart.
//   csResolveMap    fixed-point sums -> caustic map (RGBA16F), 5 x 5 depth-aware filter
//   csResolveVolume fixed-point sums -> caustic volume (RGBA16F, 3D), 3 x 3 filter per layer

import iroha.bindless;
import iroha.scene;
import iroha.caustics;

[[vk::push_constant]] ConstantBuffer<ScenePush> gPush;

struct CausticVaryings {
    float4 position : SV_Position;
    float3 normal : NORMAL0;
    float4 tangent : TANGENT0;
    float2 uv : TEXCOORD0;
    float3 worldPos : WORLD_POSITION;
    nointerpolation uint drawIndex : DRAW_INDEX;
};

[shader("vertex")]
CausticVaryings vsCaustic(uint vertexId: SV_VertexID, uint drawIndex: SV_StartInstanceLocation) {
    SceneGlobals* g = gPush.globals;
    GpuDraw draw = g.draws[drawIndex];
    Vertex v = g.vertices[draw.baseVertex + vertexId];
    CausticVaryings o;
    o.worldPos = displacedWorldPosition(g, draw, v, vertexId, o.uv);
    o.position = viewClip(g.views[gPush.view], o.worldPos);
    o.normal = transformNormal(draw, v.normal);
    o.tangent = float4(transformDirection(draw, v.tangent.xyz), v.tangent.w);
    o.drawIndex = drawIndex;
    return o;
}

float4 sampleOr(uint packed, float2 uv, float4 fallback) {
    if (packed == NO_TEXTURE) return fallback;
    return sampleTexture2D(textureIndex(packed), samplerIndex(packed), uv);
}

struct EmitOutput {
    float4 normal : SV_Target0; // shading normal facing the light, w = thickness (meters)
    float4 tint : SV_Target1;   // transmitted color: base color x transmission x (1 - metallic)
    float draw : SV_Target2;    // draw index + 1
};

[shader("fragment")]
EmitOutput psCausticEmit(CausticVaryings i, bool frontFace: SV_IsFrontFace) {
    SceneGlobals* g = gPush.globals;
    GpuDraw draw = g.draws[i.drawIndex];
    GpuMaterial m = g.materials[materialIndex(draw)];
    float4 baseColor = m.baseColorFactor * sampleOr(m.baseColorTexture, i.uv, float4(1.0));
    if (m.alphaMode == ALPHA_MASK && baseColor.a < m.alphaCutoff) discard;

    float3 N = normalize(i.normal);
    float3 T = i.tangent.xyz;
    if (!frontFace) {
        N = -N;
        T = -T;
    }
    if (isOcean(g, draw)) {
        // The ocean's waves at the fragment's world xz (its UV): whitecaps let less through.
        OceanSurface os = oceanSurface(g, i.uv);
        if (os.dry) discard;
        N = frontFace ? os.normal : -os.normal;
        baseColor.rgb *= 1.0 - os.foam;
    } else if (m.normalTexture != NO_TEXTURE) {
        float3 tn = sampleOr(m.normalTexture, i.uv, float4(0.5, 0.5, 1.0, 1.0)).xyz * 2.0 - 1.0;
        tn.xy *= m.normalScale;
        T = normalize(T - N * dot(N, T));
        float3 B = cross(N, T) * (i.tangent.w < 0.0 ? -1.0 : 1.0);
        N = normalize(tn.x * T + tn.y * B + tn.z * N);
    }
    float metallic = saturate(m.metallic * sampleOr(m.metallicRoughnessTexture, i.uv, float4(1.0)).b);
    float transmission = saturate(m.transmission * sampleOr(m.transmissionTexture, i.uv, float4(1.0)).r);
    float thickness = m.thickness * sampleOr(m.thicknessTexture, i.uv, float4(1.0)).g * maxScale(draw);

    if (m.flowTexture != NO_TEXTURE && !isOcean(g, draw)) { // so does the current's, under its foam
        float2 dx = ddx(i.worldPos.xz), dy = ddy(i.worldPos.xz);
        WaterFlow flow = waterFlow(m, draw, i.uv);
        m.windRipples *= windRippleShare(flow.velocity);
        applyCurrentRipples(g, flow.velocity, N, i.worldPos, dx, dy, m.thicknessTexture != NO_TEXTURE ? thickness : 1e3);
        baseColor.rgb *= 1.0 - currentFoam(g, flow, i.worldPos.xz, max(length(dx), length(dy)));
    }
    if (m.windRipples > 0.0 && !isOcean(g, draw)) { // the ripples' light dances on the bed
        float depth = m.thicknessTexture != NO_TEXTURE ? thickness : 1e3;
        applyWindRipples(g, m, N, i.worldPos, ddx(i.worldPos.xz), ddy(i.worldPos.xz), depth);
    }

    EmitOutput o;
    o.normal = float4(N, thickness);
    o.tint = float4(baseColor.rgb * (transmission * (1.0 - metallic)), 0.0);
    o.draw = float(i.drawIndex + 1);
    return o;
}

[shader("fragment")]
float4 psCausticBack(CausticVaryings i) : SV_Target0 {
    return float4(normalize(i.normal), 0.0); // the back face's own normal points out of the volume
}

// -- Photons ---------------------------------------------------------------------------

/// Schlick Fresnel reflectance of a dielectric interface of index ratio `ior`.
float fresnel(float cosTheta, float ior) {
    float f0 = (ior - 1.0) / (ior + 1.0);
    f0 *= f0;
    return f0 + (1.0 - f0) * pow(1.0 - saturate(cosTheta), 5.0);
}

float3 absorption(GpuMaterial m, float distance) {
    if (m.attenuationDistance <= 0.0 || distance <= 0.0) return float3(1.0);
    return pow(max(m.attenuationColor, float3(1e-4)), float3(distance / m.attenuationDistance));
}

void splatMap(GpuCaustics* c, float2 uv, float3 power) {
    uint res = c.resolution;
    float2 f = uv * float(res) - 0.5;
    int2 b = int2(floor(f));
    float2 w = f - float2(b);
    uint plane = res * res;
    for (uint k = 0; k < 4; ++k) {
        int2 o = int2(k & 1, k >> 1);
        int2 t = b + o;
        if (any(t < 0) || any(t >= int2(res))) continue;
        float weight = (o.x == 1 ? w.x : 1.0 - w.x) * (o.y == 1 ? w.y : 1.0 - w.y);
        uint index = uint(t.y) * res + uint(t.x);
        for (uint ch = 0; ch < 3; ++ch) {
            uint v = uint(power[ch] * weight * CAUSTIC_FIXED_SCALE + 0.5);
            if (v > 0) InterlockedAdd(c.accumMap[ch * plane + index], v);
        }
    }
}

void splatVolume(GpuCaustics* c, float2 uv, uint layer, float3 power) {
    uint3 grid = c.volumeGrid;
    float2 f = uv * float2(grid.xy) - 0.5;
    int2 b = int2(floor(f));
    float2 w = f - float2(b);
    uint plane = grid.x * grid.y * grid.z;
    for (uint k = 0; k < 4; ++k) {
        int2 o = int2(k & 1, k >> 1);
        int2 t = b + o;
        if (any(t < 0) || any(t >= int2(grid.xy))) continue;
        float weight = (o.x == 1 ? w.x : 1.0 - w.x) * (o.y == 1 ? w.y : 1.0 - w.y);
        uint index = (layer * grid.y + uint(t.y)) * grid.x + uint(t.x);
        for (uint ch = 0; ch < 3; ++ch) {
            uint v = uint(power[ch] * weight * CAUSTIC_FIXED_SCALE + 0.5);
            if (v > 0) InterlockedAdd(c.accumVolume[ch * plane + index], v);
        }
    }
}

/// Follows one photon (of one wavelength band when `power` holds a single channel) from
/// the transmissive front face at `P` to the opaque surface it lands on.
void tracePhoton(GpuCaustics* c, GpuMaterial m, int2 texel, float3 P, float3 N, float ior, float thickness,
                 float3 power, bool volume) {
    float3 L = c.lightDir;
    float3 start = P;
    float3 dir = L;
    bool inMedium = false; // the photon stays inside the volume until it lands (water)
    float cosIn = saturate(dot(-L, N));
    power *= 1.0 - fresnel(cosIn, ior);
    if (thickness > 0.0) {
        float3 T0 = refract(L, N, 1.0 / ior);
        if (dot(T0, T0) < 1e-6) return;
        float slack = 0.01 / c.depthRange;
        float back = loadTexture2D(c.depthBack, texel).r;
        float opaque = loadTexture2D(c.depthOpaque, texel).r;
        if (back > opaque + slack) {
            // A closed volume: find where the refracted ray meets the back faces (the
            // back-face depth under the front texel scaled by the ray's slant, as in
            // Wyman 2005), then refract out through the back face's normal there.
            float2 uv = (float2(texel) + 0.5) / float(c.resolution);
            float along = max(dot(causticWorld(c, uv, back) - P, L), 0.0);
            float3 P1 = P + T0 * (along / max(dot(T0, L), 0.2));
            float3 q1 = causticCoord(c, P1);
            // Filtered: the nearest texel's normal turns the tessellation into rings.
            float3 N1 = sampleTexture2DLevel(c.backNormal, SAMPLER_LINEAR_CLAMP, q1.xy, 0.0).xyz;
            if (dot(N1, N1) < 0.25) N1 = loadTexture2D(c.backNormal, texel).xyz;
            if (dot(N1, N1) < 0.25) N1 = -L;
            N1 = normalize(N1);
            float3 n = dot(T0, N1) > 0.0 ? -N1 : N1; // faces the ray
            float3 T1 = refract(T0, n, ior);
            if (dot(T1, T1) < 1e-6) {
                T1 = reflect(T0, n); // total internal reflection: leave along the reflection
            } else {
                power *= 1.0 - fresnel(abs(dot(T1, N1)), ior);
            }
            power *= absorption(m, length(P1 - P));
            start = P1;
            dir = normalize(T1);
        } else {
            // One interface (a water surface): the photon continues in the medium.
            dir = normalize(T0);
            inMedium = true;
        }
    }

    // Follow the ray in the light's clip space (affine for an orthographic box) until it
    // passes behind the opaque depth map: a linear search, then bisection.
    float3 q0 = causticCoord(c, start);
    float3 dq = causticCoord(c, start + dir) - q0; // per meter
    if (dq.z > -1e-6) return;                      // heading toward the light
    float tFar = q0.z / -dq.z;                     // meters to the far plane
    const uint kSteps = 32;
    float tPrev = 0.0;
    float tHit = -1.0;
    for (uint s = 1; s <= kSteps; ++s) {
        float t = tFar * float(s) / float(kSteps);
        float3 q = q0 + dq * t;
        if (any(q.xy < 0.0) || any(q.xy > 1.0)) break;
        if (q.z <= loadTexture2D(c.depthOpaque, causticTexel(c, q.xy)).r) {
            float lo = tPrev, hi = t;
            for (uint b = 0; b < 6; ++b) {
                float mid = 0.5 * (lo + hi);
                float3 qm = q0 + dq * mid;
                if (qm.z <= loadTexture2D(c.depthOpaque, causticTexel(c, qm.xy)).r) {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            tHit = hi;
            break;
        }
        tPrev = t;
    }
    if (tHit < 0.0) return;
    float3 qLand = q0 + dq * tHit;
    splatMap(c, qLand.xy, inMedium ? power * absorption(m, tHit) : power);

    if (volume) {
        // Every depth layer of the volume the photon crosses on its way down.
        for (uint k = 0; k < c.volumeGrid.z; ++k) {
            float d = 1.0 - (float(k) + 0.5) / float(c.volumeGrid.z);
            if (d >= q0.z || d <= qLand.z) continue;
            float t = (q0.z - d) / -dq.z;
            float3 q = q0 + dq * t;
            float3 p = (inMedium ? power * absorption(m, t) : power) * c.volumeRatio;
            splatVolume(c, q.xy, k, p);
        }
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csPhotons(uint3 id: SV_DispatchThreadID) {
    SceneGlobals* g = gPush.globals;
    GpuCaustics* c = g.caustics;
    if (any(id.xy >= uint2(c.resolution))) return;
    int2 texel = int2(id.xy);
    float drawId = loadTexture2D(c.frontDraw, texel).r;
    if (drawId < 0.5) return;
    float3 tint = loadTexture2D(c.frontTint, texel).rgb;
    if (all(tint <= 0.0)) return;
    float4 nt = loadTexture2D(c.frontNormal, texel);
    float3 N = normalize(nt.xyz);
    if (dot(N, c.lightDir) > 0.0) N = -N; // toward the light
    float thickness = nt.w;
    GpuMaterial m = g.materials[materialIndex(g.draws[uint(drawId + 0.5) - 1])];

    float2 uv = (float2(texel) + 0.5) / float(c.resolution);
    float3 P = causticWorld(c, uv, loadTexture2D(c.depthFront, texel).r);
    float ior = max(m.ior, 1.0);
    bool volume = (c.flags & CAUSTICS_VOLUMETRIC) != 0 && all(id.xy % c.volumeStride == 0);
    if (m.dispersion > 0.0 && thickness > 0.0) {
        // KHR_materials_dispersion: red, green and blue refract with iors spread around
        // the material's by (ior - 1) * 0.025 * dispersion.
        float halfSpread = (ior - 1.0) * 0.025 * m.dispersion;
        tracePhoton(c, m, texel, P, N, max(ior - halfSpread, 1.0), thickness, float3(tint.r, 0.0, 0.0), volume);
        tracePhoton(c, m, texel, P, N, ior, thickness, float3(0.0, tint.g, 0.0), volume);
        tracePhoton(c, m, texel, P, N, ior + halfSpread, thickness, float3(0.0, 0.0, tint.b), volume);
    } else {
        tracePhoton(c, m, texel, P, N, ior, thickness, tint, volume);
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csResolveMap(uint3 id: SV_DispatchThreadID) {
    GpuCaustics* c = gPush.globals.caustics;
    uint res = c.resolution;
    if (any(id.xy >= uint2(res))) return;
    // A 5 x 5 binomial filter (one photon per texel is too sparse where the light spreads)
    // that stays on one surface: texels whose opaque depth differs are left out.
    const float kWeights[5] = { 1.0, 4.0, 6.0, 4.0, 1.0 };
    uint plane = res * res;
    float center = loadTexture2D(c.depthOpaque, int2(id.xy)).r;
    float tolerance = (0.03 + 3.0 * c.texelSize) / c.depthRange;
    float3 v = 0.0;
    float total = 0.0;
    for (int y = -2; y <= 2; ++y) {
        int ty = int(id.y) + y;
        if (ty < 0 || ty >= int(res)) continue;
        for (int x = -2; x <= 2; ++x) {
            int tx = int(id.x) + x;
            if (tx < 0 || tx >= int(res)) continue;
            if (abs(loadTexture2D(c.depthOpaque, int2(tx, ty)).r - center) > tolerance) continue;
            uint index = uint(ty) * res + uint(tx);
            float w = kWeights[x + 2] * kWeights[y + 2];
            v += w * float3(c.accumMap[index], c.accumMap[plane + index], c.accumMap[2 * plane + index]);
            total += w;
        }
    }
    storeImage2D(c.mapOut, id.xy, float4(v / (total * CAUSTIC_FIXED_SCALE), 1.0));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csResolveVolume(uint3 id: SV_DispatchThreadID) {
    GpuCaustics* c = gPush.globals.caustics;
    uint3 grid = c.volumeGrid;
    if (any(id >= grid)) return;
    // A 3 x 3 binomial filter across each layer: the volume's photons are sparse.
    uint plane = grid.x * grid.y * grid.z;
    float3 v = 0.0;
    float total = 0.0;
    for (int y = -1; y <= 1; ++y) {
        int ty = int(id.y) + y;
        if (ty < 0 || ty >= int(grid.y)) continue;
        for (int x = -1; x <= 1; ++x) {
            int tx = int(id.x) + x;
            if (tx < 0 || tx >= int(grid.x)) continue;
            uint index = (id.z * grid.y + uint(ty)) * grid.x + uint(tx);
            float w = (x == 0 ? 2.0 : 1.0) * (y == 0 ? 2.0 : 1.0);
            v += w * float3(c.accumVolume[index], c.accumVolume[plane + index], c.accumVolume[2 * plane + index]);
            total += w;
        }
    }
    storeImage3D(c.volumeOut, id, float4(v / (total * CAUSTIC_FIXED_SCALE), 1.0));
}
