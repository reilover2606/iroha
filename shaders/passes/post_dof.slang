// Depth of field for iroha::PostProcess: thin-lens circle of confusion from the camera's
// focal length, aperture (f-stop) and focus distance; half-resolution gather with
// separate near and far fields (scatter-as-gather).
//
// Entry points (compute):
//   csFocus       1 thread: focus distance in use (manual, or auto focus with adaptation)
//   csPrefilter   half res: color (Karis-weighted 2x2) + signed CoC in half-res pixels
//   csTiles       one thread per 8x8 half-res tile: largest near CoC and far CoC
//   csDilate      3x3 max of the tiles (near blur spills over in-focus neighbors)
//   csGather      half res: ring gather into far (rgb) and near (rgb + coverage) layers
//   csComposite   full res: blends the sharp image, the far layer and the near layer

import iroha.common;
import iroha.bindless;
import iroha.tonemap;
import iroha.postfx;

static const uint TILE = 8; // half-res pixels per tile side (16 full-res pixels)

// -- Focus ------------------------------------------------------------------------------

struct FocusPush {
    PostState* state;
    uint depth;         // sampled: reverse-Z depth
    uint autoFocus;     // 1 = measure at focusPoint
    uint2 size;         // depth size
    float2 focusPoint;  // UV
    float p22;
    float p32;
    float manualFocus;  // meters
    float deltaTime;
    float speed;        // 1/s
    uint reset;
};

[[vk::push_constant]] ConstantBuffer<FocusPush> gFocus;

[shader("compute")]
[numthreads(1, 1, 1)]
void csFocus() {
    FocusPush pc = gFocus;
    PostState* s = pc.state;
    float target = pc.manualFocus;
    if (pc.autoFocus != 0u) {
        // Nearest of five taps around the focus point, so thin objects are not missed.
        int2 c = int2(pc.focusPoint * float2(pc.size));
        int2 last = int2(pc.size) - 1;
        int r = max(int(pc.size.y) / 100, 1);
        const int2 offsets[5] = { int2(0, 0), int2(-r, 0), int2(r, 0), int2(0, -r), int2(0, r) };
        float nearest = 1e9;
        for (uint i = 0; i < 5; ++i) {
            float d = loadTexture2D(pc.depth, clamp(c + offsets[i], int2(0), last)).r;
            nearest = min(nearest, viewDistance(d, pc.p22, pc.p32));
        }
        target = min(nearest, 10000.0);
        if (pc.reset == 0u && s.focusInitialized != 0u) {
            // Adapt in log space: focusing from 1 m to 2 m takes as long as 10 m to 20 m.
            float k = 1.0 - exp(-pc.deltaTime * pc.speed);
            target = exp2(lerp(log2(max(s.focusDistance, 1e-3)), log2(target), k));
        }
    }
    s.focusDistance = target;
    s.focusInitialized = 1u;
}

// -- CoC and prefilter ----------------------------------------------------------------------

struct CocPush {
    PostState* state;
    uint color;          // sampled: full-res HDR
    uint depth;          // sampled: full-res depth
    uint target;         // storage: half-res RGBA16F (rgb, CoC in half-res pixels)
    float p22;
    float p32;
    float focalLength;   // meters
    float aperture;      // aperture diameter, meters
    float pixelsPerMeter;// full-res image height / sensor height
    float maxCoc;        // full-res pixels
    uint pad;            // uint2 members are 8-byte aligned in push constants
    uint2 fullSize;
    uint2 halfSize;
};

float cocAt(CocPush pc, int2 p) {
    float d = loadTexture2D(pc.depth, p).r;
    float c = circleOfConfusion(viewDistance(d, pc.p22, pc.p32), pc.state.focusDistance, pc.focalLength, pc.aperture,
                                pc.pixelsPerMeter);
    return clamp(c, -pc.maxCoc, pc.maxCoc);
}

[[vk::push_constant]] ConstantBuffer<CocPush> gCoc;

[shader("compute")]
[numthreads(8, 8, 1)]
void csPrefilter(uint3 id: SV_DispatchThreadID) {
    CocPush pc = gCoc;
    if (any(id.xy >= pc.halfSize)) return;
    int2 last = int2(pc.fullSize) - 1;
    float3 sum = float3(0.0);
    float weight = 0.0;
    float coc = 0.0;
    for (uint i = 0; i < 4; ++i) {
        int2 p = min(int2(id.xy) * 2 + int2(i & 1, i >> 1), last);
        float3 c = max(loadTexture2D(pc.color, p).rgb, 0.0);
        float w = karisWeight(c);
        sum += c * w;
        weight += w;
        float k = cocAt(pc, p);
        if (abs(k) > abs(coc)) coc = k; // keep the strongest blur of the 2x2 block
    }
    storeImage2D(pc.target, id.xy, float4(sum / weight, coc * 0.5));
}

// -- Tiles ---------------------------------------------------------------------------------

struct TilePush {
    uint source;   // sampled: prefiltered (a = CoC) or tiles
    uint target;   // storage: tiles, x = largest near CoC radius (positive), y = largest far CoC
    uint2 sourceSize;
    uint2 tileCount;
};

[[vk::push_constant]] ConstantBuffer<TilePush> gTile;

[shader("compute")]
[numthreads(8, 8, 1)]
void csTiles(uint3 id: SV_DispatchThreadID) {
    TilePush pc = gTile;
    if (any(id.xy >= pc.tileCount)) return;
    int2 last = int2(pc.sourceSize) - 1;
    float nearMax = 0.0;
    float farMax = 0.0;
    for (uint y = 0; y < TILE; ++y) {
        for (uint x = 0; x < TILE; ++x) {
            float c = loadTexture2D(pc.source, min(int2(id.xy * TILE + uint2(x, y)), last)).a;
            nearMax = max(nearMax, -c);
            farMax = max(farMax, c);
        }
    }
    storeImage2D(pc.target, id.xy, float4(nearMax, farMax, 0.0, 0.0));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csDilate(uint3 id: SV_DispatchThreadID) {
    TilePush pc = gTile;
    if (any(id.xy >= pc.tileCount)) return;
    int2 last = int2(pc.tileCount) - 1;
    float2 m = float2(0.0);
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            m = max(m, loadTexture2D(pc.source, clamp(int2(id.xy) + int2(x, y), int2(0), last)).xy);
        }
    }
    storeImage2D(pc.target, id.xy, float4(m, 0.0, 0.0));
}

// -- Gather --------------------------------------------------------------------------------

static const uint RINGS = 4; // 8, 16, 24 and 32 samples: 80 plus the center

struct GatherPush {
    uint source;    // sampled: prefiltered half-res color + CoC
    uint tiles;     // sampled: dilated tiles
    uint far;       // storage: far layer (rgb)
    uint near;      // storage: near layer (rgb, a = coverage)
    uint2 size;     // half res
    uint frame;
    uint pad;
};

[[vk::push_constant]] ConstantBuffer<GatherPush> gGather;

[shader("compute")]
[numthreads(8, 8, 1)]
void csGather(uint3 id: SV_DispatchThreadID) {
    GatherPush pc = gGather;
    if (any(id.xy >= pc.size)) return;
    int2 p = int2(id.xy);
    int2 last = int2(pc.size) - 1;
    float4 center = loadTexture2D(pc.source, p);
    float cc = center.a;
    float nearTile = loadTexture2D(pc.tiles, p / int(TILE)).x;
    float radius = max(abs(cc), nearTile);
    if (radius < 0.5) {
        storeImage2D(pc.far, id.xy, float4(center.rgb, 1.0));
        storeImage2D(pc.near, id.xy, float4(center.rgb, 0.0));
        return;
    }

    float spacing = radius / float(RINGS);
    float3 farSum = float3(0.0);
    float farWeight = 0.0;
    float3 nearSum = float3(0.0);
    float nearWeight = 0.0;
    if (cc >= 0.0) {
        farSum = center.rgb;
        farWeight = 1.0;
    } else {
        nearSum = center.rgb;
        nearWeight = 1.0;
    }
    float count = 1.0;
    // Rotate the rings per pixel and frame; TAA averages the noise away.
    float rotation = interleavedGradientNoise(float2(id.xy), pc.frame) * TWO_PI;
    for (uint ring = 1; ring <= RINGS; ++ring) {
        float r = spacing * float(ring);
        uint n = ring * 8u;
        for (uint k = 0; k < n; ++k) {
            float a = rotation + TWO_PI * (float(k) + 0.5 * float(ring & 1u)) / float(n);
            int2 q = clamp(p + int2(round(float2(cos(a), sin(a)) * r)), int2(0), last);
            float4 s = loadTexture2D(pc.source, q);
            float cs = s.a;
            // Background: a sample covers this pixel if its blur reaches it, but never
            // more than this pixel's own blur (in-focus foreground stays sharp).
            float wFar = cs > 0.0 ? saturate(min(cs, max(cc, 0.0)) - r + spacing) : 0.0;
            // Foreground: blurs over everything behind it.
            float wNear = cs < 0.0 ? saturate(-cs - r + spacing) : 0.0;
            farSum += s.rgb * wFar;
            farWeight += wFar;
            nearSum += s.rgb * wNear;
            nearWeight += wNear;
            count += 1.0;
        }
    }
    float3 farColor = farWeight > 0.0 ? farSum / farWeight : center.rgb;
    float3 nearColor = nearWeight > 0.0 ? nearSum / nearWeight : center.rgb;
    // Coverage of the near field: the fraction of the disk its samples cover.
    float coverage = saturate(2.0 * nearWeight / count);
    if (cc < -0.5) coverage = max(coverage, saturate(-cc - 0.5));
    storeImage2D(pc.far, id.xy, float4(farColor, 1.0));
    storeImage2D(pc.near, id.xy, float4(nearColor, coverage));
}

// -- Composite -----------------------------------------------------------------------------

struct CompositePush {
    PostState* state;
    uint color;          // sampled: full-res sharp HDR
    uint depth;          // sampled: full-res depth
    uint far;            // sampled: half-res far layer
    uint near;           // sampled: half-res near layer
    uint target;         // storage: full-res result
    uint linearClamp;
    float p22;
    float p32;
    float focalLength;
    float aperture;
    float pixelsPerMeter;
    float maxCoc;
    uint2 size;
};

[[vk::push_constant]] ConstantBuffer<CompositePush> gComposite;

[shader("compute")]
[numthreads(8, 8, 1)]
void csComposite(uint3 id: SV_DispatchThreadID) {
    CompositePush pc = gComposite;
    if (any(id.xy >= pc.size)) return;
    float2 uv = (float2(id.xy) + 0.5) / float2(pc.size);
    float3 sharp = loadTexture2D(pc.color, int2(id.xy)).rgb;
    float d = loadTexture2D(pc.depth, int2(id.xy)).r;
    float coc = clamp(circleOfConfusion(viewDistance(d, pc.p22, pc.p32), pc.state.focusDistance, pc.focalLength,
                                        pc.aperture, pc.pixelsPerMeter),
                      -pc.maxCoc, pc.maxCoc);
    float3 far = sampleTexture2DLevel(pc.far, pc.linearClamp, uv, 0.0).rgb;
    float4 near = sampleTexture2DLevel(pc.near, pc.linearClamp, uv, 0.0);
    // Below about a pixel of blur the sharp full-res image is better than the half-res layer.
    float3 result = lerp(sharp, far, smoothstep(0.5, 2.0, coc));
    result = lerp(result, near.rgb, near.a);
    storeImage2D(pc.target, id.xy, float4(result, 1.0));
}
