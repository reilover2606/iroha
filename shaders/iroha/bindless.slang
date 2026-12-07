// iroha bindless resource access.
//
// Every pipeline shares one descriptor set (set 0) holding unbounded arrays of all
// resources. Shaders receive plain u32 indices (normally through push constants) and
// index these arrays. Buffers are not in the set: pass their 64-bit device address
// instead.
//
// The binding numbers must match iroha::bindless::k*Binding in
// engine/include/iroha/render/bindless.hpp.
//
//   import iroha.bindless;
//   float4 c = sampleTexture2D(pc.albedo, SAMPLER_LINEAR_REPEAT, uv);

module bindless;

// Several declarations alias the same binding (Vulkan permits this); use the one that
// matches the image's view type.
[[vk::binding(0, 0)]] public Texture2D gTextures2D[];
[[vk::binding(0, 0)]] public Texture2DArray gTextures2DArray[];
[[vk::binding(0, 0)]] public TextureCube gTexturesCube[];
[[vk::binding(0, 0)]] public Texture3D gTextures3D[];

[[vk::binding(1, 0)]] public RWTexture2D<float4> gStorage2D[];
[[vk::binding(1, 0)]] public RWTexture2DArray<float4> gStorage2DArray[];
[[vk::binding(1, 0)]] public RWTexture3D<float4> gStorage3D[];

// Depth textures for comparison sampling (shadow maps) alias the sampled-image binding.
[[vk::binding(0, 0)]] public Texture2D<float> gDepthTextures2D[];
[[vk::binding(0, 0)]] public TextureCube<float> gDepthTexturesCube[];

[[vk::binding(2, 0)]] public SamplerState gSamplers[];
// Comparison samplers (SamplerDesc::compareEnable) alias the sampler binding.
[[vk::binding(2, 0)]] public SamplerComparisonState gComparisonSamplers[];

// Built-in samplers, registered first by the renderer (iroha::DefaultSampler).
public static const uint SAMPLER_LINEAR_REPEAT = 0;
public static const uint SAMPLER_LINEAR_CLAMP = 1;
public static const uint SAMPLER_NEAREST_REPEAT = 2;
public static const uint SAMPLER_NEAREST_CLAMP = 3;

public static const uint INVALID_INDEX = 0xFFFFFFFF;

public float4 sampleTexture2D(uint texture, uint samplerIndex, float2 uv) {
    return gTextures2D[NonUniformResourceIndex(texture)].Sample(
        gSamplers[NonUniformResourceIndex(samplerIndex)], uv);
}

public float4 sampleTexture2DLevel(uint texture, uint samplerIndex, float2 uv, float lod) {
    return gTextures2D[NonUniformResourceIndex(texture)].SampleLevel(
        gSamplers[NonUniformResourceIndex(samplerIndex)], uv, lod);
}

/// Hardware depth comparison: the fraction of the 2x2 bilinear footprint for which
/// `reference <op> depth` holds, with the sampler's compare op.
public float sampleDepthCompare(uint texture, uint comparisonSampler, float2 uv, float reference) {
    return gDepthTextures2D[NonUniformResourceIndex(texture)].SampleCmpLevelZero(
        gComparisonSamplers[NonUniformResourceIndex(comparisonSampler)], uv, reference);
}

/// The same for a cube depth map (point-light shadows), looked up by direction.
public float sampleDepthCubeCompare(uint texture, uint comparisonSampler, float3 dir, float reference) {
    return gDepthTexturesCube[NonUniformResourceIndex(texture)].SampleCmpLevelZero(
        gComparisonSamplers[NonUniformResourceIndex(comparisonSampler)], dir, reference);
}

public float4 loadTexture2D(uint texture, int2 pixel, int mip = 0) {
    return gTextures2D[NonUniformResourceIndex(texture)].Load(int3(pixel, mip));
}

public uint2 textureSize2D(uint texture) {
    uint w, h;
    gTextures2D[NonUniformResourceIndex(texture)].GetDimensions(w, h);
    return uint2(w, h);
}

public void storeImage2D(uint image, uint2 pixel, float4 value) {
    gStorage2D[NonUniformResourceIndex(image)][pixel] = value;
}

public float4 loadImage2D(uint image, uint2 pixel) {
    return gStorage2D[NonUniformResourceIndex(image)][pixel];
}

public uint2 imageSize2D(uint image) {
    uint w, h;
    gStorage2D[NonUniformResourceIndex(image)].GetDimensions(w, h);
    return uint2(w, h);
}

public void storeImage2DArray(uint image, uint3 texel, float4 value) {
    gStorage2DArray[NonUniformResourceIndex(image)][texel] = value;
}

public float4 loadImage2DArray(uint image, uint3 texel) {
    return gStorage2DArray[NonUniformResourceIndex(image)][texel];
}

public float4 sampleTextureCubeLevel(uint texture, uint samplerIndex, float3 dir, float lod) {
    return gTexturesCube[NonUniformResourceIndex(texture)].SampleLevel(
        gSamplers[NonUniformResourceIndex(samplerIndex)], dir, lod);
}

public float4 sampleTexture3DLevel(uint texture, uint samplerIndex, float3 uvw, float lod) {
    return gTextures3D[NonUniformResourceIndex(texture)].SampleLevel(
        gSamplers[NonUniformResourceIndex(samplerIndex)], uvw, lod);
}

public float4 loadTexture3D(uint texture, int3 texel, int mip = 0) {
    return gTextures3D[NonUniformResourceIndex(texture)].Load(int4(texel, mip));
}

public void storeImage3D(uint image, uint3 texel, float4 value) {
    gStorage3D[NonUniformResourceIndex(image)][texel] = value;
}
