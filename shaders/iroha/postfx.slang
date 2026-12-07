// Shared by the PostProcess passes (passes/post*.slang): the GPU-side state and helpers.
module postfx;

/// GPU state of PostProcess (one per PostProcess, in a storage buffer). Mirrors the
/// layout read back in engine/src/render/post_process.cpp.
public struct PostState {
    public float exposure;         // factor applied to absolute luminance
    public float ev100;            // exposure value in use (after compensation)
    public float averageLuminance; // cd/m^2
    public uint initialized;
    public float focusDistance;    // meters: depth of field focus in use (auto focus)
    public uint focusInitialized;
    public float2 pad;
};

/// Distance along the view axis from reverse-Z depth, for a perspective projection with
/// proj[2][2] = p22 and proj[3][2] = p32 (finite or infinite far plane).
public float viewDistance(float depth, float p22, float p32) {
    return p32 / max(depth + p22, 1e-7);
}

/// Signed circle of confusion radius in pixels from the thin-lens model: negative in
/// front of the focus plane, positive behind it.
///   diameter on the sensor = A * f * (z - S) / (z * (S - f))
/// with A the aperture diameter (f / N), f the focal length, S the focus distance and z
/// the distance, all in meters; `pixelsPerMeter` = image height / sensor height.
public float circleOfConfusion(float distance, float focusDistance, float focalLength, float apertureDiameter,
                               float pixelsPerMeter) {
    float s = max(focusDistance, focalLength * 1.01);
    float diameter = apertureDiameter * focalLength * (distance - s) / (max(distance, 1e-4) * (s - focalLength));
    return 0.5 * diameter * pixelsPerMeter;
}

/// Karis weight: 1 / (1 + luma), used to tame fireflies when averaging HDR samples.
public float karisWeight(float3 c) {
    return 1.0 / (1.0 + dot(c, float3(0.2126, 0.7152, 0.0722)));
}
