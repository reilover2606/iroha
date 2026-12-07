#pragma once

/// @file display.hpp
/// @brief Display output modes: SDR, HDR10 and scRGB, with paper-white and peak
/// brightness.
///
/// The Renderer asks the swapchain for the requested mode and falls back to SDR when the
/// surface does not offer it (Renderer::displayMode() is what you got). PostProcess
/// encodes for the frame's mode (FrameContext::display):
///
///   mode   swapchain format / color space                 values in the target
///   Sdr    B8G8R8A8 (or R8G8B8A8) UNORM, sRGB nonlinear   sRGB-encoded Rec.709, 0..1
///   Hdr10  A2B10G10R10 (or A2R10G10B10) UNORM, HDR10 ST2084  PQ-encoded Rec.2020 nits
///   ScRgb  R16G16B16A16 SFLOAT, extended sRGB linear       linear Rec.709, 1.0 = 80 nits
///
/// HDR modes need VK_EXT_swapchain_colorspace (instance) and a display, driver and OS
/// with HDR turned on. VK_EXT_hdr_metadata, when present, receives the peak brightness.

#include "iroha/core/types.hpp"

namespace iroha {

enum class DisplayMode : u8 {
    Sdr,   ///< standard dynamic range, sRGB (always available)
    Hdr10, ///< PQ (SMPTE ST 2084) with BT.2020 primaries, 10 bits per channel
    ScRgb, ///< linear BT.709 in FP16, values above 1.0 brighter than 80 nits
};

struct DisplaySettings {
    /// Brightness of scene white (a tonemapped 1.0) and of the debug UI in HDR modes, in
    /// nits. 203 is the BT.2408 reference white; raise it in bright rooms.
    f32 paperWhiteNits = 203.f;
    /// The display's peak brightness in nits: the tonemapper rolls highlights off toward
    /// it. Also sent as HDR metadata when VK_EXT_hdr_metadata is available.
    f32 peakNits = 1000.f;
    /// The display's black level in nits (HDR metadata only).
    f32 minNits = 0.005f;
};

/// @brief The encoding a frame is presented with: FrameContext::display, also accepted by
/// PostProcess::addPasses to encode for another mode (e.g. to preview HDR on SDR).
struct DisplayOutput {
    DisplayMode mode = DisplayMode::Sdr;
    DisplaySettings settings;
    /// Peak over paper white (>= 1): the range of tonemapped values above scene white.
    [[nodiscard]] f32 headroom() const {
        if (mode == DisplayMode::Sdr || settings.paperWhiteNits <= 0.f) return 1.f;
        return settings.peakNits > settings.paperWhiteNits ? settings.peakNits / settings.paperWhiteNits : 1.f;
    }
};

[[nodiscard]] const char* displayModeName(DisplayMode mode);

} // namespace iroha
