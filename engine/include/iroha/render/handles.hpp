#pragma once

/// @file handles.hpp
/// @brief What GpuScene's objects are referred to by.

#include "iroha/core/types.hpp"

namespace iroha {

/// @brief Generational handle. `Tag` only distinguishes the handle types.
template <class Tag>
struct Handle {
    static constexpr u32 kInvalid = 0xFFFFFFFFu;
    u32 index = kInvalid;
    u32 generation = 0;
    [[nodiscard]] bool valid() const { return index != kInvalid; }
    bool operator==(const Handle&) const = default;
};

using MeshHandle = Handle<struct MeshTag>;
using TextureHandle = Handle<struct TextureTag>;
using MaterialHandle = Handle<struct MaterialTag>;
using InstanceHandle = Handle<struct InstanceTag>;
using ModelHandle = Handle<struct ModelTag>;
using LightHandle = Handle<struct LightTag>;
using FogVolumeHandle = Handle<struct FogVolumeTag>;
using ReflectionProbeHandle = Handle<struct ReflectionProbeTag>;

} // namespace iroha
