#include "iroha/assets/model.hpp"
#include "iroha/core/log.hpp"

#include <fastgltf/core.hpp>
#include <fastgltf/glm_element_traits.hpp>
#include <fastgltf/tools.hpp>
#include <fastgltf/types.hpp>
#include <simdjson.h>

#include <glm/geometric.hpp>
#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <variant>

namespace iroha {

usize ModelData::triangleCount() const {
    usize n = 0;
    for (const auto& m : meshes) n += m.indices.size() / 3;
    return n;
}

namespace assets {

namespace fs = std::filesystem;
namespace fg = fastgltf;

namespace {

static_assert(sizeof(fg::math::nmat4x4) == sizeof(glm::mat4), "fastgltf must use 32-bit floats");

glm::mat4 toGlm(const fg::math::nmat4x4& m) {
    glm::mat4 r(1.f);
    for (int c = 0; c < 4; ++c) {
        for (int row = 0; row < 4; ++row) r[c][row] = m[c][row];
    }
    return r;
}

glm::mat4 localMatrix(const fg::Node& node) {
    if (const auto* trs = std::get_if<fg::TRS>(&node.transform)) {
        const glm::vec3 t(trs->translation.x(), trs->translation.y(), trs->translation.z());
        const glm::quat q(trs->rotation.w(), trs->rotation.x(), trs->rotation.y(), trs->rotation.z());
        const glm::vec3 s(trs->scale.x(), trs->scale.y(), trs->scale.z());
        glm::mat4 m = glm::mat4_cast(q);
        m[0] *= s.x;
        m[1] *= s.y;
        m[2] *= s.z;
        m[3] = glm::vec4(t, 1.f);
        return m;
    }
    return toGlm(std::get<fg::math::nmat4x4>(node.transform));
}

VkFilter toFilter(fg::Filter f) {
    switch (f) {
    case fg::Filter::Nearest:
    case fg::Filter::NearestMipMapNearest:
    case fg::Filter::NearestMipMapLinear: return VK_FILTER_NEAREST;
    default: return VK_FILTER_LINEAR;
    }
}

VkSamplerMipmapMode toMipmapMode(fg::Filter f) {
    switch (f) {
    case fg::Filter::NearestMipMapNearest:
    case fg::Filter::LinearMipMapNearest: return VK_SAMPLER_MIPMAP_MODE_NEAREST;
    default: return VK_SAMPLER_MIPMAP_MODE_LINEAR;
    }
}

VkSamplerAddressMode toAddress(fg::Wrap w) {
    switch (w) {
    case fg::Wrap::ClampToEdge: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    case fg::Wrap::MirroredRepeat: return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
    default: return VK_SAMPLER_ADDRESS_MODE_REPEAT;
    }
}

/// Bytes of an image, wherever they live. Empty with `error` set on failure.
struct ImageBytes {
    std::vector<std::byte> owned;
    std::span<const std::byte> view;
    std::string error;
};

std::span<const std::byte> bufferBytes(const fg::Asset& asset, usize bufferIndex) {
    const auto& data = asset.buffers[bufferIndex].data;
    if (const auto* a = std::get_if<fg::sources::Array>(&data)) return {a->bytes.data(), a->bytes.size()};
    if (const auto* v = std::get_if<fg::sources::Vector>(&data)) return {v->bytes.data(), v->bytes.size()};
    if (const auto* b = std::get_if<fg::sources::ByteView>(&data)) return b->bytes;
    return {};
}

ImageBytes imageBytes(const fg::Asset& asset, const fg::Image& image, const fs::path& dir) {
    ImageBytes out;
    std::visit(
        [&](const auto& src) {
            using T = std::decay_t<decltype(src)>;
            if constexpr (std::is_same_v<T, fg::sources::Array>) {
                out.view = {src.bytes.data(), src.bytes.size()};
            } else if constexpr (std::is_same_v<T, fg::sources::Vector>) {
                out.view = {src.bytes.data(), src.bytes.size()};
            } else if constexpr (std::is_same_v<T, fg::sources::ByteView>) {
                out.view = src.bytes;
            } else if constexpr (std::is_same_v<T, fg::sources::BufferView>) {
                const auto& bv = asset.bufferViews[src.bufferViewIndex];
                const auto buf = bufferBytes(asset, bv.bufferIndex);
                if (buf.size() < bv.byteOffset + bv.byteLength) {
                    out.error = "buffer view out of range or buffer not loaded";
                } else {
                    out.view = buf.subspan(bv.byteOffset, bv.byteLength);
                }
            } else if constexpr (std::is_same_v<T, fg::sources::URI>) {
                const fs::path path = dir / src.uri->fspath();
                std::ifstream file(path, std::ios::binary | std::ios::ate);
                if (!file) {
                    out.error = "cannot open '" + path.string() + "'";
                    return;
                }
                const auto size = static_cast<usize>(file.tellg());
                const usize offset = std::min<usize>(src.fileByteOffset, size);
                out.owned.resize(size - offset);
                file.seekg(static_cast<std::streamoff>(offset));
                file.read(reinterpret_cast<char*>(out.owned.data()), static_cast<std::streamsize>(out.owned.size()));
                out.view = out.owned;
            } else {
                out.error = "unsupported image source";
            }
        },
        image.data);
    return out;
}

/// Decode the images flagged in `wanted`, in parallel. The others stay empty. Returns one
/// error message per image ("" on success).
std::vector<std::string> decodeImages(const fg::Asset& asset, const fs::path& dir, u32 threads,
                                      const ImageLoadOptions& options, const std::vector<u8>& wanted,
                                      ModelData& model) {
    const usize count = asset.images.size();
    model.images.resize(count);
    std::vector<std::string> errors(count);
    std::vector<usize> work;
    for (usize i = 0; i < count; ++i) {
        if (wanted[i] && !model.images[i].valid()) work.push_back(i);
    }
    std::atomic<usize> next{0};

    auto worker = [&] {
        for (usize w = next++; w < work.size(); w = next++) {
            const usize i = work[w];
            const auto& image = asset.images[i];
            const std::string name = image.name.empty() ? "image " + std::to_string(i) : image.name;
            ImageBytes bytes = imageBytes(asset, image, dir);
            if (!bytes.error.empty()) {
                errors[i] = name + ": " + bytes.error;
                continue;
            }
            auto decoded = loadImageFromMemory(bytes.view, name, options);
            if (!decoded) {
                errors[i] = decoded.error().message;
                continue;
            }
            model.images[i] = std::move(*decoded);
        }
    };

    if (threads == 0) threads = std::max(1u, std::thread::hardware_concurrency());
    threads = static_cast<u32>(std::clamp<usize>(work.size(), 1, threads));
    std::vector<std::thread> pool;
    for (u32 t = 1; t < threads; ++t) pool.emplace_back(worker);
    worker();
    for (auto& t : pool) t.join();
    return errors;
}

/// Decode the images the textures use: the KHR_texture_basisu (KTX2) source when there is
/// one, else `source`. A KTX2 image that fails falls back to the texture's `source`; images
/// that still fail become 1x1 magenta with a warning. Unused images (fallbacks nobody needs)
/// are never decoded.
void loadImages(const fg::Asset& asset, const fs::path& dir, const GltfLoadOptions& options, ModelData& model) {
    const usize count = asset.images.size();
    const ImageLoadOptions imageOptions{.compression = options.textureCompression};
    std::vector<u8> wanted(count, 0);
    for (const auto& tex : model.textures) {
        if (tex.image >= 0 && static_cast<usize>(tex.image) < count) wanted[tex.image] = 1;
    }
    std::vector<std::string> errors = decodeImages(asset, dir, options.decodeThreads, imageOptions, wanted, model);

    // Fallbacks for failed KTX2 sources.
    std::vector<u8> fallback(count, 0);
    for (usize t = 0; t < model.textures.size(); ++t) {
        const auto& src = asset.textures[t];
        const i32 image = model.textures[t].image;
        if (image < 0 || errors[image].empty() || !src.imageIndex || *src.imageIndex == static_cast<usize>(image))
            continue;
        if (*src.imageIndex < count) fallback[*src.imageIndex] = 1;
    }
    if (std::find(fallback.begin(), fallback.end(), u8(1)) != fallback.end()) {
        std::vector<std::string> fallbackErrors =
            decodeImages(asset, dir, options.decodeThreads, imageOptions, fallback, model);
        for (usize t = 0; t < model.textures.size(); ++t) {
            const auto& src = asset.textures[t];
            TextureData& tex = model.textures[t];
            if (tex.image < 0 || errors[tex.image].empty() || !src.imageIndex) continue;
            const usize alt = *src.imageIndex;
            if (alt < count && model.images[alt].valid()) {
                model.warnings.push_back("KTX2 image failed (" + errors[tex.image] + "); texture '" + tex.name +
                                         "' uses its fallback image");
                tex.image = static_cast<i32>(alt);
            }
        }
        for (usize i = 0; i < count; ++i) {
            if (!fallbackErrors[i].empty()) errors[i] = fallbackErrors[i];
        }
    }

    for (usize i = 0; i < count; ++i) {
        if (errors[i].empty() || model.images[i].valid()) continue;
        model.warnings.push_back("image decode failed (" + errors[i] + "); using a placeholder");
        model.images[i] = solidImage(1, 1, 255, 0, 255);
        model.images[i].name = "missing";
    }
}

TextureRef textureRef(const fg::TextureInfo& info, ModelData& model, std::string_view slot) {
    TextureRef ref;
    ref.texture = static_cast<i32>(info.textureIndex);
    ref.texCoord = static_cast<u32>(info.texCoordIndex);
    if (ref.texCoord != 0) {
        model.warnings.push_back(std::format("{} uses TEXCOORD_{}; only TEXCOORD_0 is supported", slot, ref.texCoord));
    }
    if (info.transform) model.warnings.push_back(std::format("{} uses KHR_texture_transform (ignored)", slot));
    return ref;
}

template <class OptionalTextureInfo>
TextureRef optionalRef(const OptionalTextureInfo& info, ModelData& model, std::string_view slot) {
    return info ? textureRef(*info, model, slot) : TextureRef{};
}

void loadMaterials(const fg::Asset& asset, ModelData& model) {
    for (const auto& m : asset.materials) {
        MaterialData mat;
        mat.name = m.name;
        const auto& pbr = m.pbrData;
        mat.baseColorFactor = {pbr.baseColorFactor.x(), pbr.baseColorFactor.y(), pbr.baseColorFactor.z(),
                               pbr.baseColorFactor.w()};
        mat.baseColorTexture = optionalRef(pbr.baseColorTexture, model, "baseColorTexture");
        mat.metallicFactor = pbr.metallicFactor;
        mat.roughnessFactor = pbr.roughnessFactor;
        mat.metallicRoughnessTexture = optionalRef(pbr.metallicRoughnessTexture, model, "metallicRoughnessTexture");
        if (m.normalTexture) {
            mat.normalTexture = textureRef(*m.normalTexture, model, "normalTexture");
            mat.normalScale = m.normalTexture->scale;
        }
        if (m.occlusionTexture) {
            mat.occlusionTexture = textureRef(*m.occlusionTexture, model, "occlusionTexture");
            mat.occlusionStrength = m.occlusionTexture->strength;
        }
        if (m.emissiveTexture) mat.emissiveTexture = textureRef(*m.emissiveTexture, model, "emissiveTexture");
        mat.emissiveFactor = {m.emissiveFactor.x(), m.emissiveFactor.y(), m.emissiveFactor.z()};
        mat.emissiveStrength = m.emissiveStrength;
        mat.alphaMode = m.alphaMode == fg::AlphaMode::Mask    ? AlphaMode::Mask
                        : m.alphaMode == fg::AlphaMode::Blend ? AlphaMode::Blend
                                                              : AlphaMode::Opaque;
        mat.alphaCutoff = m.alphaCutoff;
        mat.doubleSided = m.doubleSided;
        mat.unlit = m.unlit;
        mat.ior = m.ior;
        mat.dispersion = m.dispersion;
        if (m.transmission) {
            mat.transmissionFactor = m.transmission->transmissionFactor;
            mat.transmissionTexture = optionalRef(m.transmission->transmissionTexture, model, "transmissionTexture");
        }
        if (m.volume) {
            mat.thicknessFactor = m.volume->thicknessFactor;
            mat.thicknessTexture = optionalRef(m.volume->thicknessTexture, model, "thicknessTexture");
            mat.attenuationColor = {m.volume->attenuationColor.x(), m.volume->attenuationColor.y(),
                                    m.volume->attenuationColor.z()};
            mat.attenuationDistance = std::isinf(m.volume->attenuationDistance) ? 0.f : m.volume->attenuationDistance;
        }
        if (m.anisotropy) {
            mat.anisotropyStrength = m.anisotropy->anisotropyStrength;
            mat.anisotropyRotation = m.anisotropy->anisotropyRotation;
            mat.anisotropyTexture = optionalRef(m.anisotropy->anisotropyTexture, model, "anisotropyTexture");
        }
        if (m.sheen) {
            const auto& sh = *m.sheen;
            mat.sheenColorFactor = {sh.sheenColorFactor.x(), sh.sheenColorFactor.y(), sh.sheenColorFactor.z()};
            mat.sheenColorTexture = optionalRef(sh.sheenColorTexture, model, "sheenColorTexture");
            mat.sheenRoughnessFactor = sh.sheenRoughnessFactor;
            mat.sheenRoughnessTexture = optionalRef(sh.sheenRoughnessTexture, model, "sheenRoughnessTexture");
        }
        if (m.clearcoat) {
            const auto& cc = *m.clearcoat;
            mat.clearcoatFactor = cc.clearcoatFactor;
            mat.clearcoatTexture = optionalRef(cc.clearcoatTexture, model, "clearcoatTexture");
            mat.clearcoatRoughnessFactor = cc.clearcoatRoughnessFactor;
            mat.clearcoatRoughnessTexture = optionalRef(cc.clearcoatRoughnessTexture, model, "clearcoatRoughnessTexture");
            if (cc.clearcoatNormalTexture) {
                mat.clearcoatNormalTexture = textureRef(*cc.clearcoatNormalTexture, model, "clearcoatNormalTexture");
                mat.clearcoatNormalScale = cc.clearcoatNormalTexture->scale;
            }
        }
        if (m.diffuseTransmission) {
            const auto& dt = *m.diffuseTransmission;
            mat.diffuseTransmissionFactor = dt.diffuseTransmissionFactor;
            mat.diffuseTransmissionTexture =
                optionalRef(dt.diffuseTransmissionTexture, model, "diffuseTransmissionTexture");
            mat.diffuseTransmissionColorFactor = {dt.diffuseTransmissionColorFactor.x(),
                                                  dt.diffuseTransmissionColorFactor.y(),
                                                  dt.diffuseTransmissionColorFactor.z()};
            mat.diffuseTransmissionColorTexture =
                optionalRef(dt.diffuseTransmissionColorTexture, model, "diffuseTransmissionColorTexture");
            // A translucent volume (the extension's thick case): light scatters under the
            // surface. Its mean free path per channel is the distance over which the
            // volume's attenuation leaves 1/e of the light.
            if (mat.diffuseTransmissionFactor > 0.f && mat.thicknessFactor > 0.f) {
                mat.subsurface = 1.f;
                if (mat.attenuationDistance > 0.f) {
                    for (int c = 0; c < 3; ++c) {
                        const f32 decay = -std::log(std::clamp(mat.attenuationColor[c], 1e-4f, 1.f));
                        mat.subsurfaceRadius[c] = mat.attenuationDistance / std::max(decay, 0.1f);
                    }
                }
            }
        }
        if (m.specularGlossiness) model.warnings.push_back("material '" + m.name + "' uses specular-glossiness (ignored)");
        model.materials.push_back(std::move(mat));
    }
}

void loadTextures(const fg::Asset& asset, ModelData& model) {
    for (const auto& t : asset.textures) {
        TextureData tex;
        tex.name = t.name;
        // KHR_texture_basisu (KTX2) first; `source` (PNG / JPEG) is its fallback.
        if (t.basisuImageIndex) {
            tex.image = static_cast<i32>(*t.basisuImageIndex);
        } else if (t.imageIndex) {
            tex.image = static_cast<i32>(*t.imageIndex);
        } else {
            model.warnings.push_back("texture '" + t.name + "' has no PNG/JPEG/KTX2 image (WebP and DDS are not supported)");
        }
        if (t.samplerIndex) {
            const auto& s = asset.samplers[*t.samplerIndex];
            const fg::Filter mag = s.magFilter ? *s.magFilter : fg::Filter::Linear;
            const fg::Filter min = s.minFilter ? *s.minFilter : fg::Filter::LinearMipMapLinear;
            tex.sampler.magFilter = toFilter(mag);
            tex.sampler.minFilter = toFilter(min);
            tex.sampler.mipmapMode = toMipmapMode(min);
            tex.sampler.addressModeU = toAddress(s.wrapS);
            tex.sampler.addressModeV = toAddress(s.wrapT);
            // Anisotropic filtering only makes sense for linear minification.
            if (tex.sampler.minFilter == VK_FILTER_NEAREST) tex.sampler.maxAnisotropy = 1.f;
        }
        model.textures.push_back(std::move(tex));
    }
}

/// Per-vertex data unshared along a triangle list (one entry per index).
template <class T>
void unshare(std::vector<T>& data, const std::vector<u32>& indices) {
    if (data.empty()) return;
    std::vector<T> out;
    out.reserve(indices.size() / 3 * 3);
    for (usize i = 0; i + 2 < indices.size(); i += 3) {
        for (usize k = 0; k < 3; ++k) out.push_back(data[indices[i + k]]);
    }
    data = std::move(out);
}

void flatNormals(MeshData& mesh) {
    // Unshare vertices so every triangle gets its own face normal.
    std::vector<Vertex>& vertices = mesh.vertices;
    std::vector<u32>& indices = mesh.indices;
    unshare(mesh.skin, indices);
    for (MorphTarget& t : mesh.morphTargets) {
        unshare(t.positions, indices);
        unshare(t.normals, indices);
        unshare(t.tangents, indices);
    }
    std::vector<Vertex> out;
    out.reserve(indices.size());
    for (usize i = 0; i + 2 < indices.size(); i += 3) {
        Vertex a = vertices[indices[i]], b = vertices[indices[i + 1]], c = vertices[indices[i + 2]];
        glm::vec3 n = glm::cross(b.position - a.position, c.position - a.position);
        const f32 len = glm::length(n);
        n = len > 0.f ? n / len : glm::vec3(0.f, 1.f, 0.f);
        a.normal = b.normal = c.normal = n;
        out.push_back(a);
        out.push_back(b);
        out.push_back(c);
    }
    vertices = std::move(out);
    indices.resize(vertices.size());
    for (u32 i = 0; i < indices.size(); ++i) indices[i] = i;
}

/// JOINTS_n / WEIGHTS_n of a primitive into mesh.skin: the four largest influences of
/// every vertex, renormalized. Sets past the first pair are folded in.
void loadSkinStream(const fg::Asset& asset, const fg::Primitive& prim, MeshData& mesh, ModelData& model) {
    struct Set {
        const fg::Accessor* joints;
        const fg::Accessor* weights;
    };
    std::vector<Set> sets;
    for (u32 n = 0;; ++n) {
        const auto j = prim.findAttribute("JOINTS_" + std::to_string(n));
        const auto w = prim.findAttribute("WEIGHTS_" + std::to_string(n));
        if (j == prim.attributes.end() || w == prim.attributes.end()) break;
        sets.push_back({&asset.accessors[j->accessorIndex], &asset.accessors[w->accessorIndex]});
    }
    if (sets.empty()) {
        if (prim.findAttribute("JOINTS_0") != prim.attributes.end() ||
            prim.findAttribute("WEIGHTS_0") != prim.attributes.end()) {
            model.warnings.push_back("'" + mesh.name + "' has JOINTS_0 or WEIGHTS_0 without the other (not skinned)");
        }
        return;
    }
    const usize count = mesh.vertices.size();
    for (const Set& set : sets) {
        if (set.joints->count != count || set.weights->count != count) {
            model.warnings.push_back("'" + mesh.name + "': joint or weight count differs from the vertex count (not skinned)");
            return;
        }
    }

    // Every influence of every vertex: (weight, joint).
    std::vector<std::pair<f32, u16>> influences(count * 4 * sets.size(), {0.f, u16(0)});
    for (usize s = 0; s < sets.size(); ++s) {
        fg::iterateAccessorWithIndex<glm::u16vec4>(asset, *sets[s].joints, [&](glm::u16vec4 j, usize i) {
            for (int k = 0; k < 4; ++k) influences[(i * sets.size() + s) * 4 + k].second = j[k];
        });
        fg::iterateAccessorWithIndex<glm::vec4>(asset, *sets[s].weights, [&](glm::vec4 w, usize i) {
            for (int k = 0; k < 4; ++k) influences[(i * sets.size() + s) * 4 + k].first = std::max(w[k], 0.f);
        });
    }

    mesh.skin.resize(count);
    const usize perVertex = sets.size() * 4;
    bool dropped = false;
    for (usize i = 0; i < count; ++i) {
        auto* first = influences.data() + i * perVertex;
        if (perVertex > 4) {
            std::partial_sort(first, first + 4, first + perVertex,
                              [](const auto& a, const auto& b) { return a.first > b.first; });
            for (usize k = 4; k < perVertex; ++k) dropped |= first[k].first > 0.f;
        }
        f32 sum = 0.f;
        for (int k = 0; k < 4; ++k) sum += first[k].first;
        SkinVertex& sv = mesh.skin[i];
        for (int k = 0; k < 4; ++k) {
            sv.joints[k] = first[k].second;
            sv.weights[k] = sum > 0.f ? first[k].first / sum : 0.f;
        }
    }
    if (dropped) {
        model.warnings.push_back("'" + mesh.name + "' has more than 4 joint influences per vertex (kept the 4 largest)");
    }
}

/// The primitive's morph targets: offsets of POSITION, NORMAL and TANGENT, with the mesh's
/// default weights and target names.
void loadMorphTargets(const fg::Asset& asset, const fg::Primitive& prim, const fg::Mesh& srcMesh,
                      const std::vector<std::string>& targetNames, MeshData& mesh, ModelData& model) {
    const usize count = mesh.vertices.size();
    for (usize t = 0; t < prim.targets.size(); ++t) {
        MorphTarget target;
        target.name = t < targetNames.size() ? targetNames[t] : std::string();
        target.defaultWeight = t < srcMesh.weights.size() ? static_cast<f32>(srcMesh.weights[t]) : 0.f;
        auto read = [&](std::string_view attribute, std::vector<glm::vec3>& out) {
            const auto a = prim.findTargetAttribute(t, attribute);
            if (a == prim.targets[t].end()) return;
            const auto& acc = asset.accessors[a->accessorIndex];
            if (acc.count != count) {
                model.warnings.push_back("'" + mesh.name + "': a morph target's " + std::string(attribute) +
                                         " count differs from the vertex count (ignored)");
                return;
            }
            out.assign(count, glm::vec3(0.f));
            if (!acc.bufferViewIndex && !acc.sparse) return; // all zero
            fg::iterateAccessorWithIndex<glm::vec3>(asset, acc, [&](glm::vec3 d, usize i) { out[i] = d; });
        };
        read("POSITION", target.positions);
        read("NORMAL", target.normals);
        read("TANGENT", target.tangents);
        mesh.morphTargets.push_back(std::move(target));
    }
    if (!srcMesh.weights.empty() && srcMesh.weights.size() != prim.targets.size()) {
        model.warnings.push_back("'" + mesh.name + "': " + std::to_string(srcMesh.weights.size()) + " weights for " +
                                 std::to_string(prim.targets.size()) + " morph targets");
    }
}

/// The file's animations. Channels that cannot play (no node, broken keys) are left out.
void loadAnimations(const fg::Asset& asset, ModelData& model) {
    for (usize k = 0; k < asset.animations.size(); ++k) {
        const fg::Animation& src = asset.animations[k];
        AnimationClip clip;
        clip.name = src.name.empty() ? "animation " + std::to_string(k) : std::string(src.name);
        usize skipped = 0;
        for (const fg::AnimationChannel& ch : src.channels) {
            if (!ch.nodeIndex || *ch.nodeIndex >= asset.nodes.size() || ch.samplerIndex >= src.samplers.size()) {
                ++skipped;
                continue;
            }
            const fg::AnimationSampler& sampler = src.samplers[ch.samplerIndex];
            if (sampler.inputAccessor >= asset.accessors.size() || sampler.outputAccessor >= asset.accessors.size()) {
                ++skipped;
                continue;
            }
            const fg::Accessor& input = asset.accessors[sampler.inputAccessor];
            const fg::Accessor& output = asset.accessors[sampler.outputAccessor];
            AnimationChannel out;
            out.node = static_cast<u32>(*ch.nodeIndex);
            out.interpolation = sampler.interpolation == fg::AnimationInterpolation::Step ? AnimationInterpolation::Step
                                : sampler.interpolation == fg::AnimationInterpolation::CubicSpline
                                    ? AnimationInterpolation::CubicSpline
                                    : AnimationInterpolation::Linear;
            const usize perKey = out.interpolation == AnimationInterpolation::CubicSpline ? 3 : 1;
            fg::AccessorType expected = fg::AccessorType::Vec3;
            switch (ch.path) {
            case fg::AnimationPath::Translation: out.path = AnimationPath::Translation; break;
            case fg::AnimationPath::Scale: out.path = AnimationPath::Scale; break;
            case fg::AnimationPath::Rotation:
                out.path = AnimationPath::Rotation;
                expected = fg::AccessorType::Vec4;
                break;
            case fg::AnimationPath::Weights:
                out.path = AnimationPath::Weights;
                expected = fg::AccessorType::Scalar;
                break;
            }
            const usize keys = input.count;
            usize elements = keys * perKey; // of the output accessor
            if (out.path == AnimationPath::Weights && keys > 0) {
                out.width = static_cast<u32>(output.count / elements);
                elements *= out.width;
            } else {
                out.width = out.path == AnimationPath::Rotation ? 4 : 3;
            }
            if (keys == 0 || out.width == 0 || input.type != fg::AccessorType::Scalar || output.type != expected ||
                output.count != elements) {
                ++skipped;
                continue;
            }
            out.times.resize(keys);
            fg::iterateAccessorWithIndex<f32>(asset, input, [&](f32 t, usize i) { out.times[i] = t; });
            out.values.resize(keys * perKey * out.width);
            if (out.path == AnimationPath::Weights) {
                fg::iterateAccessorWithIndex<f32>(asset, output, [&](f32 v, usize i) { out.values[i] = v; });
            } else if (out.path == AnimationPath::Rotation) {
                fg::iterateAccessorWithIndex<glm::vec4>(asset, output, [&](glm::vec4 v, usize i) {
                    for (int c = 0; c < 4; ++c) out.values[i * 4 + static_cast<usize>(c)] = v[c];
                });
            } else {
                fg::iterateAccessorWithIndex<glm::vec3>(asset, output, [&](glm::vec3 v, usize i) {
                    for (int c = 0; c < 3; ++c) out.values[i * 3 + static_cast<usize>(c)] = v[c];
                });
            }
            if (!std::is_sorted(out.times.begin(), out.times.end()) || !std::isfinite(out.times.back())) {
                ++skipped;
                continue;
            }
            clip.duration = std::max(clip.duration, out.times.back());
            clip.channels.push_back(std::move(out));
        }
        if (skipped > 0) {
            model.warnings.push_back("animation '" + clip.name + "': " + std::to_string(skipped) + " channels skipped");
        }
        model.animations.push_back(std::move(clip));
    }
}

/// What the loader reads from `extras` (fastgltf hands them to a callback while parsing).
struct Extras {
    std::vector<std::vector<std::string>> targetNames; ///< per glTF mesh
    struct Hair {
        bool present = false;
        f32 shift = 0.035f, scatter = 0.5f, specular = 1.f;
    };
    std::vector<Hair> hair; ///< per glTF material
    struct Wind {
        bool present = false;
        f32 bend = 0.f, flutter = 0.f, frequency = 1.f, height = 0.f, group = 0.f;
    };
    std::vector<Wind> wind; ///< per glTF material
};

/// fastgltf extras callback: a mesh's `extras.targetNames` (written by Blender and other
/// exporters) into a per-mesh list; a material's `extras.iroha_hair` and `extras.iroha_wind`.
void readExtras(simdjson::dom::object* extras, std::size_t index, fg::Category category, void* user) {
    if (!extras || !user) return;
    auto& out = *static_cast<Extras*>(user);
    if (category == fg::Category::Materials) {
        auto number = [](simdjson::dom::object& o, const char* key, f32& value) {
            double d = 0.0;
            if (o[key].get_double().get(d) == simdjson::SUCCESS) value = static_cast<f32>(d);
        };
        simdjson::dom::object hair;
        if ((*extras)["iroha_hair"].get_object().get(hair) == simdjson::SUCCESS) {
            if (out.hair.size() <= index) out.hair.resize(index + 1);
            Extras::Hair& h = out.hair[index];
            h.present = true;
            number(hair, "shift", h.shift);
            number(hair, "scatter", h.scatter);
            number(hair, "specular", h.specular);
        }
        simdjson::dom::object wind;
        if ((*extras)["iroha_wind"].get_object().get(wind) == simdjson::SUCCESS) {
            if (out.wind.size() <= index) out.wind.resize(index + 1);
            Extras::Wind& w = out.wind[index];
            w.present = true;
            number(wind, "bend", w.bend);
            number(wind, "flutter", w.flutter);
            number(wind, "frequency", w.frequency);
            number(wind, "height", w.height);
            number(wind, "group", w.group);
        }
        return;
    }
    if (category != fg::Category::Meshes) return;
    auto& names = out.targetNames;
    simdjson::dom::array array;
    if ((*extras)["targetNames"].get_array().get(array) != simdjson::SUCCESS) return;
    if (names.size() <= index) names.resize(index + 1);
    for (simdjson::dom::element e : array) {
        std::string_view name;
        names[index].emplace_back(e.get_string().get(name) == simdjson::SUCCESS ? std::string(name) : std::string());
    }
}

Expected<MeshData> loadPrimitive(const fg::Asset& asset, const fg::Mesh& srcMesh, const fg::Primitive& prim,
                                 const std::vector<std::string>& targetNames, std::string name,
                                 const GltfLoadOptions& options, ModelData& model) {
    MeshData mesh;
    mesh.name = std::move(name);
    mesh.material = prim.materialIndex ? static_cast<i32>(*prim.materialIndex) : -1;

    const auto pos = prim.findAttribute("POSITION");
    if (pos == prim.attributes.end()) return makeError(ErrorCode::ParseError, "'{}' has no POSITION", mesh.name);
    const auto& posAccessor = asset.accessors[pos->accessorIndex];
    if (!posAccessor.bufferViewIndex && !posAccessor.sparse) {
        return makeError(ErrorCode::ParseError, "'{}': POSITION has no data", mesh.name);
    }

    mesh.vertices.resize(posAccessor.count);
    fg::iterateAccessorWithIndex<glm::vec3>(asset, posAccessor, [&](glm::vec3 p, usize i) {
        mesh.vertices[i].position = p;
        mesh.bounds.expand(p);
    });

    bool hasNormals = false, hasTangents = false, hasUVs = false;
    if (const auto a = prim.findAttribute("NORMAL"); a != prim.attributes.end()) {
        fg::iterateAccessorWithIndex<glm::vec3>(asset, asset.accessors[a->accessorIndex],
                                                [&](glm::vec3 n, usize i) { mesh.vertices[i].normal = n; });
        hasNormals = true;
    }
    if (const auto a = prim.findAttribute("TANGENT"); a != prim.attributes.end()) {
        fg::iterateAccessorWithIndex<glm::vec4>(asset, asset.accessors[a->accessorIndex],
                                                [&](glm::vec4 t, usize i) { mesh.vertices[i].tangent = t; });
        hasTangents = true;
    }
    if (const auto a = prim.findAttribute("TEXCOORD_0"); a != prim.attributes.end()) {
        fg::iterateAccessorWithIndex<glm::vec2>(asset, asset.accessors[a->accessorIndex],
                                                [&](glm::vec2 uv, usize i) { mesh.vertices[i].uv = uv; });
        hasUVs = true;
    }
    if (prim.findAttribute("COLOR_0") != prim.attributes.end()) {
        model.warnings.push_back("'" + mesh.name + "' has vertex colors (ignored)");
    }
    loadSkinStream(asset, prim, mesh, model);
    loadMorphTargets(asset, prim, srcMesh, targetNames, mesh, model);

    if (prim.indicesAccessor) {
        const auto& acc = asset.accessors[*prim.indicesAccessor];
        mesh.indices.resize(acc.count);
        fg::iterateAccessorWithIndex<u32>(asset, acc, [&](u32 index, usize i) { mesh.indices[i] = index; });
        for (u32 index : mesh.indices) {
            if (index >= mesh.vertices.size()) {
                return makeError(ErrorCode::ParseError, "'{}': index {} out of range", mesh.name, index);
            }
        }
    } else {
        mesh.indices.resize(mesh.vertices.size());
        for (u32 i = 0; i < mesh.indices.size(); ++i) mesh.indices[i] = i;
    }
    mesh.indices.resize(mesh.indices.size() / 3 * 3);

    if (!hasNormals && options.generateNormals) {
        flatNormals(mesh);
        hasNormals = true;
    }
    if (!hasTangents && hasUVs && hasNormals && options.generateTangents) generateTangents(mesh.vertices, mesh.indices);
    return mesh;
}

} // namespace

void generateTangents(std::vector<Vertex>& vertices, const std::vector<u32>& indices) {
    std::vector<glm::vec3> tan(vertices.size(), glm::vec3(0.f));
    std::vector<glm::vec3> bitan(vertices.size(), glm::vec3(0.f));
    for (usize i = 0; i + 2 < indices.size(); i += 3) {
        const u32 i0 = indices[i], i1 = indices[i + 1], i2 = indices[i + 2];
        const Vertex &v0 = vertices[i0], &v1 = vertices[i1], &v2 = vertices[i2];
        const glm::vec3 e1 = v1.position - v0.position, e2 = v2.position - v0.position;
        const glm::vec2 d1 = v1.uv - v0.uv, d2 = v2.uv - v0.uv;
        const f32 det = d1.x * d2.y - d2.x * d1.y;
        if (std::abs(det) < 1e-12f) continue;
        const f32 r = 1.f / det;
        // Area-weighted: the unnormalized cross terms scale with the triangle size.
        const glm::vec3 t = (e1 * d2.y - e2 * d1.y) * r;
        const glm::vec3 b = (e2 * d1.x - e1 * d2.x) * r;
        for (u32 idx : {i0, i1, i2}) {
            tan[idx] += t;
            bitan[idx] += b;
        }
    }
    for (usize i = 0; i < vertices.size(); ++i) {
        const glm::vec3 n = vertices[i].normal;
        glm::vec3 t = tan[i] - n * glm::dot(n, tan[i]);
        const f32 len = glm::length(t);
        if (len < 1e-8f) {
            // No usable UV gradient: any vector perpendicular to the normal.
            t = std::abs(n.x) < 0.9f ? glm::cross(n, glm::vec3(1, 0, 0)) : glm::cross(n, glm::vec3(0, 1, 0));
            t = glm::normalize(t);
        } else {
            t /= len;
        }
        // glTF normal maps are +Y up in the image, while glTF's v axis points down the
        // image: the bitangent cross(N, T) * w must point toward decreasing v.
        const f32 w = glm::dot(glm::cross(n, t), bitan[i]) > 0.f ? -1.f : 1.f;
        vertices[i].tangent = glm::vec4(t, w);
    }
}

Expected<ModelData> loadGltf(const fs::path& path, const GltfLoadOptions& options) {
    constexpr auto kExtensions =
        fg::Extensions::KHR_texture_transform | fg::Extensions::KHR_mesh_quantization |
        fg::Extensions::KHR_lights_punctual | fg::Extensions::KHR_materials_ior |
        fg::Extensions::KHR_materials_volume | fg::Extensions::KHR_materials_transmission |
        fg::Extensions::KHR_materials_emissive_strength | fg::Extensions::KHR_materials_unlit |
        fg::Extensions::KHR_materials_specular | fg::Extensions::KHR_materials_clearcoat |
        fg::Extensions::KHR_materials_sheen | fg::Extensions::KHR_materials_iridescence |
        fg::Extensions::KHR_materials_anisotropy | fg::Extensions::KHR_materials_dispersion |
        fg::Extensions::KHR_materials_diffuse_transmission |
        fg::Extensions::KHR_materials_pbrSpecularGlossiness | fg::Extensions::KHR_texture_basisu |
        fg::Extensions::EXT_texture_webp | fg::Extensions::MSFT_texture_dds;

    auto data = fg::GltfDataBuffer::FromPath(path);
    if (data.error() != fg::Error::None) {
        return makeError(ErrorCode::NotFound, "glTF '{}': {}", path.string(), fg::getErrorMessage(data.error()));
    }

    fg::Parser parser(kExtensions);
    Extras extras;
    parser.setExtrasParseCallback(&readExtras);
    parser.setUserPointer(&extras);
    const auto& targetNames = extras.targetNames;
    constexpr auto kOptions = fg::Options::LoadExternalBuffers | fg::Options::DecomposeNodeMatrices;
    auto asset = parser.loadGltf(data.get(), path.parent_path(), kOptions);
    if (asset.error() != fg::Error::None) {
        return makeError(ErrorCode::ParseError, "glTF '{}': {}", path.string(), fg::getErrorMessage(asset.error()));
    }
    const fg::Asset& gltf = asset.get();

    ModelData model;
    model.source = path;
    model.name = path.stem().string();

    for (const auto& ext : gltf.extensionsUsed) {
        static constexpr std::string_view kIgnored[] = {"KHR_draco_mesh_compression", "EXT_meshopt_compression",
                                                       "KHR_meshopt_compression", "KHR_materials_variants",
                                                       "EXT_mesh_gpu_instancing"};
        if (std::find(std::begin(kIgnored), std::end(kIgnored), ext) != std::end(kIgnored)) {
            model.warnings.push_back("extension " + ext + " is not supported");
        }
    }

    loadTextures(gltf, model);
    loadImages(gltf, path.parent_path(), options, model);
    loadMaterials(gltf, model);
    for (usize i = 0; i < extras.hair.size() && i < model.materials.size(); ++i) {
        const Extras::Hair& h = extras.hair[i];
        if (!h.present) continue;
        MaterialData& mat = model.materials[i];
        mat.hair = true;
        mat.hairShift = h.shift;
        mat.hairScatter = h.scatter;
        mat.hairSpecular = h.specular;
    }
    for (usize i = 0; i < extras.wind.size() && i < model.materials.size(); ++i) {
        const Extras::Wind& w = extras.wind[i];
        if (!w.present) continue;
        MaterialData& mat = model.materials[i];
        mat.windBend = w.bend;
        mat.windFlutter = w.flutter;
        mat.windFrequency = w.frequency;
        mat.windHeight = w.height;
        mat.windGroup = static_cast<u32>(std::clamp(w.group, 0.f, 65536.f));
    }

    // Meshes: one MeshData per triangle primitive.
    std::vector<std::vector<u32>> meshPrimitives(gltf.meshes.size());
    for (usize m = 0; m < gltf.meshes.size(); ++m) {
        const auto& mesh = gltf.meshes[m];
        for (usize p = 0; p < mesh.primitives.size(); ++p) {
            const auto& prim = mesh.primitives[p];
            std::string name = mesh.name.empty() ? "mesh " + std::to_string(m) : mesh.name;
            if (mesh.primitives.size() > 1) name += " #" + std::to_string(p);
            if (prim.type != fg::PrimitiveType::Triangles) {
                model.warnings.push_back("'" + name + "' is not a triangle list (skipped)");
                continue;
            }
            static const std::vector<std::string> kNoNames;
            auto loaded = loadPrimitive(gltf, mesh, prim, m < targetNames.size() ? targetNames[m] : kNoNames, name,
                                        options, model);
            if (!loaded) {
                model.warnings.push_back(loaded.error().message + " (skipped)");
                continue;
            }
            const bool blended = loaded->material >= 0 && static_cast<usize>(loaded->material) < model.materials.size() &&
                                 model.materials[loaded->material].alphaMode == AlphaMode::Blend;
            if (options.clusters && !blended && loaded->skin.empty() && loaded->morphTargets.empty()) {
                loaded->clusters = buildMeshClusters(loaded->vertices, loaded->indices);
            }
            meshPrimitives[m].push_back(static_cast<u32>(model.meshes.size()));
            model.meshes.push_back(std::move(*loaded));
        }
    }

    for (const auto& l : gltf.lights) {
        LightData light;
        light.name = l.name;
        light.type = l.type == fg::LightType::Directional ? LightType::Directional
                     : l.type == fg::LightType::Spot      ? LightType::Spot
                                                          : LightType::Point;
        light.color = {l.color.x(), l.color.y(), l.color.z()};
        light.intensity = l.intensity;
        light.range = l.range ? *l.range : 0.f;
        if (l.innerConeAngle) light.innerConeAngle = *l.innerConeAngle;
        if (l.outerConeAngle) light.outerConeAngle = *l.outerConeAngle;
        model.lights.push_back(std::move(light));
    }
    for (const auto& c : gltf.cameras) {
        CameraData cam;
        cam.name = c.name;
        if (const auto* p = std::get_if<fg::Camera::Perspective>(&c.camera)) {
            cam.perspective = true;
            cam.yfov = p->yfov;
            cam.aspectRatio = p->aspectRatio ? *p->aspectRatio : 0.f;
            cam.znear = p->znear;
            cam.zfar = p->zfar ? *p->zfar : 0.f;
        } else if (const auto* o = std::get_if<fg::Camera::Orthographic>(&c.camera)) {
            cam.perspective = false;
            cam.xmag = o->xmag;
            cam.ymag = o->ymag;
            cam.znear = o->znear;
            cam.zfar = o->zfar;
        }
        model.cameras.push_back(std::move(cam));
    }

    // Skins.
    for (usize k = 0; k < gltf.skins.size(); ++k) {
        const auto& src = gltf.skins[k];
        SkinData skin;
        skin.name = src.name.empty() ? "skin " + std::to_string(k) : std::string(src.name);
        bool valid = !src.joints.empty();
        for (usize j : src.joints) {
            valid &= j < gltf.nodes.size();
            skin.joints.push_back(static_cast<u32>(j));
        }
        if (!valid) {
            model.warnings.push_back("skin '" + skin.name + "' has no joints or an invalid joint (meshes stay in bind pose)");
            skin.joints.clear();
        }
        skin.inverseBindMatrices.assign(skin.joints.size(), glm::mat4(1.f));
        if (src.inverseBindMatrices && !skin.joints.empty()) {
            const auto& acc = gltf.accessors[*src.inverseBindMatrices];
            if (acc.count < skin.joints.size()) {
                model.warnings.push_back("skin '" + skin.name + "' has fewer inverse bind matrices than joints");
            }
            fg::iterateAccessorWithIndex<glm::mat4>(gltf, acc, [&](glm::mat4 m, usize i) {
                if (i < skin.inverseBindMatrices.size()) skin.inverseBindMatrices[i] = m;
            });
        }
        if (src.skeleton && *src.skeleton < gltf.nodes.size()) skin.skeleton = static_cast<i32>(*src.skeleton);
        model.skins.push_back(std::move(skin));
    }

    // Nodes.
    model.nodes.resize(gltf.nodes.size());
    for (usize i = 0; i < gltf.nodes.size(); ++i) {
        const auto& src = gltf.nodes[i];
        NodeData& node = model.nodes[i];
        node.name = src.name;
        node.local = localMatrix(src);
        if (src.meshIndex) node.meshes = meshPrimitives[*src.meshIndex];
        if (src.lightIndex) node.light = static_cast<i32>(*src.lightIndex);
        if (src.cameraIndex) node.camera = static_cast<i32>(*src.cameraIndex);
        if (src.skinIndex && *src.skinIndex < model.skins.size()) node.skin = static_cast<i32>(*src.skinIndex);
        for (auto w : src.weights) node.morphWeights.push_back(static_cast<f32>(w));
        for (usize child : src.children) {
            node.children.push_back(static_cast<u32>(child));
            if (child < model.nodes.size()) model.nodes[child].parent = static_cast<i32>(i);
        }
    }

    loadAnimations(gltf, model);

    // Default scene: world transforms and bounds. Without scenes, every parentless node is a root.
    if (!gltf.scenes.empty()) {
        const usize sceneIndex = gltf.defaultScene ? *gltf.defaultScene : 0;
        for (usize root : gltf.scenes[sceneIndex].nodeIndices) model.roots.push_back(static_cast<u32>(root));
    } else {
        for (u32 i = 0; i < model.nodes.size(); ++i) {
            if (model.nodes[i].parent < 0) model.roots.push_back(i);
        }
    }
    std::vector<std::pair<u32, glm::mat4>> stack;
    for (u32 root : model.roots) stack.emplace_back(root, glm::mat4(1.f));
    while (!stack.empty()) {
        auto [index, parentWorld] = stack.back();
        stack.pop_back();
        NodeData& node = model.nodes[index];
        if (node.inScene) continue; // guard against malformed cycles
        node.inScene = true;
        node.world = parentWorld * node.local;
        for (u32 m : node.meshes) model.bounds.expand(model.meshes[m].bounds.transformed(node.world));
        for (u32 child : node.children) stack.emplace_back(child, node.world);
    }

    // Skinned meshes: a skin to deform them, and joint indices that skin has.
    for (const NodeData& node : model.nodes) {
        for (u32 m : node.meshes) {
            const MeshData& mesh = model.meshes[m];
            if (mesh.skin.empty()) continue;
            if (node.skin < 0 || model.skins[static_cast<usize>(node.skin)].joints.empty()) {
                if (node.skin < 0) {
                    model.warnings.push_back("'" + mesh.name + "' is skinned but its node has no skin (bind pose)");
                }
                continue;
            }
            const usize joints = model.skins[static_cast<usize>(node.skin)].joints.size();
            bool inRange = true;
            for (const SkinVertex& sv : mesh.skin) {
                for (int k = 0; k < 4; ++k) inRange &= sv.weights[k] == 0.f || sv.joints[k] < joints;
            }
            if (!inRange) {
                model.warnings.push_back("'" + mesh.name + "' uses joints its skin does not have (ignored)");
            }
        }
    }

    std::sort(model.warnings.begin(), model.warnings.end());
    model.warnings.erase(std::unique(model.warnings.begin(), model.warnings.end()), model.warnings.end());
    log::info("Loaded '{}': {} meshes, {} materials, {} images, {} nodes, {} animations, {} triangles", path.filename().string(),
              model.meshes.size(), model.materials.size(), model.images.size(), model.nodes.size(), model.animations.size(),
              model.triangleCount());
    for (const auto& w : model.warnings) log::warn("{}: {}", path.filename().string(), w);
    return model;
}

} // namespace assets
} // namespace iroha
