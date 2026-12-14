#include "iroha/render/pipeline.hpp"

#include "iroha/core/log.hpp"
#include "iroha/core/paths.hpp"
#include "iroha/core/time.hpp"
#include "iroha/render/device.hpp"

#if IROHA_HAS_SLANG_RUNTIME
    #include "slang_compiler.hpp"
#endif

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <unordered_map>

namespace fs = std::filesystem;

namespace iroha {

struct PipelineManager::Impl {
    struct Module {
        std::vector<u8> spirv;
        fs::path source; ///< empty if no source was found (hot reload skips it)
    };
    struct Entry {
        bool alive = false;
        bool compute = false;
        GraphicsPipelineDesc graphics;
        ComputePipelineDesc computeDesc;
        VkPipeline pipeline = VK_NULL_HANDLE;
    };

    explicit Impl(Device& d) : device(d) {}

    Device& device;
    std::unordered_map<std::string, Module> modules;
    std::vector<Entry> entries;
    std::vector<u32> freeSlots;

    bool hotReload = false;
    std::vector<fs::path> sourceDirs;
    std::vector<fs::path> searchDirs; ///< extra folders of compiled modules (addSearchPath)
    std::unordered_map<std::string, fs::file_time_type> watched;
    f64 lastPoll = 0.0;

    std::vector<std::pair<u32, ReloadListener>> listeners;
    u32 nextListenerId = 1;
    Stats stats;

    fs::path findSource(const std::string& module) const {
        for (const auto& dir : sourceDirs) {
            fs::path p = dir / (module + ".slang");
            std::error_code ec;
            if (fs::exists(p, ec)) return p;
        }
        return {};
    }

    /// The engine's shader folder first, then the search paths; the engine's path when
    /// none has the module.
    fs::path findSpirv(const std::string& module) const {
        const fs::path engine = paths::shaderPath(module + ".spv");
        std::error_code ec;
        if (fs::exists(engine, ec)) return engine;
        for (const auto& dir : searchDirs) {
            fs::path p = dir / (module + ".spv");
            if (fs::exists(p, ec)) return p;
        }
        return engine;
    }

#if IROHA_HAS_SLANG_RUNTIME
    Expected<std::vector<u8>> compileSource(const fs::path& source, std::string& diagnostics) {
        shaderc::CompileOptions opt;
        opt.inputPath = source.string();
        for (const auto& d : sourceDirs) opt.includeDirs.push_back(d.string());
        opt.debugInfo = true;
        auto result = shaderc::compile(opt);
        diagnostics += result.diagnostics;
        if (!result.success) return makeError(ErrorCode::ShaderError, "{}", result.diagnostics);
        return std::move(result.spirv);
    }
#endif

    Expected<const Module*> loadModule(const std::string& name) {
        if (auto it = modules.find(name); it != modules.end()) return &it->second;

        Module m;
        m.source = findSource(name);
        const fs::path spvPath = findSpirv(name);
        auto bytes = paths::readBinaryFile(spvPath);
        if (bytes) {
            m.spirv = std::move(*bytes);
        } else {
#if IROHA_HAS_SLANG_RUNTIME
            // No prebuilt SPIR-V: compile from source if we can find it.
            if (m.source.empty()) {
                return makeError(ErrorCode::NotFound, "shader module '{}': no '{}' and no source", name,
                                 spvPath.string());
            }
            std::string diag;
            auto compiled = compileSource(m.source, diag);
            if (!compiled) return Unexpected(compiled.error());
            m.spirv = std::move(*compiled);
#else
            return Unexpected(bytes.error());
#endif
        }
        if (m.spirv.size() < 4 || m.spirv.size() % 4 != 0) {
            return makeError(ErrorCode::ShaderError, "'{}' is not a SPIR-V binary", spvPath.string());
        }
        auto [it, inserted] = modules.emplace(name, std::move(m));
        stats.modules = static_cast<u32>(modules.size());
        return &it->second;
    }

    Expected<VkShaderModule> shaderModule(const std::string& name) {
        auto mod = loadModule(name);
        if (!mod) return Unexpected(mod.error());
        VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        ci.codeSize = (*mod)->spirv.size();
        ci.pCode = reinterpret_cast<const u32*>((*mod)->spirv.data());
        VkShaderModule sm = VK_NULL_HANDLE;
        IROHA_VK_TRY(vkCreateShaderModule(device.handle(), &ci, nullptr, &sm));
        return sm;
    }

    Expected<VkPipeline> buildGraphics(const GraphicsPipelineDesc& d) {
        VkDevice dev = device.handle();
        auto vs = shaderModule(d.vertex.module);
        if (!vs) return Unexpected(vs.error());
        VkShaderModule fs = VK_NULL_HANDLE;
        if (!d.fragment.module.empty()) {
            auto f = shaderModule(d.fragment.module);
            if (!f) {
                vkDestroyShaderModule(dev, *vs, nullptr);
                return Unexpected(f.error());
            }
            fs = *f;
        }

        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = *vs;
        stages[0].pName = d.vertex.entry.c_str();
        u32 stageCount = 1;
        if (fs) {
            stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
            stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
            stages[1].module = fs;
            stages[1].pName = d.fragment.entry.c_str();
            stageCount = 2;
        }

        // Vertex data is pulled from buffers through device addresses.
        VkPipelineVertexInputStateCreateInfo vertexInput{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};

        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        ia.topology = d.topology;

        VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        vp.viewportCount = 1;
        vp.scissorCount = 1;

        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = d.polygonMode;
        rs.cullMode = d.cullMode;
        rs.frontFace = d.frontFace;
        rs.depthClampEnable = d.depthClamp ? VK_TRUE : VK_FALSE;
        rs.depthBiasEnable = (d.depthBiasConstant != 0.f || d.depthBiasSlope != 0.f) ? VK_TRUE : VK_FALSE;
        rs.depthBiasConstantFactor = d.depthBiasConstant;
        rs.depthBiasSlopeFactor = d.depthBiasSlope;
        rs.depthBiasClamp = d.depthBiasClamp;
        rs.lineWidth = 1.f;

        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

        VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        ds.depthTestEnable = d.depthTest ? VK_TRUE : VK_FALSE;
        ds.depthWriteEnable = d.depthWrite ? VK_TRUE : VK_FALSE;
        ds.depthCompareOp = d.depthCompare;

        std::vector<VkPipelineColorBlendAttachmentState> blends(d.colorFormats.size());
        for (usize i = 0; i < blends.size(); ++i) {
            const BlendState b = i < d.blend.size() ? d.blend[i] : BlendState::opaque();
            blends[i].blendEnable = b.enable ? VK_TRUE : VK_FALSE;
            blends[i].srcColorBlendFactor = b.srcColor;
            blends[i].dstColorBlendFactor = b.dstColor;
            blends[i].colorBlendOp = b.colorOp;
            blends[i].srcAlphaBlendFactor = b.srcAlpha;
            blends[i].dstAlphaBlendFactor = b.dstAlpha;
            blends[i].alphaBlendOp = b.alphaOp;
            blends[i].colorWriteMask = b.writeMask;
        }
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        cb.attachmentCount = static_cast<u32>(blends.size());
        cb.pAttachments = blends.data();

        const VkDynamicState dyn[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dy{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        dy.dynamicStateCount = 2;
        dy.pDynamicStates = dyn;

        VkPipelineRenderingCreateInfo rendering{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        rendering.colorAttachmentCount = static_cast<u32>(d.colorFormats.size());
        rendering.pColorAttachmentFormats = d.colorFormats.data();
        rendering.depthAttachmentFormat = d.depthFormat;
        rendering.stencilAttachmentFormat = hasStencil(d.depthFormat) ? d.depthFormat : VK_FORMAT_UNDEFINED;

        VkGraphicsPipelineCreateInfo pi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        pi.pNext = &rendering;
        pi.stageCount = stageCount;
        pi.pStages = stages;
        pi.pVertexInputState = &vertexInput;
        pi.pInputAssemblyState = &ia;
        pi.pViewportState = &vp;
        pi.pRasterizationState = &rs;
        pi.pMultisampleState = &ms;
        pi.pDepthStencilState = &ds;
        pi.pColorBlendState = &cb;
        pi.pDynamicState = &dy;
        pi.layout = device.bindless().pipelineLayout();

        VkPipeline pipeline = VK_NULL_HANDLE;
        const VkResult r = vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &pi, nullptr, &pipeline);
        vkDestroyShaderModule(dev, *vs, nullptr);
        if (fs) vkDestroyShaderModule(dev, fs, nullptr);
        if (r != VK_SUCCESS) return vkError(r, "vkCreateGraphicsPipelines");
        if (!d.debugName.empty()) {
            device.setDebugName(VK_OBJECT_TYPE_PIPELINE, reinterpret_cast<u64>(pipeline), d.debugName.c_str());
        }
        return pipeline;
    }

    Expected<VkPipeline> buildCompute(const ComputePipelineDesc& d) {
        auto cs = shaderModule(d.compute.module);
        if (!cs) return Unexpected(cs.error());
        VkComputePipelineCreateInfo pi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        pi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pi.stage.module = *cs;
        pi.stage.pName = d.compute.entry.c_str();
        pi.layout = device.bindless().pipelineLayout();
        VkPipeline pipeline = VK_NULL_HANDLE;
        const VkResult r = vkCreateComputePipelines(device.handle(), VK_NULL_HANDLE, 1, &pi, nullptr, &pipeline);
        vkDestroyShaderModule(device.handle(), *cs, nullptr);
        if (r != VK_SUCCESS) return vkError(r, "vkCreateComputePipelines");
        if (!d.debugName.empty()) {
            device.setDebugName(VK_OBJECT_TYPE_PIPELINE, reinterpret_cast<u64>(pipeline), d.debugName.c_str());
        }
        return pipeline;
    }

    u32 store(Entry e) {
        ++stats.pipelines;
        if (!freeSlots.empty()) {
            const u32 i = freeSlots.back();
            freeSlots.pop_back();
            entries[i] = std::move(e);
            return i;
        }
        entries.push_back(std::move(e));
        return static_cast<u32>(entries.size() - 1);
    }

    bool usesModule(const Entry& e, const std::string& m) const {
        if (e.compute) return e.computeDesc.compute.module == m;
        return e.graphics.vertex.module == m || e.graphics.fragment.module == m;
    }

    bool scanSources() {
        bool changed = false;
        for (const auto& dir : sourceDirs) {
            std::error_code ec;
            for (fs::recursive_directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
                if (!it->is_regular_file(ec) || it->path().extension() != ".slang") continue;
                const auto t = it->last_write_time(ec);
                auto [pos, inserted] = watched.try_emplace(it->path().string(), t);
                if (!inserted && pos->second != t) {
                    pos->second = t;
                    changed = true;
                }
            }
        }
        return changed;
    }

    ShaderReloadEvent reload() {
        ShaderReloadEvent ev;
#if IROHA_HAS_SLANG_RUNTIME
        std::vector<std::string> changedModules;
        for (auto& [name, mod] : modules) {
            if (mod.source.empty()) mod.source = findSource(name);
            if (mod.source.empty()) continue;
            std::string diag;
            auto spirv = compileSource(mod.source, diag);
            if (!spirv) {
                ev.success = false;
                ev.diagnostics += diag;
                continue;
            }
            if (!diag.empty()) ev.diagnostics += diag;
            ev.modules.push_back(name);
            if (*spirv != mod.spirv) {
                mod.spirv = std::move(*spirv);
                changedModules.push_back(name);
            }
        }

        for (auto& e : entries) {
            if (!e.alive) continue;
            const bool affected = std::any_of(changedModules.begin(), changedModules.end(),
                                              [&](const std::string& m) { return usesModule(e, m); });
            if (!affected) continue;
            auto rebuilt = e.compute ? buildCompute(e.computeDesc) : buildGraphics(e.graphics);
            if (!rebuilt) {
                ev.success = false;
                ev.diagnostics += rebuilt.error().message + "\n";
                continue;
            }
            device.defer([dev = device.handle(), old = e.pipeline] { vkDestroyPipeline(dev, old, nullptr); });
            e.pipeline = *rebuilt;
            ++ev.pipelinesRebuilt;
        }
#else
        ev.success = false;
        ev.diagnostics = "engine built without IROHA_SHADER_HOT_RELOAD";
#endif
        ++stats.reloads;
        if (!ev.success) ++stats.failedReloads;
        if (ev.success) {
            log::info("Shader reload: {} module(s) compiled, {} pipeline(s) rebuilt", ev.modules.size(),
                      ev.pipelinesRebuilt);
        } else {
            log::error("Shader reload failed; keeping previous pipelines\n{}", ev.diagnostics);
        }
        for (auto& [id, fn] : listeners) fn(ev);
        return ev;
    }
};

PipelineManager::PipelineManager(Device& device) : impl_(std::make_unique<Impl>(device)) {}

PipelineManager::~PipelineManager() {
    for (auto& e : impl_->entries) {
        if (e.alive && e.pipeline) vkDestroyPipeline(impl_->device.handle(), e.pipeline, nullptr);
    }
}

Expected<PipelineHandle> PipelineManager::createGraphics(const GraphicsPipelineDesc& desc) {
    auto p = impl_->buildGraphics(desc);
    if (!p) return Unexpected(p.error());
    Impl::Entry e;
    e.alive = true;
    e.graphics = desc;
    e.pipeline = *p;
    return PipelineHandle{impl_->store(std::move(e))};
}

Expected<PipelineHandle> PipelineManager::createCompute(const ComputePipelineDesc& desc) {
    auto p = impl_->buildCompute(desc);
    if (!p) return Unexpected(p.error());
    Impl::Entry e;
    e.alive = true;
    e.compute = true;
    e.computeDesc = desc;
    e.pipeline = *p;
    return PipelineHandle{impl_->store(std::move(e))};
}

void PipelineManager::destroy(PipelineHandle handle) {
    if (!handle.valid() || handle.index >= impl_->entries.size()) return;
    auto& e = impl_->entries[handle.index];
    if (!e.alive) return;
    impl_->device.defer([dev = impl_->device.handle(), p = e.pipeline] { vkDestroyPipeline(dev, p, nullptr); });
    e = Impl::Entry{};
    impl_->freeSlots.push_back(handle.index);
    --impl_->stats.pipelines;
}

VkPipeline PipelineManager::pipeline(PipelineHandle handle) const {
    if (!handle.valid() || handle.index >= impl_->entries.size()) return VK_NULL_HANDLE;
    return impl_->entries[handle.index].pipeline;
}

VkPipelineBindPoint PipelineManager::bindPoint(PipelineHandle handle) const {
    if (!handle.valid() || handle.index >= impl_->entries.size()) return VK_PIPELINE_BIND_POINT_GRAPHICS;
    return impl_->entries[handle.index].compute ? VK_PIPELINE_BIND_POINT_COMPUTE : VK_PIPELINE_BIND_POINT_GRAPHICS;
}

bool PipelineManager::hotReloadSupported() {
#if IROHA_HAS_SLANG_RUNTIME
    return true;
#else
    return false;
#endif
}

void PipelineManager::setHotReload(bool enabled, std::vector<fs::path> sourceDirs) {
    for (auto& d : sourceDirs) addSourcePath(d);
    impl_->hotReload = enabled && hotReloadSupported() && !impl_->sourceDirs.empty();
    impl_->watched.clear();
    if (impl_->hotReload) {
        impl_->scanSources(); // record initial timestamps
        log::info("Shader hot reload watching {} folder(s)", impl_->sourceDirs.size());
    } else if (enabled && !hotReloadSupported()) {
        log::warn("Shader hot reload requested, but the engine was built without IROHA_SHADER_HOT_RELOAD");
    }
}

bool PipelineManager::hotReloadEnabled() const { return impl_->hotReload; }

namespace {
bool addDirectory(std::vector<fs::path>& dirs, const fs::path& dir) {
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) return false;
    fs::path abs = fs::absolute(dir, ec).lexically_normal();
    if (std::find(dirs.begin(), dirs.end(), abs) == dirs.end()) dirs.push_back(std::move(abs));
    return true;
}
} // namespace

bool PipelineManager::addSearchPath(const fs::path& dir) { return addDirectory(impl_->searchDirs, dir); }

bool PipelineManager::addSourcePath(const fs::path& dir) {
    const size_t before = impl_->sourceDirs.size();
    if (!addDirectory(impl_->sourceDirs, dir)) return false;
    // Watch the new folder from now on (its current files are not changes).
    if (impl_->hotReload && impl_->sourceDirs.size() != before) impl_->scanSources();
    return true;
}

const std::vector<fs::path>& PipelineManager::searchPaths() const { return impl_->searchDirs; }
const std::vector<fs::path>& PipelineManager::sourcePaths() const { return impl_->sourceDirs; }

fs::path PipelineManager::findModule(std::string_view module) const {
    const std::string name(module);
    std::error_code ec;
    if (fs::path spv = impl_->findSpirv(name); fs::exists(spv, ec)) return spv;
    return impl_->findSource(name);
}

void PipelineManager::poll() {
    if (!impl_->hotReload) return;
    const f64 now = monotonicSeconds();
    if (now - impl_->lastPoll < 0.25) return;
    impl_->lastPoll = now;
    if (impl_->scanSources()) impl_->reload();
}

ShaderReloadEvent PipelineManager::reloadAll() { return impl_->reload(); }

u32 PipelineManager::addReloadListener(ReloadListener listener) {
    const u32 id = impl_->nextListenerId++;
    impl_->listeners.emplace_back(id, std::move(listener));
    return id;
}

void PipelineManager::removeReloadListener(u32 id) {
    std::erase_if(impl_->listeners, [id](const auto& p) { return p.first == id; });
}

PipelineManager::Stats PipelineManager::stats() const { return impl_->stats; }

} // namespace iroha
