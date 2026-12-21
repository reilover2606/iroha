#include "slang_compiler.hpp"

#include <slang.h>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace fs = std::filesystem;

namespace iroha::shaderc {

namespace {

// Minimal owning pointer for Slang COM-style interfaces.
template <class T>
class Ref {
public:
    Ref() = default;
    ~Ref() { reset(); }
    Ref(const Ref&) = delete;
    Ref& operator=(const Ref&) = delete;

    T** put() { reset(); return &ptr_; }
    T* get() const { return ptr_; }
    T* operator->() const { return ptr_; }
    explicit operator bool() const { return ptr_ != nullptr; }
    void reset() { if (ptr_) { ptr_->release(); ptr_ = nullptr; } }

private:
    T* ptr_ = nullptr;
};

void appendDiagnostics(std::string& out, slang::IBlob* diag) {
    if (diag && diag->getBufferSize() > 0) {
        out.append(static_cast<const char*>(diag->getBufferPointer()), diag->getBufferSize());
    }
}

// Decorate every BuiltIn Position output Invariant (Slang has no syntax for it). Passes
// that draw the same geometry with different pipelines and test depth with EQUAL (the
// masked depth prepass, then shading) need the same vertex shader to give bit-identical
// positions in both: invariance is what Vulkan guarantees that with.
void markPositionInvariant(std::vector<std::uint8_t>& bytes) {
    constexpr std::uint32_t kOpDecorate = 71, kOpMemberDecorate = 72;
    constexpr std::uint32_t kBuiltIn = 11, kPosition = 0, kInvariant = 18;
    if (bytes.size() % 4 != 0 || bytes.size() < 20) return;
    std::vector<std::uint32_t> in(bytes.size() / 4);
    std::memcpy(in.data(), bytes.data(), bytes.size());
    if (in[0] != 0x07230203u) return; // not SPIR-V (or the other byte order)
    std::vector<std::uint32_t> out(in.begin(), in.begin() + 5);
    out.reserve(in.size() + 8);
    // Targets (id, member + 1 or 0) already Invariant, so none is decorated twice.
    std::vector<std::pair<std::uint32_t, std::uint32_t>> invariant, position;
    for (std::size_t i = 5; i < in.size();) {
        const std::uint32_t count = in[i] >> 16, op = in[i] & 0xffffu;
        if (count == 0 || i + count > in.size()) return; // malformed: leave it alone
        if (op == kOpDecorate && count >= 3 && in[i + 2] == kInvariant) invariant.push_back({in[i + 1], 0});
        if (op == kOpMemberDecorate && count >= 4 && in[i + 3] == kInvariant)
            invariant.push_back({in[i + 1], in[i + 2] + 1});
        if (op == kOpDecorate && count >= 4 && in[i + 2] == kBuiltIn && in[i + 3] == kPosition)
            position.push_back({in[i + 1], 0});
        if (op == kOpMemberDecorate && count >= 5 && in[i + 3] == kBuiltIn && in[i + 4] == kPosition)
            position.push_back({in[i + 1], in[i + 2] + 1});
        i += count;
    }
    if (position.empty()) return;
    for (std::size_t i = 5; i < in.size();) {
        const std::uint32_t count = in[i] >> 16, op = in[i] & 0xffffu;
        out.insert(out.end(), in.begin() + static_cast<std::ptrdiff_t>(i), in.begin() + static_cast<std::ptrdiff_t>(i + count));
        const bool builtInPosition = (op == kOpDecorate && count >= 4 && in[i + 2] == kBuiltIn && in[i + 3] == kPosition) ||
                                     (op == kOpMemberDecorate && count >= 5 && in[i + 3] == kBuiltIn && in[i + 4] == kPosition);
        if (builtInPosition) {
            const std::pair<std::uint32_t, std::uint32_t> target{in[i + 1], op == kOpDecorate ? 0 : in[i + 2] + 1};
            if (std::find(invariant.begin(), invariant.end(), target) == invariant.end()) {
                if (op == kOpDecorate) out.insert(out.end(), {(3u << 16) | kOpDecorate, target.first, kInvariant});
                else out.insert(out.end(), {(4u << 16) | kOpMemberDecorate, target.first, target.second - 1, kInvariant});
                invariant.push_back(target);
            }
        }
        i += count;
    }
    bytes.resize(out.size() * 4);
    std::memcpy(bytes.data(), out.data(), bytes.size());
}

slang::IGlobalSession* globalSession() {
    // Creating the global session is expensive (it loads the core module); keep one.
    static Ref<slang::IGlobalSession> session;
    if (!session) slang::createGlobalSession(session.put());
    return session.get();
}

} // namespace

CompileResult compile(const CompileOptions& opt) {
    CompileResult result;

    std::ifstream in(opt.inputPath, std::ios::binary);
    if (!in) {
        result.diagnostics = "cannot open '" + opt.inputPath + "'\n";
        return result;
    }
    std::stringstream ss;
    ss << in.rdbuf();
    const std::string source = ss.str();

    slang::IGlobalSession* global = globalSession();
    if (!global) {
        result.diagnostics = "failed to create Slang global session\n";
        return result;
    }

    std::vector<slang::CompilerOptionEntry> targetOpts;
    auto addInt = [&](slang::CompilerOptionName name, int v) {
        slang::CompilerOptionEntry e{};
        e.name = name;
        e.value.kind = slang::CompilerOptionValueKind::Int;
        e.value.intValue0 = v;
        targetOpts.push_back(e);
    };
    auto addString = [&](slang::CompilerOptionName name, const char* v) {
        slang::CompilerOptionEntry e{};
        e.name = name;
        e.value.kind = slang::CompilerOptionValueKind::String;
        e.value.stringValue0 = v;
        targetOpts.push_back(e);
    };
    // Keep entry point names ("vsMain") instead of renaming everything to "main".
    addInt(slang::CompilerOptionName::VulkanUseEntryPointName, 1);
    // Storage images are declared without a format so one bindless array serves all
    // formats (requires shaderStorageImageRead/WriteWithoutFormat).
    addInt(slang::CompilerOptionName::DefaultImageFormatUnknown, 1);
    addInt(slang::CompilerOptionName::Optimization, opt.optimization);
    // 39001: the bindless arrays intentionally alias bindings.
    // 41012: informational "profile implicitly upgraded" notice.
    // Front-end diagnostics (module loading) read session options, so the list is set
    // on the session as well as the target.
    addString(slang::CompilerOptionName::DisableWarnings, "39001,41012");
    const slang::CompilerOptionEntry sessionOpts[] = {targetOpts.back()};
    if (opt.debugInfo) {
        addInt(slang::CompilerOptionName::DebugInformation, SLANG_DEBUG_INFO_LEVEL_STANDARD);
    }

    slang::TargetDesc target{};
    target.format = SLANG_SPIRV;
    target.profile = global->findProfile("spirv_1_6");
    target.compilerOptionEntries = targetOpts.data();
    target.compilerOptionEntryCount = static_cast<uint32_t>(targetOpts.size());

    const std::string inputAbs = fs::absolute(opt.inputPath).string();
    const std::string inputDir = fs::path(inputAbs).parent_path().string();
    std::vector<const char*> searchPaths{inputDir.c_str()};
    for (const auto& d : opt.includeDirs) searchPaths.push_back(d.c_str());

    std::vector<slang::PreprocessorMacroDesc> macros;
    for (const auto& [k, v] : opt.defines) macros.push_back({k.c_str(), v.c_str()});

    slang::SessionDesc sessionDesc{};
    sessionDesc.targets = &target;
    sessionDesc.targetCount = 1;
    sessionDesc.searchPaths = searchPaths.data();
    sessionDesc.searchPathCount = static_cast<SlangInt>(searchPaths.size());
    sessionDesc.preprocessorMacros = macros.data();
    sessionDesc.preprocessorMacroCount = static_cast<SlangInt>(macros.size());
    sessionDesc.defaultMatrixLayoutMode = SLANG_MATRIX_LAYOUT_COLUMN_MAJOR;
    sessionDesc.compilerOptionEntries = const_cast<slang::CompilerOptionEntry*>(sessionOpts);
    sessionDesc.compilerOptionEntryCount = 1;

    Ref<slang::ISession> session;
    if (SLANG_FAILED(global->createSession(sessionDesc, session.put()))) {
        result.diagnostics = "failed to create Slang session\n";
        return result;
    }

    const std::string moduleName = fs::path(opt.inputPath).stem().string();
    Ref<slang::IBlob> diag;
    slang::IModule* module =
        session->loadModuleFromSourceString(moduleName.c_str(), inputAbs.c_str(), source.c_str(), diag.put());
    appendDiagnostics(result.diagnostics, diag.get());
    if (!module) return result;

    const SlangInt32 entryCount = module->getDefinedEntryPointCount();
    if (entryCount == 0) {
        result.diagnostics += opt.inputPath + ": error: module declares no [shader(\"...\")] entry points\n";
        return result;
    }

    std::vector<Ref<slang::IEntryPoint>> entries(static_cast<size_t>(entryCount));
    std::vector<slang::IComponentType*> components{module};
    for (SlangInt32 i = 0; i < entryCount; ++i) {
        if (SLANG_FAILED(module->getDefinedEntryPoint(i, entries[static_cast<size_t>(i)].put()))) {
            result.diagnostics += "failed to fetch entry point\n";
            return result;
        }
        components.push_back(entries[static_cast<size_t>(i)].get());
    }

    Ref<slang::IComponentType> composite;
    diag.reset();
    if (SLANG_FAILED(session->createCompositeComponentType(
            components.data(), static_cast<SlangInt>(components.size()), composite.put(), diag.put()))) {
        appendDiagnostics(result.diagnostics, diag.get());
        return result;
    }

    Ref<slang::IComponentType> linked;
    diag.reset();
    if (SLANG_FAILED(composite->link(linked.put(), diag.put()))) {
        appendDiagnostics(result.diagnostics, diag.get());
        return result;
    }

    Ref<slang::IBlob> code;
    diag.reset();
    const SlangResult r = linked->getTargetCode(0, code.put(), diag.put());
    appendDiagnostics(result.diagnostics, diag.get());
    if (SLANG_FAILED(r) || !code) return result;

    const auto* bytes = static_cast<const std::uint8_t*>(code->getBufferPointer());
    result.spirv.assign(bytes, bytes + code->getBufferSize());
    markPositionInvariant(result.spirv);

    const SlangInt32 depCount = module->getDependencyFileCount();
    for (SlangInt32 i = 0; i < depCount; ++i) {
        const char* p = module->getDependencyFilePath(i);
        if (!p || !*p) continue;
        std::error_code ec;
        fs::path abs = fs::absolute(p, ec);
        if (ec || !fs::exists(abs)) continue; // Slang's built-in modules
        if (fs::equivalent(abs, fs::path(inputAbs), ec)) continue;
        result.dependencies.push_back(abs.string());
    }

    result.success = true;
    return result;
}

} // namespace iroha::shaderc
