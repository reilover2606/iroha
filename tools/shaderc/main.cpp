// iroha_shaderc - compiles one Slang module (with all its entry points) to SPIR-V.
//
// Usage:
//   iroha_shaderc [options] <input.slang>
//
// Options:
//   -o <file>          output .spv (required)
//   --depfile <file>   write a Makefile-style depfile listing imported modules
//   -I <dir>           add an import/#include search path (repeatable)
//   -D <NAME[=VALUE]>  preprocessor define (repeatable)
//   -g                 embed debug information
//   -O<0..3>           optimization level (default 2)
//
// The output module keeps each entry point's source name (VulkanUseEntryPointName),
// so pipelines reference e.g. "vsMain" / "psMain" / "csMain" rather than "main".
// Matrices use column-major layout to match glm.

#include <slang.h>

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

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

struct Options {
    std::string input;
    std::string output;
    std::string depfile;
    std::vector<std::string> includeDirs;
    std::vector<std::pair<std::string, std::string>> defines;
    bool debugInfo = false;
    int optimization = 2;
};

void printDiagnostics(slang::IBlob* diag) {
    if (diag && diag->getBufferSize() > 0) {
        std::fprintf(stderr, "%s", static_cast<const char*>(diag->getBufferPointer()));
    }
}

bool parseArgs(int argc, char** argv, Options& opt) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&](const char* what) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "iroha_shaderc: %s expects an argument\n", what);
                return nullptr;
            }
            return argv[++i];
        };

        if (a == "-o") {
            const char* v = next("-o"); if (!v) return false; opt.output = v;
        } else if (a == "--depfile") {
            const char* v = next("--depfile"); if (!v) return false; opt.depfile = v;
        } else if (a == "-I") {
            const char* v = next("-I"); if (!v) return false; opt.includeDirs.emplace_back(v);
        } else if (a == "-D") {
            const char* v = next("-D"); if (!v) return false;
            std::string d = v;
            auto eq = d.find('=');
            if (eq == std::string::npos) opt.defines.emplace_back(d, "1");
            else opt.defines.emplace_back(d.substr(0, eq), d.substr(eq + 1));
        } else if (a == "-g") {
            opt.debugInfo = true;
        } else if (a.size() == 3 && a[0] == '-' && a[1] == 'O' && a[2] >= '0' && a[2] <= '3') {
            opt.optimization = a[2] - '0';
        } else if (!a.empty() && a[0] == '-') {
            std::fprintf(stderr, "iroha_shaderc: unknown option '%s'\n", a.c_str());
            return false;
        } else {
            opt.input = a;
        }
    }
    if (opt.input.empty() || opt.output.empty()) {
        std::fprintf(stderr, "usage: iroha_shaderc [-I dir] [-D def] [-g] [-O0-3] [--depfile f] -o out.spv in.slang\n");
        return false;
    }
    return true;
}

std::string escapeDepPath(const std::string& p) {
    std::string out;
    for (char c : p) {
        if (c == ' ') out += "\\ ";
        else if (c == '\\') out += '/';
        else out += c;
    }
    return out;
}

} // namespace

int main(int argc, char** argv) {
    Options opt;
    if (!parseArgs(argc, argv, opt)) return 2;

    std::ifstream in(opt.input, std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "iroha_shaderc: cannot open '%s'\n", opt.input.c_str());
        return 1;
    }
    std::stringstream ss;
    ss << in.rdbuf();
    const std::string source = ss.str();

    Ref<slang::IGlobalSession> global;
    if (SLANG_FAILED(slang::createGlobalSession(global.put()))) {
        std::fprintf(stderr, "iroha_shaderc: failed to create Slang global session\n");
        return 1;
    }

    std::vector<slang::CompilerOptionEntry> targetOpts;
    auto addInt = [&](slang::CompilerOptionName name, int v) {
        slang::CompilerOptionEntry e{};
        e.name = name;
        e.value.kind = slang::CompilerOptionValueKind::Int;
        e.value.intValue0 = v;
        targetOpts.push_back(e);
    };
    addInt(slang::CompilerOptionName::VulkanUseEntryPointName, 1);
    addInt(slang::CompilerOptionName::Optimization, opt.optimization);
    if (opt.debugInfo) {
        addInt(slang::CompilerOptionName::DebugInformation, SLANG_DEBUG_INFO_LEVEL_STANDARD);
    }

    slang::TargetDesc target{};
    target.format = SLANG_SPIRV;
    target.profile = global->findProfile("spirv_1_6");
    target.compilerOptionEntries = targetOpts.data();
    target.compilerOptionEntryCount = static_cast<uint32_t>(targetOpts.size());

    std::vector<const char*> searchPaths;
    const std::string inputDir = fs::absolute(opt.input).parent_path().string();
    searchPaths.push_back(inputDir.c_str());
    for (auto& d : opt.includeDirs) searchPaths.push_back(d.c_str());

    std::vector<slang::PreprocessorMacroDesc> macros;
    for (auto& [k, v] : opt.defines) macros.push_back({k.c_str(), v.c_str()});

    slang::SessionDesc sessionDesc{};
    sessionDesc.targets = &target;
    sessionDesc.targetCount = 1;
    sessionDesc.searchPaths = searchPaths.data();
    sessionDesc.searchPathCount = static_cast<SlangInt>(searchPaths.size());
    sessionDesc.preprocessorMacros = macros.data();
    sessionDesc.preprocessorMacroCount = static_cast<SlangInt>(macros.size());
    sessionDesc.defaultMatrixLayoutMode = SLANG_MATRIX_LAYOUT_COLUMN_MAJOR;

    Ref<slang::ISession> session;
    if (SLANG_FAILED(global->createSession(sessionDesc, session.put()))) {
        std::fprintf(stderr, "iroha_shaderc: failed to create Slang session\n");
        return 1;
    }

    const std::string moduleName = fs::path(opt.input).stem().string();
    const std::string inputAbs = fs::absolute(opt.input).string();

    Ref<slang::IBlob> diag;
    slang::IModule* module = session->loadModuleFromSourceString(
        moduleName.c_str(), inputAbs.c_str(), source.c_str(), diag.put());
    printDiagnostics(diag.get());
    if (!module) return 1;

    const SlangInt32 entryCount = module->getDefinedEntryPointCount();
    if (entryCount == 0) {
        std::fprintf(stderr, "%s: error: module declares no [shader(\"...\")] entry points\n",
                     opt.input.c_str());
        return 1;
    }

    std::vector<Ref<slang::IEntryPoint>> entries(static_cast<size_t>(entryCount));
    std::vector<slang::IComponentType*> components{module};
    for (SlangInt32 i = 0; i < entryCount; ++i) {
        if (SLANG_FAILED(module->getDefinedEntryPoint(i, entries[static_cast<size_t>(i)].put()))) {
            std::fprintf(stderr, "iroha_shaderc: failed to fetch entry point %d\n", i);
            return 1;
        }
        components.push_back(entries[static_cast<size_t>(i)].get());
    }

    Ref<slang::IComponentType> composite;
    diag.reset();
    if (SLANG_FAILED(session->createCompositeComponentType(
            components.data(), static_cast<SlangInt>(components.size()), composite.put(), diag.put()))) {
        printDiagnostics(diag.get());
        return 1;
    }

    Ref<slang::IComponentType> linked;
    diag.reset();
    if (SLANG_FAILED(composite->link(linked.put(), diag.put()))) {
        printDiagnostics(diag.get());
        return 1;
    }

    Ref<slang::IBlob> code;
    diag.reset();
    SlangResult r = linked->getTargetCode(0, code.put(), diag.put());
    printDiagnostics(diag.get());
    if (SLANG_FAILED(r) || !code) return 1;

    fs::create_directories(fs::absolute(opt.output).parent_path());
    {
        std::ofstream out(opt.output, std::ios::binary);
        out.write(static_cast<const char*>(code->getBufferPointer()),
                  static_cast<std::streamsize>(code->getBufferSize()));
        if (!out) {
            std::fprintf(stderr, "iroha_shaderc: cannot write '%s'\n", opt.output.c_str());
            return 1;
        }
    }

    if (!opt.depfile.empty()) {
        fs::create_directories(fs::absolute(opt.depfile).parent_path());
        std::ofstream dep(opt.depfile);
        dep << escapeDepPath(fs::absolute(opt.output).string()) << ":";
        dep << " \\\n  " << escapeDepPath(inputAbs);
        const SlangInt32 n = module->getDependencyFileCount();
        for (SlangInt32 i = 0; i < n; ++i) {
            const char* p = module->getDependencyFilePath(i);
            if (!p || !*p) continue;
            std::error_code ec;
            fs::path abs = fs::absolute(p, ec);
            if (ec || !fs::exists(abs)) continue; // skip Slang's built-in modules
            if (fs::equivalent(abs, fs::path(inputAbs), ec)) continue;
            dep << " \\\n  " << escapeDepPath(abs.string());
        }
        dep << "\n";
    }
    return 0;
}
