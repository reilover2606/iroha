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
// See slang_compiler.cpp for the code-generation settings (entry point names kept,
// column-major matrices, format-less storage images).

#include "slang_compiler.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

namespace fs = std::filesystem;

namespace {

struct Args {
    iroha::shaderc::CompileOptions compile;
    std::string output;
    std::string depfile;
};

bool parseArgs(int argc, char** argv, Args& args) {
    auto& opt = args.compile;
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
            const char* v = next("-o"); if (!v) return false; args.output = v;
        } else if (a == "--depfile") {
            const char* v = next("--depfile"); if (!v) return false; args.depfile = v;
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
            opt.inputPath = a;
        }
    }
    if (opt.inputPath.empty() || args.output.empty()) {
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
    Args args;
    if (!parseArgs(argc, argv, args)) return 2;

    const auto result = iroha::shaderc::compile(args.compile);
    if (!result.diagnostics.empty()) std::fprintf(stderr, "%s", result.diagnostics.c_str());
    if (!result.success) return 1;

    fs::create_directories(fs::absolute(args.output).parent_path());
    {
        std::ofstream out(args.output, std::ios::binary);
        out.write(reinterpret_cast<const char*>(result.spirv.data()),
                  static_cast<std::streamsize>(result.spirv.size()));
        if (!out) {
            std::fprintf(stderr, "iroha_shaderc: cannot write '%s'\n", args.output.c_str());
            return 1;
        }
    }

    if (!args.depfile.empty()) {
        fs::create_directories(fs::absolute(args.depfile).parent_path());
        std::ofstream dep(args.depfile);
        dep << escapeDepPath(fs::absolute(args.output).string()) << ":";
        dep << " \\\n  " << escapeDepPath(fs::absolute(args.compile.inputPath).string());
        for (const auto& d : result.dependencies) dep << " \\\n  " << escapeDepPath(d);
        dep << "\n";
    }
    return 0;
}
