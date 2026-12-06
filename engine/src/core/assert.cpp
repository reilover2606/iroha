#include "iroha/core/assert.hpp"
#include "iroha/core/log.hpp"

#include <cstdlib>
#include <mutex>

#if defined(_MSC_VER)
    #include <intrin.h>
#endif

namespace iroha {

namespace {
std::mutex gHandlerMutex;
AssertHandler gHandler;

bool defaultHandler(const AssertInfo& info) {
    if (info.message.empty()) {
        log::fatal("Assertion failed: {} ({}:{})", info.expression, info.file, info.line);
    } else {
        log::fatal("Assertion failed: {} ({}:{}): {}", info.expression, info.file, info.line,
                   info.message);
    }
#if defined(_MSC_VER) && !defined(NDEBUG)
    __debugbreak();
#endif
    return false;
}
} // namespace

void setAssertHandler(AssertHandler handler) {
    std::lock_guard lock(gHandlerMutex);
    gHandler = std::move(handler);
}

namespace detail {
void assertFailed(std::string_view expr, std::string_view file, int line, const std::string& message) {
    AssertInfo info{expr, message, file, line};
    AssertHandler handler;
    {
        std::lock_guard lock(gHandlerMutex);
        handler = gHandler;
    }
    const bool resume = handler ? handler(info) : defaultHandler(info);
    if (!resume) std::abort();
}
} // namespace detail
} // namespace iroha
