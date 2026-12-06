#include "iroha/core/log.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <mutex>
#include <vector>

namespace iroha {

std::string_view toString(LogLevel level) {
    switch (level) {
    case LogLevel::Trace: return "TRACE";
    case LogLevel::Debug: return "DEBUG";
    case LogLevel::Info: return "INFO";
    case LogLevel::Warn: return "WARN";
    case LogLevel::Error: return "ERROR";
    case LogLevel::Fatal: return "FATAL";
    case LogLevel::Off: return "OFF";
    }
    return "?";
}

namespace {

struct LogState {
    std::mutex mutex;
    std::vector<std::pair<LogSinkId, LogSink>> sinks;
    LogSinkId nextId = 1;
    bool console = true;
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
};

LogState& state() {
    static LogState s;
    return s;
}

#ifdef NDEBUG
std::atomic<LogLevel> gLevel{LogLevel::Info};
#else
std::atomic<LogLevel> gLevel{LogLevel::Debug};
#endif

} // namespace

namespace log {

void setLevel(LogLevel lvl) { gLevel.store(lvl, std::memory_order_relaxed); }
LogLevel level() { return gLevel.load(std::memory_order_relaxed); }

LogSinkId addSink(LogSink sink) {
    auto& s = state();
    std::lock_guard lock(s.mutex);
    const LogSinkId id = s.nextId++;
    s.sinks.emplace_back(id, std::move(sink));
    return id;
}

void removeSink(LogSinkId id) {
    auto& s = state();
    std::lock_guard lock(s.mutex);
    std::erase_if(s.sinks, [id](const auto& p) { return p.first == id; });
}

void setConsoleEnabled(bool enabled) {
    auto& s = state();
    std::lock_guard lock(s.mutex);
    s.console = enabled;
}

void write(LogLevel lvl, std::string_view message) {
    if (!enabled(lvl) || lvl == LogLevel::Off) return;
    auto& s = state();
    std::lock_guard lock(s.mutex);

    if (s.console) {
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - s.start)
                            .count();
        std::fprintf(stderr, "[%7lld.%03lld] [%-5.*s] %.*s\n",
                     static_cast<long long>(ms / 1000), static_cast<long long>(ms % 1000),
                     static_cast<int>(toString(lvl).size()), toString(lvl).data(),
                     static_cast<int>(message.size()), message.data());
        if (lvl >= LogLevel::Error) std::fflush(stderr);
    }
    for (auto& [id, sink] : s.sinks) sink(lvl, message);
}

} // namespace log
} // namespace iroha
