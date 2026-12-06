#include "iroha/core/time.hpp"

#include <SDL3/SDL_timer.h>

namespace iroha {

f64 monotonicSeconds() {
    static const f64 inverseFrequency = 1.0 / static_cast<f64>(SDL_GetPerformanceFrequency());
    return static_cast<f64>(SDL_GetPerformanceCounter()) * inverseFrequency;
}

} // namespace iroha
