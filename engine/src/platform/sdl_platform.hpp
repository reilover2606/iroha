#pragma once

// Engine-internal SDL glue: platform init/shutdown and SDL_Event translation.

#include "iroha/core/expected.hpp"
#include "iroha/platform/event.hpp"

#include <optional>

union SDL_Event;

namespace iroha::platform {

/// Initialize SDL video + events. Safe to call more than once (reference counted).
Expected<void> initialize();
void shutdown();

/// Translate one SDL event. Returns nullopt for events iroha does not expose.
std::optional<Event> translate(const SDL_Event& e, u32 windowId);

/// Wall-clock sleep, used while minimized.
void sleepMilliseconds(u32 ms);

} // namespace iroha::platform
