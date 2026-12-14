#include "iroha/render/pass_hooks.hpp"

#include "iroha/render/renderer.hpp"

#include <algorithm>

namespace iroha {

GraphImage PassHookContext::copyColor(std::string_view name) const {
    // A full-screen draw that samples `color` (any sampled image works; imported ones,
    // such as the TAA history, may not allow transfers).
    RenderGraph& graph = frame.graph;
    const GraphImageDesc& d = graph.desc(color);
    const GraphImage copy = graph.createImage(name, {.format = d.format, .width = d.width, .height = d.height});
    frame.renderer.addBlitPass(graph, name, color, copy);
    return copy;
}

u32 PassHooks::add(PassHookPoint point, PassHook hook) {
    const u32 id = nextId_++;
    entries_.push_back({id, point, std::move(hook)});
    return id;
}

void PassHooks::remove(u32 id) {
    std::erase_if(entries_, [id](const Entry& e) { return e.id == id; });
}

void PassHooks::clear() { entries_.clear(); }

bool PassHooks::empty(PassHookPoint point) const { return count(point) == 0; }

u32 PassHooks::count(PassHookPoint point) const {
    return static_cast<u32>(std::count_if(entries_.begin(), entries_.end(), [point](const Entry& e) { return e.point == point; }));
}

void PassHooks::run(PassHookContext& context) const {
    for (const Entry& e : entries_) {
        if (e.point == context.point && e.hook) e.hook(context);
    }
}

} // namespace iroha
