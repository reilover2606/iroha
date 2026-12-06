#include "iroha/platform/event.hpp"

#include <algorithm>

namespace iroha {

ListenerId EventBus::subscribe(Callback callback) {
    const ListenerId id = nextId_++;
    Listener l{id, std::move(callback), false};
    // While dispatching, new listeners are parked so the vector being iterated is stable.
    if (dispatchDepth_ > 0) pending_.push_back(std::move(l));
    else listeners_.push_back(std::move(l));
    return id;
}

void EventBus::unsubscribe(ListenerId id) {
    for (auto& l : listeners_) {
        if (l.id == id) l.removed = true;
    }
    std::erase_if(pending_, [id](const Listener& l) { return l.id == id; });
    if (dispatchDepth_ == 0) {
        std::erase_if(listeners_, [](const Listener& l) { return l.removed; });
    }
}

void EventBus::dispatch(Event& event) {
    ++dispatchDepth_;
    // Index loop: callbacks may subscribe (goes to pending_) but never reallocate listeners_.
    for (usize i = 0; i < listeners_.size() && !event.handled; ++i) {
        if (!listeners_[i].removed) listeners_[i].callback(event);
    }
    --dispatchDepth_;

    if (dispatchDepth_ == 0) {
        std::erase_if(listeners_, [](const Listener& l) { return l.removed; });
        for (auto& l : pending_) listeners_.push_back(std::move(l));
        pending_.clear();
    }
}

usize EventBus::listenerCount() const {
    usize n = pending_.size();
    for (const auto& l : listeners_) n += l.removed ? 0 : 1;
    return n;
}

} // namespace iroha
