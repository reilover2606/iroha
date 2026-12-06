#include "iroha/render/deletion_queue.hpp"

#include <vector>

namespace iroha {

void DeletionQueue::push(u64 retireValue, Deleter fn) {
    std::lock_guard lock(mutex_);
    entries_.push_back({retireValue, std::move(fn)});
}

usize DeletionQueue::collect(u64 completedValue) {
    // Pop under the lock, run outside it: deleters may push new entries (e.g. an
    // image deleter releasing bindless slots), which would otherwise deadlock.
    std::vector<Deleter> ready;
    {
        std::lock_guard lock(mutex_);
        // Retire values are non-decreasing in push order except for entries pushed from
        // other threads with an older value, so scan the whole queue.
        for (auto it = entries_.begin(); it != entries_.end();) {
            if (it->retireValue <= completedValue) {
                ready.push_back(std::move(it->fn));
                it = entries_.erase(it);
            } else {
                ++it;
            }
        }
    }
    for (auto& fn : ready) fn();
    return ready.size();
}

usize DeletionQueue::flush() {
    usize total = 0;
    // Deleters can enqueue more deleters; loop until empty.
    for (;;) {
        std::deque<Entry> all;
        {
            std::lock_guard lock(mutex_);
            all.swap(entries_);
        }
        if (all.empty()) break;
        for (auto& e : all) e.fn();
        total += all.size();
    }
    return total;
}

usize DeletionQueue::pending() const {
    std::lock_guard lock(mutex_);
    return entries_.size();
}

} // namespace iroha
