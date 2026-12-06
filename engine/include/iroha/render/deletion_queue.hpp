#pragma once

/// @file deletion_queue.hpp
/// @brief Deferred destruction of GPU resources.
///
/// A GPU resource may still be referenced by command buffers that are in flight when
/// the CPU stops needing it. The deletion queue holds each destroy operation until the
/// GPU has finished every frame that could have used the resource.
///
/// Each frame the renderer signals a timeline semaphore with an increasing value. An
/// entry pushed while frame value V is being recorded (Device::currentFrameValue())
/// runs only once the semaphore reaches V, which means that frame's GPU work, and
/// everything submitted before it, has completed.
///
/// Normally you do not use this class directly. `Device::destroyBuffer`,
/// `Device::destroyImage` and similar calls go through it, and `Device::defer`
/// queues any other callback.

#include "iroha/core/types.hpp"

#include <deque>
#include <functional>
#include <mutex>

namespace iroha {

class DeletionQueue {
public:
    using Deleter = std::function<void()>;

    /// @brief Run `fn` once the frame timeline reaches `retireValue`. Thread-safe.
    void push(u64 retireValue, Deleter fn);

    /// @brief Run every entry whose retire value is <= `completedValue`, in push order.
    /// @return number of entries executed
    usize collect(u64 completedValue);

    /// @brief Run everything now. Only call it after the device is idle.
    usize flush();

    [[nodiscard]] usize pending() const;

private:
    struct Entry {
        u64 retireValue;
        Deleter fn;
    };
    mutable std::mutex mutex_;
    std::deque<Entry> entries_;
};

} // namespace iroha
