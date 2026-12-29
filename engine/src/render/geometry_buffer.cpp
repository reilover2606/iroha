#include "geometry_buffer.hpp"

#include "iroha/core/assert.hpp"
#include "iroha/core/log.hpp"

#include <algorithm>
#include <iterator>
#include <limits>

namespace iroha {

// -- RangeAllocator ---------------------------------------------------------------------------

void RangeAllocator::reset(u64 capacity) {
    free_.clear();
    capacity_ = capacity;
    used_ = 0;
    if (capacity) free_[0] = capacity;
}

std::optional<u64> RangeAllocator::find(u64 size) const {
    for (const auto& [offset, room] : free_) {
        if (room >= size) return offset;
    }
    return std::nullopt;
}

std::optional<u64> RangeAllocator::find(u64 size, const std::vector<std::pair<u64, u64>>& windows) const {
    auto window = windows.begin();
    for (const auto& [offset, room] : free_) {
        while (window != windows.end() && window->second <= offset) ++window;
        if (window == windows.end()) break;
        if (room < size) continue;
        for (auto w = window; w != windows.end() && w->first < offset + room; ++w) {
            const u64 begin = std::max(offset, w->first), end = std::min(offset + room, w->second);
            if (end > begin && end - begin >= size) return begin;
        }
    }
    return std::nullopt;
}

void RangeAllocator::take(u64 offset, u64 size) {
    if (size == 0) return;
    auto it = free_.upper_bound(offset);
    IROHA_ASSERT(it != free_.begin(), "range {} is not free", offset);
    --it;
    const u64 begin = it->first, end = it->first + it->second;
    IROHA_ASSERT(offset + size <= end, "range {} is not free", offset);
    free_.erase(it);
    if (offset > begin) free_[begin] = offset - begin;
    if (end > offset + size) free_[offset + size] = end - (offset + size);
    used_ += size;
}

std::pair<u64, u64> RangeAllocator::release(u64 offset, u64 size) {
    if (size == 0) return {offset, offset};
    used_ -= size;
    auto [it, inserted] = free_.emplace(offset, size);
    IROHA_ASSERT(inserted, "double free of range {}", offset);
    if (auto next = std::next(it); next != free_.end() && it->first + it->second == next->first) {
        it->second += next->second;
        free_.erase(next);
    }
    if (it != free_.begin()) {
        auto prev = std::prev(it);
        if (prev->first + prev->second == it->first) {
            prev->second += it->second;
            free_.erase(it);
            it = prev;
        }
    }
    return {it->first, it->first + it->second};
}

void RangeAllocator::resize(u64 capacity) {
    if (capacity > capacity_) {
        const u64 added = capacity - capacity_;
        used_ += added; // release() subtracts it
        release(capacity_, added);
    } else if (capacity < capacity_) {
        IROHA_ASSERT(end() <= capacity, "elements up to {} are in use", end());
        const auto last = std::prev(free_.end());
        if (last->first < capacity) last->second = capacity - last->first;
        else free_.erase(last);
    }
    capacity_ = capacity;
}

u64 RangeAllocator::end() const {
    if (free_.empty()) return capacity_;
    const auto last = std::prev(free_.end());
    return last->first + last->second == capacity_ ? last->first : capacity_;
}

// -- GeometryBuffer ---------------------------------------------------------------------------

Expected<void> GeometryBuffer::create(const Desc& desc) {
    destroy();
    desc_ = desc;
    desc_.keep = std::max<u64>(desc.keep, 1);
    if (desc.sparse && device_.info().sparseBuffers) {
        // As many addresses as the GPU has memory: they cost next to nothing.
        const GpuInfo& info = device_.info();
        u64 size = std::max<u64>(info.deviceMemory, 1ull << 30);
        size = std::min({size, info.maxBufferSize, info.limits.sparseAddressSpaceSize / 4,
                         u64(std::numeric_limits<i32>::max()) * desc.elementSize});
        size = size / kBlockBytes * kBlockBytes;
        const auto made = size >= kBlockBytes ? device_.createSparseBuffer({size, desc.usage, MemoryUsage::GpuOnly, desc.name}, kBlockBytes)
                                              : Expected<Buffer>(makeError(ErrorCode::Unsupported, "no room for addresses"));
        if (made) {
            sparse_ = true;
            buffer_ = *made;
            ranges_.reset(size / desc.elementSize);
            keepBlocks_ = std::min(blocksOf(0, desc_.keep).second, size / kBlockBytes);
            return commit(0, keepBlocks_);
        }
        log::warn("GpuScene: {}: no sparse buffer: {}", desc.name, made.error().message);
    }
    auto made = device_.createBuffer({desc_.keep * desc.elementSize, desc.usage, MemoryUsage::GpuOnly, desc.name});
    if (!made) return Unexpected(made.error());
    buffer_ = *made;
    ranges_.reset(desc_.keep);
    return {};
}

void GeometryBuffer::destroy() {
    device_.destroyBuffer(buffer_);
    for (Block& b : blocks_) device_.freeSparseMemory(b.memory);
    blocks_.clear();
    windows_.clear();
    ranges_.reset(0);
    committed_ = keepBlocks_ = 0;
    empty_ = 0;
    sparse_ = false;
    grownFrame_ = roomySince_ = 0;
}

std::pair<u64, u64> GeometryBuffer::blocksOf(u64 offset, u64 count) const {
    return {offset * desc_.elementSize / kBlockBytes, ((offset + count) * desc_.elementSize + kBlockBytes - 1) / kBlockBytes};
}

Expected<void> GeometryBuffer::commit(u64 firstBlock, u64 lastBlock) {
    if (blocks_.size() < lastBlock) blocks_.resize(lastBlock);
    std::vector<u64> added;
    for (u64 b = firstBlock; b < lastBlock; ++b) {
        if (blocks_[b].memory) continue;
        auto memory = device_.bindSparseMemory(buffer_, b * kBlockBytes, kBlockBytes);
        if (!memory) {
            for (const u64 undo : added) decommit(undo);
            updateWindows();
            return Unexpected(memory.error());
        }
        blocks_[b].memory = *memory;
        ++committed_;
        added.push_back(b);
    }
    if (!added.empty()) {
        updateWindows();
        log::debug("GpuScene: {}: {} MiB", desc_.name, memory() >> 20);
    }
    return {};
}

void GeometryBuffer::decommit(u64 block) {
    Block& b = blocks_[block];
    device_.unbindSparseMemory(buffer_, block * kBlockBytes, kBlockBytes, b.memory);
    if (b.emptySince) --empty_;
    b = {};
    --committed_;
}

void GeometryBuffer::updateWindows() {
    windows_.clear();
    for (u64 b = 0; b < blocks_.size(); ++b) {
        if (!blocks_[b].memory) continue;
        u64 last = b + 1;
        while (last < blocks_.size() && blocks_[last].memory) ++last;
        // Whole elements only.
        windows_.emplace_back((b * kBlockBytes + desc_.elementSize - 1) / desc_.elementSize, last * kBlockBytes / desc_.elementSize);
        b = last;
    }
}

Expected<u64> GeometryBuffer::allocate(u64 count) {
    if (count == 0) return u64{0};
    std::optional<u64> at;
    if (sparse_) {
        // Low addresses first, so that blocks far up run empty; where there is memory, if possible.
        at = ranges_.find(count, windows_);
        if (!at) at = ranges_.find(count);
        if (!at) return makeError(ErrorCode::OutOfMemory, "{}: no room for {} elements", desc_.name, count);
        const auto [first, last] = blocksOf(*at, count);
        if (auto r = commit(first, last); !r) return Unexpected(r.error());
        for (u64 b = first; b < last; ++b) {
            if (blocks_[b].emptySince) --empty_;
            blocks_[b].emptySince = 0;
        }
    } else {
        at = ranges_.find(count);
        if (!at) {
            // By a quarter. More if that was not enough earlier in this frame: every buffer replaced
            // in a frame stays until its end.
            const u64 now = device_.currentFrameValue();
            growth_ = grownFrame_ == now ? std::min(growth_ * 2.0, 1.0) : 0.25;
            grownFrame_ = now;
            const u64 capacity = ranges_.capacity();
            const u64 more = std::max({static_cast<u64>(static_cast<f64>(capacity) * growth_), count, (u64{1} << 20) / desc_.elementSize});
            if (auto r = replace(capacity + more); !r) return Unexpected(r.error());
            at = ranges_.find(count);
        }
    }
    IROHA_ASSERT(at.has_value(), "no room in {}", desc_.name);
    ranges_.take(*at, count);
    return *at;
}

void GeometryBuffer::release(u64 offset, u64 count) {
    if (count == 0) return;
    const auto [begin, end] = ranges_.release(offset, count);
    if (!sparse_) return;
    const u64 now = device_.currentFrameValue();
    const auto [first, last] = blocksOf(offset, count); // only these can have become empty
    for (u64 b = std::max(first, keepBlocks_); b < last; ++b) {
        if (begin * desc_.elementSize > b * kBlockBytes || (end * desc_.elementSize < (b + 1) * kBlockBytes && end < ranges_.capacity())) continue;
        if (!blocks_[b].memory || blocks_[b].emptySince) continue;
        blocks_[b].emptySince = now;
        ++empty_;
    }
}

void GeometryBuffer::trim() {
    const u64 now = device_.currentFrameValue();
    if (sparse_) {
        if (empty_ == 0) return;
        const u64 before = committed_;
        for (u64 b = 0; b < blocks_.size(); ++b) {
            if (blocks_[b].emptySince && now - blocks_[b].emptySince >= kEmptyFrames) decommit(b);
        }
        if (committed_ == before) return;
        while (!blocks_.empty() && !blocks_.back().memory) blocks_.pop_back();
        updateWindows();
        log::debug("GpuScene: {}: {} MiB", desc_.name, memory() >> 20);
        return;
    }
    // Ranges stay where they are, so only the end can go.
    const u64 end = ranges_.end();
    const u64 wanted = std::max(end + end / 4, desc_.keep);
    if (wanted > ranges_.capacity() / 2) {
        roomySince_ = 0;
        return;
    }
    if (roomySince_ == 0) roomySince_ = now;
    if (now - roomySince_ < kEmptyFrames) return;
    roomySince_ = 0;
    if (auto r = replace(wanted); !r) log::warn("GpuScene: {}: {}", desc_.name, r.error().message);
}

/// Another buffer with the same contents, as far as both reach.
Expected<void> GeometryBuffer::replace(u64 capacity) {
    auto made = device_.createBuffer({capacity * desc_.elementSize, desc_.usage, MemoryUsage::GpuOnly, desc_.name});
    if (!made) return Unexpected(made.error());
    // With the next submission, after the uploads into the old one: no waiting.
    const auto cmd = device_.uploadCommands();
    if (!cmd) {
        device_.destroyBuffer(*made);
        return Unexpected(cmd.error());
    }
    if (const u64 bytes = ranges_.end() * desc_.elementSize; bytes > 0) {
        const VkBufferCopy region{0, 0, bytes};
        vkCmdCopyBuffer(*cmd, buffer_.buffer, made->buffer, 1, &region);
        VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        mb.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        mb.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.memoryBarrierCount = 1;
        dep.pMemoryBarriers = &mb;
        vkCmdPipelineBarrier2(*cmd, &dep);
    }
    device_.destroyBuffer(buffer_); // frames in flight may still read it
    buffer_ = *made;
    log::debug("GpuScene: {}: {} instead of {} elements", desc_.name, capacity, ranges_.capacity());
    ranges_.resize(capacity);
    ++moves_;
    return {};
}

} // namespace iroha
