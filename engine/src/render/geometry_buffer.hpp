#pragma once
// One of the scene's shared geometry buffers (internal to GpuScene): ranges of elements, and
// the memory behind them.
//
// With sparse buffers (GpuInfo::sparseBuffers) the buffer is a large range of addresses, and
// only the blocks in use have memory: it grows without a copy, never moves, and blocks that
// stay empty give their memory back. Without, it is an ordinary buffer that is replaced by a
// larger or a smaller one, contents copied.

#include "iroha/core/types.hpp"
#include "iroha/render/device.hpp"

#include <map>
#include <optional>
#include <utility>
#include <vector>

namespace iroha {

/// Free ranges [offset, offset + size) in element units, lowest first.
class RangeAllocator {
public:
    void reset(u64 capacity);
    /// The lowest free place for `size` elements.
    [[nodiscard]] std::optional<u64> find(u64 size) const;
    /// The lowest one that lies within one of `windows` (ascending [begin, end) pairs).
    [[nodiscard]] std::optional<u64> find(u64 size, const std::vector<std::pair<u64, u64>>& windows) const;
    /// Take a range that find() returned.
    void take(u64 offset, u64 size);
    /// Give one back. Returns the free range [begin, end) that it is now part of.
    std::pair<u64, u64> release(u64 offset, u64 size);
    /// Change the capacity. What a smaller one cuts off must be free.
    void resize(u64 capacity);
    /// Behind the last element in use.
    [[nodiscard]] u64 end() const;
    [[nodiscard]] u64 capacity() const { return capacity_; }
    [[nodiscard]] u64 used() const { return used_; }

private:
    std::map<u64, u64> free_; ///< offset -> size; neighbors are merged
    u64 capacity_ = 0;
    u64 used_ = 0;
};

class GeometryBuffer {
public:
    struct Desc {
        u64 elementSize = 1;
        VkBufferUsageFlags usage = 0;
        const char* name = "";
        u64 keep = 0;       ///< elements that have memory from the start, and always
        bool sparse = true; ///< use sparse buffers if the GPU has them
    };

    static constexpr u64 kBlockBytes = 8ull << 20;
    /// Frames that a block must have been empty for: a scene that replaces its meshes needs it again soon.
    static constexpr u64 kEmptyFrames = 120;

    explicit GeometryBuffer(Device& device) : device_(device) {}
    ~GeometryBuffer() { destroy(); }
    GeometryBuffer(const GeometryBuffer&) = delete;
    GeometryBuffer& operator=(const GeometryBuffer&) = delete;

    Expected<void> create(const Desc& desc);
    /// Deferred until the GPU is done with it.
    void destroy();

    /// Room for `count` elements, with memory. May replace the buffer (see moves).
    [[nodiscard]] Expected<u64> allocate(u64 count);
    /// No frame reads the range any more.
    void release(u64 offset, u64 count);
    /// Give memory back that was not needed for a while. Once per frame; may replace the buffer.
    void trim();

    [[nodiscard]] const Buffer& buffer() const { return buffer_; }
    [[nodiscard]] u64 address() const { return buffer_.address; }
    /// Counts how often the buffer was replaced: addresses and handles are then new.
    [[nodiscard]] u32 moves() const { return moves_; }
    [[nodiscard]] bool sparse() const { return sparse_; }
    [[nodiscard]] u64 used() const { return ranges_.used(); }
    [[nodiscard]] u64 memory() const { return sparse_ ? committed_ * kBlockBytes : buffer_.size; } ///< bytes
    [[nodiscard]] u64 capacity() const { return memory() / desc_.elementSize; }                    ///< elements that have memory

private:
    struct Block {
        VmaAllocation memory = nullptr;
        u64 emptySince = 0; ///< frame value; 0 = in use, or without memory
    };
    /// Blocks that elements [offset, offset + count) touch, as [first, last).
    [[nodiscard]] std::pair<u64, u64> blocksOf(u64 offset, u64 count) const;
    Expected<void> commit(u64 firstBlock, u64 lastBlock);
    void decommit(u64 block);
    void updateWindows();
    Expected<void> replace(u64 capacity);

    Device& device_;
    Desc desc_;
    Buffer buffer_;
    RangeAllocator ranges_;
    bool sparse_ = false;
    u32 moves_ = 0;

    // Sparse.
    std::vector<Block> blocks_; ///< up to the last one that ever had memory
    std::vector<std::pair<u64, u64>> windows_; ///< elements that have memory
    u64 keepBlocks_ = 0;
    u64 committed_ = 0;
    u32 empty_ = 0; ///< blocks with emptySince set

    // Not sparse.
    u64 grownFrame_ = 0;    ///< frame value of the last growth
    f64 growth_ = 0.0;      ///< by which part it grew
    u64 roomySince_ = 0;    ///< frame value; 0 = most of it is in use
};

} // namespace iroha
