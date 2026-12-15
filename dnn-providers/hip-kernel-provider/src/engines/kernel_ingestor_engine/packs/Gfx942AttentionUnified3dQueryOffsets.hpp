// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include <hipdnn_plugin_sdk/PluginException.hpp>

namespace hip_kernel_provider::kernel_ingestor_engine
{

class Gfx942GrowOnlyArange
{
public:
    using Allocate = void* (*)(size_t bytes);
    using Deallocate = void (*)(void*);

    /// Smallest block allocated, in entries (B up to 255).
    static constexpr size_t MIN_CAPACITY = 256;

    explicit Gfx942GrowOnlyArange(Allocate allocate, Deallocate deallocate = nullptr)
        : _allocate(allocate)
        , _deallocate(deallocate)
    {
    }

    ~Gfx942GrowOnlyArange() = default;

    Gfx942GrowOnlyArange(const Gfx942GrowOnlyArange&) = delete;
    Gfx942GrowOnlyArange& operator=(const Gfx942GrowOnlyArange&) = delete;

    const int32_t* acquire(size_t count)
    {
        if(count == 0 || count > static_cast<size_t>(INT32_MAX))
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                "gfx942 unified 3d: cu_seqlens_q needs 1..INT32_MAX entries");
        }
        const std::lock_guard<std::mutex> lock(_mutex);
        if(count > _capacity)
        {
            const size_t capacity = std::min(std::max({count, 2 * _capacity, MIN_CAPACITY}),
                                             static_cast<size_t>(INT32_MAX));
            Block block(static_cast<int32_t*>(_allocate(capacity * sizeof(int32_t))),
                        BlockDeleter{_deallocate});
            if(block == nullptr)
            {
                throw hipdnn_plugin_sdk::HipdnnPluginException(
                    HIPDNN_PLUGIN_STATUS_ALLOC_FAILED,
                    "gfx942 unified 3d: cannot allocate pinned host memory for cu_seqlens_q");
            }
            for(size_t i = 0; i < capacity; ++i)
            {
                block[i] = static_cast<int32_t>(i);
            }
            _blocks.push_back(std::move(block));
            _capacity = capacity;
        }
        return _blocks.back().get();
    }

    size_t capacity() const
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        return _capacity;
    }

private:
    struct BlockDeleter
    {
        Deallocate deallocate;

        void operator()(int32_t* block) const noexcept
        {
            if(deallocate != nullptr)
            {
                deallocate(block);
            }
        }
    };

    using Block = std::unique_ptr<int32_t[], BlockDeleter>;

    Allocate _allocate;
    Deallocate _deallocate;
    mutable std::mutex _mutex;
    size_t _capacity = 0;
    std::vector<Block> _blocks;
};

class Gfx942QueryOffsets;
std::shared_ptr<Gfx942QueryOffsets> leaseGfx942QueryOffsets();

} // namespace hip_kernel_provider::kernel_ingestor_engine
