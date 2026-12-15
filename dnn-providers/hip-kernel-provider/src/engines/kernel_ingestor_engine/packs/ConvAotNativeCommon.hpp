// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>

/// @file ConvAotNativeCommon.hpp
/// What the conv AOT engines' native packs (ConvDgradAotNative.cpp,
/// Gfx942ConvWgradNative.cpp) share beside their geometry: the graph's tensor lookup, a
/// kernel's metadata as each parseAotInstance reads it, the archive a kernel's code object
/// comes from, the registry the prepare hook files helper kernels in, and the kernarg
/// signature buildIngestorKernelCode verifies a loaded symbol against.
namespace hip_kernel_provider::kernel_ingestor_engine::conv_aot
{

/// The graph's tensor @p uid, or nullptr.
inline const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*
    findTensor(const hipdnn_plugin_sdk::ingestor::MatchContext& context, int64_t uid)
{
    const auto& tensors = context.graph.getTensorMap();
    const auto it = tensors.find(uid);
    return it == tensors.end() ? nullptr : it->second;
}

/// A kernel's metadata as parseAotInstance reads it.
struct KernelMetadata
{
    const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel;

    std::optional<int64_t> intField(std::string_view field) const
    {
        const auto it = kernel.metadata.find(std::string(field));
        const auto* value
            = it == kernel.metadata.end() ? nullptr : std::get_if<int64_t>(&it->second);
        return value == nullptr ? std::nullopt : std::optional<int64_t>(*value);
    }

    const std::string* stringField(std::string_view field) const
    {
        const auto it = kernel.metadata.find(std::string(field));
        return it == kernel.metadata.end() ? nullptr : std::get_if<std::string>(&it->second);
    }
};

/// The archive @p kernel's code object is read from, as buildIngestorKernelCode resolves
/// it; empty for a definition built outside a descriptor tree.
inline std::string archiveOf(const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel)
{
    if(kernel.source.library.empty())
    {
        return {};
    }
    std::error_code ignored;
    const auto origin = std::filesystem::weakly_canonical(kernel.originDirectory, ignored);
    return std::filesystem::weakly_canonical(origin / kernel.source.library, ignored)
        .generic_string();
}

/// Every helper kernel an engine has loaded, filed by its @p Key. The kernel prepare hook
/// files each one when the engine's shared state is built, which precedes any match and
/// any dispatch; the matchers and the dispatch look their helpers up here, since no native
/// hook sees the catalog. A key holding two different live kernels is ambiguous and serves
/// nothing.
///
/// Each entry lives as long as its @p owner, the payload the prepare hook returned for it,
/// which the shared state that loaded the kernel holds: a state built again (the engine
/// loaded anew, possibly from a rebuilt catalog whose helpers have other kernel ids) files
/// its helpers afresh, and the entries of a released state stop counting instead of
/// leaving every key ambiguous. The module-cache resets leave the registry alone: they keep
/// the shared states, whose matchers still need their helpers.
template <typename Key>
class HelperRegistry
{
public:
    void add(Key key,
             const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel,
             const std::shared_ptr<const void>& owner)
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        auto& entries = _helpers[std::move(key)];
        entries.erase(std::remove_if(entries.begin(),
                                     entries.end(),
                                     [](const Entry& entry) { return entry.owner.expired(); }),
                      entries.end());
        for(auto& entry : entries)
        {
            if(entry.kernel.kernelId == kernel.kernelId)
            {
                entry = Entry{stripped(kernel), owner};
                return;
            }
        }
        entries.push_back(Entry{stripped(kernel), owner});
    }

    std::optional<hipdnn_plugin_sdk::ingestor::KernelDefinition> find(const Key& key) const
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        const auto it = _helpers.find(key);
        if(it == _helpers.end())
        {
            return std::nullopt;
        }
        const hipdnn_plugin_sdk::ingestor::KernelDefinition* found = nullptr;
        for(const auto& entry : it->second)
        {
            if(entry.owner.expired())
            {
                continue;
            }
            if(found != nullptr)
            {
                return std::nullopt;
            }
            found = &entry.kernel;
        }
        return found == nullptr
                   ? std::nullopt
                   : std::optional<hipdnn_plugin_sdk::ingestor::KernelDefinition>(*found);
    }

private:
    struct Entry
    {
        hipdnn_plugin_sdk::ingestor::KernelDefinition kernel;
        std::weak_ptr<const void> owner;
    };

    static hipdnn_plugin_sdk::ingestor::KernelDefinition
        stripped(const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel)
    {
        auto copy = kernel;
        copy.prepared = nullptr;
        copy.preparedBy = nullptr;
        return copy;
    }

    mutable std::mutex _mutex;
    std::map<Key, std::vector<Entry>> _helpers;
};

/// One argument of a kernel signature: its recorded name and whether it is a pointer
/// (else a by_value i32).
struct ArgumentSpec
{
    std::string_view name;
    bool pointer;
};

/// The ABI buildIngestorKernelCode verifies the loaded symbol against, laid out as the
/// kernarg segment is: each argument at the next offset aligned to its own size (so a
/// pointer after an odd number of i32 sits after a 4-byte pad). NAMES ARE LOAD-BEARING:
/// every problem argument is a by_value i32, so kind and size alone cannot tell p_Hi from
/// p_Wi, and requireSignatureMatch compares the names hkp_pack recorded.
inline std::vector<hipdnn_plugin_sdk::ingestor::KernelArgument>
    kernelSignature(const std::vector<ArgumentSpec>& arguments)
{
    std::vector<hipdnn_plugin_sdk::ingestor::KernelArgument> signature;
    signature.reserve(arguments.size());
    uint32_t offset = 0;
    for(const auto& argument : arguments)
    {
        const uint32_t size = argument.pointer ? sizeof(void*) : sizeof(int32_t);
        offset = (offset + size - 1) / size * size;
        signature.push_back({argument.pointer ? "global_buffer" : "by_value",
                             size,
                             offset,
                             std::string(argument.name)});
        offset += size;
    }
    return signature;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv_aot
