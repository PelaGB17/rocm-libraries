// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>

#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/ingestor/IKernelDispatchHandler.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_plugin_sdk/ingestor/SymbolScope.hpp>

#include "core/Handle.hpp"
#include "device/ScopedDevice.hpp"
#include "engines/gfx1250_sdpa_engine/AlgorithmEngine.hpp"
#include "engines/gfx1250_sdpa_engine/AlgorithmPlans.hpp"
#include "engines/gfx1250_sdpa_engine/SplitKvLaunch.hpp"
#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"

/**
 * @file HipGfx1250SdpaNative.cpp
 * @brief Native ingestor hooks for `hipkernel:gfx1250_sdpa_split_kv` and
 *        `hipkernel:gfx1250_sdpa_grouped_bwd`.
 *
 * Their six pure-HIP gfx1250 SDPA modules are packed via `HkpPackaging.cmake` under
 * `descriptors/HipGfx1250Sdpa/` into `hip_kernel_provider_gfx1250.kpack` and launched through
 * `gfx1250_sdpa_engine`'s existing plan builders and `Gfx1250SdpaLaunchers.cpp`.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{
namespace
{

using namespace hipdnn_plugin_sdk::ingestor;

constexpr size_t MAX_WORKSPACE = size_t{16} * 1024 * 1024;
constexpr int64_t MAX_SPLITS = 16;

constexpr std::string_view SPLIT_KV_GRAPH_MATCH_SYMBOL
    = "hipkernel.gfx1250_sdpa_split_kv.graph_match";
constexpr std::string_view SPLIT_KV_KERNEL_MATCH_SYMBOL
    = "hipkernel.gfx1250_sdpa_split_kv.kernel_match";
constexpr std::string_view SPLIT_KV_SCORE_SYMBOL = "hipkernel.gfx1250_sdpa_split_kv.score";
constexpr std::string_view SPLIT_KV_DISPATCH_SYMBOL = "hipkernel.gfx1250_sdpa_split_kv.dispatch";

constexpr std::string_view GROUPED_BWD_GRAPH_MATCH_SYMBOL
    = "hipkernel.gfx1250_sdpa_grouped_bwd.graph_match";
constexpr std::string_view GROUPED_BWD_KERNEL_MATCH_SYMBOL
    = "hipkernel.gfx1250_sdpa_grouped_bwd.kernel_match";
constexpr std::string_view GROUPED_BWD_SCORE_SYMBOL = "hipkernel.gfx1250_sdpa_grouped_bwd.score";
constexpr std::string_view GROUPED_BWD_DISPATCH_SYMBOL
    = "hipkernel.gfx1250_sdpa_grouped_bwd.dispatch";

class PreparedSdpaPlan final : public PreparedDispatch
{
public:
    explicit PreparedSdpaPlan(std::unique_ptr<gfx1250_sdpa_engine::Plan> plan)
        : _plan(std::move(plan))
    {
    }

    const gfx1250_sdpa_engine::Plan& plan() const
    {
        return *_plan;
    }

private:
    std::unique_ptr<gfx1250_sdpa_engine::Plan> _plan;
};

struct ForwardCandidateKey
{
    gfx1250_sdpa_engine::ForwardModule module;
    int splits;
};

std::optional<ForwardCandidateKey> parseForwardCandidate(const KernelDefinition& kernel)
{
    const auto moduleVal = kernel.tryGetMetadata("module");
    const auto splitsVal = kernel.tryGetMetadata("splits");
    if(!moduleVal.has_value() || !splitsVal.has_value())
    {
        return std::nullopt;
    }
    const auto* moduleName = std::get_if<std::string>(&*moduleVal);
    const auto* splits = std::get_if<int64_t>(&*splitsVal);
    if(moduleName == nullptr || splits == nullptr || *splits < 1 || *splits > MAX_SPLITS)
    {
        return std::nullopt;
    }
    if(*moduleName == "Gfx1250SplitKv")
    {
        return ForwardCandidateKey{gfx1250_sdpa_engine::ForwardModule::SPLIT_KV,
                                   static_cast<int>(*splits)};
    }
    if(*moduleName == "Gfx1250Fp32Prefix" && (*splits == 1 || *splits == 2))
    {
        return ForwardCandidateKey{gfx1250_sdpa_engine::ForwardModule::FP32_PREFIX,
                                   static_cast<int>(*splits)};
    }
    return std::nullopt;
}

std::optional<BoundTokens> splitKvGraphMatches(const MatchContext& context)
{
    if(!gfx1250_sdpa_engine::isHipGfx1250SdpaKpackAvailable()
       || !gfx1250_sdpa_engine::forwardWorkspace(context, MAX_WORKSPACE).has_value())
    {
        return std::nullopt;
    }
    return BoundTokens{};
}

bool splitKvKernelMatches(const MatchContext& context,
                          const BoundTokens& /*bound*/,
                          const KernelDefinition& kernel)
{
    const auto key = parseForwardCandidate(kernel);
    if(!key.has_value())
    {
        return false;
    }
    return gfx1250_sdpa_engine::forwardWorkspaceForCandidate(
               context, key->module, key->splits, MAX_WORKSPACE)
        .has_value();
}

double splitKvScore(const MatchContext& /*context*/,
                    const BoundTokens& /*bound*/,
                    const KernelDefinition& kernel)
{
    const auto key = parseForwardCandidate(kernel);
    return key.has_value() ? static_cast<double>(key->splits) : 0.0;
}

class SplitKvDispatchHandler final : public IKernelDispatchHandler<Handle>
{
public:
    size_t workspaceBytes(const MatchContext& context,
                          const BoundTokens& /*bound*/,
                          const KernelDefinition& kernel) const override
    {
        const auto key = parseForwardCandidate(kernel);
        if(!key.has_value())
        {
            return 0;
        }
        return gfx1250_sdpa_engine::forwardWorkspaceForCandidate(
                   context, key->module, key->splits, MAX_WORKSPACE)
            .value_or(0);
    }

    std::unique_ptr<PreparedDispatch> prepare(const MatchContext& context,
                                              const BoundTokens& /*bound*/,
                                              const KernelDefinition& kernel) const override
    {
        const auto key = parseForwardCandidate(kernel);
        if(!key.has_value())
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE,
                "gfx1250_sdpa_split_kv: unrecognized kernel candidate");
        }
        const device::ScopedDevice bind(context.deviceId);
        if(!bind.bound())
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                "gfx1250_sdpa_split_kv: cannot bind preparation device");
        }
        auto plan = gfx1250_sdpa_engine::makeForwardPlanForCandidate(
            context, key->module, key->splits, MAX_WORKSPACE);
        if(!plan)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE,
                "gfx1250_sdpa_split_kv: graph or workspace limit not admitted");
        }
        return std::make_unique<PreparedSdpaPlan>(std::move(plan));
    }

    void launch(const Handle& handle,
                const PreparedDispatch& prepared,
                const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                uint32_t numDeviceBuffers,
                void* workspace) const override
    {
        const auto& wrapped = dynamic_cast<const PreparedSdpaPlan&>(prepared);
        wrapped.plan().execute(handle, deviceBuffers, numDeviceBuffers, workspace);
    }
};

const SplitKvDispatchHandler& splitKvDispatchHandler()
{
    static const SplitKvDispatchHandler s_handler;
    return s_handler;
}

enum class BackwardCandidateKey
{
    SHORT_MHA,
    SINGLE_VISIBLE,
    FP32_BIAS_PARTIALS,
    FP32_ROW_DELTA,
    FP32_SCALAR,
};

std::optional<BackwardCandidateKey> parseBackwardCandidate(const KernelDefinition& kernel)
{
    const auto moduleVal = kernel.tryGetMetadata("module");
    const auto tierVal = kernel.tryGetMetadata("tier");
    if(!moduleVal.has_value() || !tierVal.has_value())
    {
        return std::nullopt;
    }
    const auto* moduleName = std::get_if<std::string>(&*moduleVal);
    const auto* tierName = std::get_if<std::string>(&*tierVal);
    if(moduleName == nullptr || tierName == nullptr)
    {
        return std::nullopt;
    }
    if(*moduleName == "Gfx1250ShortMhaBackward" && *tierName == "short_mha")
    {
        return BackwardCandidateKey::SHORT_MHA;
    }
    if(*moduleName == "Gfx1250SingleVisibleBackward" && *tierName == "single_visible")
    {
        return BackwardCandidateKey::SINGLE_VISIBLE;
    }
    if(*moduleName == "Gfx1250Fp32Backward")
    {
        if(*tierName == "bias_partials")
        {
            return BackwardCandidateKey::FP32_BIAS_PARTIALS;
        }
        if(*tierName == "row_delta")
        {
            return BackwardCandidateKey::FP32_ROW_DELTA;
        }
        if(*tierName == "scalar")
        {
            return BackwardCandidateKey::FP32_SCALAR;
        }
    }
    return std::nullopt;
}

std::optional<size_t> backwardCandidateWorkspace(const MatchContext& context,
                                                 BackwardCandidateKey key)
{
    switch(key)
    {
    case BackwardCandidateKey::SHORT_MHA:
    {
        const auto bytes = gfx1250_sdpa_engine::shortMhaBackwardWorkspace(context);
        return bytes.has_value() && *bytes <= MAX_WORKSPACE ? bytes : std::nullopt;
    }
    case BackwardCandidateKey::SINGLE_VISIBLE:
        return gfx1250_sdpa_engine::matchSingleVisibleBackward(context) ? std::optional<size_t>{0}
                                                                        : std::nullopt;
    case BackwardCandidateKey::FP32_BIAS_PARTIALS:
        return gfx1250_sdpa_engine::fp32BackwardWorkspaceForTier(
            context, gfx1250_sdpa_engine::Fp32BackwardTier::BIAS_PARTIALS, MAX_WORKSPACE);
    case BackwardCandidateKey::FP32_ROW_DELTA:
        return gfx1250_sdpa_engine::fp32BackwardWorkspaceForTier(
            context, gfx1250_sdpa_engine::Fp32BackwardTier::ROW_DELTA, MAX_WORKSPACE);
    case BackwardCandidateKey::FP32_SCALAR:
        return gfx1250_sdpa_engine::fp32BackwardWorkspaceForTier(
            context, gfx1250_sdpa_engine::Fp32BackwardTier::SCALAR, MAX_WORKSPACE);
    default:
        return std::nullopt;
    }
}

std::optional<BoundTokens> groupedBwdGraphMatches(const MatchContext& context)
{
    if(!gfx1250_sdpa_engine::isHipGfx1250SdpaKpackAvailable()
       || !gfx1250_sdpa_engine::previewBackward(context, MAX_WORKSPACE).has_value())
    {
        return std::nullopt;
    }
    return BoundTokens{};
}

bool groupedBwdKernelMatches(const MatchContext& context,
                             const BoundTokens& /*bound*/,
                             const KernelDefinition& kernel)
{
    const auto key = parseBackwardCandidate(kernel);
    return key.has_value() && backwardCandidateWorkspace(context, *key).has_value();
}

double groupedBwdScore(const MatchContext& /*context*/,
                       const BoundTokens& /*bound*/,
                       const KernelDefinition& kernel)
{
    const auto key = parseBackwardCandidate(kernel);
    if(!key.has_value())
    {
        return 0.0;
    }
    switch(*key)
    {
    case BackwardCandidateKey::SHORT_MHA:
        return 300.0;
    case BackwardCandidateKey::SINGLE_VISIBLE:
        return 200.0;
    case BackwardCandidateKey::FP32_BIAS_PARTIALS:
        return 120.0;
    case BackwardCandidateKey::FP32_ROW_DELTA:
        return 110.0;
    case BackwardCandidateKey::FP32_SCALAR:
        return 100.0;
    default:
        return 0.0;
    }
}

class GroupedBwdDispatchHandler final : public IKernelDispatchHandler<Handle>
{
public:
    size_t workspaceBytes(const MatchContext& context,
                          const BoundTokens& /*bound*/,
                          const KernelDefinition& kernel) const override
    {
        const auto key = parseBackwardCandidate(kernel);
        if(!key.has_value())
        {
            return 0;
        }
        return backwardCandidateWorkspace(context, *key).value_or(0);
    }

    std::unique_ptr<PreparedDispatch> prepare(const MatchContext& context,
                                              const BoundTokens& /*bound*/,
                                              const KernelDefinition& kernel) const override
    {
        const auto key = parseBackwardCandidate(kernel);
        if(!key.has_value())
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE,
                "gfx1250_sdpa_grouped_bwd: unrecognized kernel candidate");
        }
        const auto bytes = backwardCandidateWorkspace(context, *key);
        if(!bytes.has_value())
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE,
                "gfx1250_sdpa_grouped_bwd: graph or workspace limit not admitted");
        }
        const device::ScopedDevice bind(context.deviceId);
        if(!bind.bound())
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                "gfx1250_sdpa_grouped_bwd: cannot bind preparation device");
        }
        std::unique_ptr<gfx1250_sdpa_engine::Plan> plan;
        switch(*key)
        {
        case BackwardCandidateKey::SHORT_MHA:
            plan = gfx1250_sdpa_engine::makeShortMhaBackwardPlan(context, *bytes);
            break;
        case BackwardCandidateKey::SINGLE_VISIBLE:
            plan = gfx1250_sdpa_engine::makeSingleVisibleBackwardPlan(context);
            break;
        case BackwardCandidateKey::FP32_BIAS_PARTIALS:
        case BackwardCandidateKey::FP32_ROW_DELTA:
        case BackwardCandidateKey::FP32_SCALAR:
            plan = gfx1250_sdpa_engine::makeFp32FallbackPlan(context, *bytes);
            break;
        default:
            break;
        }
        if(!plan)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE,
                "gfx1250_sdpa_grouped_bwd: plan construction declined");
        }
        return std::make_unique<PreparedSdpaPlan>(std::move(plan));
    }

    void launch(const Handle& handle,
                const PreparedDispatch& prepared,
                const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                uint32_t numDeviceBuffers,
                void* workspace) const override
    {
        const auto& wrapped = dynamic_cast<const PreparedSdpaPlan&>(prepared);
        wrapped.plan().execute(handle, deviceBuffers, numDeviceBuffers, workspace);
    }
};

const GroupedBwdDispatchHandler& groupedBwdDispatchHandler()
{
    static const GroupedBwdDispatchHandler s_handler;
    return s_handler;
}

} // namespace

void registerGfx1250SdpaSplitKvSymbols(SymbolScope<Handle>& scope)
{
    scope.add(std::string(SPLIT_KV_GRAPH_MATCH_SYMBOL), &splitKvGraphMatches);
    scope.add(std::string(SPLIT_KV_KERNEL_MATCH_SYMBOL), &splitKvKernelMatches);
    scope.add(std::string(SPLIT_KV_SCORE_SYMBOL), &splitKvScore);
    scope.add(std::string(SPLIT_KV_DISPATCH_SYMBOL), &splitKvDispatchHandler());
}

void resetGfx1250SdpaSplitKvModuleCache()
{
    gfx1250_sdpa_engine::resetKpackModuleCache();
}

void registerGfx1250SdpaGroupedBwdSymbols(SymbolScope<Handle>& scope)
{
    scope.add(std::string(GROUPED_BWD_GRAPH_MATCH_SYMBOL), &groupedBwdGraphMatches);
    scope.add(std::string(GROUPED_BWD_KERNEL_MATCH_SYMBOL), &groupedBwdKernelMatches);
    scope.add(std::string(GROUPED_BWD_SCORE_SYMBOL), &groupedBwdScore);
    scope.add(std::string(GROUPED_BWD_DISPATCH_SYMBOL), &groupedBwdDispatchHandler());
}

void resetGfx1250SdpaGroupedBwdModuleCache()
{
    gfx1250_sdpa_engine::resetKpackModuleCache();
}

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
