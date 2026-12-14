// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/ingestor/IKernelDispatchHandler.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_plugin_sdk/ingestor/SymbolScope.hpp>

#include "core/Handle.hpp"
#include "engines/gfx1250_sdpa_engine/AlgorithmEngine.hpp"
#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"

/**
 * @file HipGfx1250SdpaNative.cpp
 * @brief `hipkernel:HipGfx1250Sdpa`: helper-only pack that carries the six pure-HIP gfx1250 SDPA
 *        modules through `HkpPackaging.cmake` into `hip_kernel_provider_<arch>.kpack`.
 *
 * The modules are launched by `gfx1250_sdpa_engine` (`Gfx1250SdpaLaunchers.cpp`) and
 * `FlydslSdpaBwdSplitNative.cpp` (for pitch repack). Like `FlydslSdpaHeadPadNative.cpp`, this
 * pack declines every graph and every kernel so it never advertises applicability on its own.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{
namespace
{

using namespace hipdnn_plugin_sdk::ingestor;

constexpr std::string_view GRAPH_MATCHER_SYMBOL = "hipkernel.hip_gfx1250_sdpa.graph_match";
constexpr std::string_view KERNEL_MATCHER_SYMBOL = "hipkernel.hip_gfx1250_sdpa.kernel_match";
constexpr std::string_view SCORE_SYMBOL = "hipkernel.hip_gfx1250_sdpa.score";
constexpr std::string_view DISPATCH_SYMBOL = "hipkernel.hip_gfx1250_sdpa.dispatch";

constexpr std::string_view SERVES_NO_GRAPH
    = "hip_gfx1250_sdpa serves no graph directly: its modules are launched by "
      "gfx1250_sdpa_engine and FlydslSdpaBwdSplitNative";

std::optional<BoundTokens> hipGfx1250SdpaGraphMatches(const MatchContext& /*context*/)
{
    return std::nullopt;
}

bool hipGfx1250SdpaKernelMatches(const MatchContext& /*context*/,
                                 const BoundTokens& /*bound*/,
                                 const KernelDefinition& /*kernel*/)
{
    return false;
}

double hipGfx1250SdpaScore(const MatchContext& /*context*/,
                           const BoundTokens& /*bound*/,
                           const KernelDefinition& /*kernel*/)
{
    return 0.0;
}

class HipGfx1250SdpaDispatchHandler : public IKernelDispatchHandler<Handle>
{
public:
    size_t workspaceBytes(const MatchContext& /*context*/,
                          const BoundTokens& /*bound*/,
                          const KernelDefinition& /*kernel*/) const override
    {
        return 0;
    }

    std::unique_ptr<PreparedDispatch> prepare(const MatchContext& /*context*/,
                                              const BoundTokens& /*bound*/,
                                              const KernelDefinition& /*kernel*/) const override
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                                                       std::string(SERVES_NO_GRAPH));
    }

    void launch(const Handle& /*handle*/,
                const PreparedDispatch& /*prepared*/,
                const hipdnnPluginDeviceBuffer_t* /*deviceBuffers*/,
                uint32_t /*numDeviceBuffers*/,
                void* /*workspace*/) const override
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                                                       std::string(SERVES_NO_GRAPH));
    }
};

const HipGfx1250SdpaDispatchHandler& hipGfx1250SdpaDispatchHandler()
{
    static const HipGfx1250SdpaDispatchHandler s_dispatchHandler;
    return s_dispatchHandler;
}

} // namespace

void resetHipGfx1250SdpaModuleCache()
{
    gfx1250_sdpa_engine::resetKpackModuleCache();
}

void registerHipGfx1250SdpaSymbols(SymbolScope<Handle>& scope)
{
    scope.add(std::string(GRAPH_MATCHER_SYMBOL), &hipGfx1250SdpaGraphMatches);
    scope.add(std::string(KERNEL_MATCHER_SYMBOL), &hipGfx1250SdpaKernelMatches);
    scope.add(std::string(SCORE_SYMBOL), &hipGfx1250SdpaScore);
    scope.add(std::string(DISPATCH_SYMBOL), &hipGfx1250SdpaDispatchHandler());
}

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
