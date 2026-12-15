// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <hip/hip_runtime_api.h>
#include <optional>
#include <string>

#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>

#include "engines/kernel_ingestor_engine/descriptors/HipGfx1250Sdpa/kernels/FlydslSdpaBwdPitchCopyContract.hpp"

namespace hip_kernel_provider::kernel_ingestor_engine
{
// Width and pitch are measured in halfwords, including for FP32 data.
hipError_t resolveBwdPitchCopy(int width);
hipError_t
    launchBwdPitchCopy(int width, hipStream_t stream, const BwdPitchCopyArgs& args, bool pack);
const char* bwdPitchCopySymbol(int width, bool pack);
int bwdPitchCopyPaddedWidth(int width);
std::optional<hipdnn_plugin_sdk::ingestor::KernelDefinition>
    bwdPitchCopyKernelDefinition(int width, bool pack, const std::string& arch);
} // namespace hip_kernel_provider::kernel_ingestor_engine
