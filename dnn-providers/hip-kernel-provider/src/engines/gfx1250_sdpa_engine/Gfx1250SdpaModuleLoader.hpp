// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <filesystem>
#include <mutex>
#include <string>
#include <unordered_map>

#include <hip/hip_runtime_api.h>
#include <hipdnn_plugin_sdk/ArchMatch.hpp>

#include "device/ScopedDevice.hpp"
#include "engines/asm_sdpa_engine/asm/PluginModuleDir.hpp"
namespace hip_kernel_provider::gfx1250_sdpa_engine
{

class HsacoModuleCache
{
public:
    static HsacoModuleCache& instance()
    {
        static HsacoModuleCache s_instance;
        return s_instance;
    }

    hipError_t getFunction(const char* hsacoName, const char* symbolName, hipFunction_t* out)
    {
        if(out == nullptr || hsacoName == nullptr || symbolName == nullptr)
        {
            return hipErrorInvalidValue;
        }
        int ordinal = -1;
        hipError_t status = hipGetDevice(&ordinal);
        if(status != hipSuccess || ordinal < 0)
        {
            return status != hipSuccess ? status : hipErrorInvalidDevice;
        }

        const std::string fnKey = std::to_string(ordinal) + ":" + hsacoName + ":" + symbolName;
        {
            const std::lock_guard<std::mutex> lock(_mutex);
            if(const auto it = _functions.find(fnKey); it != _functions.end())
            {
                *out = it->second;
                return hipSuccess;
            }
        }

        hipModule_t module = nullptr;
        status = loadModule(ordinal, hsacoName, &module);
        if(status != hipSuccess)
        {
            return status;
        }

        hipFunction_t func = nullptr;
        status = hipModuleGetFunction(&func, module, symbolName);
        if(status != hipSuccess)
        {
            return status;
        }

        const std::lock_guard<std::mutex> lock(_mutex);
        _functions.emplace(fnKey, func);
        *out = func;
        return hipSuccess;
    }

private:
    HsacoModuleCache() = default;

    ~HsacoModuleCache()
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        for(const auto& [key, entry] : _modules)
        {
            if(entry.module != nullptr)
            {
                const device::ScopedDevice bind(entry.ordinal);
                static_cast<void>(hipModuleUnload(entry.module));
            }
        }
    }

    struct ModuleEntry
    {
        int ordinal = -1;
        hipModule_t module = nullptr;
    };

    hipError_t loadModule(int ordinal, const char* hsacoName, hipModule_t* out)
    {
        const std::string modKey = std::to_string(ordinal) + ":" + hsacoName;
        {
            const std::lock_guard<std::mutex> lock(_mutex);
            if(const auto it = _modules.find(modKey); it != _modules.end())
            {
                *out = it->second.module;
                return hipSuccess;
            }
        }

        hipDeviceProp_t props{};
        hipError_t status = hipGetDeviceProperties(&props, ordinal);
        if(status != hipSuccess)
        {
            return status;
        }
        const std::string arch(hipdnn_plugin_sdk::stripArchFeatures(props.gcnArchName));
        const std::filesystem::path hsacoPath
            = asm_sdpa_engine::asm_kernels::currentPluginDirectory() / "arch_content"
              / "gfx1250_sdpa" / arch / hsacoName;

        hipModule_t module = nullptr;
        status = hipModuleLoad(&module, hsacoPath.string().c_str());
        if(status != hipSuccess)
        {
            return status;
        }

        const std::lock_guard<std::mutex> lock(_mutex);
        const auto [it, inserted] = _modules.emplace(modKey, ModuleEntry{ordinal, module});
        if(!inserted)
        {
            static_cast<void>(hipModuleUnload(module));
        }
        *out = it->second.module;
        return hipSuccess;
    }

    std::mutex _mutex;
    std::unordered_map<std::string, ModuleEntry> _modules;
    std::unordered_map<std::string, hipFunction_t> _functions;
};

} // namespace hip_kernel_provider::gfx1250_sdpa_engine
