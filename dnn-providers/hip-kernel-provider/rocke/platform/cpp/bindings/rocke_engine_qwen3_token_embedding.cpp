// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * bindings/rocke_engine_qwen3_token_embedding.cpp -- pybind11 binding of the
 * gfx1250 token-embedding gather twin (instances/gfx1250/qwen3_token_embedding.cpp).
 * Mirrors rocke/instances/gfx1250/qwen3_token_embedding.py and is routed to by
 * rocke/instances/gfx1250/qwen3_token_embedding_bridge.py.
 *
 * register_qwen3_token_embedding(m) adds
 *   qwen3_token_embedding_{lower_llvm,serialize_ir,verify}(spec: dict, arch: str)
 *
 * The spec dict carries Qwen3TokenEmbeddingSpec's fields by name
 * (hidden, dtype, vec, block_size, name); an absent field keeps the Python
 * default and an unknown key is a TypeError. The checks run in the Python's
 * order and raise its exception types with its text:
 *
 *   Qwen3TokenEmbeddingSpec(...)  __post_init__   ValueError (spec_validate)
 *   build_...: _require_supported NotImplementedError (arch_supported)
 *   build_...: the build          ValueError (the builder's refusal)
 *
 * The first two report into a caller-owned buffer, so the whole text arrives:
 * the unknown-arch reason is longer than the builder's ROCKE_ERR_MSG_CAP error
 * record, which would cut it.
 *
 * Argument types. A field the C struct cannot hold is a TypeError, never a
 * quiet conversion:
 *   hidden, vec, block_size   an int that is not a bool and fits a C int
 *                             (Python's duck typing also builds a bool or an
 *                             integral float, and an int beyond 32 bits);
 *   dtype                     a str; one holding a NUL can equal none of the
 *                             dtype names, so it is the Python's ValueError;
 *   name                      a str or None (None leaves the prefix out, as
 *                             in Python); one holding a NUL is a ValueError
 *                             (a C string cannot carry it, so the twin would
 *                             build another name than Python does).
 * A str subclass or an int subclass is read by value, as Python reads it.
 */
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "builder_lifetime.hpp"
#include "family_glue.hpp"
#include "llvm_flavor.hpp"

extern "C" {
#include "rocke/instance_qwen3_token_embedding.h"
#include "rocke/ir.h"
#include "rocke/ir_serialize.h"
#include "rocke/lower_llvm.h"
#include "rocke/verify.h"
}

namespace py = pybind11;

namespace
{

constexpr const char* kDtypeRefusal = "dtype must be fp16/bf16";

/* A C int from a Python int that is not a bool (a subclass is read by value). */
int read_int(const char* key, py::handle v)
{
    const std::string expected = std::string(key) + " must be an int that fits a 32-bit C int";
    if(!PyLong_Check(v.ptr()) || PyBool_Check(v.ptr()))
        throw py::type_error(expected);
    int overflow = 0;
    const long long n = PyLong_AsLongLongAndOverflow(v.ptr(), &overflow);
    if(n == -1 && PyErr_Occurred())
        throw py::error_already_set();
    if(overflow != 0 || n < INT32_MIN || n > INT32_MAX)
        throw py::type_error(expected);
    return static_cast<int>(n);
}

/* The UTF-8 bytes of a str (a subclass is read by value). */
std::string read_str(const char* key, py::handle v, const char* expected)
{
    if(!PyUnicode_Check(v.ptr()))
        throw py::type_error(std::string(key) + " must be " + expected);
    Py_ssize_t n = 0;
    const char* p = PyUnicode_AsUTF8AndSize(v.ptr(), &n);
    if(!p)
        throw py::error_already_set();
    return std::string(p, static_cast<size_t>(n));
}

/* The struct of one spec dict; it owns the strings the struct points at. */
struct Spec
{
    rocke_qwen3_token_embedding_spec_t spec = rocke_qwen3_token_embedding_spec_default();
    std::string dtype;
    std::string name;

    explicit Spec(const py::dict& d)
    {
        size_t recognized = 0;
        auto get = [&](const char* key) -> py::object {
            PyObject* v = PyDict_GetItemWithError(d.ptr(), py::str(key).ptr());
            if(!v && PyErr_Occurred())
                throw py::error_already_set();
            if(v)
                ++recognized;
            return py::reinterpret_borrow<py::object>(v);
        };
        if(auto v = get("hidden"))
            spec.hidden = read_int("hidden", v);
        if(auto v = get("dtype"))
        {
            dtype = read_str("dtype", v, "a str");
            if(dtype.find('\0') != std::string::npos)
                throw py::value_error(kDtypeRefusal);
            spec.dtype = dtype.c_str();
        }
        if(auto v = get("vec"))
            spec.vec = read_int("vec", v);
        if(auto v = get("block_size"))
            spec.block_size = read_int("block_size", v);
        if(auto v = get("name"))
        {
            if(v.is_none())
                spec.name = nullptr;
            else
            {
                name = read_str("name", v, "a str or None");
                if(name.find('\0') != std::string::npos)
                    throw py::value_error("name contains an embedded NUL");
                spec.name = name.c_str();
            }
        }
        if(recognized != d.size())
            throw py::type_error("unexpected field in Qwen3TokenEmbeddingSpec");
    }
};

/* Build the kernel the way the Python builder does (spec, arch, build, each
 * refusing with the Python's type and text) and hand it to `consume`. */
template <typename Consume>
auto with_kernel(const py::dict& d, const std::string& arch, const char* fn, Consume consume)
{
    if(arch.find('\0') != std::string::npos)
        throw py::value_error("arch contains an embedded NUL");
    Spec s(d);
    char reason[1024];
    reason[0] = '\0';
    if(!rocke_qwen3_token_embedding_spec_validate(&s.spec, reason, sizeof reason))
        throw py::value_error(reason);
    /* The unknown-arch reason embeds the arch string twice repr-escaped (at
     * most 5x its length: a control byte is \xNN in repr(arch) and its
     * backslash doubles again in the message's repr): the buffer is sized from
     * it. */
    std::vector<char> arch_reason(arch.size() * 8 + 8192, '\0');
    if(!rocke_qwen3_token_embedding_arch_supported(
           arch.c_str(), arch_reason.data(), arch_reason.size()))
        rocke_bind::refuse_not_implemented(arch_reason.data());
    rocke_ir_builder_t b;
    rocke_kernel_def_t* k = rocke_build_qwen3_token_embedding_new(&b, &s.spec, arch.c_str());
    auto guard = rocke_bindings::own_builder(&b, rocke_ir_builder_free);
    if(!k || !rocke_ir_builder_ok(&b))
    {
        const char* err = rocke_ir_builder_error(&b);
        if(rocke_ir_builder_status(&b) == ROCKE_ERR_VALUE)
            throw py::value_error(err ? err : "invalid spec");
        throw std::runtime_error(std::string(fn) + " build failed: " + (err ? err : "unknown"));
    }
    return consume(k);
}

std::string lower_llvm(const py::dict& d, const std::string& arch)
{
    const char* fn = "rocke_engine.qwen3_token_embedding_lower_llvm";
    return with_kernel(d, arch, fn, [&](rocke_kernel_def_t* k) {
        char* ll = nullptr;
        char err[ROCKE_ERR_MSG_CAP] = {};
        const auto status = rocke_lower_kernel_to_llvm_ex(
            k, resolve_python_llvm_flavor(), arch.c_str(), &ll, err, sizeof(err));
        return rocke_bind::take_lowered(status, ll, err, fn);
    });
}

std::string serialize_ir(const py::dict& d, const std::string& arch)
{
    const char* fn = "rocke_engine.qwen3_token_embedding_serialize_ir";
    return with_kernel(
        d, arch, fn, [&](rocke_kernel_def_t* k) { return rocke_bind::serialize_kernel(k, fn); });
}

std::vector<std::string> verify(const py::dict& d, const std::string& arch)
{
    return with_kernel(
        d, arch, "rocke_engine.qwen3_token_embedding_verify", rocke_bind::verify_kernel);
}

} // namespace

void register_qwen3_token_embedding(py::module_& m)
{
    m.def("qwen3_token_embedding_lower_llvm", &lower_llvm, py::arg("spec"), py::arg("arch"));
    m.def("qwen3_token_embedding_serialize_ir", &serialize_ir, py::arg("spec"), py::arg("arch"));
    m.def("qwen3_token_embedding_verify", &verify, py::arg("spec"), py::arg("arch"));
}
