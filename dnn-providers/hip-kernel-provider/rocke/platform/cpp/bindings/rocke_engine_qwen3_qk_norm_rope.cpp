// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * bindings/rocke_engine_qwen3_qk_norm_rope.cpp -- pybind11 binding of the
 * gfx1250 fused QK-norm + RoPE twin (instances/gfx1250/qwen3_qk_norm_rope.cpp).
 * Mirrors rocke/instances/gfx1250/qwen3_qk_norm_rope.py and is routed to by
 * rocke/instances/gfx1250/qwen3_qk_norm_rope_bridge.py.
 *
 * register_qwen3_qk_norm_rope(m) adds
 *   qwen3_qk_norm_rope_{lower_llvm,serialize_ir,verify}(spec: dict, arch: str)
 *
 * The spec dict carries Qwen3QkNormRopeSpec's fields by name (num_heads,
 * head_dim, dtype, eps, rope_layout, block_size, name). num_heads has no
 * Python default and is required (a missing one is a TypeError, as the
 * dataclass constructor's); an absent other field keeps the Python default and
 * an unknown key is a TypeError. The checks run in the Python's order and
 * raise its exception types with its text:
 *
 *   Qwen3QkNormRopeSpec(...)      __post_init__   ValueError (spec_validate)
 *   build_...: _require_supported NotImplementedError (arch_supported)
 *   build_...: the build          ValueError (the builder's refusal)
 *
 * The first two report into a caller-owned buffer, so the whole text arrives:
 * the unknown-arch reason is longer than the builder's ROCKE_ERR_MSG_CAP error
 * record, which would cut it.
 *
 * Argument types. A field the C struct cannot hold is a TypeError, never a
 * quiet conversion:
 *   num_heads, head_dim,      an int that is not a bool and fits a C int
 *   block_size                (Python's duck typing also builds a bool, an
 *                             integral float or an int beyond 32 bits);
 *   eps                       a float or an int (a bool is an int; the
 *                             constant is read as the double Python reads).
 *                             A value that does not fit a binary32 builds
 *                             and serializes, and raises Python's
 *                             OverflowError (its text) when lowered; an int
 *                             beyond a double raises it at the build;
 *   dtype, rope_layout        a str; one holding a NUL can equal none of the
 *                             accepted names, so it is the Python's
 *                             ValueError;
 *   name                      a str or None (None leaves the prefix out, as
 *                             in Python); one holding a NUL is a TypeError (a
 *                             C string cannot carry it, so the twin would
 *                             build another name than Python does).
 * A str subclass, an int subclass or a float subclass is read by value, as
 * Python reads it.
 */
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "builder_lifetime.hpp"
#include "family_glue.hpp"
#include "llvm_flavor.hpp"

extern "C" {
#include "rocke/instance_qwen3_qk_norm_rope.h"
#include "rocke/ir.h"
#include "rocke/ir_serialize.h"
#include "rocke/lower_llvm.h"
#include "rocke/verify.h"
}

namespace py = pybind11;

namespace
{

constexpr const char* kDtypeRefusal = "dtype must be fp16/bf16";
constexpr const char* kLayoutRefusal = "rope_layout must be 'half' or 'interleaved'";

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

/* The double of a float or int eps (a subclass is read by value). A value
 * Python's const_f32 cannot pack as a binary32 (it rounds to infinity) builds
 * and serializes in Python and fails when the kernel is lowered; `overflows`
 * records it so lower_llvm can refuse the same way. An int beyond a double is
 * Python's OverflowError at the build. */
double read_eps(py::handle v, bool& overflows)
{
    if(!PyFloat_Check(v.ptr()) && !PyLong_Check(v.ptr()))
        throw py::type_error("eps must be a float or an int");
    const double x = PyFloat_AsDouble(v.ptr());
    if(x == -1.0 && PyErr_Occurred())
        throw py::error_already_set();
    overflows = std::isinf(static_cast<float>(x)) && !std::isinf(x);
    return x;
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
    rocke_qwen3_qk_norm_rope_spec_t spec = rocke_qwen3_qk_norm_rope_spec_default();
    std::string dtype;
    std::string rope_layout;
    std::string name;
    bool eps_overflows = false;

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
        auto num_heads = get("num_heads");
        if(!num_heads)
            throw py::type_error("missing required field num_heads of Qwen3QkNormRopeSpec");
        spec.num_heads = read_int("num_heads", num_heads);
        if(auto v = get("head_dim"))
            spec.head_dim = read_int("head_dim", v);
        if(auto v = get("dtype"))
        {
            dtype = read_str("dtype", v, "a str");
            if(dtype.find('\0') != std::string::npos)
                throw py::value_error(kDtypeRefusal);
            spec.dtype = dtype.c_str();
        }
        if(auto v = get("eps"))
            spec.eps = read_eps(v, eps_overflows);
        if(auto v = get("rope_layout"))
        {
            rope_layout = read_str("rope_layout", v, "a str");
            if(rope_layout.find('\0') != std::string::npos)
                throw py::value_error(kLayoutRefusal);
            spec.rope_layout = rope_layout.c_str();
        }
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
                    throw py::type_error("name must not contain a NUL");
                spec.name = name.c_str();
            }
        }
        if(recognized != d.size())
            throw py::type_error("unexpected field in Qwen3QkNormRopeSpec");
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
    if(!rocke_qwen3_qk_norm_rope_spec_validate(&s.spec, reason, sizeof reason))
        throw py::value_error(reason);
    if(!rocke_qwen3_qk_norm_rope_arch_supported(arch.c_str(), reason, sizeof reason))
        rocke_bind::refuse_not_implemented(reason);
    rocke_ir_builder_t b;
    rocke_kernel_def_t* k = rocke_build_qwen3_qk_norm_rope_new(&b, &s.spec, arch.c_str());
    auto guard = rocke_bindings::own_builder(&b, rocke_ir_builder_free);
    if(!k || !rocke_ir_builder_ok(&b))
    {
        const char* err = rocke_ir_builder_error(&b);
        if(rocke_ir_builder_status(&b) == ROCKE_ERR_VALUE)
            throw py::value_error(err ? err : "invalid spec");
        throw std::runtime_error(std::string(fn) + " build failed: " + (err ? err : "unknown"));
    }
    return consume(k, s);
}

std::string lower_llvm(const py::dict& d, const std::string& arch)
{
    const char* fn = "rocke_engine.qwen3_qk_norm_rope_lower_llvm";
    return with_kernel(d, arch, fn, [&](rocke_kernel_def_t* k, const Spec& s) {
        if(s.eps_overflows)
        {
            /* Python lowers the f32 constant with struct.pack("f", eps). */
            PyErr_SetString(PyExc_OverflowError, "float too large to pack with f format");
            throw py::error_already_set();
        }
        char* ll = nullptr;
        char err[ROCKE_ERR_MSG_CAP] = {};
        const auto status = rocke_lower_kernel_to_llvm_ex(
            k, resolve_python_llvm_flavor(), arch.c_str(), &ll, err, sizeof(err));
        return rocke_bind::take_lowered(status, ll, err, fn);
    });
}

std::string serialize_ir(const py::dict& d, const std::string& arch)
{
    const char* fn = "rocke_engine.qwen3_qk_norm_rope_serialize_ir";
    return with_kernel(d, arch, fn, [&](rocke_kernel_def_t* k, const Spec&) {
        return rocke_bind::serialize_kernel(k, fn);
    });
}

std::vector<std::string> verify(const py::dict& d, const std::string& arch)
{
    return with_kernel(
        d, arch, "rocke_engine.qwen3_qk_norm_rope_verify", [](rocke_kernel_def_t* k, const Spec&) {
            return rocke_bind::verify_kernel(k);
        });
}

} // namespace

void register_qwen3_qk_norm_rope(py::module_& m)
{
    m.def("qwen3_qk_norm_rope_lower_llvm", &lower_llvm, py::arg("spec"), py::arg("arch"));
    m.def("qwen3_qk_norm_rope_serialize_ir", &serialize_ir, py::arg("spec"), py::arg("arch"));
    m.def("qwen3_qk_norm_rope_verify", &verify, py::arg("spec"), py::arg("arch"));
}
