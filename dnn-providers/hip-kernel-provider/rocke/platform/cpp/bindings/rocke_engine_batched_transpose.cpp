// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * bindings/rocke_engine_batched_transpose.cpp -- pybind11 binding of the
 * batched 2D transpose twin (instances/common/batched_transpose.cpp). Mirrors
 * rocke/instances/common/batched_transpose.py and is routed to by
 * rocke/instances/common/batched_transpose_bridge.py.
 *
 * register_batched_transpose(m) adds
 *   batched_transpose_{lower_llvm,serialize_ir,verify}(spec: dict, arch: str)
 *
 * The spec dict carries BatchedTranspose2DSpec's fields by name (tile_m,
 * tile_n, vec, dtype, lds_pad, name); an absent field keeps the Python default
 * and an unknown key is a TypeError. The checks run in the Python's order and
 * raise its exception types with its text:
 *
 *   is_valid_spec(spec, arch)       ValueError "invalid batched_transpose2d
 *                                   spec: <reason>"; a vec of 0 is the Python's
 *                                   ZeroDivisionError, unwrapped
 *   the build                       ValueError (the builder's refusal)
 *
 * The validity gate reports into a caller-owned buffer, so the whole reason
 * arrives: the unknown-arch reason is longer than the builder's
 * ROCKE_ERR_MSG_CAP error record, which would cut it. A reason that quotes the
 * dtype or the arch is rebuilt with Python's repr (transpose_binding_glue.hpp).
 *
 * Argument types, per field (the reasoning is in the bridge test's docstring):
 *   tile_m, tile_n, vec, lds_pad  an int that is not a bool and fits a C int
 *                                 (Python's duck typing also builds a bool or
 *                                 an integral float, and an int beyond 32
 *                                 bits); anything else is a TypeError;
 *   dtype                         a str; one a C string cannot carry (a NUL)
 *                                 equals no dtype name, so it is the Python's
 *                                 ValueError;
 *   name                          a str or None (None leaves the prefix out, as
 *                                 in Python); one a C string cannot carry (a
 *                                 NUL) is a TypeError.
 * A str subclass or an int subclass is read by value, as Python reads it.
 */
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

#include "builder_lifetime.hpp"
#include "family_glue.hpp"
#include "llvm_flavor.hpp"
#include "transpose_binding_glue.hpp"

extern "C" {
#include "rocke/instance_batched_transpose.h"
#include "rocke/ir.h"
#include "rocke/ir_serialize.h"
#include "rocke/lower_llvm.h"
#include "rocke/verify.h"
}

namespace py = pybind11;
using namespace rocke_transpose_bind;

namespace
{

/* The struct of one spec dict; it owns the strings the struct points at. */
struct Spec
{
    rocke_batched_transpose2d_spec_t spec = rocke_batched_transpose2d_spec_default();
    std::string dtype;
    std::string name;
    py::object dtype_object; // the dtype as given, for the refusal text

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
        if(auto v = get("tile_m"))
            spec.tile_m = read_int("tile_m", v);
        if(auto v = get("tile_n"))
            spec.tile_n = read_int("tile_n", v);
        if(auto v = get("vec"))
            spec.vec = read_int("vec", v);
        if(auto v = get("dtype"))
        {
            dtype_object = v;
            // A dtype a C string cannot carry equals no dtype name: "?" stands in.
            if(!read_str("dtype", v, "a str", dtype))
                dtype = "?";
            spec.dtype = dtype.c_str();
        }
        else
        {
            dtype_object = py::str(spec.dtype);
        }
        if(auto v = get("lds_pad"))
            spec.lds_pad = read_int("lds_pad", v);
        if(auto v = get("name"))
        {
            if(v.is_none())
                spec.name = nullptr;
            else
            {
                if(!read_str("name", v, "a str or None", name))
                    throw py::type_error("name must be a str without an embedded NUL "
                                         "that has a UTF-8 form");
                spec.name = name.c_str();
            }
        }
        if(recognized != d.size())
            throw py::type_error("unexpected field in BatchedTranspose2DSpec");
    }
};

/* Build the kernel the way the Python builder does (the validity gate, then the
 * build, each refusing with the Python's type and text) and hand it to
 * `consume`. */
template <typename Consume>
auto with_kernel(const py::dict& d, const py::object& arch_arg, const char* fn, Consume consume)
{
    const ArchArg arch(arch_arg);
    Spec s(d);
    std::string reason(1024 + arch.text.size() + s.dtype.size(), '\0');
    if(!rocke_batched_transpose2d_is_valid_spec(
           &s.spec, arch.text.c_str(), &reason[0], reason.size()))
    {
        reason.resize(std::strlen(reason.c_str()));
        if(reason == zero_division_text())
            raise(PyExc_ZeroDivisionError, reason);
        throw py::value_error("invalid batched_transpose2d spec: "
                              + exact_reason(reason, s.dtype_object, arch));
    }
    /* The staging buffer of a pad this negative is empty or negative: Python
     * builds the kernel and its lowerer emits a zero or negative LDS pool
     * (`global [-128 x i8]`), which the C++ lowerer does not (it drops the pool,
     * or wraps a size past 32 bits). A kernel nobody can launch; refused, not
     * lowered differently. */
    const long long lds_bytes
        = (long long)s.spec.tile_m * ((long long)s.spec.tile_n + s.spec.lds_pad) * 2;
    if(lds_bytes <= 0)
    {
        raise(PyExc_NotImplementedError,
              "the C++ engine does not lower a batched_transpose2d spec whose LDS staging "
              "size is not positive (lds_pad="
                  + std::to_string(s.spec.lds_pad) + " gives " + std::to_string(lds_bytes)
                  + " bytes); use the python backend");
    }
    rocke_ir_builder_t b;
    std::memset(&b, 0, sizeof(b));
    rocke_kernel_def_t* k = rocke_build_batched_transpose2d_new(&b, &s.spec, arch.text.c_str());
    auto guard = rocke_bindings::own_builder(&b, rocke_ir_builder_free);
    if(!k || !rocke_ir_builder_ok(&b))
    {
        const char* err = rocke_ir_builder_error(&b);
        if(rocke_ir_builder_status(&b) == ROCKE_ERR_OOM)
            throw std::bad_alloc();
        if(rocke_ir_builder_status(&b) == ROCKE_ERR_VALUE)
            throw py::value_error(err ? err : "invalid spec");
        throw std::runtime_error(std::string(fn) + " build failed: " + (err ? err : "unknown"));
    }
    return consume(k, arch.text.c_str());
}

std::string lower_llvm(const py::dict& d, const py::object& arch)
{
    const char* fn = "rocke_engine.batched_transpose_lower_llvm";
    return with_kernel(d, arch, fn, [&](rocke_kernel_def_t* k, const char* arch_c) {
        char* ll = nullptr;
        char err[ROCKE_ERR_MSG_CAP] = {};
        const auto status = rocke_lower_kernel_to_llvm_ex(
            k, resolve_python_llvm_flavor(), arch_c, &ll, err, sizeof(err));
        return rocke_bind::take_lowered(status, ll, err, fn);
    });
}

std::string serialize_ir(const py::dict& d, const py::object& arch)
{
    const char* fn = "rocke_engine.batched_transpose_serialize_ir";
    return with_kernel(d, arch, fn, [&](rocke_kernel_def_t* k, const char*) {
        return rocke_bind::serialize_kernel(k, fn);
    });
}

std::vector<std::string> verify(const py::dict& d, const py::object& arch)
{
    return with_kernel(
        d, arch, "rocke_engine.batched_transpose_verify", [&](rocke_kernel_def_t* k, const char*) {
            return rocke_bind::verify_kernel(k);
        });
}

} // namespace

void register_batched_transpose(py::module_& m)
{
    m.def("batched_transpose_lower_llvm", &lower_llvm, py::arg("spec"), py::arg("arch"));
    m.def("batched_transpose_serialize_ir", &serialize_ir, py::arg("spec"), py::arg("arch"));
    m.def("batched_transpose_verify", &verify, py::arg("spec"), py::arg("arch"));
}
