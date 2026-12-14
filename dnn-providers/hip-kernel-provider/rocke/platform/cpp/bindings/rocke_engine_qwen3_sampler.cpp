// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * bindings/rocke_engine_qwen3_sampler.cpp -- pybind11 bindings for the gfx1250
 * greedy sampler (rocke/instances/gfx1250/qwen3_sampler.py). Bound from its own
 * translation unit (registered by register_qwen3_sampler()).
 *
 *   qwen3_greedy_sampler_lower_llvm(spec, arch)    -> str (.ll)
 *   qwen3_greedy_sampler_serialize_ir(spec, arch)  -> str (ck.dsl.ir/v1)
 *   qwen3_greedy_sampler_verify(spec, arch)        -> list[str]
 *
 * `spec` is a dict of the Qwen3GreedySamplerSpec fields (logits_dtype,
 * block_size, name).
 *
 * The argument domain is the Python's, not a stricter one: Qwen3GreedySamplerSpec
 * checks only `logits_dtype in (...)` and `block_size & (block_size - 1)`, so a
 * str subclass or an int subclass is a valid spec and a float, str or None
 * block_size raises the TypeError of the `-` / `&` operator. The spec's fields
 * are read in the order Python meets them (logits_dtype, block_size, then the
 * arch, then the name at kernel_name()) and every refusal carries the text
 * Python raises:
 *
 *   logits_dtype  str (subclasses too) naming one of f32/fp32/bf16/fp16/f16.
 *                 Anything else, an embedded NUL and a non-str included, is not
 *                 a member: ValueError "logits_dtype must be f32/bf16/fp16".
 *   block_size    an int (subclasses too) in (INT_MIN, INT_MAX] that Python's
 *                 `bs & (bs - 1)` leaves zero (0 and the powers of two, the
 *                 negative ones excepted: -8 & -9 != 0). Not an int: the
 *                 TypeError of Python's `-` / `&`. A nonzero result:
 *                 ValueError "block_size must be a power of two". A value
 *                 Python accepts but the C struct cannot hold (a bool, an int
 *                 outside the C int range, a numpy integer) is a
 *                 NotImplementedError: it is never silently narrowed.
 *   name          str or None. A falsy value is dropped by kernel_name_join,
 *                 so None, "" (and any other falsy object) is the empty name.
 *                 A truthy non-str raises join's TypeError. A str holding NUL
 *                 or a lone surrogate is a NotImplementedError (C string).
 *   arch          str. Unknown: NotImplementedError carrying
 *                 str(KeyError(...)) of ArchTarget.from_gfx, written into a
 *                 caller-owned buffer (the builder's 256-byte error record
 *                 would cut the 289-character unknown-arch text). A non-str,
 *                 a str holding NUL, or a str whose repr differs from
 *                 '<arch>' takes its refusal text from ArchTarget.from_gfx
 *                 itself.
 */
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <climits>
#include <cstring>
#include <string>
#include <vector>

#include "builder_lifetime.hpp"
#include "family_glue.hpp"
#include "llvm_flavor.hpp"

extern "C" {
#include "rocke/arch_target.h"
#include "rocke/instance_qwen3_sampler.h"
#include "rocke/ir.h"
#include "rocke/ir_serialize.h"
#include "rocke/lower_llvm.h"
#include "rocke/verify.h"
}

namespace py = pybind11;

void register_qwen3_sampler(py::module_& m);

namespace
{

using rocke_bind::refuse_not_implemented;

constexpr size_t kReasonCap = 8192;

/* The C struct plus the storage its strings point into. */
struct SamplerSpec
{
    rocke_qwen3_sampler_spec_t spec = rocke_qwen3_sampler_spec_default();
    std::string logits_dtype;
    std::string name;
};

/* The UTF-8 bytes of `v` when it is a str that a C string can carry (no NUL, no
 * lone surrogate); false otherwise. */
bool c_string_of(py::handle v, std::string& out)
{
    if(!PyUnicode_Check(v.ptr()))
        return false;
    Py_ssize_t n = 0;
    const char* p = PyUnicode_AsUTF8AndSize(v.ptr(), &n);
    if(p == nullptr)
    {
        PyErr_Clear(); /* a lone surrogate has no UTF-8 form */
        return false;
    }
    if(std::memchr(p, '\0', static_cast<size_t>(n)) != nullptr)
        return false;
    out.assign(p, static_cast<size_t>(n));
    return true;
}

/* The refusal of the C twin's validator for `spec`, as the ValueError Python's
 * __post_init__ raises. */
void validate_or_raise(const rocke_qwen3_sampler_spec_t& spec)
{
    char reason[kReasonCap];
    reason[0] = '\0';
    if(!rocke_qwen3_sampler_spec_validate(&spec, reason, sizeof reason))
        throw py::value_error(reason);
}

/* Python's `bs & (bs - 1)` on the object itself, so a non-int raises the TypeError
 * of the operator Python meets first. Returns whether the result is nonzero. */
bool power_of_two_residue(py::handle v)
{
    py::object one = py::reinterpret_steal<py::object>(PyLong_FromLong(1));
    PyObject* below = PyNumber_Subtract(v.ptr(), one.ptr());
    if(below == nullptr)
        throw py::error_already_set();
    py::object below_obj = py::reinterpret_steal<py::object>(below);
    PyObject* bits = PyNumber_And(v.ptr(), below_obj.ptr());
    if(bits == nullptr)
        throw py::error_already_set();
    py::object bits_obj = py::reinterpret_steal<py::object>(bits);
    const int truthy = PyObject_IsTrue(bits_obj.ptr());
    if(truthy < 0)
        throw py::error_already_set();
    return truthy != 0;
}

/* block_size into the C int. The C validator then judges every value that fits;
 * a value that does not fit is judged here the way Python judges it. INT_MIN is
 * outside the range handed to C: its `bs - 1` overflows a C int, where Python's
 * `bs & (bs - 1)` is nonzero (a reject). */
int read_block_size(py::handle v)
{
    if(PyLong_Check(v.ptr()) && !PyBool_Check(v.ptr()))
    {
        int overflow = 0;
        const long long x = PyLong_AsLongLongAndOverflow(v.ptr(), &overflow);
        if(x == -1 && PyErr_Occurred())
            throw py::error_already_set();
        if(overflow == 0 && x > INT_MIN && x <= INT_MAX)
            return static_cast<int>(x);
    }
    if(power_of_two_residue(v))
        return 3; /* not a power of two: the C validator words the ValueError */
    refuse_not_implemented("block_size " + py::repr(v).cast<std::string>()
                           + " is valid for the Python builder but the C++ twin holds an int "
                             "block_size in (INT_MIN, INT_MAX]");
}

SamplerSpec read_spec(const py::dict& d)
{
    for(auto item : d)
    {
        const std::string key = py::str(item.first).cast<std::string>();
        if(key != "logits_dtype" && key != "block_size" && key != "name")
            throw py::type_error("unexpected field in Qwen3GreedySamplerSpec: " + key);
    }
    SamplerSpec s;
    /* Python's __post_init__: logits_dtype first, then block_size. A dtype that
     * is not a str, holds NUL or is not a member is the dtype ValueError. */
    if(d.contains("logits_dtype"))
    {
        if(!c_string_of(d["logits_dtype"], s.logits_dtype))
            s.logits_dtype = "";
        s.spec.logits_dtype = s.logits_dtype.c_str();
    }
    rocke_qwen3_sampler_spec_t probe = s.spec;
    probe.block_size = 1;
    validate_or_raise(probe);
    if(d.contains("block_size"))
        s.spec.block_size = read_block_size(d["block_size"]);
    validate_or_raise(s.spec);
    return s;
}

/* The name is read where Python reads it: kernel_name(), after the arch check. */
void read_name(const py::dict& d, SamplerSpec& s)
{
    if(!d.contains("name"))
        return;
    py::object v = d["name"];
    if(v.is_none() || (!PyUnicode_Check(v.ptr()) && PyObject_IsTrue(v.ptr()) == 0))
    {
        s.name.clear();
    }
    else if(!PyUnicode_Check(v.ptr()))
    {
        /* "_".join(p for p in (name, ...) if p): item 0 is not a str. */
        py::list parts;
        parts.append(v);
        parts.append(py::str("x"));
        PyObject* joined = PyUnicode_Join(py::str("_").ptr(), parts.ptr());
        if(joined == nullptr)
            throw py::error_already_set();
        Py_DECREF(joined);
        refuse_not_implemented("name is not a str");
    }
    else if(!c_string_of(v, s.name))
    {
        refuse_not_implemented("name holds a NUL or a lone surrogate, which a C string cannot carry");
    }
    s.spec.name = s.name.c_str();
}

/* ArchTarget.from_gfx(arch): Python's own refusal text. */
[[noreturn]] void refuse_arch_like_python(py::handle arch)
{
    py::object from_gfx = py::module_::import("rocke.core.arch").attr("ArchTarget").attr("from_gfx");
    try
    {
        from_gfx(arch);
    }
    catch(py::error_already_set& e)
    {
        if(!e.matches(PyExc_KeyError))
            throw;
        const std::string text = py::str(e.value()).cast<std::string>();
        refuse_not_implemented(text);
    }
    throw std::runtime_error("the C++ arch table refuses an arch the Python ArchTarget accepts");
}

/* A str whose text sits in Python's repr unchanged (printable ASCII with no
 * quote or backslash: a `"` would make repr(message) switch its outer quotes),
 * so the C message `unknown gfx target '%s'` is Python's. */
bool plain_arch(const std::string& a)
{
    if(a.size() > 256)
        return false;
    for(unsigned char c : a)
    {
        if(c < 0x20 || c > 0x7e || c == '\'' || c == '"' || c == '\\')
            return false;
    }
    return true;
}

/* The arch as a C string, or the NotImplementedError build_qwen3_greedy_sampler's
 * `_require_supported` raises. */
std::string read_arch(py::handle arch)
{
    std::string a;
    if(!c_string_of(arch, a) || !plain_arch(a))
        refuse_arch_like_python(arch);
    if(rocke_arch_target_from_gfx(a.c_str()) == nullptr)
    {
        char reason[kReasonCap];
        rocke_set_unknown_arch_reason(reason, sizeof reason, a.c_str());
        refuse_not_implemented(reason);
    }
    return a;
}

template <typename Consume>
auto with_kernel(const py::dict& d, py::handle arch_obj, const char* fn, Consume consume)
{
    SamplerSpec s = read_spec(d);
    const std::string arch = read_arch(arch_obj);
    read_name(d, s);
    {
        /* Python joins a name of any length; the twin builds it in a 1024-byte
         * buffer and refuses what does not fit. That is a limit of the C twin,
         * not a refusal Python makes. */
        char kernel_name[2048];
        if(rocke_qwen3_sampler_spec_kernel_name(&s.spec, kernel_name, sizeof kernel_name)
           != ROCKE_OK)
            refuse_not_implemented(
                "the kernel name is longer than the C++ twin's 1024-byte name buffer");
    }
    rocke_ir_builder_t b;
    rocke_kernel_def_t* k = rocke_build_qwen3_greedy_sampler_new(&b, &s.spec, arch.c_str());
    auto guard = rocke_bindings::own_builder(&b, rocke_ir_builder_free);
    if(!k || !rocke_ir_builder_ok(&b))
    {
        const char* err = rocke_ir_builder_error(&b);
        if(rocke_ir_builder_status(&b) == ROCKE_ERR_VALUE)
            throw py::value_error(err ? err : "invalid spec");
        throw std::runtime_error(std::string(fn) + " build failed: " + (err ? err : "unknown"));
    }
    return consume(k, arch);
}

std::string lower_llvm(const py::dict& d, py::handle arch)
{
    constexpr const char* fn = "rocke_engine.qwen3_greedy_sampler_lower_llvm";
    return with_kernel(d, arch, fn, [&](rocke_kernel_def_t* k, const std::string& a) {
        char* ll = nullptr;
        char err[ROCKE_ERR_MSG_CAP] = {};
        auto status = rocke_lower_kernel_to_llvm_ex(
            k, resolve_python_llvm_flavor(), a.c_str(), &ll, err, sizeof(err));
        return rocke_bind::take_lowered(status, ll, err, fn);
    });
}

std::string serialize_ir(const py::dict& d, py::handle arch)
{
    constexpr const char* fn = "rocke_engine.qwen3_greedy_sampler_serialize_ir";
    return with_kernel(d, arch, fn, [&](rocke_kernel_def_t* k, const std::string&) {
        return rocke_bind::serialize_kernel(k, fn);
    });
}

std::vector<std::string> verify(const py::dict& d, py::handle arch)
{
    return with_kernel(d,
                       arch,
                       "rocke_engine.qwen3_greedy_sampler_verify",
                       [&](rocke_kernel_def_t* k, const std::string&) {
                           return rocke_bind::verify_kernel(k);
                       });
}

} // namespace

void register_qwen3_sampler(py::module_& m)
{
    m.def("qwen3_greedy_sampler_lower_llvm", &lower_llvm, py::arg("spec"), py::arg("arch"));
    m.def("qwen3_greedy_sampler_serialize_ir", &serialize_ir, py::arg("spec"), py::arg("arch"));
    m.def("qwen3_greedy_sampler_verify", &verify, py::arg("spec"), py::arg("arch"));
}
