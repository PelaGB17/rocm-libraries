/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/instance_qwen3_kv_cache.h -- first draft by tr/abi.py from
 * platform/python/rocke/instances/gfx1250/qwen3_kv_cache.py (sha256 e8a03965e381);
 * hand-maintained from here.
 *
 * Rules: designs/generated_abi.md of the translator. Lists a function
 * returns are owned by the caller (free with free(); a list of strings:
 * free each string, then the list); errors of entries
 * that take the builder are recorded on it (false / NULL / -1), the
 * others fill reason.
 */
#ifndef ROCKE_INSTANCE_QWEN3_KV_CACHE_H
#define ROCKE_INSTANCE_QWEN3_KV_CACHE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "rocke/ir.h"

#ifdef __cplusplus
extern "C" {
#endif
typedef struct rocke_qwen3_kv_cache_dequant_spec rocke_qwen3_kv_cache_dequant_spec_t;
typedef struct rocke_qwen3_kv_cache_append_rope_spec rocke_qwen3_kv_cache_append_rope_spec_t;

/* py: Qwen3KvDequantSpec */
typedef struct rocke_qwen3_kv_cache_dequant_spec
{
    const char* kv_storage_dtype;
    const char* output_dtype;
    int head_dim;
    const char* name;
} rocke_qwen3_kv_cache_dequant_spec_t;

/* py: Qwen3KvAppendRopeSpec */
typedef struct rocke_qwen3_kv_cache_append_rope_spec
{
    const char* input_dtype;
    const char* kv_storage_dtype;
    int head_dim;
    int block_size;
    int num_kv_heads;
    bool use_rope;
    const char* name;
} rocke_qwen3_kv_cache_append_rope_spec_t;

/* py: Qwen3KvDequantSpec.__post_init__. Returns false and writes the Python exception text into `reason` (cut to `reason_cap`, always terminated; NULL or 0 skips it) for a refusal: a NULL `spec`, an invalid argument or a Python raise. */
bool rocke_qwen3_kv_cache_dequant_spec_validate(const rocke_qwen3_kv_cache_dequant_spec_t* self,
                                                char* reason,
                                                size_t reason_cap);

/* py: Qwen3KvDequantSpec.kernel_name. ROCKE_OK, or ROCKE_ERR_VALUE for a NULL `spec`, a NULL `out` or a buffer too small (`out` is then empty; the string is never cut, so size `out` from its inputs); ROCKE_ERR_OOM when an allocation fails. */
rocke_status_t rocke_qwen3_kv_cache_dequant_spec_kernel_name(
    const rocke_qwen3_kv_cache_dequant_spec_t* self, char* out, size_t out_cap);

/* py: Qwen3KvDequantSpec<default>. Python's field defaults. */
rocke_qwen3_kv_cache_dequant_spec_t rocke_qwen3_kv_cache_dequant_spec_default(void);

/* py: Qwen3KvAppendRopeSpec.__post_init__. Returns false and writes the Python exception text into `reason` (cut to `reason_cap`, always terminated; NULL or 0 skips it) for a refusal: a NULL `spec`, an invalid argument or a Python raise. */
bool rocke_qwen3_kv_cache_append_rope_spec_validate(
    const rocke_qwen3_kv_cache_append_rope_spec_t* self, char* reason, size_t reason_cap);

/* py: Qwen3KvAppendRopeSpec.kernel_name. ROCKE_OK, or ROCKE_ERR_VALUE for a NULL `spec`, a NULL `out` or a buffer too small (`out` is then empty; the string is never cut, so size `out` from its inputs); ROCKE_ERR_OOM when an allocation fails. */
rocke_status_t rocke_qwen3_kv_cache_append_rope_spec_kernel_name(
    const rocke_qwen3_kv_cache_append_rope_spec_t* self, char* out, size_t out_cap);

/* py: Qwen3KvAppendRopeSpec<default>. Python's field defaults. */
rocke_qwen3_kv_cache_append_rope_spec_t rocke_qwen3_kv_cache_append_rope_spec_default(void);

/* py: build_qwen3_kv_dequant_smoke. Returns NULL for a NULL `b`; any other refusal (a NULL `spec`, an invalid spec, an unsupported arch) returns NULL with the builder's sticky error set (text cut to ROCKE_ERR_MSG_CAP). The caller frees `b` with rocke_ir_builder_free() in every case. */
rocke_kernel_def_t* rocke_build_qwen3_kv_dequant_smoke_new(
    rocke_ir_builder_t* b, const rocke_qwen3_kv_cache_dequant_spec_t* spec, const char* arch);

/* py: build_qwen3_kv_append_rope. Returns NULL for a NULL `b`; any other refusal (a NULL `spec`, an invalid spec, an unsupported arch) returns NULL with the builder's sticky error set (text cut to ROCKE_ERR_MSG_CAP). The caller frees `b` with rocke_ir_builder_free() in every case. */
rocke_kernel_def_t* rocke_build_qwen3_kv_append_rope_new(
    rocke_ir_builder_t* b, const rocke_qwen3_kv_cache_append_rope_spec_t* spec, const char* arch);

/* py: _require_gfx1250<arch_supported>. The builder's `_require_gfx1250(arch)` check (NULL means 'gfx1250'). Returns true when `arch` is supported. Otherwise false, with the NotImplementedError text the Python build raises written into `reason` (cut to `reason_cap`, always terminated; NULL or 0 skips it): the whole text, which the builder's error record (ROCKE_ERR_MSG_CAP bytes) would cut. The text embeds `arch`, so size `reason` from it (8 times its length plus 8192 bytes holds any text). */
bool rocke_qwen3_kv_cache_arch_supported(const char* arch, char* reason, size_t reason_cap);

/* Hand-added: what build_qwen3_kv_dequant_smoke derives from the spec's field
 * objects when they are not plain ints / strs. The engine binding reads the
 * fields as Python objects and derives, with Python's own operations, the
 * kernel name kernel_name() builds from their format() (a float head_dim reads
 * `d64.0`, a falsy name is dropped) and the fp8 / bf8 branch
 * (`kv_storage_dtype == "fp8e4m3"`). `kernel_name` NULL uses the name derived
 * from the spec. */
typedef struct rocke_qwen3_kv_cache_dequant_plan
{
    const char* kernel_name;
    bool fp8_branch;
} rocke_qwen3_kv_cache_dequant_plan_t;

/* Hand-added: py: build_qwen3_kv_dequant_smoke with a plan (above). The caller
 * has validated the spec on its field objects: `spec` holds the dtype names
 * `_dtype_ir` resolves them to, and the entry re-runs
 * Qwen3KvDequantSpec.__post_init__'s checks on it (the plan carries the kernel
 * name and the fp8 branch only). Returns
 * NULL with the builder's sticky error set, as the generated entry does. A
 * NULL `plan` is a refusal. */
rocke_kernel_def_t*
    rocke_build_qwen3_kv_dequant_smoke_planned_new(rocke_ir_builder_t* b,
                                                   const rocke_qwen3_kv_cache_dequant_spec_t* spec,
                                                   const char* arch,
                                                   const rocke_qwen3_kv_cache_dequant_plan_t* plan);

/* Hand-added: what build_qwen3_kv_append_rope derives from the spec's field
 * objects with Python's operations: `int()` of block_size, num_kv_heads and
 * head_dim (the `const_i32` arguments), `int(head_dim // 2)`, and `int()` of
 * the two strides of the PagedKvDescriptor (block_size * num_kv_heads *
 * head_dim and num_kv_heads * head_dim); the kernel name; and the decisions of
 * `_quantize_for_kv_store` (`kv_storage_dtype == "bf16"`, the quantizer's
 * canonical dtype name, and the store alignment's `!= "bf16"`). For plain ints
 * and strs they are the spec's own values; a float, a str or an object with
 * __int__ gives Python's conversions of them. `kernel_name` NULL uses the name
 * derived from the spec. */
typedef struct rocke_qwen3_kv_cache_append_rope_plan
{
    const char* kernel_name;
    int block_size;
    int num_kv_heads;
    int head_dim;
    int half_head_dim;
    int stride_0;
    int stride_1;
    bool bf16_branch;
    const char* quant_dtype;
    bool not_bf16;
} rocke_qwen3_kv_cache_append_rope_plan_t;

/* Hand-added: py: build_qwen3_kv_append_rope with a plan (above). The caller
 * has validated the spec: `spec` holds the dtype names `_dtype_ir` resolves the
 * input and storage dtypes to. A NULL `plan` is a refusal. Validation contract:
 * the entry runs Qwen3KvAppendRopeSpec.__post_init__'s checks (the dtypes of the
 * spec, head_dim and block_size of the plan) and refuses what the validating
 * entry refuses, with its text; the derived integers (half_head_dim, the strides)
 * are taken as given, since int() of a product of non-int Python fields need not
 * be the product of the int()s. The default entry (rocke_build_qwen3_kv_append_rope_new)
 * derives the strides itself and refuses, as a NotImplementedError class, a spec
 * whose strides are outside a C int. */
rocke_kernel_def_t* rocke_build_qwen3_kv_append_rope_planned_new(
    rocke_ir_builder_t* b,
    const rocke_qwen3_kv_cache_append_rope_spec_t* spec,
    const char* arch,
    const rocke_qwen3_kv_cache_append_rope_plan_t* plan);
#ifdef __cplusplus
}
#endif
#endif /* ROCKE_INSTANCE_QWEN3_KV_CACHE_H */
