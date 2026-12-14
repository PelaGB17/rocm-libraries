/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/instance_qwen3_token_embedding.h -- first draft by tr/abi.py from
 * platform/python/rocke/instances/gfx1250/qwen3_token_embedding.py (sha256 f2ed78a9d66e);
 * hand-maintained from here.
 *
 * Rules: designs/generated_abi.md of the translator. Lists a function
 * returns are owned by the caller (free with free(); a list of strings:
 * free each string, then the list); errors of entries
 * that take the builder are recorded on it (false / NULL / -1), the
 * others fill reason.
 */
#ifndef ROCKE_INSTANCE_QWEN3_TOKEN_EMBEDDING_H
#define ROCKE_INSTANCE_QWEN3_TOKEN_EMBEDDING_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "rocke/ir.h"

#ifdef __cplusplus
extern "C" {
#endif
typedef struct rocke_qwen3_token_embedding_spec rocke_qwen3_token_embedding_spec_t;

/* py: Qwen3TokenEmbeddingSpec */
typedef struct rocke_qwen3_token_embedding_spec
{
    int hidden;
    const char* dtype;
    int vec;
    int block_size;
    const char* name;
} rocke_qwen3_token_embedding_spec_t;

/* py: Qwen3TokenEmbeddingSpec.__post_init__ */
bool rocke_qwen3_token_embedding_spec_validate(const rocke_qwen3_token_embedding_spec_t* self,
                                               char* reason,
                                               size_t reason_cap);

/* py: Qwen3TokenEmbeddingSpec.kernel_name */
rocke_status_t rocke_qwen3_token_embedding_spec_kernel_name(
    const rocke_qwen3_token_embedding_spec_t* self, char* out, size_t out_cap);

/* py: Qwen3TokenEmbeddingSpec<default>. Python's field defaults. */
rocke_qwen3_token_embedding_spec_t rocke_qwen3_token_embedding_spec_default(void);

/* py: build_qwen3_token_embedding */
rocke_kernel_def_t* rocke_build_qwen3_token_embedding_new(
    rocke_ir_builder_t* b, const rocke_qwen3_token_embedding_spec_t* spec, const char* arch);

/* py: qwen3_token_embedding_grid */
bool rocke_qwen3_token_embedding_grid(int num_tokens,
                                      const rocke_qwen3_token_embedding_spec_t* spec,
                                      int* out);

/* py: build_qwen3_token_embedding's `_require_supported(arch)` check (hand-added
 * entry). Returns true when `arch` is a known target (NULL means "gfx1250", the
 * Python default). Otherwise returns false and writes the NotImplementedError
 * message the Python build raises into `reason`; the caller's buffer carries
 * the whole text, which the builder's 256-byte error record would cut. */
bool rocke_qwen3_token_embedding_arch_supported(const char* arch, char* reason, size_t reason_cap);
#ifdef __cplusplus
}
#endif
#endif /* ROCKE_INSTANCE_QWEN3_TOKEN_EMBEDDING_H */
