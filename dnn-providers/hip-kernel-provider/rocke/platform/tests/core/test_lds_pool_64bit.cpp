// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * test_lds_pool_64bit.cpp -- the LDS pool layout of the C++ LLVM lowerer is 64-bit.
 *
 * Python's ints do not wrap, so a kernel that allocates 2**30-element f32
 * buffers (4 GiB each) lowers to a pool of N * 2**32 bytes with the later
 * allocations at byte offsets past 2**32. The lowerer used to keep sizes,
 * offsets and the pool size in `int`: the second buffer then landed at offset 0
 * (no base GEP) and the pool global read as a wrapped or negative size. The
 * expected numbers below are what Python's `_compute_smem_layout` computes for the
 * same kernel (all buffers live at once, so they pack end to end).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rocke/ir.h"
#include "rocke/lower_llvm.h"

static int failures = 0;

static void check(bool ok, const char* what)
{
    if(!ok)
    {
        fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

/* `count` simultaneously-live f32 buffers, buffer i of elems[i] elements (zero
 * or negative included): each is stored to and loaded back, so every one is
 * used and none can share a slot. */
static char* lower(int count, const int* elems, const char* arch)
{
    rocke_ir_builder_t b;
    char* text = NULL;
    if(rocke_ir_builder_init(&b, "lds_pool_64bit") != ROCKE_OK)
        return NULL;
    rocke_value_t* tid = rocke_b_thread_id_x(&b);
    rocke_value_t* one = rocke_b_const_f32(&b, 1.0);
    rocke_value_t* bufs[4] = {NULL, NULL, NULL, NULL};
    for(int i = 0; i < count; i++)
    {
        int dims[1] = {elems[i]};
        char name[16];
        snprintf(name, sizeof name, "buf%d", i);
        bufs[i] = rocke_b_smem_alloc(&b, rocke_f32(), dims, 1, name);
        rocke_value_t* idx[1] = {tid};
        rocke_b_smem_store_vN_f32(&b, bufs[i], idx, 1, one, 1);
    }
    rocke_b_sync(&b);
    for(int i = 0; i < count; i++)
    {
        rocke_value_t* idx[1] = {tid};
        (void)rocke_b_smem_load_vN_f32(&b, bufs[i], idx, 1, 1);
    }
    rocke_b_ret(&b);
    if(rocke_ir_builder_ok(&b))
    {
        rocke_kernel_def_t* k = rocke_ir_builder_kernel(&b);
        if(rocke_lower_kernel_to_llvm(k, ROCKE_LLVM_FLAVOR_AUTO, arch, &text) != ROCKE_OK)
            text = NULL;
    }
    rocke_ir_builder_free(&b);
    return text;
}

static void check_pool_dims(int count,
                            const int* elems,
                            const char* pool_decl,
                            const char* last_offset,
                            bool allow_negative)
{
    char* ll = lower(count, elems, "gfx942");
    check(ll != NULL, "lower the pool kernel");
    if(!ll)
        return;
    check(strstr(ll, pool_decl) != NULL, pool_decl);
    if(last_offset != NULL)
    {
        char want[64];
        snprintf(want, sizeof want, ", i32 %s", last_offset);
        check(strstr(ll, want) != NULL, want);
    }
    check(strstr(ll, "x i8] poison") != NULL, "a pool global is emitted");
    if(!allow_negative)
        check(strstr(ll, "[-") == NULL, "no negative array size");
    free(ll);
}

static void check_pool(int count, int elems, const char* pool_decl, const char* last_offset)
{
    int dims[4] = {elems, elems, elems, elems};
    check_pool_dims(count, dims, pool_decl, last_offset, false);
}

/* The pool size and the next free offset are the MAX over the slots, taken from
 * the first slot (Python `max(...)`), so a zero or negative allocation keeps its
 * zero or negative size and offset. Expected text: Python's lowering of the same
 * kernel. */
static void check_nonpositive(void)
{
    const int zero[1] = {0};
    check_pool_dims(1, zero, "global [0 x i8] poison", NULL, false);
    const int neg[1] = {-32}; /* -128 bytes */
    check_pool_dims(1, neg, "global [-128 x i8] poison", NULL, true);
    const int neg_then_pos[2] = {-32, 8};
    check_pool_dims(2, neg_then_pos, "global [-96 x i8] poison", "-128", true);
    const int neg_neg[2] = {-32, -32};
    check_pool_dims(2, neg_neg, "global [-128 x i8] poison", "-128", true);
    const int pos_neg[2] = {8, -32};
    check_pool_dims(2, pos_neg, "global [32 x i8] poison", "32", true);
    const int big_neg[3] = {-1024, 8, 8};
    check_pool_dims(3, big_neg, "global [-4032 x i8] poison", "-4064", true);
}

int main(void)
{
    /* Small: unchanged arithmetic. Two 1024-element f32 buffers: 4096 bytes,
     * the second at offset 4096. */
    check_pool(2, 1024, "global [8192 x i8] poison", "4096");
    /* 2**30 elements = 2**32 bytes each. */
    check_pool(1, 1 << 30, "global [4294967296 x i8] poison", NULL);
    check_pool(2, 1 << 30, "global [8589934592 x i8] poison", "4294967296");
    check_pool(3, 1 << 30, "global [12884901888 x i8] poison", "8589934592");
    check_nonpositive();
    if(failures != 0)
        return 1;
    puts("test_lds_pool_64bit: PASS");
    return 0;
}
