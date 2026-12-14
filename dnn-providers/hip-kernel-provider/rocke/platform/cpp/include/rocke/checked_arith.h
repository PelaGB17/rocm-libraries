/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/checked_arith.h -- checked signed 64-bit add and multiply in plain
 * C/C++, so no source depends on a compiler builtin (__builtin_*_overflow is
 * GCC/Clang only; the MSVC build compiles the same sources). Each returns true
 * on overflow (and leaves *out unspecified), false with the result in *out.
 */
#ifndef ROCKE_CHECKED_ARITH_H
#define ROCKE_CHECKED_ARITH_H

#include <stdbool.h>
#include <stdint.h>

static inline bool rocke_add_overflow_i64(int64_t a, int64_t b, int64_t* out)
{
    if((b > 0 && a > INT64_MAX - b) || (b < 0 && a < INT64_MIN - b))
        return true;
    *out = a + b;
    return false;
}

static inline bool rocke_mul_overflow_i64(int64_t a, int64_t b, int64_t* out)
{
    if(a == 0 || b == 0)
    {
        *out = 0;
        return false;
    }
    if(a > 0)
    {
        if(b > 0 ? a > INT64_MAX / b : b < INT64_MIN / a)
            return true;
    }
    else if(b > 0)
    {
        if(a < INT64_MIN / b)
            return true;
    }
    else if(a == INT64_MIN || b == INT64_MIN || a < INT64_MAX / b)
    {
        return true;
    }
    *out = a * b;
    return false;
}

#endif /* ROCKE_CHECKED_ARITH_H */
