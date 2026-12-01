/**
 * Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
 * Confidential and Proprietary.
 *
 * C ABI of the tcgen05 PiSA backward (``kernels/tcgen05/pisa_bwd.cu``). The library is
 * torch-free and loaded with ctypes (``nunchux.attnbwd.backends.pisa_cuda``), so one build
 * serves every torch version in the process.
 */
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Arguments of one PiSA backward. Every pointer is device memory, 16-byte aligned.
 *
 * Shapes use ``N = ceil(S / 128)`` KV chunks and ``Tq = ceil(S / 256)`` query tiles.
 * ``q`` is whatever the forward saw (in the folded MXFP8 mode ``q * scale * log2(e)``); the
 * three scalars carry the mode: plain ``qk_scale_log2 = scale * log2(e)``, ``out_scale =
 * scale``, ``taylor = scale / S``; folded ``1``, ``1 / log2(e)``, ``1 / (S * log2(e))``.
 */
typedef struct NunchuxPisaBwdArgs {
    const void *q, *k, *v, *out, *dout; /**< bf16 ``[B, S, H, D]`` contiguous; ``out`` is the FINAL output */
    const float *lse;                   /**< fp32 ``[B, H, S]``: the MERGED logsumexp, nats */
    const int32_t *kept;                /**< int32 ``[B*H, Tq, NS]``: chunk ids kept per query tile */
    const void *kc, *vbar;              /**< bf16 ``[B*H, N, D]``: chunk means of k and of v */
    const float *h;                     /**< fp32 ``[B*H, D, D]`` (order 2), else NULL */
    const float *delta;                 /**< optional fp32 ``[B*H, S]`` row term ``dO . O``, else NULL */
    void *dq, *dk, *dv;                 /**< bf16 ``[B, S, H, D]`` contiguous, written */
    void *workspace;                    /**< scratch of at least ``..._workspace_bytes`` bytes */
    uint64_t workspace_bytes;
    int32_t B, S, H, D, NS, order;
    float qk_scale_log2, out_scale, taylor;
    int32_t device;      /**< CUDA device index of the tensors */
    void *stream;        /**< ``cudaStream_t`` to launch on */
    int32_t vbar_is_sum; /**< ``vbar`` holds the chunk SUM of v (omni's ``vc``): the launch divides by L */
    int32_t single_pass; /**< one pass over the kept block pairs: faster, ``dq`` is not bit-reproducible */
} NunchuxPisaBwdArgs;

/** @brief Bytes of scratch one call needs for these shapes (the single pass adds an fp32 ``[B*H, S, D]``). */
uint64_t nunchux_attnbwd_pisa_cuda_workspace_bytes(int32_t B, int32_t S, int32_t H, int32_t order, int32_t single_pass);

/**
 * @brief Launch the backward on ``args->stream`` (asynchronous, like any kernel launch).
 *
 * @return 0 on success; otherwise non-zero with a message in ``err`` (at most ``errlen`` bytes).
 *         Fails for a head dim other than 128, more than 2048 chunks, an unaligned pointer, a
 *         workspace that is too small, or a device that is not sm_100 / sm_103.
 */
int nunchux_attnbwd_pisa_cuda_bwd(const NunchuxPisaBwdArgs *args, char *err, int errlen);

#ifdef __cplusplus
}
#endif
