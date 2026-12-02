/**
 * Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
 * Confidential and Proprietary.
 *
 * C entry point of the VC-Attention backward on the Blackwell tensor core (kernels/tcgen05/vc_bwd.cu).
 * The operands are prepared by ``nunchux.attnbwd.backends.vc_cuda.prepare``; the layouts below are its
 * contract. ``NQ = ceil(Sq / 128)``, ``NK = ceil(Sk / 128)``, ``BH = B * H``.
 */
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct NunchuxVcBwdArgs {
    /* E4M3 codes, one byte an element, rows past the end of the sequence are 0x00 */
    const uint8_t *kq; /* [BH, NK * 128, 128] K-hat  = code * 2^ek of its 128-row tile */
    const uint8_t *rq; /* [BH, NK * 128, 128] R-hat  = code * 2^er (the value residual, or V-hat) */
    const uint8_t *qq; /* [BH, NQ * 128, 128] Q-hat  = code * 2^eq */
    const uint8_t *hq; /* [BH, NQ * 128, 128] H-hat  = code * 2^eh of its 32-row group (H = row-scaled dO) */
    /* [BH, NB, NQ, 1056] one record per (block, query tile), loaded with the tile:
     *   fp32 cb8[128]   8 * (-n_i), n_i = ceil(LSE2_i); -1e30 on padded rows
     *   fp32 cold[128]  additive term of G, already times 2^-(eh + eg - 1)
     *   int8 aux[32]    eq, eh[4], eg, 0 ... */
    const uint8_t *rec;
    const int8_t *ek; /* [BH, NK] */
    const int8_t *er; /* [BH, NK] */
    void *dq;         /* bf16 [B, Sq, H, 128] */
    void *dk;         /* bf16 [B, Sk, H, 128] */
    void *dv;         /* bf16 [B, Sk, H, 128]: gradient of the (permuted) values the forward multiplied */
    void *workspace;  /* fp32 dQ accumulator, nunchux_attnbwd_vc_cuda_workspace_bytes() bytes */
    uint64_t workspace_bytes;
    int32_t B, H, Sq, Sk;
    int32_t NB;      /* blocks of ``cold`` / ``aux``: NK (value block means) or 1 */
    float out_scale; /* dq and dk are multiplied by it: ln 2 when the scores are in log2 units */
    void *stream;    /* cudaStream_t */
} NunchuxVcBwdArgs;

/**
 * Preparation of the operands above from the forward's decoded operands, in two launches.
 * ``prep_codes`` fills kq, rq, qq, hq, ek, er, eq, rnorm, dterm, cb8, haux (and hn when not NULL);
 * ``prep_records`` then fills rec from dterm, cb8, haux, rnorm, eq and, under value smoothing, the
 * mean term ``mterm[bh, b, i] = mu_b . hn_i`` the caller forms in between.
 */
typedef struct NunchuxVcPrepArgs {
    const void *qh, *kh, *rh; /* bf16 [B, S, H, 128] decoded Q-hat, K-hat, R-hat */
    const void *out, *dout;   /* bf16 [B, Sq, H, 128] forward output, incoming gradient */
    const float *lse;         /* [B, H, Sq] natural log */
    uint8_t *kq, *rq, *qq, *hq;
    int8_t *ek, *er, *eq; /* [BH, NK], [BH, NK], [BH, NQ] */
    float *rnorm;         /* [BH, NK] largest row norm of R-hat in the chunk */
    float *dterm, *cb8;   /* [BH, NQ * 128] H-hat . O in units of 2^eh; 8 * (-n) */
    float *haux;          /* [BH, NQ, 8] eh[4], largest row norm of H-hat / 2^eh, 0 ... */
    float *hn;            /* fp32 [BH, NQ * 128, 128] H-hat / 2^eh, or NULL */
    const float *mterm;   /* [BH, NB, Sq] or NULL */
    uint8_t *rec;
    int32_t B, H, Sq, Sk, NB;
    void *stream;
} NunchuxVcPrepArgs;

/**
 * @brief The two halves of ``prep_codes``: the operand codes depend only on the forward
 * (``qh, kh, rh`` to ``kq, rq, qq, ek, er, eq, rnorm``), so a forward can form them once;
 * the gradient half (``out, dout, lse`` to ``hq, dterm, cb8, haux, hn``) runs per backward.
 */
int nunchux_attnbwd_vc_cuda_prep_operands(const NunchuxVcPrepArgs *args, char *err, int errlen);
int nunchux_attnbwd_vc_cuda_prep_gradient(const NunchuxVcPrepArgs *args, char *err, int errlen);
int nunchux_attnbwd_vc_cuda_prep_codes(const NunchuxVcPrepArgs *args, char *err, int errlen);
int nunchux_attnbwd_vc_cuda_prep_records(const NunchuxVcPrepArgs *args, char *err, int errlen);

/**
 * The operand codes of ``prep_operands`` straight from the model's q, k, v: the Hadamard rotation, the fold,
 * the MXFP8 round trip, the value order and the block means in the same kernels as the tile exponent.
 */
typedef struct NunchuxVcModelArgs {
    const void *q, *k, *v; /* bf16 [B, S, H, 128] the model's operands */
    const int64_t *pi;     /* [B, H, Sk] the order of K and V, or NULL */
    void *mu;              /* out: bf16 [B, NK, H, 128] value block means, or NULL: no smoothing */
    uint8_t *kq, *rq, *qq;
    int8_t *ek, *er, *eq; /* [BH, NK], [BH, NK], [BH, NQ] */
    float *rnorm;         /* [BH, NK] largest row norm of R-hat in the chunk */
    float fold;           /* softmax scale * log2(e), folded into Q-hat */
    int32_t hb;           /* Hadamard block of the q / k rotation; 0: none */
    int32_t B, H, Sq, Sk;
    void *stream;
} NunchuxVcModelArgs;

int nunchux_attnbwd_vc_cuda_prep_model(const NunchuxVcModelArgs *args, char *err, int errlen);

/**
 * The value-guided order of K and V: ``iters`` iterations of Lloyd's k-means over the value rows of every
 * head from the centroids in ``cent`` (updated in place), then the rows sorted by label.
 */
typedef struct NunchuxVcKmeansArgs {
    const void *v;         /* bf16 [B, S, H, 128] */
    float *cent;           /* in, out: [BH, K, 128] */
    int32_t *label, *rank; /* workspace [BH, S] */
    int32_t *hist;         /* workspace [BH, NT, K] */
    int32_t *start;        /* workspace [BH, K + 1] */
    int64_t *pi;           /* out: [B, H, S] */
    int32_t B, H, S, K, iters;
    void *stream;
} NunchuxVcKmeansArgs;

int nunchux_attnbwd_vc_cuda_kmeans(const NunchuxVcKmeansArgs *args, char *err, int errlen);

/** @brief Bytes of ``workspace`` for a problem of this size. */
uint64_t nunchux_attnbwd_vc_cuda_workspace_bytes(int32_t B, int32_t H, int32_t Sq);

/** @brief Launch the backward on ``stream``; 0 on success, otherwise ``err`` holds the reason. */
int nunchux_attnbwd_vc_cuda_bwd(const NunchuxVcBwdArgs *args, char *err, int errlen);

/**
 * The forward on the same code tiles (``prep_operands``): ``out = (W R-hat + rowsum_block(W) mu) / rowsum(W)``
 * with ``W`` the ExpCast probability bytes of ``Q-hat K-hat^T``, and the LSE of the row sums.
 */
typedef struct NunchuxVcFwdArgs {
    const uint8_t *qq, *kq, *rq; /* as in NunchuxVcBwdArgs */
    const int8_t *eq, *ek, *er;  /* [BH, NQ], [BH, NK], [BH, NK] */
    const void *mu;              /* bf16 [B, NK, H, 128] value block means, or NULL */
    uint8_t *rec;                /* workspace [BH, NK, 4112] */
    void *out;                   /* bf16 [B, Sq, H, 128] */
    float *lse;                  /* [B, H, Sq] natural log */
    int32_t B, H, Sq, Sk;
    void *stream;
} NunchuxVcFwdArgs;

/** @brief Launch the forward on ``stream``; 0 on success, otherwise ``err`` holds the reason. */
int nunchux_attnbwd_vc_cuda_fwd(const NunchuxVcFwdArgs *args, char *err, int errlen);

#ifdef __cplusplus
}
#endif
