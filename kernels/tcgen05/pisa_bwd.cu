/**
 * Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
 * Confidential and Proprietary.
 *
 * PiSA (piecewise-sparse attention with virtual-chunk compensation) backward on the Blackwell
 * tensor core (tcgen05, sm_100 / sm_103). Same math and the same rounding points as the Triton
 * pipeline in ``nunchux.attnbwd.backends.pisa_triton`` (``_pisa_reference.pisa_backward`` is the
 * definition). One host call launches all of it; nothing is synchronised with the host.
 *
 * Two pass (the default; no atomics touch a result, two runs are bit-identical):
 *
 *     K0  hb     bf16(h) (order 2); vbar = bf16(vc / L) when the caller passes omni's chunk sums
 *     K1  dq     one program per 128 query rows: the tile's kept chunks exactly, every other
 *                chunk as a virtual token; also the row term delta = dO . O, c_i, the per-row
 *                terms the later programs read, and the tile's part of dh
 *     K2  dh     bf16(taylor * sum of the parts), tiles in ascending order
 *     K3b dkcv   dkc / dvbar of 128 chunks as virtual tokens over a 512-row slice of queries
 *     K3  dkdv   one program per KV chunk: exact dk / dv over the query tiles that keep it,
 *                then the scatter dkc / L + (v - vbar) dh^T, dvbar / L + (k - kc) dh
 *
 * Single pass (``single_pass``): P and dS of a kept block pair are evaluated once.
 *
 *     K1  dq     virtual tokens only; writes the tile's START VALUE of an fp32 dQ accumulator
 *     K3F dkdv   K3 that also forms dq_i = dS^T k and adds it to the accumulator (TMA reduce-add)
 *     K4  dq     bf16(out_scale * accumulator)
 *
 * Programs that keep the same query tile add in the order they get there, so ``dq`` is not
 * bit-reproducible between runs (a relative difference of 1e-5 to 1e-4); ``dk`` and ``dv`` are,
 * and equal the two-pass ones bit for bit.
 *
 * How a tensor-core program is organised (K1, K3b, K3 and K3F share it)
 * --------------------------------------------------------------------
 * The program OWNS 128 rows (TMEM lanes): its two operand tiles ``x1, x2`` stay in shared
 * memory. It VISITS a list of items, each a pair of 128-row tiles ``y1, y2`` loaded by TMA.
 * For every item
 *
 *     SC = x1 y1^T                 raw scores                              (MMA, fp32 in TMEM)
 *     DP = x2 y2^T                 raw dP                                  (MMA)
 *     P  = exp2(SC * scale + row bias + column bias)                       (threads)
 *     G  = P * (DP + row term + column term)                               (threads)
 *     A1 += bf16(G) y1,   A2 += bf16(P) y2                                 (MMA, A from TMEM)
 *
 *     kernel   owner rows   x1, x2     visiting y1, y2        A1            A2
 *     K1       queries      q, dO      k, v  |  kc, vbar      dq            -
 *     K3, K3F  chunk rows   k, v       q, dO                  dk            dv
 *     K3b      chunks       kc, vbar   q, dO                  dkc           dvbar
 *
 * Nine warps. Eight compute warps: thread = (TMEM lane, column half), 64 columns each. One
 * issuer warp: lane 0 issues every MMA (a tcgen05.mma occupies its issuing thread for about
 * as long as it runs, so the thread that issues cannot also compute), lane 1 issues TMA.
 * The roles meet only through mbarriers, in this order per item ``i`` (TC = tensor core):
 *
 *     TC      ...  SC(i+1) | A1(i) A2(i) | DP(i+1) | SC(i+2) ...
 *     compute      wait SC(i) -> load it -> arrive bar_ld -> exp2 -> wait DP(i) -> load it
 *                  -> G -> store packed P, G over its own raw DP columns -> arrive bar_st
 *     issuer       wait bar_ld -> SC(i+1);  wait bar_st -> A1(i), A2(i);  DP(i+1)
 *     loader       wait A(i) -> TMA of item i+2 into item i's stage
 *
 * so the tensor core works on the next item's scores while the threads are still inside the
 * current one. TMEM columns: [0,128) raw SC, [128,256) raw DP (then packed P | G per column
 * half), [256,384) A1, [384,512) A2. K3F orders an item differently, see there.
 *
 * Shared-memory tiles
 * -------------------
 * Operand tiles are bf16 ``[128, 128]``, stored as two 64-column panels of ``[128 rows x 128
 * B]`` with the 128-byte swizzle (what a TMA box of 64 columns produces), so one tile serves
 * as a K-major operand (rows are M / N) and as an MN-major one (rows are K).
 *
 * Everything a thread stages for a TMA store uses the same swizzled row layout (``tile_off``,
 * ``ftile_off``). A thread writes its TMEM lane's row, 16 bytes at a time; in a plain
 * row-major tile the rows are 128 bytes apart, every lane of a warp then hits the same four
 * of the 32 shared-memory banks and each store takes 32 passes, which also stalls the other
 * warps' shared-memory traffic. With the swizzle a store takes four, the least 512 bytes can.
 *
 * Registers
 * ---------
 * The assembler allots registers by the launch bound: 168 a thread up to 384 threads, 128
 * above. The compute loops need about 168; at 128 they spill and run a third slower, so no
 * program here has more than the nine warps.
 *
 * Build with an sm_100 family target (``--gpu-architecture=compute_100f --gpu-code=sm_100f``);
 * see ``scripts/build_pisa_cuda.sh``. The file is kept out of ``kernels/src`` because the
 * arch-generic kernel library cannot assemble tcgen05.
 */
#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <mutex>

#include "nunchux_attnbwd/pisa_bwd.h"

namespace nunchux::attnbwd::pisa {
namespace {

// ------------------------------------------------------------------ PTX wrappers

__device__ __forceinline__ uint32_t smem_u32(const void *p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void mbar_init(uint64_t *bar, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t *bar, uint32_t parity) {
    asm volatile("{\n"
                 ".reg .pred P1;\n"
                 "LAB_WAIT:\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
                 "@P1 bra.uni DONE;\n"
                 "bra.uni LAB_WAIT;\n"
                 "DONE:\n"
                 "}\n" ::"r"(smem_u32(bar)),
                 "r"(parity)
                 : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t *bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t *bar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
/** @brief TMA: one box of a rank-4 tensor map -> shared memory, completing ``bar`` by its byte count. */
__device__ __forceinline__ void
tma_load_4d(const CUtensorMap *tmap, const void *dst, uint64_t *bar, int c0, int c1, int c2, int c3) {
    asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3, %4, %5}], [%6];" ::"r"(smem_u32(dst)),
                 "l"(reinterpret_cast<uint64_t>(tmap)),
                 "r"(c0),
                 "r"(c1),
                 "r"(c2),
                 "r"(c3),
                 "r"(smem_u32(bar))
                 : "memory");
}
__device__ __forceinline__ void
tma_load_3d(const CUtensorMap *tmap, const void *dst, uint64_t *bar, int c0, int c1, int c2) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3, %4}], [%5];" ::"r"(smem_u32(dst)),
                 "l"(reinterpret_cast<uint64_t>(tmap)),
                 "r"(c0),
                 "r"(c1),
                 "r"(c2),
                 "r"(smem_u32(bar))
                 : "memory");
}
/** @brief ``bytes`` (a multiple of 16) contiguous bytes of global memory -> shared memory, completing ``bar``. */
__device__ __forceinline__ void bulk_load(void *dst, const void *src, uint32_t bytes, uint64_t *bar) {
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(smem_u32(dst)),
        "l"(reinterpret_cast<uint64_t>(src)),
        "r"(bytes),
        "r"(smem_u32(bar))
        : "memory");
}
/** @brief TMA store: one box of shared memory -> a rank-4 tensor map (elements outside the tensor are dropped). */
__device__ __forceinline__ void tma_store_4d(const CUtensorMap *tmap, const void *src, int c0, int c1, int c2, int c3) {
    asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group [%0, {%1, %2, %3, %4}], [%5];" ::"l"(
                     reinterpret_cast<uint64_t>(tmap)),
                 "r"(c0),
                 "r"(c1),
                 "r"(c2),
                 "r"(c3),
                 "r"(smem_u32(src))
                 : "memory");
}
__device__ __forceinline__ void tma_store_3d(const CUtensorMap *tmap, const void *src, int c0, int c1, int c2) {
    asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%1, %2, %3}], [%4];" ::"l"(
                     reinterpret_cast<uint64_t>(tmap)),
                 "r"(c0),
                 "r"(c1),
                 "r"(c2),
                 "r"(smem_u32(src))
                 : "memory");
}
/** @brief Wait for every bulk / TMA store this thread issued. */
__device__ __forceinline__ void bulk_commit_wait() {
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
}
/**
 * @brief TMA reduce-add: one box of shared memory is ADDED to a rank-3 tensor map (elements outside the tensor
 * are dropped). The add is atomic per element, so programs may add to the same box concurrently; the order
 * in which they do is a race.
 */
__device__ __forceinline__ void tma_reduce_add_3d(const CUtensorMap *tmap, const void *src, int c0, int c1, int c2) {
    asm volatile(
        "cp.reduce.async.bulk.tensor.3d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2, %3}], [%4];" ::"l"(
            reinterpret_cast<uint64_t>(tmap)),
        "r"(c0),
        "r"(c1),
        "r"(c2),
        "r"(smem_u32(src))
        : "memory");
}
/** @brief Close the thread's bulk group. */
__device__ __forceinline__ void bulk_commit() {
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}
/** @brief Wait until the shared-memory sources of this thread's bulk groups have been READ (they may be reused). */
__device__ __forceinline__ void bulk_wait_read() {
    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
}
/** @brief Wait until every bulk group of this thread has fully completed. */
__device__ __forceinline__ void bulk_wait_all() {
    asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
}
__device__ __forceinline__ void fence_async_shared() {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
__device__ __forceinline__ void tmem_alloc(uint32_t *smem_dst, uint32_t ncols) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(smem_u32(smem_dst)),
                 "r"(ncols)
                 : "memory");
}
__device__ __forceinline__ void tmem_relinquish() {
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ void tmem_dealloc(uint32_t taddr, uint32_t ncols) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(taddr), "r"(ncols) : "memory");
}
__device__ __forceinline__ void mma_ss(uint32_t d, uint64_t adesc, uint64_t bdesc, uint32_t idesc, uint32_t acc) {
    asm volatile("{\n"
                 ".reg .pred p;\n"
                 "setp.ne.b32 p, %4, 0;\n"
                 "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n"
                 "}\n" ::"r"(d),
                 "l"(adesc),
                 "l"(bdesc),
                 "r"(idesc),
                 "r"(acc)
                 : "memory");
}
__device__ __forceinline__ void mma_ts(uint32_t d, uint32_t a_tmem, uint64_t bdesc, uint32_t idesc, uint32_t acc) {
    asm volatile("{\n"
                 ".reg .pred p;\n"
                 "setp.ne.b32 p, %4, 0;\n"
                 "tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, p;\n"
                 "}\n" ::"r"(d),
                 "r"(a_tmem),
                 "l"(bdesc),
                 "r"(idesc),
                 "r"(acc)
                 : "memory");
}
__device__ __forceinline__ void mma_commit(uint64_t *bar) {
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(smem_u32(bar))
                 : "memory");
}
__device__ __forceinline__ void tmem_ld32(uint32_t *r, uint32_t taddr) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 "
                 "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
                 "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                 : "=r"(r[0]),
                   "=r"(r[1]),
                   "=r"(r[2]),
                   "=r"(r[3]),
                   "=r"(r[4]),
                   "=r"(r[5]),
                   "=r"(r[6]),
                   "=r"(r[7]),
                   "=r"(r[8]),
                   "=r"(r[9]),
                   "=r"(r[10]),
                   "=r"(r[11]),
                   "=r"(r[12]),
                   "=r"(r[13]),
                   "=r"(r[14]),
                   "=r"(r[15]),
                   "=r"(r[16]),
                   "=r"(r[17]),
                   "=r"(r[18]),
                   "=r"(r[19]),
                   "=r"(r[20]),
                   "=r"(r[21]),
                   "=r"(r[22]),
                   "=r"(r[23]),
                   "=r"(r[24]),
                   "=r"(r[25]),
                   "=r"(r[26]),
                   "=r"(r[27]),
                   "=r"(r[28]),
                   "=r"(r[29]),
                   "=r"(r[30]),
                   "=r"(r[31])
                 : "r"(taddr)
                 : "memory");
}
__device__ __forceinline__ void tmem_wait_ld() {
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ void tmem_st16(uint32_t taddr, const uint32_t *r) {
    asm volatile("tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], "
                 "{%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};\n" ::"r"(taddr),
                 "r"(r[0]),
                 "r"(r[1]),
                 "r"(r[2]),
                 "r"(r[3]),
                 "r"(r[4]),
                 "r"(r[5]),
                 "r"(r[6]),
                 "r"(r[7]),
                 "r"(r[8]),
                 "r"(r[9]),
                 "r"(r[10]),
                 "r"(r[11]),
                 "r"(r[12]),
                 "r"(r[13]),
                 "r"(r[14]),
                 "r"(r[15])
                 : "memory");
}
__device__ __forceinline__ void tmem_wait_st() {
    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
}
/** @brief Two fp32 -> one word of two bf16 (round to nearest even); ``a`` in the low half. */
__device__ __forceinline__ uint32_t pack2(float a, float b) {
    uint32_t r;
    asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(b), "f"(a));
    return r;
}
__device__ __forceinline__ float bf_lo(uint32_t w) {
    return __uint_as_float(w << 16);
}
__device__ __forceinline__ float bf_hi(uint32_t w) {
    return __uint_as_float(w & 0xffff0000u);
}
__device__ __forceinline__ float as_f(uint32_t w) {
    return __uint_as_float(w);
}

// ------------------------------------------------------------------ geometry

constexpr int kD        = 128;         // head dim
constexpr int kRows     = 128;         // rows of an operand tile (one KV chunk, half a query tile)
constexpr int kRowBytes = 2 * kD;      // one bf16 row
constexpr int kPanel    = kRows * 128; // one 64-column panel of a tile in shared memory
constexpr int kTile     = 2 * kPanel;
constexpr int kFPanel   = kRows * 128;   // one 32-column panel of an fp32 [128, 128] tile in shared memory
constexpr int kCompute  = 256;           // eight compute warps: thread = (row, column half)
constexpr int kThreads  = kCompute + 32; // plus one warp that only issues (lane 0: MMA, lane 1: TMA)
constexpr int kIssuer   = kCompute;
constexpr int kLoader   = kCompute + 1;
constexpr int kTmemCols = 512;
constexpr int kRedCols  = 32; // columns of dQ per reduce-add (single pass)
// TMEM columns: raw scores; raw dP, which each thread overwrites with its packed P and G; two accumulators
constexpr uint32_t T_SC = 0, T_DP = 128, T_A1 = 256, T_A2 = 384;
constexpr int kMaxItems  = 2048 + 32;
constexpr int kMaskWords = 64;
constexpr float kLog2e   = 1.4426950408889634f;
#define PISA_NEG_INF __int_as_float(0xff800000)

/** @brief Shared-memory operand descriptor, 128-byte swizzle. */
__device__ __forceinline__ uint64_t smem_desc(uint32_t addr, uint32_t lead_bytes, uint32_t stride_bytes) {
    return (uint64_t(2) << 61) | (uint64_t(1) << 46) | (uint64_t(stride_bytes >> 4) << 32) |
           (uint64_t(lead_bytes >> 4) << 16) | uint64_t((addr & 0x3FFFFu) >> 4);
}
/** @brief Instruction descriptor, bf16 x bf16 -> fp32, ``m`` x ``n``; ``*_mn`` selects MN-major operands. */
__device__ __forceinline__ uint32_t idesc(uint32_t m, uint32_t n, uint32_t a_mn, uint32_t b_mn) {
    return ((m >> 4) << 24) | ((n >> 3) << 17) | (b_mn << 16) | (a_mn << 15) | (1u << 10) | (1u << 7) | (1u << 4);
}

/** Kernel parameters (by value, grid constant: the tensor maps are read from parameter space). */
struct Params {
    CUtensorMap tq, tk, tv, tdo; // [B, S, H, D] operands, box 128 rows x 64 columns
    CUtensorMap tkc, tvb;        // [B*H, N, D] chunk statistics
    CUtensorMap thb, tdhb;       // [B*H, D, D] bf16(h), bf16(taylor * dh)
    CUtensorMap tout;            // [B, S, H, D] forward output (the row term)
    CUtensorMap tdq, tdk, tdv;   // [B, S, H, D] results
    CUtensorMap tdhp;            // fp32 [B*H, MT * D, D] parts of dh, box 128 rows x 32 columns
    CUtensorMap tdkcp, tdvbp;    // fp32 [nsplit * B*H, N, D] parts of dkc / dvbar
    CUtensorMap tdqa, tdqr;      // single pass: fp32 [B*H, S, D] dQ accumulator, boxes of 128 and of 32 rows
    const uint8_t *q, *k, *v, *o, *dout;
    const float *lse;
    const int32_t *kept;
    const uint8_t *kc, *vbar;
    const float *h;
    const float *delta_in;
    uint8_t *dq, *dk, *dv;
    float *cb, *cd, *cv, *dh_part; // [B*H, MT * 128] per-row terms, see K1
    uint32_t *dhb, *hb;
    float *dkc_part, *dvb_part;
    float *dqacc;
    int32_t B, S, H, N, TQ, NS, MT, order2, nsplit, split, single;
    float scale2, out_scale, taylor;
};

struct Smem {
    alignas(1024) uint8_t x1[kTile]; // owner operands (K1: q, dO;  K3: k, v;  K3b: kc, vbar)
    alignas(1024) uint8_t x2[kTile];
    alignas(1024) uint8_t y1[2][kTile]; // visiting operands, two stages
    alignas(1024) uint8_t y2[2][kTile];
    alignas(16) uint64_t bar_sc; // issuer: scores of an item are in TMEM
    uint64_t bar_dp;             // issuer: dP of an item is in TMEM (and the previous item has accumulated)
    uint64_t bar_a1, bar_a2;     // issuer: the item's accumulations are done (its stage is free)
    uint64_t bar_ld;             // compute threads: the raw scores are in registers
    uint64_t bar_st;             // compute threads: the packed P / G are in TMEM
    uint64_t bar_x;              // one-off MMAs of the prologue / epilogue
    uint64_t tbar_x;             // TMA of the owner tiles
    uint64_t tbar_y1[2];         // TMA of a visiting stage, first / second operand
    uint64_t tbar_y2[2];
    uint32_t tmem_base;
    int32_t n_items;
    alignas(16) float colb[2][kRows]; // per-column exponent bias (base 2), per stage
    alignas(16) float cold[2][kRows]; // per-column additive term of dP, per stage
    float part[2][2][kRows];          // per-(half, row) partial sums
    float rowf[kRows];
    float vec[4][kD];
    uint32_t mask[kMaskWords];
    uint16_t items[kMaxItems];
};

/**
 * Shared memory of the single-pass program. One stage of the second visiting operand (dO) instead of two makes
 * room for the bf16 dS operand tile and the staging of the dQ reduce-adds (the limit is 227 KB). The items are
 * walked off the tile mask (``HalfTiles``) and the chunk's scatter vectors wait in registers.
 */
struct SmemF {
    alignas(1024) uint8_t x1[kTile]; // owner operands: k, v
    alignas(1024) uint8_t x2[kTile];
    alignas(1024) uint8_t y1[2][kTile];     // visiting q, two stages
    alignas(1024) uint8_t y2[kTile];        // visiting dO, one stage
    alignas(1024) uint8_t sg[kTile];        // bf16(dS) of the current item, written by the compute threads
    alignas(1024) uint8_t red[2 * kFPanel]; // dQ on its way out: one [32 rows x 32 columns] fp32 slot per compute warp
    alignas(16) uint64_t bar_sc;            // issuer: scores of an item are in TMEM
    uint64_t bar_dp;                        // issuer: dP of an item is in TMEM (the previous dQ has been taken out)
    uint64_t bar_a1, bar_a2;                // issuer: dk / dv of the item have accumulated (its q / dO stage is free)
    uint64_t bar_dq;                        // issuer: the item's dQ is in TMEM
    uint64_t bar_p;                         // compute threads: the packed P is in TMEM (over the raw scores)
    uint64_t bar_st;                        // compute threads: dS is in shared memory (and the raw dP in registers)
    uint64_t bar_dr;                        // compute threads: the item's dQ is in registers
    uint64_t bar_x;                         // one-off MMAs of the epilogue
    uint64_t tbar_x;                        // TMA of the owner tiles
    uint64_t tbar_y1[2];                    // TMA of a q stage
    uint64_t tbar_y2;                       // TMA of the dO stage
    uint32_t tmem_base;
    int32_t n_items;
    alignas(16) float colb[2][kRows];
    alignas(16) float cold[2][kRows];
    uint32_t mask[kMaskWords]; // the query tiles that keep the chunk
};
static_assert(sizeof(SmemF) <= 232448, "the single-pass program must fit the 227 KB shared-memory limit");

/**
 * The 128-row halves of the query tiles whose bit is set in ``mask``, in ascending order: 2 t, 2 t + 1, ...
 * The caller stops at the item count, so the missing second half of a short last tile is never asked for.
 */
struct HalfTiles {
    const uint32_t *mask;
    uint32_t bits;
    int w = 0, t = 0, half = 1;
    __device__ __forceinline__ explicit HalfTiles(const uint32_t *m) : mask(m), bits(m[0]) {}
    __device__ __forceinline__ int next() {
        if (half == 0) {
            half = 1;
            return 2 * t + 1;
        }
        while (bits == 0) {
            bits = mask[++w];
        }
        t = w * 32 + __ffs(int(bits)) - 1;
        bits &= bits - 1;
        half = 0;
        return 2 * t;
    }
};

/** @brief Both panels of a ``[B, S, H, D]`` tile (rows ``s0 ..``) -> a swizzled shared tile. One thread. */
__device__ __forceinline__ void
tma_tile_4d(const CUtensorMap *tmap, uint8_t *dst, uint64_t *bar, int s0, int h, int b) {
    mbar_expect_tx(bar, 2 * kPanel);
    tma_load_4d(tmap, dst, bar, 0, h, s0, b);
    tma_load_4d(tmap, dst + kPanel, bar, 64, h, s0, b);
}
/**
 * @brief A query tile (128 rows from ``s0``) and its two per-row terms (``colb``: the exponent bias, ``cold``:
 * the additive term of dP, 128 fp32 each from ``cb`` / ``cd`` at row ``g0`` of the padded per-row arrays) in one
 * phase of ``bar``. One thread.
 */
__device__ __forceinline__ void tma_tile_cols(const CUtensorMap *tmap,
                                              uint8_t *dst,
                                              uint64_t *bar,
                                              int s0,
                                              int h,
                                              int b,
                                              float *colb,
                                              float *cold,
                                              const float *cb,
                                              const float *cd,
                                              int64_t g0) {
    mbar_expect_tx(bar, 2 * kPanel + 2 * kRows * 4);
    tma_load_4d(tmap, dst, bar, 0, h, s0, b);
    tma_load_4d(tmap, dst + kPanel, bar, 64, h, s0, b);
    bulk_load(colb, cb + g0, kRows * 4, bar);
    bulk_load(cold, cd + g0, kRows * 4, bar);
}
/** @brief Both panels of a ``[B*H, R, D]`` tile (rows ``r0 ..``). One thread. */
__device__ __forceinline__ void tma_tile_3d(const CUtensorMap *tmap, uint8_t *dst, uint64_t *bar, int r0, int bh) {
    mbar_expect_tx(bar, 2 * kPanel);
    tma_load_3d(tmap, dst, bar, 0, r0, bh);
    tma_load_3d(tmap, dst + kPanel, bar, 64, r0, bh);
}

/** @brief Byte offset of 16-byte chunk ``ch`` (0..15) of row ``row`` inside a swizzled tile. */
__device__ __forceinline__ int tile_off(int row, int ch) {
    return (ch >> 3) * kPanel + row * 128 + (((ch & 7) ^ (row & 7)) << 4);
}

/**
 * @brief Byte offset of four fp32 (columns ``4 x ..`` of the 32-column panel ``s``) of row ``row`` in an fp32
 * ``[128, 128]`` tile kept as four swizzled panels, which is what a TMA box of 32 fp32 columns reads.
 *
 * Threads stage results one row per lane, 16 bytes at a time. In a plain row-major tile every lane of a warp
 * then hits the same four of the 32 shared-memory banks and the store takes 32 passes; with the swizzle eight
 * consecutive rows cover all banks and it takes four, the least 512 bytes can take.
 */
__device__ __forceinline__ int ftile_off(int row, int s, int x) {
    return s * kFPanel + row * 128 + ((x ^ (row & 7)) << 4);
}

__device__ __forceinline__ float dot8(uint4 a, uint4 b, float acc) {
    acc = fmaf(bf_lo(a.x), bf_lo(b.x), acc);
    acc = fmaf(bf_hi(a.x), bf_hi(b.x), acc);
    acc = fmaf(bf_lo(a.y), bf_lo(b.y), acc);
    acc = fmaf(bf_hi(a.y), bf_hi(b.y), acc);
    acc = fmaf(bf_lo(a.z), bf_lo(b.z), acc);
    acc = fmaf(bf_hi(a.z), bf_hi(b.z), acc);
    acc = fmaf(bf_lo(a.w), bf_lo(b.w), acc);
    acc = fmaf(bf_hi(a.w), bf_hi(b.w), acc);
    return acc;
}

// D[M x n] = A * B^T, both K-major tiles, K = 128
__device__ __forceinline__ void mma_kk(uint32_t d, const uint8_t *a, const uint8_t *b, int n, bool acc) {
    const uint32_t ab = smem_u32(a), bb = smem_u32(b), id = idesc(128, n, 0, 0);
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
        const uint32_t off = uint32_t(kk >> 2) * kPanel + uint32_t(kk & 3) * 32;
        mma_ss(d, smem_desc(ab + off, 16, 1024), smem_desc(bb + off, 16, 1024), id, acc || kk > 0);
    }
}
// D[M x 128] = A * B, A K-major, B MN-major (its rows are K), K = 128
__device__ __forceinline__ void mma_km(uint32_t d, const uint8_t *a, const uint8_t *b, bool acc) {
    const uint32_t ab = smem_u32(a), bb = smem_u32(b), id = idesc(128, 128, 0, 1);
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
        const uint32_t aoff = uint32_t(kk >> 2) * kPanel + uint32_t(kk & 3) * 32;
        mma_ss(d, smem_desc(ab + aoff, 16, 1024), smem_desc(bb + uint32_t(kk) * 2048, kPanel, 1024), id, acc || kk > 0);
    }
}
// D[128 x 128] = A^T * B, both MN-major (rows are K), K = 128
__device__ __forceinline__ void mma_mm(uint32_t d, const uint8_t *a, const uint8_t *b, bool acc) {
    const uint32_t ab = smem_u32(a), bb = smem_u32(b), id = idesc(128, 128, 1, 1);
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
        const uint32_t off = uint32_t(kk) * 2048;
        mma_ss(d, smem_desc(ab + off, kPanel, 1024), smem_desc(bb + off, kPanel, 1024), id, acc || kk > 0);
    }
}
// D[128 x 128] (+)= A * B: B MN-major (its rows are K, 16 per step); A is this item's packed P (``which`` 0) or
// G (``which`` 1), which the compute threads left over their own raw dP columns: K step kk lives at
// T_DP + 64 (kk / 4) + 32 which + 8 (kk % 4)
__device__ __forceinline__ void mma_pk(uint32_t d, uint32_t tm, int which, const uint8_t *b, int ksteps, bool acc) {
    const uint32_t bb = smem_u32(b), id = idesc(128, 128, 0, 1);
    for (int kk = 0; kk < ksteps; ++kk) {
        const uint32_t a_t = tm + T_DP + 64u * uint32_t(kk >> 2) + 32u * uint32_t(which) + 8u * uint32_t(kk & 3);
        mma_ts(d, a_t, smem_desc(bb + uint32_t(kk) * 2048, kPanel, 1024), id, acc || kk > 0);
    }
}

// D[128 x 128] (+)= A * B: A is the packed P the compute threads left over the first 32 of their own 64 raw
// columns at TMEM column ``a_base`` (K step kk at a_base + 64 (kk / 4) + 8 (kk % 4)); B MN-major
__device__ __forceinline__ void mma_tk(uint32_t d, uint32_t a_base, const uint8_t *b, bool acc) {
    const uint32_t bb = smem_u32(b), id = idesc(128, 128, 0, 1);
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
        const uint32_t a_t = a_base + 64u * uint32_t(kk >> 2) + 8u * uint32_t(kk & 3);
        mma_ts(d, a_t, smem_desc(bb + uint32_t(kk) * 2048, kPanel, 1024), id, acc || kk > 0);
    }
}

/**
 * @brief Phase A of an item, on this thread's 64 columns ``[64 g, 64 g + 64)``: the raw scores -> registers,
 * then ``P = exp2(SC * scale2 + rowb + colb[c])`` (in place). Returns the thread's sum of P.
 *
 * ``n32`` is how many of the thread's two 32-column chunks the item has (warp-uniform); ``plain`` items have
 * no per-column terms (a full kept chunk in the dq kernel).
 */
__device__ __forceinline__ float phase_a(uint32_t *s,
                                         uint32_t tm,
                                         int g,
                                         int n32,
                                         bool plain,
                                         const float *colb,
                                         float rowb,
                                         float scale2,
                                         uint64_t *bar_ld) {
#pragma unroll
    for (int cc = 0; cc < 2; ++cc) {
        if (cc < n32) {
            tmem_ld32(&s[32 * cc], tm + T_SC + 64 * g + 32 * cc);
        }
    }
    tmem_wait_ld();
    mbar_arrive(bar_ld); // the issuer may overwrite the raw scores with the next item's
    float psum = 0.f;
    if (plain) {
#pragma unroll
        for (int i = 0; i < 64; ++i) {
            s[i] = __float_as_uint(exp2f(fmaf(as_f(s[i]), scale2, rowb)));
        }
        return psum;
    }
#pragma unroll
    for (int cc = 0; cc < 2; ++cc) {
        if (cc < n32) {
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                const float pv = exp2f(fmaf(as_f(s[32 * cc + i]), scale2, rowb + colb[64 * g + 32 * cc + i]));
                s[32 * cc + i] = __float_as_uint(pv);
                psum += pv;
            }
        }
    }
    return psum;
}

/**
 * @brief Phase B: raw dP -> registers, ``G = P * (DP + rowd + cold[c])``, then the packed P (first 32 columns
 * of the thread's raw dP range) and G (last 32) go back to TMEM for the accumulation MMAs.
 */
__device__ __forceinline__ void
phase_b(const uint32_t *s, uint32_t tm, int g, int n32, bool plain, const float *cold, float rowd, bool need_p) {
    uint32_t d[64];
#pragma unroll
    for (int cc = 0; cc < 2; ++cc) {
        if (cc < n32) {
            tmem_ld32(&d[32 * cc], tm + T_DP + 64 * g + 32 * cc);
        }
    }
    tmem_wait_ld();
#pragma unroll
    for (int cc = 0; cc < 2; ++cc) {
        if (cc < n32) {
            uint32_t pg[16], pp[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int a    = 32 * cc + 2 * i;
                const float p0 = as_f(s[a]), p1 = as_f(s[a + 1]);
                const float t0 = plain ? rowd : rowd + cold[64 * g + a];
                const float t1 = plain ? rowd : rowd + cold[64 * g + a + 1];
                pg[i]          = pack2(p0 * (as_f(d[a]) + t0), p1 * (as_f(d[a + 1]) + t1));
                pp[i]          = pack2(p0, p1);
            }
            tmem_st16(tm + T_DP + 64 * g + 32 + 16 * cc, pg);
            if (need_p) {
                tmem_st16(tm + T_DP + 64 * g + 16 * cc, pp);
            }
        }
    }
    tmem_wait_st();
}

/**
 * @brief Phase A of the single-pass program: the raw scores -> registers, ``P = exp2(SC * scale2 + colb[c])``
 * (kept in ``s``), and the packed P straight back to TMEM over the first 32 of the thread's own raw score
 * columns, so the dV matmul can start while the thread goes on to dS.
 *
 * No row bias: a KV row past the end of the sequence has k = 0 (the TMA fills zeros), so whatever dS it gets
 * adds nothing to dq, and its rows of dk / dv are dropped by the store.
 */
__device__ __forceinline__ void phase_a_f(uint32_t *s, uint32_t tm, int g, const float *colb, float scale2) {
#pragma unroll
    for (int cc = 0; cc < 2; ++cc) { // 32 columns at a time keeps the live registers down
        uint32_t pp[16];
        tmem_ld32(&s[32 * cc], tm + T_SC + 64 * g + 32 * cc);
        tmem_wait_ld();
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int a     = 32 * cc + 4 * i;
            const float4 cb = *reinterpret_cast<const float4 *>(colb + 64 * g + a);
            const float p0  = exp2f(fmaf(as_f(s[a]), scale2, cb.x));
            const float p1  = exp2f(fmaf(as_f(s[a + 1]), scale2, cb.y));
            const float p2  = exp2f(fmaf(as_f(s[a + 2]), scale2, cb.z));
            const float p3  = exp2f(fmaf(as_f(s[a + 3]), scale2, cb.w));
            s[a]            = __float_as_uint(p0);
            s[a + 1]        = __float_as_uint(p1);
            s[a + 2]        = __float_as_uint(p2);
            s[a + 3]        = __float_as_uint(p3);
            pp[2 * i]       = pack2(p0, p1);
            pp[2 * i + 1]   = pack2(p2, p3);
        }
        tmem_st16(tm + T_SC + 64 * g + 16 * cc, pp);
    }
    tmem_wait_st();
}

/**
 * @brief Phase B of the single-pass program: raw dP -> registers, ``G = P * (DP + cold[c])``, and bf16(G) = dS
 * into the shared operand tile ``sg`` (row = TMEM lane: K-major for dK, MN-major for dQ).
 */
__device__ __forceinline__ void
phase_b_f(const uint32_t *s, uint32_t tm, int g, int row, const float *cold, uint8_t *sg) {
#pragma unroll
    for (int cc = 0; cc < 2; ++cc) { // 32 columns at a time keeps the live registers down
        uint32_t d[32];
        tmem_ld32(d, tm + T_DP + 64 * g + 32 * cc);
        tmem_wait_ld();
#pragma unroll
        for (int x = 0; x < 4; ++x) {
            const int a        = 8 * x;
            const uint32_t *sp = s + 32 * cc + a;
            const float4 c0    = *reinterpret_cast<const float4 *>(cold + 64 * g + 32 * cc + a);
            const float4 c1    = *reinterpret_cast<const float4 *>(cold + 64 * g + 32 * cc + a + 4);
            const uint32_t w0  = pack2(as_f(sp[0]) * (as_f(d[a]) + c0.x), as_f(sp[1]) * (as_f(d[a + 1]) + c0.y));
            const uint32_t w1  = pack2(as_f(sp[2]) * (as_f(d[a + 2]) + c0.z), as_f(sp[3]) * (as_f(d[a + 3]) + c0.w));
            const uint32_t w2  = pack2(as_f(sp[4]) * (as_f(d[a + 4]) + c1.x), as_f(sp[5]) * (as_f(d[a + 5]) + c1.y));
            const uint32_t w3  = pack2(as_f(sp[6]) * (as_f(d[a + 6]) + c1.z), as_f(sp[7]) * (as_f(d[a + 7]) + c1.w));
            *reinterpret_cast<uint4 *>(sg + tile_off(row, 8 * g + 4 * cc + x)) = make_uint4(w0, w1, w2, w3);
        }
    }
    fence_async_shared();
}

__device__ __forceinline__ bool mask_bit(const uint32_t *mask, int i) {
    return (mask[i >> 5] >> (i & 31)) & 1u;
}

// ------------------------------------------------------------------ K0: hb = bf16(h)

__global__ void k0_hb(const float *h, uint32_t *hb, int64_t pairs) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < pairs) {
        const float2 val = *reinterpret_cast<const float2 *>(h + 2 * idx);
        hb[idx]          = pack2(val.x, val.y);
    }
}

/** @brief ``vbar = bf16(fp32(vc) / L)``: the chunk mean of v from omni's chunk sum, two values per thread. */
__global__ void k0_vbar(const uint32_t *vc, uint32_t *vbar, int64_t pairs, int n_chunks, int seq) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < pairs) {
        const int chunk  = int((idx / (kD / 2)) % n_chunks);
        const float len  = float(min(kRows, seq - chunk * kRows));
        const uint32_t w = vc[idx];
        vbar[idx]        = pack2(bf_lo(w) / len, bf_hi(w) / len);
    }
}

// ------------------------------------------------------------------ K1: dq

__global__ void __launch_bounds__(kThreads, 1) k1_dq(const __grid_constant__ Params p) {
    extern __shared__ __align__(1024) uint8_t raw[];
    Smem &sm      = *reinterpret_cast<Smem *>(raw);
    const int tid = threadIdx.x, warp = tid >> 5;
    const bool comp = tid < kCompute; // compute thread: one TMEM row, 64 columns
    const int row = tid & 127, g = (tid >> 7) & 1;
    const int mt = blockIdx.x, bh = blockIdx.y;
    const int b = bh / p.H, hh = bh % p.H;
    const int m0 = mt * kRows, tile = mt >> 1;
    const int nq       = min(kRows, p.S - m0);
    const bool vrow    = comp && row < nq;
    const int64_t gi   = int64_t(bh) * p.S + m0 + row;
    const float *dl_in = p.delta_in;

    if (warp == 0) {
        tmem_alloc(&sm.tmem_base, kTmemCols);
        tmem_relinquish();
    }
    if (tid == kIssuer) {
        mbar_init(&sm.bar_sc, 1);
        mbar_init(&sm.bar_dp, 1);
        mbar_init(&sm.bar_a1, 1);
        mbar_init(&sm.bar_a2, 1);
        mbar_init(&sm.bar_ld, kCompute);
        mbar_init(&sm.bar_st, kCompute);
        mbar_init(&sm.bar_x, 1);
        mbar_init(&sm.tbar_x, (p.order2 ? 3 : 2) + (p.delta_in == nullptr ? 1 : 0));
        mbar_init(&sm.tbar_y1[0], 1);
        mbar_init(&sm.tbar_y1[1], 1);
        mbar_init(&sm.tbar_y2[0], 1);
        mbar_init(&sm.tbar_y2[1], 1);
    }
    if (tid < kMaskWords) {
        sm.mask[tid] = 0u;
    }
    __syncthreads();
    const uint32_t tm = sm.tmem_base;
    uint32_t ph_x     = 0;

    if (tid == kIssuer) {
        tma_tile_4d(&p.tq, sm.x1, &sm.tbar_x, m0, hh, b);
        tma_tile_4d(&p.tdo, sm.x2, &sm.tbar_x, m0, hh, b);
        if (p.order2) {
            tma_tile_3d(&p.thb, sm.y1[1], &sm.tbar_x, 0, bh); // bf16(h) borrows stage 1 for the prologue
        }
        if (dl_in == nullptr) {
            tma_tile_4d(&p.tout, sm.y2[1], &sm.tbar_x, m0, hh, b); // and the forward output, for the row term
        }
    }
    if (comp) {
        for (int s = tid; s < p.NS; s += kCompute) {
            const int id = p.kept[(int64_t(bh) * p.TQ + tile) * p.NS + s];
            if (id >= 0 && id < p.N) {
                atomicOr(&sm.mask[id >> 5], 1u << (id & 31));
            }
        }
    }
    __syncthreads();

    // items: the tile's kept chunks ascending (exact), then blocks of 128 chunks as virtual tokens (bit 15)
    if (tid == kIssuer) {
        int n = 0;
        for (int w = 0; w < (p.single ? 0 : (p.N + 31) >> 5); ++w) { // single pass: the exact half is K3F's
            uint32_t bits = sm.mask[w];
            while (bits) {
                sm.items[n++] = uint16_t(w * 32 + __ffs(int(bits)) - 1);
                bits &= bits - 1;
            }
        }
        for (int n0 = 0; n0 < p.N; n0 += kRows) {
            sm.items[n++] = uint16_t(0x8000 | (n0 / kRows));
        }
        sm.n_items = n;
    }
    __syncthreads();
    const int n_items = sm.n_items;
    auto is_virtual   = [&](int i) { return (sm.items[i] & 0x8000) != 0; };
    auto first_row    = [&](int i) { return int(sm.items[i] & 0x7fff) * kRows; }; // KV row, or chunk for a block
    auto ncols_of     = [&](int i) { return is_virtual(i) ? ((min(kRows, p.N - first_row(i)) + 31) & ~31) : kRows; };
    auto issue_y1     = [&](int i, int st) {
        if (is_virtual(i)) {
            tma_tile_3d(&p.tkc, sm.y1[st], &sm.tbar_y1[st], first_row(i), bh);
        } else {
            tma_tile_4d(&p.tk, sm.y1[st], &sm.tbar_y1[st], first_row(i), hh, b);
        }
    };
    auto issue_y2 = [&](int i, int st) {
        if (is_virtual(i)) {
            tma_tile_3d(&p.tvb, sm.y2[st], &sm.tbar_y2[st], first_row(i), bh);
        } else {
            tma_tile_4d(&p.tv, sm.y2[st], &sm.tbar_y2[st], first_row(i), hh, b);
        }
    };
    auto set_cols = [&](int i, int st) { // the 128 threads of the second column half, one column each
        const int c  = tid - kRows;
        const int r0 = first_row(i);
        float cb     = PISA_NEG_INF;
        if (is_virtual(i)) {
            const int n = r0 + c;
            if (n < p.N && !mask_bit(sm.mask, n)) {
                cb = log2f(float(min(kRows, p.S - n * kRows)));
            }
        } else if (r0 + c < p.S) {
            cb = 0.f;
        }
        sm.colb[st][c] = cb;
        sm.cold[st][c] = 0.f;
    };

    if (tid == kLoader) {
        issue_y1(0, 0);
        issue_y2(0, 0);
    }
    if (comp && tid >= kRows) {
        set_cols(0, 0);
    }
    mbar_wait(&sm.tbar_x, 0);

    // this thread's 64 columns of its dO row (kept for the order-2 row term) and the row term delta = dO . O
    uint4 dov[8];
    if (comp) {
        float dpart = 0.f;
#pragma unroll
        for (int ch = 0; ch < 8; ++ch) {
            dov[ch] = *reinterpret_cast<const uint4 *>(sm.x2 + tile_off(row, g * 8 + ch));
            if (dl_in == nullptr) {
                dpart = dot8(dov[ch], *reinterpret_cast<const uint4 *>(sm.y2[1] + tile_off(row, g * 8 + ch)), dpart);
            }
        }
        sm.part[0][g][row] = dpart;
    }

    // order 2: R = q h -> c_i = taylor * dO_i . R_i ;  E = dO h^T stays in TMEM for the epilogue
    float cpart = 0.f;
    if (p.order2) {
        if (tid == kIssuer) {
            mma_km(tm, sm.x1, sm.y1[1], false);
            mma_kk(tm + T_A2, sm.x2, sm.y1[1], 128, false);
            mma_commit(&sm.bar_x);
        }
        mbar_wait(&sm.bar_x, ph_x);
        ph_x ^= 1;
        if (comp) {
            uint32_t r[64];
            tmem_ld32(r, tm + 64 * g);
            tmem_ld32(r + 32, tm + 64 * g + 32);
            tmem_wait_ld();
#pragma unroll
            for (int ch = 0; ch < 8; ++ch) {
                const uint4 a = dov[ch];
                cpart         = fmaf(bf_lo(a.x), as_f(r[ch * 8 + 0]), cpart);
                cpart         = fmaf(bf_hi(a.x), as_f(r[ch * 8 + 1]), cpart);
                cpart         = fmaf(bf_lo(a.y), as_f(r[ch * 8 + 2]), cpart);
                cpart         = fmaf(bf_hi(a.y), as_f(r[ch * 8 + 3]), cpart);
                cpart         = fmaf(bf_lo(a.z), as_f(r[ch * 8 + 4]), cpart);
                cpart         = fmaf(bf_hi(a.z), as_f(r[ch * 8 + 5]), cpart);
                cpart         = fmaf(bf_lo(a.w), as_f(r[ch * 8 + 6]), cpart);
                cpart         = fmaf(bf_hi(a.w), as_f(r[ch * 8 + 7]), cpart);
            }
        }
    }
    if (comp) {
        sm.part[1][g][row] = cpart;
    }
    __syncthreads(); // every thread holds R before the first scores overwrite it; stage 1 is free again
    float delta = 0.f, cval = 0.f, rowb = PISA_NEG_INF, gsum = 0.f;
    if (comp) {
        delta = vrow ? (dl_in ? dl_in[gi] : sm.part[0][0][row] + sm.part[0][1][row]) : 0.f;
        cval  = p.order2 ? p.taylor * (sm.part[1][0][row] + sm.part[1][1][row]) : 0.f;
        rowb  = vrow ? -(p.lse[gi] * kLog2e) : PISA_NEG_INF;
    }

    // ---- the pipeline. Tensor-core order per item i:  SC(i+1) | A(i) | DP(i+1)
    if (tid == kIssuer) {
        mbar_wait(&sm.tbar_y1[0], 0);
        mma_kk(tm + T_SC, sm.x1, sm.y1[0], ncols_of(0), false);
        mma_commit(&sm.bar_sc);
        mbar_wait(&sm.tbar_y2[0], 0);
        mma_kk(tm + T_DP, sm.x2, sm.y2[0], ncols_of(0), false);
        mma_commit(&sm.bar_dp);
        for (int i = 0; i < n_items; ++i) {
            const int st    = i & 1;
            const bool more = i + 1 < n_items;
            if (more) {
                mbar_wait(&sm.bar_ld, st); // the raw scores of item i are in registers
                mbar_wait(&sm.tbar_y1[st ^ 1], ((i + 1) >> 1) & 1);
                mma_kk(tm + T_SC, sm.x1, sm.y1[st ^ 1], ncols_of(i + 1), false);
                mma_commit(&sm.bar_sc);
            }
            mbar_wait(&sm.bar_st, st); // the packed dS of item i is in TMEM
            mma_pk(tm + T_A1, tm, 1, sm.y1[st], ncols_of(i) / 16, i > 0);
            mma_commit(&sm.bar_a1);
            if (more) {
                mbar_wait(&sm.tbar_y2[st ^ 1], ((i + 1) >> 1) & 1);
                mma_kk(tm + T_DP, sm.x2, sm.y2[st ^ 1], ncols_of(i + 1), false);
                mma_commit(&sm.bar_dp);
            }
        }
    } else if (tid == kLoader) {
        if (n_items > 1) {
            issue_y1(1, 1);
            issue_y2(1, 1);
        }
        for (int i = 0; i + 2 < n_items; ++i) { // item i has accumulated: its stage takes item i + 2
            mbar_wait(&sm.bar_a1, i & 1);
            issue_y1(i + 2, i & 1);
            issue_y2(i + 2, i & 1);
        }
    } else if (comp) {
        for (int i = 0; i < n_items; ++i) {
            const int st     = i & 1;
            const int n32    = max(0, min(2, (ncols_of(i) - 64 * g + 31) >> 5));
            const bool plain = !is_virtual(i) && first_row(i) + kRows <= p.S; // a full kept chunk: no column terms
            if (i + 1 < n_items && tid >= kRows) {
                set_cols(i + 1, st ^ 1); // that stage's previous values were last read in item i - 1
            }
            mbar_wait(&sm.bar_sc, st);
            uint32_t s[64];
            const float ps = phase_a(s, tm, g, n32, plain, sm.colb[st], rowb, p.scale2, &sm.bar_ld);
            if (is_virtual(i)) {
                gsum += ps;
            }
            mbar_wait(&sm.bar_dp, st);
            phase_b(s, tm, g, n32, plain, sm.cold[st], is_virtual(i) ? cval - delta : -delta, false);
            mbar_arrive(&sm.bar_st);
            mbar_wait(&sm.bar_st, st);
        }
    }
    mbar_wait(&sm.bar_a1, (n_items - 1) & 1);
    __syncthreads();

    // epilogue: dq = out_scale * acc + taylor * gamma * (dO h^T)
    if (comp) {
        sm.part[0][g][row] = gsum;
    }
    __syncthreads();
    float gamma = 0.f;
    if (comp) {
        gamma          = sm.part[0][0][row] + sm.part[0][1][row];
        const float tg = p.taylor * gamma;
#pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
            const int c0 = 64 * g + 32 * cc;
            uint32_t a[32], e[32], o[16];
            tmem_ld32(a, tm + T_A1 + c0);
            if (p.order2) {
                tmem_ld32(e, tm + T_A2 + c0);
            }
            tmem_wait_ld();
            if (p.single) {
                // the tile's start value of the fp32 dQ accumulator, before the output scale: the virtual
                // tokens' part plus the order-2 term. K3F adds the kept chunks, K4 scales and rounds.
                const float tgo = tg / p.out_scale;
#pragma unroll
                for (int x = 0; x < 8; ++x) {
                    float4 val =
                        make_float4(as_f(a[4 * x]), as_f(a[4 * x + 1]), as_f(a[4 * x + 2]), as_f(a[4 * x + 3]));
                    if (p.order2) {
                        val.x = fmaf(tgo, as_f(e[4 * x]), val.x);
                        val.y = fmaf(tgo, as_f(e[4 * x + 1]), val.y);
                        val.z = fmaf(tgo, as_f(e[4 * x + 2]), val.z);
                        val.w = fmaf(tgo, as_f(e[4 * x + 3]), val.w);
                    }
                    *reinterpret_cast<float4 *>(sm.y1[0] + ftile_off(row, 2 * g + cc, x)) = val; // over both stages
                }
                continue;
            }
#pragma unroll
            for (int x = 0; x < 16; ++x) {
                float v0 = as_f(a[2 * x]) * p.out_scale;
                float v1 = as_f(a[2 * x + 1]) * p.out_scale;
                if (p.order2) {
                    v0 = fmaf(tg, as_f(e[2 * x]), v0);
                    v1 = fmaf(tg, as_f(e[2 * x + 1]), v1);
                }
                o[x] = pack2(v0, v1);
            }
#pragma unroll
            for (int x = 0; x < 4; ++x) {
                *reinterpret_cast<uint4 *>(sm.y1[0] + tile_off(row, 8 * g + 4 * cc + x)) =
                    make_uint4(o[4 * x], o[4 * x + 1], o[4 * x + 2], o[4 * x + 3]);
            }
        }
        if (g == 0) { // the row's terms for the dK / dV programs, all 128 rows of the tile
            const int64_t gp = (int64_t(bh) * p.MT + mt) * kRows + row;
            p.cb[gp]         = rowb; // -lse * log2(e); -inf past the end of the sequence
            p.cd[gp]         = vrow ? -delta : 0.f;
            p.cv[gp]         = vrow ? cval - delta : 0.f;
        }
    }

    // order 2: this tile's part of dh = sum_i gamma_i q_i dO_i^T (taylor is applied by the reduce kernel)
    if (comp && g == 0) {
        sm.rowf[row] = gamma;
    }
    fence_async_shared();
    __syncthreads();
    if (tid == kIssuer) {
        if (p.single) {
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                tma_store_3d(&p.tdqa, sm.y1[0] + s * kFPanel, 32 * s, m0, bh);
            }
        } else {
            tma_store_4d(&p.tdq, sm.y1[0], 0, hh, m0, b);
            tma_store_4d(&p.tdq, sm.y1[0] + kPanel, 64, hh, m0, b);
        }
    }
    if (p.order2) {
        if (comp) {
            for (int c = tid; c < kRows * 16; c += kCompute) {
                const int r_ = c >> 4, ch = c & 15;
                uint4 *ptr      = reinterpret_cast<uint4 *>(sm.x1 + tile_off(r_, ch));
                const uint4 val = *ptr;
                const float gm  = sm.rowf[r_];
                *ptr            = make_uint4(pack2(bf_lo(val.x) * gm, bf_hi(val.x) * gm),
                                             pack2(bf_lo(val.y) * gm, bf_hi(val.y) * gm),
                                             pack2(bf_lo(val.z) * gm, bf_hi(val.z) * gm),
                                             pack2(bf_lo(val.w) * gm, bf_hi(val.w) * gm));
            }
        }
        fence_async_shared();
        __syncthreads();
        if (tid == kIssuer) {
            mma_mm(tm, sm.x1, sm.x2, false);
            mma_commit(&sm.bar_x);
        }
        mbar_wait(&sm.bar_x, ph_x);
        ph_x ^= 1;
        if (comp) {
#pragma unroll
            for (int cc = 0; cc < 2; ++cc) {
                const int c0 = 64 * g + 32 * cc;
                uint32_t a[32];
                tmem_ld32(a, tm + c0);
                tmem_wait_ld();
#pragma unroll
                for (int x = 0; x < 8; ++x) { // fp32 [128, 128] over both stages
                    *reinterpret_cast<uint4 *>(sm.y2[0] + ftile_off(row, 2 * g + cc, x)) =
                        make_uint4(a[4 * x], a[4 * x + 1], a[4 * x + 2], a[4 * x + 3]);
                }
            }
        }
        fence_async_shared();
        __syncthreads();
        if (tid == kIssuer) {
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                tma_store_3d(&p.tdhp, sm.y2[0] + s * kFPanel, 32 * s, mt * kD, bh);
            }
        }
    }
    if (tid == kIssuer) {
        bulk_commit_wait();
    }
    __syncthreads();
    if (warp == 0) {
        tmem_dealloc(tm, kTmemCols);
    }
}

// ------------------------------------------------------------------ K2: dh reduce

/** @brief ``dhb[bh] = bf16(taylor * sum_mt part[bh, mt])``, tiles in ascending order. */
__global__ void k2_dh(const float *part, uint32_t *dhb, int64_t pairs, int mt_count, float taylor) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= pairs) {
        return;
    }
    const int64_t per_head = int64_t(kD) * kD / 2;
    const int64_t bh = idx / per_head, rem = idx % per_head;
    const float *src = part + bh * mt_count * kD * kD + 2 * rem;
    float s0 = 0.f, s1 = 0.f;
    for (int mt = 0; mt < mt_count; ++mt) {
        const float2 val = *reinterpret_cast<const float2 *>(src + int64_t(mt) * kD * kD);
        s0 += val.x;
        s1 += val.y;
    }
    dhb[idx] = pack2(s0 * taylor, s1 * taylor);
}

// ------------------------------------------------------------------ K3b: virtual-token dK / dV

__global__ void __launch_bounds__(kThreads, 1) k3b_dkcv(const __grid_constant__ Params p) {
    extern __shared__ __align__(1024) uint8_t raw[];
    Smem &sm      = *reinterpret_cast<Smem *>(raw);
    const int tid = threadIdx.x, warp = tid >> 5;
    const bool comp = tid < kCompute; // compute thread: one TMEM row, 64 columns
    const int row = tid & 127, g = (tid >> 7) & 1;
    const int n0 = blockIdx.x * kRows, bh = blockIdx.y, sp = blockIdx.z;
    const int b = bh / p.H, hh = bh % p.H;
    const int nc    = min(kRows, p.N - n0);
    const int n     = n0 + row;
    const bool vrow = comp && row < nc;

    if (warp == 0) {
        tmem_alloc(&sm.tmem_base, kTmemCols);
        tmem_relinquish();
    }
    if (tid == kIssuer) {
        mbar_init(&sm.bar_sc, 1);
        mbar_init(&sm.bar_dp, 1);
        mbar_init(&sm.bar_a1, 1);
        mbar_init(&sm.bar_a2, 1);
        mbar_init(&sm.bar_ld, kCompute);
        mbar_init(&sm.bar_st, kCompute);
        mbar_init(&sm.bar_x, 1);
        mbar_init(&sm.tbar_x, 2);
        mbar_init(&sm.tbar_y1[0], 1);
        mbar_init(&sm.tbar_y1[1], 1);
        mbar_init(&sm.tbar_y2[0], 1);
        mbar_init(&sm.tbar_y2[1], 1);
    }
    __syncthreads();
    const uint32_t tm = sm.tmem_base;

    // items: the 128-row query tiles of this program's slice
    const int mt_lo = sp * p.split, n_items = min(p.MT, mt_lo + p.split) - mt_lo;
    auto issue_y1 = [&](int i, int st) { tma_tile_4d(&p.tq, sm.y1[st], &sm.tbar_y1[st], (mt_lo + i) * kRows, hh, b); };
    auto issue_y2 = [&](int i, int st) { tma_tile_4d(&p.tdo, sm.y2[st], &sm.tbar_y2[st], (mt_lo + i) * kRows, hh, b); };
    auto set_cols = [&](int i, int st) { // the 128 threads of the second column half, one column each
        const int c      = tid - kRows;
        const int64_t gp = (int64_t(bh) * p.MT + mt_lo + i) * kRows + c;
        sm.colb[st][c]   = p.cb[gp]; // -lse * log2(e)
        sm.cold[st][c]   = p.cv[gp]; // c - delta
    };
    if (tid == kIssuer) {
        tma_tile_3d(&p.tkc, sm.x1, &sm.tbar_x, n0, bh);
        tma_tile_3d(&p.tvb, sm.x2, &sm.tbar_x, n0, bh);
    }
    if (tid == kLoader) {
        issue_y1(0, 0);
        issue_y2(0, 0);
        if (n_items > 1) {
            issue_y1(1, 1);
            issue_y2(1, 1);
        }
    }
    if (comp && tid >= kRows) {
        set_cols(0, 0);
    }
    const float log2l = vrow ? log2f(float(min(kRows, p.S - n * kRows))) : 0.f;
    auto row_bias     = [&](int tile) { // this row's chunk is a virtual token for the tile unless the tile keeps it
        if (!vrow) {
            return PISA_NEG_INF;
        }
        const int32_t *kr = p.kept + (int64_t(bh) * p.TQ + tile) * p.NS;
        bool kept_n       = false;
        for (int s = 0; s < p.NS; ++s) {
            kept_n |= kr[s] == n;
        }
        return kept_n ? PISA_NEG_INF : log2l;
    };
    mbar_wait(&sm.tbar_x, 0);
    __syncthreads();

    // ---- the pipeline. Tensor-core order per item i:  SC(i+1) | A1(i) A2(i) | DP(i+1)
    if (tid == kIssuer) {
        mbar_wait(&sm.tbar_y1[0], 0);
        mma_kk(tm + T_SC, sm.x1, sm.y1[0], kRows, false);
        mma_commit(&sm.bar_sc);
        mbar_wait(&sm.tbar_y2[0], 0);
        mma_kk(tm + T_DP, sm.x2, sm.y2[0], kRows, false);
        mma_commit(&sm.bar_dp);
        for (int i = 0; i < n_items; ++i) {
            const int st    = i & 1;
            const bool more = i + 1 < n_items;
            if (more) {
                mbar_wait(&sm.bar_ld, st);
                mbar_wait(&sm.tbar_y1[st ^ 1], ((i + 1) >> 1) & 1);
                mma_kk(tm + T_SC, sm.x1, sm.y1[st ^ 1], kRows, false);
                mma_commit(&sm.bar_sc);
            }
            mbar_wait(&sm.bar_st, st);
            mma_pk(tm + T_A1, tm, 1, sm.y1[st], 8, i > 0); // dkc += dz^T q
            mma_commit(&sm.bar_a1);
            mma_pk(tm + T_A2, tm, 0, sm.y2[st], 8, i > 0); // dvbar += Pt^T dO
            mma_commit(&sm.bar_a2);
            if (more) {
                mbar_wait(&sm.tbar_y2[st ^ 1], ((i + 1) >> 1) & 1);
                mma_kk(tm + T_DP, sm.x2, sm.y2[st ^ 1], kRows, false);
                mma_commit(&sm.bar_dp);
            }
        }
    } else if (tid == kLoader) {
        for (int i = 0; i + 2 < n_items; ++i) {
            mbar_wait(&sm.bar_a1, i & 1);
            issue_y1(i + 2, i & 1);
            mbar_wait(&sm.bar_a2, i & 1);
            issue_y2(i + 2, i & 1);
        }
    } else if (comp) {
        int tile_cur = -1;
        float rowb   = PISA_NEG_INF;
        for (int i = 0; i < n_items; ++i) {
            const int st = i & 1;
            if (((mt_lo + i) >> 1) != tile_cur) {
                tile_cur = (mt_lo + i) >> 1;
                rowb     = row_bias(tile_cur);
            }
            if (i + 1 < n_items && tid >= kRows) {
                set_cols(i + 1, st ^ 1);
            }
            mbar_wait(&sm.bar_sc, st);
            uint32_t s[64];
            phase_a(s, tm, g, 2, false, sm.colb[st], rowb, p.scale2, &sm.bar_ld);
            mbar_wait(&sm.bar_dp, st);
            phase_b(s, tm, g, 2, false, sm.cold[st], 0.f, true);
            mbar_arrive(&sm.bar_st);
            mbar_wait(&sm.bar_st, st);
        }
    }
    mbar_wait(&sm.bar_a2, (n_items - 1) & 1);
    __syncthreads();

    if (comp) { // fp32 [128, 128] each, over both stages of y1 / y2
#pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
            const int c0 = 64 * g + 32 * cc;
            uint32_t a[32], c[32];
            tmem_ld32(a, tm + T_A1 + c0);
            tmem_ld32(c, tm + T_A2 + c0);
            tmem_wait_ld();
#pragma unroll
            for (int x = 0; x < 8; ++x) {
                const int off                               = ftile_off(row, 2 * g + cc, x);
                *reinterpret_cast<float4 *>(sm.y1[0] + off) = make_float4(as_f(a[4 * x]) * p.out_scale,
                                                                          as_f(a[4 * x + 1]) * p.out_scale,
                                                                          as_f(a[4 * x + 2]) * p.out_scale,
                                                                          as_f(a[4 * x + 3]) * p.out_scale);
                *reinterpret_cast<uint4 *>(sm.y2[0] + off) =
                    make_uint4(c[4 * x], c[4 * x + 1], c[4 * x + 2], c[4 * x + 3]);
            }
        }
    }
    fence_async_shared();
    __syncthreads();
    if (tid == kIssuer) {
#pragma unroll
        for (int s = 0; s < 4; ++s) { // rows past the last chunk are dropped
            tma_store_3d(&p.tdkcp, sm.y1[0] + s * kFPanel, 32 * s, n0, sp * p.B * p.H + bh);
            tma_store_3d(&p.tdvbp, sm.y2[0] + s * kFPanel, 32 * s, n0, sp * p.B * p.H + bh);
        }
        bulk_commit_wait();
    }
    __syncthreads();
    if (warp == 0) {
        tmem_dealloc(tm, kTmemCols);
    }
}

// ------------------------------------------------------------------ K3: exact dK / dV + scatter

__global__ void __launch_bounds__(kThreads, 1) k3_dkdv(const __grid_constant__ Params p) {
    extern __shared__ __align__(1024) uint8_t raw[];
    Smem &sm      = *reinterpret_cast<Smem *>(raw);
    const int tid = threadIdx.x, warp = tid >> 5;
    const bool comp = tid < kCompute; // compute thread: one TMEM row, 64 columns
    const int row = tid & 127, g = (tid >> 7) & 1;
    const int j = blockIdx.x, bh = blockIdx.y;
    const int b = bh / p.H, hh = bh % p.H;
    const int nk    = min(kRows, p.S - j * kRows);
    const bool vrow = comp && row < nk;

    if (warp == 0) {
        tmem_alloc(&sm.tmem_base, kTmemCols);
        tmem_relinquish();
    }
    if (tid == kIssuer) {
        mbar_init(&sm.bar_sc, 1);
        mbar_init(&sm.bar_dp, 1);
        mbar_init(&sm.bar_a1, 1);
        mbar_init(&sm.bar_a2, 1);
        mbar_init(&sm.bar_ld, kCompute);
        mbar_init(&sm.bar_st, kCompute);
        mbar_init(&sm.bar_x, 1);
        mbar_init(&sm.tbar_x, 2);
        mbar_init(&sm.tbar_y1[0], 1);
        mbar_init(&sm.tbar_y1[1], 1);
        mbar_init(&sm.tbar_y2[0], 1);
        mbar_init(&sm.tbar_y2[1], 1);
    }
    if (tid < kMaskWords) {
        sm.mask[tid] = 0u;
    }
    __syncthreads();
    const uint32_t tm = sm.tmem_base;

    if (tid == kIssuer) {
        tma_tile_4d(&p.tk, sm.x1, &sm.tbar_x, j * kRows, hh, b);
        tma_tile_4d(&p.tv, sm.x2, &sm.tbar_x, j * kRows, hh, b);
    }
    if (comp) {
        // the query tiles that keep chunk j
        for (int idx = tid; idx < p.TQ * p.NS; idx += kCompute) {
            if (p.kept[int64_t(bh) * p.TQ * p.NS + idx] == j) {
                const int t = idx / p.NS;
                atomicOr(&sm.mask[t >> 5], 1u << (t & 31));
            }
        }
        // the chunk's scatter vectors: dkc_j / L, dvbar_j / L (partials in split order), kc_j, vbar_j
        if (tid < kD) {
            float a = 0.f, c = 0.f;
            for (int sp = 0; sp < p.nsplit; ++sp) {
                const int64_t off = ((int64_t(sp) * p.B * p.H + bh) * p.N + j) * kD + tid;
                a += p.dkc_part[off];
                c += p.dvb_part[off];
            }
            const float inv_l = 1.f / float(nk);
            sm.vec[0][tid]    = a * inv_l;
            sm.vec[1][tid]    = c * inv_l;
            const int64_t co  = (int64_t(bh) * p.N + j) * kD + tid;
            sm.vec[2][tid]    = bf_lo(uint32_t(reinterpret_cast<const uint16_t *>(p.kc)[co]));
            sm.vec[3][tid]    = bf_lo(uint32_t(reinterpret_cast<const uint16_t *>(p.vbar)[co]));
        }
    }
    __syncthreads();

    // items: the 128-row halves of every query tile that keeps chunk j, ascending
    if (tid == kIssuer) {
        int n = 0;
        for (int t = 0; t < p.TQ; ++t) {
            if (mask_bit(sm.mask, t)) {
                sm.items[n++] = uint16_t(2 * t);
                if ((2 * t + 1) * kRows < p.S) {
                    sm.items[n++] = uint16_t(2 * t + 1);
                }
            }
        }
        sm.n_items = n;
    }
    __syncthreads();
    const int n_items = sm.n_items;
    auto issue_y1     = [&](int i, int st) {
        tma_tile_4d(&p.tq, sm.y1[st], &sm.tbar_y1[st], int(sm.items[i]) * kRows, hh, b);
    };
    auto issue_y2 = [&](int i, int st) {
        tma_tile_4d(&p.tdo, sm.y2[st], &sm.tbar_y2[st], int(sm.items[i]) * kRows, hh, b);
    };
    auto set_cols = [&](int i, int st) { // the 128 threads of the second column half, one column each
        const int c      = tid - kRows;
        const int64_t gp = (int64_t(bh) * p.MT + int(sm.items[i])) * kRows + c;
        sm.colb[st][c]   = p.cb[gp]; // -lse * log2(e)
        sm.cold[st][c]   = p.cd[gp]; // -delta
    };
    if (n_items > 0) {
        if (tid == kLoader) {
            issue_y1(0, 0);
            issue_y2(0, 0);
            if (n_items > 1) {
                issue_y1(1, 1);
                issue_y2(1, 1);
            }
        }
        if (comp && tid >= kRows) {
            set_cols(0, 0);
        }
    }
    mbar_wait(&sm.tbar_x, 0);
    __syncthreads();

    // ---- the pipeline. Tensor-core order per item i:  SC(i+1) | A1(i) A2(i) | DP(i+1)
    if (n_items > 0) {
        if (tid == kIssuer) {
            mbar_wait(&sm.tbar_y1[0], 0);
            mma_kk(tm + T_SC, sm.x1, sm.y1[0], kRows, false);
            mma_commit(&sm.bar_sc);
            mbar_wait(&sm.tbar_y2[0], 0);
            mma_kk(tm + T_DP, sm.x2, sm.y2[0], kRows, false);
            mma_commit(&sm.bar_dp);
            for (int i = 0; i < n_items; ++i) {
                const int st    = i & 1;
                const bool more = i + 1 < n_items;
                if (more) {
                    mbar_wait(&sm.bar_ld, st);
                    mbar_wait(&sm.tbar_y1[st ^ 1], ((i + 1) >> 1) & 1);
                    mma_kk(tm + T_SC, sm.x1, sm.y1[st ^ 1], kRows, false);
                    mma_commit(&sm.bar_sc);
                }
                mbar_wait(&sm.bar_st, st);
                mma_pk(tm + T_A1, tm, 1, sm.y1[st], 8, i > 0); // dk += dS^T q
                mma_commit(&sm.bar_a1);
                mma_pk(tm + T_A2, tm, 0, sm.y2[st], 8, i > 0); // dv += P^T dO
                mma_commit(&sm.bar_a2);
                if (more) {
                    mbar_wait(&sm.tbar_y2[st ^ 1], ((i + 1) >> 1) & 1);
                    mma_kk(tm + T_DP, sm.x2, sm.y2[st ^ 1], kRows, false);
                    mma_commit(&sm.bar_dp);
                }
            }
        } else if (tid == kLoader) {
            for (int i = 0; i + 2 < n_items; ++i) {
                mbar_wait(&sm.bar_a1, i & 1);
                issue_y1(i + 2, i & 1);
                mbar_wait(&sm.bar_a2, i & 1);
                issue_y2(i + 2, i & 1);
            }
        } else if (comp) {
            const float rowb = vrow ? 0.f : PISA_NEG_INF;
            for (int i = 0; i < n_items; ++i) {
                const int st = i & 1;
                if (i + 1 < n_items && tid >= kRows) {
                    set_cols(i + 1, st ^ 1);
                }
                mbar_wait(&sm.bar_sc, st);
                uint32_t s[64];
                phase_a(s, tm, g, 2, false, sm.colb[st], rowb, p.scale2, &sm.bar_ld);
                mbar_wait(&sm.bar_dp, st);
                phase_b(s, tm, g, 2, false, sm.cold[st], 0.f, true);
                mbar_arrive(&sm.bar_st);
                mbar_wait(&sm.bar_st, st);
            }
        }
        mbar_wait(&sm.bar_a2, (n_items - 1) & 1);
    }
    __syncthreads();

    // scatter: dk += dkc_j / L + (v - vbar_j) dh^T ; dv += dvbar_j / L + (k - kc_j) dh
    if (p.order2) {
        if (tid == kLoader) { // bf16(taylor * dh) into stage 0, idle now
            tma_tile_3d(&p.tdhb, sm.y1[0], &sm.tbar_y1[0], 0, bh);
        }
        if (comp) {
            for (int c_ = tid; c_ < kRows * 16; c_ += kCompute) {
                const int r_ = c_ >> 4, ch = c_ & 15, d0 = ch * 8;
                uint4 *pk     = reinterpret_cast<uint4 *>(sm.x1 + tile_off(r_, ch));
                uint4 *pv     = reinterpret_cast<uint4 *>(sm.x2 + tile_off(r_, ch));
                const uint4 a = *pk, c = *pv;
                const float *kcj = sm.vec[2] + d0, *vbj = sm.vec[3] + d0;
                *pk = make_uint4(pack2(bf_lo(a.x) - kcj[0], bf_hi(a.x) - kcj[1]),
                                 pack2(bf_lo(a.y) - kcj[2], bf_hi(a.y) - kcj[3]),
                                 pack2(bf_lo(a.z) - kcj[4], bf_hi(a.z) - kcj[5]),
                                 pack2(bf_lo(a.w) - kcj[6], bf_hi(a.w) - kcj[7]));
                *pv = make_uint4(pack2(bf_lo(c.x) - vbj[0], bf_hi(c.x) - vbj[1]),
                                 pack2(bf_lo(c.y) - vbj[2], bf_hi(c.y) - vbj[3]),
                                 pack2(bf_lo(c.z) - vbj[4], bf_hi(c.z) - vbj[5]),
                                 pack2(bf_lo(c.w) - vbj[6], bf_hi(c.w) - vbj[7]));
            }
        }
        fence_async_shared();
        __syncthreads();
        if (tid == kIssuer) {
            mbar_wait(&sm.tbar_y1[0], ((n_items + 1) >> 1) & 1);
            mma_kk(tm, sm.x2, sm.y1[0], 128, false);  // (v - vbar_j) dh^T
            mma_km(tm + 128, sm.x1, sm.y1[0], false); // (k - kc_j) dh
            mma_commit(&sm.bar_x);
        }
        mbar_wait(&sm.bar_x, 0);
    }
    if (comp) {
#pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
            const int c0 = 64 * g + 32 * cc;
            uint32_t a[32], c[32], e1[32], e2[32], ok[16], ov[16];
            if (n_items > 0) {
                tmem_ld32(a, tm + T_A1 + c0);
                tmem_ld32(c, tm + T_A2 + c0);
            }
            if (p.order2) {
                tmem_ld32(e1, tm + c0);
                tmem_ld32(e2, tm + 128 + c0);
            }
            tmem_wait_ld();
#pragma unroll
            for (int x = 0; x < 16; ++x) {
                const int d = c0 + 2 * x;
                float k0 = sm.vec[0][d], k1 = sm.vec[0][d + 1], v0 = sm.vec[1][d], v1 = sm.vec[1][d + 1];
                if (n_items > 0) {
                    k0 = fmaf(as_f(a[2 * x]), p.out_scale, k0);
                    k1 = fmaf(as_f(a[2 * x + 1]), p.out_scale, k1);
                    v0 += as_f(c[2 * x]);
                    v1 += as_f(c[2 * x + 1]);
                }
                if (p.order2) {
                    k0 += as_f(e1[2 * x]);
                    k1 += as_f(e1[2 * x + 1]);
                    v0 += as_f(e2[2 * x]);
                    v1 += as_f(e2[2 * x + 1]);
                }
                ok[x] = pack2(k0, k1);
                ov[x] = pack2(v0, v1);
            }
#pragma unroll
            for (int x = 0; x < 4; ++x) {
                const int off = tile_off(row, 8 * g + 4 * cc + x);
                *reinterpret_cast<uint4 *>(sm.y2[0] + off) =
                    make_uint4(ok[4 * x], ok[4 * x + 1], ok[4 * x + 2], ok[4 * x + 3]);
                *reinterpret_cast<uint4 *>(sm.y2[1] + off) =
                    make_uint4(ov[4 * x], ov[4 * x + 1], ov[4 * x + 2], ov[4 * x + 3]);
            }
        }
    }
    fence_async_shared();
    __syncthreads();
    if (tid == kIssuer) {
        tma_store_4d(&p.tdk, sm.y2[0], 0, hh, j * kRows, b);
        tma_store_4d(&p.tdk, sm.y2[0] + kPanel, 64, hh, j * kRows, b);
        tma_store_4d(&p.tdv, sm.y2[1], 0, hh, j * kRows, b);
        tma_store_4d(&p.tdv, sm.y2[1] + kPanel, 64, hh, j * kRows, b);
        bulk_commit_wait();
    }
    __syncthreads();
    if (warp == 0) {
        tmem_dealloc(tm, kTmemCols);
    }
}

// ------------------------------------------------------------------ K3F: single pass, exact dK / dV / dQ

/**
 * One program per KV chunk, like K3, but the item's P and dS also give the query tile its dQ:
 *
 *     dv += bf16(P)^T dO        A from TMEM (the packed P over the raw dP columns)
 *     dq_i = bf16(dS)^T k       both operands in shared memory; lands on the dP columns once dv has read them
 *     dk += bf16(dS) q          A from shared memory
 *
 * dQ belongs to another program's rows, so it leaves through the fp32 accumulator: the compute threads take it
 * out of TMEM between the two halves of the next item and each warp hands its 32 rows to TMA reduce-adds, 32
 * columns at a time. Programs that keep the same query tile add in whatever order they get there, so ``dq`` is
 * not bit-reproducible; ``dk`` and ``dv`` never leave the program and are.
 *
 * The same nine warps as the other programs. Separate reduce warps (as FA4 has) would bring the program to 416
 * threads or more, the assembler then allots 128 registers a thread instead of 168 and the compute loop spills:
 * measured on K3, that alone costs 32%.
 *
 * The compute threads put the packed P back over the raw scores as soon as the softmax is done, so the tensor
 * core is busy through both halves of an item. Its order, from the moment dS(i-1) is written:
 *
 *     dq(i-1) dk(i-1) | DP(i) | dv(i) | SC(i+1)
 *
 * DP(i) waits for the compute threads to take dQ(i-1) off the dP columns, dv(i) for the packed P(i), SC(i+1)
 * follows dv(i) onto the score columns. dS has one stage: DP(i) completes after dq(i-1) and dk(i-1), and the
 * compute threads write dS(i) only after DP(i).
 */
__global__ void __launch_bounds__(kThreads, 1) k3f_dkdv(const __grid_constant__ Params p) {
    extern __shared__ __align__(1024) uint8_t raw[];
    SmemF &sm     = *reinterpret_cast<SmemF *>(raw);
    const int tid = threadIdx.x, warp = tid >> 5;
    const bool comp = tid < kCompute; // compute thread: one TMEM row, 64 columns
    const int row = tid & 127, g = (tid >> 7) & 1;
    const int j = blockIdx.x, bh = blockIdx.y;
    const int b = bh / p.H, hh = bh % p.H;
    const int nk = min(kRows, p.S - j * kRows);

    if (warp == 0) {
        tmem_alloc(&sm.tmem_base, kTmemCols);
        tmem_relinquish();
    }
    if (tid == kIssuer) {
        mbar_init(&sm.bar_sc, 1);
        mbar_init(&sm.bar_dp, 1);
        mbar_init(&sm.bar_a1, 1);
        mbar_init(&sm.bar_a2, 1);
        mbar_init(&sm.bar_dq, 1);
        mbar_init(&sm.bar_p, kCompute);
        mbar_init(&sm.bar_st, kCompute);
        mbar_init(&sm.bar_dr, kCompute);
        mbar_init(&sm.bar_x, 1);
        mbar_init(&sm.tbar_x, 2);
        mbar_init(&sm.tbar_y1[0], 1);
        mbar_init(&sm.tbar_y1[1], 1);
        mbar_init(&sm.tbar_y2, 1);
    }
    if (tid < kMaskWords) {
        sm.mask[tid] = 0u;
    }
    __syncthreads();
    const uint32_t tm = sm.tmem_base;

    if (tid == kIssuer) {
        tma_tile_4d(&p.tk, sm.x1, &sm.tbar_x, j * kRows, hh, b);
        tma_tile_4d(&p.tv, sm.x2, &sm.tbar_x, j * kRows, hh, b);
    }
    if (comp) {
        // the query tiles that keep chunk j
        for (int idx = tid; idx < p.TQ * p.NS; idx += kCompute) {
            if (p.kept[int64_t(bh) * p.TQ * p.NS + idx] == j) {
                const int t = idx / p.NS;
                atomicOr(&sm.mask[t >> 5], 1u << (t & 31));
            }
        }
    }
    // the chunk's scatter vectors for column tid: dkc_j / L, dvbar_j / L (partials in split order), kc_j, vbar_j.
    // They stay in registers until the epilogue.
    float sv_dkc = 0.f, sv_dvb = 0.f, sv_kc = 0.f, sv_vb = 0.f;
    if (tid < kD) {
        for (int sp = 0; sp < p.nsplit; ++sp) {
            const int64_t off = ((int64_t(sp) * p.B * p.H + bh) * p.N + j) * kD + tid;
            sv_dkc += p.dkc_part[off];
            sv_dvb += p.dvb_part[off];
        }
        const float inv_l = 1.f / float(nk);
        sv_dkc *= inv_l;
        sv_dvb *= inv_l;
        const int64_t co = (int64_t(bh) * p.N + j) * kD + tid;
        sv_kc            = bf_lo(uint32_t(reinterpret_cast<const uint16_t *>(p.kc)[co]));
        sv_vb            = bf_lo(uint32_t(reinterpret_cast<const uint16_t *>(p.vbar)[co]));
    }
    __syncthreads();

    // items: the 128-row halves of every query tile that keeps chunk j, ascending (a short last tile has one)
    if (tid == kIssuer) {
        int n = 0;
        for (int w = 0; w < (p.TQ + 31) >> 5; ++w) {
            n += 2 * __popc(sm.mask[w]);
        }
        if (mask_bit(sm.mask, p.TQ - 1) && (2 * p.TQ - 1) * kRows >= p.S) {
            n -= 1;
        }
        sm.n_items = n;
    }
    __syncthreads();
    const int n_items = sm.n_items;
    HalfTiles it1(sm.mask), it2(sm.mask); // the loader's q and dO sequences; the compute threads use the first
    auto issue_y1 = [&](int mt, int st) { // the q tile with its columns' terms: -lse * log2(e) and -delta
        tma_tile_cols(&p.tq,
                      sm.y1[st],
                      &sm.tbar_y1[st],
                      mt * kRows,
                      hh,
                      b,
                      sm.colb[st],
                      sm.cold[st],
                      p.cb,
                      p.cd,
                      (int64_t(bh) * p.MT + mt) * kRows);
    };
    auto issue_y2 = [&](int mt) { tma_tile_4d(&p.tdo, sm.y2, &sm.tbar_y2, mt * kRows, hh, b); };
    if (n_items > 0) {
        if (tid == kLoader) {
            issue_y1(it1.next(), 0);
            issue_y2(it2.next());
            if (n_items > 1) {
                issue_y1(it1.next(), 1);
            }
        }
    }
    mbar_wait(&sm.tbar_x, 0);
    __syncthreads();

    // ---- the pipeline
    if (n_items > 0) {
        if (tid == kIssuer) {
            mbar_wait(&sm.tbar_y1[0], 0);
            mma_kk(tm + T_SC, sm.x1, sm.y1[0], kRows, false);
            mma_commit(&sm.bar_sc);
            mbar_wait(&sm.tbar_y2, 0);
            mma_kk(tm + T_DP, sm.x2, sm.y2, kRows, false);
            mma_commit(&sm.bar_dp);
            for (int i = 0; i < n_items; ++i) {
                const int st    = i & 1;
                const bool more = i + 1 < n_items;
                mbar_wait(&sm.bar_p, st);                   // the packed P of item i is over its raw scores
                mma_tk(tm + T_A2, tm + T_SC, sm.y2, i > 0); // dv += P^T dO
                mma_commit(&sm.bar_a2);
                if (more) {
                    mbar_wait(&sm.tbar_y1[st ^ 1], ((i + 1) >> 1) & 1);
                    mma_kk(tm + T_SC, sm.x1, sm.y1[st ^ 1], kRows, false);
                    mma_commit(&sm.bar_sc);
                }
                mbar_wait(&sm.bar_st, st);              // dS of item i is in shared memory
                mma_mm(tm + T_DP, sm.sg, sm.x1, false); // dq_i = dS^T k, over the raw dP
                mma_commit(&sm.bar_dq);
                mma_km(tm + T_A1, sm.sg, sm.y1[st], i > 0); // dk += dS q
                mma_commit(&sm.bar_a1);
                if (more) {
                    mbar_wait(&sm.bar_dr, st); // dQ(i) has left TMEM
                    mbar_wait(&sm.tbar_y2, (i + 1) & 1);
                    mma_kk(tm + T_DP, sm.x2, sm.y2, kRows, false);
                    mma_commit(&sm.bar_dp);
                }
            }
        } else if (tid == kLoader) {
            for (int i = 0; i + 1 < n_items; ++i) {
                mbar_wait(&sm.bar_a2, i & 1); // dv(i) is done: the dO stage takes item i + 1
                issue_y2(it2.next());
                if (i + 2 < n_items) {
                    mbar_wait(&sm.bar_a1, i & 1); // dk(i) is done: its q stage takes item i + 2
                    issue_y1(it1.next(), i & 1);
                }
            }
        } else if (comp) {
            const int lane = tid & 31;
            uint8_t *slot  = sm.red + warp * (32 * 128); // this warp's swizzled [32 rows x 32 columns] of fp32
            // dQ of an item, this thread's 64 columns: out of TMEM after the next item's softmax (that frees the
            // dP columns for its dP), then in two halves through the warp's slot into the accumulator, one right
            // away and one after that item's dS: by then the reduce-add of the first half has read the slot, so
            // nothing here waits on the TMA, and only 32 values stay in registers across a phase (168 is all a
            // thread gets). Taking dQ before the softmax instead measured 9% slower.
            uint32_t a[64];
            int m0    = 0;
            auto take = [&](int i) {
                m0 = it1.next() * kRows + 32 * (warp & 3);
                mbar_wait(&sm.bar_dq, i & 1);
                tmem_ld32(a, tm + T_DP + 64 * g);
                tmem_ld32(a + 32, tm + T_DP + 64 * g + 32);
                tmem_wait_ld();
                mbar_arrive(&sm.bar_dr);
            };
            auto send = [&](int cc) {
                if (lane == 0) {
                    bulk_wait_read(); // the slot's last reduce-add has read it
                }
                __syncwarp();
#pragma unroll
                for (int x = 0; x < 8; ++x) {
                    const int c = 32 * cc + 4 * x;
                    *reinterpret_cast<uint4 *>(slot + ftile_off(lane, 0, x)) =
                        make_uint4(a[c], a[c + 1], a[c + 2], a[c + 3]);
                }
                fence_async_shared();
                __syncwarp();
                if (lane == 0 && m0 < p.S) {
                    tma_reduce_add_3d(&p.tdqr, slot, 64 * g + 32 * cc, m0, bh);
                    bulk_commit();
                }
            };
            for (int i = 0; i < n_items; ++i) {
                const int st = i & 1;
                mbar_wait(&sm.bar_sc, st);
                uint32_t s[64];
                phase_a_f(s, tm, g, sm.colb[st], p.scale2);
                mbar_arrive(&sm.bar_p);
                if (i > 0) { // dQ(i - 1): its matmul followed dS(i - 1); the tensor core is on dv(i) meanwhile
                    take(i - 1);
                    send(0);
                }
                mbar_wait(&sm.bar_dp, st);
                phase_b_f(s, tm, g, row, sm.cold[st], sm.sg);
                mbar_arrive(&sm.bar_st);
                mbar_wait(&sm.bar_st, st);
                if (i > 0) {
                    send(1);
                }
            }
            take(n_items - 1);
            send(0);
            send(1);
            if (lane == 0) {
                bulk_wait_all();
            }
        }
        mbar_wait(&sm.bar_a1, (n_items - 1) & 1);
    }
    __syncthreads();

    // scatter: dk += dkc_j / L + (v - vbar_j) dh^T ; dv += dvbar_j / L + (k - kc_j) dh
    float *vec = reinterpret_cast<float *>(sm.red); // [4][kD]: the staging slots are idle now
    if (tid < kD) {
        vec[tid]          = sv_dkc;
        vec[kD + tid]     = sv_dvb;
        vec[2 * kD + tid] = sv_kc;
        vec[3 * kD + tid] = sv_vb;
    }
    __syncthreads();
    if (p.order2) {
        if (tid == kLoader) { // bf16(taylor * dh) into stage 0, idle now
            tma_tile_3d(&p.tdhb, sm.y1[0], &sm.tbar_y1[0], 0, bh);
        }
        if (comp) {
            for (int c_ = tid; c_ < kRows * 16; c_ += kCompute) {
                const int r_ = c_ >> 4, ch = c_ & 15, d0 = ch * 8;
                uint4 *pk     = reinterpret_cast<uint4 *>(sm.x1 + tile_off(r_, ch));
                uint4 *pv     = reinterpret_cast<uint4 *>(sm.x2 + tile_off(r_, ch));
                const uint4 a = *pk, c = *pv;
                const float *kcj = vec + 2 * kD + d0, *vbj = vec + 3 * kD + d0;
                *pk = make_uint4(pack2(bf_lo(a.x) - kcj[0], bf_hi(a.x) - kcj[1]),
                                 pack2(bf_lo(a.y) - kcj[2], bf_hi(a.y) - kcj[3]),
                                 pack2(bf_lo(a.z) - kcj[4], bf_hi(a.z) - kcj[5]),
                                 pack2(bf_lo(a.w) - kcj[6], bf_hi(a.w) - kcj[7]));
                *pv = make_uint4(pack2(bf_lo(c.x) - vbj[0], bf_hi(c.x) - vbj[1]),
                                 pack2(bf_lo(c.y) - vbj[2], bf_hi(c.y) - vbj[3]),
                                 pack2(bf_lo(c.z) - vbj[4], bf_hi(c.z) - vbj[5]),
                                 pack2(bf_lo(c.w) - vbj[6], bf_hi(c.w) - vbj[7]));
            }
        }
        fence_async_shared();
        __syncthreads();
        if (tid == kIssuer) {
            mbar_wait(&sm.tbar_y1[0], ((n_items + 1) >> 1) & 1);
            mma_kk(tm, sm.x2, sm.y1[0], 128, false);  // (v - vbar_j) dh^T
            mma_km(tm + 128, sm.x1, sm.y1[0], false); // (k - kc_j) dh
            mma_commit(&sm.bar_x);
        }
        mbar_wait(&sm.bar_x, 0);
    }
    if (comp) {
#pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
            const int c0 = 64 * g + 32 * cc;
            uint32_t a[32], c[32], e1[32], e2[32], ok[16], ov[16];
            if (n_items > 0) {
                tmem_ld32(a, tm + T_A1 + c0);
                tmem_ld32(c, tm + T_A2 + c0);
            }
            if (p.order2) {
                tmem_ld32(e1, tm + c0);
                tmem_ld32(e2, tm + 128 + c0);
            }
            tmem_wait_ld();
#pragma unroll
            for (int x = 0; x < 16; ++x) {
                const int d = c0 + 2 * x;
                float k0 = vec[d], k1 = vec[d + 1], v0 = vec[kD + d], v1 = vec[kD + d + 1];
                if (n_items > 0) {
                    k0 = fmaf(as_f(a[2 * x]), p.out_scale, k0);
                    k1 = fmaf(as_f(a[2 * x + 1]), p.out_scale, k1);
                    v0 += as_f(c[2 * x]);
                    v1 += as_f(c[2 * x + 1]);
                }
                if (p.order2) {
                    k0 += as_f(e1[2 * x]);
                    k1 += as_f(e1[2 * x + 1]);
                    v0 += as_f(e2[2 * x]);
                    v1 += as_f(e2[2 * x + 1]);
                }
                ok[x] = pack2(k0, k1);
                ov[x] = pack2(v0, v1);
            }
#pragma unroll
            for (int x = 0; x < 4; ++x) {
                const int off = tile_off(row, 8 * g + 4 * cc + x);
                *reinterpret_cast<uint4 *>(sm.y2 + off) =
                    make_uint4(ok[4 * x], ok[4 * x + 1], ok[4 * x + 2], ok[4 * x + 3]);
                *reinterpret_cast<uint4 *>(sm.sg + off) =
                    make_uint4(ov[4 * x], ov[4 * x + 1], ov[4 * x + 2], ov[4 * x + 3]);
            }
        }
    }
    fence_async_shared();
    __syncthreads();
    if (tid == kIssuer) {
        tma_store_4d(&p.tdk, sm.y2, 0, hh, j * kRows, b);
        tma_store_4d(&p.tdk, sm.y2 + kPanel, 64, hh, j * kRows, b);
        tma_store_4d(&p.tdv, sm.sg, 0, hh, j * kRows, b);
        tma_store_4d(&p.tdv, sm.sg + kPanel, 64, hh, j * kRows, b);
        bulk_commit_wait();
    }
    __syncthreads();
    if (warp == 0) {
        tmem_dealloc(tm, kTmemCols);
    }
}

// ------------------------------------------------------------------ K4: dq from the fp32 accumulator

/** @brief ``dq[b, s, h, :] = bf16(out_scale * acc[b * H + h, s, :])``, eight values per thread. */
__global__ void k4_dq(const float *acc, uint4 *dq, int64_t groups, int seq, int heads, float out_scale) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= groups) {
        return;
    }
    const int d8 = int(idx % (kD / 8));
    int64_t t    = idx / (kD / 8);
    const int h  = int(t % heads);
    t /= heads;
    const int s        = int(t % seq);
    const int64_t bidx = t / seq;
    const float4 *src  = reinterpret_cast<const float4 *>(acc + ((bidx * heads + h) * seq + s) * kD + 8 * d8);
    const float4 lo = src[0], hi = src[1];
    dq[idx] = make_uint4(pack2(lo.x * out_scale, lo.y * out_scale),
                         pack2(lo.z * out_scale, lo.w * out_scale),
                         pack2(hi.x * out_scale, hi.y * out_scale),
                         pack2(hi.z * out_scale, hi.w * out_scale));
}

// ------------------------------------------------------------------ host

struct Layout {
    int64_t n_chunks, n_tiles, mt, nsplit, split;
    uint64_t off_cb, off_cd, off_cv, off_dh_part, off_dhb, off_hb, off_dkc, off_dvb, off_vbar, off_dqacc, total;
};

Layout make_layout(int64_t B, int64_t S, int64_t H, int order, bool single) {
    Layout L{};
    L.n_chunks        = (S + kRows - 1) / kRows;
    L.n_tiles         = (S + 2 * kRows - 1) / (2 * kRows);
    L.mt              = L.n_chunks;
    L.split           = 4; // 512 query rows per virtual-token program
    L.nsplit          = (L.mt + L.split - 1) / L.split;
    const uint64_t BH = uint64_t(B) * H;
    auto take         = [&](uint64_t bytes) {
        const uint64_t at = L.total;
        L.total += (bytes + 255) & ~uint64_t(255);
        return at;
    };
    L.off_cb      = take(BH * L.mt * kRows * 4); // per-row terms, padded to whole 128-row tiles
    L.off_cd      = take(BH * L.mt * kRows * 4);
    L.off_cv      = take(BH * L.mt * kRows * 4);
    L.off_dh_part = take(order >= 2 ? BH * L.mt * kD * kD * 4 : 0);
    L.off_dhb     = take(order >= 2 ? BH * kD * kD * 2 : 0);
    L.off_hb      = take(order >= 2 ? BH * kD * kD * 2 : 0);
    L.off_dkc     = take(uint64_t(L.nsplit) * BH * L.n_chunks * kD * 4);
    L.off_dvb     = take(uint64_t(L.nsplit) * BH * L.n_chunks * kD * 4);
    L.off_vbar    = take(BH * L.n_chunks * kD * 2);
    L.off_dqacc   = take(single ? BH * S * kD * 4 : 0);
    return L;
}

int fail(char *err, int errlen, const char *msg) {
    if (err && errlen > 0) {
        std::snprintf(err, size_t(errlen), "%s", msg);
    }
    return 1;
}

/** @brief A tensor map (bf16 unless ``fp32``) with a 128-byte-swizzled or plain box (zero fill out of bounds). */
bool encode_map(CUtensorMap *m,
                const void *ptr,
                int rank,
                const uint64_t *dims,
                const uint64_t *strides,
                const uint32_t *box,
                bool swizzle = true,
                bool fp32    = false) {
    const uint32_t ones[5] = {1, 1, 1, 1, 1};
    return cuTensorMapEncodeTiled(m,
                                  fp32 ? CU_TENSOR_MAP_DATA_TYPE_FLOAT32 : CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
                                  uint32_t(rank),
                                  const_cast<void *>(ptr),
                                  dims,
                                  strides,
                                  box,
                                  ones,
                                  CU_TENSOR_MAP_INTERLEAVE_NONE,
                                  swizzle ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_NONE,
                                  CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

} // namespace
} // namespace nunchux::attnbwd::pisa

extern "C" uint64_t
nunchux_attnbwd_pisa_cuda_workspace_bytes(int32_t B, int32_t S, int32_t H, int32_t order, int32_t single_pass) {
    return nunchux::attnbwd::pisa::make_layout(B, S, H, order, single_pass != 0).total;
}

extern "C" int nunchux_attnbwd_pisa_cuda_bwd(const NunchuxPisaBwdArgs *a, char *err, int errlen) {
    using namespace nunchux::attnbwd::pisa;
    if (a->D != kD) {
        return fail(err, errlen, "pisa_cuda: head dim must be 128");
    }
    if (a->B <= 0 || a->S <= 0 || a->H <= 0 || a->NS < 0 || (a->NS > 0 && a->kept == nullptr) || a->lse == nullptr) {
        return fail(err, errlen, "pisa_cuda: bad shape or missing lse / kept");
    }
    const bool single = a->single_pass != 0;
    if (single && !(a->out_scale != 0.f)) {
        return fail(err, errlen, "pisa_cuda: the single pass needs a non-zero out_scale");
    }
    const Layout L = make_layout(a->B, a->S, a->H, a->order, single);
    if (L.n_chunks > kMaskWords * 32 || L.n_tiles > kMaskWords * 32) {
        return fail(err, errlen, "pisa_cuda: sequence too long (more than 2048 chunks)");
    }
    if (a->workspace_bytes < L.total) {
        return fail(err, errlen, "pisa_cuda: workspace too small");
    }
    const void *ptrs[] = {a->q, a->k, a->v, a->out, a->dout, a->kc, a->vbar, a->dq, a->dk, a->dv, a->workspace};
    for (const void *ptr : ptrs) {
        if (ptr == nullptr || reinterpret_cast<uintptr_t>(ptr) % 16 != 0) {
            return fail(err, errlen, "pisa_cuda: tensor pointers must be non-null and 16-byte aligned");
        }
    }
    if (a->order >= 2 && (a->h == nullptr || reinterpret_cast<uintptr_t>(a->h) % 16 != 0)) {
        return fail(err, errlen, "pisa_cuda: order 2 needs h (16-byte aligned)");
    }
    cudaError_t e = cudaSetDevice(a->device);
    if (e != cudaSuccess) {
        return fail(err, errlen, cudaGetErrorString(e));
    }
    int major = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, a->device);
    if (major != 10) {
        return fail(err, errlen, "pisa_cuda: needs an sm_100 / sm_103 device (tcgen05)");
    }
    if (a->device < 0) {
        return fail(err, errlen, "pisa_cuda: bad device index");
    }
    {
        // the kernels need more shared memory than the default limit: raise it once per device
        static std::mutex mutex;
        static bool configured[64] = {};
        const std::lock_guard<std::mutex> lock(mutex);
        if (a->device >= 64 || !configured[a->device]) {
            const int smem = int(sizeof(Smem));
            e              = cudaFuncSetAttribute(k1_dq, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
            if (e == cudaSuccess) {
                e = cudaFuncSetAttribute(k3b_dkcv, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
            }
            if (e == cudaSuccess) {
                e = cudaFuncSetAttribute(k3_dkdv, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
            }
            if (e == cudaSuccess) {
                e = cudaFuncSetAttribute(k3f_dkdv, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sizeof(SmemF)));
            }
            if (e != cudaSuccess) {
                return fail(err, errlen, cudaGetErrorString(e));
            }
            if (a->device < 64) {
                configured[a->device] = true;
            }
        }
    }

    uint8_t *ws = static_cast<uint8_t *>(a->workspace);
    Params p{};
    p.q    = static_cast<const uint8_t *>(a->q);
    p.k    = static_cast<const uint8_t *>(a->k);
    p.v    = static_cast<const uint8_t *>(a->v);
    p.o    = static_cast<const uint8_t *>(a->out);
    p.dout = static_cast<const uint8_t *>(a->dout);
    p.lse  = a->lse;
    p.kept = a->kept;
    p.kc   = static_cast<const uint8_t *>(a->kc);
    // omni hands over the chunk SUM of v: the mean the kernels use is made in the workspace
    p.vbar      = a->vbar_is_sum ? ws + L.off_vbar : static_cast<const uint8_t *>(a->vbar);
    p.h         = a->h;
    p.delta_in  = a->delta;
    p.dq        = static_cast<uint8_t *>(a->dq);
    p.dk        = static_cast<uint8_t *>(a->dk);
    p.dv        = static_cast<uint8_t *>(a->dv);
    p.cb        = reinterpret_cast<float *>(ws + L.off_cb);
    p.cd        = reinterpret_cast<float *>(ws + L.off_cd);
    p.cv        = reinterpret_cast<float *>(ws + L.off_cv);
    p.dh_part   = reinterpret_cast<float *>(ws + L.off_dh_part);
    p.dhb       = reinterpret_cast<uint32_t *>(ws + L.off_dhb);
    p.hb        = reinterpret_cast<uint32_t *>(ws + L.off_hb);
    p.dkc_part  = reinterpret_cast<float *>(ws + L.off_dkc);
    p.dvb_part  = reinterpret_cast<float *>(ws + L.off_dvb);
    p.dqacc     = reinterpret_cast<float *>(ws + L.off_dqacc);
    p.single    = single;
    p.B         = a->B;
    p.S         = a->S;
    p.H         = a->H;
    p.N         = int(L.n_chunks);
    p.TQ        = int(L.n_tiles);
    p.NS        = a->NS;
    p.MT        = int(L.mt);
    p.order2    = a->order >= 2;
    p.nsplit    = int(L.nsplit);
    p.split     = int(L.split);
    p.scale2    = a->qk_scale_log2;
    p.out_scale = a->out_scale;
    p.taylor    = a->taylor;

    const uint64_t BH = uint64_t(a->B) * uint64_t(a->H);
    {
        const uint64_t d4[4]  = {kD, uint64_t(a->H), uint64_t(a->S), uint64_t(a->B)};
        const uint64_t s4[3]  = {kRowBytes, uint64_t(a->H) * kRowBytes, uint64_t(a->S) * a->H * kRowBytes};
        const uint32_t b4[4]  = {64, 1, kRows, 1};
        const uint64_t dc[3]  = {kD, uint64_t(L.n_chunks), BH};
        const uint64_t sc[2]  = {kRowBytes, uint64_t(L.n_chunks) * kRowBytes};
        const uint64_t dm[3]  = {kD, kD, BH};
        const uint64_t smm[2] = {kRowBytes, uint64_t(kD) * kRowBytes};
        const uint32_t b3[3]  = {64, kRows, 1};
        bool ok = encode_map(&p.tq, a->q, 4, d4, s4, b4) && encode_map(&p.tk, a->k, 4, d4, s4, b4) &&
                  encode_map(&p.tv, a->v, 4, d4, s4, b4) && encode_map(&p.tdo, a->dout, 4, d4, s4, b4) &&
                  encode_map(&p.tkc, a->kc, 3, dc, sc, b3) && encode_map(&p.tvb, p.vbar, 3, dc, sc, b3) &&
                  encode_map(&p.tout, a->out, 4, d4, s4, b4) && encode_map(&p.tdq, a->dq, 4, d4, s4, b4) &&
                  encode_map(&p.tdk, a->dk, 4, d4, s4, b4) && encode_map(&p.tdv, a->dv, 4, d4, s4, b4);
        // fp32 workspace tiles: boxes of 128 rows x 32 columns (128 bytes a row, swizzled)
        const uint32_t bf[3] = {32, kRows, 1};
        auto fmap            = [&](CUtensorMap *m, const void *ptr, uint64_t rows, uint64_t outer) {
            const uint64_t df[3] = {kD, rows, outer};
            const uint64_t sf[2] = {uint64_t(kD) * 4, rows * kD * 4};
            return encode_map(m, ptr, 3, df, sf, bf, true, true);
        };
        ok = ok && fmap(&p.tdkcp, p.dkc_part, uint64_t(L.n_chunks), uint64_t(L.nsplit) * BH) &&
             fmap(&p.tdvbp, p.dvb_part, uint64_t(L.n_chunks), uint64_t(L.nsplit) * BH);
        if (ok && p.order2) {
            ok = encode_map(&p.thb, p.hb, 3, dm, smm, b3) && encode_map(&p.tdhb, p.dhb, 3, dm, smm, b3) &&
                 fmap(&p.tdhp, p.dh_part, uint64_t(L.mt) * kD, BH);
        }
        if (ok && single) {
            const uint64_t df[3] = {kD, uint64_t(a->S), BH};
            const uint64_t sf[2] = {uint64_t(kD) * 4, uint64_t(a->S) * kD * 4};
            const uint32_t br[3] = {kRedCols, 32, 1};
            ok = fmap(&p.tdqa, p.dqacc, uint64_t(a->S), BH) && encode_map(&p.tdqr, p.dqacc, 3, df, sf, br, true, true);
        }
        if (!ok) {
            return fail(err, errlen, "pisa_cuda: cuTensorMapEncodeTiled failed");
        }
    }

    const auto stream   = static_cast<cudaStream_t>(a->stream);
    const unsigned bh   = unsigned(BH);
    const size_t smem   = sizeof(Smem);
    const int64_t pairs = int64_t(BH) * kD * kD / 2;
    if (a->vbar_is_sum) {
        const int64_t vpairs = int64_t(BH) * L.n_chunks * kD / 2;
        k0_vbar<<<unsigned((vpairs + 255) / 256), 256, 0, stream>>>(static_cast<const uint32_t *>(a->vbar),
                                                                    reinterpret_cast<uint32_t *>(ws + L.off_vbar),
                                                                    vpairs,
                                                                    int(L.n_chunks),
                                                                    a->S);
    }
    if (p.order2) {
        k0_hb<<<unsigned((pairs + 255) / 256), 256, 0, stream>>>(p.h, p.hb, pairs);
    }
    {
        k1_dq<<<dim3(unsigned(L.mt), bh), kThreads, smem, stream>>>(p);
    }
    if (p.order2) {
        k2_dh<<<unsigned((pairs + 255) / 256), 256, 0, stream>>>(p.dh_part, p.dhb, pairs, p.MT, p.taylor);
    }
    {
        k3b_dkcv<<<dim3(unsigned((L.n_chunks + kRows - 1) / kRows), bh, unsigned(L.nsplit)), kThreads, smem, stream>>>(
            p);
    }
    if (single) {
        const int64_t groups = int64_t(BH) * a->S * kD / 8;
        k3f_dkdv<<<dim3(unsigned(L.n_chunks), bh), kThreads, sizeof(SmemF), stream>>>(p);
        k4_dq<<<unsigned((groups + 255) / 256), 256, 0, stream>>>(
            p.dqacc, static_cast<uint4 *>(a->dq), groups, a->S, a->H, p.out_scale);
    } else {
        k3_dkdv<<<dim3(unsigned(L.n_chunks), bh), kThreads, smem, stream>>>(p);
    }
    e = cudaGetLastError();
    if (e != cudaSuccess) {
        return fail(err, errlen, cudaGetErrorString(e));
    }
    return 0;
}
