/**
 * Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
 * Confidential and Proprietary.
 *
 * VC-Attention backward on the Blackwell tensor core (tcgen05, sm_100 / sm_103): the backward of the low-bit
 * attention of arXiv 2609.15810 (value smoothing + the ExpCast probability byte), with every matrix product on
 * the FP8 tensor core. ``nunchux.attnbwd.backends._vc_reference`` is the definition; this file follows its
 * rounding points.
 *
 * The math (straight-through surrogate, "rule B" of the MXFP8 backward notes: the softmax-shaped Jacobian at the
 * byte-estimated probabilities the forward used, the row term from the forward's own output):
 *
 *     S2   = K^ Q^T                    log2-domain scores (Q^ carries scale * log2 e), exact products of E4M3
 *     W    = E4M3(byte) * 2^(A - 7)    byte = rne(8 (S2 - n) + 8 (7 - A) + 55.65): the forward's byte, on the
 *                                      forward's rounding grid, written from the score without an exponential;
 *                                      n = ceil(LSE2) per query, A = ceil(max) over 32 keys x 32 queries
 *     G    = R^ H^T + cold             H = dO * 2^(n - LSE2), quantised once; cold = H^ . (mu - O) per query
 *                                      (the value block mean and the row term, from the same quantised H^)
 *     dS   = E4M3(W * G)               one power-of-two scale per 32 keys x 32 queries
 *     dV   = W^T H^,   dK = dS^T-major Q^,   dQ = dS K^
 *
 * One program per 128 keys (the TMEM lanes); it visits every 128-row query tile once:
 *
 *     SC = K^ Q^T, DP = R^ H^T         kind::f8f6f4, operands K-major, one exponent per 128-row tile
 *     dv += W^T H^                     kind::mxf8f6f4, A = the bytes in TMEM, B = the H^ tile read MN-major
 *     dk += dS  Q^                     A = the dS tile K-major, B = the Q^ tile read MN-major
 *     dq  = dS^T K^                    A = the SAME dS tile read MN-major, B = the K^ tile read MN-major;
 *                                      added to an fp32 accumulator by TMA reduce-add
 *
 * The block scales of a product run along its contraction axis, so the per-token-per-32-channel scales of the
 * forward cannot serve dK, dQ or dV. E4M3 is a floating format with 15 binades of normal range, though: every
 * operand here is re-referenced to one exponent per tile (per 32 rows for dO), which changes no value that is
 * within 2^14 of its tile's largest.
 *
 * Four warpgroups, each on its own branch to the end of the program so that the assembler fits it to the
 * register count ``setmaxnreg`` gives it:
 *
 *     compute (2)   thread = (TMEM lane, column half): bytes, dS
 *     service       two issuing warps (scores and dP one item ahead; the three gradient products) and the
 *                   thread that issues the TMA loads
 *     hand-off      one thread per TMEM lane moves an item's dQ from TMEM to the accumulator
 *
 * Two issuing streams because an issue costs its thread more than it costs the tensor core (the assembler
 * lowers each to about fifteen instructions); the roles meet only through mbarriers. Tensor memory is shared in
 * time, see ``T_X`` / ``T_Y``: neither the next scores nor the next dP wait behind an item's gradient products.
 *
 * ``vc_prep_*`` prepare the operands (plain kernels): E4M3 codes under one exponent per tile from the forward's
 * decoded operands, the quantised dO, and the per-query terms.
 *
 * Build with an sm_100 family target; see ``scripts/build_vc_cuda.sh``.
 */

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <mutex>

#include "nunchux_attnbwd/vc_bwd.h"

namespace nunchux::attnbwd::vc {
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
/** @brief TMA: one box of a rank-3 tensor map -> shared memory, completing ``bar`` by its byte count. */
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
/** @brief TMA reduce-add: one box of shared memory is ADDED to a rank-3 tensor map, atomically per element. */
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
__device__ __forceinline__ void bulk_commit() {
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}
/** @brief Wait until at most two of this thread's bulk groups still have their shared-memory source unread. */
__device__ __forceinline__ void bulk_wait_read2() {
    asm volatile("cp.async.bulk.wait_group.read 2;" ::: "memory");
}
__device__ __forceinline__ void bulk_wait_all() {
    asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
}
__device__ __forceinline__ void fence_async_shared() {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
/** @brief ``setmaxnreg``: a warpgroup (all 128 threads) gives registers back to the CTA's pool / claims from it. */
template<int N>
__device__ __forceinline__ void setmaxnreg_dec() {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(N));
}
template<int N>
__device__ __forceinline__ void setmaxnreg_inc() {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(N));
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
// The tensor-core instructions below are issued by a whole warp that runs the same code, with ``fire`` set on one
// lane only: the operands are then warp-uniform values the assembler keeps on its uniform datapath, a handful of
// instructions per issue. (Issued from one thread of a diverged warp, each needs an election and a branch, and
// the issuing thread, not the tensor core, sets the pace.)

/** @brief kind::f8f6f4 (E4M3 x E4M3 -> fp32, no block scale), A and B from shared memory. */
__device__ __forceinline__ void
mma_f8(uint32_t fire, uint32_t d, uint64_t a, uint64_t b, uint32_t idesc, uint32_t acc) {
    asm volatile("{\n.reg .pred p, pf;\nsetp.ne.b32 p, %4, 0;\nsetp.ne.b32 pf, %5, 0;\n"
                 "@pf tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, p;\n}\n" ::"r"(d),
                 "l"(a),
                 "l"(b),
                 "r"(idesc),
                 "r"(acc),
                 "r"(fire)
                 : "memory");
}
/**
 * @brief kind::mxf8f6f4 (one UE8M0 scale per 32 along K for every row of A and of B), A and B from shared memory.
 * ``.block_scale.block32`` is the spelling the family target accepts (``scale_vec::1X`` is per-architecture only).
 */
__device__ __forceinline__ void
mma_mx(uint32_t fire, uint32_t d, uint64_t a, uint64_t b, uint32_t idesc, uint32_t sfa, uint32_t sfb, uint32_t acc) {
    asm volatile(
        "{\n.reg .pred p, pf;\nsetp.ne.b32 p, %4, 0;\nsetp.ne.b32 pf, %7, 0;\n"
        "@pf tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.block32 [%0], %1, %2, %3, [%5], [%6], p;\n}\n" ::"r"(
            d),
        "l"(a),
        "l"(b),
        "r"(idesc),
        "r"(acc),
        "r"(sfa),
        "r"(sfb),
        "r"(fire)
        : "memory");
}
/** @brief kind::mxf8f6f4, A from tensor memory (lane m, column j = bytes A[m][4 j .. 4 j + 3]). */
__device__ __forceinline__ void
mma_mx_t(uint32_t fire, uint32_t d, uint32_t a, uint64_t b, uint32_t idesc, uint32_t sfa, uint32_t sfb, uint32_t acc) {
    asm volatile(
        "{\n.reg .pred p, pf;\nsetp.ne.b32 p, %4, 0;\nsetp.ne.b32 pf, %7, 0;\n"
        "@pf tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.block32 [%0], [%1], %2, %3, [%5], [%6], p;\n}\n" ::"r"(
            d),
        "r"(a),
        "l"(b),
        "r"(idesc),
        "r"(acc),
        "r"(sfa),
        "r"(sfb),
        "r"(fire)
        : "memory");
}
/** @brief A 512-byte scale tile (32 lanes x 16 bytes) -> 4 TMEM columns, replicated to the four lane quarters. */
__device__ __forceinline__ void cp_scale(uint32_t fire, uint32_t taddr, uint64_t desc) {
    asm volatile("{\n.reg .pred pf;\nsetp.ne.b32 pf, %2, 0;\n"
                 "@pf tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;\n}\n" ::"r"(taddr),
                 "l"(desc),
                 "r"(fire)
                 : "memory");
}
__device__ __forceinline__ void mma_commit(uint32_t fire, uint64_t *bar) {
    asm volatile(
        "{\n.reg .pred pf;\nsetp.ne.b32 pf, %1, 0;\n"
        "@pf tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n}\n" ::"r"(smem_u32(bar)),
        "r"(fire)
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
__device__ __forceinline__ float as_f(uint32_t w) {
    return __uint_as_float(w);
}
/**
 * @brief Four fp32 -> four saturated bytes in one word (round to nearest even), ``a`` in byte 0: the ExpCast
 * byte. The assembler fuses each pair into one ``F2IP.U8.F32`` on the ALU pipe; no exponential, no conversion unit.
 */
__device__ __forceinline__ uint32_t f2ip_u8x4(float a, float b, float c, float d) {
    uint32_t p;
    asm("{\n\t"
        "  .reg .s32 ia, ib, ic, id;\n\t"
        "  .reg .b32 hi;\n\t"
        "  cvt.rni.s32.f32 ia, %1;\n\t"
        "  cvt.rni.s32.f32 ib, %2;\n\t"
        "  cvt.rni.s32.f32 ic, %3;\n\t"
        "  cvt.rni.s32.f32 id, %4;\n\t"
        "  cvt.pack.sat.u8.s32.b32 hi, id, ic, 0;\n\t"
        "  cvt.pack.sat.u8.s32.b32 %0, ib, ia, hi;\n\t"
        "}"
        : "=r"(p)
        : "f"(a), "f"(b), "f"(c), "f"(d));
    return p;
}
/** @brief Two packed E4M3 (the low 16 bits) -> one word of two bf16, exactly (subnormals and zero included). */
__device__ __forceinline__ uint32_t e4m3x2_to_bf16x2(uint32_t two) {
    uint32_t r;
    asm volatile("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(uint16_t(two)));
    return r;
}
/** @brief Four fp32 -> four packed E4M3 (round to nearest even, saturating at +-448), ``f0`` in byte 0. */
__device__ __forceinline__ uint32_t e4m3x4(float f0, float f1, float f2, float f3) {
    uint32_t out;
    asm("{\n\t"
        "  .reg .b16 p0, p1;\n\t"
        "  cvt.rn.satfinite.e4m3x2.f32 p0, %2, %1;\n\t"
        "  cvt.rn.satfinite.e4m3x2.f32 p1, %4, %3;\n\t"
        "  mov.b32 %0, {p0, p1};\n\t"
        "}"
        : "=r"(out)
        : "f"(f0), "f"(f1), "f"(f2), "f"(f3));
    return out;
}

// ------------------------------------------------------------------ geometry

constexpr int kD          = 128;           // head dim
constexpr int kRows       = 128;           // rows of a tile: one KV chunk, one query tile
constexpr int kTile8      = kRows * kD;    // an E4M3 tile, one byte an element
constexpr int kPanel      = kRows * 128;   // one 64-column panel of a bf16 [128, 128] tile (results on their way out)
constexpr int kSf         = 512;           // a scale tile: 32 lanes x 16 bytes
constexpr int kStages     = 3;             // visiting tiles in shared memory at a time
constexpr int kCompute    = 256;           // two compute warpgroups: thread = (TMEM lane, column half)
constexpr int kIssuer     = kCompute;      // service warpgroup: lane 0 of this warp issues the scores and dP,
constexpr int kIssuerG    = kCompute + 32; // of this one the three gradient products,
constexpr int kLoader     = kCompute + 64; // and this thread the TMA loads
constexpr int kSlots      = 3;             // dQ hand-off slots a warp
constexpr int kRec        = 2 * kRows * 4 + 32; // a visiting record: cb8 [128 fp32], cold [128 fp32], aux [16] + pad
constexpr int kEgress     = 384;                // dQ hand-off warpgroup: thread = TMEM lane
constexpr int kThreads    = 512;
constexpr int kRegCompute = 152, kRegService = 48, kRegEgress = 160;
static_assert(2 * 128 * kRegCompute + 128 * kRegService + 128 * kRegEgress <= 65536, "register pool of a CTA");
constexpr int kTmemCols = 512;
// TMEM columns.
//   X   an item's raw scores; once the compute threads have read them, the PREVIOUS item's dQ on its way to the
//       hand-off threads; then the next item's scores
//   Y   an item's raw dP; once read: the two scale zones of the block-scaled products (four columns each) and
//       the item's probability bytes (16 + 16 columns), until the next item's dP is issued
//   then the accumulators dk, dv
// so neither the next scores nor the next dP wait behind this item's gradient products.
constexpr uint32_t T_X = 0, T_Y = 128, T_A1 = 256, T_A2 = 384;
constexpr uint32_t T_ZA = T_Y, T_ZB = T_Y + 4, T_PB = T_Y + 8; // the bytes: T_PB + 64 g + [0, 16)
constexpr float kNegBig = -1.0e30f;

// Per-role time split of an item, from the SM's cycle counter (build with -DVC_PROF; off otherwise).
#ifdef VC_PROF
__device__ unsigned long long g_prof[64];
__device__ __forceinline__ unsigned long long clk() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %clock64;" : "=l"(t));
    return t;
}
#define VC_PT_BEGIN unsigned long long acc_[8] = {}, last_ = clk();
#define VC_PT(k)                                                                                                       \
    {                                                                                                                  \
        const unsigned long long now_ = clk();                                                                         \
        acc_[k] += now_ - last_;                                                                                       \
        last_ = now_;                                                                                                  \
    }
#define VC_PT_END(on, base)                                                                                            \
    if (on) {                                                                                                          \
        for (int z_ = 0; z_ < 8; ++z_) {                                                                               \
            atomicAdd(&g_prof[base + z_], acc_[z_]);                                                                   \
        }                                                                                                              \
    }
#else
#define VC_PT_BEGIN
#define VC_PT(k)
#define VC_PT_END(on, base)
#endif

// Descriptors, from a tile's shared-memory address in units of 16 bytes (``a16``; the tiles are 1024-byte aligned).
// An E4M3 tile X[128 rows][128 bytes] is kept row-major with the 128-byte swizzle (one TMA box). Read K-major its
// rows are M / N and a K step of 32 is 32 bytes further along the row; read MN-major its rows are K and a K step
// is 32 rows = 4096 bytes further down.
constexpr uint64_t kDescSw = (uint64_t(2) << 61) | (uint64_t(1) << 46) | (uint64_t(1024 >> 4) << 32);
__device__ __forceinline__ uint32_t a16_of(const void *tile) {
    return (smem_u32(tile) & 0x3FFFFu) >> 4;
}
__device__ __forceinline__ uint64_t desc_k(uint32_t a16, int kb) {
    return kDescSw | uint64_t((1u << 16) + a16 + 2u * uint32_t(kb));
}
__device__ __forceinline__ uint64_t desc_mn(uint32_t a16, int kb) {
    return kDescSw | uint64_t(a16 + 256u * uint32_t(kb));
}
/** @brief Descriptor of a scale tile for ``tcgen05.cp`` (no swizzle; 16 bytes a lane, 128 bytes to the next 8). */
__device__ __forceinline__ uint64_t sf_desc(uint32_t a16) {
    return (uint64_t(1) << 46) | (uint64_t(128 >> 4) << 32) | uint64_t((1u << 16) + a16);
}
/** @brief Instruction descriptor of kind::f8f6f4, E4M3 x E4M3 -> fp32, 128 x 128; ``*_mn`` = MN-major operand. */
__device__ __forceinline__ uint32_t idesc_f8(uint32_t a_mn, uint32_t b_mn) {
    return ((128u >> 4) << 24) | ((128u >> 3) << 17) | (b_mn << 16) | (a_mn << 15) | (1u << 4);
}
/** @brief Instruction descriptor of kind::mxf8f6f4, 128 x 128, K block ``kb`` of both scale tiles. */
__device__ __forceinline__ uint32_t idesc_mx(uint32_t a_mn, uint32_t b_mn, uint32_t kb) {
    return ((kb & 3u) << 29) | (1u << 27) | (1u << 23) | ((128u >> 3) << 17) | (b_mn << 16) | (a_mn << 15) |
           ((kb & 3u) << 4);
}
/** @brief Byte offset of 16-byte chunk ``ch`` (0..7) of row ``row`` inside a swizzled E4M3 tile. */
__device__ __forceinline__ int tile8_off(int row, int ch) {
    return row * 128 + ((ch ^ (row & 7)) << 4);
}
/** @brief Byte offset of 16-byte chunk ``ch`` (0..15) of row ``row`` inside a swizzled bf16 tile of two panels. */
__device__ __forceinline__ int tile_off(int row, int ch) {
    return (ch >> 3) * kPanel + row * 128 + (((ch & 7) ^ (row & 7)) << 4);
}
/** @brief Byte offset of four fp32 (columns ``4 x ..``) of row ``row`` in a swizzled [32 rows x 32 columns] slot. */
__device__ __forceinline__ int slot_off(int row, int x) {
    return row * 128 + ((x ^ (row & 7)) << 4);
}
/** @brief 2^e as fp32, ``e`` in [-126, 127]. */
__device__ __forceinline__ float pow2i(int e) {
    return __uint_as_float(uint32_t(e + 127) << 23);
}
__device__ __forceinline__ uint32_t sf_code(int v) {
    return uint32_t(min(max(v, 0), 254));
}

/** Kernel parameters (by value, grid constant: the tensor maps are read from parameter space). */
struct Params {
    CUtensorMap tkq, trq, tqq, thq; // uint8 [BH, rows, 128], box 128 x 128
    CUtensorMap tdk, tdv;           // bf16 [B, Sk, H, D] results, box 128 rows x 64 columns
    CUtensorMap tdqr;               // fp32 [BH, NQ * 128, D] dQ accumulator, box 32 rows x 32 columns
    const uint8_t *rec;
    const int8_t *ek, *er;
    int32_t B, H, Sq, Sk, NQ, NK, NB;
    float out_scale;
};

/** What a query tile brings besides its two code tiles: per-column terms and its exponents. */
struct Rec {
    float cb8[kRows];  // 8 * (-n) per query column
    float cold[kRows]; // additive term of G per query column
    int8_t aux[32];    // eq, eh[4], eg, 0 ...
};
static_assert(sizeof(Rec) == kRec, "layout of a visiting record");

struct Smem {
    alignas(1024) uint8_t xk[kTile8];           // owner: K^ codes
    alignas(1024) uint8_t xr[kTile8];           // owner: R^ codes
    alignas(1024) uint8_t yq[kStages][kTile8];  // visiting: Q^ codes
    alignas(1024) uint8_t yh[kStages][kTile8];  // visiting: H^ codes
    alignas(1024) uint8_t sg[2][kTile8];        // E4M3(dS), by item parity: dq(i) reads it while dS(i + 1) is written
    alignas(1024) uint8_t red[kSlots * kPanel]; // dQ on its way out: [32 x 32] fp32 slots, kSlots a hand-off warp
    alignas(128) uint8_t sfp[kSf];              // scale tiles the compute threads write per item: the bytes (dv),
    alignas(128) uint8_t sfsk[2][kSf];          // dS read K-major (dk) and
    alignas(128) uint8_t sfsm[2][kSf];          // dS read MN-major (dq), both by item parity like dS
    alignas(128) uint8_t ones[kSf];             // 2^0 everywhere
    alignas(16) Rec rec[kStages];               // visiting: the tile's record
    alignas(16) uint64_t bar_sc;                // issuer: scores of an item are in TMEM
    uint64_t bar_dp;                            // issuer: dP of an item is in TMEM
    uint64_t bar_a1;                            // issuer: dk of the item has accumulated (and its dv before it)
    uint64_t bar_dq;                            // issuer: an item's dQ is in TMEM
    uint64_t bar_b;                             // compute: the raw dP of an item is in registers
    uint64_t bar_p;                             // compute: the item's bytes are in TMEM (over the raw dP)
    uint64_t bar_st;                            // compute: dS is in shared memory
    uint64_t bar_dr;                            // hand-off: an item's dQ is in registers
    uint64_t tbar_x;                            // TMA of the owner tiles
    uint64_t tbar_y[kStages];                   // TMA of a visiting stage
    uint32_t tmem_base;
};
static_assert(sizeof(Smem) <= 232448, "the program must fit the 227 KB shared-memory limit");

// ------------------------------------------------------------------ the program

/**
 * @brief One KV chunk (128 keys) against every query tile: dk, dv of the chunk, and its part of every dq.
 * Grid ``(NK, B * H)``.
 */
__global__ void __launch_bounds__(kThreads, 1) vc_main(const __grid_constant__ Params p) {
    extern __shared__ __align__(1024) uint8_t raw[];
    Smem &sm      = *reinterpret_cast<Smem *>(raw);
    const int tid = threadIdx.x, warp = tid >> 5;
    const int c = blockIdx.x, bh = blockIdx.y;
    const int b = bh / p.H, hh = bh % p.H;
    const int nk      = min(kRows, p.Sk - c * kRows);
    const int n_items = p.NQ;
    const int bsel    = p.NB == 1 ? 0 : c; // the block of ``cold`` / ``aux`` this chunk reads

    if (warp == 0) {
        tmem_alloc(&sm.tmem_base, kTmemCols);
        tmem_relinquish();
    }
    if (tid == kIssuer) {
        mbar_init(&sm.bar_sc, 1);
        mbar_init(&sm.bar_dp, 1);
        mbar_init(&sm.bar_a1, 1);
        mbar_init(&sm.bar_dq, 1);
        mbar_init(&sm.bar_b, kCompute);
        mbar_init(&sm.bar_p, kCompute);
        mbar_init(&sm.bar_st, kCompute);
        mbar_init(&sm.bar_dr, kThreads - kEgress);
        mbar_init(&sm.tbar_x, 1);
#pragma unroll
        for (int s = 0; s < kStages; ++s) {
            mbar_init(&sm.tbar_y[s], 1);
        }
    }
    if (tid < kSf / 4) {
        reinterpret_cast<uint32_t *>(sm.ones)[tid] = 0x7f7f7f7fu; // UE8M0 127 = 2^0
    }
    fence_async_shared();
    __syncthreads();
    const uint32_t tm = sm.tmem_base;

    // Every role runs to the end of the program on its own branch. The branches meet only at barriers, the same
    // ones in the same order: S1 owner tiles in, S2 pipeline done, S3 results staged, S4 results stored.
    if (tid >= kCompute && tid < kEgress) {
        // ---------------------------------------------------------------- service: two issuing warps, the loader
        setmaxnreg_dec<kRegService>();
        // Each issuing warp runs its issue code on all lanes and lane 0 fires. Two of them, because an issue is
        // more work for its thread than for the tensor core: one stream would set the pace of the program.
        const int role      = warp - (kIssuer >> 5); // 0: scores and dP; 1: dq, dv, dk; 2: the loader's warp
        const uint32_t fire = (tid & 31) == 0;
        auto issue          = [&](int t) { // query tile t into its stage
            const int st = t % kStages;
            mbar_expect_tx(&sm.tbar_y[st], 2 * kTile8 + kRec);
            tma_load_3d(&p.tqq, sm.yq[st], &sm.tbar_y[st], 0, t * kRows, bh);
            tma_load_3d(&p.thq, sm.yh[st], &sm.tbar_y[st], 0, t * kRows, bh);
            bulk_load(&sm.rec[st], p.rec + ((int64_t(bh) * p.NB + bsel) * p.NQ + t) * kRec, kRec, &sm.tbar_y[st]);
        };
        if (tid == kLoader) {
            mbar_expect_tx(&sm.tbar_x, 2 * kTile8);
            tma_load_3d(&p.tkq, sm.xk, &sm.tbar_x, 0, c * kRows, bh);
            tma_load_3d(&p.trq, sm.xr, &sm.tbar_x, 0, c * kRows, bh);
            for (int t = 0; t < min(kStages, n_items); ++t) {
                issue(t);
            }
        }
        mbar_wait(&sm.tbar_x, 0);
        __syncthreads();                                        // S1
        constexpr uint32_t kT16 = kTile8 >> 4, kS16 = kSf >> 4; // a stage / parity further, in 16-byte units
        if (role == 0) {
            // ---- scores and dP, one item ahead of the threads
            const uint32_t a_xk = a16_of(sm.xk), a_xr = a16_of(sm.xr), a_yq = a16_of(sm.yq), a_yh = a16_of(sm.yh);
            auto scores = [&](int st) { // S2 = K^ Q^T -> X
#pragma unroll
                for (int kb = 0; kb < 4; ++kb) {
                    mma_f8(fire, tm + T_X, desc_k(a_xk, kb), desc_k(a_yq + st * kT16, kb), idesc_f8(0, 0), kb > 0);
                }
                mma_commit(fire, &sm.bar_sc);
            };
            auto dps = [&](int st) { // raw dP = R^ H^T -> Y
#pragma unroll
                for (int kb = 0; kb < 4; ++kb) {
                    mma_f8(fire, tm + T_Y, desc_k(a_xr, kb), desc_k(a_yh + st * kT16, kb), idesc_f8(0, 0), kb > 0);
                }
                mma_commit(fire, &sm.bar_dp);
            };
            mbar_wait(&sm.tbar_y[0], 0);
            scores(0);
            dps(0);
            VC_PT_BEGIN
            for (int i = 0; i + 1 < n_items; ++i) {
                const int sn = (i + 1) % kStages;
                // X is free for the next scores once dQ(i - 1) has left it (for the first item: once its own
                // scores have been read, which the dP barrier implies)
                if (i > 0) {
                    mbar_wait(&sm.bar_dr, (i - 1) & 1);
                } else {
                    mbar_wait(&sm.bar_b, 0);
                }
                VC_PT(0)
                mbar_wait(&sm.tbar_y[sn], ((i + 1) / kStages) & 1);
                VC_PT(1)
                scores(sn);
                VC_PT(2)
                mbar_wait(&sm.bar_a1, i & 1); // dk(i) is done: the scale zones in Y are no longer needed
                VC_PT(3)
                dps(sn);
                VC_PT(4)
            }
            VC_PT_END(fire, 0)
        } else if (role == 1) {
            // ---- the gradient products of an item
            const uint32_t a_xk = a16_of(sm.xk), a_yq = a16_of(sm.yq), a_yh = a16_of(sm.yh), a_sg = a16_of(sm.sg);
            const uint32_t a_sfp = a16_of(sm.sfp), a_sfk = a16_of(sm.sfsk), a_sfm = a16_of(sm.sfsm);
            const uint64_t d_ones = sf_desc(a16_of(sm.ones));
            auto dq               = [&](int par) { // dq = dS^T K^ -> X: the dS tile and the K^ tile both read MN-major
                cp_scale(fire, tm + T_ZA, sf_desc(a_sfm + par * kS16));
#pragma unroll
                for (int kb = 0; kb < 4; ++kb) {
                    mma_mx(fire,
                           tm + T_X,
                           desc_mn(a_sg + par * kT16, kb),
                           desc_mn(a_xk, kb),
                           idesc_mx(1, 1, kb),
                           tm + T_ZA,
                           tm + T_ZB,
                           kb > 0);
                }
                mma_commit(fire, &sm.bar_dq);
            };
            VC_PT_BEGIN
            for (int i = 0; i < n_items; ++i) {
                const int st = i % kStages, par = i & 1;
                // dP(i) is in registers: Y is free for the scale zones. The compute threads wrote the tiles read
                // from here on; this fence shows them to the tensor core.
                mbar_wait(&sm.bar_b, par);
                VC_PT(0)
                fence_async_shared();
                cp_scale(fire, tm + T_ZB, d_ones); // the second operand's scales are 2^0 in all three products
                if (i > 0) {
                    dq(par ^ 1); // dq(i - 1) over X first: the hand-off threads take it, which frees X
                }
                mbar_wait(&sm.bar_p, par); // the bytes of item i are in Y
                VC_PT(4)
                cp_scale(fire, tm + T_ZA, sf_desc(a_sfp));
#pragma unroll
                for (int kb = 0; kb < 4; ++kb) { // dv += W^T H^: the bytes in Y, the H^ tile read MN-major
                    mma_mx_t(fire,
                             tm + T_A2,
                             tm + T_PB + 64u * uint32_t(kb >> 1) + 8u * uint32_t(kb & 1),
                             desc_mn(a_yh + st * kT16, kb),
                             idesc_mx(0, 1, kb),
                             tm + T_ZA,
                             tm + T_ZB,
                             1);
                }
                VC_PT(1)
                mbar_wait(&sm.bar_st, par); // dS of item i is in shared memory
                VC_PT(2)
                fence_async_shared();
                cp_scale(fire, tm + T_ZA, sf_desc(a_sfk + par * kS16));
#pragma unroll
                for (int kb = 0; kb < 4; ++kb) { // dk += dS Q^
                    mma_mx(fire,
                           tm + T_A1,
                           desc_k(a_sg + par * kT16, kb),
                           desc_mn(a_yq + st * kT16, kb),
                           idesc_mx(0, 1, kb),
                           tm + T_ZA,
                           tm + T_ZB,
                           1);
                }
                mma_commit(fire, &sm.bar_a1);
                VC_PT(3)
            }
            VC_PT_END(fire, 8)
            if (n_items > 1) {
                mbar_wait(&sm.bar_dr, (n_items - 2) & 1);
            }
            dq((n_items - 1) & 1); // the last item's dQ: no dP was issued after its dk, the zones are intact
        } else if (tid == kLoader) {
            for (int t = kStages; t < n_items; ++t) {
                mbar_wait(&sm.bar_a1, (t - kStages) & 1); // dk of the stage's last item is done: the stage is free
                issue(t);
            }
        }
        __syncthreads(); // S2
        __syncthreads(); // S3
        if (tid == kIssuer) {
            tma_store_4d(&p.tdk, sm.red, 0, hh, c * kRows, b);
            tma_store_4d(&p.tdk, sm.red + kPanel, 64, hh, c * kRows, b);
            tma_store_4d(&p.tdv, sm.yq[0], 0, hh, c * kRows, b);
            tma_store_4d(&p.tdv, sm.yq[0] + kPanel, 64, hh, c * kRows, b);
            bulk_commit();
            bulk_wait_all();
        }
        __syncthreads(); // S4
    } else if (tid >= kEgress) {
        // ---------------------------------------------------------------- dQ hand-off: TMEM -> accumulator
        // One thread per TMEM lane takes the item's whole row of dQ (128 fp32) as soon as its matmul is done,
        // which frees those columns for the next item's scores, then sends it in four boxes of 32 columns through
        // the warp's slots in turn (the reduce-add of a box has read its slot before the slot is written again).
        setmaxnreg_inc<kRegEgress>();
        __syncthreads(); // S1
        {
            const int lane = tid & 31, w4 = warp & 3;
            uint8_t *slots = sm.red + w4 * (kSlots * 32 * 128);
            int nsend      = 0;
            VC_PT_BEGIN
            for (int i = 0; i < n_items; ++i) {
                const int m0 = i * kRows + 32 * w4;
                uint32_t a[128];
                mbar_wait(&sm.bar_dq, i & 1);
                VC_PT(0)
                tmem_ld32(a, tm + T_X);
                tmem_ld32(a + 32, tm + T_X + 32);
                tmem_ld32(a + 64, tm + T_X + 64);
                tmem_ld32(a + 96, tm + T_X + 96);
                tmem_wait_ld();
                mbar_arrive(&sm.bar_dr);
                VC_PT(1)
#pragma unroll
                for (int cc = 0; cc < 4; ++cc) {
                    uint8_t *slot = slots + (nsend % kSlots) * (32 * 128);
                    nsend += 1;
                    if (lane == 0) {
                        bulk_wait_read2(); // the box this slot sent kSlots sends ago has been read
                    }
                    __syncwarp();
#pragma unroll
                    for (int x = 0; x < 8; ++x) {
                        const int q = 32 * cc + 4 * x;
                        *reinterpret_cast<uint4 *>(slot + slot_off(lane, x)) =
                            make_uint4(a[q], a[q + 1], a[q + 2], a[q + 3]);
                    }
                    fence_async_shared();
                    __syncwarp();
                    if (lane == 0) {
                        tma_reduce_add_3d(&p.tdqr, slot, 32 * cc, m0, bh);
                        bulk_commit();
                    }
                }
                VC_PT(2)
            }
            VC_PT_END(tid == kEgress, 16)
            if (lane == 0) {
                bulk_wait_all();
            }
        }
        __syncthreads(); // S2
        __syncthreads(); // S3
        __syncthreads(); // S4
    } else {
        // ---------------------------------------------------------------- compute: the bytes and dS
        setmaxnreg_inc<kRegCompute>();
        const int row = tid & 127, g = tid >> 7;        // TMEM lane = key row; column half
        const int lane = tid & 31, jq = (tid >> 5) & 3; // lane of the warp; the warp's 32-key block
        const bool dead = row >= nk;                    // a key row past the end of the sequence
        const int ek = int(p.ek[int64_t(bh) * p.NK + c]), er = int(p.er[int64_t(bh) * p.NK + c]);
        {
            uint32_t z[16];
#pragma unroll
            for (int x = 0; x < 16; ++x) {
                z[x] = 0u;
            }
#pragma unroll
            for (int x = 0; x < 4; ++x) { // dk, dv start at zero: every product step then accumulates
                tmem_st16(tm + T_A1 + 64 * g + 16 * x, z);
                tmem_st16(tm + T_A2 + 64 * g + 16 * x, z);
            }
            tmem_wait_st();
        }
        __syncthreads(); // S1
        VC_PT_BEGIN
        for (int i = 0; i < n_items; ++i) {
            const int st     = i % kStages;
            const float *cb8 = sm.rec[st].cb8 + 64 * g, *cold = sm.rec[st].cold + 64 * g;
            mbar_wait(&sm.bar_sc, i & 1);
            VC_PT(0)
            const int8_t *aux = sm.rec[st].aux;
            const int eq = int(aux[0]), eg = int(aux[5]);
            const int eh0 = int(aux[1 + 2 * g]), eh1 = int(aux[2 + 2 * g]);
            // ---- phase A: t = 8 (S2 - n); the block's reference A; the bytes (stored once dP has been read)
            const float m8  = pow2i(ek + eq + 3);
            const float2 m2 = make_float2(m8, m8);
            float2 t[32]; // two columns a register pair: the packed fp32 x 2 instructions halve the arithmetic
            int ag[2];
#pragma unroll
            for (int cc = 0; cc < 2; ++cc) {
                uint32_t s[32];
                tmem_ld32(s, tm + T_X + 64 * g + 32 * cc);
                tmem_wait_ld();
                float mx = kNegBig;
#pragma unroll
                for (int x = 0; x < 8; ++x) {
                    const int a     = 16 * cc + 2 * x;
                    const float4 cb = *reinterpret_cast<const float4 *>(cb8 + 32 * cc + 4 * x);
                    const float2 u0 =
                        __ffma2_rn(make_float2(as_f(s[4 * x]), as_f(s[4 * x + 1])), m2, make_float2(cb.x, cb.y));
                    const float2 u1 =
                        __ffma2_rn(make_float2(as_f(s[4 * x + 2]), as_f(s[4 * x + 3])), m2, make_float2(cb.z, cb.w));
                    t[a] = u0, t[a + 1] = u1;
                    mx = fmaxf(fmaxf(mx, fmaxf(u0.x, u0.y)), fmaxf(u1.x, u1.y));
                }
                // ceil(max (S2 - n)) of the lane's 32 queries, then of the warp's 32 keys: one reference a block
                const float cm = fmaxf(ceilf((dead ? kNegBig : mx) * 0.125f), -1000.f);
                ag[cc]         = __reduce_max_sync(0xffffffffu, int(cm));
            }
            uint32_t w[16];
#pragma unroll
            for (int cc = 0; cc < 2; ++cc) {
                const float pb   = dead ? kNegBig : float(8 * (7 - ag[cc])) + 55.65f;
                const float2 pb2 = make_float2(pb, pb);
#pragma unroll
                for (int x = 0; x < 8; ++x) {
                    const float2 v0 = __fadd2_rn(t[16 * cc + 2 * x], pb2), v1 = __fadd2_rn(t[16 * cc + 2 * x + 1], pb2);
                    w[8 * cc + x] = f2ip_u8x4(v0.x, v0.y, v1.x, v1.y);
                }
            }
            {
                // the three scale tiles of the item: a code for (operand row, K block) sits at
                // (row % 32) * 16 + (row / 32) * 4 + block
                const int sk0 = 127 + eg + ag[0] + eh0 - 8, sk1 = 127 + eg + ag[1] + eh1 - 8;
                const int at = lane * 16 + jq * 4 + 2 * g;
                *reinterpret_cast<uint16_t *>(sm.sfp + at) =
                    uint16_t(sf_code(120 + ag[0] + eh0) | (sf_code(120 + ag[1] + eh1) << 8));
                *reinterpret_cast<uint16_t *>(sm.sfsk[i & 1] + at) =
                    uint16_t(sf_code(sk0 + eq) | (sf_code(sk1 + eq) << 8));
                sm.sfsm[i & 1][lane * 16 + (2 * g) * 4 + jq]     = uint8_t(sf_code(sk0 + ek));
                sm.sfsm[i & 1][lane * 16 + (2 * g + 1) * 4 + jq] = uint8_t(sf_code(sk1 + ek));
            }
            fence_async_shared();
            VC_PT(1)
            // ---- phase B: dS = W * (dP + cold), E4M3, into the shared tile
            mbar_wait(&sm.bar_dp, i & 1);
            VC_PT(2)
            uint32_t d[64];
            tmem_ld32(d, tm + T_Y + 64 * g);
            tmem_ld32(d + 32, tm + T_Y + 64 * g + 32);
            tmem_wait_ld();
            mbar_arrive(&sm.bar_b);
            tmem_st16(tm + T_PB + 64 * g, w); // the bytes, over the thread's own raw dP columns
            tmem_wait_st();
            mbar_arrive(&sm.bar_p);
            const float mg   = pow2i(er - eg + 1);
            const float2 mg2 = make_float2(mg, mg);
            uint8_t *sg      = sm.sg[i & 1];
#pragma unroll
            for (int x = 0; x < 4; ++x) { // 16 columns = one 16-byte chunk of the row at a time
                uint32_t y[4];
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int a       = 16 * x + 4 * u;
                    const uint32_t wb = w[4 * x + u];
                    const uint32_t lo = e4m3x2_to_bf16x2(wb), hi = e4m3x2_to_bf16x2(wb >> 16);
                    const float4 cd = *reinterpret_cast<const float4 *>(cold + a);
                    const float2 y0 =
                        __fmul2_rn(make_float2(as_f(lo << 16), as_f(lo & 0xffff0000u)),
                                   __ffma2_rn(make_float2(as_f(d[a]), as_f(d[a + 1])), mg2, make_float2(cd.x, cd.y)));
                    const float2 y1 = __fmul2_rn(
                        make_float2(as_f(hi << 16), as_f(hi & 0xffff0000u)),
                        __ffma2_rn(make_float2(as_f(d[a + 2]), as_f(d[a + 3])), mg2, make_float2(cd.z, cd.w)));
                    y[u] = e4m3x4(y0.x, y0.y, y1.x, y1.y);
                }
                *reinterpret_cast<uint4 *>(sg + tile8_off(row, 4 * g + x)) = make_uint4(y[0], y[1], y[2], y[3]);
            }
            fence_async_shared();
            mbar_arrive(&sm.bar_st);
            VC_PT(3)
        }
        VC_PT_END(tid == 0, 24)
        mbar_wait(&sm.bar_a1, (n_items - 1) & 1);
        __syncthreads(); // S2
                         // dk, dv of the chunk: bf16, staged as swizzled tiles of two panels for the TMA store
#pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
            const int c0 = 64 * g + 32 * cc;
            uint32_t a[32], v[32], ok[16], ov[16];
            tmem_ld32(a, tm + T_A1 + c0);
            tmem_ld32(v, tm + T_A2 + c0);
            tmem_wait_ld();
#pragma unroll
            for (int x = 0; x < 16; ++x) {
                ok[x] = pack2(as_f(a[2 * x]) * p.out_scale, as_f(a[2 * x + 1]) * p.out_scale);
                ov[x] = pack2(as_f(v[2 * x]), as_f(v[2 * x + 1]));
            }
#pragma unroll
            for (int x = 0; x < 4; ++x) {
                const int off = tile_off(row, 8 * g + 4 * cc + x);
                *reinterpret_cast<uint4 *>(sm.red + off) =
                    make_uint4(ok[4 * x], ok[4 * x + 1], ok[4 * x + 2], ok[4 * x + 3]);
                *reinterpret_cast<uint4 *>(sm.yq[0] + off) =
                    make_uint4(ov[4 * x], ov[4 * x + 1], ov[4 * x + 2], ov[4 * x + 3]);
            }
        }
        fence_async_shared();
        __syncthreads(); // S3
        __syncthreads(); // S4
        if (warp == 0) {
            tmem_dealloc(tm, kTmemCols);
        }
    }
}

// ------------------------------------------------------------------ preparation
//
// Plain kernels, one CTA per 128-row tile, thread = row. They re-reference the forward's decoded operands to
// E4M3 codes under one exponent per tile, quantise dO, and form the per-query terms.

constexpr float kLog2e = 1.4426950408889634f;

__device__ __forceinline__ float bf_lo(uint32_t w) {
    return __uint_as_float(w << 16);
}
__device__ __forceinline__ float bf_hi(uint32_t w) {
    return __uint_as_float(w & 0xffff0000u);
}
/** @brief The larger magnitude of the two bf16 of a word, as bf16 bits without the sign. */
__device__ __forceinline__ uint32_t mag2(uint32_t w) {
    return max(w & 0x7fffu, (w >> 16) & 0x7fffu);
}
/** @brief Sixteen bf16 (two uint4) times ``sc`` -> sixteen E4M3 codes. */
__device__ __forceinline__ uint4 encode16(uint4 a, uint4 b, float sc) {
    return make_uint4(e4m3x4(bf_lo(a.x) * sc, bf_hi(a.x) * sc, bf_lo(a.y) * sc, bf_hi(a.y) * sc),
                      e4m3x4(bf_lo(a.z) * sc, bf_hi(a.z) * sc, bf_lo(a.w) * sc, bf_hi(a.w) * sc),
                      e4m3x4(bf_lo(b.x) * sc, bf_hi(b.x) * sc, bf_lo(b.y) * sc, bf_hi(b.y) * sc),
                      e4m3x4(bf_lo(b.z) * sc, bf_hi(b.z) * sc, bf_lo(b.w) * sc, bf_hi(b.w) * sc));
}
/** @brief floor(log2(x)) - 7 of a positive fp32 (the exponent that puts it in [2^7, 2^8)); -7 for zero. */
__device__ __forceinline__ int tile_exp(float amax) {
    const int e = int(__float_as_uint(amax) >> 23) - 127;
    return amax > 0.f ? min(max(e - 7, -100), 100) : -7;
}

/**
 * @brief A row of 128 bf16 at ``src`` -> its codes at ``dst`` under the exponent of its 128-row tile, which
 * the 128 threads (thread = row) agree on. Optionally the largest row norm of the tile.
 */
__device__ __forceinline__ void
    encode_tile_row(const uint4 *src, bool live, uint4 *dst, int8_t *exp, float *rnorm, uint32_t *smx, uint32_t *sss) {
    const int tid = threadIdx.x;
    uint32_t mx   = 0u;
    float ss      = 0.f;
    if (live) {
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            const uint4 v = src[c];
            mx            = max(max(mx, max(mag2(v.x), mag2(v.y))), max(mag2(v.z), mag2(v.w)));
            if (rnorm) {
                ss = fmaf(bf_lo(v.x), bf_lo(v.x), fmaf(bf_hi(v.x), bf_hi(v.x), ss));
                ss = fmaf(bf_lo(v.y), bf_lo(v.y), fmaf(bf_hi(v.y), bf_hi(v.y), ss));
                ss = fmaf(bf_lo(v.z), bf_lo(v.z), fmaf(bf_hi(v.z), bf_hi(v.z), ss));
                ss = fmaf(bf_lo(v.w), bf_lo(v.w), fmaf(bf_hi(v.w), bf_hi(v.w), ss));
            }
        }
    }
    mx                   = __reduce_max_sync(0xffffffffu, mx);
    const uint32_t ssmax = __reduce_max_sync(0xffffffffu, __float_as_uint(ss)); // non-negative: bits order
    if ((tid & 31) == 0) {
        smx[tid >> 5] = mx;
        sss[tid >> 5] = ssmax;
    }
    __syncthreads();
    mx          = max(max(smx[0], smx[1]), max(smx[2], smx[3]));
    const int e = tile_exp(bf_lo(mx));
    if (tid == 0) {
        *exp = int8_t(e);
        if (rnorm) {
            *rnorm = sqrtf(__uint_as_float(max(max(sss[0], sss[1]), max(sss[2], sss[3]))));
        }
    }
    const float sc = pow2i(-e);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        dst[c] = live ? encode16(src[2 * c], src[2 * c + 1], sc) : make_uint4(0u, 0u, 0u, 0u);
    }
}

/**
 * @brief Codes of a ``[B, S, H, 128]`` bf16 tensor with one exponent per 128-row tile: ``x = code * 2^e``.
 * Grid ``(tiles, B * H)``, 128 threads. Optionally the largest row norm of the tile.
 */
__global__ void __launch_bounds__(kRows)
    vc_prep_tile(const uint4 *x, uint4 *codes, int8_t *exps, float *rnorm, int S, int H, int NT) {
    __shared__ uint32_t smx[4], sss[4];
    const int t = blockIdx.x, bh = blockIdx.y, row = t * kRows + threadIdx.x;
    const int64_t at = int64_t(bh) * NT + t;
    encode_tile_row(x + ((int64_t(bh / H) * S + row) * H + bh % H) * 16, row < S, codes + (at * kRows + threadIdx.x) * 8,
                    exps + at, rnorm ? rnorm + at : nullptr, smx, sss);
}

// The same code tiles straight from the model's q, k, v: the rotation, the MXFP8 round trip and the block
// means of the torch preparation (nunchux.attnbwd.vc._operands) fused in front of the tile exponent.

/** @brief The MX exponent of a block: the smallest ``e`` with ``amax <= 448 * 2^e``; 0 for an all-zero block. */
__device__ __forceinline__ int mx_exp(float amax) {
    const uint32_t b = __float_as_uint(amax);
    return amax > 0.f ? max(int(b >> 23) - 135 + int((b & 0x7fffffu) > 0x600000u), -120) : 0;
}
/** @brief 32 fp32 through the MXFP8 round trip under their one scale: E4M3 values times ``2^e``. */
__device__ __forceinline__ void mx_roundtrip(float *y) {
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        amax = fmaxf(amax, fabsf(y[i]));
    }
    const int e      = mx_exp(amax);
    const float down = pow2i(-e), up = pow2i(e);
#pragma unroll
    for (int i = 0; i < 32; i += 4) {
        const uint32_t code = e4m3x4(y[i] * down, y[i + 1] * down, y[i + 2] * down, y[i + 3] * down);
        const uint32_t lo = e4m3x2_to_bf16x2(code), hi = e4m3x2_to_bf16x2(code >> 16);
        y[i] = bf_lo(lo) * up, y[i + 1] = bf_hi(lo) * up, y[i + 2] = bf_lo(hi) * up, y[i + 3] = bf_hi(hi) * up;
    }
}

/**
 * @brief Codes of Q^ or K^ from the model's rows: the Hadamard rotation in blocks of ``HB`` (``gain`` its
 * normalisation), the fold, the MXFP8 round trip per 32 channels, then one exponent per 128-row tile.
 * ``pi``: the order of the rows, or null. Grid ``(tiles, B * H)``, thread = row; the row stays in registers.
 */
template <int HB>
__global__ void __launch_bounds__(kRows) vc_prep_rot(
    const uint4 *x, const int64_t *pi, uint4 *codes, int8_t *exps, float gain, float fold, int S, int H, int NT) {
    __shared__ uint32_t smx[4];
    const int tid = threadIdx.x, t = blockIdx.x, bh = blockIdx.y;
    const int row = t * kRows + tid;
    float y[kD];
    float amax = 0.f;
    if (row < S) {
        const int64_t r  = pi ? pi[int64_t(bh) * S + row] : row;
        const uint4 *src = x + ((int64_t(bh / H) * S + r) * H + bh % H) * 16;
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            const uint4 v = src[c];
            float *d      = y + 8 * c;
            d[0] = bf_lo(v.x), d[1] = bf_hi(v.x), d[2] = bf_lo(v.y), d[3] = bf_hi(v.y);
            d[4] = bf_lo(v.z), d[5] = bf_hi(v.z), d[6] = bf_lo(v.w), d[7] = bf_hi(v.w);
        }
#pragma unroll
        for (int len = 1; len < HB; len <<= 1) { // x @ H, Sylvester order
#pragma unroll
            for (int i = 0; i < kD; i += 2 * len) {
#pragma unroll
                for (int j = i; j < i + len; ++j) {
                    const float lo = y[j], hi = y[j + len];
                    y[j] = lo + hi, y[j + len] = lo - hi;
                }
            }
        }
#pragma unroll
        for (int c = 0; c < kD; ++c) {
            y[c] = y[c] * gain * fold;
        }
#pragma unroll
        for (int c = 0; c < kD; c += 32) {
            mx_roundtrip(y + c);
        }
#pragma unroll
        for (int c = 0; c < kD; ++c) {
            amax = fmaxf(amax, fabsf(y[c]));
        }
    }
    uint32_t mx = __reduce_max_sync(0xffffffffu, __float_as_uint(amax)); // non-negative: bits order
    if ((tid & 31) == 0) {
        smx[tid >> 5] = mx;
    }
    __syncthreads();
    mx               = max(max(smx[0], smx[1]), max(smx[2], smx[3]));
    const int e      = tile_exp(__uint_as_float(mx));
    const int64_t at = int64_t(bh) * NT + t;
    if (tid == 0) {
        exps[at] = int8_t(e);
    }
    const float sc = pow2i(-e);
    uint4 *dst     = codes + (at * kRows + tid) * 8;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        const float *d = y + 16 * c;
        dst[c]         = row < S ? make_uint4(e4m3x4(d[0] * sc, d[1] * sc, d[2] * sc, d[3] * sc),
                                              e4m3x4(d[4] * sc, d[5] * sc, d[6] * sc, d[7] * sc),
                                              e4m3x4(d[8] * sc, d[9] * sc, d[10] * sc, d[11] * sc),
                                              e4m3x4(d[12] * sc, d[13] * sc, d[14] * sc, d[15] * sc))
                                  : make_uint4(0u, 0u, 0u, 0u);
    }
}

/**
 * @brief Codes of R^ and the block mean from the model's values, a 128-row tile of the order ``pi``: the mean
 * of the tile's rows (bf16, to ``mu``; null: no smoothing), the residual, the MXFP8 round trip per 32 rows of
 * a channel, then one exponent for the tile. Grid ``(tiles, B * H)``; a thread is a row to read and to encode,
 * a channel in between.
 */
__global__ void __launch_bounds__(kRows) vc_prep_val(
    const uint4 *v, const int64_t *pi, uint16_t *mu, uint4 *codes, int8_t *exps, float *rnorm, int S, int H, int NT) {
    __shared__ __align__(16) uint16_t tile[kRows][kD];
    __shared__ uint32_t smx[4], sss[4];
    const int tid = threadIdx.x, t = blockIdx.x, bh = blockIdx.y;
    const int row = t * kRows + tid, n = min(kRows, S - t * kRows); // rows of the tile inside the sequence
    uint4 *mine   = reinterpret_cast<uint4 *>(tile[tid]);
    const int64_t r  = row < S ? (pi ? pi[int64_t(bh) * S + row] : row) : 0;
    const uint4 *src = v + ((int64_t(bh / H) * S + r) * H + bh % H) * 16;
#pragma unroll
    for (int c = 0; c < 16; ++c) {
        mine[c] = row < S ? src[c] : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();
    float m = 0.f;
    if (mu) {
        float sum = 0.f;
#pragma unroll
        for (int r = 0; r < kRows; ++r) { // rows past the sequence are zero
            sum += bf_lo(tile[r][tid]);
        }
        const uint32_t bits = pack2(sum / float(n), 0.f) & 0xffffu;
        mu[((int64_t(bh / H) * NT + t) * H + bh % H) * kD + tid] = uint16_t(bits);
        m = bf_lo(bits);
    }
#pragma unroll
    for (int g = 0; g < kRows; g += 32) { // rows past the sequence are zero: they never raise a block's scale
        float y[32];
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            y[i] = g + i < n ? bf_lo(tile[g + i][tid]) - m : 0.f;
        }
        mx_roundtrip(y);
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            if (g + i < n) {
                tile[g + i][tid] = uint16_t(__float_as_uint(y[i]) >> 16); // an MX value is exact in bf16
            }
        }
    }
    __syncthreads();
    const int64_t at = int64_t(bh) * NT + t;
    encode_tile_row(mine, row < S, codes + (at * kRows + tid) * 8, exps + at, rnorm + at, smx, sss);
}

// ------------------------------------------------------------------ value grouping
//
// Lloyd's k-means over the value rows of a head, and the rows sorted by label: the order V-Smooth reads K and V
// in. An iteration is four kernels: the labels, where each label's rows start, the sorted order, the centroids.
// Every sum runs in a fixed order, so the order of the rows is reproducible.

constexpr int kKmChunk = 32; // centroids in shared memory at a time

/**
 * @brief The nearest centroid of every row of a 128-row tile, by ``|c|^2 - 2 x.c`` (the first of equals).
 * Also the row's rank among the rows of its label in the tile, and the tile's count of every label (``hist``).
 * Grid ``(tiles, B * H)``, thread = row.
 */
__global__ void __launch_bounds__(kRows) vc_km_assign(
    const uint4 *v, const float4 *cent, int32_t *label, int32_t *rank, int32_t *hist, int S, int H, int NT, int K) {
    __shared__ float4 cs[kKmChunk * kD / 4];
    __shared__ float cn[kKmChunk];
    __shared__ int32_t lab[kRows];
    const int tid = threadIdx.x, t = blockIdx.x, bh = blockIdx.y;
    const int row = t * kRows + tid;
    int32_t *mine = hist + (int64_t(bh) * NT + t) * K;
    for (int c = tid; c < K; c += kRows) {
        mine[c] = 0;
    }
    float y[kD];
    const uint4 *src = v + ((int64_t(bh / H) * S + min(row, S - 1)) * H + bh % H) * 16;
#pragma unroll
    for (int c = 0; c < 16; ++c) {
        const uint4 x = src[c];
        float *d      = y + 8 * c;
        d[0] = bf_lo(x.x), d[1] = bf_hi(x.x), d[2] = bf_lo(x.y), d[3] = bf_hi(x.y);
        d[4] = bf_lo(x.z), d[5] = bf_hi(x.z), d[6] = bf_lo(x.w), d[7] = bf_hi(x.w);
    }
    float best = 3.0e38f;
    int arg    = 0;
    for (int c0 = 0; c0 < K; c0 += kKmChunk) {
        const float4 *from = cent + (int64_t(bh) * K + c0) * (kD / 4);
#pragma unroll
        for (int i = 0; i < kKmChunk * kD / 4 / kRows; ++i) {
            const int at = tid + kRows * i; // of centroid c0 + at / 32
            cs[at]       = c0 + at / 32 < K ? from[at] : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        __syncthreads();
        if (tid < kKmChunk) {
            float n = 0.f;
#pragma unroll
            for (int d = 0; d < kD / 4; ++d) {
                const float4 f = cs[tid * 32 + d];
                n              = fmaf(f.x, f.x, fmaf(f.y, f.y, fmaf(f.z, f.z, fmaf(f.w, f.w, n))));
            }
            cn[tid] = n;
        }
        __syncthreads();
        for (int j = 0; j < kKmChunk; ++j) {
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
#pragma unroll
            for (int d = 0; d < kD / 4; ++d) {
                const float4 f = cs[j * 32 + d];
                d0 = fmaf(y[4 * d], f.x, d0), d1 = fmaf(y[4 * d + 1], f.y, d1);
                d2 = fmaf(y[4 * d + 2], f.z, d2), d3 = fmaf(y[4 * d + 3], f.w, d3);
            }
            const float score = cn[j] - 2.f * ((d0 + d1) + (d2 + d3));
            if (c0 + j < K && score < best) {
                best = score, arg = c0 + j;
            }
        }
        __syncthreads();
    }
    lab[tid] = row < S ? arg : -1;
    __syncthreads();
    int before = 0, after = 0;
    for (int j = 0; j < kRows; ++j) {
        before += int(lab[j] == arg && j < tid);
        after  += int(lab[j] == arg && j > tid);
    }
    if (row < S) {
        label[int64_t(bh) * S + row] = arg;
        rank[int64_t(bh) * S + row]  = before;
        if (after == 0) {
            mine[arg] = before + 1;
        }
    }
}

/**
 * @brief ``hist [NT, K]`` -> the rows of each label in the tiles before, and ``start [K + 1]``: where each
 * label's rows start in the sorted order. Grid ``(B * H)``, a thread takes every 128th label.
 */
__global__ void __launch_bounds__(kRows) vc_km_offsets(int32_t *hist, int32_t *start, int NT, int K) {
    const int tid = threadIdx.x;
    int32_t *h = hist + int64_t(blockIdx.x) * NT * K, *s = start + int64_t(blockIdx.x) * (K + 1);
    for (int c = tid; c < K; c += kRows) {
        int run = 0;
        for (int t = 0; t < NT; ++t) {
            const int n  = h[t * K + c];
            h[t * K + c] = run;
            run += n;
        }
        s[c + 1] = run;
    }
    __syncthreads();
    if (tid == 0) {
        s[0] = 0;
        for (int c = 0; c < K; ++c) {
            s[c + 1] += s[c];
        }
    }
}

/** @brief ``pi``: the rows sorted by label, ties in their own order. Grid ``(tiles, B * H)``, thread = row. */
__global__ void __launch_bounds__(kRows) vc_km_order(
    const int32_t *label, const int32_t *rank, const int32_t *hist, const int32_t *start, int64_t *pi, int S, int NT, int K) {
    const int t = blockIdx.x, bh = blockIdx.y, row = t * kRows + threadIdx.x;
    if (row < S) {
        const int64_t at = int64_t(bh) * S + row;
        const int l      = label[at];
        pi[int64_t(bh) * S + start[int64_t(bh) * (K + 1) + l] + hist[(int64_t(bh) * NT + t) * K + l] + rank[at]] = row;
    }
}

/**
 * @brief A centroid: the mean of its rows, which ``pi`` holds side by side (an empty label keeps its own).
 * Grid ``(K, B * H)``; a thread sums 8 channels of every 8th row, then the 8 partial sums add up in order.
 */
__global__ void __launch_bounds__(kRows) vc_km_update(
    const uint4 *v, const int64_t *pi, const int32_t *start, float4 *cent, int S, int H, int K) {
    __shared__ float part[8][kD];
    const int tid = threadIdx.x, c = blockIdx.x, bh = blockIdx.y;
    const int u = tid >> 4, g = tid & 15;
    const int s0 = start[int64_t(bh) * (K + 1) + c], s1 = start[int64_t(bh) * (K + 1) + c + 1];
    if (s0 == s1) {
        return;
    }
    float a[8] = {};
    for (int j = s0 + u; j < s1; j += 8) {
        const uint4 x = v[((int64_t(bh / H) * S + pi[int64_t(bh) * S + j]) * H + bh % H) * 16 + g];
        a[0] += bf_lo(x.x), a[1] += bf_hi(x.x), a[2] += bf_lo(x.y), a[3] += bf_hi(x.y);
        a[4] += bf_lo(x.z), a[5] += bf_hi(x.z), a[6] += bf_lo(x.w), a[7] += bf_hi(x.w);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        part[u][8 * g + i] = a[i];
    }
    __syncthreads();
    if (u == 0) {
        float m[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float sum = 0.f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                sum += part[w][8 * g + i];
            }
            m[i] = sum / float(s1 - s0);
        }
        float4 *dst = cent + (int64_t(bh) * K + c) * (kD / 4) + 2 * g;
        dst[0] = make_float4(m[0], m[1], m[2], m[3]), dst[1] = make_float4(m[4], m[5], m[6], m[7]);
    }
}

/**
 * @brief dO of a query tile: ``H = dO * 2^(n - LSE2)`` quantised to E4M3 under one exponent per 32 rows, and the
 * per-row terms that go with it. Grid ``(NQ, B * H)``, 128 threads (a warp is a 32-row group).
 */
__global__ void __launch_bounds__(kRows) vc_prep_h(const uint4 *dout,
                                                   const uint4 *out,
                                                   const float *lse,
                                                   uint4 *codes,
                                                   float *dterm,
                                                   float *cb8,
                                                   float *haux,
                                                   float4 *hn,
                                                   int Sq,
                                                   int H,
                                                   int NQ) {
    __shared__ uint32_t sss[4];
    const int tid = threadIdx.x, t = blockIdx.x, bh = blockIdx.y;
    const int row    = t * kRows + tid;
    const bool live  = row < Sq;
    const int64_t at = ((int64_t(bh / H) * Sq + row) * H + bh % H) * 16;
    float n = 0.f, phi = 1.f;
    uint32_t mx = 0u;
    if (live) {
        const float l2 = lse[int64_t(bh) * Sq + row] * kLog2e;
        n              = ceilf(l2);
        phi            = exp2f(n - l2); // the fraction of the normaliser the bytes cannot carry, in [1, 2)
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            const uint4 v = dout[at + c];
            mx            = max(max(mx, max(mag2(v.x), mag2(v.y))), max(mag2(v.z), mag2(v.w)));
        }
    }
    const float amax = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(bf_lo(mx) * phi)));
    const int eh     = tile_exp(amax);
    const float sc   = phi * pow2i(-eh);
    uint4 *dst       = codes + (int64_t(bh) * NQ * kRows + row) * 8;
    float4 *hdst     = hn ? hn + (int64_t(bh) * NQ * kRows + row) * 32 : nullptr;
    float dsum = 0.f, ss = 0.f;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        uint4 cw = make_uint4(0u, 0u, 0u, 0u);
        if (live) {
            cw             = encode16(dout[at + 2 * c], dout[at + 2 * c + 1], sc);
            const uint4 o0 = out[at + 2 * c], o1 = out[at + 2 * c + 1];
            const uint32_t w[4]  = {cw.x, cw.y, cw.z, cw.w};
            const uint32_t ow[8] = {o0.x, o0.y, o0.z, o0.w, o1.x, o1.y, o1.z, o1.w};
#pragma unroll
            for (int u = 0; u < 4; ++u) { // the quantised values back, for the row term and the bound
                const uint32_t lo = e4m3x2_to_bf16x2(w[u]), hi = e4m3x2_to_bf16x2(w[u] >> 16);
                const float h0 = bf_lo(lo), h1 = bf_hi(lo), h2 = bf_lo(hi), h3 = bf_hi(hi);
                dsum = fmaf(h0, bf_lo(ow[2 * u]), fmaf(h1, bf_hi(ow[2 * u]), dsum));
                dsum = fmaf(h2, bf_lo(ow[2 * u + 1]), fmaf(h3, bf_hi(ow[2 * u + 1]), dsum));
                ss   = fmaf(h0, h0, fmaf(h1, h1, fmaf(h2, h2, fmaf(h3, h3, ss))));
                if (hdst) {
                    hdst[4 * c + u] = make_float4(h0, h1, h2, h3);
                }
            }
        } else if (hdst) {
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                hdst[4 * c + u] = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
        dst[c] = cw;
    }
    dterm[int64_t(bh) * NQ * kRows + row] = dsum;
    cb8[int64_t(bh) * NQ * kRows + row]   = live ? -8.f * n : kNegBig;
    const uint32_t ssmax                  = __reduce_max_sync(0xffffffffu, __float_as_uint(ss));
    float *ha                             = haux + (int64_t(bh) * NQ + t) * 8;
    if ((tid & 31) == 0) {
        sss[tid >> 5] = ssmax;
        ha[tid >> 5]  = float(eh);
    }
    __syncthreads();
    if (tid == 0) {
        ha[4] = sqrtf(__uint_as_float(max(max(sss[0], sss[1]), max(sss[2], sss[3]))));
    }
}

/**
 * @brief The record of a (block, query tile): the additive term of G, ``mu_b . H^ - H^ . O`` per query, scaled by
 * the bound of |G| it also fixes, next to the tile's column term and exponents. Grid ``(NQ, NB, B * H)``.
 */
__global__ void __launch_bounds__(kRows) vc_prep_rec(const float *dterm,
                                                     const float *cb8,
                                                     const float *haux,
                                                     const float *mterm,
                                                     const float *rnorm,
                                                     const int8_t *eq,
                                                     Rec *rec,
                                                     int Sq,
                                                     int NQ,
                                                     int NB,
                                                     int NK) {
    __shared__ uint32_t scm[4];
    __shared__ float srm;
    const int tid = threadIdx.x, t = blockIdx.x, blk = blockIdx.y, bh = blockIdx.z;
    const int i     = t * kRows + tid;
    const float *ha = haux + (int64_t(bh) * NQ + t) * 8;
    float c         = -dterm[int64_t(bh) * NQ * kRows + i];
    if (mterm && i < Sq) {
        c += mterm[(int64_t(bh) * NB + blk) * Sq + i];
    }
    const uint32_t cm = __reduce_max_sync(0xffffffffu, __float_as_uint(fabsf(c)));
    if ((tid & 31) == 0) {
        scm[tid >> 5] = cm;
    }
    if (tid == 0) { // the value rows this record's chunks can bring: the block's own, or any chunk's
        float r = 0.f;
        if (NB == NK) {
            r = rnorm[int64_t(bh) * NK + blk];
        } else {
            for (int j = 0; j < NK; ++j) {
                r = fmaxf(r, rnorm[int64_t(bh) * NK + j]);
            }
        }
        srm = r;
    }
    __syncthreads();
    const float cmax  = __uint_as_float(max(max(scm[0], scm[1]), max(scm[2], scm[3])));
    const float bound = srm * ha[4] + cmax;
    int eg            = 0;
    if (bound > 0.f) { // ceil(log2(bound))
        const uint32_t bits = __float_as_uint(bound);
        eg                  = min(max(int(bits >> 23) - 127 + ((bits & 0x7fffffu) != 0u), -100), 100);
    }
    Rec &r      = rec[(int64_t(bh) * NB + blk) * NQ + t];
    r.cb8[tid]  = cb8[int64_t(bh) * NQ * kRows + i];
    r.cold[tid] = c * pow2i(1 - eg);
    if (tid < 32) {
        int8_t a = 0;
        if (tid == 0) {
            a = eq[int64_t(bh) * NQ + t];
        } else if (tid < 5) {
            a = int8_t(int(ha[tid - 1]));
        } else if (tid == 5) {
            a = int8_t(eg);
        }
        r.aux[tid] = a;
    }
}

/** @brief ``dq[b, s, h, :] = bf16(out_scale * acc[b * H + h, s, :])``, eight values per thread. */
__global__ void
vc_dq(const float *acc, uint4 *dq, int64_t groups, int seq, int heads, int64_t acc_rows, float out_scale) {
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
    const float4 *src  = reinterpret_cast<const float4 *>(acc + ((bidx * heads + h) * acc_rows + s) * kD + 8 * d8);
    const float4 lo = src[0], hi = src[1];
    dq[idx] = make_uint4(pack2(lo.x * out_scale, lo.y * out_scale),
                         pack2(lo.z * out_scale, lo.w * out_scale),
                         pack2(hi.x * out_scale, hi.y * out_scale),
                         pack2(hi.z * out_scale, hi.w * out_scale));
}

// ------------------------------------------------------------------ host

int fail(char *err, int errlen, const char *msg) {
    if (err && errlen > 0) {
        std::snprintf(err, size_t(errlen), "%s", msg);
    }
    return 1;
}

bool encode_map(CUtensorMap *m,
                CUtensorMapDataType type,
                const void *ptr,
                int rank,
                const uint64_t *dims,
                const uint64_t *strides,
                const uint32_t *box) {
    const uint32_t ones[5] = {1, 1, 1, 1, 1};
    return cuTensorMapEncodeTiled(m,
                                  type,
                                  uint32_t(rank),
                                  const_cast<void *>(ptr),
                                  dims,
                                  strides,
                                  box,
                                  ones,
                                  CU_TENSOR_MAP_INTERLEAVE_NONE,
                                  CU_TENSOR_MAP_SWIZZLE_128B,
                                  CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

int64_t tiles(int32_t s) {
    return (int64_t(s) + kRows - 1) / kRows;
}

} // namespace
} // namespace nunchux::attnbwd::vc

extern "C" uint64_t nunchux_attnbwd_vc_cuda_workspace_bytes(int32_t B, int32_t H, int32_t Sq) {
    using namespace nunchux::attnbwd::vc;
    return uint64_t(B) * uint64_t(H) * uint64_t(tiles(Sq)) * kRows * kD * 4;
}

namespace nunchux::attnbwd::vc {
namespace {

bool aligned(std::initializer_list<const void *> ptrs) {
    for (const void *ptr : ptrs) {
        if (ptr == nullptr || reinterpret_cast<uintptr_t>(ptr) % 16 != 0) {
            return false;
        }
    }
    return true;
}

} // namespace
} // namespace nunchux::attnbwd::vc

extern "C" int nunchux_attnbwd_vc_cuda_prep_operands(const NunchuxVcPrepArgs *a, char *err, int errlen) {
    using namespace nunchux::attnbwd::vc;
    if (a->B <= 0 || a->H <= 0 || a->Sq <= 0 || a->Sk <= 0) {
        return fail(err, errlen, "vc_cuda: bad shape");
    }
    if (!aligned({a->qh, a->kh, a->rh, a->kq, a->rq, a->qq, a->ek, a->er, a->eq, a->rnorm})) {
        return fail(err, errlen, "vc_cuda: tensor pointers must be non-null and 16-byte aligned");
    }
    const auto stream = static_cast<cudaStream_t>(a->stream);
    const unsigned bh = unsigned(a->B) * unsigned(a->H);
    const int NQ = int(tiles(a->Sq)), NK = int(tiles(a->Sk));
    auto u4 = [](const void *ptr) { return static_cast<const uint4 *>(ptr); };
    vc_prep_tile<<<dim3(unsigned(NK), bh), kRows, 0, stream>>>(
        u4(a->kh), reinterpret_cast<uint4 *>(a->kq), a->ek, nullptr, a->Sk, a->H, NK);
    vc_prep_tile<<<dim3(unsigned(NK), bh), kRows, 0, stream>>>(
        u4(a->rh), reinterpret_cast<uint4 *>(a->rq), a->er, a->rnorm, a->Sk, a->H, NK);
    vc_prep_tile<<<dim3(unsigned(NQ), bh), kRows, 0, stream>>>(
        u4(a->qh), reinterpret_cast<uint4 *>(a->qq), a->eq, nullptr, a->Sq, a->H, NQ);
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? 0 : fail(err, errlen, cudaGetErrorString(e));
}

extern "C" int nunchux_attnbwd_vc_cuda_prep_model(const NunchuxVcModelArgs *a, char *err, int errlen) {
    using namespace nunchux::attnbwd::vc;
    if (a->B <= 0 || a->H <= 0 || a->Sq <= 0 || a->Sk <= 0) {
        return fail(err, errlen, "vc_cuda: bad shape");
    }
    if (a->hb != 0 && a->hb != 32 && a->hb != 64 && a->hb != 128) {
        return fail(err, errlen, "vc_cuda: the hadamard block must be 0, 32, 64 or 128");
    }
    if (!aligned({a->q, a->k, a->v, a->kq, a->rq, a->qq, a->ek, a->er, a->eq, a->rnorm})) {
        return fail(err, errlen, "vc_cuda: tensor pointers must be non-null and 16-byte aligned");
    }
    const auto stream = static_cast<cudaStream_t>(a->stream);
    const unsigned bh = unsigned(a->B) * unsigned(a->H);
    const int NQ = int(tiles(a->Sq)), NK = int(tiles(a->Sk));
    const float gain = a->hb ? 1.f / sqrtf(float(a->hb)) : 1.f;
    auto u4 = [](const void *ptr) { return static_cast<const uint4 *>(ptr); };
    auto rot = [&](const void *x, const int64_t *pi, uint8_t *codes, int8_t *exps, float fold, int S, int NT) {
        const dim3 grid(unsigned(NT), bh);
        uint4 *dst = reinterpret_cast<uint4 *>(codes);
        if (a->hb == 0) {
            vc_prep_rot<0><<<grid, kRows, 0, stream>>>(u4(x), pi, dst, exps, gain, fold, S, a->H, NT);
        } else if (a->hb == 32) {
            vc_prep_rot<32><<<grid, kRows, 0, stream>>>(u4(x), pi, dst, exps, gain, fold, S, a->H, NT);
        } else if (a->hb == 64) {
            vc_prep_rot<64><<<grid, kRows, 0, stream>>>(u4(x), pi, dst, exps, gain, fold, S, a->H, NT);
        } else {
            vc_prep_rot<128><<<grid, kRows, 0, stream>>>(u4(x), pi, dst, exps, gain, fold, S, a->H, NT);
        }
    };
    rot(a->q, nullptr, a->qq, a->eq, a->fold, a->Sq, NQ);
    rot(a->k, a->pi, a->kq, a->ek, 1.f, a->Sk, NK);
    vc_prep_val<<<dim3(unsigned(NK), bh), kRows, 0, stream>>>(
        u4(a->v), a->pi, static_cast<uint16_t *>(a->mu), reinterpret_cast<uint4 *>(a->rq), a->er, a->rnorm, a->Sk, a->H, NK);
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? 0 : fail(err, errlen, cudaGetErrorString(e));
}

extern "C" int nunchux_attnbwd_vc_cuda_kmeans(const NunchuxVcKmeansArgs *a, char *err, int errlen) {
    using namespace nunchux::attnbwd::vc;
    if (a->B <= 0 || a->H <= 0 || a->S <= 0 || a->K <= 0 || a->iters <= 0) {
        return fail(err, errlen, "vc_cuda: bad shape");
    }
    if (!aligned({a->v, a->cent, a->label, a->rank, a->hist, a->start, a->pi})) {
        return fail(err, errlen, "vc_cuda: tensor pointers must be non-null and 16-byte aligned");
    }
    const auto stream = static_cast<cudaStream_t>(a->stream);
    const unsigned bh = unsigned(a->B) * unsigned(a->H);
    const int NT      = int(tiles(a->S));
    const auto v      = static_cast<const uint4 *>(a->v);
    const auto cent   = reinterpret_cast<float4 *>(a->cent);
    const dim3 rows(unsigned(NT), bh);
    for (int it = 0; it < a->iters; ++it) {
        vc_km_assign<<<rows, kRows, 0, stream>>>(v, cent, a->label, a->rank, a->hist, a->S, a->H, NT, a->K);
        vc_km_offsets<<<bh, kRows, 0, stream>>>(a->hist, a->start, NT, a->K);
        vc_km_order<<<rows, kRows, 0, stream>>>(a->label, a->rank, a->hist, a->start, a->pi, a->S, NT, a->K);
        vc_km_update<<<dim3(unsigned(a->K), bh), kRows, 0, stream>>>(v, a->pi, a->start, cent, a->S, a->H, a->K);
    }
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? 0 : fail(err, errlen, cudaGetErrorString(e));
}

extern "C" int nunchux_attnbwd_vc_cuda_prep_gradient(const NunchuxVcPrepArgs *a, char *err, int errlen) {
    using namespace nunchux::attnbwd::vc;
    if (a->B <= 0 || a->H <= 0 || a->Sq <= 0) {
        return fail(err, errlen, "vc_cuda: bad shape");
    }
    if (!aligned({a->out, a->dout, a->lse, a->hq, a->dterm, a->cb8, a->haux})) {
        return fail(err, errlen, "vc_cuda: tensor pointers must be non-null and 16-byte aligned");
    }
    const auto stream = static_cast<cudaStream_t>(a->stream);
    const unsigned bh = unsigned(a->B) * unsigned(a->H);
    const int NQ = int(tiles(a->Sq));
    auto u4 = [](const void *ptr) { return static_cast<const uint4 *>(ptr); };
    vc_prep_h<<<dim3(unsigned(NQ), bh), kRows, 0, stream>>>(u4(a->dout),
                                                            u4(a->out),
                                                            a->lse,
                                                            reinterpret_cast<uint4 *>(a->hq),
                                                            a->dterm,
                                                            a->cb8,
                                                            a->haux,
                                                            reinterpret_cast<float4 *>(a->hn),
                                                            a->Sq,
                                                            a->H,
                                                            NQ);
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? 0 : fail(err, errlen, cudaGetErrorString(e));
}

extern "C" int nunchux_attnbwd_vc_cuda_prep_codes(const NunchuxVcPrepArgs *a, char *err, int errlen) {
    return nunchux_attnbwd_vc_cuda_prep_operands(a, err, errlen) || nunchux_attnbwd_vc_cuda_prep_gradient(a, err, errlen);
}

extern "C" int nunchux_attnbwd_vc_cuda_prep_records(const NunchuxVcPrepArgs *a, char *err, int errlen) {
    using namespace nunchux::attnbwd::vc;
    const int NQ = int(tiles(a->Sq)), NK = int(tiles(a->Sk));
    if (a->NB != 1 && a->NB != NK) {
        return fail(err, errlen, "vc_cuda: NB must be 1 or the number of KV chunks");
    }
    if (a->rec == nullptr || reinterpret_cast<uintptr_t>(a->rec) % 16 != 0) {
        return fail(err, errlen, "vc_cuda: rec must be non-null and 16-byte aligned");
    }
    const auto stream = static_cast<cudaStream_t>(a->stream);
    vc_prep_rec<<<dim3(unsigned(NQ), unsigned(a->NB), unsigned(a->B) * unsigned(a->H)), kRows, 0, stream>>>(
        a->dterm, a->cb8, a->haux, a->mterm, a->rnorm, a->eq, reinterpret_cast<Rec *>(a->rec), a->Sq, NQ, a->NB, NK);
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? 0 : fail(err, errlen, cudaGetErrorString(e));
}

extern "C" int nunchux_attnbwd_vc_cuda_bwd(const NunchuxVcBwdArgs *a, char *err, int errlen) {
    using namespace nunchux::attnbwd::vc;
    if (a->B <= 0 || a->H <= 0 || a->Sq <= 0 || a->Sk <= 0) {
        return fail(err, errlen, "vc_cuda: bad shape");
    }
    const int64_t NQ = tiles(a->Sq), NK = tiles(a->Sk);
    if (a->NB != 1 && a->NB != NK) {
        return fail(err, errlen, "vc_cuda: NB must be 1 or the number of KV chunks");
    }
    if (a->workspace_bytes < nunchux_attnbwd_vc_cuda_workspace_bytes(a->B, a->H, a->Sq)) {
        return fail(err, errlen, "vc_cuda: workspace too small");
    }
    const void *ptrs[] = {a->kq, a->rq, a->qq, a->hq, a->rec, a->ek, a->er, a->dq, a->dk, a->dv, a->workspace};
    for (const void *ptr : ptrs) {
        if (ptr == nullptr || reinterpret_cast<uintptr_t>(ptr) % 16 != 0) {
            return fail(err, errlen, "vc_cuda: tensor pointers must be non-null and 16-byte aligned");
        }
    }
    int device    = 0;
    cudaError_t e = cudaGetDevice(&device);
    int major     = 0;
    if (e == cudaSuccess) {
        e = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
    }
    if (e != cudaSuccess) {
        return fail(err, errlen, cudaGetErrorString(e));
    }
    if (major != 10) {
        return fail(err, errlen, "vc_cuda: needs an sm_100 / sm_103 device (tcgen05)");
    }
    {
        // the program needs more shared memory than the default limit: raise it once per device
        static std::mutex mutex;
        static bool configured[64] = {};
        const std::lock_guard<std::mutex> lock(mutex);
        if (device >= 64 || !configured[device]) {
            e = cudaFuncSetAttribute(vc_main, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sizeof(Smem)));
            if (e != cudaSuccess) {
                return fail(err, errlen, cudaGetErrorString(e));
            }
            if (device < 64) {
                configured[device] = true;
            }
        }
    }

    const uint64_t BH = uint64_t(a->B) * uint64_t(a->H);
    Params p{};
    p.rec       = a->rec;
    p.ek        = a->ek;
    p.er        = a->er;
    p.B         = a->B;
    p.H         = a->H;
    p.Sq        = a->Sq;
    p.Sk        = a->Sk;
    p.NQ        = int32_t(NQ);
    p.NK        = int32_t(NK);
    p.NB        = a->NB;
    p.out_scale = a->out_scale;
    {
        const uint32_t b8[3] = {128, kRows, 1};
        auto map8            = [&](CUtensorMap *m, const void *ptr, uint64_t rows) {
            const uint64_t d[3] = {128, rows, BH};
            const uint64_t s[2] = {128, rows * 128};
            return encode_map(m, CU_TENSOR_MAP_DATA_TYPE_UINT8, ptr, 3, d, s, b8);
        };
        const uint64_t d4[4] = {kD, uint64_t(a->H), uint64_t(a->Sk), uint64_t(a->B)};
        const uint64_t s4[3] = {2 * kD, uint64_t(a->H) * 2 * kD, uint64_t(a->Sk) * a->H * 2 * kD};
        const uint32_t b4[4] = {64, 1, kRows, 1};
        const uint64_t df[3] = {kD, uint64_t(NQ) * kRows, BH};
        const uint64_t sf[2] = {uint64_t(kD) * 4, uint64_t(NQ) * kRows * kD * 4};
        const uint32_t br[3] = {32, 32, 1};
        const bool ok        = map8(&p.tkq, a->kq, uint64_t(NK) * kRows) && map8(&p.trq, a->rq, uint64_t(NK) * kRows) &&
                               map8(&p.tqq, a->qq, uint64_t(NQ) * kRows) && map8(&p.thq, a->hq, uint64_t(NQ) * kRows) &&
                               encode_map(&p.tdk, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, a->dk, 4, d4, s4, b4) &&
                               encode_map(&p.tdv, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, a->dv, 4, d4, s4, b4) &&
                               encode_map(&p.tdqr, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, a->workspace, 3, df, sf, br);
        if (!ok) {
            return fail(err, errlen, "vc_cuda: cuTensorMapEncodeTiled failed");
        }
    }

    const auto stream = static_cast<cudaStream_t>(a->stream);
    e = cudaMemsetAsync(a->workspace, 0, nunchux_attnbwd_vc_cuda_workspace_bytes(a->B, a->H, a->Sq), stream);
    if (e != cudaSuccess) {
        return fail(err, errlen, cudaGetErrorString(e));
    }
    vc_main<<<dim3(unsigned(NK), unsigned(BH)), kThreads, sizeof(Smem), stream>>>(p);
    const int64_t groups = int64_t(BH) * a->Sq * kD / 8;
    vc_dq<<<unsigned((groups + 255) / 256), 256, 0, stream>>>(static_cast<const float *>(a->workspace),
                                                              static_cast<uint4 *>(a->dq),
                                                              groups,
                                                              a->Sq,
                                                              a->H,
                                                              int64_t(NQ) * kRows,
                                                              a->out_scale);
    e = cudaGetLastError();
    if (e != cudaSuccess) {
        return fail(err, errlen, cudaGetErrorString(e));
    }
    return 0;
}

// ====================================================================== forward
//
// The forward of the same attention on the same tensor core. One program per 128 queries (the TMEM lanes); it
// visits every 128-key tile once:
//
//     SC  = Q^ K^T                     kind::f8f6f4, both tiles K-major
//     O  += W R^                       kind::mxf8f6f4, A = the probability bytes in TMEM with the ExpCast scale
//                                      2^(ceil - ref) of every (query, 32 keys) as its block scale, B = the R^
//                                      tile read MN-major
//     D   = W 1                        the row sums of the item, from the same bytes and scales against a tile of
//                                      ones: the threads never decode a byte
//     O  += rowsum(W) mu               one more K block, two items later: the row sum as three E4M3 digits (12
//                                      bits) against three digits of the block mean, exact in bf16
//
// What an item leaves in TMEM and in the scale tiles exists twice and items alternate, so the threads write
// item t while the tensor core is still on item t - 1: neither waits for the other.
//
// ``ref`` is the ceiling of the largest score a query has met, raised lazily: the block scales are powers of two
// against it, and only a key tile more than 2^64 above it moves it (the row of the accumulator is then rescaled
// by the power of two, between two products).

namespace nunchux::attnbwd::vc {
namespace {

constexpr int kFwdIssuer  = kCompute;      // lane 0 of this warp issues the scores,
constexpr int kFwdIssuerO = kCompute + 32; // of this one the products into the output,
constexpr int kFwdLoader  = kCompute + 64; // and this thread the TMA loads
constexpr int kFwdThreads = kCompute + 96;
constexpr int kFwdStages = 4;                   // visiting key tiles in shared memory at a time
constexpr int kMuRows     = 32;                  // K rows of the block-mean digits: row k holds digit k % 3
constexpr int kFwdRec     = kMuRows * kD + 16;   // a key tile's record: the digit tile, then ek, er, emu
constexpr int kFwdRecs    = 8;                   // records in shared memory: a mean term is issued two items late
// TMEM columns: scores, the output accumulator, then what an item writes, twice (items alternate, so no thread
// waits for the item before): its row sums (16 equal columns), the scale zones of its bytes and of its digits,
// the digits (8 columns: 9 bytes and zeros), the bytes (8 columns a 32-key group). F_ZB: scales 2^0.
constexpr uint32_t F_S = 0, F_O = 128, F_D = 256, F_ZA = 288, F_ZB = 296, F_ZC = 300, F_MD = 320, F_PB = 352;
constexpr float kLn2 = 0.6931471805599453f;

__device__ __forceinline__ uint32_t tmem_ld1(uint32_t taddr) {
    uint32_t r;
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];\n" : "=r"(r) : "r"(taddr) : "memory");
    return r;
}
__device__ __forceinline__ void tmem_st4(uint32_t taddr, const uint32_t *r) {
    asm volatile("tcgen05.st.sync.aligned.32x32b.x4.b32 [%0], {%1, %2, %3, %4};\n" ::"r"(taddr),
                 "r"(r[0]),
                 "r"(r[1]),
                 "r"(r[2]),
                 "r"(r[3])
                 : "memory");
}
/** @brief The value of an E4M3 code. */
__device__ __forceinline__ float e4m3_value(uint32_t code) {
    return as_f(e4m3x2_to_bf16x2(code) << 16);
}
/** @brief ``x`` as three E4M3 codes whose values sum to it (to 12 bits), the leading one first. */
__device__ __forceinline__ void digits3(float x, uint32_t *d) {
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        d[i] = e4m3x4(x, 0.f, 0.f, 0.f) & 0xffu;
        x -= e4m3_value(d[i]);
    }
}

/**
 * @brief A row sum as the A operand of its mean term: three digits under the sum's own exponent (byte 3 i + j
 * is digit i, against digit j of the mean in row 3 i + j of the digit tile), and the scale code of the block.
 */
__device__ __forceinline__ void row_sum_digits(float mass, int emu, uint32_t taddr, uint8_t *code) {
    const int es = tile_exp(mass);
    uint32_t d[3];
    digits3(mass * pow2i(-es), d);
    const uint32_t dg[4] = {d[0] * 0x010101u | (d[1] << 24), d[1] * 0x0101u | (d[2] * 0x01010000u), d[2], 0u};
    tmem_st4(taddr, dg);
    tmem_wait_st();
    *code = uint8_t(sf_code(127 + es + emu));
}

struct FwdParams {
    CUtensorMap tqq, tkq, trq; // uint8 [BH, rows, 128], box 128 x 128
    CUtensorMap tout;          // bf16 [B, Sq, H, D], box 128 rows x 64 columns
    const uint8_t *rec;        // [BH, NK, kFwdRec]
    const int8_t *eq;          // [BH, NQ]
    float *lse;                // [B, H, Sq]
    int32_t B, H, Sq, Sk, NQ, NK, smooth;
};

struct FwdRec {
    alignas(1024) uint8_t mu[kMuRows * kD];
    int8_t aux[16];
};

struct FwdSmem {
    alignas(1024) uint8_t xq[kTile8];          // owner: Q^ codes
    alignas(1024) uint8_t yk[kFwdStages][kTile8]; // visiting: K^ codes
    alignas(1024) uint8_t yr[kFwdStages][kTile8]; // visiting: R^ codes
    FwdRec rec[kFwdRecs];                         // visiting: the tile's record
    alignas(1024) uint8_t outb[2 * kPanel];    // the output on its way out: a bf16 tile of two panels
    alignas(128) uint8_t sfp[2][kSf];          // scale tiles the compute threads write per item: the bytes,
    alignas(128) uint8_t sfm[2][kSf];          // the row-sum digits
    alignas(128) uint8_t ones[kSf];            // 2^0 everywhere
    alignas(1024) uint8_t one8[32 * kD];       // E4M3 1.0 everywhere: 32 K rows of the second operand of D
    alignas(16) float den[kRows];              // the row sums
    float top[2][2][kRows];                    // an item's largest group ceiling in each column half (items alternate)
    uint64_t bar_sc;                           // issuer: scores of an item are in TMEM
    uint64_t bar_rd;                           // compute: the scores of an item are in registers
    uint64_t bar_m;                            // compute: both halves of ``top`` are written
    uint64_t bar_p;                            // compute: the item's bytes and the previous item's digits are in TMEM
    uint64_t bar_pv[2];                        // issuer: the item has accumulated (items alternate)
    uint64_t tbar_x;                           // TMA of the owner tile
    uint64_t tbar_y[kFwdStages];                  // TMA of a visiting stage
    uint32_t tmem_base;
};
static_assert(sizeof(FwdSmem) <= 232448, "the program must fit the 227 KB shared-memory limit");

/** @brief One query tile (128 queries) against every key tile: its rows of the output and of the LSE. */
__global__ void __launch_bounds__(kFwdThreads, 1) vc_fwd_main(const __grid_constant__ FwdParams p) {
    extern __shared__ __align__(1024) uint8_t raw[];
    FwdSmem &sm   = *reinterpret_cast<FwdSmem *>(raw);
    const int tid = threadIdx.x, warp = tid >> 5;
    const int c = blockIdx.x, bh = blockIdx.y;
    const int n_items = p.NK;

    if (warp == 0) {
        tmem_alloc(&sm.tmem_base, kTmemCols);
        tmem_relinquish();
    }
    if (tid == kFwdIssuer) {
        mbar_init(&sm.bar_sc, 1);
        mbar_init(&sm.bar_rd, kCompute);
        mbar_init(&sm.bar_m, kCompute);
        mbar_init(&sm.bar_p, kCompute);
        mbar_init(&sm.bar_pv[0], 1);
        mbar_init(&sm.bar_pv[1], 1);
        mbar_init(&sm.tbar_x, 1);
#pragma unroll
        for (int s = 0; s < kFwdStages; ++s) {
            mbar_init(&sm.tbar_y[s], 1);
        }
    }
    if (tid < kSf / 4) {
        reinterpret_cast<uint32_t *>(sm.ones)[tid] = 0x7f7f7f7fu; // UE8M0 127 = 2^0
    }
    if (tid < kCompute) {
        reinterpret_cast<uint4 *>(sm.one8)[tid] = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
    }
    fence_async_shared();
    __syncthreads();
    const uint32_t tm = sm.tmem_base;

    // Barriers both roles pass, in order: S1 owner tile in, S2 row sums staged, S3 output staged, S4 stored.
    if (tid >= kCompute) {
        // ---------------------------------------------------------------- service: two issuing warps, the loader
        const uint32_t fire = (tid & 31) == 0;
        auto issue          = [&](int t) { // key tile t into its stage
            const int st = t % kFwdStages;
            mbar_expect_tx(&sm.tbar_y[st], 2 * kTile8 + kFwdRec);
            tma_load_3d(&p.tkq, sm.yk[st], &sm.tbar_y[st], 0, t * kRows, bh);
            tma_load_3d(&p.trq, sm.yr[st], &sm.tbar_y[st], 0, t * kRows, bh);
            bulk_load(&sm.rec[t % kFwdRecs], p.rec + (int64_t(bh) * p.NK + t) * kFwdRec, kFwdRec, &sm.tbar_y[st]);
        };
        if (tid == kFwdLoader) {
            mbar_expect_tx(&sm.tbar_x, kTile8);
            tma_load_3d(&p.tqq, sm.xq, &sm.tbar_x, 0, c * kRows, bh);
            for (int t = 0; t < min(kFwdStages, n_items); ++t) {
                issue(t);
            }
        }
        mbar_wait(&sm.tbar_x, 0);
        __syncthreads(); // S1
        constexpr uint32_t kT16 = kTile8 >> 4, kR16 = sizeof(FwdRec) >> 4;
        if (warp == (kFwdIssuer >> 5)) {
            // ---- the scores, one item ahead of the threads
            const uint32_t a_xq = a16_of(sm.xq), a_yk = a16_of(sm.yk);
            VC_PT_BEGIN
            for (int t = 0; t < n_items; ++t) {
                const int st = t % kFwdStages;
                if (t > 0) {
                    mbar_wait(&sm.bar_rd, (t - 1) & 1); // the threads have read the scores before these
                }
                VC_PT(0)
                mbar_wait(&sm.tbar_y[st], (t / kFwdStages) & 1);
                VC_PT(1)
#pragma unroll
                for (int kb = 0; kb < 4; ++kb) { // S2 = Q^ K^T
                    mma_f8(fire, tm + F_S, desc_k(a_xq, kb), desc_k(a_yk + st * kT16, kb), idesc_f8(0, 0), kb > 0);
                }
                mma_commit(fire, &sm.bar_sc);
                VC_PT(2)
            }
            VC_PT_END(fire, 40)
        } else if (warp == (kFwdIssuerO >> 5)) {
            // ---- the products of an item's bytes; with them, the mean term of the item two before
            const uint32_t a_yr = a16_of(sm.yr), a_mu = a16_of(sm.rec);
            const uint64_t d_one = desc_mn(a16_of(sm.one8), 0);
            cp_scale(fire, tm + F_ZB, sf_desc(a16_of(sm.ones))); // the second operand's scales are 2^0 throughout
            VC_PT_BEGIN
            for (int t = 0; t < n_items + 2; ++t) { // the last two rounds: only mean terms
                const uint32_t b = t & 1, za = tm + F_ZA + 4 * b, zc = tm + F_ZC + 4 * b;
                mbar_wait(&sm.bar_p, b);
                VC_PT(0)
                fence_async_shared();
                if (t < n_items) {
                    cp_scale(fire, za, sf_desc(a16_of(sm.sfp[b])));
#pragma unroll
                    for (int kb = 0; kb < 4; ++kb) {
                        const uint32_t bytes = tm + F_PB + 32 * b + 8 * kb;
                        // O += W R^: the R^ tile read MN-major; D = W 1, 16 columns wide
                        mma_mx_t(fire, tm + F_O, bytes, desc_mn(a_yr + (t % kFwdStages) * kT16, kb), idesc_mx(0, 1, kb), za, tm + F_ZB, t > 0 || kb > 0);
                        mma_mx_t(fire, tm + F_D + 16 * b, bytes, d_one, (idesc_mx(0, 1, kb) & ~(0x3fu << 17)) | (2u << 17), za, tm + F_ZB, kb > 0);
                    }
                }
                if (p.smooth && t > 1) { // O += rowsum(W) mu of item t - 2
                    cp_scale(fire, zc, sf_desc(a16_of(sm.sfm[b])));
                    mma_mx_t(fire, tm + F_O, tm + F_MD + 8 * b, desc_mn(a_mu + ((t - 2) % kFwdRecs) * kR16, 0), idesc_mx(0, 1, 0), zc, tm + F_ZB, 1);
                }
                mma_commit(fire, &sm.bar_pv[b]);
                VC_PT(1)
            }
            VC_PT_END(fire, 48)
        } else if (tid == kFwdLoader) {
            for (int t = kFwdStages; t < n_items; ++t) {
                mbar_wait(&sm.bar_pv[t & 1], ((t - kFwdStages) >> 1) & 1); // its products have accumulated: the stage is free
                issue(t);
            }
        }
        __syncthreads(); // S2
        __syncthreads(); // S3
        if (tid == kFwdIssuer) {
            tma_store_4d(&p.tout, sm.outb, 0, bh % p.H, c * kRows, bh / p.H);
            tma_store_4d(&p.tout, sm.outb + kPanel, 64, bh % p.H, c * kRows, bh / p.H);
            bulk_commit();
            bulk_wait_all();
        }
        __syncthreads(); // S4
    } else {
        // ---------------------------------------------------------------- compute: the bytes and the row sums
        const int row = tid & 127, g = tid >> 7;        // TMEM lane = query row; column half
        const int lane = tid & 31, jq = (tid >> 5) & 3; // lane of the warp; the warp's 32-query block
        const int eq = int(p.eq[int64_t(bh) * p.NQ + c]);
        if (g == 0) {
            const uint32_t z[4] = {};
            tmem_st4(tm + F_MD + 4, z); // the digit columns no thread writes stay zero
            tmem_st4(tm + F_MD + 12, z);
            tmem_wait_st();
        }
        __syncthreads(); // S1
        int er_h[2] = {}, emu_h[2] = {}; // of the item two before: the exponents of its R^ tile and of its block mean
        int ref   = 0;   // the row's reference: within 64 of the ceiling of its largest score so far
        float den = 0.f, carry = 1.f; // the row sum so far, in units of 2^(ref - 7); the round before's ``shrink``
        VC_PT_BEGIN
        for (int t = 0; t < n_items + 2; ++t) { // the last two rounds: only the row sums of the last two items
            const int b = t & 1; // the round's buffers
            uint32_t w[16], codes = 0;
            int er = 0, emu = 0;
            float shrink = 1.f; // what the row has accumulated is multiplied by it when the reference moves
            if (t < n_items) {
                mbar_wait(&sm.bar_sc, b);
                VC_PT(0)
                const int8_t *aux = sm.rec[t % kFwdRecs].aux;
                const int ek      = int(aux[0]);
                er = int(aux[1]), emu = int(aux[2]);
                const float m8  = pow2i(eq + ek + 3);
                const float2 m2 = make_float2(m8, m8);
                const int live  = p.Sk - t * kRows - 64 * g; // keys of this half inside the sequence
                // ---- the raw scores (S2 = raw * 2^(eq + ek)) and the ceiling of each 32-key group's largest
                uint32_t s[64];
                tmem_ld32(s, tm + F_S + 64 * g);
                tmem_ld32(s + 32, tm + F_S + 64 * g + 32);
                tmem_wait_ld();
                mbar_arrive(&sm.bar_rd);
                if (live < 64) { // the last key tile: columns past the end of the sequence
#pragma unroll
                    for (int x = 0; x < 64; ++x) {
                        s[x] = x < live ? s[x] : __float_as_uint(kNegBig);
                    }
                }
                float cm[2];
#pragma unroll
                for (int cc = 0; cc < 2; ++cc) {
                    float mx = kNegBig;
#pragma unroll
                    for (int x = 0; x < 32; x += 4) {
                        const uint32_t *r = s + 32 * cc + x;
                        mx = fmaxf(fmaxf(mx, fmaxf(as_f(r[0]), as_f(r[1]))), fmaxf(as_f(r[2]), as_f(r[3])));
                    }
                    cm[cc] = fmaxf(ceilf(mx * m8 * 0.125f), -1.0e6f);
                }
                sm.top[b][g][row] = fmaxf(cm[0], cm[1]);
                mbar_arrive(&sm.bar_m);
                VC_PT(1)
                // ---- the bytes rne(8 S2 + 8 (7 - ceil) + 55.65), a 32-key group at a time
#pragma unroll
                for (int cc = 0; cc < 2; ++cc) {
                    const float pb   = live <= 32 * cc ? kNegBig : 8.f * (7.f - cm[cc]) + 55.65f;
                    const float2 pb2 = make_float2(pb, pb);
#pragma unroll
                    for (int x = 0; x < 8; ++x) {
                        const uint32_t *r = s + 32 * cc + 4 * x;
                        const float2 v0   = __ffma2_rn(make_float2(as_f(r[0]), as_f(r[1])), m2, pb2);
                        const float2 v1   = __ffma2_rn(make_float2(as_f(r[2]), as_f(r[3])), m2, pb2);
                        w[8 * cc + x]     = f2ip_u8x4(v0.x, v0.y, v1.x, v1.y);
                    }
                }
                // ---- the reference (both halves see the row's largest ceiling) and the block exponents
                VC_PT(2)
                mbar_wait(&sm.bar_m, b);
                VC_PT(3)
                const int top = int(fminf(fmaxf(sm.top[b][0][row], sm.top[b][1][row]), 1.0e6f));
                if (t == 0) {
                    ref = top;
                } else if (top > ref + 64) {
                    shrink = ref - top < -126 ? 0.f : pow2i(ref - top);
                    ref    = top;
                }
                const int e0 = live <= 0 ? 0 : max(int(cm[0]) - ref, -110), e1 = live <= 32 ? 0 : max(int(cm[1]) - ref, -110);
                codes = sf_code(127 + e0 + er) | (sf_code(127 + e1 + er) << 8);
            }
            VC_PT(4)
            if (t > 0) {
                mbar_wait(&sm.bar_p, b ^ 1); // every thread has arrived for the round before: arrivals never mix
            }
            if (t > 1) {
                mbar_wait(&sm.bar_pv[b], ((t - 2) >> 1) & 1); // item t - 2 has left this round's buffers
            }
            VC_PT(5)
            if (g == 0) {
                if (t > 1) { // the row sum of item t - 2 is in D: its digits, for its mean term
                    // D carries the R^ exponent; the row has been rescaled since by the last two rounds
                    const float mass = as_f(tmem_ld1(tm + F_D + 16 * b)) * pow2i(-er_h[b]) * carry * shrink;
                    tmem_wait_ld();
                    den = den * shrink + mass;
                    if (p.smooth) {
                        row_sum_digits(mass, emu_h[b], tm + F_MD + 8 * b, &sm.sfm[b][lane * 16 + jq * 4]);
                    }
                }
                er_h[b] = er, emu_h[b] = emu, carry = shrink;
            }
            if (__any_sync(0xffffffffu, shrink != 1.f)) { // rare: a lane's reference moved
                mbar_wait(&sm.bar_pv[b ^ 1], ((t - 1) >> 1) & 1); // nothing is accumulating
#pragma unroll
                for (int cc = 0; cc < 2; ++cc) {
                    uint32_t a[32];
                    tmem_ld32(a, tm + F_O + 64 * g + 32 * cc);
                    tmem_wait_ld();
#pragma unroll
                    for (int x = 0; x < 32; ++x) {
                        a[x] = __float_as_uint(as_f(a[x]) * shrink);
                    }
                    tmem_st16(tm + F_O + 64 * g + 32 * cc, a);
                    tmem_st16(tm + F_O + 64 * g + 32 * cc + 16, a + 16);
                }
                tmem_wait_st();
            }
            if (t < n_items) {
                tmem_st16(tm + F_PB + 32 * b + 16 * g, w);
                tmem_wait_st();
                // a scale code for (row, K block) sits at (row % 32) * 16 + (row / 32) * 4 + block
                *reinterpret_cast<uint16_t *>(sm.sfp[b] + lane * 16 + jq * 4 + 2 * g) = uint16_t(codes);
            }
            fence_async_shared();
            mbar_arrive(&sm.bar_p);
            VC_PT(6)
        }
        VC_PT_END(tid == 0, 32)
        mbar_wait(&sm.bar_pv[n_items & 1], (n_items >> 1) & 1);
        mbar_wait(&sm.bar_pv[(n_items + 1) & 1], ((n_items + 1) >> 1) & 1);
        if (g == 0) {
            sm.den[row] = den;
        }
        __syncthreads(); // S2
        const float total = sm.den[row], inv = 1.f / total;
#pragma unroll
        for (int cc = 0; cc < 2; ++cc) { // the output: bf16, staged as a swizzled tile of two panels
            uint32_t a[32], o[16];
            tmem_ld32(a, tm + F_O + 64 * g + 32 * cc);
            tmem_wait_ld();
#pragma unroll
            for (int x = 0; x < 16; ++x) {
                o[x] = pack2(as_f(a[2 * x]) * inv, as_f(a[2 * x + 1]) * inv);
            }
#pragma unroll
            for (int x = 0; x < 4; ++x) {
                *reinterpret_cast<uint4 *>(sm.outb + tile_off(row, 8 * g + 4 * cc + x)) =
                    make_uint4(o[4 * x], o[4 * x + 1], o[4 * x + 2], o[4 * x + 3]);
            }
        }
        if (g == 0 && c * kRows + row < p.Sq) {
            p.lse[int64_t(bh) * p.Sq + c * kRows + row] = logf(total) + float(ref - 7) * kLn2;
        }
        fence_async_shared();
        __syncthreads(); // S3
        __syncthreads(); // S4
        if (warp == 0) {
            tmem_dealloc(tm, kTmemCols);
        }
    }
}

/**
 * @brief A key tile's record: the block mean as three E4M3 digits under one exponent (row k of the digit tile
 * is digit k % 3), and the tile's exponents. Grid ``(NK, B * H)``, thread = channel.
 */
__global__ void __launch_bounds__(kD)
    vc_prep_mu(const uint16_t *mu, const int8_t *ek, const int8_t *er, uint8_t *rec, int H, int NK) {
    __shared__ uint32_t smx[4];
    const int ch = threadIdx.x, t = blockIdx.x, bh = blockIdx.y;
    const uint32_t v = mu ? mu[((int64_t(bh / H) * NK + t) * H + bh % H) * kD + ch] : 0u;
    uint32_t mx      = __reduce_max_sync(0xffffffffu, v & 0x7fffu);
    if ((ch & 31) == 0) {
        smx[ch >> 5] = mx;
    }
    __syncthreads();
    mx          = max(max(smx[0], smx[1]), max(smx[2], smx[3]));
    const int e = tile_exp(bf_lo(mx));
    uint32_t d[3];
    digits3(bf_lo(v) * pow2i(-e), d);
    uint8_t *dst = rec + (int64_t(bh) * NK + t) * kFwdRec;
#pragma unroll
    for (int k = 0; k < kMuRows; ++k) {
        dst[tile8_off(k, ch >> 4) + (ch & 15)] = uint8_t(d[k % 3]);
    }
    if (ch < 16) {
        const int64_t at          = int64_t(bh) * NK + t;
        dst[kMuRows * kD + ch] = uint8_t(ch == 0 ? ek[at] : ch == 1 ? er[at] : ch == 2 ? e : 0);
    }
}

} // namespace
} // namespace nunchux::attnbwd::vc

extern "C" int nunchux_attnbwd_vc_cuda_fwd(const NunchuxVcFwdArgs *a, char *err, int errlen) {
    using namespace nunchux::attnbwd::vc;
    if (a->B <= 0 || a->H <= 0 || a->Sq <= 0 || a->Sk <= 0) {
        return fail(err, errlen, "vc_cuda: bad shape");
    }
    if (!aligned({a->qq, a->kq, a->rq, a->eq, a->ek, a->er, a->rec, a->out, a->lse})) {
        return fail(err, errlen, "vc_cuda: tensor pointers must be non-null and 16-byte aligned");
    }
    int device = 0, major = 0;
    cudaError_t e = cudaGetDevice(&device);
    if (e == cudaSuccess) {
        e = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
    }
    if (e == cudaSuccess && major != 10) {
        return fail(err, errlen, "vc_cuda: needs an sm_100 / sm_103 device (tcgen05)");
    }
    if (e == cudaSuccess) { // more shared memory than the default limit (idempotent, so set on every call)
        e = cudaFuncSetAttribute(vc_fwd_main, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sizeof(FwdSmem)));
    }
    if (e != cudaSuccess) {
        return fail(err, errlen, cudaGetErrorString(e));
    }
    const uint64_t BH = uint64_t(a->B) * uint64_t(a->H), NQ = uint64_t(tiles(a->Sq)), NK = uint64_t(tiles(a->Sk));
    FwdParams p{};
    p.rec = a->rec, p.eq = a->eq, p.lse = a->lse;
    p.B = a->B, p.H = a->H, p.Sq = a->Sq, p.Sk = a->Sk, p.NQ = int32_t(NQ), p.NK = int32_t(NK);
    p.smooth = a->mu != nullptr;
    {
        const uint32_t b8[3] = {128, kRows, 1};
        auto map8            = [&](CUtensorMap *m, const void *ptr, uint64_t rows) {
            const uint64_t d[3] = {128, rows, BH};
            const uint64_t s[2] = {128, rows * 128};
            return encode_map(m, CU_TENSOR_MAP_DATA_TYPE_UINT8, ptr, 3, d, s, b8);
        };
        const uint64_t d4[4] = {kD, uint64_t(a->H), uint64_t(a->Sq), uint64_t(a->B)};
        const uint64_t s4[3] = {2 * kD, uint64_t(a->H) * 2 * kD, uint64_t(a->Sq) * a->H * 2 * kD};
        const uint32_t b4[4] = {64, 1, kRows, 1};
        if (!(map8(&p.tqq, a->qq, NQ * kRows) && map8(&p.tkq, a->kq, NK * kRows) && map8(&p.trq, a->rq, NK * kRows) &&
              encode_map(&p.tout, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, a->out, 4, d4, s4, b4))) {
            return fail(err, errlen, "vc_cuda: cuTensorMapEncodeTiled failed");
        }
    }
    const auto stream = static_cast<cudaStream_t>(a->stream);
    vc_prep_mu<<<dim3(unsigned(NK), unsigned(BH)), kD, 0, stream>>>(
        static_cast<const uint16_t *>(a->mu), a->ek, a->er, a->rec, a->H, int(NK));
    vc_fwd_main<<<dim3(unsigned(NQ), unsigned(BH)), kFwdThreads, sizeof(FwdSmem), stream>>>(p);
    e = cudaGetLastError();
    return e == cudaSuccess ? 0 : fail(err, errlen, cudaGetErrorString(e));
}

#ifdef VC_PROF
namespace nunchux::attnbwd::vc {
namespace {
__global__ void prof_rw(unsigned long long *out, int clear) {
    for (int i = 0; i < 64; ++i) {
        if (clear) {
            g_prof[i] = 0;
        } else {
            out[i] = g_prof[i];
        }
    }
}
} // namespace
} // namespace nunchux::attnbwd::vc

/** @brief Read (``clear == 0``) or reset the per-role cycle counters of a -DVC_PROF build. */
extern "C" int nunchux_attnbwd_vc_prof(unsigned long long *host_out, int clear) {
    using namespace nunchux::attnbwd::vc;
    unsigned long long *d = nullptr;
    cudaMalloc(&d, 64 * 8);
    prof_rw<<<1, 1>>>(d, clear);
    cudaDeviceSynchronize();
    if (!clear) {
        cudaMemcpy(host_out, d, 64 * 8, cudaMemcpyDeviceToHost);
    }
    cudaFree(d);
    return 0;
}
#endif
