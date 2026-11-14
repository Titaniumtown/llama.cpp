#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/work_group_static.hpp>
#include "dpct/helper.hpp"
#include "common.hpp"
#include "fattn-common.hpp"

#include <cmath>
#include <float.h>

namespace syclex = sycl::ext::oneapi::experimental;

#define GGML_SYCL_FATTN_TILE_CONFIG_CASE(DKQ_, DV_, ncols_, nthreads, occupancy, nbatch_fa, nbatch_K) \
    if (DKQ == (DKQ_) && DV == (DV_) && ncols == (ncols_)) {                                          \
        static_assert((nthreads)          <= 512, "bad nthreads");                                    \
        static_assert((occupancy)         <=   8, "bad occupancy");                                   \
        static_assert((nbatch_fa)         <= 256, "bad nbatch_fa");                                   \
        static_assert((nbatch_K)          <= 256, "bad nbatch_K");                                    \
        return ((nthreads) << 0) | ((occupancy) << 10) | ((nbatch_fa) << 14) | ((nbatch_K) << 23);    \
    }                                                                                                 \

static constexpr uint32_t ggml_sycl_fattn_tile_get_config_fp16(const int DKQ, const int DV, const int ncols) {
    GGML_SYCL_FATTN_TILE_CONFIG_CASE( 40,  40,  2,  64, 2,  64,  40)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE( 40,  40,  4, 128, 2,  64,  40)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE( 40,  40,  8, 256, 2,  64,  40)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE( 40,  40, 16, 256, 2,  64,  40)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE( 40,  40, 32, 256, 2,  64,  40)

    GGML_SYCL_FATTN_TILE_CONFIG_CASE( 64,  64,  2,  64, 2,  64,  64)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE( 64,  64,  4, 128, 2,  64,  64)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE( 64,  64,  8, 256, 2,  64,  64)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE( 64,  64, 16, 256, 2,  64,  64)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE( 64,  64, 32, 256, 2,  64,  64)

    GGML_SYCL_FATTN_TILE_CONFIG_CASE( 72,  72,  2,  64, 2,  64,  72)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE( 72,  72,  4, 128, 2,  64,  72)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE( 72,  72,  8, 256, 2,  64,  72)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE( 72,  72, 16, 256, 2,  64,  72)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE( 72,  72, 32, 256, 2,  64,  72)

    GGML_SYCL_FATTN_TILE_CONFIG_CASE( 80,  80,  2,  64, 2,  64,  40)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE( 80,  80,  4, 128, 2,  64,  40)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE( 80,  80,  8, 256, 2,  64,  40)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE( 80,  80, 16, 256, 2,  64,  40)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE( 80,  80, 32, 256, 2,  64,  40)

    GGML_SYCL_FATTN_TILE_CONFIG_CASE( 96,  96,  2,  64, 2,  64,  48)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE( 96,  96,  4, 128, 2,  64,  48)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE( 96,  96,  8, 256, 2,  64,  48)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE( 96,  96, 16, 256, 2,  64,  48)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE( 96,  96, 32, 256, 2,  64,  48)

    GGML_SYCL_FATTN_TILE_CONFIG_CASE(112, 112,  2,  64, 2,  64,  56)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE(112, 112,  4, 128, 2,  64,  56)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE(112, 112,  8, 256, 2,  64,  56)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE(112, 112, 16, 256, 2,  64,  56)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE(112, 112, 32, 256, 2,  64,  56)

    GGML_SYCL_FATTN_TILE_CONFIG_CASE(128, 128,  2,  64, 2,  64,  64)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE(128, 128,  4, 128, 2,  64,  64)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE(128, 128,  8, 256, 2,  64,  64)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE(128, 128, 16, 256, 2,  64,  64)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE(128, 128, 32, 256, 2,  64,  64)

    GGML_SYCL_FATTN_TILE_CONFIG_CASE(256, 256,  2,  64, 2,  64,  64)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE(256, 256,  4, 128, 2,  64,  64)
    // ncols 6 and 12 exist so gqa_ratio 6 can be packed whole (see the ncols2 == 6 path
    // in launch_fattn_tile_switch_ncols1); nwarps/np divides ncols exactly either way,
    // which is what the cpw/np static_asserts in flash_attn_tile require. Other fields
    // mirror the neighbouring power-of-two rows.
    //
    // ncols 6 takes 192 threads, not 384: at 128 GRF (16 KB/thread) a 384-thread
    // work-group pins 192 KB of the 512 KB register file, so only 2 stay resident --
    // too few to cover the 16 barriers flash_attn_tile runs per KV chunk. 192 fits 5,
    // worth +2.2% tg at d65536 even though np drops 2 -> 1 and per-thread work doubles.
    //
    // nbatch_fa 128, not 64, on this row only: measured +0.8% tg at d8192, +0.85% at
    // d65536, +1.0% at d131072 (b344 vs b345, same flags). The ceiling model (halve the
    // barriers per KV position, halve the per-position floor) predicted +9%/+17%, so the
    // floor is not the barrier count; the gain is a fixed per-call term. The ncols 24
    // (MTP verify) row LOST 7% at 128 (pp4 d65536 71.7 -> 66.7 t/s), so it keeps 64.
    GGML_SYCL_FATTN_TILE_CONFIG_CASE(256, 256,  6, 192, 2, 128,  64)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE(256, 256, 12, 384, 2,  64,  64)
    // ncols 24 is the MTP-verify shape (ncols1 4 x gqa 6) and, unlike ncols 6 above, it
    // keeps the 384 its neighbours use. That was inherited by analogy; it is now measured,
    // and it is the constrained optimum. nwarps must divide ncols and cpw = ncols/nwarps
    // must be a power of two (KQ_cs = min(cpw, 2*cpy_ne) feeds ggml_sycl_memcpy_1, which
    // rejects a 3-half copy), so only 96/192/384/768 are legal here at all. pp4 t/s, two
    // interleaved rounds, tg64 held as an untouched control:
    //
    //                    384 (cpw 2)      192 (cpw 4)      768 (cpw 1)
    //   pp4 d16384     93.72 / 93.46    86.93 / 87.04    89.47 / 89.70
    //   pp4 d98304     61.61 / 60.23    48.19 / 48.26    50.50 / 50.39
    //                        --             -20%             -17%
    //
    // Both directions lose, and both lose more at depth, because nthreads trades two steep
    // terms: cpw sets the VKQ accumulator depth (cpw*DV/warp_size registers, so cpw 4
    // spills), while nthreads sets residency (12 SIMD32 threads x 16 KB = 192 KB of the
    // 512 KB register file, so 384 keeps 2 groups resident and 768 keeps 1). 192 buys 5
    // resident groups and pays in spills; 768 buys cpw 1 and pays in latency hiding. 384
    // is the only balance point -- which also makes the nthreads <= 512 assert above
    // load-bearing rather than arbitrary, since the bitfield itself would take 1023.
    GGML_SYCL_FATTN_TILE_CONFIG_CASE(256, 256, 24, 384, 2,  64,  64)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE(256, 256, 30, 480, 2,  64,  64)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE(256, 256, 48, 384, 2,  64,  64)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE(256, 256,  8, 256, 2,  64,  64)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE(256, 256, 16, 256, 2,  64,  64)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE(256, 256, 32, 256, 2,  64,  64)

    GGML_SYCL_FATTN_TILE_CONFIG_CASE(512, 512,  2,  64, 2,  64,  64)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE(512, 512,  4, 128, 2,  64,  64)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE(512, 512,  8, 256, 2,  64,  64)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE(512, 512, 16, 256, 2,  64,  64)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE(512, 512, 32, 256, 2,  64,  64)

    GGML_SYCL_FATTN_TILE_CONFIG_CASE(576, 512,  4, 128, 2,  64,  64)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE(576, 512,  8, 256, 2,  64,  64)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE(576, 512, 16, 256, 2,  64,  64)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE(576, 512, 32, 256, 2,  64,  64)

    return 0;
}

static constexpr uint32_t ggml_sycl_fattn_tile_get_config_fp32(const int DKQ, const int DV, const int ncols) {
    GGML_SYCL_FATTN_TILE_CONFIG_CASE( 40,  40,  2,  64, 2,  32,  40)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE( 40,  40,  4, 128, 2,  32,  40)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE( 40,  40,  8, 256, 2,  32,  40)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE( 40,  40, 16, 256, 2,  32,  40)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE( 40,  40, 32, 256, 2,  32,  40)

    GGML_SYCL_FATTN_TILE_CONFIG_CASE( 64,  64,  2, 128, 3,  64,  64)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE( 64,  64,  4, 128, 3,  32,  64)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE( 64,  64,  8, 128, 3,  32,  64)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE( 64,  64, 16, 128, 3,  64,  64)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE( 64,  64, 32, 256, 2,  64,  64)

    GGML_SYCL_FATTN_TILE_CONFIG_CASE( 72,  72,  2,  64, 2,  32,  72)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE( 72,  72,  4, 128, 2,  32,  72)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE( 72,  72,  8, 256, 2,  32,  72)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE( 72,  72, 16, 256, 2,  32,  72)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE( 72,  72, 32, 256, 2,  32,  72)

    GGML_SYCL_FATTN_TILE_CONFIG_CASE( 80,  80,  2,  64, 2,  32,  40)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE( 80,  80,  4, 128, 2,  32,  40)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE( 80,  80,  8, 256, 2,  32,  40)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE( 80,  80, 16, 256, 2,  32,  40)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE( 80,  80, 32, 256, 2,  32,  40)

    GGML_SYCL_FATTN_TILE_CONFIG_CASE( 96,  96,  2,  64, 2,  32,  48)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE( 96,  96,  4, 128, 2,  32,  48)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE( 96,  96,  8, 256, 2,  32,  48)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE( 96,  96, 16, 256, 2,  32,  48)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE( 96,  96, 32, 256, 2,  32,  48)

    GGML_SYCL_FATTN_TILE_CONFIG_CASE(112, 112,  2,  64, 2,  32,  56)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE(112, 112,  4, 128, 2,  32,  56)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE(112, 112,  8, 256, 2,  32,  56)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE(112, 112, 16, 256, 2,  32,  56)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE(112, 112, 32, 256, 2,  32,  56)

    GGML_SYCL_FATTN_TILE_CONFIG_CASE(128, 128,  2, 128, 3,  64,  64)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE(128, 128,  4, 128, 3,  32, 128)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE(128, 128,  8, 128, 3,  64, 128)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE(128, 128, 16, 128, 3,  32, 128)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE(128, 128, 32, 256, 2,  64,  64)

    GGML_SYCL_FATTN_TILE_CONFIG_CASE(256, 256,  2, 128, 3,  64,  64)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE(256, 256,  4, 128, 3,  32,  64)
    // see the fp16 table above for why 6 and 12 exist and why nthreads is 192
    GGML_SYCL_FATTN_TILE_CONFIG_CASE(256, 256,  6, 192, 2,  32, 256)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE(256, 256, 12, 192, 2,  32, 128)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE(256, 256, 24, 192, 2,  32,  64)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE(256, 256,  8, 256, 2,  32, 256)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE(256, 256, 16, 256, 2,  32, 128)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE(256, 256, 32, 256, 2,  32,  64)

    GGML_SYCL_FATTN_TILE_CONFIG_CASE(512, 512,  2, 128, 2,  64,  64)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE(512, 512,  4, 128, 2,  64,  64)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE(512, 512,  8, 256, 2,  64,  64)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE(512, 512, 16, 256, 2,  64,  64)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE(512, 512, 32, 256, 2,  64,  64)

    GGML_SYCL_FATTN_TILE_CONFIG_CASE(576, 512,  4, 128, 2,  32,  64)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE(576, 512,  8, 256, 2,  32,  64)
    GGML_SYCL_FATTN_TILE_CONFIG_CASE(576, 512, 16, 256, 2,  32,  64)

    return 0;
}

static constexpr uint32_t ggml_sycl_fattn_tile_get_config(const int DKQ, const int DV, const int ncols, const int cc) {
    if(fast_fp16_available(cc))
        return ggml_sycl_fattn_tile_get_config_fp16(DKQ, DV, ncols);
    else
        return ggml_sycl_fattn_tile_get_config_fp32(DKQ, DV, ncols);
}

static constexpr uint32_t ggml_sycl_fattn_tile_get_config(const int DKQ, const int DV, const int ncols) {
#ifdef SYCL_FAST_FP16
    return ggml_sycl_fattn_tile_get_config_fp16(DKQ, DV, ncols);
#else
    return ggml_sycl_fattn_tile_get_config_fp32(DKQ, DV, ncols);
#endif // SYCL_FAST_FP16
}

static int ggml_sycl_fattn_tile_get_nthreads(const int DKQ, const int DV, const int ncols, const int cc) {
    return (ggml_sycl_fattn_tile_get_config(DKQ, DV, ncols, cc) >> 0) & ((1 << 10) - 1);
}

static constexpr int ggml_sycl_fattn_tile_get_nthreads(const int DKQ, const int DV, const int ncols) {
    return (ggml_sycl_fattn_tile_get_config(DKQ, DV, ncols) >> 0) & ((1 << 10) - 1);
}

static int ggml_sycl_fattn_tile_get_occupancy(const int DKQ, const int DV, const int ncols, const int cc) {
    return (ggml_sycl_fattn_tile_get_config(DKQ, DV, ncols, cc) >> 10) & ((1 << 4) - 1);
}

static constexpr int ggml_sycl_fattn_tile_get_occupancy(const int DKQ, const int DV, const int ncols) {
    return (ggml_sycl_fattn_tile_get_config(DKQ, DV, ncols) >> 10) & ((1 << 4) - 1);
}

static int ggml_sycl_fattn_tile_get_nbatch_fa(const int DKQ, const int DV, const int ncols, const int cc) {
    return (ggml_sycl_fattn_tile_get_config(DKQ, DV, ncols, cc) >> 14) & ((1 << 9) - 1);
}

static constexpr int ggml_sycl_fattn_tile_get_nbatch_fa(const int DKQ, const int DV, const int ncols) {
    return (ggml_sycl_fattn_tile_get_config(DKQ, DV, ncols) >> 14) & ((1 << 9) - 1);
}

static int ggml_sycl_fattn_tile_get_nbatch_K(const int DKQ, const int DV, const int ncols, const int cc) {
    return (ggml_sycl_fattn_tile_get_config(DKQ, DV, ncols, cc) >> 23) & ((1 << 9) - 1);
}

static constexpr int ggml_sycl_fattn_tile_get_nbatch_K(const int DKQ, const int DV, const int ncols) {
    return (ggml_sycl_fattn_tile_get_config(DKQ, DV, ncols) >> 23) & ((1 << 9) - 1);
}

// use_rows: tile row i is K/V row rows_tile[i] of KV; padding (-1) and rows past i_sup read zeros.
// Without it tile row i is row i of KV. A template parameter, so that the kernels without kv_rows
// keep the compile-time bounds checks and 32-bit offsets of the plain path.
template <int warp_size, int nwarps, int I, int J, int J_padding, bool oob_check, bool use_rows>
static __dpct_inline__ void flash_attn_tile_load_tile(const sycl::half2 * const __restrict__ KV,
                                                      sycl::half2 * const __restrict__ tile_KV,
                                                      const int stride_KV,
                                                      const int i_sup,
                                                      const int32_t * const __restrict__ rows_tile) {
    auto      item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    constexpr int cpy_nb = ggml_sycl_get_max_cpy_bytes();
    constexpr int cpy_ne = cpy_nb / 4;

    auto load = [&] (const int n) {
        const int stride_j = warp_size >> n;

        if (stride_j == 0) {
            return;
        }

        const int j0_start = stride_j == warp_size ? 0 : ((J/2)/cpy_ne) - ((J/2)/cpy_ne) % (2*stride_j);
        const int j0_stop  =                             ((J/2)/cpy_ne) - ((J/2)/cpy_ne) % (1*stride_j);
        const int stride_i = warp_size / stride_j;

        if (j0_start == j0_stop) {
            return;
        }

#pragma unroll
        for (int i0 = 0; i0 < I; i0 += nwarps*stride_i) {
            const int i = i0 + item_ct1.get_local_id(1) * stride_i +
                          (stride_j == warp_size ? 0 : item_ct1.get_local_id(2) / stride_j);

            if (i0 + nwarps*stride_i <= I || i < I) {
                [[maybe_unused]] int row_i = -1;
                if constexpr (use_rows) {
                    row_i = !oob_check || i < i_sup ? rows_tile[i] : -1;
                } else {
                    GGML_UNUSED(rows_tile);
                }
#pragma unroll
                for (int j0 = j0_start; j0 < j0_stop; j0 += stride_j) {
                    const int j = j0 * cpy_ne + (stride_j == warp_size ? item_ct1.get_local_id(2) :
                                                                         item_ct1.get_local_id(2) % stride_j) *
                                                    cpy_ne;

                    const __dpct_align__(16) sycl::half2 zero[cpy_ne] = {
                        { 0.0f, 0.0f }
                    };
                    if constexpr (use_rows) {
                        ggml_sycl_memcpy_1<cpy_nb>(
                            tile_KV + i*(J/2 + J_padding) + j,
                            row_i >= 0 ? KV + int64_t(row_i)*stride_KV + j : zero);
                    } else {
                        ggml_sycl_memcpy_1<cpy_nb>(
                            tile_KV + i*(J/2 + J_padding) + j,
                            !oob_check || i < i_sup ? KV + i*stride_KV + j : zero);
                    }
                }
            }
        }
    };
    // 1: max 64*16=512 bytes, 512 half
    // 2: max 32*16=512 bytes, 256 half
    // 3: max 16*16=256 bytes, 128 half
    // 4: max  8*16=128 bytes,  64 half
    // 5: max  4*16= 64 bytes,  32 half
    // 6: max  2*16= 32 bytes,  16 half
    // 7: max  1*16= 16 bytes,   8 half
    static_assert(J % 8 == 0, "bad J");
    static_assert((J/2) % cpy_ne == 0, "bad J");
    ggml_sycl_unroll<7>{}(load);
}

template <int warp_size, int nwarps, int I, int J, int J_padding, bool oob_check, bool use_rows>
static __dpct_inline__ void flash_attn_tile_load_tile(const sycl::half2 * const __restrict__ KV,
                                                      float * const __restrict__ tile_KV,
                                                      const int stride_KV,
                                                      const int i_sup,
                                                      const int32_t * const __restrict__ rows_tile) {
    constexpr int cpy_nb = ggml_sycl_get_max_cpy_bytes();
    constexpr int cpy_ne = cpy_nb / 4;

    auto load = [&] (const int n) {
        auto      item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
        const int stride_j = warp_size >> n;

        if (stride_j == 0) {
            return;
        }

        const int j0_start = stride_j == warp_size ? 0 : (J/cpy_ne) - (J/cpy_ne) % (2*stride_j);
        const int j0_stop  =                             (J/cpy_ne) - (J/cpy_ne) % (1*stride_j);
        const int stride_i = warp_size / stride_j;

        if (j0_start == j0_stop) {
            return;
        }

#pragma unroll
        for (int i0 = 0; i0 < I; i0 += nwarps*stride_i) {
            const int i = i0 + item_ct1.get_local_id(1) * stride_i +
                          (stride_j == warp_size ? 0 : item_ct1.get_local_id(2) / stride_j);

            if (i0 + nwarps*stride_i <= I || i < I) {
                [[maybe_unused]] int row_i = -1;
                if constexpr (use_rows) {
                    row_i = !oob_check || i < i_sup ? rows_tile[i] : -1;
                } else {
                    GGML_UNUSED(rows_tile);
                }
#pragma unroll
                for (int j0 = j0_start; j0 < j0_stop; j0 += stride_j) {
                    const int j = j0 * (cpy_ne / 2) + (stride_j == warp_size ? item_ct1.get_local_id(2) :
                                                                               item_ct1.get_local_id(2) % stride_j) *
                                                          (cpy_ne / 2);

                    const sycl::half2 zero[cpy_ne / 2] = {
                        { 0.0f, 0.0f }
                    };
                    __dpct_align__(16) sycl::half2 tmp_h2[cpy_ne / 2];
                    if constexpr (use_rows) {
                        ggml_sycl_memcpy_1<sizeof(tmp_h2)>(
                            tmp_h2, row_i >= 0 ? KV + int64_t(row_i)*stride_KV + j : zero);
                    } else {
                        ggml_sycl_memcpy_1<sizeof(tmp_h2)>(
                            tmp_h2, !oob_check || i < i_sup ? KV + i*stride_KV + j : zero);
                    }

                    __dpct_align__(16) sycl::float2 tmp_f2[cpy_ne / 2];
#pragma unroll
                    for (int l = 0; l < cpy_ne/2; ++l) {
                        tmp_f2[l] = tmp_h2[l].template convert<float, sycl::rounding_mode::automatic>();
                    }
                    ggml_sycl_memcpy_1<sizeof(tmp_f2)>(tile_KV + i*(J + J_padding) + 2*j, tmp_f2);
                }
            }
        }
    };
    // 1: max 32*16=512 bytes, 128 float
    // 2: max 16*16=256 bytes,  64 float
    // 3: max  8*16=128 bytes,  32 float
    // 4: max  4*16= 64 bytes,  16 float
    // 5: max  2*16= 32 bytes,   8 float
    static_assert(J % 8 == 0, "bad J");
    static_assert(J % cpy_ne == 0, "bad J");
    ggml_sycl_unroll<5>{}(load);
}

// Reordered-q8_0 twin of flash_attn_tile_load_tile above. A row of the KV cache in
// that layout is [seg int8 quants][seg/32 f16 scales], so a tile can be dequantised on
// the way into SRAM. What lands in SRAM is exactly what the whole-cache f16 prepass
// used to stage through DRAM, so the rest of the kernel is untouched while the traffic
// per cache element per call drops from "1 B read + 2 B written + 2 B read" to "1 B read".
//
// One copy step is one 16-byte SRAM chunk, as in the f16 loaders: 8 elements for a
// half2 tile, 4 for a float tile. seg is a multiple of 32 and a chunk is 8-element
// aligned, so a chunk always sits inside one quant block and needs exactly one scale.
// Rows are seg + seg/16 bytes apart -- a multiple of 8 -- so the quant load is an
// aligned 8-byte (or 4-byte) access. The AoS q8_0 block layout cannot do this: its
// 34-byte stride leaves no aligned wide load, which is why this is reorder-only.
template <int warp_size, int nwarps, int I, int J, int J_padding, bool oob_check, typename T_slm>
static __dpct_inline__ void flash_attn_tile_load_tile_q8r(const char * const __restrict__ KV,
                                                          T_slm * const __restrict__ tile_KV,
                                                          const int stride_KV_b,
                                                          const int seg,
                                                          const int elem0,
                                                          const int i_sup) {
    auto          item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    constexpr int cpy_nb   = ggml_sycl_get_max_cpy_bytes();
    constexpr int cpy_ne   = cpy_nb / 4;

    constexpr bool slm_h2  = std::is_same<T_slm, sycl::half2>::value;
    // A quantized element is one byte, so one 16-byte load carries 16 of them -- twice
    // what an f16 loader can fetch per instruction. That matters more than the byte
    // saving: measured at d=65536 this kernel moved 210 G elements/s reading f16 in
    // 16-byte chunks and 190 G elements/s reading q8_0 in 8-byte chunks, i.e. the same
    // elements per load instruction cost the same time whatever the source width. So a
    // copy step here is 16 elements, filling 2 (half2 tile) or 4 (float tile) 16-byte
    // SRAM chunks from one load.
    constexpr int  ecs     = 16;                                           // elements per copy step
    constexpr int  ucs     = slm_h2 ? ecs/2 : ecs;                         // T_slm units per copy step
    constexpr int  sub     = slm_h2 ? ecs/(2*cpy_ne) : ecs/cpy_ne;         // 16-byte SRAM stores per step
    constexpr int  slm_row = slm_h2 ? (J/2 + J_padding) : (J + J_padding); // SRAM tile row in T_slm units

    static_assert(J % ecs == 0, "bad J");
    static_assert(ecs % 16 == 0 && ecs <= QK8_0, "bad chunk");
    static_assert(ucs == sub * cpy_ne, "bad substep");

    auto load = [&] (const int n) {
        const int stride_j = warp_size >> n;

        if (stride_j == 0) {
            return;
        }

        constexpr int nchunk = J / ecs;

        const int j0_start = stride_j == warp_size ? 0 : nchunk - nchunk % (2*stride_j);
        const int j0_stop  =                            nchunk - nchunk % (1*stride_j);
        const int stride_i = warp_size / stride_j;

        if (j0_start == j0_stop) {
            return;
        }

#pragma unroll
        for (int i0 = 0; i0 < I; i0 += nwarps*stride_i) {
            const int i = i0 + item_ct1.get_local_id(1) * stride_i +
                          (stride_j == warp_size ? 0 : item_ct1.get_local_id(2) / stride_j);

            if (i0 + nwarps*stride_i <= I || i < I) {
#pragma unroll
                for (int j0 = j0_start; j0 < j0_stop; j0 += stride_j) {
                    const int c = j0 + (stride_j == warp_size ? item_ct1.get_local_id(2) :
                                                                item_ct1.get_local_id(2) % stride_j);

                    __dpct_align__(16) T_slm out[ucs];

                    if (!oob_check || i < i_sup) {
                        const char * const row = KV + (size_t) i * stride_KV_b;
                        const int          eg  = elem0 + c*ecs;

                        // 16-byte aligned: rows are a multiple of 16 bytes apart (checked
                        // host-side) and eg is a multiple of 16. A 16-element run that starts
                        // 16-aligned never crosses a 32-element quant block, so one scale
                        // still covers the whole step.
                        __dpct_align__(16) int8_t qv[ecs];
                        ggml_sycl_memcpy_1<ecs>(qv, row + eg);
                        const float d = (float) ((const sycl::half *) (row + seg))[eg >> 5];

                        // (T) (d * (float) q) is what the f16 prepass wrote, so the tile is
                        // bit-identical to the staged one. The float-tile path keeps the f16
                        // rounding for the same reason: it used to read staged halves back.
#pragma unroll
                        for (int l = 0; l < ucs; ++l) {
                            if constexpr (slm_h2) {
                                out[l] = make_half2(d * (float) qv[2*l], d * (float) qv[2*l + 1]);
                            } else {
                                out[l] = (float) (sycl::half) (d * (float) qv[l]);
                            }
                        }
                    } else {
#pragma unroll
                        for (int l = 0; l < ucs; ++l) {
                            if constexpr (slm_h2) {
                                out[l] = make_half2(0.0f, 0.0f);
                            } else {
                                out[l] = 0.0f;
                            }
                        }
                    }

#pragma unroll
                    for (int t = 0; t < sub; ++t) {
                        ggml_sycl_memcpy_1<cpy_nb>(tile_KV + i*slm_row + c*ucs + t*cpy_ne, out + t*cpy_ne);
                    }
                }
            }
        }
    };
    ggml_sycl_unroll<7>{}(load);
}

// ---------------------------------------------------------------------------
// Row-split readers for q4_0 and q5_1, read natively by the tile kernel.
// These are the q8_0 loader's twins. The layout they read is written by
// ggml_sycl_quantize_rows_q in cpy.cpp and is ELEMENT-MAJOR, deliberately not
// the block layout: byte l of the nibble plane holds elements 2l (low nibble)
// and 2l+1 (high nibble), so a tile walks a segment as one contiguous run.
//
//   q4_0 : [seg/2 nibble bytes][seg/32 f16 scales]            -> 144 B at seg=256
//   q5_1 : [seg/2 nibble bytes][seg/8 5th-bit plane]
//                               [seg/8 (d,m) half2 tail]      -> 192 B at seg=256
//
// The 5th-bit plane here is ELEMENT-MAJOR and OWN TO THIS LAYOUT: bit e of a
// block's 32-bit plane is element e's fifth bit. That is deliberately NOT what
// block_q5_1 does, and conflating the two is the trap here. Check
// ggml-quants.c:540-549 (dequantize_row_q5_1) for the reference and you will
// find it reads, for j = 0..15:
//
//     xh_0 = ((qh >> (j +  0)) << 4) & 0x10;   // element j
//     xh_1 = ((qh >> (j + 12))     ) & 0x10;   // element j + 16
//
// so in the BLOCK layout element e's fifth bit is bit e for e < 16 but bit
// e - 4 for e >= 16; bits 12..15 serve double duty (element 12 and element 16
// both read bit 12) and bits 28..31 are never read at all. This layout drops
// that reuse: packing is this patch's choice, the VALUES are not. What must
// match dequantize_row_q5_1 is the arithmetic -- value = (nibble | fifth<<4)*d + m
// with d the half2's x and m its y, and the nibble pairing element j in byte j's
// low nibble against element j+16 in its high nibble.
//
// The q5_1 pairing is NOT the q4_0 pairing and is the single easiest thing to
// get wrong here. block_q5_1 packs element j in byte j's LOW nibble and
// element j+16 in its HIGH nibble, with the fifth bits in a separate 32-bit
// plane. dequantize_row_q5_1 therefore reconstructs element e as
//     value = (nibble(e) | (fifth(e) << 4)) * d + m
// where fifth(e) is bit e of qh and m is the half2's y. That is affine in TWO
// terms, not a pure scale like q4_0 and q8_0, so a q5_1 reader written by
// analogy with the q4_0 one returns a plausible tile that is quietly wrong.
// ecs is the elements one work-item converts per chunk. 32 is one scale block; 16 puts
// 2x the work-items on a tile whose rows x chunks would otherwise leave most of a wide
// work-group idle at the barrier (480 threads, 64 rows x 2 chunks of K = 128).
template <int warp_size, int nwarps, int I, int J, int J_padding, bool oob_check, typename T_slm, int ecs = 32>
static __dpct_inline__ void flash_attn_tile_load_tile_q4_0r(const char * const __restrict__ KV,
                                                           T_slm * const __restrict__ tile_KV,
                                                           const int stride_KV_b,
                                                           const int seg,
                                                           const int elem0,
                                                           const int i_sup) {
    auto          item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    constexpr int cpy_nb   = ggml_sycl_get_max_cpy_bytes();
    constexpr int cpy_ne   = cpy_nb / 4;
    constexpr bool slm_h2  = std::is_same<T_slm, sycl::half2>::value;
    static_assert(QK4_0 % ecs == 0 && ecs >= 8, "a chunk must sit inside one scale block");
    constexpr int  ucs     = slm_h2 ? ecs/2 : ecs;
    constexpr int  sub     = slm_h2 ? ecs/(2*cpy_ne) : ecs/cpy_ne;
    constexpr int  slm_row = slm_h2 ? (J/2 + J_padding) : (J + J_padding);
    static_assert(J % ecs == 0, "bad J");
    constexpr int  N       = ecs/2;  // nibble bytes per chunk
    static_assert(ucs == sub * cpy_ne, "bad substep");
    auto load = [&] (const int n) {
        const int stride_j = warp_size >> n;
        if (stride_j == 0) { return; }
        constexpr int nchunk = J / ecs;
        const int j0_start = stride_j == warp_size ? 0 : nchunk - nchunk % (2*stride_j);
        const int j0_stop  =                            nchunk - nchunk % (1*stride_j);
        const int stride_i = warp_size / stride_j;
        if (j0_start == j0_stop) { return; }
#pragma unroll
        for (int i0 = 0; i0 < I; i0 += nwarps*stride_i) {
            const int i = i0 + item_ct1.get_local_id(1) * stride_i +
                          (stride_j == warp_size ? 0 : item_ct1.get_local_id(2) / stride_j);
            if (i0 + nwarps*stride_i <= I || i < I) {
#pragma unroll
                for (int j0 = j0_start; j0 < j0_stop; j0 += stride_j) {
                    const int c = j0 + (stride_j == warp_size ? item_ct1.get_local_id(2) :
                                                                item_ct1.get_local_id(2) % stride_j);
                    __dpct_align__(16) T_slm out[ucs];
                    if (!oob_check || i < i_sup) {
                        const char * const row = KV + (size_t) i * stride_KV_b;
                        const int          eg  = elem0 + c*ecs;
                        __dpct_align__(16) uint8_t qv[N];
                        ggml_sycl_memcpy_1<N>(qv, row + eg/2);
                        const float d = (float) ((const sycl::half *) (row + seg/2))[eg >> 5];
                        if constexpr (slm_h2) {
                            // ONE 32-bit lane per byte of the nibble plane: byte l holds
                            // elements 2l (low nibble) and 2l+1 (high nibble), so the two
                            // halves of the lane are the two elements of one half2 unit.
                            // The per-element form this replaces could only widen four
                            // 32-bit lanes at a time.
                            sycl::vec<int32_t, N> nb;
#pragma unroll
                            for (int j = 0; j < N; ++j) { nb[j] = qv[j]; }
                            const sycl::vec<int32_t, N> lo = (nb & 0x0F) - 8;
                            const sycl::vec<int32_t, N> hi = (nb >> 4)    - 8;
                            sycl::vec<float, N> f0, f1;
#pragma unroll
                            for (int j = 0; j < N; ++j) {
                                f0[j] = d * (float) lo[j];
                                f1[j] = d * (float) hi[j];
                            }
#pragma unroll
                            for (int l = 0; l < N; ++l) { out[l] = make_half2(f0[l], f1[l]); }
                        } else {
#pragma unroll
                            for (int l = 0; l < ucs; ++l) {
                                const uint8_t b = qv[l >> 1];
                                const int     q = (l & 1) ? (b >> 4) : (b & 0x0F);
                                out[l] = (float)(sycl::half)(d * (float)(q - 8));
                            }
                        }
                    } else {
#pragma unroll
                        for (int l = 0; l < ucs; ++l) {
                            if constexpr (slm_h2) { out[l] = make_half2(0.0f, 0.0f); }
                            else                  { out[l] = 0.0f; }
                        }
                    }
#pragma unroll
                    for (int t = 0; t < sub; ++t) {
                        ggml_sycl_memcpy_1<cpy_nb>(tile_KV + i*slm_row + c*ucs + t*cpy_ne, out + t*cpy_ne);
                    }
                }
            }
        }
    };
    ggml_sycl_unroll<7>{}(load);
}

template <int warp_size, int nwarps, int I, int J, int J_padding, bool oob_check, typename T_slm, int ecs = 32>
static __dpct_inline__ void flash_attn_tile_load_tile_q5_1r(const char * const __restrict__ KV,
                                                           T_slm * const __restrict__ tile_KV,
                                                           const int stride_KV_b,
                                                           const int seg,
                                                           const int elem0,
                                                           const int i_sup) {
    auto          item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    constexpr int cpy_nb   = ggml_sycl_get_max_cpy_bytes();
    constexpr int cpy_ne   = cpy_nb / 4;
    constexpr bool slm_h2  = std::is_same<T_slm, sycl::half2>::value;
    static_assert(QK5_1 % ecs == 0 && ecs >= 8, "a chunk must sit inside one (d,m) block");
    constexpr int  ucs     = slm_h2 ? ecs/2 : ecs;
    constexpr int  sub     = slm_h2 ? ecs/(2*cpy_ne) : ecs/cpy_ne;
    constexpr int  slm_row = slm_h2 ? (J/2 + J_padding) : (J + J_padding);
    constexpr int  N       = ecs/2;  // nibble bytes per chunk
    static_assert(J % ecs == 0, "bad J");
    static_assert(ucs == sub * cpy_ne, "bad substep");
    const int segblk = seg / QK5_1;                  // (d,m) pairs per segment
    auto load = [&] (const int n) {
        const int stride_j = warp_size >> n;
        if (stride_j == 0) { return; }
        constexpr int nchunk = J / ecs;
        const int j0_start = stride_j == warp_size ? 0 : nchunk - nchunk % (2*stride_j);
        const int j0_stop  =                            nchunk - nchunk % (1*stride_j);
        const int stride_i = warp_size / stride_j;
        if (j0_start == j0_stop) { return; }
#pragma unroll
        for (int i0 = 0; i0 < I; i0 += nwarps*stride_i) {
            const int i = i0 + item_ct1.get_local_id(1) * stride_i +
                          (stride_j == warp_size ? 0 : item_ct1.get_local_id(2) / stride_j);
            if (i0 + nwarps*stride_i <= I || i < I) {
#pragma unroll
                for (int j0 = j0_start; j0 < j0_stop; j0 += stride_j) {
                    const int c = j0 + (stride_j == warp_size ? item_ct1.get_local_id(2) :
                                                                item_ct1.get_local_id(2) % stride_j);
                    __dpct_align__(16) T_slm out[ucs];
                    if (!oob_check || i < i_sup) {
                        const char * const row = KV + (size_t) i * stride_KV_b;
                        const int          eg  = elem0 + c*ecs;
                        __dpct_align__(16) uint8_t qv[N];
                        ggml_sycl_memcpy_1<N>(qv, row + eg/2);
                        // 5th bits, THIS layout's element-major plane: bit e at byte
                        // e/8, bit e%8, of the plane at row+seg/2. Not the block
                        // layout's reuse -- see the header comment and ggml-quants.c:540-549.
                        // eg is a multiple of ecs (>= 8), so this is ecs/8 whole bytes.
                        // qh is therefore CHUNK-RELATIVE: bit j is element eg+j's
                        // 5th bit, and must be indexed with j. Indexing by (eg+j)
                        // shifts a uint32_t by up to 254 -- UB, and it produced NaN.
                        const uint8_t * const hv = (const uint8_t *) (row + seg/2 + eg/8);
                        uint32_t qh = 0;
#pragma unroll
                        for (int b = 0; b < ecs/8; ++b) { qh |= (uint32_t) hv[b] << (8*b); }
                        const sycl::half2 dm =
                            ((const sycl::half2 *) (row + seg/2 + segblk*4))[eg / QK5_1];
                        const float d = (float) dm.x();
                        const float m = (float) dm.y();
                        if constexpr (slm_h2) {
                            // ONE 32-bit lane per byte of the nibble plane: byte l holds
                            // elements 2l (low nibble) and 2l+1 (high nibble), so the two
                            // 5th bits of that byte are bits 2l and 2l+1 of the plane.
                            // Taking them as a PAIR -- one variable shift for all sixteen
                            // bytes -- leaves each element's 5th bit in its own half of the
                            // lane, which is the shape the float conversion wants.
                            //
                            // The per-element form this replaces could only widen four
                            // 32-bit lanes at a time, and the expansion is the bulk of the
                            // instructions this kernel issues per KV position.
                            sycl::vec<int32_t, N> nb;
                            sycl::vec<int32_t, N> sh;
#pragma unroll
                            for (int j = 0; j < N; ++j) { nb[j] = qv[j]; sh[j] = 2*j; }
                            const sycl::vec<int32_t, N> pair = (sycl::vec<int32_t, N>((int) qh) >> sh) & 3;
                            const sycl::vec<int32_t, N> n0 = (nb & 0x0F) | ((pair & 1) << 4);
                            const sycl::vec<int32_t, N> n1 = (nb >> 4)    | ((pair & 2) << 3);
                            sycl::vec<float, N> f0, f1;
#pragma unroll
                            for (int j = 0; j < N; ++j) {
                                f0[j] = (float) n0[j]*d + m;
                                f1[j] = (float) n1[j]*d + m;
                            }
#pragma unroll
                            for (int l = 0; l < N; ++l) { out[l] = make_half2(f0[l], f1[l]); }
                        } else {
#pragma unroll
                            for (int l = 0; l < ucs; ++l) {
                                // Float tile: out has ecs slots and unit l IS element
                                // eg+l. Indexing out[2*l] here would run 32 slots past
                                // the end of the array for l >= 16.
                                const uint8_t b = qv[l >> 1];
                                const int     n = ((l & 1) ? (b >> 4) : (b & 0x0F))
                                                | (int)(((qh >> l) & 1u) << 4);
                                out[l] = (float)(sycl::half)(n*d + m);
                            }
                        }
                    } else {
#pragma unroll
                        for (int l = 0; l < ucs; ++l) {
                            if constexpr (slm_h2) { out[l] = make_half2(0.0f, 0.0f); }
                            else                  { out[l] = 0.0f; }
                        }
                    }
#pragma unroll
                    for (int t = 0; t < sub; ++t) {
                        ggml_sycl_memcpy_1<cpy_nb>(tile_KV + i*slm_row + c*ucs + t*cpy_ne, out + t*cpy_ne);
                    }
                }
            }
        }
    };
    ggml_sycl_unroll<7>{}(load);
}

// Integer-QK^T variant of the q8r loader: copies the RAW q8_0 bytes into an int8
// SRAM tile (pitch J + 4 bytes -- an odd word count, so lane-per-row reads are
// bank-conflict-free) and the per-32 block scales into an f32 array, converting
// nothing. The KQ dot then runs as dp4a against these bytes with one scale
// multiply per block -- see flash_attn_tile_iter_KQ. The tile bytes land in the
// same SRAM region the half2 K tile would have used (it is strictly smaller),
// so only Q_i8/Q_d/K_d cost new SRAM.
template <int warp_size, int nwarps, int I, int J, bool oob_check>
static __dpct_inline__ void flash_attn_tile_load_tile_q8r_i8(const char * const __restrict__ KV,
                                                             char * const __restrict__ tile_i8,
                                                             float * const __restrict__ K_d,
                                                             const int stride_KV_b,
                                                             const int seg,
                                                             const int elem0,
                                                             const int i_sup) {
    auto          item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    constexpr int i8_pitch = J + 4;
    constexpr int nchunk   = J / 16;    // 16-byte copy steps per row
    constexpr int nblk     = J / 32;    // quant blocks per row
    static_assert(J % 32 == 0, "bad J");

    const int tid = item_ct1.get_local_id(1) * warp_size + item_ct1.get_local_id(2);

    // qs bytes: lane per 16-byte chunk, consecutive lanes walk one row -- coalesced.
#pragma unroll
    for (int c0 = 0; c0 < I*nchunk; c0 += nwarps*warp_size) {
        const int c = c0 + tid;
        if (c0 + nwarps*warp_size <= I*nchunk || c < I*nchunk) {
            const int i = c / nchunk;
            const int j = c % nchunk;
            __dpct_align__(16) int8_t qv[16] = { 0 };
            if (!oob_check || i < i_sup) {
                ggml_sycl_memcpy_1<16>(qv, KV + (size_t) i * stride_KV_b + elem0 + j * 16);
            }
            // the +4 row pitch keeps dp4a-side reads bank-conflict-free but breaks
            // 16-byte alignment on odd rows, so store as 4 words
            const int * const qw = (const int *) qv;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                *(int *) (tile_i8 + i * i8_pitch + j * 16 + t * 4) = qw[t];
            }
        }
    }

    // block scales: one lane per (row, block)
#pragma unroll
    for (int s0 = 0; s0 < I*nblk; s0 += nwarps*warp_size) {
        const int s = s0 + tid;
        if (s0 + nwarps*warp_size <= I*nblk || s < I*nblk) {
            const int i = s / nblk;
            const int b = s % nblk;
            float d = 0.0f;
            if (!oob_check || i < i_sup) {
                const char * const row = KV + (size_t) i * stride_KV_b;
                d = (float) ((const sycl::half *) (row + seg))[(elem0 >> 5) + b];
            }
            K_d[i * nblk + b] = d;
        }
    }
}

// Function that performs a single iteration in for the KQ matrix multiplication:
template <int  warp_size,
          int  nwarps,
          int  ncols1,
          int  ncols2,
          int  DKQ,
          int  nbatch_fa,
          int  nbatch_K,
          bool use_logit_softcap,
          bool oob_check,
          bool use_rows,
          bool q8_KV,
          bool int_qk,
          bool q4_0_KV,
          bool q5_1_KV,
          int  kv_ecs,
          typename T_vec_dot>
static __dpct_inline__ void flash_attn_tile_iter_KQ(T_vec_dot * const Q_tmp,
                                                    const sycl::half2 * const __restrict__ K_h2,
                                                    T_vec_dot * const KV_tmp,
                                                    const char *  const Q_i8,
                                                    const float * const Q_d,
                                                    float *       const K_d,
                                                    const int         stride_K2,
                                                    const int         stride_K_b,
                                                    const int         k_VKQ_0,
                                                    const int         k_VKQ_sup,
                                                    const int         k_KQ_0,
                                                    float *           KQ_acc,
                                                    const int32_t * const __restrict__ rows) {
    auto          item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    constexpr int cpy_nb   = ggml_sycl_get_max_cpy_bytes();
    constexpr int cpy_ne = cpy_nb / 4;

    constexpr int ncols = ncols1*ncols2;
    constexpr int cpw   = ncols > nwarps ? ncols/nwarps : 1; // Q columns per warp
    constexpr int np    = nwarps > ncols ? nwarps/ncols : 1; // number of parallel warps per Q column

    // Integer QK^T: dp4a on the raw q8_0 K bytes against a q8_1-style quantized Q,
    // one dk*dq scale multiply per 32-block -- the MMVQ trick applied to FA, and the
    // same math CUDA's vec_dot_KQ_q8_0 ships (q8_0 is symmetric, so there is no
    // zero-point correction term). Motivation and sizing live in the patch header:
    // decode FA at depth is bound on the per-element q8_0 -> half2 conversion this
    // arm deletes, not on bandwidth or occupancy.
    if constexpr (q8_KV && int_qk && nbatch_K % 32 == 0) {
        flash_attn_tile_load_tile_q8r_i8<warp_size, nwarps, nbatch_fa, nbatch_K, oob_check>
            ((const char *) K_h2 + int64_t(k_VKQ_0)*stride_K_b, (char *) KV_tmp, K_d, stride_K_b, DKQ, k_KQ_0,
             k_VKQ_sup);
        sycl::group_barrier(item_ct1.get_group());

        constexpr int i8_pitch = nbatch_K + 4;
        constexpr int nblk     = nbatch_K / 32;
        const char * const tile_i8 = (const char *) KV_tmp;

#pragma unroll
        for (int b = 0; b < nblk; ++b) {
#pragma unroll
            for (int i_KQ_0 = 0; i_KQ_0 < nbatch_fa; i_KQ_0 += np*warp_size) {
                const int i_KQ = i_KQ_0 + (item_ct1.get_local_id(1) % np) * warp_size + item_ct1.get_local_id(2);

                int K_i[8];
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    K_i[t] = *(const int *) (tile_i8 + i_KQ * i8_pitch + b * 32 + t * 4);
                }
                const float dk = K_d[i_KQ * nblk + b];

#pragma unroll
                for (int jc0 = 0; jc0 < cpw; ++jc0) {
                    const int jc = jc0 + (item_ct1.get_local_id(1) / np) * cpw;

                    const int * const qi = (const int *) (Q_i8 + jc * DKQ + k_KQ_0 + b * 32);
                    int sumi = 0;
#pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        sumi = ggml_sycl_dp4a(K_i[t], qi[t], sumi);
                    }
                    KQ_acc[i_KQ_0/(np*warp_size)*cpw + jc0] += dk * Q_d[jc * (DKQ/32) + k_KQ_0/32 + b] * (float) sumi;
                }
            }
        }

        if (k_KQ_0 + nbatch_K < DKQ) {
            sycl::group_barrier(item_ct1.get_group());
        }
        return;
    }

    if constexpr (q5_1_KV) {
        flash_attn_tile_load_tile_q5_1r<warp_size, nwarps, nbatch_fa, nbatch_K, cpy_ne, oob_check, T_vec_dot, kv_ecs>
            ((const char *) K_h2 + int64_t(k_VKQ_0)*stride_K_b, KV_tmp, stride_K_b, DKQ, k_KQ_0, k_VKQ_sup);
    } else
    if constexpr (q4_0_KV) {
        flash_attn_tile_load_tile_q4_0r<warp_size, nwarps, nbatch_fa, nbatch_K, cpy_ne, oob_check, T_vec_dot, kv_ecs>
            ((const char *) K_h2 + int64_t(k_VKQ_0)*stride_K_b, KV_tmp, stride_K_b, DKQ, k_KQ_0, k_VKQ_sup);
    } else
    if constexpr (q8_KV) {
        // seg == DKQ is a precondition of the dispatch (see ggml_sycl_fattn_tile_q8r_usable).
        GGML_UNUSED(rows);
        flash_attn_tile_load_tile_q8r<warp_size, nwarps, nbatch_fa, nbatch_K, cpy_ne, oob_check>
            ((const char *) K_h2 + int64_t(k_VKQ_0)*stride_K_b, KV_tmp, stride_K_b, DKQ, k_KQ_0, k_VKQ_sup);
    } else if constexpr (use_rows) {
        flash_attn_tile_load_tile<warp_size, nwarps, nbatch_fa, nbatch_K, cpy_ne, oob_check, true>(
            K_h2 + k_KQ_0/2, KV_tmp, stride_K2, k_VKQ_sup, rows + k_VKQ_0);
    } else {
        GGML_UNUSED(rows);
        flash_attn_tile_load_tile<warp_size, nwarps, nbatch_fa, nbatch_K, cpy_ne, oob_check, false>(
            K_h2 + int64_t(k_VKQ_0)*stride_K2 + k_KQ_0/2, KV_tmp, stride_K2, k_VKQ_sup, nullptr);
    }
    sycl::group_barrier(item_ct1.get_group());

#ifdef SYCL_FAST_FP16
    static_assert((nbatch_K/2) % cpy_ne == 0, "bad nbatch_K");
#pragma unroll
    for (int k_KQ_1 = 0; k_KQ_1 < nbatch_K/2; k_KQ_1 += cpy_ne) {
        __dpct_align__(16) sycl::half2 K_k[nbatch_fa / (np * warp_size)][cpy_ne];
        __dpct_align__(16) sycl::half2 Q_k[cpw][cpy_ne];
#else
    static_assert(nbatch_K % cpy_ne == 0, "bad nbatch_K");
#pragma unroll
    for (int k_KQ_1 = 0; k_KQ_1 < nbatch_K; k_KQ_1 += cpy_ne) {
        __dpct_align__(16) float K_k[nbatch_fa/(np*warp_size)][cpy_ne];
        __dpct_align__(16) float Q_k[cpw][cpy_ne];
#endif // SYCL_FAST_FP16

#pragma unroll
        for (int i_KQ_0 = 0; i_KQ_0 < nbatch_fa; i_KQ_0 += np*warp_size) {
            const int i_KQ = i_KQ_0 + (item_ct1.get_local_id(1) % np) * warp_size + item_ct1.get_local_id(2);

#ifdef SYCL_FAST_FP16
            ggml_sycl_memcpy_1<cpy_nb>(&K_k[i_KQ_0/(np*warp_size)], &KV_tmp[i_KQ*(nbatch_K/2 + cpy_ne) + k_KQ_1]);
#else
            ggml_sycl_memcpy_1<cpy_nb>(&K_k[i_KQ_0/(np*warp_size)], &KV_tmp[i_KQ*(nbatch_K   + cpy_ne) + k_KQ_1]);
#endif // SYCL_FAST_FP16
        }
#pragma unroll
        for (int jc0 = 0; jc0 < cpw; ++jc0) {
            const int jc = jc0 + (item_ct1.get_local_id(1) / np) * cpw;

#ifdef SYCL_FAST_FP16
            ggml_sycl_memcpy_1<cpy_nb>(&Q_k[jc0], &Q_tmp[jc*(DKQ/2) + k_KQ_0/2 + k_KQ_1]);
#else
            ggml_sycl_memcpy_1<cpy_nb>(&Q_k[jc0], &Q_tmp[jc* DKQ    + k_KQ_0   + k_KQ_1]);
#endif // SYCL_FAST_FP16
        }

#pragma unroll
        for (int i_KQ_0 = 0; i_KQ_0 < nbatch_fa; i_KQ_0 += np*warp_size) {
#pragma unroll
            for (int jc0 = 0; jc0 < cpw; ++jc0) {
#pragma unroll
                for (int k = 0; k < cpy_ne; ++k) {
                    ggml_sycl_mad(KQ_acc[i_KQ_0/(np*warp_size)*cpw + jc0], K_k[i_KQ_0/(np*warp_size)][k], Q_k[jc0][k]);
                }
            }
        }
    }

    if (k_KQ_0 + nbatch_K < DKQ) {
        sycl::group_barrier(item_ct1.get_group());  // Sync not needed on last iteration.
    }
}

// Function that performs a single iteration of the main loop over up to nbatch_fa tokens.
template <int  warp_size,
          int  nwarps,
          int  ncols1,
          int  ncols2,
          int  DKQ,
          int  DV,
          int  nbatch_fa,
          int  nbatch_K,
          bool use_logit_softcap,
          bool oob_check,
          bool use_rows,
          bool bias_indexed,
          bool q8_KV,
          bool int_qk,
          bool q4_0_KV,
          bool q5_1_KV,
          int  kv_ecs,
          typename T_vec_dot,
          typename T_KQ,
          typename T_acc>
/*
The total declared local variable size in device function flash_attn_tile_iter exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
static __dpct_inline__ void flash_attn_tile_iter(T_vec_dot * const Q_tmp,
                                                 const sycl::half2 * const __restrict__ K_h2,
                                                 const sycl::half2 * const __restrict__ V_h2,
                                                 const char *  const Q_i8,
                                                 const float * const Q_d,
                                                 float *       const K_d,
                                                 const sycl::half * const __restrict__ mask,
                                                 const int         n_past,
                                                 const sycl::uint3 ne01,
                                                 const float       logit_softcap,
                                                 const float       slope,
                                                 T_KQ * const      KQ,
                                                 T_vec_dot * const KV_tmp,
                                                 const int         stride_K2,
                                                 const int         stride_V2,
                                                 const int         stride_K_b,
                                                 const int         stride_V_b,
                                                 const int         stride_mask,
                                                 float * const     KQ_max,
                                                 float * const     KQ_sum,
                                                 T_acc * const     VKQ,
                                                 const int         k_VKQ_0,
                                                 const int         k_VKQ_max,
                                                 const int         col_Q_0,
                                                 float *           KQ_max_new_shared,
                                                 const int32_t * const __restrict__ rows,
                                                 const fattn_bias_indexed bias) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    constexpr int cpy_nb   = ggml_sycl_get_max_cpy_bytes();
    constexpr int cpy_ne = cpy_nb / 4;

    constexpr int ncols = ncols1*ncols2;
    constexpr int cpw   = ncols > nwarps ? ncols/nwarps : 1; // Q columns per warp
    constexpr int np    = nwarps > ncols ? nwarps/ncols : 1; // number of parallel warps per Q column

    constexpr int DVp = (DV + 2*warp_size - 1) & ~(2*warp_size - 1); // DV padded to multiple of 2*warp_size.

#ifdef SYCL_FAST_FP16
    constexpr int KQ_cs = cpw < 2*cpy_ne ? cpw : 2*cpy_ne;
#else
    constexpr int KQ_cs = cpw < 1*cpy_ne ? cpw : 1*cpy_ne;
#endif // SYCL_FAST_FP16
    static_assert(cpw % KQ_cs == 0, "bad KQ_cs");
    const int k_VKQ_sup = k_VKQ_max - k_VKQ_0; // k supremum, only smaller k values have valid KV data

    float KQ_max_new[cpw];
#pragma unroll
    for (int jc0 = 0; jc0 < cpw; ++jc0) {
        KQ_max_new[jc0] = KQ_max[jc0];
    }

    float KQ_acc[nbatch_fa/(np*warp_size) * cpw] = {0.0f}; // Accumulators for KQ matrix multiplication.

    // KQ = K @ Q matrix multiplication:
    constexpr int nbatch_K_last = DKQ % nbatch_K;
#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < DKQ - nbatch_K_last; k_KQ_0 += nbatch_K) {
        flash_attn_tile_iter_KQ<warp_size, nwarps, ncols1, ncols2, DKQ, nbatch_fa, nbatch_K, use_logit_softcap, oob_check, use_rows, q8_KV, int_qk, q4_0_KV, q5_1_KV, kv_ecs>(
            Q_tmp, K_h2, KV_tmp, Q_i8, Q_d, K_d, stride_K2, stride_K_b, k_VKQ_0, k_VKQ_sup, k_KQ_0, KQ_acc, rows);
    }
    if (nbatch_K_last > 0) {
        constexpr int k_KQ_0 = DKQ - nbatch_K_last;
        flash_attn_tile_iter_KQ<warp_size, nwarps, ncols1, ncols2, DKQ, nbatch_fa, nbatch_K_last, use_logit_softcap, oob_check, use_rows, q8_KV, int_qk, q4_0_KV, q5_1_KV, kv_ecs>(
            Q_tmp, K_h2, KV_tmp, Q_i8, Q_d, K_d, stride_K2, stride_K_b, k_VKQ_0, k_VKQ_sup, k_KQ_0, KQ_acc, rows);
    }

    // Apply logit softcap + mask, update KQ_max:
#pragma unroll
    for (int jc0 = 0; jc0 < cpw; ++jc0) {
        const int j = fastmodulo(col_Q_0 + (jc0 + (item_ct1.get_local_id(1) / np) * cpw) / ncols2, ne01);

#pragma unroll
        for (int i_KQ_0 = 0; i_KQ_0 < nbatch_fa; i_KQ_0 += np*warp_size) {
            const int i_KQ = i_KQ_0 + (item_ct1.get_local_id(1) % np) * warp_size + item_ct1.get_local_id(2);

#if defined(SYCL_FAST_FP16) && !defined(GGML_SYCL_F16)
            // Without the v_dot2_f32_f16 instruction there is a higher risk of numerical overflow in the KQ calculation.
            // Therefore, scale down Q values and apply the inverse scale the FP32 KQ values afterwards again.
            KQ_acc[i_KQ_0/(np*warp_size)*cpw + jc0] *= 4.0f;
#endif // defined(SYCL_FAST_FP16) && !defined(GGML_SYCL_F16)

            if (use_logit_softcap) {
                KQ_acc[(i_KQ_0 / (np * warp_size)) * cpw + jc0] =
                    logit_softcap * sycl::tanh((float) KQ_acc[(i_KQ_0 / (np * warp_size)) * cpw + jc0]);
            }

            if (!oob_check || i_KQ < k_VKQ_sup) {
                if (n_past >= 0) {
                    // Implicit-causal sentinel: the key row is visible to the
                    // query column j iff row <= n_past + j, which is the causal
                    // boundary the materialized mask would have carried. The
                    // rows past it are masked out here instead of read.
                    const int k = k_VKQ_0 + i_KQ;
                    KQ_acc[(i_KQ_0 / (np * warp_size)) * cpw + jc0] +=
                        k <= n_past + j ? (bias_indexed ? slope * bias.add(0.0f, j, k) : 0.0f) : -INFINITY;
                } else if (bias_indexed || ncols2 > 1 || mask) {
                    const int k = k_VKQ_0 + i_KQ;
                    const float m = mask ? sycl::vec<sycl::half, 1>(mask[int64_t(j) * stride_mask + k])
                                               .convert<float, sycl::rounding_mode::automatic>()[0]
                                         : 0.0f;
                    KQ_acc[(i_KQ_0 / (np * warp_size)) * cpw + jc0] +=
                        slope * (bias_indexed ? bias.add(m, j, k) : m);
                }

                KQ_max_new[jc0] =
                    sycl::fmax((float) KQ_max_new[jc0],
                               (float) (KQ_acc[(i_KQ_0 / (np * warp_size)) * cpw + jc0] + FATTN_KQ_MAX_OFFSET));
            }
        }

        KQ_max_new[jc0] = warp_reduce_max<warp_size>(KQ_max_new[jc0]);
    }

    if constexpr (np == 1) {
        sycl::group_barrier(item_ct1.get_group());
    } else {
        static_assert(cpw == 1, "bad cpw");

        if (item_ct1.get_local_id(2) == 0) {
            KQ_max_new_shared[item_ct1.get_local_id(1)] = KQ_max_new[0];
        }
        sycl::group_barrier(item_ct1.get_group());
        KQ_max_new[0] = KQ_max_new_shared[(item_ct1.get_local_id(1) & ~(np - 1)) + item_ct1.get_local_id(2) % np];
        KQ_max_new[0] = warp_reduce_max<np>(KQ_max_new[0]);
    }

    // Calculate KQ softmax, write to shared KQ buffer, re-scale VKQ accumulators:
#pragma unroll
    for (int jc0 = 0; jc0 < cpw; jc0 += KQ_cs) {
#ifdef SYCL_FAST_FP16
        __dpct_align__(16) sycl::half tmp[nbatch_fa / (np * warp_size)][KQ_cs];
#else
        __dpct_align__(16) float tmp[nbatch_fa/(np*warp_size)][KQ_cs];
#endif // SYCL_FAST_FP16

#pragma unroll
        for (int jc1 = 0; jc1 < KQ_cs; ++jc1) {
            const int jc = jc0 + jc1;

            const float KQ_max_scale = sycl::native::exp((float) (KQ_max[jc] - KQ_max_new[jc]));
            KQ_max[jc] = KQ_max_new[jc];

            float KQ_sum_add = 0.0f;
#pragma unroll
            for (int i0 = 0; i0 < nbatch_fa; i0 += np*warp_size) {
                const float val =
                    !oob_check || i0 + (item_ct1.get_local_id(1) % np) * warp_size + item_ct1.get_local_id(2) <
                                      static_cast<uint32_t>(k_VKQ_sup) ?
                        sycl::native::exp((float) (KQ_acc[(i0 / (np * warp_size)) * cpw + jc] - KQ_max[jc])) :
                        0.0f;
                KQ_sum_add += val;
                tmp[i0/(np*warp_size)][jc1] = val;
            }
            KQ_sum[jc] = KQ_sum[jc]*KQ_max_scale + KQ_sum_add;

#ifdef SYCL_FAST_FP16
            const sycl::half2 KQ_max_scale_h2 = sycl::half2(KQ_max_scale, KQ_max_scale);
#pragma unroll
            for (int i0 = 0; i0 < DVp/2; i0 += warp_size) {
                VKQ[jc*((DVp/2)/warp_size) + i0/warp_size].x() *= KQ_max_scale_h2.x();
                VKQ[jc*((DVp/2)/warp_size) + i0/warp_size].y() *= KQ_max_scale_h2.y();
            }
#else
#pragma unroll
            for (int i0 = 0; i0 < DVp/2; i0 += warp_size) {
                VKQ[jc*((DVp/2)/warp_size) + i0/warp_size].x() *= KQ_max_scale;
                VKQ[jc*((DVp/2)/warp_size) + i0/warp_size].y() *= KQ_max_scale;
            }
#endif // SYCL_FAST_FP16
        }

#pragma unroll
        for (int i0 = 0; i0 < nbatch_fa; i0 += np*warp_size) {
            const int i = i0 + (item_ct1.get_local_id(1) % np) * warp_size + item_ct1.get_local_id(2);

            ggml_sycl_memcpy_1<sizeof(tmp[0])>(
                KQ + (jc0 / KQ_cs + (item_ct1.get_local_id(1) / np) * (cpw / KQ_cs)) * (nbatch_fa * KQ_cs) + i * KQ_cs,
                tmp[i0 / (np * warp_size)]);
        }
    }

    // VKQ = V @ KQ matrix multiplication:
    static_assert(DV <= DKQ, "bad DV");
    static_assert(DV % nbatch_K == 0 || (nbatch_K % 3 == 0 && DV % (nbatch_K*2/3) == 0), "bad nbatch_K");
    constexpr int nbatch_V = (DV % nbatch_K == 0 ? nbatch_K : nbatch_K*2/3) * nbatch_fa / DV; // Number of V columns that fit in SRAM for K.
    static_assert(nbatch_fa % nbatch_V == 0, "bad nbatch_V");
    static_assert(nbatch_V % np == 0, "bad nbatch_V");
#pragma unroll
    for (int k0 = 0; k0 < nbatch_fa; k0 += nbatch_V) {
        if constexpr (q4_0_KV) {
            flash_attn_tile_load_tile_q4_0r<warp_size, nwarps, nbatch_V, DV, 0, oob_check, T_vec_dot, kv_ecs>
                ((const char *) V_h2 + int64_t(k_VKQ_0 + k0)*stride_V_b, KV_tmp, stride_V_b, DV, 0,
                 k_VKQ_sup - k0);
        } else
        if constexpr (q8_KV) {
            flash_attn_tile_load_tile_q8r<warp_size, nwarps, nbatch_V, DV, 0, oob_check>
                ((const char *) V_h2 + int64_t(k_VKQ_0 + k0)*stride_V_b, KV_tmp, stride_V_b, DV, 0,
                 k_VKQ_sup - k0);
        } else if constexpr (use_rows) {
            flash_attn_tile_load_tile<warp_size, nwarps, nbatch_V, DV, 0, oob_check, true>(
                V_h2, KV_tmp, stride_V2, k_VKQ_sup - k0, rows + k_VKQ_0 + k0);
        } else {
            flash_attn_tile_load_tile<warp_size, nwarps, nbatch_V, DV, 0, oob_check, false>(
                V_h2 + int64_t(k_VKQ_0 + k0)*stride_V2, KV_tmp, stride_V2, k_VKQ_sup - k0, nullptr);
        }
        sycl::group_barrier(item_ct1.get_group());

#ifdef SYCL_FAST_FP16
#pragma unroll
        for (int k1 = 0; k1 < nbatch_V; k1 += np) {
            __dpct_align__(16) sycl::half2 V_k[(DVp / 2) / warp_size];
            __dpct_align__(16) sycl::half2 KQ_k[cpw];

            constexpr int cpy_ne_D = cpy_ne/2 < (DVp/2)/warp_size ? cpy_ne/2 : (DVp/2)/warp_size;
#pragma unroll
            for (int i0 = 0; i0 < DVp/2; i0 += warp_size*cpy_ne_D) {
                ggml_sycl_memcpy_1<cpy_ne_D * 4>(&V_k[i0 / warp_size],
                                                 &KV_tmp[(k1 + item_ct1.get_local_id(1) % np) * (DV / 2) + i0 +
                                                         item_ct1.get_local_id(2) * cpy_ne_D]);
            }
#pragma unroll
            for (int jc_VKQ_0 = 0; jc_VKQ_0 < cpw; jc_VKQ_0 += KQ_cs) {
                const int jc_KQ = jc_VKQ_0 / KQ_cs + (item_ct1.get_local_id(1) / np) * (cpw / KQ_cs);

                __dpct_align__(16) sycl::half tmp[KQ_cs];
                ggml_sycl_memcpy_1<KQ_cs * sizeof(sycl::half)>(
                    &tmp, KQ + jc_KQ * (nbatch_fa * KQ_cs) + (k0 + k1 + item_ct1.get_local_id(1) % np) * KQ_cs);
#pragma unroll
                for (int jc_VKQ_1 = 0; jc_VKQ_1 < KQ_cs; ++jc_VKQ_1) {
                    KQ_k[jc_VKQ_0 + jc_VKQ_1] = sycl::half2(tmp[jc_VKQ_1]);
                }
            }

#pragma unroll
            for (int i0 = 0; i0 < DVp/2; i0 += warp_size) {
#pragma unroll
                for (int jc_VKQ_0 = 0; jc_VKQ_0 < cpw; ++jc_VKQ_0) {
                    VKQ[jc_VKQ_0*((DVp/2)/warp_size) + i0/warp_size].x() +=
                        V_k[i0/warp_size].x()*KQ_k[jc_VKQ_0].x();
                    VKQ[jc_VKQ_0*((DVp/2)/warp_size) + i0/warp_size].y() +=
                        V_k[i0/warp_size].y()*KQ_k[jc_VKQ_0].y();
                }
            }
        }
#else
#pragma unroll
        for (int k1 = 0; k1 < nbatch_V; k1 += np) {
            __dpct_align__(16) sycl::float2 V_k[(DVp/2)/warp_size];
            __dpct_align__(16) float  KQ_k[cpw];

            constexpr int cpy_ne_D = cpy_ne < DVp/warp_size ? cpy_ne : DVp/warp_size;
#pragma unroll
            for (int i0 = 0; i0 < DVp; i0 += warp_size*cpy_ne_D) {
                ggml_sycl_memcpy_1<cpy_ne_D*4>(&V_k[i0/(2*warp_size)], &KV_tmp[(k1 + item_ct1.get_local_id(1) % np)*DV + i0 + item_ct1.get_local_id(2)*cpy_ne_D]);
            }
#pragma unroll
            for (int jc_VKQ_0 = 0; jc_VKQ_0 < cpw; jc_VKQ_0 += KQ_cs) {
                const int jc_KQ = jc_VKQ_0/KQ_cs + (item_ct1.get_local_id(1) / np)*(cpw/KQ_cs);

                ggml_sycl_memcpy_1<KQ_cs*sizeof(float)>(
                    &KQ_k[jc_VKQ_0], KQ + jc_KQ*(nbatch_fa*KQ_cs) + (k0 + k1 + item_ct1.get_local_id(1) % np)*KQ_cs);
            }

#pragma unroll
            for (int i0 = 0; i0 < DVp/2; i0 += warp_size) {
#pragma unroll
                for (int jc_VKQ_0 = 0; jc_VKQ_0 < cpw; ++jc_VKQ_0) {
                    VKQ[jc_VKQ_0*((DVp/2)/warp_size) + i0/warp_size].x() += V_k[i0/warp_size].x()*KQ_k[jc_VKQ_0];
                    VKQ[jc_VKQ_0*((DVp/2)/warp_size) + i0/warp_size].y() += V_k[i0/warp_size].y()*KQ_k[jc_VKQ_0];
                }
            }
        }
#endif // SYCL_FAST_FP16
        sycl::group_barrier(item_ct1.get_group());
    }
}

// use_kv_rows: K/V rows are read through KV_rows (src[5]); a separate variant so that the kernels without it are unchanged
template <int DKQ, int DV, int ncols1, int ncols2, bool use_logit_softcap, int warp_size, bool use_kv_rows, bool bias_indexed = false,
          bool q8_KV = false, bool int_qk = false,
          bool q4_0_KV = false, bool q5_1_KV = false,
          int kv_ecs = 32>  // D == head size; kv_ecs: see flash_attn_tile_load_tile_q4_0r
/*
The total declared local variable size in device function flash_attn_tile exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
static void flash_attn_tile(const char *  Q,
                            const char *  K,
                            const char *  V,
                            const char *  mask,
                            const char *  sinks,
                            const int *  KV_max,
                            const int32_t * KV_rows,
                            float *  dst,
                            sycl::float2 *  dst_meta,
                            const float          scale,
                            const float          max_bias,
                            const float          m0,
                            const float          m1,
                            const uint32_t       n_head_log2,
                            const float          logit_softcap,
                            const int32_t        ne00,
                            const sycl::uint3    ne01,
                            const int32_t        ne02,
                            const int32_t        ne03,
                            const int32_t        nb01,
                            const int32_t        nb02,
                            const int32_t        nb03,
                            const int32_t        ne10,
                            const int32_t        ne11,
                            const int32_t        ne12,
                            const int32_t        ne13,
                            const int32_t        nb11,
                            const int32_t        nb12,
                            const int64_t        nb13,
                            const int32_t        nb21,
                            const int32_t        nb22,
                            const int64_t        nb23,
                            const int32_t        ne31,
                            const int32_t        ne32,
                            const int32_t        ne33,
                            const int32_t        nb31,
                            const int32_t        nb32,
                            const int64_t        nb33,
                            const fattn_bias_indexed bias,
                            const int32_t        n_past) {
    GGML_UNUSED(bias);
#ifdef SYCL_FLASH_ATTN
    // Skip unused kernel variants for faster compilation:
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    if ((use_logit_softcap && !(DV == 128 || DV == 256))) {
        GGML_UNUSED_VARS(Q, K, V, mask, sinks, KV_max, KV_rows, dst, dst_meta, scale,
            max_bias, m0, m1, n_head_log2, logit_softcap,
            ne00, ne01, ne02, ne03,
                  nb01, nb02, nb03,
            ne10, ne11, ne12, ne13,
                  nb11, nb12, nb13,
                  nb21, nb22, nb23,
                  ne31, ne32, ne33,
                  nb31, nb32, nb33, n_past);
        return;
    }

    static_assert(ggml_sycl_fattn_tile_get_config(DKQ, DV, ncols1*ncols2) != 0, "kernel config not defined");

    constexpr int ncols     = ncols1*ncols2;

    constexpr int nwarps    = ggml_sycl_fattn_tile_get_nthreads (DKQ, DV, ncols1*ncols2) / warp_size;
    constexpr int nbatch_fa = ggml_sycl_fattn_tile_get_nbatch_fa(DKQ, DV, ncols1*ncols2);
    constexpr int nbatch_K  = ggml_sycl_fattn_tile_get_nbatch_K (DKQ, DV, ncols1*ncols2);

    // In this kernel Q, K, V are matrices while i, j, k are matrix indices.

    const int col_Q_0 = item_ct1.get_group(2) * ncols1;  // Index of the first Q column for this SYCL block to work on.

    const int           sequence  = item_ct1.get_group(0) / (ne02 / ncols2);
    const int           head0     = item_ct1.get_group(0) * ncols2 - sequence * ne02;  // == item_ct1.get_group(0) % (ne02/ncols2)
    const fattn_bias_indexed head_bias = bias_indexed ? bias.for_head(int64_t(sequence) * int64_t(ne01.z()), head0) : bias;
    const int gqa_ratio = ne02 / ne12; // With grouped query attention there are > 1 Q matrices per K, V matrix.
    const float * Q_f  = (const float *) (Q + nb03*sequence + nb02* head0);
    const sycl::half2 * K_h2      = (const sycl::half2 *) (K + nb13 * sequence + nb12 * (head0 / gqa_ratio));
    const sycl::half2 * V_h2 =
        (const sycl::half2 *) (V + nb23 * sequence + nb22 * (head0 / gqa_ratio));  // K and V have same shape

    const sycl::half * maskh = mask ? (const sycl::half *) (mask + nb33 * (sequence % ne33)) : nullptr;

    const int stride_K2   = nb11 / sizeof(sycl::half2);
    const int stride_V2   = nb21 / sizeof(sycl::half2);
    // With q8_KV the prepass is skipped, so nb11/nb21 are still the quantized row
    // strides (seg + seg/16 bytes) and the tile loader walks the cache in bytes.
    const int stride_K_b  = nb11;
    const int stride_V_b  = nb21;
    const int stride_mask = nb31 / sizeof(sycl::half);

    const float slope = ncols2 == 1 ? get_alibi_slope(max_bias, head0, n_head_log2, m0, m1) : 1.0f;

    constexpr int cpy_nb = ggml_sycl_get_max_cpy_bytes();
    constexpr int cpy_ne = cpy_nb / 4;

    constexpr int cpw = ncols > nwarps ? ncols/nwarps : 1; // Q columns per warp.
    constexpr int np  = nwarps > ncols ? nwarps/ncols : 1; // Number of parallel warps per Q column.

    static_assert(cpw == 1 || np == 1, "bad cpw / np");
    static_assert(nbatch_fa % (np*warp_size) == 0, "nbatch_fa % (np*warp_size) != 0");

    constexpr int DKQp = (DKQ + 2*warp_size - 1) & ~(2*warp_size - 1); // DKQ padded to multiple of 2*warp_size.
    constexpr int DVp  = (DV  + 2*warp_size - 1) & ~(2*warp_size - 1); // DV  padded to multiple of 2*warp_size.

    // Q_tmp == SRAM buffer to hold Q data for the entire lifetime of the kernel.
    // KV_tmp == SRAM buffer to hold fragments of K/V data while iterating over ne11.
    //     KV_tmp is padded to avoid memory conflicts for K (cpy_ne) and OOB accesses for V (DVp-DV).
    // KQ == SRAM buffer to hold KQ fragments between KQ and VKQ matrix multiplications.
    // VKQ == Accumulators in registers for the final VKQ result.


    // Integer-QK^T needs three extra regions: the quantized Q (int8 + per-32-block
    // f32 scales, both living for the whole kernel) and the K tile's block scales
    // (per KQ chunk). The int8 K tile itself reuses KV_tmp's bytes: nbatch_fa *
    // (nbatch_K + 4) <= nbatch_fa * (nbatch_K + 2*cpy_nb) in either arm.
    constexpr size_t lsm_int = (q8_KV && int_qk) ?
        (size_t) ncols * DKQ + sizeof(float) * (ncols * (DKQ/32) + nbatch_fa * (nbatch_K/32)) : 0;

#ifdef SYCL_FAST_FP16
    constexpr size_t lsm_size1 = ncols * DKQ/2 ;
    constexpr size_t lsm_size2 = nbatch_fa * (nbatch_K/2 + cpy_ne) + DVp-DV ;
    constexpr size_t lsm_size3 = ncols * nbatch_fa;
    constexpr size_t lsm_size4 = nwarps;

    constexpr size_t local_share_mem_size = lsm_size1 * sizeof(sycl::half2) +
                                            lsm_size2 * sizeof(sycl::half2) +
                                            lsm_size3 * sizeof(sycl::half) +
                                            lsm_size4 * sizeof(float) + lsm_int;

    syclex::work_group_static<char[local_share_mem_size]> lsm;

    sycl::half2 *Q_tmp = (sycl::half2 *)&lsm;
    sycl::half2 *KV_tmp = (sycl::half2*)(Q_tmp +lsm_size1);
    sycl::half *KQ = (sycl::half *)(KV_tmp+lsm_size2);
    float *KQ_max_new_shared = (float *)(KQ+lsm_size3);

    __dpct_align__(16) sycl::half2 VKQ[cpw * ((DVp / 2) / warp_size)] = {
        { 0.0f, 0.0f }
    };
#else
    constexpr size_t lsm_size1 = ncols * DKQ ;
    constexpr size_t lsm_size2 = nbatch_fa * (nbatch_K + cpy_ne) + DVp-DV;
    constexpr size_t lsm_size3 = ncols * nbatch_fa;
    constexpr size_t lsm_size4 = nwarps;

    constexpr size_t local_share_mem_size = (lsm_size1 + lsm_size2 +lsm_size3 + lsm_size4) * sizeof(float) + lsm_int;

    syclex::work_group_static<char[local_share_mem_size]> lsm;

    float *Q_tmp = (float *)&lsm;
    float *KV_tmp = Q_tmp +lsm_size1;
    float *KQ = KV_tmp+lsm_size2;
    float *KQ_max_new_shared = KQ+lsm_size3;

    __dpct_align__(16) sycl::float2 VKQ[cpw * ((DVp/2)/warp_size)] = {{0.0f, 0.0f}};


#endif // SYCL_FAST_FP16

    char  * Q_i8 = nullptr;
    float * Q_d  = nullptr;
    float * K_d  = nullptr;
    if constexpr (q8_KV && int_qk) {
        Q_d  = (float *) (KQ_max_new_shared + lsm_size4);
        K_d  = Q_d + ncols * (DKQ/32);
        Q_i8 = (char *) (K_d + nbatch_fa * (nbatch_K/32));
    }

    float KQ_max[cpw] = {};

#pragma unroll
    for (int j0 = 0; j0 < ncols; j0 += nwarps) {
        KQ_max[j0/nwarps] = -FLT_MAX/2.0f;
    }
    float KQ_sum[cpw] = {0.0f};

    // Load Q data, convert to FP16 if fast:
#pragma unroll
    for (int jc0 = 0; jc0 < cpw; ++jc0) {
        const int jc = jc0 + (item_ct1.get_local_id(1) / np) * cpw;

        const int j = jc / ncols2;
        const int c = jc % ncols2;

        constexpr int cpy_ne_D = cpy_ne < DKQp/warp_size ? cpy_ne : DKQp/warp_size;

#pragma unroll
        for (int i0 = 0; i0 < DKQp; i0 += np*warp_size*cpy_ne_D) {
            if (i0 + np * warp_size * cpy_ne_D <= DKQ ||
                i0 + (item_ct1.get_local_id(1) % np) * (warp_size * cpy_ne_D) + item_ct1.get_local_id(2) * cpy_ne_D <
                    DKQ) {
                __dpct_align__(16) float tmp_f[cpy_ne_D] = { 0.0f };
                ggml_sycl_memcpy_1<sizeof(tmp_f)>(
                    tmp_f, &Q_f[c * (nb02 / sizeof(float)) + fastmodulo(col_Q_0 + j, ne01) * (nb01 / sizeof(float)) +
                                i0 + (item_ct1.get_local_id(1) % np) * (warp_size * cpy_ne_D) +
                                item_ct1.get_local_id(2) * cpy_ne_D]);

#pragma unroll
                for (int i1 = 0; i1 < cpy_ne_D; ++i1) {
                    tmp_f[i1] *= scale;
                }

#ifdef SYCL_FAST_FP16
                __dpct_align__(16) sycl::half2 tmp_h2[cpy_ne_D / 2];
#pragma unroll
                for (int i1 = 0; i1 < cpy_ne_D; i1 += 2) {
                    tmp_h2[i1/2] = make_half2(tmp_f[i1 + 0], tmp_f[i1 + 1]);
#if defined(SYCL_FAST_FP16) && !defined(GGML_SYCL_F16)
                    // Without the v_dot2_f32_f16 instruction there is a higher risk of numerical overflow in the KQ calculation.
                    // Therefore, scale down Q values and apply the inverse scale the FP32 KQ values afterwards again.
                    tmp_h2[i1 / 2] *= sycl::half2(0.25f, 0.25f);
#endif // defined(SYCL_FAST_FP16) && !defined(GGML_SYCL_F16)
                }
                ggml_sycl_memcpy_1<sizeof(tmp_h2)>(
                    &Q_tmp[jc * (DKQ / 2) + i0 / 2 + (item_ct1.get_local_id(1) % np) * (warp_size * cpy_ne_D / 2) +
                           item_ct1.get_local_id(2) * (cpy_ne_D / 2)],
                    tmp_h2);
#else
                ggml_sycl_memcpy_1<sizeof(tmp_f)>(
                    &Q_tmp[jc* DKQ    + i0   + (item_ct1.get_local_id(1) % np)*(warp_size*cpy_ne_D)   + item_ct1.get_local_id(2)* cpy_ne_D],
                    tmp_f);
#endif // SYCL_FAST_FP16
            }
        }
    }

    sycl::group_barrier(item_ct1.get_group());

    // Integer-QK^T: quantize the (tiny, kernel-lifetime) Q tile once, q8_1-style --
    // per-32-block absmax scale, values rounded like the q8_1 producer does. The
    // source is Q_tmp AFTER every pre-scale (softmax scale and, on the
    // !GGML_SYCL_F16 arm, the 0.25 overflow guard), so dq measures whatever the
    // half2 path would have carried and the shared epilogue fixups stay exact.
    if constexpr (q8_KV && int_qk) {
        const int tid = item_ct1.get_local_id(1) * warp_size + item_ct1.get_local_id(2);
        constexpr int nqblk = ncols * (DKQ/32);
        for (int cb = tid; cb < nqblk; cb += nwarps*warp_size) {
            const int jc = cb / (DKQ/32);
            const int b  = cb % (DKQ/32);
            float v[32];
#ifdef SYCL_FAST_FP16
#pragma unroll
            for (int t = 0; t < 16; ++t) {
                const sycl::half2 h = Q_tmp[jc*(DKQ/2) + b*16 + t];
                v[2*t + 0] = (float) h.x();
                v[2*t + 1] = (float) h.y();
            }
#else
#pragma unroll
            for (int t = 0; t < 32; ++t) {
                v[t] = Q_tmp[jc*DKQ + b*32 + t];
            }
#endif // SYCL_FAST_FP16
            float amax = 0.0f;
#pragma unroll
            for (int t = 0; t < 32; ++t) {
                amax = sycl::fmax(amax, sycl::fabs(v[t]));
            }
            const float d  = amax / 127.0f;
            const float id = d > 0.0f ? 1.0f/d : 0.0f;
#pragma unroll
            for (int t = 0; t < 32; ++t) {
                Q_i8[jc*DKQ + b*32 + t] = (char) (int) sycl::round(v[t] * id);
            }
            Q_d[cb] = d;
        }
        item_ct1.barrier(sycl::access::fence_space::local_space);
    }

    // Main loop over KV cache:
    const int32_t * rows = use_kv_rows ? KV_rows + int64_t(sequence) * ne11 : nullptr;
    const int k_VKQ_max = KV_max ? KV_max[sequence * item_ct1.get_group_range(2) + item_ct1.get_group(2)] : ne11;
    if (ncols2 == 1) {
        // Branch with out-of-bounds checks.
        int k_VKQ_0 = item_ct1.get_group(1) * nbatch_fa;
        while (k_VKQ_0 < k_VKQ_max - nbatch_fa) {
            constexpr bool oob_check = false;
            flash_attn_tile_iter<warp_size, nwarps, ncols1, ncols2, DKQ, DV, nbatch_fa, nbatch_K, use_logit_softcap,
                                 oob_check, use_kv_rows, bias_indexed, q8_KV, int_qk, q4_0_KV, q5_1_KV, kv_ecs>(Q_tmp, K_h2, V_h2, Q_i8, Q_d, K_d, maskh, n_past, ne01, logit_softcap, slope, KQ, KV_tmp, stride_K2,
                                            stride_V2, stride_K_b, stride_V_b, stride_mask, KQ_max, KQ_sum, VKQ, k_VKQ_0, k_VKQ_max, col_Q_0,
                                            KQ_max_new_shared, rows, head_bias);
            k_VKQ_0 += item_ct1.get_group_range(1) * nbatch_fa;
        }
        if (k_VKQ_0 < k_VKQ_max) {
            constexpr bool oob_check = true;
            flash_attn_tile_iter<warp_size, nwarps, ncols1, ncols2, DKQ, DV, nbatch_fa, nbatch_K, use_logit_softcap,
                                 oob_check, use_kv_rows, bias_indexed, q8_KV, int_qk, q4_0_KV, q5_1_KV, kv_ecs>(Q_tmp, K_h2, V_h2, Q_i8, Q_d, K_d, maskh, n_past, ne01, logit_softcap, slope, KQ, KV_tmp, stride_K2,
                                            stride_V2, stride_K_b, stride_V_b, stride_mask, KQ_max, KQ_sum, VKQ, k_VKQ_0, k_VKQ_max, col_Q_0,
                                            KQ_max_new_shared, rows, head_bias);
        }
    } else {
        // Branch without out-of-bounds checks for full chunks; the trailing partial
        // chunk (n_kv not a multiple of nbatch_fa) takes the checked iteration, so
        // the GQA-optimized variants no longer require K->ne[1] % FATTN_KQ_STRIDE == 0.
        int k_VKQ_0 = item_ct1.get_group(1) * nbatch_fa;
        while (k_VKQ_0 < k_VKQ_max - nbatch_fa) {
            constexpr bool oob_check = false;
            flash_attn_tile_iter<warp_size, nwarps, ncols1, ncols2, DKQ, DV, nbatch_fa, nbatch_K, use_logit_softcap,
                                 oob_check, use_kv_rows, bias_indexed, q8_KV, int_qk, q4_0_KV, q5_1_KV, kv_ecs>(Q_tmp, K_h2, V_h2, Q_i8, Q_d, K_d, maskh, n_past, ne01, logit_softcap, slope, KQ, KV_tmp, stride_K2,
                                            stride_V2, stride_K_b, stride_V_b, stride_mask, KQ_max, KQ_sum, VKQ, k_VKQ_0, k_VKQ_max, col_Q_0,
                                            KQ_max_new_shared, rows, head_bias);
            k_VKQ_0 += item_ct1.get_group_range(1) * nbatch_fa;
        }
        if (k_VKQ_0 < k_VKQ_max) {
            constexpr bool oob_check = true;
            flash_attn_tile_iter<warp_size, nwarps, ncols1, ncols2, DKQ, DV, nbatch_fa, nbatch_K, use_logit_softcap,
                                 oob_check, use_kv_rows, bias_indexed, q8_KV, int_qk, q4_0_KV, q5_1_KV, kv_ecs>(Q_tmp, K_h2, V_h2, Q_i8, Q_d, K_d, maskh, n_past, ne01, logit_softcap, slope, KQ, KV_tmp, stride_K2,
                                            stride_V2, stride_K_b, stride_V_b, stride_mask, KQ_max, KQ_sum, VKQ, k_VKQ_0, k_VKQ_max, col_Q_0,
                                            KQ_max_new_shared, rows, head_bias);
        }
    }

#pragma unroll
    for (int jc0 = 0; jc0 < cpw; ++jc0) {
        KQ_sum[jc0] = warp_reduce_sum<warp_size>(KQ_sum[jc0]);
    }

    if constexpr (np > 1) {
        static_assert(cpw == 1, "bad cpw");
        static_assert(nbatch_fa*nbatch_K >= nwarps*DVp, "KV_tmp too small");

#ifdef SYCL_FAST_FP16
        sycl::half2 * VKQ_combine = (sycl::half2 *) KV_tmp;
#else
        float * VKQ_combine    = (float *) KV_tmp;
#endif // SYCL_FAST_FP16

        float * KQ_sum_combine = (float *) Q_tmp;

        if (item_ct1.get_local_id(1) % np != 0) {

#ifdef SYCL_FAST_FP16
            constexpr int cpy_ne_D = cpy_ne < (DVp/2)/warp_size ? cpy_ne : (DVp/2)/warp_size;
#pragma unroll
            for (int i0 = 0; i0 < DVp/2; i0 += warp_size*cpy_ne_D) {
                ggml_sycl_memcpy_1<cpy_ne_D * 4>(
                    &VKQ_combine[item_ct1.get_local_id(1) * (DVp / 2) + i0 + item_ct1.get_local_id(2) * cpy_ne_D],
                    &VKQ[i0 / warp_size]);
            }
#else

            constexpr int cpy_ne_D = cpy_ne < DVp/warp_size ? cpy_ne : DVp/warp_size;

#pragma unroll
            for (int i0 = 0; i0 < DVp; i0 += warp_size*cpy_ne_D) {
                ggml_sycl_memcpy_1<cpy_ne_D*4>(
                    &VKQ_combine[item_ct1.get_local_id(1)*DVp + i0 + item_ct1.get_local_id(2)*cpy_ne_D], ((const float *) VKQ) + i0/warp_size);
            }
#endif // SYCL_FAST_FP16

            if (item_ct1.get_local_id(2) == 0) {
                KQ_sum_combine[item_ct1.get_local_id(1)] = KQ_sum[0];
            }
            return;
        }

        sycl::group_barrier(item_ct1.get_group());

#pragma unroll
        for (int ip = 1; ip < np; ++ip) {
#ifdef SYCL_FAST_FP16
            constexpr int cpy_ne_D = cpy_ne < (DVp/2)/warp_size ? cpy_ne : (DVp/2)/warp_size;
#pragma unroll
            for (int i0 = 0; i0 < DVp/2; i0 += warp_size*cpy_ne_D) {
                __dpct_align__(16) sycl::half2 tmp[cpy_ne_D];
                ggml_sycl_memcpy_1<cpy_ne_D * 4>(tmp, &VKQ_combine[(item_ct1.get_local_id(1) + ip) * (DVp / 2) + i0 +
                                                                   item_ct1.get_local_id(2) * cpy_ne_D]);
#pragma unroll
                for (int i1 = 0; i1 < cpy_ne_D; ++i1) {
                    VKQ[i0/warp_size + i1] += tmp[i1];
                }
            }
#else
            constexpr int cpy_ne_D = cpy_ne < DVp/warp_size ? cpy_ne : DVp/warp_size;
#pragma unroll
            for (int i0 = 0; i0 < DVp; i0 += warp_size*cpy_ne_D) {
                __dpct_align__(16) float tmp[cpy_ne_D];
                ggml_sycl_memcpy_1<cpy_ne_D*4>(tmp, &VKQ_combine[(item_ct1.get_local_id(1) + ip)*DVp + i0 + item_ct1.get_local_id(2)*cpy_ne_D]);
#pragma unroll
                for (int i1 = 0; i1 < cpy_ne_D; ++i1) {
                    ((float *)VKQ)[i0/warp_size + i1] += tmp[i1];
                }
            }
#endif // SYCL_FAST_FP16

            KQ_sum[0] += KQ_sum_combine[item_ct1.get_local_id(1) + ip];
        }
    }

    // Attention sink: adjust KQ max and sum only for the first of all parallel blocks:
    if (sinks && item_ct1.get_group(1) == 0) {
#pragma unroll
        for (int jc0 = 0; jc0 < cpw; ++jc0) {
            const int   jc   = jc0 + (item_ct1.get_local_id(1) / np) * cpw;
            const float sink = ((const float *) sinks)[head0 + jc % ncols2];

            float       KQ_max_new_j = sycl::fmax((float) KQ_max[jc0], sink);
            const float KQ_max_scale = sycl::native::exp((float) (KQ_max[jc0] - KQ_max_new_j));
            KQ_max[jc0] = KQ_max_new_j;

            const float val = sycl::native::exp((float) (sink - KQ_max[jc0]));
            KQ_sum[jc0] = KQ_sum[jc0]*KQ_max_scale + val;

#ifdef SYCL_FAST_FP16
            const sycl::half2 KQ_max_scale_h2 = sycl::half2(KQ_max_scale, KQ_max_scale);
#pragma unroll
            for (int i0 = 0; i0 < DVp/2; i0 += warp_size) {
                VKQ[jc0*((DVp/2)/warp_size) + i0/warp_size] *= KQ_max_scale_h2;
            }
#else
#pragma unroll
            for (int i0 = 0; i0 < DVp/2; i0 += warp_size) {
                VKQ[jc0*((DVp/2)/warp_size) + i0/warp_size].x() *= KQ_max_scale;
                VKQ[jc0*((DVp/2)/warp_size) + i0/warp_size].y() *= KQ_max_scale;
            }
#endif // SYCL_FAST_FP16
        }
    }

    // Write back results:
#pragma unroll
    for (int jc0 = 0; jc0 < cpw; ++jc0) {
        const int jc = jc0 + (item_ct1.get_local_id(1) / np) * cpw;

        const int j = jc / ncols2;
        const int c = jc % ncols2;

        if (ncols1 > 1 && col_Q_0 + j >= int(ne01.z())) {
            return;
        }

        const float scale = item_ct1.get_group_range(1) == 1 ? (KQ_sum[jc0] == 0.0f ? 0.0f : 1.0f / KQ_sum[jc0]) : 1.0f;

        const int j_dst_unrolled =
            ((sequence * int(ne01.z()) + col_Q_0 + j) * ne02 + head0 + c) * item_ct1.get_group_range(1) +
            item_ct1.get_group(1);

#ifdef SYCL_FAST_FP16
        constexpr int cpy_ne_D = cpy_ne/2 < (DVp/2)/warp_size ? cpy_ne/2 : (DVp/2)/warp_size;
#pragma unroll
        for (int i0 = 0; i0 < DVp/2; i0 += warp_size*cpy_ne_D) {
            __dpct_align__(16) sycl::float2 tmp[cpy_ne_D];
#pragma unroll
            for (int i1 = 0; i1 < cpy_ne_D; ++i1) {
                tmp[i1] = VKQ[jc0 * ((DVp / 2) / warp_size) + i0 / warp_size + i1]
                              .template convert<float, sycl::rounding_mode::automatic>();
                tmp[i1].x() *= scale;
                tmp[i1].y() *= scale;
            }
            if (i0 + warp_size * cpy_ne_D <= DV / 2 || i0 + item_ct1.get_local_id(2) * cpy_ne_D < DV / 2) {
                ggml_sycl_memcpy_1<sizeof(tmp)>(
                    &dst[j_dst_unrolled * DV + 2 * i0 + item_ct1.get_local_id(2) * (2 * cpy_ne_D)], tmp);
            }
        }
#else
        constexpr int cpy_ne_D = cpy_ne < DVp/warp_size ? cpy_ne : DVp/warp_size;
#pragma unroll
        for (int i0 = 0; i0 < DVp; i0 += warp_size*cpy_ne_D) {
            if (i0 + warp_size*cpy_ne_D <= DV || i0 + item_ct1.get_local_id(2)*cpy_ne_D < DV) {
#pragma unroll
                for (int i1 = 0; i1 < cpy_ne_D/2; ++i1) {
                    VKQ[jc0*((DVp/2)/warp_size) + i0/(2*warp_size) + i1].x() *= scale;
                    VKQ[jc0*((DVp/2)/warp_size) + i0/(2*warp_size) + i1].y() *= scale;
                }
                ggml_sycl_memcpy_1<cpy_ne_D*4>(
                    &dst[j_dst_unrolled*DV + i0 + item_ct1.get_local_id(2)*cpy_ne_D],
                    &VKQ[jc0*((DVp/2)/warp_size) + i0/(2*warp_size)]);
            }
        }
#endif // SYCL_FAST_FP16

        if (item_ct1.get_group_range(1) != 1 && item_ct1.get_local_id(2) == 0) {
            dst_meta[j_dst_unrolled] = make_float2(KQ_max[jc0], KQ_sum[jc0]);
        }
    }
#else
    GGML_UNUSED_VARS(Q, K, V, mask, sinks, KV_max, KV_rows, dst, dst_meta, scale,
        max_bias, m0, m1, n_head_log2, logit_softcap,
        ne00, ne01, ne02, ne03,
              nb01, nb02, nb03,
        ne10, ne11, ne12, ne13,
              nb11, nb12, nb13,
              nb21, nb22, nb23,
              ne31, ne32, ne33,
              nb31, nb32, nb33, n_past);
#endif // SYCL_FLASH_ATTN
}

// A reordered-q8_0 KV cache can feed the tile kernel directly through
// flash_attn_tile_load_tile_q8r, which makes launch_fattn's whole-cache f16 prepass
// unnecessary: need_f16_K/V go false and the kernel walks the quantized cache itself.
// The layout precondition is one segment per row (seg == head size), exactly the
// condition the VEC path already tests in ggml_sycl_get_best_fattn_kernel.
static bool ggml_sycl_fattn_tile_q8r_usable(const ggml_tensor * dst, const int DKQ, const int DV) {
    static const int enabled = ggml_sycl_get_env("GGML_SYCL_FA_TILE_Q8R", 1);
    // the loader walks cells in order; a K/V row list (src[5]) goes to the f16 prepass, whose loader follows it
    if (!enabled || dst->src[5]) {
        return false;
    }
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    return K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q8_0 &&
           K->ne[0] == DKQ && V->ne[0] == DV &&
           ggml_sycl_kv_reorder_seg(K) == K->ne[0] &&
           ggml_sycl_kv_reorder_seg(V) == V->ne[0] &&
           // the tile loader reads 16 quants at a time, so rows must be 16-byte aligned
           K->nb[1] % 16 == 0 && V->nb[1] % 16 == 0;
}

// The deployed target pair is q5_1 K over q4_0 V, so this gate accepts a MIXED
// pair rather than requiring both tensors to be one type. That is the whole
// reason the first direct-tile arm never fired: it required both q4_0, and no
// deployed configuration is both q4_0. Each side is decided independently, which is
// safe because launch_fattn's need_f16_K and need_f16_V are separate arguments
// and TQ-3 established that BOTH must go false for the staging pass to vanish.
static bool ggml_sycl_fattn_tile_mixed_r_usable(const ggml_tensor * dst, const int DKQ, const int DV) {
    // No flag of its own. The single switch is GGML_SYCL_KV_REORDER_Q5_1, and it lives in
    // ggml_sycl_kv_reorder_try_register: with it unset nothing is registered as reordered,
    // so kv_reorder_seg() is 0 below and this predicate fails. Writer and reader are
    // therefore coupled through the registration itself and cannot be enabled apart.
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    // ONLY the two pairs this patch adds. q8_0/q8_0 is deliberately NOT handled here:
    // it belongs to the q8r arm, which is live production and which this patch
    // must not perturb. Taking it here would also silently flip its int_qk arm off.
    const bool newpair = (K->type == GGML_TYPE_Q5_1 && V->type == GGML_TYPE_Q4_0) ||
                         (K->type == GGML_TYPE_Q4_0 && V->type == GGML_TYPE_Q4_0);
    // as in the q8r arm, a K/V row list goes to the f16 prepass
    return newpair && !dst->src[5] &&
           K->ne[0] == DKQ && V->ne[0] == DV &&
           ggml_sycl_kv_reorder_seg(K) == K->ne[0] &&
           ggml_sycl_kv_reorder_seg(V) == V->ne[0] &&
           K->nb[1] % 16 == 0 && V->nb[1] % 16 == 0;
}

// Every tile launch goes through here so the two arms cannot drift. The q8r arm is
// instantiated only for the 256/256 head size it was measured on, in the same spirit
// as the ncols2 == 6 tile below: widening it instantiates the kernel twice for every
// head size, so it wants the same A/B first.
template <int DKQ, int DV, int ncols1, int ncols2, bool use_logit_softcap, int warp_size, bool use_kv_rows>
static void launch_fattn_tile_one(ggml_backend_sycl_context & ctx, ggml_tensor * dst, const int nwarps,
                                  const size_t nbytes_shared, const int nbatch_fa) {
    if constexpr (DKQ == 256 && DV == 256 && !use_kv_rows) {
        if (ggml_sycl_fattn_tile_mixed_r_usable(dst, DKQ, DV)) {
            // Flags are the flash_attn_tile params (q8_KV, int_qk, q4_0_KV, q5_1_KV)
            // and they must be LITERALS: a non-type template argument has to be a
            // constant expression, so a runtime `const bool` is ill-formed.
            //
            // Per side, not one flag for both. q5_1_KV drives the K loader and
            // q4_0_KV drives the V loader, which is why the deployed pair needs
            // both true at once: K=q5_1 read by the q5_1 reader, V=q4_0 read by the
            // q4_0 reader. A single flag would put the q5_1 reader on a q4_0 V.
            const ggml_tensor * K = dst->src[1];
            if (K->type == GGML_TYPE_Q5_1) {
                // 16-element chunks: at 32 (one scale block) the n_q=5 tile leaves 352 of
                // its 480 work-items idle at the dequant barrier.
                launch_fattn<DV, ncols1, ncols2,
                    flash_attn_tile<DKQ, DV, ncols1, ncols2, use_logit_softcap, warp_size,
                                    /*use_kv_rows=*/false, /*bias_indexed=*/false, /*q8_KV=*/false, /*int_qk=*/false,
                                    /*q4_0_KV=*/true, /*q5_1_KV=*/true, /*kv_ecs=*/16>, warp_size>
                    (ctx, dst, nwarps, nbytes_shared, nbatch_fa, false, false, false);
            } else {
                launch_fattn<DV, ncols1, ncols2,
                    flash_attn_tile<DKQ, DV, ncols1, ncols2, use_logit_softcap, warp_size,
                                    false, false, false, false, true, false>, warp_size>
                    (ctx, dst, nwarps, nbytes_shared, nbatch_fa, false, false, false);
            }
            return;
        }
        if (ggml_sycl_fattn_tile_q8r_usable(dst, DKQ, DV)) {
            // GGML_SYCL_FA_INT_QK=0 restores the q8_0 -> half2 convert path for a
            // same-binary A/B; default is the integer QK^T arm.
            static const int int_qk = ggml_sycl_get_env("GGML_SYCL_FA_INT_QK", 1);
            if (int_qk) {
                launch_fattn<DV, ncols1, ncols2,
                    flash_attn_tile<DKQ, DV, ncols1, ncols2, use_logit_softcap, warp_size, false, false, true, true>, warp_size>
                    (ctx, dst, nwarps, nbytes_shared, nbatch_fa, false, false, false);
            } else {
                launch_fattn<DV, ncols1, ncols2,
                    flash_attn_tile<DKQ, DV, ncols1, ncols2, use_logit_softcap, warp_size, false, false, true, false>, warp_size>
                    (ctx, dst, nwarps, nbytes_shared, nbatch_fa, false, false, false);
            }
            return;
        }
    }
    launch_fattn<DV, ncols1, ncols2,
        flash_attn_tile<DKQ, DV, ncols1, ncols2, use_logit_softcap, warp_size, use_kv_rows>, warp_size>
        (ctx, dst, nwarps, nbytes_shared, nbatch_fa, true, true, false);
}

template <int DKQ, int DV, int ncols2, bool use_logit_softcap, bool use_kv_rows, bool bias_indexed = false>
static void launch_fattn_tile_switch_ncols1(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];

    const int id        = ggml_sycl_get_device();
    const int cc        = ggml_sycl_info().devices[id].cc;
    const int warp_size = WARP_32_SIZE; //can't support WARP_16_SIZE

    constexpr size_t nbytes_shared = 0;

    if constexpr (bias_indexed) {
        static_assert(ncols2 == 1, "bias_indexed requires ncols2 == 1");
        const auto launch = [&](auto cols) {
            constexpr int cols_per_block = decltype(cols)::value;
            const int nwarps    = ggml_sycl_fattn_tile_get_nthreads (DKQ, DV, cols_per_block, cc) / warp_size;
            const int nbatch_fa = ggml_sycl_fattn_tile_get_nbatch_fa(DKQ, DV, cols_per_block, cc);
            launch_fattn<DV, cols_per_block, 1,
                flash_attn_tile<DKQ, DV, cols_per_block, 1, use_logit_softcap, warp_size, use_kv_rows, true>, warp_size>
                (ctx, dst, nwarps, nbytes_shared, nbatch_fa, true, true, false);
        };
        if constexpr (DV < 512) {
            if (Q->ne[1] > 4) {
                launch(std::integral_constant<int, 8>{});
                return;
            }
        }
        if (Q->ne[1] > 2) {
            launch(std::integral_constant<int, 4>{});
        } else {
            launch(std::integral_constant<int, 2>{});
        }
        return;
    }

    // ncols2 == 6 is handled up front and deliberately narrowly. The generic chain below
    // derives ncols1 as cols_per_block/ncols2 for cols_per_block in {32,16,8,4,2}, which
    // for ncols2 == 6 asks for ncols totals of 30 and 12 -- and 30 has no kernel config,
    // so merely instantiating that branch is a compile error. Only ncols1 1 and 2 are
    // ever useful here anyway: this path exists for decode and short speculative
    // batches, and ncols1 * 6 covers Q->ne[1] up to 12.
    if constexpr (ncols2 == 6) {
        // A tile re-reads the whole KV cache, so a decode step costs the NUMBER OF TILES,
        // not the number of queries. ncols1 == 4 puts an MTP verify of 5 tokens into two
        // tiles -- the second a quarter full -- and production sits one query past that
        // cliff. 30 = 5 queries x 6 heads is the exact fit and, at 480 threads, keeps
        // cpw == 2 so per-thread register pressure matches the 24-wide tile.
        // GGML_SYCL_FA_TILE_WIDE selects the width to try: 0 off, 30, or 48.
        static const int tile_wide = ggml_sycl_get_env("GGML_SYCL_FA_TILE_WIDE", 30);
        if (tile_wide == 30 && Q->ne[1] > 4 && Q->ne[1] <= 5) {
            constexpr int cols_per_block = 30;
            const int nwarps    = ggml_sycl_fattn_tile_get_nthreads (DKQ, DV, cols_per_block, cc) / warp_size;
            const int nbatch_fa = ggml_sycl_fattn_tile_get_nbatch_fa(DKQ, DV, cols_per_block, cc);
            launch_fattn_tile_one<DKQ, DV, cols_per_block/ncols2, ncols2, use_logit_softcap, warp_size, use_kv_rows>
                (ctx, dst, nwarps, nbytes_shared, nbatch_fa);
            return;
        }
        if (tile_wide == 48 && Q->ne[1] > 4 && Q->ne[1] <= 8) {
            constexpr int cols_per_block = 48;
            const int nwarps    = ggml_sycl_fattn_tile_get_nthreads (DKQ, DV, cols_per_block, cc) / warp_size;
            const int nbatch_fa = ggml_sycl_fattn_tile_get_nbatch_fa(DKQ, DV, cols_per_block, cc);
            launch_fattn_tile_one<DKQ, DV, cols_per_block/ncols2, ncols2, use_logit_softcap, warp_size, use_kv_rows>
                (ctx, dst, nwarps, nbytes_shared, nbatch_fa);
            return;
        }
        if (Q->ne[1] > 2) {
            // 4 queries x 6 heads in one tile. Speculative decode verifies
            // spec-draft-n-max + 1 tokens at once (4 in production), and with
            // ncols1 = 2 that needs two tiles, each re-reading the whole cache.
            constexpr int cols_per_block = 24;
            const int nwarps    = ggml_sycl_fattn_tile_get_nthreads (DKQ, DV, cols_per_block, cc) / warp_size;
            const int nbatch_fa = ggml_sycl_fattn_tile_get_nbatch_fa(DKQ, DV, cols_per_block, cc);
            launch_fattn_tile_one<DKQ, DV, cols_per_block/ncols2, ncols2, use_logit_softcap, warp_size, use_kv_rows>
                (ctx, dst, nwarps, nbytes_shared, nbatch_fa);
            return;
        }
        if (Q->ne[1] > 1) {
            constexpr int cols_per_block = 12;
            const int nwarps    = ggml_sycl_fattn_tile_get_nthreads (DKQ, DV, cols_per_block, cc) / warp_size;
            const int nbatch_fa = ggml_sycl_fattn_tile_get_nbatch_fa(DKQ, DV, cols_per_block, cc);
            launch_fattn_tile_one<DKQ, DV, cols_per_block/ncols2, ncols2, use_logit_softcap, warp_size, use_kv_rows>
                (ctx, dst, nwarps, nbytes_shared, nbatch_fa);
            return;
        }
        {
            constexpr int cols_per_block = 6;
            const int nwarps    = ggml_sycl_fattn_tile_get_nthreads (DKQ, DV, cols_per_block, cc) / warp_size;
            const int nbatch_fa = ggml_sycl_fattn_tile_get_nbatch_fa(DKQ, DV, cols_per_block, cc);
            launch_fattn_tile_one<DKQ, DV, cols_per_block/ncols2, ncols2, use_logit_softcap, warp_size, use_kv_rows>
                (ctx, dst, nwarps, nbytes_shared, nbatch_fa);
            return;
        }
    }

    if (DV < 512 && Q->ne[1] < 32) {
        // ncols2 == 6 returns above; exclude it here because 32/6 == 5 would instantiate
        // an ncols total of 30, which has no kernel config (a compile error even though
        // the branch is unreachable at runtime). 16/6 and 8/6 give totals of 12 and 6,
        // both of which are defined.
        if constexpr (ncols2 <= 32 && ncols2 != 6) {
            if (Q->ne[1] > 16/ncols2) {
                constexpr int cols_per_block = 32;
                const int nwarps    = ggml_sycl_fattn_tile_get_nthreads (DKQ, DV, cols_per_block, cc) / warp_size;
                const int nbatch_fa = ggml_sycl_fattn_tile_get_nbatch_fa(DKQ, DV, cols_per_block, cc);
                launch_fattn_tile_one<DKQ, DV, cols_per_block/ncols2, ncols2, use_logit_softcap, warp_size, use_kv_rows>
                    (ctx, dst, nwarps, nbytes_shared, nbatch_fa);
                return;
            }
        }
        if constexpr (ncols2 <= 16) {
            if (Q->ne[1] > 8/ncols2) {
                constexpr int cols_per_block = 16;
                const int nwarps    = ggml_sycl_fattn_tile_get_nthreads (DKQ, DV, cols_per_block, cc) / warp_size;
                const int nbatch_fa = ggml_sycl_fattn_tile_get_nbatch_fa(DKQ, DV, cols_per_block, cc);
                launch_fattn_tile_one<DKQ, DV, cols_per_block/ncols2, ncols2, use_logit_softcap, warp_size, use_kv_rows>
                    (ctx, dst, nwarps, nbytes_shared, nbatch_fa);
                return;
            }
        }
        if constexpr (ncols2 <= 8) {
            if (Q->ne[1] > 4/ncols2) {
                constexpr int cols_per_block = 8;
                const int nwarps    = ggml_sycl_fattn_tile_get_nthreads (DKQ, DV, cols_per_block, cc) / warp_size;
                const int nbatch_fa = ggml_sycl_fattn_tile_get_nbatch_fa(DKQ, DV, cols_per_block, cc);
                launch_fattn_tile_one<DKQ, DV, cols_per_block/ncols2, ncols2, use_logit_softcap, warp_size, use_kv_rows>
                    (ctx, dst, nwarps, nbytes_shared, nbatch_fa);
                return;
            }
        }
    }

    if constexpr (ncols2 <= 4) {
        if (Q->ne[1] > 2/ncols2) {
            constexpr int cols_per_block = 4;
            const int nwarps    = ggml_sycl_fattn_tile_get_nthreads (DKQ, DV, cols_per_block, cc) / warp_size;
            const int nbatch_fa = ggml_sycl_fattn_tile_get_nbatch_fa(DKQ, DV, cols_per_block, cc);
            launch_fattn_tile_one<DKQ, DV, cols_per_block/ncols2, ncols2, use_logit_softcap, warp_size, use_kv_rows>
                (ctx, dst, nwarps, nbytes_shared, nbatch_fa);
            return;
        }
    }

    if constexpr (ncols2 <= 2) {
        constexpr int cols_per_block = 2;
        const int nwarps    = ggml_sycl_fattn_tile_get_nthreads (DKQ, DV, cols_per_block, cc) / warp_size;
        const int nbatch_fa = ggml_sycl_fattn_tile_get_nbatch_fa(DKQ, DV, cols_per_block, cc);
        launch_fattn_tile_one<DKQ, DV, cols_per_block/ncols2, ncols2, use_logit_softcap, warp_size, use_kv_rows>
            (ctx, dst, nwarps, nbytes_shared, nbatch_fa);
        return;
    }

    {
        constexpr int cols_per_block = ncols2*2;
        const int nwarps    = ggml_sycl_fattn_tile_get_nthreads (DKQ, DV, cols_per_block, cc) / warp_size;
        const int nbatch_fa = ggml_sycl_fattn_tile_get_nbatch_fa(DKQ, DV, cols_per_block, cc);
        launch_fattn_tile_one<DKQ, DV, cols_per_block/ncols2, ncols2, use_logit_softcap, warp_size, use_kv_rows>
            (ctx, dst, nwarps, nbytes_shared, nbatch_fa);
        return;
    }

    GGML_ABORT("fatal error");
}

template <int DKQ, int DV, bool use_logit_softcap, bool use_kv_rows>
static void launch_fattn_tile_switch_ncols2(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * KQV  = dst;
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * mask = dst->src[3];

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
    const int gqa_ratio = Q->ne[2] / K->ne[2];

    // On NVIDIA (Pascal and older) the GQA optimizations seem to be detrimental in some cases.
    // However, for DKQ == 576, DV == 512 only the kernel variant with GQA optimizations is implemented.
    //const bool nvidia = GGML_SYCL_CC_IS_NVIDIA(ggml_sycl_info().devices[ggml_sycl_get_device()].cc);
    const int gqa_limit = gqa_ratio <= 4 && DV <= 256 ? 16 : INT_MAX;
    // n_kv need not be a multiple of FATTN_KQ_STRIDE: the kernel handles the trailing
    // partial chunk with the out-of-bounds checked iteration.
    const bool use_gqa_opt = mask && max_bias == 0.0f && Q->ne[1] <= gqa_limit;
    GGML_SYCL_FA_TILE_DEBUG("[FA-TILE] DKQ=%d DV=%d gqa=%d q=%lld n_kv=%lld gqa_opt=%d\n",
                            DKQ, DV, gqa_ratio, (long long) Q->ne[1], (long long) (use_kv_rows ? dst->src[5]->ne[0] : K->ne[1]), (int) use_gqa_opt);

    if constexpr (!use_kv_rows && DKQ == DV && ((DV == 64 && !use_logit_softcap) || DV == 128)) {
        if (ggml_flash_attn_ext_bias_is_indexed(dst)) {
            launch_fattn_tile_switch_ncols1<DKQ, DV, 1, use_logit_softcap, false, true>(ctx, dst);
            return;
        }
    }
    GGML_ASSERT(!ggml_flash_attn_ext_bias_is_indexed(dst));

    if constexpr (DV == 512) {
        if (use_gqa_opt && gqa_ratio % 16 == 0) {
            launch_fattn_tile_switch_ncols1<DKQ, DV, 16, use_logit_softcap, use_kv_rows>(ctx, dst);
            return;
        }
        if (use_gqa_opt && gqa_ratio % 8 == 0) {
            launch_fattn_tile_switch_ncols1<DKQ, DV, 8, use_logit_softcap, use_kv_rows>(ctx, dst);
            return;
        }
        if (use_gqa_opt && gqa_ratio % 4 == 0) {
            launch_fattn_tile_switch_ncols1<DKQ, DV, 4, use_logit_softcap, use_kv_rows>(ctx, dst);
            return;
        }
        // ncols2=2 and ncols2=1 fallbacks only for cases where ncols=2 config exists (DKQ == DV).
        // For DKQ == 576, DV == 512 only GQA-optimized variants are implemented.
        if constexpr (DKQ == DV) {
            if (use_gqa_opt && gqa_ratio % 2 == 0) {
                launch_fattn_tile_switch_ncols1<DKQ, DV, 2, use_logit_softcap, use_kv_rows>(ctx, dst);
                return;
            }
            launch_fattn_tile_switch_ncols1<DKQ, DV, 1, use_logit_softcap, use_kv_rows>(ctx, dst);
            return;
        }
    }

    if constexpr (DV <= 256) {
        if (use_gqa_opt && gqa_ratio % 8 == 0) {
            launch_fattn_tile_switch_ncols1<DKQ, DV, 8, use_logit_softcap, use_kv_rows>(ctx, dst);
            return;
        }
        // gqa_ratio is not always a power of two. This model is 24 heads / 4 KV heads =
        // 6, which falls past %8 and %4 to %2, so each KV head is split across
        // ceil(6/2) = 3 tiles and every one of them streams that head's entire cache.
        // Packing all 6 query heads into one tile reads it once instead of three times.
        // Scoped to the 256/256 head size this was measured on -- widening it means
        // instantiating ncols2=6 for every head size and re-running the same A/B.
        if constexpr (DKQ == 256 && DV == 256) {
            if (use_gqa_opt && gqa_ratio % 6 == 0) {
                launch_fattn_tile_switch_ncols1<DKQ, DV, 6, use_logit_softcap, use_kv_rows>(ctx, dst);
                return;
            }
        }


        if (use_gqa_opt && gqa_ratio % 4 == 0) {
            launch_fattn_tile_switch_ncols1<DKQ, DV, 4, use_logit_softcap, use_kv_rows>(ctx, dst);
            return;
        }

        if (use_gqa_opt && gqa_ratio % 2 == 0) {
            launch_fattn_tile_switch_ncols1<DKQ, DV, 2, use_logit_softcap, use_kv_rows>(ctx, dst);
            return;
        }

        launch_fattn_tile_switch_ncols1<DKQ, DV, 1, use_logit_softcap, use_kv_rows>(ctx, dst);
        return;
    }
    GGML_ABORT("fatal error");
}

template <int DKQ, int DV>
void ggml_sycl_flash_attn_ext_tile_case(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * KQV = dst;

    float logit_softcap;
    memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));

    const bool use_kv_rows = dst->src[5] != nullptr;

    if (logit_softcap == 0.0f) {
        constexpr bool use_logit_softcap = false;
        if (use_kv_rows) {
            launch_fattn_tile_switch_ncols2<DKQ, DV, use_logit_softcap, true>(ctx, dst);
        } else {
            launch_fattn_tile_switch_ncols2<DKQ, DV, use_logit_softcap, false>(ctx, dst);
        }
    } else {
        constexpr bool use_logit_softcap = true;
        if (use_kv_rows) {
            launch_fattn_tile_switch_ncols2<DKQ, DV, use_logit_softcap, true>(ctx, dst);
        } else {
            launch_fattn_tile_switch_ncols2<DKQ, DV, use_logit_softcap, false>(ctx, dst);
        }
    }
}

void ggml_sycl_flash_attn_ext_tile(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

#define DECL_FATTN_TILE_CASE(DKQ, DV)                             \
    template void ggml_sycl_flash_attn_ext_tile_case              \
    <DKQ, DV>(ggml_backend_sycl_context & ctx, ggml_tensor * dst) \

extern DECL_FATTN_TILE_CASE( 40,  40);
extern DECL_FATTN_TILE_CASE( 64,  64);
extern DECL_FATTN_TILE_CASE( 72,  72);
extern DECL_FATTN_TILE_CASE( 80,  80);
extern DECL_FATTN_TILE_CASE( 96,  96);
extern DECL_FATTN_TILE_CASE(112, 112);
extern DECL_FATTN_TILE_CASE(128, 128);
extern DECL_FATTN_TILE_CASE(256, 256);
extern DECL_FATTN_TILE_CASE(512, 512);
extern DECL_FATTN_TILE_CASE(576, 512);

