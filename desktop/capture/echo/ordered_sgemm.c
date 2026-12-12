// GGML's optional matrix hook, restricted to the LocalVQE CPU backend.
#include "ggml-cpu-impl.h"
#include "llamafile/sgemm.h"
#include <immintrin.h>
#ifdef _MSC_VER
#include <windows.h>
#endif

int speakerdesk_has_avx2(void);
int speakerdesk_has_avx2(void) {
#ifdef _MSC_VER
    return IsProcessorFeaturePresent(PF_AVX2_INSTRUCTIONS_AVAILABLE) != 0;
#else
    return !!__builtin_cpu_supports("avx2");
#endif
}

// Each lane computes one output. Match the scalar F32 dot product exactly:
// multiply at float precision, add in double precision in the original order.
#ifdef _MSC_VER
__declspec(noinline)
#else
__attribute__((target("avx2,no-fma")))
#endif
static void ordered_sgemm(const struct ggml_compute_params *params, int64_t m, int64_t n,
                          int64_t k, const float *x, int64_t xs, const float *y,
                          int64_t ys, float *dst, int64_t ds) {
    const int64_t tiles = m / 4;
    const int64_t start = 4 * (tiles * params->ith / params->nth);
    const int64_t end = 4 * (tiles * (params->ith + 1) / params->nth);
    for (int64_t i = start; i < end; i += 4) {
        for (int64_t j = 0; j < n; j += 4) {
            __m256d sums[4] = {0};
            for (int64_t h = 0; h < k; h += 4) {
                __m128 rows[4];
                for (int a = 0; a < 4; ++a) rows[a] = _mm_loadu_ps(x + (i + a) * xs + h);
                _MM_TRANSPOSE4_PS(rows[0], rows[1], rows[2], rows[3]);
                for (int a = 0; a < 4; ++a) {
                    for (int b = 0; b < 4; ++b) {
                        __m128 v = _mm_broadcast_ss(y + (j + b) * ys + h + a);
                        sums[b] = _mm256_add_pd(sums[b], _mm256_cvtps_pd(_mm_mul_ps(rows[a], v)));
                    }
                }
            }
            for (int b = 0; b < 4; ++b)
                _mm_storeu_ps(dst + (j + b) * ds + i, _mm256_cvtpd_ps(sums[b]));
        }
    }
}

bool llamafile_sgemm(const struct ggml_compute_params *params, int64_t m, int64_t n,
                     int64_t k, const void *x, int64_t xs, const void *y, int64_t ys,
                     void *dst, int64_t ds, int xt, int yt, int dt) {
    if (xt != GGML_TYPE_F32 || yt != GGML_TYPE_F32 || dt != GGML_TYPE_F32 ||
        params->use_ref || m % 4 || n % 4 || k % 4 || !speakerdesk_has_avx2()) {
        return false; // Let GGML use its normal implementation.
    }
    ordered_sgemm(params, m, n, k, x, xs, y, ys, dst, ds);
    return true;
}
