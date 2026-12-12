// Verify LocalVQE's optional matrix callback against GGML's F32 scalar order.
// Odd strides expose row padding, and 7 tiles don't divide evenly into 2 workers.
#include "ggml-cpu-impl.h"
#include "llamafile/sgemm.h"
#include <assert.h>

enum { M = 28, N = 12, K = 256, XS = K + 1, YS = K + 3, DS = M + 5 };

static void randomize(float *data, int count) {
    for (int i = 0; i < count; ++i)
        data[i] = (float)rand() / (float)RAND_MAX - 0.5f;
}

int main(void) {
    float x[M * XS], y[N * YS], expected[N * DS], actual[N * DS];
    struct ggml_compute_params params = {.nth = 2};
    const int f = GGML_TYPE_F32;
    for (int trial = 0; trial < 16; ++trial) {
        randomize(x, M * XS);
        randomize(y, N * YS);
        randomize(actual, N * DS);
        memcpy(expected, actual, sizeof(actual));
        assert(!llamafile_sgemm(&params, M, N - 1, K, x, XS, y, YS, actual, DS, f, f, f));
        assert(!llamafile_sgemm(&params, M, N, K, x, XS, y, YS, actual, DS, GGML_TYPE_F16, f, f));
        assert(memcmp(expected, actual, sizeof(actual)) == 0);

        for (params.ith = 0; params.ith < params.nth; ++params.ith) {
            bool ran = llamafile_sgemm(&params, M, N, K, x, XS, y, YS, actual, DS, f, f, f);
            assert(ran == !!__builtin_cpu_supports("avx2"));
            if (!ran) continue;
            int start = 4 * ((M / 4) * params.ith / params.nth);
            int end = 4 * ((M / 4) * (params.ith + 1) / params.nth);
            for (int i = start; i < end; ++i) {
                for (int j = 0; j < N; ++j) {
                    double sum = 0;
                    for (int k = 0; k < K; ++k)
                        sum += (double)(x[i * XS + k] * y[j * YS + k]);
                    expected[j * DS + i] = (float)sum;
                }
            }
            assert(memcmp(expected, actual, sizeof(actual)) == 0);
        }
    }
}
