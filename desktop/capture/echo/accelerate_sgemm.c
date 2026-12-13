// GGML's optional matrix hook for the bundled F32 LocalVQE graph on Apple Silicon.
#include <Accelerate/Accelerate.h>
#include "ggml-cpu-impl.h"
#include "llamafile/sgemm.h"

bool llamafile_sgemm(const struct ggml_compute_params *params, int64_t m, int64_t n,
                     int64_t k, const void *x, int64_t xs, const void *y, int64_t ys,
                     void *dst, int64_t ds, int xt, int yt, int dt) {
    // Each worker enters this hook. Only submit the full matrix once.
    if (params->nth != 1 || params->use_ref ||
        xt != GGML_TYPE_F32 || yt != GGML_TYPE_F32 || dt != GGML_TYPE_F32) {
        return false;
    }
    // GGML stores consecutive length-k vectors of X and Y, with strides in floats.
    cblas_sgemm(CblasColMajor, CblasTrans, CblasNoTrans,
                m, n, k, 1.f, x, xs, y, ys, 0.f, dst, ds);
    return true;
}
