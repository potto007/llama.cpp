#include "internal-ops.cuh"

#define CUDA_SAXPY_BLOCK_SIZE 256

// dst = a*x + y
static __global__ void saxpy_f32(const float * x, const float * y, float * dst, const float a, const int64_t n) {
    const int64_t i = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    dst[i] = a*x[i] + y[i];
}

static bool ggml_cuda_internal_saxpy_supported(const ggml_tensor * op) {
    const ggml_tensor * x = op->src[0];
    const ggml_tensor * y = op->src[1];

    return x != nullptr && y != nullptr &&
        x->type == GGML_TYPE_F32 && y->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
        ggml_are_same_shape(x, op) && ggml_are_same_shape(y, op) &&
        ggml_is_contiguous(x) && ggml_is_contiguous(y) && ggml_is_contiguous(op);
}

static void ggml_cuda_internal_saxpy(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * y = dst->src[1];

    float a;
    memcpy(&a, &dst->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(a));

    const int64_t n          = ggml_nelements(dst);
    const int64_t num_blocks = (n + CUDA_SAXPY_BLOCK_SIZE - 1) / CUDA_SAXPY_BLOCK_SIZE;

    saxpy_f32<<<num_blocks, CUDA_SAXPY_BLOCK_SIZE, 0, ctx.stream()>>>(
        (const float *) x->data, (const float *) y->data, (float *) dst->data, a, n);
}

// DFlash2 dynamic grouped causal conv within each block_size tokens:
//   dst[c, t] = sum_{tap=0..min(K, t%B + 1)-1} (dynamic[g, tap, side, t] + base[c, tap, side]) * hidden[c, t - tap]
static __global__ void dflash2_conv_f32(
        const float * __restrict__ hidden,
        const float * __restrict__ dynamic,
        const float * __restrict__ base,
        float * __restrict__ dst,
        const int64_t H,
        const int64_t T,
        const int64_t K,
        const int64_t G,
        const int64_t B,
        const int64_t side) {
    const int64_t i = (int64_t) blockDim.x * blockIdx.x + threadIdx.x;
    const int64_t n = H * T;
    if (i >= n) {
        return;
    }

    const int64_t c        = i % H;
    const int64_t t        = i / H;
    const int64_t p        = t % B;
    const int64_t g        = c / G;
    const int64_t n_groups = H / G;
    const int64_t n_taps   = p + 1 < K ? p + 1 : K;

    const float * dyn_base = dynamic + (t * 2 + side) * K * n_groups + g;
    const float * w_base   = base + side * K * H + c;

    float sum = 0.0f;
    for (int64_t tap = 0; tap < n_taps; ++tap) {
        const float w = dyn_base[tap * n_groups] + w_base[tap * H];
        sum += w * hidden[(t - tap) * H + c];
    }
    dst[i] = sum;
}

static bool ggml_cuda_internal_dflash2_conv_supported(const ggml_tensor * op) {
    const ggml_tensor * hidden  = op->src[0];
    const ggml_tensor * dynamic = op->src[1];
    const ggml_tensor * base    = op->src[2];

    if (!hidden || !dynamic || !base) {
        return false;
    }
    if (hidden->type != GGML_TYPE_F32 || dynamic->type != GGML_TYPE_F32 ||
        base->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(hidden) || !ggml_is_contiguous(dynamic) ||
        !ggml_is_contiguous(base) || !ggml_is_contiguous(op)) {
        return false;
    }

    int32_t params[3];
    memcpy(params, &op->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(params));
    const int64_t side       = params[0];
    const int64_t group_size = params[1];
    const int64_t block_size = params[2];

    const int64_t H = hidden->ne[0];
    const int64_t T = hidden->ne[1];
    const int64_t K = base->ne[1];

    if (side < 0 || side >= 2 || group_size <= 0 || block_size <= 0 || K <= 0 ||
        H % group_size != 0 || T % block_size != 0) {
        return false;
    }
    const int64_t n_groups = H / group_size;
    return op->ne[0] == H && op->ne[1] == T && op->ne[2] == 1 && op->ne[3] == 1 &&
           dynamic->ne[0] == 2 * K * n_groups && dynamic->ne[1] == T &&
           base->ne[0] == H && base->ne[2] == 2;
}

static void ggml_cuda_internal_dflash2_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * hidden  = dst->src[0];
    const ggml_tensor * dynamic = dst->src[1];
    const ggml_tensor * base    = dst->src[2];

    int32_t params[3];
    memcpy(params, &dst->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(params));
    const int64_t side       = params[0];
    const int64_t group_size = params[1];
    const int64_t block_size = params[2];

    const int64_t H = hidden->ne[0];
    const int64_t T = hidden->ne[1];
    const int64_t K = base->ne[1];
    const int64_t n = H * T;
    const int64_t num_blocks = (n + CUDA_SAXPY_BLOCK_SIZE - 1) / CUDA_SAXPY_BLOCK_SIZE;

    dflash2_conv_f32<<<num_blocks, CUDA_SAXPY_BLOCK_SIZE, 0, ctx.stream()>>>(
        (const float *) hidden->data, (const float *) dynamic->data, (const float *) base->data,
        (float *) dst->data, H, T, K, group_size, block_size, side);
}

struct ggml_cuda_internal_op {
    const char * id;
    bool (*supported)(const ggml_tensor * op);
    void (*forward)(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
};

static const ggml_cuda_internal_op ggml_cuda_internal_ops[] = {
    { "ggml_internal_saxpy",        ggml_cuda_internal_saxpy_supported,        ggml_cuda_internal_saxpy        },
    { "ggml_internal_dflash2_conv", ggml_cuda_internal_dflash2_conv_supported, ggml_cuda_internal_dflash2_conv },
};

static const ggml_cuda_internal_op * ggml_cuda_internal_op_find(const ggml_tensor * op) {
    const char * id = ggml_internal_op_id(op);
    if (id == nullptr) {
        return nullptr;
    }
    for (const ggml_cuda_internal_op & iop : ggml_cuda_internal_ops) {
        if (strcmp(iop.id, id) == 0) {
            return &iop;
        }
    }
    return nullptr;
}

bool ggml_cuda_internal_op_supported(const ggml_tensor * op) {
    const ggml_cuda_internal_op * iop = ggml_cuda_internal_op_find(op);
    return iop != nullptr && iop->supported(op);
}

bool ggml_cuda_op_internal(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_cuda_internal_op * iop = ggml_cuda_internal_op_find(dst);
    if (iop == nullptr) {
        return false;
    }
    iop->forward(ctx, dst);
    return true;
}
