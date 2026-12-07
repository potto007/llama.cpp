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
        const float * hidden_ptr,
        const float * dynamic_ptr,
        const float * base_ptr,
        float * dst_ptr,
        const int64_t H,
        const int64_t T,
        const int64_t K,
        const int64_t G,
        const int64_t B,
        const int64_t side) {
    const float * GGML_CUDA_RESTRICT hidden = hidden_ptr;
    const float * GGML_CUDA_RESTRICT dynamic = dynamic_ptr;
    const float * GGML_CUDA_RESTRICT base = base_ptr;
    float * GGML_CUDA_RESTRICT dst = dst_ptr;
    ggml_cuda_pdl_lc();
    const int64_t i = (int64_t) blockDim.x * blockIdx.x + threadIdx.x;
    const int64_t n = H * T;
    if (i >= n) {
        return;
    }
    ggml_cuda_pdl_sync();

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

    ggml_cuda_kernel_launch(dflash2_conv_f32, {dim3(num_blocks), dim3(CUDA_SAXPY_BLOCK_SIZE), 0, ctx.stream()},
        (const float *) hidden->data, (const float *) dynamic->data, (const float *) base->data,
        (float *) dst->data, H, T, K, group_size, block_size, side);
}

#define DFLASH2_LATTICE_CHUNK 32

template <ggml_type type>
static __device__ __forceinline__ void dflash2_lattice_load_chunk(
        const char * row, const int chunk, const int rank, const float * scale, float * out) {
    if constexpr (type == GGML_TYPE_Q8_0) {
        static_assert(QK8_0 == DFLASH2_LATTICE_CHUNK, "a chunk is one Q8_0 block");
        const block_q8_0 * blk = (const block_q8_0 *) row + chunk;
        int8_t qs[QK8_0];
#pragma unroll
        for (int k = 0; k < QK8_0; ++k) {
            qs[k] = blk->qs[k];
        }
        const float d = __half2float(blk->d);
#pragma unroll
        for (int k = 0; k < QK8_0; ++k) {
            const int r = chunk * QK8_0 + k;
            out[r] = d * qs[k] * (scale ? scale[r] : 1.0f);
        }
    } else {
        const float * x = (const float *) row;
#pragma unroll
        for (int k = 0; k < DFLASH2_LATTICE_CHUNK; ++k) {
            const int r = chunk * DFLASH2_LATTICE_CHUNK + k;
            if (r < rank) {
                out[r] = x[r] * (scale ? scale[r] : 1.0f);
            }
        }
    }
}

template <ggml_type type_next, ggml_type type_prev>
static __global__ void dflash2_lattice_f32(
        const int32_t * cand,
        const float   * unary,
        const float   * gate,
        const int32_t * tokens,
        const char    * next,
        const char    * prev,
        float         * dst,
        const int64_t   next_nb1,
        const int64_t   prev_nb1,
        const int       top_k,
        const int       rank,
        const int       tokens_per_block,
        const int       n_embd,
        const float     softcap) {
    extern __shared__ float lattice_smem[];
    const int ld   = rank + 1;
    float   * succ = lattice_smem;
    float   * cond = lattice_smem + top_k * ld;

    const int p = blockIdx.x;
    const int b = blockIdx.y;
    float * out = dst + ((int64_t) b * gridDim.x + p) * n_embd;

    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    if (p == 0) {
        for (int c = threadIdx.x; c < n_embd; c += blockDim.x) {
            out[c] = 0.0f;
        }
        return;
    }

    const int64_t   t      = (int64_t) b * tokens_per_block + p;
    const int32_t * cand_p = cand + t * top_k;
    const float   * gate_p = gate + t * rank;
    const int       n_pred = p == 1 ? 1 : top_k;
    const int       chunks = (rank + DFLASH2_LATTICE_CHUNK - 1) / DFLASH2_LATTICE_CHUNK;

    // one table chunk per thread, so the scattered row reads are all in flight at once
    for (int w = threadIdx.x; w < (top_k + n_pred) * chunks; w += blockDim.x) {
        const int row   = w / chunks;
        const int chunk = w % chunks;
        if (row < top_k) {
            dflash2_lattice_load_chunk<type_next>(next + cand_p[row] * next_nb1, chunk, rank, nullptr, succ + row * ld);
        } else {
            const int     i  = row - top_k;
            const int32_t id = p == 1 ? tokens[(int64_t) b * tokens_per_block] : cand_p[i - top_k];
            dflash2_lattice_load_chunk<type_prev>(prev + id * prev_nb1, chunk, rank, gate_p, cond + i * ld);
        }
    }
    __syncthreads();

    const int n_used = top_k + top_k * top_k;
    for (int c = threadIdx.x; c < n_embd; c += blockDim.x) {
        float v = 0.0f;
        if (c < top_k) {
            v = (float) cand_p[c];
        } else if (c < n_used) {
            const int     idx = c - top_k;
            const int     j   = idx % top_k;
            const int     i   = n_pred == 1 ? 0 : idx / top_k;
            const float * sj  = succ + j * ld;
            const float * ci  = cond + i * ld;
            for (int r = 0; r < rank; ++r) {
                v += sj[r] * ci[r];
            }
            v += unary[t * top_k + j];
            if (softcap > 0.0f) {
                v = tanhf(v * (1.0f / softcap)) * softcap;
            }
        }
        out[c] = v;
    }
}

static size_t ggml_cuda_internal_dflash2_lattice_smem(const ggml_tensor * op) {
    const int64_t top_k = op->src[0]->ne[0];
    const int64_t rank  = op->src[2]->ne[0];
    return (size_t) 2 * top_k * (rank + 1) * sizeof(float);
}

static bool ggml_cuda_internal_dflash2_lattice_table_ok(const ggml_tensor * table, const int64_t rank) {
    return table != nullptr && table->ne[0] == rank && ggml_nrows(table) == table->ne[1] &&
        (table->type == GGML_TYPE_F32 || (table->type == GGML_TYPE_Q8_0 && rank % QK8_0 == 0));
}

static bool ggml_cuda_internal_dflash2_lattice_supported(const ggml_tensor * op) {
    const ggml_tensor * cand   = op->src[0];
    const ggml_tensor * unary  = op->src[1];
    const ggml_tensor * gate   = op->src[2];
    const ggml_tensor * tokens = op->src[3];
    if (!cand || !unary || !gate || !tokens) {
        return false;
    }
    if (cand->type != GGML_TYPE_I32 || unary->type != GGML_TYPE_F32 || gate->type != GGML_TYPE_F32 ||
        tokens->type != GGML_TYPE_I32 || op->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(cand) || !ggml_is_contiguous(unary) || !ggml_is_contiguous(gate) ||
        !ggml_is_contiguous(tokens) || !ggml_is_contiguous(op)) {
        return false;
    }
    const int64_t top_k = cand->ne[0];
    const int64_t rank  = gate->ne[0];
    return unary->ne[0] == top_k && op->ne[0] >= top_k + top_k * top_k &&
        ggml_cuda_internal_dflash2_lattice_table_ok(op->src[4], rank) &&
        ggml_cuda_internal_dflash2_lattice_table_ok(op->src[5], rank) &&
        ggml_cuda_internal_dflash2_lattice_smem(op) <= 48 * 1024;
}

template <ggml_type type_next, ggml_type type_prev>
static void ggml_cuda_internal_dflash2_lattice_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * next = dst->src[4];
    const ggml_tensor * prev = dst->src[5];

    const int32_t tokens_per_block = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const float   softcap          = ggml_get_op_params_f32(dst, GGML_INTERNAL_OP_PARAMS + 1);

    const dim3 grid((unsigned int) dst->ne[1], (unsigned int) dst->ne[2], 1);
    ggml_cuda_kernel_launch(dflash2_lattice_f32<type_next, type_prev>,
        {grid, dim3(256), ggml_cuda_internal_dflash2_lattice_smem(dst), ctx.stream()},
        (const int32_t *) dst->src[0]->data, (const float *) dst->src[1]->data, (const float *) dst->src[2]->data,
        (const int32_t *) dst->src[3]->data, (const char *) next->data, (const char *) prev->data, (float *) dst->data,
        (int64_t) next->nb[1], (int64_t) prev->nb[1], (int) dst->src[0]->ne[0], (int) dst->src[2]->ne[0],
        tokens_per_block, (int) dst->ne[0], softcap);
}

static void ggml_cuda_internal_dflash2_lattice(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const bool next_q8 = dst->src[4]->type == GGML_TYPE_Q8_0;
    const bool prev_q8 = dst->src[5]->type == GGML_TYPE_Q8_0;
    if (next_q8 && prev_q8) {
        ggml_cuda_internal_dflash2_lattice_launch<GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>(ctx, dst);
    } else if (next_q8) {
        ggml_cuda_internal_dflash2_lattice_launch<GGML_TYPE_Q8_0, GGML_TYPE_F32>(ctx, dst);
    } else if (prev_q8) {
        ggml_cuda_internal_dflash2_lattice_launch<GGML_TYPE_F32, GGML_TYPE_Q8_0>(ctx, dst);
    } else {
        ggml_cuda_internal_dflash2_lattice_launch<GGML_TYPE_F32, GGML_TYPE_F32>(ctx, dst);
    }
}

struct ggml_cuda_internal_op {
    const char * id;
    bool (*supported)(const ggml_tensor * op);
    void (*forward)(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
};

static const ggml_cuda_internal_op ggml_cuda_internal_ops[] = {
    { "ggml_internal_saxpy",        ggml_cuda_internal_saxpy_supported,        ggml_cuda_internal_saxpy        },
    { "ggml_internal_dflash2_conv", ggml_cuda_internal_dflash2_conv_supported, ggml_cuda_internal_dflash2_conv },
    { "ggml_internal_dflash2_lattice", ggml_cuda_internal_dflash2_lattice_supported, ggml_cuda_internal_dflash2_lattice },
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
