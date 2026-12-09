#include "internal-ops.cuh"
#include "quantize.cuh"
#include "unary.cuh"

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

static bool ggml_cuda_internal_tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (!a || !b || !a->data || !b->data) {
        return false;
    }
    const uintptr_t a_start = (uintptr_t) a->data;
    const uintptr_t a_end   = a_start + ggml_nbytes(a);
    const uintptr_t b_start = (uintptr_t) b->data;
    const uintptr_t b_end   = b_start + ggml_nbytes(b);
    return (b_start <= a_start && a_start < b_end) || (a_start <= b_start && b_start < a_end);
}

static bool ggml_cuda_internal_is_weight(const ggml_tensor * t) {
    return t != nullptr && t->op == GGML_OP_NONE && t->buffer != nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
}

#if !defined(GGML_USE_HIP)
static __device__ __forceinline__ void dflash2_store_mmq_few_q8_1(
        const float4 v, int4 * q8, const int q8_layout, const int u, const int iu, const int t, const int T) {
    const int ncg = (T + MMQ_FEW_NCOLS - 1) / MMQ_FEW_NCOLS;
    const int cg  = t / MMQ_FEW_NCOLS;
    const int col = t % MMQ_FEW_NCOLS;
    int4 * yg = q8 + (u * ncg + cg) * MMQ_FEW_Q8_1_INT4;
    if (q8_layout == GGML_CUDA_Q8_1_MMQ_FEW_DS4) {
        quantize_mmq_few_store<MMQ_Q8_1_DS_LAYOUT_DS4, false>(v, yg, iu, col);
    } else {
        quantize_mmq_few_store<MMQ_Q8_1_DS_LAYOUT_D4, false>(v, yg, iu, col);
    }
    if (t == T - 1) {
        const int sub_block = iu / QK8_1;
        const int k_in_sub  = iu % QK8_1;
        for (int gp = col + 1; gp < MMQ_FEW_NCOLS; ++gp) {
            ((int *) (yg + (sub_block/2)*WARP_SIZE + 4*gp + (k_in_sub % 16)/4))[2*(sub_block % 2) + k_in_sub/16] = 0;
            if (k_in_sub == 0) {
                int4 * ds = yg + 4*WARP_SIZE + 4*(gp/2) + sub_block/2;
                if (q8_layout == GGML_CUDA_Q8_1_MMQ_FEW_DS4) {
                    ((half2 *) ds)[2*(sub_block % 2) + gp % 2] = make_half2(0.0f, 0.0f);
                } else {
                    ((float *) ds)[2*(sub_block % 2) + gp % 2] = 0.0f;
                }
            }
        }
    }
}
#endif // !defined(GGML_USE_HIP)

template <bool preload_base, bool preload_hidden>
static __global__ void dflash2_conv_f32_k2_vec4(
        const float4 * __restrict__ hidden,
        const float  * __restrict__ dynamic,
        const float4 * __restrict__ base,
        float4       * __restrict__ dst,
        int4         * __restrict__ q8,
        const int q8_layout,
        const int H4,
        const int T,
        const int G4,
        const int n_groups,
        const int B,
        const int side) {
    ggml_cuda_pdl_lc();
    const int c4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (c4 >= H4) {
        return;
    }
    const int t = blockIdx.y;
    const int p = t % B;

    const float4 * b_side = base + side * 2 * H4 + c4;
    float4 b0, b1;
    if constexpr (preload_base) {
        b0 = b_side[0];
        if (p > 0) {
            b1 = b_side[H4];
        }
    }

    float4 h0, h1;
    if constexpr (preload_hidden) {
        h0 = hidden[t * H4 + c4];
        if (p > 0) {
            h1 = hidden[(t - 1) * H4 + c4];
        }
    }

    ggml_cuda_pdl_sync();

    if constexpr (!preload_base) {
        b0 = b_side[0];
        if (p > 0) {
            b1 = b_side[H4];
        }
    }
    if constexpr (!preload_hidden) {
        h0 = hidden[t * H4 + c4];
        if (p > 0) {
            h1 = hidden[(t - 1) * H4 + c4];
        }
    }

    const int g = c4 / G4;
    const float * dyn_p = dynamic + (t * 2 + side) * 2 * n_groups + g;
    const float d0 = dyn_p[0];
    float sx = 0.0f, sy = 0.0f, sz = 0.0f, sw = 0.0f;
    sx += (d0 + b0.x) * h0.x;
    sy += (d0 + b0.y) * h0.y;
    sz += (d0 + b0.z) * h0.z;
    sw += (d0 + b0.w) * h0.w;
    if (p > 0) {
        const float d1 = dyn_p[n_groups];
        sx += (d1 + b1.x) * h1.x;
        sy += (d1 + b1.y) * h1.y;
        sz += (d1 + b1.z) * h1.z;
        sw += (d1 + b1.w) * h1.w;
    }
    const float4 out = make_float4(sx, sy, sz, sw);
    dst[t * H4 + c4] = out;
#if !defined(GGML_USE_HIP)
    if (q8 != nullptr) {
        dflash2_store_mmq_few_q8_1(out, q8, q8_layout, blockIdx.x, (c4 & 63) * 4, t, T);
    }
#else
    GGML_UNUSED_VARS(q8, q8_layout, T);
#endif // !defined(GGML_USE_HIP)
}

// all reads finish before any write, so add_dst/mul_dst may alias hidden/dynamic/res
template <int block_size, bool preload_prev, bool write_add>
static __global__ void dflash2_conv_add_rms_norm_mul_f32_k2_vec4_small_t(
        const float4 * hidden,
        const float  * dynamic,
        const float4 * __restrict__ base,
        const float4 * res,
        const float4 * __restrict__ w_norm,
        float4       * add_dst,
        float4       * mul_dst,
        int4         * __restrict__ q8,
        const int   q8_layout,
        const int   H,
        const int   H4,
        const int   T,
        const int   G4,
        const int   n_groups,
        const int   B,
        const int   side,
        const float eps) {
    ggml_cuda_pdl_lc();

    constexpr int nwarps = block_size / WARP_SIZE;
    __shared__ float s_sum[8][32];

    const int  tid     = threadIdx.x;
    const int  warp_id = tid / WARP_SIZE;
    const int  lane_id = tid % WARP_SIZE;
    const bool active  = tid < H4;
    const int  g       = active ? tid / G4 : 0;
    const int  dyn_stride = 4 * n_groups;

    float4 b0, b1, wn;
    float4 x_reg[8];
    float  d0_reg[8];
    float  d1_reg[8];

    if (active) {
        const float4 * b_side = base + side * 2 * H4 + tid;
        b0 = b_side[0];
        b1 = b_side[H4];
        wn = w_norm[tid];
        if constexpr (preload_prev) {
            const float * dyn_p = dynamic + side * 2 * n_groups + g;
            int p = 0;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t < T) {
                    d0_reg[t] = dyn_p[0];
                    if (p > 0) {
                        d1_reg[t] = dyn_p[n_groups];
                    }
                    x_reg[t] = res[t * H4 + tid];
                    dyn_p += dyn_stride;
                    if (++p == B) {
                        p = 0;
                    }
                }
            }
        }
    }

    ggml_cuda_pdl_sync();

    if constexpr (!preload_prev) {
        if (active) {
            const float * dyn_p = dynamic + side * 2 * n_groups + g;
            int p = 0;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t < T) {
                    d0_reg[t] = dyn_p[0];
                    if (p > 0) {
                        d1_reg[t] = dyn_p[n_groups];
                    }
                    x_reg[t] = res[t * H4 + tid];
                    dyn_p += dyn_stride;
                    if (++p == B) {
                        p = 0;
                    }
                }
            }
        }
    }

    float4 h_prev = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    int p = 0;
    float warp_tmp[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t < T) {
            float tmp = 0.0f;
            if (active) {
                const float4 h_cur = hidden[t * H4 + tid];
                const float d0 = d0_reg[t];
                float sx = 0.0f, sy = 0.0f, sz = 0.0f, sw = 0.0f;
                sx += (d0 + b0.x) * h_cur.x;
                sy += (d0 + b0.y) * h_cur.y;
                sz += (d0 + b0.z) * h_cur.z;
                sw += (d0 + b0.w) * h_cur.w;
                if (p > 0) {
                    const float d1 = d1_reg[t];
                    sx += (d1 + b1.x) * h_prev.x;
                    sy += (d1 + b1.y) * h_prev.y;
                    sz += (d1 + b1.z) * h_prev.z;
                    sw += (d1 + b1.w) * h_prev.w;
                }
                const float4 rv = x_reg[t];
                const float4 xv = make_float4(sx + rv.x, sy + rv.y, sz + rv.z, sw + rv.w);
                x_reg[t] = xv;
                tmp += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
                h_prev = h_cur;
            }
            tmp = block_reduce_policy<block_reduce_method::SUM, float>::reduce(tmp);
            if constexpr (block_size > WARP_SIZE) {
                if (lane_id == 0) {
                    s_sum[t][warp_id] = tmp;
                }
            } else {
                warp_tmp[t] = tmp;
            }
            if (++p == B) {
                p = 0;
            }
        }
    }

    // this barrier also finishes all reads before any store that may alias them
    __syncthreads();

#pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t < T) {
            float tot;
            if constexpr (block_size > WARP_SIZE) {
                tot = lane_id < nwarps ? s_sum[t][lane_id] : 0.0f;
                tot = block_reduce_policy<block_reduce_method::SUM, float>::reduce(tot);
            } else {
                tot = warp_tmp[t];
            }
            const float scale = rsqrtf(tot / H + eps);
            if (active) {
                const float4 xv = x_reg[t];
                if constexpr (write_add) {
                    add_dst[t * H4 + tid] = xv;
                }
                float4 r = make_float4(scale * xv.x, scale * xv.y, scale * xv.z, scale * xv.w);
                r.x *= wn.x;
                r.y *= wn.y;
                r.z *= wn.z;
                r.w *= wn.w;
                mul_dst[t * H4 + tid] = r;
#if !defined(GGML_USE_HIP)
                if (q8 != nullptr) {
                    dflash2_store_mmq_few_q8_1(r, q8, q8_layout, tid / 64, (tid & 63) * 4, t, T);
                }
#else
                GGML_UNUSED_VARS(q8, q8_layout);
#endif // !defined(GGML_USE_HIP)
            }
        }
    }
}

// use_cluster (aliasing outputs): a split cluster barrier around block_reduce retires the input reads of all T CTAs before any output store
// bit-exact with norm.cu rms_norm_f32: same block_size and block_reduce<SUM, block_size> order
template <int block_size, bool preload_prev, bool write_add, bool use_cluster>
static __global__ void dflash2_conv_add_rms_norm_mul_f32_k2_vec4(
        const float4 * hidden,
        const float  * dynamic,
        const float4 * __restrict__ base,
        const float4 * res,
        const float4 * __restrict__ w_norm,
        float4       * add_dst,
        float4       * mul_dst,
        int4         * __restrict__ q8,
        const int   q8_layout,
        const int   H,
        const int   H4,
        const int   G4,
        const int   n_groups,
        const int   B,
        const int   side,
        const float eps) {
    ggml_cuda_pdl_lc();
    __shared__ float s_sum[32];

    const int  t      = blockIdx.x;
    const int  tid    = threadIdx.x;
    const bool active = tid < H4;
    const int  p      = t % B;

    float4 b0, b1, wn;
    float4 w0, w1, res4;
    int    g = 0;
    if (active) {
        g = tid / G4;
        const float4 * b_side = base + side * 2 * H4 + tid;
        b0 = b_side[0];
        if (p > 0) {
            b1 = b_side[H4];
        }
        wn = w_norm[tid];
        if constexpr (preload_prev) {
            const float * dyn_p = dynamic + (t * 2 + side) * 2 * n_groups + g;
            const float d0 = dyn_p[0];
            w0 = make_float4(d0 + b0.x, d0 + b0.y, d0 + b0.z, d0 + b0.w);
            if (p > 0) {
                const float d1 = dyn_p[n_groups];
                w1 = make_float4(d1 + b1.x, d1 + b1.y, d1 + b1.z, d1 + b1.w);
            }
            res4 = res[t * H4 + tid];
        }
    }

    ggml_cuda_pdl_sync();

    float4 x   = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float  tmp = 0.0f;
    if (active) {
        if constexpr (!preload_prev) {
            const float * dyn_p = dynamic + (t * 2 + side) * 2 * n_groups + g;
            const float d0 = dyn_p[0];
            w0 = make_float4(d0 + b0.x, d0 + b0.y, d0 + b0.z, d0 + b0.w);
            if (p > 0) {
                const float d1 = dyn_p[n_groups];
                w1 = make_float4(d1 + b1.x, d1 + b1.y, d1 + b1.z, d1 + b1.w);
            }
            res4 = res[t * H4 + tid];
        }

        const float4 h0 = hidden[t * H4 + tid];
        float sx = 0.0f, sy = 0.0f, sz = 0.0f, sw = 0.0f;
        sx += w0.x * h0.x;
        sy += w0.y * h0.y;
        sz += w0.z * h0.z;
        sw += w0.w * h0.w;
        if (p > 0) {
            const float4 h1 = hidden[(t - 1) * H4 + tid];
            sx += w1.x * h1.x;
            sy += w1.y * h1.y;
            sz += w1.z * h1.z;
            sw += w1.w * h1.w;
        }

        x = make_float4(sx + res4.x, sy + res4.y, sz + res4.z, sw + res4.w);
        if constexpr (write_add && !use_cluster) {
            add_dst[t * H4 + tid] = x;
        }
        tmp += x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (use_cluster) {
        asm volatile("barrier.cluster.arrive.aligned;\n" ::: "memory");
    }
#endif

    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float scale = rsqrtf(tmp / H + eps);

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (use_cluster) {
        asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
    }
#endif

    if (active) {
        if constexpr (write_add && use_cluster) {
            add_dst[t * H4 + tid] = x;
        }
        float4 r = make_float4(scale * x.x, scale * x.y, scale * x.z, scale * x.w);
        r.x *= wn.x;
        r.y *= wn.y;
        r.z *= wn.z;
        r.w *= wn.w;
        mul_dst[t * H4 + tid] = r;
#if !defined(GGML_USE_HIP)
        if (q8 != nullptr) {
            dflash2_store_mmq_few_q8_1(r, q8, q8_layout, tid / 64, (tid & 63) * 4, t, gridDim.x);
        }
#else
        GGML_UNUSED_VARS(q8, q8_layout);
#endif // !defined(GGML_USE_HIP)
    }
}

static void ggml_cuda_internal_dflash2_conv(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst,
        const ggml_cgraph * cgraph,
        int node_idx) {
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

    const bool aligned16 = (((uintptr_t) hidden->data | (uintptr_t) base->data | (uintptr_t) dst->data) & 15u) == 0;
    if (K == 2 && (H % 4) == 0 && (group_size % 4) == 0 && aligned16 && H * T <= INT32_MAX && T <= 65535) {
        const int H4       = (int) (H / 4);
        const int G4       = (int) (group_size / 4);
        const int n_groups = (int) (H / group_size);
        const int num_blks = (H4 + 63) / 64;

        const bool preload_base = ggml_cuda_internal_is_weight(base);
        bool preload_hidden = false;
        if (preload_base && cgraph != nullptr && node_idx > 0 && ctx.curr_stream_no == 0) {
            int prev_idx = node_idx - 1;
            while (prev_idx >= 0 && ggml_cuda_is_view_or_noop(cgraph->nodes[prev_idx])) {
                --prev_idx;
            }
            if (prev_idx >= 0) {
                const ggml_tensor * prev = cgraph->nodes[prev_idx];
                preload_hidden = prev->op == GGML_OP_MUL_MAT && !ggml_cuda_internal_tensors_overlap(prev, hidden);
            }
        }

        int4 * q8        = nullptr;
        int    q8_layout = -1;
#if !defined(GGML_USE_HIP)
        if (cgraph != nullptr && node_idx >= 0 && (H % QK_K) == 0 && ggml_cuda_info().devices[ctx.device].warp_size == 32) {
            q8 = (int4 *) ggml_cuda_q8_1_prefill(ctx, cgraph, node_idx + 1, dst,
                ggml_cuda_q8_1_layout_bit(GGML_CUDA_Q8_1_MMQ_FEW_D4) |
                ggml_cuda_q8_1_layout_bit(GGML_CUDA_Q8_1_MMQ_FEW_DS4), &q8_layout);
        }
#endif // !defined(GGML_USE_HIP)

        const ggml_cuda_kernel_launch_params lp{ dim3((unsigned int) num_blks, (unsigned int) T, 1), dim3(64), 0, ctx.stream() };
        if (preload_base && preload_hidden) {
            ggml_cuda_kernel_launch(dflash2_conv_f32_k2_vec4<true, true>, lp,
                (const float4 *) hidden->data, (const float *) dynamic->data, (const float4 *) base->data,
                (float4 *) dst->data, q8, q8_layout, H4, (int) T, G4, n_groups, (int) block_size, (int) side);
        } else if (preload_base) {
            ggml_cuda_kernel_launch(dflash2_conv_f32_k2_vec4<true, false>, lp,
                (const float4 *) hidden->data, (const float *) dynamic->data, (const float4 *) base->data,
                (float4 *) dst->data, q8, q8_layout, H4, (int) T, G4, n_groups, (int) block_size, (int) side);
        } else {
            ggml_cuda_kernel_launch(dflash2_conv_f32_k2_vec4<false, false>, lp,
                (const float4 *) hidden->data, (const float *) dynamic->data, (const float4 *) base->data,
                (float4 *) dst->data, q8, q8_layout, H4, (int) T, G4, n_groups, (int) block_size, (int) side);
        }
        return;
    }

    const int64_t n = H * T;
    const int64_t num_blocks = (n + CUDA_SAXPY_BLOCK_SIZE - 1) / CUDA_SAXPY_BLOCK_SIZE;

    ggml_cuda_kernel_launch(dflash2_conv_f32, {dim3(num_blocks), dim3(CUDA_SAXPY_BLOCK_SIZE), 0, ctx.stream()},
        (const float *) hidden->data, (const float *) dynamic->data, (const float *) base->data,
        (float *) dst->data, H, T, K, group_size, block_size, side);
}

bool ggml_cuda_internal_dflash2_conv_add_rms_norm_mul_supported(
        const ggml_tensor * conv,
        const ggml_tensor * add,
        const ggml_tensor * rms,
        const ggml_tensor * mul) {
    if (!conv || !add || !rms || !mul) {
        return false;
    }
    const char * id = ggml_internal_op_id(conv);
    if (id == nullptr || strcmp(id, "ggml_internal_dflash2_conv") != 0 || !ggml_cuda_internal_dflash2_conv_supported(conv)) {
        return false;
    }
    if (add->op != GGML_OP_ADD || rms->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL) {
        return false;
    }
    if (add->type != GGML_TYPE_F32 || rms->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(add) || !ggml_is_contiguous(rms) || !ggml_is_contiguous(mul)) {
        return false;
    }
    if (!ggml_are_same_shape(add, conv) || !ggml_are_same_shape(rms, add) || !ggml_are_same_shape(mul, rms)) {
        return false;
    }
    if (rms->src[0] != add) {
        return false;
    }

    const ggml_tensor * res = add->src[0] == conv ? add->src[1] : (add->src[1] == conv ? add->src[0] : nullptr);
    const ggml_tensor * wn  = mul->src[0] == rms  ? mul->src[1] : (mul->src[1] == rms  ? mul->src[0] : nullptr);
    if (!res || !wn || res->type != GGML_TYPE_F32 || wn->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(res) || !ggml_is_contiguous(wn) || !ggml_are_same_shape(res, conv)) {
        return false;
    }

    const ggml_tensor * hidden = conv->src[0];
    const ggml_tensor * base   = conv->src[2];
    const int64_t H = hidden->ne[0];
    const int64_t T = hidden->ne[1];
    const int64_t K = base->ne[1];
    int32_t params[3];
    memcpy(params, &conv->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(params));
    const int64_t group_size = params[1];

    if (wn->ne[0] != H || wn->ne[1] != 1 || wn->ne[2] != 1 || wn->ne[3] != 1) {
        return false;
    }
    if (K != 2 || (H % 4) != 0 || (group_size % 4) != 0 || H / 4 > 1024 || T <= 0 || H * T > INT32_MAX) {
        return false;
    }
    if (!ggml_cuda_internal_is_weight(base) || !ggml_cuda_internal_is_weight(wn)) {
        return false;
    }
    const uintptr_t ptrs = (uintptr_t) hidden->data | (uintptr_t) base->data | (uintptr_t) res->data |
                           (uintptr_t) wn->data | (uintptr_t) add->data | (uintptr_t) mul->data;
    return (ptrs & 15u) == 0;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
template <int block_size, bool preload_prev, bool write_add>
static void ggml_cuda_internal_dflash2_conv_add_rms_norm_mul_launch_clustered(
        cudaStream_t stream,
        const float4 * hidden,
        const float  * dynamic,
        const float4 * base,
        const float4 * res,
        const float4 * w_norm,
        float4       * add_dst,
        float4       * mul_dst,
        int4         * q8,
        int q8_layout,
        int H, int H4, int T, int G4, int n_groups, int B, int side, float eps) {
    auto kernel = dflash2_conv_add_rms_norm_mul_f32_k2_vec4<block_size, preload_prev, write_add, true>;

    cudaLaunchAttribute attrs[2] = {};
    attrs[0].id               = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim.x = (unsigned int) T;
    attrs[0].val.clusterDim.y = 1;
    attrs[0].val.clusterDim.z = 1;
    unsigned int nattrs = 1;
#if defined(GGML_CUDA_USE_PDL)
    if (ggml_cuda_kernel_can_use_pdl(reinterpret_cast<const void *>(kernel))) {
        attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[1].val.programmaticStreamSerializationAllowed = 1;
        nattrs = 2;
    }
#endif

    cudaLaunchConfig_t cfg = {};
    cfg.gridDim          = dim3((unsigned int) T, 1, 1);
    cfg.blockDim         = dim3(block_size, 1, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.stream           = stream;
    cfg.attrs            = attrs;
    cfg.numAttrs         = nattrs;
    CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel,
        hidden, dynamic, base, res, w_norm, add_dst, mul_dst, q8, q8_layout, H, H4, G4, n_groups, B, side, eps));
}
#endif

template <int block_size>
static void ggml_cuda_internal_dflash2_conv_add_rms_norm_mul_launch(
        int device,
        cudaStream_t stream,
        const float4 * hidden,
        const float  * dynamic,
        const float4 * base,
        const float4 * res,
        const float4 * w_norm,
        float4       * add_dst,
        float4       * mul_dst,
        int4         * q8,
        int q8_layout,
        int H, int H4, int T, int G4, int n_groups, int B, int side, float eps,
        bool write_add, bool preload_prev, bool alias_inputs) {
    if (alias_inputs) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
        const int cc = ggml_cuda_info().devices[device].cc;
        if (cc >= GGML_CUDA_CC_HOPPER && T > 1 && T <= 8) {
            if (preload_prev) {
                if (write_add) {
                    ggml_cuda_internal_dflash2_conv_add_rms_norm_mul_launch_clustered<block_size, true, true>(
                        stream, hidden, dynamic, base, res, w_norm, add_dst, mul_dst, q8, q8_layout, H, H4, T, G4, n_groups, B, side, eps);
                } else {
                    ggml_cuda_internal_dflash2_conv_add_rms_norm_mul_launch_clustered<block_size, true, false>(
                        stream, hidden, dynamic, base, res, w_norm, add_dst, mul_dst, q8, q8_layout, H, H4, T, G4, n_groups, B, side, eps);
                }
            } else {
                if (write_add) {
                    ggml_cuda_internal_dflash2_conv_add_rms_norm_mul_launch_clustered<block_size, false, true>(
                        stream, hidden, dynamic, base, res, w_norm, add_dst, mul_dst, q8, q8_layout, H, H4, T, G4, n_groups, B, side, eps);
                } else {
                    ggml_cuda_internal_dflash2_conv_add_rms_norm_mul_launch_clustered<block_size, false, false>(
                        stream, hidden, dynamic, base, res, w_norm, add_dst, mul_dst, q8, q8_layout, H, H4, T, G4, n_groups, B, side, eps);
                }
            }
            return;
        }
#else
        GGML_UNUSED(device);
#endif
        const ggml_cuda_kernel_launch_params lp{ dim3(1), dim3(block_size), 0, stream };
        if (preload_prev) {
            if (write_add) {
                ggml_cuda_kernel_launch(dflash2_conv_add_rms_norm_mul_f32_k2_vec4_small_t<block_size, true, true>, lp,
                    hidden, dynamic, base, res, w_norm, add_dst, mul_dst, q8, q8_layout, H, H4, T, G4, n_groups, B, side, eps);
            } else {
                ggml_cuda_kernel_launch(dflash2_conv_add_rms_norm_mul_f32_k2_vec4_small_t<block_size, true, false>, lp,
                    hidden, dynamic, base, res, w_norm, add_dst, mul_dst, q8, q8_layout, H, H4, T, G4, n_groups, B, side, eps);
            }
        } else {
            if (write_add) {
                ggml_cuda_kernel_launch(dflash2_conv_add_rms_norm_mul_f32_k2_vec4_small_t<block_size, false, true>, lp,
                    hidden, dynamic, base, res, w_norm, add_dst, mul_dst, q8, q8_layout, H, H4, T, G4, n_groups, B, side, eps);
            } else {
                ggml_cuda_kernel_launch(dflash2_conv_add_rms_norm_mul_f32_k2_vec4_small_t<block_size, false, false>, lp,
                    hidden, dynamic, base, res, w_norm, add_dst, mul_dst, q8, q8_layout, H, H4, T, G4, n_groups, B, side, eps);
            }
        }
        return;
    }

    const ggml_cuda_kernel_launch_params lp{ dim3((unsigned int) T), dim3(block_size), 0, stream };
    if (preload_prev) {
        if (write_add) {
            ggml_cuda_kernel_launch(dflash2_conv_add_rms_norm_mul_f32_k2_vec4<block_size, true, true, false>, lp,
                hidden, dynamic, base, res, w_norm, add_dst, mul_dst, q8, q8_layout, H, H4, G4, n_groups, B, side, eps);
        } else {
            ggml_cuda_kernel_launch(dflash2_conv_add_rms_norm_mul_f32_k2_vec4<block_size, true, false, false>, lp,
                hidden, dynamic, base, res, w_norm, add_dst, mul_dst, q8, q8_layout, H, H4, G4, n_groups, B, side, eps);
        }
    } else {
        if (write_add) {
            ggml_cuda_kernel_launch(dflash2_conv_add_rms_norm_mul_f32_k2_vec4<block_size, false, true, false>, lp,
                hidden, dynamic, base, res, w_norm, add_dst, mul_dst, q8, q8_layout, H, H4, G4, n_groups, B, side, eps);
        } else {
            ggml_cuda_kernel_launch(dflash2_conv_add_rms_norm_mul_f32_k2_vec4<block_size, false, false, false>, lp,
                hidden, dynamic, base, res, w_norm, add_dst, mul_dst, q8, q8_layout, H, H4, G4, n_groups, B, side, eps);
        }
    }
}

void ggml_cuda_internal_dflash2_conv_add_rms_norm_mul(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * conv,
        ggml_tensor       * add,
        const ggml_tensor * res,
        const ggml_tensor * rms,
        ggml_tensor       * mul,
        const ggml_tensor * w_norm,
        bool                write_add,
        bool                preload_prev,
        bool                alias_inputs,
        void              * q8,
        int                 q8_layout) {
    const ggml_tensor * hidden  = conv->src[0];
    const ggml_tensor * dynamic = conv->src[1];
    const ggml_tensor * base    = conv->src[2];

    int32_t params[3];
    memcpy(params, &conv->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(params));
    const int side       = params[0];
    const int group_size = params[1];
    const int block_size = params[2];

    float eps;
    memcpy(&eps, rms->op_params, sizeof(float));

    const int H        = (int) hidden->ne[0];
    const int T        = (int) hidden->ne[1];
    const int H4       = H / 4;
    const int G4       = group_size / 4;
    const int n_groups = H / group_size;

    const auto launch = [&](auto bs_tag) {
        constexpr int BS = decltype(bs_tag)::value;
        ggml_cuda_internal_dflash2_conv_add_rms_norm_mul_launch<BS>(
            ctx.device, ctx.stream(),
            (const float4 *) hidden->data, (const float *) dynamic->data, (const float4 *) base->data,
            (const float4 *) res->data, (const float4 *) w_norm->data,
            write_add ? (float4 *) add->data : nullptr, (float4 *) mul->data,
            (int4 *) q8, q8_layout,
            H, H4, T, G4, n_groups, block_size, side, eps, write_add, preload_prev, alias_inputs);
    };

    if (H4 <= 32) {
        launch(std::integral_constant<int, 32>{});
    } else if (H4 <= 128) {
        launch(std::integral_constant<int, 128>{});
    } else if (H4 <= 256) {
        launch(std::integral_constant<int, 256>{});
    } else if (H4 <= 512) {
        launch(std::integral_constant<int, 512>{});
    } else {
        launch(std::integral_constant<int, 1024>{});
    }
}

#define DFLASH2_LATTICE_CHUNK 32

template <ggml_type type>
static __device__ __forceinline__ void dflash2_lattice_load_chunk(
        const char * row, const int chunk, const int rank, const float * scale, float * out) {
    if constexpr (type == GGML_TYPE_Q8_0) {
        static_assert(QK8_0 == DFLASH2_LATTICE_CHUNK, "a chunk is one Q8_0 block");
        const block_q8_0 * blk = (const block_q8_0 *) row + chunk;
        const float d = __half2float(blk->d);
        const uint16_t * qs16 = (const uint16_t *) blk->qs;
#pragma unroll
        for (int k = 0; k < QK8_0 / 2; ++k) {
            const uint16_t packed = qs16[k];
            const int8_t q0 = (int8_t) (packed & 0xff);
            const int8_t q1 = (int8_t) (packed >> 8);
            const int r0 = chunk * QK8_0 + 2 * k;
            out[r0]     = d * q0 * (scale ? scale[r0]     : 1.0f);
            out[r0 + 1] = d * q1 * (scale ? scale[r0 + 1] : 1.0f);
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
        const int64_t * d2t,
        float         * dst,
        const int64_t   unary_stride,
        const int64_t   next_nb1,
        const int64_t   prev_nb1,
        const int       top_k,
        const int       rank,
        const int       tokens_per_block,
        const int       n_embd,
        const float     softcap,
        const int       logits_direct) {
    extern __shared__ float lattice_smem[];
    const int ld   = rank + 1;
    float   * succ = lattice_smem;
    float   * cond = lattice_smem + top_k * ld;
    int32_t * cand_tok = (int32_t *) (cond + top_k * ld);
    int32_t * prev_tok = cand_tok + top_k;
    float   * unary_s  = (float *) (prev_tok + top_k);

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

    for (int idx = threadIdx.x; idx < top_k + n_pred; idx += blockDim.x) {
        if (idx < top_k) {
            const int32_t raw_c = cand_p[idx];
            cand_tok[idx] = d2t ? (int32_t) d2t[raw_c] : raw_c;
        } else {
            const int j = idx - top_k;
            if (p == 1) {
                prev_tok[j] = tokens[(int64_t) b * tokens_per_block];
            } else {
                const int32_t raw_p = cand_p[j - top_k];
                prev_tok[j] = d2t ? (int32_t) d2t[raw_p] : raw_p;
            }
        }
    }
    __syncthreads();

    // the unary logit gathers share this loop to overlap the scattered table chunk reads
    const int n_chunks = (top_k + n_pred) * chunks;
    for (int w = threadIdx.x; w < n_chunks + top_k; w += blockDim.x) {
        if (w < n_chunks) {
            const int row   = w / chunks;
            const int chunk = w % chunks;
            if (row < top_k) {
                dflash2_lattice_load_chunk<type_next>(next + cand_tok[row] * next_nb1, chunk, rank, nullptr, succ + row * ld);
            } else {
                const int i = row - top_k;
                dflash2_lattice_load_chunk<type_prev>(prev + prev_tok[i] * prev_nb1, chunk, rank, gate_p, cond + i * ld);
            }
        } else {
            const int j = w - n_chunks;
            unary_s[j] = logits_direct ? unary[t * unary_stride + cand_p[j]] : unary[t * top_k + j];
        }
    }
    __syncthreads();

    const int n_pairs = top_k * top_k;
    for (int idx = threadIdx.x; idx < n_pairs; idx += blockDim.x) {
        const int     j  = idx % top_k;
        const int     i  = n_pred == 1 ? 0 : idx / top_k;
        const float * sj = succ + j * ld;
        const float * ci = cond + i * ld;
        float v = 0.0f;
#pragma unroll 4
        for (int r = 0; r < rank; ++r) {
            v += sj[r] * ci[r];
        }
        v += unary_s[j];
        if (softcap > 0.0f) {
            v = tanhf(v * (1.0f / softcap)) * softcap;
        }
        out[top_k + idx] = v;
    }

    if (threadIdx.x < top_k) {
        out[threadIdx.x] = (float) cand_tok[threadIdx.x];
    }
    const int n_used = top_k + n_pairs;
    for (int c = n_used + threadIdx.x; c < n_embd; c += blockDim.x) {
        out[c] = 0.0f;
    }
}

static size_t ggml_cuda_internal_dflash2_lattice_smem(const ggml_tensor * op) {
    const int64_t top_k = op->src[0]->ne[0];
    const int64_t rank  = op->src[2]->ne[0];
    return (size_t) (2 * top_k * (rank + 1) + 3 * top_k) * sizeof(float);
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
    const ggml_tensor * d2t    = op->src[6];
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
    if (d2t != nullptr && (d2t->type != GGML_TYPE_I64 || !ggml_is_contiguous(d2t))) {
        return false;
    }
    const int64_t top_k = cand->ne[0];
    const int64_t rank  = gate->ne[0];
    const int32_t logits_direct = ggml_get_op_params_i32(op, GGML_INTERNAL_OP_PARAMS + 2);
    const bool unary_ok = logits_direct ? (unary->ne[0] >= top_k && unary->ne[1] == cand->ne[1]) : (unary->ne[0] == top_k);
    return unary_ok && op->ne[0] >= top_k + top_k * top_k &&
        ggml_cuda_internal_dflash2_lattice_table_ok(op->src[4], rank) &&
        ggml_cuda_internal_dflash2_lattice_table_ok(op->src[5], rank) &&
        ggml_cuda_internal_dflash2_lattice_smem(op) <= 48 * 1024;
}

template <ggml_type type_next, ggml_type type_prev>
static void ggml_cuda_internal_dflash2_lattice_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * next = dst->src[4];
    const ggml_tensor * prev = dst->src[5];
    const ggml_tensor * d2t  = dst->src[6];

    const int32_t tokens_per_block = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const float   softcap          = ggml_get_op_params_f32(dst, GGML_INTERNAL_OP_PARAMS + 1);
    const int32_t logits_direct    = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 2);

    const dim3 grid((unsigned int) dst->ne[1], (unsigned int) dst->ne[2], 1);
    ggml_cuda_kernel_launch(dflash2_lattice_f32<type_next, type_prev>,
        {grid, dim3(256), ggml_cuda_internal_dflash2_lattice_smem(dst), ctx.stream()},
        (const int32_t *) dst->src[0]->data, (const float *) dst->src[1]->data, (const float *) dst->src[2]->data,
        (const int32_t *) dst->src[3]->data, (const char *) next->data, (const char *) prev->data,
        d2t ? (const int64_t *) d2t->data : nullptr, (float *) dst->data,
        (int64_t) (dst->src[1]->nb[1] / sizeof(float)), (int64_t) next->nb[1], (int64_t) prev->nb[1],
        (int) dst->src[0]->ne[0], (int) dst->src[2]->ne[0],
        tokens_per_block, (int) dst->ne[0], softcap, logits_direct);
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

static void ggml_cuda_internal_saxpy_dispatch(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cgraph *, int) {
    ggml_cuda_internal_saxpy(ctx, dst);
}

static void ggml_cuda_internal_dflash2_lattice_dispatch(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cgraph *, int) {
    ggml_cuda_internal_dflash2_lattice(ctx, dst);
}

struct ggml_cuda_internal_op {
    const char * id;
    bool (*supported)(const ggml_tensor * op);
    void (*forward)(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cgraph * cgraph, int node_idx);
};

static const ggml_cuda_internal_op ggml_cuda_internal_ops[] = {
    { "ggml_internal_saxpy",        ggml_cuda_internal_saxpy_supported,        ggml_cuda_internal_saxpy_dispatch        },
    { "ggml_internal_dflash2_conv", ggml_cuda_internal_dflash2_conv_supported, ggml_cuda_internal_dflash2_conv          },
    { "ggml_internal_dflash2_lattice", ggml_cuda_internal_dflash2_lattice_supported, ggml_cuda_internal_dflash2_lattice_dispatch },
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

bool ggml_cuda_op_internal(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cgraph * cgraph, int node_idx) {
    const ggml_cuda_internal_op * iop = ggml_cuda_internal_op_find(dst);
    if (iop == nullptr) {
        return false;
    }
    iop->forward(ctx, dst, cgraph, node_idx);
    return true;
}

// bit-exact with the 512-thread rms_norm_f32 and reduce_row_f32
static __global__ void __launch_bounds__(512) ple_gate_norm_f32(
        const float * hidden,
        const float * w_query,
        const float * key,
        const float * v3,
        const float * w_conv,
        float       * gated_dst,
        float       * norm_dst,
        const int   hc,
        const float eps1,
        const float scale_s,
        const float clamp_min,
        const float clamp_max,
        const float eps2) {
    ggml_cuda_pdl_lc();

    constexpr int ncols  = 2048;
    constexpr int ncols4 = 512;
    const int h   = blockIdx.x;
    const int t   = blockIdx.y;
    const int tid = threadIdx.x;

    const int64_t row_off4 = ((int64_t) t * hc + h) * ncols4;
    const int64_t w_off4   = (int64_t) h * ncols4;

    // only weights may be read before the PDL sync
    const float4 wq = ((const float4 *) w_query)[w_off4 + tid];
    const float4 wc = ((const float4 *) w_conv)[w_off4 + tid];

    ggml_cuda_pdl_sync();

    const float4 hx = ((const float4 *) hidden)[row_off4 + tid];
    const float4 kx = ((const float4 *) key)[row_off4 + tid];
    const float4 vx = ((const float4 *) v3)[row_off4 + tid];

    __shared__ float s_sum[32];
    __shared__ float s_prod[ncols];

    float sq = 0.0f;
    sq += hx.x*hx.x + hx.y*hx.y + hx.z*hx.z + hx.w*hx.w;
    sq = block_reduce<block_reduce_method::SUM, 512>(sq, s_sum);
    const float sc1 = rsqrtf(sq / ncols + eps1);

    float4 query = make_float4(sc1*hx.x, sc1*hx.y, sc1*hx.z, sc1*hx.w);
    query.x *= wq.x;
    query.y *= wq.y;
    query.z *= wq.z;
    query.w *= wq.w;

    s_prod[4*tid + 0] = kx.x * query.x;
    s_prod[4*tid + 1] = kx.y * query.y;
    s_prod[4*tid + 2] = kx.z * query.z;
    s_prod[4*tid + 3] = kx.w * query.w;
    __syncthreads();

    float dot = (((s_prod[tid] + s_prod[tid + 512]) + s_prod[tid + 1024]) + s_prod[tid + 1536]);
    dot = block_reduce<block_reduce_method::SUM, 512>(dot, s_sum);

    const float s    = dot * scale_s;
    const float sgn  = (s > 0.0f ? 1.0f : (s < 0.0f ? -1.0f : 0.0f));
    const float av   = fabsf(s);
    const float cl   = av < clamp_min ? clamp_min : (av > clamp_max ? clamp_max : av);
    const float mag  = sqrtf(cl);
    const float gate = 1.0f / (1.0f + expf(-(sgn * mag)));

    const float4 gated = make_float4(vx.x * gate, vx.y * gate, vx.z * gate, vx.w * gate);
    ((float4 *) gated_dst)[row_off4 + tid] = gated;

    __syncthreads();
    float sq2 = 0.0f;
    sq2 += gated.x*gated.x + gated.y*gated.y + gated.z*gated.z + gated.w*gated.w;
    sq2 = block_reduce<block_reduce_method::SUM, 512>(sq2, s_sum);
    const float sc2 = rsqrtf(sq2 / ncols + eps2);

    float4 normed = make_float4(sc2*gated.x, sc2*gated.y, sc2*gated.z, sc2*gated.w);
    normed.x *= wc.x;
    normed.y *= wc.y;
    normed.z *= wc.z;
    normed.w *= wc.w;
    ((float4 *) norm_dst)[row_off4 + tid] = normed;
}

void ggml_cuda_op_ple_gate_norm(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * hidden,
        const ggml_tensor * w_query,
        const ggml_tensor * key,
        const ggml_tensor * v3,
        const ggml_tensor * w_conv,
        ggml_tensor       * gated_dst,
        ggml_tensor       * norm_dst,
        float               eps1,
        float               scale_s,
        float               clamp_min,
        float               clamp_max,
        float               eps2) {
    GGML_ASSERT(hidden->ne[0] == 2048);
    const int hc = (int) hidden->ne[1];
    const int T  = (int) hidden->ne[2];
    const ggml_cuda_kernel_launch_params lp(dim3(hc, T, 1), dim3(512, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(ple_gate_norm_f32, lp,
        (const float *) hidden->data,
        (const float *) w_query->data,
        (const float *) key->data,
        (const float *) v3->data,
        (const float *) w_conv->data,
        (float *) gated_dst->data,
        (float *) norm_dst->data,
        hc, eps1, scale_s, clamp_min, clamp_max, eps2);
}

// bit-exact with mul_mat_vec_f_small_k's per-type FMA order for T <= 8
template <typename W_t>
static __global__ void __launch_bounds__(64) ple_conv_silu_add_f32(
        const float * state,
        const float * x_norm,
        const W_t   * w,
        const float * gated,
        const float * hidden,
        float       * hist_dst,
        float       * dst,
        const int     C,
        const int     n_conv,
        const int     T,
        const int     dil,
        const int     n_dst,
        const int     tail_start,
        const int64_t hist_s2) {
    ggml_cuda_pdl_lc();

    const int tid = threadIdx.x;
    const int c   = blockIdx.x * 64 + tid;
    const int seq = blockIdx.y;
    if (c >= C) {
        return;
    }

    // only weights may be read before the PDL sync
    float w0, w1, w2, w3;
    if constexpr (std::is_same_v<W_t, nv_bfloat16>) {
#if defined(GGML_USE_HIP)
        const int * wi = (const int *) (w + (int64_t) c * 4);
        const int a0 = wi[0];
        const int a1 = wi[1];
        w0 = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&a0)[0]);
        w1 = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&a0)[1]);
        w2 = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&a1)[0]);
        w3 = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&a1)[1]);
#else
        const nv_bfloat162 * w2p = (const nv_bfloat162 *) (w + (int64_t) c * 4);
        const nv_bfloat162 a0 = w2p[0];
        const nv_bfloat162 a1 = w2p[1];
        w0 = __bfloat162float(a0.x);
        w1 = __bfloat162float(a0.y);
        w2 = __bfloat162float(a1.x);
        w3 = __bfloat162float(a1.y);
#endif
    } else if constexpr (std::is_same_v<W_t, half>) {
        const half2 * w2p = (const half2 *) (w + (int64_t) c * 4);
        const float2 a0 = __half22float2(w2p[0]);
        const float2 a1 = __half22float2(w2p[1]);
        w0 = a0.x; w1 = a0.y; w2 = a1.x; w3 = a1.y;
    } else {
        const float4 a = ((const float4 *) (w + (int64_t) c * 4))[0];
        w0 = a.x; w1 = a.y; w2 = a.z; w3 = a.w;
    }

    ggml_cuda_pdl_sync();

    // shared, not a per-thread array: dynamic indexing would spill that to local memory
    __shared__ float s_buf[20][64];
    const float * st_seq  = state    + (int64_t) seq * n_conv * C + c;
    const float * xn_seq  = x_norm   + (int64_t) seq * T * C + c;
    const float * gt_seq  = gated    + (int64_t) seq * T * C + c;
    const float * hd_seq  = hidden   + (int64_t) seq * T * C + c;
    float       * hs_seq  = hist_dst + (int64_t) seq * hist_s2 + c;
    float       * out_seq = dst      + (int64_t) seq * T * C + c;

    for (int j = 0; j < n_conv; ++j) {
        s_buf[j][tid] = st_seq[(int64_t) j * C];
    }
    for (int t = 0; t < T; ++t) {
        s_buf[n_conv + t][tid] = xn_seq[(int64_t) t * C];
    }

    for (int j = 0; j < n_dst; ++j) {
        hs_seq[(int64_t) j * C] = s_buf[tail_start + j][tid];
    }

    for (int t = 0; t < T; ++t) {
        const float x0 = s_buf[t][tid];
        const float x1 = s_buf[t + dil][tid];
        const float x2 = s_buf[t + 2 * dil][tid];
        const float x3 = s_buf[t + 3 * dil][tid];
        float conv_val;
        if constexpr (std::is_same_v<W_t, float>) {
            float v = 0.0f;
            v = fmaf(w0, x0, v);
            v = fmaf(w1, x1, v);
            v = fmaf(w2, x2, v);
            v = fmaf(w3, x3, v);
            conv_val = v;
        } else {
            float s0 = 0.0f;
            float s1 = 0.0f;
            s0 = fmaf(w0, x0, s0);
            s0 = fmaf(w1, x1, s0);
            s1 = fmaf(w2, x2, s1);
            s1 = fmaf(w3, x3, s1);
            conv_val = s0 + s1;
        }
        const float conv_act = ggml_cuda_op_silu_single(conv_val);
        const float g_val    = gt_seq[(int64_t) t * C];
        const float h_val    = hd_seq[(int64_t) t * C];
        out_seq[(int64_t) t * C] = __fadd_rn(h_val, __fadd_rn(g_val, conv_act));
    }
}

void ggml_cuda_op_ple_conv_silu_add(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * state,
        const ggml_tensor * x_norm,
        const ggml_tensor * w,
        const ggml_tensor * gated,
        const ggml_tensor * hidden,
        ggml_tensor       * hist_dst,
        ggml_tensor       * dst,
        int                 dil,
        int                 tail_start) {
    const int C      = (int) state->ne[0];
    const int n_conv = (int) state->ne[1];
    const int n_seqs = (int) state->ne[2];
    const int T      = (int) x_norm->ne[1];
    const int n_dst  = (int) hist_dst->ne[1];
    const int64_t hist_s2 = (int64_t) (hist_dst->nb[2] / sizeof(float));

    GGML_ASSERT(n_conv + T <= 20);
    const ggml_cuda_kernel_launch_params lp(dim3((C + 63) / 64, n_seqs, 1), dim3(64, 1, 1), 0, ctx.stream());
    if (w->type == GGML_TYPE_BF16) {
        ggml_cuda_kernel_launch(ple_conv_silu_add_f32<nv_bfloat16>, lp,
            (const float *) state->data, (const float *) x_norm->data, (const nv_bfloat16 *) w->data,
            (const float *) gated->data, (const float *) hidden->data,
            (float *) hist_dst->data, (float *) dst->data,
            C, n_conv, T, dil, n_dst, tail_start, hist_s2);
    } else if (w->type == GGML_TYPE_F16) {
        ggml_cuda_kernel_launch(ple_conv_silu_add_f32<half>, lp,
            (const float *) state->data, (const float *) x_norm->data, (const half *) w->data,
            (const float *) gated->data, (const float *) hidden->data,
            (float *) hist_dst->data, (float *) dst->data,
            C, n_conv, T, dil, n_dst, tail_start, hist_s2);
    } else {
        ggml_cuda_kernel_launch(ple_conv_silu_add_f32<float>, lp,
            (const float *) state->data, (const float *) x_norm->data, (const float *) w->data,
            (const float *) gated->data, (const float *) hidden->data,
            (float *) hist_dst->data, (float *) dst->data,
            C, n_conv, T, dil, n_dst, tail_start, hist_s2);
    }
}
