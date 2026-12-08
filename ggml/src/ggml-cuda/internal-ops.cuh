#pragma once

#include "common.cuh"

// internal ops (custom ops without a function, see ggml_custom_4d)

bool ggml_cuda_internal_op_supported(const ggml_tensor * op);

// false if the node is not an internal op of this backend
bool ggml_cuda_op_internal(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cgraph * cgraph = nullptr, int node_idx = -1);

bool ggml_cuda_internal_dflash2_conv_add_rms_norm_mul_supported(
        const ggml_tensor * conv,
        const ggml_tensor * add,
        const ggml_tensor * rms,
        const ggml_tensor * mul);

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
        bool                alias_inputs);

// Fused Layer-1 PLE gate + norm chain:
//   query = rms_norm(hidden) * w_query
//   s = sum_rows(key * query) * scale_s
//   gate = sigmoid(sgn(s) * sqrt(clamp(|s|, clamp_min, clamp_max)))
//   gated = v3 * gate
//   norm_dst = rms_norm(gated) * w_conv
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
        float               eps2);

// Fused Layer-1 PLE conv state update + dilated causal conv + silu + residual adds:
//   hist_dst = tail(concat(state, x_norm, dim=1))
//   dst = hidden + (gated + silu(dw_conv_dil(concat(state, x_norm), w)))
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
        int                 tail_start);
