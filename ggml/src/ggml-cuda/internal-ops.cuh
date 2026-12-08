#pragma once

#include "common.cuh"

// internal ops (custom ops without a function, see ggml_custom_4d)

bool ggml_cuda_internal_op_supported(const ggml_tensor * op);

// false if the node is not an internal op of this backend
bool ggml_cuda_op_internal(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cgraph * cgraph = nullptr, int node_idx = -1);

// Fused DFlash2 conv (side=0/1, K=2, vec4) + residual ADD + RMS_NORM + MUL(weight)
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
