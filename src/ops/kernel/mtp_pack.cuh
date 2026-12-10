// Modified 2026-12-10 by GYyxjsj (https://github.com/GYyxjsj) for the
// Ternary Bonsai 2 9B port. See contrib/bonsai2-9b/README.md.
// Upstream: iamwavecut/ninfer-all @ b38f001. Apache-2.0; see LICENSE.
#pragma once

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops {

inline constexpr int kMtpAttnRows = 14336;
inline constexpr int kMtpQRows    = 6144;
inline constexpr int kMtpKvRows   = 1024;

__global__ void mtp_pack_fc_input_kernel(const __nv_bfloat16* embedding_norm,
                                         const __nv_bfloat16* hidden_norm, __nv_bfloat16* out,
                                         std::int32_t rows) {
    const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= rows) { return; }

    const int token             = static_cast<int>(blockIdx.y);
    const std::int64_t in_idx   = static_cast<std::int64_t>(token) * rows + row;
    const std::int64_t out_base = static_cast<std::int64_t>(token) * (2 * rows);
    out[out_base + row]         = embedding_norm[in_idx];
    out[out_base + rows + row]  = hidden_norm[in_idx];
}

__global__ void mtp_split_attn_in_kernel(const __nv_bfloat16* attn_in, __nv_bfloat16* q,
                                         __nv_bfloat16* k, __nv_bfloat16* gate, __nv_bfloat16* v,
                                         std::int32_t tokens, std::int32_t q_rows,
                                         std::int32_t k_rows, std::int32_t gate_rows,
                                         std::int32_t v_rows) {
    const std::int64_t input_rows = static_cast<std::int64_t>(q_rows) + k_rows + gate_rows + v_rows;
    const std::int64_t idx = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t n   = input_rows * tokens;
    if (idx >= n) { return; }

    const int row             = static_cast<int>(idx % input_rows);
    const int token           = static_cast<int>(idx / input_rows);
    const __nv_bfloat16 value = attn_in[idx];

    if (row < q_rows) {
        q[static_cast<std::int64_t>(token) * q_rows + row] = value;
        return;
    }
    if (row < q_rows + k_rows) {
        const int local = row - q_rows;
        k[static_cast<std::int64_t>(token) * k_rows + local] = value;
        return;
    }
    if (row < q_rows + k_rows + gate_rows) {
        const int local = row - q_rows - k_rows;
        gate[static_cast<std::int64_t>(token) * gate_rows + local] = value;
        return;
    }

    const int local = row - q_rows - k_rows - gate_rows;
    v[static_cast<std::int64_t>(token) * v_rows + local] = value;
}

} // namespace ninfer::ops
