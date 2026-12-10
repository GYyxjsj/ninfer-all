// Modified 2026-12-10 by GYyxjsj (https://github.com/GYyxjsj) for the
// Ternary Bonsai 2 9B port. See contrib/bonsai2-9b/README.md.
// Upstream: iamwavecut/ninfer-all @ b38f001. Apache-2.0; see LICENSE.
#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninfer::ops::detail {

void mtp_pack_fc_input_launch(const Tensor& embedding_norm, const Tensor& hidden_norm, Tensor& out,
                              cudaStream_t stream);

void mtp_split_attn_in_launch(const Tensor& attn_in, Tensor& q, Tensor& k, Tensor& gate, Tensor& v,
                              std::int32_t q_heads, std::int32_t kv_heads,
                              std::int32_t head_dim, cudaStream_t stream);

} // namespace ninfer::ops::detail
