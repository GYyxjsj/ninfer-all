# Bonsai 2 9B on NInfer

Port of the **Ternary-Bonsai-2-9B** (PQ2_0 ternary) artifact to NInfer-all, on top of
upstream commit `b38f001`. Upstream supports Ternary Bonsai 2 **27B** and **2.5 27B**; this
contribution makes **9B** load and produce correct text.

Supersedes nothing. Touches nothing outside the port. Every changed line is in this diff.

## Status

| | |
|---|---|
| Upstream base | `b38f001` — *fix(build): restore Pascal and Docker release jobs* |
| Artifact | `bonsai2_9b_mtp_vision.ninfer`, 2.95 GB, SHA256 `f1a3eef9c4bc18b0cec22300439ef82d2f8d30fd5a9043c23bdb0b9da016123f` |
| GPU | RTX 5060 (8 GB, sm_120), CUDA 13.5 |
| Text output | correct — see [Verification](#verification) |
| Decode | 114 tok/s |
| Prefill | 656–798 tok/s |

## The artifact

`bonsai2_9b_mtp_vision.ninfer` packs **three sources into one container**, which is why the
conversion log lists `text`, `vision` and `mtp` as separate components:

| component | source | what it is |
|---|---|---|
| `text` | `Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf` | the 9B language model, ternary PQ2_0 weights |
| `mtp` | the same file, `blk.32.*` | the MTP draft layer, shipped *inside* the PQ2_0-MTP file — PrismML's card says load it *instead of* the plain PQ2_0, not alongside it |
| `vision` | `Ternary-Bonsai-2-9B-mmproj-Q8_0.gguf` | the 0.62 GB vision tower, Q8_0 |
| config, tokenizer | `Qwen/Qwen3.5-9B` | architecture config, tokenizer, chat template |

Nothing is retrained or merged with another model. It is a container-format conversion of
PrismML's **Bonsai 2 Ternary 9B**, itself derived from **Qwen3.5-9B** with unchanged architecture.
Converter: `ninfer-v3`, recipe `bonsai2_9b_ternary`.

Geometry, read from the artifact's own `components.text.config`: 32 layers (24 linear attention,
8 full attention), hidden 4096, intermediate 12288, 16 Q / 4 KV heads with `head_dim` 256,
`partial_rotary_factor` 0.25 (64 of 256 dims rotated), `mrope_section` [11, 11, 10], vocabulary
248,320 with untied embedding and LM head, context 262,144.

Weights, as recorded per tensor: 162 ternary `t2_g128_fp16` (language), 5 `gguf_q8_0` (MTP),
54 `q4_g64_fp16` + 54 `q5_g64_fp16` + 1 `q6_g64_fp16` + 2 `q8_g32_fp16` + 406 `bf16` (vision),
48 `fp32` (norms, `ssm_a`, linear-attention state path).

Download: [HuggingFace](https://huggingface.co/GYyxjsj/Ternary-Bonsai-2-9B-NInfer-v3) ·
[model card](contrib/bonsai2-9b/MODEL_CARD.md)

## The problem

The engine produces fluent-but-empty output: residual stream healthy, no NaNs, logits
nearly uniform, no copy ability. Two independent bugs, both in the rotation basis.

### 1. Hadamard block width: 4096 vs 1024

`kHadamardTransformBlock` is hard-coded to 1024 in `src/ops/kernel/hadamard_transform.cuh`,
with `Normalizer = 0.03125 = 1/sqrt(1024)` — a normalized 1024-point Sylvester
Walsh–Hadamard transform.

The 27B recipe uses `HADAMARD_BLOCK = 1024`, so it matches. **The 9B recipe uses 4096**
(`prism.hadamard.block_size = 4096` in the source GGUF). The engine therefore treats the
4096-wide activation as four independent 1024-point blocks while the artifact stores one
4096-point rotation — two different bases. Rotation is orthogonal, so the norm is
preserved: the magnitudes look right and nothing overflows, but the semantics are scrambled.

Measured on embedding row 760 (`" France"`), dimensions 4/9/14/19:

| basis | values |
|---|---|
| 1024-point (what the engine did) | `-0.00116, 0.0008888, 0.01324, 0.003876` |
| 4096-point (what the artifact stores) | `-0.0103271, -0.0006852, 0.0243492, 0.0046136` |

Peak differs by 92.5 %. After the fix the engine reproduces the 4096-point row digit for digit.

### 2. Sign application order in the activation-side producers

The engine uses **two opposite conventions**, documented in `hadamard_transform.h`:

- forward (an activation feeding rotated weights): `y = W_r · FWHT(s ⊙ a)` — signs **before** the butterflies;
- inverse (restoring the embedding table): `e = s ⊙ FWHT(z)` — signs **after** the butterflies.

The new 4096-point embedding kernel follows the inverse order correctly. The `silu_mul` and
`sigmoid_mul` kernels initially did not: they multiplied by the signs after the butterflies,
i.e. the inverse form, in positions that need the forward form. That flipped the basis of the
SwiGLU branch and the attention output gate — again norm-preserving, semantics destroyed.

## What changed

Twenty files, +930 / −123. Nothing else.

**Generalized block width** (`NINFER_HADAMARD_BLOCK`, default 1024):

- `src/ops/kernel/hadamard_producers.cuh` — `embed_gather_t2_hadamard_block_kernel`,
  `silu_mul_hadamard_block_kernel`, `sigmoid_mul_hadamard_block_kernel`: whole block in
  shared memory, `log2(BlockSize)` butterfly levels, `1/sqrt(BlockSize)`, templated on `BlockSize`.
- `src/ops/kernel/hadamard_transform.cuh` — `hadamard_transform_block_kernel`, preserving the
  `SignsAfter` semantics of the 1024-point kernel.
- `src/ops/launcher/hadamard_transform.cu` — `hadamard_block_size()` reads the variable once;
  the four launchers dispatch to the block-width kernel when it exceeds 1024.
- `src/ops/wrapper/hadamard_transform.cpp` — `wide_hadamard_block()` disables the fused
  `rmsnorm_hadamard_5120` and `gated_rmsnorm_hadamard_d128` paths when the block exceeds 1024,
  so they fall back to plain norm + the general block transform.

**9B geometry** (the 9B is a third geometry the engine did not have — d256, 16 Q / 4 KV,
K=4096):

- `src/ops/gdn_gating_proj/bf16/*` — `Bf16Gdn9Geometry` (32 heads, hidden 4096, block N 64) and
  its dispatch.
- `src/ops/softmax_attention/dense/causal_cache/int8/small_t_dispatch.cpp`,
  `src/ops/softmax_attention/sources.cmake` — the small-T attention path for this geometry.
- `src/ops/wrapper/{attn_input_proj,gdn_gating_proj,gdn_input_proj}.cpp` — parameterized where
  5120/6144 was assumed.
- `src/models/qwen3_5/execution/text.cpp` — 9B parameterization on top of the existing paths.
- Tests: `tests/ops/linear/test_t2_a16.cpp` (7 new shapes incl. K=4096 and K=12288),
  `tests/ops/test_gdn_gating_proj.cpp`, `tests/ops/test_gdn_input_proj.cpp`, and their cmake
  registration.

**Optional UTF-8 policy** (`NINFER_UTF8_INVALID`, default unchanged):

- `src/models/qwen3_5/frontend/output_session.cpp` — `drop_invalid_utf8()` gates the three places
  that publish U+FFFD for a byte that cannot form a code point. The default still replaces, so
  every emitted byte stays accounted for; `drop` omits them. See [Known limitations](#known-limitations)
  for the token that triggers this.

## Build

Same as upstream, plus the block-width variable at run time.

```bash
# Linux / CUDA 13.x
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120a
cmake --build build -j --target ninfer-serve
```

See `scripts/run-serve.sh` for the exact invocation.

## Run

The artifact's manifest has an **empty `metadata` block**, so the block width is not recorded
in the file and cannot be inferred. It must be passed at run time:

```bash
NINFER_FORCE_KV_HEADS=4 NINFER_HADAMARD_BLOCK=4096 ./ninfer-serve \
  /models/bonsai2_9b_mtp_vision.ninfer \
  --host 127.0.0.1 --port 8080 --device-profile off --spec none --host-cache-mib 1024
```

- Without `NINFER_HADAMARD_BLOCK=4096` the engine falls back to the 1024-point basis and the
  output is immediately garbled again.
- The 27B artifacts need no variable: 1024 is the default, and the new kernels are only
  entered when the block exceeds 1024. The original quarter kernel is untouched.

## Verification

End-to-end, `temperature=0`:

| prompt | output |
|---|---|
| `The capital of France is` | ` Paris.` |
| `1 2 3 4 5` | ` 6 7 8 9 10 11` |
| `Water boils at` | ` 100°C at 1 atm.` |
| `If a train travels 60 km in 1.5 hours, its average speed in km/h is` | ` 40.` |
| `Translate 'good morning' into French:` | ` 'bonjour'` |
| `def fibonacci(n): … return` | ` fibonacci(n - 1) + fibonacci(n - 2)` |
| Chinese prompt | coherent |
| Apollo 11 paragraph (prefill via conv snapshot) | factually correct |
| 220-token generation | coherent, no drift |

Operator tests, on the 9B geometry:

- `ninfer_linear_t2_a16_test` — all shapes OK, including the seven new ones (K = 4096 and 12288).
- `ninfer_gdn_input_proj_test` — T = 1…33 all pass. T = 65…128 allocate host mirrors that this
  8 GB machine cannot hold; that is an environment limit, not a failure.
- `ninfer_gdn_gating_proj_test` — one bf16 tolerance boundary at `T=1`, `g[19]`: `-1.65115` vs
  `-1.64814`, 0.18 %. Not a functional failure.

Embedding reconstruction, independent of the engine: the whole five-token tile for
`"The capital of France is"` gives peak `0.17891` / rms `0.01206` against the engine's
`0.1787` / `0.01195` — 0.12 % and 0.94 %, inside bf16 rounding.

## Known limitations

- **Byte tokens that cannot form a character.** The vocabulary holds entries whose bytes never
  make a code point: id 151353 is `ª½`, whose byte-level decode is `0xaa 0xbd` — two continuation
  bytes with no lead byte in front of them. A model that picks this token (the 9B does for
  `hello`, `####`, `abcdefgh`) emits bytes that no decoder can turn into text, and the default
  publishes U+FFFD for each of them, which reads as `��`.

  This is the model's choice of token, not a decoder fault. Upstream's replacement is deliberate:
  it keeps every emitted byte accounted for, which is what makes the token prefix exact.
  `NINFER_UTF8_INVALID=drop` leaves those bytes out of the text instead — `hello` then reads
  `\n</think>\n\n你好！我是 Qwen3.5` with no replacement characters — at the cost of a text offset
  no longer mapping to a token boundary. Normal prompts never reach this path, and the default is
  unchanged.
- The block-width kernels use whole-block shared memory and `log2(BlockSize)` synchronized
  butterflies. They are materially slower than the native warp-register 1024-point kernel. A
  `template <class Plan>` generalization of `hadamard_1024_butterfly` that keeps the register
  layout is the better long-term shape; this diff favours a small, reviewable change.
- Fused `rmsnorm_hadamard` is disabled whenever the block exceeds 1024. For 4096 it costs one
  extra pass; it is not on the hot path for 9B (which never reached the fused width anyway).

## Source GGUF facts

Recovered from `prism-ml/Ternary-Bonsai-2-9B-gguf`, used to confirm every convention above:

- `prism.hadamard.block_size = 4096`
- `prism.hadamard.axis = input-last-dimension`
- `prism.hadamard.transform = normalized-sylvester-walsh-hadamard`
- `prism.hadamard.sign_values` — 16384 × ±1, element-for-element identical to the artifact's
  `auxiliary/000000` (4096) followed by `auxiliary/000001` (12288). Zero mismatches.
- `prism.hadamard.inverse_weight_names = ['token_embd.weight']` — the only inverse; the other
  201 tensors (`output.weight`, `attn_q/k/v/output`, `attn_qkv`, `attn_gate`, `ssm_out`,
  `ffn_gate/up/down`) are forward.
- `gdn_v_grouped = True`
- `rope.dimension_count = 64`, `rope.dimension_sections = [11, 11, 10, 0]` — matches
  `partial_rotary_factor 0.25` and `mrope_section [11, 11, 10]` in the artifact config. The
  engine's config parsing and RoPE width are correct.
- PQ2_0 row layout in the GGUF: per 128 values, a 2-byte fp16 scale **first**, then 32 bytes of
  ternary codes. The engine's artifact rewrites this into two planes.
- The converter stores RMSNorm weights as `w − 1` (`output_norm` reads ≈2.24 in the GGUF,
  ≈1.14 in the artifact); the engine's `1 + w` is correct.

## License

Apache-2.0, as upstream. This branch is a fork of
[iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all) and continues to carry
its `LICENSE`, its history and its `CONTRIBUTORS.md`. Modified files carry a notice at the top
stating the change, per Apache-2.0 §4(b). See `NOTICE`.

The artifact is a conversion of PrismML's `Ternary-Bonsai-2-9B` and is published separately;
see its model card for that license.

## 2026-12-10 metadata and MTP update

- Read artifact metadata `hadamard_block_size` (1024 or 4096) during model loading.
- Split the MTP packed projection using model head geometry rather than fixed 27B widths.
- The refreshed model records block size 4096 and chat EOS ids `[248044,248046]`.
- Refreshed artifact SHA-256: `fe66e131fccbf5f7ea8092d68154975baa5378e5f9208c493a35943470829a4a`.
- Windows local serving was checked with the existing compatible binary, 32768 context,
  Bearer authentication, non-streaming and streaming requests, and the rank-1 AtomicChat
  adapter at scale 1. Keep `NINFER_HADAMARD_BLOCK=4096` for that existing binary.
- The source update has not completed a full C++/CUDA rebuild or integrated regression
  run. The CNB publication host has no CUDA compiler. Do not interpret artifact upload
  or `git diff --check` as a successful source build.
- Ordinary decode measured about 114 token/s; one MTP draft=1 run measured about
  144.5 token/s with 92/162 acceptance. The repeated comparison remains incomplete.
