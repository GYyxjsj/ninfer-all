---
license: apache-2.0
library_name: ninfer
pipeline_tag: image-text-to-text
base_model: prism-ml/Ternary-Bonsai-2-9B
tags:
  - ternary
  - 2-bit
  - ninfer
  - qwen3.5
  - hybrid-attention
  - vision
  - mtp
  - quantized
---

# Ternary-Bonsai-2-9B — NInfer-v3 artifact (MTP + vision)

An NInfer-all artifact for **Bonsai 2 Ternary 9B**, the 9B-class vision-language model from
PrismML with ternary transformer weights. Converted from PrismML's GGUF pack. Loads and produces
correct text with the
[`bonsai9b-hadamard-block`](https://github.com/GYyxjsj/ninfer-all/tree/bonsai9b-hadamard-block)
branch of NInfer-all.

**Nothing is retrained, distilled, merged with another model, or fine-tuned here.** This is a
container-format conversion of an existing checkpoint, published so the 9B port can be
reproduced and verified.

## What this file actually is

Three sources are packed into one `.ninfer` container, which is why the artifact carries
`text`, `vision` and `mtp` as separate components and why the name says `mtp_vision`:

| component | source | what it is |
|---|---|---|
| `text` | `Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf` | the 9B language model, ternary PQ2_0 weights |
| `mtp` | the same file — `blk.32.*` | the **MTP draft layer**, which PrismML ships *inside* the PQ2_0-MTP file, not beside it |
| `vision` | `Ternary-Bonsai-2-9B-mmproj-Q8_0.gguf` | the 0.62 GB vision tower, Q8_0 |
| config / tokenizer | `Qwen/Qwen3.5-9B` | architecture config, tokenizer, chat template |

The MTP head is not an extra adapter: PrismML's own model card says you load the `-MTP-` file
*instead of* the plain `PQ2_0`, not alongside it. The vision tower is a separate GGUF upstream and
is folded into the same container here.

## Provenance

| step | source | license |
|---|---|---|
| base architecture | [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B) | Apache-2.0 |
| model | [`prism-ml/Ternary-Bonsai-2-9B`](https://huggingface.co/prism-ml/Ternary-Bonsai-2-9B) — Bonsai 2 Ternary 9B | Apache-2.0 |
| weights | [`prism-ml/Ternary-Bonsai-2-9B-gguf`](https://huggingface.co/prism-ml/Ternary-Bonsai-2-9B-gguf) | Apache-2.0 |
| quantization | PrismML ternary, ~2.16 bits/weight (PQ2_0) | — |
| engine and converter | [`iamwavecut/ninfer-all`](https://github.com/iamwavecut/ninfer-all) @ `b38f001` + 9B port | Apache-2.0 |

## Architecture

Taken from the artifact's own `components.text.config`:

| field | value |
|---|---|
| architecture | `Qwen3_5ForCausalLM` (`model_type: qwen3_5_text`) |
| layers | 32 — **8 full attention + 24 linear attention** (GDN), 1 full every 4th |
| hidden size | 4096 |
| intermediate size | 12288 |
| attention heads | 16 query / 4 KV, `head_dim` 256 |
| linear-attention heads | 16 key × 128, 32 value × 128, conv kernel 4 |
| RoPE | `theta` 1e7, **`partial_rotary_factor` 0.25** (64 of 256 dims), `mrope_section` [11, 11, 10] |
| RMSNorm eps | 1e-6 |
| vocabulary | 248,320, untied embedding and LM head |
| context | 262,144 |
| parameters | ~8.95 B language model + ~0.46 B vision tower |

## Conversion

Recorded in the artifact itself (`provenance` and `methods` of the conversion log):

| field | value |
|---|---|
| converter | **`ninfer-v3`** |
| recipe | `bonsai2_9b_ternary` |
| container | NInfer artifact v3, manifest + payload, two-plane ternary storage |

Per-tensor methods and the resulting object formats:

| method | object format | tensors | where |
|---|---|---|---|
| `import_encoded` | `t2_g128_fp16` | 162 | the ternary language weights, taken from the GGUF as encoded |
| `import_encoded` | `gguf_q8_0` | 5 | the MTP draft layer |
| `grouped_absmax` | `q4_g64_fp16`, `q5_g64_fp16`, `q6_g64_fp16`, `q8_g32_fp16`, `bf16` | 54 / 54 / 1 / 2 / 406 | the vision tower |
| `cast_direct` | `fp32` | 48 | norms, `ssm_a`, and the linear-attention state path |

Ternary layout: values are grouped 128 at a time, one fp16 scale per group, and the artifact
stores all 2-bit codes for a row first and all scales after them (two planes). The weights are
stored rotated — `W · diag(s) · H` folded in at conversion time, one 4096-point block — and the
runtime applies the matching transform to activations.

## Files

| file | size | notes |
|---|---|---|
| `bonsai2_9b_mtp_vision.ninfer` | 2.95 GB | the artifact validated below |
| `bonsai2_9b_mtp_vision.ninfer.conversion.json` | 317 KB | full conversion record: provenance, methods, per-tensor sources, formats |

SHA256 of `bonsai2_9b_mtp_vision.ninfer`:
`f1a3eef9c4bc18b0cec22300439ef82d2f8d30fd5a9043c23bdb0b9da016123f`

## Running it

Plain NInfer-all at `b38f001` **does** load this file but produces garbled output: the engine
hard-codes a 1024-point Hadamard rotation, while the 9B recipe rotates one **4096-point** block
(`prism.hadamard.block_size = 4096`). Rotation is orthogonal, so nothing overflows and the
magnitudes look right — only the semantics are lost. Use the port branch and pass the block
width:

```bash
NINFER_FORCE_KV_HEADS=4 NINFER_HADAMARD_BLOCK=4096 ./ninfer-serve \
  bonsai2_9b_mtp_vision.ninfer \
  --host 127.0.0.1 --port 8080 --device-profile off --spec none --host-cache-mib 1024
```

`NINFER_HADAMARD_BLOCK` is mandatory. This artifact's container `metadata` is empty, so the block
width is not recorded anywhere inside the file and cannot be inferred. Omitting the variable
returns the 1024-point basis and the output is garbled again. `NINFER_FORCE_KV_HEADS=4`
distinguishes this 16 Q / 4 KV geometry from the 27B's.

Minimum practical hardware: an 8 GB NVIDIA GPU. Measured on an RTX 5060 (8 GB, sm_120) with
CUDA 13.5.

## Validation

End to end on this exact file, `temperature=0`:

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

Throughput on the RTX 5060: **114 tok/s** decode, **656–798 tok/s** prefill.

## Known limitations

- **Byte tokens that cannot form a character**: the vocabulary holds entries whose bytes never
  make a code point — id 151353 is `ª½`, whose byte-level decode is `0xaa 0xbd`, two continuation
  bytes with no lead byte. The model picks this token for `hello`, `####` and `abcdefgh`, and those
  bytes cannot be rendered as text, so the default publishes U+FFFD for each: `��`. This is the
  model's choice of token, not a decoder fault. `NINFER_UTF8_INVALID=drop` leaves the bytes out of
  the text instead, which reads cleanly; normal prompts never reach this path.
- MTP, vision and the speculative paths were **not** exercised in this port. The text path is what
  was validated; the container carries the other two components intact.
- The 4096-point block kernels use whole-block shared memory and synchronized butterflies, so they
  are slower than the native 1024-point warp-register kernel. Not on the 9B hot path.

## License

Apache-2.0, inherited from `prism-ml/Ternary-Bonsai-2-9B` (itself derived from
`Qwen/Qwen3.5-9B`, also Apache-2.0) and matching `iamwavecut/ninfer-all`. The artifact is
redistributed under the same terms as the checkpoint it was converted from.

Attribution: weights and quantization by **PrismML** (Bonsai 2 Ternary 9B); architecture by
**Qwen** (Qwen3.5-9B); engine, container format and converter by the **NInfer-all** project and
its contributors. This repository claims none of those. It contributes the NInfer port of the 9B
and the artifact conversion.
