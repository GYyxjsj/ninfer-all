---
license: apache-2.0
library_name: ninfer
base_model: prism-ml/Ternary-Bonsai-2-9B
tags:
  - ternary
  - ninfer
  - qwen3.5
  - quantized
---

# Ternary-Bonsai-2-9B — NInfer artifact

This repository holds an NInfer-all artifact for **Ternary-Bonsai-2-9B** (PQ2_0 ternary),
converted from PrismML's GGUF. It loads and produces correct text with the
[`bonsai9b-hadamard-block`](https://github.com/GYyxjsj/ninfer-all/tree/bonsai9b-hadamard-block)
branch of NInfer-all.

**This is not a new model.** Nothing is retrained, distilled or merged. It is a format
conversion of an existing checkpoint, published so the 9B port can be reproduced.

## Provenance

| step | source | license |
|---|---|---|
| base weights | [`prism-ml/Ternary-Bonsai-2-9B`](https://huggingface.co/prism-ml/Ternary-Bonsai-2-9B) | Apache-2.0 |
| ternary GGUF | [`prism-ml/Ternary-Bonsai-2-9B-gguf`](https://huggingface.co/prism-ml/Ternary-Bonsai-2-9B-gguf) (`PQ2_0`, `MTP`, `Q8_0`) | Apache-2.0 |
| quantization | PrismML ternary quantization, 2.125 bits | — |
| conversion | NInfer-all converter, artifact container v3 | Apache-2.0 |
| engine | [`iamwavecut/ninfer-all`](https://github.com/iamwavecut/ninfer-all) @ `b38f001` + 9B port | Apache-2.0 |

Architecture follows Qwen3.5-9B: 32 layers (GDN linear attention interleaved with dense
attention), hidden 4096, 16 query / 4 KV heads, head_dim 256 with `partial_rotary_factor 0.25`,
vocabulary 248,320.

## Files

| file | size | notes |
|---|---|---|
| `bonsai2_9b_mtp_vision.ninfer` | 2.95 GB | MTP + vision, the artifact validated below |
| `bonsai2_9b_mtp_vision.ninfer.conversion.json` | 317 KB | conversion record: provenance, formats, per-tensor methods |
| `README.md` | — | this card |

SHA256 of `bonsai2_9b_mtp_vision.ninfer`:
`f1a3eef9c4bc18b0cec22300439ef82d2f8d30fd5a9043c23bdb0b9da016123f`

## Running it

Plain NInfer-all at `b38f001` **does** load this file, but produces garbled output: the engine
hard-codes a 1024-point Hadamard rotation while this artifact uses one 4096-point block
(`prism.hadamard.block_size = 4096`). Rotation is orthogonal, so nothing overflows and the
magnitudes look right — only the semantics are lost.

Use the port branch, and pass the block width:

```bash
NINFER_FORCE_KV_HEADS=4 NINFER_HADAMARD_BLOCK=4096 ./ninfer-serve \
  bonsai2_9b_mtp_vision.ninfer \
  --host 127.0.0.1 --port 8080 --device-profile off --spec none --host-cache-mib 1024
```

The block width is not recorded in the artifact: its container `metadata` is empty, so it cannot
be inferred and must be supplied. Omitting the variable returns the 1024-point basis and the
output is garbled again.

Minimum practical hardware: an 8 GB NVIDIA GPU. Measured on an RTX 5060 (8 GB, sm_120) with
CUDA 13.5.

## Validation

The port branch was validated on this exact file. `temperature=0`:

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

Known limitation: some byte-level inputs (`hello`, `####`, `abcdefgh`) begin with a U+FFFD pair
before recovering — a multi-byte UTF-8 character split across two tokens, emitted before the
continuation arrives. It is a detokenizer behaviour, not a weight or kernel problem.

## License

Apache-2.0, inherited from `prism-ml/Ternary-Bonsai-2-9B` and matching
`iamwavecut/ninfer-all`. The artifact is redistributed under the same terms as the checkpoint it
was converted from. Attribution to PrismML for the weights and to the NInfer-all contributors for
the engine and converter is retained in this card and in the port branch's `NOTICE`.
