#!/usr/bin/env bash
# Run the Ternary Bonsai 2 9B artifact on NInfer-all.
#
# The block width is not recorded in the artifact (its container metadata is empty), so it
# must be passed here. Without it the engine falls back to the 1024-point Hadamard basis and
# the output is garbled.
set -euo pipefail

MODEL="${1:-/models/bonsai2_9b_mtp_vision.ninfer}"
SERVE="${SERVE:-./ninfer-serve}"
PORT="${PORT:-8080}"

# NINFER_FORCE_KV_HEADS=4 selects the 16 Q / 4 KV geometry: the engine distinguishes it from
# the 27B's 16 / 2 only by this variable.
# NINFER_HADAMARD_BLOCK=4096 matches prism.hadamard.block_size in the source GGUF.
# --host-cache-mib keeps the host KV budget small enough for an 8 GB card.
exec env \
  NINFER_FORCE_KV_HEADS=4 \
  NINFER_HADAMARD_BLOCK=4096 \
  "$SERVE" "$MODEL" \
    --host 127.0.0.1 \
    --port "$PORT" \
    --device-profile off \
    --spec none \
    --host-cache-mib 1024
