#!/usr/bin/env bash
# Qwen4-35B-A3B OpenAI-compatible server: qvb8 pack (linears + experts + the n-gram table), the model's own forward
# (Gated DeltaNet + sparse attention, 4 gated-residual streams, n-gram embedding), the checkpoint's own MTP drafter
# (bundled in the pack: no separate drafter), CUDA-graph decoding on fixed request slots.
#   MODEL=/path/Qwen4-35B-A3B_qvb8_1e-3_n-gram_5e-3 scripts/qwen4_server.sh [start|stop|status|restart|log|startup] [extra flags]
#   port 8080. Log: scripts/logs/Qwen4.log, startup log: scripts/logs/Qwen4.startup.log.
#   Extra flags come last, so they win (e.g. --draft 0 for no drafter, --no-think).
# Cards: about 32 GB on the card + 22 GB host RAM (the n-gram table); bf16 (Ampere and newer).
#   The n-gram table (21 GB) stays in host RAM by default (NGRAM_DEVICE=cpu): its rows are fetched while the card runs
#   layer 0. NGRAM_DEVICE=cuda: on the card (+21 GB VRAM); NGRAM_DEVICE=disk: read from the pack files (~2.7 GB of RAM).
#   Tensor parallel, threads (one process): QV_TP_DEVICES=cuda:0,cuda:1 (heads split, experts split, the n-gram table
#     split by rows; card 0 drafts). One process per card: torchrun --nproc-per-node 2 -m ai_engine.cli.serve llm ... .
#   Layer split: add --pipeline cuda:0,cuda:1 [--pipeline-split 20] (decode then runs without CUDA graphs).
#   Layers on another machine: --pipeline HOST:PORT,local --pipeline-split 20 here; there:
#     python -m ai_engine.cli.serve llm-stage $MODEL --stage-port PORT --stage-layers 0:20 --dtype bf16 --kv-cache qvb8
#     (the same QV_POOL_TOKEN on both machines; decode then runs without CUDA graphs).
#   TP and both layer splits were run in a simulation (two ranks / processes on one card), not yet on two real cards.
# Small cards (all off by default; each is a server flag, see ai_engine/cli/kv_offload.py):
#   EXPERT_HOST=0-12,128-140  these experts (global ids) stay in pinned host RAM, read over PCIe by the fused kernel
#   KV_HOST=1                 the KV blocks, the static decode KV and the indexer keys rest in pinned host RAM
#   STATIC_CTX=262144         tokens per CUDA-graph slot (default 32768; a longer context decodes eagerly)
#   PREFIX_STORE=host         saved prefixes in host RAM;  PREFIX_BUDGET_GB=3  their size (--prefix-shared-gb)
#   DTYPE=fp16                the model dtype (default bf16; a V100 needs fp16)
#   DRAFT_VOCAB=98304         the MTP head drafts from the 98,304 most likely tokens (0: the whole vocabulary)
#   KV_POOL_BITS=7            card KV pages sized for this mean width (6..16 bits; the measured mean is about 6.2)
# Env: MODEL (required for start), DRAFTER (default n-gram_with_mtp: copied drafts extend the MTP's; mtp with
#      DRAFT_K=3 is a little faster on new prose), DRAFT_K (drafts per step, default 3), MAX_MEM (GB, default 80), CTX (default:
#      the model's context), MAX_LIVE (4), MAX_QUEUE (32), QUEUE_WAIT (600), PORT, PYTHON (default: python)

NAME=Qwen4; DEF_PORT=8080
launch() {
  : "${MODEL:?set MODEL to the Qwen4-35B-A3B qvb8 pack dir}"
  export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
  export QV_NGRAM_DEVICE="${NGRAM_DEVICE:-cpu}" QV_KV_POOL_BITS="${KV_POOL_BITS:-7}" QV_DRAFT_VOCAB="${DRAFT_VOCAB:-98304}"
  exec "${PYTHON:-python}" -m ai_engine.cli.serve llm "$MODEL" \
    --host 0.0.0.0 --port "$PORT" --device cuda --max-memory-gb "${MAX_MEM:-80}" ${CTX:+--ctx-size "$CTX"} \
    --kv-cache qvb8 --kv-tau-threshold 0.2 --kv-shadow 0 --prefill-chunk 12288 --prefill-linear qvb8 --drafter "${DRAFTER:-n-gram_with_mtp}" --draft "${DRAFT_K:-3}" \
    --vision on --think \
    --max-live "${MAX_LIVE:-4}" --max-queue "${MAX_QUEUE:-32}" --queue-wait "${QUEUE_WAIT:-600}" \
    ${EXPERT_HOST:+--expert-host "$EXPERT_HOST"} ${KV_HOST:+--kv-host} ${STATIC_CTX:+--static-ctx "$STATIC_CTX"} \
    ${PREFIX_STORE:+--prefix-store "$PREFIX_STORE"} ${PREFIX_BUDGET_GB:+--prefix-shared-gb "$PREFIX_BUDGET_GB"} \
    --dtype "${DTYPE:-bf16}" "${EXTRA[@]}"
}
. "$(dirname "${BASH_SOURCE[0]}")/lib/serve.sh"
serve_main "$@"
