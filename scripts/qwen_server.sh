#!/usr/bin/env bash
# Qwen OpenAI-compatible server (Qwen3.5-0.8B / 9B, Qwen3.8-27B, Looped-Qwen3.8-27B): qvb8 or qvb8r target pack on the
# engine's own decoder (CUDA-graph steps, certified qvb8 KV), one card or several by tensor parallel (one process a card).
#   MODEL=/path/Qwen3.8-27B_qvb8_1e-3 DRAFT=/path/Qwen3.8-27B-DFlash2_qvb8r_2e-3 \
#     scripts/qwen_server.sh [start|stop|status|restart|log|startup] [extra serve flags]
#   MODEL=/path/Qwen3.5-9B_qvb8_1e-3 DRAFTER=deeponet DRAFT=/path/Qwen-DeepONet-Drafter-preview scripts/qwen_server.sh start
#   port 8080. Log: scripts/logs/Qwen.log, startup log: scripts/logs/Qwen.startup.log.
#   Extra flags come last, so they win (e.g. --no-think, --vision off, --prefill-chunk 4096).
# CARDS = processes, one a card (default 1). 2: every layer split over two cards (heads and MLP split), e.g. 2 x V100 for
#   the 27B. TP_WEIGHTS=1,1 sets each card's share.
# DRAFTER = dflash (default; also DSpine) or deeponet, with its folder in DRAFT. No DRAFT: no drafting.
# MAX_LIVE = conversations decoded together (default 1; one card of 16 GB with a 27B: keep 1).
# KV_WINDOW = KV positions per layer on the card (default 65536); older KV rests in host RAM, nothing is refused.
# DTYPE = fp16 (default; any card) or bf16 (Ampere and newer).
# SMALL_CARD=1: a model that fills the card to the edge (the 27B qvb8r 2e-3 on one 16 GB card): expandable memory
#   segments (so the drafter runs without a CUDA graph), 64 MB weight chunks in prefill, the drafter reads the prompt
#   features of the last 1024 positions (acceptance only, never the output), KV_WINDOW default 8192.
# Env: MODEL (required), DRAFT, DRAFTER, CARDS, TP_WEIGHTS, MAX_LIVE, KV_WINDOW, SMALL_CARD, CTX, MAX_OUT, DTYPE, PORT,
#      PYTHON (default: python)
NAME=Qwen; DEF_PORT=8080
launch() {
  : "${MODEL:?set MODEL to the target pack dir (qvb8 or qvb8r)}"
  export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" QV_STATE_TAU=1e-5
  local win=65536
  if [ -n "${SMALL_CARD:-}" ]; then
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True QV_DRAFT_GRAPH=0 QVB8R_CHUNK_MB=64 QV_DRAFT_CTX=1024; win=8192
  else export QV_DRAFT_GRAPH=1; fi
  local a=(--kv-window "${KV_WINDOW:-$win}" --max-live "${MAX_LIVE:-1}")
  if [ -n "${DRAFT:-}" ]; then a+=(--drafter "${DRAFTER:-dflash}" --draft-model "$DRAFT")
  else a+=(--draft 0); fi
  [ "${CARDS:-1}" -gt 1 ] && a+=(--vision-tower cpu)            # the picture tower on the host: the cards are full
  [ -z "${TP_WEIGHTS:-}" ] || a+=(--tp-weights "$TP_WEIGHTS")
  exec "${PYTHON:-python}" -m torch.distributed.run --standalone --nproc-per-node "${CARDS:-1}" -m ai_engine.cli.serve llm "$MODEL" --tp \
    --dtype "${DTYPE:-fp16}" --kv-cache qvb8 --kv-tau-threshold 0.2 --prefill-chunk 8192 --vision on \
    --host 0.0.0.0 --port "$PORT" ${CTX:+--ctx-size "$CTX"} ${MAX_OUT:+--max-output-tokens "$MAX_OUT"} "${a[@]}" "${EXTRA[@]}"
}
. "$(dirname "${BASH_SOURCE[0]}")/lib/serve.sh"
serve_main "$@"
