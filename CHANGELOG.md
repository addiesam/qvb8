# Changelog

## v1.6.2

- Multi-card servers stay up while idle: the first card sends a keepalive, and every group has one explicit limit.
- New `--tp-timeout S` (default 600): how long a card waits for another before it is taken for hung.

## v1.6.1

A bug-fix release. Packs, flags and saved prefixes are the same as in v1.6.0.

- Multi-card servers (tensor parallel and `--pp`) no longer stop after 30 minutes without a request. It did this by raising the timeout to a year; **v1.6.2 replaces that**.
- A follower card restores a saved prefix on its own backend's device instead of a hardcoded `cuda` one.

## v1.6.0

**The KV cache: certified for every value, smaller on the card, read directly in prefill.**

- **Certified for every value.** Each (256-token block, head) starts at 6 bits and adds one bit at a time, up to 16, until every key and value decodes within `--kv-tau-threshold` (default 0.2). In v1.5.1 a block that needed more than 8 bits was stored at 8 and only counted; now no value is outside the bound.
- **Smaller on the card.** Closed blocks live in a pool of 64-byte pages at their exact width: a 6-bit block takes 6/8 of an 8-bit one. On Qwen4-35B-A3B the cache averages 6.15 bits per value and the slot buffers dropped from 1.93 to 1.75 GiB. When the pool is full, the oldest blocks move to host RAM; a request is never refused. Shapes stay fixed, so CUDA graphs still work.
- **Prefill reads the ids.** Prompt chunks attend directly on the qvb8 ids, one 8k-key stripe at a time (Triton on Ampere and newer, a WMMA kernel on the V100). The extra memory is about 20 MiB per card at any context length.

| Prefill, Qwen4-35B-A3B | v1.5.1 | v1.6.0 |
|---|---|---|
| DGX Spark, 128k-token prompt | 746 tok/s, peak 6.75 GiB | **1441 tok/s, peak 4.39 GiB** |
| DGX Spark, 23.6k-token prompt | 1355 tok/s | **1876 tok/s** |
| 2 x V100 (TP), 21.7k-token prompt | 147 tok/s | **255 tok/s** |

| Decode, Qwen4-35B-A3B (MTP + n-gram drafts, one request) | v1.5.1 | v1.6.0 |
|---|---|---|
| DGX Spark, code / prose / math (`NGRAM_DEVICE=cuda`) | 33 / 21 / — tok/s | **47–49 / 34–39 / 47–55 tok/s**; chats with a picture about 51 tok/s |
| 2 x V100 (TP) | — | **18–22 tok/s** |

Faster decode comes from fused step kernels (fewer launches per step), a draft vocabulary of 98,304 tokens for the MTP head, the n-gram table on the card (`NGRAM_DEVICE=cuda`, +21 GB of card memory), skipping idle slots in the recurrent step and reading only live KV blocks in the indexer. The text matches the v1.5.1 output to rounding (KL 4e-3 against the original model).

- **One format for every card count.** A saved prefix is stored as each global head's certified pages, so it moves between one card and a TP group, and between machines. Tested over the network: a 5382-token prefix from a DGX Spark was restored on a 2-card V100 TP server with nothing prefilled, and a 4503-token prefix went the other way.
- The KV format version is in every prefix signature: prefixes saved by v1.5.1 are refused, never misread.

**One decoder owned by the engine for every model.**

- Qwen3.5 / Qwen3.8 / Looped-Qwen3.8 run on the engine's own CUDA-graph decoder on one card or on several (tensor parallel, one process per card). Qwen4-35B-A3B, Inkling-2-Mini and Ripple-65B-Preview run their own forward. The transformers (HF) decode path is removed, with about 9,500 lines of code.
- `scripts/qwen_server.sh` starts every Qwen-family model on 1 or more cards (`CARDS=2`); `qwen_tp_server.sh` is gone. `SMALL_CARD=1` sets up a model that fills the card to the edge, such as the 27B on one 16 GB V100: a 108k-token prompt ran there (302 s), at 18–19 tok/s on code and 14 on prose.
- Ripple-65B-Preview has its own forward with the certified KV on its 16 global layers: 15.7 / 4.5 / 13.0 tok/s (code / prose / math) on a DGX Spark, against 13.5 / 4.4 / 12.0 on the old path.
- Fewer launches per decode step (fused norms with their residual adds, one kernel for the attention tail and its merge, the KV write and length planned once per step). The text is token-identical to before.
- **Intel GPUs (preview):** the same Triton kernels run on an Intel iGPU through Intel's Triton (Qwen3.5-0.8B, about 5 tok/s, one or two requests at once, no CUDA graphs).

**Removed (no backward compatibility):** Qwen3.6-35B-A3B, SenseNova-Loop-9B, Nemotron-H; the HF decode path; `--tp-slots` (use `--max-live`), `--no-scheduler`, `--kv-remote` and `ai_engine.servers.kv_host`, `--kv-cold-block`, `--kv-gpu-reserve-mb`, `--kv-window auto`.

## v1.5.1

**Qwen4-35B-A3B** runs on the engine through its own model adapter (`qv_band/models/qwen4`). Every new mechanism is a shared framework part:

- **Sparse attention with an indexer** (`layers/sparse_attention.py`): each query reads at most 2,048 selected past tokens, so the attention cost per token is fixed.
- **Gated residual streams** (`layers/gated_residual.py`): the hidden state is 4 streams wide between blocks.
- **Hashed n-gram table** (`layers/ngram_embedding.py`): 20B weights as one qvb8 pack, one gather per token; in host RAM, on the card, or read from disk.
- **Its own MTP drafter**, bundled in the pack, inside the CUDA graphs.
- **Image input** (`--vision on`).
- **Tensor parallel**, **layer split** and **layers on another machine** work as for the other models.

**Long context on small cards: the KV and the indexer keys live in host RAM.**

- `--kv-host` now also covers the CUDA-graph decode. The closed KV blocks and the indexer keys rest in pinned host RAM and the same kernels read them in place over PCIe (`common/host_alias.py`). The result is bit-identical to the card-resident store, and the card does not grow with the context.
- Selected-token attention of a prompt chunk reads **only the tokens its queries selected** (the union per tile of queries, gathered once, dequantized as read). No step needs a dense copy of the context on the card; the tile follows the free memory.
- **qvb8 KV cache** (`--kv-cache qvb8`, all static decoders): per 256-token block and head the ids take **6 bits** when every element decodes within `--kv-tau-threshold`, else 8 bits. A block that even 8 bits cannot bring within tau is counted and printed (`N not certified`). The prefill line shows the share: `KV blocks 95% 6-bit, 4% 8-bit (tau 0.2)`. `QV_BAND_KV_BITS=8` gives the old 8-bit store.
- `--expert-host IDS`: the listed MoE experts (for example `0-12,128-140`) stay in pinned host RAM in every layer, so a MoE model fits cards smaller than its experts. Bit-identical to the same experts on the card.
- New flag `--static-ctx` (context of the CUDA-graph decode). The slots follow `--max-live`, the prefix store size is `--prefix-shared-gb`, and the prefix store counts host KV.
- One prefill progress line for every path (`common/prefill_log.py`).

**Qwen4-35B-A3B runs on 2 x V100 16 GB with 32 GB DRAM, with 500k+ context.**

**Example: Qwen4-35B-A3B on 2 x V100 16 GB** (tensor parallel, one process per card, 31 GB host RAM, `fp16` because a V100 has no bf16). It needs the pack whose experts are at tau 2e-3 ([Qwen4-35B-A3B_qvb8_1e-3_moe2e-3_n-gram_5e-3](https://huggingface.co/addiesam/Qwen4-35B-A3B_qvb8_1e-3_moe2e-3_n-gram_5e-3), 51.5 GB, `./qvb8 get qwen4-2e-3`); the n-gram table is read from disk:

```bash
export PYTHONPATH=$PWD/src HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export QV_NGRAM_DEVICE=disk QV_STATIC_RESERVE_GB=0.4      # n-gram rows read from the pack files; 0.4 GB kept free on a card for a prompt chunk
PACK=./models/Qwen4-35B-A3B_qvb8_1e-3_moe2e-3_n-gram_5e-3

# host RAM is capped at 26 GB here (about 22 GB used); drop systemd-run if you do not want a cap
systemd-run --user --scope -p MemoryMax=26G -p MemorySwapMax=0 \
torchrun --nproc-per-node 2 -m ai_engine.cli.serve llm $PACK --tp --device cuda --dtype fp16 \
  --host 0.0.0.0 --port 8080 --prefill-chunk 512 --prefill-linear qvb8 \
  --drafter mtp --draft 3 --vision off --think --max-live 1 \
  --kv-host --prefix-store host --prefix-shared-gb 3 --static-ctx 262144 \
  --expert-host 0-12,128-140
```

- `--expert-host 0-12,128-140`: 13 experts per layer on each card stay in host RAM; choose the ids by what your cards hold. On a larger card drop it; with a bf16 GPU use `--dtype bf16`.
- `--kv-host --static-ctx N`: N is the longest context of the CUDA-graph decode (a longer one decodes eagerly). Set N to what you need; host RAM grows with N.
- `scripts/qwen4_server.sh` takes the same options as `EXPERT_HOST`, `KV_HOST`, `STATIC_CTX`, `PREFIX_STORE`, `PREFIX_BUDGET_GB`, `DTYPE` (one process).

## v1.5.0

- **DeepONet drafter (preview): one small drafter for several models.** A speculative-decoding drafter trained with DeepONet: a shared core plus a thin adapter per target, all in one 142 MB folder that serves **Qwen3.5-0.8B, Qwen3.5-9B and Qwen3.8-27B**. The engine picks the adapter that fits the loaded model (by hidden size, layers and vocabulary); a model the folder does not serve is refused at start with the list. It reads the target's hidden states and drafts 7 tokens in one step (about 3 ms). **Drafting is O(1) in context length:** it only looks at the last few positions of the hidden states, with no attention over the context and no KV cache, so a 50k-token prompt costs the same to draft as a short one. Every token is still checked by the target, so the output is the target's own. Measured on 30 recorded Cline requests, greedy:

  | Target | Plain | n-gram | DeepONet | n-gram + DeepONet |
  |---|---|---|---|---|
  | Qwen3.5-0.8B | 50.8 tok/s | 57.0 tok/s (1.12x) | 58.3 tok/s (1.15x) | **68.2 tok/s (1.34x)** |
  | Qwen3.5-9B | 13.1 tok/s | 17.4 tok/s (1.33x) | 21.2 tok/s (1.62x) | **22.9 tok/s (1.75x)** |
  | Qwen3.8-27B | 5.2 tok/s | 6.0 tok/s (1.15x) | 6.9 tok/s (1.33x) | **7.2 tok/s (1.38x)** |

  One machine, one run each. On the 27B a dedicated DFlash2 drafter is still faster; on the 9B the DeepONet drafter was ahead. It is a preview: training is not finished.

  ```bash
  MODEL=./models/Qwen3.5-9B_qvb8_1e-3_fp16 DRAFTER=deeponet DRAFT=./models/Qwen-DeepONet-Drafter-preview \
    scripts/qwen_server.sh start          # v1.6.0: the own decoder drafts with deeponet (n-gram_with_deeponet was the old path)
  ```

- **A plug-in structure for new models and new algorithms.** Every model difference now goes through a small, named interface, and the framework (server, batching, speculative layer, KV cache, router, parallel modes) is written once:
  - **Model adapter** (`qv_band/models/<name>/adapter.py`): the facts of one model family (how to build it, which layer kinds, its TP cut, its defaults). The engine never tests for a model name.
  - **Chat format** (`qv_band/engine/chat_format.py`): how a model writes reasoning and tool calls. Qwen's convention is the default; Ripple and Inkling subclass it.
  - **Drafter plug-in** (`qv_band/decode/drafters/<name>`): one module per drafter (`build`, optional `default_k`, `split_tp` for tensor parallel). `n-gram_with_<name>` works for every drafter that can be copied per request. Shipped: `n-gram`, `dflash` (DFlash / DFlash2 / DSpine), `deeponet`, and `dspark` (a model's own bundled head).
  - **Backend** (`qv_band/backends/<hardware>`): one class per kind of hardware (memory, streams, graphs, kernels), chosen once at start.
  - The LLM server is split into three parts that any model shares: HTTP (`llm_server.py`), loading and prompts (`llm_model.py`), and the batching runtime (`llm_runtime.py`).

  How to add a model, a drafter or a backend: [DESIGN.md, section 6](DESIGN.md#6-extending-the-engine-plug-ins).
- **Looped-Qwen3.8-27B** (the sliderforthewin loop adapter on Qwen3.8-27B: layers 24–39 run T times, default T = 3) is a model adapter (`qv_band/models/looped_qwen`) on the 27B qvb8 pack, so it needs no code of its own: one card, tensor parallel, layer split, and replicas behind the router. Environment variable `QV_LOOP_PASSES` sets T; T = 1 gives the plain 27B output exactly. The plain 27B's DFlash2 drafter works on it: its taps follow the first visit of each layer. Greedy, T = 3:

  | Machine | No drafter | DFlash2 |
  |---|---|---|
  | GB10, one card | 4.6 / 4.8 tok/s | 10.4 / 17.8 tok/s |
  | 2x V100 16 GB, tensor parallel | 12.6 / 10.8 tok/s | 18.3 / 43.3 tok/s |

  The two numbers are a short explanation and a code task. On GB10 the output was identical to no drafter; on the V100s one near-tie word differed in the code answer, which also changes between runs without a drafter.
- **`--draft` default from the drafter:** when `--draft` is not given, a block drafter drafts its whole block (DFlash: block size − 1, DeepONet: K). The `.sh` launchers still set `DRAFT_K` explicitly.

There is no v1.4.0.

## Earlier

The notes of v1.3.x and before are in the git history of README.md. Some of their commands start models or scripts that v1.6.0 removed.
