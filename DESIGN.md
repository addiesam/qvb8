# QVB8 Inference Engine: design

How the engine works and how each serving mode is built and set. The [README](README.md) says what it can do; this file says how.
Everything here is taken from the code in `src/`. A mode that is not tested is marked **not tested**.

Contents: [1. Architecture](#1-architecture) · [2. Key capabilities, in detail](#2-key-capabilities-in-detail) · [3. Serving modes](#3-serving-modes-what-each-one-does-and-how-to-set-it) · [4. Choosing a mode](#4-choosing-a-mode) · [5. Reference: requirements, install, options, speed](#5-reference) · [6. Extending the engine (plug-ins)](#6-extending-the-engine-plug-ins)

---

## 1. Architecture

```
 client (Cline, curl, any OpenAI client)
        |  HTTP /v1/chat/completions   (streaming, tool calls, <think>)
        v
 +-------------------------------------------------------------+
 |  router  (optional)  one URL over many servers              |
 |  scores each backend: load, saved prefixes, link speed      |
 +--------+------------------------+---------------------------+
          |                        |
          v                        v
 +------------------+     +------------------+
 | LLM server       | ... | LLM server       |    one process per card, or one process over many cards
 |  admission queue |     |                  |
 |  continuous      |     |                  |
 |  batching engine |     |                  |
 |  speculative     |     |                  |
 |  decoding plan   |     |                  |
 |  CUDA-graph step |     |                  |
 +--------+---------+     +------------------+
          |
          v
 +-------------------------------------------------------------+
 |  model adapter -> target (a model's own forward)            |
 |    weights : QVB8 / QVB8R packs, read as packed ids         |
 |    KV cache: paged certified ids (6..16 bits), read in place |
 |    state   : recurrent (Gated-DeltaNet) state, certified    |
 +-------------------------------------------------------------+
          |
   VRAM  <-->  host RAM (pinned, /dev/shm)  <-->  another machine (DRAM PC, stage worker)
```

| Layer | What it does | Code |
|---|---|---|
| Pack reader | reads a weight as packed ids plus per-row `(min, tau)`; the GPU restores `min + id * tau_s` in the kernel | `qv_band/formats/qvb8`, `qvb8r` |
| Backend | one class per kind of hardware: memory, streams, graphs, the kernels of each weight format | `qv_band/backends/` |
| Adapter / target | builds one model's forward and exposes the common `BatchTarget` surface | `qv_band/engine/adapter.py`, `models/` |
| Chat format | a model's reasoning and tool-call text (Qwen convention by default) | `qv_band/engine/chat_format.py` |
| Drafters | one plug-in per drafter, one table | `qv_band/decode/drafters/` |
| Batching engine | continuous batching: prompt chunks and one-token decodes in one batch, prompt-prefix reuse | `engine/target_engine.py` |
| Speculative layer | decides how many drafts to verify each step | `engine/spec.py` |
| Static decode | one token of every live request as one CUDA-graph replay | `engine/static_decode.py` |
| Server | OpenAI API, admission control (`--max-live`, `--max-queue`: full queue gives 429, long wait gives 503) | `ai_engine/servers/llm_server.py` (HTTP), `llm_model.py` (load, prompts), `llm_runtime.py` (batching) |
| Own decoder (TP) | the Qwen3.5 / 3.8 family on 1..N cards, one process per card: CUDA-graph steps, paged qvb8 KV, prefill on the ids | `run/tp_graph.py` (one request), `tp_batch.py` / `tp_batch_spec.py` (several), `engine/tp_service.py` |
| Router | one endpoint over LLM servers | `ai_engine/servers/router.py` |

---

## 2. Key capabilities, in detail

### 2.1 A full serving engine, not just a format

**One speculative-decoding layer for every model.** The drafter is a plug-in (section 6.3): DFlash / DFlash2 / DSpine, the DeepONet family drafter, n-gram, or any of them after n-gram (`n-gram_with_<name>`). A model that drafts for itself (the DSpark drafter inside Inkling's checkpoint) implements three calls:
`spec_propose` (draft k tokens), `spec_verify` (run the target over `[last] + drafts`, return the logits of every token) and `spec_keep` (keep the accepted prefix, roll the rest back).
The same plan serves one card, several cards in one process, one process per card, tensor-parallel groups and image prompts.

```
 step n:    last token  ->  drafter  ->  d1 d2 d3 d4 d5 d6 d7        (draft k tokens)
            target verifies [last d1 ... d7] in ONE forward
            accept while the target agrees with the draft:     d1 d2 d3 (x)  d4 rejected
            emit d1 d2 d3 + the target's own token at the first mismatch
 step n+1:  continue from there; the drafter follows the accepted prefix
```

*Which drafts are verified* is not fixed: draft j of a row survives with the product of the drafter's first j probabilities, and the verify rows go to the most likely drafts of any live request
while they still raise the expected tokens per second, using the card's **measured** step cost. Text the drafter predicts badly therefore costs no extra time.
Acceptance follows each request's sampling settings. At temperature 0 it is greedy: a draft is kept while it equals the target's own token, so the emitted text is the target's own greedy text. Above 0 it is speculative sampling: each draft is kept with probability min(1, p_target / p_draft) and a rejection draws from the residual distribution, so the output follows the target's own sampling distribution (temperature, top_k, top_p). One implementation (`engine/spec.py`) serves every engine. Tensor-parallel cards other than the first only verify; they run no drafter, and a sampled decision is made on the first card and broadcast, so the cards stay in step. A drafter that samples (Inkling-2-Mini's DSpark) draws its drafts from its own filtered distribution and hands it to the acceptance step, so sampled requests speculate as well.

**CUDA-graph decoding.** A model's per-request state normally grows (`torch.cat`), so a decode step is thousands of tiny kernel launches and the GPU waits for Python.
Here the state of every decoding request lives in fixed buffers, one row per slot, updated in place with positions in device tensors, so one step of all live requests is one graph replay.
The slots are sized at start from a measured prefill, so a long prompt still fits; a request whose context would pass the slot length stays on the eager path.

**OpenAI-compatible API.** `/v1/chat/completions` with streaming, JSON tool calls, the `<think>` channel and content-part lists (as sent by Cline). Several servers sit behind one router URL.

### 2.2 Zero-expansion operating VRAM

A weight is never expanded to bf16 in memory. A QVB8 row stores integer band ids at the row's own bit width plus `(min_s, tau_s)` once per row; the matmul kernel restores `min_s + id * tau_s` in fp32 inside the kernel, one fused multiply-add.
So the card holds the pack at its packed size, and only a tile is restored in registers at a time.

```
 bf16 weight   :  [ w w w w w w w w ]   16 bits each     54 GB for Qwen3.8-27B
 QVB8 row      :  [ i i i i i i i i ]   ~5-8 bits each   + (min_s, tau_s) per row
                         |
                         v   inside the kernel:  w^ = min_s + i * tau_s   (one FMA, fp32)
 QVB8R         :  the same ids, rANS-coded in row tiles (smaller, 13.6 GB at tau 2e-3), decoded on the GPU
```

QVB8R is smaller than QVB8 (same ids, entropy coded). Cutting a QVB8R table for tensor parallel is done in place from the coded stream (decoder states at the cut, no re-encoding); when a cut does not fit the tile grid a re-encode fallback is used.

### 2.3 Certified worst-case accuracy

Every restored weight satisfies `|w^ - w| <= tau`, checked after packing, element by element, and the largest error is recorded. A weight that cannot be packed smaller than its source at its tau stays dense.

- **No codebook:** each row is banded against a *virtual* codebook `c_i = mu_r + i * tau_s` with `tau_s = 2 tau`, so a weight is restored from its index alone.
- **The certificate is the number the GPU writes:** the kernel's `fmaf` was compared bit for bit with a true single-rounding fused multiply-add (Decimal arithmetic) over 2x10^5 trials.
- **Decode arithmetic stays in fp32:** computing `i * tau_s` in a narrow format can exceed tau by up to 1.95 tau once `i` passes 2^10, so only the final value is narrowed.
- **A floor:** any certified, randomly accessible representation needs at least `ceil(log2 N_tau)` bits per element (N_tau = the tau-covering number of the weights).
- **Both dtypes:** a pack is certified for fp16 and bf16; fp16 needs `escape_tables.json`, the few weights an fp16 decode must take from the stored originals.

The bound covers the compressed weights (and the KV cache and recurrent state, 2.6). It does not promise that answers are correct or identical to another implementation.

#### One weight form for every source format

The engine reads every weight in one form. For a weight `w` in band `b` with integer index `q`:

```
w = m_b + s_b · T(q)
```

A **band** is the group of weights that shares one offset `m_b` and one step `s_b`; `T` maps the index to a value. QVB8 is the case of a uniform `T(q) = q` with one band per row. The low-precision formats that models are published in fit the same form with `m_b = 0`, another band shape, and either a uniform `T` or the value table of a floating-point code.

| Format | Band | T(q) | m_b | s_b |
|---|---|---|---|---|
| QVB8 / QVB8R | one row | `q` (uniform) | row minimum | `2τ` (certified) |
| Int8 / int4 group (GGUF Q8_0 / Q4_0 convention) | 32 weights | `q` (uniform, signed) | 0 | absmax / 127 (Q8_0), absmax / 8 (Q4_0) |
| NVFP4 | 16 weights | E2M1 value table (16 values) | 0 | E4M3 block scale × per-tensor fp32 scale |
| MXFP8 | 32 weights | E4M3 value table | 0 | E8M0 scale (2^(e−127)) |
| Block FP8 | 128 × 128 block | E4M3 value table | 0 | fp32 block scale |

**Implemented:** QVB8 / QVB8R, and NVFP4, MXFP8 and block FP8 as one format, `qvbq`. The int8 / int4 group row shows the form only: the engine does not load GGUF files.

**How `qvbq` is served.** The checkpoint's own bytes are kept and each weight is decoded inside the matrix multiplication, `w[e, n, k] = CODE(q) · SCALE(s[e, n // GN, k // GK]) · f[e, n]`: `CODE` is E2M1, E4M3 or E5M2; `SCALE` an E4M3 byte (NVFP4, per 16), an E8M0 byte (MX, per 32) or fp32 (FP8 128 × 128, per channel or per tensor); `f` an optional fp32 per-row factor that holds NVFP4's per-tensor scale, so the gate and up rows of an expert can be concatenated without changing any value. The restored value equals the published value: the error against the quantised checkpoint is 0.

**What this gives.** One loader, one kernel family and one saved-state format serve every format, and a model can mix formats tensor by tensor. Inkling-2-Mini is served this way: its routed experts stay in their published NVFP4 / MXFP8 form, and the other matrices are QVB8 packs (τ = 1e-3). Code: `src/qv_band/formats/qvbq/` (`kernel.py` the on-the-fly matmul, `module.py` the linear / embedding / expert modules, including experts in host RAM). Paper: *Applying Certified L∞-Bounded Compression to LLM Serving*, Section 6, Table 4.

### 2.4 One card or mixed clusters

The code is not tied to a GPU generation: kernels exist for sm_70 (V100: register-blocked GEMV, WMMA attention, no bf16, no flash-attn) and sm_121a (GB10), and compile on first use for other cards.
What moves between machines is **data defined by numbers** (integer ids plus per-channel min and step), not by a kernel, so a prefix computed on a GB10 restores on a V100 with the same answer (section 3.10).
Cards of different sizes work in one pipeline: layers are placed by weight size and each card's free memory (`layer_plan.py`). Tested on a DGX Spark (GB10) and V100 cards only.

### 2.5 Every part of the model compressed

One packer and one loader (`run/weight_load.py`) serve every part: the decoder layers, MoE experts, the n-gram table, the vision tower and the DFlash drafter. A weight goes whole onto a card, as a tensor-parallel share, into host RAM, or stays in its file; how it is loaded does not change.

### 2.6 A KV cache that is certified, small, on-the-fly and shareable

```
 new tokens --> [ dense tail: < 256 tokens ] --(a block is full)--> seal: per (block, head) the fewest bits b in 6..16
                                                                     with |value - (min + id * step)| <= tau for EVERY value
                                                                          |
                                                                          v
                                    page pool on the card: 64-byte pages, a b-bit block takes b/8 of an 8-bit one
                                                                          |
 attention (decode and prefill) reads the ids in place:  k = min + id * step, inside the kernel; no dense copy
```

- **Certified for every value:** each 256-token block and head is sealed at the fewest bits (6 to 16) that keep every key and value within `--kv-tau-threshold` (0.2). No value escapes; the recurrent Gated-DeltaNet state is certified the same way. No token is dropped by eviction.
- **Small on the card:** closed blocks sit in a page pool at their exact width, with a table of where each block starts and how many bits it has. Qwen4-35B-A3B averages 6.15 bits per value (38% of bf16). When the pool is full, the oldest blocks move to host RAM; a request is never refused. Shapes are fixed, so the decode stays one CUDA-graph replay (`kv/codec.py`, `kv/pages.py`, `engine/static_decode.py`).
- **Prefill on the ids:** a prompt chunk attends one 8k-key stripe at a time: the stripe is decoded once from the ids, the kernel skips tiles no query needs and carries the softmax state from stripe to stripe (Triton on Ampere and newer, WMMA on the V100: `backends/cuda/sel_ids_attn.py`). The extra memory is about 20 MiB per card at any context length.
- **Shareable:** the sealed pages (ids, min, step, bits) are the only format, laid out per global head. A prefix moves between one card and a TP group and between machines without being encoded again (sections 3.4, 3.9, 3.10). The format version is in the transfer signature, so prefixes of another version are refused, never misread.

### 2.7 Built for production workflows

An agent (Cline, OpenCode) sends the whole history again every round. The engine stores the state at the end of every prompt and at its last whole-block boundary (LRU, byte budget); a later prompt that extends a stored one token for token prefills only the new text, and an identical resend samples from stored logits with no forward.
Older history moves to host RAM (`--kv-window`), so a long session keeps going. Admission control keeps a small card from being overloaded (`MAX_LIVE=1` on a 16 GB card).

---

## 3. Serving modes: what each one does and how to set it

Modes combine. Each is an independent choice of **where the weights live**, **how work is split**, and **where the KV and saved prefixes live**.

### 3.1 Single card

```
   request --> [ GPU 0:  all layers + KV ] --> answer
```

One process, one card, the whole pack in VRAM. Set: the launcher with no parallel flag.
`scripts/qwen_server.sh start`  /  16 GB card, 27B: the 13.6 GB QVB8R pack with `SMALL_CARD=1` (3.7).
**Best for** a model that fits. **Limit:** one request in the live batch on a 16 GB card.

### 3.2 PP: pipeline parallel (layers split over cards, one process)

```
   request --> [ GPU 0: layers 0..a ] --h--> [ GPU 1: layers a+1..b ] --h--> ... --> [ GPU N: last layers
                                                                                          + embedding, norm, lm_head,
                                                                                            drafter, request tensors ] --> answer
```

Each card holds a **contiguous range** of decoder layers; a layer's inputs are moved to its card and that card becomes current while the layer runs, so the model's forward is device-transparent.
**The last card is the main card.** Without a split given, the split balances weight bytes (the main card counts its non-layer weights too): same pack and same cards give the same split, printed at load.

Set: `--pipeline cuda:0,cuda:1` (cards in layer order) or `--pipeline auto` (every visible card); by hand `--pipeline-split s1,...` (first layer of cards 2..N); `--pipeline-reserve-mb` (default 2048) keeps memory free for activations and KV.
Example: `scripts/qwen4_server.sh start --pipeline auto`. PP is for Qwen4-35B-A3B, Inkling-2-Mini and Ripple-65B-Preview; the Qwen3.5 / 3.8 family splits over cards by TP (3.4).

**What it buys:** memory (a pack larger than one card loads). **What it does not buy:** speed for one message, because a token passes the layers in order. Measured with v1.5 on 2 x V100 (Qwen3.8-27B, about 110 tokens): single 16 s, PP 13 s.

### 3.3 DP: data parallel (a replica per card, one router)

```
                         +--> [ server A : GPU 0, whole model ] --+
   client --> router --> |                                        +--> answers
                         +--> [ server B : GPU 1, whole model ] --+
```

Each card runs the **whole model** in its own server (own port); the router chooses a backend for every request. For an LLM it scores backends by load and by **which one already holds the request's saved prefix**, and a prefix is copied to another backend only when copying is faster than recomputing (measured link speed).
Several servers on one machine share one RAM pool of prefixes with `--prefix-store shared` (3.9), so a document prefilled on card 0 is restored on card 1 and stored once.

Set: start the same launcher on each card (own `PORT`), then
```bash
python -m ai_engine.servers.router --port 8000 --backend a=http://localhost:8081 --backend b=http://localhost:8082
```
**What it buys:** requests per second (many users), not speed per message. **Limit:** each card must hold the whole model.

### 3.4 TP: tensor parallel (every layer split over cards)

```
                 token t (the SAME token on every card)
           +--------------------+--------------------+
           v                    v                    v
      [ GPU 0 ]            [ GPU 1 ]            ...
      heads 0..h/2         heads h/2..h               column-parallel: q, k, v, MLP up
      MLP part 0           MLP part 1                 (split by OUTPUT rows, no communication)
           |                    |
           +----- all-reduce ---+                     row-parallel: o_proj, MLP down
                      |                               (split by INPUT columns: a partial sum each)
                      v                               ONE all-reduce per block half
                 same logits on every card; card 0 answers
```

Every card works on the same token at the same time. A block's first projections are split by output rows (each card owns its heads or its part of the MLP); its last projection is split by input columns, then one all-reduce. Both splits are **exact for QVB8** because the certificate is per weight: a row carries its own `(min_s, tau_s, bit width)`, and a column range of a row is a fixed-width bit range, so every restored weight is still within tau.
For mixture-of-experts models the experts are split too (**expert parallel**): card r owns whole experts, every card routes all tokens, runs the pairs for its experts, and one reduce sums routed experts plus the shared branch.

Two implementations (a model adapter opts in):

| | threads (one process) | processes (`torchrun`, NCCL) |
|---|---|---|
| Set | `QV_TP_DEVICES=cuda:0,cuda:1` | `torchrun --nproc-per-node N -m ai_engine.cli.serve ...` (rank 0 serves HTTP) |
| All-reduce | thread barrier; cards share one GIL | NCCL, **inside the CUDA graph** |
| Speculative decoding | card 0 drafts, all cards verify | rank 0 drafts, followers only verify |

Pre-cut shares: `QV_TP_SHARD_WRITE=DIR` saves every share a process cuts, `QV_TP_SHARD_DIR=DIR` reads them back (a share whose source file changed stops the load with the reason).
A prefix of Qwen4-35B-A3B or Inkling-2-Mini is saved per global head, so it restores into any card count. The Qwen3.5 / 3.8 family keeps each rank's share in the machine's pool and restores into the same split.

**What it buys:** one message gets faster. Measured with v1.5 on 2 x V100, no P2P, Qwen3.8-27B (~110 tokens): single 16 s, **TP 7 s**. Card-to-card copies go through host memory on that board, so TP does not always beat one card for a model that fits one card.
**Qwen-family TP** (`ai_engine.cli.serve llm --tp`, launcher `scripts/qwen_server.sh` with `CARDS=N`): one process per card under `torchrun` (NCCL); `CARDS=1` is the same decoder on one card. Rank 0 runs HTTP and the queue and broadcasts each request to every card; decode runs as CUDA graphs with the drafter and exact verification. `--max-live 1` (default) is one conversation with the drafter; `--max-live N` decodes N conversations together. Each request's temperature, top_k and top_p apply; with a drafter, sampled requests use speculative sampling decided on card 0. To the router it is one replica (`GET /v1/pool/state`). Inkling-2-Mini and Qwen4-35B-A3B also run TP in one process (`QV_TP_DEVICES=cuda:0,cuda:1`) or one process per card.

```bash
MODEL=./models/Qwen3.8-27B_qvb8_1e-3_fp16 DRAFT=./models/Qwen3.8-27B-DFlash2_qvb8_2e-3_fp16 CARDS=2 scripts/qwen_server.sh start
```

### 3.5 TP + DP (groups of TP cards behind a router)

```
                          +--> [ TP group 1: GPU 0 + GPU 1 ] --+
   client --> router -->  |                                     +--> answers
                          +--> [ TP group 2: GPU 2 + GPU 3 ] --+
```

Each router backend is itself a TP server over its own cards: the router sees a TP server as **one replica**, so TP makes a message fast and DP adds users. Set: start one TP server per card pair with `CUDA_VISIBLE_DEVICES=0,1` and `2,3` on different ports, then the router as in 3.3. Not yet run on four cards (the test box has two); the pieces (TP server, router) are each tested alone.

### 3.6 PP over machines (one model, several machines)

```
   machine B (stage worker)                     machine A (main)
   [ layers 0..11 ] --h (TCP, one connection)--> [ layers 12..L + embedding, lm_head, drafter, scheduler ] --> answer
```

A stage worker runs layers `[a, b)` and keeps their cache; the main process runs the engine and replaces layer a's forward by **one round trip** (hidden states out, hidden states after layer b-1 back). Every cache action of the engine on a slot is repeated on the stage.
Transport (`stage_link.py`): one persistent TCP connection per neighbour; message = a small JSON header plus raw tensor bytes (nothing is pickled). A dead neighbour is detected in about a minute (keep-alive probes after 30 s, 3 unanswered = lost). Any error stops the requests in flight; there is no reconnect.

Set:
```bash
# on the other machine: runs layers 0 to 12 (Qwen4-35B-A3B)
python -m ai_engine.cli.serve llm-stage $MODEL --stage-port 8081 --stage-layers 0:12 --dtype bf16 --kv-cache qvb8
# on this machine: the rest
MODEL=$MODEL scripts/qwen4_server.sh start --pipeline host:8081,local --pipeline-split 12
```
The Qwen3.5 / 3.8 family uses `--pp` instead: one pipeline stage per machine and TP inside each (layers per stage: `QV_TP_PP_LAYERS=20,44`).
Set the same `QV_POOL_TOKEN` on both (without it the worker port is open to its network). The worker loads only its layers (`QV_LAYERS_HERE=a:b,only`); the other weights are never read. Run as a simulation (two processes on one card), not yet on two real machines.

### 3.7 DRAM: older KV, saved prefixes and the vision tower in host RAM

```
   VRAM:  [ weights ][ newest KV (window) ][ working buffers ]
   RAM :  [ older KV blocks ][ saved prefixes ][ vision tower ]      pinned host memory
```

Set (own decoder, the Qwen family): `--kv-window N` keeps the newest N KV positions per layer on the card and the older ones in this machine's host RAM; `SMALL_CARD=1` in `scripts/qwen_server.sh` also sets expandable memory segments, 64 MB weight chunks in prefill and a short drafter feature window, for a model that fills the card to the edge. `--vision-tower cpu` keeps the picture tower on the host.
Set (Qwen4-35B-A3B, Inkling-2-Mini): `--kv-host` (the KV blocks, the CUDA-graph KV and the indexer keys rest in pinned host RAM, read in place over PCIe), `--expert-host IDS`, `--prefix-store host`.
Measured on one V100 16 GB, Qwen3.8-27B qvb8r 2e-3 + DFlash2, `SMALL_CARD=1`: a 108k-token prompt in 302 s, then 18–19 tok/s on code and 14 on prose.

### 3.8 DRAM + disk: where the weights come from (weight tiers)

```
   tier      weights stream from                          RAM used
   vram      the card (only what does not fit streams)    none
   dram      pinned host RAM                              all streamed weights
   cache     the files; pages stay in the page cache      reclaimable by the kernel
   disk      the files; pages dropped after each read     least
   share:    shared = ONE host copy in /dev/shm for every server of the machine; own = one copy per server
```

Set: `QV_PLACE="*=dram:shared"` (per sub-model; `*` = the rest), or the launcher's `QV_STREAM_FROM` and `QV_STREAM_HOST_GB`. Nothing here writes to a disk. A second server attaches to the owner's `/dev/shm` buffers instead of reading the file.
For an **LLM expert model** that does not fit: `QV_EXPERTS=host` keeps the experts in host RAM with `QV_EXPERT_CACHE_GB` of them on the card.

### 3.9 DRAM PC as a prefix pool

```
   GPU machine A ----+
   GPU machine B ----+---- LAN ---->  DRAM PC: prefix store (plain Python, no GPU), mirrors every saved prefix, blake2b-checked
   GPU machine C ----+
```

- **Prefix store** (`ai_engine/servers/prefix_store.py`, standard library only): `python prefix_store.py --mirror http://host-b:8080 --budget-gb 6 --port 8082`. It polls each source and copies every prefix it does not hold; the router lists it with `--store pc=http://...` as a donor. Servers use `--prefix-store shared --prefix-backup http://pc:8082`, so their own pool can stay small.
- **Shared pool on one machine** (`--prefix-store shared`): a POSIX shared-memory arena in `/dev/shm` (RAM, never disk), registered with CUDA in each process. A prefix is stored once; readers get views and hold a lease until their request leaves.

### 3.10 Many machines, different cards (replicas + shared state)

```
   GB10 (Blackwell) ---+                    prefix computed on the GB10
   V100 box (Volta) ---+---- router ----    is COPIED to a V100 (hash-checked), restored, same answer
   DRAM PC ------------+
```

Every machine runs the whole model; one router URL in front; saved prefixes move between machines. The saved state is certified integer ids plus per-channel `(min, step)`; it is defined by the numbers, so any GPU can restore it.
A copy needs **the same transfer signature on both sides** (pack and tau, state tau, KV tau, KV residual, checkpoint grid, dtype, drafter) before one byte moves. The receiver publishes a prefix only after every piece arrived with a matching blake2b hash; a failed pull costs only the prefill it would have saved.

Set: each machine `scripts/qwen_server.sh start` (own port), then
```bash
python -m ai_engine.servers.router --port 8000 \
    --backend gb10=http://gb10:8080 --backend v100a=http://v100host:8080 --backend v100b=http://v100host:8081
```
Set the same `QV_POOL_TOKEN` on every server, the router and the store: export, piece, release and pull need it; without it they are open to the LAN.
Measured (Qwen3.8-27B, a 15,316-token prompt, GB10 to V100, Wi-Fi test link): V100 cold 40.2 s; after pulling the GB10's 12,288-token prefix, 10.3 s with an identical answer. Tested on these two GPU types only.

---

## 4. Choosing a mode

| Goal | Mode | Set with | Measured / status |
|---|---|---|---|
| Model fits one card | single | launcher | |
| Model too big for one card | PP (Qwen4, Inkling, Ripple) or TP (Qwen family) | `--pipeline auto` / `CARDS=2` | tested, 2 x V100 |
| Faster single message | TP | `CARDS=2 scripts/qwen_server.sh`, or `QV_TP_DEVICES` (Inkling, Qwen4) | 27B on 2 x V100: 7 s vs 16 s (v1.5) |
| More users at once | DP | one server per card + router | tested |
| Fast messages and many users | TP + DP | TP servers behind a router | not yet run on 4 cards |
| Long context on a small card | DRAM | `SMALL_CARD=1` / `--kv-window`; Qwen4: `--kv-host` | tested, V100 16 GB |
| Model bigger than VRAM | DRAM + disk | `QV_EXPERTS=host`, `--expert-host`, `NGRAM_DEVICE=disk` | tested for MoE |
| Many machines, one model | PP over machines | `llm-stage` + `--pipeline host:port,local`; Qwen family `--pp` | simulated (two processes on one card) |
| Many machines, many users | DP over machines | router across machines | tested, GB10 + V100 |
| Share saved state | DRAM PC | `prefix_store.py`, `--prefix-backup` | tested |

A model that cannot fit is **refused at start** with the numbers, instead of failing later.

---

## 5. Reference

### Requirements

- Linux, an NVIDIA GPU and its driver. Python 3.10+ (tested 3.12) and the packages in `requirements.txt` (tested versions pinned).
- **Tested build:** NVIDIA DGX Spark (GB10, sm_121, aarch64), Ubuntu 24.04, driver 580, CUDA 13.0, PyTorch 2.14. Its prebuilt CUDA kernels are in
  `src/qv_band/.prebuilt/sm_121a/`: no CUDA toolkit needed.
- **V100 (sm_70):** prebuilt kernels in `src/qv_band/.prebuilt/sm_70/` (PyTorch 2.14.1, CUDA 12.6), also no toolkit needed. CUDA 13 dropped sm_70, so a V100 needs CUDA 12.x.
- **How a bundled kernel is trusted:** each `.so` has a `.json` sidecar whose key is a hash of its sources, flags, arch and PyTorch version. The loader uses the bundled kernel only when the key matches (and the platform), otherwise it compiles for your GPU (`nvcc` needed) into `.ext_cache/`. Bundled: `qvb8_cuda`, `qvb8r_cuda`, `qvattn_cuda` for sm_70 and sm_121a, and `qv_v100_attn` for sm_70.
- **Other GPUs:** the kernels compile for your GPU on first use (a few minutes, `nvcc` required) into `.ext_cache/` and are reused. Only the GB10 and V100 are tested.
- **Compute dtype (`--dtype bf16|fp16`):** a GPU without bf16 (V100) emulates it slowly: run fp16. On A100, H100, RTX 30/40/50 and DGX Spark both work; test which is faster.
  The packs are certified for both, so every restored weight is within τ in either. fp16 tops out at 65504, so an activation can overflow in fp16 where bf16 would not.
- **`escape_tables.json`** (needed for fp16): each pack folder carries it next to `manifest.json`. An fp16 run without it stops at start-up; a bf16 run does not need it.
- **flash-attn** is optional: on Ampere and newer the causal prefill attention uses it when installed, otherwise PyTorch SDPA.

### Install

```bash
git clone https://github.com/addiesam/qvb8.git && cd qvb8
./install.sh        # creates .venv, installs PyTorch for your driver and the other packages, checks the GPU
```

Flash-attn (optional), built against your PyTorch: `pip install flash-attn==2.8.3.post1 --no-build-isolation`. With PyTorch 2.14 the sdist's `setup.py`
passes `-std=c++17`; replace it with `-std=c++20` before building. `FLASH_ATTN_CUDA_ARCHS` (for example `80` or `120`) limits the build to one GPU generation.

### Run a server

Each model family has a launcher; its header lists every setting. The default port is 8080 (`PORT=...`).

Qwen3.5 / Qwen3.8 / Looped-Qwen3.8 (one card; `CARDS=2` for two):

```bash
MODEL=./models/Qwen3.8-27B_qvb8r_2e-3_fp16 DRAFT=./models/Qwen3.8-27B-DFlash2_qvb8r_5e-3_fp16 scripts/qwen_server.sh start
```

Qwen4-35B-A3B (its MTP drafter is in the pack):

```bash
MODEL=./models/Qwen4-35B-A3B_qvb8_1e-3_n-gram_5e-3 scripts/qwen4_server.sh start
```

Ripple-65B-Preview:

```bash
MODEL=./models/Ripple-65B-Preview-QVB8-1e-3 DRAFT=./models/Ripple-65B-Preview-DFlash2-QVB8-5e-3 scripts/ripple_server.sh start
```

Inkling-2-Mini (its DSpark drafter is in the pack):

```bash
MODEL=./models/Inkling-2-Mini_qvb8_1e-3 scripts/inkling_server.sh start
```

Every launcher takes `start | stop | status | restart | log | startup`, and extra flags after them go to the server and win (for example `restart --no-think`).

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Write a haiku about rivers"}],"max_tokens":200,"stream":false}'
```

The server speaks the OpenAI chat API: streaming, tool calls (JSON), the reasoning (`<think>`) channel and content-part lists as sent by Cline and similar clients.
`scripts/chat.sh` is a terminal chat client (`/reset` new conversation, `/exit` leave; `URL=http://host:8080` for a server on another machine).

#### Several cards and machines

- **One machine, several cards:** Qwen family `CARDS=N scripts/qwen_server.sh start` (TP); Qwen4, Inkling, Ripple `--pipeline auto` (every visible card) or `--pipeline cuda:0,cuda:1` (in layer order; the last is the main card), or TP with `QV_TP_DEVICES`.
- **Several machines:** Qwen4: on the other box `python -m ai_engine.cli.serve llm-stage $MODEL --stage-port 8081 --stage-layers 0:12 ...`, here
  `--pipeline host:8081,local --pipeline-split 12`; the Qwen family: `--pp`. Set the same `QV_POOL_TOKEN` in both processes, otherwise the worker port is open to its network.
- **One URL over replicas:** `python -m ai_engine.servers.router --port 8000 --backend a=http://hostA:8080 --backend b=http://hostB:8080`.

### Supported options

GPU only; defaults are in the launcher.

- `--kv-cache qvb8` (certified compressed KV) or `bf16`; `--prefill-linear qvb8`.
- `--drafter dflash` (DFlash, DFlash2, DSpine: the kind is read from the drafter's config), `deeponet` (a DeepONet drafter folder; a family folder serves several targets), `mtp` (Qwen4's own), `dspark` (Inkling's own), `n-gram` and `n-gram_with_<drafter>` (Qwen4, Inkling, Ripple), or `--draft 0` for none. A model refuses a drafter it cannot use, at start, with the list. Without `--draft`, a block drafter drafts its whole block (DFlash: block size − 1, DeepONet: K); other drafters 8.
- `--pipeline`, `--pipeline-split`, `--pipeline-reserve-mb` (default 2048 kept free per card).
- `--kv-tau-threshold` (0.2): the certified KV bound. `--kv-window N`, `--kv-host`, `--expert-host IDS`, `--static-ctx N`: KV and experts in system RAM.
- `--tp` (with `torchrun`), `--max-live N`, `--tp-weights`, `--pp`: the own decoder on several cards.
- `--prefill-chunk N`: a smaller chunk makes a repeated prompt or the next chat turn cheaper; a larger one prefills a new long document faster.
- `--prefix-store gpu|host|shared`, `--prefix-shared-name`, `--prefix-shared-gb`: where saved prefixes live; `shared` is one `/dev/shm` pool for every server of the machine.
- `--max-live`, `--max-live-tokens`, `--max-queue`, `--queue-wait`: admission control (0 = no limit). A full queue answers 429, a wait past the limit 503, both with `Retry-After`.

### KV cache shared between machines and different GPUs

A prompt prefilled on one machine is restored on another machine with a different GPU instead of being computed again.

The saved KV is certified data: integer ids plus a per-channel (min, step), value = min + id × step, with a proven error bound τ. It is defined by the numbers, not by a GPU or a kernel, so any machine can restore it.

- **Small and exact:** the sealed pages as they are (6.15 bits per value on Qwen4-35B-A3B), with the same error bound on whatever hardware restores it, and for any card count.
- **Copied, not recomputed:** the receiver publishes a prefix only after every piece arrived and its blake2b hash matched.
- **Safe by signature:** both sides must report the same transfer signature (pack and τ, KV τ and format version, checkpoint grid, dtype, drafter) before a byte moves.
- **Cost-aware router:** a prefix is pulled only when copying is faster than recomputing, from the measured link speed.
- **The store needs no GPU:** a 16 GB PC running plain Python holds the copies (`--prefix-backup`).

Tested on two GPU types only (DGX Spark and V100). In v1.6.0: a 5382-token Qwen4 prefix from a DGX Spark was restored on a 2-card V100 TP server with nothing prefilled, and a 4503-token prefix went the other way. If you try yours, please report how it went in the GitHub issues.

**Measured (release v1.2.0, 2026-11-15):** Qwen3.8-27B (qvb8r, τ 2e-3, fp16), one prompt of 15,316 tokens, greedy, one run each; a GB10, one V100, a PC store and the router.
A functional check, not a benchmark; the network was a Wi-Fi test link.

| Step | Result |
|---|---|
| GB10 prefills the prompt (cold) | 19.8 s; the same prompt again, restored from its own pool: 4.9 s |
| V100, a different prompt of the same length (cold) | 40.2 s |
| V100 pulls the saved prefix (12,288 tokens, 496 MB) from the GB10 | 335 s at 1.5 MB/s on Wi-Fi (about 5 s at 1 Gb/s, calculated) |
| V100 answers the same prompt after the pull | restored 12,288 of 15,316 tokens, prefilled 3,028: 10.3 s, answer identical to the GB10's |
| Router, same prompt | sent to the V100 holding the prefix (14,336 tokens cached): 4.3 s |

### Speed

#### v1.6.0 (measured 2026-12, greedy, thinking off, one request; code / prose / math prompts)

| Machine | Model + drafter | Decode | Prefill |
|---|---|---|---|
| DGX Spark | Qwen4-35B-A3B qvb8 1e-3 + its MTP (`NGRAM_DEVICE=cuda`) | 47–49 / 34–39 / 47–55 tok/s | 128k-token prompt 1441 tok/s |
| DGX Spark | Qwen3.8-27B qvb8 2e-3 + DFlash2 | 32 / 11 / 22 tok/s | 38k-token prompt in 45 s |
| DGX Spark | Qwen3.8-27B qvb8 5e-4 + DFlash2 | 29.8 / 10.6 / 23.8 tok/s | 38k-token prompt in 45.5 s |
| DGX Spark | Looped-Qwen3.8-27B + DFlash2 | 19.6 / 7.8 / 18.0 tok/s | 38k-token prompt in 66 s |
| DGX Spark | Ripple-65B-Preview qvb8 1e-3 + DFlash2 | 15.7 / 4.5 / 13.0 tok/s | 32k-token prompt in 61 s |
| DGX Spark | Inkling-2-Mini qvb8 1e-3 + its DSpark | 32 tok/s (code) | |
| V100, one card | Qwen3.5-9B + DFlash | 65 / 31 / 59 tok/s | 32k-token prompt in 17.8 s |
| V100, one card | Qwen3.8-27B qvb8r 2e-3 + DFlash2, `SMALL_CARD=1` | 18–19 (code) / 14 (prose) tok/s | 108k-token prompt in 302 s |
| 2 x V100, TP | Qwen4-35B-A3B moe2e-3 + its MTP | 18–22 tok/s | 21.7k-token prompt 255 tok/s |

Code decodes faster than prose because the drafter guesses code better. Speculative decoding is verified by the full model; in our tests greedy output matched plain decoding, and where two tokens are an exact near-tie the choice can differ. One run each on idle machines: a check, not a benchmark.

---

## 6. Extending the engine (plug-ins)

The framework is written once: the server, admission, continuous batching, the speculative layer, the KV cache, prefix pools, the router and every parallel mode (single, PP, DP, TP, over machines). A model, a drafter or a kind of hardware plugs in through one small interface each. The framework never tests for a model name; what differs is data or an override.

```
                 ai_engine/servers  (llm_server  ->  llm_model  ->  llm_runtime)      one for every model
                                     |                 |
              chat format  <---------+                 +-------->  speculative layer (engine/spec.py)
     qv_band/engine/chat_format.py                                         |
                                                                           v
   model adapter  ------------------->  loader / target  <-------  drafter plug-in
   qv_band/models/<name>/adapter.py      (weights, KV, TP)          qv_band/decode/drafters/<name>
                                               |
                                               v
                                    backend  (qv_band/backends/<hardware>)
```

### 6.1 Add a model family

Write `src/qv_band/models/<name>/adapter.py` with a subclass of `ModelAdapter` (`qv_band/engine/adapter.py`) and `register()` an instance. Every `models/<name>/adapter.py` present is found at start; a package outside the tree can declare an entry point in the group `qv_band.models` instead. Set only what differs from the defaults:

| Member | What it says |
|---|---|
| `matches(config)` | this adapter serves this `config.json` (required) |
| `serve_defaults()` | its launch defaults (KV cache, prefill chunk, drafter, draft length, attention); a flag always wins |
| `build_skeleton(...)` / `install(...)` | how to build the model and which layer / cache kinds it uses (a Hugging Face module stack) |
| `build_target(...)` | a model with its own forward returns a `BatchTarget`; the server batches it with `engine/target_engine.py` |
| `tp_plan()` | how its tensors are cut for tensor parallel (`parallel/plan.TPPlan`) |
| `layer_ops(model)` | ops a kernel computes that read no packed weight (norms, short convolutions) |
| `model._qv_chat_format` | a `ChatFormat` subclass when its reasoning or tool-call text differs from Qwen's |

Everything else (server, batching, KV cache, pools, router, PP / DP / TP, machine stages) then works for it. A launcher is one more `scripts/<model>_server.sh` that names the pack.

### 6.2 Add a chat convention

Subclass `ChatFormat` (`qv_band/engine/chat_format.py`) and override what differs: `prepare_messages`, `split` (reasoning / answer), `parse_tool_calls`, `new_stream_gate` (a reply that opens its own `<think>`). The adapter sets it on the model. The server's stream, tool-call and reasoning code call only these methods.

### 6.3 Add a drafter

One module in `src/qv_band/decode/drafters/` and one line in its `TABLE`:

```python
NEEDS_CUDA = True             # no CPU path
NEEDS_DRAFT_MODEL = True      # --draft-model must name its folder

def default_k(draft_model):   # optional: drafts per step when --draft is not given
    return 7

def build(target, opts):      # target: model, pack, tok, use_cuda, device;  opts: draft_model, draft_pack, max_ctx
    return MyDrafter(...)     # reset / append / propose / fork (+ observe_features for hidden-state drafters)

# optional: TP = True and split_tp(drafter, tp, weights) to run in the tensor-parallel decoders
```

`--drafter <name>` and `--drafter n-gram_with_<name>` then work in every server mode; no decode loop or server code changes. The drafter is untrusted: a wrong draft costs speed, never output (the target verifies every token).

**The DeepONet drafter** (`drafters/deeponet/`) is an example. A family folder (`config.json` with `"format": "deeponet-drafter/family-1"`) holds a shared core and one adapter per target. At start the loader reads the target's `(hidden_size, num_hidden_layers, vocab_size)`, picks the entry with all three equal, maps its adapter and draft vocabulary in, and logs `DeepONet drafter: family <name> -> adapter <target>, layers [...]`. No match stops the start with the list of served targets. A single-target folder loads as before.

### 6.4 Add a kind of hardware

One `Backend` subclass in `src/qv_band/backends/<kind>/` (`backends/base.py` lists every method with the generic default): memory and streams, CUDA-graph-like capture, the plan and kernels of each weight format (`bind_linear`, `linear_plan`, `qvb8r_codec`, `restore_qvb8`, `warm_kernels`), and the fused small ops (norms, SwiGLU, RoPE). `backends.open(device)` picks the class from the device type once at start; the rest of the engine calls the backend and never tests for the hardware. A backend that lacks a fused op inherits the generic PyTorch one, so a new card runs first and gets faster as its kernels are added. Tested backends: CUDA (V100, GB10).

---

## Author

**Chi Ngai Sam** (Dr. Addie Sam on GitHub), independent researcher.

- Code: [github.com/addiesam/qvb8](https://github.com/addiesam/qvb8) · Models: [huggingface.co/addiesam](https://huggingface.co/addiesam)
- Support the work: [github.com/sponsors/addiesam](https://github.com/sponsors/addiesam)
- License: Apache-2.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE))
- Issues, bug reports and "it did not reproduce on my GPU" reports: GitHub issues. Tested GPUs are the DGX Spark (GB10) and V100 only; reports from other cards are welcome.

### Papers

1. *Certified L∞-Bounded Compression for AI Models, I: The Contract and the Virtual-Band Index.* Zenodo, 2026-10-30. [doi:10.5281/zenodo.23815007](https://doi.org/10.5281/zenodo.23815007)
2. *Certified L∞-Bounded Compression for AI Models, II: Compressing a Language Model's Weights, Key–Value Cache and Activations.* Zenodo, 2026-10-30. [doi:10.5281/zenodo.23816044](https://doi.org/10.5281/zenodo.23816044)
3. *Certified L∞-Bounded Compression for AI Models, III: Compressing the Model and the Trajectory: a Tau-Collocation ODE Solver for Compressed Diffusion and Video Models.* Zenodo, 2026-10-30. [doi:10.5281/zenodo.23816181](https://doi.org/10.5281/zenodo.23816181)
4. *Applying Certified L∞-Bounded Compression to LLM Serving: Portable Saved State, Shared Pools and Mixed-Generation GPUs.* Zenodo, 2026-11-16. [doi:10.5281/zenodo.24267208](https://doi.org/10.5281/zenodo.24267208)
5. *Certified L∞-Bounded Compression of Large Language Model Weights via On-the-Fly Piecewise Chebyshev Approximation.* [ResearchGate](https://www.researchgate.net/publication/408496032_Certified_L_infty-Bounded_Compression_of_Large_Language_Model_Weights_via_On-the-Fly_Piecewise_Chebyshev_Approximation)

Papers 1 and 2 describe the compression method (the contract, the Virtual-Band Index, weights, KV cache and activations); paper 4 describes the serving system in this file (saved state that moves between machines, shared pools, mixed-generation GPUs); paper 3 extends the method to diffusion and video models.

### Acknowledgements

This work was conducted entirely by the author personally, as a hobby in non-working hours, on the author's own devices. The ideas and mathematical formulation are the author's own, developed through discussion with AI models. The author also used an ensemble of frontier AI models, including the compressed model discussed in this series, to assist in writing the papers and implementing the code. All work and empirical measurements were carried out on the author's own machine.
