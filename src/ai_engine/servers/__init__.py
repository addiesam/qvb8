"""Long-lived servers. Two kinds of model, two servers, written once for every model:

    llm_server.py      the LLM kind: chat and completions, streaming, continuous batching, KV and prefixes.
                       A model plugs in through models/<name>/adapter.py (qv_band).
    task_server.py     the task kind: every other model (image, edit, video, speech video, lip-sync, speech,
                       ASR, embedding, reranking). A model plugs in as a TaskModel (task.py) in
                       pipelines/models/<name>/task.py; image and video models start from DiffusionTask
                       (diffusion_task.py). The model never touches HTTP, the queue, /health or files.

Shared by both:
    jobs.py            one job at a time per card, in arrival order; job records, cancel, restore after a crash
    fields.py          request fields (numbers, text, base64, multipart), read the same way everywhere
    media_common.py    pictures from uploads, memory given back after every job
    router.py          one address in front of several servers of either kind
    *_ui.py, ui_common.py   the panels (presentation only)

A new model = one TaskModel (or LLM adapter) + one line in cli/serve.py. Nothing here implements inference.
"""
