"""The language-model server and what sits around it.

    llm_server.py      chat and completions, streaming, continuous batching, KV and prefixes; a model plugs in
                       through qv_band/models/<name>/adapter.py
    router.py          one address in front of several servers
    prefix_store.py    copies of saved prompt prefixes for other machines (the DRAM PC)
"""
