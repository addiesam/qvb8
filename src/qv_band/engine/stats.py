"""Counters of one request's decode (steps, drafts, timings): what the server reports per request."""
from __future__ import annotations


class Stats:
    def __init__(self):
        self.steps = self.proposed = self.accepted = self.emitted = 0
        self.rebuilds = 0
        self.t_draft = self.t_verify = 0.0
        self.t_prefill = 0.0         # seconds from request start to the first token's logits
        self.n_prefill = 0           # prompt tokens that actually went through the model (prefix-cache hits excluded)

    @property
    def acceptance(self) -> float:
        return self.accepted / self.proposed if self.proposed else 0.0

    def report(self) -> str:
        return (f"steps={self.steps}  proposed={self.proposed}  "
                f"accepted={self.accepted} ({self.acceptance:.1%})  "
                f"tokens/step={self.emitted/max(1,self.steps):.2f}  "
                f"cache rebuilds={self.rebuilds}\n"
                f"draft {self.t_draft:.1f}s  verify {self.t_verify:.1f}s")
