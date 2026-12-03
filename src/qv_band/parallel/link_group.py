"""A TPGroup over plain TCP (run/stage_link), for ranks that cannot share a torch process group (QV_TP_XNODE=link).

torch's own gloo needs the same rendezvous on every rank, and that changes between torch versions: 2.14 waits for the
key "1" where 2.15 writes "rank_1", so such machines never meet. Here every other rank dials rank 0 (only
rank 0 listens, on MASTER_ADDR:MASTER_PORT; a Windows machine needs no open port), rank 0 adds the ranks' parts in
rank order in fp32 and sends the total back: every rank gets the same bits.

Each rank is one link, also for cards of the same machine. Rank 0's network carries everything, so this is for a few
small ranks; matching machines are faster with nccl or gloo.
Every rank must present QV_POOL_TOKEN. TLS as for every machine link (QV_TLS_*); without it the traffic is not encrypted.
"""
from __future__ import annotations

import hmac
import json
import os
import time

import torch

from qv_band.backends.device import host_step
from qv_band.parallel.group import TPGroup
from qv_band.run.stage_link import StageLost, accept, listen, Link


class LinkGroup(TPGroup):
    def __init__(self, rank: int, world: int, links: dict):
        super().__init__(rank, world)
        self.links = links                       # rank 0: {rank: Link}; others: {0: Link}

    @classmethod
    def from_env(cls, timeout: float = 600.0) -> "LinkGroup":
        rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
        host, port = os.environ["MASTER_ADDR"], int(os.environ["MASTER_PORT"])
        token = os.environ.get("QV_POOL_TOKEN", "")
        if not token:
            raise RuntimeError("QV_TP_XNODE=link: set the same QV_POOL_TOKEN on every rank")
        end = time.time() + timeout
        if rank:
            while True:
                try:
                    link = Link.connect(f"{host}:{port}")
                    break
                except StageLost:                # rank 0 is not up yet
                    if time.time() > end:
                        raise
                    time.sleep(1.0)
            link.call("hello", {"rank": rank, "world": world, "token": token})
            return cls(rank, world, {0: link})
        srv, links = listen(port, host), {}
        try:
            while len(links) < world - 1:
                srv.settimeout(max(1.0, end - time.time()))
                try:
                    link = accept(srv)
                except TimeoutError:
                    missing = [r for r in range(1, world) if r not in links]
                    raise RuntimeError(f"[tp] ranks {missing} did not connect to {host}:{port} in {timeout:.0f}s") from None
                try:
                    link.sock.settimeout(10.0)   # a stranger that connects and says nothing must not block the others
                    op, f, _ = link.recv()
                    r = f.get("rank")
                    if (op != "hello" or not hmac.compare_digest(str(f.get("token", "")).encode(), token.encode())
                            or f.get("world") != world or r in links or r not in range(1, world)):
                        raise StageLost("refused")
                    link.sock.settimeout(None)
                    link.send("ok")
                    links[r] = link
                    print(f"[tp] rank {r} connected from {link.peer} ({len(links) + 1} of {world})", flush=True)
                except (StageLost, AttributeError, TypeError):
                    link.close()
        finally:
            srv.close()
        return cls(0, world, links)

    def _take(self, r: int, op: str):
        got, _, t = self.links[r].recv()
        if got != op:
            raise StageLost(f"rank {r} is at {got!r}, this rank at {op!r}: the ranks are out of step")
        return t["x"]

    def _exchange(self, op: str, x: torch.Tensor, combine) -> torch.Tensor:
        """Everybody's x to rank 0, combine([x of rank 0, 1, ...]) back to everybody (host tensors)."""
        if self.rank:
            self.links[0].send(op, None, {"x": x})
            return self._take(0, op)
        out = combine([x] + [self._take(r, op) for r in range(1, self.world)])
        for r in range(1, self.world):
            self.links[r].send(op, None, {"x": out})
        return out

    def split_owner(self):
        """(TP group of ranks 0..N-2, or None on the last rank; the link between rank 0 and the last rank, or None)."""
        last = self.world - 1
        if self.rank == last:
            return None, self.links[0]
        sub = LinkGroup(self.rank, last, {r: k for r, k in self.links.items() if r != last})
        sub.group = object()                     # not the guarded world: the last rank takes no part in its collectives
        return sub, self.links[last] if self.rank == 0 else None

    @staticmethod
    def _sum(parts):
        total = parts[0].clone()
        for p in parts[1:]:
            total += p
        return total

    def all_reduce(self, y: torch.Tensor) -> torch.Tensor:
        if self.world > 1:
            self._note("sum", y)
            self._all_reduce(y)
        return y

    def _all_reduce(self, y: torch.Tensor) -> None:
        def network():
            y.copy_(self._exchange("sum", y.detach().float().cpu(), self._sum))
        host_step(network)

    def broadcast(self, y: torch.Tensor, src: int = 0) -> torch.Tensor:
        if self.world > 1:
            self._note("bcast", y, src)
            self._broadcast(y, src)
        return y

    def _broadcast(self, y: torch.Tensor, src: int) -> None:
        y.copy_(self._exchange("bcast", y.cpu(), lambda parts: parts[src]))

    def run_collective(self, kind: str, y, arg: int) -> None:
        """One collective without the guard's note (the guard joins the ones this rank missed)."""
        if kind == "sum":
            self._all_reduce(y)
        elif kind == "bcast":
            self._broadcast(y, arg)
        elif kind == "gather":
            self._gather(y)
        else:
            self._exchange("barrier", torch.zeros(1), lambda parts: parts[0])

    def gather_json(self, value) -> list:
        if self.world == 1:
            return [value]
        pack = lambda v: torch.frombuffer(bytearray(json.dumps(v).encode()), dtype=torch.uint8)
        load = lambda t: json.loads(bytes(t.numpy()))
        if self.rank:
            self.links[0].send("json", None, {"x": pack(value)})
            return load(self._take(0, "json"))
        out = [value] + [load(self._take(r, "json")) for r in range(1, self.world)]
        for r in range(1, self.world):
            self.links[r].send("json", None, {"x": pack(out)})
        return out

    def barrier(self) -> None:
        if self.world > 1:
            self._note("barrier")
            self._exchange("barrier", torch.zeros(1), lambda parts: parts[0])

    def close(self) -> None:
        for link in self.links.values():
            link.close()

    def _gather(self, y2: torch.Tensor) -> torch.Tensor:
        out = torch.empty(self.world, *y2.shape, dtype=y2.dtype, device=y2.device)
        self._note("gather", y2)

        def network():
            out.copy_(self._exchange("gather", y2.cpu(), torch.stack))
        host_step(network)
        return out
