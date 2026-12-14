"""Who takes part in a tensor-parallel group, how the ranks talk, and how work is shared out between them.
The guard (parallel/guard.py) is told about every collective of the whole world."""
from __future__ import annotations

import datetime
import json

import torch

from qv_band.backends.device import host_step
from qv_band.parallel import guard


def split_even(n: int, world: int, rank: int, unit: int = 1) -> tuple[int, int]:
    """[start, end) of rank's share of n items, in whole units (a head, a 128-wide
    tile). n must divide into `world` equal shares of whole units: a ragged split
    would give the ranks different shapes, which the collectives do not allow."""
    if n % unit:
        raise ValueError(f"{n} is not a whole number of units of {unit}")
    units = n // unit
    if units % world:
        raise ValueError(f"{units} units of {unit} do not split evenly over {world} GPUs")
    per = units // world * unit
    return rank * per, (rank + 1) * per


def split_ceil(n: int, world: int, rank: int) -> tuple[int, int]:
    """[start, end) for a GATHERED output (lm_head vocab): ceil(n / world) per rank, the last rank takes the rest.
    Any world size works (248320 over 3 cards); all_gather_last(y, full=n) pads to the common width and trims."""
    per = -(-n // world)
    return min(n, rank * per), min(n, (rank + 1) * per)


def split_weighted(n: int, weights, rank: int, unit: int = 1) -> tuple[int, int]:
    """[start, end) of rank's share of n items, in whole units, in proportion to `weights`
    (one per rank, e.g. (3, 1): a big card takes 3/4). Row/column-parallel layers may be
    uneven (each rank's own shapes; the all-reduce output is full size on every rank).
    Every rank gets at least one unit."""
    if n % unit:
        raise ValueError(f"{n} is not a whole number of units of {unit}")
    units, w = n // unit, [float(x) for x in weights]
    if len(w) < 1 or min(w) <= 0 or units < len(w):
        raise ValueError(f"cannot split {units} units of {unit} by weights {weights}")
    tot, cum, bounds = sum(w), 0.0, [0]
    for i, x in enumerate(w[:-1]):
        cum += x
        b = int(round(units * cum / tot))
        b = max(b, bounds[-1] + 1)                      # at least one unit for this rank
        b = min(b, units - (len(w) - 1 - i))            # and leave one for each later rank
        bounds.append(b)
    bounds.append(units)
    return bounds[rank] * unit, bounds[rank + 1] * unit


class TPGroup:
    """Who this GPU is in a tensor-parallel group. world == 1 means no communication,
    so the same model code runs on one GPU and on N."""

    def __init__(self, rank: int = 0, world: int = 1, group=None):
        self.rank, self.world, self.group = int(rank), int(world), group
        # cross-machine mode (init_distributed with xnode="gloo"): NCCL inside each machine, gloo between machines
        self.xnode = False
        self.node_group = self.leader_group = None
        self.node_world, self.node_leader, self.is_leader, self.n_nodes = 1, 0, True, 1

    @classmethod
    def from_dist(cls, group=None):
        import torch.distributed as dist
        if not dist.is_initialized():
            return cls()
        tp = cls(dist.get_rank(group), dist.get_world_size(group), group)
        x = _XNODE.get("tp")
        if x is not None and group is None:
            tp.__dict__.update({k: v for k, v in x.__dict__.items() if k not in ("rank", "world", "group")})
        return tp

    def _note(self, kind, y=None, arg=0) -> None:
        """Tell the guard (parallel/guard) that a collective of this group starts. Allocate its buffers BEFORE."""
        guard.note(self.group, kind, y, arg)

    def run_collective(self, kind: str, y, arg: int) -> None:
        """One collective of `kind` without the guard's note (the guard joins the ones this rank missed)."""
        if kind == "sum":
            self._all_reduce(y)
        elif kind == "bcast":
            self._broadcast(y, arg)
        elif kind == "gather":
            self._all_gather(y, torch.empty(self.world, *y.shape, dtype=y.dtype, device=y.device))
        else:
            self._barrier()

    def all_reduce(self, y: torch.Tensor) -> torch.Tensor:
        if self.world > 1:
            self._note("sum", y)
            self._all_reduce(y)
        return y

    def _all_reduce(self, y: torch.Tensor) -> None:
        import torch.distributed as dist
        if not self.xnode:
            dist.all_reduce(y, group=self.group)
            return
        # hierarchical: sum inside the machine (NCCL), machine leaders sum over the network (gloo, host
        # memory, fp32), each leader hands the total back to its machine (NCCL). Every rank gets the same bits.
        if self.node_world > 1:
            dist.all_reduce(y, group=self.node_group)
        if self.n_nodes > 1 and self.is_leader:
            group = self.leader_group

            def network():
                h = y.detach().cpu().float()             # the host converts: no memory on the card
                dist.all_reduce(h, group=group)
                y.copy_(h)
            host_step(network)
        if self.node_world > 1:
            dist.broadcast(y, self.node_leader, group=self.node_group)

    def broadcast(self, y: torch.Tensor, src: int = 0) -> torch.Tensor:
        """Rank src's y on every rank. Across machines through host memory: gloo knows no XPU or NPU tensors."""
        if self.world > 1:
            self._note("bcast", y, src)
            self._broadcast(y, src)
        return y

    def _broadcast(self, y: torch.Tensor, src: int) -> None:
        import torch.distributed as dist
        if self.xnode:
            h = y.cpu()
            dist.broadcast(h, src, group=self.group)
            y.copy_(h)
        else:
            dist.broadcast(y, src, group=self.group)

    def all_gather_last(self, y: torch.Tensor, full: int | None = None) -> torch.Tensor:
        """Concatenate the ranks' pieces along the last dimension. full: total width when the pieces follow
        split_ceil (the last may be narrower): every piece is padded to ceil(full / world), the result trimmed."""
        if self.world == 1:
            return y
        if full is not None and full % self.world:
            per = -(-full // self.world)
            if y.shape[-1] < per:
                y = torch.nn.functional.pad(y, (0, per - y.shape[-1]))
            return self.all_gather_last(y)[..., :full]
        lead = y.shape[:-1]
        out = self._gather(y.reshape(-1, y.shape[-1]).contiguous())
        return out.permute(1, 0, 2).reshape(*lead, self.world * y.shape[-1])

    def _gather(self, y2: torch.Tensor) -> torch.Tensor:
        """(world, r, c): every rank's (r, c) piece."""
        out = torch.empty(self.world, *y2.shape, dtype=y2.dtype, device=y2.device)
        self._note("gather", y2)
        self._all_gather(y2, out)
        return out

    def _all_gather(self, y2: torch.Tensor, out: torch.Tensor) -> None:
        import torch.distributed as dist
        if self.xnode:                                  # through host memory over the gloo world group
            group, world = self.group, self.world

            def network():
                h = torch.empty(world * y2.shape[0], y2.shape[1], dtype=y2.dtype)        # gloo: a flat (world*r, c) output
                dist.all_gather_into_tensor(h, y2.cpu(), group=group)
                out.copy_(h.view(out.shape))
            host_step(network)
        else:
            dist.all_gather_into_tensor(out, y2, group=self.group)

    def gather_json(self, value) -> list:
        """Every rank's value (plain JSON data), in rank order, on every rank. For start-up, outside a guard region."""
        if self.world == 1:
            return [value]
        import torch.distributed as dist
        out = [None] * self.world
        dist.all_gather_object(out, json.dumps(value), group=self.group)
        return [json.loads(x) for x in out]

    def barrier(self) -> None:
        if self.world > 1:
            self._note("barrier")
            self._barrier()

    def _barrier(self) -> None:
        import torch.distributed as dist
        dist.barrier(group=self.group)

    def close(self) -> None:
        import torch.distributed as dist
        if self.world > 1 and dist.is_initialized():
            dist.destroy_process_group()


_XNODE = {}

# The other ranks of a TP server wait for the next request inside a collective, and torch ends a collective that waits too
# long, which is how a hung rank is found. So an idle rank 0 sends a "nothing to do" command every BEAT_SECONDS: idle
# time never reaches the limit, whatever its value. PEER_TIMEOUT is set on every group (never torch's own default).
# Both are set once, at the start, by set_peer_timeout (the server's --tp-timeout).
PEER_TIMEOUT = datetime.timedelta(minutes=10)
BEAT_SECONDS = 60.0


def set_peer_timeout(seconds: float) -> None:
    """The longest a rank waits for another before it takes it for hung. Every rank calls this with the same value,
    before its groups are made."""
    global PEER_TIMEOUT, BEAT_SECONDS
    if not seconds > 0:
        raise SystemExit(f"--tp-timeout {seconds}: it needs a number of seconds above 0")
    PEER_TIMEOUT = datetime.timedelta(seconds=seconds)
    BEAT_SECONDS = min(60.0, seconds / 4)

def init_distributed(device, xnode=None):
    """Start the process group of a TP service on one or several machines; returns its TPGroup.

    xnode (or env QV_TP_XNODE) -- how machines talk to each other:
      "nccl" (default)  one NCCL world. Fastest when every machine has the same NCCL build and a fast fabric
                        (InfiniBand / RoCE / >= 10 GbE); CUDA graphs keep working.
      "gloo"            NCCL inside each machine, gloo (TCP, host memory) between machines. Works across GPU
                        generations, CUDA / NCCL versions and any network (Wi-Fi included); a captured step is
                        split at each network hop (backends/cuda/graph.py). GLOO_SOCKET_IFNAME picks each machine's interface.
      "link"            every rank talks to rank 0 over plain TCP (parallel/link_group.py): machines whose torch
                        versions cannot share a gloo group, Windows included. parallel/run only.
    Launch on every machine: torchrun --nnodes N --node-rank i --nproc-per-node <its cards> --master-addr <rank 0 host> ..."""
    import os
    import socket
    import torch.distributed as dist
    if int(os.environ.get("WORLD_SIZE", "1")) <= 1:
        return TPGroup()
    from qv_band.backends import caps_for
    native = caps_for(device).dist_backend              # nccl / xccl / hccl: between the cards of this machine
    xnode = (xnode or os.environ.get("QV_TP_XNODE", "nccl")).lower()
    if xnode == "link":
        from qv_band.parallel.link_group import LinkGroup
        tp = LinkGroup.from_env()
        guard.install(tp, device, ctrl="link")
        return tp
    kw = {"timeout": PEER_TIMEOUT}
    if xnode != "gloo":
        dist.init_process_group(native, device_id=torch.device(device), **kw)
        tp = TPGroup.from_dist()
        guard.install(tp, device)
        return tp
    dist.init_process_group("gloo", **kw)
    rank, world = dist.get_rank(), dist.get_world_size()
    hosts = [None] * world
    dist.all_gather_object(hosts, (os.environ.get("GROUP_RANK") or socket.gethostname(), rank))
    nodes = {}
    for h, r in hosts:
        nodes.setdefault(h, []).append(r)
    order = sorted(nodes.values(), key=lambda rs: rs[0])
    tp = TPGroup(rank, world, None)
    tp.xnode, tp.n_nodes = True, len(order)
    for rs in order:                                    # every rank takes part in creating every group
        g = dist.new_group(rs, backend=native, **kw) if len(rs) > 1 and rank in rs else (
            dist.new_group(rs, backend="gloo", **kw) if len(rs) > 1 else None)     # other machines only take their turn
        if rank in rs:
            tp.node_group, tp.node_world, tp.node_leader, tp.is_leader = g, len(rs), rs[0], rank == rs[0]
    leaders = [rs[0] for rs in order]
    tp.leader_group = dist.new_group(leaders, backend="gloo", **kw) if len(leaders) > 1 else None
    _XNODE["tp"] = tp
    if rank == 0:
        print(f"[tp] cross-machine TP: {world} ranks on {len(order)} machines {order}: {native} inside this machine, "
              f"gloo between machines, step graphs split at each network hop", flush=True)
    tp = TPGroup.from_dist()
    guard.install(tp, device)
    return tp
