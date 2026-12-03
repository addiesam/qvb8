"""The framework core: what to compute, with which kernel, decided once at start (design_doc/tech_design.md).

  specs.py     the descriptions that every part uses: operations, kernels, cuts, places, the execution plan
  kernels.py   the kernel table: one function for each row count, or the reasons there is none
  planner.py   build_plan: all choices and checks, before any weight is loaded

Nothing here knows the name of a model, a weight format or a card, and nothing here imports torch.
"""
from qv_band.core.kernels import KernelTable
from qv_band.core.planner import MemoryPool, Request, build_plan
from qv_band.core.specs import (Binding, Cut, DivisionPlan, ExecutionPlan, Kernel, KernelKey, MemoryUse, OpSpec, Place,
                                PlanEntry, PlanError, StatePlan, WeightInfo)

__all__ = ["Binding", "Cut", "DivisionPlan", "ExecutionPlan", "Kernel", "KernelKey", "KernelTable", "MemoryPool", "MemoryUse",
           "OpSpec", "Place", "PlanEntry", "PlanError", "Request", "StatePlan", "WeightInfo", "build_plan"]
