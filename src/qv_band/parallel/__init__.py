"""One parallel framework for every model and hardware (design_doc/tech_design.md, section 6).

  plan.py     what a model adapter supplies: how each tensor is cut (TPPlan)
  weights.py  read one weight and keep this rank's share
  build.py    the one tensor-parallel loader; it knows neither the model nor the hardware
  run.py      python -m qv_band.parallel.run: TP of any model with a plan, each rank on its own machine's hardware
"""
