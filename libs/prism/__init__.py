"""PRISM: Physics-Reflected Invariant Subspace and Martingale-Certified Optimization
for PVT-Robust Analog Sizing.

Core modules:
- ``pdk_compiler``: Active-bin exact SKY130 BSIM4 compiler & ASU PTM 45nm/22nm BSIM4 corner compiler.
- ``spice_batch``: Single-deck multi-corner ngspice runner, BSIM4 .op telemetry extractor,
  100-trial Pelgrom mismatch Monte Carlo engine, lumped C_par parasitic injector, and ConditionLedger.
- ``benchmarks``: 18 live-SPICE circuit tasks across 3 suites (Suite A: 9 AnalogGym multi-stage SKY130
  amplifiers; Suite B: 6 SKY130 AMS circuits; Suite C: 3 cross-PDK PTM 45nm/22nm tasks) with
  automated SPICE netlist symmetry-orbit projection.
- ``llm_subspace``: PRISM-Subspace operating-point & cross-corner conflict Lie-subspace synthesis.
- ``cokriging``: PRISM-CoKrig OP-conditioned cross-corner shift co-kriging & Optimistic LCB escalation.
- ``martingale_gate``: PRISM-Martingale boundary-importance auditing & predictable betting CS.
- ``baselines``: 8 external top-venue baselines under identical ConditionLedger accounting.
- ``optimizer``: Unified closed-loop PRISM optimization engine and ablation/scaling runners.
"""

from __future__ import annotations

__all__ = ["__version__"]
__version__ = "1.0.0"
