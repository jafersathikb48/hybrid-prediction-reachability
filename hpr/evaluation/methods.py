"""The method and the baselines it is compared with.

Every method drives with the same stack (tracking, planning and control are
shared), so a difference in the results comes from the part a method
changes:

=====================  ==========================================================
``hybrid``             the full method: screening, prediction with conformal
                       margins per destination learned from all passing traffic,
                       a response per prediction-failure type, adaptive
                       reachability
``constant_velocity``  every vehicle keeps its speed and heading, with a fixed
                       margin growing with time (planning on constant-velocity
                       forecasts, as a constant-velocity MPC does)
``worst_case``         plain worst-case reachability along the lanes, lane
                       changes included, for every vehicle; no prediction used
``shared_margin``      the hybrid method with one conformal margin for all
                       vehicles and moves (no grouping by destination or move
                       type, no personal scale, no adaptive level)
``no_sharing``         the hybrid method where each vehicle's margins come only
                       from its own past errors (no shared error memory)
``no_screening``       the hybrid method without screening: every vehicle is
                       treated as high-risk and gets the full prediction
=====================  ==========================================================
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from hpr.prediction import PredictionConfig
from hpr.prediction.memory import POLICIES as MARGIN_POLICIES
from hpr.reachability import POLICIES as REACH_POLICIES
from hpr.reachability import ReachabilityConfig


@dataclass(frozen=True)
class Method:
    name: str
    label: str                       # short name for tables and charts
    description: str
    reachability: str = "hybrid"     # reachability policy name
    margins: str = "full"            # prediction margin policy name
    share_errors: bool = True
    screening: bool = True
    uses_margins: bool = True        # its sets are sized by the prediction margins

    def prediction_config(self) -> PredictionConfig:
        return replace(PredictionConfig(), policy=MARGIN_POLICIES[self.margins], share_errors=self.share_errors,
                       record_outcomes=True)

    def reachability_config(self) -> ReachabilityConfig:
        return ReachabilityConfig(policy=REACH_POLICIES[self.reachability])


METHODS: dict[str, Method] = {m.name: m for m in (
    Method("hybrid", "Hybrid (ours)",
           "screening, per-destination conformal margins learned from shared traffic errors, "
           "failure-type responses, adaptive reachability"),
    Method("constant_velocity", "Constant velocity",
           "constant speed and heading with a fixed growing margin", reachability="constant_velocity",
           uses_margins=False),
    Method("worst_case", "Worst case",
           "worst-case reachability along lanes for every vehicle", reachability="worst_case", uses_margins=False),
    Method("shared_margin", "Single margin",
           "one pooled conformal margin for every vehicle and move", margins="pooled"),
    Method("no_sharing", "No error sharing",
           "each vehicle's margins from its own past errors only", share_errors=False),
    Method("no_screening", "No screening",
           "every vehicle treated as high-risk", screening=False),
)}


__all__ = ["Method", "METHODS"]
