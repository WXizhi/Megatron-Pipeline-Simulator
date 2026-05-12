"""Movable workload optimizer for interleaved 1F1B PEGs.

This module adapts the Standard 1F1B movable-workload convex optimizer to
virtual pipeline stages.  Donor and receiver ids are virtual stage ids, not
physical device ids.  The core constraints and convex lambda search are reused
from movable_workload_optimizer.py.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Tuple

try:
    import pandas as pd
except ImportError:  # Keep optimizer usable without pandas; summary_df will fail clearly.
    pd = None

from movable_workload_optimizer import (
    FullDominanceAnalyzer,
    IterationRecord,
    MovableWorkloadOptimizerConvex,
    NS_PER_MS,
    PhysicalWorkloadModel,
    _clamp_ratio,
)
from pipeline_base import OpType
from sim_vp1F1B import VirtualPipeline1F1BScheduler


def _default_vp_stage_mapping(
    scheduler: VirtualPipeline1F1BScheduler,
    trace_loader,
) -> Dict[int, List[int]]:
    if hasattr(scheduler, "_build_vp_stage_mapping"):
        return scheduler._build_vp_stage_mapping(trace_loader)

    num_devices = scheduler.config.num_devices
    stages_per_device = scheduler.config.num_stages // num_devices
    return {
        rank: [rank + chunk * num_devices for chunk in range(stages_per_device)]
        for rank in range(len(getattr(trace_loader, "pp_ranks", [])))
    }


def attach_interleaved_trace_physical_profile(
    scheduler: VirtualPipeline1F1BScheduler,
    trace_loader,
    stage_mapping: Optional[Dict[int, List[int]]] = None,
    default_comp_ratio: float = 1.0,
) -> int:
    """Attach trace computation ratios to VP scheduler nodes.

    The trace loader stores physical-rank intervals as ``F_<rank_idx>_<seq>`` and
    ``B_<rank_idx>_<seq>``.  In VP mode those intervals must be mapped back to
    virtual stages by the same temporal execution sequence used by
    ``VirtualPipeline1F1BScheduler.load_durations_from_trace``.
    """

    if stage_mapping is None:
        stage_mapping = _default_vp_stage_mapping(scheduler, trace_loader)

    table = scheduler._get_schedule_table()
    execution_order_cache = {}
    for trace_rank in stage_mapping:
        warmup = scheduler._get_warmup_count(trace_rank)
        order = scheduler._convert_to_execution_order(warmup, table)
        execution_order_cache[trace_rank] = scheduler._build_execution_sequence_from_order(order, table)

    trace_ops = {rank: {"F": [], "B": []} for rank in stage_mapping}
    for trace_id, (start, _) in getattr(trace_loader, "node_intervals", {}).items():
        parts = trace_id.split("_")
        if len(parts) < 3:
            continue
        phase = parts[0]
        try:
            trace_rank = int(parts[1])
        except ValueError:
            continue
        if trace_rank in trace_ops and phase in trace_ops[trace_rank]:
            trace_ops[trace_rank][phase].append({"id": trace_id, "start": start})

    for rank_ops in trace_ops.values():
        rank_ops["F"].sort(key=lambda item: item["start"])
        rank_ops["B"].sort(key=lambda item: item["start"])

    updated = 0
    for trace_rank, stages in stage_mapping.items():
        exec_seq = execution_order_cache[trace_rank]
        for phase, op_type, seq_key in (
            ("F", OpType.FORWARD, "forward"),
            ("B", OpType.BACKWARD, "backward"),
        ):
            trace_items = trace_ops[trace_rank][phase]
            for idx, (microbatch, chunk) in enumerate(exec_seq[seq_key]):
                if idx >= len(trace_items) or chunk >= len(stages):
                    continue

                sim_id = scheduler.get_node_id(stages[chunk], microbatch, op_type)
                if sim_id not in scheduler.nodes:
                    continue

                trace_id = trace_items[idx]["id"]
                node = scheduler.nodes[sim_id]
                comp_ratio = getattr(trace_loader, "node_comp_ratio", {}).get(trace_id, default_comp_ratio)
                overlap_ratio = getattr(trace_loader, "node_overlap_ratio", {}).get(trace_id, 0.0)
                node.comp_ratio = _clamp_ratio(comp_ratio, default_comp_ratio)
                node.comm_comp_overlap_ratio = max(0.0, float(overlap_ratio or 0.0))
                updated += 1

    return updated


class InterleavedMovableWorkloadOptimizerConvex(MovableWorkloadOptimizerConvex):
    """Convex movable-workload optimizer over interleaved virtual stages."""

    _SEARCH_MODE = "interleaved_convex_subgradient"

    def __init__(
        self,
        scheduler: VirtualPipeline1F1BScheduler,
        max_iterations: int = 30,
        immutable_nodes: Optional[Iterable[str]] = None,
        default_comp_ratio: float = 1.0,
        analyzer_cls=None,
        allow_same_device_transfer: bool = True,
    ):
        if scheduler.config.num_stages % scheduler.config.num_devices != 0:
            raise NotImplementedError(
                "Interleaved movable workload optimization requires num_stages % num_devices == 0."
            )
        if not hasattr(scheduler, "vp_config"):
            raise NotImplementedError(
                "Interleaved movable workload optimization expects a VirtualPipeline1F1BScheduler."
            )

        self.scheduler = scheduler
        self.allow_same_device_transfer = allow_same_device_transfer
        self.safety_margin_ratio = self._SAFETY_MARGIN_RATIO
        self.min_improvement_ratio = self._MIN_IMPROVEMENT_RATIO
        self.max_iterations = max_iterations
        self.receiver_search_limit = self._RECEIVER_SEARCH_LIMIT
        self.anchor_search_limit = self._ANCHOR_SEARCH_LIMIT
        self.refine_rounds = self._REFINE_ROUNDS
        self.refine_points = self._REFINE_POINTS
        self.donor_strategy = self._DONOR_STRATEGY
        self.receiver_strategy = self._RECEIVER_STRATEGY
        self.search_mode = self._SEARCH_MODE
        self.immutable = self._build_immutable_set()
        if immutable_nodes:
            self.immutable.update(immutable_nodes)

        self.analyzer_cls = analyzer_cls or FullDominanceAnalyzer
        self.model = PhysicalWorkloadModel(scheduler, self.immutable, default_comp_ratio=default_comp_ratio)
        self.history: List[IterationRecord] = []
        self._refresh_analyzer()

    def _build_immutable_set(self):
        """Keep the same boundary-node policy, interpreted per virtual stage."""
        ns = self.scheduler.config.num_stages
        nm = self.scheduler.config.num_microbatches
        immutable = {
            self.scheduler.get_node_id(stage, 0, OpType.FORWARD)
            for stage in range(ns)
        }
        immutable.update(
            self.scheduler.get_node_id(stage, nm - 1, OpType.BACKWARD)
            for stage in range(ns)
        )
        immutable.add(self.scheduler.get_node_id(ns - 1, 0, OpType.BACKWARD))
        return immutable

    def virtual_stage_device(self, stage: int) -> int:
        return stage % self.scheduler.config.num_devices

    def virtual_stage_chunk(self, stage: int) -> int:
        return stage // self.scheduler.config.num_devices

    def format_virtual_stage(self, stage: int) -> str:
        return f"VS{stage}(D{self.virtual_stage_device(stage)},C{self.virtual_stage_chunk(stage)})"

    def _score_receiver(self, stage: int, donor: int) -> Tuple[float, str]:
        if (
            not self.allow_same_device_transfer
            and self.virtual_stage_device(stage) == self.virtual_stage_device(donor)
        ):
            return -math.inf, "same_device"
        return super()._score_receiver(stage, donor)

    def get_summary_df(self):
        if pd is None:
            raise ImportError("pandas is required for get_summary_df()")
        return pd.DataFrame(
            [
                {
                    "iteration": r.iteration,
                    "donor_virtual_stage": r.donor,
                    "donor_device": self.virtual_stage_device(r.donor),
                    "donor_chunk": self.virtual_stage_chunk(r.donor),
                    "receiver_virtual_stage": r.receiver,
                    "receiver_device": self.virtual_stage_device(r.receiver),
                    "receiver_chunk": self.virtual_stage_chunk(r.receiver),
                    "lambda_F_ms": r.lambda_f / NS_PER_MS,
                    "anchor": r.anchor,
                    "certified_delta_ms": r.certified_delta / NS_PER_MS,
                    "donor_F_comp_ms": r.donor_f_comp / NS_PER_MS,
                    "receiver_F_comp_ms": r.receiver_f_comp / NS_PER_MS,
                    "conservation_error_ms": r.conservation_error / NS_PER_MS,
                    "makespan_before_ms": r.makespan_before / NS_PER_MS,
                    "makespan_after_ms": r.makespan_after / NS_PER_MS,
                    "improvement_percent": r.improvement_ratio * 100,
                }
                for r in self.history
            ]
        )


OPTIMIZER_CLASSES = {
    "interleaved_convex": InterleavedMovableWorkloadOptimizerConvex,
}


def create_interleaved_movable_workload_optimizer(
    search_method: str,
    *args,
    **kwargs,
) -> InterleavedMovableWorkloadOptimizerConvex:
    try:
        optimizer_cls = OPTIMIZER_CLASSES[search_method]
    except KeyError as exc:
        choices = ", ".join(sorted(OPTIMIZER_CLASSES))
        raise ValueError(
            f"Unknown interleaved movable workload search method {search_method!r}; choose from: {choices}"
        ) from exc
    return optimizer_cls(*args, **kwargs)


InterleavedMovableWorkloadOptimizer = InterleavedMovableWorkloadOptimizerConvex
