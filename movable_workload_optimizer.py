"""
Movable workload optimizer for Standard 1F1B PEGs.

This module contains the shared workload model, feasibility constraints, and
both supported lambda search methods:
    - baseline: constraint-compliant anchor coarse/refine search.
    - convex: convex piecewise-linear subgradient search.

Core model:
    movable workload is computation time, not wall-clock duration.
    duration = rho * T_comp, with rho kept constant per node.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Dict, Iterable, List, Optional, Set, Tuple

try:
    import pandas as pd
except ImportError:  # Keep optimizer usable without pandas; summary_df will fail clearly.
    pd = None

try:
    import networkx as nx
except ImportError:  # pragma: no cover - the project normally depends on networkx.
    nx = None

from pipeline_base import OpType, PipelineSchedulerBase
from sim_1F1B import Standard1F1BScheduler


NS_PER_MS = 1e6


def _clamp_ratio(value: float, default: float = 1.0) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(value) or value <= 0:
        return default
    return min(max(value, 1e-12), 1.0)


def attach_trace_physical_profile(
    scheduler: PipelineSchedulerBase,
    trace_loader,
    stage_mapping: Optional[Dict[int, int]] = None,
    default_comp_ratio: float = 1.0,
) -> int:
    """
    Attach computation ratios from MBS_IntervalLoader to scheduler nodes.

    The current Node dataclass has no physical fields, so this function adds
    dynamic attributes:
        - comp_ratio: T_comp / duration
        - comm_comp_overlap_ratio: overlap / duration, as provided by loader

    Returns the number of updated scheduler nodes.
    """
    if stage_mapping is None:
        stage_mapping = {i: i for i in range(len(getattr(trace_loader, "pp_ranks", [])))}

    updated = 0
    for trace_stage, sim_stage in stage_mapping.items():
        for mb in range(scheduler.config.num_microbatches):
            for phase, op_type in (("F", OpType.FORWARD), ("B", OpType.BACKWARD)):
                trace_id = f"{phase}_{trace_stage}_{mb}"
                sim_id = scheduler.get_node_id(sim_stage, mb, op_type)
                if sim_id not in scheduler.nodes:
                    continue

                node = scheduler.nodes[sim_id]
                comp_ratio = getattr(trace_loader, "node_comp_ratio", {}).get(trace_id, default_comp_ratio)
                overlap_ratio = getattr(trace_loader, "node_overlap_ratio", {}).get(trace_id, 0.0)
                node.comp_ratio = _clamp_ratio(comp_ratio, default_comp_ratio)
                node.comm_comp_overlap_ratio = max(0.0, float(overlap_ratio or 0.0))
                updated += 1
    return updated


def attach_uniform_physical_profile(
    scheduler: PipelineSchedulerBase,
    comp_ratio: float = 1.0,
    overlap_ratio: float = 0.0,
) -> None:
    """Attach a uniform physical profile, useful for simulated schedules."""
    comp_ratio = _clamp_ratio(comp_ratio, 1.0)
    overlap_ratio = max(0.0, float(overlap_ratio))
    for node in scheduler.nodes.values():
        node.comp_ratio = comp_ratio
        node.comm_comp_overlap_ratio = overlap_ratio


@dataclass
class MicrobatchPair:
    stage: int
    microbatch: int
    f_id: str
    b_id: str
    comp_f: float
    comp_b: float
    rho_f: float
    rho_b: float
    is_mutable: bool

    @property
    def alpha(self) -> float:
        return self.comp_b / self.comp_f if self.comp_f > 0 else 1.0


@dataclass(frozen=True)
class TransferResult:
    donor: int
    receiver: int
    lambda_f: float
    certified_delta: float
    anchor: str
    donor_f_comp: float
    receiver_f_comp: float
    actual_reduction: float
    donor_effective: float
    receiver_effective: float

    @property
    def is_valid(self) -> bool:
        return self.lambda_f > 0 and self.actual_reduction > 0


@dataclass
class IterationRecord:
    iteration: int
    donor: int
    receiver: int
    lambda_f: float
    certified_delta: float
    anchor: str
    makespan_before: float
    makespan_after: float
    donor_f_comp: float
    receiver_f_comp: float
    donor_effective: float
    receiver_effective: float

    @property
    def reduction(self) -> float:
        return self.makespan_before - self.makespan_after

    @property
    def improvement_ratio(self) -> float:
        return self.reduction / self.makespan_before if self.makespan_before > 0 else 0.0

    @property
    def conservation_error(self) -> float:
        return abs(self.donor_f_comp - self.receiver_f_comp)


class FullDominanceAnalyzer:
    """Exact dominance/slack analyzer matching the original movable-workload code."""

    def __init__(self, scheduler: PipelineSchedulerBase):
        self.scheduler = scheduler
        self.makespan = scheduler.get_makespan_ns()
        self.optimization_thresholds: Dict[str, float] = {}
        self.earliest_start: Dict[str, float] = {}
        self.earliest_finish: Dict[str, float] = {}
        self.latest_start: Dict[str, float] = {}
        self.latest_finish: Dict[str, float] = {}
        self.slack: Dict[str, float] = {}
        self.is_critical: Dict[str, bool] = {}
        self.impact_analysis_report = None
        self._edge_weight_cache = self._build_edge_weight_cache()

    def _build_edge_weight_cache(self) -> Dict[Tuple[str, str], float]:
        return {
            (u, v): float(data.get("weight", 0.0))
            for u, v, data in self.scheduler.graph.edges(data=True)
        }

    def _get_edge_weight(self, src: str, dst: str) -> float:
        return self._edge_weight_cache.get((src, dst), 0.0)

    def _compute_slack(self) -> None:
        topo_order = list(self.scheduler.graph.nodes)
        try:
            import networkx as nx

            topo_order = list(nx.topological_sort(self.scheduler.graph))
        except Exception:
            pass

        for node_id in topo_order:
            preds = list(self.scheduler.graph.predecessors(node_id))
            est = max(
                (
                    self.earliest_finish[pred_id] + self._get_edge_weight(pred_id, node_id)
                    for pred_id in preds
                ),
                default=0.0,
            )
            self.earliest_start[node_id] = est
            self.earliest_finish[node_id] = est + self.scheduler.nodes[node_id].duration

        real_makespan = max(self.earliest_finish.values(), default=0.0)
        self.makespan = real_makespan

        for node_id in reversed(topo_order):
            succs = list(self.scheduler.graph.successors(node_id))
            lft = min(
                (
                    self.latest_start[succ_id] - self._get_edge_weight(node_id, succ_id)
                    for succ_id in succs
                ),
                default=real_makespan,
            )
            self.latest_finish[node_id] = lft
            self.latest_start[node_id] = lft - self.scheduler.nodes[node_id].duration

        for node_id in self.scheduler.nodes:
            slack = self.latest_start[node_id] - self.earliest_start[node_id]
            self.slack[node_id] = slack
            self.is_critical[node_id] = abs(slack) < 1e-3

    def _compute_longest_path_in_subgraph(self, graph) -> float:
        if graph.number_of_nodes() == 0:
            return 0.0

        try:
            import networkx as nx

            topo_order = list(nx.topological_sort(graph))
        except Exception:
            return self.makespan

        earliest_finish: Dict[str, float] = {}
        for node_id in topo_order:
            preds = list(graph.predecessors(node_id))
            est = max(
                (
                    earliest_finish[pred_id] + self._get_edge_weight(pred_id, node_id)
                    for pred_id in preds
                ),
                default=0.0,
            )
            earliest_finish[node_id] = est + self.scheduler.nodes[node_id].duration

        sinks = [node_id for node_id in graph.nodes if graph.out_degree(node_id) == 0]
        if sinks:
            return max((earliest_finish.get(node_id, 0.0) for node_id in sinks), default=0.0)
        return max(earliest_finish.values(), default=0.0)

    def analyze_optimization_impact(self):
        self._compute_slack()
        results = []
        for node_id in self.scheduler.nodes:
            nodes_without_v = [nid for nid in self.scheduler.graph.nodes if nid != node_id]
            graph_without_v = self.scheduler.graph.subgraph(nodes_without_v).copy()
            avoid_makespan = self._compute_longest_path_in_subgraph(graph_without_v)
            threshold = max(0.0, self.makespan - avoid_makespan)
            self.optimization_thresholds[node_id] = threshold

            node = self.scheduler.nodes[node_id]
            results.append(
                {
                    "Node ID": node_id,
                    "Stage": node.stage_id,
                    "Microbatch": node.batch_id,
                    "Phase": node.op_type.value,
                    "Duration (ms)": node.duration / NS_PER_MS,
                    "Slack (ms)": self.slack.get(node_id, 0.0) / NS_PER_MS,
                    "Is Critical": self.is_critical.get(node_id, False),
                    "Optimization Threshold èž–* (ms)": threshold / NS_PER_MS,
                }
            )

        if pd is not None:
            self.impact_analysis_report = pd.DataFrame(results)
        else:
            self.impact_analysis_report = results
        return self.impact_analysis_report


class DonorStrategy(Enum):
    ALL_STAGES = "all_stages"
    CP_SUM_DOPT = "cp_sum_dopt"
    MAX_DOPT = "max_dopt"
    SUM_DOPT = "sum_dopt"
    WEIGHTED_CP = "weighted_cp"


class ReceiverStrategy(Enum):
    TOTAL_CAPACITY = "total_capacity"
    MIN_SLACK = "min_slack"
    ADJACENT_ONLY = "adjacent_only"


class PhysicalWorkloadModel:
    """Physical computation model layered on top of current scheduler Nodes."""

    MIN_T_COMP = 1.0

    def __init__(
        self,
        scheduler: PipelineSchedulerBase,
        immutable: Set[str],
        default_comp_ratio: float = 1.0,
    ):
        self.scheduler = scheduler
        self.immutable = immutable
        self.default_comp_ratio = _clamp_ratio(default_comp_ratio, 1.0)
        self.pairs: Dict[Tuple[int, int], MicrobatchPair] = {}
        self._build_pairs()

    def _node_comp_ratio(self, node) -> float:
        return _clamp_ratio(getattr(node, "comp_ratio", self.default_comp_ratio), self.default_comp_ratio)

    def node_comp_time(self, node_id: str) -> float:
        node = self.scheduler.nodes[node_id]
        return max(self.MIN_T_COMP, float(node.duration) * self._node_comp_ratio(node))

    def node_rho(self, node_id: str) -> float:
        comp = self.node_comp_time(node_id)
        if comp <= 0:
            return 1.0
        return float(self.scheduler.nodes[node_id].duration) / comp

    def set_node_comp_time(self, node_id: str, new_comp_time: float) -> None:
        if new_comp_time <= 0:
            raise ValueError(f"new_comp_time must be positive for {node_id}: {new_comp_time}")

        node = self.scheduler.nodes[node_id]
        rho = self.node_rho(node_id)
        new_duration = max(new_comp_time * rho, 1.0)
        node.duration = new_duration
        node.comp_ratio = _clamp_ratio(new_comp_time / new_duration, self.default_comp_ratio)

    def _build_pairs(self) -> None:
        self.pairs.clear()
        for stage in range(self.scheduler.config.num_stages):
            for mb in range(self.scheduler.config.num_microbatches):
                f_id = self.scheduler.get_node_id(stage, mb, OpType.FORWARD)
                b_id = self.scheduler.get_node_id(stage, mb, OpType.BACKWARD)
                if f_id not in self.scheduler.nodes or b_id not in self.scheduler.nodes:
                    continue
                is_mutable = f_id not in self.immutable and b_id not in self.immutable
                self.pairs[(stage, mb)] = MicrobatchPair(
                    stage=stage,
                    microbatch=mb,
                    f_id=f_id,
                    b_id=b_id,
                    comp_f=self.node_comp_time(f_id),
                    comp_b=self.node_comp_time(b_id),
                    rho_f=self.node_rho(f_id),
                    rho_b=self.node_rho(b_id),
                    is_mutable=is_mutable,
                )

    def get_pair(self, stage: int, microbatch: int) -> Optional[MicrobatchPair]:
        return self.pairs.get((stage, microbatch))

    def get_mutable_pairs(self, stage: int) -> List[MicrobatchPair]:
        return [p for (s, _), p in self.pairs.items() if s == stage and p.is_mutable]

    def count_mutable_pairs(self, stage: int) -> int:
        return len(self.get_mutable_pairs(stage))

    def stage_alpha_mean(self, stage: int) -> float:
        pairs = self.get_mutable_pairs(stage)
        return sum(p.alpha for p in pairs) / len(pairs) if pairs else 1.0

    def compute_donor_reduction(
        self,
        stage: int,
        lambda_f: float,
    ) -> Tuple[float, float, Dict[str, Tuple[float, float]]]:
        """Return total F-compute reduction, effective-duration reduction, and per-node changes."""
        pairs = self.get_mutable_pairs(stage)
        if not pairs or lambda_f <= 0:
            return 0.0, 0.0, {}

        changes: Dict[str, Tuple[float, float]] = {}
        total_f_comp = 0.0
        total_effective = 0.0

        for pair in pairs:
            node_f = self.scheduler.nodes[pair.f_id]
            node_b = self.scheduler.nodes[pair.b_id]

            comp_f = self.node_comp_time(pair.f_id)
            comp_b = self.node_comp_time(pair.b_id)
            rho_f = self.node_rho(pair.f_id)
            rho_b = self.node_rho(pair.b_id)

            delta_f = min(lambda_f, comp_f - self.MIN_T_COMP)
            delta_f = max(0.0, delta_f)
            delta_b = min(pair.alpha * delta_f, comp_b - self.MIN_T_COMP)
            delta_b = max(0.0, delta_b)

            delta_w_f = rho_f * delta_f
            delta_w_b = rho_b * delta_b
            changes[node_f.id] = (delta_f, delta_w_f)
            changes[node_b.id] = (delta_b, delta_w_b)
            total_f_comp += delta_f
            total_effective += delta_w_f + delta_w_b

        return total_f_comp, total_effective, changes

    def compute_receiver_increase(
        self,
        stage: int,
        donor_f_comp_total: float,
    ) -> Tuple[float, float, Dict[str, Tuple[float, float]]]:
        """Uniformly distribute donor F-equivalent compute to receiver pairs."""
        pairs = self.get_mutable_pairs(stage)
        if not pairs or donor_f_comp_total <= 0:
            return 0.0, 0.0, {}

        delta_f_per_pair = donor_f_comp_total / len(pairs)
        total_f_comp = 0.0
        total_effective = 0.0
        changes: Dict[str, Tuple[float, float]] = {}

        for pair in pairs:
            delta_f = delta_f_per_pair
            delta_b = pair.alpha * delta_f
            delta_w_f = self.node_rho(pair.f_id) * delta_f
            delta_w_b = self.node_rho(pair.b_id) * delta_b
            changes[pair.f_id] = (delta_f, delta_w_f)
            changes[pair.b_id] = (delta_b, delta_w_b)
            total_f_comp += delta_f
            total_effective += delta_w_f + delta_w_b

        return total_f_comp, total_effective, changes

    def apply_transfer(self, donor: int, receiver: int, lambda_f: float) -> Tuple[float, float, float, float]:
        donor_f_comp, donor_eff, donor_changes = self.compute_donor_reduction(donor, lambda_f)
        if donor_f_comp <= 0:
            return 0.0, 0.0, 0.0, 0.0

        receiver_f_comp, receiver_eff, receiver_changes = self.compute_receiver_increase(receiver, donor_f_comp)
        for node_id, (delta_comp, _) in donor_changes.items():
            self.set_node_comp_time(node_id, max(self.MIN_T_COMP, self.node_comp_time(node_id) - delta_comp))
        for node_id, (delta_comp, _) in receiver_changes.items():
            self.set_node_comp_time(node_id, self.node_comp_time(node_id) + delta_comp)

        self._build_pairs()
        self.scheduler.recompute_schedule()
        return donor_f_comp, receiver_f_comp, donor_eff, receiver_eff

    def max_lambda_f(self, stage: int) -> float:
        pairs = self.get_mutable_pairs(stage)
        if not pairs:
            return 0.0

        max_lam = math.inf
        for pair in pairs:
            if pair.comp_f > self.MIN_T_COMP:
                max_lam = min(max_lam, 0.99 * (pair.comp_f - self.MIN_T_COMP))
            if pair.alpha > 1e-12 and pair.comp_b > self.MIN_T_COMP:
                max_lam = min(max_lam, 0.99 * (pair.comp_b - self.MIN_T_COMP) / pair.alpha)

        return max(0.0, max_lam) if math.isfinite(max_lam) else 0.0

    def snapshot(self) -> Dict[str, Tuple[float, float]]:
        return {
            node_id: (float(node.duration), self._node_comp_ratio(node))
            for node_id, node in self.scheduler.nodes.items()
        }

    def restore(self, snapshot: Dict[str, Tuple[float, float]]) -> None:
        for node_id, (duration, comp_ratio) in snapshot.items():
            if node_id not in self.scheduler.nodes:
                continue
            node = self.scheduler.nodes[node_id]
            node.duration = duration
            node.comp_ratio = comp_ratio
        self._build_pairs()
        self.scheduler.recompute_schedule()


class MovableWorkloadOptimizerBaseline:
    """
    Iteratively move computation workload from donor stages to receiver stages.

    Currently supports Standard 1F1B only. Interleaved 1F1B has different
    virtual-stage coupling and should get a separate model.
    """

    _SAFETY_MARGIN_RATIO = 0.03
    _MIN_IMPROVEMENT_RATIO = 0.0005
    _RECEIVER_SEARCH_LIMIT = 5
    _ANCHOR_SEARCH_LIMIT = 4
    _REFINE_ROUNDS = 2
    _REFINE_POINTS = 7
    _DONOR_STRATEGY = DonorStrategy.ALL_STAGES
    _RECEIVER_STRATEGY = ReceiverStrategy.TOTAL_CAPACITY
    _SMALL_IMPROVEMENT_PATIENCE = 3
    _SEARCH_MODE = "coarse_refine"

    def __init__(
        self,
        scheduler: Standard1F1BScheduler,
        max_iterations: int = 30,
        immutable_nodes: Optional[Iterable[str]] = None,
        default_comp_ratio: float = 1.0,
        analyzer_cls=None,
    ):
        if scheduler.config.num_stages != scheduler.config.num_devices:
            raise NotImplementedError("Movable workload optimization currently supports Standard 1F1B only.")

        self.scheduler = scheduler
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

    def _build_immutable_set(self) -> Set[str]:
        ns = self.scheduler.config.num_stages
        nm = self.scheduler.config.num_microbatches
        immutable = {
            self.scheduler.get_node_id(s, 0, OpType.FORWARD)
            for s in range(ns)
        }
        immutable.update(
            self.scheduler.get_node_id(s, nm - 1, OpType.BACKWARD)
            for s in range(ns)
        )
        immutable.add(self.scheduler.get_node_id(ns - 1, 0, OpType.BACKWARD))
        return immutable

    def _refresh_analyzer(self) -> None:
        self.analyzer = self.analyzer_cls(self.scheduler)
        self.impact_report = self.analyzer.analyze_optimization_impact()
        self.dopt = dict(self.analyzer.optimization_thresholds)
        self.slack = dict(self.analyzer.slack)
        self.critical_nodes = {
            node_id for node_id, is_critical in self.analyzer.is_critical.items() if is_critical
        }
        decay = max(0.4, 1.0 - len(self.history) * 0.025)
        self.safety_margin = {
            node_id: (
                float("inf")
                if node_id in self.immutable
                else self.safety_margin_ratio * decay * self.dopt.get(node_id, 0.0)
            )
            for node_id in self.scheduler.nodes
        }
        self.model._build_pairs()

    def _stage_nodes(self, stage: int) -> List[str]:
        return [node_id for node_id, node in self.scheduler.nodes.items() if node.stage_id == stage]

    def _mutable_nodes(self, stage: int) -> List[str]:
        return [node_id for node_id in self._stage_nodes(stage) if node_id not in self.immutable]

    def _stage_on_critical_path(self, stage: int) -> bool:
        return any(node_id in self.critical_nodes for node_id in self._stage_nodes(stage))

    def _effective_slack(self, node_id: str) -> float:
        return self.slack.get(node_id, 0.0) - self.safety_margin.get(node_id, 0.0)

    def _stage_min_effective_slack(self, stage: int) -> float:
        nodes = self._mutable_nodes(stage)
        return min((self._effective_slack(node_id) for node_id in nodes), default=0.0)

    def _stage_total_dopt(self, stage: int) -> float:
        return sum(self.dopt.get(node_id, 0.0) for node_id in self._mutable_nodes(stage))

    def _stage_cp_dopt(self, stage: int) -> float:
        return sum(
            self.dopt.get(node_id, 0.0)
            for node_id in self._mutable_nodes(stage)
            if node_id in self.critical_nodes
        )

    def _node_comp_coeff(self, node_id: str, stage: int) -> float:
        node = self.scheduler.nodes[node_id]
        if node.stage_id != stage:
            return 0.0
        if node.op_type == OpType.FORWARD:
            return 1.0
        pair = self.model.get_pair(node.stage_id, node.batch_id)
        return pair.alpha if pair else 1.0

    def _donor_f_coeff(self, donor: int) -> float:
        return float(self.model.count_mutable_pairs(donor))

    def _receiver_effective_coeff(
        self,
        receiver: int,
        donor_f_coeff: float,
    ) -> Tuple[float, Dict[str, float]]:
        pairs = self.model.get_mutable_pairs(receiver)
        if not pairs:
            return 0.0, {}

        f_coeff = donor_f_coeff / len(pairs)
        per_node: Dict[str, float] = {}
        for pair in pairs:
            per_node[pair.f_id] = self.model.node_rho(pair.f_id) * f_coeff
            per_node[pair.b_id] = self.model.node_rho(pair.b_id) * pair.alpha * f_coeff
        return sum(per_node.values()), per_node

    def _lambda_upper_bound_for_anchor(self, donor: int, receiver: int, anchor: str) -> float:
        hi_model = self.model.max_lambda_f(donor)
        if hi_model <= 0:
            return 0.0

        donor_f_coeff = self._donor_f_coeff(donor)
        if donor_f_coeff <= 0 or self.model.count_mutable_pairs(receiver) == 0:
            return 0.0

        s_anchor = self.model.node_rho(anchor) * self._node_comp_coeff(anchor, donor)
        if s_anchor <= 1e-12:
            return 0.0

        j_anchor = self.safety_margin.get(anchor, 0.0)
        dopt_anchor = self.dopt.get(anchor, 0.0)
        if not math.isfinite(j_anchor) or dopt_anchor <= j_anchor:
            return 0.0

        hi_anchor = (dopt_anchor - j_anchor) / s_anchor

        _, receiver_coeffs = self._receiver_effective_coeff(receiver, donor_f_coeff)
        hi_receiver = math.inf
        for node_id, coeff in receiver_coeffs.items():
            denom = coeff + s_anchor
            if denom <= 1e-12:
                continue
            j_receiver = self.safety_margin.get(node_id, 0.0)
            slack_receiver = self.slack.get(node_id, 0.0)
            hi_node = (slack_receiver + j_anchor - j_receiver) / denom
            hi_receiver = min(hi_receiver, hi_node)

        hi = min(hi_model, hi_anchor, hi_receiver)
        if not math.isfinite(hi) or hi <= 0:
            return 0.0

        lam_min = (j_anchor / s_anchor) * 1.001 if j_anchor > 0 else 0.0
        return hi if hi > lam_min else 0.0

    def feasible_anchor(self, donor: int, receiver: int, lambda_f: float, anchor: str) -> Tuple[bool, float]:
        donor_f_comp, _, donor_changes = self.model.compute_donor_reduction(donor, lambda_f)
        if donor_f_comp <= 0 or anchor not in donor_changes:
            return False, 0.0

        _, _, receiver_changes = self.model.compute_receiver_increase(receiver, donor_f_comp)
        _, anchor_delta_w = donor_changes[anchor]
        j_anchor = self.safety_margin.get(anchor, 0.0)
        certified_delta = anchor_delta_w - j_anchor
        if certified_delta <= 0:
            return False, certified_delta
        if anchor_delta_w + j_anchor > self.dopt.get(anchor, 0.0):
            return False, certified_delta

        for node_id, (_, delta_w) in receiver_changes.items():
            j_receiver = self.safety_margin.get(node_id, 0.0)
            slack_receiver = self.slack.get(node_id, 0.0)
            if delta_w + j_receiver > slack_receiver - certified_delta:
                return False, certified_delta

        return True, certified_delta

    def _eval_lambda_anchor(
        self,
        donor: int,
        receiver: int,
        lambda_f: float,
        anchor: str,
        makespan_before: float,
    ) -> Optional[TransferResult]:
        ok, certified_delta = self.feasible_anchor(donor, receiver, lambda_f, anchor)
        if not ok:
            return None

        snapshot = self.model.snapshot()
        donor_f, receiver_f, donor_eff, receiver_eff = self.model.apply_transfer(donor, receiver, lambda_f)
        makespan_after = self.scheduler.get_makespan_ns()
        actual_reduction = makespan_before - makespan_after
        self.model.restore(snapshot)

        return TransferResult(
            donor=donor,
            receiver=receiver,
            lambda_f=lambda_f,
            certified_delta=certified_delta,
            anchor=anchor,
            donor_f_comp=donor_f,
            receiver_f_comp=receiver_f,
            actual_reduction=actual_reduction,
            donor_effective=donor_eff,
            receiver_effective=receiver_eff,
        )

    def refine_anchor(self, seed: TransferResult, hi: float) -> TransferResult:
        best = seed
        makespan_before = self.scheduler.get_makespan_ns()
        for _ in range(max(0, self.refine_rounds)):
            center = best.lambda_f
            lo = max(0.0, center / 1.6)
            up = min(hi, center * 1.6)
            if up - lo <= 1e-12:
                break

            candidates = []
            for i in range(self.refine_points):
                t = i / (self.refine_points - 1) if self.refine_points > 1 else 0.5
                if lo > 0:
                    lam = math.exp(math.log(max(1e-12, lo)) * (1 - t) + math.log(max(1e-12, up)) * t)
                else:
                    lam = up * t
                candidates.append(min(hi, max(0.0, lam)))

            for lam in sorted(set(candidates)):
                result = self._eval_lambda_anchor(best.donor, best.receiver, lam, best.anchor, makespan_before)
                if result and result.actual_reduction > best.actual_reduction:
                    best = result
        return best

    def _score_donor(self, stage: int) -> Tuple[float, str]:
        if self.model.count_mutable_pairs(stage) == 0:
            return -math.inf, "no_mutable"
        max_lam = self.model.max_lambda_f(stage)
        if max_lam <= 0:
            return -math.inf, "no_lambda"

        cp_dopt = self._stage_cp_dopt(stage)
        total_dopt = self._stage_total_dopt(stage)
        on_cp = self._stage_on_critical_path(stage)

        if self.donor_strategy == DonorStrategy.CP_SUM_DOPT:
            score, reason = (cp_dopt, "cp_dopt") if on_cp else (0.0, "not_cp")
        elif self.donor_strategy == DonorStrategy.MAX_DOPT:
            nodes = self._mutable_nodes(stage)
            score, reason = max((self.dopt.get(nid, 0.0) for nid in nodes), default=0.0), "max_dopt"
        elif self.donor_strategy == DonorStrategy.SUM_DOPT:
            score, reason = total_dopt, "sum_dopt"
        elif self.donor_strategy == DonorStrategy.WEIGHTED_CP:
            score = cp_dopt * 3.0 + total_dopt * 0.5 if on_cp else total_dopt * 0.3
            reason = "weighted"
        else:
            score = cp_dopt * 2.0 + total_dopt * 0.5 if on_cp else total_dopt * 0.8
            reason = "cp_weighted" if on_cp else "total"

        return score * min(1.0, max_lam / NS_PER_MS), reason

    def pick_donors(self) -> List[Tuple[int, float, str]]:
        scored = [
            (stage, *self._score_donor(stage))
            for stage in range(self.scheduler.config.num_stages)
            if self.model.count_mutable_pairs(stage) > 0
        ]
        scored = [(stage, score, reason) for stage, score, reason in scored if score > 0]
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored

    def _score_receiver(self, stage: int, donor: int) -> Tuple[float, str]:
        if stage == donor:
            return -math.inf, "same"
        pairs = self.model.get_mutable_pairs(stage)
        if not pairs:
            return -math.inf, "no_mutable"

        min_eff_slack = math.inf
        for pair in pairs:
            min_eff_slack = min(
                min_eff_slack,
                self._effective_slack(pair.f_id),
                self._effective_slack(pair.b_id),
            )
        if min_eff_slack <= 0:
            return -math.inf, "no_slack"

        if self.receiver_strategy == ReceiverStrategy.TOTAL_CAPACITY:
            penalty = 0.25 if self._stage_on_critical_path(stage) else 1.0
            return min_eff_slack * len(pairs) * 2 * penalty, "capacity"
        if self.receiver_strategy == ReceiverStrategy.ADJACENT_ONLY:
            if abs(stage - donor) != 1:
                return -math.inf, "not_adjacent"
            return min_eff_slack * len(pairs) * 2, "adjacent"

        penalty = 0.1 if self._stage_on_critical_path(stage) else 1.0
        return min_eff_slack * penalty, "min_slack"

    def pick_receivers(self, donor: int) -> List[Tuple[int, float, str]]:
        scored = [
            (stage, *self._score_receiver(stage, donor))
            for stage in range(self.scheduler.config.num_stages)
            if stage != donor
        ]
        scored = [(stage, score, reason) for stage, score, reason in scored if score > 0]
        scored.sort(key=lambda item: item[1], reverse=True)
        if self.receiver_search_limit is None:
            return scored
        return scored[: self.receiver_search_limit]

    def search_best_transfer(self, donor: int, receiver: int) -> Optional[TransferResult]:
        makespan_before = self.scheduler.get_makespan_ns()
        anchor_candidates = []
        for node_id in self._mutable_nodes(donor):
            dopt = self.dopt.get(node_id, 0.0)
            margin = self.safety_margin.get(node_id, 0.0)
            if dopt > margin and math.isfinite(margin):
                anchor_candidates.append((node_id, dopt - margin))

        if not anchor_candidates:
            return None

        anchor_candidates.sort(key=lambda item: item[1], reverse=True)
        if self.anchor_search_limit is None:
            anchors = [node_id for node_id, _ in anchor_candidates]
        else:
            anchors = [node_id for node_id, _ in anchor_candidates[: self.anchor_search_limit]]
        best: Optional[TransferResult] = None

        for anchor in anchors:
            hi = self._lambda_upper_bound_for_anchor(donor, receiver, anchor)
            if hi <= 0:
                continue

            coarse_points = []
            for i in range(8):
                t = i / 7
                lo = max(1e-12, hi * 0.01)
                lam = math.exp(math.log(lo) * (1 - t) + math.log(hi) * t)
                coarse_points.append(lam)

            best_for_anchor: Optional[TransferResult] = None
            for lam in coarse_points:
                result = self._eval_lambda_anchor(donor, receiver, lam, anchor, makespan_before)
                if result and result.is_valid:
                    if best_for_anchor is None or result.actual_reduction > best_for_anchor.actual_reduction:
                        best_for_anchor = result

            if best_for_anchor is None:
                continue

            refined = self.refine_anchor(best_for_anchor, hi)
            if best is None or refined.actual_reduction > best.actual_reduction:
                best = refined

        return best

    def find_best_transfer(self) -> Optional[TransferResult]:
        best: Optional[TransferResult] = None
        for donor, _, _ in self.pick_donors():
            for receiver, _, _ in self.pick_receivers(donor):
                result = self.search_best_transfer(donor, receiver)
                if result and result.is_valid:
                    if best is None or result.actual_reduction > best.actual_reduction:
                        best = result
        return best

    def optimize(self, verbose: bool = True) -> Tuple[PipelineSchedulerBase, List[IterationRecord]]:
        self.scheduler.recompute_schedule()
        self.history = []
        initial_makespan = self.scheduler.get_makespan_ns()
        no_progress_count = 0
        small_improvement_count = 0

        if verbose:
            print("=" * 80)
            print(f"Movable Workload Optimizer ({self.search_mode} search)")
            print(f"Initial makespan: {initial_makespan / NS_PER_MS:.3f} ms")
            print("=" * 80)

        for iteration in range(1, self.max_iterations + 1):
            self._refresh_analyzer()
            makespan_before = self.scheduler.get_makespan_ns()
            best = self.find_best_transfer()

            if not best or not best.is_valid:
                no_progress_count += 1
                if verbose:
                    print(f"[Iter {iteration}] no valid transfer ({no_progress_count}/3)")
                if no_progress_count >= 3:
                    break
                continue

            no_progress_count = 0
            donor_f, receiver_f, donor_eff, receiver_eff = self.model.apply_transfer(
                best.donor,
                best.receiver,
                best.lambda_f,
            )
            makespan_after = self.scheduler.get_makespan_ns()

            record = IterationRecord(
                iteration=iteration,
                donor=best.donor,
                receiver=best.receiver,
                lambda_f=best.lambda_f,
                certified_delta=best.certified_delta,
                anchor=best.anchor,
                makespan_before=makespan_before,
                makespan_after=makespan_after,
                donor_f_comp=donor_f,
                receiver_f_comp=receiver_f,
                donor_effective=donor_eff,
                receiver_effective=receiver_eff,
            )
            self.history.append(record)

            if verbose:
                print(
                    f"[Iter {iteration:02d}] {record.donor}->{record.receiver} "
                    f"lambda_F={record.lambda_f / NS_PER_MS:.4f} ms "
                    f"anchor={record.anchor} "
                    f"makespan {record.makespan_before / NS_PER_MS:.3f}"
                    f"->{record.makespan_after / NS_PER_MS:.3f} ms "
                    f"improve={record.improvement_ratio * 100:.3f}%"
                )

            if record.improvement_ratio < self.min_improvement_ratio:
                small_improvement_count += 1
                if verbose:
                    print(
                        f"[Iter {iteration}] improvement below threshold "
                        f"({small_improvement_count}/{self._SMALL_IMPROVEMENT_PATIENCE})"
                    )
                if small_improvement_count >= self._SMALL_IMPROVEMENT_PATIENCE:
                    if verbose:
                        print(f"[Iter {iteration}] small-improvement patience exhausted; stopping.")
                    break
            else:
                small_improvement_count = 0

        if verbose:
            final_makespan = self.scheduler.get_makespan_ns()
            total_reduction = initial_makespan - final_makespan
            print("=" * 80)
            print(
                f"Complete: {initial_makespan / NS_PER_MS:.3f}"
                f"->{final_makespan / NS_PER_MS:.3f} ms "
                f"delta={total_reduction / NS_PER_MS:.3f} ms"
            )
            print(f"Iterations: {len(self.history)}")
            print("=" * 80)

        return self.scheduler, self.history

    def get_summary_df(self):
        if pd is None:
            raise ImportError("pandas is required for get_summary_df()")
        return pd.DataFrame(
            [
                {
                    "iteration": r.iteration,
                    "donor": r.donor,
                    "receiver": r.receiver,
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


@dataclass(frozen=True)
class LambdaEvaluation:
    result: TransferResult
    slope_min: float
    slope_max: float


class MovableWorkloadOptimizerConvex(MovableWorkloadOptimizerBaseline):
    """Baseline-compatible optimizer with convex subgradient lambda search."""

    _SEARCH_MODE = "convex_subgradient"
    _LINE_SEARCH_ITERS = 32
    _SLOPE_TOL = 1e-7
    _BOUNDARY_EPS = 1e-9

    def _lambda_lower_bound_for_anchor(self, donor: int, anchor: str, hi: float) -> float:
        s_anchor = self.model.node_rho(anchor) * self._node_comp_coeff(anchor, donor)
        if s_anchor <= 1e-12:
            return 0.0

        j_anchor = self.safety_margin.get(anchor, 0.0)
        if not math.isfinite(j_anchor) or j_anchor <= 0:
            return max(1e-12, hi * self._BOUNDARY_EPS)
        return max((j_anchor / s_anchor) * 1.001, hi * self._BOUNDARY_EPS, 1e-12)

    def _lambda_slope_map(self, donor: int, receiver: int) -> Dict[str, float]:
        slopes: Dict[str, float] = {}
        donor_pairs = self.model.get_mutable_pairs(donor)
        receiver_pairs = self.model.get_mutable_pairs(receiver)
        if not donor_pairs or not receiver_pairs:
            return slopes

        for pair in donor_pairs:
            slopes[pair.f_id] = slopes.get(pair.f_id, 0.0) - self.model.node_rho(pair.f_id)
            slopes[pair.b_id] = slopes.get(pair.b_id, 0.0) - self.model.node_rho(pair.b_id) * pair.alpha

        receiver_f_coeff = len(donor_pairs) / len(receiver_pairs)
        for pair in receiver_pairs:
            slopes[pair.f_id] = slopes.get(pair.f_id, 0.0) + self.model.node_rho(pair.f_id) * receiver_f_coeff
            slopes[pair.b_id] = (
                slopes.get(pair.b_id, 0.0)
                + self.model.node_rho(pair.b_id) * pair.alpha * receiver_f_coeff
            )
        return slopes

    def _critical_path_slope_interval(
        self,
        scheduler: PipelineSchedulerBase,
        node_slopes: Dict[str, float],
    ) -> Tuple[float, float]:
        topo_order = list(nx.topological_sort(scheduler.graph)) if nx is not None else list(scheduler.graph.nodes)
        value: Dict[str, float] = {}
        slope_lo: Dict[str, float] = {}
        slope_hi: Dict[str, float] = {}
        tol = 1e-6

        for node_id in topo_order:
            pred_best = 0.0
            pred_slope_min = 0.0
            pred_slope_max = 0.0
            has_pred = False

            for pred_id in scheduler.graph.predecessors(node_id):
                edge_weight = float(scheduler.graph.edges[pred_id, node_id].get("weight", 0.0))
                candidate = value[pred_id] + edge_weight
                if not has_pred or candidate > pred_best + tol:
                    pred_best = candidate
                    pred_slope_min = slope_lo[pred_id]
                    pred_slope_max = slope_hi[pred_id]
                    has_pred = True
                elif abs(candidate - pred_best) <= tol:
                    pred_slope_min = min(pred_slope_min, slope_lo[pred_id])
                    pred_slope_max = max(pred_slope_max, slope_hi[pred_id])

            node_slope = node_slopes.get(node_id, 0.0)
            value[node_id] = pred_best + float(scheduler.nodes[node_id].duration)
            slope_lo[node_id] = pred_slope_min + node_slope
            slope_hi[node_id] = pred_slope_max + node_slope

        if not value:
            return 0.0, 0.0

        makespan = max(value.values())
        critical_nodes = [node_id for node_id, finish in value.items() if abs(finish - makespan) <= tol]
        return (
            min((slope_lo[node_id] for node_id in critical_nodes), default=0.0),
            max((slope_hi[node_id] for node_id in critical_nodes), default=0.0),
        )

    def _eval_lambda_anchor_with_slope(
        self,
        donor: int,
        receiver: int,
        lambda_f: float,
        anchor: str,
        makespan_before: float,
        node_slopes: Dict[str, float],
    ) -> Optional[LambdaEvaluation]:
        result = self._eval_lambda_anchor(donor, receiver, lambda_f, anchor, makespan_before)
        if not result:
            return None

        snapshot = self.model.snapshot()
        self.model.apply_transfer(donor, receiver, lambda_f)
        slope_min, slope_max = self._critical_path_slope_interval(self.scheduler, node_slopes)
        self.model.restore(snapshot)
        return LambdaEvaluation(result=result, slope_min=slope_min, slope_max=slope_max)

    def _convex_lambda_search(
        self,
        donor: int,
        receiver: int,
        anchor: str,
        lo: float,
        hi: float,
        makespan_before: float,
    ) -> Optional[TransferResult]:
        node_slopes = self._lambda_slope_map(donor, receiver)
        if not node_slopes or hi <= lo:
            return None

        hi = hi * (1.0 - self._BOUNDARY_EPS)
        if hi <= lo:
            return None

        best: Optional[LambdaEvaluation] = None

        def consider(lam: float) -> Optional[LambdaEvaluation]:
            nonlocal best
            if lam <= 0 or lam < lo or lam > hi:
                return None
            evaluation = self._eval_lambda_anchor_with_slope(
                donor,
                receiver,
                lam,
                anchor,
                makespan_before,
                node_slopes,
            )
            if evaluation and evaluation.result.is_valid and (
                best is None or evaluation.result.actual_reduction > best.result.actual_reduction
            ):
                best = evaluation
            return evaluation

        consider(lo)
        consider(hi)

        left = lo
        right = hi
        for _ in range(self._LINE_SEARCH_ITERS):
            mid = 0.5 * (left + right)
            if right - left <= max(1e-6, hi * 1e-9):
                break

            evaluation = consider(mid)
            if evaluation is None:
                right = mid
                continue
            if evaluation.slope_max < -self._SLOPE_TOL:
                left = mid
            elif evaluation.slope_min > self._SLOPE_TOL:
                right = mid
            else:
                width = right - left
                left = max(lo, mid - 0.05 * width)
                right = min(hi, mid + 0.05 * width)
                break

        for t in (0.25, 0.5, 0.75):
            consider(left * (1 - t) + right * t)
        if left > 0 and right > 0:
            for t in (0.25, 0.5, 0.75):
                consider(math.exp(math.log(left) * (1 - t) + math.log(right) * t))

        return best.result if best else None

    def search_best_transfer(self, donor: int, receiver: int) -> Optional[TransferResult]:
        makespan_before = self.scheduler.get_makespan_ns()
        anchor_candidates = []
        for node_id in self._mutable_nodes(donor):
            dopt = self.dopt.get(node_id, 0.0)
            margin = self.safety_margin.get(node_id, 0.0)
            if dopt > margin and math.isfinite(margin):
                anchor_candidates.append((node_id, dopt - margin))

        if not anchor_candidates:
            return None

        anchor_candidates.sort(key=lambda item: item[1], reverse=True)
        if self.anchor_search_limit is None:
            anchors = [node_id for node_id, _ in anchor_candidates]
        else:
            anchors = [node_id for node_id, _ in anchor_candidates[: self.anchor_search_limit]]

        best: Optional[TransferResult] = None
        for anchor in anchors:
            hi = self._lambda_upper_bound_for_anchor(donor, receiver, anchor)
            if hi <= 0:
                continue

            lo = self._lambda_lower_bound_for_anchor(donor, anchor, hi)
            result = self._convex_lambda_search(
                donor=donor,
                receiver=receiver,
                anchor=anchor,
                lo=lo,
                hi=hi,
                makespan_before=makespan_before,
            )
            if result and result.is_valid:
                if best is None or result.actual_reduction > best.actual_reduction:
                    best = result
        return best


OPTIMIZER_CLASSES = {
    "baseline": MovableWorkloadOptimizerBaseline,
    "convex": MovableWorkloadOptimizerConvex,
}


def create_movable_workload_optimizer(
    search_method: str,
    *args,
    **kwargs,
) -> MovableWorkloadOptimizerBaseline:
    """Build an optimizer by search method name."""
    try:
        optimizer_cls = OPTIMIZER_CLASSES[search_method]
    except KeyError as exc:
        choices = ", ".join(sorted(OPTIMIZER_CLASSES))
        raise ValueError(f"Unknown movable workload search method {search_method!r}; choose from: {choices}") from exc
    return optimizer_cls(*args, **kwargs)


# Default optimizer is the method used by the unified demo.
MovableWorkloadOptimizer = MovableWorkloadOptimizerConvex
