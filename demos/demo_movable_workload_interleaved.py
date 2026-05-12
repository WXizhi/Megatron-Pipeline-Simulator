"""Demo: simulated interleaved 1F1B movable workload optimization.

Workflow:
  1. Build a simulated interleaved 1F1B PEG.
  2. Attach random physical computation ratios in [70%, 80%].
  3. Inject virtual-stage and competing-path bottleneck patterns.
  4. Run interleaved movable workload optimization step by step.
  5. Save initial slack/dominance and per-iteration dominance visualizations.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from mpl_toolkits.axes_grid1 import make_axes_locatable

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from movable_workload_interleaved_optimizer import InterleavedMovableWorkloadOptimizerConvex
from movable_workload_optimizer import IterationRecord, NS_PER_MS
from opt_dom import OptimizedOptimizationAnalyzer
from pipeline_base import OpType
from sim_vp1F1B import VirtualPipeline1F1BScheduler, VirtualPipelineConfig


DEFAULT_OUT_DIR = Path("movable_workload_interleaved_results")


def _stage_device(scheduler, stage: int) -> int:
    return stage % scheduler.config.num_devices


def _stage_chunk(scheduler, stage: int) -> int:
    return stage // scheduler.config.num_devices


def _format_stage(scheduler, stage: int) -> str:
    return f"VS{stage}(D{_stage_device(scheduler, stage)},C{_stage_chunk(scheduler, stage)})"


def validate_virtual_stage_units(scheduler) -> None:
    """Fail fast if the VP demo no longer exposes virtual stages as stage ids."""
    expected_stages = scheduler.config.num_devices * scheduler.config.num_stages_per_device
    if scheduler.config.num_stages != expected_stages:
        raise ValueError(
            f"VP stage layout mismatch: num_stages={scheduler.config.num_stages}, "
            f"devices={scheduler.config.num_devices}, "
            f"stages_per_device={scheduler.config.num_stages_per_device}"
        )

    for stage in range(scheduler.config.num_stages):
        expected_device = stage % scheduler.config.num_devices
        for op_type in (OpType.FORWARD, OpType.BACKWARD):
            node_id = scheduler.get_node_id(stage, 0, op_type)
            if node_id in scheduler.nodes and scheduler.nodes[node_id].device_id != expected_device:
                raise ValueError(
                    f"{node_id} is not mapped as a virtual stage: "
                    f"device={scheduler.nodes[node_id].device_id}, expected={expected_device}"
                )


def _node_label(task: Dict) -> str:
    stage = int(task["stage_id"])
    phase = task["type"]
    batch = task["id"].split("_b")[-1]
    return f"{phase}{batch}\nVS{stage}"


def build_simulated_interleaved_scheduler(
    num_devices: int,
    vpp: int,
    num_microbatches: int,
    fwd_ms: float,
    bwd_ms: float,
) -> VirtualPipeline1F1BScheduler:
    fwd_ns = fwd_ms * NS_PER_MS
    bwd_ns = bwd_ms * NS_PER_MS
    config = VirtualPipelineConfig(
        num_stages=num_devices * vpp,
        num_microbatches=num_microbatches,
        num_devices=num_devices,
        # VirtualPipelineConfig divides by num_stages_per_device.
        fwd_dur=fwd_ns * vpp,
        bwd_dur=bwd_ns * vpp,
        comm_latency=0.0,
    )
    scheduler = VirtualPipeline1F1BScheduler(config)
    scheduler.build_dag()
    validate_virtual_stage_units(scheduler)
    return scheduler


def attach_random_comp_ratios(
    scheduler,
    rng: random.Random,
    min_ratio: float = 0.70,
    max_ratio: float = 0.80,
) -> Tuple[float, float]:
    ratios = []
    for node in scheduler.nodes.values():
        ratio = rng.uniform(min_ratio, max_ratio)
        node.comp_ratio = ratio
        node.comm_comp_overlap_ratio = 0.0
        ratios.append(ratio)
    return min(ratios), max(ratios)


def _validate_stage_id(scheduler, stage: int) -> int:
    if stage < 0 or stage >= scheduler.config.num_stages:
        raise ValueError(
            f"virtual stage {stage} out of range [0, {scheduler.config.num_stages - 1}]"
        )
    return stage


def _default_non_tail_virtual_stages(scheduler) -> List[int]:
    """Use virtual stages away from the pipeline drain rank by default."""
    tail_device = scheduler.config.num_devices - 1
    stages = [
        stage
        for stage in range(scheduler.config.num_stages)
        if _stage_device(scheduler, stage) != tail_device
    ]
    return stages or list(range(scheduler.config.num_stages))


def _default_slow_virtual_stage(scheduler) -> int:
    """Use the actual last virtual stage for the last-stage injection mode."""
    return _validate_stage_id(scheduler, scheduler.config.num_stages - 1)


def _default_penultimate_device_virtual_stages(scheduler) -> List[int]:
    """A compact VP cluster with enough receiver slack for visible transfers."""
    target_device = max(0, scheduler.config.num_devices - 2)
    stages = [
        stage
        for stage in range(scheduler.config.num_stages)
        if _stage_device(scheduler, stage) == target_device
    ]
    return stages or _default_non_tail_virtual_stages(scheduler)


def _parse_stage_list(raw: str, scheduler, default: Sequence[int]) -> List[int]:
    if not raw:
        return list(default)

    stages = []
    for piece in raw.split(","):
        piece = piece.strip()
        if not piece:
            continue
        stages.append(_validate_stage_id(scheduler, int(piece)))
    if not stages:
        raise ValueError("stage list is empty after parsing")
    return sorted(set(stages))


def _format_stage_list(scheduler, stages: Sequence[int]) -> str:
    return ",".join(_format_stage(scheduler, stage) for stage in stages)


def _mutable_like_node_ids(
    scheduler,
    target_stages: Optional[Sequence[int]] = None,
) -> List[str]:
    ns = scheduler.config.num_stages
    nm = scheduler.config.num_microbatches
    target_stage_set = set(target_stages) if target_stages is not None else None
    excluded = {
        scheduler.get_node_id(stage, 0, OpType.FORWARD)
        for stage in range(ns)
    }
    excluded.update(
        scheduler.get_node_id(stage, nm - 1, OpType.BACKWARD)
        for stage in range(ns)
    )
    excluded.add(scheduler.get_node_id(ns - 1, 0, OpType.BACKWARD))
    return [
        node_id
        for node_id, node in scheduler.nodes.items()
        if node_id not in excluded
        and (target_stage_set is None or node.stage_id in target_stage_set)
    ]


def inject_last_virtual_stage_range(
    scheduler,
    stage: int,
    fwd_ratio: float,
    bwd_ratio: float,
    first_mb: int,
    last_mb_exclusive: int,
) -> Dict[str, float]:
    stage = _validate_stage_id(scheduler, stage)
    updates = {}
    for mb in range(first_mb, min(last_mb_exclusive, scheduler.config.num_microbatches)):
        for op_type, ratio in ((OpType.FORWARD, fwd_ratio), (OpType.BACKWARD, bwd_ratio)):
            node_id = scheduler.get_node_id(stage, mb, op_type)
            if node_id in scheduler.nodes:
                updates[node_id] = scheduler.nodes[node_id].duration * ratio
    for node_id, new_duration in updates.items():
        scheduler.nodes[node_id].duration = new_duration
    scheduler.recompute_schedule()
    return updates


def inject_random_scattered_bottlenecks(
    scheduler,
    rng: random.Random,
    count: int,
    min_ratio: float,
    max_ratio: float,
    target_stages: Optional[Sequence[int]] = None,
) -> Dict[str, float]:
    stages = list(target_stages) if target_stages is not None else list(range(scheduler.config.num_stages))
    candidates_by_stage = {
        stage: _mutable_like_node_ids(scheduler, target_stages=[stage])
        for stage in stages
    }
    for candidates in candidates_by_stage.values():
        rng.shuffle(candidates)

    selected: List[str] = []
    while len(selected) < count:
        made_progress = False
        shuffled_stages = list(stages)
        rng.shuffle(shuffled_stages)
        for stage in shuffled_stages:
            candidates = candidates_by_stage.get(stage, [])
            if not candidates:
                continue
            selected.append(candidates.pop())
            made_progress = True
            if len(selected) >= count:
                break
        if not made_progress:
            break

    updates = {}
    for node_id in selected:
        ratio = rng.uniform(min_ratio, max_ratio)
        updates[node_id] = scheduler.nodes[node_id].duration * ratio
    for node_id, new_duration in updates.items():
        scheduler.nodes[node_id].duration = new_duration
    scheduler.recompute_schedule()
    return updates


def inject_dominance_sparse_traps(
    scheduler,
    rng: random.Random,
    target_count: int,
    max_slack_ms: float,
    target_stages: Optional[Sequence[int]] = None,
    ceiling_stages: Optional[Sequence[int]] = None,
    ceiling_count: int = 0,
    ceiling_min_ratio: float = 1.0,
    ceiling_max_ratio: float = 1.0,
) -> Dict[str, float]:
    """Turn low-slack bypass nodes into critical ties with low dominance.

    This mirrors the competing-path intuition from figure_sec44.py: increasing a
    non-critical node by nearly its current slack makes it join the critical
    ceiling without becoming uniquely dominant.
    """

    updates = {}
    if ceiling_count > 0:
        updates.update(
            inject_random_scattered_bottlenecks(
                scheduler,
                rng,
                count=ceiling_count,
                min_ratio=ceiling_min_ratio,
                max_ratio=ceiling_max_ratio,
                target_stages=ceiling_stages,
            )
        )

    used = set(updates)
    max_slack_ns = max_slack_ms * NS_PER_MS
    for _ in range(target_count):
        analyzer = OptimizedOptimizationAnalyzer(scheduler)
        analyzer.analyze_optimization_impact()
        candidates = [
            node_id
            for node_id in _mutable_like_node_ids(scheduler, target_stages=target_stages)
            if node_id not in used
            and 1e3 < analyzer.slack.get(node_id, 0.0) <= max_slack_ns
        ]
        if not candidates:
            break
        rng.shuffle(candidates)
        candidates.sort(key=lambda node_id: analyzer.slack.get(node_id, 0.0))
        node_id = candidates[0]
        slack = analyzer.slack[node_id]
        delta = max(0.0, slack - 1e-6)
        if delta <= 0:
            used.add(node_id)
            continue
        scheduler.nodes[node_id].duration += delta
        updates[node_id] = scheduler.nodes[node_id].duration
        used.add(node_id)
        scheduler.recompute_schedule()
    return updates


def build_and_inject(args) -> Tuple[VirtualPipeline1F1BScheduler, Dict[str, object]]:
    rng = random.Random(args.seed)
    scheduler = build_simulated_interleaved_scheduler(
        num_devices=args.num_devices,
        vpp=args.vpp,
        num_microbatches=args.num_microbatches,
        fwd_ms=args.fwd_ms,
        bwd_ms=args.bwd_ms,
    )

    comp_min, comp_max = attach_random_comp_ratios(
        scheduler,
        rng,
        min_ratio=args.comp_ratio_min,
        max_ratio=args.comp_ratio_max,
    )

    for node in scheduler.nodes.values():
        node.duration *= rng.uniform(0.97, 1.03)
    scheduler.recompute_schedule()

    last_stage_updates = {}
    scattered_updates = {}
    trap_updates = {}
    non_tail_stages = _default_non_tail_virtual_stages(scheduler)
    movable_hot_stages = _default_penultimate_device_virtual_stages(scheduler)
    slow_stage = (
        _default_slow_virtual_stage(scheduler)
        if args.slow_stage is None
        else _validate_stage_id(scheduler, args.slow_stage)
    )
    scatter_stages = _parse_stage_list(args.scatter_stages, scheduler, movable_hot_stages)
    trap_stages = _parse_stage_list(args.trap_stages, scheduler, non_tail_stages)
    trap_ceiling_stages = _parse_stage_list(
        args.trap_ceiling_stages,
        scheduler,
        movable_hot_stages,
    )
    scatter_count = args.scatter_count
    scatter_min_ratio = args.scatter_min_ratio
    scatter_max_ratio = args.scatter_max_ratio
    trap_count = args.trap_count
    trap_ceiling_count = args.trap_ceiling_count
    all_mode_capped = args.inject_mode == "all"
    if all_mode_capped:
        # Keep the combined scenario optimizable: full-strength injections on
        # multiple VP clusters can consume every receiver's slack.
        scatter_count = min(scatter_count, max(4, args.num_microbatches // 2))
        scatter_min_ratio = min(scatter_min_ratio, 1.05)
        scatter_max_ratio = min(scatter_max_ratio, 1.20)
        trap_count = min(trap_count, max(4, args.num_devices * 2))
        trap_ceiling_count = 0

    steady_first = max(1, args.num_devices - 1)
    steady_last = max(steady_first + 1, args.num_microbatches - 1)
    if args.inject_mode in ("last-stage", "all"):
        last_stage_updates = inject_last_virtual_stage_range(
            scheduler,
            stage=slow_stage,
            fwd_ratio=args.last_stage_fwd_ratio,
            bwd_ratio=args.last_stage_bwd_ratio,
            first_mb=steady_first,
            last_mb_exclusive=steady_last,
        )

    if args.inject_mode in ("scattered", "all"):
        scattered_updates = inject_random_scattered_bottlenecks(
            scheduler,
            rng,
            count=scatter_count,
            min_ratio=scatter_min_ratio,
            max_ratio=scatter_max_ratio,
            target_stages=scatter_stages,
        )

    if args.inject_mode in ("traps", "all"):
        trap_updates = inject_dominance_sparse_traps(
            scheduler,
            rng,
            target_count=trap_count,
            max_slack_ms=args.trap_max_slack_ms,
            target_stages=trap_stages,
            ceiling_stages=trap_ceiling_stages,
            ceiling_count=trap_ceiling_count,
            ceiling_min_ratio=args.trap_ceiling_min_ratio,
            ceiling_max_ratio=args.trap_ceiling_max_ratio,
        )

    metadata = {
        "seed": args.seed,
        "inject_mode": args.inject_mode,
        "slow_stage": slow_stage,
        "slow_stage_label": _format_stage(scheduler, slow_stage),
        "scatter_stages": scatter_stages,
        "scatter_stage_labels": _format_stage_list(scheduler, scatter_stages),
        "trap_stages": trap_stages,
        "trap_stage_labels": _format_stage_list(scheduler, trap_stages),
        "trap_ceiling_stages": trap_ceiling_stages,
        "trap_ceiling_stage_labels": _format_stage_list(scheduler, trap_ceiling_stages),
        "all_mode_capped": all_mode_capped,
        "comp_ratio_min_observed": comp_min,
        "comp_ratio_max_observed": comp_max,
        "last_stage_updates": len(last_stage_updates),
        "scattered_updates": len(scattered_updates),
        "trap_updates": len(trap_updates),
    }
    return scheduler, metadata


def analyze_scheduler(scheduler) -> OptimizedOptimizationAnalyzer:
    analyzer = OptimizedOptimizationAnalyzer(scheduler)
    analyzer.analyze_optimization_impact()
    return analyzer


def metric_counts(scheduler, analyzer) -> Dict[str, int]:
    positive_dominance = [
        node_id
        for node_id, value in analyzer.optimization_thresholds.items()
        if 1e3 <= value < analyzer.makespan
    ]
    exact_critical = [
        node_id for node_id, is_critical in analyzer.is_critical.items() if is_critical
    ]
    near_critical = [
        node_id for node_id, slack in analyzer.slack.items() if slack <= 1.0 * NS_PER_MS
    ]
    return {
        "nodes": len(scheduler.nodes),
        "exact_critical": len(exact_critical),
        "near_critical_1ms": len(near_critical),
        "positive_dominance": len(positive_dominance),
    }


def dominance_distribution(scheduler, analyzer) -> Tuple[Dict[int, int], Dict[int, int]]:
    by_stage = {stage: 0 for stage in range(scheduler.config.num_stages)}
    by_device = {device: 0 for device in range(scheduler.config.num_devices)}
    for node_id, value in analyzer.optimization_thresholds.items():
        if not (1e3 <= value < analyzer.makespan):
            continue
        node = scheduler.nodes[node_id]
        by_stage[node.stage_id] += 1
        by_device[node.device_id] += 1
    return by_stage, by_device


def _format_distribution(values: Dict[int, int], prefix: str) -> str:
    return "[" + ", ".join(f"{prefix}{key}:{value}" for key, value in values.items()) + "]"


def _edge_weight(scheduler, src: str, dst: str) -> float:
    return float(scheduler.graph.edges[src, dst].get("weight", 0.0))


def analyze_all_critical_paths(
    scheduler,
    analyzer,
    tol_ns: float = 1e-3,
    slack_epsilon_ms: float = 1e-6,
    max_paths_to_write: int = 10000,
) -> Dict[str, object]:
    """Find all critical-path nodes/edges in the PEG.

    A node is included if at least one tight path through the node reaches the
    makespan. This is stronger than selecting one backtracked longest path and
    marks the union of all equal-length critical paths.
    """

    graph = scheduler.graph
    topo_order = list(nx.topological_sort(graph))
    tail_after_finish: Dict[str, float] = {}
    slack_epsilon_ns = max(float(tol_ns), float(slack_epsilon_ms) * NS_PER_MS)

    for node_id in reversed(topo_order):
        succs = list(graph.successors(node_id))
        tail_after_finish[node_id] = max(
            (
                _edge_weight(scheduler, node_id, succ_id)
                + scheduler.nodes[succ_id].duration
                + tail_after_finish.get(succ_id, 0.0)
                for succ_id in succs
            ),
            default=0.0,
        )

    makespan = float(analyzer.makespan)
    critical_nodes: Set[str] = set()
    normalized_slack: Dict[str, float] = {}
    for node_id in topo_order:
        path_through_node = analyzer.earliest_finish.get(node_id, 0.0) + tail_after_finish.get(node_id, 0.0)
        slack = analyzer.slack.get(node_id, float("inf"))
        slack_for_test = 0.0 if abs(slack) <= slack_epsilon_ns else slack
        normalized_slack[node_id] = slack_for_test
        if slack_for_test == 0.0:
            analyzer.slack[node_id] = 0.0
            analyzer.is_critical[node_id] = True
        if abs(path_through_node - makespan) <= slack_epsilon_ns or slack_for_test == 0.0:
            critical_nodes.add(node_id)

    critical_edges: List[Tuple[str, str]] = []
    critical_graph = nx.DiGraph()
    critical_graph.add_nodes_from(sorted(critical_nodes))
    for src, dst in graph.edges:
        if src not in critical_nodes or dst not in critical_nodes:
            continue
        tight_to_dst = (
            analyzer.earliest_finish.get(src, 0.0)
            + _edge_weight(scheduler, src, dst)
            - analyzer.earliest_start.get(dst, 0.0)
        )
        path_through_edge = (
            analyzer.earliest_finish.get(src, 0.0)
            + _edge_weight(scheduler, src, dst)
            + scheduler.nodes[dst].duration
            + tail_after_finish.get(dst, 0.0)
        )
        if abs(tight_to_dst) <= slack_epsilon_ns and abs(path_through_edge - makespan) <= slack_epsilon_ns:
            critical_edges.append((src, dst))
            critical_graph.add_edge(src, dst)

    sources = [node_id for node_id in critical_graph.nodes if critical_graph.in_degree(node_id) == 0]
    sinks = [
        node_id
        for node_id in critical_graph.nodes
        if critical_graph.out_degree(node_id) == 0
        and abs(analyzer.earliest_finish.get(node_id, 0.0) - makespan) <= slack_epsilon_ns
    ]
    if not sinks:
        sinks = [node_id for node_id in critical_graph.nodes if critical_graph.out_degree(node_id) == 0]

    reachable_from_sources: Set[str] = set()
    for source in sources:
        reachable_from_sources.add(source)
        reachable_from_sources.update(nx.descendants(critical_graph, source))

    reverse_critical_graph = critical_graph.reverse(copy=False)
    can_reach_sinks: Set[str] = set()
    for sink in sinks:
        can_reach_sinks.add(sink)
        can_reach_sinks.update(nx.descendants(reverse_critical_graph, sink))

    critical_nodes = critical_nodes & reachable_from_sources & can_reach_sinks
    critical_graph = critical_graph.subgraph(critical_nodes).copy()
    critical_edges = list(critical_graph.edges)
    sources = [node_id for node_id in critical_graph.nodes if critical_graph.in_degree(node_id) == 0]
    sinks = [
        node_id
        for node_id in critical_graph.nodes
        if critical_graph.out_degree(node_id) == 0
        and abs(analyzer.earliest_finish.get(node_id, 0.0) - makespan) <= slack_epsilon_ns
    ]
    if not sinks:
        sinks = [node_id for node_id in critical_graph.nodes if critical_graph.out_degree(node_id) == 0]

    path_counts = {node_id: 0 for node_id in critical_graph.nodes}
    for source in sources:
        path_counts[source] = 1
    for node_id in nx.topological_sort(critical_graph):
        for succ_id in critical_graph.successors(node_id):
            path_counts[succ_id] += path_counts[node_id]
    total_path_count = int(sum(path_counts.get(sink, 0) for sink in sinks))

    sink_set = set(sinks)
    paths: List[List[str]] = []
    truncated = False

    def dfs(node_id: str, path: List[str]) -> None:
        nonlocal truncated
        if len(paths) >= max_paths_to_write:
            truncated = True
            return
        if node_id in sink_set:
            paths.append(list(path))
            return
        for succ_id in sorted(critical_graph.successors(node_id)):
            path.append(succ_id)
            dfs(succ_id, path)
            path.pop()
            if truncated:
                return

    if max_paths_to_write > 0:
        for source in sorted(sources):
            dfs(source, [source])
            if truncated:
                break

    return {
        "critical_nodes": critical_nodes,
        "critical_edges": critical_edges,
        "critical_graph": critical_graph,
        "critical_sources": sources,
        "critical_sinks": sinks,
        "critical_path_count": total_path_count,
        "paths": paths,
        "paths_truncated": truncated or total_path_count > len(paths),
        "tail_after_finish": tail_after_finish,
        "normalized_slack": normalized_slack,
        "tol_ns": tol_ns,
        "slack_epsilon_ms": slack_epsilon_ms,
        "slack_epsilon_ns": slack_epsilon_ns,
    }


def save_node_metric_report(
    scheduler,
    analyzer,
    critical_info: Dict[str, object],
    out_dir: Path,
    tag: str,
) -> Path:
    critical_nodes = critical_info["critical_nodes"]
    normalized_slack = critical_info.get("normalized_slack", {})
    rows = []
    for node_id in sorted(scheduler.nodes):
        node = scheduler.nodes[node_id]
        dominance_ns = float(analyzer.optimization_thresholds.get(node_id, 0.0))
        slack_ns = float(normalized_slack.get(node_id, analyzer.slack.get(node_id, 0.0)))
        rows.append(
            {
                "node_id": node_id,
                "stage": node.stage_id,
                "device": node.device_id,
                "virtual_chunk": _stage_chunk(scheduler, node.stage_id),
                "microbatch": node.batch_id,
                "op_type": node.op_type.value,
                "start_ms": node.start_time_ns / NS_PER_MS,
                "end_ms": node.end_time_ns / NS_PER_MS,
                "duration_ms": node.duration / NS_PER_MS,
                "slack_ms": slack_ns / NS_PER_MS,
                "dominance_ms": dominance_ns / NS_PER_MS,
                "is_slack_critical": slack_ns == 0.0,
                "on_any_critical_path": node_id in critical_nodes,
            }
        )

    out_path = out_dir / f"{tag}_node_slack_dominance.csv"
    pd.DataFrame(rows).to_csv(out_path, index=False)
    return out_path


def save_critical_paths_report(
    scheduler,
    critical_info: Dict[str, object],
    out_dir: Path,
    tag: str,
) -> Tuple[Path, Path]:
    path_rows = []
    for path_index, path in enumerate(critical_info["paths"]):
        for node_index, node_id in enumerate(path):
            node = scheduler.nodes[node_id]
            path_rows.append(
                {
                    "path_index": path_index,
                    "node_index": node_index,
                    "node_id": node_id,
                    "stage": node.stage_id,
                    "device": node.device_id,
                    "virtual_chunk": _stage_chunk(scheduler, node.stage_id),
                    "microbatch": node.batch_id,
                    "op_type": node.op_type.value,
                }
            )

    summary_path = out_dir / f"{tag}_critical_path_summary.csv"
    paths_path = out_dir / f"{tag}_critical_paths.csv"
    pd.DataFrame(
        [
            {
                "critical_path_count": critical_info["critical_path_count"],
                "written_path_count": len(critical_info["paths"]),
                "paths_truncated": bool(critical_info["paths_truncated"]),
                "critical_node_count": len(critical_info["critical_nodes"]),
                "critical_edge_count": len(critical_info["critical_edges"]),
                "critical_source_count": len(critical_info["critical_sources"]),
                "critical_sink_count": len(critical_info["critical_sinks"]),
                "tol_ns": critical_info["tol_ns"],
                "slack_epsilon_ms": critical_info["slack_epsilon_ms"],
                "slack_epsilon_ns": critical_info["slack_epsilon_ns"],
            }
        ]
    ).to_csv(summary_path, index=False)
    pd.DataFrame(path_rows).to_csv(paths_path, index=False)
    return summary_path, paths_path


def draw_metric_gantt(
    scheduler,
    analyzer,
    out_path: Path,
    metric: str,
    title: str,
    critical_nodes: Optional[Set[str]] = None,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nodes_data = scheduler.get_visual_nodes()
    num_devices = scheduler.config.num_devices
    makespan = scheduler.get_makespan_ms()
    fig_height = max(4.2, num_devices * 0.9 + 0.7)
    fig, ax = plt.subplots(figsize=(14, fig_height))

    if metric == "slack":
        raw_values = analyzer.slack
        values_ms = [max(0.0, value / NS_PER_MS) for value in raw_values.values()]
        positive = [value for value in values_ms if value > 1e-6]
        vmax = float(np.percentile(positive, 90)) if positive else 1.0
        vmax = max(vmax, 1e-3)
        cmap = LinearSegmentedColormap.from_list("slack", ["#f97316", "#facc15", "#22c55e"])
        norm = Normalize(vmin=0.0, vmax=vmax)
        cbar_label = "Slack (ms)"

        def color_for(node_id):
            value_ms = max(0.0, raw_values.get(node_id, 0.0) / NS_PER_MS)
            return cmap(norm(min(value_ms, vmax)))

        def text_color_for(node_id):
            value_ms = max(0.0, raw_values.get(node_id, 0.0) / NS_PER_MS)
            return "white" if value_ms <= max(1e-3, 0.08 * vmax) else "#111827"

    elif metric == "dominance":
        raw_values = analyzer.optimization_thresholds
        finite_values = [
            value / NS_PER_MS
            for value in raw_values.values()
            if 1e3 <= value < analyzer.makespan
        ]
        vmax = float(np.percentile(finite_values, 95)) if finite_values else 1.0
        vmax = max(vmax, 1e-3)
        cmap = LinearSegmentedColormap.from_list("dominance", ["#99ebff", "#facc15", "#f87c63"])
        norm = Normalize(vmin=0.0, vmax=np.log1p(vmax))
        cbar_label = "Dominance (ms)"

        def color_for(node_id):
            value_ns = raw_values.get(node_id, analyzer.makespan)
            if value_ns < 1e3:
                return cmap(norm(0.0))
            if value_ns >= analyzer.makespan:
                return "#d1d5db"
            value_ms = min(value_ns / NS_PER_MS, vmax)
            return cmap(norm(np.log1p(value_ms)))

        def text_color_for(node_id):
            value_ns = raw_values.get(node_id, analyzer.makespan)
            if value_ns >= analyzer.makespan:
                return "#6b7280"
            value_ms = min(max(0.0, value_ns / NS_PER_MS), vmax)
            normalized = norm(np.log1p(value_ms))
            return "white" if normalized < 0.45 else "#111827"

    else:
        raise ValueError(f"unknown metric: {metric}")

    for dev_id in range(num_devices):
        y_pos = num_devices - 1 - dev_id
        for task in nodes_data.get(dev_id, []):
            start = task["start"]
            dur = task["duration"]
            if dur <= 0:
                continue
            node_id = task["id"]
            is_critical_path_node = critical_nodes is not None and node_id in critical_nodes
            rect = plt.Rectangle(
                (start, y_pos - 0.34),
                dur,
                0.68,
                facecolor=color_for(node_id),
                edgecolor="#e11d48" if metric == "slack" and is_critical_path_node else "#374151",
                linewidth=1.6 if metric == "slack" and is_critical_path_node else 0.55,
                alpha=0.92,
                zorder=30 if metric == "slack" and is_critical_path_node else 20,
            )
            ax.add_patch(rect)
            if dur >= 2.5:
                ax.text(
                    start + dur / 2,
                    y_pos,
                    _node_label(task),
                    ha="center",
                    va="center",
                    fontsize=5.2,
                    color=text_color_for(node_id),
                    zorder=40,
                    clip_on=True,
                )

    ax.set_title(title, fontsize=12, weight="bold", pad=8)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Device")
    ax.set_xlim(0, makespan * 1.02)
    ax.set_ylim(-0.5, num_devices - 0.5)
    ax.set_yticks(range(num_devices))
    ax.set_yticklabels([f"Device {num_devices - 1 - i}" for i in range(num_devices)])
    ax.grid(True, axis="x", alpha=0.25, linestyle="--", linewidth=0.55)
    ax.grid(False, axis="y")

    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="2%", pad=0.12)
    cbar = plt.colorbar(sm, cax=cax)
    if metric == "dominance":
        ticks = np.linspace(norm.vmin, norm.vmax, 5)
        cbar.set_ticks(ticks)
        labels = [f"{np.expm1(tick):.1f}" for tick in ticks]
        labels[-1] = f"{vmax:.1f}+"
        cbar.set_ticklabels(labels)
    cbar.set_label(cbar_label, rotation=270, labelpad=14)
    cbar.ax.tick_params(labelsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=240, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_analysis_artifacts(
    scheduler,
    out_dir: Path,
    tag: str,
    draw_slack: bool,
    critical_tol_ns: float,
    critical_slack_epsilon_ms: float,
    max_critical_paths_to_write: int,
) -> OptimizedOptimizationAnalyzer:
    analyzer = analyze_scheduler(scheduler)
    critical_info = analyze_all_critical_paths(
        scheduler,
        analyzer,
        tol_ns=critical_tol_ns,
        slack_epsilon_ms=critical_slack_epsilon_ms,
        max_paths_to_write=max_critical_paths_to_write,
    )
    node_report_path = save_node_metric_report(scheduler, analyzer, critical_info, out_dir, tag)
    critical_summary_path, critical_paths_path = save_critical_paths_report(
        scheduler,
        critical_info,
        out_dir,
        tag,
    )
    counts = metric_counts(scheduler, analyzer)
    by_stage, by_device = dominance_distribution(scheduler, analyzer)
    print(
        f"[{tag}] makespan={scheduler.get_makespan_ns() / NS_PER_MS:.3f} ms "
        f"critical={counts['exact_critical']}/{counts['nodes']} "
        f"critical_path_nodes={len(critical_info['critical_nodes'])} "
        f"critical_paths={critical_info['critical_path_count']} "
        f"written_paths={len(critical_info['paths'])} "
        f"slack_eps={critical_slack_epsilon_ms:g}ms "
        f"near_critical<=1ms={counts['near_critical_1ms']} "
        f"positive_dominance={counts['positive_dominance']}"
    )
    print(
        "           dominance_by_stage="
        f"{_format_distribution(by_stage, 'VS')} "
        f"dominance_by_device={_format_distribution(by_device, 'D')}"
    )
    print(
        f"           node_metrics: {node_report_path}\n"
        f"           critical_path_summary: {critical_summary_path}\n"
        f"           critical_paths: {critical_paths_path}"
    )
    if draw_slack:
        slack_path = draw_metric_gantt(
            scheduler,
            analyzer,
            out_dir / f"{tag}_slack.pdf",
            metric="slack",
            title=f"Interleaved 1F1B Slack - {tag}",
            critical_nodes=critical_info["critical_nodes"],
        )
        print(f"           slack: {slack_path}")

    dominance_path = draw_metric_gantt(
        scheduler,
        analyzer,
        out_dir / f"{tag}_dominance.pdf",
        metric="dominance",
        title=f"Interleaved 1F1B Dominance - {tag}",
    )
    print(f"           dominance: {dominance_path}")
    return analyzer


def run_stepwise_optimization(
    scheduler,
    out_dir: Path,
    max_iterations: int,
    draw_each_iter_dominance: bool,
    allow_same_device_transfer: bool,
    critical_tol_ns: float,
    critical_slack_epsilon_ms: float,
    max_critical_paths_to_write: int,
) -> List[IterationRecord]:
    optimizer = InterleavedMovableWorkloadOptimizerConvex(
        scheduler,
        max_iterations=max_iterations,
        analyzer_cls=OptimizedOptimizationAnalyzer,
        allow_same_device_transfer=allow_same_device_transfer,
    )
    history: List[IterationRecord] = []
    initial_makespan = scheduler.get_makespan_ns()

    print("\n" + "=" * 92)
    print(f"Interleaved Movable Workload Demo ({optimizer.search_mode})")
    print("=" * 92)
    print(f"Initial makespan: {initial_makespan / NS_PER_MS:.3f} ms")
    save_analysis_artifacts(
        scheduler,
        out_dir,
        "iter_00_initial",
        draw_slack=True,
        critical_tol_ns=critical_tol_ns,
        critical_slack_epsilon_ms=critical_slack_epsilon_ms,
        max_critical_paths_to_write=max_critical_paths_to_write,
    )
    print("-" * 92)

    no_progress_count = 0
    small_improvement_count = 0
    analyzer_current = True
    for iteration in range(1, max_iterations + 1):
        if not analyzer_current:
            optimizer._refresh_analyzer()
            analyzer_current = True
        makespan_before = scheduler.get_makespan_ns()
        best = optimizer.find_best_transfer()

        if not best or not best.is_valid:
            no_progress_count += 1
            print(f"[Iter {iteration:02d}] no valid transfer ({no_progress_count}/3)")
            if no_progress_count >= 3:
                break
            continue

        no_progress_count = 0
        donor_f, receiver_f, donor_eff, receiver_eff = optimizer.model.apply_transfer(
            best.donor,
            best.receiver,
            best.lambda_f,
        )
        makespan_after = scheduler.get_makespan_ns()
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
        optimizer.history.append(record)
        history.append(record)
        analyzer_current = False

        print(
            f"[Iter {iteration:02d}] donor={_format_stage(scheduler, record.donor)} "
            f"receiver={_format_stage(scheduler, record.receiver)} "
            f"anchor={record.anchor} lambda_F={record.lambda_f / NS_PER_MS:.4f} ms"
        )
        print(
            f"           makespan: {record.makespan_before / NS_PER_MS:.3f} -> "
            f"{record.makespan_after / NS_PER_MS:.3f} ms "
            f"(delta={record.reduction / NS_PER_MS:.3f} ms, "
            f"improve={record.improvement_ratio * 100:.3f}%)"
        )
        print(
            f"           workload: donor_F={record.donor_f_comp / NS_PER_MS:.4f} ms "
            f"receiver_F={record.receiver_f_comp / NS_PER_MS:.4f} ms "
            f"conservation_err={record.conservation_error / NS_PER_MS:.6f} ms"
        )
        print(
            f"           effective_duration: donor_reduce={record.donor_effective / NS_PER_MS:.4f} ms "
            f"receiver_increase={record.receiver_effective / NS_PER_MS:.4f} ms"
        )

        if draw_each_iter_dominance:
            save_analysis_artifacts(
                scheduler,
                out_dir,
                f"iter_{iteration:02d}_d{record.donor}_r{record.receiver}",
                draw_slack=False,
                critical_tol_ns=critical_tol_ns,
                critical_slack_epsilon_ms=critical_slack_epsilon_ms,
                max_critical_paths_to_write=max_critical_paths_to_write,
            )

        if record.improvement_ratio < optimizer.min_improvement_ratio:
            small_improvement_count += 1
            patience = getattr(optimizer, "_SMALL_IMPROVEMENT_PATIENCE", 1)
            print(
                f"[Iter {iteration:02d}] improvement below threshold "
                f"({small_improvement_count}/{patience})"
            )
            if small_improvement_count >= patience:
                print(f"[Iter {iteration:02d}] small-improvement patience exhausted; stopping.")
                break
        else:
            small_improvement_count = 0

    final_makespan = scheduler.get_makespan_ns()
    save_analysis_artifacts(
        scheduler,
        out_dir,
        "final",
        draw_slack=True,
        critical_tol_ns=critical_tol_ns,
        critical_slack_epsilon_ms=critical_slack_epsilon_ms,
        max_critical_paths_to_write=max_critical_paths_to_write,
    )
    print("-" * 92)
    print(
        f"Final makespan: {final_makespan / NS_PER_MS:.3f} ms "
        f"(total delta={(initial_makespan - final_makespan) / NS_PER_MS:.3f} ms)"
    )
    print(f"Iterations: {len(history)}")
    print("=" * 92)

    return history


def save_iteration_summary(history: List[IterationRecord], scheduler, out_dir: Path) -> Path:
    rows = []
    for record in history:
        rows.append(
            {
                "iteration": record.iteration,
                "donor_virtual_stage": record.donor,
                "donor_device": _stage_device(scheduler, record.donor),
                "donor_chunk": _stage_chunk(scheduler, record.donor),
                "receiver_virtual_stage": record.receiver,
                "receiver_device": _stage_device(scheduler, record.receiver),
                "receiver_chunk": _stage_chunk(scheduler, record.receiver),
                "anchor": record.anchor,
                "lambda_F_ms": record.lambda_f / NS_PER_MS,
                "certified_delta_ms": record.certified_delta / NS_PER_MS,
                "makespan_before_ms": record.makespan_before / NS_PER_MS,
                "makespan_after_ms": record.makespan_after / NS_PER_MS,
                "reduction_ms": record.reduction / NS_PER_MS,
                "improvement_percent": record.improvement_ratio * 100,
                "donor_F_comp_ms": record.donor_f_comp / NS_PER_MS,
                "receiver_F_comp_ms": record.receiver_f_comp / NS_PER_MS,
                "conservation_error_ms": record.conservation_error / NS_PER_MS,
                "donor_effective_ms": record.donor_effective / NS_PER_MS,
                "receiver_effective_ms": record.receiver_effective / NS_PER_MS,
            }
        )
    out_path = out_dir / "iteration_summary.csv"
    pd.DataFrame(rows).to_csv(out_path, index=False)
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Simulated interleaved 1F1B movable workload demo.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--inject-mode",
        choices=("last-stage", "scattered", "traps", "all"),
        default="traps",
        help=(
            "Injection scenario: last-stage virtual-stage slowdown, scattered bottlenecks, "
            "competing-path traps, or all combined."
        ),
    )
    parser.add_argument("--num-devices", type=int, default=4)
    parser.add_argument("--vpp", type=int, default=2)
    parser.add_argument("--num-microbatches", type=int, default=12)
    parser.add_argument("--fwd-ms", type=float, default=80.0)
    parser.add_argument("--bwd-ms", type=float, default=160.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--comp-ratio-min", type=float, default=0.70)
    parser.add_argument("--comp-ratio-max", type=float, default=0.80)
    parser.add_argument(
        "--slow-stage",
        type=int,
        default=None,
        help=(
            "Virtual stage slowed by last-stage mode. Default is the actual last "
            "virtual stage: num_stages - 1."
        ),
    )
    parser.add_argument("--last-stage-fwd-ratio", type=float, default=1.80)
    parser.add_argument("--last-stage-bwd-ratio", type=float, default=1.80)
    parser.add_argument(
        "--scatter-stages",
        type=str,
        default="",
        help=(
            "Comma-separated virtual stage ids for scattered mode. "
            "Default targets the virtual stages on the penultimate device."
        ),
    )
    parser.add_argument("--scatter-count", type=int, default=24)
    parser.add_argument("--scatter-min-ratio", type=float, default=1.25)
    parser.add_argument("--scatter-max-ratio", type=float, default=1.80)
    parser.add_argument(
        "--trap-stages",
        type=str,
        default="",
        help=(
            "Comma-separated virtual stage ids for competing-path traps. "
            "Default targets all non-tail-device virtual stages."
        ),
    )
    parser.add_argument("--trap-count", type=int, default=20)
    parser.add_argument("--trap-max-slack-ms", type=float, default=120.0)
    parser.add_argument(
        "--trap-ceiling-stages",
        type=str,
        default="",
        help=(
            "Comma-separated virtual stage ids used to create the competing-path "
            "critical ceiling. Default targets the penultimate-device virtual stages."
        ),
    )
    parser.add_argument("--trap-ceiling-count", type=int, default=18)
    parser.add_argument("--trap-ceiling-min-ratio", type=float, default=1.55)
    parser.add_argument("--trap-ceiling-max-ratio", type=float, default=1.85)
    parser.add_argument("--max-iterations", type=int, default=8)
    parser.add_argument(
        "--final-only-dominance",
        action="store_true",
        help="Only draw initial/final dominance, not per-iteration dominance.",
    )
    parser.add_argument(
        "--disallow-same-device-transfer",
        action="store_true",
        help="Forbid transfer between virtual stages on the same physical device.",
    )
    parser.add_argument(
        "--critical-tol-ns",
        type=float,
        default=1e-3,
        help="Tolerance in ns for tight critical-path node/edge detection.",
    )
    parser.add_argument(
        "--critical-slack-epsilon-ms",
        type=float,
        default=1e-6,
        help=(
            "Slack values with abs(slack_ms) <= this epsilon are normalized "
            "to zero before critical-path detection and CSV output."
        ),
    )
    parser.add_argument(
        "--max-critical-paths-to-write",
        type=int,
        default=10000,
        help=(
            "Maximum number of critical paths to enumerate in CSV. The slack "
            "figure still marks every node on any critical path even if this "
            "CSV output is truncated."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    scheduler, metadata = build_and_inject(args)
    print(f"Output dir: {args.out_dir.resolve()}")
    print(
        "Config: "
        f"devices={args.num_devices}, vpp={args.vpp}, "
        f"virtual_stages={scheduler.config.num_stages}, microbatches={args.num_microbatches}"
    )
    print(
        "Injection: "
        f"mode={metadata['inject_mode']}, seed={metadata['seed']}, "
        f"comp_ratio=[{metadata['comp_ratio_min_observed']:.3f}, "
        f"{metadata['comp_ratio_max_observed']:.3f}], "
        f"slow_stage={metadata['slow_stage_label']}, "
        f"scatter_stages={metadata['scatter_stage_labels']}, "
        f"trap_stages={metadata['trap_stage_labels']}, "
        f"trap_ceiling_stages={metadata['trap_ceiling_stage_labels']}, "
        f"all_mode_capped={metadata['all_mode_capped']}, "
        f"last_stage_updates={metadata['last_stage_updates']}, "
        f"scattered_updates={metadata['scattered_updates']}, "
        f"trap_updates={metadata['trap_updates']}"
    )

    history = run_stepwise_optimization(
        scheduler=scheduler,
        out_dir=args.out_dir,
        max_iterations=args.max_iterations,
        draw_each_iter_dominance=not args.final_only_dominance,
        allow_same_device_transfer=not args.disallow_same_device_transfer,
        critical_tol_ns=args.critical_tol_ns,
        critical_slack_epsilon_ms=args.critical_slack_epsilon_ms,
        max_critical_paths_to_write=args.max_critical_paths_to_write,
    )
    summary_path = save_iteration_summary(history, scheduler, args.out_dir)
    print(f"Summary CSV: {summary_path}")


if __name__ == "__main__":
    main()
