import argparse
import time
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from pipeline_base import PipelineSchedulerBase, ScheduleConfig
from sim_1F1B import Standard1F1BScheduler
from sim_vp1F1B import VirtualPipeline1F1BScheduler, VirtualPipelineConfig
from trace_loader import MBS_IntervalLoader
from utils import extract_and_validate_parallel_config
from visualizer import PipelineVisualizer


class OptimizedOptimizationAnalyzer:
    """Optimized analyzer for computing optimization_thresholds (Δ*) on large/complex DAGs."""

    def __init__(self, scheduler: "PipelineSchedulerBase"):
        self.scheduler = scheduler
        self.optimization_thresholds: Dict[str, float] = {}
        self.makespan = self._get_makespan_ns()
        self._edge_weight_cache: Dict[Tuple[str, str], float] = self._build_edge_weight_cache()
        self.earliest_start: Dict[str, float] = {}
        self.earliest_finish: Dict[str, float] = {}
        self.latest_start: Dict[str, float] = {}
        self.latest_finish: Dict[str, float] = {}
        self.slack: Dict[str, float] = {}
        self.is_critical: Dict[str, bool] = {}
        self._topo_order = []

    def _get_makespan_ns(self) -> float:
        if hasattr(self.scheduler, 'get_makespan_ns'):
            return self.scheduler.get_makespan_ns()
        if hasattr(self.scheduler, 'makespan') and self.scheduler.makespan is not None:
            return self.scheduler.makespan
        if not self.scheduler.nodes:
            return 0.0
        ends = [n.end_time_ns for n in self.scheduler.nodes.values()]
        starts = [n.start_time_ns for n in self.scheduler.nodes.values()]
        return max(ends) - min(starts) if ends else 0.0

    def _build_edge_weight_cache(self) -> Dict[Tuple[str, str], float]:
        cache = {}
        if hasattr(self.scheduler, 'graph') and self.scheduler.graph:
            for u, v, data in self.scheduler.graph.edges(data=True):
                cache[(u, v)] = data.get('weight', 0.0)
        return cache

    def _get_edge_weight(self, u: str, v: str) -> float:
        return self._edge_weight_cache.get((u, v), 0.0)

    def _precompute_longest_paths(self):
        G = self.scheduler.graph
        self.earliest_start.clear()
        self.earliest_finish.clear()
        self.latest_start.clear()
        self.latest_finish.clear()
        self.slack.clear()
        self.is_critical.clear()

        topo_order = list(nx.topological_sort(G))
        self._topo_order = topo_order
        reverse_topo = list(reversed(topo_order))

        # Forward pass
        for node_id in topo_order:
            preds = list(G.predecessors(node_id))
            es = max((self.earliest_finish.get(p, 0.0) + self._get_edge_weight(p, node_id) for p in preds), default=0.0)
            self.earliest_start[node_id] = es
            self.earliest_finish[node_id] = es + self.scheduler.nodes[node_id].duration

        # Backward pass (fixed latest_start)
        sinks = [n for n in G.nodes() if G.out_degree(n) == 0]
        max_sink = max((self.earliest_finish.get(s, 0.0) for s in sinks), default=0.0)
        self.makespan = max_sink

        for node_id in reverse_topo:
            succs = list(G.successors(node_id))
            lf = max_sink if not succs else min((self.latest_start.get(s, max_sink) - self._get_edge_weight(node_id, s) for s in succs), default=max_sink)
            self.latest_finish[node_id] = lf
            self.latest_start[node_id] = lf - self.scheduler.nodes[node_id].duration

        # Mark critical path nodes
        for node_id in G.nodes():
            slack = self.latest_start[node_id] - self.earliest_start[node_id]
            self.slack[node_id] = slack
            self.is_critical[node_id] = abs(slack) < 1e-3

    def _compute_longest_path_in_subgraph(self, G: nx.DiGraph) -> float:
        if G.number_of_nodes() == 0:
            return 0.0

        topo_order = list(nx.topological_sort(G))
        earliest_finish: Dict[str, float] = {}

        for node_id in topo_order:
            preds = list(G.predecessors(node_id))
            es = max((earliest_finish.get(p, 0.0) + self._get_edge_weight(p, node_id) for p in preds), default=0.0)
            earliest_finish[node_id] = es + self.scheduler.nodes[node_id].duration

        sinks = [n for n in G.nodes() if G.out_degree(n) == 0]
        if sinks:
            return max((earliest_finish.get(s, 0.0) for s in sinks), default=0.0)
        return max(earliest_finish.values()) if earliest_finish else 0.0

    def _compute_longest_path_avoiding_node(self, excluded_node_id: str) -> float:
        earliest_finish: Dict[str, float] = {}

        for node_id in self._topo_order:
            if node_id == excluded_node_id:
                continue

            es = 0.0
            for pred_id in self.scheduler.graph.predecessors(node_id):
                if pred_id == excluded_node_id or pred_id not in earliest_finish:
                    continue
                es = max(es, earliest_finish[pred_id] + self._get_edge_weight(pred_id, node_id))

            earliest_finish[node_id] = es + self.scheduler.nodes[node_id].duration

        return max(earliest_finish.values(), default=0.0)

    def calculate_threshold_pure_path_optimized(self, node_id: str) -> float:
        if not self.is_critical.get(node_id, False):
            delta = 0.0
            self.optimization_thresholds[node_id] = delta
            return delta

        M_without_v = self._compute_longest_path_avoiding_node(node_id)
        delta = max(0.0, self.makespan - M_without_v)
        self.optimization_thresholds[node_id] = delta
        return delta

    def analyze_optimization_impact(self, min_threshold_ms: float = 0.1) -> pd.DataFrame:
        start_time = time.time()
        self._precompute_longest_paths()
        self.optimization_thresholds.clear()

        candidates = [nid for nid in self._topo_order if self.is_critical.get(nid, False)]
        candidate_set = set(candidates)

        results = []
        for i, node_id in enumerate(candidates):
            if i % max(1, len(candidates) // 10) == 0:
                pass  # progress can be added externally if needed

            delta = self.calculate_threshold_pure_path_optimized(node_id)
            node = self.scheduler.nodes[node_id]

            results.append({
                'Node ID': node_id,
                'Stage': getattr(node, 'stage_id', getattr(node, 'stage', None)),
                'Microbatch': getattr(node, 'batch_id', getattr(node, 'microbatch', None)),
                'Phase': getattr(node, 'phase', None),
                'Duration (ms)': node.duration / 1e6,
                'Optimization Threshold Δ* (ms)': delta / 1e6,
                'Is Critical': self.is_critical.get(node_id, False)
            })

        # Fill remaining nodes
        for node_id in self.scheduler.nodes:
            if node_id in candidate_set:
                continue
            if node_id not in self.optimization_thresholds:
                self.optimization_thresholds[node_id] = 0.0
            node = self.scheduler.nodes[node_id]
            results.append({
                'Node ID': node_id,
                'Stage': getattr(node, 'stage_id', getattr(node, 'stage', None)),
                'Microbatch': getattr(node, 'batch_id', getattr(node, 'microbatch', None)),
                'Phase': getattr(node, 'phase', None),
                'Duration (ms)': node.duration / 1e6,
                'Optimization Threshold Δ* (ms)': 0.0,
                'Is Critical': False
            })

        df = pd.DataFrame(results)
        df['Impact Type'] = df.apply(self._classify_impact, axis=1)
        df = df.sort_values(by='Optimization Threshold Δ* (ms)', ascending=False).reset_index(drop=True)

        elapsed = time.time() - start_time
        self.impact_analysis_report = df
        return df

    def _classify_impact(self, row):
        t = row['Optimization Threshold Δ* (ms)']
        d = row['Duration (ms)']
        if t < 0.1:
            return 'Ineffective (Δ*≈0)'
        elif t < d * 0.3:
            return 'Low'
        elif t < d * 0.7:
            return 'Medium'
        else:
            return 'High'


def main():
    parser = argparse.ArgumentParser(description="Optimization Thresholds Demo with Trace")
    parser.add_argument("--folder", type=str, required=True, help="Path to trace data folder")
    parser.add_argument("--test_vp", action="store_true", help="Test VP 1F1B (default: Standard 1F1B)")
    parser.add_argument("--vpp", type=int, default=1, help="Virtual pipeline parallelism degree")
    args = parser.parse_args()

    folderpath = args.folder
    test_vp = args.test_vp
    vpp = args.vpp if test_vp else 1
    prefix = "vp" if test_vp else "std"

    # Load trace
    _, complete_pp_groups, _ = extract_and_validate_parallel_config(folderpath)
    loader = MBS_IntervalLoader(vpp=vpp)
    first_group = complete_pp_groups[0]
    loader.load_from_pp_group_paths(first_group['paths'], first_group['pp_group'])
    loader.print_summary()

    # Initialize scheduler
    if test_vp:
        num_devices = len(loader.pp_ranks)
        num_stages = num_devices * vpp
        config = VirtualPipelineConfig(num_stages=num_stages, num_microbatches=loader.num_microbatches, num_devices=num_devices)
        scheduler = VirtualPipeline1F1BScheduler(config)
    else:
        config = ScheduleConfig(num_stages=len(loader.pp_ranks), num_microbatches=loader.num_microbatches, num_devices=len(loader.pp_ranks))
        scheduler = Standard1F1BScheduler(config)

    # Build DAG
    scheduler.build_dag_from_trace(loader)

    # Compute optimization thresholds
    analyzer = OptimizedOptimizationAnalyzer(scheduler)
    report_df = analyzer.analyze_optimization_impact(min_threshold_ms=0.1)

    # Visualization
    viz = PipelineVisualizer(scheduler)
    viz.draw_gantt(f"{prefix}_trace_gantt.png", "Trace-aligned Pipeline Gantt")
    viz.draw_dag(f"{prefix}_trace_dag.png", "Trace-aligned Pipeline DAG")
    viz.draw_optimization_thresholds_gantt(analyzer,
                                           filename=f"{prefix}_optimization_thresholds_gantt.png",
                                           title=f"Optimization Thresholds Analysis - {prefix.upper()}")

    # Save report
    report_df.to_csv(f"{prefix}_optimization_thresholds_report.csv", index=False)


if __name__ == "__main__":
    main()
