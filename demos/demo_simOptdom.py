"""Demo: dominance analysis on a perturbed simulated VP 1F1B schedule."""

from __future__ import annotations

import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from opt_dom import OptimizedOptimizationAnalyzer
from pipeline_base import OpType
from sim_vp1F1B import VirtualPipeline1F1BScheduler, VirtualPipelineConfig
from visualizer import PipelineVisualizer


def inject_random_bottlenecks(
    scheduler,
    num_bottlenecks: int = 15,
    min_ratio: float = 1.2,
    max_ratio: float = 2.5,
    seed: int = 42,
):
    """Scale a random set of forward/backward nodes to create synthetic bottlenecks."""
    if seed is not None:
        random.seed(seed)

    f_nodes = [nid for nid, n in scheduler.nodes.items() if n.op_type == OpType.FORWARD]
    b_nodes = [nid for nid, n in scheduler.nodes.items() if n.op_type == OpType.BACKWARD]
    selected_f = random.sample(f_nodes, min(num_bottlenecks // 2, len(f_nodes)))
    selected_b = random.sample(b_nodes, min(num_bottlenecks - len(selected_f), len(b_nodes)))

    updates = {}
    for node_id in selected_f + selected_b:
        ratio = random.uniform(min_ratio, max_ratio)
        updates[node_id] = scheduler.nodes[node_id].duration * ratio

    print(
        f"\n[Perturbation] Injecting bottlenecks into {len(updates)} nodes "
        f"(ratio: {min_ratio}x - {max_ratio}x)."
    )
    scheduler.batch_modify_durations(updates)
    return updates


def _find_threshold_column(report_df):
    for column in report_df.columns:
        if column.startswith("Optimization Threshold"):
            return column
    raise KeyError("No optimization-threshold column found in the analyzer report.")


def main() -> None:
    print("=" * 80)
    print("VP 1F1B demo: perturbation and dominance analysis")
    print("=" * 80)

    output_dir = Path("rebuttal_results")
    output_dir.mkdir(parents=True, exist_ok=True)

    config = VirtualPipelineConfig(
        num_stages=8,
        num_microbatches=16,
        num_devices=4,
        fwd_dur=100e6,
        bwd_dur=200e6,
        comm_latency=0.0,
    )

    scheduler = VirtualPipeline1F1BScheduler(config)
    print("\n[Step 1] Building the baseline VP 1F1B DAG.")
    scheduler.build_dag()
    initial_makespan_ms = scheduler.get_makespan_ms()
    print(f"Initial makespan: {initial_makespan_ms:.2f} ms")

    viz = PipelineVisualizer(scheduler)
    viz.draw_gantt(
        str(output_dir / "1_baseline_vp_gantt.png"),
        "Baseline VP 1F1B (No Perturbation)",
    )

    print("\n[Step 2] Injecting random bottlenecks.")
    inject_random_bottlenecks(
        scheduler,
        num_bottlenecks=20,
        min_ratio=1.5,
        max_ratio=3.0,
        seed=2026,
    )
    perturbed_makespan_ms = scheduler.get_makespan_ms()
    print(
        f"Perturbed makespan: {perturbed_makespan_ms:.2f} ms "
        f"(delta: +{perturbed_makespan_ms - initial_makespan_ms:.2f} ms)"
    )

    print("\n[Step 3] Running dominance analysis.")
    analyzer = OptimizedOptimizationAnalyzer(scheduler)
    report_df = analyzer.analyze_optimization_impact(min_threshold_ms=0.1)
    threshold_col = _find_threshold_column(report_df)
    effective_nodes = report_df[report_df[threshold_col] > 0.1]
    print(f"Found {len(effective_nodes)} nodes with threshold > 0.1 ms.")

    csv_path = output_dir / "2_optimization_analysis_report.csv"
    report_df.to_csv(csv_path, index=False)
    print(f"Analysis CSV saved to: {csv_path}")

    print("\n[Step 4] Generating visualizations.")
    viz_perturbed = PipelineVisualizer(scheduler)
    heatmap_path = output_dir / "3_vp_optimization_thresholds_gantt.png"
    viz_perturbed.draw_optimization_thresholds_gantt(
        analyzer,
        filename=str(heatmap_path),
        title="VP 1F1B Dominance Analysis",
    )
    print(f"Threshold Gantt saved to: {heatmap_path}")

    dag_path = output_dir / "4_perturbed_vp_dag.png"
    viz_perturbed.draw_dag(
        filename=str(dag_path),
        title="VP 1F1B Perturbed DAG",
    )
    print(f"Perturbed DAG saved to: {dag_path}")

    print("=" * 80)
    print(f"Demo completed. Results are in: {output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()
