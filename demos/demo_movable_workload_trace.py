"""
Demo: trace-based Standard 1F1B movable workload optimization.

Workflow:
  1. Load trace data with MBS_IntervalLoader.
  2. Build a Standard 1F1B simulate PEG using trace durations.
  3. Attach physical computation ratios to scheduler nodes.
  4. Run movable workload optimization step by step.
  5. Save dominance visualizations before and after each iteration.

This demo intentionally lives outside core scheduler code.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from movable_workload_optimizer import (
    IterationRecord,
    OPTIMIZER_CLASSES,
    attach_trace_physical_profile,
)
from opt_dom import OptimizedOptimizationAnalyzer
from pipeline_base import ScheduleConfig
from sim_1F1B import Standard1F1BScheduler
from trace_loader import MBS_IntervalLoader
from utils import extract_and_validate_parallel_config
from visualizer import PipelineVisualizer


NS_PER_MS = 1e6


def find_complete_pp_groups_from_trace(folder: str) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Find complete PP groups using unique_parallel_groups in folder or its parent."""
    config_data, complete_pp_groups, _ = extract_and_validate_parallel_config(folder)
    if not complete_pp_groups:
        raise ValueError(f"No complete PP group found under: {folder}")
    return config_data, complete_pp_groups


def load_standard_1f1b_scheduler_for_pp_group(pp_group_entry: Dict[str, Any], print_summary: bool = True):
    """Build the zero-latency Standard 1F1B simulate PEG for one PP group entry."""
    loader = MBS_IntervalLoader(vpp=1)
    loader.load_from_pp_group_paths(pp_group_entry["paths"], pp_group_entry["pp_group"])
    if print_summary:
        loader.print_summary()

    config = ScheduleConfig(
        num_stages=len(loader.pp_ranks),
        num_microbatches=loader.num_microbatches,
        num_devices=len(loader.pp_ranks),
    )
    scheduler = Standard1F1BScheduler(config)
    scheduler.build_dag()
    scheduler.load_durations_from_trace(loader)
    for _, _, data in scheduler.graph.edges(data=True):
        data["weight"] = 0.0
    scheduler.reset_schedule()
    attach_trace_physical_profile(scheduler, loader)
    return scheduler, loader, pp_group_entry


def load_standard_1f1b_scheduler_from_trace(folder: str):
    """Load the first complete PP group. Kept for paper scripts and quick single-group checks."""
    _, complete_pp_groups = find_complete_pp_groups_from_trace(folder)
    scheduler, loader, first_group = load_standard_1f1b_scheduler_for_pp_group(complete_pp_groups[0])
    return scheduler, loader, first_group


def save_dominance_visualization(scheduler, out_dir: Path, tag: str, analyzer=None) -> Path:
    """Recompute dominance and save a threshold Gantt PDF."""
    analyzer = analyzer or OptimizedOptimizationAnalyzer(scheduler)
    if getattr(analyzer, "impact_analysis_report", None) is None:
        analyzer.analyze_optimization_impact()
    viz = PipelineVisualizer(scheduler)
    out_path = out_dir / f"{tag}_dominance.pdf"
    viz.draw_optimization_thresholds_gantt(
        analyzer,
        filename=str(out_path),
        title=f"Dominance Analysis - {tag}",
    )
    return out_path


def run_stepwise_optimization(
    scheduler,
    out_dir: Path,
    max_iterations: int,
    save_each_iter_dominance: bool = True,
    optimizer_name: str = "convex",
) -> List[IterationRecord]:
    """Run optimizer one iteration at a time so this demo can emit per-step artifacts."""
    optimizer_cls = OPTIMIZER_CLASSES[optimizer_name]
    optimizer = optimizer_cls(
        scheduler,
        max_iterations=max_iterations,
        analyzer_cls=OptimizedOptimizationAnalyzer,
    )

    history: List[IterationRecord] = []
    initial_makespan = scheduler.get_makespan_ns()
    print("\n" + "=" * 88)
    print(f"Movable Workload Optimization Demo ({optimizer.search_mode} search)")
    print("=" * 88)
    print(f"Initial makespan: {initial_makespan / NS_PER_MS:.3f} ms")
    print(f"Dominance: {save_dominance_visualization(scheduler, out_dir, 'iter_00_initial', optimizer.analyzer)}")
    print("-" * 88)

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

        dominance_path = None
        if save_each_iter_dominance:
            dominance_path = save_dominance_visualization(
                scheduler,
                out_dir,
                f"iter_{iteration:02d}_d{record.donor}_r{record.receiver}",
            )

        print(
            f"[Iter {iteration:02d}] donor={record.donor} receiver={record.receiver} "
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
        if dominance_path:
            print(f"           dominance: {dominance_path}")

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
    save_dominance_visualization(scheduler, out_dir, "final")
    print("-" * 88)
    print(
        f"Final makespan: {final_makespan / NS_PER_MS:.3f} ms "
        f"(total delta={(initial_makespan - final_makespan) / NS_PER_MS:.3f} ms)"
    )
    print(f"Iterations: {len(history)}")
    print("=" * 88)

    return history


def summarize_pp_group_result(
    iteration_name: str,
    pp_group_id: int,
    pp_group,
    status: str,
    initial_makespan: float = 0.0,
    final_makespan: float = 0.0,
    history: List[IterationRecord] | None = None,
    error_message: str = "",
    search_mode: str = "",
) -> Dict[str, Any]:
    history = history or []
    reduction = max(0.0, initial_makespan - final_makespan)
    donor_stages = sorted({record.donor for record in history})
    receiver_stages = sorted({record.receiver for record in history})
    return {
        "iteration": iteration_name,
        "pp_group_id": pp_group_id,
        "pp_group_name": str(pp_group),
        "num_ranks": len(pp_group),
        "status": status,
        "initial_makespan_ms": initial_makespan / NS_PER_MS,
        "optimized_makespan_ms": final_makespan / NS_PER_MS,
        "reduction_ms": reduction / NS_PER_MS,
        "reduction_percent": (reduction / initial_makespan * 100) if initial_makespan > 0 else 0.0,
        "total_iterations": len(history),
        "total_transferred_ms": sum(record.donor_f_comp for record in history) / NS_PER_MS,
        "donor_stages": ",".join(str(stage) for stage in donor_stages),
        "receiver_stages": ",".join(str(stage) for stage in receiver_stages),
        "error_message": error_message,
        "search_mode": search_mode,
    }


def run_all_pp_groups(
    folder: str,
    out_dir: Path,
    max_iterations: int,
    save_each_iter_dominance: bool = True,
    print_loader_summary: bool = True,
    max_pp_groups: int | None = None,
    optimizer_name: str = "convex",
) -> Path:
    _, complete_pp_groups = find_complete_pp_groups_from_trace(folder)
    total_complete_groups = len(complete_pp_groups)
    if max_pp_groups is not None:
        complete_pp_groups = complete_pp_groups[: max(0, max_pp_groups)]
    iteration_name = Path(folder).name
    rows: List[Dict[str, Any]] = []
    summary_path = out_dir / "all_iterations_optimization_results.csv"

    print(f"Found complete PP groups: {total_complete_groups}; processing: {len(complete_pp_groups)}")
    for pp_group_id, pp_group_entry in enumerate(complete_pp_groups):
        pp_group = pp_group_entry["pp_group"]
        group_dir = out_dir / f"pp_group_{pp_group_id:03d}"
        group_dir.mkdir(parents=True, exist_ok=True)

        print("\n" + "#" * 88)
        print(f"PP group {pp_group_id}: {pp_group}")
        print(f"Group output dir: {group_dir.resolve()}")
        print("#" * 88)

        initial_makespan = 0.0
        final_makespan = 0.0
        history: List[IterationRecord] = []
        try:
            scheduler, _, _ = load_standard_1f1b_scheduler_for_pp_group(
                pp_group_entry,
                print_summary=print_loader_summary,
            )
            initial_makespan = scheduler.get_makespan_ns()
            history = run_stepwise_optimization(
                scheduler=scheduler,
                out_dir=group_dir,
                max_iterations=max_iterations,
                save_each_iter_dominance=save_each_iter_dominance,
                optimizer_name=optimizer_name,
            )
            final_makespan = scheduler.get_makespan_ns()
            save_iteration_summary(history, group_dir)
            rows.append(
                summarize_pp_group_result(
                    iteration_name=iteration_name,
                    pp_group_id=pp_group_id,
                    pp_group=pp_group,
                    status="success",
                    initial_makespan=initial_makespan,
                    final_makespan=final_makespan,
                    history=history,
                    search_mode=optimizer_name,
                )
            )
            pd.DataFrame(rows).to_csv(summary_path, index=False)
        except Exception as exc:
            rows.append(
                summarize_pp_group_result(
                    iteration_name=iteration_name,
                    pp_group_id=pp_group_id,
                    pp_group=pp_group,
                    status="failed",
                    initial_makespan=initial_makespan,
                    final_makespan=final_makespan,
                    history=history,
                    error_message=str(exc),
                    search_mode=optimizer_name,
                )
            )
            pd.DataFrame(rows).to_csv(summary_path, index=False)
            print(f"[PP group {pp_group_id}] failed: {exc}")

    pd.DataFrame(rows).to_csv(summary_path, index=False)
    return summary_path


def save_iteration_summary(history: List[IterationRecord], out_dir: Path) -> Path:
    rows = [
        {
            "iteration": r.iteration,
            "donor": r.donor,
            "receiver": r.receiver,
            "anchor": r.anchor,
            "lambda_F_ms": r.lambda_f / NS_PER_MS,
            "certified_delta_ms": r.certified_delta / NS_PER_MS,
            "makespan_before_ms": r.makespan_before / NS_PER_MS,
            "makespan_after_ms": r.makespan_after / NS_PER_MS,
            "reduction_ms": r.reduction / NS_PER_MS,
            "improvement_percent": r.improvement_ratio * 100,
            "donor_F_comp_ms": r.donor_f_comp / NS_PER_MS,
            "receiver_F_comp_ms": r.receiver_f_comp / NS_PER_MS,
            "conservation_error_ms": r.conservation_error / NS_PER_MS,
            "donor_effective_ms": r.donor_effective / NS_PER_MS,
            "receiver_effective_ms": r.receiver_effective / NS_PER_MS,
        }
        for r in history
    ]
    out_path = out_dir / "iteration_summary.csv"
    pd.DataFrame(rows).to_csv(out_path, index=False)
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Trace-based movable workload optimization demo.")
    parser.add_argument("--folder", type=str, required=True, help="Trace iteration folder.")
    parser.add_argument("--out-dir", type=Path, default=Path("movable_workload_results_convex"))
    parser.add_argument("--max-iterations", type=int, default=10)
    parser.add_argument(
        "--optimizer",
        choices=sorted(OPTIMIZER_CLASSES),
        default="convex",
        help="Search method: baseline coarse-refine or convex subgradient.",
    )
    parser.add_argument(
        "--final-only-dominance",
        action="store_true",
        help="Only save initial/final dominance PDFs, not per-iteration dominance PDFs.",
    )
    parser.add_argument(
        "--quiet-loader-summary",
        action="store_true",
        help="Do not print the trace loader summary for every PP group.",
    )
    parser.add_argument(
        "--max-pp-groups",
        type=int,
        default=None,
        help="Optional debug limit. By default all complete PP groups are processed.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Output dir: {args.out_dir.resolve()}")
    summary_path = run_all_pp_groups(
        folder=args.folder,
        out_dir=args.out_dir,
        max_iterations=args.max_iterations,
        save_each_iter_dominance=not args.final_only_dominance,
        print_loader_summary=not args.quiet_loader_summary,
        max_pp_groups=args.max_pp_groups,
        optimizer_name=args.optimizer,
    )
    print(f"All PP groups summary CSV: {summary_path}")


if __name__ == "__main__":
    main()
