import os
import pandas as pd
from typing import Dict, List, Tuple, Optional
from utils import *
from visualizer import PipelineVisualizer
import copy

class IntervalMerger:
    """Merges overlapping time intervals and calculates communication-computation overlap."""
    def __init__(self):
        self.step_columns = ['fwdstep_sliceid', 'bwdstep_sliceid', 'pp_sliceid', 
                            'dp_sliceid', 'opt_sliceid']
        self.filename_to_category = {
            'optimizer_computation.parquet': 'optimizer_computation',
            'dp_communication.parquet': 'dp_communication',
            'pp_communication.parquet': 'pp_communication',
            'bwd_communication.parquet': 'bwd_communication',
            'bwd_computation.parquet': 'bwd_computation',
            'fwd_communication.parquet': 'fwd_communication',
            'fwd_computation.parquet': 'fwd_computation',
            'bwd_computation_recompute.parquet': 'bwd_computation_recompute',
            'bwd_communication_recompute.parquet': 'bwd_communication_recompute'
        }

    @staticmethod
    def merge_intervals(intervals: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        """Merge overlapping intervals."""
        if not intervals:
            return []
        sorted_intervals = sorted(intervals, key=lambda x: x[0])
        merged = [sorted_intervals[0]]
        for current in sorted_intervals[1:]:
            last = merged[-1]
            if current[0] <= last[1]:
                merged[-1] = (last[0], max(last[1], current[1]))
            else:
                merged.append(current)
        return merged

    @staticmethod
    def merge_overlapping_intervals_vectorized(df_intervals: pd.DataFrame) -> pd.DataFrame:
        """Vectorized interval merging using pandas."""
        if df_intervals.empty:
            return pd.DataFrame(columns=['start_time', 'end_time', 'duration'])
        if len(df_intervals) == 1:
            result = df_intervals.copy()
            result['duration'] = result['end_time'] - result['start_time']
            return result
        df_sorted = df_intervals.sort_values('start_time').reset_index(drop=True)
        max_end_so_far = df_sorted['end_time'].shift(1).cummax()
        df_sorted['group_id'] = (df_sorted['start_time'] > max_end_so_far).cumsum()
        merged = df_sorted.groupby('group_id', as_index=False).agg({'start_time': 'min', 'end_time': 'max'})
        merged['duration'] = merged['end_time'] - merged['start_time']
        return merged.drop(columns=['group_id'])

    @staticmethod
    def calculate_total_duration(intervals: List[Tuple[float, float]]) -> float:
        """Calculate total duration after merging intervals."""
        merged = IntervalMerger.merge_intervals(intervals)
        return sum(end - start for start, end in merged)

    def detect_step_column(self, df: pd.DataFrame) -> Optional[str]:
        """Detect step column in DataFrame."""
        for col in self.step_columns:
            if col in df.columns:
                return col
        return None

    def load_parquet(self, filepath: str) -> pd.DataFrame:
        """Load parquet file."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"File not found: {filepath}")
        try:
            return pd.read_parquet(filepath)
        except Exception as e:
            raise IOError(f"Error loading {filepath}: {e}")

    def calculate_comm_comp_overlap(self, rank_path: str) -> pd.DataFrame:
        """Calculate communication-computation overlap for a rank."""
        file_mapping = {
            'Forward': {
                'comm': ['fwd_communication.parquet'],
                'comp': ['fwd_computation.parquet']
            },
            'Backward': {
                'comm': ['bwd_communication.parquet', 'bwd_communication_recompute.parquet'],
                'comp': ['bwd_computation.parquet', 'bwd_computation_recompute.parquet']
            }
        }
        results = []
        for phase in ['Forward', 'Backward']:
            comm_dfs = [self.load_parquet(os.path.join(rank_path, f)) 
                    for f in file_mapping[phase]['comm'] 
                    if os.path.exists(os.path.join(rank_path, f))]
            if not comm_dfs:
                continue
            comm_df = pd.concat(comm_dfs, ignore_index=True)
            comp_dfs = [self.load_parquet(os.path.join(rank_path, f)) 
                    for f in file_mapping[phase]['comp'] 
                    if os.path.exists(os.path.join(rank_path, f))]
            if not comp_dfs:
                continue
            comp_df = pd.concat(comp_dfs, ignore_index=True)
            comm_step_col = self.detect_step_column(comm_df)
            comp_step_col = self.detect_step_column(comp_df)
            if comm_step_col is None or comp_step_col is None:
                continue
            comm_df['end_time'] = comm_df['ts'] + comm_df['dur']
            comp_df['end_time'] = comp_df['ts'] + comp_df['dur']
            all_slice_ids = sorted(set(comm_df[comm_step_col].unique()) | set(comp_df[comp_step_col].unique()))
            slice_start_times = {}
            for slice_id in all_slice_ids:
                comm_slice = comm_df[comm_df[comm_step_col] == slice_id]
                comp_slice = comp_df[comp_df[comp_step_col] == slice_id]
                start_times = []
                if not comm_slice.empty:
                    start_times.append(comm_slice['ts'].min())
                if not comp_slice.empty:
                    start_times.append(comp_slice['ts'].min())
                if start_times:
                    slice_start_times[slice_id] = min(start_times)
            sorted_slice_ids = sorted(slice_start_times.keys(), key=lambda x: slice_start_times[x])
            slice_to_mbs = {slice_id: mbs_id for mbs_id, slice_id in enumerate(sorted_slice_ids)}
            for slice_id in all_slice_ids:
                comm_mbs = comm_df[comm_df[comm_step_col] == slice_id]
                comp_mbs = comp_df[comp_df[comp_step_col] == slice_id]
                if comm_mbs.empty and comp_mbs.empty:
                    continue
                if not comp_mbs.empty:
                    comp_intervals = comp_mbs[['ts', 'end_time']].rename(columns={'ts': 'start_time'})
                    comp_merged = self.merge_overlapping_intervals_vectorized(comp_intervals)
                    actual_comp_time_ns = int(comp_merged['duration'].sum())
                else:
                    actual_comp_time_ns = 0
                overlap_ns = self._calculate_overlap_time(
                    comm_mbs[['ts', 'end_time']].values.tolist() if not comm_mbs.empty else [],
                    comp_mbs[['ts', 'end_time']].values.tolist() if not comp_mbs.empty else []
                )
                results.append({
                    'phase': phase,
                    'mbs_id': slice_to_mbs[slice_id],
                    'actual_comp_time_ns': actual_comp_time_ns,
                    'comm_comp_overlap_time_ns': overlap_ns
                })
        return pd.DataFrame(results)

    def _calculate_overlap_time(self, intervals1: List[List[int]], intervals2: List[List[int]]) -> int:
        """Calculate overlap time between two interval sets."""
        if not intervals1 or not intervals2:
            return 0
        merged1 = self._merge_interval_list(intervals1)
        merged2 = self._merge_interval_list(intervals2)
        total_overlap = 0
        for start1, end1 in merged1:
            for start2, end2 in merged2:
                overlap_start = max(start1, start2)
                overlap_end = min(end1, end2)
                if overlap_start < overlap_end:
                    total_overlap += (overlap_end - overlap_start)
        return int(total_overlap)

    def _merge_interval_list(self, intervals: List[List[int]]) -> List[Tuple[int, int]]:
        """Merge overlapping intervals in a list."""
        if not intervals:
            return []
        df = pd.DataFrame(intervals, columns=['start_time', 'end_time'])
        merged_df = self.merge_overlapping_intervals_vectorized(df)
        return list(zip(merged_df['start_time'].values, merged_df['end_time'].values))


class MBS_IntervalLoader:
    """Load microbatch execution intervals from trace data."""
    def __init__(self, vpp: int = 1):
        """
        Initialize loader.
        
        Args:
            vpp: Virtual pipeline parallelism degree (chunks per device).
                 vpp=1: Standard 1F1B, vpp>1: VP 1F1B (interleaved)
        """
        self.vpp = vpp
        self.pp_ranks = []
        self.node_intervals = {}
        self.node_comp_ratio = {}
        self.node_overlap_ratio = {}
        self.num_microbatches = 0

    def load_from_pp_group_paths(self, pp_group_paths: List[str], pp_ranks: List[int]) -> Dict[str, Tuple[int, int]]:
        """Load data from PP group paths using commcompOverlap_analysis CSV files."""
        if len(pp_group_paths) != len(pp_ranks):
            raise ValueError(f"Path count ({len(pp_group_paths)}) != rank count ({len(pp_ranks)})")
        self.pp_ranks = pp_ranks
        node_durations = {}
        node_intervals = {}
        node_comp_ratio = {}
        node_overlap_ratio = {}
        first_overlap_csv = os.path.join(pp_group_paths[0], f'Rank{pp_ranks[0]}_commcompOverlap_analysis.csv')
        if not os.path.exists(first_overlap_csv):
            raise FileNotFoundError(f"Overlap analysis CSV not found: {first_overlap_csv}")
        df_first = pd.read_csv(first_overlap_csv)
        self.num_microbatches = self._infer_num_microbatches(df_first)
        for stage_idx, (rank, path) in enumerate(zip(pp_ranks, pp_group_paths)):
            overlap_csv = os.path.join(path, f'Rank{rank}_commcompOverlap_analysis.csv')
            if not os.path.exists(overlap_csv):
                raise FileNotFoundError(f"Overlap analysis CSV not found: {overlap_csv}")
            overlap_df = pd.read_csv(overlap_csv)
            required_cols = ['phase', 'mbs_id', 'start_time', 'wall_clock_ns', 
                           'actual_comp_time_ns', 'comm_comp_overlap_time_ns']
            missing_cols = [col for col in required_cols if col not in overlap_df.columns]
            if missing_cols:
                raise ValueError(f"CSV missing required columns: {missing_cols}")
            for mb in range(self.num_microbatches):
                fwd_node_id = f"F_{stage_idx}_{mb}"
                fwd_row = overlap_df[(overlap_df['phase'] == 'Forward') & (overlap_df['mbs_id'] == mb)]
                if not fwd_row.empty:
                    fwd_duration = int(fwd_row['wall_clock_ns'].iloc[0])
                    fwd_start = int(fwd_row['start_time'].iloc[0])
                    fwd_end = fwd_start + fwd_duration
                    node_durations[fwd_node_id] = fwd_duration
                    node_intervals[fwd_node_id] = (fwd_start, fwd_end)
                    actual_comp_time = int(fwd_row['actual_comp_time_ns'].iloc[0])
                    overlap_time = int(fwd_row['comm_comp_overlap_time_ns'].iloc[0])
                    node_comp_ratio[fwd_node_id] = actual_comp_time / fwd_duration if fwd_duration > 0 else 0.0
                    node_overlap_ratio[fwd_node_id] = overlap_time / fwd_duration if fwd_duration > 0 else 0.0
                bwd_node_id = f"B_{stage_idx}_{mb}"
                bwd_row = overlap_df[(overlap_df['phase'] == 'Backward') & (overlap_df['mbs_id'] == mb)]
                if not bwd_row.empty:
                    bwd_duration = int(bwd_row['wall_clock_ns'].iloc[0])
                    bwd_start = int(bwd_row['start_time'].iloc[0])
                    bwd_end = bwd_start + bwd_duration
                    node_durations[bwd_node_id] = bwd_duration
                    node_intervals[bwd_node_id] = (bwd_start, bwd_end)
                    actual_comp_time = int(bwd_row['actual_comp_time_ns'].iloc[0])
                    overlap_time = int(bwd_row['comm_comp_overlap_time_ns'].iloc[0])
                    node_comp_ratio[bwd_node_id] = actual_comp_time / bwd_duration if bwd_duration > 0 else 0.0
                    node_overlap_ratio[bwd_node_id] = overlap_time / bwd_duration if bwd_duration > 0 else 0.0
        self.node_durations = node_durations
        self.node_intervals = node_intervals
        self.node_comp_ratio = node_comp_ratio
        self.node_overlap_ratio = node_overlap_ratio
        self.num_microbatches = self.num_microbatches // self.vpp
        return node_intervals

    def _infer_num_microbatches(self, df: pd.DataFrame) -> int:
        """
        Infer number of microbatches from overlap analysis CSV.
        
        Strategy:
        - Standard 1F1B (vpp=1): num_microbatches = count of unique mbs_ids
        - VP 1F1B (vpp>1): num_microbatches = (count of unique mbs_ids) / vpp
        
        In VP mode, same microbatch is processed by multiple chunks on same rank,
        so divide by vpp to get actual number of unique microbatches.
        """
        if 'mbs_id' not in df.columns:
            raise ValueError("CSV missing 'mbs_id' column")
        if 'phase' not in df.columns:
            raise ValueError("CSV missing 'phase' column")
        fwd_df = df[df['phase'] == 'Forward']
        if fwd_df.empty:
            raise ValueError("No 'Forward' phase records found")
        num_microbatches = fwd_df['mbs_id'].nunique()
        if num_microbatches == 0:
            raise ValueError("Inferred num_microbatches is 0")
        return num_microbatches

    def get_node_duration(self, node_id: str) -> float:
        """Get duration of a single node in nanoseconds."""
        return self.node_durations.get(node_id, 0.0)

    def get_node_interval(self, node_id: str) -> Tuple[int, int]:
        """Get time interval of a single node in nanoseconds."""
        return self.node_intervals.get(node_id, (0, 0))

    def get_node_comp_ratio(self, node_id: str) -> float:
        """Get computation time ratio of a single node."""
        return self.node_comp_ratio.get(node_id, 0.0)

    def get_node_overlap_ratio(self, node_id: str) -> float:
        """Get comm-comp overlap ratio of a single node."""
        return self.node_overlap_ratio.get(node_id, 0.0)

    def get_fwd_duration(self, stage_idx: int, mbs_id: int) -> Optional[float]:
        """Get forward duration in nanoseconds."""
        node_id = f"F_{stage_idx}_{mbs_id}"
        duration_ns = self.get_node_duration(node_id)
        return duration_ns if duration_ns else None

    def get_bwd_duration(self, stage_idx: int, mbs_id: int) -> Optional[float]:
        """Get backward duration in nanoseconds."""
        node_id = f"B_{stage_idx}_{mbs_id}"
        duration_ns = self.get_node_duration(node_id)
        return duration_ns if duration_ns else None

    def get_avg_fwd_duration(self, stage_idx: int) -> float:
        """Get average forward duration in milliseconds (for display)."""
        durations_ns = [self.get_fwd_duration(stage_idx, mb) for mb in range(self.num_microbatches)]
        valid = [d for d in durations_ns if d is not None]
        return (sum(valid) / len(valid) / 1e6) if valid else 0.0

    def get_avg_bwd_duration(self, stage_idx: int) -> float:
        """Get average backward duration in milliseconds (for display)."""
        durations_ns = [self.get_bwd_duration(stage_idx, mb) for mb in range(self.num_microbatches)]
        valid = [d for d in durations_ns if d is not None]
        return (sum(valid) / len(valid) / 1e6) if valid else 0.0

    def get_comp_ratio(self, stage_idx: int) -> float:
        """Get average computation ratio for a stage."""
        ratios = []
        for mb in range(self.num_microbatches):
            for node_id in [f"F_{stage_idx}_{mb}", f"B_{stage_idx}_{mb}"]:
                if node_id in self.node_comp_ratio:
                    ratios.append(self.node_comp_ratio[node_id])
        return sum(ratios) / len(ratios) if ratios else 0.0

    def print_summary(self) -> None:
        """Print summary of loaded data."""
        print(f"\n{'='*70}\nTrace Data Summary\n{'='*70}")
        print(f"VPP: {self.vpp}, Stages: {len(self.pp_ranks)}, Microbatches: {self.num_microbatches}")
        print(f"\n{'Stage':<8} {'Rank':<8} {'Avg FWD (ms)':<15} {'Avg BWD (ms)':<15} {'Comp Ratio':<12}\n{'-'*70}")
        for stage_idx, rank in enumerate(self.pp_ranks):
            avg_fwd = self.get_avg_fwd_duration(stage_idx)
            avg_bwd = self.get_avg_bwd_duration(stage_idx)
            comp_ratio = self.get_comp_ratio(stage_idx)
            print(f"{stage_idx:<8} {rank:<8} {avg_fwd:<15.2f} {avg_bwd:<15.2f} {comp_ratio:<12.3f}")
        print(f"{'='*70}\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Trace Loader Demo for Pipeline Parallel Scheduling")
    parser.add_argument("--folder", type=str, required=True, help="Path to trace data folder")
    parser.add_argument("--test_vp", action="store_true", help="Test VP 1F1B scheduler (default: Standard 1F1B)")
    parser.add_argument("--vpp", type=int, default=1, help="Virtual pipeline parallelism degree (default: 1)")
    parser.add_argument("--demo_inject", action="store_true", help="Run inject_latencies_from_trace alignment demo")
    args = parser.parse_args()

    folderpath = args.folder
    test_vp = args.test_vp
    vpp = args.vpp if test_vp else 1

    print("=" * 80)
    print(f"Folder: {folderpath}  |  Mode: {'VP 1F1B' if test_vp else 'Standard 1F1B'}  |  VPP: {vpp}")
    print("=" * 80)

    try:
        _, complete_pp_groups, _ = extract_and_validate_parallel_config(folderpath)
        loader = MBS_IntervalLoader(vpp=vpp)
        first_group = complete_pp_groups[0]
        loader.load_from_pp_group_paths(first_group['paths'], first_group['pp_group'])
        loader.print_summary()

        if test_vp:
            from sim_vp1F1B import VirtualPipeline1F1BScheduler, VirtualPipelineConfig
            from visualizer import PipelineVisualizer
            num_devices = len(loader.pp_ranks)
            num_stages = num_devices * vpp
            config = VirtualPipelineConfig(num_stages=num_stages, num_microbatches=loader.num_microbatches, num_devices=num_devices)
            scheduler = VirtualPipeline1F1BScheduler(config)
        else:
            from sim_1F1B import Standard1F1BScheduler, ScheduleConfig
            from visualizer import PipelineVisualizer
            config = ScheduleConfig(num_stages=len(loader.pp_ranks), num_microbatches=loader.num_microbatches, num_devices=len(loader.pp_ranks))
            scheduler = Standard1F1BScheduler(config)

        scheduler.build_dag()
        scheduler.load_durations_from_trace(loader)
        makespan = scheduler.get_makespan_ms()
        print(f"Trace-based Makespan: {makespan:.2f} ms")

        viz = PipelineVisualizer(scheduler)
        prefix = "vp_trace" if test_vp else "trace"
        viz.draw_gantt(f"{prefix}_based_schedule.png", title=f"{'VP ' if test_vp else ''}1F1B Schedule from Trace")
        viz.draw_dag(f"{prefix}_based_dag.png", title=f"{'VP ' if test_vp else ''}1F1B DAG from Trace")

        if args.demo_inject:
            print("\n" + "=" * 80)
            print("Step 1: Reset all edge weights to 0, recompute (baseline without latency injection)")
            print("=" * 80)

            for u, v in scheduler.graph.edges():
                scheduler.graph.edges[u, v]['weight'] = 0.0
            scheduler.recompute_schedule()

            step1_errs_start, step1_errs_end = [], []
            for node in scheduler.nodes.values():
                t_start = getattr(node, 'trace_start_time_ns', None)
                t_end   = getattr(node, 'trace_end_time_ns',   None)
                if t_start is None or t_end is None:
                    continue
                step1_errs_start.append(abs(node.start_time_ns - t_start))
                step1_errs_end.append(  abs(node.end_time_ns   - t_end))

            n = len(step1_errs_start)
            print(f"Nodes compared      : {n}")
            print(f"start_time_ns error : avg={sum(step1_errs_start)/n/1e6:.4f} ms  max={max(step1_errs_start)/1e6:.4f} ms")
            print(f"end_time_ns   error : avg={sum(step1_errs_end)/n/1e6:.4f} ms  max={max(step1_errs_end)/1e6:.4f} ms")
            print("(Errors expected to be large — edge latencies not injected yet)")

            print("\n" + "=" * 80)
            print("Step 2: inject_latencies_from_trace")
            print("=" * 80)

            stats = scheduler.inject_latencies_from_trace(
                default_non_critical_latency=0.0,
                preserve_existing_latency=False,
            )
            print(f"total_gap_injected_ms : {stats['total_gap_injected_ms']:.4f} ms")
            print(f"max_single_gap_ms     : {stats['max_single_gap_ms']:.4f} ms")
            print(f"edges_modified        : {stats['edges_modified']}")
            print(f"nodes_with_neg_gap    : {stats['nodes_with_negative_gap']}")

            print("\n" + "=" * 80)
            print("Step 3: Alignment check  (sim vs trace after injection, tolerance=1 ns)")
            print("=" * 80)

            TOLERANCE_NS = 1.0
            errs_start, errs_end, misaligned = [], [], []
            for nid, node in scheduler.nodes.items():
                t_start = getattr(node, 'trace_start_time_ns', None)
                t_end   = getattr(node, 'trace_end_time_ns',   None)
                if t_start is None or t_end is None:
                    continue
                err_start = abs(node.start_time_ns - t_start)
                err_end   = abs(node.end_time_ns   - t_end)
                errs_start.append(err_start)
                errs_end.append(err_end)
                if err_start > TOLERANCE_NS or err_end > TOLERANCE_NS:
                    misaligned.append((nid, t_start, node.start_time_ns, err_start,
                                           t_end,   node.end_time_ns,   err_end))

            n = len(errs_start)
            print(f"Nodes compared      : {n}")
            print(f"start_time_ns error : avg={sum(errs_start)/n/1e6:.6f} ms  max={max(errs_start)/1e6:.6f} ms")
            print(f"end_time_ns   error : avg={sum(errs_end)/n/1e6:.6f} ms  max={max(errs_end)/1e6:.6f} ms")
            print(f"Misaligned nodes    : {len(misaligned)} / {n}")

            if misaligned:
                print(f"\n  {'Node':<30} {'trace_start':>16} {'sim_start':>16} {'err_start(ns)':>14}"
                      f"  {'trace_end':>16} {'sim_end':>16} {'err_end(ns)':>12}")
                for row in misaligned[:10]:
                    nid, ts, ss, es, te, se, ee = row
                    print(f"  {nid:<30} {ts:>16.0f} {ss:>16.0f} {es:>14.1f}  {te:>16.0f} {se:>16.0f} {ee:>12.1f}")
                if len(misaligned) > 10:
                    print(f"  ... and {len(misaligned) - 10} more")
                print("\n[FAIL] Timestamps NOT perfectly aligned after injection.")
            else:
                print("\n[PASS] All node timestamps match trace within tolerance.")

        print("\n" + "=" * 80)
        print("Demo completed successfully!")
        print("=" * 80)

    except ImportError as e:
        import traceback
        print(f"Import error: {e}")
        traceback.print_exc()
    except FileNotFoundError as e:
        print(f"File not found: {e}")
    except ValueError as e:
        import traceback
        print(f"Validation error: {e}")
        traceback.print_exc()
    except Exception as e:
        import traceback
        print(f"Unexpected error: {e}")
        traceback.print_exc()