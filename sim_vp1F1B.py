# sim_vp1F1B.py
import matplotlib
matplotlib.use('Agg')
from typing import List, Tuple, Dict, Optional
from pipeline_base import PipelineSchedulerBase, ScheduleConfig, OpType, DepType
from visualizer import PipelineVisualizer


class VirtualPipelineConfig(ScheduleConfig):
    def __init__(self, num_stages: int, num_microbatches: int, num_devices: int,
                 fwd_dur: float = 1.0, bwd_dur: float = 2.0, comm_latency: float = 0.0,
                 microbatch_group_size: int = None):
        self.microbatch_group_size = microbatch_group_size if microbatch_group_size else num_devices
        self.num_stages_per_device = num_stages // num_devices
        super().__init__(num_stages, num_microbatches, num_devices,
                         fwd_dur / self.num_stages_per_device,
                         bwd_dur / self.num_stages_per_device, comm_latency)


class VirtualPipeline1F1BScheduler(PipelineSchedulerBase):
    def __init__(self, config: VirtualPipelineConfig):
        self.vp_config = config
        super().__init__(config)

    def _validate_config(self):
        if self.config.num_stages % self.config.num_devices != 0:
            raise ValueError(f"VirtualPipeline1F1B requires stages % devices == 0. "
                             f"Got stages={self.config.num_stages}, devices={self.config.num_devices}")

    def _map_stage_to_device(self, stage_id: int) -> int:
        return stage_id % self.config.num_devices

    def _get_warmup_count(self, device_id: int) -> int:
        num_devs = self.vp_config.num_devices
        stages_per_dev = self.vp_config.num_stages_per_device
        group_size = self.vp_config.microbatch_group_size
        total_mbs = self.vp_config.num_microbatches * stages_per_dev
        if num_devs > 1:
            warmup = (num_devs - device_id - 1) * 2
            warmup += (stages_per_dev - 1) * group_size
        else:
            warmup = 1
        return min(warmup, total_mbs)

    def _get_schedule_table(self) -> List[Tuple[int, int]]:
        num_mbs = self.vp_config.num_microbatches
        chunks = self.vp_config.num_stages_per_device
        group_size = self.vp_config.microbatch_group_size
        table = []
        for min_mb in range(0, num_mbs, group_size):
            max_mb = min(min_mb + group_size, num_mbs)
            for chunk in range(chunks):
                for mb in range(min_mb, max_mb):
                    table.append((mb, chunk))
        return table

    def _convert_to_execution_order(self, warmup: int, table: List[Tuple[int, int]]) -> List[int]:
        num_chunks = self.vp_config.num_stages_per_device
        _, chunk_id_table = zip(*table)
        fwd_order = [chunk + 1 for chunk in chunk_id_table]
        bwd_order = [chunk - num_chunks for chunk in chunk_id_table]
        order = fwd_order[:warmup]
        for i in range(warmup, len(fwd_order)):
            order.append(fwd_order[i])
            order.append(bwd_order[i - warmup])
        if warmup > 0:
            order.extend(bwd_order[-warmup:])
        return order

    def _build_execution_sequence_from_order(self, order: List[int], table: List[Tuple[int, int]]) -> Dict[str, List[Tuple[int, int]]]:
        forward_seq = []
        backward_seq = []
        stage_counters = {i: 0 for i in range(1, self.vp_config.num_stages_per_device + 1)}
        stage_counters.update({-i: 0 for i in range(1, self.vp_config.num_stages_per_device + 1)})
        for item in order:
            chunk_idx = abs(item) - 1
            mb_id = stage_counters[item]
            stage_counters[item] += 1
            if item > 0:
                forward_seq.append((mb_id, chunk_idx))
            else:
                backward_seq.append((mb_id, chunk_idx))
        return {'forward': forward_seq, 'backward': backward_seq}

    def _build_vp_stage_mapping(self, trace_loader) -> Dict[int, List[int]]:
        num_devices = self.config.num_devices
        num_stages = self.config.num_stages
        stages_per_device = num_stages // num_devices
        return {rank: [rank + i * num_devices for i in range(stages_per_device)]
                for rank in range(len(trace_loader.pp_ranks))}

    def build_dag(self):
        self.graph.clear()
        self.nodes.clear()
        for q in self.device_queues:
            q.ops.clear()

        for mb in range(self.vp_config.num_microbatches):
            for stage in range(self.vp_config.num_stages):
                self.add_node(mb, stage, OpType.FORWARD, self.vp_config.fwd_dur)
                self.add_node(mb, stage, OpType.BACKWARD, self.vp_config.bwd_dur)

        for q in self.device_queues:
            q.ops.clear()

        for dev_id in range(self.vp_config.num_devices):
            warmup = self._get_warmup_count(dev_id)
            table = self._get_schedule_table()
            order = self._convert_to_execution_order(warmup, table)
            stage_counters = {i: 0 for i in range(1, self.vp_config.num_stages_per_device + 1)}
            stage_counters.update({-i: 0 for i in range(1, self.vp_config.num_stages_per_device + 1)})
            for item in order:
                chunk_idx = abs(item) - 1
                stage_id = self.device_queues[dev_id].stages[chunk_idx]
                mb_id = stage_counters[item]
                stage_counters[item] += 1
                op_type = OpType.FORWARD if item > 0 else OpType.BACKWARD
                node_id = self.get_node_id(stage_id, mb_id, op_type)
                self.device_queues[dev_id].add(self.nodes[node_id])

        for mb in range(self.vp_config.num_microbatches):
            for stage in range(self.vp_config.num_stages):
                fwd_id = self.get_node_id(stage, mb, OpType.FORWARD)
                if stage < self.vp_config.num_stages - 1:
                    next_fwd = self.get_node_id(stage + 1, mb, OpType.FORWARD)
                    self.add_dependency(fwd_id, next_fwd, DepType.DATA, self.vp_config.comm_latency)
                    next_bwd = self.get_node_id(stage + 1, mb, OpType.BACKWARD)
                    bwd_id = self.get_node_id(stage, mb, OpType.BACKWARD)
                    self.add_dependency(next_bwd, bwd_id, DepType.GRAD, self.vp_config.comm_latency)

        for dev_id in range(self.vp_config.num_devices):
            ops = self.device_queues[dev_id].ops
            for i in range(len(ops) - 1):
                self.add_dependency(ops[i].id, ops[i + 1].id, DepType.SEQ, 0.0)

        self.recompute_schedule()
    

    def load_durations_from_trace(self, trace_loader, stage_mapping: Optional[Dict[int, List[int]]] = None) -> None:
        """Load trace durations into DAG nodes using temporal mapping.
        Rebuilds per-device SEQ edges to match the actual trace execution order.
        """
        if not trace_loader.node_intervals or not trace_loader.pp_ranks:
            raise ValueError("Trace loader data missing.")

        if stage_mapping is None:
            stage_mapping = self._build_vp_stage_mapping(trace_loader)

        if self.config.num_microbatches != trace_loader.num_microbatches:
            self.config.num_microbatches = self.vp_config.num_microbatches = trace_loader.num_microbatches
            self.build_dag()

        table = self._get_schedule_table()
        execution_order_cache = {}
        for trace_rank in stage_mapping.keys():
            order = self._convert_to_execution_order(self._get_warmup_count(trace_rank), table)
            execution_order_cache[trace_rank] = self._build_execution_sequence_from_order(order, table)

        # Parse trace ops per rank and op type, sort by physical start time
        trace_ops = {rank: {'F': [], 'B': []} for rank in stage_mapping.keys()}
        for node_id, (start, end) in trace_loader.node_intervals.items():
            parts = node_id.split('_')
            if len(parts) < 3:
                continue
            ph, r = parts[0], int(parts[1])
            if r in trace_ops:
                trace_ops[r][ph].append({'id': node_id, 's': start, 'e': end, 'd': end - start})

        for r in trace_ops:
            trace_ops[r]['F'].sort(key=lambda x: x['s'])
            trace_ops[r]['B'].sort(key=lambda x: x['s'])

        # Map sorted trace ops -> DAG nodes, write start/end_time_ns directly
        updated = 0
        for r, stages in stage_mapping.items():
            exec_seq = execution_order_cache[r]
            for ph_code, op_type, seq_key in [('F', OpType.FORWARD, 'forward'),
                                            ('B', OpType.BACKWARD, 'backward')]:
                t_list = trace_ops[r][ph_code]
                for i, (mb, chunk) in enumerate(exec_seq[seq_key]):
                    if i >= len(t_list):
                        break
                    sim_id = self.get_node_id(stages[chunk], mb, op_type)
                    if sim_id not in self.nodes:
                        continue
                    node = self.nodes[sim_id]
                    data = t_list[i]
                    node.duration       = data['d']
                    node.start_time_ns  = data['s']
                    node.end_time_ns    = data['e']
                    updated += 1

        if updated == 0:
            raise ValueError("Mapping failed: no nodes updated.")

        # --- Rebuild SEQ edges to match actual trace execution order ---
        # Step 1: remove all existing SEQ edges
        seq_edges = [(u, v) for u, v, d in self.graph.edges(data=True)
                    if d.get('type') == DepType.SEQ]
        self.graph.remove_edges_from(seq_edges)

        # Step 2: for each device, sort its nodes by trace start_time_ns,
        #         then re-add SEQ edges in that order
        for dev_id in range(self.vp_config.num_devices):
            dev_nodes = [n for n in self.nodes.values() if n.device_id == dev_id]
            dev_nodes.sort(key=lambda n: n.start_time_ns)
            for i in range(len(dev_nodes) - 1):
                self.add_dependency(dev_nodes[i].id, dev_nodes[i + 1].id, DepType.SEQ, 0.0)

        print(f"load_durations_from_trace: updated {updated} nodes, "
            f"rebuilt SEQ edges for {self.vp_config.num_devices} devices.")
    
    def _validate_trace_sequences(self, trace_loader, stage_mapping: Dict) -> Dict:
        n_ids = [nid for nid, n in self.nodes.items() if getattr(n, 'start_time_ns', None) is not None]
        dev_cov, errors = {}, []

        # Coverage check: ensure all nodes have been updated from trace
        for r, stages in stage_mapping.items():
            nodes = [nid for nid, n in self.nodes.items() if n.stage_id in stages]
            hits = [nid for nid in nodes if nid in n_ids]
            pct = len(hits) / len(nodes) if nodes else 0
            dev_cov[r] = {'total': len(nodes), 'covered': len(hits), 'pct': pct}
            if pct < 1.0:
                errors.append(f"Rank {r} incomplete ({len(hits)}/{len(nodes)})")
        if len(n_ids) < len(self.nodes):
            errors.append(f"Global missing: {len(self.nodes) - len(n_ids)} nodes")

        # Hard constraint 1: F must complete before B starts for the same mb on each device
        for mb in range(self.config.num_microbatches):
            last_chunk = self.vp_config.num_stages_per_device - 1
            for dev_id in range(self.vp_config.num_devices):
                stage_id = self.device_queues[dev_id].stages[last_chunk]
                fwd_id = self.get_node_id(stage_id, mb, OpType.FORWARD)
                bwd_id = self.get_node_id(stage_id, mb, OpType.BACKWARD)
                if fwd_id in self.nodes and bwd_id in self.nodes:
                    f_end   = self.nodes[fwd_id].end_time_ns
                    b_start = self.nodes[bwd_id].start_time_ns
                    if f_end > b_start:
                        errors.append(f"F->B violated: mb={mb} dev={dev_id} "
                                    f"F.end={f_end:.0f} > B.start={b_start:.0f}")

        # Hard constraint 2: ops on the same device must not overlap in time
        for dev_id in range(self.vp_config.num_devices):
            dev_nodes = sorted(
                [n for n in self.nodes.values() if n.device_id == dev_id],
                key=lambda n: n.start_time_ns
            )
            for i in range(len(dev_nodes) - 1):
                if dev_nodes[i].end_time_ns > dev_nodes[i + 1].start_time_ns:
                    errors.append(f"SEQ overlap on dev={dev_id}: "
                                f"{dev_nodes[i].id}.end={dev_nodes[i].end_time_ns:.0f} > "
                                f"{dev_nodes[i + 1].id}.start={dev_nodes[i + 1].start_time_ns:.0f}")

        return {'is_valid': not errors, 'errors': errors, 'device_coverage': dev_cov}

def main_demo():
    """
    Main entry for Interleaved 1F1B Pipeline Simulation.
    
    Testing Objectives:
    1. Validate interleaved schedule with 8 virtual stages across 4 devices
    2. Measure compute straggler impact on steady-state throughput
    3. Test single-node duration changes on critical path
    4. Validate bulk update operations with multiple node perturbations
    5. Analyze P2P communication delays on pipeline bubbles
    6. Test cumulative effects of multiple communication delays
    """
    print("=== Virtual Pipeline (Interleaved) 1F1B Simulation Demo ===")
    # Configuration: 8 Virtual Stages / 4 Devices = 2 Chunks per Device
    config = VirtualPipelineConfig(
        num_stages=8, num_microbatches=128, num_devices=4, 
        fwd_dur=2.0, bwd_dur=4.0,comm_latency=0
    )
    scheduler = VirtualPipeline1F1BScheduler(config)
    viz = PipelineVisualizer(scheduler)
    
    # Step 1: Baseline schedule with ideal conditions
    print("\n[Step 1] Building Initial Interleaved DAG...")
    scheduler.build_dag()
    print(f"Initial Makespan: {scheduler.get_makespan_ns():.2f} ns")
    viz.draw_gantt("1_vp_initial.png", "Baseline VP 1F1B Schedule")
    viz.draw_dag("1_vp_initial_dag.png", "Baseline VP DAG Structure")
    
    # Step 2: Single node modification - simulate compute straggler in steady state
    print("\n[Step 2] Modifying Steady-State Virtual Stage Node...")
    scheduler.modify_node_duration(batch=6, stage=4, op_type=OpType.FORWARD, new_dur=3.0)
    print(f"New Makespan: {scheduler.get_makespan_ns():.2f} ns")
    viz.draw_gantt("2_vp_single_node.png", "VP 1F1B - Node Modified (S4-B6 Fwd)")
    
    # Step 3: Batch node modifications - simulate concurrent performance variations
    print("\n[Step 3] Batch Minor Modification of Virtual Stages...")
    batch_updates = {
        scheduler.get_node_id(0, 7, OpType.FORWARD): 2.5,
        scheduler.get_node_id(3, 5, OpType.BACKWARD): 4.8,
        scheduler.get_node_id(5, 6, OpType.FORWARD): 1.5,
    }
    result = scheduler.batch_modify_durations(batch_updates)
    print(f"Batch Update: Updated {len(result['updated_nodes'])} nodes.")
    viz.draw_gantt("3_vp_batch_nodes.png", "VP 1F1B - Batch Nodes Modified (S0-B7, S3-B5, S5-B6)")
    
    # Step 4: Single edge modification - simulate network jitter on P2P link
    print("\n[Step 4] Modifying P2P Communication with Minor Latency...")
    src_id = scheduler.get_node_id(0, 5, OpType.FORWARD)
    dst_id = scheduler.get_node_id(1, 5, OpType.FORWARD)
    scheduler.modify_edge_latency(src_id, dst_id, new_latency=5.0)
    print(f"New Makespan: {scheduler.get_makespan_ns():.2f} ns")
    viz.draw_dag("4_vp_single_edge.png", "VP 1F1B - Edge Modified (S0-B5 → S1-B5)")

    # Step 5: Batch edge modifications - simulate distributed network congestion
    print("\n[Step 5] Batch Modifying Cross-Device Latency Jitter...")
    edge_updates = {
        (scheduler.get_node_id(2, 6, OpType.FORWARD), scheduler.get_node_id(3, 6, OpType.FORWARD)): 2.0,
        (scheduler.get_node_id(4, 7, OpType.BACKWARD), scheduler.get_node_id(3, 7, OpType.BACKWARD)): 1.0
    }
    edge_result = scheduler.batch_modify_edge_latencies(edge_updates)
    print(f"Batch Edge Update: Updated {len(edge_result['updated_edges'])} edges.")
    
    viz.draw_dag("5_vp_batch_edges.png", "VP 1F1B - Batch Edges Modified (S2-B6→S3-B6, S4-B7→S3-B7)")
    print(f"\nFinal Makespan: {scheduler.get_makespan_ns():.2f} ns")
    print("\n[Info] Simulation Finished. Review PNGs for interleaved bubble analysis.")


if __name__ == "__main__":
    main_demo()