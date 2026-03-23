import matplotlib
matplotlib.use('Agg')
from typing import List, Tuple, Dict,  Optional
from pipeline_base import PipelineSchedulerBase, ScheduleConfig, OpType, DepType
from visualizer import PipelineVisualizer

class VirtualPipelineConfig(ScheduleConfig):
    """
    Configuration for Interleaved 1F1B (Virtual Pipeline).
    Stages are distributed across devices in multiple 'chunks'.
    """
    def __init__(self, num_stages: int, num_microbatches: int, num_devices: int, 
                 fwd_dur: float = 1.0, bwd_dur: float = 2.0, comm_latency: float = 0.0, 
                 microbatch_group_size: int = None):
        # group_size defines the interleaving grain, usually equals num_devices
        self.microbatch_group_size = microbatch_group_size if microbatch_group_size else num_devices
        self.num_stages_per_device = num_stages // num_devices
        # Scale duration by the number of chunks per device
        super().__init__(num_stages, num_microbatches, num_devices, 
                         fwd_dur/self.num_stages_per_device, 
                         bwd_dur/self.num_stages_per_device, comm_latency)

class VirtualPipeline1F1BScheduler(PipelineSchedulerBase):
    """
    Interleaved 1F1B Scheduler implementation.
    Maps virtual stages (model chunks) to physical devices in a round-robin fashion.
    """
    def __init__(self, config: VirtualPipelineConfig):
        self.vp_config = config
        super().__init__(config)
    
    def _validate_config(self):
        """Ensure stages can be evenly divided into chunks across devices."""
        if self.config.num_stages % self.config.num_devices != 0:
            raise ValueError(f"VirtualPipeline1F1B requires stages % devices == 0. "
                             f"Got stages={self.config.num_stages}, devices={self.config.num_devices}")
    
    def _map_stage_to_device(self, stage_id: int) -> int:
        """Round-robin mapping of logic stages to physical devices."""
        return stage_id % self.config.num_devices
    
    def _get_warmup_count(self, device_id: int) -> int:
        """
        Calculate number of warmup microbatches for a specific device.
        Warmup logic is more complex in interleaved mode to fill the virtual pipeline.
        """
        num_mbs = self.vp_config.num_microbatches
        num_devs = self.vp_config.num_devices
        stages_per_dev = self.vp_config.num_stages_per_device
        group_size = self.vp_config.microbatch_group_size
        total_mbs = num_mbs * stages_per_dev
        
        if num_devs > 1:
            warmup = (num_devs - device_id - 1) * 2
            warmup += (stages_per_dev - 1) * group_size
        else:
            warmup = 1
        return min(warmup, total_mbs)
    
    def _get_schedule_table(self) -> List[Tuple[int, int]]:
        """Generates (microbatch_id, model_chunk_id) mapping table."""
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
        """Converts the schedule table into a signed list representing Op types and Chunks."""
        num_chunks = self.vp_config.num_stages_per_device
        _, chunk_id_table = zip(*table)
        
        # Positive values for Forward chunks (1-indexed), Negative for Backward
        fwd_order = [chunk + 1 for chunk in chunk_id_table]
        bwd_order = [chunk - num_chunks for chunk in chunk_id_table]
        
        order = fwd_order[:warmup]
        for i in range(warmup, len(fwd_order)):
            order.append(fwd_order[i])
            order.append(bwd_order[i - warmup])
        if warmup > 0:
            order.extend(bwd_order[-warmup:])
        return order
    
    def build_dag(self):
        """Constructs the interleaved 1F1B DAG with virtual stage dependencies."""
        self.graph.clear()
        self.nodes.clear()
        for q in self.device_queues: q.ops.clear()
        
        # 1. Create all nodes for all microbatches and virtual stages
        for mb in range(self.vp_config.num_microbatches):
            for stage in range(self.vp_config.num_stages):
                self.add_node(mb, stage, OpType.FORWARD, self.vp_config.fwd_dur)
                self.add_node(mb, stage, OpType.BACKWARD, self.vp_config.bwd_dur)
        
        # Clear queues to re-insert in interleaved execution order
        for q in self.device_queues: q.ops.clear()

        # 2. Populate device queues based on interleaved 1F1B logic
        for dev_id in range(self.vp_config.num_devices):
            warmup = self._get_warmup_count(dev_id)
            table = self._get_schedule_table()
            order = self._convert_to_execution_order(warmup, table)
            
            # Counter for microbatch index per model chunk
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
        
        # 3. Add logical dependencies (Data/Grad flow between virtual stages)
        for mb in range(self.vp_config.num_microbatches):
            for stage in range(self.vp_config.num_stages):
                fwd_id = self.get_node_id(stage, mb, OpType.FORWARD)
                bwd_id = self.get_node_id(stage, mb, OpType.BACKWARD)
                
                if stage < self.vp_config.num_stages - 1:
                    # Forward flow: F(s) -> F(s+1)
                    next_fwd = self.get_node_id(stage + 1, mb, OpType.FORWARD)
                    self.add_dependency(fwd_id, next_fwd, DepType.DATA, self.vp_config.comm_latency)
                    # Backward flow: B(s+1) -> B(s)
                    next_bwd = self.get_node_id(stage + 1, mb, OpType.BACKWARD)
                    self.add_dependency(next_bwd, bwd_id, DepType.GRAD, self.vp_config.comm_latency)
                
        # 4. Add sequential execution constraints within each device
        for dev_id in range(self.vp_config.num_devices):
            ops = self.device_queues[dev_id].ops
            for i in range(len(ops) - 1):
                self.add_dependency(ops[i].id, ops[i+1].id, DepType.SEQ, 0.0)
        
        self.recompute_schedule()

    def load_durations_from_trace(self, trace_loader, stage_mapping: Optional[Dict[int, int]] = None) -> None:
        """Load trace durations with optimized O(N) mapping."""
        if not trace_loader.node_intervals or not trace_loader.pp_ranks:
            raise ValueError("MBS_IntervalLoader not loaded")
        if not hasattr(self, 'graph') or not self.graph:
            raise RuntimeError("DAG must be built before loading trace durations")

        if stage_mapping is None:
            stage_mapping = self._build_vp_stage_mapping(trace_loader)

        for trace_rank, virtual_stages in stage_mapping.items():
            for vs in virtual_stages:
                if vs >= self.config.num_stages:
                    raise ValueError(f"Invalid stage mapping: {vs} >= {self.config.num_stages}")

        logical_num_mbs = trace_loader.num_microbatches
        if self.config.num_microbatches != logical_num_mbs:
            self.config.num_microbatches = logical_num_mbs
            self.vp_config.num_microbatches = logical_num_mbs
            self.build_dag()

        execution_order_cache = {}
        table = self._get_schedule_table()
        for trace_rank in stage_mapping.keys():
            warmup = self._get_warmup_count(trace_rank)
            order = self._convert_to_execution_order(warmup, table)
            execution_order_cache[trace_rank] = self._build_execution_sequence_from_order(order, table)

        trace_ops_by_rank = {rank: {'F': [], 'B': []} for rank in stage_mapping.keys()}

        for node_id, (start_ns, end_ns) in trace_loader.node_intervals.items():
            parts = node_id.split('_')
            if len(parts) != 3:
                continue

            phase, rank_str, trace_mb_str = parts
            rank = int(rank_str)

            if rank not in trace_ops_by_rank:
                continue

            trace_ops_by_rank[rank][phase].append({
                'node_id': node_id,
                'start_ns': start_ns,
                'end_ns': end_ns,
                'duration_ns': end_ns - start_ns,
                'trace_mb': int(trace_mb_str)
            })

        for rank_ops in trace_ops_by_rank.values():
            rank_ops['F'].sort(key=lambda x: x['start_ns'])
            rank_ops['B'].sort(key=lambda x: x['start_ns'])

        nodes_updated = 0

        for trace_rank, virtual_stages in stage_mapping.items():
            execution_sequence = execution_order_cache[trace_rank]
            rank_ops = trace_ops_by_rank[trace_rank]

            # Forward
            for exec_idx, (logical_mb, chunk_idx) in enumerate(execution_sequence['forward']):
                if exec_idx >= len(rank_ops['F']):
                    break

                op = rank_ops['F'][exec_idx]
                virtual_stage = virtual_stages[chunk_idx]
                sim_node_id = self.get_node_id(virtual_stage, logical_mb, OpType.FORWARD)

                if sim_node_id not in self.nodes:
                    continue

                node = self.nodes[sim_node_id]

                node.duration = op['duration_ns']
                node.start_time_ns = op['start_ns']
                node.end_time_ns = op['end_ns']

                node.trace_start_time_ns = op['start_ns']
                node.trace_end_time_ns = op['end_ns']
                node.comp_ratio = trace_loader.node_comp_ratio.get(op['node_id'], 1.0)
                node.comm_comp_overlap_ratio = trace_loader.node_overlap_ratio.get(op['node_id'], 0.0)

                nodes_updated += 1

            # Backward
            for exec_idx, (logical_mb, chunk_idx) in enumerate(execution_sequence['backward']):
                if exec_idx >= len(rank_ops['B']):
                    break

                op = rank_ops['B'][exec_idx]
                virtual_stage = virtual_stages[chunk_idx]
                sim_node_id = self.get_node_id(virtual_stage, logical_mb, OpType.BACKWARD)

                if sim_node_id not in self.nodes:
                    continue

                node = self.nodes[sim_node_id]

                node.duration = op['duration_ns']
                node.start_time_ns = op['start_ns']
                node.end_time_ns = op['end_ns']

                node.trace_start_time_ns = op['start_ns']
                node.trace_end_time_ns = op['end_ns']
                node.comp_ratio = trace_loader.node_comp_ratio.get(op['node_id'], 1.0)
                node.comm_comp_overlap_ratio = trace_loader.node_overlap_ratio.get(op['node_id'], 0.0)

                nodes_updated += 1

        if nodes_updated == 0:
            raise ValueError("No matching nodes found between trace data and DAG")

        validation_result = self._validate_trace_sequences(trace_loader, stage_mapping)
        if not validation_result['is_valid']:
            raise ValueError("Trace loading validation failed - not all nodes have durations")

        self.recompute_schedule()

    def _validate_trace_sequences(self, trace_loader, stage_mapping: Dict[int, List[int]]) -> Dict:
        total_nodes = len(self.nodes)

        nodes_with_duration = sum(1 for n in self.nodes.values() if n.duration is not None)
        nodes_without_duration = [nid for nid, n in self.nodes.items() if n.duration is None]

        missing_trace_metadata = [
            nid for nid, n in self.nodes.items()
            if not hasattr(n, 'trace_start_time_ns') or not hasattr(n, 'trace_end_time_ns')
        ]

        invalid_durations = [
            f"{nid}: duration={n.duration}"
            for nid, n in self.nodes.items()
            if n.duration is not None and n.duration <= 0
        ]

        expected_nodes_per_device = self.config.num_microbatches * self.vp_config.num_stages_per_device * 2
        expected_total_nodes = expected_nodes_per_device * self.config.num_devices

        device_coverage = {}
        for trace_rank, virtual_stages in stage_mapping.items():
            device_nodes = [nid for nid, n in self.nodes.items() if n.stage_id in virtual_stages]
            device_nodes_with_duration = [nid for nid in device_nodes if self.nodes[nid].duration is not None]

            device_coverage[trace_rank] = {
                'total': len(device_nodes),
                'with_duration': len(device_nodes_with_duration),
                'coverage': len(device_nodes_with_duration) / len(device_nodes) if device_nodes else 0
            }

        errors = []
        warnings = []

        if total_nodes != expected_total_nodes:
            warnings.append(f"Total nodes ({total_nodes}) != expected ({expected_total_nodes})")

        if nodes_without_duration:
            errors.append(f"{len(nodes_without_duration)} nodes missing duration")

        if missing_trace_metadata:
            warnings.append(f"{len(missing_trace_metadata)} nodes missing trace metadata")

        if invalid_durations:
            errors.append(f"{len(invalid_durations)} nodes have invalid durations")
            errors.extend(invalid_durations[:5])

        for trace_rank, coverage in device_coverage.items():
            if coverage['coverage'] < 1.0:
                errors.append(
                    f"Device {trace_rank}: only {coverage['coverage']*100:.1f}% nodes have durations "
                    f"({coverage['with_duration']}/{coverage['total']})"
                )

        is_valid = len(errors) == 0 and nodes_with_duration == total_nodes

        return {
            'is_valid': is_valid,
            'errors': errors,
            'warnings': warnings,
            'total_nodes': total_nodes,
            'nodes_with_duration': nodes_with_duration,
            'nodes_without_duration': nodes_without_duration,
            'missing_nodes': set(nodes_without_duration),
            'device_coverage': device_coverage,
            'expected_total_nodes': expected_total_nodes
        }


    def _build_execution_sequence_from_order(self, order: List[int], table: List[Tuple[int, int]]) -> Dict[str, List[Tuple[int, int]]]:
        """Build execution sequence from order list, matching build_dag logic exactly."""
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
        """Build mapping from physical rank to virtual stages."""
        num_devices = self.config.num_devices
        num_stages = self.config.num_stages
        stages_per_device = num_stages // num_devices
        return {rank: [rank + i * num_devices for i in range(stages_per_device)] for rank in range(len(trace_loader.pp_ranks))}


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
        num_stages=8, num_microbatches=16, num_devices=4, 
        fwd_dur=2.0, bwd_dur=4.0, comm_latency=0
    )
    scheduler = VirtualPipeline1F1BScheduler(config)
    viz = PipelineVisualizer(scheduler)
    
    # Step 1: Baseline schedule with ideal conditions
    print("\n[Step 1] Building Initial Interleaved DAG...")
    scheduler.build_dag()
    print(f"Initial Makespan: {scheduler.get_makespan():.2f}")
    viz.draw_gantt("1_vp_initial.png", "Baseline VP 1F1B Schedule")
    viz.draw_dag("1_vp_initial_dag.png", "Baseline VP DAG Structure")
    
    # Step 2: Single node modification - simulate compute straggler in steady state
    print("\n[Step 2] Modifying Steady-State Virtual Stage Node...")
    scheduler.modify_node_duration(batch=6, stage=4, op_type=OpType.FORWARD, new_dur=3.0)
    print(f"New Makespan: {scheduler.get_makespan():.2f}")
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
    print(f"New Makespan: {scheduler.get_makespan():.2f}")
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
    print(f"\nFinal Makespan: {scheduler.get_makespan():.2f}")
    print("\n[Info] Simulation Finished. Review PNGs for interleaved bubble analysis.")


if __name__ == "__main__":
    main_demo()