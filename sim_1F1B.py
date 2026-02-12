import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from typing import List, Tuple
from pipeline_base import PipelineSchedulerBase, ScheduleConfig, OpType, DepType
from visualizer import PipelineVisualizer

# Constants for execution phases
PHASE_WARMUP = "WARMUP"
PHASE_STEADY = "STEADY"
PHASE_COOLDOWN = "COOLDOWN"

class Standard1F1BScheduler(PipelineSchedulerBase):
    """
    Standard 1F1B Scheduler implementation.
    Constraint: 1 Stage = 1 Device (strict equality).
    """
    
    def _validate_config(self):
        """
        Enforce strict 1:1 mapping between stages and devices.
        Standard 1F1B does not support virtual stages or interleaving.
        """
        if self.config.num_stages != self.config.num_devices:
            raise ValueError(
                f"Standard1F1B requires num_stages == num_devices. "
                f"Got stages={self.config.num_stages}, devices={self.config.num_devices}"
            )
    
    def _map_stage_to_device(self, stage_id: int) -> int:
        """Simple identity mapping for standard pipeline."""
        return stage_id

    def get_phase(self, stage_id: int, batch_id: int, op_type: OpType) -> str:
        """
        Determines the execution phase (Warmup, Steady, Cooldown) based on 1F1B logic.
        Used to filter dependencies (e.g., skip some data dependencies during warmup).
        """
        num_warmup = self.config.num_stages - stage_id
        
        if op_type == OpType.FORWARD:
            return PHASE_WARMUP if batch_id < num_warmup else PHASE_STEADY
        else:
            steady_count = self.config.num_microbatches - num_warmup
            return PHASE_STEADY if batch_id < steady_count else PHASE_COOLDOWN

    def build_dag(self):
        """
        Constructs the DAG for Standard 1F1B schedule.
        Adds Forward/Backward nodes and Data/Gradient dependencies.
        """
        self.graph.clear()
        self.nodes.clear()
        for q in self.device_queues: q.ops.clear()
        
        # 1. Create Nodes
        for mb in range(self.config.num_microbatches):
            for stage in range(self.config.num_stages):
                self.add_node(mb, stage, OpType.FORWARD, self.config.fwd_dur)
                self.add_node(mb, stage, OpType.BACKWARD, self.config.bwd_dur)

        # 2. Add Logical Dependencies
        for mb in range(self.config.num_microbatches):
            for stage in range(self.config.num_stages):
                fwd_id = f"{OpType.FORWARD.value}_s{stage}_b{mb}"
                bwd_id = f"{OpType.BACKWARD.value}_s{stage}_b{mb}"
                
                # A. Data Flow: Forward(stage) -> Forward(stage+1)
                # Filter dependencies based on 1F1B phase logic (Warmup handling)
                if stage < self.config.num_stages - 1:
                    next_fwd_id = f"{OpType.FORWARD.value}_s{stage+1}_b{mb}"
                    
                    src_phase = self.get_phase(stage, mb, OpType.FORWARD)
                    dst_phase = self.get_phase(stage + 1, mb, OpType.FORWARD)
                    
                    is_warmup_to_steady = (src_phase == PHASE_WARMUP and dst_phase == PHASE_STEADY)
                    target_stage = stage + 1
                    is_target_last_stage_0 = (target_stage == (self.config.num_stages - 1) and mb == 0)
                    
                    if not (is_warmup_to_steady and not is_target_last_stage_0):
                        self.add_dependency(fwd_id, next_fwd_id, DepType.DATA, self.config.comm_latency)

                # B. Gradient Flow: Backward(stage+1) -> Backward(stage)
                if stage < self.config.num_stages - 1:
                    next_bwd = f"{OpType.BACKWARD.value}_s{stage+1}_b{mb}"
                    self.add_dependency(next_bwd, bwd_id, DepType.GRAD, self.config.comm_latency)

        # 3. Add Sequential Dependencies (1F1B execution order on each device)
        for stage in range(self.config.num_stages):
            seq = self._generate_1f1b_sequence(stage)
            for i in range(len(seq) - 1):
                src_op, src_mb = seq[i]
                dst_op, dst_mb = seq[i+1]
                src_id = f"{src_op.value}_s{stage}_b{src_mb}"
                dst_id = f"{dst_op.value}_s{stage}_b{dst_mb}"
                self.add_dependency(src_id, dst_id, DepType.SEQ, 0.0)
        
        self.recompute_schedule()

    def _generate_1f1b_sequence(self, stage_id: int) -> List[Tuple[OpType, int]]:
        """
        Generates the strict 1F1B execution sequence for a single stage.
        Order: Warmup Forwards -> 1F1B Steady State -> Cooldown Backwards.
        """
        seq = []
        num_warmup = self.config.num_stages - stage_id
        num_mbs = self.config.num_microbatches
        
        # Phase 1: Warmup (Forward only)
        for i in range(num_warmup):
            seq.append((OpType.FORWARD, i))
        
        # Phase 2: Steady State (1 Forward, 1 Backward)
        steady_steps = num_mbs - num_warmup
        for i in range(steady_steps):
            seq.append((OpType.BACKWARD, i))
            fwd_idx = num_warmup + i
            if fwd_idx < num_mbs:
                seq.append((OpType.FORWARD, fwd_idx))
        
        # Phase 3: Cooldown (Backward only)
        start_cooldown_mb = steady_steps
        for i in range(start_cooldown_mb, num_mbs):
            seq.append((OpType.BACKWARD, i))
        
        return seq

def main_demo():
    """
    Main execution entry point for Standard 1F1B Pipeline Simulation.
    Demonstrates:
    1. Initial Schedule generation.
    2. Modifying single node duration (straggler simulation).
    3. Batch modifying node durations (variance simulation).
    4. Modifying edge latency (network jitter simulation).
    """
    print("=== Standard 1F1B Scheduler Simulation Demo ===")
    
    # 1. Initialize Configuration
    # 4 Stages, 8 Microbatches, 4 Devices
    config = ScheduleConfig(
        num_stages=4, 
        num_microbatches=8, 
        num_devices=4, 
        fwd_dur=10.0, 
        bwd_dur=20.0, 
        comm_latency=2.0
    )
    scheduler = Standard1F1BScheduler(config)
    
    print("\n[Step 1] Building Initial DAG and Schedule...")
    scheduler.build_dag()
    viz = PipelineVisualizer(scheduler)
    
    print(f"Initial Makespan: {scheduler.get_makespan():.2f}")
    viz.draw_gantt("1_initial_gantt.png", "Initial 1F1B Schedule")
    viz.draw_dag("2_initial_dag.png", "Initial 1F1B DAG")
    
    # 2. Single Node Modification
    print("\n[Step 2] Simulating Single Straggler...")
    print("Purpose: Modify duration of one Forward node (Batch 5, Stage 1) to simulate computation delay.")
    scheduler.modify_node_duration(batch=5, stage=1, op_type=OpType.FORWARD, new_dur=30.0)
    print(f"New Makespan: {scheduler.get_makespan():.2f}")
    viz.draw_dag("3_single_node_modified.png", "Modified 1F1B (Single Node)")
    
    # 3. Batch Node Modifications
    print("\n[Step 3] Simulating Multiple Computation Variances...")
    print("Purpose: Batch update multiple nodes to simulate widespread performance jitter.")
    batch_node_updates = {
        scheduler.get_node_id(1, 2, OpType.FORWARD): 25.0,
        scheduler.get_node_id(2, 3, OpType.BACKWARD): 50.0,
        scheduler.get_node_id(3, 5, OpType.FORWARD): 15.0,
        scheduler.get_node_id(0, 1, OpType.BACKWARD): 40.0
    }
    result = scheduler.batch_modify_durations(batch_node_updates)
    print(f"Batch Update Summary: {len(result['updated_nodes'])} nodes updated.")
    viz.draw_dag("4_batch_nodes_modified.png", "Modified 1F1B (Batch Nodes)")
    
    # 4. Single Edge Modification
    print("\n[Step 4] Simulating Single Network Link Latency...")
    print("Purpose: Increase latency on a specific data dependency edge to simulate network congestion.")
    src_id = scheduler.get_node_id(1, 5, OpType.FORWARD)
    dst_id = scheduler.get_node_id(2, 5, OpType.FORWARD)
    scheduler.modify_edge_latency(src_id, dst_id, new_latency=15.0)
    print(f"New Makespan: {scheduler.get_makespan():.2f}")
    viz.draw_dag("5_single_edge_modified.png", "Modified 1F1B (Single Edge)")
    
    # 5. Batch Edge Modifications
    print("\n[Step 5] Simulating Widespread Network Issues...")
    print("Purpose: Batch update multiple edge latencies (Data and Gradient flows).")
    batch_edge_updates = {
        (scheduler.get_node_id(0, 2, OpType.FORWARD), scheduler.get_node_id(1, 2, OpType.FORWARD)): 20.0,
        (scheduler.get_node_id(1, 4, OpType.FORWARD), scheduler.get_node_id(2, 4, OpType.FORWARD)): 25.0,
        (scheduler.get_node_id(3, 3, OpType.BACKWARD), scheduler.get_node_id(2, 3, OpType.BACKWARD)): 18.0,
        (scheduler.get_node_id(2, 6, OpType.BACKWARD), scheduler.get_node_id(1, 6, OpType.BACKWARD)): 12.0
    }
    edge_result = scheduler.batch_modify_edge_latencies(batch_edge_updates)
    print(f"Batch Edge Update Summary: {len(edge_result['updated_edges'])} edges updated.")
    
    viz.draw_dag("6_batch_edges_modified.png", "Modified 1F1B (Batch Edges)")
    print(f"\nFinal Makespan: {scheduler.get_makespan():.2f}")
    print("\n[Info] Demo Complete. Check generated PNG files for visualization.")

if __name__ == "__main__":
    main_demo()