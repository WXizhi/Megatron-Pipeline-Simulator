# Megatron-Pipeline-Simulator

## 1. Introduction

## 1. Introduction

**Megatron-Pipeline-Simulator** is a lightweight, graph-based simulation framework designed to model and analyze distributed training schedules for Large Language Models (LLMs). It strictly simulates the two primary pipeline parallelism (PP) strategies supported by **Megatron-LM**, as detailed in the paper *Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM* ([Narayanan et al., 2021](https://dl.acm.org/doi/10.1145/3458817.3476209)):

1.  **Standard 1F1B** (One-Forward-One-Backward)
2.  **Interleaved 1F1B** (Virtual Pipeline)

### Purpose and Capabilities
This simulator leverages a **Directed Acyclic Graph (DAG)** approach to model intricate dependencies, including Data Flow, Gradient Flow, and Sequence constraints. This provides a flexible sandbox to analyze bottlenecks, optimize schedules, and validate theory without the need for actual GPU resources.

### Core Engine
The simulator's core engine is built on `networkx`, enabling dynamic topological sorting and automated schedule recomputation. 

A key feature of this project is the explicit support for **dynamic perturbation simulation**, allowing users to perform high-fidelity sensitivity analysis by modifying:
* **Operation Duration:** Simulate compute jitter or "stragglers" by modifying specific node execution times (e.g., `modify_node_duration` or `batch_modify_durations`).
* **Communication Latency:** Simulate network congestion or P2P jitter by adjusting edge weights between stages (e.g., `modify_edge_latency` or `batch_modify_edge_latencies`).
---

## 2. Simulation Modules

### 2.1 `sim_1F1B.py` (Standard 1F1B)

**`main_demo()` Included:** This script contains a built-in demonstration function that covers the end-to-end workflow: building the initial pipeline DAG, simulating computation/network stragglers via `modify` functions, and generating visual reports.

**Usage Example:**
```python
from sim_1F1B import Standard1F1BScheduler, ScheduleConfig, OpType

# Configure: 4 Stages, 8 Microbatches, 4 Devices
config = ScheduleConfig(
    num_stages=4, 
    num_microbatches=8, 
    num_devices=4, 
    fwd_dur=10.0, 
    bwd_dur=20.0, 
    comm_latency=2.0
)

scheduler = Standard1F1BScheduler(config)
scheduler.build_dag()

# Scenario: Simulate a straggler
# Delay Forward pass on Batch 5, Stage 1 to analyze impact on total Makespan
scheduler.modify_node_duration(batch=5, stage=1, op_type=OpType.FORWARD, new_dur=30.0)

print(f"Total Makespan: {scheduler.get_makespan():.2f}")
```

### 2.2 `sim_vp1F1B.py` (Interleaved / Virtual Pipeline)
**`main_demo()` Included:** Similar to the standard version.

**Usage Example:**
```python
from sim_vp1F1B import VirtualPipeline1F1BScheduler, VirtualPipelineConfig

# Configure: 8 Virtual Stages on 4 Devices (2 chunks per device)
# Note: VirtualPipelineConfig automatically scales duration by chunks per device
config = VirtualPipelineConfig(
    num_stages=8, 
    num_microbatches=12, 
    num_devices=4, 
    fwd_dur=2.0, 
    bwd_dur=4.0, 
    comm_latency=0.5
)

scheduler = VirtualPipeline1F1BScheduler(config)
scheduler.build_dag()

# Scenario: Simulate network jitter
# Increase latency between chunks to see how P2P delays propagate
scheduler.modify_edge_latency(src_node_id="some_src_id", dst_node_id="some_dst_id", new_latency=5.0)
```
---
## 3. Visualization Results

The simulator generates Gantt charts and DAG diagrams to visualize the schedules. Sample outputs are saved in the [`result_figs`](./result_figs) directory.

* **Standard Gantt**: [`1F1B_gantt.png`](./result_figs/1F1B_gantt.png)
* **Standard DAG**: [`1F1B_Graph.png`](./result_figs/1F1B_Graph.png)
* **Interleaved Gantt**: [`vp1F1B_gantt.png`](./result_figs/vp1F1B_gantt.png)
* **Interleaved DAG**: [`vp1F1B_Graph.png`](./result_figs/vp1F1B_Graph.png)

---
## Acknowledgements
This project was heavily inspired by the work in [Victarry/PP-Schedule-Visualization](https://github.com/Victarry/PP-Schedule-Visualization). Sincere thanks for generously sharing it.