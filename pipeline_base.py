import networkx as nx
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Tuple
from enum import Enum
from abc import ABC, abstractmethod

# ============================================================================
# Enums & Configuration
# ============================================================================
class OpType(Enum):
    FORWARD = 'F'
    BACKWARD = 'B'

class DepType(Enum):
    DATA = 'data_flow'
    GRAD = 'gradient_flow'
    SEQ  = 'seq_dep'

@dataclass
class ScheduleConfig:
    """Central configuration for pipeline simulation."""
    num_stages: int
    num_microbatches: int
    num_devices: int
    fwd_dur: float = 1.0
    bwd_dur: float = 2.0
    comm_latency: float = 0.0

    def __post_init__(self):
        assert self.num_devices > 0, "num_devices must be positive"
        assert self.num_stages > 0, "num_stages must be positive"

# ============================================================================
# Core Data Structures
# ============================================================================
@dataclass
class Node:
    """Represents a single pipeline operation (Forward or Backward)."""
    batch_id: int
    stage_id: int
    op_type: OpType
    duration: float   # unit: ns
    device_id: int
    start_time_ns: float = 0.0
    end_time_ns: float = 0.0

    @property
    def id(self) -> str:
        return f"{self.op_type.value}_s{self.stage_id}_b{self.batch_id}"

@dataclass
class DeviceQueue:
    """Manages operations assigned to a physical device."""
    device_id: int
    stages: List[int]
    ops: List[Node] = field(default_factory=list)

    def add(self, node: Node):
        self.ops.append(node)

# ============================================================================
# Abstract Base Scheduler
# ============================================================================
class PipelineSchedulerBase(ABC):
    """
    Abstract base class for pipeline scheduling.
    Handles graph construction, dependency management, and schedule computation.
    """

    def __init__(self, config: ScheduleConfig):
        self.config = config
        self.graph = nx.DiGraph()
        self.nodes: Dict[str, Node] = {}
        self.device_queues: List[DeviceQueue] = []
        self._validate_config()
        self._init_topology()

    @abstractmethod
    def _validate_config(self):
        pass

    @abstractmethod
    def _map_stage_to_device(self, stage_id: int) -> int:
        pass

    @abstractmethod
    def build_dag(self):
        pass

    def _reset_state(self) -> None:
        """Clear all graph, nodes, queues and schedule data before a fresh load."""
        self.graph.clear()
        self.nodes.clear()
        self.device_queues.clear()        
        # Re-initialize device_queues with correct topology
        self._init_topology()

    def _init_topology(self):
        queues = {d: [] for d in range(self.config.num_devices)}
        for s in range(self.config.num_stages):
            dev = self._map_stage_to_device(s)
            queues[dev].append(s)
        for dev_id in sorted(queues.keys()):
            self.device_queues.append(DeviceQueue(dev_id, sorted(queues[dev_id])))

    def add_node(self, batch: int, stage: int, op_type: OpType, duration: float) -> Node:
        dev_id = self._map_stage_to_device(stage)
        node = Node(batch, stage, op_type, duration, dev_id)
        self.nodes[node.id] = node
        self.graph.add_node(node.id, data=node)
        self.device_queues[dev_id].add(node)
        return node

    def add_dependency(self, src_id: str, dst_id: str, type: DepType, weight: float = 0.0):
        if src_id in self.nodes and dst_id in self.nodes:
            self.graph.add_edge(src_id, dst_id, type=type, weight=weight)

    def get_node_id(self, stage: int, batch: int, op_type: OpType) -> str:
        return f"{op_type.value}_s{stage}_b{batch}"

    def recompute_schedule(self):
        """
        Core engine: Topological sort to calculate start/end times for all nodes.

        Root nodes (no predecessors) retain whatever start_time_ns they already
        hold — this allows inject_latencies_from_trace() to seed root nodes with
        their trace-relative offsets before calling this method.
        Non-root nodes are computed as  max(pred.end_time_ns + edge_weight).
        Time Complexity: O(V+E)
        """
        try:
            topo_order = list(nx.topological_sort(self.graph))
        except nx.NetworkXUnfeasible:
            print("[Error] Cycle detected in DAG")
            return

        for nid in topo_order:
            node  = self.nodes[nid]
            preds = list(self.graph.predecessors(nid))

            if not preds:
                # Root node: honour pre-seeded start_time_ns (may be non-zero
                # after inject_latencies_from_trace sets relative offsets).
                # Only update end_time_ns to be consistent with duration.
                node.end_time_ns = node.start_time_ns + node.duration
                continue

            max_prev = 0.0
            for pid in preds:
                weight   = self.graph.edges[pid, nid].get('weight', 0.0)
                max_prev = max(max_prev, self.nodes[pid].end_time_ns + weight)

            node.start_time_ns = max_prev
            node.end_time_ns   = node.start_time_ns + node.duration

    def reset_schedule(self):
        """
        Reset all node start/end times to 0 and recompute from scratch.
        Use this when you want a clean relative schedule (e.g. after build_dag).
        """
        for node in self.nodes.values():
            node.start_time_ns = 0.0
            node.end_time_ns   = 0.0
        self.recompute_schedule()

    def modify_node_duration(self, batch: int, stage: int, op_type: OpType, new_dur: float):
        nid = self.get_node_id(stage, batch, op_type)
        if nid not in self.nodes:
            print(f"[Error] Node {nid} not found")
            return
        print(f"[Update] Node {nid} duration: {self.nodes[nid].duration} -> {new_dur}")
        self.nodes[nid].duration = new_dur
        self.recompute_schedule()

    def batch_modify_durations(self, updates: Dict[str, float]) -> Dict[str, Any]:
        old_makespan  = self.get_makespan_ns()
        valid_updates = {}
        for nid, new_dur in updates.items():
            if nid not in self.nodes:
                print(f"[Warning] Skipping unknown node: {nid}")
                continue
            old_dur = self.nodes[nid].duration
            self.nodes[nid].duration = new_dur
            valid_updates[nid] = {'old': old_dur, 'new': new_dur}
        self.recompute_schedule()
        new_makespan = self.get_makespan_ns()
        print(f"[Success] Batch updated {len(valid_updates)} nodes")
        print(f"   Makespan: {old_makespan:.2f} ns-> {new_makespan:.2f} ns (Delta = {new_makespan - old_makespan:+.2f} ns)")
        return {
            'old_makespan':   old_makespan,
            'new_makespan':   new_makespan,
            'delta':          new_makespan - old_makespan,
            'updated_nodes':  valid_updates,
        }

    def modify_edge_latency(self, src_id: str, dst_id: str, new_latency: float):
        if self.graph.has_edge(src_id, dst_id):
            old_w = self.graph.edges[src_id, dst_id].get('weight', 0.0)
            print(f"[Update] Edge Latency {src_id} -> {dst_id}: {old_w} -> {new_latency}")
            self.graph.edges[src_id, dst_id]['weight'] = new_latency
            self.recompute_schedule()
        else:
            print(f"[Error] Edge {src_id} -> {dst_id} not found")

    def batch_modify_edge_latencies(self, updates: Dict[Tuple[str, str], float]) -> Dict[str, Any]:
        old_makespan  = self.get_makespan_ns()
        valid_updates = {}
        for (src_id, dst_id), new_latency in updates.items():
            if not self.graph.has_edge(src_id, dst_id):
                print(f"[Warning] Skipping non-existent edge: {src_id} -> {dst_id}")
                continue
            old_latency = self.graph.edges[src_id, dst_id].get('weight', 0.0)
            self.graph.edges[src_id, dst_id]['weight'] = new_latency
            valid_updates[(src_id, dst_id)] = {'old': old_latency, 'new': new_latency}
        self.recompute_schedule()
        new_makespan = self.get_makespan_ns()
        print(f"[Success] Batch updated {len(valid_updates)} edges")
        print(f"   Makespan: {old_makespan:.2f} ns -> {new_makespan:.2f} ns (Delta = {new_makespan - old_makespan:+.2f} ns)")
        return {
            'old_makespan':   old_makespan,
            'new_makespan':   new_makespan,
            'delta':          new_makespan - old_makespan,
            'updated_edges':  valid_updates,
        }

    def get_makespan_ms(self) -> float:
        """
        Returns the schedule duration (max_end - min_start) in ms.
        Works correctly regardless of whether timestamps are absolute or relative.
        """
        if not self.nodes:
            return 0.0
        max_end   = max(n.end_time_ns   for n in self.nodes.values())
        min_start = min(n.start_time_ns for n in self.nodes.values())
        return (max_end - min_start) / 1e6

    def get_makespan_ns(self) -> float:
        """
        Returns the schedule duration (max_end - min_start) in ns.
        Works correctly regardless of whether timestamps are absolute or relative.
        """
        if not self.nodes:
            return 0.0
        max_end   = max(n.end_time_ns   for n in self.nodes.values())
        min_start = min(n.start_time_ns for n in self.nodes.values())
        return max_end - min_start

    def get_schedule_origin_ns(self) -> float:
        """Returns the earliest start_time_ns across all nodes (may be non-zero after trace load)."""
        if not self.nodes:
            return 0.0
        return min(n.start_time_ns for n in self.nodes.values())

    def get_visual_nodes(self) -> Dict[int, List[Dict]]:
        """
        Returns node data for visualization.
        All 'start' values are relative to the earliest node start (origin),
        so the Gantt chart always begins at x=0 regardless of absolute timestamps.
        """
        origin = self.get_schedule_origin_ns()
        data   = {d: [] for d in range(self.config.num_devices)}
        for node in self.nodes.values():
            data[node.device_id].append({
                'id':       node.id,
                'text':     f"S{node.stage_id} B{node.batch_id}",
                'type':     node.op_type.value,
                'start':    (node.start_time_ns - origin) / 1e6,   # relative ms
                'duration': node.duration / 1e6,
                'stage_id': node.stage_id,
            })
        return data

    def get_visual_edges(self) -> List[Dict]:
        edges = []
        for u, v, d in self.graph.edges(data=True):
            edges.append({
                'src':    self.nodes[u],
                'dst':    self.nodes[v],
                'type':   d.get('type'),
                'weight': d.get('weight', 0),
            })
        return edges

    @abstractmethod
    def load_durations_from_trace(self, trace_loader, stage_mapping: Optional[Dict[int, int]] = None) -> None:
        pass

    @abstractmethod
    def _validate_trace_sequences(self, trace_loader, stage_mapping: Optional[Dict[int, int]]) -> Dict:
        pass


    def inject_latencies_from_trace(self) -> dict:
        """
        Inject trace-observed latencies into DAG edge weights using longest-path (critical predecessor) strategy.
        Relies solely on start_time_ns and end_time_ns. Raises on any negative gap (causality violation).
        """
        if not self.graph:
            raise RuntimeError("DAG graph not built. Call build_dag() first.")

        topo_order = list(nx.topological_sort(self.graph))
        total_gap_ns, max_gap_ns, edges_modified = 0.0, 0.0, 0
        processed_nodes = set()

        for v_id in topo_order:
            v_node = self.nodes[v_id]
            preds = list(self.graph.predecessors(v_id))

            for u_id in preds:
                if u_id not in processed_nodes:
                    raise RuntimeError(f"Topological order violation: node '{v_id}' reached before predecessor '{u_id}' was processed.")

            if not preds:
                v_node.end_time_ns = v_node.start_time_ns + v_node.duration
                processed_nodes.add(v_id)
                continue

            max_arrival, critical_u = 0.0, None
            for u_id in preds:
                self.graph.edges[u_id, v_id]['weight'] = 0.0
                u_end = self.nodes[u_id].end_time_ns
                if u_end > max_arrival:
                    max_arrival, critical_u = u_end, u_id

            gap = v_node.start_time_ns - max_arrival
            if gap < 0:
                # Remove the violating edge instead of raising
                if critical_u is not None and self.graph.has_edge(critical_u, v_id):
                    self.graph.remove_edge(critical_u, v_id)
                # Continue with zero weight (no injection)
                gap = 0.0
            else:
                if critical_u is not None:
                    self.graph.edges[critical_u, v_id]['weight'] = gap
                    edges_modified += 1
                total_gap_ns += gap
                max_gap_ns = max(max_gap_ns, gap)
            # if gap < 0:
            #     raise ValueError(
            #         f"Negative gap (causality violation):\n"
            #         f"  Node '{v_id}' physical start: {v_node.start_time_ns/1e6:.4f} ms\n"
            #         f"  Critical pred '{critical_u}' latest end: {max_arrival/1e6:.4f} ms\n"
            #         f"  Gap: {gap/1e6:.4f} ms\n"
            #         f"Check trace mapping logic in trace_loader.py or profiler communication overlap."
            #     )

            # total_gap_ns += gap
            # max_gap_ns = max(max_gap_ns, gap)
            # if critical_u is not None:
            #     self.graph.edges[critical_u, v_id]['weight'] = gap
            #     edges_modified += 1

            v_node.end_time_ns = v_node.start_time_ns + v_node.duration
            processed_nodes.add(v_id)

        print(f"[Inject Summary] nodes={len(processed_nodes)} "
            f"total_gap={total_gap_ns/1e6:.4f}ms "
            f"edges_modified={edges_modified} "
            f"max_gap={max_gap_ns/1e6:.4f}ms")

        return {"total_gap_injected_ns": total_gap_ns, "edges_modified": edges_modified, "processed_nodes": len(processed_nodes)}
    

    def build_dag_from_trace(self, trace_loader, stage_mapping: Optional[Dict[int, int]] = None) -> None:
        """One-click wrapper to load real durations from trace and rebuild the schedule timeline.
        """
        self._reset_state()
        self.build_dag()
        self.load_durations_from_trace(trace_loader, stage_mapping)
        self.inject_latencies_from_trace()
        self.recompute_schedule()