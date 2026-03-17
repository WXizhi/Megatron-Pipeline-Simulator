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
        # Base validation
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
    duration: float
    device_id: int
    start_time: float = 0.0
    end_time: float = 0.0
    custom_duration: Optional[float] = None

    @property
    def id(self) -> str:
        """Unique identifier for the node."""
        return f"{self.op_type.value}_s{self.stage_id}_b{self.batch_id}"
    
    @property
    def active_duration(self) -> float:
        """Returns custom duration if set, otherwise default duration."""
        return self.custom_duration if self.custom_duration is not None else self.duration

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
        """Subclass-specific config validation."""
        pass

    @abstractmethod
    def _map_stage_to_device(self, stage_id: int) -> int:
        """Define mapping from virtual stage to physical device."""
        pass

    @abstractmethod
    def build_dag(self):
        """Construct graph nodes and dependencies. Must be implemented by subclass."""
        pass

    def _init_topology(self):
        """Initialize device queues based on subclass mapping logic."""
        queues = {d: [] for d in range(self.config.num_devices)}
        for s in range(self.config.num_stages):
            dev = self._map_stage_to_device(s)
            queues[dev].append(s)
        
        for dev_id in sorted(queues.keys()):
            self.device_queues.append(DeviceQueue(dev_id, sorted(queues[dev_id])))

    def add_node(self, batch: int, stage: int, op_type: OpType, duration: float) -> Node:
        """Create and register a node in the graph and device queue."""
        dev_id = self._map_stage_to_device(stage)
        node = Node(batch, stage, op_type, duration, dev_id)
        
        self.nodes[node.id] = node
        self.graph.add_node(node.id, data=node)
        self.device_queues[dev_id].add(node)
        return node

    def add_dependency(self, src_id: str, dst_id: str, type: DepType, weight: float = 0.0):
        """Add a directed edge between two nodes with optional weight (latency)."""
        if src_id in self.nodes and dst_id in self.nodes:
            self.graph.add_edge(src_id, dst_id, type=type, weight=weight)

    def get_node_id(self, stage: int, batch: int, op_type: OpType) -> str:
        """Helper to generate node ID string."""
        return f"{op_type.value}_s{stage}_b{batch}"

    def recompute_schedule(self):
        """
        Core engine: Topological sort to calculate start/end times for all nodes.
        Time Complexity: O(V+E)
        """
        try:
            topo_order = list(nx.topological_sort(self.graph))
        except nx.NetworkXUnfeasible:
            print("[Error] Cycle detected in DAG")
            return

        for nid in topo_order:
            node = self.nodes[nid]
            preds = list(self.graph.predecessors(nid))
            
            # Start time is determined by the latest finishing predecessor + edge latency
            max_prev = 0.0
            for pid in preds:
                pred_node = self.nodes[pid]
                weight = self.graph.edges[pid, nid].get('weight', 0.0)
                max_prev = max(max_prev, pred_node.end_time + weight)
            
            node.start_time = max_prev
            node.end_time = node.start_time + node.active_duration

    def modify_node_duration(self, batch: int, stage: int, op_type: OpType, new_dur: float):
        """Update a single node's duration and recompute the schedule."""
        nid = self.get_node_id(stage, batch, op_type)
        if nid not in self.nodes:
            print(f"[Error] Node {nid} not found")
            return
        
        print(f"[Update] Node {nid} duration: {self.nodes[nid].active_duration} -> {new_dur}")
        self.nodes[nid].custom_duration = new_dur
        self.recompute_schedule()

    def batch_modify_durations(self, updates: Dict[str, float]) -> Dict[str, Any]:
        """
        Batch update multiple node durations with a single recomputation pass.
        Args:
            updates: Dict mapping node_id -> new_duration
        Returns:
            Summary dict with makespan changes.
        """
        old_makespan = self.get_makespan()
        valid_updates = {}
        
        # Apply updates
        for nid, new_dur in updates.items():
            if nid not in self.nodes:
                print(f"[Warning] Skipping unknown node: {nid}")
                continue
            old_dur = self.nodes[nid].active_duration
            self.nodes[nid].custom_duration = new_dur
            valid_updates[nid] = {'old': old_dur, 'new': new_dur}
        
        # Recompute once
        self.recompute_schedule()
        new_makespan = self.get_makespan()
        
        print(f"[Success] Batch updated {len(valid_updates)} nodes")
        print(f"   Makespan: {old_makespan:.2f} -> {new_makespan:.2f} (Delta = {new_makespan - old_makespan:+.2f})")
        
        return {
            'old_makespan': old_makespan,
            'new_makespan': new_makespan,
            'delta': new_makespan - old_makespan,
            'updated_nodes': valid_updates
        }

    def modify_edge_latency(self, src_id: str, dst_id: str, new_latency: float):
        """Update a single edge latency (weight) and recompute."""
        if self.graph.has_edge(src_id, dst_id):
            old_w = self.graph.edges[src_id, dst_id].get('weight', 0.0)
            print(f"[Update] Edge Latency {src_id} -> {dst_id}: {old_w} -> {new_latency}")
            self.graph.edges[src_id, dst_id]['weight'] = new_latency
            self.recompute_schedule()
        else:
            print(f"[Error] Edge {src_id} -> {dst_id} not found")
    
    def batch_modify_edge_latencies(self, updates: Dict[Tuple[str, str], float]) -> Dict[str, Any]:
        """
        Batch update multiple edge latencies with a single recomputation pass.
        Args:
            updates: Dict mapping (src_id, dst_id) -> new_latency
        """
        old_makespan = self.get_makespan()
        valid_updates = {}
        
        for (src_id, dst_id), new_latency in updates.items():
            if not self.graph.has_edge(src_id, dst_id):
                print(f"[Warning] Skipping non-existent edge: {src_id} -> {dst_id}")
                continue
            old_latency = self.graph.edges[src_id, dst_id].get('weight', 0.0)
            self.graph.edges[src_id, dst_id]['weight'] = new_latency
            valid_updates[(src_id, dst_id)] = {'old': old_latency, 'new': new_latency}
            
        self.recompute_schedule()
        new_makespan = self.get_makespan()
        
        print(f"[Success] Batch updated {len(valid_updates)} edges")
        print(f"   Makespan: {old_makespan:.2f} -> {new_makespan:.2f} (Delta = {new_makespan - old_makespan:+.2f})")
        
        return {
            'old_makespan': old_makespan,
            'new_makespan': new_makespan,
            'delta': new_makespan - old_makespan,
            'updated_edges': valid_updates
        }

    def get_makespan(self) -> float:
        """Returns the total duration of the pipeline execution."""
        return max((n.end_time for n in self.nodes.values()), default=0.0)

    def get_visual_nodes(self) -> Dict[int, List[Dict]]:
        """Export node data grouped by device for visualization."""
        data = {d: [] for d in range(self.config.num_devices)}
        for node in self.nodes.values():
            data[node.device_id].append({
                'id': node.id,
                'text': f"S{node.stage_id} B{node.batch_id}",
                'type': node.op_type.value,
                'start': node.start_time,
                'duration': node.active_duration,
                'stage_id': node.stage_id
            })
        return data

    def get_visual_edges(self) -> List[Dict]:
        """Export edge data for visualization."""
        edges = []
        for u, v, d in self.graph.edges(data=True):
            edges.append({
                'src': self.nodes[u],
                'dst': self.nodes[v],
                'type': d.get('type'),
                'weight': d.get('weight', 0)
            })
        return edges

    
    @abstractmethod
    def load_durations_from_trace(self, trace_loader, stage_mapping: Optional[Dict[int, int]] = None) -> None:
        """
        Load forward and backward durations from trace data and rebuild DAG.
        
        This method updates the DAG nodes with actual durations measured from trace data.
        Each scheduler type implements its own mapping logic from trace to simulator nodes.
        
        Args:
            trace_loader: MBS_IntervalLoader instance with loaded trace data
            stage_mapping: Optional mapping from trace stage_idx to simulator stage_id.
                        Interpretation depends on scheduler type.
        
        Raises:
            ValueError: If trace data validation fails or DAG not built
            
        Example:
            >>> from trace_loader import MBS_IntervalLoader
            >>> loader = MBS_IntervalLoader()
            >>> loader.load_from_pp_group_paths(paths, pp_ranks)
            >>> scheduler.build_dag()
            >>> scheduler.load_durations_from_trace(loader)
        """
        pass


    @abstractmethod
    def _validate_trace_sequences(self, trace_loader, stage_mapping: Optional[Dict[int, int]]) -> Dict:
        """
        Validate that trace execution sequences match expected pattern for this scheduler type.
        
        Each scheduler type has its own validation logic:
        - Standard 1F1B: validates 1:1 stage mapping and node counts
        - VP 1F1B: validates round-robin mapping and chunk execution order
        - Other schedulers: implement their own validation rules
        
        Args:
            trace_loader: MBS_IntervalLoader with trace data
            stage_mapping: Mapping from trace stage to simulator stage (can be None)
            
        Returns:
            Dict with validation results:
            {
                'is_valid': bool,
                'errors': List[str],
                'warnings': List[str],
                'stage_stats': Dict (optional, scheduler-specific)
            }
        """
        pass