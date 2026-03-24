import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import numpy as np
from typing import Dict, List, Tuple
import os
from pipeline_base import PipelineSchedulerBase, OpType, DepType

class PipelineVisualizer:
    def __init__(self, scheduler: PipelineSchedulerBase):
        self.scheduler = scheduler
        self.config = scheduler.config
        self.is_vp = hasattr(self.config, 'num_stages_per_device')
        self.vp_fwd_colors = ["#0a5aff", "#4c88ff", "#7aa7ff", "#a8c5ff", "#d6e4ff"]
        self.vp_bwd_colors = ["#f47b00", "#ffa952", "#ffc78e", "#ffe6cc"]
        self.std_fwd_color = self.vp_fwd_colors[1]
        self.std_bwd_color = self.vp_bwd_colors[1]

    def _get_color(self, op_type: str, stage_id: int):
        if self.is_vp:
            vs = stage_id // self.config.num_devices
            if op_type == 'F':
                return self.vp_fwd_colors[vs % len(self.vp_fwd_colors)]
            else:
                return self.vp_bwd_colors[vs % len(self.vp_bwd_colors)]
        else:
            return self.std_fwd_color if op_type == 'F' else self.std_bwd_color

    def _get_label(self, task: Dict) -> str:
        batch_id = task['id'].split('_b')[1]
        stage_id = task['stage_id']
        op_type = task['type']
        if self.is_vp:
            return f"B{batch_id}\nS{stage_id}"
        else:
            return f"{op_type}{batch_id}"

    def _calculate_avg_duration(self):
        total_dur = 0
        count = 0
        nodes_data = self.scheduler.get_visual_nodes()
        for dev_tasks in nodes_data.values():
            for task in dev_tasks:
                if task['duration'] > 0:
                    total_dur += task['duration']
                    count += 1
        return total_dur / count if count > 0 else 1.0

    def _setup_figure(self, max_width_inch: float = 200.0, target_width_inch: float = 80.0):
        num_devs = self.config.num_devices
        makespan = self.scheduler.get_makespan_ms()
        avg_dur = self._calculate_avg_duration()
        height_inch = max(5, num_devs * 1.2) + 1
        target_rect_width_inch = 0.15
        base_scale_factor = target_rect_width_inch / avg_dur
        content_width_inch = makespan * base_scale_factor
        if content_width_inch > max_width_inch:
            compression_ratio = target_width_inch / content_width_inch
            scale_factor = base_scale_factor * compression_ratio
            content_width_inch = makespan * scale_factor
        else:
            scale_factor = base_scale_factor
        width_inch = max(12, content_width_inch + 5)
        fig, ax = plt.subplots(figsize=(width_inch, height_inch))
        return fig, ax, width_inch, height_inch, scale_factor

    def _draw_nodes(self, ax, makespan, scale_factor):
        num_devs = self.config.num_devices
        nodes_data = self.scheduler.get_visual_nodes()
        node_centers = {}
        for dev_id in range(num_devs):
            y_pos = num_devs - 1 - dev_id
            for task in nodes_data.get(dev_id, []):
                start, dur = task['start'], task['duration']
                if dur <= 0:
                    continue
                color = self._get_color(task['type'], task['stage_id'])
                rect = plt.Rectangle((start, y_pos - 0.35), dur, 0.7, facecolor=color, edgecolor='black', linewidth=0.8, alpha=0.9, zorder=20)
                ax.add_patch(rect)
                cx, cy = start + dur / 2, y_pos
                node_centers[task['id']] = (cx, cy)
                visual_width_inch = dur * scale_factor
                label = self._get_label(task)
                text_color = 'white' if task['type'] == 'F' else 'black'
                if visual_width_inch >= 0.5:
                    fontsize = 7
                elif visual_width_inch >= 0.3:
                    fontsize = 5
                elif visual_width_inch >= 0.15:
                    fontsize = 4
                else:
                    fontsize = 3
                ax.text(cx, cy, label, ha='center', va='center', fontsize=fontsize, fontweight='bold', color=text_color, zorder=40, clip_on=True)
        return node_centers

    def _setup_layout(self, ax, title, makespan, with_edges=True):
        num_devs = self.config.num_devices
        ax.set_xlabel('Time (ms)', fontsize=10)
        ax.set_ylabel('Device ID', fontsize=10)
        ax.set_title(title, fontsize=12, weight='bold')
        ax.set_yticks(range(num_devs))
        ax.set_yticklabels([f"Device {num_devs - 1 - i}" for i in range(num_devs)], fontsize=9)
        ax.set_xlim(0, makespan * 1.02)
        ax.set_ylim(-0.5, num_devs - 0.5)
        ax.grid(True, axis='x', alpha=0.3, linestyle='--')
        fwd_c = self.vp_fwd_colors[1] if self.is_vp else self.std_fwd_color
        bwd_c = self.vp_bwd_colors[1] if self.is_vp else self.std_bwd_color
        legend_elements = [mpatches.Patch(facecolor=fwd_c, edgecolor='black', label='Forward'), mpatches.Patch(facecolor=bwd_c, edgecolor='black', label='Backward')]
        if with_edges:
            legend_elements.extend([Line2D([0], [0], color='blue', lw=2, label='Data Flow'), Line2D([0], [0], color='red', lw=2, label='Grad Flow'), Line2D([0], [0], color='green', lw=1, ls='--', label='Seq Dep')])
        ax.legend(handles=legend_elements, bbox_to_anchor=(1.01, 1), loc='upper left', borderaxespad=0., framealpha=0.9, fontsize=8).set_zorder(100)

    def draw_gantt(self, filename: str, title: str = "Pipeline Gantt Chart", max_width_inch: float = 200.0, target_width_inch: float = 80.0):
        makespan = self.scheduler.get_makespan_ms()
        fig, ax, width_inch, height_inch, scale_factor = self._setup_figure(max_width_inch, target_width_inch)
        self._draw_nodes(ax, makespan, scale_factor)
        self._setup_layout(ax, title, makespan, with_edges=False)
        plt.tight_layout(rect=[0, 0, 0.85, 1])
        plt.savefig(filename, dpi=200, bbox_inches='tight')
        plt.close()
    

    def draw_dag(self, filename: str, title: str = "Pipeline DAG", max_width_inch: float = 200.0, target_width_inch: float = 80.0):
        SEQ_RAD = 0.25
        makespan = self.scheduler.get_makespan_ms()
        fig, ax, width_inch, height_inch, scale_factor = self._setup_figure(max_width_inch, target_width_inch)
        node_centers = self._draw_nodes(ax, makespan, scale_factor)
        edges = self.scheduler.get_visual_edges()
        style_map = {
            DepType.DATA: {'c': 'blue',  'ls': '-',  'alpha': 0.8, 'rad': 0.0,     'w': 1.5},
            DepType.GRAD: {'c': 'red',   'ls': '-',  'alpha': 0.8, 'rad': 0.0,     'w': 1.5},
            DepType.SEQ:  {'c': 'green', 'ls': '--', 'alpha': 0.5, 'rad': SEQ_RAD, 'w': 0.8},
        }
        for edge in edges:
            u, v = edge['src'].id, edge['dst'].id
            if u not in node_centers or v not in node_centers:
                continue
            src_pos, dst_pos = node_centers[u], node_centers[v]
            st = style_map.get(edge['type'], style_map[DepType.DATA]).copy()
            if edge['type'] == DepType.DATA and edge['src'].stage_id == edge['dst'].stage_id:
                st['c'] = 'gray'
                st['ls'] = ':'
            arrowstyle = '->, head_width=0.15, head_length=0.2' if edge['type'] == DepType.SEQ else '->'
            ax.annotate('', xy=dst_pos, xytext=src_pos,
                        arrowprops=dict(arrowstyle=arrowstyle, color=st['c'], linestyle=st['ls'],
                                        linewidth=st['w'], alpha=st['alpha'],
                                        connectionstyle=f"arc3,rad={st['rad']}"),
                        zorder=30)
        self._setup_layout(ax, title, makespan, with_edges=True)
        plt.tight_layout(rect=[0, 0, 0.85, 1])
        plt.savefig(filename, dpi=200, bbox_inches='tight')
        plt.close()