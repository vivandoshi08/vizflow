from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .trace import Trace

@dataclass
class TimelineEvent:

    name: str
    type: str
    phase: str
    start_time: float
    end_time: float
    duration: float
    device: str = "cpu"
    memory_bytes: Optional[int] = None
    cuda_mem_bytes: Optional[int] = None

    @property
    def display_name(self):
        return f"{self.name} ({self.type})"

@dataclass
class TimelineData:

    events: List[TimelineEvent] = field(default_factory=list)
    total_duration_ms: float = 0.0
    forward_duration_ms: float = 0.0
    backward_duration_ms: float = 0.0
    num_layers: int = 0
    devices: List[str] = field(default_factory=list)

    @classmethod
    def from_trace(cls, trace: Trace) -> "TimelineData":
        events = []
        current_time = 0.0
        forward_total = 0.0
        backward_total = 0.0
        devices_set = set()

        for name in trace.visit_order:
            if name not in trace.records:
                continue

            record = trace.records[name]

            device = "cpu"
            if record.output and isinstance(record.output, dict):
                device = record.output.get("device", "cpu")
            devices_set.add(device)

            if record.forward_time_ms is not None and record.forward_time_ms > 0:
                event = TimelineEvent(
                    name=name,
                    type=record.type,
                    phase="forward",
                    start_time=current_time,
                    end_time=current_time + record.forward_time_ms,
                    duration=record.forward_time_ms,
                    device=device,
                    cuda_mem_bytes=record.cuda_mem_delta_bytes,
                )
                events.append(event)
                current_time += record.forward_time_ms
                forward_total += record.forward_time_ms

        backward_start = current_time
        for name in reversed(trace.visit_order):
            if name not in trace.records:
                continue

            record = trace.records[name]

            device = "cpu"
            if record.output and isinstance(record.output, dict):
                device = record.output.get("device", "cpu")

            if record.grad_ready_time_ms is not None and record.grad_ready_time_ms > 0:
                event = TimelineEvent(
                    name=name,
                    type=record.type,
                    phase="backward",
                    start_time=current_time,
                    end_time=current_time + record.grad_ready_time_ms,
                    duration=record.grad_ready_time_ms,
                    device=device,
                )
                events.append(event)
                current_time += record.grad_ready_time_ms
                backward_total += record.grad_ready_time_ms

        return cls(
            events=events,
            total_duration_ms=current_time,
            forward_duration_ms=forward_total,
            backward_duration_ms=backward_total,
            num_layers=len(trace.records),
            devices=sorted(list(devices_set)),
        )

    def get_phase_events(self, phase: str) -> List[TimelineEvent]:
        return [e for e in self.events if e.phase == phase]

    def get_device_events(self, device: str) -> List[TimelineEvent]:
        return [e for e in self.events if e.device == device]

    def get_slowest_events(self, n: int = 10) -> List[TimelineEvent]:
        return sorted(self.events, key=lambda e: e.duration, reverse=True)[:n]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "events": [
                {
                    "name": e.name,
                    "type": e.type,
                    "phase": e.phase,
                    "start_time": e.start_time,
                    "end_time": e.end_time,
                    "duration": e.duration,
                    "device": e.device,
                    "cuda_mem_bytes": e.cuda_mem_bytes,
                }
                for e in self.events
            ],
            "total_duration_ms": self.total_duration_ms,
            "forward_duration_ms": self.forward_duration_ms,
            "backward_duration_ms": self.backward_duration_ms,
            "num_layers": self.num_layers,
            "devices": self.devices,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    def save_json(self, path: str) -> None:
        with open(path, "w") as f:
            f.write(self.to_json())

def export_timeline_html(
    timeline_data: TimelineData,
    path: str,
    color_by: str = "phase",
    title: str = "Model Execution Timeline",
) -> None:
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError:
        raise RuntimeError(
            "Timeline visualization requires plotly.\n"
            "Install via: pip install plotly"
        )

    if not timeline_data.events:
        raise ValueError("No timeline events to visualize")

    fig = go.Figure()

    if color_by == "phase":
        color_map = {"forward": "#3498db", "backward": "#e74c3c"}
        colors = [color_map.get(e.phase, "#95a5a6") for e in timeline_data.events]
    elif color_by == "duration":
        max_duration = max(e.duration for e in timeline_data.events)
        colors = [
            f"rgb({int(255 * e.duration / max_duration)}, {int(255 * (1 - e.duration / max_duration))}, 0)"
            for e in timeline_data.events
        ]
    elif color_by == "device":
        device_colors = {"cpu": "#95a5a6", "cuda:0": "#f39c12", "cuda": "#f39c12"}
        colors = [device_colors.get(e.device, "#34495e") for e in timeline_data.events]
    else:
        colors = ["#3498db"] * len(timeline_data.events)

    hover_texts = [
        f"<b>{e.display_name}</b><br>"
        f"Phase: {e.phase}<br>"
        f"Duration: {e.duration:.3f}ms<br>"
        f"Start: {e.start_time:.3f}ms<br>"
        f"End: {e.end_time:.3f}ms<br>"
        f"Device: {e.device}"
        + (f"<br>CUDA Mem Δ: {e.cuda_mem_bytes / (1024**2):.2f}MB" if e.cuda_mem_bytes else "")
        for e in timeline_data.events
    ]

    fig.add_trace(go.Bar(
        x=[e.duration for e in timeline_data.events],
        y=[e.display_name for e in timeline_data.events],
        base=[e.start_time for e in timeline_data.events],
        orientation='h',
        marker=dict(color=colors),
        hovertext=hover_texts,
        hoverinfo='text',
        name='Execution',
    ))

    fig.update_layout(
        title=dict(
            text=title,
            font=dict(size=20),
        ),
        xaxis=dict(
            title="Time (ms)",
            showgrid=True,
            gridcolor='rgba(200,200,200,0.3)',
        ),
        yaxis=dict(
            title="Layer",
            showgrid=False,
            autorange="reversed",
        ),
        height=max(600, len(timeline_data.events) * 25),
        hovermode='closest',
        showlegend=False,
        margin=dict(l=200, r=50, t=80, b=80),
    )

    summary_text = (
        f"Total: {timeline_data.total_duration_ms:.2f}ms | "
        f"Forward: {timeline_data.forward_duration_ms:.2f}ms | "
        f"Backward: {timeline_data.backward_duration_ms:.2f}ms | "
        f"Layers: {timeline_data.num_layers}"
    )

    fig.add_annotation(
        text=summary_text,
        xref="paper", yref="paper",
        x=0.5, y=1.05,
        showarrow=False,
        font=dict(size=12, color="#7f8c8d"),
    )

    fig.write_html(path)

def render_timeline(
    timeline_data: TimelineData,
    color_by: str = "phase",
    title: str = "Model Execution Timeline",
) -> Any:
    import tempfile
    import os

    with tempfile.NamedTemporaryFile(mode='w', suffix='.html', delete=False) as f:
        temp_path = f.name

    try:
        export_timeline_html(timeline_data, temp_path, color_by=color_by, title=title)

        try:
            from IPython.display import IFrame
            return IFrame(temp_path, width='100%', height=600)
        except ImportError:
            return None
    finally:
        try:
            os.unlink(temp_path)
        except Exception:
            pass
