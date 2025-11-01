from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import TYPE_CHECKING, Optional, List, Dict, Any
import warnings

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from .trace import Trace

@dataclass
class ActivationStats:
    name: str
    type: str
    mean: float = 0.0
    std: float = 0.0
    min: float = 0.0
    max: float = 0.0
    sparsity: float = 0.0
    dead_neurons: int = 0
    total_neurons: int = 0
    saturated_neurons: int = 0
    histogram_bins: Optional[List[float]] = None
    histogram_counts: Optional[List[int]] = None
    shape: Optional[List[int]] = None
    activation_type: Optional[str] = None

    def to_dict(self):
        return asdict(self)

    @property
    def dead_neuron_pct(self):
        if self.total_neurons == 0:
            return 0.0
        return 100.0 * self.dead_neurons / self.total_neurons

    @property
    def saturated_neuron_pct(self):
        if self.total_neurons == 0:
            return 0.0
        return 100.0 * self.saturated_neurons / self.total_neurons

@dataclass
class ActivationReport:
    layer_stats: List[ActivationStats] = field(default_factory=list)
    global_sparsity: float = 0.0
    total_dead_neurons: int = 0
    layers_with_dead_neurons: int = 0
    layers_with_saturation: int = 0

    def get_layers_by_sparsity(self, threshold=0.5, top_k=None):
        sparse_layers = [s for s in self.layer_stats if s.sparsity >= threshold]
        sparse_layers.sort(key=lambda s: s.sparsity, reverse=True)
        if top_k is not None:
            return sparse_layers[:top_k]
        return sparse_layers

    def get_layers_with_dead_neurons(self, min_dead=1):
        return [s for s in self.layer_stats if s.dead_neurons >= min_dead]

    def get_layers_with_saturation(self, min_saturated=1):
        return [s for s in self.layer_stats if s.saturated_neurons >= min_saturated]

    def to_dict(self):
        return {
            "layer_stats": [s.to_dict() for s in self.layer_stats],
            "global_sparsity": self.global_sparsity,
            "total_dead_neurons": self.total_dead_neurons,
            "layers_with_dead_neurons": self.layers_with_dead_neurons,
            "layers_with_saturation": self.layers_with_saturation,
        }

    def to_json(self, indent=2):
        return json.dumps(self.to_dict(), indent=indent)

    def save_json(self, path):
        with open(path, "w") as f:
            f.write(self.to_json())

    def print(self, show_all=False, min_sparsity=0.0):
        print("=" * 80)
        print("ACTIVATION STATISTICS REPORT")
        print("=" * 80)

        print(f"\nGlobal Metrics:")
        print(f"  Average Sparsity:        {self.global_sparsity:.1%}")
        print(f"  Total Dead Neurons:      {self.total_dead_neurons}")
        print(f"  Layers with Dead Neurons: {self.layers_with_dead_neurons}")
        print(f"  Layers with Saturation:  {self.layers_with_saturation}")

        dead_layers = self.get_layers_with_dead_neurons()
        if dead_layers:
            print(f"\n{'=' * 80}")
            print(f"LAYERS WITH DEAD NEURONS ({len(dead_layers)} layers)")
            print(f"{'=' * 80}")
            for stat in dead_layers:
                print(f"\n  {stat.name} ({stat.type})")
                print(f"    Dead Neurons:  {stat.dead_neurons}/{stat.total_neurons} ({stat.dead_neuron_pct:.1f}%)")
                print(f"    Sparsity:      {stat.sparsity:.1%}")
                print(f"    Mean/Std:      {stat.mean:.4f} ± {stat.std:.4f}")

        saturated_layers = self.get_layers_with_saturation()
        if saturated_layers:
            print(f"\n{'=' * 80}")
            print(f"LAYERS WITH SATURATION ({len(saturated_layers)} layers)")
            print(f"{'=' * 80}")
            for stat in saturated_layers:
                print(f"\n  {stat.name} ({stat.type})")
                print(f"    Saturated:     {stat.saturated_neurons}/{stat.total_neurons} ({stat.saturated_neuron_pct:.1f}%)")
                print(f"    Activation:    {stat.activation_type or 'unknown'}")
                print(f"    Range:         [{stat.min:.4f}, {stat.max:.4f}]")

        sparse_layers = self.get_layers_by_sparsity(threshold=min_sparsity or 0.5)
        if sparse_layers and min_sparsity < 0.5:
            print(f"\n{'=' * 80}")
            print(f"HIGH SPARSITY LAYERS (≥{min_sparsity:.0%}, {len(sparse_layers)} layers)")
            print(f"{'=' * 80}")
            for stat in sparse_layers[:10]:
                print(f"  {stat.name:40s} {stat.sparsity:6.1%}  (mean: {stat.mean:.4f})")

        if show_all:
            print(f"\n{'=' * 80}")
            print(f"ALL LAYERS ({len(self.layer_stats)} layers)")
            print(f"{'=' * 80}")
            print(f"{'Layer':40s} {'Sparsity':>10s} {'Mean':>10s} {'Std':>10s} {'Dead':>8s}")
            print("-" * 80)
            for stat in self.layer_stats:
                dead_str = f"{stat.dead_neurons}" if stat.dead_neurons > 0 else "-"
                print(f"{stat.name:40s} {stat.sparsity:9.1%} {stat.mean:10.4f} {stat.std:10.4f} {dead_str:>8s}")

        print(f"\n{'=' * 80}\n")

class ActivationAnalyzer:

    def __init__(
        self,
        trace: "Trace",
        num_histogram_bins: int = 50,
        dead_threshold: float = 1e-8,
        saturation_threshold: float = 0.99,
    ):
        self.trace = trace
        self.num_histogram_bins = num_histogram_bins
        self.dead_threshold = dead_threshold
        self.saturation_threshold = saturation_threshold

    def analyze(self) -> ActivationReport:
        layer_stats = []
        total_dead = 0
        total_sparsity = 0.0
        layers_with_dead = 0
        layers_with_saturation = 0

        for name, record in self.trace.records.items():
            if record.output is None:
                continue

            activation = record.output
            if not isinstance(activation, torch.Tensor):
                if isinstance(activation, dict) and 'last_hidden_state' in activation:
                    activation = activation['last_hidden_state']
                else:
                    continue

            stats = self._compute_layer_stats(name, record.module_type, activation)
            layer_stats.append(stats)

            total_dead += stats.dead_neurons
            total_sparsity += stats.sparsity
            if stats.dead_neurons > 0:
                layers_with_dead += 1
            if stats.saturated_neurons > 0:
                layers_with_saturation += 1

        global_sparsity = total_sparsity / len(layer_stats) if layer_stats else 0.0

        return ActivationReport(
            layer_stats=layer_stats,
            global_sparsity=global_sparsity,
            total_dead_neurons=total_dead,
            layers_with_dead_neurons=layers_with_dead,
            layers_with_saturation=layers_with_saturation,
        )

    def _compute_layer_stats(self, name: str, module_type: str, activation: torch.Tensor) -> ActivationStats:
        act_flat = activation.detach().cpu().float()

        mean_val = act_flat.mean().item()
        std_val = act_flat.std().item()
        min_val = act_flat.min().item()
        max_val = act_flat.max().item()

        zero_mask = act_flat.abs() < self.dead_threshold
        sparsity = zero_mask.float().mean().item()

        dead_neurons = 0
        total_neurons = 0
        saturated_neurons = 0

        if act_flat.dim() >= 2:
            if act_flat.dim() == 4:
                neuron_max = act_flat.abs().amax(dim=(0, 2, 3))
                total_neurons = neuron_max.shape[0]
            elif act_flat.dim() == 3:
                neuron_max = act_flat.abs().amax(dim=(0, 1))
                total_neurons = neuron_max.shape[0]
            elif act_flat.dim() == 2:
                neuron_max = act_flat.abs().amax(dim=0)
                total_neurons = neuron_max.shape[0]
            else:
                neuron_max = None

            if neuron_max is not None:
                dead_neurons = (neuron_max < self.dead_threshold).sum().item()

                activation_type = self._detect_activation_type(module_type, min_val, max_val)
                if activation_type == "relu":
                    saturated_neurons = 0
                elif activation_type == "sigmoid":
                    saturated_low = (neuron_max < 0.01).sum().item()
                    saturated_high = (neuron_max > 0.99).sum().item()
                    saturated_neurons = saturated_low + saturated_high
                elif activation_type == "tanh":
                    saturated_neurons = (neuron_max.abs() > 0.9).sum().item()

        hist_bins, hist_counts = self._compute_histogram(act_flat)

        return ActivationStats(
            name=name,
            type=module_type,
            mean=mean_val,
            std=std_val,
            min=min_val,
            max=max_val,
            sparsity=sparsity,
            dead_neurons=dead_neurons,
            total_neurons=total_neurons,
            saturated_neurons=saturated_neurons,
            histogram_bins=hist_bins,
            histogram_counts=hist_counts,
            shape=list(activation.shape),
            activation_type=self._detect_activation_type(module_type, min_val, max_val),
        )

    def _detect_activation_type(self, module_type: str, min_val: float, max_val: float) -> Optional[str]:
        module_lower = module_type.lower()

        if "relu" in module_lower:
            return "relu"
        elif "sigmoid" in module_lower:
            return "sigmoid"
        elif "tanh" in module_lower:
            return "tanh"
        elif "gelu" in module_lower:
            return "gelu"
        elif "silu" in module_lower or "swish" in module_lower:
            return "silu"

        if min_val >= -0.01 and max_val >= 0:
            if max_val <= 1.1:
                return "sigmoid"
            return "relu"
        elif min_val >= -1.1 and max_val <= 1.1:
            return "tanh"

        return None

    def _compute_histogram(self, activation: torch.Tensor) -> tuple[List[float], List[int]]:
        try:
            hist = torch.histogram(activation.flatten(), bins=self.num_histogram_bins)
            bins = hist.bin_edges.tolist()
            counts = hist.hist.long().tolist()
            return bins, counts
        except Exception:
            return [], []

def export_activations_html(
    report: ActivationReport,
    path: str,
    title: str = "Activation Statistics Report",
) -> str:
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError:
        raise RuntimeError("plotly is required for HTML export. Install with: pip install plotly")

    if not report.layer_stats:
        raise ValueError("No activation statistics to visualize")

    num_layers = len(report.layer_stats)
    rows = min(num_layers, 10)

    fig = make_subplots(
        rows=rows,
        cols=2,
        subplot_titles=[f"{s.name} Distribution" for s in report.layer_stats[:rows]] +
                       [f"{s.name} Stats" for s in report.layer_stats[:rows]],
        specs=[[{"type": "bar"}, {"type": "table"}] for _ in range(rows)],
        vertical_spacing=0.05,
        horizontal_spacing=0.15,
    )

    for i, stat in enumerate(report.layer_stats[:rows]):
        row = i + 1

        if stat.histogram_bins and stat.histogram_counts:
            bin_centers = [(stat.histogram_bins[j] + stat.histogram_bins[j+1]) / 2
                          for j in range(len(stat.histogram_bins) - 1)]

            fig.add_trace(
                go.Bar(
                    x=bin_centers,
                    y=stat.histogram_counts,
                    name=stat.name,
                    showlegend=False,
                    marker_color="steelblue",
                ),
                row=row,
                col=1,
            )

        fig.add_trace(
            go.Table(
                header=dict(values=["Metric", "Value"], fill_color="paleturquoise", align="left"),
                cells=dict(
                    values=[
                        ["Mean", "Std", "Sparsity", "Dead Neurons", "Saturated"],
                        [
                            f"{stat.mean:.4f}",
                            f"{stat.std:.4f}",
                            f"{stat.sparsity:.1%}",
                            f"{stat.dead_neurons}/{stat.total_neurons}",
                            f"{stat.saturated_neurons}/{stat.total_neurons}",
                        ]
                    ],
                    fill_color="lavender",
                    align="left",
                ),
                name=f"{stat.name}_stats",
                showlegend=False,
            ),
            row=row,
            col=2,
        )

    fig.update_layout(
        title=title,
        height=300 * rows,
        showlegend=False,
    )

    fig.write_html(path)
    return path

def export_activations_csv(report: ActivationReport, path: str) -> None:
    import csv

    with open(path, "w", newline="") as f:
        writer = csv.writer(f)

        writer.writerow([
            "layer_name", "layer_type", "mean", "std", "min", "max",
            "sparsity", "dead_neurons", "total_neurons", "dead_pct",
            "saturated_neurons", "saturated_pct", "activation_type", "shape"
        ])

        for stat in report.layer_stats:
            writer.writerow([
                stat.name,
                stat.type,
                f"{stat.mean:.6f}",
                f"{stat.std:.6f}",
                f"{stat.min:.6f}",
                f"{stat.max:.6f}",
                f"{stat.sparsity:.6f}",
                stat.dead_neurons,
                stat.total_neurons,
                f"{stat.dead_neuron_pct:.2f}",
                stat.saturated_neurons,
                f"{stat.saturated_neuron_pct:.2f}",
                stat.activation_type or "",
                str(stat.shape),
            ])
