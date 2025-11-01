from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
from collections import defaultdict

@dataclass
class BottleneckIssue:
    layer_name: str
    issue_type: str
    severity: str
    metric_value: float
    message: str
    suggestion: str

class BottleneckAnalyzer:

    def __init__(
        self,
        trace,
        slow_layer_percentile=90.0,
        high_overhead_threshold=0.1,
        memory_spike_threshold=100 * 1024 * 1024,
        gradient_anomaly_factor=10.0,
    ):
        from .trace import Trace

        self.trace = trace
        self.slow_layer_percentile = slow_layer_percentile
        self.high_overhead_threshold = high_overhead_threshold
        self.memory_spike_threshold = memory_spike_threshold
        self.gradient_anomaly_factor = gradient_anomaly_factor

        self.issues = []
        self.stats = {}

    def analyze(self):
        self._compute_stats()
        self._detect_slow_layers()
        self._detect_high_overhead_ops()
        self._detect_memory_spikes()
        self._detect_gradient_anomalies()
        self._detect_patterns()

        return BottleneckReport(
            trace=self.trace,
            issues=self.issues,
            stats=self.stats,
        )

    def _compute_stats(self) -> None:
        times = []
        mem_deltas = []
        grad_norms_out = []
        grad_norms_params = []

        for rec in self.trace.records.values():
            if rec.forward_time_ms is not None:
                times.append(float(rec.forward_time_ms))
            if rec.cuda_mem_delta_bytes is not None:
                mem_deltas.append(int(rec.cuda_mem_delta_bytes))
            if rec.grad_norm_out is not None:
                grad_norms_out.append(float(rec.grad_norm_out))
            if rec.grad_norm_params is not None:
                grad_norms_params.append(float(rec.grad_norm_params))

        import statistics

        self.stats = {
            "total_time_ms": sum(times) if times else 0.0,
            "mean_time_ms": statistics.mean(times) if times else 0.0,
            "median_time_ms": statistics.median(times) if times else 0.0,
            "stdev_time_ms": statistics.stdev(times) if len(times) > 1 else 0.0,
            "max_time_ms": max(times) if times else 0.0,
            "min_time_ms": min(times) if times else 0.0,
            "total_memory_bytes": sum(mem_deltas) if mem_deltas else 0,
            "mean_memory_bytes": statistics.mean(mem_deltas) if mem_deltas else 0,
            "max_memory_spike_bytes": max(mem_deltas) if mem_deltas else 0,
            "mean_grad_norm_out": statistics.mean(grad_norms_out) if grad_norms_out else None,
            "mean_grad_norm_params": statistics.mean(grad_norms_params) if grad_norms_params else None,
            "num_layers": len(self.trace.records),
        }

    def _detect_slow_layers(self) -> None:
        times = [
            (name, float(rec.forward_time_ms))
            for name, rec in self.trace.records.items()
            if rec.forward_time_ms is not None
        ]

        if not times:
            return

        times.sort(key=lambda x: x[1], reverse=True)

        import statistics
        time_values = [t for _, t in times]

        try:
            threshold = statistics.quantiles(time_values, n=100)[int(self.slow_layer_percentile) - 1]
        except (IndexError, statistics.StatisticsError):
            threshold = sorted(time_values)[int(len(time_values) * self.slow_layer_percentile / 100.0)]

        total_time = self.stats["total_time_ms"]

        for name, time_ms in times:
            if time_ms >= threshold:
                pct_of_total = (time_ms / total_time * 100.0) if total_time else 0.0

                severity = 'critical' if pct_of_total > 50 else 'warning' if pct_of_total > 20 else 'info'

                rec = self.trace.records[name]
                layer_type = rec.type

                suggestion = self._get_optimization_suggestion(layer_type, time_ms, rec)

                self.issues.append(BottleneckIssue(
                    layer_name=name,
                    issue_type='slow_layer',
                    severity=severity,
                    metric_value=time_ms,
                    message=f"Layer takes {time_ms:.2f}ms ({pct_of_total:.1f}% of total time)",
                    suggestion=suggestion,
                ))

    def _get_optimization_suggestion(self, layer_type: str, time_ms: float, rec: Any) -> str:
        suggestions = []

        if "Conv" in layer_type:
            suggestions.append("Consider using grouped/depthwise convolutions or reducing kernel size")
            if rec.num_params and rec.num_params > 1_000_000:
                suggestions.append("Large parameter count - try channel pruning or quantization")
        elif "Linear" in layer_type or "FC" in layer_type:
            suggestions.append("Consider model compression, pruning, or distillation")
            if rec.num_params and rec.num_params > 10_000_000:
                suggestions.append("Very large FC layer - consider reducing hidden size")
        elif "BatchNorm" in layer_type or "LayerNorm" in layer_type:
            suggestions.append("Normalization overhead - consider fusing with previous layer or using GroupNorm")
        elif "Attention" in layer_type or "attn" in layer_type.lower():
            suggestions.append("Attention bottleneck - try Flash Attention, multi-query attention, or reduce sequence length")
        elif "RNN" in layer_type or "LSTM" in layer_type or "GRU" in layer_type:
            suggestions.append("RNN bottleneck - consider Transformer architecture or smaller hidden state")
        elif "Pool" in layer_type:
            suggestions.append("Pooling overhead - consider strided convolutions instead")
        else:
            suggestions.append("Profile this layer in detail to identify optimization opportunities")

        if time_ms > 100:
            suggestions.append("Consider running on GPU if not already, or optimize kernel implementation")

        return " | ".join(suggestions[:2])

    def _detect_high_overhead_ops(self) -> None:
        for name, rec in self.trace.records.items():
            if rec.forward_time_ms is None:
                continue

            if rec.num_params is not None and rec.num_params > 1000:
                continue

            if rec.forward_time_ms > self.high_overhead_threshold:

                simple_ops = ["ReLU", "Sigmoid", "Tanh", "Dropout", "Flatten", "Identity"]
                if any(op in rec.type for op in simple_ops):
                    self.issues.append(BottleneckIssue(
                        layer_name=name,
                        issue_type='high_overhead',
                        severity='info',
                        metric_value=rec.forward_time_ms,
                        message=f"Small op ({rec.type}) taking {rec.forward_time_ms:.2f}ms - possible overhead",
                        suggestion="Consider fusing with adjacent layers or check for CPU/GPU transfers",
                    ))

    def _detect_memory_spikes(self) -> None:
        if not any(rec.cuda_mem_delta_bytes is not None for rec in self.trace.records.values()):
            return

        for name, rec in self.trace.records.items():
            if rec.cuda_mem_delta_bytes is None:
                continue

            if rec.cuda_mem_delta_bytes > self.memory_spike_threshold:
                mb = rec.cuda_mem_delta_bytes / (1024 * 1024)
                severity = 'critical' if mb > 500 else 'warning' if mb > 200 else 'info'

                self.issues.append(BottleneckIssue(
                    layer_name=name,
                    issue_type='memory_spike',
                    severity=severity,
                    metric_value=rec.cuda_mem_delta_bytes,
                    message=f"Memory spike: {mb:.1f} MB allocated",
                    suggestion="Consider gradient checkpointing, reducing batch size, or model parallelism",
                ))

    def _detect_gradient_anomalies(self) -> None:
        if self.stats["mean_grad_norm_out"] is None:
            return

        mean_grad = self.stats["mean_grad_norm_out"]

        for name, rec in self.trace.records.items():
            if rec.grad_norm_out is None:
                continue

            if mean_grad > 0 and rec.grad_norm_out < mean_grad / self.gradient_anomaly_factor:
                self.issues.append(BottleneckIssue(
                    layer_name=name,
                    issue_type='gradient_anomaly',
                    severity='warning',
                    metric_value=rec.grad_norm_out,
                    message=f"Vanishing gradient: {rec.grad_norm_out:.2e} (mean: {mean_grad:.2e})",
                    suggestion="Check layer initialization, add skip connections, or use batch/layer normalization",
                ))

            elif rec.grad_norm_out > mean_grad * self.gradient_anomaly_factor:
                self.issues.append(BottleneckIssue(
                    layer_name=name,
                    issue_type='gradient_anomaly',
                    severity='warning',
                    metric_value=rec.grad_norm_out,
                    message=f"Exploding gradient: {rec.grad_norm_out:.2e} (mean: {mean_grad:.2e})",
                    suggestion="Apply gradient clipping, reduce learning rate, or check for numerical instability",
                ))

    def _detect_patterns(self) -> None:
        small_ops_sequence = []
        simple_op_types = ["ReLU", "Sigmoid", "Tanh", "Dropout", "Flatten"]

        for name in self.trace.visit_order:
            rec = self.trace.records.get(name)
            if rec and any(op in rec.type for op in simple_op_types):
                small_ops_sequence.append(name)
            else:
                if len(small_ops_sequence) >= 3:
                    total_time = sum(
                        self.trace.records[n].forward_time_ms or 0.0
                        for n in small_ops_sequence
                    )
                    if total_time > 1.0:
                        self.issues.append(BottleneckIssue(
                            layer_name=", ".join(small_ops_sequence[:3]),
                            issue_type='high_overhead',
                            severity='info',
                            metric_value=total_time,
                            message=f"Sequence of {len(small_ops_sequence)} small ops taking {total_time:.2f}ms total",
                            suggestion="Consider fusing these operations or using torch.jit.script for optimization",
                        ))
                small_ops_sequence = []

        type_counts = defaultdict(int)
        type_times = defaultdict(float)

        for rec in self.trace.records.values():
            type_counts[rec.type] += 1
            if rec.forward_time_ms:
                type_times[rec.type] += rec.forward_time_ms

        total_layers = len(self.trace.records)
        for layer_type, count in type_counts.items():
            if count > total_layers * 0.5 and count > 10:
                avg_time = type_times[layer_type] / count if count else 0
                self.issues.append(BottleneckIssue(
                    layer_name=f"Multiple {layer_type} layers",
                    issue_type='slow_layer',
                    severity='info',
                    metric_value=type_times[layer_type],
                    message=f"{count} {layer_type} layers ({count/total_layers*100:.1f}% of model) taking {type_times[layer_type]:.2f}ms total",
                    suggestion=f"Consider architecture redesign or optimizing {layer_type} implementation",
                ))

class BottleneckReport:

    def __init__(
        self,
        trace: "Trace",
        issues: List[BottleneckIssue],
        stats: Dict[str, Any],
    ):
        self.trace = trace
        self.issues = issues
        self.stats = stats

    def get_issues_by_severity(self, severity: str) -> List[BottleneckIssue]:
        return [issue for issue in self.issues if issue.severity == severity]

    def get_issues_by_type(self, issue_type: str) -> List[BottleneckIssue]:
        return [issue for issue in self.issues if issue.issue_type == issue_type]

    def get_top_bottlenecks(self, n: int = 10) -> List[BottleneckIssue]:
        severity_order = {'critical': 0, 'warning': 1, 'info': 2}
        sorted_issues = sorted(
            self.issues,
            key=lambda x: (severity_order.get(x.severity, 3), -x.metric_value)
        )
        return sorted_issues[:n]

    def print(self, show_all: bool = False, show_suggestions: bool = True) -> None:
        print("\n" + "="*80)
        print("BOTTLENECK ANALYSIS REPORT")
        print("="*80)

        print("\nSummary Statistics:")
        print(f"  Total layers: {self.stats['num_layers']}")
        print(f"  Total time: {self.stats['total_time_ms']:.2f} ms")
        print(f"  Mean time per layer: {self.stats['mean_time_ms']:.2f} ms")
        print(f"  Slowest layer: {self.stats['max_time_ms']:.2f} ms")

        if self.stats['total_memory_bytes']:
            mb = self.stats['total_memory_bytes'] / (1024 * 1024)
            print(f"  Total memory allocated: {mb:.1f} MB")

        if self.stats['mean_grad_norm_out'] is not None:
            print(f"  Mean gradient norm (output): {self.stats['mean_grad_norm_out']:.2e}")

        critical = self.get_issues_by_severity('critical')
        warnings = self.get_issues_by_severity('warning')
        info = self.get_issues_by_severity('info')

        print(f"\nIssues Found: {len(self.issues)} total")
        print(f"  Critical: {len(critical)}")
        print(f"  Warnings: {len(warnings)}")
        print(f"  Info: {len(info)}")

        top_issues = self.get_top_bottlenecks(n=10 if show_all else 5)

        if top_issues:
            print(f"\n{'Top Bottlenecks:' if not show_all else 'All Issues:'}")
            print("-" * 80)

            for i, issue in enumerate(top_issues, 1):
                severity_symbol = "C" if issue.severity == "critical" else "W" if issue.severity == "warning" else "I"
                print(f"\n{i}. {severity_symbol} [{issue.severity.upper()}] {issue.layer_name}")
                print(f"   Type: {issue.issue_type}")
                print(f"   {issue.message}")
                if show_suggestions:
                    print(f"   * {issue.suggestion}")
        else:
            print("\nNo significant bottlenecks detected!")

        print("\n" + "="*80 + "\n")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stats": self.stats,
            "issues": [
                {
                    "layer_name": issue.layer_name,
                    "issue_type": issue.issue_type,
                    "severity": issue.severity,
                    "metric_value": issue.metric_value,
                    "message": issue.message,
                    "suggestion": issue.suggestion,
                }
                for issue in self.issues
            ],
            "summary": {
                "total_issues": len(self.issues),
                "critical": len(self.get_issues_by_severity('critical')),
                "warnings": len(self.get_issues_by_severity('warning')),
                "info": len(self.get_issues_by_severity('info')),
            },
        }

    def save_json(self, path: str) -> str:
        """Save report as JSON."""
        import json
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, default=str)
        return path

    def export_html(self, path: str) -> str:
        """Export an interactive HTML report."""
        import json

        data = self.to_dict()
        data_json = json.dumps(data)

        html = f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8" />
  <title>Bottleneck Analysis Report</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
      margin: 0;
      padding: 20px;
      background:
    }}
    .container {{ max-width: 1200px; margin: 0 auto; }}
    h1 {{ color:
    .stats {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
      gap: 16px;
      margin: 20px 0;
    }}
    .stat-card {{
      background: white;
      padding: 16px;
      border-radius: 8px;
      box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }}
    .stat-card label {{ font-size: 12px; color:
    .stat-card .value {{ font-size: 24px; font-weight: 600; color:
    .summary {{
      background: white;
      padding: 20px;
      border-radius: 8px;
      box-shadow: 0 2px 4px rgba(0,0,0,0.1);
      margin: 20px 0;
    }}
    .summary-counts {{
      display: flex;
      gap: 24px;
      margin-top: 12px;
    }}
    .summary-count {{
      display: flex;
      align-items: center;
      gap: 8px;
    }}
    .badge {{
      display: inline-block;
      padding: 4px 12px;
      border-radius: 12px;
      font-size: 12px;
      font-weight: 600;
    }}
    .badge.critical {{ background:
    .badge.warning {{ background:
    .badge.info {{ background:
    .issues {{ margin-top: 20px; }}
    .issue-card {{
      background: white;
      padding: 16px;
      border-radius: 8px;
      box-shadow: 0 2px 4px rgba(0,0,0,0.1);
      margin-bottom: 12px;
      border-left: 4px solid
    }}
    .issue-card.critical {{ border-left-color:
    .issue-card.warning {{ border-left-color:
    .issue-card.info {{ border-left-color:
    .issue-header {{
      display: flex;
      justify-content: space-between;
      align-items: start;
      margin-bottom: 8px;
    }}
    .issue-title {{
      font-weight: 600;
      font-size: 16px;
      color:
    }}
    .issue-type {{
      font-size: 11px;
      text-transform: uppercase;
      color:
      background:
      padding: 2px 8px;
      border-radius: 4px;
    }}
    .issue-message {{
      color:
      margin: 8px 0;
    }}
    .issue-suggestion {{
      background:
      padding: 12px;
      border-radius: 4px;
      border-left: 3px solid
      margin-top: 8px;
    }}
    .issue-suggestion::before {{
      content: "Suggestion: ";
      font-weight: 600;
      color:
    }}
    .controls {{
      background: white;
      padding: 16px;
      border-radius: 8px;
      box-shadow: 0 2px 4px rgba(0,0,0,0.1);
      margin: 20px 0;
      display: flex;
      gap: 12px;
      align-items: center;
    }}
    select, button {{
      padding: 8px 12px;
      border: 1px solid
      border-radius: 4px;
      background: white;
      cursor: pointer;
    }}
  </style>
</head>
<body>
  <div class="container">
    <h1>Bottleneck Analysis Report</h1>

    <div class="stats" id="statsGrid"></div>

    <div class="summary">
      <h3>Issues Summary</h3>
      <div class="summary-counts" id="summaryCounts"></div>
    </div>

    <div class="controls">
      <label>Filter by severity:
        <select id="severityFilter">
          <option value="all">All</option>
          <option value="critical">Critical</option>
          <option value="warning">Warning</option>
          <option value="info">Info</option>
        </select>
      </label>
      <label>Filter by type:
        <select id="typeFilter">
          <option value="all">All</option>
          <option value="slow_layer">Slow Layer</option>
          <option value="high_overhead">High Overhead</option>
          <option value="memory_spike">Memory Spike</option>
          <option value="gradient_anomaly">Gradient Anomaly</option>
        </select>
      </label>
      <button id="resetBtn">Reset Filters</button>
    </div>

    <div class="issues" id="issuesContainer"></div>
  </div>

  <script>
    const data = {data_json};
    let filteredIssues = [...data.issues];

    function renderStats() {{
      const grid = document.getElementById('statsGrid');
      const stats = data.stats;

      const cards = [
        {{ label: 'Total Layers', value: stats.num_layers }},
        {{ label: 'Total Time', value: `${{stats.total_time_ms.toFixed(2)}} ms` }},
        {{ label: 'Mean Time/Layer', value: `${{stats.mean_time_ms.toFixed(2)}} ms` }},
        {{ label: 'Slowest Layer', value: `${{stats.max_time_ms.toFixed(2)}} ms` }},
      ];

      if (stats.total_memory_bytes) {{
        const mb = stats.total_memory_bytes / (1024 * 1024);
        cards.push({{ label: 'Total Memory', value: `${{mb.toFixed(1)}} MB` }});
      }}

      grid.innerHTML = cards.map(c => `
        <div class="stat-card">
          <label>${{c.label}}</label>
          <div class="value">${{c.value}}</div>
        </div>
      `).join('');
    }}

    function renderSummary() {{
      const container = document.getElementById('summaryCounts');
      const summary = data.summary;

      container.innerHTML = `
        <div class="summary-count">
          <span class="badge critical">${{summary.critical}} Critical</span>
        </div>
        <div class="summary-count">
          <span class="badge warning">${{summary.warnings}} Warnings</span>
        </div>
        <div class="summary-count">
          <span class="badge info">${{summary.info}} Info</span>
        </div>
        <div class="summary-count">
          <strong>Total: ${{summary.total_issues}}</strong>
        </div>
      `;
    }}

    function renderIssues() {{
      const container = document.getElementById('issuesContainer');

      if (filteredIssues.length === 0) {{
        container.innerHTML = '<div class="summary"><p>No issues match the current filters.</p></div>';
        return;
      }}

      container.innerHTML = filteredIssues.map(issue => `
        <div class="issue-card ${{issue.severity}}">
          <div class="issue-header">
            <div class="issue-title">${{issue.layer_name}}</div>
            <div>
              <span class="badge ${{issue.severity}}">${{issue.severity}}</span>
              <span class="issue-type">${{issue.issue_type.replace('_', ' ')}}</span>
            </div>
          </div>
          <div class="issue-message">${{issue.message}}</div>
          <div class="issue-suggestion">${{issue.suggestion}}</div>
        </div>
      `).join('');
    }}

    function applyFilters() {{
      const severity = document.getElementById('severityFilter').value;
      const type = document.getElementById('typeFilter').value;

      filteredIssues = data.issues.filter(issue => {{
        if (severity !== 'all' && issue.severity !== severity) return false;
        if (type !== 'all' && issue.issue_type !== type) return false;
        return true;
      }});

      renderIssues();
    }}

    document.getElementById('severityFilter').addEventListener('change', applyFilters);
    document.getElementById('typeFilter').addEventListener('change', applyFilters);
    document.getElementById('resetBtn').addEventListener('click', () => {{
      document.getElementById('severityFilter').value = 'all';
      document.getElementById('typeFilter').value = 'all';
      applyFilters();
    }});

    // Initial render
    renderStats();
    renderSummary();
    renderIssues();
  </script>
</body>
</html>"""

        with open(path, "w", encoding="utf-8") as f:
            f.write(html)

        return path
