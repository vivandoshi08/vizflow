from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

from .trace import Trace

@dataclass
class LayerDiff:
    name: str
    status: str

    type_before: Optional[str] = None
    type_after: Optional[str] = None
    type_changed: bool = False

    forward_time_ms_before: Optional[float] = None
    forward_time_ms_after: Optional[float] = None
    forward_time_delta: Optional[float] = None
    forward_time_pct_change: Optional[float] = None

    grad_norm_out_before: Optional[float] = None
    grad_norm_out_after: Optional[float] = None
    grad_norm_out_delta: Optional[float] = None
    grad_norm_out_pct_change: Optional[float] = None

    grad_norm_params_before: Optional[float] = None
    grad_norm_params_after: Optional[float] = None
    grad_norm_params_delta: Optional[float] = None
    grad_norm_params_pct_change: Optional[float] = None

    num_params_before: Optional[int] = None
    num_params_after: Optional[int] = None
    num_params_delta: Optional[int] = None

    trainable_params_before: Optional[int] = None
    trainable_params_after: Optional[int] = None
    trainable_params_delta: Optional[int] = None

    cuda_mem_delta_before: Optional[int] = None
    cuda_mem_delta_after: Optional[int] = None
    cuda_mem_delta_diff: Optional[int] = None

    input_shape_before: Optional[Tuple] = None
    input_shape_after: Optional[Tuple] = None
    input_shape_changed: bool = False

    output_shape_before: Optional[Tuple] = None
    output_shape_after: Optional[Tuple] = None
    output_shape_changed: bool = False

class TraceDiff:

    def __init__(
        self,
        trace_before,
        trace_after,
        name_before="before",
        name_after="after",
        rtol=0.01,
        atol=1e-6,
    ):
        self.trace_before = trace_before
        self.trace_after = trace_after
        self.name_before = name_before
        self.name_after = name_after
        self.rtol = rtol
        self.atol = atol

        self.layer_diffs = {}
        self.common_layers = set()
        self.added_layers = set()
        self.removed_layers = set()

        self._compute_diffs()

    def _compute_diffs(self):
        names_before = set(self.trace_before.records.keys())
        names_after = set(self.trace_after.records.keys())

        self.common_layers = names_before & names_after
        self.added_layers = names_after - names_before
        self.removed_layers = names_before - names_after

        for name in self.common_layers:
            rec_before = self.trace_before.records[name]
            rec_after = self.trace_after.records[name]

            diff = LayerDiff(name=name, status='common')

            diff.type_before = rec_before.type
            diff.type_after = rec_after.type
            diff.type_changed = (rec_before.type != rec_after.type)

            diff.forward_time_ms_before = rec_before.forward_time_ms
            diff.forward_time_ms_after = rec_after.forward_time_ms
            if rec_before.forward_time_ms is not None and rec_after.forward_time_ms is not None:
                diff.forward_time_delta = rec_after.forward_time_ms - rec_before.forward_time_ms
                if rec_before.forward_time_ms != 0:
                    diff.forward_time_pct_change = (diff.forward_time_delta / rec_before.forward_time_ms) * 100.0

            diff.grad_norm_out_before = rec_before.grad_norm_out
            diff.grad_norm_out_after = rec_after.grad_norm_out
            if rec_before.grad_norm_out is not None and rec_after.grad_norm_out is not None:
                diff.grad_norm_out_delta = rec_after.grad_norm_out - rec_before.grad_norm_out
                if rec_before.grad_norm_out != 0:
                    diff.grad_norm_out_pct_change = (diff.grad_norm_out_delta / rec_before.grad_norm_out) * 100.0

            diff.grad_norm_params_before = rec_before.grad_norm_params
            diff.grad_norm_params_after = rec_after.grad_norm_params
            if rec_before.grad_norm_params is not None and rec_after.grad_norm_params is not None:
                diff.grad_norm_params_delta = rec_after.grad_norm_params - rec_before.grad_norm_params
                if rec_before.grad_norm_params != 0:
                    diff.grad_norm_params_pct_change = (diff.grad_norm_params_delta / rec_before.grad_norm_params) * 100.0

            diff.num_params_before = rec_before.num_params
            diff.num_params_after = rec_after.num_params
            if rec_before.num_params is not None and rec_after.num_params is not None:
                diff.num_params_delta = rec_after.num_params - rec_before.num_params

            diff.trainable_params_before = rec_before.trainable_params
            diff.trainable_params_after = rec_after.trainable_params
            if rec_before.trainable_params is not None and rec_after.trainable_params is not None:
                diff.trainable_params_delta = rec_after.trainable_params - rec_before.trainable_params

            diff.cuda_mem_delta_before = rec_before.cuda_mem_delta_bytes
            diff.cuda_mem_delta_after = rec_after.cuda_mem_delta_bytes
            if rec_before.cuda_mem_delta_bytes is not None and rec_after.cuda_mem_delta_bytes is not None:
                diff.cuda_mem_delta_diff = rec_after.cuda_mem_delta_bytes - rec_before.cuda_mem_delta_bytes

            if rec_before.input and rec_after.input:
                diff.input_shape_before = rec_before.input.get('shape')
                diff.input_shape_after = rec_after.input.get('shape')
                diff.input_shape_changed = (diff.input_shape_before != diff.input_shape_after)

            if rec_before.output and rec_after.output:
                diff.output_shape_before = rec_before.output.get('shape')
                diff.output_shape_after = rec_after.output.get('shape')
                diff.output_shape_changed = (diff.output_shape_before != diff.output_shape_after)

            if (diff.type_changed or
                diff.input_shape_changed or
                diff.output_shape_changed or
                (diff.num_params_delta and diff.num_params_delta != 0)):
                diff.status = 'modified'

            self.layer_diffs[name] = diff

        for name in self.added_layers:
            rec = self.trace_after.records[name]
            diff = LayerDiff(
                name=name,
                status='added',
                type_after=rec.type,
                forward_time_ms_after=rec.forward_time_ms,
                num_params_after=rec.num_params,
                trainable_params_after=rec.trainable_params,
            )
            if rec.input:
                diff.input_shape_after = rec.input.get('shape')
            if rec.output:
                diff.output_shape_after = rec.output.get('shape')
            self.layer_diffs[name] = diff

        for name in self.removed_layers:
            rec = self.trace_before.records[name]
            diff = LayerDiff(
                name=name,
                status='removed',
                type_before=rec.type,
                forward_time_ms_before=rec.forward_time_ms,
                num_params_before=rec.num_params,
                trainable_params_before=rec.trainable_params,
            )
            if rec.input:
                diff.input_shape_before = rec.input.get('shape')
            if rec.output:
                diff.output_shape_before = rec.output.get('shape')
            self.layer_diffs[name] = diff

    def summary(self) -> Dict[str, Any]:
        time_before = sum(
            float(r.forward_time_ms) for r in self.trace_before.records.values()
            if isinstance(r.forward_time_ms, (int, float))
        )
        time_after = sum(
            float(r.forward_time_ms) for r in self.trace_after.records.values()
            if isinstance(r.forward_time_ms, (int, float))
        )
        time_delta = time_after - time_before
        time_pct = (time_delta / time_before * 100.0) if time_before else None

        params_before = sum(int(r.num_params or 0) for r in self.trace_before.records.values())
        params_after = sum(int(r.num_params or 0) for r in self.trace_after.records.values())
        params_delta = params_after - params_before

        trainable_before = sum(int(r.trainable_params or 0) for r in self.trace_before.records.values())
        trainable_after = sum(int(r.trainable_params or 0) for r in self.trace_after.records.values())
        trainable_delta = trainable_after - trainable_before

        mem_before = sum(
            int(r.cuda_mem_delta_bytes) for r in self.trace_before.records.values()
            if r.cuda_mem_delta_bytes is not None
        )
        mem_after = sum(
            int(r.cuda_mem_delta_bytes) for r in self.trace_after.records.values()
            if r.cuda_mem_delta_bytes is not None
        )
        mem_delta = mem_after - mem_before if (mem_before or mem_after) else None

        return {
            "name_before": self.name_before,
            "name_after": self.name_after,
            "num_common_layers": len(self.common_layers),
            "num_added_layers": len(self.added_layers),
            "num_removed_layers": len(self.removed_layers),
            "num_modified_layers": sum(1 for d in self.layer_diffs.values() if d.status == 'modified'),
            "total_forward_time_ms_before": time_before,
            "total_forward_time_ms_after": time_after,
            "total_forward_time_delta_ms": time_delta,
            "total_forward_time_pct_change": time_pct,
            "total_params_before": params_before,
            "total_params_after": params_after,
            "total_params_delta": params_delta,
            "trainable_params_before": trainable_before,
            "trainable_params_after": trainable_after,
            "trainable_params_delta": trainable_delta,
            "cuda_mem_delta_bytes": mem_delta,
        }

    def get_significant_diffs(
        self,
        metric: str = "forward_time_pct_change",
        threshold: Optional[float] = None,
        top_k: Optional[int] = None,
    ) -> List[LayerDiff]:
        if threshold is None:
            threshold = self.rtol * 100.0

        candidates = []
        for diff in self.layer_diffs.values():
            if diff.status not in ('common', 'modified'):
                continue
            val = getattr(diff, metric, None)
            if val is not None and abs(val) >= threshold:
                candidates.append(diff)

        candidates.sort(key=lambda d: abs(getattr(d, metric, 0.0) or 0.0), reverse=True)

        if top_k is not None:
            candidates = candidates[:top_k]

        return candidates

    def get_bottlenecks(self, top_k: int = 10, mode: str = "after") -> List[Tuple[str, float]]:
        if mode == "before":
            items = [
                (name, float(rec.forward_time_ms))
                for name, rec in self.trace_before.records.items()
                if isinstance(rec.forward_time_ms, (int, float))
            ]
        elif mode == "after":
            items = [
                (name, float(rec.forward_time_ms))
                for name, rec in self.trace_after.records.items()
                if isinstance(rec.forward_time_ms, (int, float))
            ]
        else:
            items = []
            for name in self.common_layers:
                rec_b = self.trace_before.records.get(name)
                rec_a = self.trace_after.records.get(name)
                if rec_b and rec_b.forward_time_ms:
                    items.append((f"{name} ({self.name_before})", float(rec_b.forward_time_ms)))
                if rec_a and rec_a.forward_time_ms:
                    items.append((f"{name} ({self.name_after})", float(rec_a.forward_time_ms)))

        items.sort(key=lambda x: x[1], reverse=True)
        return items[:top_k]

    def to_dict(self) -> Dict[str, Any]:
        layer_diffs_list = []
        for name, diff in self.layer_diffs.items():
            layer_diffs_list.append({
                "name": diff.name,
                "status": diff.status,
                "type_before": diff.type_before,
                "type_after": diff.type_after,
                "type_changed": diff.type_changed,
                "forward_time_ms_before": diff.forward_time_ms_before,
                "forward_time_ms_after": diff.forward_time_ms_after,
                "forward_time_delta": diff.forward_time_delta,
                "forward_time_pct_change": diff.forward_time_pct_change,
                "grad_norm_out_before": diff.grad_norm_out_before,
                "grad_norm_out_after": diff.grad_norm_out_after,
                "grad_norm_out_delta": diff.grad_norm_out_delta,
                "grad_norm_out_pct_change": diff.grad_norm_out_pct_change,
                "grad_norm_params_before": diff.grad_norm_params_before,
                "grad_norm_params_after": diff.grad_norm_params_after,
                "grad_norm_params_delta": diff.grad_norm_params_delta,
                "grad_norm_params_pct_change": diff.grad_norm_params_pct_change,
                "num_params_before": diff.num_params_before,
                "num_params_after": diff.num_params_after,
                "num_params_delta": diff.num_params_delta,
                "trainable_params_before": diff.trainable_params_before,
                "trainable_params_after": diff.trainable_params_after,
                "trainable_params_delta": diff.trainable_params_delta,
                "cuda_mem_delta_before": diff.cuda_mem_delta_before,
                "cuda_mem_delta_after": diff.cuda_mem_delta_after,
                "cuda_mem_delta_diff": diff.cuda_mem_delta_diff,
                "input_shape_before": diff.input_shape_before,
                "input_shape_after": diff.input_shape_after,
                "input_shape_changed": diff.input_shape_changed,
                "output_shape_before": diff.output_shape_before,
                "output_shape_after": diff.output_shape_after,
                "output_shape_changed": diff.output_shape_changed,
            })

        return {
            "summary": self.summary(),
            "layer_diffs": layer_diffs_list,
            "schema_version": "1.0",
        }

    def export_csv(self, path: str) -> str:
        import csv

        fields = [
            "name", "status", "type_before", "type_after",
            "forward_time_ms_before", "forward_time_ms_after", "forward_time_delta", "forward_time_pct_change",
            "num_params_before", "num_params_after", "num_params_delta",
            "grad_norm_out_pct_change", "grad_norm_params_pct_change",
            "cuda_mem_delta_diff",
        ]

        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for diff in self.layer_diffs.values():
                row = {k: getattr(diff, k, None) for k in fields}
                writer.writerow(row)

        return path

    def save_json(self, path: str) -> str:
        import json
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, default=str)
        return path

    def export_html(self, path: str) -> str:
        from . import viz as viz_mod
        viz_mod.export_comparison_html(self, path)
        return path

    def print_summary(self) -> None:
        s = self.summary()
        print(f"\n{'='*60}")
        print(f"Trace Comparison: {s['name_before']} → {s['name_after']}")
        print(f"{'='*60}")
        print(f"\nLayer Changes:")
        print(f"  Common layers:   {s['num_common_layers']}")
        print(f"  Added layers:    {s['num_added_layers']}")
        print(f"  Removed layers:  {s['num_removed_layers']}")
        print(f"  Modified layers: {s['num_modified_layers']}")

        print(f"\nTiming:")
        print(f"  Before: {s['total_forward_time_ms_before']:.2f} ms")
        print(f"  After:  {s['total_forward_time_ms_after']:.2f} ms")
        print(f"  Delta:  {s['total_forward_time_delta_ms']:+.2f} ms", end="")
        if s['total_forward_time_pct_change'] is not None:
            print(f" ({s['total_forward_time_pct_change']:+.1f}%)")
        else:
            print()

        print(f"\nParameters:")
        print(f"  Before: {s['total_params_before']:,} ({s['trainable_params_before']:,} trainable)")
        print(f"  After:  {s['total_params_after']:,} ({s['trainable_params_after']:,} trainable)")
        print(f"  Delta:  {s['total_params_delta']:+,} ({s['trainable_params_delta']:+,} trainable)")

        if s['cuda_mem_delta_bytes'] is not None:
            mb = s['cuda_mem_delta_bytes'] / (1024 * 1024)
            print(f"\nMemory:")
            print(f"  Delta: {mb:+.2f} MB")

        sig = self.get_significant_diffs("forward_time_pct_change", threshold=5.0, top_k=5)
        if sig:
            print(f"\nTop Timing Changes (>5%):")
            for d in sig:
                pct = d.forward_time_pct_change or 0.0
                delta = d.forward_time_delta or 0.0
                print(f"  {d.name}: {delta:+.2f} ms ({pct:+.1f}%)")

        print(f"{'='*60}\n")
