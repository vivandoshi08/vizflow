from __future__ import annotations

import argparse
import importlib
import inspect
from typing import Optional

import torch

from . import Trace, TraceDiff
from . import report as report_mod

def _parse_shape(s):
    parts = s.lower().split("x")
    dims = [int(p) for p in parts]
    if len(dims) < 2:
        raise ValueError("--input-shape must be like NxC or NxCxHxW")
    return torch.Size(dims)

def _make_random_input(shape):
    return torch.randn(*shape)

def _load_callable(path):
    if ":" in path:
        mod_name, attr = path.split(":", 1)
    else:
        parts = path.rsplit(".", 1)
        if len(parts) != 2:
            raise ValueError("--model must be like 'package.module:callable' or 'package.module.callable'")
        mod_name, attr = parts
    mod = importlib.import_module(mod_name)
    fn = getattr(mod, attr)
    return fn

def cmd_trace(args):
    ctor = _load_callable(args.model)
    kwargs = {}
    try:
        params = list(inspect.signature(ctor).parameters.keys())
    except:
        params = []
    if "weights" in params:
        kwargs["weights"] = None
    model = ctor(**kwargs)

    shape = _parse_shape(args.input_shape)
    x = _make_random_input(shape)

    with Trace(
        model,
        inputs=x,
        record=args.record,
        capture_attention=args.capture_attention,
        include=args.include or None,
        exclude=args.exclude or None,
        max_full_elements=args.max_full_elements,
        capture_cuda_mem=args.capture_cuda_mem,
        sync_cuda_timing=args.sync_cuda_timing,
        profile=args.profile,
    ) as t:
        y = model(x)
        try:
            if isinstance(y, torch.Tensor) and y.dim() == 2 and y.size(0) == shape[0]:
                target = y.argmax(dim=1)
                loss = y[torch.arange(y.size(0)), target].sum()
                loss.backward()
        except Exception:
            pass

    if args.report_dir:
        try:
            report_mod.export_report(
                t,
                args.report_dir,
                color_by=args.color_by,
                include_attention=True,
                include_csv=True,
                include_dot=True,
                include_json=True,
            )
            print(f"Saved report to {args.report_dir}")
        except Exception as e:
            print("Report export failed:", e)
    else:
        t.export_html(args.output, color_by=args.color_by)
        print(f"Saved {args.output}")
        if args.attention_output:
            try:
                t.export_attention_html(args.attention_output)
                print(f"Saved {args.attention_output}")
            except Exception as e:
                print("Attention export skipped:", e)
    return 0

def cmd_diff(args: argparse.Namespace) -> int:
    ctor = _load_callable(args.model)
    kwargs = {}
    try:
        params = list(inspect.signature(ctor).parameters.keys())
    except Exception:
        params = []
    if "weights" in params:
        kwargs["weights"] = None

    shape = _parse_shape(args.input_shape)
    x = _make_random_input(shape)

    model_before = ctor(**kwargs)
    with Trace(
        model_before,
        inputs=x,
        record=args.record,
        capture_attention=args.capture_attention,
        capture_cuda_mem=args.capture_cuda_mem,
        sync_cuda_timing=args.sync_cuda_timing,
    ) as t1:
        y1 = model_before(x)
        try:
            if isinstance(y1, torch.Tensor) and y1.dim() == 2:
                target = y1.argmax(dim=1)
                loss = y1[torch.arange(y1.size(0)), target].sum()
                loss.backward()
        except Exception:
            pass

    model_after = ctor(**kwargs)
    with Trace(
        model_after,
        inputs=x,
        record=args.record,
        capture_attention=args.capture_attention,
        capture_cuda_mem=args.capture_cuda_mem,
        sync_cuda_timing=args.sync_cuda_timing,
    ) as t2:
        y2 = model_after(x)
        try:
            if isinstance(y2, torch.Tensor) and y2.dim() == 2:
                target = y2.argmax(dim=1)
                loss = y2[torch.arange(y2.size(0)), target].sum()
                loss.backward()
        except Exception:
            pass

    diff = TraceDiff(t1, t2, name_before=args.name_before, name_after=args.name_after)

    if not args.quiet:
        diff.print_summary()

    if args.output:
        diff.export_html(args.output)
        print(f"Saved comparison HTML to {args.output}")

    if args.json_output:
        diff.save_json(args.json_output)
        print(f"Saved comparison JSON to {args.json_output}")

    if args.csv_output:
        diff.export_csv(args.csv_output)
        print(f"Saved comparison CSV to {args.csv_output}")

    return 0

def cmd_bottleneck(args: argparse.Namespace) -> int:
    ctor = _load_callable(args.model)
    kwargs = {}
    try:
        params = list(inspect.signature(ctor).parameters.keys())
    except Exception:
        params = []
    if "weights" in params:
        kwargs["weights"] = None

    model = ctor(**kwargs)
    shape = _parse_shape(args.input_shape)
    x = _make_random_input(shape)

    with Trace(
        model,
        inputs=x,
        record=args.record,
        capture_cuda_mem=args.capture_cuda_mem,
        sync_cuda_timing=args.sync_cuda_timing,
    ) as t:
        y = model(x)
        if not args.skip_backward:
            try:
                if isinstance(y, torch.Tensor) and y.dim() == 2 and y.size(0) == shape[0]:
                    target = y.argmax(dim=1)
                    loss = y[torch.arange(y.size(0)), target].sum()
                    loss.backward()
            except Exception:
                pass

    report = t.analyze_bottlenecks(
        slow_layer_percentile=args.slow_layer_percentile,
        high_overhead_threshold=args.high_overhead_threshold,
        memory_spike_threshold=args.memory_spike_threshold * 1024 * 1024,
        gradient_anomaly_factor=args.gradient_anomaly_factor,
    )

    if not args.quiet:
        report.print(show_all=args.show_all, show_suggestions=not args.no_suggestions)

    if args.output:
        report.export_html(args.output)
        print(f"Saved bottleneck report to {args.output}")

    if args.json_output:
        report.save_json(args.json_output)
        print(f"Saved bottleneck JSON to {args.json_output}")

    return 0

def cmd_timeline(args: argparse.Namespace) -> int:
    from vizflow import Trace, TimelineData

    model_callable = _load_callable(args.model)
    model = model_callable()
    model.eval()

    shape = _parse_shape(args.input_shape)
    x = _make_random_input(shape)

    print(f"Tracing {args.model} with input shape {shape}...")
    with Trace(
        model,
        inputs=x,
        record=args.record,
        capture_cuda_mem=args.capture_cuda_mem,
        sync_cuda_timing=args.sync_cuda_timing,
    ) as t:
        y = model(x)
        if not args.skip_backward:
            loss = y.sum()
            loss.backward()

    timeline_data = TimelineData.from_trace(t)

    if not args.quiet:
        print(f"\n{'='*60}")
        print("TIMELINE SUMMARY")
        print(f"{'='*60}")
        print(f"Total Duration:    {timeline_data.total_duration_ms:.2f} ms")
        print(f"Forward Duration:  {timeline_data.forward_duration_ms:.2f} ms")
        print(f"Backward Duration: {timeline_data.backward_duration_ms:.2f} ms")
        print(f"Layers:            {timeline_data.num_layers}")
        print(f"Devices:           {', '.join(timeline_data.devices)}")
        print(f"Events:            {len(timeline_data.events)}")

        slowest = timeline_data.get_slowest_events(n=5)
        if slowest:
            print(f"\nTop 5 Slowest Operations:")
            for i, event in enumerate(slowest, 1):
                print(f"  {i}. {event.display_name} ({event.phase}): {event.duration:.3f}ms")

    if args.output:
        t.export_timeline_html(args.output, color_by=args.color_by, title=args.title)
        print(f"\nSaved timeline HTML to {args.output}")

    if args.json_output:
        timeline_data.save_json(args.json_output)
        print(f"Saved timeline JSON to {args.json_output}")

    return 0

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="vizflow", description="vizflow CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    tp = sub.add_parser("trace", help="Trace a model and export an HTML flow report")
    tp.add_argument("--model", type=str, default="torchvision.models.resnet18", help="Callable path (e.g., torchvision.models.resnet18)")
    tp.add_argument("--input-shape", type=str, default="1x3x224x224", help="Input shape like NxCxHxW")
    tp.add_argument("--record", type=str, choices=["summary", "full"], default="summary")
    tp.add_argument("--include", nargs="*", help="Glob patterns to include (module names or class names)")
    tp.add_argument("--exclude", nargs="*", help="Glob patterns to exclude (module names or class names)")
    tp.add_argument("--max-full-elements", type=int, default=1_000_000)
    tp.add_argument("--capture-attention", action="store_true")
    tp.add_argument("--color-by", type=str, choices=["none", "time", "grad_out", "grad_params"], default="none", help="Node coloring mode for flow graph")
    tp.add_argument("--output", type=str, default="flow.html", help="HTML file for flow graph (ignored if --report-dir is set)")
    tp.add_argument("--attention-output", type=str, default=None, help="Optional attention-only HTML export (ignored if --report-dir is set)")
    tp.add_argument("--report-dir", type=str, default=None, help="If set, export a full report directory (flow.html, trace.json, trace.csv, graph.dot, optionally attn.html)")
    tp.add_argument("--capture-cuda-mem", action="store_true", help="Track CUDA memory deltas per node")
    tp.add_argument("--sync-cuda-timing", action="store_true", help="Synchronize CUDA around timing for more accurate forward times")
    tp.add_argument("--profile", action="store_true", help="Enable torch.profiler and include top ops in export")
    tp.set_defaults(func=cmd_trace)

    dp = sub.add_parser("diff", help="Compare two model traces")
    dp.add_argument("--model", type=str, required=True, help="Callable path (e.g., torchvision.models.resnet18)")
    dp.add_argument("--input-shape", type=str, default="1x3x224x224", help="Input shape like NxCxHxW")
    dp.add_argument("--record", type=str, choices=["summary", "full"], default="summary")
    dp.add_argument("--capture-attention", action="store_true")
    dp.add_argument("--capture-cuda-mem", action="store_true", help="Track CUDA memory deltas per node")
    dp.add_argument("--sync-cuda-timing", action="store_true", help="Synchronize CUDA for accurate timing")
    dp.add_argument("--name-before", type=str, default="before", help="Label for first trace")
    dp.add_argument("--name-after", type=str, default="after", help="Label for second trace")
    dp.add_argument("--output", type=str, default=None, help="HTML output path for comparison report")
    dp.add_argument("--json-output", type=str, default=None, help="JSON output path")
    dp.add_argument("--csv-output", type=str, default=None, help="CSV output path")
    dp.add_argument("--quiet", action="store_true", help="Suppress console summary")
    dp.set_defaults(func=cmd_diff)

    bp = sub.add_parser("bottleneck", help="Analyze model for performance bottlenecks")
    bp.add_argument("--model", type=str, required=True, help="Callable path (e.g., torchvision.models.resnet18)")
    bp.add_argument("--input-shape", type=str, default="1x3x224x224", help="Input shape like NxCxHxW")
    bp.add_argument("--record", type=str, choices=["summary", "full"], default="summary")
    bp.add_argument("--capture-cuda-mem", action="store_true", help="Track CUDA memory deltas per node")
    bp.add_argument("--sync-cuda-timing", action="store_true", help="Synchronize CUDA for accurate timing")
    bp.add_argument("--slow-layer-percentile", type=float, default=90.0, help="Percentile for slow layer detection (default: 90)")
    bp.add_argument("--high-overhead-threshold", type=float, default=0.1, help="Threshold (ms) for high-overhead ops (default: 0.1)")
    bp.add_argument("--memory-spike-threshold", type=float, default=100.0, help="Memory spike threshold in MB (default: 100)")
    bp.add_argument("--gradient-anomaly-factor", type=float, default=10.0, help="Factor for gradient anomaly detection (default: 10)")
    bp.add_argument("--skip-backward", action="store_true", help="Skip backward pass (no gradient analysis)")
    bp.add_argument("--output", type=str, default=None, help="HTML output path for bottleneck report")
    bp.add_argument("--json-output", type=str, default=None, help="JSON output path")
    bp.add_argument("--quiet", action="store_true", help="Suppress console output")
    bp.add_argument("--show-all", action="store_true", help="Show all issues, not just top bottlenecks")
    bp.add_argument("--no-suggestions", action="store_true", help="Hide optimization suggestions")
    bp.set_defaults(func=cmd_bottleneck)

    tlp = sub.add_parser("timeline", help="Generate execution timeline visualization")
    tlp.add_argument("--model", type=str, required=True, help="Callable path (e.g., torchvision.models.resnet18)")
    tlp.add_argument("--input-shape", type=str, default="1x3x224x224", help="Input shape like NxCxHxW")
    tlp.add_argument("--record", type=str, choices=["summary", "full"], default="summary")
    tlp.add_argument("--capture-cuda-mem", action="store_true", help="Track CUDA memory deltas per node")
    tlp.add_argument("--sync-cuda-timing", action="store_true", help="Synchronize CUDA for accurate timing")
    tlp.add_argument("--skip-backward", action="store_true", help="Skip backward pass")
    tlp.add_argument("--color-by", type=str, choices=["phase", "duration", "device"], default="phase", help="Timeline coloring scheme")
    tlp.add_argument("--title", type=str, default="Model Execution Timeline", help="Chart title")
    tlp.add_argument("--output", type=str, default=None, help="HTML output path for timeline")
    tlp.add_argument("--json-output", type=str, default=None, help="JSON output path for timeline data")
    tlp.add_argument("--quiet", action="store_true", help="Suppress console output")
    tlp.set_defaults(func=cmd_timeline)

    return p

def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)

if __name__ == "__main__":
    raise SystemExit(main())
