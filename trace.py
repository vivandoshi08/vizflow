from __future__ import annotations

import contextlib
import csv
import json
import time
from dataclasses import dataclass, field
from datetime import datetime
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple, Set

import fnmatch

import torch
import torch.nn as nn

from .summary import object_summary, tensor_summary
from .utils import try_import, find_inplace_ops

_DTYPE_SIZE = {
    "torch.float64": 8,
    "torch.float32": 4,
    "torch.float16": 2,
    "torch.bfloat16": 2,
    "torch.int64": 8,
    "torch.int32": 4,
    "torch.int16": 2,
    "torch.int8": 1,
    "torch.uint8": 1,
    "torch.bool": 1,
}

def _dtype_nbytes(dtype_str):
    if not dtype_str:
        return None
    return _DTYPE_SIZE.get(dtype_str)

def _is_leaf(m):
    return len(list(m.children())) == 0

_MAX_STORED_ELEMENTS = 2_000_000

@dataclass
class NodeRecord:
    name: str
    type: str
    input: Optional[Dict[str, Any]] = None
    output: Optional[Dict[str, Any]] = None
    input_full: Optional[torch.Tensor] = None
    output_full: Optional[torch.Tensor] = None
    forward_time_ms: Optional[float] = None
    grad_ready_time_ms: Optional[float] = None
    grad_norm_out: Optional[float] = None
    grad_norm_params: Optional[float] = None
    attention: Optional[Any] = None
    num_params: Optional[int] = None
    trainable_params: Optional[int] = None
    cuda_mem_delta_bytes: Optional[int] = None
    cuda_mem_end_bytes: Optional[int] = None

class Trace:

    def __init__(
        self,
        model,
        inputs,
        record="summary",
        record_filter=None,
        capture_attention=False,
        include=None,
        exclude=None,
        max_full_elements=None,
        capture_cuda_mem=False,
        sync_cuda_timing=False,
        profile=False,
        profile_kwargs=None,
        auto_enable_hf_attn=True,
        on_visit=None,
        seed=None,
        deterministic=False,
    ):
        self.model = model
        self.inputs = inputs
        self.record = record
        self._base_record_filter = record_filter or (lambda name, m: _is_leaf(m))
        self.capture_attention = capture_attention
        self.include = include or []
        self.exclude = exclude or []
        self._max_full_elements = max_full_elements or _MAX_STORED_ELEMENTS
        self.capture_cuda_mem = bool(capture_cuda_mem)
        self.sync_cuda_timing = bool(sync_cuda_timing)
        self._profile_enabled = bool(profile)
        self._profile_kwargs = dict(profile_kwargs or {})
        self.auto_enable_hf_attn = bool(auto_enable_hf_attn)
        self._hf_prev_output_attentions = None
        self.on_visit = on_visit
        self.seed = seed
        self.deterministic = bool(deterministic)

        def _combined_filter(name, m):
            try:
                if self._base_record_filter(name, m):
                    ok = True
                else:
                    ok = False
                if self.include:
                    ok = ok or any(fnmatch.fnmatch(name, pat) or fnmatch.fnmatch(m.__class__.__name__, pat) for pat in self.include)
                if self.exclude and (any(fnmatch.fnmatch(name, pat) or fnmatch.fnmatch(m.__class__.__name__, pat) for pat in self.exclude)):
                    ok = False
                if ok:
                    return True
                if self.capture_attention:
                    nlow = name.lower()
                    cls = m.__class__.__name__.lower()
                    if ("attn" in nlow) or ("attention" in nlow) or ("attention" in cls) or ("multiheadattention" in cls):
                        return True
            except Exception:
                pass
            return False

        self.record_filter = _combined_filter

        self._hook_handles: List[Any] = []
        self._tensor_hook_handles: List[Any] = []
        self._forward_start: Dict[str, float] = {}
        self._call_stack: List[str] = []
        self._cuda_before: Dict[str, int] = {}
        self._backward_start: Optional[float] = None

        self.records: Dict[str, NodeRecord] = {}
        self.visit_order: List[str] = []
        self.edges: List[Tuple[str, str]] = []
        self._edge_set: Set[Tuple[str, str]] = set()
        self.edges_meta: List[Dict[str, Any]] = []
        self._last_visited: Optional[str] = None

        self._name_to_module: Dict[str, nn.Module] = {n: m for n, m in model.named_modules()}
        self._prof = None
        self.profile_top_ops: List[Dict[str, Any]] = []

        try:
            from importlib.metadata import version as _pkg_version
            _vf_version = _pkg_version("vizflow")
        except Exception:
            _vf_version = "unknown"
        try:
            torch_version = torch.__version__
        except Exception:
            torch_version = "unknown"
        devices = set()
        try:
            for p in self.model.parameters():
                devices.add(str(p.device))
        except Exception:
            pass
        self.meta: Dict[str, Any] = {
            "vizflow_version": _vf_version,
            "torch_version": torch_version,
            "python_version": sys.version.split()[0],
            "model_class": self.model.__class__.__name__,
            "devices": sorted(list(devices)) if devices else None,
            "created_at": datetime.utcnow().isoformat() + "Z",
            "options": {
                "record": self.record,
                "capture_attention": self.capture_attention,
                "include": list(self.include) if self.include else None,
                "exclude": list(self.exclude) if self.exclude else None,
                "max_full_elements": self._max_full_elements,
                "capture_cuda_mem": self.capture_cuda_mem,
                "sync_cuda_timing": self.sync_cuda_timing,
                "profile": self._profile_enabled,
                "auto_enable_hf_attn": self.auto_enable_hf_attn,
                "seed": self.seed,
                "deterministic": self.deterministic,
            },
            "inplace_ops": find_inplace_ops(self.model),
        }

    def __enter__(self) -> "Trace":
        self._attach_hooks()
        if self._profile_enabled:
            try:
                from torch.profiler import profile, ProfilerActivity
                activities = [ProfilerActivity.CPU]
                kwargs = {
                    "activities": activities,
                    "record_shapes": True,
                }
                kwargs.update(self._profile_kwargs)
                self._prof = profile(**kwargs)
                self._prof.__enter__()
            except Exception:
                self._prof = None
        if self.capture_attention and self.auto_enable_hf_attn and hasattr(self.model, "config"):
            with contextlib.suppress(Exception):
                if hasattr(self.model.config, "output_attentions"):
                    self._hf_prev_output_attentions = bool(self.model.config.output_attentions)
                    self.model.config.output_attentions = True
        if self.seed is not None:
            try:
                import random as _r
                _r.seed(self.seed)
            except Exception:
                pass
            with contextlib.suppress(Exception):
                torch.manual_seed(self.seed)
            np = try_import("numpy")
            if np is not None:
                with contextlib.suppress(Exception):
                    np.random.seed(self.seed)
        if self.deterministic:
            with contextlib.suppress(Exception):
                torch.use_deterministic_algorithms(True)
            with contextlib.suppress(Exception):
                import torch.backends.cudnn as cudnn
                cudnn.benchmark = False
        if torch.cuda.is_available():
            with contextlib.suppress(Exception):
                torch.cuda.reset_peak_memory_stats()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._detach_hooks()
        if self._prof is not None:
            try:
                self._prof.__exit__(exc_type, exc, tb)
                self._collect_profiler_summary()
            except Exception:
                pass
            finally:
                self._prof = None
        if self._hf_prev_output_attentions is not None and hasattr(self.model, "config"):
            with contextlib.suppress(Exception):
                self.model.config.output_attentions = self._hf_prev_output_attentions
            self._hf_prev_output_attentions = None
        if torch.cuda.is_available():
            try:
                self.meta["cuda_peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
                self.meta["cuda_peak_reserved_bytes"] = int(torch.cuda.max_memory_reserved())
            except Exception:
                pass

    def layer(self, name: str) -> "LayerHandle":
        from .layer_handle import LayerHandle

        if name not in self._name_to_module:
            candidates = [n for n in self._name_to_module.keys() if name in n]
            hint = f". Did you mean one of: {candidates[:5]}" if candidates else ""
            raise KeyError(f"No layer named '{name}'{hint}")
        return LayerHandle(self, name)

    def flow(self, color_by: Optional[str] = None) -> Any:
        from . import viz as viz_mod

        return viz_mod.render(self, color_by=color_by)

    def export_html(self, path: str, color_by: Optional[str] = None) -> str:
        from . import viz as viz_mod

        viz_mod.export_html(self, path, color_by=color_by)
        return path

    def export_dot(self, path: str) -> str:
        lines = ["digraph vizflow {", "  rankdir=LR;", "  node [shape=box];"]
        for name in self.records.keys():
            label = name.split(".")[-1]
            safe = name.replace('"', '\"')
            lines.append(f"  \"{safe}\" [label=\"{label}\"]; ")
        edges_meta = getattr(self, "edges_meta", None)
        if isinstance(edges_meta, list) and edges_meta:
            for em in edges_meta:
                u = em.get("u"); v = em.get("v"); et = em.get("type", "seq")
                if u in self.records and v in self.records:
                    style = " [style=dashed,color=gray]" if et == "parent" else ""
                    lines.append(f"  \"{u}\" -> \"{v}\"{style};")
        else:
            for (u, v) in self.edges:
                if u in self.records and v in self.records:
                    lines.append(f"  \"{u}\" -> \"{v}\";")
        lines.append("}")
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        return path

    def _prepare_forward_and_inputs(
        self,
        forward_fn: Optional[Callable[..., torch.Tensor]],
        inputs: Any,
    ) -> Tuple[Callable[..., torch.Tensor], Any]:
        if forward_fn is None and isinstance(inputs, dict):
            keys = list(inputs.keys())

            def _fw(*args):
                kwargs = {k: v for k, v in zip(keys, args)}
                out = self.model(**kwargs)
                if isinstance(out, torch.Tensor):
                    return out
                if hasattr(out, "logits"):
                    return out.logits
                if isinstance(out, (list, tuple)) and len(out) > 0 and isinstance(out[0], torch.Tensor):
                    return out[0]
                raise RuntimeError("Forward output is not a Tensor; provide forward_fn")

            forward_fn = _fw
            inputs = tuple(inputs[k] for k in keys)
        return (forward_fn or self.model, inputs)

    def export_attention_html(self, path: str, max_tokens: int = 128) -> str:
        from . import viz as viz_mod

        viz_mod.export_attention_html(self, path, max_tokens=max_tokens)
        return path

    def timeline(self, color_by: str = "phase", title: str = "Model Execution Timeline") -> Any:
        from .timeline import TimelineData, render_timeline

        timeline_data = TimelineData.from_trace(self)
        return render_timeline(timeline_data, color_by=color_by, title=title)

    def export_timeline_html(
        self,
        path: str,
        color_by: str = "phase",
        title: str = "Model Execution Timeline",
    ) -> str:
        from .timeline import TimelineData, export_timeline_html

        timeline_data = TimelineData.from_trace(self)
        export_timeline_html(timeline_data, path, color_by=color_by, title=title)
        return path

    def get_timeline_data(self) -> "TimelineData":
        from .timeline import TimelineData

        return TimelineData.from_trace(self)

    def run(
        self,
        inputs: Optional[Any] = None,
        backward: bool = False,
        target: Optional[int] = None,
        loss_fn: Optional[Callable[[Any], torch.Tensor]] = None,
    ) -> Any:
        x = inputs if inputs is not None else self.inputs
        if isinstance(x, dict):
            y = self.model(**x)
        else:
            y = self.model(x)
        if backward:
            loss: Optional[torch.Tensor] = None
            if loss_fn is not None:
                loss = loss_fn(y)
            elif isinstance(y, torch.Tensor):
                if target is not None and y.dim() >= 2 and y.size(0) >= 1:
                    loss = y[:, int(target)].sum()
                else:
                    try:
                        loss = y.sum()
                    except Exception:
                        loss = None
            if isinstance(loss, torch.Tensor):
                self._backward_start = time.perf_counter()
                loss.backward()
        return y

    def integrated_gradients(
        self,
        inputs: Any,
        target: Optional[int] = None,
        baselines: Optional[Any] = None,
        n_steps: int = 50,
        forward_fn: Optional[Callable[..., torch.Tensor]] = None,
        additional_forward_args: Optional[Any] = None,
    ):
        cap = try_import("captum")
        if cap is None:
            raise RuntimeError("Integrated Gradients requires Captum. Install via: pip install \"vizflow[captum]\"")
        from captum.attr import IntegratedGradients

        self.model.eval()
        forward_fn, inputs = self._prepare_forward_and_inputs(forward_fn, inputs)
        ig = IntegratedGradients(forward_fn)
        attributions = ig.attribute(
            inputs=inputs,
            baselines=baselines,
            target=target,
            n_steps=n_steps,
            additional_forward_args=additional_forward_args,
        )
        return attributions

    def gradient_shap(
        self,
        inputs: Any,
        target: Optional[int] = None,
        baselines: Optional[Any] = None,
        n_samples: int = 50,
        forward_fn: Optional[Callable[..., torch.Tensor]] = None,
        additional_forward_args: Optional[Any] = None,
    ):
        cap = try_import("captum")
        if cap is None:
            raise RuntimeError("GradientShap requires Captum. Install via: pip install \"vizflow[captum]\"")
        from captum.attr import GradientShap

        self.model.eval()
        forward_fn, inputs = self._prepare_forward_and_inputs(forward_fn, inputs)
        gs = GradientShap(forward_fn)
        attributions = gs.attribute(
            inputs=inputs,
            baselines=baselines,
            target=target,
            n_samples=n_samples,
            additional_forward_args=additional_forward_args,
        )
        return attributions

    def saliency(
        self,
        inputs: Any,
        target: Optional[int] = None,
        abs: bool = True,
        forward_fn: Optional[Callable[..., torch.Tensor]] = None,
        additional_forward_args: Optional[Any] = None,
    ):
        cap = try_import("captum")
        if cap is None:
            raise RuntimeError("Saliency requires Captum. Install via: pip install \"vizflow[captum]\"")
        from captum.attr import Saliency

        self.model.eval()
        forward_fn, inputs = self._prepare_forward_and_inputs(forward_fn, inputs)
        sal = Saliency(forward_fn)
        return sal.attribute(inputs, target=target, additional_forward_args=additional_forward_args, abs=abs)

    def deep_lift(
        self,
        inputs: Any,
        target: Optional[int] = None,
        baselines: Optional[Any] = None,
        forward_fn: Optional[Callable[..., torch.Tensor]] = None,
        additional_forward_args: Optional[Any] = None,
    ):
        cap = try_import("captum")
        if cap is None:
            raise RuntimeError("DeepLift requires Captum. Install via: pip install \"vizflow[captum]\"")
        from captum.attr import DeepLift

        self.model.eval()
        forward_fn, inputs = self._prepare_forward_and_inputs(forward_fn, inputs)
        dl = DeepLift(forward_fn)
        return dl.attribute(inputs, baselines=baselines, target=target, additional_forward_args=additional_forward_args)

    def input_x_gradient(
        self,
        inputs: Any,
        target: Optional[int] = None,
        forward_fn: Optional[Callable[..., torch.Tensor]] = None,
        additional_forward_args: Optional[Any] = None,
    ):
        cap = try_import("captum")
        if cap is None:
            raise RuntimeError("InputXGradient requires Captum. Install via: pip install \"vizflow[captum]\"")
        from captum.attr import InputXGradient

        self.model.eval()
        forward_fn, inputs = self._prepare_forward_and_inputs(forward_fn, inputs)
        ixg = InputXGradient(forward_fn)
        return ixg.attribute(inputs, target=target, additional_forward_args=additional_forward_args)

    def guided_backprop(
        self,
        inputs: Any,
        target: Optional[int] = None,
        forward_fn: Optional[Callable[..., torch.Tensor]] = None,
        additional_forward_args: Optional[Any] = None,
    ):
        cap = try_import("captum")
        if cap is None:
            raise RuntimeError("GuidedBackprop requires Captum. Install via: pip install \"vizflow[captum]\"")
        from captum.attr import GuidedBackprop

        self.model.eval()
        forward_fn, inputs = self._prepare_forward_and_inputs(forward_fn, inputs)
        gbp = GuidedBackprop(forward_fn)
        return gbp.attribute(inputs, target=target, additional_forward_args=additional_forward_args)

    def occlusion(
        self,
        inputs: Any,
        target: Optional[int] = None,
        sliding_window_shapes: Optional[Any] = None,
        strides: Optional[Any] = None,
        baselines: Optional[Any] = None,
        forward_fn: Optional[Callable[..., torch.Tensor]] = None,
        additional_forward_args: Optional[Any] = None,
    ):
        cap = try_import("captum")
        if cap is None:
            raise RuntimeError("Occlusion requires Captum. Install via: pip install \"vizflow[captum]\"")
        from captum.attr import Occlusion

        self.model.eval()
        forward_fn, inputs = self._prepare_forward_and_inputs(forward_fn, inputs)
        occ = Occlusion(forward_fn)
        return occ.attribute(
            inputs,
            target=target,
            sliding_window_shapes=sliding_window_shapes,
            strides=strides,
            baselines=baselines,
            additional_forward_args=additional_forward_args,
        )

    def summary(self) -> Dict[str, Any]:
        total_params = sum(int(r.num_params or 0) for r in self.records.values())
        trainable_params = sum(int(r.trainable_params or 0) for r in self.records.values())
        times = [float(r.forward_time_ms) for r in self.records.values() if isinstance(r.forward_time_ms, (int, float))]
        total_time = float(sum(times)) if times else 0.0
        avg_time = float(total_time / len(times)) if times else 0.0
        return {
            "num_nodes": len(self.records),
            "num_edges": len(self.edges),
            "total_params": total_params,
            "trainable_params": trainable_params,
            "total_forward_time_ms": total_time,
            "avg_forward_time_ms": avg_time,
        }

    def _attach_hooks(self) -> None:
        for name, module in self.model.named_modules():
            if name == "":
                continue
            if not self.record_filter(name, module):
                continue

            self._hook_handles.append(module.register_forward_pre_hook(self._make_forward_pre_hook(name)))
            self._hook_handles.append(module.register_forward_hook(self._make_forward_hook(name)))

            try:
                self._hook_handles.append(module.register_full_backward_hook(self._make_backward_hook(name)))
            except Exception:
                with contextlib.suppress(Exception):
                    self._hook_handles.append(module.register_backward_hook(self._make_backward_hook(name)))

    def _detach_hooks(self) -> None:
        for h in self._hook_handles:
            with contextlib.suppress(Exception):
                h.remove()
        self._hook_handles.clear()

        for h in self._tensor_hook_handles:
            with contextlib.suppress(Exception):
                h.remove()
        self._tensor_hook_handles.clear()

    def _ensure_record(self, name: str, module: Optional[nn.Module] = None) -> NodeRecord:
        rec = self.records.get(name)
        if rec is None:
            rec = NodeRecord(name=name, type=module.__class__.__name__ if module else "")
            self.records[name] = rec
            if module is not None:
                try:
                    num_params = sum(int(p.numel()) for p in module.parameters(recurse=False))
                    trainable_params = sum(int(p.numel()) for p in module.parameters(recurse=False) if p.requires_grad)
                    rec.num_params = num_params
                    rec.trainable_params = trainable_params
                except Exception:
                    pass
        return rec

    def _make_forward_pre_hook(self, name: str):
        def hook(module: nn.Module, inputs: Tuple[Any, ...]):
            if self.sync_cuda_timing and torch.cuda.is_available():
                with contextlib.suppress(Exception):
                    torch.cuda.synchronize()
            self._forward_start[name] = time.perf_counter()
            rec = self._ensure_record(name, module)
            inp = inputs[0] if inputs else None
            try:
                rec.input = object_summary(inp)
            except Exception:
                rec.input = {"type": type(inp).__name__}

            if self.record == "full":
                t: Optional[torch.Tensor] = None
                if isinstance(inp, torch.Tensor):
                    t = inp
                elif isinstance(inp, (list, tuple)):
                    for x in inp:
                        if isinstance(x, torch.Tensor):
                            t = x
                            break
                elif isinstance(inp, dict):
                    for v in inp.values():
                        if isinstance(v, torch.Tensor):
                            t = v
                            break
                if t is not None:
                    try:
                        td = t.detach().to("cpu")
                        if td.numel() <= self._max_full_elements:
                            rec.input_full = td.clone()
                    except Exception:
                        pass

            if self._call_stack:
                parent = self._call_stack[-1]
                edge = (parent, name)
                if parent != name and edge not in self._edge_set:
                    self._edge_set.add(edge)
                    self.edges.append(edge)
                    self.edges_meta.append({"u": parent, "v": name, "type": "parent"})
            self._call_stack.append(name)

            if self.capture_cuda_mem and torch.cuda.is_available():
                try:
                    self._cuda_before[name] = int(torch.cuda.memory_allocated())
                except Exception:
                    pass
            return None

        return hook

    def _collect_profiler_summary(self) -> None:
        try:
            if self._prof is None:
                return
            evs = self._prof.key_averages()
            rows = []
            for e in evs:
                try:
                    rows.append({
                        "key": str(e.key),
                        "cpu_time_total_ms": float(getattr(e, "cpu_time_total", 0.0) / 1000.0),
                        "self_cpu_time_total_ms": float(getattr(e, "self_cpu_time_total", 0.0) / 1000.0),
                        "count": int(getattr(e, "count", 0)),
                    })
                except Exception:
                    continue
            rows.sort(key=lambda r: r.get("self_cpu_time_total_ms", 0.0), reverse=True)
            self.profile_top_ops = rows[:30]
        except Exception:
            self.profile_top_ops = []

    def get_profile_top_ops(self, top_n: int = 20) -> List[Dict[str, Any]]:
        return list(self.profile_top_ops[:top_n])

    def _maybe_capture_attention(self, module: nn.Module, output: Any) -> Optional[Any]:
        if not self.capture_attention:
            return None

        def looks_like_attn(t: torch.Tensor) -> bool:
            return (
                isinstance(t, torch.Tensor)
                and t.dim() == 4
                and t.size(1) <= 64
                and t.size(2) == t.size(3)
            )

        if isinstance(output, (list, tuple)):
            for x in output:
                if isinstance(x, torch.Tensor) and looks_like_attn(x):
                    return x.detach().cpu()
        if isinstance(output, dict):
            for k in ("attn", "attn_probs", "attention", "attentions"):
                v = output.get(k)
                if isinstance(v, torch.Tensor) and looks_like_attn(v):
                    return v.detach().cpu()
        if hasattr(output, "attentions"):
            attn = getattr(output, "attentions")
            try:
                if isinstance(attn, (list, tuple)) and len(attn) > 0 and looks_like_attn(attn[0]):
                    with torch.no_grad():
                        return torch.stack([a.detach().cpu() for a in attn])
            except Exception:
                return None
        return None

    def _make_forward_hook(self, name: str):
        def hook(module: nn.Module, inputs: Tuple[Any, ...], output: Any):
            if self.sync_cuda_timing and torch.cuda.is_available():
                with contextlib.suppress(Exception):
                    torch.cuda.synchronize()
            t1 = time.perf_counter()
            start = self._forward_start.get(name, t1)
            dt_ms = (t1 - start) * 1000.0
            rec = self._ensure_record(name, module)
            rec.forward_time_ms = float(dt_ms)

            try:
                rec.output = object_summary(output)
            except Exception:
                rec.output = {"type": type(output).__name__}

            attn = self._maybe_capture_attention(module, output)
            if attn is not None:
                rec.attention = attn

            if self.record == "full":
                t: Optional[torch.Tensor] = None
                if isinstance(output, torch.Tensor):
                    t = output
                elif isinstance(output, (list, tuple)):
                    for x in output:
                        if isinstance(x, torch.Tensor):
                            t = x
                            break
                elif isinstance(output, dict):
                    for v in output.values():
                        if isinstance(v, torch.Tensor):
                            t = v
                            break
                if t is not None:
                    try:
                        td = t.detach().to("cpu")
                        if td.numel() <= self._max_full_elements:
                            rec.output_full = td.clone()
                    except Exception:
                        pass

            if self._last_visited is not None and self._last_visited != name:
                e = (self._last_visited, name)
                if e not in self._edge_set:
                    self._edge_set.add(e)
                    self.edges.append(e)
                    self.edges_meta.append({"u": self._last_visited, "v": name, "type": "seq"})
            self._last_visited = name
            self.visit_order.append(name)

            if self.capture_cuda_mem and torch.cuda.is_available():
                try:
                    mem_end = int(torch.cuda.memory_allocated())
                    before = self._cuda_before.get(name)
                    if before is not None:
                        rec.cuda_mem_end_bytes = mem_end
                        rec.cuda_mem_delta_bytes = mem_end - before
                except Exception:
                    pass

            def retain_and_hook(t: torch.Tensor):
                try:
                    t.retain_grad()
                    def _grad_hook(grad: torch.Tensor):
                        try:
                            gn = float(grad.detach().to("cpu").float().norm().item())
                        except Exception:
                            gn = None
                        rec.grad_norm_out = gn
                        if self._backward_start is not None:
                            try:
                                rec.grad_ready_time_ms = float((time.perf_counter() - self._backward_start) * 1000.0)
                            except Exception:
                                pass
                    self._tensor_hook_handles.append(t.register_hook(_grad_hook))
                except Exception:
                    pass

            if isinstance(output, torch.Tensor) and output.requires_grad:
                retain_and_hook(output)
            elif isinstance(output, (list, tuple)):
                for x in output:
                    if isinstance(x, torch.Tensor) and x.requires_grad:
                        retain_and_hook(x)

            if self.on_visit is not None:
                with contextlib.suppress(Exception):
                    self.on_visit(name, rec, module)

            if self._call_stack and self._call_stack[-1] == name:
                self._call_stack.pop()
            else:
                with contextlib.suppress(Exception):
                    self._call_stack.remove(name)

            return None

        return hook

    def _make_backward_hook(self, name: str):
        def hook(module: nn.Module, grad_input: Tuple[Any, ...], grad_output: Tuple[Any, ...]):
            total = 0.0
            has_grad = False
            for p in module.parameters(recurse=False):
                if p.grad is not None:
                    try:
                        g = p.grad.detach().to("cpu").float()
                        total += float(g.norm().item())
                        has_grad = True
                    except Exception:
                        pass
            if has_grad:
                rec = self._ensure_record(name, module)
                rec.grad_norm_params = total
            return None

        return hook

    def to_dict(self) -> Dict[str, Any]:
        nodes = []
        total_time = 0.0
        for r in self.records.values():
            if isinstance(r.forward_time_ms, (int, float)):
                total_time += float(r.forward_time_ms)
        for n, r in self.records.items():
            approx_in_bytes = None
            approx_out_bytes = None
            try:
                if r.input and isinstance(r.input.get("numel"), int):
                    nb = _dtype_nbytes(r.input.get("dtype"))
                    if nb is not None:
                        approx_in_bytes = int(r.input["numel"]) * nb
                if r.output and isinstance(r.output.get("numel"), int):
                    nb = _dtype_nbytes(r.output.get("dtype"))
                    if nb is not None:
                        approx_out_bytes = int(r.output["numel"]) * nb
            except Exception:
                pass

            nodes.append({
                "name": n,
                "type": r.type,
                "input": r.input,
                "output": r.output,
                "forward_time_ms": r.forward_time_ms,
                "percent_forward_time": (float(r.forward_time_ms) / total_time * 100.0) if total_time and r.forward_time_ms else None,
                "grad_norm_out": r.grad_norm_out,
                "grad_norm_params": r.grad_norm_params,
                "num_params": r.num_params,
                "trainable_params": r.trainable_params,
                "has_attention": r.attention is not None,
                "approx_input_bytes": approx_in_bytes,
                "approx_output_bytes": approx_out_bytes,
                "cuda_mem_delta_bytes": r.cuda_mem_delta_bytes,
                "cuda_mem_end_bytes": r.cuda_mem_end_bytes,
            })

        return {
            "nodes": nodes,
            "edges": list(self.edges),
            "visit_order": list(self.visit_order),
            "profile_top_ops": self.get_profile_top_ops(20),
            "edges_meta": list(self.edges_meta),
            "meta": self.meta,
            "schema_version": "1.0",
        }

    def to_networkx(self):
        nx = try_import("networkx")
        if nx is None:
            raise RuntimeError("Export to networkx requires networkx. Install via: pip install \"vizflow[viz]\"")
        G = nx.DiGraph()
        data = self.to_dict()
        for node in data["nodes"]:
            G.add_node(node["name"], **{k: v for k, v in node.items() if k != "name"})
        if data.get("edges_meta"):
            for em in data["edges_meta"]:
                u = em.get("u"); v = em.get("v")
                attrs = {k: v for k, v in em.items() if k not in ("u", "v")}
                G.add_edge(u, v, **attrs)
        else:
            for u, v in data["edges"]:
                G.add_edge(u, v)
        return G

    def export_csv(self, path: str) -> str:
        fields = [
            "name",
            "type",
            "forward_time_ms",
            "percent_forward_time",
            "grad_norm_out",
            "grad_norm_params",
            "num_params",
            "trainable_params",
            "approx_input_bytes",
            "approx_output_bytes",
            "cuda_mem_delta_bytes",
        ]
        data = self.to_dict()["nodes"]
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for row in data:
                writer.writerow({k: row.get(k) for k in fields})
        return path

    def find_layers(self, pattern: str) -> List[str]:
        out: List[str] = []
        for n in self._name_to_module.keys():
            m = self._name_to_module[n]
            if fnmatch.fnmatch(n, pattern) or fnmatch.fnmatch(m.__class__.__name__, pattern):
                out.append(n)
        return sorted(out)

    def to_dataframe(self):
        pd = try_import("pandas")
        if pd is None:
            raise RuntimeError("Pandas is required. Install via: pip install 'vizflow[data]'")
        data = self.to_dict()["nodes"]
        return pd.DataFrame(data)

    def topk_by(self, metric: str, k: int = 10) -> List[Dict[str, Any]]:
        data = self.to_dict()["nodes"]
        def val(n):
            v = n.get(metric)
            return float(v) if isinstance(v, (int, float)) else float('-inf')
        items = sorted(data, key=val, reverse=True)
        return items[:k]

    def type_summary(self) -> List[Dict[str, Any]]:
        from collections import defaultdict
        agg = defaultdict(lambda: {"count": 0, "total_time_ms": 0.0, "total_params": 0})
        for n in self.to_dict()["nodes"]:
            t = n.get("type") or "Unknown"
            agg[t]["count"] += 1
            ft = n.get("forward_time_ms")
            if isinstance(ft, (int, float)):
                agg[t]["total_time_ms"] += float(ft)
            np = n.get("num_params")
            if isinstance(np, int):
                agg[t]["total_params"] += int(np)
        rows = []
        for t, s in agg.items():
            avg = (s["total_time_ms"] / s["count"]) if s["count"] else 0.0
            rows.append({
                "type": t,
                "count": s["count"],
                "total_time_ms": s["total_time_ms"],
                "avg_time_ms": avg,
                "total_params": s["total_params"],
            })
        rows.sort(key=lambda r: r["total_time_ms"], reverse=True)
        return rows

    def export_profile_csv(self, path: str) -> Optional[str]:
        rows = self.get_profile_top_ops(100)
        if not rows:
            return None
        fields = ["key", "cpu_time_total_ms", "self_cpu_time_total_ms", "count"]
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k) for k in fields})
        return path

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, default=str)

    def save_json(self, path: str) -> str:
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.to_json())
        return path

    def get_module(self, name: str) -> nn.Module:
        if name not in self._name_to_module:
            raise KeyError(name)
        return self._name_to_module[name]

    def get_attention(self, name: str) -> Optional[torch.Tensor]:
        rec = self.records.get(name)
        if rec is None:
            return None
        return rec.attention

    def get_record(self, name: str) -> NodeRecord:
        if name not in self.records:
            raise KeyError(name)
        return self.records[name]

    def analyze_bottlenecks(
        self,
        slow_layer_percentile: float = 90.0,
        high_overhead_threshold: float = 0.1,
        memory_spike_threshold: float = 100 * 1024 * 1024,
        gradient_anomaly_factor: float = 10.0,
    ) -> "BottleneckReport":
        from .bottleneck import BottleneckAnalyzer
        analyzer = BottleneckAnalyzer(
            self,
            slow_layer_percentile=slow_layer_percentile,
            high_overhead_threshold=high_overhead_threshold,
            memory_spike_threshold=memory_spike_threshold,
            gradient_anomaly_factor=gradient_anomaly_factor,
        )
        return analyzer.analyze()
