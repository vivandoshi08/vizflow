from __future__ import annotations

import math
from typing import Any, Dict

import torch

def tensor_summary(t):
    try:
        tt = t.detach()
    except:
        tt = t
    try:
        tt = tt.float()
    except:
        pass
    try:
        cpu = tt.to("cpu", non_blocking=True)
    except:
        cpu = tt.cpu()

    shape = list(t.shape)
    dtype = str(t.dtype)
    device = str(t.device)
    numel = t.numel()

    if numel == 0:
        return {
            "shape": shape,
            "dtype": dtype,
            "device": device,
            "numel": 0,
            "min": None,
            "max": None,
            "mean": None,
            "std": None,
            "n_nan": 0,
            "n_inf": 0,
        }

    with torch.no_grad():
        try:
            if hasattr(torch, 'nanmin'):
                _min = float(torch.nanmin(cpu))
                _max = float(torch.nanmax(cpu))
                _mean = float(torch.nanmean(cpu))
                _std = float(torch.nanstd(cpu))
            else:
                _min = float(cpu.min())
                _max = float(cpu.max())
                _mean = float(cpu.mean())
                _std = float(cpu.std())
        except:
            cpu_f = cpu.float()
            if hasattr(torch, 'nanmin'):
                _min = float(torch.nanmin(cpu_f))
                _max = float(torch.nanmax(cpu_f))
                _mean = float(torch.nanmean(cpu_f))
                _std = float(torch.nanstd(cpu_f))
            else:
                _min = float(cpu_f.min())
                _max = float(cpu_f.max())
                _mean = float(cpu_f.mean())
                _std = float(cpu_f.std())

        n_nan = int(torch.isnan(cpu).sum().item())
        n_inf = int(torch.isinf(cpu).sum().item())

    return {
        "shape": shape,
        "dtype": dtype,
        "device": device,
        "numel": int(numel),
        "min": _min,
        "max": _max,
        "mean": _mean,
        "std": _std,
        "n_nan": n_nan,
        "n_inf": n_inf,
    }

def object_summary(obj):
    if isinstance(obj, torch.Tensor):
        return tensor_summary(obj)

    if isinstance(obj, (list, tuple)):
        first_tensor = None
        for x in obj:
            if isinstance(x, torch.Tensor):
                first_tensor = x
                break
        base = {"type": type(obj).__name__, "len": len(obj)}
        if first_tensor is not None:
            base.update({"first_tensor": tensor_summary(first_tensor)})
        return base

    if isinstance(obj, dict):
        first_tensor = None
        for v in obj.values():
            if isinstance(v, torch.Tensor):
                first_tensor = v
                break
        base = {"type": type(obj).__name__, "len": len(obj)}
        if first_tensor is not None:
            base.update({"first_tensor": tensor_summary(first_tensor)})
        return base

    if hasattr(obj, "to_tuple"):
        try:
            tup = obj.to_tuple()
            return object_summary(tup)
        except:
            pass

    return {"type": type(obj).__name__}
