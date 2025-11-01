from __future__ import annotations

from typing import Any, Optional, Dict, Callable

import torch
import torch.nn.functional as F

from .utils import require

class LayerHandle:

    def __init__(self, trace, name):
        from .trace import Trace
        self.trace = trace
        self.name = name

    def attention(self):
        attn = self.trace.get_attention(self.name)
        return attn

    def gradcam(self, inputs, target=None, interpolate_to_input=True, normalize=True):
        captum = require("captum", extra="captum")
        from captum.attr import LayerGradCam

        model = self.trace.model
        layer = self.trace.get_module(self.name)
        model.eval()

        lgc = LayerGradCam(model, layer)
        cams = lgc.attribute(inputs, target=target)

        if cams.dim() == 4:
            cams = cams.mean(dim=1, keepdim=True)
        elif cams.dim() == 3:
            cams = cams.unsqueeze(1)
        else:
            raise RuntimeError(f"Unexpected CAM shape: {tuple(cams.shape)}")

        if interpolate_to_input:
            inp = inputs[0] if isinstance(inputs, (tuple, list)) else inputs
            if isinstance(inp, torch.Tensor) and inp.dim() >= 4:
                H, W = inp.shape[-2], inp.shape[-1]
                if H > 1 and W > 1 and (cams.shape[-2] != H or cams.shape[-1] != W):
                    cams = F.interpolate(cams, size=(H, W), mode="bilinear", align_corners=False)

        if normalize:
            with torch.no_grad():
                shape = cams.shape
                cams_flat = cams.view(shape[0], -1)
                mins = cams_flat.min(dim=1, keepdim=True)[0]
                maxs = cams_flat.max(dim=1, keepdim=True)[0]
                denom = (maxs - mins).clamp_min(1e-6)
                cams = (cams_flat - mins) / denom
                cams = cams.view(*shape)
        return cams.detach().cpu()

    def integrated_gradients(
        self,
        inputs,
        target=None,
        baselines=None,
        n_steps=50,
        forward_fn=None,
        additional_forward_args=None,
    ):
        return self.trace.integrated_gradients(
            inputs,
            target=target,
            baselines=baselines,
            n_steps=n_steps,
            forward_fn=forward_fn,
            additional_forward_args=additional_forward_args,
        )

    def gradient_shap(
        self,
        inputs,
        target=None,
        baselines=None,
        n_samples=50,
        forward_fn=None,
        additional_forward_args=None,
    ):
        return self.trace.gradient_shap(
            inputs,
            target=target,
            baselines=baselines,
            n_samples=n_samples,
            forward_fn=forward_fn,
            additional_forward_args=additional_forward_args,
        )

    def saliency(
        self,
        inputs,
        target=None,
        abs=True,
        forward_fn=None,
        additional_forward_args=None,
    ):
        return self.trace.saliency(
            inputs,
            target=target,
            abs=abs,
            forward_fn=forward_fn,
            additional_forward_args=additional_forward_args,
        )

    def deep_lift(
        self,
        inputs,
        target=None,
        baselines=None,
        forward_fn=None,
        additional_forward_args=None,
    ):
        return self.trace.deep_lift(
            inputs,
            target=target,
            baselines=baselines,
            forward_fn=forward_fn,
            additional_forward_args=additional_forward_args,
        )

    def input_x_gradient(
        self,
        inputs,
        target=None,
        forward_fn=None,
        additional_forward_args=None,
    ):
        return self.trace.input_x_gradient(
            inputs,
            target=target,
            forward_fn=forward_fn,
            additional_forward_args=additional_forward_args,
        )

    def guided_backprop(
        self,
        inputs,
        target=None,
        forward_fn=None,
        additional_forward_args=None,
    ):
        return self.trace.guided_backprop(
            inputs,
            target=target,
            forward_fn=forward_fn,
            additional_forward_args=additional_forward_args,
        )

    def input(self):
        rec = self.trace.records.get(self.name)
        if rec is None:
            return None
        return rec.input_full

    def output(self):
        rec = self.trace.records.get(self.name)
        if rec is None:
            return None
        return rec.output_full

    def summary(self):
        rec = self.trace.records.get(self.name)
        if rec is None:
            raise KeyError(self.name)
        return {
            "name": rec.name,
            "type": rec.type,
            "input": rec.input,
            "output": rec.output,
            "forward_time_ms": rec.forward_time_ms,
            "grad_norm_out": rec.grad_norm_out,
            "grad_norm_params": rec.grad_norm_params,
            "num_params": rec.num_params,
            "trainable_params": rec.trainable_params,
            "cuda_mem_delta_bytes": rec.cuda_mem_delta_bytes,
            "has_attention": rec.attention is not None,
            "has_input_full": rec.input_full is not None,
            "has_output_full": rec.output_full is not None,
        }
