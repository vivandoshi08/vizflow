from __future__ import annotations

import json
import os
from typing import Optional

from .trace import Trace

def export_report(
    trace,
    out_dir,
    *,
    color_by=None,
    include_attention=True,
    include_csv=True,
    include_dot=True,
    include_json=True,
):
    os.makedirs(out_dir, exist_ok=True)

    html_path = os.path.join(out_dir, "flow.html")
    trace.export_html(html_path, color_by=color_by)

    attn_path = None
    if include_attention:
        try:
            if any(r.attention is not None for r in trace.records.values()):
                attn_path = os.path.join(out_dir, "attn.html")
                trace.export_attention_html(attn_path)
        except:
            attn_path = None

    if include_json:
        json_path = os.path.join(out_dir, "trace.json")
        trace.save_json(json_path)

    if include_csv:
        csv_path = os.path.join(out_dir, "trace.csv")
        trace.export_csv(csv_path)

    if include_dot:
        dot_path = os.path.join(out_dir, "graph.dot")
        trace.export_dot(dot_path)

    try:
        prof_path = os.path.join(out_dir, "profile.csv")
        if trace.export_profile_csv(prof_path):
            pass
    except:
        pass

    try:
        with open(os.path.join(out_dir, "README.txt"), "w", encoding="utf-8") as f:
            meta = trace.to_dict().get("meta", {})
            f.write("vizflow report\n")
            f.write("================\n\n")
            for k in [
                "vizflow_version",
                "torch_version",
                "python_version",
                "model_class",
                "devices",
                "created_at",
            ]:
                f.write(f"{k}: {meta.get(k)}\n")
            f.write("\nOptions:\n")
            for k, v in (meta.get("options") or {}).items():
                f.write(f"  {k}: {v}\n")
    except Exception:
        pass

    try:
        with open(os.path.join(out_dir, "index.html"), "w", encoding="utf-8") as f:
            f.write("<meta http-equiv=\"refresh\" content=\"0; url=flow.html\" />")
    except Exception:
        pass

    return out_dir
