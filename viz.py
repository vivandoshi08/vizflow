from __future__ import annotations

from typing import Any, Dict, List, Optional
import json
import math
import torch

from .utils import require, try_import

def _compute_color_scale(values, low_color="#e5f5e0", high_color="#31a354"):
    def _hex_to_rgb(h):
        h = h.lstrip('#')
        return tuple(int(h[i:i+2], 16) for i in (0, 2, 4))

    def _rgb_to_hex(rgb):
        return '#%02x%02x%02x' % rgb

    lo, hi = (min(values), max(values)) if values else (0.0, 1.0)
    if hi <= lo:
        hi = lo + 1.0
    c1 = _hex_to_rgb(low_color)
    c2 = _hex_to_rgb(high_color)

    def _color(v):
        t = (v - lo) / (hi - lo)
        t = 0.0 if t < 0 else (1.0 if t > 1 else t)
        r = int(c1[0] + (c2[0] - c1[0]) * t)
        g = int(c1[1] + (c2[1] - c1[1]) * t)
        b = int(c1[2] + (c2[2] - c1[2]) * t)
        return _rgb_to_hex((r, g, b))

    return _color

def _build_network(trace, color_by=None):
    pyvis = require("pyvis", extra="viz")
    from pyvis.network import Network

    net = Network(height="600px", width="100%", notebook=True, directed=True, cdn_resources="in_line")
    net.toggle_physics(False)
    try:
        net.show_buttons(filter_=["interaction"])
    except:
        pass

    colors = {}
    mode = (color_by or "none").lower()
    if mode in {"time", "grad_out", "grad_params"}:
        vals = []
        for rec in trace.records.values():
            v = None
            if mode == "time":
                v = rec.forward_time_ms
            elif mode == "grad_out":
                v = rec.grad_norm_out
            elif mode == "grad_params":
                v = rec.grad_norm_params
            if isinstance(v, (int, float)):
                vals.append(float(v))
        scale = _compute_color_scale(vals)
        for name, rec in trace.records.items():
            v = None
            if mode == "time":
                v = rec.forward_time_ms
            elif mode == "grad_out":
                v = rec.grad_norm_out
            elif mode == "grad_params":
                v = rec.grad_norm_params
            colors[name] = scale(float(v)) if isinstance(v, (int, float)) else "#6baed6"

    percent_map: Dict[str, float] = {}
    try:
        node_dict = trace.to_dict()
        percent_map = {n["name"]: n.get("percent_forward_time") for n in node_dict.get("nodes", []) if isinstance(n.get("percent_forward_time"), (int, float))}
    except Exception:
        percent_map = {}

    for name, rec in trace.records.items():
        title_lines = []
        title_lines.append(f"<b>{name}</b> : {rec.type}")
        if rec.input is not None:
            title_lines.append(f"in: {rec.input}")
        if rec.output is not None:
            title_lines.append(f"out: {rec.output}")
        if rec.forward_time_ms is not None:
            title_lines.append(f"t_forward: {rec.forward_time_ms:.2f} ms")
        pct = percent_map.get(name)
        if isinstance(pct, (int, float)):
            title_lines.append(f"t_forward%: {pct:.1f} %")
        if rec.grad_ready_time_ms is not None:
            title_lines.append(f"t_grad_ready: {rec.grad_ready_time_ms:.2f} ms")
        if rec.grad_norm_out is not None:
            title_lines.append(f"grad_out: {rec.grad_norm_out:.3g}")
        if rec.grad_norm_params is not None:
            title_lines.append(f"grad_params: {rec.grad_norm_params:.3g}")
        if rec.num_params is not None:
            tp = f"/{rec.trainable_params}" if rec.trainable_params is not None else ""
            title_lines.append(f"params: {rec.num_params}{tp} (total/trainable)")
        if getattr(rec, "cuda_mem_delta_bytes", None) is not None:
            try:
                mb = float(rec.cuda_mem_delta_bytes) / (1024 * 1024)
                title_lines.append(f"cuda Δmem: {mb:.2f} MB")
            except Exception:
                pass
        if rec.attention is not None:
            title_lines.append("attention: captured")
        title = "<br/>".join(title_lines)

        color = colors.get(name, "#6baed6")
        if mode == "none" or mode not in {"time", "grad_out", "grad_params"}:
            color = "#6baed6"
            if rec.attention is not None:
                color = "#9ecae1"
            if rec.grad_norm_out is not None or rec.grad_norm_params is not None:
                color = "#74c476"

        net.add_node(
            name,
            label=name.split(".")[-1],
            title=title,
            color=color,
            shape="box",
            module_type=rec.type,
            time=(float(rec.forward_time_ms) if isinstance(rec.forward_time_ms, (int, float)) else None),
            grad_out=(float(rec.grad_norm_out) if isinstance(rec.grad_norm_out, (int, float)) else None),
            grad_params=(float(rec.grad_norm_params) if isinstance(rec.grad_norm_params, (int, float)) else None),
        )

    edges_meta = getattr(trace, "edges_meta", None)
    if isinstance(edges_meta, list) and edges_meta:
        for em in edges_meta:
            u = em.get("u")
            v = em.get("v")
            et = em.get("type", "seq")
            if u in trace.records and v in trace.records:
                if et == "parent":
                    net.add_edge(u, v, arrows="to", dashes=True, color="#aaaaaa", etype="parent")
                else:
                    net.add_edge(u, v, arrows="to", etype="seq")
    else:
        for u, v in trace.edges:
            if u in trace.records and v in trace.records:
                net.add_edge(u, v, arrows="to", etype="seq")

    return net

def _inject_controls(html: str) -> str:
    controls = r"""
  <div id="vf-toolbar" style="position:fixed;top:12px;right:12px;background:#fff;border:1px solid #ccc;border-radius:8px;box-shadow:0 2px 10px rgba(0,0,0,0.1);padding:10px;z-index:9999;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;">
    <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
      <input id="vf-search" type="text" placeholder="Search name/type" style="padding:4px 8px;border:1px solid #ccc;border-radius:4px;min-width:160px;" />
      <select id="vf-filter-type" style="padding:4px 8px;border:1px solid #ccc;border-radius:4px;">
        <option value="__all__">All types</option>
      </select>
      <select id="vf-color" style="padding:4px 8px;border:1px solid #ccc;border-radius:4px;">
        <option value="none">Color: None</option>
        <option value="time">Color: Time</option>
        <option value="grad_out">Color: Grad Out</option>
        <option value="grad_params">Color: Grad Params</option>
      </select>
      <label style="display:flex;align-items:center;gap:4px;font-size:12px;color:#333;">
        <input id="vf-parent-edges" type="checkbox" checked /> Parent edges
      </label>
      <button id="vf-reset" style="padding:4px 8px;border:1px solid #ccc;border-radius:4px;background:#f7f7f7;cursor:pointer;">Reset view</button>
    </div>
  </div>
  <script>
    (function(){
      if (typeof nodes === 'undefined' || typeof network === 'undefined') return;
      const search = document.getElementById('vf-search');
      const filterType = document.getElementById('vf-filter-type');
      const colorSel = document.getElementById('vf-color');
      const resetBtn = document.getElementById('vf-reset');
      const parentEdges = document.getElementById('vf-parent-edges');

      // Populate types
      try {
        const data = nodes.get();
        const types = Array.from(new Set(data.map(n => n.module_type).filter(Boolean))).sort();
        for (const t of types){
          const opt = document.createElement('option');
          opt.value = t; opt.text = t; filterType.appendChild(opt);
        }
      } catch (e) {}

      function applyFilter(){
        const q = (search.value || '').toLowerCase();
        const ty = filterType.value || '__all__';
        nodes.getIds().forEach(id => {
          const n = nodes.get(id);
          const label = String(n.label || '').toLowerCase();
          const title = String(n.title || '').toLowerCase();
          const mt = String(n.module_type || '').toLowerCase();
          const matchQ = !q || label.includes(q) || title.includes(q) || mt.includes(q);
          const matchT = (ty === '__all__') || (n.module_type === ty);
          nodes.update({id, hidden: !(matchQ && matchT)});
        });
      }

      function lerpColor(c1, c2, t){
        const h2r = h => [parseInt(h.substr(1,2),16), parseInt(h.substr(3,2),16), parseInt(h.substr(5,2),16)];
        const r2h = (r,g,b) => '#' + [r,g,b].map(x=>{x=Math.max(0,Math.min(255,Math.round(x)));return x.toString(16).padStart(2,'0')}).join('');
        const a = h2r(c1), b = h2r(c2);
        return r2h(a[0] + (b[0]-a[0])*t, a[1] + (b[1]-a[1])*t, a[2] + (b[2]-a[2])*t);
      }

      function applyColor(){
        const mode = colorSel.value || 'none';
        const key = mode === 'time' ? 'time' : (mode === 'grad_out' ? 'grad_out' : (mode === 'grad_params' ? 'grad_params' : null));
        const data = nodes.get();
        if (!key){
          // Reset to default colors stored in dataset
          data.forEach(n => nodes.update({id:n.id, color:n.color}));
          return;
        }
        const vals = data.map(n => n[key]).filter(v => typeof v === 'number');
        const lo = Math.min.apply(null, vals.length?vals:[0]);
        const hi = Math.max.apply(null, vals.length?vals:[1]);
        const den = (hi > lo) ? (hi - lo) : 1;
        data.forEach(n => {
          const v = n[key];
          if (typeof v === 'number'){
            const t = Math.max(0, Math.min(1, (v - lo) / den));
            const col = lerpColor('#e5f5e0', '#31a354', t);
            nodes.update({id:n.id, color: col});
          }
        });
      }

      search.addEventListener('input', applyFilter);
      filterType.addEventListener('change', applyFilter);
      colorSel.addEventListener('change', applyColor);
      resetBtn.addEventListener('click', () => { try { network.fit(); } catch(e){} });
      parentEdges.addEventListener('change', () => {
        const show = !!parentEdges.checked;
        try {
          edges.getIds().forEach(id => {
            const e = edges.get(id);
            if (e && e.etype === 'parent') edges.update({id, hidden: !show});
          });
        } catch (e) {}
      });
    })();
  </script>
"""
    try:
        return html.replace("</body>", controls + "\n</body>")
    except Exception:
        return html

def render(trace: "Trace", color_by: Optional[str] = None) -> Any:
    ipy = try_import("IPython.display")
    if ipy is None:
        raise RuntimeError("Inline rendering requires IPython. Try export_html() instead.")

    net = _build_network(trace, color_by=color_by)

    html = net.generate_html(notebook=True)
    return ipy.HTML(_inject_controls(html))

def export_html(trace: "Trace", path: str, color_by: Optional[str] = None) -> None:
    net = _build_network(trace, color_by=color_by)
    try:
        html = net.generate_html(notebook=False)
        html = _inject_controls(html)
        with open(path, "w", encoding="utf-8") as f:
            f.write(html)
    except Exception:
        try:
            net.write_html(path, notebook=False)
        except Exception:
            net.show(path)

def export_attention_html(trace: "Trace", path: str, max_tokens: int = 128) -> str:
    attn_data: Dict[str, Dict[str, Any]] = {}
    for name, rec in trace.records.items():
        attn = rec.attention
        if attn is None:
            continue
        try:
            if isinstance(attn, torch.Tensor):
                t = attn.detach().to("cpu").float()
            elif isinstance(attn, (list, tuple)) and len(attn) > 0:
                t = torch.stack([a.detach().to("cpu").float() for a in attn])
            else:
                continue
            if t.dim() == 5:
                L, B, H, T, _ = t.shape
                b = 0
                Tcap = min(int(T), int(max_tokens))
                data_layers: List[List[List[List[float]]]] = []
                for l in range(L):
                    heads: List[List[List[float]]] = []
                    for h in range(H):
                        m = t[l, b, h, :Tcap, :Tcap]
                        heads.append(m.tolist())
                    data_layers.append(heads)
                attn_data[name] = {"n_layers": L, "n_heads": H, "T": Tcap, "layers": data_layers}
            elif t.dim() == 4:
                B, H, T, _ = t.shape
                b = 0
                Tcap = min(int(T), int(max_tokens))
                data_layers = []
                heads: List[List[List[float]]] = []
                for h in range(H):
                    m = t[b, h, :Tcap, :Tcap]
                    heads.append(m.tolist())
                data_layers.append(heads)
                attn_data[name] = {"n_layers": 1, "n_heads": H, "T": Tcap, "layers": data_layers}
        except Exception:
            continue

    payload = json.dumps(attn_data)
    html = f"""
<!DOCTYPE html>
<html>
<head>
  <meta charset=\"utf-8\" />
  <title>vizflow Attention Viewer</title>
  <style>
    body {{ font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; margin: 16px; }}
    canvas {{ image-rendering: pixelated; border: 1px solid
    label {{ font-weight: 600; }}
  </style>
</head>
<body>
  <h2>vizflow Attention Viewer</h2>
  <div id=\"meta\"></div>
  <div id=\"controls\">
    <label>Layer: <select id=\"layerSel\"></select></label>
    <label>Head: <select id=\"headSel\"></select></label>
    <label>Scale: <input id=\"scale\" type=\"number\" value=\"4\" min=\"1\" max=\"20\"/></label>
  </div>
  <canvas id=\"cnv\" width=\"256\" height=\"256\"></canvas>
  <script>
    const data = {payload};
    const names = Object.keys(data);
    const layerSel = document.getElementById('layerSel');
    const headSel = document.getElementById('headSel');
    const scaleInput = document.getElementById('scale');
    const cnv = document.getElementById('cnv');
    const ctx = cnv.getContext('2d');
    const meta = document.getElementById('meta');

    let currentName = names.length ? names[0] : null;

    function initSelectors() {{
      // Populate layer selector with names::layerIndex format
      layerSel.innerHTML = '';
      if (!currentName) return;
      const entry = data[currentName];
      for (let l = 0; l < entry.n_layers; l++) {{
        const opt = document.createElement('option');
        opt.value = l;
        opt.text = `${{currentName}} :: layer ${{l}}`;
        layerSel.appendChild(opt);
      }}
      // Populate head selector
      headSel.innerHTML = '';
      for (let h = 0; h < entry.n_heads; h++) {{
        const opt = document.createElement('option');
        opt.value = h; opt.text = `head ${{h}}`;
        headSel.appendChild(opt);
      }}
      updateMeta();
      render();
    }}

    function updateMeta() {{
      if (!currentName) {{ meta.textContent = 'No attention found in trace.'; return; }}
      const entry = data[currentName];
      meta.textContent = `${{currentName}} — layers: ${{entry.n_layers}}, heads: ${{entry.n_heads}}, tokens: ${{entry.T}}`;
    }}

    function render() {{
      if (!currentName) return;
      const entry = data[currentName];
      const L = parseInt(layerSel.value) || 0;
      const H = parseInt(headSel.value) || 0;
      const mat = entry.layers[L][H]; // T x T
      const T = entry.T;
      const scale = Math.max(1, Math.min(20, parseInt(scaleInput.value) || 4));
      cnv.width = T * scale;
      cnv.height = T * scale;
      const img = ctx.createImageData(T, T);
      // Normalize per-matrix to [0,1]
      let lo = Infinity, hi = -Infinity;
      for (let i=0;i<T;i++) {{
        for (let j=0;j<T;j++) {{
          const v = mat[i][j];
          if (v < lo) lo = v;
          if (v > hi) hi = v;
        }}
      }}
      const d = img.data;
      let idx = 0;
      for (let i=0;i<T;i++) {{
        for (let j=0;j<T;j++) {{
          let t = (mat[i][j] - lo) / (hi - lo + 1e-6);
          const r = Math.floor(255 * t);
          const g = Math.floor(255 * (1 - t));
          const b = 80;
          d[idx++] = r; d[idx++] = g; d[idx++] = b; d[idx++] = 255;
        }}
      }}
      const off = document.createElement('canvas');
      off.width = T; off.height = T;
      off.getContext('2d').putImageData(img, 0, 0);
      ctx.imageSmoothingEnabled = false;
      ctx.clearRect(0, 0, cnv.width, cnv.height);
      ctx.drawImage(off, 0, 0, cnv.width, cnv.height);
    }}

    // Initial UI assembly
    if (names.length) {{
      currentName = names[0];
      initSelectors();
    }} else {{
      meta.textContent = 'No attention found in trace.';
    }}

    layerSel.addEventListener('change', render);
    headSel.addEventListener('change', render);
    scaleInput.addEventListener('change', render);
  </script>
</body>
</html>
"""

    with open(path, "w", encoding="utf-8") as f:
        f.write(html)

def export_comparison_html(diff: "TraceDiff", path: str) -> str:
    import json
    from typing import TYPE_CHECKING
    if TYPE_CHECKING:
        from .compare import TraceDiff

    summary = diff.summary()
    layer_diffs = diff.to_dict()["layer_diffs"]

    data_json = json.dumps(layer_diffs)
    summary_json = json.dumps(summary)

    html = f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8" />
  <title>vizflow Comparison: {summary['name_before']} vs {summary['name_after']}</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
      margin: 0;
      padding: 20px;
      background: #f5f5f5;
    }}
    .container {{ max-width: 1400px; margin: 0 auto; }}
    h1 {{ color: #333; margin-bottom: 8px; }}
    .summary {{
      background: white;
      padding: 20px;
      border-radius: 8px;
      box-shadow: 0 2px 4px rgba(0,0,0,0.1);
      margin-bottom: 20px;
    }}
    .summary-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
      gap: 16px;
      margin-top: 16px;
    }}
    .summary-item {{
      padding: 12px;
      background: #f9f9f9;
      border-radius: 4px;
    }}
    .summary-item label {{ font-size: 12px; color: #666; display: block; margin-bottom: 4px; }}
    .summary-item .value {{ font-size: 20px; font-weight: 600; color: #333; }}
    .summary-item .delta {{ font-size: 14px; margin-top: 4px; }}
    .delta.positive {{ color: #d32f2f; }}
    .delta.negative {{ color: #388e3c; }}
    .delta.neutral {{ color: #757575; }}

    .controls {{
      background: white;
      padding: 16px;
      border-radius: 8px;
      box-shadow: 0 2px 4px rgba(0,0,0,0.1);
      margin-bottom: 20px;
      display: flex;
      gap: 12px;
      flex-wrap: wrap;
      align-items: center;
    }}
    .controls input, .controls select {{
      padding: 8px 12px;
      border: 1px solid #ddd;
      border-radius: 4px;
      font-size: 14px;
    }}
    .controls input[type="text"] {{ min-width: 250px; }}

    table {{
      width: 100%;
      background: white;
      border-radius: 8px;
      box-shadow: 0 2px 4px rgba(0,0,0,0.1);
      border-collapse: collapse;
      overflow: hidden;
    }}
    thead {{
      background: #f5f5f5;
      position: sticky;
      top: 0;
      z-index: 10;
    }}
    th {{
      padding: 12px;
      text-align: left;
      font-weight: 600;
      font-size: 13px;
      color: #555;
      border-bottom: 2px solid #e0e0e0;
      cursor: pointer;
      user-select: none;
    }}
    th:hover {{ background: #eeeeee; }}
    td {{
      padding: 10px 12px;
      border-bottom: 1px solid #f0f0f0;
      font-size: 13px;
    }}
    tr:hover {{ background: #fafafa; }}
    .status-badge {{
      display: inline-block;
      padding: 2px 8px;
      border-radius: 12px;
      font-size: 11px;
      font-weight: 600;
      text-transform: uppercase;
    }}
    .status-common {{ background: #e3f2fd; color: #1976d2; }}
    .status-added {{ background: #e8f5e9; color: #388e3c; }}
    .status-removed {{ background: #ffebee; color: #d32f2f; }}
    .status-modified {{ background: #fff3e0; color: #f57c00; }}
    .num {{ font-family: 'SF Mono', 'Monaco', 'Consolas', monospace; text-align: right; }}
    .pct {{ font-size: 12px; color: #666; margin-left: 4px; }}
    .pct.up {{ color: #d32f2f; }}
    .pct.down {{ color: #388e3c; }}
  </style>
</head>
<body>
  <div class="container">
    <h1>Trace Comparison</h1>
    <p style="color: #666; margin-top: 0;">
      <strong>{summary['name_before']}</strong> → <strong>{summary['name_after']}</strong>
    </p>

    <div class="summary">
      <h3 style="margin-top: 0;">Summary</h3>
      <div class="summary-grid" id="summaryGrid"></div>
    </div>

    <div class="controls">
      <input type="text" id="search" placeholder="Search layers..." />
      <select id="filterStatus">
        <option value="all">All Status</option>
        <option value="common">Common</option>
        <option value="modified">Modified</option>
        <option value="added">Added</option>
        <option value="removed">Removed</option>
      </select>
      <select id="filterMetric">
        <option value="all">All Changes</option>
        <option value="time_significant">Timing >5%</option>
        <option value="params_changed">Params Changed</option>
        <option value="shape_changed">Shape Changed</option>
      </select>
      <button id="resetBtn" style="padding: 8px 16px; border: 1px solid #ddd; border-radius: 4px; background: white; cursor: pointer;">
        Reset Filters
      </button>
    </div>

    <table>
      <thead>
        <tr>
          <th data-sort="name">Layer Name</th>
          <th data-sort="status">Status</th>
          <th data-sort="type_before">Type</th>
          <th data-sort="forward_time_pct_change" class="num">Time Δ%</th>
          <th data-sort="forward_time_delta" class="num">Time Δ (ms)</th>
          <th data-sort="num_params_delta" class="num">Params Δ</th>
          <th class="num">Before</th>
          <th class="num">After</th>
        </tr>
      </thead>
      <tbody id="tableBody"></tbody>
    </table>
  </div>

  <script>
    const data = {data_json};
    const summary = {summary_json};
    let filteredData = [...data];
    let sortColumn = null;
    let sortAsc = true;

    function renderSummary() {{
      const grid = document.getElementById('summaryGrid');
      const items = [
        {{
          label: 'Layers',
          value: `${{summary.num_common_layers + summary.num_added_layers + summary.num_removed_layers}}`,
          delta: `+${{summary.num_added_layers}} −${{summary.num_removed_layers}} ~${{summary.num_modified_layers}}`
        }},
        {{
          label: 'Total Time',
          value: `${{summary.total_forward_time_ms_after.toFixed(2)}} ms`,
          delta: summary.total_forward_time_delta_ms,
          pct: summary.total_forward_time_pct_change
        }},
        {{
          label: 'Total Params',
          value: summary.total_params_after.toLocaleString(),
          delta: summary.total_params_delta
        }},
        {{
          label: 'Trainable Params',
          value: summary.trainable_params_after.toLocaleString(),
          delta: summary.trainable_params_delta
        }},
      ];

      grid.innerHTML = items.map(item => {{
        let deltaHTML = '';
        if (item.delta !== undefined && item.delta !== null) {{
          const deltaVal = typeof item.delta === 'string' ? item.delta : item.delta.toFixed(2);
          const pctStr = item.pct ? ` (${{item.pct > 0 ? '+' : ''}}${{item.pct.toFixed(1)}}%)` : '';
          const deltaClass = typeof item.delta === 'number' ?
            (item.delta > 0 ? 'positive' : item.delta < 0 ? 'negative' : 'neutral') : 'neutral';
          deltaHTML = `<div class="delta ${{deltaClass}}">${{typeof item.delta === 'number' && item.delta > 0 ? '+' : ''}}${{deltaVal}}${{pctStr}}</div>`;
        }}
        return `
          <div class="summary-item">
            <label>${{item.label}}</label>
            <div class="value">${{item.value}}</div>
            ${{deltaHTML}}
          </div>
        `;
      }}).join('');
    }}

    function renderTable() {{
      const tbody = document.getElementById('tableBody');
      tbody.innerHTML = filteredData.map(row => {{
        const statusClass = `status-${{row.status}}`;
        const typeDisplay = row.type_changed ?
          `${{row.type_before || '?'}} → ${{row.type_after || '?'}}` :
          (row.type_after || row.type_before || '?');

        const timePct = row.forward_time_pct_change != null ?
          `<span class="pct ${{row.forward_time_pct_change > 0 ? 'up' : 'down'}}">${{row.forward_time_pct_change > 0 ? '+' : ''}}${{row.forward_time_pct_change.toFixed(1)}}%</span>` :
          '—';

        const timeDelta = row.forward_time_delta != null ?
          `${{row.forward_time_delta > 0 ? '+' : ''}}${{row.forward_time_delta.toFixed(2)}}` :
          '—';

        const paramsDelta = row.num_params_delta != null ?
          `${{row.num_params_delta > 0 ? '+' : ''}}${{row.num_params_delta.toLocaleString()}}` :
          '—';

        const timeBefore = row.forward_time_ms_before != null ? row.forward_time_ms_before.toFixed(2) : '—';
        const timeAfter = row.forward_time_ms_after != null ? row.forward_time_ms_after.toFixed(2) : '—';

        return `
          <tr>
            <td><code style="font-size: 12px;">${{row.name}}</code></td>
            <td><span class="status-badge ${{statusClass}}">${{row.status}}</span></td>
            <td>${{typeDisplay}}</td>
            <td class="num">${{timePct}}</td>
            <td class="num">${{timeDelta}}</td>
            <td class="num">${{paramsDelta}}</td>
            <td class="num">${{timeBefore}}</td>
            <td class="num">${{timeAfter}}</td>
          </tr>
        `;
      }}).join('');
    }}

    function applyFilters() {{
      const search = document.getElementById('search').value.toLowerCase();
      const status = document.getElementById('filterStatus').value;
      const metric = document.getElementById('filterMetric').value;

      filteredData = data.filter(row => {{
        // Search
        if (search && !row.name.toLowerCase().includes(search)) return false;

        // Status
        if (status !== 'all' && row.status !== status) return false;

        // Metric filters
        if (metric === 'time_significant') {{
          if (!row.forward_time_pct_change || Math.abs(row.forward_time_pct_change) < 5) return false;
        }} else if (metric === 'params_changed') {{
          if (!row.num_params_delta || row.num_params_delta === 0) return false;
        }} else if (metric === 'shape_changed') {{
          if (!row.input_shape_changed && !row.output_shape_changed) return false;
        }}

        return true;
      }});

      if (sortColumn) {{
        sortData();
      }}
      renderTable();
    }}

    function sortData() {{
      filteredData.sort((a, b) => {{
        let valA = a[sortColumn];
        let valB = b[sortColumn];

        // Handle nulls
        if (valA == null) valA = sortAsc ? Infinity : -Infinity;
        if (valB == null) valB = sortAsc ? Infinity : -Infinity;

        if (typeof valA === 'string') {{
          return sortAsc ? valA.localeCompare(valB) : valB.localeCompare(valA);
        }}
        return sortAsc ? (valA - valB) : (valB - valA);
      }});
    }}

    // Event listeners
    document.getElementById('search').addEventListener('input', applyFilters);
    document.getElementById('filterStatus').addEventListener('change', applyFilters);
    document.getElementById('filterMetric').addEventListener('change', applyFilters);
    document.getElementById('resetBtn').addEventListener('click', () => {{
      document.getElementById('search').value = '';
      document.getElementById('filterStatus').value = 'all';
      document.getElementById('filterMetric').value = 'all';
      applyFilters();
    }});

    document.querySelectorAll('th[data-sort]').forEach(th => {{
      th.addEventListener('click', () => {{
        const col = th.dataset.sort;
        if (sortColumn === col) {{
          sortAsc = !sortAsc;
        }} else {{
          sortColumn = col;
          sortAsc = true;
        }}
        sortData();
        renderTable();
      }});
    }});

    // Initial render
    renderSummary();
    renderTable();
  </script>
</body>
</html>"""

    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
