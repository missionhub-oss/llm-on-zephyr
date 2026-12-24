# SPDX-License-Identifier: Apache-2.0

import html
import json
from collections import defaultdict
from dataclasses import asdict

from .metrics import ComparisonReport, PipelineReport, us
from .parser import Event, TRACKS


def to_chrome_trace(events: list[Event], include_counters: bool = True) -> dict:
    lanes: dict[int, list[int]] = defaultdict(list)
    output: list[dict] = [
        {"ph": "M", "name": "process_name", "pid": 1, "args": {"name": "zLLM RK3588 Pipeline"}}
    ]
    ordered = sorted(events, key=lambda e: (e.start, e.end))
    for ev in ordered:
        # Concurrent workers need separate lanes for overlapping spans.
        ends = lanes[ev.track]
        lane = next((i for i, end in enumerate(ends) if end <= ev.start), len(ends))
        tid = ev.track + lane * len(TRACKS)
        if lane == len(ends):
            ends.append(0)
            output.append(
                {
                    "ph": "M",
                    "name": "thread_name",
                    "pid": 1,
                    "tid": tid,
                    "args": {"name": f"{TRACKS[ev.track]} {lane}"},
                }
            )
        ends[lane] = ev.end
        item = {
            "name": ev.op,
            "cat": TRACKS[ev.track],
            "pid": 1,
            "tid": tid,
            "ts": us(ev.start),
            "args": {"layer": ev.layer, "arg": ev.arg},
        }
        if ev.start == ev.end:
            item.update(ph="i", s="t")
        else:
            item.update(ph="X", dur=us(ev.end - ev.start))
        output.append(item)

    if include_counters and ordered:
        edges: list[tuple[int, int, int]] = []
        for ev in ordered:
            if ev.end > ev.start and ev.track in (0, 1):
                edges.append((ev.start, 1, ev.track))
                edges.append((ev.end, -1, ev.track))
        edges.sort()
        active = [0, 0]
        i = 0
        while i < len(edges):
            now = edges[i][0]
            while i < len(edges) and edges[i][0] == now:
                active[edges[i][2]] += edges[i][1]
                i += 1
            output.append(
                {
                    "ph": "C",
                    "name": "Pipeline Activity",
                    "pid": 1,
                    "ts": us(now),
                    "args": {
                        "npu_active": 1 if active[0] > 0 else 0,
                        "cpu_workers": active[1],
                    },
                }
            )

    return {"traceEvents": output, "displayTimeUnit": "us"}


def to_json_report(report: PipelineReport) -> dict:
    avg = report.aggregate_step()
    return {
        "source": report.source,
        "mode": report.mode,
        "total_events": report.total_events,
        "complete_steps": report.complete_steps,
        "overwritten_events": report.overwritten_events,
        "decode_tps": report.decode_tps,
        "aggregate": asdict(avg) if avg else None,
        "steps": [asdict(s) for s in report.steps],
        "top_gaps": [
            {
                "duration_us": round(g.duration_us, 3),
                "step": g.step,
                "at_us": round(g.at_us, 3),
                "left_op": g.left_op,
                "left_layer": g.left_layer,
                "right_op": g.right_op,
                "right_layer": g.right_layer,
                "covered_us": {k: round(v, 3) for k, v in g.covered_us.items()},
            }
            for g in report.top_gaps
        ],
        "op_stats": [asdict(s) for s in report.op_stats],
        "layer_stats": [asdict(s) for s in report.layer_stats],
    }


def _layer_name(layer: int) -> str:
    if layer == 255:
        return "global"
    return f"L{layer}"


def to_markdown(report: PipelineReport, include_layers: bool = False) -> str:
    lines: list[str] = [f"# RK3588 RKNPU Pipeline Profile: `{report.source}`", ""]
    avg = report.aggregate_step()
    if avg:
        lines.extend(
            [
                "| Metric | Value |",
                "| :--- | ---: |",
                f"| Capture Mode | `{report.mode}` ({report.total_events} events) |",
                f"| NPU Active | {avg.npu_active_us:.3f} us ({avg.npu_util_pct:.2f}%) |",
                f"| Pipeline Bubble | {avg.bubble_us:.3f} us ({avg.bubble_pct:.2f}%) |",
                f"| CPU Overlap | {avg.cpu_overlap_us:.3f} us |",
            ]
        )
        if report.decode_tps is not None:
            lines.append(f"| Decode Throughput | {report.decode_tps:.2f} tok/s |")
        lines.append("")

    if report.steps:
        lines.extend(
            [
                "## Step Summary",
                "",
                "| Step | Partial | NPU Active (us) | Bubble (us) | Bubble % | NPU Util % | CPU Overlap (us) |",
                "| :--- | :---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for s in report.steps:
            lines.append(
                f"| `{s.label}` | {'yes' if s.partial else 'no'} | {s.npu_active_us:.3f} | "
                f"{s.bubble_us:.3f} | {s.bubble_pct:.2f}% | {s.npu_util_pct:.2f}% | {s.cpu_overlap_us:.3f} |"
            )
        lines.append("")

    if avg and avg.gap_us:
        lines.extend(
            [
                "## Bubble Attribution (Per-Step Average)",
                "",
                "| Operation | Gap Coverage (us) |",
                "| :--- | ---: |",
            ]
        )
        for op_name, val in avg.gap_us.items():
            lines.append(f"| `{op_name}` | {val:.3f} |")
        lines.append("")

    if report.op_stats:
        lines.extend(
            [
                "## Operation Breakdown",
                "",
                "| Track | Op | Count | Total (us) | Avg (us) | P50 (us) | P95 (us) | Max (us) | Share |",
                "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for s in report.op_stats:
            lines.append(
                f"| {s.track} | `{s.op}` | {s.count} | {s.total_us:.3f} | {s.avg_us:.3f} | "
                f"{s.p50_us:.3f} | {s.p95_us:.3f} | {s.max_us:.3f} | {s.share_pct:.2f}% |"
            )
        lines.append("")

    if include_layers and report.layer_stats:
        lines.extend(
            [
                "## Per-Layer Breakdown",
                "",
                "| Layer | NPU (us) | CPU (us) | DMA (us) | Bubble (us) | NPU Util % | Events |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for ls in report.layer_stats:
            lines.append(
                f"| `{_layer_name(ls.layer)}` | {ls.npu_us:.3f} | {ls.cpu_us:.3f} | {ls.dma_us:.3f} | "
                f"{ls.bubble_us:.3f} | {ls.npu_util_pct:.2f}% | {ls.event_count} |"
            )
        lines.append("")

    if report.top_gaps:
        lines.extend(
            [
                f"## Top {len(report.top_gaps)} Inter-NPU Bubbles",
                "",
                "| Rank | Duration (us) | Step | Transition | Covered Ops (us) |",
                "| ---: | ---: | :--- | :--- | :--- |",
            ]
        )
        for rank, g in enumerate(report.top_gaps, 1):
            cov = ", ".join(
                f"`{k}`={v:.2f}" for k, v in sorted(g.covered_us.items(), key=lambda kv: -kv[1])
            )
            lines.append(
                f"| {rank} | {g.duration_us:.3f} | `{g.step}` | "
                f"`{g.left_op}[{g.left_layer}] -> {g.right_op}[{g.right_layer}]` | {cov} |"
            )
        lines.append("")

    return "\n".join(lines)


def _fmt_delta(val: float, unit: str = "") -> str:
    sign = "+" if val > 0 else ""
    return f"{sign}{val:.3f}{unit}"


def compare_to_markdown(diff: ComparisonReport) -> str:
    lines = [
        "# RK3588 RKNPU Pipeline A/B Comparison",
        "",
        f"- Baseline: `{diff.baseline}`",
        f"- Candidate: `{diff.candidate}`",
        "",
        "| Metric | Baseline | Candidate | Delta |",
        "| :--- | ---: | ---: | ---: |",
        f"| NPU Active (us) | {diff.base_avg.npu_active_us:.3f} | {diff.cand_avg.npu_active_us:.3f} | {_fmt_delta(diff.npu_active_delta_us)} |",
        f"| Bubble (us) | {diff.base_avg.bubble_us:.3f} | {diff.cand_avg.bubble_us:.3f} | {_fmt_delta(diff.bubble_delta_us)} |",
        f"| Bubble % | {diff.base_avg.bubble_pct:.2f}% | {diff.cand_avg.bubble_pct:.2f}% | {diff.bubble_pct_delta:+.2f}% |",
        f"| NPU Util % | {diff.base_avg.npu_util_pct:.2f}% | {diff.cand_avg.npu_util_pct:.2f}% | {diff.npu_util_pct_delta:+.2f}% |",
        f"| CPU Overlap (us) | {diff.base_avg.cpu_overlap_us:.3f} | {diff.cand_avg.cpu_overlap_us:.3f} | {_fmt_delta(diff.cpu_overlap_delta_us)} |",
        "",
    ]

    if diff.gap_deltas:
        lines.extend(
            [
                "## Bubble Attribution Delta",
                "",
                "| Operation | Baseline (us) | Candidate (us) | Delta (us) | Delta % |",
                "| :--- | ---: | ---: | ---: | ---: |",
            ]
        )
        for d in diff.gap_deltas:
            pct = f"{d.delta_pct:+.1f}%" if d.delta_pct is not None else "new"
            lines.append(
                f"| `{d.op}` | {d.base_us:.3f} | {d.cand_us:.3f} | {_fmt_delta(d.delta_us)} | {pct} |"
            )
        lines.append("")

    if diff.op_deltas:
        lines.extend(
            [
                "## Operation Time Delta",
                "",
                "| Track:Op | Baseline (us) | Candidate (us) | Delta (us) | Delta % |",
                "| :--- | ---: | ---: | ---: | ---: |",
            ]
        )
        for d in diff.op_deltas[:20]:
            pct = f"{d.delta_pct:+.1f}%" if d.delta_pct is not None else "new"
            lines.append(
                f"| `{d.op}` | {d.base_us:.3f} | {d.cand_us:.3f} | {_fmt_delta(d.delta_us)} | {pct} |"
            )
        lines.append("")

    return "\n".join(lines)


def to_html_timeline(events: list[Event], report: PipelineReport) -> str:
    if not events:
        raise ValueError("HTML timeline requires TR event records")

    ordered = sorted(events, key=lambda e: (e.start, e.end))
    t0 = ordered[0].start
    lanes: dict[int, list[int]] = defaultdict(list)
    lane_names: list[dict] = []
    lane_index: dict[tuple[int, int], int] = {}
    spans: list[list] = []

    for ev in ordered:
        if ev.op in ("step_begin", "step_end"):
            continue
        ends = lanes[ev.track]
        sub = next((i for i, end in enumerate(ends) if end <= ev.start), len(ends))
        if sub == len(ends):
            ends.append(0)
        ends[sub] = ev.end
        key = (ev.track, sub)
        if key not in lane_index:
            lane_index[key] = len(lane_names)
            lane_names.append({"track": ev.track, "label": f"{TRACKS[ev.track]} {sub}"})
        spans.append(
            [
                round(us(ev.start - t0), 3),
                round(us(ev.end - ev.start), 3),
                lane_index[key],
                ev.track,
                ev.op,
                ev.layer,
                ev.arg,
            ]
        )

    payload = {
        "source": report.source,
        "lanes": lane_names,
        "spans": spans,
        "report": to_json_report(report),
    }
    encoded = json.dumps(payload).replace("</", "<\\/")
    title = html.escape(f"zLLM RKNPU Pipeline Trace — {report.source}")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{title}</title>
<style>
:root {{
  --bg: #0f1117; --panel: #161b22; --line: #2a313c;
  --ink: #e6edf3; --muted: #8b949e; --accent: #f97316;
  --npu: #22c55e; --cpu: #3b82f6; --dma: #eab308;
}}
* {{ box-sizing: border-box; }}
body {{ margin: 0; font: 13px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: var(--bg); color: var(--ink); }}
header {{ padding: 14px 20px; border-bottom: 1px solid var(--line); display: flex; flex-wrap: wrap; gap: 12px; align-items: baseline; justify-content: space-between; }}
h1 {{ margin: 0; font-size: 16px; }}
.sub {{ color: var(--muted); font-family: ui-monospace, SFMono-Regular, monospace; font-size: 12px; }}
main {{ padding: 16px 20px 32px; display: grid; gap: 16px; }}
.kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 10px; }}
.kpi {{ background: var(--panel); border: 1px solid var(--line); padding: 10px 12px; border-radius: 6px; }}
.kpi .k {{ color: var(--muted); font-size: 11px; text-transform: uppercase; }}
.kpi .v {{ font-size: 18px; font-weight: 700; margin-top: 2px; font-variant-numeric: tabular-nums; }}
.card {{ background: var(--panel); border: 1px solid var(--line); border-radius: 6px; padding: 12px; }}
.card h2 {{ margin: 0 0 10px; font-size: 13px; color: var(--ink); }}
.toolbar {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 8px; }}
button, select {{ background: #21262d; color: var(--ink); border: 1px solid var(--line); padding: 4px 10px; border-radius: 4px; cursor: pointer; font-size: 12px; }}
button:hover {{ border-color: var(--accent); }}
.legend {{ display: inline-flex; gap: 10px; margin-left: auto; font-size: 12px; color: var(--muted); }}
.dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 4px; vertical-align: middle; }}
#timeline-wrap {{ position: relative; overflow: hidden; border: 1px solid var(--line); border-radius: 4px; background: #0b0e14; }}
canvas {{ display: block; width: 100%; cursor: grab; }}
canvas:active {{ cursor: grabbing; }}
#tip {{ position: fixed; pointer-events: none; background: #1c2128; border: 1px solid var(--accent); padding: 6px 8px; border-radius: 4px; font: 12px/1.4 ui-monospace, monospace; display: none; z-index: 20; white-space: pre; }}
.grid2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 16px; }}
table {{ width: 100%; border-collapse: collapse; font-size: 12px; font-variant-numeric: tabular-nums; }}
th, td {{ text-align: right; padding: 5px 8px; border-bottom: 1px solid var(--line); }}
th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) {{ text-align: left; }}
th {{ color: var(--muted); font-weight: 600; }}
code {{ font-family: ui-monospace, SFMono-Regular, monospace; }}
</style>
</head>
<body>
<header>
  <h1>zLLM RK3588 RKNPU Pipeline Profiler</h1>
  <span class="sub" id="src"></span>
</header>
<main>
  <section class="kpis" id="kpis"></section>
  <section class="card">
    <h2>Interactive Timeline (Wheel to zoom, Drag to pan)</h2>
    <div class="toolbar">
      <button id="zoom-in">Zoom +</button>
      <button id="zoom-out">Zoom -</button>
      <button id="reset">Reset</button>
      <select id="layer-filter"><option value="all">All Layers</option></select>
      <span class="legend">
        <span><i class="dot" style="background:var(--npu)"></i>NPU</span>
        <span><i class="dot" style="background:var(--cpu)"></i>CPU</span>
        <span><i class="dot" style="background:var(--dma)"></i>DMA/Cache</span>
      </span>
    </div>
    <div id="timeline-wrap"><canvas id="cv"></canvas></div>
  </section>
  <section class="grid2">
    <div class="card">
      <h2>Operation Breakdown</h2>
      <table id="op-tbl"><thead><tr><th>Track</th><th>Op</th><th>Count</th><th>Total us</th><th>Avg us</th><th>P95 us</th><th>Share</th></tr></thead><tbody></tbody></table>
    </div>
    <div class="card">
      <h2>Top Inter-NPU Bubbles</h2>
      <table id="gap-tbl"><thead><tr><th>Rank</th><th>Transition</th><th>Step</th><th>Gap us</th><th>Attribution</th></tr></thead><tbody></tbody></table>
    </div>
  </section>
</main>
<div id="tip"></div>
<script>
const DATA = {encoded};
const COLORS = ["#22c55e", "#3b82f6", "#eab308"];
document.getElementById("src").textContent = DATA.source + " · " + DATA.spans.length + " spans";

const agg = DATA.report.aggregate;
if (agg) {{
  const cards = [
    ["NPU Active", agg.npu_active_us.toFixed(1) + " us"],
    ["NPU Utilization", agg.npu_util_pct.toFixed(2) + "%"],
    ["Pipeline Bubble", agg.bubble_us.toFixed(1) + " us (" + agg.bubble_pct.toFixed(2) + "%)"],
    ["CPU Overlap", agg.cpu_overlap_us.toFixed(1) + " us"],
  ];
  if (DATA.report.decode_tps != null) cards.push(["Decode Speed", DATA.report.decode_tps.toFixed(2) + " tok/s"]);
  const root = document.getElementById("kpis");
  for (const [k, v] of cards) {{
    const el = document.createElement("div");
    el.className = "kpi";
    el.innerHTML = `<div class="k">${{k}}</div><div class="v">${{v}}</div>`;
    root.appendChild(el);
  }}
}}

const opBody = document.querySelector("#op-tbl tbody");
for (const s of DATA.report.op_stats) {{
  const tr = document.createElement("tr");
  tr.innerHTML = `<td>${{s.track}}</td><td><code>${{s.op}}</code></td><td>${{s.count}}</td><td>${{s.total_us.toFixed(2)}}</td><td>${{s.avg_us.toFixed(2)}}</td><td>${{s.p95_us.toFixed(2)}}</td><td>${{s.share_pct.toFixed(1)}}%</td>`;
  opBody.appendChild(tr);
}}

const gapBody = document.querySelector("#gap-tbl tbody");
DATA.report.top_gaps.forEach((g, idx) => {{
  const tr = document.createElement("tr");
  const cov = Object.entries(g.covered_us).sort((a,b) => b[1]-a[1]).map(([k,v]) => `${{k}}=${{v.toFixed(1)}}`).join(" ");
  tr.innerHTML = `<td>${{idx+1}}</td><td><code>${{g.left_op}}[${{g.left_layer}}] -> ${{g.right_op}}[${{g.right_layer}}]</code></td><td>${{g.step}}</td><td>${{g.duration_us.toFixed(2)}}</td><td><code>${{cov}}</code></td>`;
  gapBody.appendChild(tr);
}});

const layers = [...new Set(DATA.spans.map(s => s[5]))].sort((a,b) => a - b);
const layerSel = document.getElementById("layer-filter");
for (const l of layers) {{
  const opt = document.createElement("option");
  opt.value = String(l);
  opt.textContent = l === 255 ? "Global" : "Layer " + l;
  layerSel.appendChild(opt);
}}

const cv = document.getElementById("cv");
const ctx = cv.getContext("2d");
const tip = document.getElementById("tip");
const LABEL_W = 86, ROW_H = 26, TOP_H = 24;
const maxT = Math.max(1, ...DATA.spans.map(s => s[0] + s[1]));
let viewStart = 0, viewEnd = maxT, filterLayer = "all";

function resize() {{
  const w = cv.parentElement.clientWidth;
  const h = TOP_H + DATA.lanes.length * ROW_H + 10;
  const dpr = window.devicePixelRatio || 1;
  cv.width = Math.floor(w * dpr);
  cv.height = Math.floor(h * dpr);
  cv.style.height = h + "px";
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  draw();
}}

function draw() {{
  const w = cv.parentElement.clientWidth;
  const h = TOP_H + DATA.lanes.length * ROW_H + 10;
  ctx.fillStyle = "#0b0e14";
  ctx.fillRect(0, 0, w, h);
  const plotW = Math.max(1, w - LABEL_W - 10);
  const spanT = Math.max(1e-3, viewEnd - viewStart);

  ctx.strokeStyle = "#1f2630";
  ctx.fillStyle = "#8b949e";
  ctx.font = "11px ui-monospace, monospace";
  for (let i = 0; i <= 6; i++) {{
    const t = viewStart + (spanT * i) / 6;
    const x = LABEL_W + (plotW * i) / 6;
    ctx.beginPath(); ctx.moveTo(x, TOP_H); ctx.lineTo(x, h); ctx.stroke();
    ctx.fillText(t.toFixed(1) + " us", x + 3, 15);
  }}

  DATA.lanes.forEach((lane, i) => {{
    const y = TOP_H + i * ROW_H;
    ctx.fillStyle = "#c9d1d9";
    ctx.fillText(lane.label, 8, y + 17);
    ctx.strokeStyle = "#1a2029";
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
  }});

  for (const s of DATA.spans) {{
    if (filterLayer !== "all" && String(s[5]) !== filterLayer) continue;
    const [st, dur, lane, trk, op] = s;
    if (st + dur < viewStart || st > viewEnd) continue;
    const x0 = LABEL_W + ((st - viewStart) / spanT) * plotW;
    const bw = Math.max(1.5, (dur / spanT) * plotW);
    const y = TOP_H + lane * ROW_H + 4;
    ctx.fillStyle = COLORS[trk] || "#94a3b8";
    ctx.fillRect(x0, y, bw, ROW_H - 8);
    if (bw > 38) {{
      ctx.fillStyle = "#0b0e14";
      ctx.fillText(op, x0 + 3, y + 13, bw - 6);
    }}
  }}
}}

function zoom(factor, anchorRatio) {{
  const span = viewEnd - viewStart;
  const next = Math.max(2, Math.min(maxT, span * factor));
  const anchor = viewStart + span * anchorRatio;
  viewStart = Math.max(0, anchor - next * anchorRatio);
  viewEnd = Math.min(maxT, viewStart + next);
  draw();
}}

document.getElementById("zoom-in").onclick = () => zoom(0.6, 0.5);
document.getElementById("zoom-out").onclick = () => zoom(1.6, 0.5);
document.getElementById("reset").onclick = () => {{ viewStart = 0; viewEnd = maxT; draw(); }};
layerSel.onchange = () => {{ filterLayer = layerSel.value; draw(); }};

let dragging = false, dragX = 0, dragStart = 0, dragEnd = 0;
cv.addEventListener("mousedown", e => {{ dragging = true; dragX = e.clientX; dragStart = viewStart; dragEnd = viewEnd; }});
window.addEventListener("mouseup", () => {{ dragging = false; }});
window.addEventListener("mousemove", e => {{
  const rect = cv.getBoundingClientRect();
  const plotW = Math.max(1, rect.width - LABEL_W - 10);
  if (dragging) {{
    const dx = e.clientX - dragX;
    const shift = -(dx / plotW) * (dragEnd - dragStart);
    const span = dragEnd - dragStart;
    viewStart = Math.max(0, Math.min(maxT - span, dragStart + shift));
    viewEnd = viewStart + span;
    draw();
    return;
  }}
  if (e.target !== cv) {{ tip.style.display = "none"; return; }}
  const mx = e.clientX - rect.left, my = e.clientY - rect.top;
  const lane = Math.floor((my - TOP_H) / ROW_H);
  if (mx < LABEL_W || lane < 0 || lane >= DATA.lanes.length) {{ tip.style.display = "none"; return; }}
  const t = viewStart + ((mx - LABEL_W) / plotW) * (viewEnd - viewStart);
  const hit = DATA.spans.find(s => s[2] === lane && (filterLayer === "all" || String(s[5]) === filterLayer) && t >= s[0] && t <= s[0] + Math.max(s[1], (viewEnd - viewStart) * 0.004));
  if (!hit) {{ tip.style.display = "none"; return; }}
  tip.style.display = "block";
  tip.style.left = (e.clientX + 12) + "px";
  tip.style.top = (e.clientY + 12) + "px";
  tip.textContent = `${{hit[4]}} (L${{hit[5]}})\\nstart: ${{hit[0]}} us\\ndur:   ${{hit[1]}} us\\narg:   ${{hit[6]}}`;
}});
cv.addEventListener("wheel", e => {{
  e.preventDefault();
  const rect = cv.getBoundingClientRect();
  const plotW = Math.max(1, rect.width - LABEL_W - 10);
  const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left - LABEL_W) / plotW));
  zoom(e.deltaY > 0 ? 1.25 : 0.8, ratio);
}}, {{ passive: false }});
window.addEventListener("resize", resize);
resize();
</script>
</body>
</html>
"""
