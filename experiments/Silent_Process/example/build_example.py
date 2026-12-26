#!/usr/bin/env python3
"""
Build the step-by-step pruning example (animated SVG and interactive page).

The example is the one used in the paper to compare the original redundant-node
rule with timestamp-based pruning. Three processes, epsilon = 2, D = 2:

    p1 executes alpha_i with timestamp 8i - 4
    p2 executes beta_i  with timestamp 8i - 3
    p3 executes gamma_i with timestamp 8i - 2, or is idle        (i = 1, 2, 3)

The script runs PROVE three times and records the sliding window graph after
every processed event:

    (b) original rule, p3 executes gamma_1, gamma_2, gamma_3
    (c) original rule, p3 idle
    (d) timestamp-based pruning, p3 idle

Nothing in the drawings is hand-written: the nodes, the removed nodes and the
maximal frontier are read from the graph that PROVE builds. To observe the
graph, the script wraps three methods of ``SlidingWindowGraph`` while it runs.

Usage (from the project root, with the virtual environment active):
    python experiments/Silent_Process/example/build_example.py

Output, next to this script:
    pruning_example.svg    animated, loops through the steps (shown in the README)
    pruning_example.html   interactive: step forward and back, or play
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Dict, List, Set, Tuple

from prove.core.monitor import EPLTLMonitor
from prove.core.sliding_window import SlidingWindowGraph

HERE = Path(__file__).resolve().parent
ROUNDS = 3
EPSILON = 2.0
SLACK = 2.0  # the bound D on the reporting delay
PROCS = ("P1", "P2", "P3")
ORDER = [f"{p}{i}" for i in range(1, ROUNDS + 1) for p in "abc"]
TIME = {f"a{i}": 8 * i - 4 for i in range(1, ROUNDS + 1)}
TIME.update({f"b{i}": 8 * i - 3 for i in range(1, ROUNDS + 1)})
TIME.update({f"c{i}": 8 * i - 2 for i in range(1, ROUNDS + 1)})
GREEK = {"a": "α", "b": "β", "c": "γ"}
SUB = "₀₁₂₃₄₅₆₇₈₉"

Step = Dict[str, object]


def write_trace(path: Path, p3_active: bool) -> None:
    rows = [
        "# system_processes: P1|P2|P3",
        "eid,processes,vc,timestamp,props,event_type,msg_partner",
    ]
    for index, proc in enumerate(PROCS):
        clock = ";".join(f"{q}:{int(q == proc)}" for q in PROCS)
        rows.append(f"i{proc},{proc},{clock},0.0,,local,")
    for eid in ORDER:
        column = "abc".index(eid[0])
        if column == 2 and not p3_active:
            continue
        clock = ";".join(
            f"{q}:{int(eid[1:]) + 1 if n == column else 0}" for n, q in enumerate(PROCS)
        )
        rows.append(f"{eid},{PROCS[column]},{clock},{TIME[eid]:.1f},{eid},local,")
    path.write_text("\n".join(rows) + "\n")


def count(eid: str) -> int:
    return 0 if eid.startswith("i") else int(eid[1:])


def name(node) -> str:
    """A node is named by the number of noninitial events of p1, p2, p3 in its cut."""
    return "".join(str(count(node.frontier.process_to_event[p].eid)) for p in PROCS)


def run(trace: Path, prop: Path, pruning: bool) -> Tuple[List[Step], Dict[str, int], bool]:
    """Run PROVE and return the state of the graph after every event of ORDER."""
    snapshots: Dict[str, Step] = {}
    created: List[str] = []
    below_cutoff: List[str] = []
    last = [""]
    originals = (
        SlidingWindowGraph.process_event,
        SlidingWindowGraph.prune_behind,
        SlidingWindowGraph._create_node,
    )

    def take(graph: SlidingWindowGraph) -> None:
        snapshots[last[0]] = {
            "nodes": sorted(name(n) for n in graph.nodes.values()),
            "max": name(graph.nodes[graph.maximal_node_id]),
            "created": list(created),
            "old": list(below_cutoff),
        }

    def create_node(self, frontier):
        node = originals[2](self, frontier)
        created.append(name(node))
        return node

    def process_event(self, event):
        originals[0](self, event)
        last[0] = event.eid
        take(self)

    def prune_behind(self, anchors):
        originals[1](self, anchors)
        for anchor in anchors.values():
            for k in range(1, count(anchor.eid) + 1):
                eid = anchor.eid[0] + str(k)
                if eid not in below_cutoff:
                    below_cutoff.append(eid)
        take(self)  # the pruning is shown with the last event processed before it

    SlidingWindowGraph.process_event = process_event
    SlidingWindowGraph.prune_behind = prune_behind
    SlidingWindowGraph._create_node = create_node
    try:
        monitor = EPLTLMonitor.from_files(
            prop, trace, epsilon=EPSILON, reporting_slack=SLACK, timestamp_pruning=pruning
        )
        result = monitor.run_from_trace()
    finally:
        (
            SlidingWindowGraph.process_event,
            SlidingWindowGraph.prune_behind,
            SlidingWindowGraph._create_node,
        ) = originals

    current: Step = {"nodes": ["000"], "max": "000", "created": ["000"], "old": [], "changed": True}
    steps = [current]
    for eid in ORDER:
        if eid in snapshots:
            current = dict(snapshots[eid], changed=True)
        else:
            current = dict(current, changed=False)
        steps.append(current)
    stats = {
        "created": result.statistics["nodes_created"],
        "removed": result.statistics["nodes_removed"],
        "peak": result.statistics["peak_retained_frontiers"],
    }
    return steps, stats, result.satisfied


# --------------------------------------------------------------------------- #
# Drawing
# --------------------------------------------------------------------------- #
W, H = 900, 1010
BLUE, BLUE_FILL, MAX_FILL = "#1f4e9c", "#e3ebfa", "#aabbee"
GREY, INK, ORANGE = "#9a9a9a", "#1a1a1a", "#c26a00"
DASH = ("", "6 4", "1.5 4")  # edges labelled with events of p1, p2, p3
Y_LANES = (124, 162, 200)
Y_GRAPH = {"b": 370, "c": 610, "d": 830}
X0 = 60


def label(eid: str) -> str:
    return GREEK[eid[0]] + SUB[int(eid[1:])]


def node_xy(panel: str, u: str) -> Tuple[float, float]:
    i, j, k = (int(c) for c in u)
    if panel == "b":
        r = min(i, j, k)
        offset = {
            (0, 0, 0): 0, (1, 0, 0): 1, (0, 0, 1): 0, (0, 1, 0): -1,
            (1, 0, 1): 1, (1, 1, 0): 0, (0, 1, 1): -1,
        }[(i - r, j - r, k - r)]  # fmt: skip
        return X0 + (i + j + k) * 86.0, Y_GRAPH[panel] + offset * 62.0
    return X0 + (i + j) * 129.0, Y_GRAPH[panel] + (i - j) * 50.0


def draw_graph(panel: str, step: Step) -> List[str]:
    out: List[str] = []
    retained: Set[str] = set(step["nodes"])  # type: ignore[arg-type]
    created: Set[str] = set(step["created"])  # type: ignore[arg-type]
    for u in sorted(created):
        for q in range(3):
            digits = list(u)
            digits[q] = str(int(digits[q]) + 1)
            v = "".join(digits)
            if v not in created:
                continue
            (x1, y1), (x2, y2) = node_xy(panel, u), node_xy(panel, v)
            length = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
            ux, uy = (x2 - x1) / length, (y2 - y1) / length
            ends = f'x1="{x1 + ux * 20:.1f}" y1="{y1 + uy * 20:.1f}" x2="{x2 - ux * 22:.1f}" y2="{y2 - uy * 22:.1f}"'
            if u in retained and v in retained:
                dash = f' stroke-dasharray="{DASH[q]}"' if DASH[q] else ""
                out.append(
                    f'<line {ends} stroke="{INK}" stroke-width="1.5"{dash} marker-end="url(#tip)"/>'
                )
            else:
                out.append(f'<line {ends} stroke="#c8c8c8" stroke-width="1"/>')
    for u in sorted(created):
        x, y = node_xy(panel, u)
        text = ",".join(u) if panel == "b" else f"{u[0]},{u[1]}"
        if u not in retained:
            out.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="19" fill="#fff" stroke="{GREY}" stroke-dasharray="4 3"/>'
                f'<text x="{x:.1f}" y="{y + 4:.1f}" class="n" fill="{GREY}">{text}</text>'
            )
        else:
            is_max = u == step["max"]
            out.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="19" fill="{MAX_FILL if is_max else BLUE_FILL}" '
                f'stroke="{BLUE}" stroke-width="{3 if is_max else 1.2}"/>'
                f'<text x="{x:.1f}" y="{y + 4:.1f}" class="n" fill="{INK}">{text}</text>'
            )
    return out


def time_x(t: float) -> float:
    return 110 + t * 30.0


def draw_frame(k: int, runs: Dict[str, List[Step]]) -> str:
    out: List[str] = []
    current = ORDER[k - 1] if k else ""
    if k == 0:
        caption = "Start: no event was processed. Each graph has only the initial node."
    else:
        proc = "abc".index(current[0]) + 1
        caption = f"Step {k} of {len(ORDER)}: {label(current)} of p{SUB[proc]} is processed (t = {TIME[current]})."
        if current[0] == "c":
            caption += " In (c) and (d), p₃ is idle, so nothing changes there."
    out.append(f'<text x="40" y="36" class="cap">{caption}</text>')

    old = set(runs["d"][k]["old"])  # type: ignore[arg-type]
    for position, eid in enumerate(ORDER):
        x, y = time_x(TIME[eid]), Y_LANES["abc".index(eid[0])]
        done = position < k
        if eid in old:
            out.append(
                f'<circle cx="{x}" cy="{y}" r="10" fill="none" stroke="{ORANGE}" stroke-width="2"/>'
            )
        if eid == current:
            out.append(
                f'<circle cx="{x}" cy="{y}" r="{14 if eid in old else 10}" fill="none" stroke="{BLUE}" stroke-width="2.5"/>'
            )
        hollow = eid[0] == "c"
        fill = INK if done else "#fff"
        stroke = INK if (done or not hollow) else GREY
        out.append(
            f'<circle cx="{x}" cy="{y}" r="5.5" fill="{fill}" stroke="{stroke}" stroke-width="1.3"/>'
        )

    titles = {
        "b": "(b) Original rule, p₃ executes γ₁, γ₂, γ₃",
        "c": "(c) Original rule, p₃ idle",
        "d": "(d) Timestamp-based pruning, p₃ idle",
    }
    for panel in "bcd":
        step = runs[panel][k]
        generated, retained = len(step["created"]), len(step["nodes"])  # type: ignore[arg-type]
        note = ""
        if panel == "d" and k and len(step["old"]) > len(runs["d"][k - 1]["old"]):  # type: ignore[arg-type]
            newest = step["old"][-2:]  # type: ignore[index]
            note = (
                f" When the next event is reported, {label(newest[0])} and {label(newest[1])} "
                "are below the cutoff."
            )
        out.append(
            f'<text x="40" y="{Y_GRAPH[panel] - 96}" class="ttl">{titles[panel]}: '
            f"{generated} nodes generated, {retained} retained, {generated - retained} removed.</text>"
        )
        if note:
            out.append(f'<text x="40" y="{Y_GRAPH[panel] - 77}" class="lg">{note.strip()}</text>')
        out.extend(draw_graph(panel, step))
    return "\n".join(out)


def build_svg(runs: Dict[str, List[Step]], seconds: float = 2.5) -> str:
    frames = len(ORDER) + 1
    total = frames * seconds
    static: List[str] = [
        '<text x="40" y="78" class="ttl">(a) Events and timestamps (ε = 2, D = 2). '
        "Process p₃ executes the events γᵢ only in (b).</text>"
    ]
    for index, y in enumerate(Y_LANES):
        static.append(
            f'<line x1="92" y1="{y}" x2="870" y2="{y}" stroke="#8a8a8a" stroke-width="0.8"/>'
        )
        static.append(f'<text x="62" y="{y + 5}" class="p">p{SUB[index + 1]}</text>')
        static.append(f'<circle cx="{time_x(0)}" cy="{y}" r="5.5" fill="{INK}"/>')
        static.append(f'<text x="{time_x(0)}" y="{y - 20}" class="e">ι{SUB[index + 1]}</text>')
    for eid in ORDER:
        x, y = time_x(TIME[eid]), Y_LANES["abc".index(eid[0])]
        static.append(f'<text x="{x}" y="{y - 20}" class="e">{label(eid)}</text>')
    static.append(
        '<line x1="92" y1="232" x2="866" y2="232" stroke="#8a8a8a" stroke-width="0.8" marker-end="url(#tipg)"/>'
    )
    for t in range(0, 25, 4):
        static.append(
            f'<line x1="{time_x(t)}" y1="228" x2="{time_x(t)}" y2="236" stroke="#8a8a8a"/>'
        )
        static.append(f'<text x="{time_x(t)}" y="252" class="t">{t}</text>')
    static.append('<text x="882" y="236" class="t">t</text>')
    legend = [
        "A node i,j,k is the frontier of the cut with i, j, k noninitial events of p₁, p₂, p₃ (k is omitted when p₃ is idle).",
        "Filled node: retained. Thick border: maximal frontier. Dashed node, grey edges: removed.",
        "Solid, dashed, dotted black edges: events of p₁, p₂, p₃. Blue ring: the event being processed. "
        "Orange ring: below the cutoff in (d).",
    ]
    for index, line in enumerate(legend):
        static.append(f'<text x="40" y="{H - 62 + index * 19}" class="lg">{line}</text>')

    groups = []
    for k in range(frames):
        groups.append(
            f'<g class="f" id="f{k}" style="animation-delay:{k * seconds:.1f}s">\n{draw_frame(k, runs)}\n</g>'
        )
    share = 100.0 / frames
    style = f"""
    text {{ font-family: Helvetica, Arial, sans-serif; fill: {INK}; }}
    .cap {{ font-size: 16px; font-weight: bold; }}
    .ttl {{ font-size: 14px; }}
    .lg {{ font-size: 12.5px; fill: #444; }}
    .p {{ font-size: 15px; font-style: italic; }}
    .e {{ font-size: 13px; text-anchor: middle; }}
    .t {{ font-size: 12px; text-anchor: middle; fill: #555; }}
    .n {{ font-size: 12px; text-anchor: middle; }}
    .f {{ opacity: 0; animation: show {total:.1f}s step-end infinite; }}
    @keyframes show {{ 0% {{ opacity: 1; }} {share:.4f}% {{ opacity: 0; }} 100% {{ opacity: 0; }} }}
    """
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" role="img" '
        'aria-label="Step-by-step comparison of the original redundant-node rule and timestamp-based pruning">\n'
        f"<style>{style}</style>\n"
        "<defs>"
        f'<marker id="tip" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
        f'<path d="M0,0 L10,5 L0,10 z" fill="{INK}"/></marker>'
        '<marker id="tipg" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
        '<path d="M0,0 L10,5 L0,10 z" fill="#8a8a8a"/></marker>'
        "</defs>\n"
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>\n'
        + "\n".join(static)
        + "\n"
        + "\n".join(groups)
        + "\n</svg>\n"
    )


def build_html(svg: str) -> str:
    frames = len(ORDER) + 1
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PROVE: original rule and timestamp-based pruning, step by step</title>
<style>
  body {{ font-family: Helvetica, Arial, sans-serif; margin: 24px auto; max-width: 940px; padding: 0 16px; color: #1a1a1a; }}
  h1 {{ font-size: 20px; }}
  .bar {{ display: flex; gap: 10px; align-items: center; margin: 12px 0; }}
  .bar input {{ flex: 1; }}
  button {{ font-size: 14px; padding: 6px 14px; cursor: pointer; }}
  svg {{ width: 100%; height: auto; border: 1px solid #ddd; }}
  svg .f {{ animation: none; opacity: 0; }}
  svg .f.on {{ opacity: 1; }}
</style>
</head>
<body>
<h1>Original rule and timestamp-based pruning, step by step</h1>
<p>Each step processes one event. The three graphs are the sliding window graphs that PROVE builds
for the same events of p₁ and p₂, with ε = 2 and D = 2.</p>
<div class="bar">
  <button id="prev">Back</button>
  <button id="play">Play</button>
  <button id="next">Next</button>
  <label for="step">Step</label>
  <input id="step" type="range" min="0" max="{frames - 1}" step="1" value="0">
</div>
{svg}
<script>
  const frames = {frames};
  const slider = document.getElementById('step');
  const play = document.getElementById('play');
  let timer = null;
  function show(k) {{
    slider.value = k;
    for (let i = 0; i < frames; i++) document.getElementById('f' + i).classList.toggle('on', i === k);
  }}
  function stop() {{ clearInterval(timer); timer = null; play.textContent = 'Play'; }}
  slider.addEventListener('input', () => {{ stop(); show(+slider.value); }});
  document.getElementById('prev').addEventListener('click', () => {{ stop(); show(Math.max(0, +slider.value - 1)); }});
  document.getElementById('next').addEventListener('click', () => {{ stop(); show(Math.min(frames - 1, +slider.value + 1)); }});
  play.addEventListener('click', () => {{
    if (timer) return stop();
    play.textContent = 'Pause';
    timer = setInterval(() => show((+slider.value + 1) % frames), 1500);
  }});
  show(0);
</script>
</body>
</html>
"""


def main() -> None:
    with tempfile.TemporaryDirectory() as folder:
        active, idle, prop = (Path(folder) / n for n in ("active.csv", "idle.csv", "example.prop"))
        write_trace(active, True)
        write_trace(idle, False)
        prop.write_text("(TRUE S (b2 & !a2)) & (TRUE S (a3 & !b3))\n")
        runs: Dict[str, List[Step]] = {}
        for panel, trace, pruning in (("b", active, False), ("c", idle, False), ("d", idle, True)):
            runs[panel], stats, satisfied = run(trace, prop, pruning)
            print(
                f"({panel}) generated {stats['created']}, removed {stats['removed']}, "
                f"peak retained {stats['peak']}, satisfied {satisfied}"
            )
    svg = build_svg(runs)
    (HERE / "pruning_example.svg").write_text(svg)
    (HERE / "pruning_example.html").write_text(build_html(svg))
    print("wrote pruning_example.svg and pruning_example.html")


if __name__ == "__main__":
    main()
