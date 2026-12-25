#!/usr/bin/env python3
"""
Silent-process experiment: coverage rule versus coverage rule + timestamp pruning.

Each scenario is one of the existing case-study traces in which one process is
silent (see ``tools/make_silent_process_trace.py``). Every scenario is monitored
twice with the same report order and the same clock-skew bound:

    original   --reporting-slack D
    augmented  --reporting-slack D --timestamp-pruning

For the standby scenarios a third run gives a reference verdict:

    reference  the source trace, without the standby process, default options

The script derives the traces into ``traces/`` (not committed), runs every
configuration in a fresh Python process with a timeout, records one JSON line
per run in ``results.jsonl`` and writes the table to ``results.md``. Runs that
are already in ``results.jsonl`` and are not repeated are kept.

The script exits with status 1 if two runs of the same scenario, size and
epsilon finish with different verdicts.

Usage (from the project root, with the virtual environment active):
    python experiments/Silent_Process/run_experiment.py
    python experiments/Silent_Process/run_experiment.py --sizes 1k --workers 1
    python experiments/Silent_Process/run_experiment.py --render-only

Timing is most reliable with ``--workers 1`` (the default).
"""

from __future__ import annotations

import argparse
import json
import platform
import resource
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
EXPERIMENTS = REPO / "experiments"
TRACES = HERE / "traces"
TOOL = REPO / "tools" / "make_silent_process_trace.py"

# name -> (source experiment, property file, transformation arguments)
SCENARIOS: Dict[str, Tuple[str, str, List[str]]] = {
    "2pc_standby": ("Safety_2PC", "safety_2pc.prop", ["standby", "P4"]),
    "cassandra_standby": ("Safety_Cassandra", "safety_cass.prop", ["standby", "P6"]),
    "uav_standby": ("Safety_Drone", "safety_drone.prop", ["standby", "Drone11"]),
    "race_standby": ("Safety_Race", "safety_race.prop", ["standby", "A6"]),
    "race_silent": ("Safety_Race", "safety_race.prop", ["silence", "A5", "0.5"]),
}
MODES = ("original", "augmented", "reference")
SIZE_ORDER = {"1k": 0, "10k": 1, "100k": 2}
Key = Tuple[str, str, str]


def run_one(prop: str, trace: str, epsilon: float, mode: str, slack: float) -> None:
    """Monitor one trace in this process and print the measurements as JSON."""
    from prove.core.monitor import EPLTLMonitor

    start = time.perf_counter()
    if mode == "reference":
        monitor = EPLTLMonitor.from_files(Path(prop), Path(trace), epsilon=epsilon)
    else:
        monitor = EPLTLMonitor.from_files(
            Path(prop),
            Path(trace),
            epsilon=epsilon,
            reporting_slack=slack,
            timestamp_pruning=(mode == "augmented"),
        )
    result = monitor.run_from_trace()
    elapsed = time.perf_counter() - start
    stats = result.statistics
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # ru_maxrss is in bytes on macOS and in kilobytes on Linux.
    peak_mb = peak / (1024 * 1024) if sys.platform == "darwin" else peak / 1024
    print(
        json.dumps(
            {
                "satisfied": result.satisfied,
                "time": round(elapsed, 2),
                "mem_mb": round(peak_mb, 1),
                "created": stats["nodes_created"],
                "retained": stats["peak_retained_frontiers"],
                "live": stats["peak_live_frontiers"],
                "ts_removed": stats["timestamp_nodes_removed"],
            }
        )
    )


def make_traces(sizes: List[str]) -> None:
    """Derive the scenario traces that are not there yet."""
    TRACES.mkdir(exist_ok=True)
    for name, (source, _, transform) in SCENARIOS.items():
        for size in sizes:
            target = TRACES / f"{name}_{size}.csv"
            if target.exists():
                continue
            original = EXPERIMENTS / source / "traces" / f"trace_{size}.csv"
            subprocess.run(
                [sys.executable, str(TOOL), str(original), str(target), *transform], check=True
            )


def launch(job: Tuple[str, str, str, str], slack: float, timeout: int) -> Dict[str, Any]:
    """Run one configuration in a fresh process."""
    name, size, epsilon, mode = job
    prop = EXPERIMENTS / SCENARIOS[name][0] / SCENARIOS[name][1]
    if mode == "reference":
        trace = EXPERIMENTS / SCENARIOS[name][0] / "traces" / f"trace_{size}.csv"
    else:
        trace = TRACES / f"{name}_{size}.csv"
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--one",
        str(prop),
        str(trace),
        epsilon,
        mode,
        str(slack),
    ]
    outcome: Dict[str, Any]
    try:
        done = subprocess.run(
            command, capture_output=True, text=True, timeout=timeout, cwd=str(REPO)
        )
        if done.returncode == 0:
            outcome = json.loads(done.stdout.strip().splitlines()[-1])
        else:
            outcome = {"error": (done.stderr.strip().splitlines() or ["unknown"])[-1][:200]}
    except subprocess.TimeoutExpired:
        outcome = {"timeout": timeout}
    return {"scenario": name, "size": size, "epsilon": epsilon, "mode": mode, **outcome}


def _cell(run: Optional[Dict[str, Any]], key: str) -> str:
    if run is None:
        return "-"
    if "timeout" in run:
        return "T/O"
    if "error" in run:
        return "ERR"
    value = run[key]
    if key == "satisfied":
        return "SAT" if value else "VIOL"
    return f"{value:,}" if isinstance(value, int) else str(value)


def has_reference(name: str) -> bool:
    """A standby process leaves the source trace as a reference; silencing does not."""
    return SCENARIOS[name][2][0] == "standby"


def load(results_file: Path) -> Dict[Key, Dict[str, Dict[str, Any]]]:
    """Read the JSON lines, grouped by (scenario, size, epsilon) and then by mode."""
    runs: Dict[Key, Dict[str, Dict[str, Any]]] = {}
    if results_file.exists():
        for line in results_file.read_text().splitlines():
            run = json.loads(line)
            runs.setdefault((run["scenario"], run["size"], run["epsilon"]), {})[run["mode"]] = run
    return dict(
        sorted(
            runs.items(), key=lambda kv: (SIZE_ORDER.get(kv[0][1], 9), kv[0][0], float(kv[0][2]))
        )
    )


def save(runs: Dict[Key, Dict[str, Dict[str, Any]]], results_file: Path) -> None:
    with results_file.open("w") as out:
        for group in runs.values():
            for mode in MODES:
                if mode in group:
                    out.write(json.dumps(group[mode]) + "\n")


def check_verdicts(runs: Dict[Key, Dict[str, Dict[str, Any]]]) -> Tuple[List[str], str]:
    """Compare the verdicts of the runs that finished, per scenario, size and epsilon."""
    problems: List[str] = []
    compared = single = none = satisfied = violated = 0
    for key, group in runs.items():
        verdicts = {mode: run["satisfied"] for mode, run in group.items() if "satisfied" in run}
        for mode, run in group.items():
            if "error" in run:
                problems.append(f"{key} {mode}: error: {run['error']}")
        if len(set(verdicts.values())) > 1:
            problems.append(f"{key}: verdicts differ: {verdicts}")
        if len(verdicts) >= 2:
            compared += 1
        elif len(verdicts) == 1:
            single += 1
        else:
            none += 1
        if verdicts:
            satisfied += all(verdicts.values())
            violated += not any(verdicts.values())
    summary = (
        f"Verdict check: {len(runs)} configurations; in {compared} at least two runs finished "
        f"and were compared, in {single} only one run finished, in {none} none did. "
        f"{satisfied} SAT, {violated} VIOL, {len(problems)} disagreement(s) or error(s)."
    )
    return problems, summary


def render(runs: Dict[Key, Dict[str, Dict[str, Any]]], output: Path, note: str) -> None:
    """Write the Markdown table."""
    problems, summary = check_verdicts(runs)
    lines = [
        "# Silent_Process — Results",
        "",
        "Each cell shows the original rule followed by the augmented configuration",
        "(coverage rule, then coverage rule + timestamp pruning). `T/O` means the run",
        "exceeded the timeout. `Reference` is the verdict of the source trace, without",
        "the standby process, with the default options (`n/a` where the scenario",
        "removes events, so the source trace is not a reference).",
        "",
        note,
        "",
        summary,
        *[f"- **{problem}**" for problem in problems],
        "",
        "| Scenario | Events | ε | Verdict | Reference | Peak retained | Nodes created "
        "| Time (s) | Mem (MB) |",
        "|----------|--------|---|---------|-----------|---------------|---------------"
        "|----------|----------|",
    ]
    for (name, size, epsilon), group in runs.items():
        original, augmented = group.get("original"), group.get("augmented")

        def pair(key: str) -> str:
            return f"{_cell(original, key)} → {_cell(augmented, key)}"

        reference = _cell(group.get("reference"), "satisfied") if has_reference(name) else "n/a"
        cells = [pair("satisfied"), reference]
        cells += [pair(key) for key in ("retained", "created", "time", "mem_mb")]
        lines.append(f"| {name} | {size} | {epsilon} | " + " | ".join(cells) + " |")
    output.write_text("\n".join(lines) + "\n")


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "--one":
        prop, trace, epsilon, mode, slack = sys.argv[2:7]
        run_one(prop, trace, float(epsilon), mode, float(slack))
        return

    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--sizes", nargs="+", default=["1k", "10k", "100k"])
    parser.add_argument("--epsilons", nargs="+", default=["0", "0.5", "1"])
    parser.add_argument("--scenarios", nargs="+", default=list(SCENARIOS), choices=list(SCENARIOS))
    parser.add_argument("--modes", nargs="+", default=list(MODES), choices=list(MODES))
    parser.add_argument("--slack", type=float, default=0.5, help="Reporting slack D")
    parser.add_argument("--timeout", type=int, default=600, help="Seconds per run")
    parser.add_argument("--workers", type=int, default=1, help="Runs executed in parallel")
    parser.add_argument("--results", type=Path, default=HERE / "results.jsonl")
    parser.add_argument("--output", type=Path, default=HERE / "results.md")
    parser.add_argument("--render-only", action="store_true", help="Only rebuild the table")
    args = parser.parse_args()

    runs = load(args.results)
    if not args.render_only:
        make_traces(args.sizes)
        jobs = [
            (name, size, epsilon, mode)
            for size in args.sizes
            for name in args.scenarios
            for epsilon in args.epsilons
            for mode in args.modes
            if mode != "reference" or has_reference(name)
        ]
        with ThreadPoolExecutor(args.workers) as pool:
            for run in pool.map(lambda job: launch(job, args.slack, args.timeout), jobs):
                key = (run["scenario"], run["size"], run["epsilon"])
                runs.setdefault(key, {})[run["mode"]] = run
                save(runs, args.results)
                print(run, flush=True)
        runs = load(args.results)

    note = (
        f"Reporting slack D = {args.slack}, timeout {args.timeout}s per run, "
        f"one run per configuration. "
        f"{platform.processor() or platform.machine()}, Python {platform.python_version()}. "
        f"_Generated {date.today().isoformat()}_"
    )
    render(runs, args.output, note)
    print(f"wrote {args.output}")
    problems, summary = check_verdicts(runs)
    print(summary)
    if problems:
        for problem in problems:
            print("VERDICT CHECK FAILED:", problem, file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
