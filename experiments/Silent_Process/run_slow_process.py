#!/usr/bin/env python3
"""
Slow-process experiment: the two removal rules when a process reports rarely.

A standby process, which never reports, is the limit of a process that reports
rarely. Here the 2PC and UAV traces get an added process with one local event
after every k events of the other processes (``slow`` in
``tools/make_silent_process_trace.py``), for k = 10, 100 and 1000. The standby
case itself is measured by ``run_experiment.py``.

Every trace is monitored twice, exactly as in ``run_experiment.py``:

    original   --reporting-slack D
    augmented  --reporting-slack D --timestamp-pruning

Each run is a fresh Python process, one at a time. One JSON line per run goes to
``slow_process.jsonl`` and the table to ``slow_process.md``. Runs that are
already recorded are not repeated.

The script exits with status 1 if the two runs of a setting finish with
different verdicts.

Usage (from the project root, with the virtual environment active):
    python experiments/Silent_Process/run_slow_process.py
    python experiments/Silent_Process/run_slow_process.py --render-only
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Tuple

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
EXPERIMENTS = REPO / "experiments"
TRACES = HERE / "traces"
TOOL = REPO / "tools" / "make_silent_process_trace.py"
RUNNER = HERE / "run_experiment.py"
RESULTS = HERE / "slow_process.jsonl"
TABLE = HERE / "slow_process.md"

# name -> (source experiment, property file, name of the added process)
CASES: Dict[str, Tuple[str, str, str]] = {
    "uav": ("Safety_Drone", "safety_drone.prop", "Drone11"),
    "2pc": ("Safety_2PC", "safety_2pc.prop", "P4"),
}
INTERVALS = [10, 100, 1000]
MODES = ("original", "augmented")
Key = Tuple[str, int, str]


def trace_path(case: str, every: int, size: str) -> Path:
    return TRACES / f"{case}_slow{every}_{size}.csv"


def make_traces(size: str) -> None:
    """Derive the slow-process traces that are not there yet."""
    TRACES.mkdir(exist_ok=True)
    for case, (source, _, name) in CASES.items():
        original = EXPERIMENTS / source / "traces" / f"trace_{size}.csv"
        for every in INTERVALS:
            target = trace_path(case, every, size)
            if not target.exists():
                subprocess.run(
                    [sys.executable, str(TOOL), str(original), str(target), "slow", name]
                    + [str(every)],
                    check=True,
                )


def run_one(
    case: str, every: int, mode: str, size: str, epsilon: str, slack: float, timeout: int
) -> Dict[str, Any]:
    """Run one configuration in a fresh process, through run_experiment.py."""
    source, prop, _ = CASES[case]
    command = [
        sys.executable,
        str(RUNNER),
        "--one",
        str(EXPERIMENTS / source / prop),
        str(trace_path(case, every, size)),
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
    return {"case": case, "every": every, "mode": mode, **outcome}


def load() -> Dict[Key, Dict[str, Any]]:
    records: Dict[Key, Dict[str, Any]] = {}
    if RESULTS.exists():
        for line in RESULTS.read_text().splitlines():
            record = json.loads(line)
            records[(record["case"], record["every"], record["mode"])] = record
    return records


def save(records: Dict[Key, Dict[str, Any]]) -> None:
    ordered = sorted(
        records.values(),
        key=lambda r: (list(CASES).index(r["case"]), r["every"], MODES.index(r["mode"])),
    )
    RESULTS.write_text("".join(json.dumps(record) + "\n" for record in ordered))


def check_verdicts(records: Dict[Key, Dict[str, Any]]) -> Tuple[str, bool]:
    """Compare the verdicts of the two configurations of each setting."""
    groups: Dict[Tuple[str, int], List[bool]] = {}
    for (case, every, _), record in records.items():
        if "satisfied" in record:
            groups.setdefault((case, every), []).append(record["satisfied"])
    compared = [key for key, verdicts in groups.items() if len(verdicts) == 2]
    differing = [key for key in compared if len(set(groups[key])) > 1]
    errors = [key for key, record in records.items() if "error" in record]
    summary = (
        f"Verdict check: {len(groups)} settings; in {len(compared)} both runs finished and "
        f"were compared; {len(differing)} disagreement(s), {len(errors)} error(s)."
    )
    return summary, not differing and not errors


def _pair(records: Dict[Key, Dict[str, Any]], case: str, every: int, field: str) -> str:
    cells = []
    for mode in MODES:
        record = records.get((case, every, mode))
        if record is None:
            cells.append("-")
        elif "timeout" in record:
            cells.append("T/O")
        elif "error" in record:
            cells.append("ERR")
        elif field == "satisfied":
            cells.append("SAT" if record[field] else "VIOL")
        else:
            value = record[field]
            cells.append(f"{value:,}" if isinstance(value, int) else str(value))
    return " → ".join(cells)


def render(records: Dict[Key, Dict[str, Any]], size: str, epsilon: str, slack: float) -> None:
    summary, _ = check_verdicts(records)
    lines = [
        "# Silent_Process — Slow process",
        "",
        "A case-study trace with an added process that has one local event after every `k`",
        "events of the other processes. Each cell shows the original rule followed by the",
        "augmented configuration. The limit, a process that never reports, is the standby",
        "scenario in [results.md](results.md).",
        "",
        f"Traces of {size} events, ε = {epsilon}, reporting slack D = {slack}, one run per "
        f"configuration. {platform.machine()}, Python {platform.python_version()}. "
        f"_Generated {date.today().isoformat()}_",
        "",
        summary,
        "",
        "| Case | k | Verdict | Peak retained | Nodes created | Time (s) | Mem (MB) |",
        "|------|---|---------|---------------|---------------|----------|----------|",
    ]
    for case in CASES:
        for every in INTERVALS:
            if not any((case, every, mode) in records for mode in MODES):
                continue
            lines.append(
                f"| {case} | {every:,} | {_pair(records, case, every, 'satisfied')} "
                f"| {_pair(records, case, every, 'retained')} "
                f"| {_pair(records, case, every, 'created')} "
                f"| {_pair(records, case, every, 'time')} "
                f"| {_pair(records, case, every, 'mem_mb')} |"
            )
    TABLE.write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the slow-process experiment.")
    parser.add_argument("--size", default="10k", choices=["1k", "10k", "100k"])
    parser.add_argument("--epsilon", default="0.5")
    parser.add_argument("--slack", type=float, default=0.5, help="Reporting slack D")
    parser.add_argument("--timeout", type=int, default=600, help="Seconds per run")
    parser.add_argument("--render-only", action="store_true", help="Only rebuild the table")
    args = parser.parse_args()

    records = load()
    if not args.render_only:
        make_traces(args.size)
        for case in CASES:
            for every in INTERVALS:
                for mode in MODES:
                    if (case, every, mode) in records:
                        continue
                    record = run_one(
                        case, every, mode, args.size, args.epsilon, args.slack, args.timeout
                    )
                    records[(case, every, mode)] = record
                    save(records)
                    print(record, flush=True)
    render(records, args.size, args.epsilon, args.slack)
    summary, passed = check_verdicts(records)
    print(summary)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
