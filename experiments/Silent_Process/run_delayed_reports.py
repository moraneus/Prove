#!/usr/bin/env python3
"""
Delayed-reports experiment: the two removal rules when reports arrive late.

In ``run_experiment.py`` every trace is replayed in timestamp order, so no
report arrives after a report with a larger timestamp. Here the 2PC trace with
a standby participant is replayed with delivery delays of 0 to 500 ms (see
``tools/make_delayed_report_trace.py``). Only the order of the rows changes.

With latency bound L = 0.5 the reporting slack is D = L + epsilon. For every
trace size and epsilon the script runs:

    delayed / original    --reporting-slack D
    delayed / augmented   --reporting-slack D --timestamp-pruning
    inorder / augmented   the undelayed trace, same options, for comparison

Every run is a fresh ``python -m prove`` process measured with GNU time, one at
a time, so the time and memory are those of the whole process. One JSON line
per run goes to ``delayed_reports.jsonl`` and the table to
``delayed_reports.md``. Runs that are already recorded are not repeated.

The script exits with status 1 if two runs of the same size and epsilon finish
with different verdicts.

Usage (from the project root, with the virtual environment active):
    python experiments/Silent_Process/run_delayed_reports.py
    python experiments/Silent_Process/run_delayed_reports.py --sizes 1k 10k
    python experiments/Silent_Process/run_delayed_reports.py --render-only

Requires GNU ``gtime`` and ``gtimeout`` (``brew install gnu-time coreutils``).
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
TRACES = HERE / "traces"
SOURCE = REPO / "experiments" / "Safety_2PC"
PROPERTY = SOURCE / "safety_2pc.prop"
STANDBY_TOOL = REPO / "tools" / "make_silent_process_trace.py"
DELAY_TOOL = REPO / "tools" / "make_delayed_report_trace.py"
RESULTS = HERE / "delayed_reports.jsonl"
TABLE = HERE / "delayed_reports.md"

LATENCY = 0.5
MAX_DELAY_MS = 500
SEED = 1
RUNS: List[Tuple[str, str]] = [
    ("delayed", "original"),
    ("delayed", "augmented"),
    ("inorder", "augmented"),
]
SIZE_ORDER = {"1k": 0, "10k": 1, "100k": 2}
Key = Tuple[str, str, str, str]


def trace_path(order: str, size: str) -> Path:
    name = "2pc_standby_delayed" if order == "delayed" else "2pc_standby"
    return TRACES / f"{name}_{size}.csv"


def make_traces(sizes: List[str]) -> None:
    """Derive the standby trace and its delayed variant if they are not there yet."""
    TRACES.mkdir(exist_ok=True)
    for size in sizes:
        standby = trace_path("inorder", size)
        if not standby.exists():
            original = SOURCE / "traces" / f"trace_{size}.csv"
            subprocess.run(
                [sys.executable, str(STANDBY_TOOL), str(original), str(standby), "standby", "P4"],
                check=True,
            )
        delayed = trace_path("delayed", size)
        if not delayed.exists():
            subprocess.run(
                [
                    sys.executable,
                    str(DELAY_TOOL),
                    str(standby),
                    str(delayed),
                    "--max-delay-ms",
                    str(MAX_DELAY_MS),
                    "--seed",
                    str(SEED),
                ],
                check=True,
            )


def run_one(order: str, size: str, epsilon: str, mode: str, timeout: int) -> Dict[str, Any]:
    """Run one configuration in a fresh process under GNU time."""
    slack = LATENCY + float(epsilon)
    command = [
        "gtime",
        "-f",
        "GTIME %e %M",
        "gtimeout",
        str(timeout),
        sys.executable,
        "-m",
        "prove",
        "-p",
        str(PROPERTY),
        "-t",
        str(trace_path(order, size)),
        "-e",
        epsilon,
        "--reporting-slack",
        str(slack),
        "--stats",
    ]
    if mode == "augmented":
        command.append("--timestamp-pruning")
    done = subprocess.run(command, capture_output=True, text=True, cwd=str(REPO))
    record: Dict[str, Any] = {
        "order": order,
        "size": size,
        "eps": epsilon,
        "mode": mode,
        "D": slack,
    }
    measured = re.search(r"GTIME ([\d.]+) (\d+)", done.stderr)
    if done.returncode == 124:
        record["timeout"] = timeout
    elif measured and ("SATISFIED" in done.stdout or "VIOLATED" in done.stdout):

        def stat(label: str) -> Optional[int]:
            found = re.search(label + r":\s*(\d+)", done.stdout)
            return int(found.group(1)) if found else None

        record.update(
            verdict="SAT" if "SATISFIED" in done.stdout else "VIOL",
            time=float(measured.group(1)),
            mem_mb=round(int(measured.group(2)) / 1024, 1),
            created=stat("Nodes Created"),
            peak_retained=stat("Peak Retained Frontiers"),
            peak_live=stat("Peak Live Frontiers"),
            ts_removed=stat("Timestamp Nodes Removed"),
        )
    else:
        record["error"] = (done.stderr.strip().splitlines() or ["?"])[-1][:200]
    return record


def load() -> Dict[Key, Dict[str, Any]]:
    records: Dict[Key, Dict[str, Any]] = {}
    if RESULTS.exists():
        for line in RESULTS.read_text().splitlines():
            record = json.loads(line)
            records[(record["order"], record["size"], record["eps"], record["mode"])] = record
    return records


def save(records: Dict[Key, Dict[str, Any]]) -> None:
    ordered = sorted(
        records.values(),
        key=lambda r: (
            SIZE_ORDER.get(r["size"], 9),
            float(r["eps"]),
            RUNS.index((r["order"], r["mode"])),
        ),
    )
    RESULTS.write_text("".join(json.dumps(record) + "\n" for record in ordered))


def check_verdicts(records: Dict[Key, Dict[str, Any]]) -> Tuple[str, bool]:
    """Compare the verdicts of the finished runs of each size and epsilon."""
    groups: Dict[Tuple[str, str], List[str]] = {}
    for (_, size, epsilon, _), record in records.items():
        if "verdict" in record:
            groups.setdefault((size, epsilon), []).append(record["verdict"])
    compared = [key for key, verdicts in groups.items() if len(verdicts) >= 2]
    differing = [key for key in compared if len(set(groups[key])) > 1]
    errors = [key for key, record in records.items() if "error" in record]
    summary = (
        f"Verdict check: {len(groups)} settings; in {len(compared)} at least two runs finished "
        f"and were compared; {len(differing)} disagreement(s), {len(errors)} error(s)."
    )
    return summary, not differing and not errors


def _pair(
    records: Dict[Key, Dict[str, Any]], size: str, epsilon: str, field: str, digits: int = 0
) -> str:
    def cell(order: str, mode: str) -> str:
        record = records.get((order, size, epsilon, mode))
        if record is None:
            return "-"
        if "timeout" in record:
            return "T/O"
        if "error" in record:
            return "ERR"
        value = record[field]
        return f"{value:,.{digits}f}" if digits else f"{value:,}"

    return f"{cell('delayed', 'original')} → {cell('delayed', 'augmented')}"


def render(records: Dict[Key, Dict[str, Any]], timeout: int) -> None:
    summary, _ = check_verdicts(records)
    lines = [
        "# Silent_Process — Delayed reports",
        "",
        "2PC with a standby participant, reports delivered with delays of 0 to "
        f"{MAX_DELAY_MS} ms (seed {SEED}).",
        "Each cell shows the original rule followed by the augmented configuration, both on",
        "the delayed trace. `In order` is the augmented configuration on the undelayed trace",
        "with the same options. `T/O` means the run exceeded the timeout.",
        "",
        f"Latency bound L = {LATENCY}, reporting slack D = L + ε, timeout {timeout}s per run, "
        f"one run per configuration, whole-process time and memory (GNU time). "
        f"{platform.machine()}, Python {platform.python_version()}. "
        f"_Generated {date.today().isoformat()}_",
        "",
        summary,
        "",
        "| Events | ε | Verdict | Peak retained | Peak live | Time (s) | Mem (MB) "
        "| In order: retained / live / time |",
        "|--------|---|---------|---------------|-----------|----------|----------"
        "|-----------------------------------|",
    ]
    settings = sorted(
        {(size, epsilon) for (_, size, epsilon, _) in records},
        key=lambda s: (SIZE_ORDER.get(s[0], 9), float(s[1])),
    )
    for size, epsilon in settings:
        verdicts = []
        for mode in ("original", "augmented"):
            record = records.get(("delayed", size, epsilon, mode), {})
            verdicts.append(record.get("verdict", "T/O" if "timeout" in record else "-"))
        inorder = records.get(("inorder", size, epsilon, "augmented"), {})
        if "verdict" in inorder:
            reference = (
                f"{inorder['peak_retained']:,} / {inorder['peak_live']:,} / {inorder['time']:.2f}"
            )
        else:
            reference = "T/O" if "timeout" in inorder else "-"
        lines.append(
            f"| {size} | {epsilon} | {' → '.join(verdicts)} "
            f"| {_pair(records, size, epsilon, 'peak_retained')} "
            f"| {_pair(records, size, epsilon, 'peak_live')} "
            f"| {_pair(records, size, epsilon, 'time', 2)} "
            f"| {_pair(records, size, epsilon, 'mem_mb', 1)} | {reference} |"
        )
    TABLE.write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the delayed-reports experiment.")
    parser.add_argument("--sizes", nargs="+", default=["1k", "10k", "100k"])
    parser.add_argument("--epsilons", nargs="+", default=["0", "0.5", "1"])
    parser.add_argument("--timeout", type=int, default=600, help="Seconds per run")
    parser.add_argument("--render-only", action="store_true", help="Only rebuild the table")
    args = parser.parse_args()

    records = load()
    if not args.render_only:
        for tool in ("gtime", "gtimeout"):
            if shutil.which(tool) is None:
                print(f"ERROR: {tool} not found (brew install gnu-time coreutils)", file=sys.stderr)
                return 2
        make_traces(args.sizes)
        for size in args.sizes:
            for epsilon in args.epsilons:
                for order, mode in RUNS:
                    if (order, size, epsilon, mode) in records:
                        continue
                    record = run_one(order, size, epsilon, mode, args.timeout)
                    records[(order, size, epsilon, mode)] = record
                    save(records)
                    print(record, flush=True)
    render(records, args.timeout)
    summary, passed = check_verdicts(records)
    print(summary)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
