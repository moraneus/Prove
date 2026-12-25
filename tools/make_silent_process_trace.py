#!/usr/bin/env python3
"""
Derive a "silent process" variant of an existing PROVE trace.

The coverage rule removes a frontier only after every process has reported an
event beyond it. A process that stops reporting is never covered, so with the
coverage rule alone the sliding window keeps every frontier. These variants are
used by ``experiments/Silent_Process`` to compare that rule with timestamp
pruning.

Two transformations are available:

``standby NAME``
    Add a process ``NAME`` that has only its initial event, for example a
    replica or participant that is monitored but never reports. Every vector
    clock gets a zero entry for the new process. This is valid for any trace,
    including traces with messages, and does not change the verdict of a
    property that does not mention the new process.

``silence PROCESS FRACTION``
    Drop every event of ``PROCESS`` after the first ``FRACTION`` of the trace's
    time span, for example an aircraft that leaves radar coverage. The initial
    event of the process is always kept. This is only valid for a process that
    exchanges no messages, since dropping a send or a receive would break the
    vector clocks of the other processes.

Usage:
    python tools/make_silent_process_trace.py IN.csv OUT.csv standby P4
    python tools/make_silent_process_trace.py IN.csv OUT.csv silence A5 0.5
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

PROCESSES_DIRECTIVE = "# system_processes:"


def _read(path: Path) -> Tuple[List[str], List[str], List[List[str]]]:
    """Return (directive lines, column names, data rows)."""
    lines = path.read_text().splitlines()
    header_at = next(i for i, line in enumerate(lines) if line.startswith("eid,"))
    columns = lines[header_at].split(",")
    rows = [line.split(",") for line in lines[header_at + 1 :] if line.strip()]
    return lines[:header_at], columns, rows


def _write(path: Path, head: List[str], columns: List[str], rows: List[List[str]]) -> None:
    body = [",".join(columns)] + [",".join(row) for row in rows]
    path.write_text("\n".join(head + body) + "\n")


def add_standby(
    head: List[str], columns: List[str], rows: List[List[str]], name: str
) -> List[List[str]]:
    """Add a process that has only an initial event."""
    col: Dict[str, int] = {c: i for i, c in enumerate(columns)}
    at = next((i for i, line in enumerate(head) if line.startswith(PROCESSES_DIRECTIVE)), None)
    if at is None:
        raise ValueError(f"the trace has no '{PROCESSES_DIRECTIVE}' directive")
    processes = head[at].split(":", 1)[1].strip().split("|")
    if name in processes:
        raise ValueError(f"process {name!r} already exists")

    head[at] = f"{PROCESSES_DIRECTIVE} " + "|".join(processes + [name])
    head.insert(at + 1, f"# variant: added process {name} with only an initial event")

    for row in rows:
        row[col["vc"]] += f";{name}:0"

    initial = [""] * len(columns)
    initial[col["eid"]] = f"{name.lower()}_init"
    initial[col["processes"]] = name
    initial[col["vc"]] = ";".join(f"{p}:0" for p in processes) + f";{name}:1"
    initial[col["timestamp"]] = str(min(float(row[col["timestamp"]]) for row in rows))
    initial[col["event_type"]] = "local"
    return [initial] + rows


def silence(
    head: List[str], columns: List[str], rows: List[List[str]], process: str, fraction: float
) -> List[List[str]]:
    """Drop the events of a process after a fraction of the time span."""
    col: Dict[str, int] = {c: i for i, c in enumerate(columns)}
    own = [row for row in rows if row[col["processes"]] == process]
    if not own:
        raise ValueError(f"process {process!r} has no events")
    if any(row[col["event_type"]] != "local" for row in own):
        raise ValueError(f"process {process!r} exchanges messages and cannot be silenced")
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction must be between 0 and 1")

    stamps = [float(row[col["timestamp"]]) for row in rows]
    cutoff = min(stamps) + fraction * (max(stamps) - min(stamps))
    head.append(f"# variant: process {process} reports nothing after timestamp {cutoff}")
    first = own[0]
    return [
        row
        for row in rows
        if row[col["processes"]] != process
        or row is first
        or float(row[col["timestamp"]]) <= cutoff
    ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Derive a silent-process variant of a PROVE trace."
    )
    parser.add_argument("input", type=Path, help="Existing trace CSV")
    parser.add_argument("output", type=Path, help="Trace CSV to write")
    sub = parser.add_subparsers(dest="mode", required=True)
    standby = sub.add_parser("standby", help="Add a process with only an initial event")
    standby.add_argument("name", help="Name of the new process")
    quiet = sub.add_parser("silence", help="Stop the reports of a process part-way through")
    quiet.add_argument("process", help="Process to silence (must not exchange messages)")
    quiet.add_argument("fraction", type=float, help="Fraction of the time span to keep")
    args = parser.parse_args()

    head, columns, rows = _read(args.input)
    if args.mode == "standby":
        rows = add_standby(head, columns, rows, args.name)
    else:
        rows = silence(head, columns, rows, args.process, args.fraction)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _write(args.output, head, columns, rows)
    print(f"{args.output}: {len(rows)} events")


if __name__ == "__main__":
    main()
