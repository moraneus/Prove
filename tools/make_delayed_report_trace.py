#!/usr/bin/env python3
"""
Reorder the rows of a PROVE trace as reports that arrive with a delay.

With ``--reporting-slack`` PROVE replays the rows of a trace in the order in
which they appear, as reports arriving at an online monitor. The case-study
traces list their events in timestamp order, so no report is ever late. This
tool gives every noninitial event a random delivery delay and writes the rows
in order of arrival (timestamp plus delay).

Only the order of the rows changes. The events, timestamps, vector clocks and
propositions are the same, so the partial order and the verdict are unchanged.
Initial events are not delayed and stay first.

The delays are whole milliseconds, drawn uniformly from 0 to ``--max-delay-ms``
with a fixed seed. A row can then be at most that much below the largest
timestamp read so far, which is the bound the reporting slack has to cover.

Usage:
    python tools/make_delayed_report_trace.py IN.csv OUT.csv
    python tools/make_delayed_report_trace.py IN.csv OUT.csv --max-delay-ms 500 --seed 1
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import List, Tuple


def _is_initial(row: str) -> bool:
    """An initial event has a vector clock with a single 1 and zeros elsewhere."""
    clock = row.split(",")[2]
    return sum(int(entry.split(":")[1]) for entry in clock.split(";")) == 1


def _timestamp(row: str) -> float:
    return float(row.split(",")[3])


def delay_reports(rows: List[str], max_delay_ms: int, seed: int) -> List[str]:
    """Return the noninitial rows in order of arrival, after the initial rows."""
    rng = random.Random(seed)
    initial = [row for row in rows if _is_initial(row)]
    later = [row for row in rows if not _is_initial(row)]
    arrivals: List[Tuple[int, int, str]] = []
    for position, row in enumerate(later):
        arrival_ms = round(_timestamp(row) * 1000) + rng.randint(0, max_delay_ms)
        arrivals.append((arrival_ms, position, row))
    arrivals.sort()
    return initial + [row for _, _, row in arrivals]


def late_reports(rows: List[str]) -> Tuple[int, float]:
    """Count rows that arrive after a row with a larger timestamp, and the largest gap."""
    late, largest_gap, newest = 0, 0.0, 0.0
    for row in rows:
        timestamp = _timestamp(row)
        if timestamp < newest:
            late += 1
            largest_gap = max(largest_gap, newest - timestamp)
        newest = max(newest, timestamp)
    return late, largest_gap


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reorder a PROVE trace as reports that arrive with a random delay."
    )
    parser.add_argument("input", type=Path, help="Existing trace CSV")
    parser.add_argument("output", type=Path, help="Trace CSV to write")
    parser.add_argument("--max-delay-ms", type=int, default=500, help="Largest delay (default 500)")
    parser.add_argument("--seed", type=int, default=1, help="Random seed (default 1)")
    args = parser.parse_args()

    lines = args.input.read_text().splitlines()
    comments = [line for line in lines if line.startswith("#")]
    data = [line for line in lines if line and not line.startswith("#")]
    header, rows = data[0], data[1:]
    delayed = delay_reports(rows, args.max_delay_ms, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(comments + [header] + delayed) + "\n")
    late, gap = late_reports(delayed)
    print(
        f"{args.output}: {len(delayed)} events, {late} arrive after a report with a larger "
        f"timestamp, largest gap {gap:.3f}"
    )


if __name__ == "__main__":
    main()
