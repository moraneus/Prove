"""
Regression tests: the sliding window graph must not lose linearizations.

Three defects in ``prove/core/sliding_window.py`` used to drop valid
linearizations, so an existentially satisfied property could be reported as
VIOLATED:

1. ``_propagate_summaries`` handled every new edge once, in creation order, so
   a summary that reached a node late was never passed on.
2. ``_backward_propagate`` skipped the second edge of a commutation diamond
   whenever the first edge already existed (needs three or more processes).
3. ``_update_covered_processes`` marked a process as covered on nodes whose
   cut already contained the new event, so such nodes were removed too early.

Each property below is a "witness formula" that is satisfied by exactly one
linearization. Event ``xN`` (the N-th event of a process) carries the
propositions ``x1 .. xN``, so ``TRUE S (x & !y)`` says that ``x`` occurred
strictly before ``y``.
"""

from __future__ import annotations

from itertools import permutations
from pathlib import Path
from typing import List, Sequence, Tuple

import pytest

from prove.core.monitor import EPLTLMonitor

FIXTURES = Path(__file__).parent.parent / "fixtures"
TRACES = FIXTURES / "traces"
PROPERTIES = FIXTURES / "properties"


def _witness(order: Sequence[str]) -> str:
    """Formula satisfied exactly by the linearization ``order``."""
    if len(order) == 1:
        return f"(TRUE S {order[0]})"
    return " & ".join(f"(TRUE S ({x} & !{y}))" for x, y in zip(order, order[1:]))


def _write_trace(path: Path, processed: Sequence[int], counts: Sequence[int]) -> None:
    """
    Write a trace of fully independent local events.

    Args:
        path: Output CSV file.
        processed: Process index of each event, in the order it is reported.
        counts: Number of events per process.
    """
    k = len(counts)
    procs = [f"P{i + 1}" for i in range(k)]

    def vc(values: Sequence[int]) -> str:
        return ";".join(f"{p}:{c}" for p, c in zip(procs, values))

    lines = [
        "# system_processes: " + "|".join(procs),
        "eid,processes,vc,timestamp,props,event_type,msg_partner",
    ]
    for i, p in enumerate(procs):
        lines.append(f"i{p},{p},{vc([int(j == i) for j in range(k)])},0.0,,local,")
    seen = [0] * k
    for t, p in enumerate(processed):
        seen[p] += 1
        letter = chr(ord("a") + p)
        props = "|".join(f"{letter}{j}" for j in range(1, seen[p] + 1))
        clock = [seen[p] + 1 if j == p else 0 for j in range(k)]
        lines.append(f"{letter}{seen[p]},{procs[p]},{vc(clock)},{float(t + 1)},{props},local,")
    path.write_text("\n".join(lines) + "\n")


def _interleavings(counts: Sequence[int]) -> List[Tuple[int, ...]]:
    """All orders of the process indices that respect the per-process counts."""
    pool = [p for p, c in enumerate(counts) for _ in range(c)]
    return sorted(set(permutations(pool)))


def _event_names(order: Sequence[int]) -> List[str]:
    seen: dict[int, int] = {}
    names = []
    for p in order:
        seen[p] = seen.get(p, 0) + 1
        names.append(f"{chr(ord('a') + p)}{seen[p]}")
    return names


def _satisfied(trace: Path, formula: str, tmp_path: Path) -> bool:
    prop = tmp_path / "witness.prop"
    prop.write_text(formula + "\n")
    return EPLTLMonitor.from_files(prop, trace).run_from_trace().satisfied


class TestReportedBugs:
    """The minimal trace that exposed each defect."""

    @pytest.mark.parametrize(
        "name, lost_order",
        [
            ("lost_linearization_bug1", "b1 a1 a2"),
            ("lost_linearization_bug2", "c1 a1 b1"),
            ("lost_linearization_bug3", "b1 b2 a1 a2"),
        ],
    )
    def test_lost_order_is_found(self, name: str, lost_order: str) -> None:
        monitor = EPLTLMonitor.from_files(PROPERTIES / f"{name}.prop", TRACES / f"{name}.csv")
        result = monitor.run_from_trace()
        assert result.satisfied, f"linearization {lost_order} was lost"


class TestAllLinearizationsFound:
    """Independent events: every interleaving must be found, in any report order."""

    @pytest.mark.parametrize("counts", [(2, 1), (2, 2), (1, 1, 1), (3, 2), (2, 1, 1), (2, 2, 1)])
    def test_every_interleaving_is_satisfied(self, counts: Tuple[int, ...], tmp_path: Path) -> None:
        orders = _interleavings(counts)
        # A few different report orders: the first, the last and a middle one.
        for processed in (orders[0], orders[len(orders) // 2], orders[-1]):
            trace = tmp_path / "trace.csv"
            _write_trace(trace, processed, counts)
            for order in orders:
                names = _event_names(order)
                assert _satisfied(
                    trace, _witness(names), tmp_path
                ), f"processed {_event_names(processed)}, lost order {names}"

    def test_order_against_process_order_is_violated(self, tmp_path: Path) -> None:
        """No linearization is invented: a2 can never precede a1."""
        trace = tmp_path / "trace.csv"
        _write_trace(trace, (0, 0, 1), (2, 1))
        assert not _satisfied(trace, _witness(["a2", "a1", "b1"]), tmp_path)
