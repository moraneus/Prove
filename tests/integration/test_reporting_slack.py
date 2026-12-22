"""
Tests for report-order replay (``reporting_slack``) and timestamp pruning.

With a reporting slack ``D`` the monitor replays the trace rows in the order
they were reported, buffering each event until no earlier-timestamped report
can still arrive. With ``timestamp_pruning`` it also removes frontiers that
lie behind events older than the clock-skew bound allows any pending event to
be concurrent with. Neither option may change a verdict.
"""

from __future__ import annotations

import subprocess
import sys
from itertools import permutations
from pathlib import Path
from typing import List, Sequence, Tuple

import pytest

from prove.core.monitor import EPLTLMonitor, MonitorResult

REPO = Path(__file__).parent.parent.parent

# (process index, timestamp) for each reported row, in report order.
Row = Tuple[int, float]


def _write_trace(path: Path, rows: Sequence[Row], k: int) -> List[str]:
    """Write independent local events; return their ids in row order."""
    procs = [f"P{i + 1}" for i in range(k)]

    def vc(values: Sequence[int]) -> str:
        return ";".join(f"{p}:{c}" for p, c in zip(procs, values))

    lines = [
        "# system_processes: " + "|".join(procs),
        "eid,processes,vc,timestamp,props,event_type,msg_partner",
    ]
    for i, p in enumerate(procs):
        lines.append(f"i{p},{p},{vc([int(j == i) for j in range(k)])},0.0,,local,")
    # Number the events of each process by timestamp, not by row position.
    index = {}
    for p in range(k):
        stamps = sorted(t for q, t in rows if q == p)
        index.update({(p, t): n + 1 for n, t in enumerate(stamps)})
    ids = []
    for p, t in rows:
        n = index[(p, t)]
        letter = chr(ord("a") + p)
        props = "|".join(f"{letter}{j}" for j in range(1, n + 1))
        clock = [n + 1 if j == p else 0 for j in range(k)]
        lines.append(f"{letter}{n},{procs[p]},{vc(clock)},{t},{props},local,")
        ids.append(f"{letter}{n}")
    path.write_text("\n".join(lines) + "\n")
    return ids


def _witness(order: Sequence[str]) -> str:
    """Formula satisfied exactly by the linearization ``order``."""
    return " & ".join(f"(TRUE S ({x} & !{y}))" for x, y in zip(order, order[1:]))


def _run(trace: Path, formula: str, tmp_path: Path, epsilon: float, **kwargs) -> MonitorResult:
    prop = tmp_path / "p.prop"
    prop.write_text(formula + "\n")
    return EPLTLMonitor.from_files(prop, trace, epsilon=epsilon, **kwargs).run_from_trace()


MODES = [
    {},
    {"reporting_slack": 0.5},
    {"reporting_slack": 0.5, "timestamp_pruning": True},
]


class TestArgumentValidation:
    """Invalid combinations are rejected when the monitor is created."""

    def _make(self, tmp_path: Path, epsilon: float, **kwargs) -> EPLTLMonitor:
        trace = tmp_path / "t.csv"
        _write_trace(trace, [(0, 1.0), (1, 2.0)], 2)
        prop = tmp_path / "p.prop"
        prop.write_text("a1\n")
        return EPLTLMonitor.from_files(prop, trace, epsilon=epsilon, **kwargs)

    def test_replay_requires_finite_epsilon(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="finite"):
            self._make(tmp_path, float("inf"), reporting_slack=1.0)

    def test_negative_slack_rejected(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="nonnegative"):
            self._make(tmp_path, 1.0, reporting_slack=-0.1)

    def test_pruning_requires_slack(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="requires a reporting slack"):
            self._make(tmp_path, 1.0, timestamp_pruning=True)

    def test_report_later_than_slack_rejected(self, tmp_path: Path) -> None:
        """A report whose timestamp is more than D behind the newest one."""
        trace = tmp_path / "t.csv"
        _write_trace(trace, [(1, 5.0), (0, 1.0)], 2)
        with pytest.raises(ValueError, match="reporting slack bound"):
            _run(trace, "a1", tmp_path, 1.0, reporting_slack=0.5)


class TestVerdictsUnchanged:
    """Replay and pruning give the same verdict as the offline run."""

    @pytest.mark.parametrize("epsilon", [0.0, 0.8, 1.5, 10.0])
    def test_every_candidate_order_agrees(self, epsilon: float, tmp_path: Path) -> None:
        rows = [(0, 1.0), (1, 1.4), (0, 2.0), (2, 2.3), (1, 3.1), (0, 3.6)]
        trace = tmp_path / "t.csv"
        ids = _write_trace(trace, rows, 3)
        some_satisfied = some_violated = False
        for order in permutations(ids, 3):
            formula = _witness(order)
            verdicts = [_run(trace, formula, tmp_path, epsilon, **m).satisfied for m in MODES]
            assert verdicts[1] == verdicts[0], f"replay differs for {order}"
            assert verdicts[2] == verdicts[0], f"pruning differs for {order}"
            some_satisfied |= verdicts[0]
            some_violated |= not verdicts[0]
        assert some_satisfied and some_violated

    def test_reports_out_of_timestamp_order_within_slack(self, tmp_path: Path) -> None:
        """Rows arrive slightly out of timestamp order; the verdict is unaffected."""
        in_order = [(0, 1.0), (1, 1.3), (0, 2.0), (1, 2.4)]
        shuffled = [(1, 1.3), (0, 1.0), (1, 2.4), (0, 2.0)]
        a = tmp_path / "a.csv"
        b = tmp_path / "b.csv"
        _write_trace(a, in_order, 2)
        _write_trace(b, shuffled, 2)
        for order in permutations(["a1", "a2", "b1", "b2"], 2):
            formula = _witness(order)
            expected = _run(a, formula, tmp_path, 1.0).satisfied
            for mode in MODES[1:]:
                assert _run(b, formula, tmp_path, 1.0, **mode).satisfied == expected


class TestTimestampPruning:
    """Pruning removes frontiers that the coverage rule cannot remove."""

    def _idle_process_trace(self, tmp_path: Path) -> Path:
        # P2 never reports an event, so the coverage rule never covers it.
        trace = tmp_path / "idle.csv"
        _write_trace(trace, [(0, float(t)) for t in range(1, 21)], 2)
        return trace

    def test_idle_process_frontiers_are_pruned(self, tmp_path: Path) -> None:
        trace = self._idle_process_trace(tmp_path)
        plain = _run(trace, "a20", tmp_path, 1.0, reporting_slack=0.5)
        pruned = _run(trace, "a20", tmp_path, 1.0, reporting_slack=0.5, timestamp_pruning=True)

        assert plain.satisfied and pruned.satisfied
        assert plain.statistics["timestamp_nodes_removed"] == 0
        assert pruned.statistics["timestamp_nodes_removed"] > 0
        assert pruned.statistics["node_count"] < plain.statistics["node_count"]
        assert (
            pruned.statistics["peak_retained_frontiers"]
            < plain.statistics["peak_retained_frontiers"]
        )

    def test_statistics_keys(self, tmp_path: Path) -> None:
        stats = _run(self._idle_process_trace(tmp_path), "a1", tmp_path, 1.0).statistics
        for key in (
            "timestamp_nodes_removed",
            "nodes_created",
            "peak_live_frontiers",
            "peak_retained_frontiers",
        ):
            assert key in stats


class TestCLI:
    """The options are reachable from the command line."""

    def _cli(self, tmp_path: Path, *extra: str) -> subprocess.CompletedProcess[str]:
        trace = tmp_path / "idle.csv"
        _write_trace(trace, [(0, float(t)) for t in range(1, 11)], 2)
        prop = tmp_path / "p.prop"
        prop.write_text("a10\n")
        cmd = [sys.executable, "-m", "prove", "-p", str(prop), "-t", str(trace), *extra]
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30, cwd=str(REPO))

    def test_replay_with_pruning(self, tmp_path: Path) -> None:
        result = self._cli(
            tmp_path, "-e", "1.0", "--reporting-slack", "0.5", "--timestamp-pruning", "--stats"
        )
        assert result.returncode == 0
        assert "SATISFIED" in result.stdout
        assert "Timestamp Nodes Removed" in result.stdout
