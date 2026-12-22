"""
Main monitor orchestration for EPLTL verification.

Coordinates event ordering, sliding window graph construction,
EPLTL summary computation, and verdict reporting for verifying
temporal properties over partial order executions.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from heapq import heappop, heappush
from math import isfinite
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from prove.core.event import Event
from prove.core.partial_order import PartialOrder
from prove.core.sliding_window import SlidingWindowGraph
from prove.parser.ast_nodes import Formula
from prove.parser.formula import parse_formula
from prove.utils.logger import LogLevel, MonitorLogger
from prove.utils.trace_reader import TraceReader


@dataclass
class MonitorResult:
    """
    Result of monitoring a trace against a property.

    Attributes:
        satisfied: Whether the property is satisfied.
        verdict: Human-readable verdict string.
        witness: Optional witness path (list of events).
        statistics: Dictionary of monitoring statistics.
    """

    satisfied: bool
    verdict: str
    witness: Optional[List[Event]]
    statistics: Dict[str, Any]


class EPLTLMonitor:
    """
    Main monitor for EPLTL properties over partial order executions.

    Orchestrates:
    1. Computing the complete partial order (offline)
    2. Identifying initial events and processing order
    3. Sliding window graph construction
    4. EPLTL summary computation
    5. Verdict reporting

    Attributes:
        formula: The EPLTL formula to verify.
        processes: Set of process IDs.
        epsilon: Maximum clock skew.
        logger: Logger for output.
    """

    def __init__(
        self,
        formula: Formula,
        processes: Iterable[str],
        epsilon: float = float("inf"),
        logger: Optional[MonitorLogger] = None,
        full_graph: bool = False,
        *,
        reporting_slack: Optional[float] = None,
        timestamp_pruning: bool = False,
    ) -> None:
        """
        Initialize the monitor.

        Args:
            formula: The EPLTL formula to verify.
            processes: Set of process IDs in the system.
            epsilon: Maximum clock skew (default: infinity).
            logger: Optional logger for debug output.
            full_graph: If True, record graph snapshots for step-by-step
                       visualization (``--full-graph``).
            reporting_slack: When supplied, replay events in report order with
                             this upper bound on timestamp lateness.
            timestamp_pruning: Remove frontiers behind expired events during replay.
        """
        if reporting_slack is not None:
            if not isfinite(reporting_slack) or reporting_slack < 0:
                raise ValueError("Reporting slack must be finite and nonnegative")
            if not isfinite(epsilon) or epsilon < 0:
                raise ValueError("Report replay requires a finite, nonnegative clock skew")
        if timestamp_pruning and reporting_slack is None:
            raise ValueError("Timestamp pruning requires a reporting slack bound")
        self.formula: Formula = formula
        self.processes: frozenset[str] = frozenset(processes)
        self.epsilon: float = epsilon
        self.logger: MonitorLogger = logger or MonitorLogger(LogLevel.SILENT)
        self.full_graph: bool = full_graph
        self.reporting_slack = reporting_slack
        self.timestamp_pruning = timestamp_pruning

        # Will be initialized when events are provided
        self._graph: Optional[SlidingWindowGraph] = None
        self._trace_data: Optional[object] = None

        # For from_files: store loaded trace data
        self._loaded_events: Optional[List[Event]] = None
        self._loaded_partial_order: Optional[PartialOrder] = None

    def run(self, events: Iterable[Event]) -> MonitorResult:
        """
        Run monitor on a sequence of events.

        Computes the complete partial order, initializes the sliding
        window graph, processes events in topological order, and
        returns the final verdict.

        Args:
            events: All events in the execution, in report order for replay.

        Returns:
            MonitorResult with verdict and statistics.
        """
        event_list = list(events)
        if not event_list:
            return MonitorResult(
                satisfied=False,
                verdict="VIOLATED: No events to process",
                witness=None,
                statistics={"events_processed": 0},
            )

        po = PartialOrder(event_list, self.epsilon)
        return self._execute(event_list, po)

    def finalize(self) -> MonitorResult:
        """
        Finalize monitoring and return result.

        Call this after all events have been processed.

        Returns:
            MonitorResult with verdict and statistics.
        """
        if self._graph is None:
            return MonitorResult(
                satisfied=False,
                verdict="VIOLATED: Monitor not initialized",
                witness=None,
                statistics={"events_processed": 0},
            )

        is_satisfied, witness = self._graph.get_verdict(self.formula)
        stats = self._graph.get_statistics()

        # Log the maximal frontier
        max_node = self._graph.nodes[self._graph.maximal_node_id]
        frontier_map = {e.process: e.eid for e in max_node.frontier.events}
        self.logger.frontier_info(frontier_map)

        if is_satisfied:
            verdict = "SATISFIED: Property holds for at least one linearization"
            self.logger.verdict_satisfied()
        else:
            verdict = "VIOLATED: Property does not hold for any linearization"
            self.logger.verdict_violated()

        self.logger.statistics(stats)

        return MonitorResult(
            satisfied=is_satisfied,
            verdict=verdict,
            witness=witness,
            statistics=stats,
        )

    def reset(self) -> None:
        """Reset monitor to initial state."""
        self._graph = None

    @classmethod
    def from_files(
        cls,
        property_file: Path,
        trace_file: Path,
        epsilon: Optional[float] = None,
        logger: Optional[MonitorLogger] = None,
        *,
        reporting_slack: Optional[float] = None,
        timestamp_pruning: bool = False,
    ) -> "EPLTLMonitor":
        """
        Create monitor from property and trace files.

        Args:
            property_file: Path to EPLTL formula file (.prop).
            trace_file: Path to trace CSV file.
            epsilon: Override epsilon (if not provided, uses file directive).
            logger: Optional logger.
            reporting_slack: Replay the trace rows in report order using this bound.
            timestamp_pruning: Enable pruning behind expired events during replay.

        Returns:
            Configured EPLTLMonitor ready to run.
        """
        # Parse property
        prop_text = property_file.read_text().strip()
        # Remove comment lines
        formula_lines = [
            line
            for line in prop_text.splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        formula_str = " ".join(formula_lines)
        formula = parse_formula(formula_str)

        # Read trace
        reader = TraceReader(trace_file)
        trace_data = reader.read_all(epsilon=epsilon)

        eps = (
            trace_data.metadata.epsilon if trace_data.metadata.epsilon is not None else float("inf")
        )
        if epsilon is not None:
            eps = epsilon

        monitor = cls(
            formula=formula,
            processes=trace_data.metadata.processes,
            epsilon=eps,
            logger=logger,
            reporting_slack=reporting_slack,
            timestamp_pruning=timestamp_pruning,
        )
        monitor._loaded_events = trace_data.events
        monitor._loaded_partial_order = trace_data.partial_order

        return monitor

    def run_from_trace(self) -> MonitorResult:
        """
        Run monitor using previously loaded trace data (from from_files).

        Returns:
            MonitorResult with verdict and statistics.
        """
        if self._loaded_events is None:
            raise RuntimeError("No trace loaded. Use from_files() to create monitor.")
        return self._run_with_partial_order(self._loaded_events, self._loaded_partial_order)

    def _run_with_partial_order(
        self,
        events: List[Event],
        partial_order: Optional[PartialOrder],
    ) -> MonitorResult:
        """
        Run monitor with a pre-computed partial order.

        Args:
            events: All events.
            partial_order: Pre-computed partial order (or None to compute).

        Returns:
            MonitorResult.
        """
        if not events:
            return MonitorResult(
                satisfied=False,
                verdict="VIOLATED: No events to process",
                witness=None,
                statistics={"events_processed": 0},
            )

        po = partial_order or PartialOrder(events, self.epsilon)
        return self._execute(events, po)

    def _execute(
        self,
        events: List[Event],
        po: PartialOrder,
    ) -> MonitorResult:
        """
        Core execution: log, build graph, process events, finalize.

        Args:
            events: All events.
            po: Complete partial order.

        Returns:
            MonitorResult.
        """
        procs = sorted(self.processes)
        eps_str = "inf" if self.epsilon == float("inf") else str(self.epsilon)
        self.logger.info(f"Loaded {len(events)} events from {len(procs)} processes")
        self.logger.info(f"Processes: {', '.join(procs)}")
        self.logger.info(f"Epsilon: {eps_str}")
        self.logger.info(f"Verifying formula: {self.formula}")

        # Identify initial events (strict VC-based identification)
        initial_events = self._identify_initial_events(events)

        self._graph = SlidingWindowGraph(
            processes=self.processes,
            initial_events=initial_events,
            formula=self.formula,
            partial_order=po,
            record_history=self.full_graph,
        )

        # Log initial events
        for event in initial_events.values():
            self.logger.event_info(
                event.eid,
                event.process,
                event.propositions,
            )

        # Process non-initial events in topological order
        processing_order = po.topological_sort()
        initial_set = set(initial_events.values())
        non_initial = [e for e in processing_order if e not in initial_set]

        if self.reporting_slack is None:
            for event in non_initial:
                self._process_event(self._graph, event)
                self._graph.record_retained_frontiers()
        else:
            if len(processing_order) != len(events):
                raise ValueError("Report replay requires an acyclic partial order")
            self._replay_reports(
                self._graph, events, initial_set, non_initial, self.reporting_slack
            )

        return self.finalize()

    def _process_event(self, graph: SlidingWindowGraph, event: Event) -> None:
        self.logger.event_info(event.eid, event.process, event.propositions)
        self.logger.event_processed(event.eid, len(graph.nodes))
        graph.process_event(event)

    def _replay_reports(
        self,
        graph: SlidingWindowGraph,
        reports: List[Event],
        initial_events: set[Event],
        processing_order: List[Event],
        reporting_slack: float,
    ) -> None:
        """Replay a finite report stream using the same order in both modes."""
        if any(not isfinite(event.timestamp) for event in reports) or any(
            left.timestamp > right.timestamp
            for left, right in zip(processing_order, processing_order[1:])
        ):
            raise ValueError("Report replay requires finite, causally monotone timestamps")

        t_max = max(event.timestamp for event in initial_events)
        # The offline topological order breaks ties between equal timestamps.
        rank = {event: index for index, event in enumerate(processing_order)}
        buffered: list[tuple[float, int, Event]] = []
        recent: deque[Event] = deque()
        for report in reports:
            if report in initial_events:
                continue
            if report.timestamp < t_max - reporting_slack:
                raise ValueError(f"Report {report.eid!r} violates the reporting slack bound")
            heappush(buffered, (report.timestamp, rank[report], report))
            t_max = max(t_max, report.timestamp)
            watermark = t_max - reporting_slack

            # Both modes process the closed part of the report stream before pruning.
            while buffered and buffered[0][0] < watermark:
                _, _, event = heappop(buffered)
                self._process_event(graph, event)
                if self.timestamp_pruning:
                    recent.append(event)

            if self.timestamp_pruning:
                anchors: Dict[str, Event] = {}
                while recent and watermark - recent[0].timestamp > self.epsilon:
                    event = recent.popleft()
                    anchors[event.process] = event
                if anchors:
                    graph.prune_behind(anchors)
            graph.record_retained_frontiers()

        # Flush the final reports without inventing a later pruning cutoff.
        while buffered:
            _, _, event = heappop(buffered)
            self._process_event(graph, event)
            graph.record_retained_frontiers()

    def _identify_initial_events(
        self,
        events: List[Event],
    ) -> Dict[str, Event]:
        """
        Identify the initial event for each process using vector clock structure.

        An initial event ιₚ for process p has:
        VC[p] = 1 and VC[q] = 0 for all q ≠ p.

        Args:
            events: All events.

        Returns:
            Dictionary mapping process ID to its initial event.

        Raises:
            ValueError: If any process lacks a valid initial event.
        """
        initial: Dict[str, Event] = {}

        for event in events:
            p = event.process
            if p not in self.processes:
                continue
            vc = event.vector_clock
            if vc.clock.get(p, 0) == 1 and all(
                vc.clock.get(q, 0) == 0 for q in self.processes if q != p
            ):
                if p in initial:
                    raise ValueError(
                        f"Process {p}: multiple initial event candidates: "
                        f"{initial[p].eid}, {event.eid}"
                    )
                initial[p] = event

        missing = self.processes - initial.keys()
        if missing:
            raise ValueError(
                f"No initial event found for process(es): {sorted(missing)}. "
                f"Expected VC[p]=1, VC[q]=0 for all q≠p."
            )

        return initial
