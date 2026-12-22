"""
Sliding window graph for EPLTL verification.

Maintains the relevant portion of the global state DAG, where nodes
represent frontiers and edges represent the immediate successor relation
labeled with events. Supports backward propagation (commutation) and
redundant node removal.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from prove.core.event import Event
from prove.core.frontier import Frontier
from prove.core.message_queue import MessageQueueHandler
from prove.core.partial_order import PartialOrder
from prove.core.summary import Summary
from prove.parser.ast_nodes import Formula


@dataclass
class GraphNode:
    """
    A node in the sliding window graph.

    Attributes:
        node_id: Unique identifier for this node.
        frontier: The frontier (global state) at this node.
        summaries: Set of EPLTL summaries for paths ending here.
        covered_processes: Processes with events after this node.
    """

    node_id: int
    frontier: Frontier
    summaries: Set[Summary] = field(default_factory=set)
    covered_processes: Set[str] = field(default_factory=set)

    def __repr__(self) -> str:
        return (
            f"GraphNode(id={self.node_id}, frontier={self.frontier}, "
            f"summaries={len(self.summaries)}, "
            f"covered={self.covered_processes})"
        )


@dataclass(frozen=True)
class GraphEdge:
    """
    An edge in the sliding window graph.

    Attributes:
        source: Source node ID.
        target: Target node ID.
        event: The event labeling this edge.
    """

    source: int
    target: int
    event: Event


@dataclass
class GraphSnapshot:
    """
    A lightweight snapshot of the graph state at a point in time.

    Used by ``--full-graph`` to record the graph after each event
    is processed (before pruning), enabling step-by-step visualization.

    Attributes:
        label: Description of this snapshot ("init" or event eid).
        nodes: Mapping from node ID to frontier event IDs.
        edges: Set of (source_id, event_eid, target_id) tuples.
        maximal_node_id: The maximal node at this point.
    """

    label: str
    nodes: Dict[int, Tuple[int, ...]]  # node_id -> sorted frontier event eids
    edges: Set[Tuple[int, str, int]]  # (source, event_eid, target)
    maximal_node_id: int


class SlidingWindowGraph:
    """
    The sliding window graph for EPLTL verification.

    Nodes represent frontiers, edges represent the immediate successor
    relation labeled with events. The graph supports backward propagation
    (commutation of independent events) and redundant node removal.

    Attributes:
        nodes: Dictionary of node_id to GraphNode.
        edges: Set of GraphEdge objects.
        maximal_node_id: ID of the current maximal frontier.
        processes: All processes in the system.
        partial_order: Complete partial order relation.
    """

    def __init__(
        self,
        processes: Iterable[str],
        initial_events: Dict[str, Event],
        formula: Formula,
        partial_order: PartialOrder,
        record_history: bool = False,
    ) -> None:
        """
        Initialize with initial frontier and formula.

        Args:
            processes: All process IDs in the system.
            initial_events: Dictionary mapping each process to its initial event.
            formula: The EPLTL formula to verify.
            partial_order: Complete partial order for event ordering.
            record_history: If True, save a snapshot after each event
                           (used by ``--full-graph`` visualization).
        """
        self.processes: frozenset[str] = frozenset(processes)
        self.formula: Formula = formula
        self.partial_order: PartialOrder = partial_order
        self._record_history: bool = record_history
        self.history: List[GraphSnapshot] = []

        self.nodes: Dict[int, GraphNode] = {}
        self.edges: Set[GraphEdge] = set()
        self._next_node_id: int = 0
        self._nodes_removed: int = 0
        self._timestamp_nodes_removed = 0
        self._peak_live_frontiers = 0
        self._peak_retained_frontiers = 1
        self._events_processed: int = 0

        # Adjacency: node_id -> list of (event, target_node_id)
        self._outgoing: Dict[int, List[Tuple[Event, int]]] = {}
        # Reverse adjacency: node_id -> list of (event, source_node_id)
        self._incoming: Dict[int, List[Tuple[Event, int]]] = {}
        # O(1) frontier-to-node lookup
        self._frontier_to_node: Dict[Frontier, int] = {}

        # Paper Section 2.1.4: track Γ(sender, receiver) along the maximal
        # processing chain so receive enablement can be verified explicitly.
        self._message_queue: MessageQueueHandler = MessageQueueHandler(self.processes)

        initial_frontier = Frontier.from_mapping(initial_events)
        global_props = initial_frontier.global_state()
        initial_summary = self._create_initial_summary(global_props)
        s0 = self._create_node(initial_frontier)
        s0.summaries.add(initial_summary)
        self.maximal_node_id: int = s0.node_id

        if self._record_history:
            self._take_snapshot("init")

    def _create_initial_summary(self, global_props: frozenset[str]) -> Summary:
        """Create the initial summary, evaluated against the initial global state."""
        s = Summary.initial(self.formula)
        # Update with a synthetic event carrying the global state propositions
        dummy = Event(
            eid="__init__",
            process="__init__",
            vector_clock=None,  # type: ignore[arg-type]
            timestamp=0.0,
            propositions=global_props,
        )
        return s.update(dummy, self.formula)

    def _create_node(self, frontier: Frontier) -> GraphNode:
        """Create a new graph node with the given frontier."""
        nid = self._next_node_id
        self._next_node_id += 1
        node = GraphNode(node_id=nid, frontier=frontier)
        self.nodes[nid] = node
        self._peak_live_frontiers = max(self._peak_live_frontiers, len(self.nodes))
        self._outgoing[nid] = []
        self._incoming[nid] = []
        self._frontier_to_node[frontier] = nid
        return node

    def _add_edge(
        self,
        source_id: int,
        event: Event,
        target_id: int,
        new_edges: Optional[List[GraphEdge]] = None,
    ) -> None:
        """Add an edge from source to target labeled with event."""
        edge = GraphEdge(source=source_id, target=target_id, event=event)
        self.edges.add(edge)
        self._outgoing[source_id].append((event, target_id))
        self._incoming[target_id].append((event, source_id))
        if new_edges is not None:
            new_edges.append(edge)

    def _has_edge_with_event(self, source_id: int, event: Event) -> Optional[int]:
        """Return target node ID if source has an outgoing edge with this event."""
        for ev, tid in self._outgoing.get(source_id, []):
            if ev is event:
                return tid
        return None

    def _find_node_with_frontier(self, frontier: Frontier) -> Optional[int]:
        """Find an existing node with the given frontier, or None. O(1) lookup."""
        return self._frontier_to_node.get(frontier)

    def _can_commute(self, new_event: Event, edge_event: Event) -> bool:
        """
        Check if new_event can commute backward over an edge labeled edge_event.

        Conditions for commutation:
        1. Events are independent: pr(new_event) != pr(edge_event)
        2. Timing allows: NOT (t(new_event) - t(edge_event) > epsilon)
        3. Not causally ordered: edge_event is not before new_event in
           the complete partial order (which includes VC ordering).
           If edge_event ≺ new_event, then new_event depends on
           edge_event and cannot be moved before it.
        """
        # Condition 1: process independence
        if new_event.process == edge_event.process:
            return False
        # Timing constraint: commutation blocked when t(e) - t(f) > ε
        if (new_event.timestamp - edge_event.timestamp) > self.partial_order.epsilon:
            return False
        # Condition 3: not causally ordered
        if self.partial_order.is_before(edge_event, new_event):
            return False
        return True

    # ------------------------------------------------------------------ #
    # Main event processing
    # ------------------------------------------------------------------ #

    def process_event(self, event: Event) -> None:
        """
        Process a new event, updating the graph.

        Steps:
        1. Verify the event is enabled from the maximal frontier
           (paper Section 4 enablement predicate, including the
           message-queue check for receive events from Section 2.1.4).
        2. Add edge from maximal node to new node.
        3. Backward propagation (commutation).
        4. Update summaries for all new edges.
        5. Update message queue for send/receive events.
        6. Update covered processes (backward along incoming edges).
        7. Remove redundant nodes.
        """
        self._events_processed += 1
        new_edges: List[GraphEdge] = []

        old_max_id = self.maximal_node_id
        old_max_node = self.nodes[old_max_id]

        # Paper Section 4 enablement predicate, decomposed into the three
        # conditions checked in their natural homes:
        #   - Conditions 1 (history-closure) and 3 (timing): verified by
        #     Frontier.is_event_enabled_fast in O(k) using the vector-clock
        #     structure. The offline topological order satisfies the
        #     fast variant's preconditions; the slower
        #     Frontier.is_event_enabled is the literal full-predecessor
        #     enumeration retained for direct testing.
        #   - Condition 2 (Γ(sender, receiver) > 0 for receive events):
        #     verified against the graph's MessageQueueHandler, since
        #     queue state lives in the graph rather than the frontier.
        if not old_max_node.frontier.is_event_enabled_fast(event):
            raise RuntimeError(
                f"Event {event.eid!r} is not enabled from the maximal frontier "
                f"(violates paper Section 4 Conditions 1 and 3)."
            )
        if event.is_receive():
            sender = event.source_process
            receiver = event.process
            if not self._message_queue.can_receive(sender, receiver):
                raise RuntimeError(
                    f"Receive event {event.eid!r} is not enabled: "
                    f"no pending message from {sender!r} to {receiver!r} "
                    f"(violates paper Section 4 Condition 2)."
                )

        new_frontier = old_max_node.frontier.successor(event, self.partial_order)
        new_max_node = self._create_node(new_frontier)
        self._add_edge(old_max_id, event, new_max_node.node_id, new_edges)

        # Commute event backward over independent edges
        self._backward_propagate(event, old_max_id, new_edges)

        self._propagate_summaries(new_edges)
        self.maximal_node_id = new_max_node.node_id

        # Update Γ counters along the maximal chain (paper Section 2.1.4).
        if event.is_send():
            self._message_queue = self._message_queue.send(event.process, event.target_process)
        elif event.is_receive():
            self._message_queue = self._message_queue.receive(event.source_process, event.process)

        self._update_covered_processes(event)

        # Snapshot before pruning (for --full-graph visualization)
        if self._record_history:
            self._take_snapshot(event.eid)

        self._remove_redundant_nodes()

    def _backward_propagate(self, event: Event, start_id: int, new_edges: List[GraphEdge]) -> None:
        """
        Propagate event backward over independent edges (DFS).

        For each incoming edge (s'' --f--> s') where f and event are
        independent (can commute), create the commuted diamond.
        """
        visited: Set[int] = {start_id}
        stack: List[int] = [start_id]

        while stack:
            current_id = stack.pop()

            for edge_event, source_id in list(self._incoming.get(current_id, [])):
                if not self._can_commute(event, edge_event):
                    continue

                # Commutation diamond: source --event--> r --edge_event--> join.
                # The first edge may already exist from another path, while the
                # second is still missing, so the two are checked separately.
                r_id = self._has_edge_with_event(source_id, event)
                if r_id is None:
                    source_node = self.nodes[source_id]
                    r_frontier = source_node.frontier.successor(event, self.partial_order)
                    r_id = self._find_node_with_frontier(r_frontier)
                    if r_id is None:
                        r_id = self._create_node(r_frontier).node_id
                    self._add_edge(source_id, event, r_id, new_edges)

                if self._has_edge_with_event(r_id, edge_event) is None:
                    join_frontier = self.nodes[r_id].frontier.successor(
                        edge_event, self.partial_order
                    )
                    join_id = self._find_node_with_frontier(join_frontier)
                    if join_id is None:
                        join_id = self._create_node(join_frontier).node_id
                    self._add_edge(r_id, edge_event, join_id, new_edges)

                if source_id not in visited:
                    visited.add(source_id)
                    stack.append(source_id)

    def _cut_size(self, node_id: int) -> int:
        """Number of events in the cut represented by a node."""
        mapping = self.nodes[node_id].frontier.process_to_event
        return sum(ev.vector_clock._clock[p] for p, ev in mapping.items())

    def _propagate_summaries(self, new_edges: List[GraphEdge]) -> None:
        """
        Propagate summaries through all new edges.

        Edges are processed in increasing order of the size of their source
        cut. Every edge adds one event, so all the edges entering a node are
        processed before any edge leaving it, and a single pass suffices.
        """
        for edge in sorted(new_edges, key=lambda e: self._cut_size(e.source)):
            source_node = self.nodes[edge.source]
            target_node = self.nodes[edge.target]
            state_event = Event(
                eid=edge.event.eid,
                process=edge.event.process,
                vector_clock=edge.event.vector_clock,
                timestamp=edge.event.timestamp,
                propositions=target_node.frontier.global_state(),
            )
            for summary in source_node.summaries:
                target_node.summaries.add(summary.update(state_event, self.formula))

    def _update_covered_processes(self, event: Event) -> None:
        """
        Propagate the event's process backward from the maximal node along
        incoming edges, per paper Section 3.2.3 step 4:

            R_{s_m} := R_{s_m} ∪ {pr(e)}
            for each edge t --f--> t': R_t := R_t ∪ {pr(e)}

        The traversal starts at the new maximal node and walks backward
        through ``_incoming`` edges, marking ``covered_processes`` on every
        ancestor reached. The maximal node itself is excluded.
        """
        proc = event.process
        visited: Set[int] = {self.maximal_node_id}
        stack: List[int] = [self.maximal_node_id]

        while stack:
            current_id = stack.pop()
            for _edge_event, source_id in self._incoming.get(current_id, []):
                if source_id in visited:
                    continue
                visited.add(source_id)
                # A cut that already contains the event is not covered by it.
                source_node = self.nodes[source_id]
                if source_node.frontier.process_to_event[proc] is not event:
                    source_node.covered_processes.add(proc)
                stack.append(source_id)

    def _remove_redundant_nodes(self) -> None:
        """
        Remove nodes where all processes are covered.

        A node is redundant when R_s = P (all processes have events
        after this node), meaning it can never affect the final verdict.
        """
        to_remove: List[int] = []
        for nid, node in self.nodes.items():
            if nid == self.maximal_node_id:
                continue
            if node.covered_processes >= self.processes:
                to_remove.append(nid)

        for nid in to_remove:
            self._remove_node(nid)
            self._nodes_removed += 1

    def prune_behind(self, anchors: Dict[str, Event]) -> None:
        """Drop frontiers omitting a processed predecessor of every pending event.

        The caller supplies the newest such predecessor on each affected
        process. This runs after summary propagation, so retained nodes
        already carry the contributions of paths through the removed nodes.
        """
        obsolete = [
            node_id
            for node_id, node in self.nodes.items()
            if any(
                node.frontier.process_to_event[p].causally_before(anchor)
                for p, anchor in anchors.items()
            )
        ]
        for node_id in obsolete:
            self._remove_node(node_id)
        self._timestamp_nodes_removed += len(obsolete)
        self._nodes_removed += len(obsolete)

    def record_retained_frontiers(self) -> None:
        """Sample the graph size after the pruning for a processing step."""
        self._peak_retained_frontiers = max(self._peak_retained_frontiers, len(self.nodes))

    def _remove_node(self, node_id: int) -> None:
        """Remove a node and all its edges from the graph."""
        # Build edges to remove from adjacency lists (O(degree) instead of O(|E|))
        edges_to_remove: set[GraphEdge] = set()
        for ev, tid in self._outgoing.get(node_id, []):
            edges_to_remove.add(GraphEdge(source=node_id, target=tid, event=ev))
            self._incoming[tid] = [(e, s) for e, s in self._incoming.get(tid, []) if s != node_id]
        for ev, sid in self._incoming.get(node_id, []):
            edges_to_remove.add(GraphEdge(source=sid, target=node_id, event=ev))
            self._outgoing[sid] = [(e, t) for e, t in self._outgoing.get(sid, []) if t != node_id]

        self.edges -= edges_to_remove

        # Remove from frontier lookup
        node = self.nodes[node_id]
        self._frontier_to_node.pop(node.frontier, None)

        del self._outgoing[node_id]
        del self._incoming[node_id]
        del self.nodes[node_id]

    # ------------------------------------------------------------------ #
    # History / snapshots
    # ------------------------------------------------------------------ #

    def _take_snapshot(self, label: str) -> None:
        """Save a lightweight snapshot of the current graph state."""
        snap_nodes: Dict[int, Tuple[int, ...]] = {}
        for nid, node in self.nodes.items():
            snap_nodes[nid] = tuple(sorted(e.eid for e in node.frontier.events))

        snap_edges: Set[Tuple[int, str, int]] = set()
        for edge in self.edges:
            snap_edges.add((edge.source, edge.event.eid, edge.target))

        self.history.append(
            GraphSnapshot(
                label=label,
                nodes=snap_nodes,
                edges=snap_edges,
                maximal_node_id=self.maximal_node_id,
            )
        )

    # ------------------------------------------------------------------ #
    # Verdict
    # ------------------------------------------------------------------ #

    def get_verdict(self, formula: Formula) -> Tuple[bool, Optional[List[Event]]]:
        """
        Check if formula is satisfied at maximal frontier.

        The property is satisfied (existentially) if at least one
        summary at the maximal node evaluates the formula to True.

        Returns:
            (is_satisfied, witness_path or None)
        """
        max_node = self.nodes[self.maximal_node_id]
        for summary in max_node.summaries:
            if summary.evaluate(formula):
                return True, None
        return False, None

    # ------------------------------------------------------------------ #
    # Statistics
    # ------------------------------------------------------------------ #

    def get_statistics(self) -> Dict[str, Any]:
        """Return statistics about the graph."""
        max_summaries = max((len(n.summaries) for n in self.nodes.values()), default=0)
        return {
            "node_count": len(self.nodes),
            "edge_count": len(self.edges),
            "nodes_removed": self._nodes_removed,
            "timestamp_nodes_removed": self._timestamp_nodes_removed,
            "nodes_created": self._next_node_id,
            "peak_live_frontiers": self._peak_live_frontiers,
            "peak_retained_frontiers": self._peak_retained_frontiers,
            "max_summaries": max_summaries,
            "events_processed": self._events_processed,
        }
