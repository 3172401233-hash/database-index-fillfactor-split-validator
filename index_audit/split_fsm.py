"""Page-split state machine for simulated B-tree index pages.

The state machine is intentionally explicit: every split walks the phases

    READY -> CHECKING_FILL -> SPLIT_REQUIRED -> ALLOCATING_PAGE
          -> REDISTRIBUTING -> UPDATE_PARENT -> COMMITTED

and any invariant failure terminates in FAILED.  The same split executor is
used by the insert path (which can cascade into parent/root splits, the
mechanism that makes tree height grow) and by tests that drive a single split.

Modeling note
--------------
In this *simulated* audit model ``fillfactor`` is the occupancy ratio at which
a page is considered ready to split (``trigger = ceil(capacity * ff / 100)``).
A low fillfactor therefore triggers splits earlier and more often, matching
the scenario described in the task.  This is a simplified teaching model, not
the exact PostgreSQL fillfactor semantics (where fillfactor mainly controls
initial/bulk-load packing and splits happen when a page is full).  Every page
handled here is a simulated ``PageSpec``.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from .models import (
    IndexEntry,
    PageSpec,
    SplitEvent,
    SplitPhase,
    PageKind,
    PageLifecycle,
)
from .tree import resolve_chain, find_roots


class SplitViolation(ValueError):
    """Raised when a split cannot be performed without violating invariants."""

    def __init__(self, message: str, code: str = "SPLIT_VIOLATION",
                 refs: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.code = code
        self.refs = refs or {}


class InvalidTransition(SplitViolation):
    """Raised when the split FSM is asked to take an illegal transition."""


class SplitFSM:
    """Tiny explicit finite-state machine for one split operation."""

    TRANSITIONS: Dict[SplitPhase, set] = {
        SplitPhase.READY: {SplitPhase.CHECKING_FILL},
        SplitPhase.CHECKING_FILL: {SplitPhase.SPLIT_REQUIRED},
        SplitPhase.SPLIT_REQUIRED: {SplitPhase.ALLOCATING_PAGE},
        SplitPhase.ALLOCATING_PAGE: {SplitPhase.REDISTRIBUTING},
        SplitPhase.REDISTRIBUTING: {SplitPhase.UPDATE_PARENT},
        SplitPhase.UPDATE_PARENT: {SplitPhase.COMMITTED},
        SplitPhase.COMMITTED: set(),
        SplitPhase.FAILED: set(),
    }

    def __init__(self) -> None:
        self.phase = SplitPhase.READY
        self.trace: List[Dict[str, str]] = [
            {"phase": SplitPhase.READY.value, "note": "state machine initialized"}
        ]

    def advance(self, phase: SplitPhase, note: str = "") -> SplitPhase:
        if phase == self.phase:
            return phase
        allowed = self.TRANSITIONS.get(self.phase, set())
        if phase not in allowed:
            raise InvalidTransition(
                "illegal split transition %s -> %s" % (self.phase.value, phase.value),
                code="INVALID_FSM_TRANSITION",
                refs={"from": self.phase.value, "to": phase.value},
            )
        self.phase = phase
        self.trace.append({"phase": phase.value, "note": note})
        return phase

    def fail(self, reason: str) -> SplitPhase:
        self.phase = SplitPhase.FAILED
        self.trace.append({"phase": SplitPhase.FAILED.value, "note": reason})
        return self.phase

    @property
    def committed(self) -> bool:
        return self.phase == SplitPhase.COMMITTED


class PageAllocator:
    """Allocates unique page-instance ids and reusable physical page numbers."""

    def __init__(self, start_page_no: int = 1, pid_prefix: str = "pg") -> None:
        self._next_page_no = int(start_page_no)
        self._pid_counter = 0
        self.pid_prefix = pid_prefix
        self.page_no_owner: Dict[int, str] = {}

    def next_page_no(self) -> int:
        page_no = self._next_page_no
        self._next_page_no += 1
        return page_no

    def new_pid(self, label: str = "page") -> str:
        self._pid_counter += 1
        return "%s_%s%d" % (self.pid_prefix, label, self._pid_counter)

    def register(self, pid: str, page_no: int) -> None:
        self.page_no_owner[int(page_no)] = pid


class SplitStateMachine:
    """Executes inserts and page splits on a registry of simulated pages."""

    def __init__(
        self,
        pages: Optional[List[PageSpec]] = None,
        root_pid: Optional[str] = None,
        fillfactor: int = 70,
        capacity: int = 16,
        key_min: Optional[int] = None,
        key_max: Optional[int] = None,
        allocator: Optional[PageAllocator] = None,
        pid_prefix: str = "pg",
    ) -> None:
        pages = pages or []
        self.pages: Dict[str, PageSpec] = {}
        for page in pages:
            if page.pid in self.pages:
                raise SplitViolation("duplicate page pid: %s" % page.pid)
            self.pages[page.pid] = page

        max_no = max((p.page_no for p in pages), default=0)
        self.allocator = allocator or PageAllocator(
            start_page_no=max_no + 1, pid_prefix=pid_prefix
        )
        for page in pages:
            self.allocator.register(page.pid, page.page_no)

        self.fillfactor = int(fillfactor)
        self.capacity = int(capacity)
        self.key_min = key_min
        self.key_max = key_max
        self.events: List[SplitEvent] = []

        if root_pid is not None:
            if root_pid not in self.pages:
                raise SplitViolation("unknown root pid: %s" % root_pid)
            self.root_pid = root_pid
        else:
            roots = find_roots(self.pages)
            self.root_pid = roots[0] if roots else None

    # -- threshold / fill --------------------------------------------------

    def split_trigger(self, page: PageSpec) -> int:
        """Occupancy count at which the page should split."""
        ff = page.effective_fillfactor(self.fillfactor)
        ff = max(1, min(100, int(ff)))
        ratio = ff / 100.0
        return max(2, int(math.ceil(page.capacity * ratio)))

    def needs_split(self, page: PageSpec) -> bool:
        trigger = self.split_trigger(page)
        if page.kind == PageKind.LEAF.value:
            return len(page.entries) >= trigger
        return len(page.children) >= trigger

    def occupancy_ratio(self, page: PageSpec) -> float:
        if page.kind == PageKind.LEAF.value:
            count = len(page.entries)
        else:
            count = len(page.children)
        return count / float(max(1, page.capacity))

    # -- insert path -------------------------------------------------------

    def insert(self, key: int, tid: str, seq: int = 0,
               root_pid: Optional[str] = None) -> List[SplitEvent]:
        """Insert one entry and run any required (cascading) splits."""
        root = root_pid or self.root_pid
        if root is None:
            raise SplitViolation("machine has no root page")
        if self.key_min is not None and key < self.key_min:
            raise SplitViolation(
                "key %d below key_min %s" % (key, self.key_min),
                code="KEY_OUT_OF_RANGE",
            )
        if self.key_max is not None and key > self.key_max:
            raise SplitViolation(
                "key %d above key_max %s" % (key, self.key_max),
                code="KEY_OUT_OF_RANGE",
            )

        _chain, leaf, errors = resolve_chain(self.pages, root, key)
        if errors or leaf is None:
            raise SplitViolation(
                "cannot route key %d: %s" % (key, "; ".join(errors)),
                code="ROUTING_FAILED",
                refs={"key": key, "root": root},
            )

        leaf.entries.append(IndexEntry(key=key, tid=tid, seq=seq))
        leaf.entries.sort(key=lambda entry: (entry.key, entry.tid))

        produced: List[SplitEvent] = []
        current: Optional[PageSpec] = leaf
        while current is not None and self.needs_split(current):
            event = self.split_page(current.pid, seq=seq)
            produced.append(event)
            self.events.append(event)
            # A root split just installed a brand-new root with two children;
            # the cascade is complete for this insert.
            if event.new_root:
                break
            parent_pid = event.parent
            current = self.pages.get(parent_pid) if parent_pid else None
        return produced

    def insert_many(self, rows, seq_start: int = 1) -> List[SplitEvent]:
        """Insert ``(key, tid)`` pairs; ``rows`` may be an iterable."""
        all_events: List[SplitEvent] = []
        for offset, row in enumerate(rows):
            key, tid = row[0], row[1]
            seq = row[2] if len(row) > 2 else seq_start + offset
            all_events.extend(self.insert(int(key), str(tid), seq=int(seq)))
        return all_events

    # -- split execution ---------------------------------------------------

    def split_page(
        self,
        page_pid: str,
        seq: int = 0,
        new_pid: Optional[str] = None,
        new_root_pid: Optional[str] = None,
    ) -> SplitEvent:
        """Run the split FSM for ``page_pid`` and return the event record."""
        fsm = SplitFSM()
        old = self.pages.get(page_pid)
        if old is None:
            fsm.fail("unknown page %s" % page_pid)
            raise SplitViolation("unknown page pid: %s" % page_pid)

        old.lifecycle = PageLifecycle.SPLITTING.value
        try:
            fsm.advance(SplitPhase.CHECKING_FILL, "check occupancy vs fillfactor")
            if not self.needs_split(old):
                # An explicit split request still proceeds, but record why the
                # automatic trigger would not fire.
                fsm.trace.append({
                    "phase": SplitPhase.CHECKING_FILL.value,
                    "note": "explicit split requested; trigger=%d occupancy=%d"
                            % (self.split_trigger(old),
                               len(old.entries) if old.kind == PageKind.LEAF.value
                               else len(old.children)),
                })
            fsm.advance(SplitPhase.SPLIT_REQUIRED, "split boundary selected")

            if old.kind == PageKind.LEAF.value:
                boundary = self._leaf_boundary(old)
                mid = self._leaf_mid(old, boundary)
                left_entries = boundary[:mid]
                right_entries = boundary[mid:]
                separator = right_entries[0].key
                if not left_entries or not right_entries:
                    raise SplitViolation(
                        "leaf %s cannot be split into two non-empty pages" % old.pid
                    )
            else:
                mid = len(old.children) // 2
                if len(old.children) < 2 or mid <= 0 or mid >= len(old.children):
                    raise SplitViolation(
                        "internal page %s has too few children to split" % old.pid
                    )
                separator = old.separators[mid - 1]
                left_child_pids = list(old.children[:mid])
                right_child_pids = list(old.children[mid:])
                left_separators = list(old.separators[: mid - 1])
                right_separators = list(old.separators[mid:])

            fsm.advance(SplitPhase.ALLOCATING_PAGE, "allocate right sibling")
            sibling = self._allocate_sibling(old, new_pid, seq)

            fsm.advance(SplitPhase.REDISTRIBUTING, "move right half to sibling")
            moved_keys: List[int] = []
            if old.kind == PageKind.LEAF.value:
                old.entries = left_entries
                sibling.entries = right_entries
                moved_keys = [entry.key for entry in right_entries]
            else:
                old.children = left_child_pids
                old.separators = left_separators
                sibling.children = right_child_pids
                sibling.separators = right_separators
                moved_keys = list(right_separators)
                for child_pid in right_child_pids:
                    child = self.pages.get(child_pid)
                    if child is not None:
                        child.parent = sibling.pid

            fsm.advance(SplitPhase.UPDATE_PARENT, "insert separator into parent chain")
            parent_pid = old.parent
            created_root: Optional[str] = None
            if parent_pid is not None and parent_pid in self.pages:
                parent = self.pages[parent_pid]
                if parent.kind != PageKind.INTERNAL.value:
                    raise SplitViolation(
                        "parent %s of %s is not internal" % (parent_pid, old.pid)
                    )
                self._insert_separator(parent, separator, sibling.pid)
                sibling.parent = parent.pid
            else:
                created_root = self._create_root_for_split(
                    old, sibling, separator, seq, new_root_pid
                )
                parent_pid = created_root

            old.lifecycle = PageLifecycle.ACTIVE.value
            sibling.lifecycle = PageLifecycle.ACTIVE.value
            fsm.advance(SplitPhase.COMMITTED, "split committed")

            event = SplitEvent(
                seq=int(seq),
                page=old.pid,
                new_page=sibling.pid,
                separator=int(separator),
                parent=parent_pid,
                moved_keys=moved_keys,
                new_root=created_root,
                new_page_no=sibling.page_no,
                phase_trace=list(fsm.trace),
            )
            return event
        except Exception as exc:
            old.lifecycle = PageLifecycle.ACTIVE.value
            fsm.fail(str(exc))
            if isinstance(exc, SplitViolation):
                raise
            raise SplitViolation("split failed on %s: %s" % (page_pid, exc)) from exc

    # -- internals ---------------------------------------------------------

    @staticmethod
    def _leaf_mid(page: PageSpec, ordered: List[IndexEntry]) -> int:
        return len(ordered) // 2

    def _leaf_boundary(self, page: PageSpec) -> List[IndexEntry]:
        ordered = sorted(page.entries, key=lambda entry: (entry.key, entry.tid))
        mid = len(ordered) // 2
        # Keep equal-key groups together so the separator never duplicates a
        # key left behind on the old page.
        if 0 < mid < len(ordered) and ordered[mid - 1].key == ordered[mid].key:
            shifted = mid
            while shifted < len(ordered) and ordered[shifted - 1].key == ordered[shifted].key:
                shifted += 1
            if shifted < len(ordered):
                return ordered
            shifted = mid
            while shifted > 0 and ordered[shifted - 1].key == ordered[shifted].key:
                shifted -= 1
            if shifted <= 0:
                raise SplitViolation(
                    "leaf %s contains only duplicate keys; cannot split cleanly" % page.pid,
                    code="DUPLICATE_KEY_BLOCKS_SPLIT",
                )
        return ordered

    def _allocate_sibling(self, old: PageSpec, new_pid: Optional[str],
                         seq: int) -> PageSpec:
        pid = new_pid or self.allocator.new_pid("leaf" if old.kind == PageKind.LEAF.value
                                               else "internal")
        if pid in self.pages:
            raise SplitViolation("new page pid already exists: %s" % pid)
        page_no = self.allocator.next_page_no()
        sibling = PageSpec(
            pid=pid,
            page_no=page_no,
            kind=old.kind,
            level=old.level,
            parent=old.parent,
            fillfactor=old.fillfactor,
            capacity=old.capacity,
            epoch=old.epoch,
            born_seq=int(seq),
            lifecycle=PageLifecycle.ACTIVE.value,
            note="split sibling of %s" % old.pid,
        )
        self.pages[pid] = sibling
        self.allocator.register(pid, page_no)
        return sibling

    def _create_root_for_split(self, old: PageSpec, sibling: PageSpec,
                               separator: int, seq: int,
                               new_root_pid: Optional[str]) -> str:
        root_pid = new_root_pid or self.allocator.new_pid("root")
        if root_pid in self.pages:
            raise SplitViolation("new root pid already exists: %s" % root_pid)
        root_no = self.allocator.next_page_no()
        root = PageSpec(
            pid=root_pid,
            page_no=root_no,
            kind=PageKind.INTERNAL.value,
            level=old.level + 1,
            parent=None,
            fillfactor=old.fillfactor,
            capacity=old.capacity,
            separators=[int(separator)],
            children=[old.pid, sibling.pid],
            epoch=old.epoch,
            born_seq=int(seq),
            lifecycle=PageLifecycle.ACTIVE.value,
            note="new root created by root split",
        )
        self.pages[root_pid] = root
        self.allocator.register(root_pid, root_no)
        old.parent = root_pid
        sibling.parent = root_pid
        if self.root_pid == old.pid or self.root_pid is None:
            self.root_pid = root_pid
        return root_pid

    @staticmethod
    def _insert_separator(parent: PageSpec, separator: int, child_pid: str) -> None:
        from bisect import bisect_left
        if separator in parent.separators:
            raise SplitViolation(
                "separator %d already exists in parent %s" % (separator, parent.pid),
                code="DUPLICATE_SEPARATOR",
            )
        index = bisect_left(parent.separators, separator)
        parent.separators.insert(index, int(separator))
        parent.children.insert(index + 1, child_pid)

    # -- introspection -----------------------------------------------------

    def pages_list(self) -> List[PageSpec]:
        return [self.pages[pid] for pid in sorted(self.pages.keys())]

    def height(self, root_pid: Optional[str] = None) -> int:
        from .tree import tree_height
        root = root_pid or self.root_pid
        if root is None:
            return 0
        return tree_height(self.pages, root)

    def leaf_count(self, root_pid: Optional[str] = None) -> int:
        root = root_pid or self.root_pid
        if root is None:
            return 0
        return sum(
            1 for pid in _reachable(self.pages, root)
            if self.pages[pid].kind == PageKind.LEAF.value
        )


def _reachable(pages: Dict[str, PageSpec], root_pid: str) -> List[str]:
    from .tree import subtree_pids
    return subtree_pids(pages, root_pid)
