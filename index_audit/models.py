"""Data models for the simulated index audit.

The whole domain is an explicit, event-sourced simulation of a B-tree index:
pages, entries, split events, online rebuild events, reclaim events and query
paths.  Every page is a simulated object; nothing here touches a real
database.

The code targets Python 3.8.2, so only ``typing`` generics and stdlib
dataclasses are used (no ``X | Y`` annotations or built-in generic aliases).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Enumerations / constants
# ---------------------------------------------------------------------------

class PageKind(str, Enum):
    LEAF = "leaf"
    INTERNAL = "internal"


class PageLifecycle(str, Enum):
    ACTIVE = "active"
    SPLITTING = "splitting"
    SUPERSEDED = "superseded"
    RECLAIMED = "reclaimed"


class SplitPhase(str, Enum):
    """Phases of one page-split state-machine run."""

    READY = "ready"
    CHECKING_FILL = "checking_fill"
    SPLIT_REQUIRED = "split_required"
    ALLOCATING_PAGE = "allocating_new_page"
    REDISTRIBUTING = "redistributing_keys"
    UPDATE_PARENT = "update_parent"
    COMMITTED = "committed"
    FAILED = "failed"


SEVERITY_ERROR = "error"
SEVERITY_WARNING = "warning"
SEVERITY_INFO = "info"

CODE_SPLIT_VIOLATION = "SPLIT_RECORD_VIOLATION"
CODE_TREE_PARTITION = "TREE_PARTITION_VIOLATION"
CODE_BROKEN_PARENT = "BROKEN_PARENT_LINK"
CODE_INVALID_SEPARATORS = "INVALID_SEPARATORS"
CODE_MISSING_PAGE = "MISSING_PAGE"
CODE_DUPLICATE_KEY = "DUPLICATE_KEY"
CODE_DUPLICATE_TID_PATH = "DUPLICATE_TID_PATH"
CODE_ERRONEOUS_PATH = "ERRONEOUS_PATH"
CODE_PATH_UNKNOWN_PAGE = "PATH_UNKNOWN_PAGE"
CODE_PATH_PAGE_RECLAIMED = "PATH_PAGE_RECLAIMED"
CODE_PATH_NOT_BORN = "PATH_PAGE_NOT_BORN"
CODE_PATH_WRONG_CHILD = "PATH_WRONG_CHILD"
CODE_PATH_KEY_ABSENT = "PATH_KEY_ABSENT"
CODE_PATH_MISMATCH = "PATH_MISMATCH"
CODE_STALE_GENERATION = "STALE_GENERATION_PATH"
CODE_NEW_GENERATION_EARLY = "NEW_GENERATION_BEFORE_SWITCH"
CODE_EXPECTED_TID_MISSING = "EXPECTED_TID_NOT_FOUND"
CODE_REBUILD_MAP_INCOMPLETE = "REBUILD_PAGE_MAP_INCOMPLETE"
CODE_REBUILD_MAP_UNKNOWN = "REBUILD_PAGE_MAP_UNKNOWN_PAGE"
CODE_REBUILD_MAP_DUPLICATE_TARGET = "REBUILD_MAP_DUPLICATE_TARGET"
CODE_MISSED_INSERT = "REBUILD_MISSED_CONCURRENT_INSERT"
CODE_INSERT_AFTER_SWITCH = "INSERT_AFTER_SWITCH_ON_OLD_INDEX"
CODE_RECLAIM_BEFORE_SWITCH = "RECLAIM_BEFORE_SWITCH"
CODE_RECLAIM_TOO_EARLY = "RECLAIM_TOO_EARLY"
CODE_PAGE_NO_REUSED = "PAGE_NUMBER_REUSED"
CODE_KEY_OUT_OF_RANGE = "KEY_OUT_OF_RANGE"
CODE_HEIGHT_GROWTH = "TREE_HEIGHT_GROWTH"
CODE_PAGE_NEAR_SPLIT = "PAGE_NEAR_SPLIT"

OLD_EPOCH_LABELS = {"", "old", "primary", "original"}


# ---------------------------------------------------------------------------
# Input records
# ---------------------------------------------------------------------------

@dataclass
class IndexEntry:
    """One index entry: indexed ``key`` -> tuple identifier ``tid``."""

    key: int
    tid: str
    seq: int = 0


@dataclass
class PageSpec:
    """A simulated index page (leaf or internal).

    ``pid`` is the unique page-instance id (a physical page number may be
    recycled after reclamation and then belongs to a new ``pid``).
    ``page_no`` is the (possibly reusable) physical page number.

    Leaf pages store ``entries``; internal pages store ``separators`` and
    ``children`` with the convention::

        children[0]  : keys < separators[0]
        children[i]  : separators[i-1] <= keys < separators[i]
        children[-1] : keys >= separators[-1]

    Hence ``len(separators) + 1 == len(children)``.
    """

    pid: str
    page_no: int
    kind: str = PageKind.LEAF.value
    level: int = 0
    parent: Optional[str] = None
    fillfactor: Optional[int] = None
    capacity: int = 16
    entries: List[IndexEntry] = field(default_factory=list)
    separators: List[int] = field(default_factory=list)
    children: List[str] = field(default_factory=list)
    epoch: str = "old"
    born_seq: int = 0
    reclaimed_seq: Optional[int] = None
    lifecycle: str = PageLifecycle.ACTIVE.value
    note: str = ""

    def effective_fillfactor(self, default: int) -> int:
        return self.fillfactor if self.fillfactor is not None else default


@dataclass
class InsertEvent:
    """A concurrent insert in the global logical sequence."""

    seq: int
    key: int
    tid: str
    target_page: Optional[str] = None
    epoch: Optional[str] = None


@dataclass
class SplitEvent:
    """Record of one page split (the state machine emits these)."""

    seq: int
    page: str
    new_page: str
    separator: int
    parent: Optional[str] = None
    moved_keys: List[int] = field(default_factory=list)
    new_root: Optional[str] = None
    new_page_no: Optional[int] = None
    phase_trace: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class RebuildSpec:
    """An online rebuild of one index generation.

    ``start_seq``  : rebuild begins building the new generation alongside old
    ``switch_seq`` : atomic root/parent swap; snapshots at/after this see new
    ``reclaim_seq``: optional planned reclamation point for old pages
    ``page_map``   : old ``pid`` -> new ``pid``
    """

    id: str
    start_seq: int
    switch_seq: int
    old_root: str
    new_root: str
    page_map: Dict[str, str] = field(default_factory=dict)
    reclaim_seq: Optional[int] = None
    reclaim_pages: List[str] = field(default_factory=list)


@dataclass
class ReclaimEvent:
    """Old pages freed at ``seq`` (page reclamation)."""

    seq: int
    pages: List[str] = field(default_factory=list)
    source: str = "reclaim"


@dataclass
class QueryPath:
    """A query with its snapshot and the path it actually recorded."""

    id: str
    target_key: int
    path: List[str] = field(default_factory=list)
    snapshot_seq: int = 0
    start_seq: Optional[int] = None
    end_seq: Optional[int] = None
    expected_tid: Optional[str] = None

    @property
    def begin_seq(self) -> int:
        return self.start_seq if self.start_seq is not None else self.snapshot_seq

    @property
    def finish_seq(self) -> int:
        return self.end_seq if self.end_seq is not None else self.snapshot_seq


@dataclass
class Scenario:
    """Complete auditable input for the validator."""

    name: str = "scenario"
    fillfactor: int = 70
    capacity: int = 16
    unique: bool = False
    key_min: int = 0
    key_max: int = 10_000_000
    pages: List[PageSpec] = field(default_factory=list)
    inserts: List[InsertEvent] = field(default_factory=list)
    splits: List[SplitEvent] = field(default_factory=list)
    rebuilds: List[RebuildSpec] = field(default_factory=list)
    reclaims: List[ReclaimEvent] = field(default_factory=list)
    queries: List[QueryPath] = field(default_factory=list)
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Scenario":
        pages = [_page_from_dict(p) for p in data.get("pages", [])]
        inserts = [
            InsertEvent(
                seq=int(i["seq"]),
                key=int(i["key"]),
                tid=str(i["tid"]),
                target_page=i.get("target_page"),
                epoch=i.get("epoch"),
            )
            for i in data.get("inserts", [])
        ]
        splits = [
            SplitEvent(
                seq=int(s["seq"]),
                page=str(s["page"]),
                new_page=str(s["new_page"]),
                separator=int(s["separator"]),
                parent=s.get("parent"),
                moved_keys=[int(k) for k in s.get("moved_keys", [])],
                new_root=s.get("new_root"),
                new_page_no=s.get("new_page_no"),
                phase_trace=list(s.get("phase_trace", [])),
            )
            for s in data.get("splits", [])
        ]
        rebuilds = [
            RebuildSpec(
                id=str(r["id"]),
                start_seq=int(r["start_seq"]),
                switch_seq=int(r["switch_seq"]),
                old_root=str(r["old_root"]),
                new_root=str(r["new_root"]),
                page_map=dict(r.get("page_map", {})),
                reclaim_seq=r.get("reclaim_seq"),
                reclaim_pages=list(r.get("reclaim_pages", [])),
            )
            for r in data.get("rebuilds", [])
        ]
        reclaims = [
            ReclaimEvent(
                seq=int(r["seq"]),
                pages=list(r.get("pages", [])),
                source=str(r.get("source", "reclaim")),
            )
            for r in data.get("reclaims", [])
        ]
        queries = [
            QueryPath(
                id=str(q["id"]),
                target_key=int(q["target_key"]),
                path=list(q.get("path", [])),
                snapshot_seq=int(q.get("snapshot_seq", 0)),
                start_seq=q.get("start_seq"),
                end_seq=q.get("end_seq"),
                expected_tid=q.get("expected_tid"),
            )
            for q in data.get("queries", [])
        ]
        return cls(
            name=str(data.get("name", "scenario")),
            fillfactor=int(data.get("fillfactor", 70)),
            capacity=int(data.get("capacity", 16)),
            unique=bool(data.get("unique", False)),
            key_min=int(data.get("key_min", 0)),
            key_max=int(data.get("key_max", 10_000_000)),
            pages=pages,
            inserts=inserts,
            splits=splits,
            rebuilds=rebuilds,
            reclaims=reclaims,
            queries=queries,
            description=str(data.get("description", "")),
        )

    @classmethod
    def from_json(cls, text: str) -> "Scenario":
        return cls.from_dict(json.loads(text))

    @classmethod
    def load(cls, path: str) -> "Scenario":
        with open(path, "r", encoding="utf-8") as handle:
            return cls.from_json(handle.read())

    def dump_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(self.to_json())
            handle.write("\n")


def _entry_from_dict(data: Dict[str, Any]) -> IndexEntry:
    return IndexEntry(
        key=int(data["key"]),
        tid=str(data["tid"]),
        seq=int(data.get("seq", 0)),
    )


def _page_from_dict(data: Dict[str, Any]) -> PageSpec:
    return PageSpec(
        pid=str(data["pid"]),
        page_no=int(data.get("page_no", 0)),
        kind=str(data.get("kind", PageKind.LEAF.value)),
        level=int(data.get("level", 0)),
        parent=data.get("parent"),
        fillfactor=data.get("fillfactor"),
        capacity=int(data.get("capacity", 16)),
        entries=[_entry_from_dict(e) for e in data.get("entries", [])],
        separators=[int(k) for k in data.get("separators", [])],
        children=[str(c) for c in data.get("children", [])],
        epoch=str(data.get("epoch", "old")),
        born_seq=int(data.get("born_seq", 0)),
        reclaimed_seq=data.get("reclaimed_seq"),
        lifecycle=str(data.get("lifecycle", PageLifecycle.ACTIVE.value)),
        note=str(data.get("note", "")),
    )


# ---------------------------------------------------------------------------
# Output records
# ---------------------------------------------------------------------------

@dataclass
class Finding:
    code: str
    severity: str
    message: str
    seq: Optional[int] = None
    refs: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PathRecord:
    """One effective root->leaf path that reaches a TID."""

    tid: str
    key: int
    epoch: str
    root: str
    chain: List[str]
    leaf: str
    valid: bool = True
    reasons: List[str] = field(default_factory=list)
    seq: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RecoveryStep:
    order: int
    action: str
    title: str
    targets: List[str] = field(default_factory=list)
    reason: str = ""
    depends_on: List[int] = field(default_factory=list)
    automatable: bool = False
    payload: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AuditReport:
    scenario_name: str
    ok: bool
    findings: List[Finding]
    erroneous_paths: List[Dict[str, Any]]
    duplicate_keys: List[Dict[str, Any]]
    effective_paths: Dict[str, List[Dict[str, Any]]]
    query_paths: List[Dict[str, Any]]
    recovery_order: List[Dict[str, Any]]
    timeline: List[Dict[str, Any]]
    tree_heights: List[Dict[str, Any]]
    stats: Dict[str, Any]
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "scenario": self.scenario_name,
            "description": self.description,
            "ok": self.ok,
            "summary": self.stats,
            "findings": [f.to_dict() for f in self.findings],
            "erroneous_paths": self.erroneous_paths,
            "duplicate_keys": self.duplicate_keys,
            "effective_paths": self.effective_paths,
            "query_paths": self.query_paths,
            "recovery_order": self.recovery_order,
            "timeline": self.timeline,
            "tree_heights": self.tree_heights,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def errors(self) -> List[Finding]:
        return [f for f in self.findings if f.severity == SEVERITY_ERROR]

    def codes(self) -> List[str]:
        return [f.code for f in self.findings]


def is_old_epoch(epoch: Optional[str]) -> bool:
    return (epoch or "old") in OLD_EPOCH_LABELS
