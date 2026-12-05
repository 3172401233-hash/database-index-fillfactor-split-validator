"""Build the canonical rebuild-contention scenarios.

The same builder feeds the shipped JSON scenarios (via
``python -m index_audit.scenario_builder``), the CLI demo and the unit tests,
so the checked-in inputs and the tested inputs never drift apart.

All pages are simulated in-memory B-tree pages.
"""

from __future__ import annotations

import os
from typing import List

from .models import (
    Scenario,
    PageSpec,
    IndexEntry,
    InsertEvent,
    SplitEvent,
    RebuildSpec,
    ReclaimEvent,
    QueryPath,
    SplitPhase,
)

FILLFACTOR = 60
CAPACITY = 10


def _entry(key: int, tid: str, seq: int) -> IndexEntry:
    return IndexEntry(key=key, tid=tid, seq=seq)


def _split_trace() -> List[dict]:
    return [
        {"phase": SplitPhase.READY.value, "note": "state machine initialized"},
        {"phase": SplitPhase.CHECKING_FILL.value, "note": "check occupancy vs fillfactor"},
        {"phase": SplitPhase.SPLIT_REQUIRED.value, "note": "split boundary selected"},
        {"phase": SplitPhase.ALLOCATING_PAGE.value, "note": "allocate right sibling"},
        {"phase": SplitPhase.REDISTRIBUTING.value, "note": "move right half to sibling"},
        {"phase": SplitPhase.UPDATE_PARENT.value, "note": "insert separator into parent chain"},
        {"phase": SplitPhase.COMMITTED.value, "note": "split committed"},
    ]


def _old_pages(faulty: bool) -> List[PageSpec]:
    pages = [
        PageSpec(
            pid="old_root", page_no=10, kind="internal", level=1, parent=None,
            fillfactor=FILLFACTOR, capacity=CAPACITY, epoch="old", born_seq=0,
            separators=[20, 30], children=["old_l1", "old_l2", "old_r1"],
            note="old generation root after the seq=10 leaf split",
        ),
        PageSpec(
            pid="old_l1", page_no=11, kind="leaf", level=0, parent="old_root",
            fillfactor=FILLFACTOR, capacity=CAPACITY, epoch="old", born_seq=0,
            entries=[_entry(1, "1:1", 1), _entry(5, "1:2", 2),
                     _entry(10, "1:3", 3), _entry(15, "1:4", 4)],
        ),
        PageSpec(
            pid="old_l2", page_no=12, kind="leaf", level=0, parent="old_root",
            fillfactor=FILLFACTOR, capacity=CAPACITY, epoch="old", born_seq=0,
            entries=[_entry(20, "1:5", 5), _entry(25, "1:6", 6)],
        ),
        PageSpec(
            pid="old_r1", page_no=13, kind="leaf", level=0, parent="old_root",
            fillfactor=FILLFACTOR, capacity=CAPACITY, epoch="old", born_seq=0,
            entries=[_entry(31, "1:7", 7), _entry(35, "1:8", 8),
                     _entry(40, "1:9", 9)],
        ),
    ]
    return pages


def _new_pages(faulty: bool) -> List[PageSpec]:
    l2_entries = [
        _entry(20, "1:5", 5),
        _entry(22, "2:1", 51),
        _entry(25, "1:6", 6),
    ]
    if not faulty:
        # Concurrent insert seq=52 (key=28, tid=2:2) is captured by rebuild.
        l2_entries.append(_entry(28, "2:2", 52))
    l2_entries.sort(key=lambda e: (e.key, e.tid))

    l1_entries = [_entry(1, "1:1", 1), _entry(5, "1:2", 2),
                  _entry(10, "1:3", 3), _entry(15, "1:4", 4)]
    if faulty:
        # Corruption: same TID 1:6 duplicated onto the wrong leaf (key 25 is
        # outside old_l1/new_l1 range [<20]).
        l1_entries.append(_entry(25, "1:6", 6))
        l1_entries.sort(key=lambda e: (e.key, e.tid))

    return [
        PageSpec(
            pid="new_root", page_no=20, kind="internal", level=1, parent=None,
            fillfactor=FILLFACTOR, capacity=CAPACITY, epoch="rb1", born_seq=50,
            separators=[20, 30], children=["new_l1", "new_l2", "new_r1"],
            note="rebuilt generation root switched in at seq=60",
        ),
        PageSpec(
            pid="new_l1", page_no=21, kind="leaf", level=0, parent="new_root",
            fillfactor=FILLFACTOR, capacity=CAPACITY, epoch="rb1", born_seq=50,
            entries=l1_entries,
        ),
        PageSpec(
            pid="new_l2", page_no=22, kind="leaf", level=0, parent="new_root",
            fillfactor=FILLFACTOR, capacity=CAPACITY, epoch="rb1", born_seq=50,
            entries=l2_entries,
        ),
        PageSpec(
            pid="new_r1", page_no=23, kind="leaf", level=0, parent="new_root",
            fillfactor=FILLFACTOR, capacity=CAPACITY, epoch="rb1", born_seq=50,
            entries=[_entry(31, "1:7", 7), _entry(33, "2:3", 53),
                     _entry(35, "1:8", 8), _entry(40, "1:9", 9),
                     _entry(45, "2:4", 54)],
        ),
    ]


def contention_scenario(faulty: bool = False) -> Scenario:
    """Build the canonical online-rebuild contention scenario.

    ``faulty=False`` is the safe protocol case (old queries drain before
    reclaim, all concurrent inserts captured).  ``faulty=True`` injects three
    defects the validator must report and the recovery planner must repair:
    a missed concurrent insert, an early reclaim overlapping a long query,
    and a duplicated TID placed on the wrong leaf.
    """
    name = "contention_faulty" if faulty else "contention_healthy"
    reclaim_seq = 65 if faulty else 90
    q_old_end = 70
    q_mid_end = 64 if faulty else 80

    scenario = Scenario(
        name=name,
        description=(
            "Simulated B-tree online rebuild contention: fillfactor=%d, "
            "capacity=%d; old generation split at seq=10; rebuild rb1 builds "
            "seq 50-60 and switches at 60; concurrent inserts at seq 51-54."
            % (FILLFACTOR, CAPACITY)
        ),
        fillfactor=FILLFACTOR,
        capacity=CAPACITY,
        unique=False,
        key_min=0,
        key_max=999,
        pages=_old_pages(faulty) + _new_pages(faulty),
        inserts=[
            InsertEvent(seq=51, key=22, tid="2:1", target_page="old_l2"),
            InsertEvent(seq=52, key=28, tid="2:2", target_page="old_l2"),
            InsertEvent(seq=53, key=33, tid="2:3", target_page="old_r1"),
            InsertEvent(seq=54, key=45, tid="2:4", target_page="old_r1"),
        ],
        splits=[
            SplitEvent(
                seq=10, page="old_l1", new_page="old_l2", separator=20,
                parent="old_root", moved_keys=[20, 25],
                new_page_no=12, phase_trace=_split_trace(),
            ),
        ],
        rebuilds=[
            RebuildSpec(
                id="rb1", start_seq=50, switch_seq=60,
                old_root="old_root", new_root="new_root",
                page_map={
                    "old_root": "new_root",
                    "old_l1": "new_l1",
                    "old_l2": "new_l2",
                    "old_r1": "new_r1",
                },
                reclaim_seq=reclaim_seq,
            ),
        ],
        reclaims=[
            ReclaimEvent(
                seq=reclaim_seq,
                pages=["old_root", "old_l1", "old_l2", "old_r1"],
                source="rebuild:rb1",
            ),
        ],
        queries=[
            QueryPath(
                id="q_old_25", target_key=25,
                path=["old_root", "old_l2"], snapshot_seq=40,
                start_seq=40, end_seq=q_old_end, expected_tid="1:6",
            ),
            QueryPath(
                id="q_mid_35", target_key=35,
                path=["old_root", "old_r1"], snapshot_seq=55,
                start_seq=55, end_seq=q_mid_end, expected_tid="1:8",
            ),
            QueryPath(
                id="q_new_22", target_key=22,
                path=["new_root", "new_l2"], snapshot_seq=65,
                start_seq=65, end_seq=66, expected_tid="2:1",
            ),
            QueryPath(
                id="q_new_45", target_key=45,
                path=["new_root", "new_r1"], snapshot_seq=65,
                start_seq=65, end_seq=66, expected_tid="2:4",
            ),
        ],
    )
    return scenario


def write_shipped_scenarios(directory: str) -> List[str]:
    """Write the two canonical JSON scenario files."""
    written = []
    for faulty in (False, True):
        scenario = contention_scenario(faulty=faulty)
        path = os.path.join(directory, scenario.name + ".json")
        scenario.dump_json(path)
        written.append(path)
    return written


def main() -> int:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    scenarios_dir = os.path.join(repo_root, "scenarios")
    os.makedirs(scenarios_dir, exist_ok=True)
    for path in write_shipped_scenarios(scenarios_dir):
        print("wrote %s" % path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
