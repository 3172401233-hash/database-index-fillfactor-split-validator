"""Tests for the page-split state machine and split-record validation."""

import unittest

from index_audit.models import (
    PageSpec,
    IndexEntry,
    Scenario,
    SplitPhase,
    SplitEvent,
)
from index_audit.split_fsm import (
    SplitStateMachine,
    SplitFSM,
    SplitViolation,
    InvalidTransition,
)
from index_audit.audit import audit_scenario
from index_audit.tree import resolve_chain


def build_monotonic_machine(fillfactor, capacity, count, key_step=1):
    root = PageSpec(
        pid="root_leaf", page_no=1, kind="leaf", level=0,
        fillfactor=fillfactor, capacity=capacity, epoch="test",
    )
    machine = SplitStateMachine(
        pages=[root], root_pid="root_leaf",
        fillfactor=fillfactor, capacity=capacity,
        key_min=0, key_max=10 ** 9,
    )
    for index in range(count):
        machine.insert(index * key_step, "tid-%d" % index, seq=index + 1)
    return machine


class SplitStateMachineTests(unittest.TestCase):
    def test_low_fillfactor_more_splits_and_taller_tree(self):
        low = build_monotonic_machine(fillfactor=40, capacity=8, count=240)
        high = build_monotonic_machine(fillfactor=90, capacity=8, count=240)

        self.assertGreater(len(low.events), len(high.events))
        self.assertGreater(len(low.events), 2 * len(high.events))
        self.assertGreater(low.height(), high.height())
        self.assertGreaterEqual(low.height(), 3)
        self.assertGreaterEqual(high.height(), 2)

    def test_all_entries_survive_and_tree_audits_clean(self):
        machine = build_monotonic_machine(fillfactor=55, capacity=7, count=160)

        leaf_entries = [
            entry for page in machine.pages.values()
            if page.kind == "leaf" for entry in page.entries
        ]
        self.assertEqual(len(leaf_entries), 160)
        self.assertEqual(len({entry.tid for entry in leaf_entries}), 160)

        scenario = Scenario(
            name="machine_generated", fillfactor=55, capacity=7,
            key_min=0, key_max=10 ** 9, pages=machine.pages_list(),
        )
        report = audit_scenario(scenario)
        self.assertTrue(report.ok, msg="\n".join(
            "%s %s" % (f.code, f.message) for f in report.errors()))

        for tid, paths in report.effective_paths.items():
            self.assertTrue(paths, tid)
            self.assertTrue(any(path["valid"] for path in paths), tid)

    def test_every_key_routes_to_its_leaf(self):
        machine = build_monotonic_machine(fillfactor=45, capacity=6, count=90)
        pages = machine.pages
        for page in list(pages.values()):
            if page.kind != "leaf":
                continue
            for entry in page.entries:
                chain, leaf, errors = resolve_chain(pages, machine.root_pid, entry.key)
                self.assertFalse(errors, (entry.key, errors))
                self.assertEqual(leaf.pid, page.pid,
                                 "key %d should route to %s" % (entry.key, page.pid))
                self.assertIn(page.pid, chain)

    def test_fsm_walks_full_phase_sequence(self):
        root = PageSpec(
            pid="root_leaf", page_no=1, kind="leaf", level=0,
            fillfactor=100, capacity=4, epoch="test",
        )
        machine = SplitStateMachine(
            pages=[root], root_pid="root_leaf",
            fillfactor=100, capacity=4, key_min=0, key_max=100,
        )
        for key in range(4):
            machine.insert(key, "t%d" % key, seq=key + 1)

        self.assertEqual(len(machine.events), 1)
        event = machine.events[0]
        phases = [trace["phase"] for trace in event.phase_trace]
        self.assertEqual(phases, [
            SplitPhase.READY.value,
            SplitPhase.CHECKING_FILL.value,
            SplitPhase.SPLIT_REQUIRED.value,
            SplitPhase.ALLOCATING_PAGE.value,
            SplitPhase.REDISTRIBUTING.value,
            SplitPhase.UPDATE_PARENT.value,
            SplitPhase.COMMITTED.value,
        ])
        self.assertEqual(event.separator, 2)
        self.assertEqual(event.moved_keys, [2, 3])

        fsm = SplitFSM()
        with self.assertRaises(InvalidTransition):
            fsm.advance(SplitPhase.COMMITTED)

    def test_explicit_split_redistributes_and_updates_parent(self):
        root = PageSpec(
            pid="root", page_no=1, kind="internal", level=1,
            fillfactor=60, capacity=10, epoch="test",
            separators=[50], children=["leaf_a", "leaf_b"],
        )
        leaf_a = PageSpec(
            pid="leaf_a", page_no=2, kind="leaf", level=0, parent="root",
            fillfactor=60, capacity=10, epoch="test",
            entries=[IndexEntry(10, "a1", 1), IndexEntry(20, "a2", 2),
                     IndexEntry(30, "a3", 3), IndexEntry(40, "a4", 4)],
        )
        leaf_b = PageSpec(
            pid="leaf_b", page_no=3, kind="leaf", level=0, parent="root",
            fillfactor=60, capacity=10, epoch="test",
            entries=[IndexEntry(60, "b1", 5)],
        )
        machine = SplitStateMachine(
            pages=[root, leaf_a, leaf_b], root_pid="root",
            fillfactor=60, capacity=10,
        )
        event = machine.split_page("leaf_a", seq=7, new_pid="leaf_a2")

        self.assertEqual(event.separator, 30)
        self.assertEqual(event.moved_keys, [30, 40])
        self.assertEqual([e.key for e in leaf_a.entries], [10, 20])
        sibling = machine.pages["leaf_a2"]
        self.assertEqual([e.key for e in sibling.entries], [30, 40])
        self.assertEqual(sibling.parent, "root")
        self.assertEqual(root.separators, [30, 50])
        self.assertEqual(root.children, ["leaf_a", "leaf_a2", "leaf_b"])
        self.assertTrue(event.phase_trace[-1]["phase"] == SplitPhase.COMMITTED.value)

    def test_duplicate_key_blocking_split_raises(self):
        leaf = PageSpec(
            pid="dup_leaf", page_no=1, kind="leaf", level=0,
            fillfactor=100, capacity=8, epoch="test",
            entries=[IndexEntry(7, "x1", 1), IndexEntry(7, "x2", 2),
                     IndexEntry(7, "x3", 3)],
        )
        machine = SplitStateMachine(pages=[leaf], root_pid="dup_leaf",
                                    fillfactor=100, capacity=8)
        with self.assertRaises(SplitViolation) as ctx:
            machine.split_page("dup_leaf", seq=1)
        self.assertEqual(ctx.exception.code, "DUPLICATE_KEY_BLOCKS_SPLIT")

    def test_key_range_is_enforced(self):
        root = PageSpec(
            pid="root_leaf", page_no=1, kind="leaf", level=0,
            fillfactor=70, capacity=16, epoch="test",
        )
        machine = SplitStateMachine(
            pages=[root], root_pid="root_leaf",
            fillfactor=70, capacity=16, key_min=100, key_max=200,
        )
        with self.assertRaises(SplitViolation) as ctx:
            machine.insert(50, "t-out", seq=1)
        self.assertEqual(ctx.exception.code, "KEY_OUT_OF_RANGE")
        machine.insert(150, "t-in", seq=2)
        self.assertEqual([e.key for e in root.entries], [150])

    def test_validator_flags_tampered_split_record(self):
        root = PageSpec(
            pid="root", page_no=1, kind="internal", level=1,
            fillfactor=60, capacity=10, epoch="old",
            separators=[30, 50], children=["leaf_a", "leaf_a2", "leaf_b"],
        )
        leaf_a = PageSpec(
            pid="leaf_a", page_no=2, kind="leaf", level=0, parent="root",
            fillfactor=60, capacity=10, epoch="old",
            entries=[IndexEntry(10, "a1", 1), IndexEntry(20, "a2", 2)],
        )
        leaf_a2 = PageSpec(
            pid="leaf_a2", page_no=4, kind="leaf", level=0, parent="root",
            fillfactor=60, capacity=10, epoch="old",
            entries=[IndexEntry(30, "a3", 3), IndexEntry(40, "a4", 4)],
        )
        leaf_b = PageSpec(
            pid="leaf_b", page_no=3, kind="leaf", level=0, parent="root",
            fillfactor=60, capacity=10, epoch="old",
            entries=[IndexEntry(60, "b1", 5)],
        )
        # Tampered record: wrong separator and moved keys disagree with pages.
        bad_split = SplitEvent(
            seq=9, page="leaf_a", new_page="leaf_a2", separator=99,
            parent="root", moved_keys=[30, 40],
        )
        scenario = Scenario(
            name="tampered_split", fillfactor=60, capacity=10,
            pages=[root, leaf_a, leaf_a2, leaf_b], splits=[bad_split],
        )
        report = audit_scenario(scenario)
        self.assertFalse(report.ok)
        self.assertIn("SPLIT_RECORD_VIOLATION", report.codes())

        # The same topology with a correct record audits clean.
        good_split = SplitEvent(
            seq=9, page="leaf_a", new_page="leaf_a2", separator=30,
            parent="root", moved_keys=[30, 40],
            phase_trace=[
                {"phase": "ready", "note": "init"},
                {"phase": "checking_fill", "note": "ok"},
                {"phase": "split_required", "note": "ok"},
                {"phase": "allocating_new_page", "note": "ok"},
                {"phase": "redistributing_keys", "note": "ok"},
                {"phase": "update_parent", "note": "ok"},
                {"phase": "committed", "note": "ok"},
            ],
        )
        good_scenario = Scenario(
            name="good_split", fillfactor=60, capacity=10,
            pages=[root, leaf_a, leaf_a2, leaf_b], splits=[good_split],
        )
        good_report = audit_scenario(good_scenario)
        self.assertTrue(good_report.ok,
                         msg="\n".join(f.message for f in good_report.errors()))


if __name__ == "__main__":
    unittest.main()
