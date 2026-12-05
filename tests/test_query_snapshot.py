"""Tests for query snapshots, generation switching and page reclamation."""

import unittest

from index_audit.models import (
    Scenario,
    PageSpec,
    IndexEntry,
    RebuildSpec,
    ReclaimEvent,
    QueryPath,
    CODE_PATH_PAGE_RECLAIMED,
    CODE_STALE_GENERATION,
    CODE_NEW_GENERATION_EARLY,
    CODE_RECLAIM_TOO_EARLY,
    CODE_PAGE_NO_REUSED,
)
from index_audit.audit import audit_scenario
from index_audit.recovery import build_recovery_plan, ACTION_DELAY_RECLAIM


def build_snapshot_scenario(queries, reclaim_seq=None, reuse_page_number=False,
                            name="snapshot"):
    pages = [
        PageSpec(pid="r", page_no=1, kind="internal", level=1, parent=None,
                 fillfactor=60, capacity=10, epoch="old",
                 separators=[10], children=["la", "lb"]),
        PageSpec(pid="la", page_no=2, kind="leaf", level=0, parent="r",
                 fillfactor=60, capacity=10, epoch="old",
                 entries=[IndexEntry(1, "a1", 1)]),
        PageSpec(pid="lb", page_no=3, kind="leaf", level=0, parent="r",
                 fillfactor=60, capacity=10, epoch="old",
                 entries=[IndexEntry(20, "b1", 2)]),
        PageSpec(pid="nr", page_no=10, kind="internal", level=1, parent=None,
                 fillfactor=60, capacity=10, epoch="rb1", born_seq=10,
                 separators=[10], children=["nla", "nlb"]),
        PageSpec(pid="nla", page_no=11, kind="leaf", level=0, parent="nr",
                 fillfactor=60, capacity=10, epoch="rb1", born_seq=10,
                 entries=[IndexEntry(1, "a1", 1)]),
        PageSpec(pid="nlb", page_no=12, kind="leaf", level=0, parent="nr",
                 fillfactor=60, capacity=10, epoch="rb1", born_seq=10,
                 entries=[IndexEntry(20, "b1", 2)]),
    ]
    if reuse_page_number:
        # Same physical page number as old la (page_no=2), allocated after the
        # old instance was reclaimed.
        pages.append(PageSpec(
            pid="reuse_leaf", page_no=2, kind="leaf", level=0, parent=None,
            fillfactor=60, capacity=10, epoch="old", born_seq=31,
            entries=[IndexEntry(100, "z1", 99)],
        ))
    rebuild = RebuildSpec(
        id="rb1", start_seq=10, switch_seq=20,
        old_root="r", new_root="nr",
        page_map={"r": "nr", "la": "nla", "lb": "nlb"},
        reclaim_seq=reclaim_seq,
    )
    reclaims = []
    if reclaim_seq is not None:
        reclaims.append(ReclaimEvent(
            seq=reclaim_seq, pages=["r", "la", "lb"], source="test"))
    return Scenario(
        name=name, fillfactor=60, capacity=10, key_min=0, key_max=999,
        pages=pages, rebuilds=[rebuild], reclaims=reclaims, queries=queries,
    )


class QuerySnapshotTests(unittest.TestCase):
    def test_old_snapshot_query_finishing_before_reclaim_is_valid(self):
        query = QueryPath(
            id="q_old", target_key=20, path=["r", "lb"],
            snapshot_seq=5, start_seq=5, end_seq=30, expected_tid="b1",
        )
        scenario = build_snapshot_scenario([query], reclaim_seq=40)
        report = audit_scenario(scenario)
        self.assertTrue(report.ok, msg="\n".join(
            "%s %s" % (f.code, f.message) for f in report.errors()))
        result = report.query_paths[0]
        self.assertTrue(result["valid"])
        self.assertEqual(result["expected_epoch"], "old")
        self.assertEqual(result["expected_path"], ["r", "lb"])

    def test_long_running_old_query_hits_early_reclaim(self):
        query = QueryPath(
            id="q_long", target_key=20, path=["r", "lb"],
            snapshot_seq=5, start_seq=5, end_seq=30, expected_tid="b1",
        )
        scenario = build_snapshot_scenario([query], reclaim_seq=25)
        report = audit_scenario(scenario)
        self.assertFalse(report.ok)
        codes = report.codes()
        self.assertIn(CODE_PATH_PAGE_RECLAIMED, codes)
        self.assertIn(CODE_RECLAIM_TOO_EARLY, codes)
        self.assertEqual([p["query_id"] for p in report.erroneous_paths], ["q_long"])

        plan = build_recovery_plan(scenario, report)
        delay = next(step for step in plan if step.action == ACTION_DELAY_RECLAIM)
        self.assertEqual(delay.payload["safe_reclaim_seq"], 31)
        self.assertEqual(delay.payload["reschedule"][0]["new_seq"], 31)

    def test_post_switch_snapshot_using_old_parent_is_erroneous(self):
        stale = QueryPath(
            id="q_stale", target_key=20, path=["r", "lb"],
            snapshot_seq=25, start_seq=25, end_seq=26, expected_tid="b1",
        )
        fresh = QueryPath(
            id="q_fresh", target_key=20, path=["nr", "nlb"],
            snapshot_seq=25, start_seq=25, end_seq=26, expected_tid="b1",
        )
        scenario = build_snapshot_scenario([stale, fresh], reclaim_seq=None)
        report = audit_scenario(scenario)
        self.assertFalse(report.ok)
        by_id = {item["query_id"]: item for item in report.query_paths}
        self.assertFalse(by_id["q_stale"]["valid"])
        self.assertIn(CODE_STALE_GENERATION, by_id["q_stale"]["issue_codes"])
        self.assertIn("PATH_MISMATCH", by_id["q_stale"]["issue_codes"])
        self.assertTrue(by_id["q_fresh"]["valid"])
        self.assertEqual(by_id["q_fresh"]["expected_epoch"], "rb1")

    def test_pre_switch_snapshot_using_new_pages_is_erroneous(self):
        early = QueryPath(
            id="q_early", target_key=20, path=["nr", "nlb"],
            snapshot_seq=15, start_seq=15, end_seq=16,
        )
        scenario = build_snapshot_scenario([early], reclaim_seq=None)
        report = audit_scenario(scenario)
        self.assertFalse(report.ok)
        result = report.query_paths[0]
        self.assertIn(CODE_NEW_GENERATION_EARLY, result["issue_codes"])
        self.assertIn("PATH_MISMATCH", result["issue_codes"])

    def test_reclaimed_page_number_recycling_is_recorded(self):
        query = QueryPath(
            id="q_reuse", target_key=1, path=["la"],
            snapshot_seq=15, start_seq=15, end_seq=33, expected_tid="a1",
        )
        scenario = build_snapshot_scenario(
            [query], reclaim_seq=30, reuse_page_number=True,
        )
        report = audit_scenario(scenario)
        codes = report.codes()
        self.assertIn(CODE_PAGE_NO_REUSED, codes)
        self.assertIn(CODE_PATH_PAGE_RECLAIMED, codes)
        self.assertNotIn("PAGE_NO_COLLISION", codes)
        reuse_info = next(f for f in report.findings if f.code == CODE_PAGE_NO_REUSED)
        self.assertEqual(reuse_info.refs["old_pid"], "la")
        self.assertEqual(reuse_info.refs["new_pid"], "reuse_leaf")

    def test_wrong_child_routing_detected(self):
        # Key 20 routes r -> lb; a recorded path using la is a wrong route.
        query = QueryPath(
            id="q_wrong_route", target_key=20, path=["r", "la"],
            snapshot_seq=5, start_seq=5, end_seq=6,
        )
        scenario = build_snapshot_scenario([query], reclaim_seq=40)
        report = audit_scenario(scenario)
        codes = report.codes()
        self.assertIn("PATH_WRONG_CHILD", codes)
        self.assertIn("PATH_KEY_ABSENT", codes)


if __name__ == "__main__":
    unittest.main()
