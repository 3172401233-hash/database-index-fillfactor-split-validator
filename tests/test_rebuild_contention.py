"""Tests for online rebuild contention, capture gaps and duplicate paths."""

import unittest

from index_audit.audit import audit_scenario
from index_audit.recovery import (
    build_recovery_plan,
    ACTION_PAUSE_WRITES,
    ACTION_DELAY_RECLAIM,
    ACTION_REPLAY_INSERTS,
    ACTION_REMOVE_DUPLICATES,
    ACTION_VERIFY,
)
from index_audit.scenario_builder import contention_scenario
from index_audit.models import (
    CODE_TREE_PARTITION,
    CODE_DUPLICATE_TID_PATH,
    CODE_PATH_PAGE_RECLAIMED,
    CODE_MISSED_INSERT,
    CODE_RECLAIM_TOO_EARLY,
)


class HealthyContentionTests(unittest.TestCase):
    def setUp(self):
        self.scenario = contention_scenario(faulty=False)
        self.report = audit_scenario(self.scenario)

    def test_healthy_protocol_audits_clean(self):
        self.assertTrue(
            self.report.ok,
            msg="\n".join("%s %s" % (f.code, f.message) for f in self.report.errors()),
        )
        self.assertEqual(self.report.erroneous_paths, [])
        self.assertEqual(self.report.duplicate_keys, [])
        self.assertEqual(self.report.stats["findings"]["error"], 0)

    def test_each_query_uses_expected_snapshot_generation(self):
        by_id = {item["query_id"]: item for item in self.report.query_paths}
        for query_id in ("q_old_25", "q_mid_35", "q_new_22", "q_new_45"):
            self.assertIn(query_id, by_id)
            self.assertTrue(by_id[query_id]["valid"],
                            "%s: %s" % (query_id, by_id[query_id]["issue_codes"]))

        old_query = by_id["q_old_25"]
        self.assertEqual(old_query["expected_epoch"], "old")
        self.assertEqual(old_query["expected_path"], ["old_root", "old_l2"])
        self.assertEqual(old_query["matched_tids"], ["1:6"])

        new_query = by_id["q_new_22"]
        self.assertEqual(new_query["expected_epoch"], "rb1")
        self.assertEqual(new_query["expected_path"], ["new_root", "new_l2"])
        self.assertEqual(new_query["matched_tids"], ["2:1"])

    def test_effective_paths_per_tid_across_generations(self):
        paths_2_1 = self.report.effective_paths["2:1"]
        self.assertEqual(len(paths_2_1), 1)
        self.assertEqual(paths_2_1[0]["epoch"], "rb1")
        self.assertEqual(paths_2_1[0]["chain"], ["new_root", "new_l2"])
        self.assertTrue(paths_2_1[0]["valid"])

        paths_1_6 = self.report.effective_paths["1:6"]
        epochs = {path["epoch"] for path in paths_1_6}
        self.assertEqual(epochs, {"old", "rb1"})
        new_copy = next(path for path in paths_1_6 if path["epoch"] == "rb1")
        old_copy = next(path for path in paths_1_6 if path["epoch"] == "old")
        self.assertTrue(new_copy["valid"])
        # At audit time the old generation has been reclaimed (seq=90), so the
        # old path is recorded as no longer effective for a fresh traversal.
        self.assertFalse(old_copy["valid"])
        self.assertTrue(any("reclaimed" in reason for reason in old_copy["reasons"]))

    def test_recovery_plan_is_single_verification_step_when_clean(self):
        plan = build_recovery_plan(self.scenario, self.report)
        self.assertEqual(len(plan), 1)
        self.assertEqual(plan[0].action, ACTION_VERIFY)


class FaultyContentionTests(unittest.TestCase):
    def setUp(self):
        self.scenario = contention_scenario(faulty=True)
        self.report = audit_scenario(self.scenario)

    def test_validator_detects_all_contention_defects(self):
        self.assertFalse(self.report.ok)
        codes = self.report.codes()
        for code in (
            CODE_TREE_PARTITION,
            CODE_DUPLICATE_TID_PATH,
            CODE_PATH_PAGE_RECLAIMED,
            CODE_MISSED_INSERT,
            CODE_RECLAIM_TOO_EARLY,
        ):
            self.assertIn(code, codes, "expected %s in %r" % (code, codes))

        erroneous_ids = [item["query_id"] for item in self.report.erroneous_paths]
        self.assertIn("q_old_25", erroneous_ids)
        bad_query = next(item for item in self.report.erroneous_paths
                         if item["query_id"] == "q_old_25")
        self.assertIn(CODE_PATH_PAGE_RECLAIMED, bad_query["issue_codes"])

        duplicate_tids = [group.get("tid") for group in self.report.duplicate_keys]
        self.assertIn("1:6", duplicate_tids)
        group = next(group for group in self.report.duplicate_keys
                     if group.get("tid") == "1:6")
        self.assertEqual({occ["pid"] for occ in group["entries"]},
                         {"new_l1", "new_l2"})

        missed = [finding for finding in self.report.findings
                  if finding.code == CODE_MISSED_INSERT]
        self.assertEqual(len(missed), 1)
        self.assertEqual(missed[0].refs["tid"], "2:2")
        self.assertEqual(missed[0].refs["insert_seq"], 52)

    def test_recovery_plan_is_ordered_and_actionable(self):
        plan = build_recovery_plan(self.scenario, self.report)
        actions = [step.action for step in plan]

        self.assertEqual(plan[0].action, ACTION_PAUSE_WRITES)
        self.assertIn(ACTION_DELAY_RECLAIM, actions)
        self.assertIn(ACTION_REPLAY_INSERTS, actions)
        self.assertIn(ACTION_REMOVE_DUPLICATES, actions)
        self.assertEqual(actions[-1], ACTION_VERIFY)

        orders = [step.order for step in plan]
        self.assertEqual(orders, list(range(1, len(plan) + 1)))
        for step in plan:
            for dependency in step.depends_on:
                self.assertIn(dependency, orders)

        delay = next(step for step in plan if step.action == ACTION_DELAY_RECLAIM)
        self.assertEqual(delay.payload["safe_reclaim_seq"], 71)
        self.assertTrue(delay.automatable)
        reschedule = delay.payload["reschedule"]
        self.assertTrue(any(item["kind"] == "reclaim_event"
                            and item["new_seq"] == 71 for item in reschedule))

        replay = next(step for step in plan if step.action == ACTION_REPLAY_INSERTS)
        replayed = [(row["key"], row["tid"])
                    for group in replay.payload["groups"] for row in group["inserts"]]
        self.assertEqual(replayed, [(28, "2:2")])

        dedupe = next(step for step in plan if step.action == ACTION_REMOVE_DUPLICATES)
        self.assertEqual(
            [(item["pid"], item["key"], item["tid"]) for item in dedupe.payload["removals"]],
            [("new_l1", 25, "1:6")],
        )


if __name__ == "__main__":
    unittest.main()
