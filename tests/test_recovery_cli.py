"""Recovery closed loop, shipped JSON inputs and CLI behaviour."""

import contextlib
import io
import json
import os
import tempfile
import unittest

from index_audit.models import Scenario
from index_audit.audit import audit_scenario
from index_audit.recovery import (
    recover_scenario,
    apply_recovery,
    build_recovery_plan,
)
from index_audit.cli import main as cli_main, run_demo
from index_audit.scenario_builder import contention_scenario

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCENARIOS_DIR = os.path.join(REPO_ROOT, "scenarios")


class ShippedJsonScenarioTests(unittest.TestCase):
    def test_json_files_load_and_audit_as_expected(self):
        healthy_path = os.path.join(SCENARIOS_DIR, "contention_healthy.json")
        faulty_path = os.path.join(SCENARIOS_DIR, "contention_faulty.json")
        self.assertTrue(os.path.exists(healthy_path))
        self.assertTrue(os.path.exists(faulty_path))

        healthy = Scenario.load(healthy_path)
        faulty = Scenario.load(faulty_path)
        self.assertTrue(audit_scenario(healthy).ok)
        self.assertFalse(audit_scenario(faulty).ok)

    def test_cli_json_report_contract_and_exit_codes(self):
        healthy_path = os.path.join(SCENARIOS_DIR, "contention_healthy.json")
        faulty_path = os.path.join(SCENARIOS_DIR, "contention_faulty.json")

        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            healthy_code = cli_main([healthy_path, "--json"])
        self.assertEqual(healthy_code, 0)
        healthy_report = json.loads(stdout.getvalue())
        for key in ("ok", "findings", "erroneous_paths", "duplicate_keys",
                    "effective_paths", "recovery_order", "timeline", "tree_heights"):
            self.assertIn(key, healthy_report)
        self.assertTrue(healthy_report["ok"])

        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            faulty_code = cli_main([faulty_path, "--json"])
        self.assertEqual(faulty_code, 1)
        faulty_report = json.loads(stdout.getvalue())
        self.assertFalse(faulty_report["ok"])
        self.assertGreaterEqual(len(faulty_report["erroneous_paths"]), 1)
        self.assertGreaterEqual(len(faulty_report["duplicate_keys"]), 1)
        self.assertTrue(faulty_report["recovery_order"])
        self.assertEqual(
            [step["order"] for step in faulty_report["recovery_order"]],
            list(range(1, len(faulty_report["recovery_order"]) + 1)),
        )

    def test_cli_writes_report_to_out_file(self):
        faulty_path = os.path.join(SCENARIOS_DIR, "contention_faulty.json")
        with tempfile.TemporaryDirectory() as tmp:
            out_path = os.path.join(tmp, "report.json")
            with contextlib.redirect_stdout(io.StringIO()):
                code = cli_main([faulty_path, "--out", out_path])
            self.assertEqual(code, 1)
            with open(out_path, "r", encoding="utf-8") as handle:
                report = json.load(handle)
            self.assertEqual(report["scenario"], "contention_faulty")
            self.assertIn("recovery_order", report)

    def test_demo_runs_and_recovery_closes_loop(self):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = run_demo(use_json=False)
        self.assertEqual(code, 0)
        output = stdout.getvalue()
        self.assertIn("original ok=False errors=6", output)
        self.assertIn("repaired ok=True errors=0", output)


class RecoveryClosedLoopTests(unittest.TestCase):
    def test_recover_scenario_repairs_all_injected_defects(self):
        scenario = contention_scenario(faulty=True)
        repaired, plan, original, repaired_report = recover_scenario(scenario)

        self.assertFalse(original.ok)
        self.assertEqual(len(original.errors()), 6)
        self.assertTrue(
            repaired_report.ok,
            msg="\n".join("%s %s" % (f.code, f.message)
                          for f in repaired_report.errors()),
        )
        self.assertEqual(repaired_report.erroneous_paths, [])
        self.assertEqual(repaired_report.duplicate_keys, [])

        # Input scenario is not mutated by planning/recovery.
        self.assertEqual(scenario.reclaims[0].seq, 65)
        self.assertEqual(scenario.rebuilds[0].reclaim_seq, 65)

        # Reclaim was moved past the long query finish (70 -> 71).
        self.assertEqual(repaired.reclaims[0].seq, 71)
        self.assertEqual(repaired.rebuilds[0].reclaim_seq, 71)

        # Missed concurrent insert replayed through the split state machine.
        new_l2 = next(page for page in repaired.pages if page.pid == "new_l2")
        self.assertIn((28, "2:2"),
                      [(entry.key, entry.tid) for entry in new_l2.entries])

        # Misplaced duplicate TID removed from the wrong leaf.
        new_l1 = next(page for page in repaired.pages if page.pid == "new_l1")
        self.assertNotIn("1:6", [entry.tid for entry in new_l1.entries])
        self.assertEqual([entry.key for entry in new_l1.entries],
                         [1, 5, 10, 15])

        # Plan steps are contiguous and the verify gate is last.
        self.assertEqual([step.order for step in plan],
                         list(range(1, len(plan) + 1)))
        self.assertEqual(plan[-1].action, "VERIFY_EFFECTIVE_PATHS")

    def test_apply_recovery_without_plan_returns_independent_copy(self):
        scenario = contention_scenario(faulty=True)
        repaired = apply_recovery(scenario)
        self.assertIsNot(repaired, scenario)
        self.assertEqual(repaired.reclaims[0].seq, 65)

    def test_healthy_scenario_plan_is_verify_only(self):
        scenario = contention_scenario(faulty=False)
        report = audit_scenario(scenario)
        plan = build_recovery_plan(scenario, report)
        self.assertEqual(len(plan), 1)
        self.assertTrue(plan[0].automatable)


if __name__ == "__main__":
    unittest.main()
