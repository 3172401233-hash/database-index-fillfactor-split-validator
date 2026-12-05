"""Command line interface for the simulated index audit.

Examples
+++++++

``python -m index_audit``
    Run the built-in healthy + faulty contention demos and print a summary.

``python -m index_audit scenarios/contention_faulty.json --json``
    Audit a JSON scenario and emit the full JSON report.

``python -m index_audit scenarios/contention_healthy.json``
    Human-readable audit summary; exit code is 1 when errors are found.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from .models import Scenario
from .audit import audit_scenario
from .recovery import recover_scenario
from .scenario_builder import contention_scenario


def format_human_report(report) -> str:
    lines: List[str] = []
    lines.append("=" * 72)
    lines.append("INDEX AUDIT  scenario=%s  ok=%s" % (report.scenario_name, report.ok))
    if report.description:
        lines.append(report.description)
    lines.append("-" * 72)
    stats = report.stats
    lines.append(
        "pages=%(pages)d (leaf=%(leaf_pages)d internal=%(internal_pages)d) "
        "entries=%(index_entries)d tids=%(tids)d paths=%(effective_paths)d" % stats
    )
    lines.append(
        "events: inserts=%(insert_events)d splits=%(split_events)d "
        "rebuilds=%(rebuilds)d queries=%(queries)d" % stats
    )
    sev = stats["findings"]
    lines.append(
        "findings: errors=%d warnings=%d infos=%d | erroneous_paths=%d "
        "duplicate_groups=%d"
        % (sev["error"], sev["warning"], sev["info"],
           stats["erroneous_path_count"], stats["duplicate_group_count"])
    )

    if report.tree_heights:
        lines.append("tree heights:")
        for tree in report.tree_heights:
            lines.append(
                "  - root=%s epoch=%s height=%d leaf_pages=%d entries=%d"
                % (tree["root"], tree["epoch"], tree["height"],
                   tree["leaf_pages"], tree["entries"])
            )

    if report.findings:
        lines.append("-" * 72)
        lines.append("FINDINGS")
        for finding in report.findings:
            seq = ("@seq=%s" % finding.seq) if finding.seq is not None else ""
            lines.append("[%s] %s %s %s"
                         % (finding.severity.upper(), finding.code, seq,
                            finding.message))

    if report.erroneous_paths:
        lines.append("-" * 72)
        lines.append("ERRONEOUS PATHS")
        for item in report.erroneous_paths:
            lines.append(
                "  * query=%s key=%s snapshot=%s interval=%s"
                % (item["query_id"], item["target_key"], item["snapshot_seq"],
                   item["interval"])
            )
            lines.append("    recorded : %s" % " -> ".join(item["path"]))
            lines.append("    expected : %s" % " -> ".join(item["expected_path"]))
            for issue in item["issues"]:
                lines.append("    - %s: %s" % (issue["code"], issue["message"]))

    if report.duplicate_keys:
        lines.append("-" * 72)
        lines.append("DUPLICATE KEYS / TID PATHS")
        for group in report.duplicate_keys:
            lines.append(
                "  * kind=%s root=%s epoch=%s key=%s unique_violation=%s"
                % (group["kind"], group.get("scope_root"), group.get("epoch"),
                   group.get("key"), group.get("violates_unique"))
            )
            for occ in group["entries"]:
                lines.append("      - pid=%s tid=%s key=%s seq=%s"
                             % (occ["pid"], occ.get("tid") or group.get("tid"),
                                occ["key"], occ.get("seq")))

    if report.recovery_order:
        lines.append("-" * 72)
        lines.append("RECOVERY ORDER")
        for step in report.recovery_order:
            flag = "AUTO" if step.get("automatable") else "MANUAL"
            lines.append("  %d. [%s] %s (%s)"
                         % (step["order"], flag, step["action"], step["title"]))
            if step.get("targets"):
                lines.append("       targets: %s" % ", ".join(step["targets"]))
            if step.get("reason"):
                lines.append("       reason : %s" % step["reason"])

    lines.append("=" * 72)
    return "\n".join(lines)


def run_demo(use_json: bool = False) -> int:
    exit_code = 0
    for faulty in (False, True):
        scenario = contention_scenario(faulty=faulty)
        report = audit_scenario(scenario)
        if use_json:
            print(report.to_json())
        else:
            print(format_human_report(report))
        if faulty:
            repaired, plan, original, repaired_report = recover_scenario(scenario)
            print("\nRECOVERY DEMO for %s:" % scenario.name)
            print("  plan steps: %d" % len(plan))
            for step in plan:
                print("  %d. %-32s automatable=%s"
                      % (step.order, step.action, step.automatable))
            print("  original ok=%s errors=%d | repaired ok=%s errors=%d"
                  % (original.ok, len(original.errors()),
                     repaired_report.ok, len(repaired_report.errors())))
            if not repaired_report.ok:
                for finding in repaired_report.errors():
                    print("    residual: [%s] %s" % (finding.code, finding.message))
                exit_code = 1
    return exit_code


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m index_audit",
        description="Simulated index page-split state machine and rebuild validator.",
    )
    parser.add_argument("scenario", nargs="?",
                        help="path to a JSON scenario file (omit for built-in demo)")
    parser.add_argument("--json", action="store_true",
                        help="emit the full JSON report")
    parser.add_argument("--out", help="write JSON report to this file")
    parser.add_argument("--demo", choices=["all", "healthy", "faulty"], default="all",
                        help="built-in demo selection when no scenario path is given")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    if not args.scenario:
        if args.demo == "healthy":
            report = audit_scenario(contention_scenario(faulty=False))
            print(report.to_json() if args.json else format_human_report(report))
            return 0
        if args.demo == "faulty":
            scenario = contention_scenario(faulty=True)
            report = audit_scenario(scenario)
            print(report.to_json() if args.json else format_human_report(report))
            return 1 if report.errors() else 0
        return run_demo(use_json=args.json)

    scenario = Scenario.load(args.scenario)
    report = audit_scenario(scenario)
    payload = report.to_json()
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.write("\n")
    if args.json or args.out:
        if args.json:
            print(payload)
    else:
        print(format_human_report(report))
    return 1 if report.errors() else 0


if __name__ == "__main__":
    sys.exit(main())
