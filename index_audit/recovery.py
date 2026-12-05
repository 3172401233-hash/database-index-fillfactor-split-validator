"""Recovery ordering for audit findings and a small plan applier.

The planner turns an :class:`~index_audit.models.AuditReport` into an ordered
list of :class:`RecoveryStep` actions.  The ordering follows the online
rebuild safety protocol:

1. freeze writes;
2. drain old-snapshot queries and establish a reclaim barrier;
3. reschedule old-page reclamation past the barrier (automatable);
4. replay concurrent inserts missed by rebuild capture (automatable);
5. remove/resolve duplicate entries (safe same-TID copies are automatable);
6. repair structural corruption manually;
7. retry stale query paths;
8. reclaim old pages bottom-up (leaves -> internal -> root);
9. re-run the validator as the verification gate.

Only the deterministic, safe transformations are applied by
:func:`apply_recovery`; data-ownership decisions (unique-key conflicts) and
structural repairs remain explicit manual steps.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Tuple

from .models import (
    Scenario,
    AuditReport,
    RecoveryStep,
    PageSpec,
    SEVERITY_ERROR,
)
from .tree import resolve_chain, subtree_pids
from .split_fsm import SplitStateMachine


ACTION_PAUSE_WRITES = "PAUSE_WRITES"
ACTION_DRAIN_QUERIES = "DRAIN_OLD_SNAPSHOT_QUERIES"
ACTION_DELAY_RECLAIM = "DELAY_RECLAIM"
ACTION_REPLAY_INSERTS = "REPLAY_CONCURRENT_INSERTS"
ACTION_REMOVE_DUPLICATES = "REMOVE_DUPLICATE_ENTRIES"
ACTION_RESOLVE_UNIQUE = "RESOLVE_UNIQUE_DUPLICATE_KEYS"
ACTION_REPAIR_STRUCTURE = "REPAIR_TREE_STRUCTURE"
ACTION_RETRY_QUERIES = "RETRY_STALE_QUERY_PATHS"
ACTION_RECLAIM_BOTTOM_UP = "RECLAIM_OLD_PAGES_BOTTOM_UP"
ACTION_VERIFY = "VERIFY_EFFECTIVE_PATHS"

_RECLAIM_CODES = {
    "PATH_PAGE_RECLAIMED",
    "RECLAIM_TOO_EARLY",
    "RECLAIM_BEFORE_SWITCH",
}
_STRUCTURE_CODES = {
    "TREE_PARTITION_VIOLATION",
    "BROKEN_PARENT_LINK",
    "INVALID_SEPARATORS",
    "SPLIT_RECORD_VIOLATION",
    "MISSING_PAGE",
    "DUPLICATE_PAGE_PID",
    "PAGE_NO_COLLISION",
}
_PATH_CODES = {
    "ERRONEOUS_PATH",
    "PATH_UNKNOWN_PAGE",
    "PATH_PAGE_RECLAIMED",
    "PATH_PAGE_NOT_BORN",
    "PATH_WRONG_CHILD",
    "PATH_KEY_ABSENT",
    "PATH_MISMATCH",
    "STALE_GENERATION_PATH",
    "NEW_GENERATION_BEFORE_SWITCH",
    "EXPECTED_TID_NOT_FOUND",
}


def build_recovery_plan(scenario: Scenario, report: AuditReport) -> List[RecoveryStep]:
    """Build an ordered recovery plan from a report."""
    steps: List[RecoveryStep] = []

    def add(action: str, title: str, targets: Optional[List[str]] = None,
            reason: str = "", depends: Optional[List[int]] = None,
            automatable: bool = False, payload: Optional[Dict[str, Any]] = None) -> RecoveryStep:
        step = RecoveryStep(
            order=len(steps) + 1,
            action=action,
            title=title,
            targets=list(targets or []),
            reason=reason,
            depends_on=list(depends or []),
            automatable=automatable,
            payload=payload or {},
        )
        steps.append(step)
        return step

    codes = set(report.codes())
    error_findings = [f for f in report.findings if f.severity == SEVERITY_ERROR]
    if not error_findings:
        add(
            ACTION_VERIFY,
            "No recovery required; re-run validator as a regression gate",
            targets=[scenario.name],
            reason="audit reported no error-severity findings",
            automatable=True,
            payload={"rerun_audit": True},
        )
        return steps

    add(
        ACTION_PAUSE_WRITES,
        "Freeze writes to the affected index generations",
        targets=sorted({f.refs.get("rebuild", scenario.name) for f in error_findings
                        if f.refs.get("rebuild")}) or [scenario.name],
        reason="%d error finding(s) detected; stop new inserts/splits before repair"
               % len(error_findings),
        automatable=False,
    )
    prev = [1]

    # -- reclaim barrier ----------------------------------------------------
    reclaim_related = [f for f in error_findings if f.code in _RECLAIM_CODES]
    if reclaim_related:
        offending_queries = sorted({
            f.refs.get("query") for f in reclaim_related
            if f.refs.get("query")
        })
        barrier = max(
            [q.finish_seq for q in scenario.queries]
            + [rb.switch_seq for rb in scenario.rebuilds]
            + [f.seq or 0 for f in reclaim_related],
        )
        safe_seq = barrier + 1
        add(
            ACTION_DRAIN_QUERIES,
            "Drain old-snapshot queries and pin old pages",
            targets=offending_queries or [q.id for q in scenario.queries],
            reason="old parent pages are still referenced by in-flight queries; "
                   "reclaim barrier seq=%d, safe reclaim at seq>=%d" % (barrier, safe_seq),
            depends=prev,
        )
        prev = [len(steps) + 1]

        reschedule: List[Dict[str, Any]] = []
        for index, record in enumerate(scenario.reclaims):
            covers_old = any(
                pid in set(record.pages)
                for rb in scenario.rebuilds for pid in [rb.old_root]
            ) or bool(record.pages)
            if record.seq <= barrier and covers_old:
                reschedule.append({
                    "kind": "reclaim_event", "index": index,
                    "old_seq": record.seq, "new_seq": safe_seq,
                })
        for rb in scenario.rebuilds:
            if rb.reclaim_seq is not None and rb.reclaim_seq <= barrier:
                reschedule.append({
                    "kind": "rebuild", "id": rb.id,
                    "old_seq": rb.reclaim_seq, "new_seq": safe_seq,
                })
        add(
            ACTION_DELAY_RECLAIM,
            "Reschedule old-page reclamation past the query barrier",
            targets=[item.get("id") or "reclaim#%s" % item.get("index")
                     for item in reschedule],
            reason="reclaim must not free pages referenced by old snapshot paths",
            depends=prev,
            automatable=True,
            payload={"barrier_seq": barrier, "safe_reclaim_seq": safe_seq,
                     "reschedule": reschedule},
        )
        prev = [len(steps) + 1]

    # -- missed concurrent inserts ----------------------------------------
    missed = [f for f in error_findings if f.code == "REBUILD_MISSED_CONCURRENT_INSERT"]
    if missed:
        groups: Dict[str, List[Dict[str, Any]]] = {}
        insert_by_seq = {ev.seq: ev for ev in scenario.inserts}
        for finding in missed:
            rebuild_id = finding.refs.get("rebuild")
            insert_seq = finding.refs.get("insert_seq")
            event = insert_by_seq.get(insert_seq) if insert_seq is not None else None
            if event is None:
                event = next(
                    (ev for ev in scenario.inserts
                     if ev.key == finding.refs.get("key") and ev.tid == finding.refs.get("tid")),
                    None,
                )
            if event is None:
                continue
            rb = next((r for r in scenario.rebuilds if r.id == rebuild_id), None)
            root = rb.new_root if rb is not None else None
            groups.setdefault(root or "<unknown>", []).append({
                "seq": event.seq, "key": event.key, "tid": event.tid,
            })
        payload_groups = []
        for root, rows in groups.items():
            rows.sort(key=lambda row: row["seq"])
            payload_groups.append({"root_pid": root, "inserts": rows})
        add(
            ACTION_REPLAY_INSERTS,
            "Replay missed concurrent inserts into the rebuilt index",
            targets=sorted(groups.keys()),
            reason="rebuild capture window lost %d insert(s); replay in seq order "
                   "through the split state machine" % len(missed),
            depends=prev,
            automatable=True,
            payload={"groups": payload_groups},
        )
        prev = [len(steps) + 1]

    # -- duplicates ---------------------------------------------------------
    unique_groups = [g for g in report.duplicate_keys if g.get("kind") == "unique_key_duplicate"]
    tid_groups = [g for g in report.duplicate_keys if g.get("kind") == "duplicate_tid_path"]
    if unique_groups:
        add(
            ACTION_RESOLVE_UNIQUE,
            "Resolve unique-key conflicts (choose authoritative TID)",
            targets=["%s:key=%s" % (g.get("scope_root"), g.get("key")) for g in unique_groups],
            reason="unique index violates constraint: %d group(s); requires data-owner "
                   "decision before deletion" % len(unique_groups),
            depends=prev,
            automatable=False,
            payload={"groups": unique_groups},
        )
        prev = [len(steps) + 1]

    removals = _plan_duplicate_removals(scenario, tid_groups)
    if removals:
        add(
            ACTION_REMOVE_DUPLICATES,
            "Remove redundant duplicate TID index entries",
            targets=sorted({item["pid"] for item in removals}),
            reason="same TID reachable through multiple paths in one generation; "
                   "keep the occurrence on the correctly routed leaf",
            depends=prev,
            automatable=True,
            payload={"removals": removals},
        )
        prev = [len(steps) + 1]

    # -- structural repair --------------------------------------------------
    structural = [f for f in error_findings if f.code in _STRUCTURE_CODES]
    if structural:
        add(
            ACTION_REPAIR_STRUCTURE,
            "Repair split/parent-link/partition corruption",
            targets=sorted({f.refs.get("page") or f.refs.get("root") or "tree"
                            for f in structural}),
            reason="%d structural finding(s); either repair pointers/separators or "
                   "rebuild the affected generation again" % len(structural),
            depends=prev,
            automatable=False,
            payload={"findings": [f.to_dict() for f in structural]},
        )
        prev = [len(steps) + 1]

    # -- stale query paths --------------------------------------------------
    bad_query_ids = [p["query_id"] for p in report.erroneous_paths
                     if any(code in _PATH_CODES for code in p.get("issue_codes", []))]
    if bad_query_ids:
        add(
            ACTION_RETRY_QUERIES,
            "Restart affected queries against the effective generation path",
            targets=sorted(set(bad_query_ids)),
            reason="query recorded paths are stale/wrong; after repair the clients "
                   "must re-plan from the current root",
            depends=prev,
            automatable=False,
        )
        prev = [len(steps) + 1]

    # -- bottom-up reclaim order -------------------------------------------
    reclaim_order_payload: List[Dict[str, Any]] = []
    pages_by_pid = {p.pid: p for p in scenario.pages}
    for rb in scenario.rebuilds:
        if rb.old_root not in pages_by_pid:
            continue
        old_pids = subtree_pids(pages_by_pid, rb.old_root)
        ordered = sorted(old_pids, key=lambda pid: (pages_by_pid[pid].level, pid))
        reclaim_order_payload.append({"rebuild": rb.id, "root": rb.old_root,
                                      "order_bottom_up": ordered})
    if reclaim_order_payload and reclaim_related:
        add(
            ACTION_RECLAIM_BOTTOM_UP,
            "Reclaim old generation pages bottom-up after drain barrier",
            targets=[item["rebuild"] for item in reclaim_order_payload],
            reason="free leaves first, then internal pages, then old root; this "
                   "avoids dangling parent pointers during reclamation",
            depends=prev,
            automatable=False,
            payload={"orders": reclaim_order_payload},
        )
        prev = [len(steps) + 1]

    add(
        ACTION_VERIFY,
        "Re-run split/rebuild validator and confirm effective TID paths",
        targets=[scenario.name],
        reason="gate: report must have zero error-severity findings and no "
               "erroneous paths/duplicate groups",
        depends=prev,
        automatable=True,
        payload={"rerun_audit": True},
    )
    # The plan is a strict protocol sequence; normalize dependency links to
    # the previous step so order numbers always reference real steps.
    for index, step in enumerate(steps):
        step.depends_on = [] if index == 0 else [steps[index - 1].order]
    return steps


def _plan_duplicate_removals(
    scenario: Scenario, groups: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    pages = {p.pid: p for p in scenario.pages}
    removals: List[Dict[str, Any]] = []
    for group in groups:
        root = group.get("scope_root")
        key = group.get("key")
        occurrences = group.get("entries", [])
        if not root or not occurrences:
            continue
        if isinstance(key, list):
            # TID with multiple different keys: choose by highest seq overall.
            authoritative = max(occurrences, key=lambda occ: (occ.get("seq", 0), occ["pid"]))
        else:
            resolved_chain, resolved_leaf, errors = resolve_chain(pages, root, int(key))
            candidate_pids = {occ["pid"] for occ in occurrences}
            if resolved_leaf is not None and resolved_leaf.pid in candidate_pids and not errors:
                authoritative = next(
                    occ for occ in occurrences if occ["pid"] == resolved_leaf.pid
                )
            else:
                authoritative = max(
                    occurrences, key=lambda occ: (occ.get("seq", 0), occ["pid"])
                )
        for occ in occurrences:
            if occ is authoritative:
                continue
            removals.append({
                "pid": occ["pid"],
                "key": occ["key"],
                "tid": occ.get("tid") or group.get("tid"),
                "reason": "redundant duplicate of %s on correctly routed leaf %s"
                          % (occ.get("tid") or group.get("tid"), authoritative["pid"]),
            })
    return removals


def apply_recovery(
    scenario: Scenario,
    steps: Optional[List[RecoveryStep]] = None,
) -> Scenario:
    """Return a repaired copy of ``scenario`` applying automatable steps."""
    repaired = Scenario.from_dict(scenario.to_dict())
    if steps is None:
        return repaired

    for step in steps:
        action = step.action if isinstance(step, RecoveryStep) else step.get("action")
        payload = step.payload if isinstance(step, RecoveryStep) else step.get("payload", {})
        if action == ACTION_DELAY_RECLAIM:
            _apply_reschedule(repaired, payload.get("reschedule", []))
        elif action == ACTION_REPLAY_INSERTS:
            _apply_replay(repaired, payload.get("groups", []))
        elif action == ACTION_REMOVE_DUPLICATES:
            _apply_removals(repaired, payload.get("removals", []))
        # Manual steps (pause/drain/resolve/repair/retry/bottom-up/verify) are
        # operational instructions and do not mutate the scenario.
    return repaired


def _apply_reschedule(scenario: Scenario, items: List[Dict[str, Any]]) -> None:
    for item in items:
        new_seq = int(item["new_seq"])
        if item["kind"] == "reclaim_event":
            index = int(item["index"])
            if 0 <= index < len(scenario.reclaims):
                scenario.reclaims[index].seq = new_seq
        elif item["kind"] == "rebuild":
            for rb in scenario.rebuilds:
                if rb.id == item["id"]:
                    rb.reclaim_seq = new_seq


def _apply_replay(scenario: Scenario, groups: List[Dict[str, Any]]) -> None:
    machine = SplitStateMachine(
        pages=list(scenario.pages),
        root_pid=scenario.rebuilds[0].new_root if scenario.rebuilds else None,
        fillfactor=scenario.fillfactor,
        capacity=scenario.capacity,
        key_min=scenario.key_min,
        key_max=scenario.key_max,
    )
    for group in groups:
        root_pid = group.get("root_pid")
        if root_pid == "<unknown>" or root_pid not in machine.pages:
            continue
        for row in group.get("inserts", []):
            machine.insert(
                int(row["key"]), str(row["tid"]),
                seq=int(row.get("seq", 0)), root_pid=root_pid,
            )
    scenario.pages = machine.pages_list()


def _apply_removals(scenario: Scenario, removals: List[Dict[str, Any]]) -> None:
    pages = {p.pid: p for p in scenario.pages}
    for item in removals:
        page = pages.get(item["pid"])
        if page is None:
            continue
        key = item.get("key")
        tid = item.get("tid")
        page.entries = [
            entry for entry in page.entries
            if not (
                (key is None or entry.key == int(key))
                and (tid is None or entry.tid == str(tid))
            )
        ]


def recover_scenario(scenario: Scenario) -> Tuple[Scenario, List[RecoveryStep], AuditReport, AuditReport]:
    """Convenience: audit -> plan -> apply -> re-audit.

    Returns ``(repaired_scenario, plan, original_report, repaired_report)``.
    """
    from .audit import audit_scenario

    original = audit_scenario(scenario)
    plan = build_recovery_plan(scenario, original)
    repaired = apply_recovery(scenario, plan)
    repaired_report = audit_scenario(repaired)
    return repaired, plan, original, repaired_report
