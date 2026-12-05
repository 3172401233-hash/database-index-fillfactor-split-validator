"""Rebuild validator / audit engine.

Replays a :class:`~index_audit.models.Scenario` as an ordered timeline and
checks the invariants that the fillfactor/split/rebuild story cares about:

* split records vs resulting page topology (state-machine trace included);
* tree partitioning, parent/child links and separator routing;
* effective root->leaf paths per TID across old and rebuilt generations;
* duplicate keys / duplicate TID paths inside one generation;
* query snapshot generation, stale old-parent paths and page reclamation;
* online rebuild page-map completeness and concurrent-insert capture;
* reclaim ordering against long-running old-snapshot queries;
* physical page-number recycling.

The output is an :class:`AuditReport` with the three headline outputs the task
asks for: ``erroneous_paths``, ``duplicate_keys`` and ``recovery_order``.
"""

from __future__ import annotations

import copy
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

from .models import (
    AuditReport,
    Finding,
    PathRecord,
    Scenario,
    PageSpec,
    SplitEvent,
    SEVERITY_ERROR,
    SEVERITY_WARNING,
    SEVERITY_INFO,
    CODE_SPLIT_VIOLATION,
    CODE_TREE_PARTITION,
    CODE_BROKEN_PARENT,
    CODE_INVALID_SEPARATORS,
    CODE_MISSING_PAGE,
    CODE_DUPLICATE_KEY,
    CODE_DUPLICATE_TID_PATH,
    CODE_PATH_UNKNOWN_PAGE,
    CODE_PATH_PAGE_RECLAIMED,
    CODE_PATH_NOT_BORN,
    CODE_PATH_WRONG_CHILD,
    CODE_PATH_KEY_ABSENT,
    CODE_PATH_MISMATCH,
    CODE_STALE_GENERATION,
    CODE_NEW_GENERATION_EARLY,
    CODE_EXPECTED_TID_MISSING,
    CODE_REBUILD_MAP_INCOMPLETE,
    CODE_REBUILD_MAP_UNKNOWN,
    CODE_REBUILD_MAP_DUPLICATE_TARGET,
    CODE_MISSED_INSERT,
    CODE_INSERT_AFTER_SWITCH,
    CODE_RECLAIM_BEFORE_SWITCH,
    CODE_RECLAIM_TOO_EARLY,
    CODE_PAGE_NO_REUSED,
    CODE_KEY_OUT_OF_RANGE,
    CODE_PAGE_NEAR_SPLIT,
    PageKind,
    PageLifecycle,
    SplitPhase,
    is_old_epoch,
)
from .tree import (
    resolve_chain,
    find_roots,
    subtree_pids,
    collect_leaf_keys,
    tree_height,
    select_child,
    select_child_index,
    key_in_child_range,
    TreeError,
)
from .split_fsm import SplitFSM, SplitStateMachine
from .recovery import build_recovery_plan


class RebuildValidator:
    """Validate one scenario; use :func:`audit_scenario` for a one-shot run."""

    def __init__(self, scenario: Scenario) -> None:
        self.scenario = scenario
        self.findings: List[Finding] = []
        self.pages: Dict[str, PageSpec] = {}
        self.timeline: List[Dict[str, Any]] = []
        self.reclaim_records: List[Tuple[int, List[str], str]] = []
        self.rebuild_runtime: Dict[str, Dict[str, Any]] = {}
        self.tree_info: List[Dict[str, Any]] = []
        self.duplicate_keys: List[Dict[str, Any]] = []
        self.erroneous_paths: List[Dict[str, Any]] = []
        self.query_paths: List[Dict[str, Any]] = []
        self.effective_paths: Dict[str, List[Dict[str, Any]]] = {}

    # -- public entry point -------------------------------------------------

    def run(self) -> AuditReport:
        self._build_world()
        self._audit_page_numbers()
        self._audit_split_records()
        self._audit_trees()
        self._build_inventory_and_paths()
        self._evaluate_queries()
        self._audit_rebuilds()

        stats = self._build_stats()
        report = AuditReport(
            scenario_name=self.scenario.name,
            ok=not self._has_errors(),
            findings=list(self.findings),
            erroneous_paths=self.erroneous_paths,
            duplicate_keys=self.duplicate_keys,
            effective_paths=self.effective_paths,
            query_paths=self.query_paths,
            recovery_order=[],
            timeline=self.timeline,
            tree_heights=[
                {
                    "root": info["root"],
                    "epoch": info["epoch"],
                    "height": info["height"],
                    "leaf_pages": info["leaf_pages"],
                    "entries": info["entries"],
                }
                for info in self.tree_info
            ],
            stats=stats,
            description=self.scenario.description,
        )
        report.recovery_order = [
            step.to_dict() for step in build_recovery_plan(self.scenario, report)
        ]
        return report

    # -- helpers ------------------------------------------------------------

    def _add(self, code: str, severity: str, message: str,
             seq: Optional[int] = None, refs: Optional[Dict[str, Any]] = None) -> None:
        self.findings.append(
            Finding(code=code, severity=severity, message=message, seq=seq, refs=refs or {})
        )

    def _error(self, code: str, message: str, seq: Optional[int] = None,
               refs: Optional[Dict[str, Any]] = None) -> None:
        self._add(code, SEVERITY_ERROR, message, seq, refs)

    def _warning(self, code: str, message: str, seq: Optional[int] = None,
                 refs: Optional[Dict[str, Any]] = None) -> None:
        self._add(code, SEVERITY_WARNING, message, seq, refs)

    def _info(self, code: str, message: str, seq: Optional[int] = None,
              refs: Optional[Dict[str, Any]] = None) -> None:
        self._add(code, SEVERITY_INFO, message, seq, refs)

    def _has_errors(self) -> bool:
        return any(f.severity == SEVERITY_ERROR for f in self.findings)

    # -- world / timeline ---------------------------------------------------

    def _build_world(self) -> None:
        for page in self.scenario.pages:
            if page.pid in self.pages:
                self._error(
                    "DUPLICATE_PAGE_PID",
                    "scenario declares two pages with pid %s" % page.pid,
                    refs={"pid": page.pid},
                )
                continue
            self.pages[page.pid] = copy.deepcopy(page)

        items: List[Tuple[int, int, str, Dict[str, Any]]] = []
        rank = {"insert": 0, "split": 1, "rebuild_start": 2,
                "rebuild_switch": 3, "reclaim": 4}

        for event in self.scenario.inserts:
            items.append((event.seq, rank["insert"], "insert", {
                "seq": event.seq, "type": "insert", "key": event.key,
                "tid": event.tid, "target_page": event.target_page,
                "epoch": event.epoch,
            }))
        for event in self.scenario.splits:
            items.append((event.seq, rank["split"], "split", {
                "seq": event.seq, "type": "split", "page": event.page,
                "new_page": event.new_page, "separator": event.separator,
                "parent": event.parent, "moved_keys": list(event.moved_keys),
                "new_root": event.new_root,
            }))
        for rb in self.scenario.rebuilds:
            items.append((rb.start_seq, rank["rebuild_start"], "rebuild_start", {
                "seq": rb.start_seq, "type": "rebuild_start", "rebuild": rb.id,
                "old_root": rb.old_root, "new_root": rb.new_root,
            }))
            items.append((rb.switch_seq, rank["rebuild_switch"], "rebuild_switch", {
                "seq": rb.switch_seq, "type": "rebuild_switch", "rebuild": rb.id,
                "old_root": rb.old_root, "new_root": rb.new_root,
                "page_map": dict(rb.page_map),
            }))
            if rb.reclaim_seq is not None and rb.reclaim_pages:
                self.reclaim_records.append(
                    (int(rb.reclaim_seq), list(rb.reclaim_pages), "rebuild:%s" % rb.id)
                )
        for record in self.scenario.reclaims:
            self.reclaim_records.append(
                (int(record.seq), list(record.pages),
                 "%s:%d" % (record.source, len(self.reclaim_records)))
            )
            items.append((record.seq, rank["reclaim"], "reclaim", {
                "seq": record.seq, "type": "reclaim", "pages": list(record.pages),
                "source": record.source,
            }))

        items.sort(key=lambda item: (item[0], item[1]))
        self.timeline = [item[3] for item in items]

        # Apply reclamation to the runtime registry (idempotent, earliest wins).
        for seq, pids, source in sorted(self.reclaim_records, key=lambda r: r[0]):
            for pid in pids:
                page = self.pages.get(pid)
                if page is None:
                    self._error(
                        CODE_MISSING_PAGE,
                        "reclaim event at seq %d references unknown page %s" % (seq, pid),
                        seq=seq, refs={"page": pid, "source": source},
                    )
                    continue
                if page.reclaimed_seq is None or seq < page.reclaimed_seq:
                    page.reclaimed_seq = seq
                page.lifecycle = PageLifecycle.RECLAIMED.value

        # Mark old generations superseded at their switch point (unless already
        # reclaimed).
        for rb in self.scenario.rebuilds:
            if rb.old_root in self.pages:
                for pid in subtree_pids(self.pages, rb.old_root):
                    page = self.pages[pid]
                    if page.lifecycle == PageLifecycle.ACTIVE.value:
                        page.lifecycle = PageLifecycle.SUPERSEDED.value

        # Runtime rebuild bookkeeping.
        for rb in self.scenario.rebuilds:
            old_pids = subtree_pids(self.pages, rb.old_root) if rb.old_root in self.pages else []
            old_view_ends = [
                q.finish_seq for q in self.scenario.queries
                if q.snapshot_seq < rb.switch_seq
            ]
            barrier = max([rb.switch_seq] + old_view_ends)
            self.rebuild_runtime[rb.id] = {
                "start_seq": rb.start_seq,
                "switch_seq": rb.switch_seq,
                "old_root": rb.old_root,
                "new_root": rb.new_root,
                "old_pids": old_pids,
                "safe_reclaim_seq": barrier + 1,
                "old_view_query_ends": old_view_ends,
            }

    def _audit_page_numbers(self) -> None:
        by_no: Dict[int, List[PageSpec]] = defaultdict(list)
        for page in self.pages.values():
            by_no[page.page_no].append(page)
        for page_no, group in by_no.items():
            if len(group) < 2:
                continue
            ordered = sorted(group, key=lambda p: (p.born_seq, p.pid))
            for earlier, later in zip(ordered, ordered[1:]):
                if earlier.reclaimed_seq is None or earlier.reclaimed_seq > later.born_seq:
                    self._error(
                        "PAGE_NO_COLLISION",
                        "physical page_no %d is used by overlapping instances %s and %s"
                        % (page_no, earlier.pid, later.pid),
                        refs={"page_no": page_no,
                              "pids": [earlier.pid, later.pid]},
                    )
                else:
                    self._info(
                        CODE_PAGE_NO_REUSED,
                        "physical page_no %d was recycled: %s reclaimed at seq %s, "
                        "then %s born at seq %s"
                        % (page_no, earlier.pid, earlier.reclaimed_seq,
                           later.pid, later.born_seq),
                        refs={"page_no": page_no, "old_pid": earlier.pid,
                              "new_pid": later.pid},
                    )

    # -- split record validation -------------------------------------------

    def _audit_split_records(self) -> None:
        for event in self.scenario.splits:
            refs = {"seq": event.seq, "page": event.page,
                    "new_page": event.new_page, "separator": event.separator}
            old = self.pages.get(event.page)
            new = self.pages.get(event.new_page)
            if old is None:
                self._error(CODE_SPLIT_VIOLATION,
                            "split at seq %d references unknown old page %s"
                            % (event.seq, event.page), event.seq, refs)
                continue
            if new is None:
                self._error(CODE_SPLIT_VIOLATION,
                            "split at seq %d allocated unknown new page %s"
                            % (event.seq, event.new_page), event.seq, refs)
                continue
            if old.kind != new.kind:
                self._error(CODE_SPLIT_VIOLATION,
                            "split %s -> %s changes page kind %s != %s"
                            % (old.pid, new.pid, old.kind, new.kind),
                            event.seq, refs)

            if old.kind == PageKind.LEAF.value:
                new_keys = [e.key for e in new.entries]
                old_keys = [e.key for e in old.entries]
                if event.moved_keys and sorted(event.moved_keys) != sorted(new_keys):
                    self._error(
                        CODE_SPLIT_VIOLATION,
                        "split seq %d moved_keys %r do not match new leaf %s keys %r"
                        % (event.seq, event.moved_keys, new.pid, new_keys),
                        event.seq, dict(refs, moved_keys=event.moved_keys,
                                        new_keys=new_keys),
                    )
                if new.entries and event.separator != min(new_keys):
                    self._error(
                        CODE_SPLIT_VIOLATION,
                        "split seq %d separator %d is not the minimum key %d of new page %s"
                        % (event.seq, event.separator, min(new_keys), new.pid),
                        event.seq, refs,
                    )
                leftover = [k for k in event.moved_keys if k in old_keys]
                if leftover:
                    self._error(
                        CODE_SPLIT_VIOLATION,
                        "split seq %d moved keys still present on old page %s: %r"
                        % (event.seq, old.pid, leftover),
                        event.seq, dict(refs, leftover=leftover),
                    )

            parent_pid = event.parent or old.parent
            if parent_pid is not None:
                parent = self.pages.get(parent_pid)
                if parent is None:
                    self._error(CODE_BROKEN_PARENT,
                                "split seq %d parent page %s is missing"
                                % (event.seq, parent_pid), event.seq, refs)
                elif parent.kind != PageKind.INTERNAL.value:
                    self._error(CODE_BROKEN_PARENT,
                                "split seq %d parent %s is not internal"
                                % (event.seq, parent_pid), event.seq, refs)
                else:
                    if new.pid not in parent.children:
                        self._error(CODE_BROKEN_PARENT,
                                    "new sibling %s is not a child of parent %s"
                                    % (new.pid, parent.pid), event.seq, refs)
                    if old.pid not in parent.children:
                        self._error(CODE_BROKEN_PARENT,
                                    "old page %s is no longer a child of parent %s"
                                    % (old.pid, parent.pid), event.seq, refs)
                    if event.separator not in parent.separators:
                        self._error(CODE_SPLIT_VIOLATION,
                                    "separator %d missing from parent %s separators %r"
                                    % (event.separator, parent.pid, parent.separators),
                                    event.seq, refs)
                    else:
                        try:
                            routed = select_child(parent, event.separator)
                            if routed != new.pid and routed != old.pid:
                                self._error(
                                    CODE_SPLIT_VIOLATION,
                                    "separator %d on parent %s routes to %s, "
                                    "expected split sibling %s"
                                    % (event.separator, parent.pid, routed, new.pid),
                                    event.seq, refs,
                                )
                        except TreeError as exc:
                            self._error(CODE_INVALID_SEPARATORS, str(exc), event.seq, refs)

            if event.new_root:
                root = self.pages.get(event.new_root)
                if root is None:
                    self._error(CODE_BROKEN_PARENT,
                                "split seq %d created root %s but it is missing"
                                % (event.seq, event.new_root), event.seq, refs)
                elif root.children != [old.pid, new.pid] or root.separators != [event.separator]:
                    self._error(
                        CODE_SPLIT_VIOLATION,
                        "root split seq %d produced inconsistent root %s "
                        "(seps=%r children=%r)"
                        % (event.seq, root.pid, root.separators, root.children),
                        event.seq, refs,
                    )

            self._audit_trace(event, refs)

    def _audit_trace(self, event: SplitEvent, refs: Dict[str, Any]) -> None:
        trace = event.phase_trace
        if not trace:
            return
        fsm = SplitFSM()
        seen_phases = [item.get("phase") for item in trace]
        if SplitPhase.FAILED.value in seen_phases:
            self._error(CODE_SPLIT_VIOLATION,
                        "split seq %d FSM trace ends in FAILED" % event.seq,
                        event.seq, refs)
            return
        expected_order = [
            SplitPhase.READY.value,
            SplitPhase.CHECKING_FILL.value,
            SplitPhase.SPLIT_REQUIRED.value,
            SplitPhase.ALLOCATING_PAGE.value,
            SplitPhase.REDISTRIBUTING.value,
            SplitPhase.UPDATE_PARENT.value,
            SplitPhase.COMMITTED.value,
        ]
        positions = [expected_order.index(p) if p in expected_order else -1
                     for p in seen_phases]
        if any(pos < 0 for pos in positions) or positions != sorted(positions):
            self._error(CODE_SPLIT_VIOLATION,
                        "split seq %d FSM phase trace is out of order: %r"
                        % (event.seq, seen_phases), event.seq, refs)
        elif SplitPhase.COMMITTED.value not in seen_phases:
            self._error(CODE_SPLIT_VIOLATION,
                        "split seq %d FSM trace did not reach COMMITTED" % event.seq,
                        event.seq, refs)

    # -- tree structural audit ---------------------------------------------

    def _audit_trees(self) -> None:
        roots = find_roots(self.pages)
        visited_roots = set()
        for root_pid in roots:
            if root_pid in visited_roots:
                continue
            visited_roots.update(subtree_pids(self.pages, root_pid))
            root = self.pages[root_pid]
            self._audit_tree(root_pid)
            leaf_pids = [
                pid for pid in subtree_pids(self.pages, root_pid)
                if self.pages[pid].kind == PageKind.LEAF.value
            ]
            entry_count = sum(len(self.pages[pid].entries) for pid in leaf_pids)
            self.tree_info.append({
                "root": root_pid,
                "epoch": root.epoch,
                "height": tree_height(self.pages, root_pid),
                "leaf_pages": len(leaf_pids),
                "entries": entry_count,
            })

    def _audit_tree(self, root_pid: str) -> None:
        stack = [root_pid]
        seen = set()
        while stack:
            pid = stack.pop()
            if pid in seen:
                continue
            seen.add(pid)
            page = self.pages.get(pid)
            if page is None:
                self._error(CODE_MISSING_PAGE,
                            "tree root %s references missing page %s" % (root_pid, pid))
                continue

            if page.kind == PageKind.LEAF.value:
                keys = [e.key for e in page.entries]
                if keys != sorted(keys):
                    self._error(CODE_TREE_PARTITION,
                                "leaf %s entries are not sorted by key" % pid,
                                refs={"page": pid})
                for entry in page.entries:
                    if not (self.scenario.key_min <= entry.key <= self.scenario.key_max):
                        self._error(CODE_KEY_OUT_OF_RANGE,
                                    "key %d on leaf %s outside key range [%d,%d]"
                                    % (entry.key, pid, self.scenario.key_min,
                                       self.scenario.key_max),
                                    seq=entry.seq, refs={"page": pid, "key": entry.key})
                trigger = SplitStateMachine(
                    fillfactor=self.scenario.fillfactor,
                    capacity=self.scenario.capacity,
                ).split_trigger(page)
                if len(page.entries) >= trigger:
                    self._info(CODE_PAGE_NEAR_SPLIT,
                               "leaf %s occupancy %d reaches split trigger %d "
                               "(fillfactor=%s, capacity=%d)"
                               % (pid, len(page.entries), trigger,
                                  page.effective_fillfactor(self.scenario.fillfactor),
                                  page.capacity),
                               refs={"page": pid, "occupancy": len(page.entries),
                                     "trigger": trigger})
                continue

            # Internal page checks.
            if len(page.separators) + 1 != len(page.children):
                self._error(CODE_INVALID_SEPARATORS,
                            "internal page %s has %d separators and %d children"
                            % (pid, len(page.separators), len(page.children)),
                            refs={"page": pid})
                continue
            if page.separators != sorted(page.separators) or \
                    len(set(page.separators)) != len(page.separators):
                self._error(CODE_INVALID_SEPARATORS,
                            "internal page %s separators are not strictly sorted: %r"
                            % (pid, page.separators), refs={"page": pid})

            for index, child_pid in enumerate(page.children):
                child = self.pages.get(child_pid)
                if child is None:
                    self._error(CODE_MISSING_PAGE,
                                "internal page %s references missing child %s"
                                % (pid, child_pid), refs={"page": pid, "child": child_pid})
                    continue
                if child.parent != pid:
                    self._error(CODE_BROKEN_PARENT,
                                "child %s parent pointer is %r but parent %s expects it"
                                % (child_pid, child.parent, pid),
                                refs={"child": child_pid, "parent": pid,
                                      "actual_parent": child.parent})
                # Range partition check over the whole child subtree.
                try:
                    leaf_rows = collect_leaf_keys(self.pages, child_pid)
                except TreeError as exc:
                    self._error(CODE_TREE_PARTITION, str(exc), refs={"page": pid})
                    continue
                bad = [
                    (leaf_pid, key, tid)
                    for leaf_pid, key, tid in leaf_rows
                    if not key_in_child_range(self.pages, page, index, key)
                ]
                if bad:
                    sample = bad[:5]
                    self._error(
                        CODE_TREE_PARTITION,
                        "child %s of %s violates separator range at %d key(s); "
                        "sample %r" % (child_pid, pid, len(bad), sample),
                        refs={"page": pid, "child": child_pid,
                              "violations": [
                                  {"leaf": lp, "key": k, "tid": t} for lp, k, t in sample
                              ],
                              "violation_count": len(bad)},
                    )
                stack.append(child_pid)

    # -- inventory + effective TID paths -----------------------------------

    def _build_inventory_and_paths(self) -> None:
        roots = find_roots(self.pages)
        tid_records: Dict[str, List[PathRecord]] = defaultdict(list)

        for root_pid in roots:
            root_page = self.pages[root_pid]
            inventory: List[Tuple[List[str], PageSpec, Any]] = []
            self._collect_entries(root_pid, [], inventory)

            key_groups: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
            tid_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
            for chain, leaf, entry in inventory:
                key_groups[entry.key].append({
                    "pid": leaf.pid, "tid": entry.tid, "seq": entry.seq,
                    "chain": list(chain),
                })
                tid_groups[entry.tid].append({
                    "pid": leaf.pid, "key": entry.key, "seq": entry.seq,
                    "chain": list(chain),
                })

                chain_reasons: List[str] = []
                for pid_in_chain in chain:
                    chain_page = self.pages.get(pid_in_chain)
                    if chain_page is not None and chain_page.reclaimed_seq is not None:
                        chain_reasons.append(
                            "page %s reclaimed at seq %s"
                            % (pid_in_chain, chain_page.reclaimed_seq)
                        )
                resolved_chain, resolved_leaf, route_errors = resolve_chain(
                    self.pages, root_pid, entry.key
                )
                if route_errors:
                    chain_reasons.extend(route_errors)
                if resolved_leaf is not None and resolved_leaf.pid != leaf.pid:
                    chain_reasons.append(
                        "routing key %d from root %s reaches %s but entry lives on %s"
                        % (entry.key, root_pid, resolved_leaf.pid, leaf.pid)
                    )
                record = PathRecord(
                    tid=entry.tid,
                    key=entry.key,
                    epoch=root_page.epoch,
                    root=root_pid,
                    chain=list(chain),
                    leaf=leaf.pid,
                    valid=not chain_reasons,
                    reasons=chain_reasons,
                    seq=entry.seq,
                )
                tid_records[entry.tid].append(record)

            # Duplicate-key anomalies scoped to one generation/root.
            if self.scenario.unique:
                for key, occurrences in sorted(key_groups.items()):
                    tids = {occ["tid"] for occ in occurrences}
                    if len(tids) > 1:
                        self.duplicate_keys.append({
                            "kind": "unique_key_duplicate",
                            "scope_root": root_pid,
                            "epoch": root_page.epoch,
                            "key": key,
                            "violates_unique": True,
                            "entries": occurrences,
                        })
                        self._error(
                            CODE_DUPLICATE_KEY,
                            "unique index %s epoch %s has key %d with %d distinct TIDs: %s"
                            % (root_pid, root_page.epoch, key, len(tids),
                               sorted(tids)),
                            refs={"root": root_pid, "epoch": root_page.epoch,
                                  "key": key, "tids": sorted(tids)},
                        )

            for tid, occurrences in sorted(tid_groups.items()):
                if len(occurrences) > 1:
                    keys = sorted({occ["key"] for occ in occurrences})
                    self.duplicate_keys.append({
                        "kind": "duplicate_tid_path",
                        "scope_root": root_pid,
                        "epoch": root_page.epoch,
                        "key": keys if len(keys) > 1 else keys[0],
                        "tid": tid,
                        "violates_unique": False,
                        "entries": occurrences,
                    })
                    self._error(
                        CODE_DUPLICATE_TID_PATH,
                        "TID %s is reachable via %d paths in generation %s (%s)"
                        % (tid, len(occurrences), root_page.epoch, root_pid),
                        refs={"tid": tid, "root": root_pid,
                              "pids": [occ["pid"] for occ in occurrences]},
                    )

        for tid in sorted(tid_records):
            self.effective_paths[tid] = [r.to_dict() for r in tid_records[tid]]

    def _collect_entries(self, pid: str, chain: List[str],
                         out: List[Tuple[List[str], PageSpec, Any]]) -> None:
        page = self.pages.get(pid)
        if page is None:
            return
        next_chain = chain + [pid]
        if page.kind == PageKind.LEAF.value:
            for entry in page.entries:
                out.append((next_chain, page, entry))
            return
        for child in page.children:
            self._collect_entries(child, next_chain, out)

    # -- query snapshot / path evaluation ----------------------------------

    def _expected_view(self, query: QueryPath) -> Tuple[Optional[str], str, Optional[RebuildSpec]]:
        snap = query.snapshot_seq
        post = [rb for rb in self.scenario.rebuilds
                if rb.switch_seq is not None and rb.switch_seq <= snap]
        if post:
            rb = max(post, key=lambda r: r.switch_seq)
            return rb.new_root, rb.id, rb
        upcoming = [rb for rb in self.scenario.rebuilds
                    if rb.switch_seq is not None and rb.switch_seq > snap]
        if upcoming:
            rb = min(upcoming, key=lambda r: r.switch_seq)
            return rb.old_root, "old", rb
        roots = find_roots(self.pages)
        old_roots = [r for r in roots if is_old_epoch(self.pages[r].epoch)]
        root = old_roots[0] if old_roots else (roots[0] if roots else None)
        return root, "old", None

    def _evaluate_queries(self) -> None:
        for query in self.scenario.queries:
            issues: List[Dict[str, Any]] = []
            begin = query.begin_seq
            finish = query.finish_seq

            def add_issue(code: str, message: str, refs: Optional[Dict[str, Any]] = None) -> None:
                issues.append({"code": code, "message": message, "refs": refs or {}})
                self._error(code, "query %s: %s" % (query.id, message),
                            seq=query.snapshot_seq, refs=dict(
                                {"query": query.id}, **(refs or {})))

            expected_root, expected_epoch, rb = self._expected_view(query)

            # 1) page existence / birth / reclamation along recorded path.
            for pid in query.path:
                page = self.pages.get(pid)
                if page is None:
                    add_issue(CODE_PATH_UNKNOWN_PAGE,
                              "path references unknown page %s" % pid,
                              {"page": pid})
                    continue
                if page.born_seq > begin:
                    add_issue(CODE_PATH_NOT_BORN,
                              "page %s born at seq %d after query %s start seq %d"
                              % (pid, page.born_seq, query.id, begin),
                              {"page": pid, "born_seq": page.born_seq, "begin": begin})
                if page.reclaimed_seq is not None and page.reclaimed_seq <= finish:
                    timing = ("before query start" if page.reclaimed_seq < begin
                              else "during query execution")
                    add_issue(
                        CODE_PATH_PAGE_RECLAIMED,
                        "page %s was reclaimed at seq %d (%s); query %s runs "
                        "interval [%d,%d]"
                        % (pid, page.reclaimed_seq, timing, query.id, begin, finish),
                        {"page": pid, "reclaimed_seq": page.reclaimed_seq,
                         "begin": begin, "finish": finish, "timing": timing},
                    )

            # 2) routing correctness of the recorded chain for target key.
            matched_tids: List[str] = []
            for index, pid in enumerate(query.path):
                page = self.pages.get(pid)
                if page is None:
                    continue
                if page.kind == PageKind.INTERNAL.value and index + 1 < len(query.path):
                    recorded_next = query.path[index + 1]
                    if recorded_next not in page.children:
                        add_issue(CODE_BROKEN_PARENT,
                                  "page %s does not list %s as child" % (pid, recorded_next),
                                  {"page": pid, "child": recorded_next})
                    try:
                        routed = select_child(page, query.target_key)
                    except TreeError as exc:
                        add_issue(CODE_INVALID_SEPARATORS, str(exc), {"page": pid})
                        routed = None
                    if routed is not None and routed != recorded_next:
                        add_issue(CODE_PATH_WRONG_CHILD,
                                  "key %d routes from %s to %s but recorded path "
                                  "uses %s" % (query.target_key, pid, routed, recorded_next),
                                  {"page": pid, "key": query.target_key,
                                   "expected_child": routed,
                                   "recorded_child": recorded_next})
                if page.kind == PageKind.LEAF.value and index == len(query.path) - 1:
                    hits = [e for e in page.entries if e.key == query.target_key]
                    matched_tids = [e.tid for e in hits]
                    if not hits:
                        add_issue(CODE_PATH_KEY_ABSENT,
                                  "target key %d is absent from recorded leaf %s"
                                  % (query.target_key, pid),
                                  {"leaf": pid, "key": query.target_key})
                    if query.expected_tid is not None and query.expected_tid not in matched_tids:
                        add_issue(CODE_EXPECTED_TID_MISSING,
                                  "expected TID %s not found for key %d on leaf %s "
                                  "(found %r)" % (query.expected_tid, query.target_key,
                                                  pid, matched_tids),
                                  {"leaf": pid, "key": query.target_key,
                                   "expected_tid": query.expected_tid,
                                   "matched_tids": matched_tids})

            # 3) generation/snapshot agreement (the rebuild contention core).
            if query.path:
                root_page = self.pages.get(query.path[0])
                recorded_epoch = root_page.epoch if root_page is not None else None
                expected_old = is_old_epoch(expected_epoch)
                recorded_old = is_old_epoch(recorded_epoch)
                if recorded_epoch is not None and expected_old != recorded_old:
                    if expected_old and not recorded_old:
                        add_issue(CODE_NEW_GENERATION_EARLY,
                                  "query %s snapshot seq %d predates rebuild switch "
                                  "(seq %s) but path starts in new generation %s (%s)"
                                  % (query.id, query.snapshot_seq,
                                     rb.switch_seq if rb else None,
                                     recorded_epoch, query.path[0]),
                                  {"query": query.id, "snapshot_seq": query.snapshot_seq,
                                   "switch_seq": rb.switch_seq if rb else None,
                                   "recorded_epoch": recorded_epoch})
                    else:
                        add_issue(CODE_STALE_GENERATION,
                                  "query %s snapshot seq %d is after rebuild switch "
                                  "(seq %s) but still references old parent path %s"
                                  % (query.id, query.snapshot_seq,
                                     rb.switch_seq if rb else None, query.path),
                                  {"query": query.id, "snapshot_seq": query.snapshot_seq,
                                   "switch_seq": rb.switch_seq if rb else None,
                                   "path": list(query.path)})

            # 4) compare against the canonical chain for the snapshot view.
            expected_chain: List[str] = []
            if expected_root is not None:
                expected_chain, resolved_leaf, route_errors = resolve_chain(
                    self.pages, expected_root, query.target_key
                )
                for route_error in route_errors:
                    add_issue(CODE_PATH_MISMATCH,
                              "cannot resolve expected path for key %d from %s: %s"
                              % (query.target_key, expected_root, route_error),
                              {"expected_root": expected_root})
                if expected_chain != list(query.path) and query.path:
                    add_issue(CODE_PATH_MISMATCH,
                              "recorded path %s does not match effective path %s for "
                              "key %d under snapshot view %s"
                              % (query.path, expected_chain, query.target_key,
                                 expected_epoch),
                              {"recorded_path": list(query.path),
                               "expected_path": expected_chain,
                               "expected_epoch": expected_epoch})

            result = {
                "query_id": query.id,
                "target_key": query.target_key,
                "snapshot_seq": query.snapshot_seq,
                "interval": [begin, finish],
                "expected_epoch": expected_epoch,
                "expected_root": expected_root,
                "recorded_path": list(query.path),
                "expected_path": expected_chain,
                "matched_tids": matched_tids,
                "valid": not issues,
                "issue_codes": [issue["code"] for issue in issues],
            }
            self.query_paths.append(result)
            if issues:
                self.erroneous_paths.append({
                    "query_id": query.id,
                    "target_key": query.target_key,
                    "snapshot_seq": query.snapshot_seq,
                    "interval": [begin, finish],
                    "path": list(query.path),
                    "expected_path": expected_chain,
                    "issues": issues,
                    "issue_codes": sorted({issue["code"] for issue in issues}),
                })

    # -- rebuild specific checks -------------------------------------------

    def _audit_rebuilds(self) -> None:
        for rb in self.scenario.rebuilds:
            refs = {"rebuild": rb.id}
            old_root = self.pages.get(rb.old_root)
            new_root = self.pages.get(rb.new_root)
            if old_root is None:
                self._error(CODE_REBUILD_MAP_UNKNOWN,
                            "rebuild %s old_root %s is missing" % (rb.id, rb.old_root),
                            rb.switch_seq, dict(refs, root=rb.old_root))
            if new_root is None:
                self._error(CODE_REBUILD_MAP_UNKNOWN,
                            "rebuild %s new_root %s is missing" % (rb.id, rb.new_root),
                            rb.switch_seq, dict(refs, root=rb.new_root))

            old_pids = set(subtree_pids(self.pages, rb.old_root)) if old_root else set()
            new_pids = set(subtree_pids(self.pages, rb.new_root)) if new_root else set()

            for old_pid, new_pid in rb.page_map.items():
                if old_pid not in self.pages:
                    self._error(CODE_REBUILD_MAP_UNKNOWN,
                                "rebuild %s maps unknown old page %s" % (rb.id, old_pid),
                                rb.switch_seq, dict(refs, old_page=old_pid, new_page=new_pid))
                if new_pid not in self.pages:
                    self._error(CODE_REBUILD_MAP_UNKNOWN,
                                "rebuild %s maps %s -> unknown new page %s"
                                % (rb.id, old_pid, new_pid),
                                rb.switch_seq, dict(refs, old_page=old_pid, new_page=new_pid))
                elif new_pids and new_pid not in new_pids:
                    self._warning(
                        "REBUILD_MAP_TARGET_UNREACHABLE",
                        "rebuild %s maps %s to %s, which is not reachable from new_root %s"
                        % (rb.id, old_pid, new_pid, rb.new_root),
                        rb.switch_seq, dict(refs, old_page=old_pid, new_page=new_pid),
                    )

            targets = list(rb.page_map.values())
            duplicates = sorted({t for t in targets if targets.count(t) > 1})
            if duplicates:
                self._error(CODE_REBUILD_MAP_DUPLICATE_TARGET,
                            "rebuild %s page map reuses new pages for multiple old "
                            "pages: %r" % (rb.id, duplicates),
                            rb.switch_seq, dict(refs, duplicate_targets=duplicates))

            missing_map = sorted(pid for pid in old_pids if pid not in rb.page_map)
            if missing_map:
                self._error(CODE_REBUILD_MAP_INCOMPLETE,
                            "rebuild %s page map is missing %d old page(s): %r"
                            % (rb.id, len(missing_map), missing_map),
                            rb.switch_seq, dict(refs, missing=missing_map))

            # Concurrent inserts in the build window must be captured.
            new_entry_set = set()
            for pid in (new_pids or set(self.pages)):
                page = self.pages.get(pid)
                if page is None:
                    continue
                if page.epoch == rb.id or pid in new_pids:
                    for entry in page.entries:
                        new_entry_set.add((entry.key, entry.tid))
            for event in self.scenario.inserts:
                if rb.start_seq < event.seq <= rb.switch_seq:
                    if (event.key, event.tid) not in new_entry_set:
                        self._error(
                            CODE_MISSED_INSERT,
                            "rebuild %s missed concurrent insert seq=%d key=%d tid=%s "
                            "in window (%d, %d]; new generation has no such entry"
                            % (rb.id, event.seq, event.key, event.tid,
                               rb.start_seq, rb.switch_seq),
                            event.seq,
                            dict(refs, insert_seq=event.seq, key=event.key,
                                 tid=event.tid, start_seq=rb.start_seq,
                                 switch_seq=rb.switch_seq),
                        )
                if event.seq > rb.switch_seq and event.target_page in old_pids:
                    self._warning(
                        CODE_INSERT_AFTER_SWITCH,
                        "insert seq %d (key=%d tid=%s) is routed to old page %s after "
                        "rebuild %s switch at seq %d"
                        % (event.seq, event.key, event.tid, event.target_page,
                           rb.id, rb.switch_seq),
                        event.seq,
                        dict(refs, insert_seq=event.seq, target_page=event.target_page),
                    )

            # Reclaim ordering vs switch and old-snapshot queries.
            old_generation_pids = old_pids | set(rb.page_map.keys())
            for seq, pids, source in self.reclaim_records:
                covered = [pid for pid in pids if pid in old_generation_pids]
                if not covered:
                    continue
                if seq <= rb.switch_seq:
                    self._error(
                        CODE_RECLAIM_BEFORE_SWITCH,
                        "old pages %r of rebuild %s are reclaimed at seq %d before "
                        "switch seq %d (source %s)"
                        % (covered, rb.id, seq, rb.switch_seq, source),
                        seq, dict(refs, reclaim_seq=seq, covered=covered, source=source),
                    )
                for query in self.scenario.queries:
                    if query.snapshot_seq >= rb.switch_seq:
                        continue
                    if query.finish_seq >= seq:
                        self._error(
                            CODE_RECLAIM_TOO_EARLY,
                            "rebuild %s reclaims old pages %r at seq %d while old-snapshot "
                            "query %s (snapshot %d, finish %d) is still using them; "
                            "safe reclaim seq >= %d"
                            % (rb.id, covered, seq, query.id, query.snapshot_seq,
                               query.finish_seq, query.finish_seq + 1),
                            seq,
                            dict(refs, reclaim_seq=seq, query=query.id,
                                 query_finish=query.finish_seq,
                                 safe_reclaim_seq=query.finish_seq + 1),
                        )

    # -- stats --------------------------------------------------------------

    def _build_stats(self) -> Dict[str, Any]:
        severity_counts = {"error": 0, "warning": 0, "info": 0}
        for finding in self.findings:
            severity_counts[finding.severity] = severity_counts.get(finding.severity, 0) + 1
        tid_count = len(self.effective_paths)
        path_count = sum(len(paths) for paths in self.effective_paths.values())
        return {
            "pages": len(self.pages),
            "leaf_pages": sum(1 for p in self.pages.values() if p.kind == PageKind.LEAF.value),
            "internal_pages": sum(1 for p in self.pages.values() if p.kind == PageKind.INTERNAL.value),
            "index_entries": sum(len(p.entries) for p in self.pages.values()),
            "insert_events": len(self.scenario.inserts),
            "split_events": len(self.scenario.splits),
            "rebuilds": len(self.scenario.rebuilds),
            "queries": len(self.scenario.queries),
            "tids": tid_count,
            "effective_paths": path_count,
            "erroneous_path_count": len(self.erroneous_paths),
            "duplicate_group_count": len(self.duplicate_keys),
            "findings": severity_counts,
        }


class AuditEngine(RebuildValidator):
    """Alias with the task-facing name."""


def audit_scenario(scenario: Scenario) -> AuditReport:
    return RebuildValidator(scenario).run()
