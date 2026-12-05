"""Simulated B-tree index page split state machine and rebuild validator.

All index pages in this package are *simulated* in-memory models; no real
database or storage engine is involved.

Public API:
    Scenario, PageSpec, ...          input models
    SplitStateMachine                page-split state machine (executor)
    RebuildValidator / AuditEngine  timeline replay + validation
    build_recovery_plan, apply_recovery
"""

from .models import (
    Finding,
    PathRecord,
    RecoveryStep,
    Scenario,
    PageSpec,
    IndexEntry,
    InsertEvent,
    SplitEvent,
    RebuildSpec,
    ReclaimEvent,
    QueryPath,
    AuditReport,
)
from .split_fsm import SplitStateMachine, SplitFSM, SplitViolation
from .audit import RebuildValidator, AuditEngine, audit_scenario
from .recovery import build_recovery_plan, apply_recovery

__version__ = "1.0.0"

__all__ = [
    "Scenario",
    "PageSpec",
    "IndexEntry",
    "InsertEvent",
    "SplitEvent",
    "RebuildSpec",
    "ReclaimEvent",
    "QueryPath",
    "Finding",
    "PathRecord",
    "RecoveryStep",
    "AuditReport",
    "SplitStateMachine",
    "SplitFSM",
    "SplitViolation",
    "RebuildValidator",
    "AuditEngine",
    "audit_scenario",
    "build_recovery_plan",
    "apply_recovery",
]
