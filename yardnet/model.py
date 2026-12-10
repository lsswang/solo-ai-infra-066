"""Shared data types for the yard routing engine and dispatch desk."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple

# Leg status codes — kept identical to native/yard_core.h.
STATUS_OK = 0
STATUS_NO_ROUTE = 1
STATUS_BAD_ARG = 2
STATUS_OVERFLOW = 3
STATUS_NO_BACKUP = 4


@dataclass(frozen=True)
class Leg:
    """One primary or backup route result.

    ``nodes``/``edges`` are present only when full reconstruction was asked
    for (the zero-deviation verification path); the hot batch API returns
    cost/first-edge/length scalars only.
    """

    cost: int
    status: int
    first_edge: int = -1
    nnodes: int = 0
    nodes: Optional[Tuple[int, ...]] = None
    edges: Optional[Tuple[int, ...]] = None

    @property
    def ok(self) -> bool:
        return self.status == STATUS_OK

    @property
    def reachable(self) -> bool:
        return self.status == STATUS_OK


@dataclass
class PairResult:
    """Primary route plus the backup avoiding the primary's first edge."""

    src: int
    dst: int
    primary: Leg
    backup: Leg
    gen: int = -1
    train_id: str = ""

    @property
    def primary_reachable(self) -> bool:
        return self.primary.ok

    @property
    def backup_compliant(self) -> bool:
        """A legal detour exists that forbids the primary first edge."""
        return self.backup.ok


@dataclass(frozen=True)
class RoundPlan:
    """One batch block/release round, applied onto a fresh state in order."""

    index: int
    block: Tuple[int, ...]
    unblock: Tuple[int, ...]
    note: str = ""


@dataclass
class Decision:
    """One dispatch-desk verdict (append-only decision log entry)."""

    train_id: str
    verdict: str  # DISPATCH_PRIMARY / DISPATCH_BACKUP / REJECT_NO_ROUTE /
    # HOLD_STALE_GRAPH / HOLD_QUOTA
    order_id: Optional[str]
    reason: str
    gen: int
    route_kind: Optional[str] = None  # PRIMARY / BACKUP
    cost: Optional[int] = None
    first_edge: Optional[int] = None
    loco_yard: Optional[int] = None
    loco_id: Optional[str] = None
    seq: int = 0
    detail: dict = field(default_factory=dict)


# Verdict vocabulary (single precise outcome per delegation).
V_DISPATCH_PRIMARY = "DISPATCH_PRIMARY"
V_DISPATCH_BACKUP = "DISPATCH_BACKUP"
V_REJECT_NO_ROUTE = "REJECT_NO_ROUTE"
V_HOLD_STALE = "HOLD_STALE_GRAPH"
V_HOLD_QUOTA = "HOLD_QUOTA"
