"""
Upper-layer locomotive shunting dispatch desk (机车调车签发台).

Reads the routing engine's primary/backup costs, first bottleneck edge and
network generation, then checks:
  1. network generation freshness (旧图未更新 -> hold);
  2. reachability (断路/无路 -> reject no-route, immediately);
  3. the throat switch construction closure table (咽喉施工封锁): if the
     primary's first bottleneck edge is under construction, sign the backup;
  4. per-yard locomotive traction quota (配额耗尽 -> suspend/wait).

Every verdict is appended to a decision log; only issued orders enter the
permanent, append-only, hash-chained archive.  Archived orders are frozen
dataclasses and the archive exposes no mutation API.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .model import (Decision, PairResult, V_DISPATCH_BACKUP, V_DISPATCH_PRIMARY,
                    V_HOLD_QUOTA, V_HOLD_STALE, V_REJECT_NO_ROUTE)


class ArchiveImmutableError(RuntimeError):
    """Raised on any attempt to modify/delete an archived shunting order."""


@dataclass(frozen=True)
class ShuntingOrder:
    """A permanently archived shunting order (immutable value object)."""

    order_id: str
    seq: int
    train_id: str
    route_kind: str                 # PRIMARY / BACKUP
    src: int
    dst: int
    cost: int
    first_edge: int
    network_gen: int
    throat_edge: Optional[int]
    throat_active: bool
    loco_yard: int
    loco_id: str
    quota_used_after: int
    reason: str
    prev_hash: str
    payload_hash: str


class OrderArchive:
    """Append-only, hash-chained shunting-order ledger."""

    def __init__(self) -> None:
        self._orders: List[ShuntingOrder] = []
        self._hash_chain: List[str] = []

    @property
    def orders(self) -> Tuple[ShuntingOrder, ...]:
        return tuple(self._orders)  # read-only snapshot

    def __len__(self) -> int:
        return len(self._orders)

    def get(self, order_id: str) -> ShuntingOrder:
        for o in self._orders:
            if o.order_id == order_id:
                return o
        raise KeyError(order_id)

    def _append(self, order: ShuntingOrder) -> None:
        # The desk constructs the hash; the archive only accepts appends and
        # never exposes mutators.  Guard against duplicate ids.
        if any(o.order_id == order.order_id for o in self._orders):
            raise ArchiveImmutableError(f"duplicate order id {order.order_id}")
        self._orders.append(order)
        self._hash_chain.append(order.payload_hash)

    # Explicitly block mutation protocol.
    def __setitem__(self, key, value) -> None:
        raise ArchiveImmutableError("shunting orders are permanently archived")

    def __delitem__(self, key) -> None:
        raise ArchiveImmutableError("shunting orders cannot be deleted")

    def clear(self) -> None:
        raise ArchiveImmutableError("archive cannot be cleared")

    def verify_integrity(self) -> bool:
        """Recompute every payload hash and the chain linkage."""
        prev = "0" * 64
        for o in self._orders:
            if o.prev_hash != prev:
                return False
            expect = self._hash_payload(o)
            if expect != o.payload_hash:
                return False
            prev = o.payload_hash
        return True

    @staticmethod
    def _hash_payload(o: ShuntingOrder) -> str:
        body = {k: v for k, v in o.__dict__.items() if k != "payload_hash"}
        blob = json.dumps(body, sort_keys=True, ensure_ascii=False,
                          separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class ThroatClosureTable:
    """Throat switch construction closure table (咽喉道岔施工封锁表).

    Edge ids are canonical network edge ids; entries can be enabled/disabled
    independently of the engine's dynamic blockage rounds.
    """

    def __init__(self) -> None:
        self._active: Dict[int, str] = {}
        self._known: Dict[int, str] = {}

    def register(self, edge_id: int, name: str = "") -> None:
        self._known[int(edge_id)] = name or f"THROAT-E{edge_id}"

    def enable(self, edge_id: int, name: Optional[str] = None) -> None:
        e = int(edge_id)
        self._known.setdefault(e, name or f"THROAT-E{e}")
        self._active[e] = self._known[e]

    def disable(self, edge_id: int) -> None:
        self._active.pop(int(edge_id), None)

    def is_closed(self, edge_id: int) -> bool:
        return int(edge_id) in self._active

    def active_edges(self) -> Tuple[int, ...]:
        return tuple(sorted(self._active))

    def snapshot(self) -> Tuple[Tuple[int, str], ...]:
        return tuple(sorted(self._active.items()))


class QuotaLedger:
    """Per-yard locomotive traction quota (机车牵引配额)."""

    def __init__(self, capacities: Sequence[int], yard_names: Sequence[str] = ()):
        self.capacity: Dict[int, int] = {i: int(c) for i, c in enumerate(capacities)}
        self.used: Dict[int, int] = {i: 0 for i in self.capacity}
        self._loco_pool: Dict[int, List[str]] = {}
        for y, cap in self.capacity.items():
            yn = yard_names[y] if y < len(yard_names) else f"Y{y}"
            self._loco_pool[y] = [f"LOCO-{yn}-{k + 1:03d}" for k in range(cap)]

    def spare(self, yard: int) -> int:
        return self.capacity.get(int(yard), 0) - self.used.get(int(yard), 0)

    def acquire(self, yard: int) -> Optional[str]:
        y = int(yard)
        if self.spare(y) <= 0:
            return None
        loco = self._loco_pool[y][self.used[y]]
        self.used[y] += 1
        return loco

    def snapshot(self) -> Dict[int, Dict[str, int]]:
        return {y: {"capacity": self.capacity[y], "used": self.used[y],
                    "spare": self.spare(y)} for y in self.capacity}


@dataclass
class TrainDelegation:
    train_id: str
    result: PairResult
    current_gen: int
    origin_yard: Optional[int] = None  # None -> derive from home_yard[src]
    note: str = ""


class DispatchDesk:
    """Signs shunting orders from engine PairResults + tables + quotas."""

    def __init__(self, home_yard: np.ndarray | Sequence[int],
                 quota_capacities: Sequence[int],
                 yard_names: Sequence[str] = (),
                 throat: Optional[ThroatClosureTable] = None):
        self.home_yard = np.asarray(home_yard, dtype=np.int32)
        self.quota = QuotaLedger(quota_capacities, yard_names)
        self.throat = throat or ThroatClosureTable()
        self.archive = OrderArchive()
        self.decisions: List[Decision] = []
        self._decision_seq = 0
        self._order_seq = 0

    def origin_yard_of(self, result: PairResult) -> int:
        return int(self.home_yard[int(result.src)])

    # -- main entry ---------------------------------------------------------
    def decide(self, delegation: TrainDelegation) -> Decision:
        r = delegation.result
        train_id = delegation.train_id
        self._decision_seq += 1
        seq = self._decision_seq
        gen = int(r.gen)
        current = int(delegation.current_gen)
        origin_yard = (delegation.origin_yard
                       if delegation.origin_yard is not None
                       else self.origin_yard_of(r))

        # 1) Stale graph generation: the routing output predates the current
        #    network generation (blockage refresh happened after the solve).
        if gen != current:
            d = Decision(
                train_id=train_id, verdict=V_HOLD_STALE, order_id=None,
                reason=f"routing result gen={gen} but network gen={current}; "
                       f"recompute before signing",
                gen=current, seq=seq,
                detail={"result_gen": gen, "current_gen": current})
            self.decisions.append(d)
            return d

        # 2) No primary route -> immediate reject no-route.
        if not r.primary.ok:
            d = Decision(
                train_id=train_id, verdict=V_REJECT_NO_ROUTE, order_id=None,
                reason="closure leaves no reachable primary route",
                gen=gen, cost=None, first_edge=-1, seq=seq,
                detail={"primary_status": r.primary.status})
            self.decisions.append(d)
            return d

        # 3) Resolve which route complies with the throat construction table.
        throat_edge = r.primary.first_edge
        throat_active = self.throat.is_closed(throat_edge) if throat_edge >= 0 else False
        if throat_active:
            if not r.backup.ok:
                d = Decision(
                    train_id=train_id, verdict=V_REJECT_NO_ROUTE, order_id=None,
                    reason=f"primary first bottleneck edge E{throat_edge} is under "
                           f"throat construction and no compliant backup exists",
                    gen=gen, route_kind=None, cost=r.primary.cost,
                    first_edge=throat_edge, seq=seq,
                    detail={"throat_edge": throat_edge,
                            "backup_status": r.backup.status})
                self.decisions.append(d)
                return d
            route_kind, leg = "BACKUP", r.backup
            reason = (f"throat construction closure on first bottleneck "
                      f"E{throat_edge}; reassign to compliant backup")
        else:
            route_kind, leg = "PRIMARY", r.primary
            reason = "primary route valid and throat table clear"

        # 4) Locomotive traction quota at the origin marshalling yard.
        loco_id = self.quota.acquire(origin_yard)
        if loco_id is None:
            snap = self.quota.snapshot()[origin_yard]
            d = Decision(
                train_id=train_id, verdict=V_HOLD_QUOTA, order_id=None,
                reason=f"yard {origin_yard} locomotive quota exhausted "
                       f"({snap['used']}/{snap['capacity']}); train waits",
                gen=gen, route_kind=route_kind, cost=leg.cost,
                first_edge=leg.first_edge, loco_yard=origin_yard, seq=seq,
                detail={"quota": snap, "throat_active": throat_active,
                        "throat_edge": throat_edge})
            self.decisions.append(d)
            return d

        # 5) Sign and permanently archive the shunting order.
        self._order_seq += 1
        order_id = f"ORD-{self._order_seq:05d}"
        prev_hash = self.archive._hash_chain[-1] if self.archive._hash_chain else "0" * 64
        provisional = ShuntingOrder(
            order_id=order_id, seq=self._order_seq, train_id=train_id,
            route_kind=route_kind, src=int(r.src), dst=int(r.dst),
            cost=int(leg.cost), first_edge=int(leg.first_edge),
            network_gen=gen, throat_edge=throat_edge if throat_edge >= 0 else None,
            throat_active=throat_active, loco_yard=origin_yard,
            loco_id=loco_id, quota_used_after=self.quota.used[origin_yard],
            reason=reason, prev_hash=prev_hash, payload_hash="")
        payload_hash = OrderArchive._hash_payload(provisional)
        order = ShuntingOrder(
            **{**provisional.__dict__, "payload_hash": payload_hash})
        self.archive._append(order)

        d = Decision(
            train_id=train_id,
            verdict=(V_DISPATCH_BACKUP if route_kind == "BACKUP"
                     else V_DISPATCH_PRIMARY),
            order_id=order_id, reason=reason, gen=gen,
            route_kind=route_kind, cost=int(leg.cost),
            first_edge=int(leg.first_edge), loco_yard=origin_yard,
            loco_id=loco_id, seq=seq,
            detail={"order_seq": self._order_seq,
                    "throat_active": throat_active,
                    "quota_after": self.quota.snapshot()[origin_yard]})
        self.decisions.append(d)
        return d

    def decide_batch(self, delegations: Sequence[TrainDelegation]) -> List[Decision]:
        return [self.decide(d) for d in delegations]
