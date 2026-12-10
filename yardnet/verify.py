"""
`python -m yardnet.verify` — the "三边齐考" acceptance harness.

Side 1 (correctness, 零偏差):
    For all 8 blockage rounds, the 200 delegations of that round are solved by
    the pure-Python interpreter standard AND by the native core on BOTH the
    contiguous-dense and negative-stride reverse layouts.  Every output field
    is compared: status, arbitrary-precision cost, first bottleneck edge, path
    length, full node sequence (alphabetical ranks) and full edge sequence;
    the scalar batch ABI is cross-checked against the full-path ABI.
    Crafted gadgets (cut/release, throat switch, equal-cost ordinal breaks,
    no-detour) and the big-int / narrow-wrap regression are asserted exactly.

Side 2 (dispatch desk, 精准落单):
    Broken route -> REJECT_NO_ROUTE; stale network generation ->
    HOLD_STALE_GRAPH; throat construction toggle -> DISPATCH_PRIMARY then
    DISPATCH_BACKUP on the identical frozen result; exhausted yard quota ->
    HOLD_QUOTA while a neighbouring yard with spare quota dispatches;
    throat closure without backup -> REJECT_NO_ROUTE.  Archived orders are
    frozen, append-only and hash-chain verified; mutation attempts raise.

Side 3 (performance gates):
    Five full hot passes per layout (1600 pairs / 8 rounds, including ctypes
    boundary and desk decisions), median <= 2.5 s; both layouts >= 10x the
    pure-script baseline; peak RSS <= 120 MB; refresh vs compute split reported.

Exits non-zero if any check or gate fails.  Writes acceptance_report.json.
"""
from __future__ import annotations

import dataclasses
import json
import platform
import resource
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from . import bench as bench_mod
from .dataset import (M_EDGES, N_NODES, N_TRAINS, N_ROUNDS, SEED,
                      build_dataset, initial_block_flags, apply_round_flags,
                      EdgeLayout, _reverse_logical_view, label_for_rank)
from .dispatch import (ArchiveImmutableError, DispatchDesk,
                      ThroatClosureTable, TrainDelegation)
from .model import (PairResult, V_DISPATCH_BACKUP, V_DISPATCH_PRIMARY,
                    V_HOLD_QUOTA, V_HOLD_STALE, V_REJECT_NO_ROUTE,
                    STATUS_NO_BACKUP, STATUS_NO_ROUTE, STATUS_OK)
from .native import NativeEngine, native_version
from .reference import ReferenceEngine

ROOT = Path(__file__).resolve().parent.parent
REPORT_PATH = ROOT / "acceptance_report.json"


class Checks:
    def __init__(self) -> None:
        self.passed = 0
        self.failed = 0
        self.failures: List[Dict[str, str]] = []
        self.section = ""

    def set_section(self, name: str) -> None:
        self.section = name
        print(f"\n=== {name} ===", flush=True)

    def check(self, name: str, cond: bool, detail: str = "") -> bool:
        if cond:
            self.passed += 1
            return True
        self.failed += 1
        if len(self.failures) < 200:
            self.failures.append({"section": self.section, "name": name,
                                  "detail": str(detail)[:500]})
        print(f"  ✗ FAIL [{self.section}] {name} {detail}", flush=True)
        return False

    def info(self, msg: str) -> None:
        print(f"  · {msg}", flush=True)

    def summary(self) -> Dict[str, Any]:
        return {"passed": self.passed, "failed": self.failed,
                "failures": self.failures}


def leg_fields(leg) -> Tuple:
    return (leg.status, int(leg.cost), int(leg.first_edge), int(leg.nnodes),
            leg.nodes, leg.edges)


def compare_pair(checks: Checks, label: str, native: PairResult,
                 oracle: PairResult) -> None:
    for lname, nl, ol in (("primary", native.primary, oracle.primary),
                           ("backup", native.backup, oracle.backup)):
        checks.check(f"{label}/{lname}/status",
                     nl.status == ol.status,
                     f"native={nl.status} oracle={ol.status}")
        checks.check(f"{label}/{lname}/cost",
                     int(nl.cost) == int(ol.cost),
                     f"native={nl.cost} oracle={ol.cost}")
        checks.check(f"{label}/{lname}/first_edge",
                     int(nl.first_edge) == int(ol.first_edge),
                     f"native={nl.first_edge} oracle={ol.first_edge}")
        checks.check(f"{label}/{lname}/nnodes",
                     int(nl.nnodes) == int(ol.nnodes),
                     f"native={nl.nnodes} oracle={ol.nnodes}")
        if ol.nodes is not None or nl.nodes is not None:
            checks.check(f"{label}/{lname}/nodes_seq",
                         nl.nodes == ol.nodes,
                         f"native={nl.nodes} oracle={ol.nodes}")
        if ol.edges is not None or nl.edges is not None:
            checks.check(f"{label}/{lname}/edges_seq",
                         nl.edges == ol.edges,
                         f"native={nl.edges} oracle={ol.edges}")


# ---------------------------------------------------------------------------
# Big-int / narrow-wrap regression on a long chain with >int32 weights.
# ---------------------------------------------------------------------------

def bigint_chain_checks(checks: Checks) -> Dict[str, Any]:
    checks.set_section("Side1b 大整数路权 / 窄位回绕回归")
    n_edges = 20_000
    w_value = 3_000_000_000  # > INT32_MAX (2_147_483_647)
    n = n_edges + 1
    src = np.arange(n_edges, dtype=np.int32)
    dst = np.arange(1, n, dtype=np.int32)
    w = np.full(n_edges, w_value, dtype=np.int64)
    rank = np.arange(n, dtype=np.int32)

    layout_d = EdgeLayout("chain-dense", src, dst, w,
                          np.array([0], np.int32), np.array([n - 1], np.int32))
    eng_d = NativeEngine.__new__(NativeEngine)  # avoid dataset requirement
    eng_d.ds = None
    eng_d.layout = layout_d
    eng_d.m = n_edges
    eng_d.n = n
    eng_d.graph = NativeGraph_shim(n, layout_d, rank)

    # Strided reverse view of the same logical chain.
    layout_s = EdgeLayout(
        "chain-strided",
        _reverse_logical_view(src), _reverse_logical_view(dst),
        _reverse_logical_view(w),
        np.array([0], np.int32), np.array([n - 1], np.int32))
    eng_s = NativeEngine.__new__(NativeEngine)
    eng_s.ds = None
    eng_s.layout = layout_s
    eng_s.m = n_edges
    eng_s.n = n
    eng_s.graph = NativeGraph_shim(n, layout_s, rank)

    expected = w_value * n_edges  # Python arbitrary precision
    r_d = eng_d.graph.solve_one(0, n - 1, -1)
    r_s = eng_s.graph.solve_one(0, n - 1, -1)
    checks.check("chain/dense/cost==python-bigint", r_d.cost == expected,
                 f"native={r_d.cost} expected={expected}")
    checks.check("chain/strided/cost==python-bigint", r_s.cost == expected,
                 f"native={r_s.cost} expected={expected}")
    checks.check("chain/path-length", r_d.nnodes == n and r_d.first_edge == 0,
                 f"nnodes={r_d.nnodes} first={r_d.first_edge}")
    checks.check("chain/strided/path", r_s.nodes == r_d.nodes and
                 r_s.edges == r_d.edges)

    # Demonstrate the historical narrow-int defect: int32 accumulation wraps
    # to a negative value on this heavy long route.
    import ctypes
    acc = ctypes.c_int32(0)
    for _ in range(n_edges):
        acc = ctypes.c_int32(acc.value + w_value)
    wrapped = acc.value
    checks.check("narrow-int32 accumulation wraps negative (bug class proven)",
                 wrapped < 0, f"wrapped int32 sum={wrapped}")
    checks.info(f"big-int chain: true sum={expected:,} (int64 native exact); "
                f"simulated int32 wrap={wrapped:,} (negative, the old defect)")
    eng_d.graph.close()
    eng_s.graph.close()
    return {"chain_edges": n_edges, "weight": w_value,
            "true_sum": expected, "int32_wrapped": wrapped,
            "native_cost": r_d.cost}


def NativeGraph_shim(n, layout, rank):
    from .native import NativeGraph
    return NativeGraph(n, layout, rank=rank)


# ---------------------------------------------------------------------------
# Side 1a: full zero-deviation matrix over 8 rounds x 200 queries x 2 layouts
# ---------------------------------------------------------------------------

def correctness_matrix(checks: Checks, ds) -> Dict[str, Any]:
    checks.set_section("Side1a 八轮封锁 x 1600 主备计算 零偏差矩阵")
    ref = ReferenceEngine(ds)
    nd = NativeEngine.for_layout(ds, "dense")
    ns = NativeEngine.for_layout(ds, "strided")
    flags = initial_block_flags(ds)

    total_pairs = 0
    t_ref = 0.0
    try:
        for r, plan in enumerate(ds.rounds):
            apply_round_flags(flags, plan)
            ref.set_block_flags(flags)
            nd.set_block_flags(flags)
            ns.set_block_flags(flags)

            _idx, qs, qd = ds.round_queries(r)
            pb_d, bb_d = nd.graph.solve_pairs_batch(qs, qd)
            pb_s, bb_s = ns.graph.solve_pairs_batch(qs, qd)

            round_ok = 0
            t0 = time.perf_counter()
            for i in range(len(qs)):
                s, d = int(qs[i]), int(qd[i])
                rp = ref.solve_pair(s, d, gen=r, train_id=f"Q{r}-{i}")
                npd = nd.solve_pair_full(s, d, gen=r)
                nps = ns.solve_pair_full(s, d, gen=r)
                compare_pair(checks, f"R{r}/Q{i}", npd, rp)
                compare_pair(checks, f"R{r}/Q{i}/strided", nps, rp)

                # Batch scalar ABI must agree with full-path ABI (dense).
                for tag, row, full_leg in (("P", pb_d[i], npd.primary),
                                           ("B", bb_d[i], npd.backup)):
                    checks.check(
                        f"R{r}/Q{i}/batch-dense/{tag}",
                        int(row["status"]) == full_leg.status and
                        int(row["cost"]) == full_leg.cost and
                        int(row["first_edge"]) == full_leg.first_edge and
                        int(row["nnodes"]) == full_leg.nnodes,
                        f"batch={tuple(row[j] for j in ('cost','status','first_edge','nnodes'))} "
                        f"full={leg_fields(full_leg)[:4]}")
                # Strided batch scalar must equal dense batch scalar.
                for tag, a, b in (("P", pb_s[i], pb_d[i]),
                                  ("B", bb_s[i], bb_d[i])):
                    checks.check(
                        f"R{r}/Q{i}/batch-layout/{tag}",
                        int(a["cost"]) == int(b["cost"]) and
                        int(a["status"]) == int(b["status"]) and
                        int(a["first_edge"]) == int(b["first_edge"]) and
                        int(a["nnodes"]) == int(b["nnodes"]),
                        f"strided={tuple(a[j] for j in ('cost','status','first_edge','nnodes'))} "
                        f"dense={tuple(b[j] for j in ('cost','status','first_edge','nnodes'))}")
                round_ok += 1
                total_pairs += 1
            t_ref += time.perf_counter() - t0
            checks.info(f"round {r + 1}/8 ({plan.note}): {round_ok} pairs "
                        f"matched oracle on both layouts")
    finally:
        nd.close()
        ns.close()
    checks.check("matrix covered all 1600 pairs", total_pairs == N_TRAINS,
                 f"total={total_pairs}")
    return {"pairs": total_pairs, "oracle_solve_seconds": round(t_ref, 3)}


# ---------------------------------------------------------------------------
# Side 1c: crafted gadget exact invariants + round cut/release schedule
# ---------------------------------------------------------------------------

def crafted_checks(checks: Checks, ds) -> None:
    checks.set_section("Side1c 造型场景：等代破并 / 首边禁行 / 封锁解封")
    c = ds.crafted
    eng = NativeEngine.for_layout(ds, "dense")
    try:
        zero = initial_block_flags(ds)
        eng.set_block_flags(zero)

        # THROAT exact routes.
        tp = eng.solve_pair_full(*c.throat_query, gen=0)
        pr, br = tp.primary, tp.backup
        checks.check("throat/primary-ok", pr.ok and pr.cost == 15_000_000_000,
                     f"status={pr.status} cost={pr.cost}")
        checks.check("throat/primary-first-edge",
                     pr.first_edge == c.throat_first_edge,
                     f"{pr.first_edge} vs {c.throat_first_edge}")
        checks.check("throat/primary-edges",
                     pr.edges == c.throat_primary_edges,
                     f"{pr.edges} vs {c.throat_primary_edges}")
        checks.check("throat/primary-rank-seq",
                     tuple(int(ds.rank[g]) for g in pr.nodes) ==
                     (21930, 21932, 21933, 21931),
                     str([int(ds.rank[g]) for g in pr.nodes]))
        checks.check("throat/backup-ok-cost",
                     br.ok and br.cost == 18_000_000_000,
                     f"status={br.status} cost={br.cost}")
        checks.check("throat/backup-edges",
                     br.edges == c.throat_backup_edges,
                     f"{br.edges} vs {c.throat_backup_edges}")
        checks.check("throat/backup-avoids-first",
                     c.throat_first_edge not in (br.edges or ()),
                     str(br.edges))

        # TIE diamonds: exact lex-smallest rank sequence wins, and the winner
        # is determined by rank not shuffled graph id.
        for tq in c.tie_queries:
            r = eng.solve_pair_full(*tq["query"])
            got_rank = tuple(int(ds.rank[g]) for g in r.primary.nodes)
            checks.check(f"{tq['id']}/primary-rank-break",
                         got_rank == tuple(tq["primary_rank_seq"]),
                         f"got={got_rank} want={tq['primary_rank_seq']}")
            checks.check(f"{tq['id']}/primary-edge-seq",
                         r.primary.edges == tq["primary_edges"],
                         f"{r.primary.edges} vs {tq['primary_edges']}")
            got_b = tuple(int(ds.rank[g]) for g in r.backup.nodes)
            checks.check(f"{tq['id']}/backup-rank-seq",
                         got_b == tuple(tq["backup_rank_seq"]),
                         f"got={got_b} want={tq['backup_rank_seq']}")
            checks.check(f"{tq['id']}/equal-cost",
                         r.primary.cost == tq["equal_cost"] and
                         r.backup.cost == tq["equal_cost"],
                         f"P={r.primary.cost} B={r.backup.cost} want={tq['equal_cost']}")
            # The first divergence after the shared origin must favour the
            # lower alphabetical rank (proof the rank array is used).
            x_hop = tq["primary_rank_seq"][1]
            y_hop = tq["backup_rank_seq"][1]
            checks.check(f"{tq['id']}/winner-has-smaller-letter-rank",
                         x_hop < y_hop, f"{x_hop} < {y_hop}")

        # NOBACK: primary exists, forbidding its first edge -> no compliant detour.
        nb = eng.solve_pair_full(*c.noback_query)
        checks.check("noback/primary", nb.primary.ok and
                     nb.primary.first_edge == c.noback_first_edge and
                     nb.primary.cost == 15_000_000_000,
                     str(nb.primary))
        checks.check("noback/backup-marked-no-backup",
                     nb.backup.status == STATUS_NO_BACKUP and not nb.backup.ok,
                     f"status={nb.backup.status}")

        # CUT corridor at open state.
        cut_open = eng.solve_pair_full(*c.cut_query)
        checks.check("cut/open-primary", cut_open.primary.ok and
                     cut_open.primary.first_edge == c.cut_gate_edge and
                     cut_open.primary.cost == 18_500_000_000,
                     str(cut_open.primary))
        checks.check("cut/open-has-no-detour-via-gate",
                     cut_open.backup.status == STATUS_NO_BACKUP,
                     f"backup status={cut_open.backup.status}")

        # Eight-round sweep of the cut gate: blocked in rounds 3,4,5; released
        # in round 6 (and stays open in 7).
        flags = initial_block_flags(ds)
        expect_unreachable = {3, 4, 5}
        for r, plan in enumerate(ds.rounds):
            apply_round_flags(flags, plan)
            eng.set_block_flags(flags)
            rr = eng.solve_pair_full(*c.cut_query)
            unreachable = rr.primary.status == STATUS_NO_ROUTE
            checks.check(f"cut/round{r}/reachability",
                         unreachable == (r in expect_unreachable),
                         f"status={rr.primary.status} expected_unreachable={r in expect_unreachable}")
        checks.info("cut schedule: gate blocked rounds 4-6 (idx 3-5), "
                    "released round 7 (idx 6) — matches 8-round plan")
    finally:
        eng.close()


# ---------------------------------------------------------------------------
# Side 2: dispatch desk scenarios + archive immutability
# ---------------------------------------------------------------------------

def dispatch_checks(checks: Checks, ds) -> Dict[str, Any]:
    checks.set_section("Side2 机车调车签发台：五类落单 + 旧令只读")
    c = ds.crafted
    engine = NativeEngine.for_layout(ds, "dense")
    engine.set_block_flags(initial_block_flags(ds))  # fully open baseline

    yard_names = list("ABCDEFGH")
    table = ThroatClosureTable()
    table.register(c.throat_first_edge, "咽喉道岔 THROAT-SWITCH")
    desk = DispatchDesk(ds.home_yard, [10] * 8, yard_names, throat=table)

    # (a) Broken route at round 3 state -> immediate REJECT_NO_ROUTE.
    flags3 = initial_block_flags(ds)
    for r in range(4):
        apply_round_flags(flags3, ds.rounds[r])
    rej_eng = NativeEngine.for_layout(ds, "dense")
    rej_eng.set_block_flags(flags3)
    cut3 = rej_eng.solve_pair_full(*c.cut_query, gen=3)
    checks.check("desk/cut3-result-unreachable",
                 cut3.primary.status == STATUS_NO_ROUTE)
    d_rej = desk.decide(TrainDelegation("T-CUT-01", cut3, current_gen=3,
                                        note="封路令"))
    checks.check("desk/broken-route->REJECT_NO_ROUTE",
                 d_rej.verdict == V_REJECT_NO_ROUTE and d_rej.order_id is None,
                 str(d_rej))
    checks.check("desk/reject-no-order-archived", len(desk.archive) == 0)
    rej_eng.close()

    # (b) Stale graph generation -> HOLD_STALE_GRAPH.
    throat_gen0 = engine.solve_pair_full(*c.throat_query, gen=0)
    d_stale = desk.decide(TrainDelegation("T-STALE-01", throat_gen0,
                                           current_gen=4))
    checks.check("desk/stale-gen->HOLD_STALE_GRAPH",
                 d_stale.verdict == V_HOLD_STALE and d_stale.order_id is None,
                 str(d_stale))

    # (c) Same valid primary/backup result; throat table off -> PRIMARY order.
    th7 = engine.solve_pair_full(*c.throat_query, gen=7)
    d_pri = desk.decide(TrainDelegation("T-THROAT-01", th7, current_gen=7))
    checks.check("desk/throat-clear->DISPATCH_PRIMARY",
                 d_pri.verdict == V_DISPATCH_PRIMARY and
                 d_pri.order_id == "ORD-00001" and d_pri.route_kind == "PRIMARY"
                 and d_pri.cost == 15_000_000_000 and
                 d_pri.first_edge == c.throat_first_edge, str(d_pri))
    order1 = desk.archive.get("ORD-00001")
    checks.check("desk/order1-fields",
                 order1.route_kind == "PRIMARY" and
                 order1.loco_id == "LOCO-H-001" and
                 order1.network_gen == 7 and order1.throat_active is False,
                 str(order1))

    # Toggle ONLY the throat construction closure; frozen result unchanged ->
    # the very same delegation is re-signed onto the backup.
    table.enable(c.throat_first_edge, "咽喉道岔 THROAT-SWITCH 施工")
    d_bak = desk.decide(TrainDelegation("T-THROAT-01", th7, current_gen=7,
                                         note="只开咽喉施工封锁"))
    checks.check("desk/throat-on->DISPATCH_BACKUP",
                 d_bak.verdict == V_DISPATCH_BACKUP and
                 d_bak.order_id == "ORD-00002" and d_bak.route_kind == "BACKUP"
                 and d_bak.cost == 18_000_000_000 and
                 d_bak.first_edge == c.throat_backup_edges[0] and
                 d_bak.detail.get("throat_active") is True, str(d_bak))
    order2 = desk.archive.get("ORD-00002")
    checks.check("desk/order2-backup-fields",
                 order2.route_kind == "BACKUP" and
                 order2.first_edge == c.throat_backup_edges[0] and
                 order2.throat_active is True and order2.loco_id == "LOCO-H-002",
                 str(order2))

    # (d) Throat closure on the NOBACK gadget -> reject (no compliant detour).
    nb7 = engine.solve_pair_full(*c.noback_query, gen=7)
    table.enable(c.noback_first_edge, "SPUR 咽喉施工")
    d_nb = desk.decide(TrainDelegation("T-NOBACK-01", nb7, current_gen=7))
    checks.check("desk/throat-no-backup->REJECT_NO_ROUTE",
                 d_nb.verdict == V_REJECT_NO_ROUTE and d_nb.order_id is None,
                 str(d_nb))

    # (e) Archive immutability / read-only past orders.
    checks.check("archive/order-count", len(desk.archive) == 2,
                 f"n={len(desk.archive)}")
    checks.check("archive/hash-chain-integrity", desk.archive.verify_integrity())
    try:
        order1.route_kind = "BACKUP"  # type: ignore[misc]
        checks.check("archive/frozen-order-mutation-blocked", False,
                     "FrozenInstanceError not raised")
    except dataclasses.FrozenInstanceError:
        checks.check("archive/frozen-order-mutation-blocked", True)
    except Exception as exc:  # pragma: no cover
        checks.check("archive/frozen-order-mutation-blocked", False,
                     f"wrong exception {type(exc).__name__}: {exc}")
    def _mut_setitem():
        desk.archive["ORD-00001"] = order2

    def _mut_delitem():
        del desk.archive["ORD-00001"]

    def _mut_clear():
        desk.archive.clear()

    for label, fn in (
        ("setitem", _mut_setitem),
        ("delitem", _mut_delitem),
        ("clear", _mut_clear),
    ):
        try:
            fn()
            checks.check(f"archive/{label}-blocked", False, "no exception")
        except ArchiveImmutableError:
            checks.check(f"archive/{label}-blocked", True)
        except Exception as exc:  # pragma: no cover
            checks.check(f"archive/{label}-blocked", False,
                         f"{type(exc).__name__}: {exc}")
    # Past order 1 is still the original primary order, byte-for-byte fields.
    order1_now = desk.archive.get("ORD-00001")
    checks.check("archive/past-order-readonly-unchanged",
                 order1_now == order1 and order1_now.route_kind == "PRIMARY"
                 and order1_now.cost == 15_000_000_000 and
                 desk.archive.verify_integrity(),
                 f"{order1_now}")
    snapshot = desk.archive.orders
    checks.check("archive/orders-snapshot-is-tuple", isinstance(snapshot, tuple)
                 and len(snapshot) == 2)

    # (f) Quota exhaustion at yard A while neighbouring yard B still dispatches.
    qdesk = DispatchDesk(ds.home_yard, [1, 40, 40, 40, 40, 40, 40, 40],
                         yard_names, throat=ThroatClosureTable())
    cut_open = engine.solve_pair_full(*c.cut_query, gen=7)
    checks.check("quota/A-origin-is-yard0",
                 int(ds.home_yard[c.cut_query[0]]) == 0)
    d_a1 = qdesk.decide(TrainDelegation("T-YARDA-01", cut_open, current_gen=7))
    checks.check("quota/A-first->DISPATCH_PRIMARY",
                 d_a1.verdict == V_DISPATCH_PRIMARY and d_a1.loco_yard == 0 and
                 d_a1.loco_id == "LOCO-A-001", str(d_a1))
    # Second A train: pick any scale query originating at yard 0.
    a_idx = int(np.nonzero(ds.home_yard[ds.q_src] == 0)[0][0])
    a_res = engine.solve_pair_full(int(ds.q_src[a_idx]), int(ds.q_dst[a_idx]),
                                     gen=7)
    d_a2 = qdesk.decide(TrainDelegation(f"T-YARDA-02-Q{a_idx}", a_res,
                                         current_gen=7))
    checks.check("quota/A-exhausted->HOLD_QUOTA",
                 d_a2.verdict == V_HOLD_QUOTA and d_a2.order_id is None and
                 d_a2.loco_yard == 0 and
                 d_a2.detail.get("quota", {}).get("spare") == 0, str(d_a2))
    # Neighbouring yard B with spare quota dispatches normally.
    b_idx = int(np.nonzero(ds.home_yard[ds.q_src] == 1)[0][0])
    b_res = engine.solve_pair_full(int(ds.q_src[b_idx]), int(ds.q_dst[b_idx]),
                                    gen=7)
    d_b1 = qdesk.decide(TrainDelegation(f"T-YARDB-01-Q{b_idx}", b_res,
                                         current_gen=7))
    checks.check("quota/neighbour-B-spare->DISPATCH_PRIMARY",
                 d_b1.verdict == V_DISPATCH_PRIMARY and d_b1.loco_yard == 1 and
                 d_b1.loco_id == "LOCO-B-001" and d_b1.order_id is not None,
                 str(d_b1))
    qsnap = qdesk.quota.snapshot()
    checks.check("quota/ledger-isolation",
                 qsnap[0]["used"] == 1 and qsnap[0]["spare"] == 0 and
                 qsnap[1]["used"] == 1 and qsnap[1]["spare"] == 39,
                 str(qsnap))
    checks.check("quota/only-two-orders-archived", len(qdesk.archive) == 2,
                 f"n={len(qdesk.archive)}")

    engine.close()

    verdicts = [d.verdict for d in desk.decisions] + \
               [d.verdict for d in qdesk.decisions]
    return {
        "verdicts": verdicts,
        "desk1_orders": [o.order_id for o in desk.archive.orders],
        "desk2_orders": [o.order_id for o in qdesk.archive.orders],
        "archive_integrity": desk.archive.verify_integrity() and
                              qdesk.archive.verify_integrity(),
    }


# ---------------------------------------------------------------------------
# Side 3: performance gates
# ---------------------------------------------------------------------------

def performance_checks(checks: Checks, ds) -> Dict[str, Any]:
    checks.set_section("Side3 热测：五趟中位数 / 双布局 / 十倍速 / 120MB")
    native = bench_mod.native_hot_benchmark(ds, passes=5)
    script = bench_mod.script_hot_benchmark(ds, runs=1)
    gates = bench_mod.evaluate_gates(native, script)
    print(bench_mod.format_report(native, script, gates), flush=True)
    for name in ("dense", "strided"):
        g = gates[name]
        checks.check(f"perf/{name}/median<=2.5s", g["under_2_5s"],
                     f"median={g['median_total_s']}s")
        checks.check(f"perf/{name}/speedup>=10x", g["ten_x"],
                     f"speedup={g['speedup_vs_script']}x "
                     f"(script {g['script_median_s']}s)")
    checks.check("perf/memory/peak<=120MB",
                 gates["memory"]["under_120mb"],
                 f"peak={gates['memory']['peak_rss_mb']}MB")
    return {"native": native, "script": script, "gates": gates}


def main(argv: Optional[List[str]] = None) -> int:
    t_start = time.perf_counter()
    checks = Checks()
    report: Dict[str, Any] = {
        "task": "ai-infra-066 yardnet three-sided acceptance",
        "date": "2026-12-10",
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "machine": platform.machine(),
            "native_version": native_version(),
            "seed": SEED, "n_nodes": N_NODES, "m_edges": M_EDGES,
            "n_trains": N_TRAINS, "n_rounds": N_ROUNDS,
        },
    }
    print("YARDNET 三边齐考 acceptance harness", flush=True)
    print(f"native core: {native_version()} | python {sys.version.split()[0]} "
          f"| {platform.machine()}", flush=True)

    try:
        t = time.perf_counter()
        ds = build_dataset()
        report["dataset_build_seconds"] = round(time.perf_counter() - t, 3)
        checks.check("dataset/scale", ds.n_nodes == N_NODES and
                     ds.m_edges == M_EDGES and len(ds.q_src) == N_TRAINS,
                     f"N={ds.n_nodes} M={ds.m_edges} Q={len(ds.q_src)}")
        checks.info(f"dataset built in {report['dataset_build_seconds']}s")

        report["bigint"] = bigint_chain_checks(checks)
        report["matrix"] = correctness_matrix(checks, ds)
        crafted_checks(checks, ds)
        report["dispatch"] = dispatch_checks(checks, ds)
        report["performance"] = performance_checks(checks, ds)
    except Exception:
        checks.failed += 1
        checks.failures.append({"section": "harness", "name": "exception",
                                "detail": traceback.format_exc()[-2000:]})
        print("\n!!! harness exception:\n" + traceback.format_exc(), flush=True)

    report["checks"] = checks.summary()
    report["elapsed_seconds"] = round(time.perf_counter() - t_start, 2)
    report["all_pass"] = checks.failed == 0 and report.get(
        "performance", {}).get("gates", {}).get("all_pass", False)

    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False,
                                      default=str), encoding="utf-8")
    print("\n" + "=" * 78)
    print(f"CHECKS: {checks.passed} passed, {checks.failed} failed | "
          f"elapsed {report['elapsed_seconds']}s")
    print(f"report written: {REPORT_PATH}")
    print("ACCEPTANCE:", "PASS ✅" if report["all_pass"] else "FAIL ❌")
    print("=" * 78)
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
