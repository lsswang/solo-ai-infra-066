"""Fast unit/integration tests for yardnet (the full acceptance runs via
`python -m yardnet.verify`).  These cover semantics on tiny graphs plus the
real 22k-node dataset's dispatch scenarios."""
from __future__ import annotations

import ctypes
import dataclasses
import types

import numpy as np
import pytest

from yardnet.dataset import (build_dataset, EdgeLayout,
                              _reverse_logical_view)
from yardnet.dispatch import (ArchiveImmutableError, DispatchDesk,
                              ThroatClosureTable, TrainDelegation)
from yardnet.model import (STATUS_NO_BACKUP, STATUS_NO_ROUTE, STATUS_OK,
                           V_DISPATCH_BACKUP, V_DISPATCH_PRIMARY,
                           V_HOLD_QUOTA, V_HOLD_STALE, V_REJECT_NO_ROUTE)
from yardnet.native import NativeEngine
from yardnet.reference import ReferenceEngine


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _graph_ns(n, edges, rank=None):
    src = np.array([e[0] for e in edges], dtype=np.int32)
    dst = np.array([e[1] for e in edges], dtype=np.int32)
    w = np.array([e[2] for e in edges], dtype=np.int64)
    if rank is None:
        rank = np.arange(n, dtype=np.int32)
    qs = np.array([0], dtype=np.int32)
    qd = np.array([n - 1], dtype=np.int32)
    ds = types.SimpleNamespace(
        n_nodes=n, m_edges=len(edges), rank=rank,
        labels=[f"N{i:04d}" for i in range(n)], src=src, dst=dst, w=w)
    layout = EdgeLayout("test-dense", src, dst, w, qs, qd)
    return ds, layout


def _strided_layout(layout: EdgeLayout) -> EdgeLayout:
    return EdgeLayout(
        "test-strided-reverse",
        _reverse_logical_view(layout.src),
        _reverse_logical_view(layout.dst),
        _reverse_logical_view(layout.w),
        _reverse_logical_view(layout.q_src),
        _reverse_logical_view(layout.q_dst))


def _assert_pair_equal(np_pair, rp_pair):
    for nl, ol in ((np_pair.primary, rp_pair.primary),
                   (np_pair.backup, rp_pair.backup)):
        assert nl.status == ol.status
        assert nl.cost == ol.cost
        assert nl.first_edge == ol.first_edge
        assert nl.nnodes == ol.nnodes
        assert nl.nodes == ol.nodes
        assert nl.edges == ol.edges


# ---------------------------------------------------------------------------
# tiny semantic tests
# ---------------------------------------------------------------------------

def test_tie_break_uses_alphabetical_rank_not_node_id():
    # Diamond: two equal-cost routes.  Rank of graph node 2 is 0 (earliest
    # letter order) while rank of node 1 is 1; graph ids are 1 vs 2.
    n = 4
    edges = [(0, 1, 10), (1, 3, 10),   # route via gid 1, rank 1
             (0, 2, 10), (2, 3, 10)]   # route via gid 2, rank 0 -> winner
    rank = np.array([3, 1, 0, 2], dtype=np.int32)
    ds, layout = _graph_ns(n, edges, rank)
    ref = ReferenceEngine(ds)
    eng = NativeEngine(ds, layout)
    rp = ref.solve_pair(0, 3)
    np_ = eng.solve_pair_full(0, 3)
    assert rp.primary.nodes == (0, 2, 3)
    assert np_.primary.nodes == (0, 2, 3)
    _assert_pair_equal(np_, rp)
    eng.close()


def test_strided_reverse_view_matches_dense():
    n = 5
    edges = [(0, 1, 3), (1, 2, 4), (2, 4, 5), (0, 3, 100), (3, 4, 1)]
    ds, layout = _graph_ns(n, edges)
    s_layout = _strided_layout(layout)
    assert s_layout.src.strides[0] < 0 and s_layout.w.strides[0] < 0
    ref = ReferenceEngine(ds)
    eng_d = NativeEngine(ds, layout)
    eng_s = NativeEngine(ds, s_layout)
    for s, d in ((0, 4), (0, 2), (1, 4)):
        rp = ref.solve_pair(s, d)
        _assert_pair_equal(eng_d.solve_pair_full(s, d), rp)
        _assert_pair_equal(eng_s.solve_pair_full(s, d), rp)
    eng_d.close()
    eng_s.close()


def test_big_integer_chain_no_narrow_wrap():
    n_edges = 2000
    wv = 3_000_000_000
    n = n_edges + 1
    edges = [(i, i + 1, wv) for i in range(n_edges)]
    ds, layout = _graph_ns(n, edges)
    eng = NativeEngine(ds, layout)
    r = eng.graph.solve_one(0, n - 1)
    assert r.status == STATUS_OK
    assert r.cost == wv * n_edges  # 6e12 exact in int64/native and Python
    # The historical int32 packing wraps to a negative value.
    acc = ctypes.c_int32(0)
    for _ in range(n_edges):
        acc = ctypes.c_int32(acc.value + wv)
    assert acc.value < 0
    eng.close()


def test_block_and_release_roundtrip():
    n = 3
    edges = [(0, 1, 5), (1, 2, 7), (0, 2, 100)]
    ds, layout = _graph_ns(n, edges)
    ref = ReferenceEngine(ds)
    eng = NativeEngine(ds, layout)
    flags = np.zeros(3, dtype=np.uint8)
    # Block the cheap chain's first edge id 0 -> direct edge cost 100 wins.
    flags[0] = 1
    eng.set_block_flags(flags)
    ref.set_block_flags(flags)
    assert eng.graph.solve_one(0, 2).cost == 100
    assert ref.solve(0, 2).cost == 100
    # Block every route -> unreachable, both engines agree.
    flags[:] = 1
    eng.set_block_flags(flags)
    ref.set_block_flags(flags)
    assert eng.graph.solve_one(0, 2).status == STATUS_NO_ROUTE
    assert ref.solve(0, 2).status == STATUS_NO_ROUTE
    # Release -> chain restored.
    flags[:] = 0
    eng.set_block_flags(flags)
    ref.set_block_flags(flags)
    r = eng.graph.solve_one(0, 2)
    assert r.cost == 12 and r.edges == (0, 1)
    eng.close()


def test_backup_avoids_primary_first_edge():
    edges = [(0, 1, 1), (1, 3, 1),      # primary cost 2, first edge id 0
             (0, 2, 10), (2, 3, 10)]    # backup cost 20 avoiding edge 0
    ds, layout = _graph_ns(4, edges)
    eng = NativeEngine(ds, layout)
    pr = eng.solve_pair_full(0, 3)
    assert pr.primary.cost == 2 and pr.primary.first_edge == 0
    assert pr.primary.edges == (0, 1)
    assert pr.backup.ok and pr.backup.cost == 20
    assert pr.backup.edges == (2, 3)
    assert 0 not in pr.backup.edges
    eng.close()


def test_no_compliant_backup_marked():
    edges = [(0, 1, 5), (1, 2, 7)]  # unique chain
    ds, layout = _graph_ns(3, edges)
    eng = NativeEngine(ds, layout)
    pr = eng.solve_pair_full(0, 2)
    assert pr.primary.ok and pr.primary.first_edge == 0
    assert pr.backup.status == STATUS_NO_BACKUP and not pr.backup.ok
    eng.close()


def test_random_small_graph_native_matches_reference():
    rng = np.random.default_rng(42)
    n = 120
    edges = []
    seen = set()
    while len(edges) < 500:
        s, t = int(rng.integers(0, n)), int(rng.integers(0, n))
        if s == t or (s, t) in seen:
            continue
        seen.add((s, t))
        edges.append((s, t, int(rng.integers(1, 10_000))))
    ds, layout = _graph_ns(n, edges)
    ref = ReferenceEngine(ds)
    eng = NativeEngine(ds, layout)
    for _ in range(40):
        s, d = int(rng.integers(0, n)), int(rng.integers(0, n))
        rp = ref.solve_pair(s, d)
        np_ = eng.solve_pair_full(s, d)
        _assert_pair_equal(np_, rp)
    eng.close()


# ---------------------------------------------------------------------------
# real dataset + dispatch desk
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def ds():
    return build_dataset()


def test_dataset_scale_and_both_layouts(ds):
    assert ds.n_nodes == 22_000
    assert ds.m_edges == 74_600
    assert len(ds.q_src) == 1600
    assert len(ds.rounds) == 8
    assert len(set(ds.rank.tolist())) == ds.n_nodes
    # int64 accumulation bound for any simple path.
    assert ds.max_possible_cost_bound() < 2 ** 63
    from yardnet.dataset import dense_layout, strided_reverse_layout
    ld = dense_layout(ds)
    ls = strided_reverse_layout(ds)
    assert ld.w.flags["C_CONTIGUOUS"]
    assert ls.w.strides[0] < 0
    assert (ls.w == ld.w).all() and (ls.src == ld.src).all()
    c = ds.crafted
    assert c.cut_gate_edge in ds.rounds[3].block
    assert c.cut_gate_edge in ds.rounds[6].unblock
    # protected gadget edges never appear in random round batches.
    protected = set(c.protected_edges)
    for r in ds.rounds:
        assert not (protected & set(r.block)) or \
            c.cut_gate_edge in r.block  # only the scheduled cut may appear


def test_dispatch_desk_five_outcomes_and_archive(ds):
    c = ds.crafted
    engine = NativeEngine.for_layout(ds, "dense")
    engine.set_block_flags(np.zeros(ds.m_edges, dtype=np.uint8))
    yards = list("ABCDEFGH")

    # Desk 1: reject / stale / throat primary->backup / no-backup reject.
    table = ThroatClosureTable()
    table.register(c.throat_first_edge, "throat")
    desk = DispatchDesk(ds.home_yard, [10] * 8, yards, throat=table)

    flags3 = np.zeros(ds.m_edges, dtype=np.uint8)
    for r in range(4):
        from yardnet.dataset import apply_round_flags
        apply_round_flags(flags3, ds.rounds[r])
    rej = NativeEngine.for_layout(ds, "dense")
    rej.set_block_flags(flags3)
    cut3 = rej.solve_pair_full(*c.cut_query, gen=3)
    d_rej = desk.decide(TrainDelegation("T-CUT", cut3, 3))
    assert d_rej.verdict == V_REJECT_NO_ROUTE and d_rej.order_id is None
    rej.close()

    throat0 = engine.solve_pair_full(*c.throat_query, gen=0)
    d_stale = desk.decide(TrainDelegation("T-STALE", throat0, 4))
    assert d_stale.verdict == V_HOLD_STALE and d_stale.order_id is None

    th7 = engine.solve_pair_full(*c.throat_query, gen=7)
    d_pri = desk.decide(TrainDelegation("T-TH", th7, 7))
    assert d_pri.verdict == V_DISPATCH_PRIMARY and d_pri.order_id == "ORD-00001"
    table.enable(c.throat_first_edge)
    d_bak = desk.decide(TrainDelegation("T-TH", th7, 7))
    assert d_bak.verdict == V_DISPATCH_BACKUP and d_bak.order_id == "ORD-00002"
    assert d_bak.cost == 18_000_000_000

    nb7 = engine.solve_pair_full(*c.noback_query, gen=7)
    table.enable(c.noback_first_edge)
    d_nb = desk.decide(TrainDelegation("T-NB", nb7, 7))
    assert d_nb.verdict == V_REJECT_NO_ROUTE and d_nb.order_id is None

    assert len(desk.archive) == 2
    assert desk.archive.verify_integrity()
    o1 = desk.archive.get("ORD-00001")
    with pytest.raises(dataclasses.FrozenInstanceError):
        o1.route_kind = "BACKUP"  # type: ignore[misc]
    with pytest.raises(ArchiveImmutableError):
        desk.archive.clear()
    with pytest.raises(ArchiveImmutableError):
        del desk.archive["ORD-00001"]

    # Desk 2: quota exhaustion at A, spare at B.
    qdesk = DispatchDesk(ds.home_yard, [1, 40] + [40] * 6, yards,
                         throat=ThroatClosureTable())
    cut_open = engine.solve_pair_full(*c.cut_query, gen=7)
    assert int(ds.home_yard[c.cut_query[0]]) == 0
    assert qdesk.decide(TrainDelegation("A1", cut_open, 7)).verdict == \
        V_DISPATCH_PRIMARY
    a_idx = int(np.nonzero(ds.home_yard[ds.q_src] == 0)[0][0])
    a_res = engine.solve_pair_full(int(ds.q_src[a_idx]), int(ds.q_dst[a_idx]), 7)
    d_hold = qdesk.decide(TrainDelegation("A2", a_res, 7))
    assert d_hold.verdict == V_HOLD_QUOTA and d_hold.order_id is None
    b_idx = int(np.nonzero(ds.home_yard[ds.q_src] == 1)[0][0])
    b_res = engine.solve_pair_full(int(ds.q_src[b_idx]), int(ds.q_dst[b_idx]), 7)
    d_b = qdesk.decide(TrainDelegation("B1", b_res, 7))
    assert d_b.verdict == V_DISPATCH_PRIMARY and d_b.loco_yard == 1
    assert qdesk.quota.snapshot()[0]["spare"] == 0
    assert qdesk.quota.snapshot()[1]["spare"] == 39
    engine.close()


def test_src_equals_dst_zero_length_parity():
    # Regression for the R5/Q83 matrix mismatch: a query with src == dst is a
    # zero-cost one-node route with no edges; the oracle must not emit the -1
    # parent sentinel as a fake edge, and batch/full wrappers must agree.
    edges = [(0, 1, 5), (1, 2, 7), (0, 2, 100)]
    ds, layout = _graph_ns(3, edges)
    ref = ReferenceEngine(ds)
    eng = NativeEngine(ds, layout)
    rp = ref.solve_pair(1, 1)
    np_ = eng.solve_pair_full(1, 1)
    assert rp.primary.ok and rp.primary.cost == 0
    assert rp.primary.nodes == (1,) and rp.primary.edges == ()
    assert rp.backup.ok and rp.backup.nodes == (1,) and rp.backup.edges == ()
    _assert_pair_equal(np_, rp)
    pb, bb = eng.graph.solve_pairs_batch(
        np.array([1], np.int32), np.array([1], np.int32))
    assert int(pb[0]["status"]) == STATUS_OK and int(pb[0]["nnodes"]) == 1
    assert int(bb[0]["status"]) == STATUS_OK and int(bb[0]["nnodes"]) == 1
    eng.close()


def test_native_version_string():
    from yardnet.native import native_version
    assert "native" in native_version()
