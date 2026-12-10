"""
Deterministic marshalling-yard network dataset (ai-infra-066).

Scale (fixed, seed-locked):
    N_NODES   = 22_000  track nodes ("两万多股道节点")
    M_EDGES   = 74_600  directed weighted arcs ("七万四千六百条")
    N_TRAINS  = 1_600   primary+backup delegations across 8 rounds
    N_ROUNDS  = 8       batch block / release rounds, 200 trains per round

Node identity vs alphabetical order
----------------------------------
Every node has a fixed-width letter label (``A0001``..``H2740`` for the eight
marshalling yards, ``S0001``..``S0080`` for reserved corridor/spur nodes).
The alphabetical ordinal ``rank`` is the lexicographic position of the label.
Graph ids are a seed-shuffled permutation of ranks, so a correct engine MUST
tie-break on the rank array (label order), never on raw node ids.

Crafted gadgets make the acceptance scenarios exact and reproducible:
    CUT    : unique spur corridor; round 3 blocks its gate edge, round 6
             releases it -> unreachable then reachable again.
    THROAT : two-route gadget; primary's first edge is the throat switch;
             the backup is the unique path avoiding that edge.
    TIE_k  : equal-cost diamonds whose lex-smallest rank sequence is known.
    NOBACK : one-way chain whose only first edge forbidden -> no detour.

Layouts
-------
``dense_layout``        : C-contiguous int32/int64 arrays (连续密排).
``strided_reverse_layout``: logical arrays rebuilt in reverse order inside a
contiguous backing buffer and exposed through a ``[::-1]`` view (带步幅倒序,
negative byte stride).  The native core reads strides directly; the logical
contents are identical.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .model import RoundPlan

SEED = 20261210

YARD_LETTERS = "ABCDEFGH"
N_YARDS = len(YARD_LETTERS)
MAIN_PER_YARD = 2740          # 8 * 2740 = 21920 main yard nodes
N_RESERVED = 80               # corridor / spur nodes with S labels
N_NODES = N_YARDS * MAIN_PER_YARD + N_RESERVED  # 22000
R0_RESERVED_RANK = N_YARDS * MAIN_PER_YARD      # 21920

M_EDGES = 74_600
N_TRAINS = 1_600
N_ROUNDS = 8
QUERIES_PER_ROUND = N_TRAINS // N_ROUNDS        # 200

# Round schedule.
CUT_BLOCK_ROUND = 3
CUT_RELEASE_ROUND = 6

# Reserved rank slots for the crafted gadgets.
SLOT_CUT_A = R0_RESERVED_RANK + 0
SLOT_CUT_B = R0_RESERVED_RANK + 1
SLOT_CUT_TERM = R0_RESERVED_RANK + 2
SLOT_THROAT_O = R0_RESERVED_RANK + 10
SLOT_THROAT_D = R0_RESERVED_RANK + 11
SLOT_THROAT_P1 = R0_RESERVED_RANK + 12
SLOT_THROAT_P2 = R0_RESERVED_RANK + 13
SLOT_THROAT_B1 = R0_RESERVED_RANK + 14
SLOT_THROAT_B2 = R0_RESERVED_RANK + 15
SLOT_TIE_BASE = R0_RESERVED_RANK + 20           # 4 gadgets * 6 slots -> +43
SLOT_NB_O = R0_RESERVED_RANK + 50
SLOT_NB_A = R0_RESERVED_RANK + 51
SLOT_NB_D = R0_RESERVED_RANK + 52


def label_for_rank(rank: int) -> str:
    if rank < R0_RESERVED_RANK:
        y, i = divmod(rank, MAIN_PER_YARD)
        return f"{YARD_LETTERS[y]}{i + 1:04d}"
    return f"S{rank - R0_RESERVED_RANK + 1:04d}"


@dataclass
class CraftedRefs:
    cut_query: Tuple[int, int]          # (src_gid, dst_gid)
    cut_gate_edge: int
    throat_query: Tuple[int, int]
    throat_first_edge: int
    throat_primary_edges: Tuple[int, int, int]
    throat_backup_edges: Tuple[int, int, int]
    noback_query: Tuple[int, int]
    noback_first_edge: int
    tie_queries: List[Dict] = field(default_factory=list)
    protected_edges: List[int] = field(default_factory=list)


@dataclass
class YardDataset:
    seed: int
    n_nodes: int
    m_edges: int
    labels: List[str]                    # indexed by graph id
    rank: np.ndarray                     # int32 [N] gid -> alphabetical rank
    gid_of_rank: np.ndarray              # int32 [N] rank -> gid
    home_yard: np.ndarray                # int32 [N] gid -> 0..7 quota yard
    src: np.ndarray                      # int32 [M] canonical edge source gid
    dst: np.ndarray                      # int32 [M]
    w: np.ndarray                       # int64 [M] positive big weights
    edge_tag: List[str]
    q_src: np.ndarray                    # int32 [N_TRAINS]
    q_dst: np.ndarray
    query_round: np.ndarray              # int32 [N_TRAINS]
    rounds: List["RoundPlan"]
    crafted: CraftedRefs
    edge_pair_index: Dict[Tuple[int, int], int]

    def round_queries(self, r: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (indices, src, dst) of the 200 trains solved in round r."""
        idx = np.arange(r * QUERIES_PER_ROUND, (r + 1) * QUERIES_PER_ROUND)
        return idx, self.q_src[idx], self.q_dst[idx]

    def max_possible_cost_bound(self) -> int:
        return int(self.w.max()) * (self.n_nodes - 1)


def build_dataset(seed: int = SEED) -> YardDataset:
    rng = random.Random(seed)

    # --- labels in strict alphabetical order, then shuffled graph ids ------
    labels_by_rank: List[str] = [label_for_rank(r) for r in range(N_NODES)]
    rank_of_gid = list(range(N_NODES))
    rng.shuffle(rank_of_gid)
    gid_of_rank = np.empty(N_NODES, dtype=np.int32)
    for gid, r in enumerate(rank_of_gid):
        gid_of_rank[int(r)] = gid
    rank = np.asarray(rank_of_gid, dtype=np.int32)
    labels = [labels_by_rank[r] for r in rank_of_gid]

    home_yard = np.empty(N_NODES, dtype=np.int32)
    for gid in range(N_NODES):
        r = int(rank_of_gid[gid])
        if r < R0_RESERVED_RANK:
            home_yard[gid] = r // MAIN_PER_YARD
        else:
            home_yard[gid] = N_YARDS - 1  # reserved spurs quota-attached to H

    def G(rank_value: int) -> int:
        return int(gid_of_rank[rank_value])

    # --- edge builder -------------------------------------------------------
    edges: List[Tuple[int, int, int]] = []
    tags: List[str] = []
    pair_index: Dict[Tuple[int, int], int] = {}

    def add_edge(rs: int, rt: int, weight: int, tag: str) -> int:
        s, t = G(rs), G(rt)
        key = (s, t)
        if key in pair_index:
            return -1
        eid = len(edges)
        edges.append((s, t, int(weight)))
        tags.append(tag)
        pair_index[key] = eid
        return eid

    # Stage 1: bidirectional track chains inside every yard (backbone).
    for y in range(N_YARDS):
        base = y * MAIN_PER_YARD
        for i in range(MAIN_PER_YARD - 1):
            ra, rb = base + i, base + i + 1
            wa = 1_000_000 + ((i * 2654435761 + y * 1000003) % 9_000_000)
            add_edge(ra, rb, wa, "chain")
            wb = 1_000_000 + ((i * 2246822519 + y * 7919) % 9_000_000)
            add_edge(rb, ra, wb, "chain")

    # Stage 2: extra within-yard siding/cross-track arcs (big weights).
    added_within = 0
    attempts = 0
    while added_within < 22_000 and attempts < 400_000:
        attempts += 1
        y = rng.randrange(N_YARDS)
        i = rng.randrange(MAIN_PER_YARD)
        j = rng.randrange(MAIN_PER_YARD)
        if i == j:
            continue
        wv = 100_000_000 + rng.randrange(900_000_000)
        eid = add_edge(y * MAIN_PER_YARD + i, y * MAIN_PER_YARD + j, wv,
                       "within")
        if eid >= 0:
            added_within += 1

    # Stage 3a: adjacent-yard throat trunk grids (both directions).
    for y in range(N_YARDS - 1):
        high = [y * MAIN_PER_YARD + MAIN_PER_YARD - 1 - k for k in range(4)]
        low = [(y + 1) * MAIN_PER_YARD + k for k in range(4)]
        for ra in high:
            for rb in low:
                add_edge(ra, rb, 10_000_000_000 + rng.randrange(90_000_000_000),
                         "trunk")
                add_edge(rb, ra, 10_000_000_000 + rng.randrange(90_000_000_000),
                         "trunk")

    # Stage 3b: long-haul inter-yard trunks.
    for _ in range(400):
        y1 = rng.randrange(N_YARDS)
        y2 = rng.randrange(N_YARDS)
        if y1 == y2:
            y2 = (y2 + 1 + rng.randrange(N_YARDS - 1)) % N_YARDS
        i = rng.randrange(MAIN_PER_YARD)
        j = rng.randrange(MAIN_PER_YARD)
        add_edge(y1 * MAIN_PER_YARD + i, y2 * MAIN_PER_YARD + j,
                 10_000_000_000 + rng.randrange(90_000_000_000), "trunk")

    # Stage 4: crafted gadgets (reserved nodes are excluded from all random
    # generation, so these corridors have exactly the designed topology).
    protected: List[int] = []

    # CUT: unique spur access corridor off yard A's last chain node.
    cut_gateway_rank = 0 * MAIN_PER_YARD + (MAIN_PER_YARD - 1)
    e_cut_gate = add_edge(cut_gateway_rank, SLOT_CUT_A, 7_500_000_000, "cut")
    add_edge(SLOT_CUT_A, SLOT_CUT_B, 6_000_000_000, "cut")
    add_edge(SLOT_CUT_B, SLOT_CUT_TERM, 5_000_000_000, "cut")
    # Return directions for operational realism (do not provide another entry).
    add_edge(SLOT_CUT_A, cut_gateway_rank, 7_100_000_000, "cut")
    add_edge(SLOT_CUT_B, SLOT_CUT_A, 5_600_000_000, "cut")
    add_edge(SLOT_CUT_TERM, SLOT_CUT_B, 4_900_000_000, "cut")
    protected.extend(e for e in range(len(edges)) if tags[e] == "cut")
    cut_query = (G(cut_gateway_rank), G(SLOT_CUT_TERM))

    # THROAT: cheap primary through the throat edge vs pricier backup.
    tp = [
        add_edge(SLOT_THROAT_O, SLOT_THROAT_P1, 5_000_000_000, "throat"),
        add_edge(SLOT_THROAT_P1, SLOT_THROAT_P2, 5_000_000_000, "throat"),
        add_edge(SLOT_THROAT_P2, SLOT_THROAT_D, 5_000_000_000, "throat"),
    ]
    tb = [
        add_edge(SLOT_THROAT_O, SLOT_THROAT_B1, 6_000_000_000, "throat"),
        add_edge(SLOT_THROAT_B1, SLOT_THROAT_B2, 6_000_000_000, "throat"),
        add_edge(SLOT_THROAT_B2, SLOT_THROAT_D, 6_000_000_000, "throat"),
    ]
    protected.extend(tp + tb)
    throat_query = (G(SLOT_THROAT_O), G(SLOT_THROAT_D))

    # TIE diamonds: equal total cost, route X has the smaller-rank first hop.
    tie_queries: List[Dict] = []
    tie_weight_splits = [
        (3_000_000_000, 5_000_000_000, 4_000_000_000),  # X sum 12e9
        (6_000_000_000, 2_000_000_000, 4_000_000_000),  # Y sum 12e9
    ]
    for k in range(4):
        base = SLOT_TIE_BASE + 6 * k
        o_r, d_r = base + 0, base + 1
        a1_r, a2_r = base + 2, base + 3
        b1_r, b2_r = base + 4, base + 5
        wx = tie_weight_splits[k % 2]
        wy = tie_weight_splits[(k + 1) % 2]
        ex = [
            add_edge(o_r, a1_r, wx[0], "tie"),
            add_edge(a1_r, a2_r, wx[1], "tie"),
            add_edge(a2_r, d_r, wx[2], "tie"),
        ]
        ey = [
            add_edge(o_r, b1_r, wy[0], "tie"),
            add_edge(b1_r, b2_r, wy[1], "tie"),
            add_edge(b2_r, d_r, wy[2], "tie"),
        ]
        protected.extend(ex + ey)
        tie_queries.append({
            "id": f"TIE-{k + 1:02d}",
            "query": (G(o_r), G(d_r)),
            "primary_rank_seq": [o_r, a1_r, a2_r, d_r],
            "backup_rank_seq": [o_r, b1_r, b2_r, d_r],
            "primary_edges": tuple(ex),
            "backup_edges": tuple(ey),
            "equal_cost": sum(wx),
        })

    # NOBACK: unique chain; forbidding its first edge leaves no detour.
    e_nb0 = add_edge(SLOT_NB_O, SLOT_NB_A, 8_000_000_000, "noback")
    e_nb1 = add_edge(SLOT_NB_A, SLOT_NB_D, 7_000_000_000, "noback")
    protected.extend([e_nb0, e_nb1])
    noback_query = (G(SLOT_NB_O), G(SLOT_NB_D))

    # Stage 5: fill remaining arcs with deterministic big-weight random arcs,
    # endpoints restricted to main-yard nodes so gadgets stay isolated.
    main_gids = np.nonzero(rank < R0_RESERVED_RANK)[0].tolist()
    while len(edges) < M_EDGES:
        roll = rng.random()
        if roll < 0.70:
            y = rng.randrange(N_YARDS)
            s = G(y * MAIN_PER_YARD + rng.randrange(MAIN_PER_YARD))
            t = G(y * MAIN_PER_YARD + rng.randrange(MAIN_PER_YARD))
        elif roll < 0.90:
            y = rng.randrange(N_YARDS)
            y2 = (y + 1) % N_YARDS if rng.random() < 0.5 else (y - 1) % N_YARDS
            s = G(y * MAIN_PER_YARD + rng.randrange(MAIN_PER_YARD))
            t = G(y2 * MAIN_PER_YARD + rng.randrange(MAIN_PER_YARD))
        else:
            s = main_gids[rng.randrange(len(main_gids))]
            t = main_gids[rng.randrange(len(main_gids))]
        if s == t:
            continue
        wv = 1_000_000_000 + rng.randrange(9_000_000_000)
        add_edge_by_gid = (s, t, wv)
        key = (s, t)
        if key in pair_index:
            continue
        eid = len(edges)
        edges.append(add_edge_by_gid)
        tags.append("fill")
        pair_index[key] = eid

    assert len(edges) == M_EDGES, len(edges)

    src = np.asarray([e[0] for e in edges], dtype=np.int32)
    dst = np.asarray([e[1] for e in edges], dtype=np.int32)
    w = np.asarray([e[2] for e in edges], dtype=np.int64)
    assert int(w.max()) * (N_NODES - 1) < (1 << 63)  # int64 accumulation safe

    # --- 1600 scale queries (main nodes only, mixed intra/inter yard) ------
    qng = random.Random(seed + 0x71A7)
    q_src = np.empty(N_TRAINS, dtype=np.int32)
    q_dst = np.empty(N_TRAINS, dtype=np.int32)
    main_ranks = list(range(R0_RESERVED_RANK))
    for i in range(N_TRAINS):
        if qng.random() < 0.45:
            y1 = qng.randrange(N_YARDS)
            y2 = y1 if qng.random() < 0.4 else qng.randrange(N_YARDS)
            rs = y1 * MAIN_PER_YARD + qng.randrange(MAIN_PER_YARD)
            rd = y2 * MAIN_PER_YARD + qng.randrange(MAIN_PER_YARD)
        else:
            rs = main_ranks[qng.randrange(len(main_ranks))]
            rd = main_ranks[qng.randrange(len(main_ranks))]
        q_src[i] = G(rs)
        q_dst[i] = G(rd)
    query_round = (np.arange(N_TRAINS, dtype=np.int32) //
                  QUERIES_PER_ROUND)

    # --- eight block/release rounds -----------------------------------------
    protected_set = set(protected)
    pool = [e for e in range(M_EDGES) if e not in protected_set]
    brng = random.Random(seed + 0xB10C)
    rounds: List[RoundPlan] = []
    previous_batch: Tuple[int, ...] = ()
    for r in range(N_ROUNDS):
        size = 180 + r * 17 + brng.randrange(0, 40)
        batch = tuple(sorted(brng.sample(pool, size)))
        block = list(batch)
        unblock = list(previous_batch)  # release last round's closure batch
        if r == CUT_BLOCK_ROUND:
            block.append(e_cut_gate)
        if r == CUT_RELEASE_ROUND:
            unblock.append(e_cut_gate)
        rounds.append(RoundPlan(index=r, block=tuple(block),
                                unblock=tuple(unblock),
                                note=f"batch={len(batch)}"))
        previous_batch = batch

    crafted = CraftedRefs(
        cut_query=cut_query,
        cut_gate_edge=e_cut_gate,
        throat_query=throat_query,
        throat_first_edge=tp[0],
        throat_primary_edges=tuple(tp),
        throat_backup_edges=tuple(tb),
        tie_queries=tie_queries,
        noback_query=noback_query,
        noback_first_edge=e_nb0,
        protected_edges=protected,
    )

    return YardDataset(
        seed=seed, n_nodes=N_NODES, m_edges=M_EDGES, labels=labels, rank=rank,
        gid_of_rank=gid_of_rank, home_yard=home_yard, src=src, dst=dst, w=w,
        edge_tag=tags, q_src=q_src, q_dst=q_dst, query_round=query_round,
        rounds=rounds, crafted=crafted, edge_pair_index=pair_index,
    )


# ---------------------------------------------------------------------------
# Array layouts: contiguous dense vs strided reverse views.
# ---------------------------------------------------------------------------

@dataclass
class EdgeLayout:
    name: str
    src: np.ndarray
    dst: np.ndarray
    w: np.ndarray
    q_src: np.ndarray
    q_dst: np.ndarray

    def strides_ok(self) -> bool:
        return all(a.ndim == 1 for a in (self.src, self.dst, self.w,
                                         self.q_src, self.q_dst))


def dense_layout(ds: YardDataset) -> EdgeLayout:
    return EdgeLayout(
        name="dense-contiguous",
        src=np.ascontiguousarray(ds.src),
        dst=np.ascontiguousarray(ds.dst),
        w=np.ascontiguousarray(ds.w),
        q_src=np.ascontiguousarray(ds.q_src),
        q_dst=np.ascontiguousarray(ds.q_dst),
    )


def _reverse_logical_view(a: np.ndarray) -> np.ndarray:
    """Return a view whose logical index i equals a[i] but with a negative
    byte stride: store the reversed sequence contiguously, then reverse-view
    that backing buffer.  Size-1 arrays have no meaningful stride sign."""
    if a.shape[0] <= 1:
        return np.ascontiguousarray(a)
    backing = np.ascontiguousarray(a[::-1])
    view = backing[::-1]
    assert view.strides[0] < 0, view.strides
    # The view must present exactly the original logical sequence.
    assert np.array_equal(view, a)
    return view


def strided_reverse_layout(ds: YardDataset) -> EdgeLayout:
    return EdgeLayout(
        name="strided-reverse",
        src=_reverse_logical_view(ds.src),
        dst=_reverse_logical_view(ds.dst),
        w=_reverse_logical_view(ds.w),
        q_src=_reverse_logical_view(ds.q_src),
        q_dst=_reverse_logical_view(ds.q_dst),
    )


def initial_block_flags(ds: YardDataset) -> np.ndarray:
    return np.zeros(ds.m_edges, dtype=np.uint8)


def apply_round_flags(flags: np.ndarray, plan: RoundPlan) -> None:
    """Apply one round's unblock/block ops in place (canonical edge ids)."""
    if plan.unblock:
        flags[np.asarray(plan.unblock, dtype=np.int64)] = 0
    if plan.block:
        flags[np.asarray(plan.block, dtype=np.int64)] = 1
