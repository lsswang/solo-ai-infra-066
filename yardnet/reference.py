"""
Pure-Python interpreter-standard path engine (the oracle).

This is the "解释器标准": a straightforward heap-Dijkstra implemented with
arbitrary-precision Python ints and the exact documented tie-break rule
(lexicographically smallest alphabetical-rank node sequence, then edge-id
sequence, among equal-total-cost paths).  The native extension must match its
outputs field-for-field with zero deviation.

It is also the "old pure-script batch" baseline used by the benchmark's
10x speedup comparison.
"""
from __future__ import annotations

import heapq
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .dataset import YardDataset
from .model import (Leg, PairResult, STATUS_NO_BACKUP, STATUS_NO_ROUTE,
                    STATUS_OK)

_INF = 10 ** 100  # far above any generated/regression path sum; Python ints
                  # themselves are arbitrary precision regardless of this sentinel.


class ReferenceEngine:
    """Pure-Python Dijkstra over the canonical dataset graph."""

    def __init__(self, ds: YardDataset):
        self.ds = ds
        self.n = ds.n_nodes
        self.m = ds.m_edges
        self.rank = [int(x) for x in ds.rank.tolist()]
        self.labels = ds.labels
        self.adj: List[List[Tuple[int, int, int]]] = [[] for _ in range(self.n)]
        src = ds.src
        dst = ds.dst
        w = ds.w
        for eid in range(self.m):
            self.adj[int(src[eid])].append((int(dst[eid]), int(w[eid]), eid))
        self.blocked = bytearray(self.m)

    # -- state -------------------------------------------------------------
    def set_block_flags(self, flags: np.ndarray) -> None:
        self.blocked = bytearray(np.ascontiguousarray(flags, dtype=np.uint8).tobytes())

    def block_edge_ids(self, ids: Sequence[int], value: int = 1) -> None:
        for e in ids:
            self.blocked[int(e)] = value

    # -- core search --------------------------------------------------------
    def solve(self, src: int, dst: int, forbid_edge: int = -1,
              with_paths: bool = True) -> Leg:
        n = self.n
        dist: List[int] = [_INF] * n
        parent: List[int] = [-1] * n
        pedge: List[int] = [-1] * n
        dist[src] = 0
        heap: List[Tuple[int, int]] = [(0, src)]

        while heap:
            d, u = heapq.heappop(heap)
            if d != dist[u]:
                continue
            if u == dst:
                break
            for v, wv, eid in self.adj[u]:
                if self.blocked[eid] or eid == forbid_edge:
                    continue
                nd = d + wv  # arbitrary-precision accumulation
                if nd < dist[v]:
                    dist[v] = nd
                    parent[v] = u
                    pedge[v] = eid
                    heapq.heappush(heap, (nd, v))
                elif nd == dist[v]:
                    # Deterministic equal-cost break: compare the full
                    # candidate rank/edge sequence against the incumbent.
                    if self._candidate_lex_smaller(
                            parent, pedge, self.rank, u, eid, v):
                        parent[v] = u
                        pedge[v] = eid

        if dist[dst] == _INF:
            return Leg(cost=0, status=STATUS_NO_ROUTE, first_edge=-1,
                       nnodes=0, nodes=None, edges=None)

        nodes: Optional[Tuple[int, ...]] = None
        edges: Optional[Tuple[int, ...]] = None
        first_edge = -1
        if with_paths:
            # Walk parent links from dst back to src, collecting the edge
            # entering each node (pedge[cur]); the root's pedge is the -1
            # sentinel and must not become a path edge (zero-length path).
            node_back: List[int] = []
            edge_back: List[int] = []
            cur = dst
            node_back.append(cur)
            while parent[cur] != -1:
                edge_back.append(pedge[cur])
                cur = parent[cur]
                node_back.append(cur)
            nodes = tuple(reversed(node_back))
            edges = tuple(reversed(edge_back))
            if edges:
                first_edge = edges[0]
        else:
            # Lightweight first-edge walk (same information the C scalar API
            # returns).
            cur = dst
            first_edge = pedge[dst]
            while parent[cur] != src and parent[cur] != -1:
                cur = parent[cur]
                first_edge = pedge[cur]

        return Leg(cost=dist[dst], status=STATUS_OK, first_edge=first_edge,
                   nnodes=len(nodes) if nodes is not None else self._count_chain(
                       parent, dst),
                   nodes=nodes, edges=edges)

    @staticmethod
    def _count_chain(parent: Sequence[int], dst: int) -> int:
        k = 1
        cur = dst
        while parent[cur] != -1:
            cur = parent[cur]
            k += 1
        return k

    @staticmethod
    def _candidate_lex_smaller(parent, pedge, rank, cand_u, cand_edge, v) -> bool:
        """True if candidate path (...cand_u -cand_edge-> v) is lex smaller
        than the incumbent path currently stored for v."""
        # Candidate backward chains.
        cn = [v, cand_u]
        ce = [cand_edge]
        cur = cand_u
        while parent[cur] != -1:
            p = parent[cur]
            cn.append(p)
            if pedge[cur] != -1:
                ce.append(pedge[cur])
            cur = p
        # Incumbent backward chains.
        inn = [v]
        ie = [pedge[v]]
        cur = parent[v]
        while cur != -1:
            inn.append(cur)
            if pedge[cur] != -1:
                ie.append(pedge[cur])
            cur = parent[cur]

        # Compare from the source side.
        for k in range(min(len(cn), len(inn))):
            ra = rank[cn[len(cn) - 1 - k]]
            rb = rank[inn[len(inn) - 1 - k]]
            if ra != rb:
                return ra < rb
        if len(cn) != len(inn):
            return len(cn) < len(inn)
        for k in range(min(len(ce), len(ie))):
            a = ce[len(ce) - 1 - k]
            b = ie[len(ie) - 1 - k]
            if a != b:
                return a < b
        if len(ce) != len(ie):
            return len(ce) < len(ie)
        return False  # identical sequence -> keep incumbent

    # -- paired solve -------------------------------------------------------
    def solve_pair(self, src: int, dst: int, gen: int = -1,
                   train_id: str = "", with_paths: bool = True) -> PairResult:
        primary = self.solve(src, dst, -1, with_paths=with_paths)
        if not primary.ok:
            backup = Leg(cost=0, status=STATUS_NO_ROUTE, first_edge=-1,
                         nnodes=0)
        else:
            # A non-empty primary forbids its first (bottleneck) edge; a
            # zero-length src==dst primary has no first edge, so the backup
            # is the same zero-length route (matches the native batch ABI).
            forbid = primary.first_edge if primary.nnodes >= 2 else -1
            backup = self.solve(src, dst, forbid, with_paths=with_paths)
            if backup.status == STATUS_NO_ROUTE and forbid >= 0:
                backup = Leg(cost=0, status=STATUS_NO_BACKUP,
                             first_edge=-1, nnodes=0)
        return PairResult(src=src, dst=dst, primary=primary, backup=backup,
                          gen=gen, train_id=train_id)

    def solve_pairs(self, q_src: Sequence[int], q_dst: Sequence[int],
                    gen: int = -1, with_paths: bool = True
                    ) -> List[PairResult]:
        out: List[PairResult] = []
        for s, d in zip(q_src, q_dst):
            out.append(self.solve_pair(int(s), int(d), gen=gen,
                                       with_paths=with_paths))
        return out
