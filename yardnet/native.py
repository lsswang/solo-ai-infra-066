"""
ctypes binding to the compiled machine-code routing core
(``yardnet/libyardcore.so``, built from ``native/yard_core.c`` via Makefile).

The binding passes numpy buffer pointers **and byte strides** straight into C,
so both C-contiguous arrays and negative-stride reverse views are read with
zero copying of the edge/query payload.  The Python facade exposes the same
``solve_pair`` / ``solve_pairs`` surface as :mod:`yardnet.reference`.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

from .dataset import EdgeLayout, YardDataset, dense_layout, strided_reverse_layout
from .model import (Leg, PairResult, STATUS_NO_BACKUP, STATUS_NO_ROUTE,
                    STATUS_OK)

# Must mirror `typedef struct YardLeg` in native/yard_core.h (24 bytes).
LEG_DTYPE = np.dtype([
    ("cost", "<i8"),
    ("status", "<i4"),
    ("first_edge", "<i4"),
    ("nnodes", "<i4"),
    ("reserved", "<i4"),
])
assert LEG_DTYPE.itemsize == 24, LEG_DTYPE.itemsize

_HERE = Path(__file__).resolve().parent
_SO_CANDIDATES = [
    Path(os.environ.get("YARD_CORE_SO", "")) if os.environ.get("YARD_CORE_SO") else None,
    _HERE / "libyardcore.so",
    _HERE.parent / "native" / "libyardcore.so",
]


def _load_lib() -> ctypes.CDLL:
    last_err: Optional[Exception] = None
    for cand in _SO_CANDIDATES:
        if cand is None:
            continue
        try:
            lib = ctypes.CDLL(str(cand))
            _configure(lib)
            return lib
        except OSError as exc:  # pragma: no cover - build environment issue
            last_err = exc
    raise RuntimeError(
        "native routing library not found; run `make` in the project root "
        "to build yardnet/libyardcore.so"
    ) from last_err


def _configure(lib: ctypes.CDLL) -> None:
    lib.yard_core_version.restype = ctypes.c_char_p
    lib.yard_graph_new.restype = ctypes.c_void_p
    lib.yard_graph_new.argtypes = [
        ctypes.c_int32, ctypes.c_int32,
        ctypes.c_void_p, ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_int64,
    ]
    lib.yard_graph_free.argtypes = [ctypes.c_void_p]
    lib.yard_set_blocked_flags.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32]
    lib.yard_apply_edge_ops.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32]
    lib.yard_solve_one.restype = ctypes.c_int
    lib.yard_solve_one.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_void_p]
    lib.yard_solve_pairs_batch.restype = ctypes.c_int
    lib.yard_solve_pairs_batch.argtypes = [
        ctypes.c_void_p, ctypes.c_int32,
        ctypes.c_void_p, ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_void_p]
    lib.yard_graph_bytes.restype = ctypes.c_int64
    lib.yard_node_count.restype = ctypes.c_int32
    lib.yard_edge_count.restype = ctypes.c_int32


LIB = _load_lib()


def native_version() -> str:
    return LIB.yard_core_version().decode("ascii")


def native_available() -> bool:
    try:
        return bool(native_version())
    except Exception:
        return False


class NativeGraph:
    """Owns the C graph handle and the numpy arrays backing its pointers."""

    def __init__(self, n_nodes: int, layout: EdgeLayout,
                 rank: Optional[np.ndarray] = None):
        self.layout = layout  # keep arrays alive for the handle's lifetime
        self.n = int(n_nodes)
        m = int(layout.w.shape[0])
        rank_arr = np.ascontiguousarray(rank, dtype=np.int32) if rank is not None else None
        self._rank = rank_arr  # keep alive
        handle = LIB.yard_graph_new(
            n_nodes, m,
            layout.src.ctypes.data, layout.src.strides[0],
            layout.dst.ctypes.data, layout.dst.strides[0],
            layout.w.ctypes.data, layout.w.strides[0],
            rank_arr.ctypes.data if rank_arr is not None else None,
            rank_arr.strides[0] if rank_arr is not None else 0,
        )
        if not handle:
            raise RuntimeError("yard_graph_new failed (bad arrays/weights)")
        self._h = handle

    def close(self) -> None:
        if getattr(self, "_h", None):
            LIB.yard_graph_free(ctypes.c_void_p(self._h))
            self._h = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def set_block_flags(self, flags: np.ndarray) -> None:
        flags = np.asarray(flags, dtype=np.uint8)
        rc = LIB.yard_set_blocked_flags(
            ctypes.c_void_p(self._h), flags.ctypes.data,
            flags.strides[0], int(flags.shape[0]))
        if rc != 0:
            raise RuntimeError(f"yard_set_blocked_flags rc={rc}")

    def apply_ops(self, edge_ids: Sequence[int], values: Sequence[int]) -> None:
        ids = np.asarray(edge_ids, dtype=np.int32)
        vals = np.asarray(values, dtype=np.uint8)
        rc = LIB.yard_apply_edge_ops(
            ctypes.c_void_p(self._h), ids.ctypes.data, vals.ctypes.data,
            int(ids.shape[0]))
        if rc != 0:
            raise RuntimeError(f"yard_apply_edge_ops rc={rc}")

    def graph_bytes(self) -> int:
        return int(LIB.yard_graph_bytes(ctypes.c_void_p(self._h)))

    def solve_one(self, src: int, dst: int, forbid: int = -1
                  ) -> Leg:
        cap = self.n + 1
        leg = np.zeros(1, dtype=LEG_DTYPE)
        pn = np.empty(cap, dtype=np.int32)
        pe = np.empty(cap, dtype=np.int32)
        plen = np.zeros(1, dtype=np.int32)
        rc = LIB.yard_solve_one(
            ctypes.c_void_p(self._h), int(src), int(dst), int(forbid),
            leg.ctypes.data, pn.ctypes.data, pe.ctypes.data,
            cap, plen.ctypes.data)
        if rc == 2:
            raise ValueError(f"yard_solve_one bad argument src={src} dst={dst}")
        if rc == 3:
            raise OverflowError("native path accumulation overflow")
        row = leg[0]
        status = int(row["status"])
        if status == STATUS_OK:
            nn = int(row["nnodes"])
            ne = nn - 1
            return Leg(
                cost=int(row["cost"]), status=STATUS_OK,
                first_edge=int(row["first_edge"]), nnodes=nn,
                nodes=tuple(int(x) for x in pn[:nn]),
                edges=tuple(int(x) for x in pe[:ne]),
            )
        return Leg(cost=0, status=status, first_edge=-1, nnodes=0)

    def solve_pairs_batch(self, q_src: np.ndarray, q_dst: np.ndarray
                          ) -> tuple[np.ndarray, np.ndarray]:
        """Hot batch ABI: returns two LEG_DTYPE structured arrays."""
        q = int(q_src.shape[0])
        p = np.zeros(q, dtype=LEG_DTYPE)
        b = np.zeros(q, dtype=LEG_DTYPE)
        rc = LIB.yard_solve_pairs_batch(
            ctypes.c_void_p(self._h), q,
            q_src.ctypes.data, q_src.strides[0],
            q_dst.ctypes.data, q_dst.strides[0],
            p.ctypes.data, b.ctypes.data)
        if rc == 2:
            raise ValueError("yard_solve_pairs_batch bad query")
        if rc == 3:
            raise OverflowError("native batch accumulation overflow")
        return p, b


class NativeEngine:
    """Engine facade with the same paired API as ReferenceEngine."""

    def __init__(self, ds: YardDataset, layout: EdgeLayout):
        self.ds = ds
        self.layout = layout
        self.graph = NativeGraph(ds.n_nodes, layout, rank=ds.rank)
        self.m = ds.m_edges
        self.n = ds.n_nodes

    @classmethod
    def for_layout(cls, ds: YardDataset, layout_name: str = "dense") -> "NativeEngine":
        if layout_name in ("dense", "dense-contiguous", "contiguous"):
            layout = dense_layout(ds)
        elif layout_name in ("strided", "reverse", "strided-reverse"):
            layout = strided_reverse_layout(ds)
        else:
            raise ValueError(f"unknown layout {layout_name!r}")
        return cls(ds, layout)

    def close(self) -> None:
        self.graph.close()

    def __enter__(self) -> "NativeEngine":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def set_block_flags(self, flags: np.ndarray) -> None:
        self.graph.set_block_flags(flags)

    def block_edge_ids(self, ids: Sequence[int], value: int = 1) -> None:
        self.graph.apply_ops(ids, [value] * len(ids))

    # -- full-path paired solve (verification / per-train diagnostics) ------
    def solve_pair_full(self, src: int, dst: int, gen: int = -1,
                        train_id: str = "") -> PairResult:
        primary = self.graph.solve_one(src, dst, -1)
        if not primary.ok:
            backup = Leg(cost=0, status=STATUS_NO_ROUTE, first_edge=-1,
                         nnodes=0)
        else:
            # Same rule as yard_solve_pairs_batch: forbid the primary first
            # edge only for a non-empty path; src==dst is a zero-length leg.
            forbid = primary.first_edge if primary.nnodes >= 2 else -1
            raw_backup = self.graph.solve_one(src, dst, forbid)
            if raw_backup.status == STATUS_NO_ROUTE and forbid >= 0:
                backup = Leg(cost=0, status=STATUS_NO_BACKUP,
                             first_edge=-1, nnodes=0)
            else:
                backup = raw_backup
        return PairResult(src=src, dst=dst, primary=primary, backup=backup,
                          gen=gen, train_id=train_id)

    def solve_pairs_full(self, q_src: Sequence[int], q_dst: Sequence[int],
                          gen: int = -1) -> List[PairResult]:
        return [self.solve_pair_full(int(s), int(d), gen=gen)
                for s, d in zip(q_src, q_dst)]

    # -- hot scalar batch (benchmark / dispatch ingestion) ------------------
    def solve_pairs(self, q_src: Sequence[int], q_dst: Sequence[int],
                    gen: int = -1, train_ids: Optional[Sequence[str]] = None
                    ) -> List[PairResult]:
        qs = np.asarray(q_src, dtype=np.int32)
        qd = np.asarray(q_dst, dtype=np.int32)
        p_arr, b_arr = self.graph.solve_pairs_batch(qs, qd)
        results: List[PairResult] = []
        for i in range(qs.shape[0]):
            pr = p_arr[i]
            br = b_arr[i]
            pstatus = int(pr["status"])
            primary = Leg(
                cost=int(pr["cost"]), status=pstatus,
                first_edge=int(pr["first_edge"]),
                nnodes=int(pr["nnodes"]))
            bstatus = int(br["status"])
            backup = Leg(
                cost=int(br["cost"]), status=bstatus,
                first_edge=int(br["first_edge"]),
                nnodes=int(br["nnodes"]))
            results.append(PairResult(
                src=int(qs[i]), dst=int(qd[i]), primary=primary,
                backup=backup, gen=gen,
                train_id=train_ids[i] if train_ids is not None else ""))
        return results
