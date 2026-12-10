"""
yardnet — native-accelerated marshalling-yard routing + dispatch desk.

Public entry points:
    build_dataset()            deterministic 22k-node / 74.6k-edge network
    ReferenceEngine            pure-Python interpreter-standard oracle
    NativeEngine               compiled C11 machine-code core via ctypes
    DispatchDesk               throat-table + quota shunting signer
    run_verification()         the "three-sided" acceptance check
    run_benchmark()            five-run median hot benchmark
"""
from .dataset import (EdgeLayout, YardDataset, build_dataset,
                      dense_layout, strided_reverse_layout,
                      initial_block_flags, apply_round_flags,
                      N_NODES, M_EDGES, N_TRAINS, N_ROUNDS)
from .model import (Leg, PairResult, RoundPlan, Decision,
                    STATUS_OK, STATUS_NO_ROUTE, STATUS_NO_BACKUP)
from .reference import ReferenceEngine
from .dispatch import (DispatchDesk, TrainDelegation, ThroatClosureTable,
                      QuotaLedger, OrderArchive, ShuntingOrder,
                      ArchiveImmutableError)

__version__ = "1.0.0"

__all__ = [
    "build_dataset", "YardDataset", "EdgeLayout", "dense_layout",
    "strided_reverse_layout", "initial_block_flags", "apply_round_flags",
    "N_NODES", "M_EDGES", "N_TRAINS", "N_ROUNDS",
    "ReferenceEngine", "Leg", "PairResult", "RoundPlan", "Decision",
    "STATUS_OK", "STATUS_NO_ROUTE", "STATUS_NO_BACKUP",
    "DispatchDesk", "TrainDelegation", "ThroatClosureTable", "QuotaLedger",
    "OrderArchive", "ShuntingOrder", "ArchiveImmutableError",
    "__version__",
]

try:  # native extension is optional only for docs/CI static checks
    from .native import NativeEngine, native_version, native_available
    __all__ += ["NativeEngine", "native_version", "native_available"]
except Exception:  # pragma: no cover - built artifact expected in delivery
    NativeEngine = None  # type: ignore
    def native_version() -> str:  # type: ignore
        return "unavailable"
    def native_available() -> bool:  # type: ignore
        return False
