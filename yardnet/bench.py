"""
Hot benchmark for the ai-infra-066 acceptance.

Methodology (matches the task contract):
  * Fixed scale: 22,000 nodes / 74,600 edges / 1,600 train delegations,
    each solved as primary + backup (3,200 Dijkstra searches) across eight
    batch block/release rounds (200 delegations per round).
  * Single thread; every pass replays all eight refresh rounds, crosses the
    Python<->native boundary through ctypes for the batch ABI, and runs the
    dispatch desk verdict + quota allocation for all 1,600 delegations
    ("算入跨界与落单").
  * Five full passes per layout; the reported number is the median.
  * Both layouts are measured: C-contiguous dense arrays and negative-stride
    reverse views.
  * The pure-Python interpreter-standard engine is timed on the identical
    workload as the "old script" baseline (one pass; its five-run median is
    optional via --script-runs).
  * Timing is split into blockage refresh/sync, path computation and dispatch.
  * Peak RSS is reported (Linux ru_maxrss / VmRSS).

Run:  python -m yardnet.bench [--passes 5] [--script-runs 1] [--json PATH]
"""
from __future__ import annotations

import argparse
import json
import resource
import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

import numpy as np

from .dataset import (N_TRAINS, N_ROUNDS, build_dataset,
                      initial_block_flags, apply_round_flags)
from .dispatch import DispatchDesk, TrainDelegation, ThroatClosureTable
from .native import NativeEngine, native_version
from .reference import ReferenceEngine

PASS_LIMIT_SECONDS = 2.5
SPEEDUP_MIN = 10.0
RSS_LIMIT_MB = 120.0


@dataclass
class PassTiming:
    total_s: float
    refresh_s: float
    solve_s: float
    dispatch_s: float
    decisions: int
    dispatched: int
    held: int
    rejected: int


def _make_desk(ds) -> DispatchDesk:
    # Generous per-yard traction quota for the scale hot path; the dedicated
    # desk scenario in verify.py exercises exhaustion.
    return DispatchDesk(
        home_yard=ds.home_yard,
        quota_capacities=[4000] * 8,
        yard_names=list("ABCDEFGH"),
        throat=ThroatClosureTable(),
    )


def run_native_pass(ds, engine: NativeEngine, pass_index: int,
                    include_dispatch: bool = True) -> PassTiming:
    flags = initial_block_flags(ds)
    desk = _make_desk(ds) if include_dispatch else None

    t_total0 = time.perf_counter()
    t_refresh = 0.0
    t_solve = 0.0
    t_dispatch = 0.0
    n_dec = n_disp = n_held = n_rej = 0

    for r, plan in enumerate(ds.rounds):
        tr0 = time.perf_counter()
        apply_round_flags(flags, plan)
        engine.set_block_flags(flags)  # includes C-side slot-flag rebuild
        t_refresh += time.perf_counter() - tr0

        _idx, qs, qd = ds.round_queries(r)
        ts0 = time.perf_counter()
        results = engine.solve_pairs(qs, qd, gen=r)
        t_solve += time.perf_counter() - ts0

        if desk is not None:
            td0 = time.perf_counter()
            delegations = [
                TrainDelegation(f"HOT-{pass_index:02d}-R{r}-{i:03d}",
                                results[i], current_gen=r)
                for i in range(len(results))
            ]
            decisions = desk.decide_batch(delegations)
            t_dispatch += time.perf_counter() - td0
            n_dec += len(decisions)
            for d in decisions:
                if d.verdict.startswith("DISPATCH"):
                    n_disp += 1
                elif d.verdict == "HOLD_QUOTA" or d.verdict == "HOLD_STALE_GRAPH":
                    n_held += 1
                elif d.verdict == "REJECT_NO_ROUTE":
                    n_rej += 1

    total = time.perf_counter() - t_total0
    return PassTiming(total, t_refresh, t_solve, t_dispatch,
                      n_dec, n_disp, n_held, n_rej)


def native_hot_benchmark(ds, passes: int = 5,
                         layouts: Optional[List[str]] = None) -> Dict[str, dict]:
    layouts = layouts or ["dense", "strided"]
    out: Dict[str, dict] = {}
    for layout_name in layouts:
        engine = NativeEngine.for_layout(ds, layout_name)
        try:
            # One untimed warmup pass (first-touch / lazy caches) — the five
            # measured passes below are exactly the "跑满五趟取中值".
            run_native_pass(ds, engine, 0)
            timings: List[PassTiming] = []
            for p in range(1, passes + 1):
                timings.append(run_native_pass(ds, engine, p))
            totals = sorted(t.total_s for t in timings)
            median_total = totals[len(totals) // 2]
            out[layout_name] = {
                "native_version": native_version(),
                "passes": [asdict(t) for t in timings],
                "median_total_s": median_total,
                "min_total_s": totals[0],
                "max_total_s": totals[-1],
                "median_refresh_s": float(np.median([t.refresh_s for t in timings])),
                "median_solve_s": float(np.median([t.solve_s for t in timings])),
                "median_dispatch_s": float(np.median([t.dispatch_s for t in timings])),
                "decisions_per_pass": timings[0].decisions,
                "dispatched_per_pass": timings[0].dispatched,
            }
        finally:
            engine.close()
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out["_rss_peak_mb"] = round(rss_kb / 1024.0, 1)
    try:
        with open("/proc/self/status", "r", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    out["_rss_current_mb"] = round(int(line.split()[1]) / 1024.0, 1)
                    break
    except OSError:
        pass
    return out


def run_script_pass(ds, ref: ReferenceEngine, pass_index: int,
                    with_paths: bool = True) -> PassTiming:
    flags = initial_block_flags(ds)
    t0 = time.perf_counter()
    t_refresh = 0.0
    t_solve = 0.0
    n_dec = 0
    for r, plan in enumerate(ds.rounds):
        tr0 = time.perf_counter()
        apply_round_flags(flags, plan)
        ref.set_block_flags(flags)
        t_refresh += time.perf_counter() - tr0
        _idx, qs, qd = ds.round_queries(r)
        ts0 = time.perf_counter()
        results = ref.solve_pairs(qs, qd, gen=r, with_paths=with_paths)
        t_solve += time.perf_counter() - ts0
        n_dec += len(results)
    total = time.perf_counter() - t0
    return PassTiming(total, t_refresh, t_solve, 0.0, n_dec, n_dec, 0, 0)


def script_hot_benchmark(ds, runs: int = 1) -> dict:
    ref = ReferenceEngine(ds)
    timings = [run_script_pass(ds, ref, p) for p in range(runs)]
    totals = sorted(t.total_s for t in timings)
    return {
        "engine": "pure-python-interpreter-standard",
        "runs": [asdict(t) for t in timings],
        "median_total_s": totals[len(totals) // 2],
        "median_refresh_s": float(np.median([t.refresh_s for t in timings])),
        "median_solve_s": float(np.median([t.solve_s for t in timings])),
    }


def evaluate_gates(native: Dict[str, dict], script: dict) -> Dict[str, dict]:
    gates = {}
    script_s = script["median_total_s"]
    for name in ("dense", "strided"):
        nb = native[name]
        med = nb["median_total_s"]
        speedup = script_s / med
        gates[name] = {
            "median_total_s": round(med, 4),
            "limit_s": PASS_LIMIT_SECONDS,
            "under_2_5s": med <= PASS_LIMIT_SECONDS,
            "script_median_s": round(script_s, 3),
            "speedup_vs_script": round(speedup, 2),
            "speedup_min": SPEEDUP_MIN,
            "ten_x": speedup >= SPEEDUP_MIN,
            "refresh_s": round(nb["median_refresh_s"], 4),
            "solve_s": round(nb["median_solve_s"], 4),
            "dispatch_s": round(nb["median_dispatch_s"], 4),
        }
    rss = native.get("_rss_peak_mb")
    gates["memory"] = {
        "peak_rss_mb": rss,
        "limit_mb": RSS_LIMIT_MB,
        "under_120mb": (rss is not None and rss <= RSS_LIMIT_MB),
        "current_rss_mb": native.get("_rss_current_mb"),
    }
    gates["all_pass"] = all(
        g["under_2_5s"] and g["ten_x"] for k, g in gates.items()
        if k in ("dense", "strided")) and gates["memory"]["under_120mb"]
    return gates


def format_report(native: Dict[str, dict], script: dict, gates: dict) -> str:
    lines = []
    lines.append("=" * 78)
    lines.append("YARDNET HOT BENCHMARK  "
                 f"N={N_TRAINS} trains x2 legs, 8 rounds, "
                 f"ds={22000} nodes / {74600} edges, single thread")
    lines.append("=" * 78)
    lines.append(f"native core: {native['dense']['native_version']}")
    lines.append(f"script baseline median: {script['median_total_s']:.3f} s "
                 f"(solve {script['median_solve_s']:.3f}, "
                 f"refresh {script['median_refresh_s']:.4f})")
    for name, label in (("dense", "CONTIGUOUS DENSE"),
                        ("strided", "STRIDED REVERSE VIEW")):
        g = gates[name]
        nb = native[name]
        lines.append("-" * 78)
        lines.append(f"[{label}] median {g['median_total_s']:.3f} s "
                     f"(min {nb['min_total_s']:.3f}, max {nb['max_total_s']:.3f})")
        lines.append(f"    split medians: refresh {g['refresh_s']*1000:7.1f} ms | "
                     f"path compute {g['solve_s']:6.3f} s | "
                     f"dispatch/落单 {g['dispatch_s']*1000:7.1f} ms")
        lines.append(f"    5 pass totals: "
                     f"{[round(t['total_s'], 3) for t in nb['passes']]}")
        lines.append(f"    vs script speedup = {g['speedup_vs_script']:.2f}x "
                     f"(need >= {SPEEDUP_MIN:.0f}x)  "
                     f"<= {PASS_LIMIT_SECONDS}s: {g['under_2_5s']}  "
                     f">=10x: {g['ten_x']}")
    m = gates["memory"]
    lines.append("-" * 78)
    lines.append(f"memory peak RSS {m['peak_rss_mb']} MB "
                 f"(current {m.get('current_rss_mb')} MB), limit "
                 f"{m['limit_mb']} MB -> {m['under_120mb']}")
    lines.append("=" * 78)
    lines.append("GATE: " + ("PASS ✅" if gates["all_pass"] else "FAIL ❌"))
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="yardnet hot benchmark")
    ap.add_argument("--passes", type=int, default=5)
    ap.add_argument("--script-runs", type=int, default=1)
    ap.add_argument("--json", default="")
    ap.add_argument("--script-only", action="store_true",
                    help="run only the pure-Python baseline and emit JSON")
    args = ap.parse_args(argv)

    ds = build_dataset()

    if args.script_only:
        script = script_hot_benchmark(ds, runs=args.script_runs)
        print(json.dumps(script, indent=2))
        return 0

    native = native_hot_benchmark(ds, passes=args.passes)
    script = script_hot_benchmark(ds, runs=args.script_runs)
    gates = evaluate_gates(native, script)
    report = format_report(native, script, gates)
    print(report)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump({"native": native, "script": script, "gates": gates},
                      fh, indent=2, ensure_ascii=False)
        print(f"wrote {args.json}")
    return 0 if gates["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
