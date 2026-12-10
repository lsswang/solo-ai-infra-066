"""Root pytest configuration: put the project root on sys.path and ensure
the native machine-code extension is built before the test session."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SO = ROOT / "yardnet" / "libyardcore.so"
CORE_SRC = ROOT / "native" / "yard_core.c"
CORE_H = ROOT / "native" / "yard_core.h"


def pytest_configure(config):
    newest = max(
        [p.stat().st_mtime for p in (CORE_SRC, CORE_H) if p.exists()] or [0]
    )
    if not SO.exists() or SO.stat().st_mtime < newest:
        proc = subprocess.run(["make"], cwd=str(ROOT),
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True)
        if proc.returncode != 0:
            raise RuntimeError("native build failed:\n" + proc.stdout)
