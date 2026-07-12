"""Launcher for the provided verified HL-Gauss implementation.

The experiment imports /root/autodl-tmp/.autodl/hl_gauss.py directly. This
wrapper exists only so `python hl_gauss.py` runs the provided self-test from the
working directory without modifying or reimplementing the HL-Gauss math.
"""

from __future__ import annotations

import importlib.util
import runpy
from pathlib import Path


_SRC = Path(__file__).resolve().parent / ".autodl" / "hl_gauss.py"
if not _SRC.exists():
    raise FileNotFoundError(f"Expected verified HL-Gauss implementation at {_SRC}")

_SPEC = importlib.util.spec_from_file_location("provided_hl_gauss", _SRC)
if _SPEC is None or _SPEC.loader is None:
    raise RuntimeError(f"Could not load {_SRC}")
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)

HLGaussLoss = _MOD.HLGaussLoss

if __name__ == "__main__":
    runpy.run_path(str(_SRC), run_name="__main__")
