"""SI252 V4. Offline experiments on the V3 public-history protocol."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "results-v3"
OUTPUT = ROOT / "results-v4"
CASES = {"high": (0.65, 0.95), "low": (0.90, 0.65), "boundary": (0.65, 0.80)}
