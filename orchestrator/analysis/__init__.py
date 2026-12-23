"""Feedback value, resource frontiers and decision loss decomposition."""

from orchestrator import RESULTS, ROOT

CACHE = RESULTS / "benchmarks"
OUTPUT = RESULTS / "analysis"
CASES = {"high": (0.65, 0.95), "low": (0.90, 0.65), "boundary": (0.65, 0.80)}
