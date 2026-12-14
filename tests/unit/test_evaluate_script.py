"""Verify the reproducible sentiment evaluation script runs cleanly."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def test_evaluate_sentiment_script_runs() -> None:
    script = (
        Path(__file__).resolve().parent.parent.parent
        / "scripts"
        / "evaluate_sentiment.py"
    )
    proc = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "TF-IDF + LogReg" in proc.stdout
    assert "Majority Baseline" in proc.stdout
    assert "rating-derived weak labels" in proc.stdout
