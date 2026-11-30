"""Reproduce every number, table and figure in the report.

    python run_all.py

Steps run in order and each step's console output is saved to
results/logs/<step>.txt. Total runtime is a few minutes on a laptop.
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / "results" / "logs"
STEPS = [
    ("00_checks", "tests/test_imputers.py"),
    ("01_e1_reconstruction", "src/e1_reconstruction.py"),
    ("02_eda", "src/eda.py"),
    ("03_e2_classification", "src/e2_classification.py"),
    ("04_e3_indicators", "src/e3_indicators.py"),
    ("05_e4_feature_selection", "src/e4_feature_selection.py"),
]


def main():
    LOGS.mkdir(parents=True, exist_ok=True)
    for name, script in STEPS:
        t0 = time.time()
        print(f"[{name}] running {script} ...", flush=True)
        proc = subprocess.run([sys.executable, script], cwd=ROOT, capture_output=True, text=True)
        text = proc.stdout + ("\n[stderr]\n" + proc.stderr if proc.stderr.strip() else "")
        (LOGS / f"{name}.txt").write_text(text.replace(str(ROOT), "."), encoding="utf-8")
        status = "ok" if proc.returncode == 0 else f"FAILED (exit {proc.returncode})"
        print(f"[{name}] {status} in {time.time() - t0:.1f}s", flush=True)
        if proc.returncode != 0:
            print(proc.stderr[-2000:])
            sys.exit(proc.returncode)
    print("All steps finished. See results/tables, results/figures, results/metrics and results/logs.")


if __name__ == "__main__":
    main()
