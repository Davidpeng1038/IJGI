"""Run every section script in manuscript order.

Usage:  python run_all.py            (all sections)
        python run_all.py 4.6 4.7    (selected sections)
Works from a terminal, Anaconda Prompt, or Spyder (%runfile).
Environment: SEEDS=0,1 (LightGBM seeds), N_JOBS=2 (parallel folds), MGWR_DRAWS=10.
Out-of-fold predictions are cached in data/predictions/; delete them to recompute.
"""
import importlib
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
SECTIONS = [
    ("3.1", "s3_1_study_area.py"),            # Table 2, Figure 1 (also builds data/transactions_clean.csv)
    ("2.3", "s2_3_table1.py"),                # Table 1
    ("3.4", "s3_4_s3_8_design_tables.py"),    # Table 3, Figure 2 (Section 3.8)
    ("4.1", "s4_1_validation_designs.py"),    # Tables 4-5
    ("4.2", "s4_2_attribution_ablation_routing.py"),  # Figure 3, Tables 6-8
    ("4.3", "s4_3_losao_18_california.py"),   # Tables 9-10
    ("4.4", "s4_4_node_place.py"),            # Table 11, Figure 4, Table 12
    ("4.5", "s4_5_applicability.py"),         # Table 13, Figure 5
    ("4.6", "s4_6_local_information.py"),     # Tables 14-17, Figure 6
    ("4.7", "s4_7_probe_threshold.py"),       # Tables 18-20, Figures 7-8
    ("4.8", "s4_8_spatial_baselines.py"),     # Table 21, Figure 9
    ("4.9", "s4_9_moran_mgwr.py"),            # Table 22, Figure 10
    ("4.10", "s4_10_robustness.py"),          # Tables 23-24
    ("S", "s_supp_s15_s16.py"),               # Supplementary Tables S15-S16
]
PACKAGES = {"numpy": "numpy", "pandas": "pandas", "scipy": "scipy", "sklearn": "scikit-learn",
            "statsmodels": "statsmodels", "matplotlib": "matplotlib", "lightgbm": "lightgbm",
            "joblib": "joblib", "openpyxl": "openpyxl", "pyproj": "pyproj",
            "global_land_mask": "global-land-mask", "adjustText": "adjustText", "mgwr": "mgwr"}
OPTIONAL = {"gpboost": "gpboost"}   # only the GPBoost row of Table 16


def preflight():
    missing = []
    for mod, pipname in PACKAGES.items():
        try:
            importlib.import_module(mod)
        except Exception:
            missing.append(pipname)
    if missing:
        sys.exit("Missing packages. Install them first:\n    pip install " + " ".join(missing))
    for mod, pipname in OPTIONAL.items():
        try:
            importlib.import_module(mod)
        except Exception:
            print(f"(optional) {pipname} not installed; the GPBoost row of Table 16 will be empty.")
    sys.path.insert(0, str(SRC))
    from common import missing_raw, RAW
    miss = missing_raw()
    if miss:
        lines = "\n".join(f"    {short:<18} (original file: {orig})" for short, orig in miss)
        sys.exit(f"Raw data files not found. Put them in\n    {RAW}\nunder either name:\n{lines}")


def run(script):
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    p = subprocess.run([sys.executable, script], cwd=SRC, env=env, capture_output=True,
                       text=True, encoding="utf-8", errors="replace")
    if p.stdout:
        print(p.stdout[-4000:], flush=True)
    if p.returncode != 0:
        print(p.stderr[-6000:], flush=True)
        raise SystemExit(f"\n{script} failed (exit code {p.returncode}); the error message is printed above.")


if __name__ == "__main__":
    preflight()
    want = {a for a in sys.argv[1:] if not a.startswith("-")}
    for sec, script in SECTIONS:
        if want and sec not in want:
            continue
        t = time.time()
        print(f"[{sec}] {script} ...", flush=True)
        run(script)
        print(f"[{sec}] done in {time.time() - t:.0f} s", flush=True)
    run("export_tables.py")
