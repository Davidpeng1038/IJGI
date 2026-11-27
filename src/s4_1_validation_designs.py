"""Section 4.1 - Table 4 (validation designs, five hubs) and Table 5 (master LOSAO table)."""
import numpy as np
import pandas as pd
from common import (F0, SPLIT_DATE, load, get_oof, folds, final20_date, pooled, by_area, macro, r2,
                    save_table, fmt, DATA)

DESIGNS_5 = [("random", "Random five-fold"), ("location", "Location-grouped five-fold"),
             ("block", "Spatial-block five-fold (≈1-km grid)"), ("temporal", "Temporal holdout (final 20%)"),
             ("temporal_may2024", "Temporal holdout (from May 2024)"), ("rolling", "Rolling origin (2018–2026)"),
             ("loco", "Leave-one-city-out"), ("losao", "LOSAO"), ("losao_future", "LOSAO + future period")]


def benchmark(d, design):
    """Station-area-mean benchmark: training mean of each area; overall training mean for unseen areas."""
    out = np.full(len(d), np.nan)
    for tr, te in folds(d, design):
        t = d.iloc[tr]
        means = t.groupby("station", observed=True).unit_price.mean()
        s = d.station.iloc[te].astype(str)
        out[te] = s.map(means).fillna(t.unit_price.mean()).values
    return out


def eval_set(d, design):
    if design == "temporal_may2024":
        return d.date >= pd.Timestamp("2024-05-01")
    return d.date >= final20_date(d)


def run_core():
    """Compute (and cache) all F0 out-of-fold predictions needed by Tables 4-5."""
    for design, _ in DESIGNS_5:
        get_oof("5", design, "F0", F0)
    for design in ["random", "temporal", "losao", "losao_future"]:
        get_oof("18", design, "F0", F0)


def table4(t5_macro):
    rows = []
    d0 = load("5")
    for design, label in DESIGNS_5:
        d = get_oof("5", design, "F0", F0)
        d["bench"] = benchmark(d0, design)[d0.row_id.searchsorted(d.row_id)]
        m = eval_set(d, design) & d.pred.notna()
        p = pooled(d[m])
        pb = pooled(d[m], "bench")
        mac = t5_macro.get(design)
        rows.append({"Validation design": label, "Pooled R²": fmt(p["R2"], 2), "Pooled MAPE": f"{p['MAPE']:.1f}%",
                     "Station-area-mean benchmark MAPE": f"{pb['MAPE']:.1f}%",
                     "Station-level macro-average R² / MAPE (Table 5)": "–" if mac is None else f"{fmt(mac['R2'], 2)} / {mac['MAPE']:.1f}%",
                     "n_eval": int(m.sum())})
    t = pd.DataFrame(rows)
    save_table(t, "Table04_validation_designs_5hubs",
               note="F0, fixed hyperparameters, predictions averaged over seeds 0 and 1; five hubs (n = 70,016, re-implemented "
                    "pipeline). Pooled metrics on transactions in the final 20% of the time span (from 9 Nov 2022) except the "
                    "May-2024 holdout. Benchmark = training mean of each station area (overall training mean for unseen areas).")
    return t


def master_rows(sample):
    d_all = load(sample)
    f20 = final20_date(d_all)
    rows, macros = [], {}
    for design, label in [("random", "Random five-fold"), ("losao", "LOSAO"), ("losao_future", "LOSAO + future")]:
        d = get_oof(sample, design, "F0", F0)
        if design == "losao_future":
            d = d[d.date >= SPLIT_DATE]
        t = by_area(d)
        m = macro(t)
        macros[design] = m
        rows.append({"Sample": "5 hubs" if sample == "5" else "18 areas", "Validation design": label,
                     "MAE (NT$/m²)": f"{m['MAE']:,.0f}", "MAPE (%)": f"{m['MAPE']:.1f}",
                     "Mean signed error (%)": fmt(m["bias"], 1, True), "Mean absolute signed error (%)": f"{m['abs_bias']:.1f}",
                     "Station-level R²": fmt(m["R2"], 2), "Pooled R², full period": fmt(pooled(d)["R2"], 2),
                     "Pooled R², final 20%": fmt(pooled(d[d.date >= f20])["R2"], 2)})
        t.to_csv(DATA / f"area_metrics_{sample}_{design}_F0.csv")
    return rows, macros


def table5():
    r5, m5 = master_rows("5")
    r18, m18 = master_rows("18")
    t = pd.DataFrame(r5 + r18)
    save_table(t, "Table05_master_LOSAO",
               note="Station-level metrics computed within each area then averaged. Mean signed error = mean of (pred − actual)/actual. "
                    "LOSAO + future evaluated on transactions after 9 Nov 2022. Pooled R² after pooling all held-out predictions.")
    return t, m5


if __name__ == "__main__":
    run_core()
    t5, m5 = table5()
    print(t5.to_string())
    print(table4(m5).to_string())
