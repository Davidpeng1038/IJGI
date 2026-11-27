"""Section 4.2 - Figure 3 (grouped SHAP), Table 6 (ablation, five hubs),
Table 7 (LOSAO by feature set) and Table 8 (routing experiment)."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (F0, F1, F2, DENS, BUILDING, STATION_ID, SEEDS, HUBS, AREAS, FEATURE_SETS, load, get_oof,
                    lgb_fit, final20_date, pooled, by_area, macro, r2, save_table, fmt, par, FIG, DATA,
                    plot_style, ORANGE, BLUE, GREY)

GROUPS = {"Station level": STATION_ID + DENS, "Transaction time": ["t"], "Distance to station": ["distance"],
          "Building attributes": BUILDING}
REPS = [("F0", "F0"), ("F0-dens", "F0 − commercial density"), ("F1", "F1 (no station identifiers)"),
        ("station_only", "Station name only")]


def grouped_shap(sample, fs, seed=0, n=5000):
    d = load(sample)
    feats = FEATURE_SETS[fs]
    m = lgb_fit(d[feats], d.unit_price.values, seed=seed)
    x = d.sample(n, random_state=42)[feats]
    contrib = m.booster_.predict(x, pred_contrib=True)[:, :-1]
    c = pd.DataFrame(contrib, columns=feats)
    grouped, indiv = {}, {}
    for g, cols in GROUPS.items():
        cols = [f for f in cols if f in feats]
        grouped[g] = np.abs(c[cols].sum(axis=1)).mean() if cols else 0.0
        indiv[g] = c[cols].abs().mean().sum() if cols else 0.0
    gs, is_ = pd.Series(grouped), pd.Series(indiv)
    return 100 * gs / gs.sum(), 100 * is_ / is_.sum()


def grouped_permutation(sample, n_rep=5):
    d = load(sample)
    cut = final20_date(d)
    tr, te = d[d.date < cut], d[d.date >= cut]
    out = {}
    ms = [lgb_fit(tr[F0], tr.unit_price.values, seed=s) for s in SEEDS]
    base = r2(te.unit_price, np.mean([m.predict(te[F0]) for m in ms], axis=0))
    rng = np.random.default_rng(42)
    for g, cols in GROUPS.items():
        drops = []
        for _ in range(n_rep):
            x = te[F0].copy()
            idx = rng.permutation(len(x))
            for c in cols:
                x[c] = x[c].values[idx]
            drops.append(base - r2(te.unit_price, np.mean([m.predict(x) for m in ms], axis=0)))
        out[g] = np.mean(drops)
    return pd.Series(out)


def figure3():
    plot_style()
    rows = []
    for sample in ("5", "18"):
        for fs, label in REPS:
            g, ind = grouped_shap(sample, fs)
            for grp in GROUPS:
                rows.append(dict(sample=sample, rep=label, group=grp, grouped_share=g[grp], individual_share=ind[grp]))
    res = pd.DataFrame(rows)
    perm = pd.DataFrame({s: grouped_permutation(s) for s in ("5", "18")}).rename(columns={"5": "5 hubs", "18": "18 areas"})
    res.to_csv(DATA / "fig3_grouped_shap.csv", index=False)
    save_table(perm.round(3).reset_index().rename(columns={"index": "Group"}), "TableS_grouped_permutation_importance",
               note="Drop in R² on the temporal holdout (final 20%) when the whole group is permuted; mean of five runs.")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    cols = {"Station level": ORANGE, "Transaction time": BLUE, "Distance to station": "#6AA84F", "Building attributes": GREY}
    for ax, sample, title in zip(axes, ("5", "18"), ("(a) Five hubs", "(b) 18 station areas")):
        sub = res[res["sample"] == sample]
        x = np.arange(len(REPS))
        wdt = 0.2
        for i, grp in enumerate(GROUPS):
            v = [sub[(sub.rep == lab) & (sub.group == grp)].grouped_share.iloc[0] for _, lab in REPS]
            b = ax.bar(x + (i - 1.5) * wdt, v, wdt, color=cols[grp], label=grp)
            for xi, vi in zip(x + (i - 1.5) * wdt, v):
                ax.text(xi, vi + 0.8, f"{vi:.0f}", ha="center", fontsize=6.5)
        ax.set_xticks(x, [lab.replace(" (", "\n(") for _, lab in REPS], fontsize=7.5)
        ax.set_title(title, loc="left")
        ax.set_ylim(0, 70)
    axes[0].set_ylabel("Grouped SHAP share (%)")
    axes[1].legend(fontsize=7.5, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "Figure03_grouped_shap.png", bbox_inches="tight")
    plt.close(fig)
    return res, perm


ABLATIONS = [("F0", "Full features (F0)", F0),
             ("ab_noid", "− Station identifiers (city, district, station name)", [f for f in F0 if f not in STATION_ID]),
             ("ab_nodens", "− Commercial density", [f for f in F0 if f not in DENS]),
             ("ab_nostation", "− Station-level variables (both groups above)", [f for f in F0 if f not in STATION_ID + DENS]),
             ("ab_nodist", "− Distance to station", [f for f in F0 if f != "distance"]),
             ("ab_notime", "− Transaction time", [f for f in F0 if f != "t"]),
             ("ab_nobuild", "− Building attributes", [f for f in F0 if f not in BUILDING])]
AB_DESIGNS = [("random", "Random five-fold"), ("block", "Spatial-block five-fold"), ("temporal", "Temporal holdout"),
              ("losao", "LOSAO"), ("losao_future", "LOSAO + future")]


def table6():
    d0 = load("5")
    f20 = final20_date(d0)
    rows = []
    for key, label, feats in ABLATIONS:
        row = {"Ablation setting": label}
        for design, dl in AB_DESIGNS:
            d = get_oof("5", design, key, feats)
            p = pooled(d[(d.date >= f20) & d.pred.notna()])
            row[dl] = f"{fmt(p['R2'], 2)} / {p['MAPE']:.1f}%"
        rows.append(row)
    t = pd.DataFrame(rows)
    save_table(t, "Table06_ablation_5hubs",
               note="Five hubs (n = 70,016). Each row removes the listed group from F0 and retrains; pooled R² / MAPE on the "
                    "final 20% of the time span; predictions averaged over two seeds.")
    return t


def table7():
    rows = []
    sets = [("F0", "F0 (all features)", F0), ("F0-dens", "F0 − commercial density", FEATURE_SETS["F0-dens"]),
            ("F1", "F1 (F0 − station identifiers)", F1), ("F2", "F2 (no station-level variables)", F2)]
    for sample in ("5", "18"):
        f20 = final20_date(load(sample))
        for key, label, feats in sets:
            d = get_oof(sample, "losao", key, feats)
            t = by_area(d)
            m = macro(t)
            rows.append({"Sample": "5 hubs" if sample == "5" else "18 areas", "Feature setting": label,
                         "Pooled R² (full period)": fmt(pooled(d)["R2"], 2),
                         "Pooled R² (final 20%)": fmt(pooled(d[d.date >= f20])["R2"], 2),
                         "Station-level mean R²": fmt(m["R2"], 2), "Station-level median R²": fmt(m["R2_median"], 2),
                         "Areas with R² ≤ 0": f"{m['n_R2_le0']}/{m['n']}", "Station-level mean MAPE (%)": f"{m['MAPE']:.1f}"})
            t.to_csv(DATA / f"area_metrics_{sample}_losao_{key}.csv")
    t = pd.DataFrame(rows)
    save_table(t, "Table07_LOSAO_by_feature_set")
    return t


def _routing_fold(args):
    sample, held = args
    d = load(sample)
    tr, te = d[d.station.astype(str) != held], d[d.station.astype(str) == held]
    models = [lgb_fit(tr[F0], tr.unit_price.values, seed=s) for s in SEEDS]
    pred = lambda x: np.mean([m.predict(x) for m in models], axis=0)
    base = pred(te[F0])
    dens = d.groupby("station", observed=True)[DENS].first()
    out = {}
    for other in tr.station.astype(str).unique():
        x = te[F0].copy()
        for c in DENS:
            x[c] = dens.loc[other, c]
        out[other] = 100 * np.mean(np.abs(pred(x) - base) / base)
    return held, out


def table8():
    rows = []
    for sample in ("5", "18"):
        d = load(sample)
        areas = HUBS if sample == "5" else AREAS
        dens = d.groupby("station", observed=True)[DENS].first()
        res = dict(par(_routing_fold, [(sample, h) for h in areas]))
        for h in areas:
            ch = pd.Series(res[h]).sort_values()
            others = dens.drop(index=h).dens500
            lo, hi = others.min(), others.max()
            v = dens.loc[h, "dens500"]
            rows.append({"Sample": sample, "Held-out area": h, "Commercial density, 500 m (per km²)": round(v),
                         "Training range, 500 m": f"{lo:.0f}–{hi:.0f}", "Out of range?": "Yes" if (v < lo or v > hi) else "No",
                         "Equivalent training area": ch.index[0], "Prediction change with equivalent area's values (%)": round(ch.iloc[0], 2),
                         "Next-nearest training area": ch.index[1], "Prediction change with next-nearest area's values (%)": round(ch.iloc[1], 2)})
    t = pd.DataFrame(rows)
    t5 = t[t.Sample == "5"].drop(columns="Sample")
    save_table(t5, "Table08_routing_experiment_5hubs",
               note="All features kept unchanged except the three commercial-density values, replaced with those of a training "
                    "area; change = mean absolute relative change in predictions. 0.00% means the model treats the held-out area "
                    "as that training area.")
    t18 = t[t.Sample == "18"].drop(columns="Sample")
    save_table(t18, "TableS_routing_experiment_18areas",
               note=f"Areas whose predictions change by < 0.5% with some training area's density: "
                    f"{int((t18['Prediction change with equivalent area\'s values (%)'] < 0.5).sum())} of 18.")
    return t5, t18


if __name__ == "__main__":
    import sys
    parts = sys.argv[1:] or ["t6", "t7", "t8", "f3"]
    if "t6" in parts:
        print(table6().to_string())
    if "t7" in parts:
        print(table7().to_string())
    if "t8" in parts:
        a, b = table8(); print(a.to_string()); print(b.to_string())
    if "f3" in parts:
        r, p = figure3(); print(r.pivot_table(index=["sample", "rep"], columns="group", values="grouped_share").round(1)); print(p)
