"""Section 4.7 - Table 18 (null distribution of the probe), Figure 7 (probe vs actual bias),
Table 19 and Figure 8 (probe threshold), Table 20 (probe sampling schemes)."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr
from common import (F0, AREAS, SPLIT_DATE, SEEDS, DATA, FIG, load, get_oof, fit_predict, area_metrics, par,
                    save_table, fmt, plot_style, ORANGE, BLUE, GREY)

TAUS = [0, 5, 10, 15, 20, 25, 30, 35, 40, 50, 60]


def base_preds():
    return get_oof("18", "losao_future", "F0", F0)


def probe_most_recent(b, s, k=30):
    g = b[(b.station.astype(str) == s) & (b.date < SPLIT_DATE)].sort_values(["date", "row_id"]).tail(k)
    return 100 * np.mean((g.pred - g.unit_price) / g.unit_price), g


def _null(s):
    d = load("18")
    pre = d[d.date < SPLIT_DATE]
    probe = pre[pre.station.astype(str) == s].sort_values(["date", "row_id"]).tail(30)
    tr = pre[~pre.row_id.isin(probe.row_id)]
    p = fit_predict(tr, probe, F0)
    return s, 100 * np.mean((p - probe.unit_price.values) / probe.unit_price.values)


def post_split_status():
    """Per-area post-split uncalibrated metrics and failure flags (revised and earlier criteria)."""
    cal = pd.read_csv(DATA / "calibration_area_metrics_18.csv")
    u = cal[(cal.method == "F0_uncal") & (cal.k == 0)].set_index("station").reindex(AREAS)
    w100 = cal[(cal.method == "wr") & (cal.k == 100)].set_index("station").reindex(AREAS)
    w30 = cal[(cal.method == "wr") & (cal.k == 30)].set_index("station").reindex(AREAS)
    lm = cal[(cal.method == "local_mean") & (cal.k == 0)].set_index("station").reindex(AREAS)  # training-mean benchmark
    rnd = pd.read_csv(DATA / "area_metrics_18_random_F0.csv", index_col=0).reindex(AREAS)
    st = pd.DataFrame({"post_bias": u.bias, "uncal_MAPE": u.MAPE, "R2": u.R2, "wr100_MAPE": w100.MAPE, "wr30_MAPE": w30.MAPE,
                       "bench_MAPE": lm.MAPE, "rand_MAPE": rnd.MAPE})
    st["fail_rev"] = (st.post_bias.abs() >= 10) | (st.uncal_MAPE / st.rand_MAPE >= 2)
    st["fail_early"] = (st.R2 <= 0) | (st.uncal_MAPE >= st.bench_MAPE)
    return st


def table18():
    p = DATA / "probe_null.csv"
    if p.exists():
        null = pd.read_csv(p, index_col=0).null_probe
    else:
        null = pd.Series(dict(par(_null, AREAS)), name="null_probe")
        null.to_frame().to_csv(p)
    b = base_preds()
    st = post_split_status()
    st["null_probe"] = null.reindex(AREAS)
    st["probe"] = [probe_most_recent(b, s)[0] for s in AREAS]
    # probe variability: 20 random draws of 30 from the last 12 months
    rng = np.random.default_rng(42)
    sds, draws = {}, {}
    for s in AREAS:
        g = b[(b.station.astype(str) == s) & (b.date < SPLIT_DATE) & (b.date >= SPLIT_DATE - pd.DateOffset(months=12))]
        vals = []
        for _ in range(20):
            x = g.sample(min(30, len(g)), random_state=int(rng.integers(1e9)))
            vals.append(100 * np.mean((x.pred - x.unit_price) / x.unit_price))
        sds[s], draws[s] = np.std(vals, ddof=1), vals
    st["probe_random12_mean"] = pd.Series({s: np.mean(v) for s, v in draws.items()})
    st["probe_random12_sd"] = pd.Series(sds)
    # 10-transaction probe direction agreement
    st["probe10"] = [probe_most_recent(b, s, 10)[0] for s in AREAS]
    st.to_csv(DATA / "probe_threshold_inputs.csv")
    left, right = AREAS[:8], AREAS[8:]
    rows = []
    for i in range(max(len(left), len(right))):
        row = {}
        for side, lst in (("", left), (" ", right)):
            if i < len(lst):
                s = lst[i]
                row.update({f"Area{side}": s, f"Null probe{side}": fmt(st.null_probe[s], 1, True),
                            f"LOSAO probe{side}": fmt(st.probe[s], 1, True), f"Post-split bias{side}": fmt(st.post_bias[s], 1, True)})
            else:
                row.update({f"Area{side}": "–", f"Null probe{side}": "–", f"LOSAO probe{side}": "–", f"Post-split bias{side}": "–"})
        rows.append(row)
    an = st.null_probe.abs()
    r = pearsonr(st.probe, st.post_bias)[0]
    note = (f"Null |probe|: median {an.median():.1f}%, 95th percentile {an.quantile(0.95):.1f}%, max {an.max():.1f}%. "
            f"Probe vs post-split bias r = {r:.3f}; direction agreement {100 * np.mean(np.sign(st.probe) == np.sign(st.post_bias)):.0f}%; "
            f"mean |difference| {np.mean(np.abs(st.probe - st.post_bias)):.1f} pp. |LOSAO probe| > null 95th percentile in "
            f"{int((st.probe.abs() > an.quantile(0.95)).sum())}/18 areas. Median SD of 20 random 12-month probes "
            f"{st.probe_random12_sd.median():.1f} pp (range {st.probe_random12_sd.min():.0f}–{st.probe_random12_sd.max():.0f}). "
            f"10-transaction probe direction agreement {100 * np.mean(np.sign(st.probe10) == np.sign(st.post_bias)):.0f}%.")
    save_table(pd.DataFrame(rows), "Table18_probe_null_distribution", note=note)
    return st, note


def figure7(st):
    plot_style()
    ca = pd.read_csv(DATA / "california_calibration_ca_F0_noinc.csv")
    ca = ca[ca.k == 30].groupby("region")[["probe", "actual"]].mean()
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, x, y, labels, title in ((axes[0], st.probe, st.post_bias, st.index, "(a) Taiwan, 18 station areas"),
                                    (axes[1], ca.probe, ca.actual, [f"R{i}" for i in ca.index], "(b) California, 12 regions")):
        ax.scatter(x, y, s=30, c=BLUE, edgecolor="k", lw=0.4, zorder=3)
        lim = [min(x.min(), y.min()) - 8, max(x.max(), y.max()) + 8]
        ax.plot(lim, lim, ls="--", c=GREY, lw=0.9)
        ax.axhline(0, c="#ddd", lw=0.6); ax.axvline(0, c="#ddd", lw=0.6)
        from adjustText import adjust_text
        texts = [ax.text(xi, yi, l, fontsize=6.5) for xi, yi, l in zip(x, y, labels)]
        adjust_text(texts, x=np.asarray(x), y=np.asarray(y), ax=ax, expand=(1.2, 1.4),
                    arrowprops=dict(arrowstyle="-", color="#999", lw=0.4))
        ax.set_xlim(lim); ax.set_ylim(lim)
        ax.text(0.03, 0.95, f"r = {pearsonr(x, y)[0]:.3f}", transform=ax.transAxes, va="top", fontsize=8)
        ax.set_xlabel("Probe bias, 30 transactions (%)"); ax.set_title(title, loc="left")
    axes[0].set_ylabel("Post-split level bias (%)"); axes[1].set_ylabel("Bias on remaining block groups (%)")
    fig.tight_layout()
    fig.savefig(FIG / "Figure07_probe_vs_actual_bias.png", bbox_inches="tight")
    plt.close(fig)


def apply_tau(st, tau, probe_col="probe", fail_col="fail_rev"):
    cal = st[probe_col].abs() > tau
    mape = np.where(cal, st.wr100_MAPE, st.uncal_MAPE)
    f = st[fail_col]
    return dict(n_cal=int(cal.sum()), sens=(cal & f).sum() / f.sum(), spec=(~cal & ~f).sum() / (~f).sum(),
                mean=np.mean(mape), max=np.max(mape), missed=int((~cal & f).sum()), fa=int((cal & ~f).sum()),
                missed_names=list(st.index[~cal & f]), fa_names=list(st.index[cal & ~f]))


def table19(st):
    rows = []
    for tau in TAUS + ["Never"]:
        r = apply_tau(st, np.inf if tau == "Never" else tau)
        rows.append({"τ": tau if tau == "Never" else f"{tau}%", "Areas calibrated": r["n_cal"], "Sensitivity": round(r["sens"], 2),
                     "Specificity": round(r["spec"], 2), "Mean MAPE (%)": round(r["mean"], 1), "Maximum MAPE (%)": round(r["max"], 1),
                     "Failing areas missed / false alarms": f"{r['missed']} / {r['fa']}"})
    # nested leave-one-station-out selection of tau
    grid = np.arange(0, 61, 1)
    chosen, nested = [], []
    for s in AREAS:
        o = st.drop(index=s)
        best = grid[np.argmin([apply_tau(o, t)["mean"] for t in grid])]
        chosen.append(best)
        nested.append(st.wr100_MAPE[s] if abs(st.probe[s]) > best else st.uncal_MAPE[s])
    # identifiable range: minimum misclassification
    cand = np.unique(np.r_[0, np.sort(st.probe.abs().values)])
    mis = pd.Series({t: apply_tau(st, t - 1e-9)["missed"] + apply_tau(st, t - 1e-9)["fa"] for t in np.r_[cand, cand.max() + 1]})
    e20 = apply_tau(st, 20, fail_col="fail_early")
    gain = st.uncal_MAPE - st.wr30_MAPE
    sp = spearmanr(st.probe.abs(), gain)
    r20 = apply_tau(st, 20)
    note = (f"Failure on the post-split period, revised criterion ({int(st.fail_rev.sum())}/18 fail; earlier criterion "
            f"{int(st.fail_early.sum())}/18). At τ = 20%: missed {r20['missed_names']}, false alarms {r20['fa_names']}; earlier-criterion "
            f"sensitivity {e20['sens']:.2f}, specificity {e20['spec']:.2f}. Nested LOSO selection of τ (grid 0–60%): chosen values "
            f"{pd.Series(chosen).value_counts().to_dict()}, nested mean MAPE {np.mean(nested):.1f}%. Minimum misclassification "
            f"{int(mis.min())} at |probe| cut-points {sorted(np.round(mis[mis == mis.min()].index, 1).tolist())}. Spearman(|probe|, "
            f"calibration gain at k = 30) = {sp.correlation:.2f} (p = {sp.pvalue:.3f}).")
    save_table(pd.DataFrame(rows), "Table19_probe_threshold", note=note)
    return pd.DataFrame(rows), note


def figure8(st):
    plot_style()
    grid = np.arange(0, 61, 1)
    res = [apply_tau(st, t) for t in grid]
    rese = [apply_tau(st, t, fail_col="fail_early") for t in grid]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    axes[0].plot(grid, [r["mean"] for r in res], c=BLUE, label="Mean MAPE")
    axes[0].plot(grid, [r["max"] for r in res], c=BLUE, ls=":", label="Maximum MAPE")
    axes[0].axhline(st.uncal_MAPE.mean(), ls="--", c=GREY, lw=0.9, label="No calibration (mean)")
    axes[0].set_xlabel("Probe threshold τ (%)"); axes[0].set_ylabel("Post-split MAPE (%)")
    axes[0].legend(frameon=False, fontsize=7.5)
    axes[1].step(grid, [r["sens"] for r in rese], where="post", c=BLUE, label="Sensitivity")
    axes[1].step(grid, [r["spec"] for r in rese], where="post", c=ORANGE, label="Specificity")
    axes[1].set_xlabel("Probe threshold τ (%)"); axes[1].set_ylabel("Earlier criterion")
    axes[1].set_ylim(-0.03, 1.05); axes[1].legend(frameon=False, fontsize=7.5)
    for ax, t in zip(axes, ("(a)", "(b)")):
        ax.axvline(20, c=ORANGE, lw=1.2, alpha=0.8)
        ax.set_title(t, loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "Figure08_probe_threshold_sensitivity.png", bbox_inches="tight")
    plt.close(fig)


def table20(st):
    b = base_preds()
    d = b[b.date < SPLIT_DATE]
    schemes = {}
    schemes["30 most recent"] = [pd.Series({s: probe_most_recent(b, s)[0] for s in AREAS})]
    rng = np.random.default_rng(7)
    draws = []
    for _ in range(20):
        v = {}
        for s in AREAS:
            g = d[(d.station.astype(str) == s) & (d.date >= SPLIT_DATE - pd.DateOffset(months=12))]
            x = g.sample(min(30, len(g)), random_state=int(rng.integers(1e9)))
            v[s] = 100 * np.mean((x.pred - x.unit_price) / x.unit_price)
        draws.append(pd.Series(v))
    schemes["30 at random from the last 12 months"] = draws
    v = {}
    for s in AREAS:
        g = d[d.station.astype(str) == s].sort_values(["date", "row_id"], ascending=False)
        g = g[g.groupby("loc_id").cumcount() < 3].head(30)
        v[s] = 100 * np.mean((g.pred - g.unit_price) / g.unit_price)
    schemes["Most recent, at most 3 per location"] = [pd.Series(v)]
    rows, extra = [], []
    for name, lst in schemes.items():
        r = np.mean([pearsonr(p.reindex(AREAS), st.post_bias)[0] for p in lst])
        mad = np.mean([np.mean(np.abs(p.reindex(AREAS) - st.post_bias)) for p in lst])
        mean_p = pd.concat(lst, axis=1).mean(axis=1).reindex(AREAS)
        tmp = st.assign(px=mean_p)
        a = apply_tau(tmp, 20, probe_col="px")
        e = apply_tau(tmp, 20, probe_col="px", fail_col="fail_early")
        rows.append({"Sampling scheme": name, "Pearson r with post-split bias": round(r, 3),
                     "Mean absolute difference from post-split bias (pp)": round(mad, 1),
                     "Taichung probe bias": fmt(mean_p["Taichung"], 1, True) + "%",
                     "False alarms and failing areas missed at τ = 20% (revised criterion)":
                         f"{a['fa']} false alarms ({', '.join(a['fa_names'])}); {a['missed']} missed ({', '.join(a['missed_names'])})"})
        extra.append(f"{name}: earlier criterion non-failing triggered {e['fa']} ({', '.join(e['fa_names'])}), missed {e['missed']} "
                     f"({', '.join(e['missed_names'])})")
    tc = b[(b.station.astype(str) == "Taichung") & (b.date < SPLIT_DATE)].sort_values(["date", "row_id"]).tail(30)
    allt = load("18"); allt = allt[allt.station.astype(str) == "Taichung"]
    extra.append(f"Taichung 30 most recent: {tc.date.min().date()} to {tc.date.max().date()}, building age 0 share "
                 f"{100 * np.mean(tc.building_age == 0):.0f}%, median distance {tc.distance.median():.2f} km (area {allt.distance.median():.2f}), "
                 f"median main area {tc.main_area.median():.1f} m² (area {allt.main_area.median():.1f}), {tc.loc_id.nunique()} locations")
    save_table(pd.DataFrame(rows), "Table20_probe_sampling_schemes", note="Random scheme: 20 draws. " + " | ".join(extra))
    return pd.DataFrame(rows), extra


if __name__ == "__main__":
    st, n = table18(); print(n)
    figure7(st)
    t, n = table19(st); print(t.to_string()); print(n)
    figure8(st)
    t, e = table20(st); print(t.to_string()); print(e)
