"""Section 4.4 - Table 11 (node-place regression), Figure 4, Table 12 (distance gradients)."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy.stats import pearsonr, spearmanr
from common import (AREAS, HUBS, RAIL_TYPE, METRO_CORE, F0, DATA, FIG, load, get_oof, by_area, hedonic_matrix,
                    load_ridership, ridership_2023_2025, save_table, fmt, plot_style, ORANGE, BLUE)


def z(x):
    x = np.asarray(x, float)
    return (x - x.mean()) / x.std(ddof=1)


def indices(reconstruct=False):
    st = pd.read_csv(DATA / "station_attributes.csv", index_col=0)
    rid = ridership_2023_2025(load_ridership(), reconstruct_tra=reconstruct).reindex(st.index)
    st["node"] = (z(np.log(rid)) + z(st.n_rail)) / 2
    st["place"] = (z(np.log(st.dens500)) + z(np.log(st.dens1000)) + z(np.log(st.dens1500))) / 3
    return st


def ols(st, cols):
    X = sm.add_constant(st[cols])
    return sm.OLS(st.baseline_fe, X).fit()


def loo(st, cols):
    pred = []
    for s in st.index:
        m = ols(st.drop(index=s), cols)
        pred.append(float(m.predict(sm.add_constant(st[cols]).loc[[s]]).iloc[0]))
    pred = np.array(pred)
    return np.mean(np.abs(pred - st.baseline_fe)), pearsonr(pred, st.baseline_fe)[0], pred


def table11():
    st = indices()
    st.to_csv(DATA / "node_place_indices.csv")
    specs = [("Node only", ["node"]), ("Place only", ["place"]), ("Node + place", ["node", "place"]),
             ("Node + place + metropolitan core", ["node", "place", "metro_core"])]
    rows = []
    for lab, cols in specs:
        m = ols(st, cols)
        cell = lambda c: f"{m.params[c]:.3f} ({m.pvalues[c]:.3f})".replace("(0.000)", "(< .001)").replace("(0.", "(.") if c in cols else "–"
        rows.append({"Model": lab, "Node β (p)": cell("node"), "Place β (p)": cell("place"),
                     "Metropolitan core β (p)": cell("metro_core"), "R²": round(m.rsquared, 3), "Adjusted R²": round(m.rsquared_adj, 3)})
    t = pd.DataFrame(rows)
    mae_np, r_np, p_np = loo(st, ["node", "place"])
    mae_c, r_c, p_c = loo(st, ["node", "place", "metro_core"])
    rec = ols(indices(reconstruct=True), ["node"]).rsquared
    imb = spearmanr(st.place - st.node, st.baseline_fe).correlation
    # LOSAO bias vs baseline gap
    t9 = by_area(get_oof("18", "losao", "F0", F0)).reindex(AREAS)
    gap = pd.Series({s: st.baseline_fe.drop(index=s).mean() - st.baseline_fe[s] for s in AREAS})
    r_gap, p_gap = pearsonr(t9.bias, gap)
    pd.DataFrame({"loo_pred_node_place": p_np, "loo_pred_with_core": p_c, "baseline": st.baseline_fe,
                  "losao_bias": t9.bias, "baseline_gap": gap}, index=st.index).to_csv(DATA / "node_place_loo.csv")
    note = (f"LOO prediction: node+place MAE {mae_np:.3f} log points (≈{100 * (np.exp(mae_np) - 1):.0f}%), r = {r_np:.2f}; "
            f"with metropolitan core MAE {mae_c:.3f} (≈{100 * (np.exp(mae_c) - 1):.0f}%), r = {r_c:.2f}. "
            f"Node-only R² with reconstructed TRA ridership = {rec:.3f}. Spearman(place − node, baseline) = {imb:.2f}. "
            f"Correlation of LOSAO bias with baseline gap r = {r_gap:.3f} (p = {p_gap:.2g}).")
    save_table(t, "Table11_node_place_regression", note=note)
    return t, note, st


def _labels(ax, x, y, names):
    from adjustText import adjust_text
    texts = [ax.text(a, b, n, fontsize=6.5) for a, b, n in zip(x, y, names)]
    adjust_text(texts, x=np.asarray(x), y=np.asarray(y), ax=ax, expand=(1.15, 1.3),
                arrowprops=dict(arrowstyle="-", color="#999", lw=0.4))


def figure4(st):
    plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.7))
    col = np.where(st.metro_core == 1, ORANGE, BLUE)
    for ax, x, lab in ((axes[0], "node", "Node index"), (axes[1], "place", "Place index")):
        ax.scatter(st[x], st.baseline_fe, c=col, s=34, edgecolor="k", lw=0.4, zorder=3)
        b = np.polyfit(st[x], st.baseline_fe, 1)
        xx = np.linspace(st[x].min(), st[x].max(), 10)
        ax.plot(xx, np.polyval(b, xx), color="#777", lw=0.9, ls="--")
        r2v = np.corrcoef(st[x], st.baseline_fe)[0, 1] ** 2
        ax.text(0.03, 0.95, f"R² = {r2v:.2f}", transform=ax.transAxes, fontsize=8, va="top")
        _labels(ax, st[x], st.baseline_fe, st.index)
        ax.set_xlabel(lab); ax.set_ylabel("Baseline price (log FE)")
    ax = axes[2]
    sc = ax.scatter(st.node, st.place, c=st.baseline_fe, cmap="RdYlBu_r", s=60, edgecolor=np.where(st.metro_core == 1, ORANGE, "k"),
                    lw=np.where(st.metro_core == 1, 1.8, 0.4), zorder=3)
    _labels(ax, st.node, st.place, st.index)
    ax.axhline(0, color="#bbb", lw=0.6); ax.axvline(0, color="#bbb", lw=0.6)
    ax.set_xlabel("Node index"); ax.set_ylabel("Place index")
    plt.colorbar(sc, ax=ax, label="Baseline price (log FE)", shrink=0.85)
    for a, t in zip(axes, ("(a)", "(b)", "(c)")):
        a.set_title(t, loc="left")
    fig.text(0.01, -0.02, "Orange: Taipei metropolitan core (Taipei, Nangang, Songshan, Banqiao).", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "Figure04_node_place_baseline.png", bbox_inches="tight")
    plt.close(fig)


def gradient_model(d):
    X = hedonic_matrix(d, station_fe=True)
    X = X.drop(columns=["dist", "dist2"])
    st = [s for s in AREAS if s in set(d.station.astype(str))]
    for s in st:
        X[f"dx_{s}"] = (d.station.astype(str) == s).astype(float) * d.distance
    m = sm.OLS(np.log(d.unit_price.values), X).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.loc_id)[0]})
    return m, st


def table12():
    d = load("18")
    m, st = gradient_model(d)
    g = pd.DataFrame({"beta": [m.params[f"dx_{s}"] for s in st], "p": [m.pvalues[f"dx_{s}"] for s in st]}, index=st)
    g["pct_per_km"] = 100 * (np.exp(g.beta) - 1)
    g["rail_type"] = [RAIL_TYPE[s] for s in st]
    g.to_csv(DATA / "distance_gradients_18.csv")
    rows = []
    for rt in ["TRA + HSR + Metro", "TRA + Metro", "TRA (+ Metro 2026)", "TRA + HSR", "TRA only"]:
        s = g[g.rail_type == rt].sort_values("pct_per_km")
        txt = ", ".join(f"{i} {fmt(r.pct_per_km, 1, True)}" + (" (n.s.)" if r.p >= 0.05 else "") for i, r in s.iterrows())
        rows.append({"Rail type": rt, "Areas (gradient, %/km)": txt, "Type mean (%/km)": fmt(s.pct_per_km.mean(), 1, True)})
    # Wald test of equal slopes, five hubs
    d5 = load("5")
    m5, st5 = gradient_model(d5)
    R = np.zeros((len(st5) - 1, len(m5.params)))
    names = list(m5.params.index)
    for i in range(1, len(st5)):
        R[i - 1, names.index(f"dx_{st5[0]}")] = 1
        R[i - 1, names.index(f"dx_{st5[i]}")] = -1
    w = m5.wald_test(R, scalar=True)
    g5 = pd.Series({s: 100 * (np.exp(m5.params[f"dx_{s}"]) - 1) for s in st5}).round(1)
    note = (f"n = {len(d):,}. Log unit price on station FE × distance, year–quarter FE and building attributes; SE clustered by "
            f"coordinates; % = (e^β − 1) × 100; n.s. = p ≥ .05. Five hubs: gradients {g5.to_dict()}; Wald test of equal "
            f"slopes χ²({len(st5) - 1}) = {float(w.statistic):.1f}, p = {float(w.pvalue):.2g}.")
    t = pd.DataFrame(rows)
    save_table(t, "Table12_distance_gradients", note=note)
    return t, note


if __name__ == "__main__":
    t, n, st = table11(); print(t.to_string()); print(n)
    figure4(st)
    t, n = table12(); print(t.to_string()); print(n)
