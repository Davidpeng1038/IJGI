"""Section 4.10 - Table 23 (nominal vs deflated prices) and Table 24 (robustness of LOSAO results)."""
import numpy as np
import pandas as pd
from common import (F0, F2, RAIL_VARS, AREAS, HUBS, SPLIT_DATE, SEEDS, DATA, PRED, load, oof, cached, get_oof,
                    fit_predict, lgb_fit, hedonic_matrix, final20_date, by_area, macro, pooled, par, save_table, fmt, folds)
from s4_2_attribution_ablation_routing import GROUPS

# ---------------------------------------------------------------------------- hedonic price index
QUARTERS = None


def price_index(d, until=None):
    """Quarterly hedonic index (2025Q4 = 1) from log price on yq FE + station FE + building attributes.
    Excludes Banqiao 2012 records; quarters with < 200 transactions are interpolated; 3-quarter moving average.
    If `until` is given, only data before it are used and the last value is carried forward."""
    import statsmodels.api as sm
    all_q = sorted(load("18").yq.unique())
    x = d[~((d.station.astype(str) == "Banqiao") & (d.date.dt.year == 2012))]
    if until is not None:
        x = x[x.date < until]
    X = hedonic_matrix(x, station_fe=True, yq_levels=sorted(x.yq.unique()))
    b, *_ = np.linalg.lstsq(X.values, np.log(x.unit_price.values), rcond=None)
    coef = pd.Series(b, index=X.columns)
    qs = sorted(x.yq.unique())
    idx = pd.Series(0.0, index=qs)
    for q in qs[1:]:
        idx[q] = coef.get(f"yq_{q}", 0.0)
    cnt = x.yq.value_counts().reindex(qs)
    idx[cnt < 200] = np.nan
    idx = idx.reindex(all_q).interpolate(limit_direction="both")
    if until is not None:
        last = x.yq.max()
        idx[idx.index > last] = idx[last]
    idx = idx.rolling(3, center=True, min_periods=1).mean()
    idx = np.exp(idx - idx.get("2025Q4", idx.iloc[-1]))
    return idx


def deflated_fit_predict(tr, te, idx_tr, idx_te, feats=F0, w=None):
    yt = tr.unit_price.values / tr.yq.map(idx_tr).values
    p = fit_predict(tr, te, feats, w=w, target=yt)
    return p * te.yq.map(idx_te).values


def _losao_defl(s):
    d = load("18")
    m = d.station.astype(str) == s
    idx = price_index(d[~m])
    return s, deflated_fit_predict(d[~m], d[m], idx, idx)


def _future_defl(s):
    d = load("18")
    tr = d[(d.station.astype(str) != s) & (d.date < SPLIT_DATE)]
    pre = d[(d.station.astype(str) == s) & (d.date < SPLIT_DATE)].sort_values(["date", "row_id"])
    ev = d[(d.station.astype(str) == s) & (d.date >= SPLIT_DATE)]
    idx_cf = price_index(d[d.station.astype(str) != s], until=SPLIT_DATE)
    idx_true = price_index(d[d.station.astype(str) != s])
    out = dict(cf=deflated_fit_predict(tr, ev, idx_cf, idx_cf), true=deflated_fit_predict(tr, ev, idx_cf, idx_true))
    loc = pre.tail(30)
    tt = pd.concat([tr, loc]); w = np.r_[np.ones(len(tr)), np.full(30, 10.0)]
    out["wr30_cf"] = deflated_fit_predict(tt, ev, idx_cf, idx_cf, w=w)
    return s, ev.row_id.values, out


def table23():
    d = load("18")
    p = PRED / "deflated_18.csv"
    if p.exists():
        res = pd.read_csv(p)
    else:
        res = pd.DataFrame({"row_id": d.row_id.values})
        idx_full = price_index(d)
        pr = np.zeros(len(d))
        for tr, te in folds(d, "random"):
            pr[te] = deflated_fit_predict(d.iloc[tr], d.iloc[te], idx_full, idx_full)
        res["random"] = pr
        cut = final20_date(d)
        tr, te = d[d.date < cut], d[d.date >= cut]
        idx_cf = price_index(d, until=cut)
        res["temporal_cf"] = np.nan; res["temporal_true"] = np.nan
        res.loc[te.index, "temporal_cf"] = deflated_fit_predict(tr, te, idx_cf, idx_cf)
        res.loc[te.index, "temporal_true"] = deflated_fit_predict(tr, te, idx_cf, idx_full)
        res["losao"] = np.nan
        for s, pp in par(_losao_defl, AREAS):
            res.loc[(d.station.astype(str) == s).values, "losao"] = pp
        for c in ("fut_cf", "fut_true", "fut_wr30"):
            res[c] = np.nan
        for s, rid, out in par(_future_defl, AREAS):
            ii = d.index[d.row_id.isin(rid)]
            res.loc[ii, "fut_cf"], res.loc[ii, "fut_true"], res.loc[ii, "fut_wr30"] = out["cf"], out["true"], out["wr30_cf"]
        res.to_csv(p, index=False)
        idx_full.rename("index").to_csv(DATA / "hedonic_price_index_2025Q4.csv")
    x = d.merge(res, on="row_id")
    nom = {k: d.merge(get_oof("18", k, "F0", F0)[["row_id", "pred"]], on="row_id") for k in ("random", "temporal", "losao", "losao_future")}
    cut = final20_date(d)
    rows = []
    pr_ = lambda df, c: pooled(df.assign(pred=df[c]).dropna(subset=["pred"]))
    rows.append(("Random five-fold (pooled)", "Nominal", pooled(nom["random"])["R2"], pooled(nom["random"])["MAPE"], "–"))
    rows.append(("Random five-fold (pooled)", "Deflated", pr_(x, "random")["R2"], pr_(x, "random")["MAPE"], "–"))
    tn = nom["temporal"].dropna(subset=["pred"])
    rows.append(("Temporal holdout (pooled)", "Nominal", pooled(tn)["R2"], pooled(tn)["MAPE"], "–"))
    rows.append(("Temporal holdout (pooled)", "Deflated (index carried forward)", pr_(x, "temporal_cf")["R2"], pr_(x, "temporal_cf")["MAPE"], "–"))
    rows.append(("Temporal holdout (pooled)", "Deflated (true index)", pr_(x, "temporal_true")["R2"], pr_(x, "temporal_true")["MAPE"], "–"))
    for lab, df in (("Nominal", nom["losao"]), ("Deflated", x.assign(pred=x.losao))):
        m = macro(by_area(df))
        rows.append(("LOSAO (station-level mean)", lab, m["R2"], m["MAPE"], f"R² ≤ 0 in {m['n_R2_le0']}/18; mean absolute bias {m['abs_bias']:.1f}%"))
    post = x[x.date >= SPLIT_DATE]
    nf = nom["losao_future"]; nf = nf[nf.date >= SPLIT_DATE]
    for lab, df in (("Nominal", nf), ("Deflated (index carried forward)", post.assign(pred=post.fut_cf)),
                    ("Deflated (true index)", post.assign(pred=post.fut_true))):
        m = macro(by_area(df))
        rows.append(("LOSAO + future, uncalibrated", lab, m["R2"], m["MAPE"], f"Mean signed error {fmt(m['bias'], 1, True)}%"))
    cal = pd.read_csv(DATA / "calibration_area_metrics_18.csv")
    w = cal[(cal.method == "wr") & (cal.k == 30)]
    rows.append(("LOSAO + future, weighted retraining (k = 30)", "Nominal", w.R2.mean(), w.MAPE.mean(), f"Mean signed error {fmt(w.bias.mean(), 1, True)}%"))
    m = macro(by_area(post.assign(pred=post.fut_wr30)))
    rows.append(("LOSAO + future, weighted retraining (k = 30)", "Deflated (index carried forward)", m["R2"], m["MAPE"], f"Mean signed error {fmt(m['bias'], 1, True)}%"))
    t = pd.DataFrame(rows, columns=["Validation design", "Target", "R²", "MAPE (%)", "Other"])
    t["R²"] = t["R²"].map(lambda v: fmt(v, 3 if abs(v) < 1 and v > 0.5 else 2))
    t["MAPE (%)"] = t["MAPE (%)"].round(1)
    # grouped SHAP shares with nominal vs deflated targets
    idx_full = price_index(d)
    shares = {}
    for lab, y in (("nominal", d.unit_price.values), ("deflated", d.unit_price.values / d.yq.map(idx_full).values)):
        mdl = lgb_fit(d[F0], y, seed=0)
        c = pd.DataFrame(mdl.booster_.predict(d.sample(5000, random_state=42)[F0], pred_contrib=True)[:, :-1], columns=F0)
        g = pd.Series({k: np.abs(c[[f for f in v if f in F0]].sum(1)).mean() for k, v in GROUPS.items()})
        shares[lab] = (100 * g / g.sum()).round(1).to_dict()
    yg = by_area(x.assign(pred=x.losao)).loc["Yingge", "bias"]
    note = (f"Index: quarterly hedonic, 2025Q4 prices; LOSAO index excludes the held-out area; 'carried forward' = training-period "
            f"data only; 'true' = ex post full-period index. Metrics on nominal prices. Grouped SHAP shares: {shares}. "
            f"Yingge LOSAO bias deflated {yg:+.0f}%.")
    save_table(t, "Table23_nominal_vs_deflated", note=note)
    return t, note


# ---------------------------------------------------------------------------- robustness
def _subset_oof(name, d, feats, weight_fn=None):
    return d.merge(cached(f"rob_{name}", lambda: oof(d, "losao", feats, weight_fn=weight_fn)), on="row_id")


def eqw(tr):
    return (1.0 / tr.groupby("station", observed=True).unit_price.transform("size")).values * len(tr) / tr.station.nunique()


def table24():
    specs = []
    d18, d5 = load("18"), load("5")
    specs.append(("18 areas", "F0, distance ≤ 10 km (main)", get_oof("18", "losao", "F0", F0)))
    for lab, key, cond in (("F0, distance ≤ 5 km", "d5km", 5), ("F0, distance ≤ 3 km", "d3km", 3),
                           ("F0, Euclidean radius ≤ 0.8 km", "r08", 0.8), ("F0, Euclidean radius ≤ 1.5 km", "r15", 1.5)):
        sub = d18[d18.distance <= cond].reset_index(drop=True)
        specs.append(("18 areas", lab, _subset_oof(f"18_{key}", sub, F0)))
    specs.append(("18 areas", "F0, equal weight per area", _subset_oof("18_eqw", d18, F0, weight_fn=eqw)))
    specs.append(("18 areas", "F0 + rail variables", _subset_oof("18_F0rail", d18, F0 + RAIL_VARS)))
    specs.append(("18 areas", "F2 + rail variables", _subset_oof("18_F2rail", d18, F2 + RAIL_VARS)))
    specs.append(("5 hubs", "F0, distance ≤ 10 km (main)", get_oof("5", "losao", "F0", F0)))
    for lab, key, cond in (("F0, Euclidean radius ≤ 0.8 km", "r08", 0.8), ("F0, Euclidean radius ≤ 1.5 km", "r15", 1.5)):
        sub = d5[d5.distance <= cond].reset_index(drop=True)
        specs.append(("5 hubs", lab, _subset_oof(f"5_{key}", sub, F0)))
    specs.append(("5 hubs", "F0, equal weight per area", _subset_oof("5_eqw", d5, F0, weight_fn=eqw)))
    rows, pooled_note = [], []
    for sample, lab, df in specs:
        t = by_area(df); m = macro(t)
        rows.append({"Sample": sample, "Specification": lab, "Transactions": f"{len(df):,}", "Mean R²": fmt(m["R2"], 2),
                     "Median R²": fmt(m["R2_median"], 2), "Mean MAPE (%)": round(m["MAPE"], 1),
                     "Mean absolute bias (%)": round(m["abs_bias"], 1), "Areas with R² ≤ 0": f"{m['n_R2_le0']}/{m['n']}"})
        if sample == "18 areas" and "distance" in lab:
            pooled_note.append(f"{lab}: pooled R² {pooled(df)['R2']:.2f}")
    # grouped SHAP: share of rail variables in F0 + rail, and distance share within 1.5 km
    groups = dict(GROUPS)
    mdl = lgb_fit(d18[F0 + RAIL_VARS], d18.unit_price.values, seed=0)
    c = pd.DataFrame(mdl.booster_.predict(d18.sample(5000, random_state=42)[F0 + RAIL_VARS], pred_contrib=True)[:, :-1], columns=F0 + RAIL_VARS)
    g = pd.Series({**{k: np.abs(c[v].sum(1)).mean() for k, v in groups.items()}, "Rail": np.abs(c[RAIL_VARS].sum(1)).mean()})
    rail_share = 100 * g["Rail"] / g.sum()
    sub = d18[d18.distance <= 1.5]
    mdl = lgb_fit(sub[F0], sub.unit_price.values, seed=0)
    c = pd.DataFrame(mdl.booster_.predict(sub.sample(5000, random_state=42)[F0], pred_contrib=True)[:, :-1], columns=F0)
    g2 = pd.Series({k: np.abs(c[v].sum(1)).mean() for k, v in groups.items()}); g2 = 100 * g2 / g2.sum()
    note = ("; ".join(pooled_note) + f". Grouped SHAP share of rail variables in F0 + rail: {rail_share:.1f}%. Within 1.5 km: "
            f"distance share {g2['Distance to station']:.1f}%, station-level share {g2['Station level']:.1f}%. Equal weighting sets "
            "each training area's weight to the reciprocal of its number of transactions.")
    t = pd.DataFrame(rows)
    save_table(t, "Table24_robustness_LOSAO", note=note)
    return t, note


if __name__ == "__main__":
    import sys
    parts = sys.argv[1:] or ["t23", "t24"]
    if "t24" in parts:
        t, n = table24(); print(t.to_string()); print(n)
    if "t23" in parts:
        t, n = table23(); print(t.to_string()); print(n)
