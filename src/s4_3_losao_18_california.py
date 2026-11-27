"""Section 4.3 - Table 9 (LOSAO diagnostics, 18 areas) and Table 10 (California replication).
Also writes data/california_regions.csv and California predictions used by Figure 7."""
import numpy as np
import pandas as pd
from common import (group_kfold, raw_path, F0, HUBS, AREAS, RAW, DATA, PRED, SEEDS, FOLD_SEED, load, get_oof, folds, by_area, area_metrics,
                    pooled, macro, r2, lgb_fit, par, save_table, fmt, fail_revised, fail_earlier)


def table9():
    los = get_oof("18", "losao", "F0", F0)
    rnd = get_oof("18", "random", "F0", F0)
    t = by_area(los).reindex(AREAS)
    tr = by_area(rnd).reindex(AREAS)
    # training-mean benchmark (overall training mean for the unseen area)
    d = load("18")
    bench = {}
    for s in AREAS:
        m = d.station.astype(str) == s
        b = d.unit_price[~m].mean()
        a = d.unit_price[m].values
        bench[s] = 100 * np.mean(np.abs(b - a) / a)
        lo, hi = d.unit_price[~m].quantile([0.01, 0.99])
        t.loc[s, "out_of_range"] = 100 * np.mean((a < lo) | (a > hi))
    t["bench_MAPE"] = pd.Series(bench)
    t["rand_MAPE"] = tr.MAPE
    t["rel_MAPE"] = t.MAPE / t.rand_MAPE
    t["fail_earlier"] = fail_earlier(t.R2, t.MAPE, t.bench_MAPE)
    t["fail_revised"] = fail_revised(t.bias, t.MAPE, t.rand_MAPE)
    t.to_csv(DATA / "table9_area_diagnostics.csv")
    out = pd.DataFrame({
        "Area": [s + (" †" if s in HUBS else "") for s in AREAS], "R²": t.R2.map(lambda v: fmt(v, 2)).values,
        "Level bias (%)": t.bias.map(lambda v: fmt(v, 1, True)).values, "MAPE (%)": t.MAPE.round(1).values,
        "Random five-fold MAPE (%)": t.rand_MAPE.round(1).values, "Relative MAPE": t.rel_MAPE.round(2).values,
        "Oracle MAE reduction (%)": t.oracle_red.round(1).values, "Within-area ρ": t.rho.round(2).values,
        "Earlier criterion": np.where(t.fail_earlier, "Fail", "–"), "Revised criterion": np.where(t.fail_revised, "Fail", "–")})
    # eta squared of log price by station
    lp = np.log(d.unit_price)
    eta = 1 - ((lp - lp.groupby(d.station, observed=True).transform("mean")) ** 2).sum() / ((lp - lp.mean()) ** 2).sum()
    note = (f"Revised: |bias| ≥ 10% or relative MAPE ≥ 2 → {int(t.fail_revised.sum())}/18 fail; earlier (R² ≤ 0 or MAPE ≥ "
            f"training-mean benchmark) → {int(t.fail_earlier.sum())}/18. Means: R² {t.R2.mean():.2f}, MAPE {t.MAPE.mean():.1f}%. "
            f"Median oracle MAE reduction {t.oracle_red.median():.0f}%, median within-area ρ {t.rho.median():.2f}. "
            f"Share of unit prices outside the training 1st–99th percentiles: Taipei {t.loc['Taipei', 'out_of_range']:.1f}%, "
            f"Songshan {t.loc['Songshan', 'out_of_range']:.1f}%. η² of log unit price by station = {eta:.2f}.")
    save_table(out, "Table09_LOSAO_diagnostics_18areas", note=note)
    return out, note


# ---------------------------------------------------------------------------- California
CA_NUM = ["housing_median_age", "total_rooms", "total_bedrooms", "population", "households"]


def load_ca():
    p = DATA / "california_regions.csv"
    if p.exists():
        c = pd.read_csv(p)
    else:
        from sklearn.cluster import KMeans
        c = pd.read_csv(raw_path("california.csv"))
        c["region"] = KMeans(12, n_init=10, random_state=FOLD_SEED).fit_predict(c[["longitude", "latitude"]])
        c["block"] = (np.floor(c.longitude / 0.2)).astype(int).astype(str) + "_" + (np.floor(c.latitude / 0.2)).astype(int).astype(str)
        c.to_csv(p, index=False)
    c["ocean_proximity"] = pd.Categorical(c.ocean_proximity)
    c["region_c"] = pd.Categorical(c.region.astype(str))
    c["y"] = c.median_house_value
    return c


def ca_feats(fs, income):
    f = CA_NUM + (["median_income"] if income else []) + ["ocean_proximity"]
    return f + (["region_c"] if fs == "F0" else [])


def ca_oof(c, design, feats):
    from sklearn.model_selection import KFold, GroupKFold
    n = len(c)
    if design == "random":
        sp = KFold(5, shuffle=True, random_state=FOLD_SEED).split(np.zeros(n))
    elif design == "block":
        sp = group_kfold(c.block.values)
    else:
        sp = [(np.where(c.region != r)[0], np.where(c.region == r)[0]) for r in range(12)]
    out = np.full(n, np.nan)
    for tr, te in sp:
        out[te] = np.mean([lgb_fit(c.iloc[tr][feats], c.y.values[tr], seed=s).predict(c.iloc[te][feats]) for s in SEEDS], axis=0)
    return out


def _ca_calib(args):
    """Region r, rep: probe/calibration sets drawn at random; evaluated on the remaining block groups."""
    feats, r, rep = args
    c = load_ca()
    rng = np.random.default_rng(1000 * r + rep)
    idx = np.where(c.region == r)[0]
    perm = rng.permutation(idx)
    tr = np.where(c.region != r)[0]
    base = [lgb_fit(c.iloc[tr][feats], c.y.values[tr], seed=s) for s in SEEDS]
    res = {}
    for k in (30, 100):
        loc, ev = perm[:k], perm[k:]
        a = c.y.values[ev]
        p0 = np.mean([m.predict(c.iloc[ev][feats]) for m in base], axis=0)
        pl = np.mean([m.predict(c.iloc[loc][feats]) for m in base], axis=0)
        ls = p0 + np.mean(c.y.values[loc] - pl)
        tr2 = np.concatenate([tr, loc]); w = np.r_[np.ones(len(tr)), np.full(k, 10.0)]
        pw = np.mean([lgb_fit(c.iloc[tr2][feats], c.y.values[tr2], seed=s, w=w).predict(c.iloc[ev][feats]) for s in SEEDS], axis=0)
        mape = lambda p: 100 * np.mean(np.abs(p - a) / a)
        res[k] = dict(uncal=mape(p0), level_shift=mape(ls), wr=mape(pw),
                      probe=100 * np.mean((pl - c.y.values[loc]) / c.y.values[loc]), actual=100 * np.mean((p0 - a) / a))
    return r, rep, res


def table10():
    c = load_ca()
    rows, regional = [], {}
    for fs in ("F0", "F2"):
        for inc in (True, False):
            feats = ca_feats(fs, inc)
            key = f"ca_{fs}_{'inc' if inc else 'noinc'}"
            preds = {}
            for design in ("random", "block", "loro"):
                p = PRED / f"{key}_{design}.csv"
                if p.exists():
                    preds[design] = pd.read_csv(p).pred.values
                else:
                    preds[design] = ca_oof(c, design, feats)
                    pd.DataFrame({"pred": preds[design]}).to_csv(p, index=False)
            m = lambda v: (r2(c.y, v), 100 * np.mean(np.abs(v - c.y) / c.y))
            row = {"Feature set": f"{fs} {'with' if inc else 'without'} income"}
            for design, lab in (("random", "Random five-fold R² / MAPE"), ("block", "Spatial-block (0.2°) R² / MAPE"),
                                ("loro", "LORO pooled R² / MAPE")):
                a, b = m(preds[design]); row[lab] = f"{a:.3f} / {b:.1f}%"
            if fs == "F0":
                df = c.assign(unit_price=c.y, station=c.region)
                tl = by_area(df.assign(pred=preds["loro"]))
                trn = by_area(df.assign(pred=preds["random"]))
                bench = {r: 100 * np.mean(np.abs(c.y[c.region != r].mean() - c.y[c.region == r]) / c.y[c.region == r]) for r in range(12)}
                tl["rand_MAPE"] = trn.MAPE; tl["bench"] = pd.Series(bench)
                tl["fail_rev"] = fail_revised(tl.bias, tl.MAPE, tl.rand_MAPE)
                tl["fail_early"] = fail_earlier(tl.R2, tl.MAPE, tl.bench)
                regional[key] = tl
                tl.to_csv(DATA / f"california_regional_{key}.csv")
                cal = par(_ca_calib, [(feats, r, rep) for r in range(12) for rep in range(5)])
                cal_df = pd.DataFrame([dict(region=r, rep=rep, k=k, **v) for r, rep, res in cal for k, v in res.items()])
                cal_df.to_csv(DATA / f"california_calibration_{key}.csv", index=False)
                g = cal_df.groupby(["k", "region"]).mean().groupby("k").mean()
                row["Mean (median) regional R²"] = f"{tl.R2.mean():.2f} ({tl.R2.median():.2f})"
                row["Mean absolute level bias (%)"] = f"{tl.bias.abs().mean():.1f}"
                row["MAPE, uncalibrated → WR30 / WR100"] = f"{g.loc[30, 'uncal']:.1f} → {g.loc[30, 'wr']:.1f} / {g.loc[100, 'wr']:.1f}"
                row["_fails"] = f"earlier {int(tl.fail_early.sum())}/12, revised {int(tl.fail_rev.sum())}/12; oracle MAE red. {tl.oracle_red.mean():.1f}%; level shift k=30 {g.loc[30, 'level_shift']:.1f}%"
            else:
                row.update({"Mean (median) regional R²": "–", "Mean absolute level bias (%)": "–", "MAPE, uncalibrated → WR30 / WR100": "–"})
            rows.append(row)
    t = pd.DataFrame(rows)
    notes = "; ".join(f"{r['Feature set']}: {r['_fails']}" for r in rows if "_fails" in r)
    t = t.drop(columns="_fails")
    save_table(t, "Table10_california", note="20,640 block groups (1990 census); 12 k-means regions. " + notes)
    return t, notes


def ca_hedonic():
    """Log-linear comparator for California (text of Section 4.6)."""
    c = load_ca()
    X = pd.concat([np.log1p(c[CA_NUM + ["median_income"]].fillna(c[CA_NUM].median())),
                   pd.get_dummies(c.ocean_proximity, drop_first=True, dtype=float)], axis=1)
    X["const"] = 1.0
    ly = np.log(c.y.values)
    R = pd.get_dummies(c.region, prefix="r", dtype=float)
    from sklearn.model_selection import KFold
    pr = np.zeros(len(c))
    for tr, te in KFold(5, shuffle=True, random_state=FOLD_SEED).split(X):
        XX = pd.concat([X, R], axis=1).values
        b, *_ = np.linalg.lstsq(XX[tr], ly[tr], rcond=None); s2 = np.mean((ly[tr] - XX[tr] @ b) ** 2)
        pr[te] = np.exp(XX[te] @ b + s2 / 2)
    out = {"random_MAPE": 100 * np.mean(np.abs(pr - c.y) / c.y)}
    un, cal = [], []
    for r in range(12):
        tr = np.where(c.region != r)[0]
        b, *_ = np.linalg.lstsq(X.values[tr], ly[tr], rcond=None); s2 = np.mean((ly[tr] - X.values[tr] @ b) ** 2)
        idx = np.where(c.region == r)[0]
        for rep in range(5):
            perm = np.random.default_rng(1000 * r + rep).permutation(idx)
            loc, ev = perm[:30], perm[30:]
            p = X.values[ev] @ b
            shift = np.mean(ly[loc] - X.values[loc] @ b)
            a = c.y.values[ev]
            un.append(100 * np.mean(np.abs(np.exp(p + s2 / 2) - a) / a))
            cal.append(100 * np.mean(np.abs(np.exp(p + shift + s2 / 2) - a) / a))
    out.update(LORO_uncal_MAPE=np.mean(un), LORO_intercept_shift30_MAPE=np.mean(cal))
    pd.Series(out).round(1).to_csv(DATA / "california_hedonic.csv")
    return out


if __name__ == "__main__":
    t9, n9 = table9(); print(t9.to_string()); print(n9)
    t10, n10 = table10(); print(t10.to_string()); print(n10)
    print(ca_hedonic())
