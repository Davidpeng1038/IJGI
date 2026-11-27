"""Section 4.6 - Tables 14-17 and Figure 6: how much local information restores accuracy.

LOSAO + future: train on other areas before 9 Nov 2022, calibrate with the k most recent pre-split
transactions of the held-out area, evaluate on all of its post-split transactions."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (F0, F1, F2, AREAS, HUBS, SPLIT_DATE, SEEDS, DATA, PRED, FIG, load, get_oof, lgb_fit, fit_predict,
                    HedonicOLS, hedonic_matrix, by_area, area_metrics, macro, par, save_table, fmt, plot_style,
                    ORANGE, BLUE, GREY)

KS = (10, 30, 100, 300)
WEIGHT = 10.0


def split_area(d, s):
    tr = d[(d.station.astype(str) != s) & (d.date < SPLIT_DATE)]
    pre = d[(d.station.astype(str) == s) & (d.date < SPLIT_DATE)].sort_values(["date", "row_id"])
    ev = d[(d.station.astype(str) == s) & (d.date >= SPLIT_DATE)]
    return tr, pre, ev


def _wr_area(args):
    """Weighted retraining (F0, raw price) for all k, plus model-relative-to-median, hedonic+local FE, GPBoost at k=30."""
    sample, s, extras = args
    d = load(sample)
    tr, pre, ev = split_area(d, s)
    out = {}
    for k in KS:
        if len(pre) < k:
            continue
        loc = pre.tail(k)
        tt = pd.concat([tr, loc])
        w = np.r_[np.ones(len(tr)), np.full(k, WEIGHT)]
        out[("wr", k)] = fit_predict(tt, ev, F0, w=w)
    if extras:
        loc = pre.tail(30)
        # model relative to the probe median (F2 on log(price / area median))
        med = tr.groupby("station", observed=True).unit_price.transform("median")
        rel = fit_predict(tr, ev, F2, log=True, target=(tr.unit_price / med).values)
        out[("rel_median", 30)] = rel * loc.unit_price.median()
        # hedonic OLS with the new area's FE from the 30 local transactions
        h = HedonicOLS(station_fe=True).fit(pd.concat([tr, loc]))
        out[("ols_localfe", 30)] = h.predict(ev)
        # GPBoost: F2 trees + station random intercept (local transactions included)
        try:
            import gpboost as gpb
            tt = pd.concat([tr, loc])
            gm = gpb.GPModel(group_data=np.array(tt.station.astype(str).tolist(), dtype=object), likelihood="gaussian")
            ds = gpb.Dataset(tt[F2].values, np.log(tt.unit_price.values))
            bst = gpb.train(params={"learning_rate": 0.05, "verbose": -1, "num_threads": 1}, train_set=ds, gp_model=gm,
                            num_boost_round=300)
            p = bst.predict(data=ev[F2].values, group_data_pred=np.array(ev.station.astype(str).tolist(), dtype=object), predict_var=False,
                            pred_latent=False)
            out[("gpboost", 30)] = np.exp(np.asarray(p["response_mean"]))
        except Exception as e:  # noqa
            print("gpboost failed", s, e)
    return s, out


def _gpb_area(args):
    sample, s = args
    import gpboost as gpb
    d = load(sample)
    tr, pre, ev = split_area(d, s)
    tt = pd.concat([tr, pre.tail(30)])
    gm = gpb.GPModel(group_data=np.array(tt.station.astype(str).tolist(), dtype=object), likelihood="gaussian")
    ds = gpb.Dataset(tt[F2].values, np.log(tt.unit_price.values))
    bst = gpb.train(params={"learning_rate": 0.05, "verbose": -1, "num_threads": 1}, train_set=ds, gp_model=gm,
                    num_boost_round=300)
    p = bst.predict(data=ev[F2].values, group_data_pred=np.array(ev.station.astype(str).tolist(), dtype=object),
                    predict_var=False, pred_latent=False)
    return pd.DataFrame(dict(row_id=ev.row_id.values, station=s, method="gpboost", k=30,
                             pred=np.exp(np.asarray(p["response_mean"]))))


def backfill_gpboost(sample):
    p = PRED / f"calib_{sample}.csv"
    res = pd.read_csv(p)
    if (res.method == "gpboost").any():
        return res
    areas = HUBS if sample == "5" else AREAS
    try:
        import gpboost  # noqa: F401
    except ImportError:
        print("gpboost not installed: the GPBoost row of Table 16 is left empty")
        return res
    res = pd.concat([res] + par(_gpb_area, [(sample, s) for s in areas]), ignore_index=True)
    res.to_csv(p, index=False)
    return res


def calibration_predictions(sample, extras=True):
    """Return long frame: row_id, station, method, k, pred (post-split eval rows)."""
    p = PRED / f"calib_{sample}.csv"
    if p.exists():
        return backfill_gpboost(sample)
    d = load(sample)
    areas = HUBS if sample == "5" else AREAS
    rows = []
    # cheap methods from cached LOSAO + future predictions
    base = {"F0": get_oof(sample, "losao_future", "F0", F0), "F0_log": get_oof(sample, "losao_future", "F0", F0, log=True),
            "F1_log": get_oof(sample, "losao_future", "F1", F1, log=True), "F2_log": get_oof(sample, "losao_future", "F2", F2, log=True)}
    for s in areas:
        tr, pre, ev = split_area(d, s)
        for name, b in base.items():
            bs = b[b.station.astype(str) == s].set_index("row_id")
            pe = bs.loc[ev.row_id, "pred"].values
            rows.append(pd.DataFrame(dict(row_id=ev.row_id.values, station=s, method=f"{name}_uncal", k=0, pred=pe)))
            for k in KS:
                if len(pre) < k:
                    continue
                loc = pre.tail(k)
                pl = bs.loc[loc.row_id, "pred"].values
                if name == "F0":
                    adj = pe + np.mean(loc.unit_price.values - pl)
                else:
                    adj = pe * np.exp(np.mean(np.log(loc.unit_price.values) - np.log(pl)))
                rows.append(pd.DataFrame(dict(row_id=ev.row_id.values, station=s, method=f"{name}_ls", k=k, pred=adj)))
        rows.append(pd.DataFrame(dict(row_id=ev.row_id.values, station=s, method="local_mean", k=0, pred=tr.unit_price.mean())))
        for k in KS:
            if len(pre) >= k:
                rows.append(pd.DataFrame(dict(row_id=ev.row_id.values, station=s, method="local_mean", k=k,
                                              pred=pre.tail(k).unit_price.mean())))
    for s, out in par(_wr_area, [(sample, s, extras) for s in areas]):
        ev = split_area(d, s)[2]
        for (m, k), pred in out.items():
            rows.append(pd.DataFrame(dict(row_id=ev.row_id.values, station=s, method=m, k=k, pred=pred)))
    res = pd.concat(rows, ignore_index=True)
    res.to_csv(p, index=False)
    return res


def price_free_priors():
    """Node-place prior (+ metropolitan core) combined with an F2 model on log price net of station FE (18 areas)."""
    p = PRED / "calib_18_priors.csv"
    if p.exists():
        return pd.read_csv(p)
    import statsmodels.api as sm
    d = load("18")
    st = pd.read_csv(DATA / "node_place_indices.csv", index_col=0)

    def one(s):
        d_ = load("18")
        tr, pre, ev = split_area(d_, s)
        X = hedonic_matrix(tr, station_fe=True)
        b, *_ = np.linalg.lstsq(X.values, np.log(tr.unit_price.values), rcond=None)
        fe = pd.Series(b, index=X.columns)[[c for c in X.columns if c.startswith("st_")]]
        fe.index = [c[3:] for c in fe.index]
        y_net = np.log(tr.unit_price.values) - tr.station.astype(str).map(fe).values
        f = np.mean([lgb_fit(tr[F2], y_net, seed=sd).predict(ev[F2]) for sd in SEEDS], axis=0)
        resid = y_net - np.mean([lgb_fit(tr[F2], y_net, seed=sd).predict(tr[F2]) for sd in SEEDS[:1]], axis=0)
        smear = np.log(np.mean(np.exp(resid)))
        out = []
        for name, cols in (("prior_node_place", ["node", "place"]), ("prior_node_place_core", ["node", "place", "metro_core"])):
            o = st.loc[fe.index]
            m = sm.OLS(fe.values, sm.add_constant(o[cols])).fit()
            prior = float(m.predict(sm.add_constant(st[cols]).loc[[s]]).iloc[0])
            out.append(pd.DataFrame(dict(row_id=ev.row_id.values, station=s, method=name, k=0, pred=np.exp(f + prior + smear))))
        return pd.concat(out)

    res = pd.concat(par(one, AREAS), ignore_index=True)
    res.to_csv(p, index=False)
    return res


def pre_opening():
    """Songzhu natural experiments: TRA station (2018-10-28) and metro Green Line (2021-04-25)."""
    p = DATA / "pre_opening_songzhu.csv"
    if p.exists():
        return pd.read_csv(p)
    d = load("18")
    rows = []
    for ev_name, date in (("TRA station", "2018-10-28"), ("Metro Green Line", "2021-04-25")):
        date = pd.Timestamp(date)
        tr = d[(d.station.astype(str) != "Songzhu") & (d.date < date)]
        pre = d[(d.station.astype(str) == "Songzhu") & (d.date < date)].sort_values(["date", "row_id"])
        ev = d[(d.station.astype(str) == "Songzhu") & (d.date >= date)]
        a = ev.unit_price.values
        mape = lambda p_: 100 * np.mean(np.abs(p_ - a) / a)
        p0 = fit_predict(tr, ev, F0)
        row = dict(event=ev_name, n_pre=len(pre), n_post=len(ev), uncal=mape(p0), post_bias=100 * np.mean((p0 - a) / a))
        pl = fit_predict(tr, pre.tail(100), F0)
        for k in (30, 100):
            loc = pre.tail(k)
            row[f"probe{k}"] = 100 * np.mean((pl[-k:] - loc.unit_price.values) / loc.unit_price.values)
            w = np.r_[np.ones(len(tr)), np.full(k, WEIGHT)]
            row[f"wr{k}"] = mape(fit_predict(pd.concat([tr, loc]), ev, F0, w=w))
        loc = pre[pre.date < date - pd.DateOffset(months=12)].tail(100)
        if len(loc) == 100:
            w = np.r_[np.ones(len(tr)), np.full(100, WEIGHT)]
            row["wr100_12m_before"] = mape(fit_predict(pd.concat([tr, loc]), ev, F0, w=w))
        rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv(p, index=False)
    save_table(res.round(1), "TableS6_pre_opening_songzhu")
    return res


def summarize(sample, calib):
    d = load(sample)[["row_id", "unit_price", "station"]]
    c = calib.merge(d.drop(columns="station"), on="row_id")
    rows = []
    for (m, k, s), g in c.groupby(["method", "k", "station"]):
        r = area_metrics(g.unit_price, g.pred)
        rows.append(dict(method=m, k=k, station=s, **r))
    return pd.DataFrame(rows)


def boot_diff(a, b, n=2000, seed=42):
    """Station-level bootstrap CI of mean(a) − mean(b) (paired by station)."""
    diff = (a - b).dropna().values
    rng = np.random.default_rng(seed)
    bs = [rng.choice(diff, len(diff)).mean() for _ in range(n)]
    return diff.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def tables():
    s18 = summarize("18", pd.concat([calibration_predictions("18"), price_free_priors()]))
    s5 = summarize("5", calibration_predictions("5"))
    s18.to_csv(DATA / "calibration_area_metrics_18.csv", index=False)
    s5.to_csv(DATA / "calibration_area_metrics_5.csv", index=False)
    mm = lambda s, m, k: s[(s.method == m) & (s.k == k)].set_index("station")
    pre = pre_opening()

    # ---- Table 15
    rows = []
    for lab, m in (("F0 + level shift", "F0_ls"), ("F0 + weighted retraining", "wr"), ("Local mean", "local_mean")):
        row = {"Method": lab}
        for k in (0,) + KS:
            mk = m if k > 0 else ("F0_uncal" if m != "local_mean" else "local_mean")
            t = mm(s18, mk, k)
            row[f"k = {k}"] = f"{t.MAPE.mean():.1f} / {fmt(t.R2.mean(), 2)}"
        rows.append(row)
    t15 = save_table(pd.DataFrame(rows), "Table15_fewshot_by_method",
                     note=f"18 areas; mean MAPE (%) / mean station-level R². Weight {WEIGHT:.0f}. At k = 300 the mean is over "
                          f"{len(mm(s18, 'wr', 300))} areas. At k = 0 the local mean predicts the overall training mean.")

    # ---- Table 14 (ladder)
    u = mm(s18, "F0_uncal", 0).MAPE.mean()
    lad = [("Uncalibrated (direct transfer of F0)", "None", u),
           ("Price-free prior: node + place", "Station indicators, no prices", mm(s18, "prior_node_place", 0).MAPE.mean()),
           ("Price-free prior: node + place + metropolitan core", "Station and regional indicators, no prices",
            mm(s18, "prior_node_place_core", 0).MAPE.mean()),
           ("Local mean (k = 30)", "30 prices", mm(s18, "local_mean", 30).MAPE.mean()),
           ("Level shift (k = 30)", "30 prices", mm(s18, "F0_ls", 30).MAPE.mean())]
    for k in KS:
        t = mm(s18, "wr", k)
        lad.append((f"Weighted retraining (k = {k})", f"{k} prices" + (f" ({len(t)} areas)" if len(t) < 18 else ""), t.MAPE.mean()))
    t14 = pd.DataFrame([{"Type of local information": a, "Local data required": b, "Mean MAPE (%)": round(c, 1),
                         "Change relative to uncalibrated (pp)": "–" if i == 0 else fmt(c - u, 1, True)} for i, (a, b, c) in enumerate(lad)])
    t14.loc[len(t14)] = ["Pre-opening transactions, weighted retraining (Songzhu, k = 30 → 100)", "30–100 pre-opening prices",
                         f"{pre.uncal.mean():.1f} → {pre.wr30.mean():.1f} → {pre.wr100.mean():.1f}", "Mean of the two Songzhu events only"]
    save_table(t14, "Table14_local_information_ladder",
               note="18 areas, LOSAO + future, mean station-level MAPE. Priors predict the new area's baseline from indicators "
                    "estimated on the other 17 areas, combined with an F2 model on log price net of station FE.")

    # ---- Table 16
    meth = [("F0 (raw unit price), uncalibrated", "F0_uncal", 0), ("F2 (log), uncalibrated", "F2_log_uncal", 0),
            ("F0 (raw unit price) + level shift", "F0_ls", 30), ("F0 (log) + level shift", "F0_log_ls", 30),
            ("F1 (log) + level shift", "F1_log_ls", 30), ("F2 (log) + level shift", "F2_log_ls", 30),
            ("Model relative to probe median (F2)", "rel_median", 30), ("Hedonic OLS + local fixed effect", "ols_localfe", 30),
            ("GPBoost (F2 + station random intercept)", "gpboost", 30), ("F0 (raw unit price) + weighted retraining", "wr", 30)]
    rows = []
    for lab, m, k in meth:
        row = {"Method": lab}
        for s, name in ((s5, "5 hubs"), (s18, "18 areas")):
            t, ref = mm(s, m, k), mm(s, "wr", 30)
            if len(t) == 0:
                row[f"{name} MAPE (%)"] = "–"; row[f"{name}: difference [95% CI]"] = "–"; continue
            row[f"{name} MAPE (%)"] = round(t.MAPE.mean(), 1)
            if m == "wr":
                row[f"{name}: difference [95% CI]"] = "–"
            else:
                dm, lo, hi = boot_diff(t.MAPE, ref.MAPE)
                row[f"{name}: difference [95% CI]"] = f"{fmt(dm, 1, True)} [{fmt(lo, 1, True)}, {fmt(hi, 1, True)}]"
        rows.append(row)
    extra = (f"Mean bias of model relative to probe median (18 areas): {mm(s18, 'rel_median', 30).bias.mean():+.0f}%; "
             f"GPBoost mean bias: {mm(s18, 'gpboost', 30).bias.mean():+.0f}%.") if len(mm(s18, "gpboost", 30)) else ""
    t16 = save_table(pd.DataFrame(rows), "Table16_calibration_methods_k30",
                     note="Positive differences = worse than weighted retraining; 95% CIs from a station-level bootstrap (2000 replicates). " + extra)
    return t14, t15, t16, s5, s18


def table17():
    rows = []
    for sample in ("5", "18"):
        d = load(sample)
        areas = HUBS if sample == "5" else AREAS
        # hedonic OLS: random five-fold with station FE
        from common import folds
        pr = np.zeros(len(d))
        for tr, te in folds(d, "random"):
            pr[te] = HedonicOLS(station_fe=True).fit(d.iloc[tr]).predict(d.iloc[te])
        rnd_ols = by_area(d.assign(pred=pr))
        # LOSAO: log commercial density instead of FE
        pl = np.zeros(len(d)); post = {}
        for s in areas:
            m = d.station.astype(str) == s
            h = HedonicOLS(station_fe=False, dens=True).fit(d[~m])
            pl[m.values] = h.predict(d[m])
            tr, pre, ev = split_area(d, s)
            h2 = HedonicOLS(station_fe=False, dens=True).fit(tr)
            loc = pre.tail(30)
            shift = np.mean(np.log(loc.unit_price.values) - h2.predict_log(loc))
            a = ev.unit_price.values
            lp = h2.predict_log(ev)
            post[s] = (100 * np.mean(np.abs(np.exp(lp + h2.sigma2 / 2) - a) / a),
                       100 * np.mean(np.abs(np.exp(lp + shift + h2.sigma2 / 2) - a) / a))
        los_ols = by_area(d.assign(pred=pl))
        lg_rnd = by_area(get_oof(sample, "random", "F0", F0))
        lg_los = by_area(get_oof(sample, "losao", "F0", F0))
        cal = pd.read_csv(DATA / f"calibration_area_metrics_{sample}.csv")
        g = lambda m, k: cal[(cal.method == m) & (cal.k == k)].MAPE.mean()
        po = pd.DataFrame(post, index=["u", "c"]).T
        for lab, r, l, pu, pc in (("Hedonic OLS (log, FE)", rnd_ols, los_ols, po.u.mean(), po.c.mean()),
                                  ("LightGBM F0", lg_rnd, lg_los, g("F0_uncal", 0), g("F0_ls", 30))):
            rows.append({"Sample": "5 hubs" if sample == "5" else "18 areas", "Model": lab,
                         "Random five-fold MAPE (%)": round(r.MAPE.mean(), 1), "LOSAO R²": fmt(l.R2.mean(), 2),
                         "LOSAO MAPE (%)": round(l.MAPE.mean(), 1), "LOSAO absolute level bias (%)": round(l.bias.abs().mean(), 1),
                         "MAE after oracle calibration (NT$/m²)": f"{l.oracle_MAE.mean():,.0f}", "Within-area ρ": round(l.rho.mean(), 2),
                         "Post-split MAPE: uncalibrated → level shift (k = 30)": f"{pu:.1f} → {pc:.1f}"})
    t = pd.DataFrame(rows)
    save_table(t, "Table17_hedonic_vs_lightgbm",
               note="Hedonic OLS: log unit price; year–quarter FE; log main area, log land area, floor and its square, rooms, "
                    "living rooms, age and its square, parking, distance and its square; station FE under random CV and log "
                    "commercial density (1000 m) under LOSAO; retransformed with exp(σ²/2). Calibration shifts the intercept by "
                    "the mean log residual of 30 local transactions.")
    return t


def figure6(s18):
    plot_style()
    mm = lambda m, k: s18[(s18.method == m) & (s18.k == k)].set_index("station").MAPE.reindex(AREAS)
    u, w30, w100 = mm("F0_uncal", 0), mm("wr", 30), mm("wr", 100)
    order = u.sort_values(ascending=False).index
    x = np.arange(len(order)); wd = 0.27
    fig, ax = plt.subplots(figsize=(10, 3.9))
    ax.bar(x - wd, u[order], wd, color=GREY, label="Uncalibrated")
    ax.bar(x, w30[order], wd, color=BLUE, label="Weighted retraining, k = 30")
    ax.bar(x + wd, w100[order], wd, color=ORANGE, label="Weighted retraining, k = 100")
    ax.set_xticks(x, order, rotation=45, ha="right")
    ax.set_ylabel("Post-split MAPE (%)")
    ax.legend(frameon=False, fontsize=8)
    ax.text(0.99, 0.95, f"Mean: {u.mean():.1f}% → {w30.mean():.1f}% → {w100.mean():.1f}%", transform=ax.transAxes, ha="right",
            fontsize=8, va="top")
    fig.tight_layout()
    fig.savefig(FIG / "Figure06_fewshot_calibration_by_area.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    t14, t15, t16, s5, s18 = tables()
    for t in (t14, t15, t16):
        print(t.to_string())
    print(table17().to_string())
    figure6(s18)
