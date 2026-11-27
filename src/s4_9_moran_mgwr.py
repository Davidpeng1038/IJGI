"""Section 4.9 - residual spatial autocorrelation (Table S11), Table 22 (MGWR repeated sampling)
and Figure 10 (local distance coefficients)."""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (F0, HUBS, DATA, FIG, load, get_oof, folds, HedonicOLS, par, save_table, plot_style, tw97, ORANGE, BLUE, GREY)
from s4_8_spatial_baselines import data5, location_residual_moran, morans_i

N_DRAWS = int(os.environ.get("MGWR_DRAWS", "10"))
PER_HUB = 500


def table_s11():
    d = data5()
    rows = []
    for design in ("random", "block"):
        dd = d.merge(get_oof("5", design, "F0", F0)[["row_id", "pred"]], on="row_id")
        I, p, n = location_residual_moran(dd)
        rows.append(dict(model="LightGBM F0", design=design, scope="All hubs", I=I, p=p, n_locations=n))
        if design == "random":
            for h in HUBS:
                I, p, n = location_residual_moran(dd[dd.station.astype(str) == h])
                rows.append(dict(model="LightGBM F0", design=design, scope=h, I=I, p=p, n_locations=n))
    pr = np.zeros(len(d))
    for tr, te in folds(d, "block"):
        pr[te] = HedonicOLS(station_fe=True).fit(d.iloc[tr]).predict(d.iloc[te])
    I, p, n = location_residual_moran(d.assign(pred=pr))
    rows.append(dict(model="Hedonic OLS", design="block", scope="All hubs", I=I, p=p, n_locations=n))
    t = pd.DataFrame(rows).round(3)
    save_table(t, "TableS11_residual_morans_I", note="Location-level mean out-of-fold residuals; k = 8 nearest neighbours "
                                                     "(TWD97), row-standardized; 999 permutations.")
    return t


def mgwr_inputs():
    d = data5()
    # log unit price net of year-quarter FE
    ly = np.log(d.unit_price)
    d["y_net"] = ly - ly.groupby(d.yq).transform("mean")
    return d


def _draw(i):
    from mgwr.sel_bw import Sel_BW
    from mgwr.gwr import MGWR
    d = mgwr_inputs()
    rng = np.random.default_rng(100 + i)
    parts = []
    for h in HUBS:
        g = d[d.station.astype(str) == h]
        parts.append(g.iloc[rng.choice(len(g), PER_HUB, replace=False)])
    s = pd.concat(parts).drop_duplicates("loc_id")
    coords = s[["x_km", "y_km"]].values * 1000
    zs = lambda v: ((v - v.mean()) / v.std()).reshape(-1, 1)
    y = zs(s.y_net.values)
    X = np.hstack([zs(s.distance.values), zs(s.building_age.values.astype(float)), zs(np.log(s.main_area.values))])
    sel = Sel_BW(coords, y, X, multi=True, kernel="bisquare", fixed=False)
    bws = sel.search(criterion="AICc", multi_bw_min=[30], max_iter_multi=200)
    res = MGWR(coords, y, X, sel, kernel="bisquare", fixed=False).fit()
    crit = res.critical_tval()
    tv = res.params / res.bse
    sig = np.abs(tv) > np.asarray(crit)[None, :]
    out = s[["station", "x_km", "y_km", "lat", "lon"]].copy()
    out["b_dist"] = res.params[:, 1]
    out["sig_dist"] = sig[:, 1]
    out["draw"] = i
    summ = dict(draw=i, bw_intercept=bws[0], bw_distance=bws[1], bw_age=bws[2], bw_area=bws[3], R2=res.R2, n_loc=len(s),
                share_sig_dist=sig[:, 1].mean())
    return summ, out


def table22():
    p1, p2 = DATA / "mgwr_draws.csv", DATA / "mgwr_local_distance.csv"
    if p1.exists():
        summ, loc = pd.read_csv(p1), pd.read_csv(p2)
    else:
        res = par(_draw, list(range(N_DRAWS)))
        summ = pd.DataFrame([r[0] for r in res]); loc = pd.concat([r[1] for r in res])
        summ.to_csv(p1, index=False); loc.to_csv(p2, index=False)
    mr = lambda v, nd=0, pct=False: (f"{np.median(v) * (100 if pct else 1):.{nd}f}{'%' if pct else ''} "
                                     f"[{np.min(v) * (100 if pct else 1):.{nd}f}–{np.max(v) * (100 if pct else 1):.{nd}f}{'%' if pct else ''}]")
    rows = [("Bandwidth: intercept (neighbors)", mr(summ.bw_intercept)), ("Bandwidth: distance to station", mr(summ.bw_distance)),
            ("Bandwidth: building age", mr(summ.bw_age)), ("Bandwidth: log main building area", mr(summ.bw_area)),
            ("In-sample R²", mr(summ.R2, 3)), ("Unique locations per draw", mr(summ.n_loc)),
            ("Locations with significant distance coefficient, all hubs", mr(summ.share_sig_dist, 1, True))]
    t = pd.DataFrame(rows, columns=["Indicator", "Median [range] across draws"])
    t["Share of locations negative: median [range]"] = "–"
    t["Share of locations significant (corrected): median [range]"] = "–"
    for h in HUBS:
        g = loc[loc.station == h].groupby("draw")
        med = g.b_dist.median(); neg = g.b_dist.apply(lambda v: (v < 0).mean()); sg = g.sig_dist.mean()
        t.loc[len(t)] = [f"Within-hub median distance coefficient: {h}",
                         f"{np.median(med):.3f} [{med.min():.3f}, {med.max():.3f}]", mr(neg, 0, True), mr(sg, 0, True)]
    save_table(t, "Table22_MGWR_repeated_sampling",
               note=f"{N_DRAWS} stratified subsamples of {PER_HUB} transactions per hub; repeated addresses kept once. Dependent "
                    "variable: standardized log unit price net of year–quarter means; covariates standardized; adaptive bisquare "
                    "kernel; TWD97 coordinates; significance with da Silva & Fotheringham (2016) corrected critical t-values.")
    return t, loc


def figure10(loc):
    plot_style()
    g = loc[loc.draw == 0]
    fig, axes = plt.subplots(1, 5, figsize=(13, 3.3))
    vmax = np.nanpercentile(np.abs(g.b_dist), 98)
    for ax, h in zip(axes, HUBS):
        s = g[g.station == h]
        ax.scatter(s.x_km, s.y_km, s=5, c="#D0D0D0", lw=0)
        sg = s[s.sig_dist.astype(bool)]
        sc = ax.scatter(sg.x_km, sg.y_km, s=9, c=sg.b_dist, cmap="RdBu_r", vmin=-vmax, vmax=vmax, lw=0)
        st = load("5")
        r = st[st.station.astype(str) == h].iloc[0]
        x0, y0 = tw97([r.st_lat], [r.st_lon])
        ax.scatter(x0 / 1000, y0 / 1000, marker="*", s=120, c="k")
        ax.set_title(f"{h} ({100 * s.sig_dist.mean():.0f}% sig.)", fontsize=9)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    cb = fig.colorbar(sc, ax=axes, shrink=0.8, pad=0.01)
    cb.set_label("Local distance coefficient\n(significant locations)")
    fig.savefig(FIG / "Figure10_MGWR_local_distance.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    print(table_s11().to_string())
    t, loc = table22(); print(t.to_string())
    figure10(loc)
