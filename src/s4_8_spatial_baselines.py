"""Section 4.8 - Table 21 and Figure 9: spatially explicit baselines (five hubs).
XY (TWD97), OGC (oblique coordinates, 0-150 deg) and SL (RFSI-style features of the 10 nearest earlier
training transactions)."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neighbors import KDTree
from common import (F0, F2, HUBS, SEEDS, DATA, PRED, FIG, load, folds, final20_date, fit_predict, by_area, pooled,
                    tw97, par, save_table, fmt, plot_style, ORANGE, BLUE, GREY)

XY = ["x_km", "y_km"]
OGC = [f"ogc{a}" for a in range(0, 180, 30)]
SL = ["sl_mean", "sl_idw", "sl_dist", "sl_dist10"]
SETS = [("F0", "F0", F0), ("F0_XY", "F0 + XY", F0 + XY), ("F0_OGC", "F0 + OGC", F0 + OGC),
        ("F0_SL", "F0 + SL", F0 + SL), ("F2_SL", "F2 + SL", F2 + SL)]
DESIGNS = [("random", "Random five-fold"), ("block", "Spatial-block five-fold"),
           ("temporal", "Temporal holdout (final 20%)"), ("losao", "LOSAO (five-hub mean)")]


def data5():
    d = load("5")
    x, y = tw97(d.lat.values, d.lon.values)
    d["x_km"], d["y_km"] = x / 1000, y / 1000
    for a in range(0, 180, 30):
        t = np.radians(a)
        d[f"ogc{a}"] = d.x_km * np.cos(t) + d.y_km * np.sin(t)
    return d


def sl_features(d, train_idx, k=10):
    """For every row: features of its k nearest training transactions from earlier months (itself excluded)."""
    xy = d[["x_km", "y_km"]].values
    ym = d.ym.values
    price = d.unit_price.values
    tr_mask = np.zeros(len(d), bool); tr_mask[train_idx] = True
    out = np.full((len(d), 4), np.nan)
    months = np.unique(ym)
    tr_sorted = np.where(tr_mask)[0]
    tr_sorted = tr_sorted[np.argsort(ym[tr_sorted], kind="stable")]
    tr_ym = ym[tr_sorted]
    for m in months:
        pool = tr_sorted[: np.searchsorted(tr_ym, m, side="left")]
        q = np.where(ym == m)[0]
        if len(pool) < k:
            continue
        dist, ind = KDTree(xy[pool]).query(xy[q], k=k)
        nb = price[pool][ind]
        w = 1 / np.maximum(dist, 0.005)
        out[q] = np.c_[nb.mean(1), (nb * w).sum(1) / w.sum(1), dist.mean(1), dist[:, -1]]
    return pd.DataFrame(out, columns=SL, index=d.index), None



def _run(args):
    key, design, fold_i, tr, te = args
    d = data5()
    feats = dict((k, f) for k, _, f in SETS)[key]
    if key.endswith("SL"):
        sl, _ = sl_features(d, tr)
        d[SL] = sl.values
    return te, fit_predict(d.iloc[tr], d.iloc[te], feats)


def spatial_oof(key, design):
    p = PRED / f"5_{design}_{key}.csv"
    if p.exists():
        return pd.read_csv(p)
    d = data5()
    splits = list(folds(d, design))
    res = par(_run, [(key, design, i, tr, te) for i, (tr, te) in enumerate(splits)])
    out = np.full(len(d), np.nan)
    for te, pr in res:
        out[te] = pr
    r = pd.DataFrame({"row_id": d.row_id.values, "pred": out})
    r.to_csv(p, index=False)
    return r


def morans_i(xy, z, k=8, perms=999, seed=0):
    tree = KDTree(xy)
    _, ind = tree.query(xy, k=k + 1)
    ind = ind[:, 1:]
    z = z - z.mean()
    denom = (z ** 2).sum()
    I = (z * z[ind].mean(1)).sum() / denom
    rng = np.random.default_rng(seed)
    sims = np.empty(perms)
    for i in range(perms):
        zp = rng.permutation(z)
        sims[i] = (zp * zp[ind].mean(1)).sum() / denom
    p = (np.sum(sims >= I) + 1) / (perms + 1)
    return I, p


def location_residual_moran(d, pred_col="pred"):
    r = d.assign(res=d.unit_price - d[pred_col]).groupby("loc_id").agg(res=("res", "mean"), x=("x_km", "first"), y=("y_km", "first"))
    I, p = morans_i(r[["x", "y"]].values, r.res.values)
    return I, p, len(r)


def table21():
    d0 = data5()
    f20 = final20_date(d0)
    rows, per_hub = [], []
    for key, lab, _ in SETS:
        row = {"Feature set": lab}
        for design, dl in DESIGNS:
            dd = d0.merge(spatial_oof(key, design), on="row_id")
            if design == "losao":
                t = by_area(dd)
                row[dl] = f"{fmt(t.R2.mean(), 2)} / {t.MAPE.mean():.1f}%"
                per_hub.append(t.assign(set=lab).reset_index())
            else:
                p = pooled(dd[(dd.date >= f20) & dd.pred.notna()])
                row[dl] = f"{fmt(p['R2'], 2)} / {p['MAPE']:.1f}%"
            if design in ("random", "block"):
                row[f"_moran_{design}"] = location_residual_moran(dd)
        row["Residual Moran's I (random / block)"] = f"{row.pop('_moran_random')[0]:.3f} / {row.pop('_moran_block')[0]:.3f}"
        rows.append(row)
    ph = pd.concat(per_hub)
    ph.to_csv(DATA / "spatial_baselines_losao_by_hub.csv", index=False)
    save_table(pd.DataFrame(rows), "Table21_spatial_baselines_5hubs",
               note="Five hubs (n = 70,016); two seeds. First three columns pooled over the final 20% of the time span; LOSAO "
                    "column = mean of per-hub results. Moran's I from location-level out-of-fold residuals, k = 8 nearest "
                    "neighbours, 999 permutations. SL neighbours come only from the fold's training data and earlier months.")
    return pd.DataFrame(rows), ph


def figure9(ph):
    plot_style()
    sets = [lab for _, lab, _ in SETS]
    cols = [GREY, BLUE, "#6AA84F", ORANGE, "#7D3C98"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    x = np.arange(len(HUBS)); w = 0.16
    for ax, met, lab in ((axes[0], "R2", "LOSAO R²"), (axes[1], "MAPE", "LOSAO MAPE (%)")):
        for i, s in enumerate(sets):
            v = ph[ph.set == s].set_index("station").reindex(HUBS)[met]
            ax.bar(x + (i - 2) * w, v, w, color=cols[i], label=s)
        ax.set_xticks(x, HUBS); ax.set_ylabel(lab); ax.axhline(0, c="k", lw=0.6)
    axes[0].set_title("(a)", loc="left"); axes[1].set_title("(b)", loc="left")
    axes[1].legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "Figure09_spatial_baselines_losao.png", bbox_inches="tight")
    plt.close(fig)


def sl_neighbour_audit():
    """Table S8-style: neighbour source area and distance under LOSAO (F0+SL)."""
    d = data5()
    rows = []
    for tr, te in folds(d, "losao"):
        s = d.station.iloc[te[0]]
        xy = d[["x_km", "y_km"]].values
        dist, ind = KDTree(xy[tr]).query(xy[te][:: max(1, len(te) // 2000)], k=10)
        src = d.station.values[tr][ind.ravel()]
        rows.append(dict(held_out=s, median_nb_dist_km=np.median(dist), main_source=pd.Series(src).mode()[0],
                         nb_to_area_price_ratio=d.unit_price.values[tr][ind.ravel()].mean() / d.unit_price.iloc[te].mean()))
    tr, te = next(folds(d, "random"))
    dist, _ = KDTree(xy[tr]).query(xy[te][:5000], k=10)
    rows.append(dict(held_out="random five-fold", median_nb_dist_km=np.median(dist),
                     main_source=f"share < 5 m: {100 * np.mean(dist < 0.005):.0f}%", nb_to_area_price_ratio=np.nan))
    t = pd.DataFrame(rows)
    save_table(t.round(3), "TableS8_SL_neighbours_5hubs")
    return t


if __name__ == "__main__":
    t, ph = table21(); print(t.to_string())
    figure9(ph)
    print(sl_neighbour_audit())
