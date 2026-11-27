"""Section 4.5 - Table 13 (AOA, adversarial validation, probe) and Figure 5 (AOA shares)."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.neighbors import KDTree
from sklearn.model_selection import StratifiedKFold
from common import (F0, F2, DENS, AREAS, SPLIT_DATE, SEEDS, DATA, FIG, load, get_oof, lgb_fit, par, auc,
                    save_table, fmt, plot_style, ORANGE, BLUE)

N_REF = 40000      # reference training points for nearest-neighbour DI (random subsample, for tractability)
N_CVQ = 20000      # training points used to derive the AOA threshold
rng0 = np.random.default_rng(42)


def shap_weights(tr, feats):
    m = lgb_fit(tr[feats], tr.unit_price.values, seed=0)
    x = tr.sample(min(5000, len(tr)), random_state=42)[feats]
    c = m.booster_.predict(x, pred_contrib=True)[:, :-1]
    return np.abs(c).mean(axis=0)


def di_space(tr, te, feats):
    w = shap_weights(tr, feats)
    mu, sd = tr[feats].mean(), tr[feats].std().replace(0, 1)
    Xtr = ((tr[feats] - mu) / sd).values * w
    Xte = ((te[feats] - mu) / sd).values * w
    return Xtr, Xte


def aoa_share(tr, te, feats):
    Xtr, Xte = di_space(tr, te, feats)
    rng = np.random.default_rng(0)
    # mean pairwise distance in training data (sampled pairs)
    i, j = rng.integers(0, len(Xtr), 20000), rng.integers(0, len(Xtr), 20000)
    dbar = np.mean(np.linalg.norm(Xtr[i] - Xtr[j], axis=1))
    # CV threshold: DI of training points to training points of the other areas
    st = tr.station.astype(str).values
    cv_di = []
    q_idx = rng.choice(len(Xtr), min(N_CVQ, len(Xtr)), replace=False)
    for s in np.unique(st):
        ref = np.where(st != s)[0]
        ref = rng.choice(ref, min(N_REF, len(ref)), replace=False)
        q = q_idx[st[q_idx] == s]
        if len(q) == 0:
            continue
        dist, _ = KDTree(Xtr[ref]).query(Xtr[q], k=1)
        cv_di.append(dist[:, 0] / dbar)
    cv_di = np.concatenate(cv_di)
    q1, q3 = np.percentile(cv_di, [25, 75])
    thr = q3 + 1.5 * (q3 - q1)
    ref = rng.choice(len(Xtr), min(N_REF, len(Xtr)), replace=False)
    dist, _ = KDTree(Xtr[ref]).query(Xte, k=1)
    di = dist[:, 0] / dbar
    return 100 * np.mean(di <= thr), di, thr


def adversarial_auc(tr, te, feats, n=5000):
    a = te.sample(min(n, len(te)), random_state=0)[feats]
    b = tr.sample(min(n, len(tr)), random_state=0)[feats]
    X = pd.concat([a, b]); y = np.r_[np.ones(len(a)), np.zeros(len(b))]
    p = np.zeros(len(y))
    for f_tr, f_te in StratifiedKFold(5, shuffle=True, random_state=42).split(X, y):
        m = lgb_fit(X.iloc[f_tr], y[f_tr], seed=0, params=dict(n_estimators=200, objective="binary"))
        p[f_te] = m.predict(X.iloc[f_te])
    return auc(y, p)


def _fold(s):
    d = load("18")
    tr, te = d[d.station.astype(str) != s], d[d.station.astype(str) == s]
    sh2, di2, thr2 = aoa_share(tr, te, F2)
    sh2d, _, _ = aoa_share(tr, te, F2 + DENS)
    return s, dict(aoa_F2=sh2, aoa_F2_dens=sh2d, adv_auc=adversarial_auc(tr, te, F2), thr=thr2, di_median=np.median(di2))


def probes():
    d = get_oof("18", "losao_future", "F0", F0)
    out = {}
    for s in AREAS:
        g = d[(d.station.astype(str) == s) & (d.date < SPLIT_DATE)].sort_values("date").tail(30)
        out[s] = 100 * np.mean((g.pred - g.unit_price) / g.unit_price)
    return pd.Series(out)


def table13():
    p = DATA / "aoa_adversarial.csv"
    if p.exists():
        res = pd.read_csv(p, index_col=0)
    else:
        res = pd.DataFrame(dict(par(_fold, AREAS))).T.reindex(AREAS)
        res.to_csv(p)
    t9 = pd.read_csv(DATA / "table9_area_diagnostics.csv", index_col=0).reindex(AREAS)
    res["probe"] = probes()
    res["bias"] = t9.bias
    res["fail_earlier"] = t9.fail_earlier.astype(bool)
    res["fail_revised"] = t9.fail_revised.astype(bool)
    res.to_csv(DATA / "table13_values.csv")
    out = pd.DataFrame({"Area": AREAS, "AOA share, F2 (%)": res.aoa_F2.round(1).values,
                        "AOA share, F2 + commercial density (%)": res.aoa_F2_dens.round(1).values,
                        "Adversarial AUC": res.adv_auc.round(3).values,
                        "Probe bias, 30 transactions (%)": res.probe.map(lambda v: fmt(v, 1, True)).values,
                        "LOSAO level bias (%)": res.bias.map(lambda v: fmt(v, 1, True)).values,
                        "Fails earlier criterion": np.where(res.fail_earlier, "Yes", "No")})
    fe, fr = res.fail_earlier.values, res.fail_revised.values
    ab = res.bias.abs()
    sp = lambda x: spearmanr(x, ab)
    note = ("AUC for failing areas (earlier criterion): AOA F2 {:.2f}; AOA F2+density {:.2f}; adversarial {:.2f}; |probe| {:.2f}. "
            "Revised criterion: AOA {:.2f}, adversarial {:.2f}, |probe| {:.2f}. Spearman with |level bias|: AOA {:.2f} (p = {:.2f}); "
            "adversarial AUC {:.2f}; |probe| {:.2f} (p = {:.3g}). AOA range failing (revised) {:.1f}–{:.1f}%. DI weights = mean |SHAP| "
            "of the F2 model on training data; threshold Q3 + 1.5 IQR of station-grouped CV DI; nearest neighbours searched in a "
            "random subsample of {} training points.").format(
        auc(fe, -res.aoa_F2), auc(fe, -res.aoa_F2_dens), auc(fe, res.adv_auc), auc(fe, res.probe.abs()),
        auc(fr, -res.aoa_F2), auc(fr, res.adv_auc), auc(fr, res.probe.abs()),
        sp(res.aoa_F2).correlation, sp(res.aoa_F2).pvalue, sp(res.adv_auc).correlation,
        sp(res.probe.abs()).correlation, sp(res.probe.abs()).pvalue,
        res.aoa_F2[fr].min(), res.aoa_F2[fr].max(), N_REF)
    save_table(out, "Table13_AOA_adversarial_probe", note=note)
    return out, note, res


def figure5(res):
    plot_style()
    r = res.sort_values("aoa_F2")
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    col = np.where(r.fail_earlier, ORANGE, BLUE)
    ax.barh(r.index, r.aoa_F2, color=col)
    for i, (s, v) in enumerate(r.iterrows()):
        ax.text(v.aoa_F2 + 0.4, i, f"{v.aoa_F2:.1f}%  (bias {fmt(v.bias, 0, True)}%)", va="center", fontsize=7.3)
    ax.set_xlim(60, 112); ax.set_xticks([60, 70, 80, 90, 100])
    ax.set_xlabel("Share of transactions inside the AOA (%)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=ORANGE, label="Fails (earlier criterion)"), Patch(color=BLUE, label="Does not fail")],
              loc="lower right", fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "Figure05_AOA_share.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    t, n, res = table13(); print(t.to_string()); print(n)
    figure5(res)
