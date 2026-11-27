"""Shared data layer, models, metrics and validation designs.

All section scripts import from here. Raw inputs live in raw/, derived data in
data/, cached out-of-fold predictions in data/predictions/, and final tables and
figures in output/tables and output/figures.
"""
from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

# Windows consoles (cp950) cannot print symbols such as "−", "†", "²" used in the tables.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw"
DATA = ROOT / "data"
PRED = DATA / "predictions"
TAB = ROOT / "output" / "tables"
FIG = ROOT / "output" / "figures"
for p in (DATA, PRED, TAB, FIG):
    p.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------
# Constants (Sections 3.1-3.4, 3.8)
# ----------------------------------------------------------------------------
SEEDS = tuple(int(s) for s in os.environ.get("SEEDS", "0,1").split(","))
FOLD_SEED = 42
N_JOBS = int(os.environ.get("N_JOBS", "2"))  # parallel folds; each LightGBM fit is single-threaded
SPLIT_DATE = pd.Timestamp("2022-11-09")      # LOSAO + future split (start of final 20% of the five-hub span)
DATE_MIN, DATE_MAX = pd.Timestamp("2012-08-01"), pd.Timestamp("2026-06-01")
LGB_PARAMS = dict(n_estimators=400, learning_rate=0.05, num_leaves=31, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.9, n_jobs=1, verbose=-1)

HUBS = ["Taipei", "Nangang", "Banqiao", "Taichung", "Zuoying"]
AREAS = ["Taipei", "Nangang", "Banqiao", "Taichung", "Zuoying", "Songshan", "Songzhu",
         "Kaohsiung", "Gangshan", "Yingge", "Hsinchu", "Miaoli", "Tainan", "Keelung",
         "Yilan", "Hualien", "Taitung", "Pingtung"]
RAIL_TYPE = {**{s: "TRA + HSR + Metro" for s in HUBS},
             **{s: "TRA + Metro" for s in ["Songshan", "Songzhu", "Kaohsiung", "Gangshan"]},
             "Yingge": "TRA (+ Metro 2026)",
             **{s: "TRA + HSR" for s in ["Hsinchu", "Miaoli", "Tainan"]},
             **{s: "TRA only" for s in ["Keelung", "Yilan", "Hualien", "Taitung", "Pingtung"]}}
N_RAIL = {"TRA + HSR + Metro": 3, "TRA + Metro": 2, "TRA (+ Metro 2026)": 1, "TRA + HSR": 2, "TRA only": 1}
METRO_CORE = ["Taipei", "Nangang", "Songshan", "Banqiao"]

# Reference points. The cleaned file stores the TRA station for most areas; for the
# areas below the file's reference point is wrong or is not the one used in the paper
# (HSR stations for Tainan and Miaoli; corrected TRA coordinates for the TRA-only
# areas). With these, screening reproduces n = 190,190 and every area count of Table 2.
REF_OVERRIDE = {"Tainan": (22.9249, 120.2857), "Miaoli": (24.6056, 120.8253),
                "Keelung": (25.1319, 121.7400), "Yilan": (24.7546, 121.7583),
                "Hualien": (23.9929, 121.6013), "Taitung": (22.7937, 121.1233),
                "Pingtung": (22.6690, 120.4862)}

BUILDING = ["land_area", "main_area", "floor", "bedrooms", "living_rooms", "parking", "building_age"]
STATION_ID = ["city", "district", "station"]
DENS = ["dens500", "dens1000", "dens1500"]
F0 = STATION_ID + BUILDING + ["t", "distance"] + DENS
F1 = BUILDING + ["t", "distance"] + DENS
F2 = BUILDING + ["t", "distance"]
CATS = ["city", "district", "station"]
RAIL_VARS = ["log_ridership", "n_rail", "hsr", "metro"]


# Raw inputs: the short name used in raw/ and the original upload names that are also accepted
# (with or without a random prefix such as "09ac06aa-"), searched in raw/ and the project folder.
RAW_NAMES = {
    "housing.csv": ["houseing_price_cleaned_eng_1029.csv", "housing_price_cleaned_eng_1029.csv"],
    "california.csv": ["California_Housing_Dataset.csv"],
    "shops_density.csv": ["TR_shops_density_1030.csv"],
    "tr.csv": ["TR_eng_1028.csv"],
    "thsr.csv": ["THSR_eng_1028.csv"],
    "mrt.csv": ["MRT_eng_1029.csv"],
}


def raw_path(name: str) -> Path:
    cands = [name] + RAW_NAMES.get(name, [])
    for folder in (RAW, ROOT, ROOT / "data"):
        if not folder.exists():
            continue
        for c in cands:
            if (folder / c).exists():
                return folder / c
        for f in folder.glob("*.csv"):
            if any(f.name.lower().endswith(c.lower()) for c in cands[1:]):
                return f
    raise FileNotFoundError(
        f"Raw input '{name}' not found. Put it in {RAW} as '{name}' (or under its original name "
        f"{RAW_NAMES.get(name, [])}).")


def missing_raw():
    out = []
    for n in RAW_NAMES:
        try:
            raw_path(n)
        except FileNotFoundError:
            out.append((n, RAW_NAMES[n][0]))
    return out


def short(name: str) -> str:
    return name.strip().replace(" Station", "")


def haversine(lat1, lon1, lat2, lon2):
    r = 6371.0
    la1, lo1, la2, lo2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def _num(s):
    return pd.to_numeric(s.astype(str).str.replace(",", "").str.strip(), errors="coerce")


# ----------------------------------------------------------------------------
# Station-level inputs
# ----------------------------------------------------------------------------
def load_density() -> pd.DataFrame:
    d = pd.read_csv(raw_path("shops_density.csv"), encoding="utf-8-sig")
    d.columns = ["station", "dens500", "dens1000", "dens1500"]
    d["station"] = d.station.map(short)
    return d.set_index("station").loc[AREAS]


def load_ridership() -> pd.DataFrame:
    """Monthly ridership in long form: ym, station, system, volume."""
    out = []
    for f, sysname in [("tr.csv", "TRA"), ("thsr.csv", "HSR"), ("mrt.csv", "Metro")]:
        d = pd.read_csv(raw_path(f), encoding="utf-8-sig")
        d.columns = ["ym", "station", "volume"]
        d["station"] = d.station.map(short)
        d["volume"] = _num(d.volume)
        d["system"] = sysname
        out.append(d)
    r = pd.concat(out, ignore_index=True)
    return r


def ridership_2023_2025(r: pd.DataFrame, reconstruct_tra=False) -> pd.Series:
    """Sum over systems of the 2023-2025 mean monthly ridership (Table 2)."""
    r = r.copy()
    if reconstruct_tra:
        r = reconstruct_tra_break(r)
    w = r[(r.ym >= 202301) & (r.ym <= 202512)]
    m = w.groupby(["station", "system"]).volume.mean().unstack().reindex(AREAS)
    if "Metro" in m:
        m.loc["Yingge", "Metro"] = np.nan  # Sanying line opened 30 June 2026
    return m.fillna(0).sum(axis=1)


def reconstruct_tra_break(r: pd.DataFrame) -> pd.DataFrame:
    """Section 3.7 robustness: interpolate April 2019 and rebuild TRA ridership at Taichung
    and Zuoying from May 2019 as the pre-break level x the median growth rate of the
    other stations (2023-2025 mean / Jan 2017-Mar 2019 mean)."""
    r = r.copy()
    tra = r[r.system == "TRA"].pivot_table(index="ym", columns="station", values="volume")
    tra.loc[201904] = (tra.loc[201903] + tra.loc[201905]) / 2
    others = [c for c in tra.columns if c not in ("Taichung", "Zuoying", "Songzhu")]
    pre = tra.loc[201701:201903].mean()
    growth = float((tra.loc[202301:202512, others].mean() / pre[others]).median())
    for s in ("Taichung", "Zuoying"):
        tra.loc[tra.index >= 201905, s] = pre[s] * growth
    long = tra.stack().rename("volume").reset_index()
    long["system"] = "TRA"
    out = pd.concat([r[r.system != "TRA"], long[["ym", "station", "volume", "system"]]], ignore_index=True)
    out.attrs["growth"] = growth
    return out


# ----------------------------------------------------------------------------
# Transactions
# ----------------------------------------------------------------------------
def _floor(s: pd.Series) -> pd.Series:
    """Floor may be a list such as '6,7' (multi-floor unit); the lowest floor is used."""
    return pd.to_numeric(s.astype(str).str.split(",").str[0].str.strip(), errors="coerce")


def clean_transactions(write=True):
    """Section 3.1 screening. Returns (clean frame, screening log)."""
    d = pd.read_csv(raw_path("housing.csv"), encoding="utf-8-sig", low_memory=False)
    d = d.rename(columns={"City": "city", "District": "district", "Total Land Area": "land_area",
                          "Floor": "floor", "Bedrooms": "bedrooms", "Living Rooms": "living_rooms",
                          "Total Price": "total_price", "Unit Price": "unit_price",
                          "Parking Lot": "parking", "Main Building Area": "main_area",
                          "Transaction Date": "date", "Building Age": "building_age",
                          "Station Name": "station", "Latitude1": "st_lat", "Longitude1": "st_lon",
                          "Latitude2": "lat", "Longitude2": "lon", "Station Distance": "distance_file"})
    d["station"] = d.station.map(short)
    d["date"] = pd.to_datetime(d.date, format="%Y/%m/%d", errors="coerce")
    d["floor"] = _floor(d.floor)
    for s, (la, lo) in REF_OVERRIDE.items():
        m = d.station == s
        d.loc[m, "st_lat"], d.loc[m, "st_lon"] = la, lo
    d["distance"] = haversine(d.st_lat, d.st_lon, d.lat, d.lon)
    log = [("Raw residential transactions", len(d))]
    steps = [("Transaction date Aug 2012 - May 2026", (d.date >= DATE_MIN) & (d.date < DATE_MAX)),
             ("Unit price >= NT$10,000/m2", d.unit_price >= 10000),
             ("Distance to station <= 10 km", d.distance <= 10),
             ("Main building area > 0", d.main_area > 0)]
    keep = pd.Series(True, index=d.index)
    for name, m in steps:
        removed = int((keep & ~m.fillna(False)).sum())
        keep &= m.fillna(False)
        log.append((name, int(keep.sum()), removed))
    d = d[keep].copy()
    d["t"] = d.date.dt.year + (d.date.dt.dayofyear - 1) / 365.25
    d["yq"] = d.date.dt.year.astype(str) + "Q" + d.date.dt.quarter.astype(str)
    d["ym"] = d.date.dt.year * 100 + d.date.dt.month
    dens = load_density()
    d = d.join(dens, on="station")
    rid = ridership_2023_2025(load_ridership())
    d["log_ridership"] = np.log(d.station.map(rid))
    d["n_rail"] = d.station.map(lambda s: N_RAIL[RAIL_TYPE[s]])
    d["hsr"] = d.station.map(lambda s: int("HSR" in RAIL_TYPE[s]))
    d["metro"] = d.station.map(lambda s: int("+ Metro" in RAIL_TYPE[s] and "2026" not in RAIL_TYPE[s]))
    d["hub"] = d.station.isin(HUBS)
    d["loc_id"] = (d.lat.round(5).astype(str) + "_" + d.lon.round(5).astype(str))
    d = d.sort_values(["date", "station"]).reset_index(drop=True)
    d["row_id"] = np.arange(len(d))
    for c in CATS:
        d[c] = pd.Categorical(d[c])
    d["station"] = pd.Categorical(d.station.astype(str), categories=AREAS)
    if write:
        cols = ["row_id", "date", "yq", "t", "city", "district", "station", "hub", "lat", "lon",
                "st_lat", "st_lon", "distance", "land_area", "main_area", "floor", "bedrooms",
                "living_rooms", "parking", "building_age", "total_price", "unit_price"] + DENS + RAIL_VARS
        d[cols].to_csv(DATA / "transactions_clean.csv", index=False)
        pd.DataFrame(log, columns=["Step", "Records remaining", "Removed"]).to_csv(
            DATA / "screening_log.csv", index=False)
    return d, log


_CACHE = {}


def load(sample="18"):
    """sample: '18' (all areas) or '5' (five hubs)."""
    if "d" not in _CACHE:
        p = DATA / "transactions_clean.pkl"
        if p.exists():
            _CACHE["d"] = pd.read_pickle(p)
        else:
            d, _ = clean_transactions()
            d.to_pickle(p)
            _CACHE["d"] = d
    d = _CACHE["d"]
    if sample == "5":
        d = d[d.hub].copy()
        d["station"] = pd.Categorical(d.station.astype(str), categories=HUBS)
        for c in ("city", "district"):
            d[c] = pd.Categorical(d[c].astype(str))
        return d.reset_index(drop=True)
    return d


def tw97(lat, lon):
    from pyproj import Transformer
    tr = Transformer.from_crs(4326, 3826, always_xy=True)
    x, y = tr.transform(np.asarray(lon), np.asarray(lat))
    return np.asarray(x), np.asarray(y)


# ----------------------------------------------------------------------------
# Hedonic OLS (Section 3.3) and station fixed effects (Section 3.7)
# ----------------------------------------------------------------------------
def hedonic_matrix(d: pd.DataFrame, station_fe=True, dens=False, yq_levels=None, st_levels=None,
                   dist_sq=True):
    X = pd.DataFrame(index=d.index)
    X["log_main"] = np.log(d.main_area)
    X["log_land"] = np.log1p(d.land_area)
    X["floor"] = d.floor.fillna(d.floor.median())
    X["floor2"] = X.floor ** 2
    X["bedrooms"] = d.bedrooms
    X["living_rooms"] = d.living_rooms
    X["age"] = d.building_age
    X["age2"] = d.building_age ** 2
    X["parking"] = d.parking
    X["dist"] = d.distance
    if dist_sq:
        X["dist2"] = d.distance ** 2
    if dens:
        X["log_dens1000"] = np.log(d.dens1000)
    yq_levels = yq_levels if yq_levels is not None else sorted(d.yq.unique())
    yq = pd.Categorical(d.yq, categories=yq_levels)
    X = X.join(pd.get_dummies(yq, prefix="yq", drop_first=True, dtype=float).set_index(d.index))
    if station_fe:
        st_levels = st_levels if st_levels is not None else [s for s in AREAS if s in set(d.station.astype(str))]
        st = pd.Categorical(d.station.astype(str), categories=st_levels)
        X = X.join(pd.get_dummies(st, prefix="st", dtype=float).set_index(d.index))
    else:
        X["const"] = 1.0
    return X.astype(float)


class HedonicOLS:
    """log unit price ~ year-quarter FE + building attributes + distance (+ station FE or log density)."""

    def __init__(self, station_fe=True, dens=False):
        self.station_fe, self.dens = station_fe, dens

    def fit(self, d, y=None, w=None):
        self.yq = sorted(d.yq.unique())
        self.st = [s for s in AREAS if s in set(d.station.astype(str))] if self.station_fe else None
        X = hedonic_matrix(d, self.station_fe, self.dens, self.yq, self.st)
        ly = np.log(d.unit_price.values if y is None else y)
        sw = np.ones(len(d)) if w is None else np.asarray(w)
        Xw = X.values * np.sqrt(sw)[:, None]
        self.beta, *_ = np.linalg.lstsq(Xw, ly * np.sqrt(sw), rcond=None)
        res = ly - X.values @ self.beta
        self.sigma2 = float(np.average(res ** 2, weights=sw))
        self.cols = X.columns
        return self

    def predict_log(self, d):
        yq = [q if q in self.yq else self.yq[-1] for q in d.yq]
        dd = d.assign(yq=yq)
        X = hedonic_matrix(dd, self.station_fe, self.dens, self.yq, self.st).reindex(columns=self.cols, fill_value=0.0)
        return X.values @ self.beta

    def predict(self, d):
        return np.exp(self.predict_log(d) + self.sigma2 / 2)


def station_fe(d: pd.DataFrame, interact_distance=False):
    """Station FE (centered on the unweighted mean of the areas present) from the hedonic regression."""
    import statsmodels.api as sm
    X = hedonic_matrix(d, station_fe=True)
    m = sm.OLS(np.log(d.unit_price.values), X).fit()
    fe = m.params[[c for c in X.columns if c.startswith("st_")]]
    fe.index = [c[3:] for c in fe.index]
    return fe - fe.mean()


# ----------------------------------------------------------------------------
# LightGBM wrappers
# ----------------------------------------------------------------------------
def lgb_fit(X, y, seed=0, w=None, params=None):
    import lightgbm as lgb
    p = dict(LGB_PARAMS)
    if params:
        p.update(params)
    m = lgb.LGBMRegressor(random_state=seed, **p)
    m.fit(X, y, sample_weight=w)
    return m


def fit_predict(train, test, feats, seeds=SEEDS, log=False, w=None, target=None):
    """Average prediction over seeds. target: optional array replacing unit_price for training."""
    y = train.unit_price.values if target is None else target
    yt = np.log(y) if log else y
    preds = []
    for s in seeds:
        m = lgb_fit(train[feats], yt, seed=s, w=w)
        p = m.predict(test[feats])
        preds.append(np.exp(p) if log else p)
    return np.mean(preds, axis=0)


def par(fn, items):
    from joblib import Parallel, delayed
    if N_JOBS <= 1 or len(items) <= 1:
        return [fn(i) for i in items]
    return Parallel(n_jobs=N_JOBS, backend="loky")(delayed(fn)(i) for i in items)


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def r2(a, p):
    a, p = np.asarray(a, float), np.asarray(p, float)
    ss = ((a - a.mean()) ** 2).sum()
    return 1 - ((a - p) ** 2).sum() / ss if ss > 0 else np.nan


def area_metrics(a, p):
    from scipy.stats import spearmanr
    a, p = np.asarray(a, float), np.asarray(p, float)
    e = (p - a) / a
    res = a - p
    mae = np.abs(res).mean()
    oracle = np.abs(res - res.mean()).mean()
    return dict(n=len(a), MAE=mae, MAPE=100 * np.abs(e).mean(), bias=100 * e.mean(), R2=r2(a, p),
                rho=spearmanr(a, p).correlation if len(a) > 2 else np.nan,
                oracle_MAE=oracle, oracle_red=100 * (1 - oracle / mae) if mae > 0 else np.nan)


def by_area(df, pred_col="pred", group="station"):
    rows = []
    for s, g in df.groupby(group, observed=True):
        m = area_metrics(g.unit_price, g[pred_col])
        m["station"] = s
        rows.append(m)
    return pd.DataFrame(rows).set_index("station")


def pooled(df, pred_col="pred"):
    a, p = df.unit_price.values, df[pred_col].values
    return dict(R2=r2(a, p), MAPE=100 * np.mean(np.abs(p - a) / a), MAE=np.mean(np.abs(p - a)))


def macro(t: pd.DataFrame):
    return dict(MAE=t.MAE.mean(), MAPE=t.MAPE.mean(), bias=t.bias.mean(), abs_bias=t.bias.abs().mean(),
                R2=t.R2.mean(), R2_median=t.R2.median(), n_R2_le0=int((t.R2 <= 0).sum()), n=len(t))


def fail_revised(bias, mape, mape_random):
    return (np.abs(bias) >= 10) | (mape / mape_random >= 2)


def fail_earlier(r2_, mape, mape_bench):
    return (r2_ <= 0) | (mape >= mape_bench)


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    return roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan


# ----------------------------------------------------------------------------
# Validation designs with prediction caching
# ----------------------------------------------------------------------------
def _cache(name):
    return PRED / f"{name}.csv"


def cached(name, fn, cols=("row_id", "pred")):
    p = _cache(name)
    if p.exists():
        return pd.read_csv(p)
    out = fn()
    out[list(cols)].to_csv(p, index=False)
    return out


def grid_id(d, size_m=1000.0):
    x, y = tw97(d.lat.values, d.lon.values)
    return pd.Series((np.floor(x / size_m)).astype(int).astype(str) + "_" + (np.floor(y / size_m)).astype(int).astype(str),
                     index=d.index)


def group_kfold(groups, n_splits=5, seed=FOLD_SEED):
    """GroupKFold(shuffle=True) needs scikit-learn >= 1.6; older versions fall back to an
    equivalent shuffled assignment of groups to folds (results may then differ slightly)."""
    from sklearn.model_selection import GroupKFold
    groups = np.asarray(groups)
    try:
        yield from GroupKFold(n_splits, shuffle=True, random_state=seed).split(np.zeros(len(groups)), groups=groups)
        return
    except TypeError:
        pass
    uniq, inv, cnt = np.unique(groups, return_inverse=True, return_counts=True)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(uniq))
    order = order[np.argsort(-cnt[order], kind="stable")]
    load_ = np.zeros(n_splits); fold_of = np.empty(len(uniq), int)
    for g in order:
        f = int(np.argmin(load_)); fold_of[g] = f; load_[f] += cnt[g]
    gf = fold_of[inv]
    for f in range(n_splits):
        yield np.where(gf != f)[0], np.where(gf == f)[0]


def folds(d, design):
    """Yield (train_idx, test_idx) positional indices for the in-distribution / grouped designs."""
    from sklearn.model_selection import KFold, GroupKFold
    n = len(d)
    if design == "random":
        yield from KFold(5, shuffle=True, random_state=FOLD_SEED).split(np.zeros(n))
    elif design == "location":
        yield from group_kfold(d.loc_id.values)
    elif design == "block":
        yield from group_kfold(grid_id(d).values)
    elif design == "loco":
        for c in d.city.astype(str).unique():
            yield np.where(d.city.astype(str) != c)[0], np.where(d.city.astype(str) == c)[0]
    elif design == "losao":
        for s in d.station.astype(str).unique():
            yield np.where(d.station.astype(str) != s)[0], np.where(d.station.astype(str) == s)[0]
    elif design.startswith("temporal"):
        cut = pd.Timestamp("2024-05-01") if design == "temporal_may2024" else final20_date(d)
        yield np.where(d.date < cut)[0], np.where(d.date >= cut)[0]
    elif design == "rolling":
        for yr in range(2018, 2027):
            tr = np.where(d.date < pd.Timestamp(f"{yr}-01-01"))[0]
            te = np.where((d.date >= pd.Timestamp(f"{yr}-01-01")) & (d.date < pd.Timestamp(f"{yr + 1}-01-01")))[0]
            if len(te):
                yield tr, te
    elif design == "losao_future":
        for s in d.station.astype(str).unique():
            yield (np.where((d.station.astype(str) != s) & (d.date < SPLIT_DATE))[0],
                   np.where(d.station.astype(str) == s)[0])
    else:
        raise ValueError(design)


def final20_date(d):
    return d.date.sort_values().iloc[int(np.floor(0.8 * len(d)))]


def oof(d, design, feats, log=False, seeds=SEEDS, weight_fn=None, target=None):
    """Out-of-fold predictions. Returns frame aligned to d with column pred (NaN where not predicted)."""
    splits = list(folds(d, design))

    def run(sp):
        tr, te = sp
        w = None if weight_fn is None else weight_fn(d.iloc[tr])
        tgt = None if target is None else target[tr]
        return te, fit_predict(d.iloc[tr], d.iloc[te], feats, seeds, log=log, w=w, target=tgt)

    out = np.full(len(d), np.nan)
    for te, p in par(run, splits):
        out[te] = p
    return pd.DataFrame({"row_id": d.row_id.values, "pred": out})


def get_oof(sample, design, fs_name, feats, log=False, **kw):
    d = load(sample)
    name = f"{sample}_{design}_{fs_name}" + ("_log" if log else "")
    r = cached(name, lambda: oof(d, design, feats, log=log, **kw))
    return d.merge(r, on="row_id")


FEATURE_SETS = {"F0": F0, "F1": F1, "F2": F2, "F0-dens": [f for f in F0 if f not in DENS],
                "station_only": ["station"] + BUILDING + ["t", "distance"]}


def save_table(df: pd.DataFrame, name: str, index=False, note: str | None = None):
    df.to_csv(TAB / f"{name}.csv", index=index, encoding="utf-8-sig")
    if note:
        (TAB / f"{name}_note.txt").write_text(note, encoding="utf-8")
    return df


def fmt(x, nd=1, sign=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    return s.replace("-", "−")


def plot_style():
    import matplotlib as mpl
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 300, "figure.dpi": 110,
                         "axes.titlesize": 10, "axes.labelsize": 9})


ORANGE, BLUE, GREY = "#E07B22", "#2C6E9B", "#8C8C8C"
