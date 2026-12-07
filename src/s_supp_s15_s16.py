"""Supplementary Tables S15 and S16.

S15: reference coordinates of the 18 station areas (WGS84 and TWD97 / TM2 zone 121, EPSG:3826).
S16: full-period LOSAO results by feature set (R2 / MAPE / level bias), from data/area_metrics_18_losao_*.csv,
     which are written by s4_2_attribution_ablation_routing.py (run section 4.2 first).
"""
import pandas as pd
from pyproj import Transformer
from common import DATA, save_table

ORDER = ["Taipei", "Nangang", "Banqiao", "Taichung", "Zuoying", "Songshan", "Songzhu", "Kaohsiung",
         "Gangshan", "Yingge", "Hsinchu", "Miaoli", "Tainan", "Keelung", "Yilan", "Hualien", "Taitung", "Pingtung"]
REF_NAME = {"Taichung": "HSR Taichung (TRA Xinwuri)", "Zuoying": "HSR Zuoying (TRA Xinzuoying)",
            "Hsinchu": "HSR Hsinchu (TRA Liujia)", "Miaoli": "HSR Miaoli (TRA Fengfu)",
            "Tainan": "HSR Tainan (TRA Shalun)"}

# ---- Table S15 ----
st = pd.read_csv(DATA / "station_attributes.csv").set_index("station").loc[ORDER]
to_twd97 = Transformer.from_crs("EPSG:4326", "EPSG:3826", always_xy=True)
x, y = to_twd97.transform(st.ref_lon.values, st.ref_lat.values)
s15 = pd.DataFrame({
    "Station area": ORDER,
    "Rail type": st.rail_type.values,
    "Reference point": [REF_NAME.get(s, f"TRA {s}") for s in ORDER],
    "Latitude (WGS84)": st.ref_lat.round(4).values,
    "Longitude (WGS84)": st.ref_lon.round(4).values,
    "TWD97 x (m)": [f"{v:,.0f}" for v in x],
    "TWD97 y (m)": [f"{v:,.0f}" for v in y],
})
save_table(s15, "TableS15_station_reference_points",
           note="Distances to the station (Section 3.2, Tables S2 and S3) are measured from these points. "
                "The reference point is the TRA station, except for the five areas measured from the HSR station "
                "(the co-located TRA station is given in brackets). TWD97, Taiwan Datum 1997 / TM2 zone 121 (EPSG:3826).")

# ---- Table S16 ----
SETS = [("F0", "F0 (all features)"), ("F0-dens", "F0 − commercial density"),
        ("F1", "F1 (F0 − station identifiers)"), ("F2", "F2 (no station-level variables)")]


def cell(r):
    r2 = f"{r.R2:.2f}".replace("-", "−")
    bias = f"{r.bias:+.1f}".replace("-", "−")
    return f"{r2}/{r.MAPE:.1f}/{bias}"


cols, means = {}, []
for key, label in SETS:
    m = pd.read_csv(DATA / f"area_metrics_18_losao_{key}.csv").set_index("station").loc[ORDER]
    cols[label] = [cell(r) for r in m.itertuples()]
    means.append(f"{label}: " + f"{m.R2.mean():.2f}".replace("-", "−") + f"/{m.MAPE.mean():.1f}%")
s16 = pd.DataFrame({"Area": ORDER, **cols})
save_table(s16, "TableS16_LOSAO_by_feature_set",
           note="Each area is held out in turn and predicted by a model trained on the other 17 areas; values are "
                "computed within the held-out area (mean of two seeds). Cells: R2/MAPE (%)/level bias (%); level bias "
                "is the mean of (predicted − actual)/actual. 18-area means of R2/MAPE: " + "; ".join(means) + ". "
                "In the Supplementary Materials the F0 column reproduces Table 9 of the manuscript (original pipeline); "
                "the other three columns are these archived values. The F0 values here differ mainly in Taipei "
                "(see REPRODUCTION_NOTES.md, item 1).")
print(s15.to_string(index=False))
print(s16.to_string(index=False))
