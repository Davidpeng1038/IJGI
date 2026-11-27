"""Section 3.1 - Table 2 (station areas) and Figure 1 (study-area map).
Also writes the derived station attribute file used by later sections."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (AREAS, HUBS, RAIL_TYPE, N_RAIL, METRO_CORE, DATA, FIG, load, load_density,
                    load_ridership, ridership_2023_2025, station_fe, save_table, plot_style, fmt)


def station_attributes():
    d = load("18")
    dens = load_density()
    rid = ridership_2023_2025(load_ridership())
    fe = station_fe(d)
    g = d.groupby("station", observed=True)
    st = pd.DataFrame({
        "rail_type": [RAIL_TYPE[s] for s in AREAS],
        "municipality": g.city.agg(lambda x: x.astype(str).mode()[0]).reindex(AREAS).values,
        "n": g.size().reindex(AREAS).values,
        "mean_price": g.unit_price.mean().reindex(AREAS).values,
        "ridership_k": (rid / 1000).reindex(AREAS).values,
        "dens500": dens.dens500.values, "dens1000": dens.dens1000.values, "dens1500": dens.dens1500.values,
        "baseline_fe": fe.reindex(AREAS).values,
        "n_rail": [N_RAIL[RAIL_TYPE[s]] for s in AREAS],
        "metro_core": [int(s in METRO_CORE) for s in AREAS],
        "hub": [int(s in HUBS) for s in AREAS],
        "ref_lat": g.st_lat.first().reindex(AREAS).values, "ref_lon": g.st_lon.first().reindex(AREAS).values,
        "median_dist_km": g.distance.median().reindex(AREAS).values,
        "p95_dist_km": g.distance.quantile(0.95).reindex(AREAS).values,
    }, index=pd.Index(AREAS, name="station"))
    st.to_csv(DATA / "station_attributes.csv")
    return st


def table2(st):
    t = pd.DataFrame({
        "Station area": [s + (" †" if s in HUBS else "") for s in st.index],
        "Rail type": st.rail_type, "Municipality or county": st.municipality,
        "Transactions": st.n.map("{:,}".format),
        "Mean unit price (NT$/m²)": st.mean_price.round(0).astype(int).map("{:,}".format),
        "Mean monthly ridership (thousand, 2023–2025)": st.ridership_k.round(0).astype(int).map("{:,}".format),
        "Commercial density, 1000 m (per km²)": st.dens1000.round(0).astype(int).map("{:,}".format),
        "Baseline price FE (log)": st.baseline_fe.map(lambda v: fmt(v, 2, sign=True)),
    })
    save_table(t, "Table02_station_areas",
               note=f"† five original hubs. Total n = {int(st.n.sum()):,}. Ridership = sum of 2023–2025 monthly means of TRA, HSR "
                    "and metro (metro at Yingge set to 0). Baseline FE = station fixed effect from log unit price on station FE, "
                    "year–quarter FE, building attributes and distance, centered on the 18-area mean.")
    # Table S3-like distance summary
    s3 = pd.DataFrame({"Median distance (km)": st.median_dist_km.round(2), "95th percentile (km)": st.p95_dist_km.round(2)})
    s3.to_csv(DATA / "station_distance_summary.csv")
    return t


def coastline_mask(lon0=119.9, lon1=122.15, lat0=21.85, lat1=25.4, step=0.005):
    from global_land_mask import globe
    lons = np.arange(lon0, lon1, step)
    lats = np.arange(lat0, lat1, step)
    LO, LA = np.meshgrid(lons, lats)
    return LO, LA, globe.is_land(LA, LO).astype(float)


def _draw(ax, st, samp, box, step, markers, offsets, fs, skip=()):
    LO, LA, land = coastline_mask(box[0], box[1], box[2], box[3], step)
    ax.contourf(LO, LA, land, levels=[0.5, 1.5], colors=["#F2EFE9"])
    ax.contour(LO, LA, land, levels=[0.5], colors="#7F7F7F", linewidths=0.5)
    sub = samp[samp.lon.between(box[0], box[1]) & samp.lat.between(box[2], box[3])]
    ax.scatter(sub.lon, sub.lat, s=0.7, c="#9A9A9A", alpha=0.4, lw=0, rasterized=True)
    for rt, (mk, sz, col) in markers.items():
        s = st[(st.rail_type == rt) & st.ref_lon.between(box[0], box[1]) & st.ref_lat.between(box[2], box[3])]
        ax.scatter(s.ref_lon, s.ref_lat, marker=mk, s=sz, c=col, edgecolor="k", lw=0.5, zorder=5, label=rt)
        for name, r in s.iterrows():
            if name in skip:
                continue
            dx, dy = offsets.get(name, (0.06, -0.015))
            ax.text(r.ref_lon + dx, r.ref_lat + dy, name, fontsize=fs, zorder=6)
    ax.set_xlim(box[0], box[1]); ax.set_ylim(box[2], box[3])
    ax.set_aspect(1 / np.cos(np.radians((box[2] + box[3]) / 2)))


def figure1(st):
    plot_style()
    d = load("18")
    samp = d.sample(30000, random_state=42)
    markers = {"TRA + HSR + Metro": ("*", 170, "#C0392B"), "TRA + Metro": ("s", 55, "#2C6E9B"),
               "TRA (+ Metro 2026)": ("D", 50, "#7D3C98"), "TRA + HSR": ("^", 65, "#E07B22"),
               "TRA only": ("o", 50, "#27AE60")}
    fig, (ax, ins) = plt.subplots(1, 2, figsize=(10, 7.6), gridspec_kw=dict(width_ratios=[1.0, 1.05]))
    main_off = {"Zuoying": (-0.33, 0.0), "Kaohsiung": (-0.40, -0.06), "Gangshan": (-0.36, 0.03),
                "Taichung": (-0.33, -0.08), "Songzhu": (0.06, 0.02), "Yingge": (-0.08, -0.12),
                "Hsinchu": (0.06, -0.03), "Miaoli": (0.06, -0.03)}
    _draw(ax, st, samp, (119.9, 122.15, 21.85, 25.4), 0.005, markers, main_off, 7.5,
          skip=("Taipei", "Nangang", "Banqiao", "Songshan", "Keelung"))
    ax.set_xticks([120, 120.5, 121, 121.5, 122])
    ax.set_xlabel("Longitude (°E)"); ax.set_ylabel("Latitude (°N)")
    ax.legend(loc="lower right", fontsize=7.5, frameon=True, title="Rail type", title_fontsize=8)
    box = (121.38, 121.80, 24.93, 25.18)
    ax.add_patch(plt.Rectangle((box[0], box[2]), box[1] - box[0], box[3] - box[2], fill=False, lw=0.9, ec="k"))
    ax.set_title("(a) 18 station areas", loc="left")
    ins_off = {"Taipei": (-0.010, 0.010), "Songshan": (-0.012, -0.016), "Nangang": (0.006, 0.008),
               "Banqiao": (0.006, -0.012), "Keelung": (0.007, 0.004)}
    _draw(ins, st, samp, box, 0.002, markers, ins_off, 8)
    ins.set_xlabel("Longitude (°E)")
    ins.set_title("(b) Inset: Greater Taipei and Keelung", loc="left")
    for sp in ins.spines.values():
        sp.set_visible(True)
    fig.tight_layout()
    fig.savefig(FIG / "Figure01_study_area.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    st = station_attributes()
    print(table2(st).to_string())
    figure1(st)
