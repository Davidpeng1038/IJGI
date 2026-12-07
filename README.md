# Reproduction Code: Spatial Transferability of Railway Station-Area Housing Price Models (ijgi-4681472)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24583402.svg)](https://doi.org/10.5281/zenodo.24583402)

Produces all tables (Tables 1–24) and figures (Figures 1–10) in the order of the manuscript's sections, plus Supplementary Tables S15 and S16 (along with code-generated versions of Tables S1 and S11).

Corresponding manuscript: ijgi-4681472 (revised version, December 2026) and Supplementary Materials (Tables S1–S16, Figure S1).
Archive: Zenodo, <https://doi.org/10.5281/zenodo.24583402>; development version: <https://github.com/Davidpeng1038/IJGI>.

## Directory Structure

```
run_all.py                 Runs all scripts in section order, then merges the results into All_Tables.xlsx
src/
  common.py                Data cleaning, feature sets, LightGBM/hedonic OLS, metrics, validation designs, prediction cache
  s2_3_table1.py           2.3  Table 1
  s3_1_study_area.py       3.1  Table 2, Figure 1 (also produces data/transactions_clean.csv)
  s3_4_s3_8_design_tables.py 3.4 Table 3; 3.8 Figure 2
  s4_1_validation_designs.py 4.1 Table 4, Table 5
  s4_2_attribution_ablation_routing.py 4.2 Figure 3, Tables 6, 7, 8
  s4_3_losao_18_california.py 4.3 Table 9, Table 10
  s4_4_node_place.py       4.4  Table 11, Figure 4, Table 12
  s4_5_applicability.py    4.5  Table 13, Figure 5
  s4_6_local_information.py 4.6 Tables 14, 15, Figure 6, Tables 16, 17
  s4_7_probe_threshold.py  4.7  Table 18, Figure 7, Table 19, Figure 8, Table 20
  s4_8_spatial_baselines.py 4.8 Table 21, Figure 9
  s4_9_moran_mgwr.py       4.9  Table 22, Figure 10 (with Table S11 Moran's I)
  s4_10_robustness.py      4.10 Table 23, Table 24
  s_supp_s15_s16.py        S    Table S15 (station-area reference point coordinates, WGS84 and TWD97), Table S16 (full-period LOSAO by feature set)
  export_tables.py         Merges all tables into output/tables/All_Tables.xlsx
raw/                       Raw inputs (transactions, California, commercial density, TRA/HSR/MRT ridership)
manuscript/                Revised manuscript ijgi-4681472-done.tex and Supplementary_Materials-revised.tex
data/                      Cleaned data and intermediate results (*.csv)
  transactions_clean.csv   190,190 cleaned transactions (with features)
  screening_log.csv        Records remaining/removed at each screening step (Table S2)
  station_attributes.csv   Attributes of the 18 station areas (type, ridership, density, baseline FE, reference point)
  node_place_indices.csv   Node/place indices
  california_regions.csv   California data + 12 k-means regions
  predictions/*.csv        Out-of-fold prediction cache for each validation design (deleted files are recomputed)
output/tables/             Table01…Table24, TableS* (CSV, UTF-8-BOM) + *_note.txt table notes + All_Tables.xlsx
output/figures/            Figure01…Figure10 (PNG, 300 dpi)
```

## Raw Input Files (included in raw/; either the short name or the original file name works, including names with garbled prefixes)

| File name in raw/ | Original uploaded file |
|---|---|
| housing.csv | houseing_price_cleaned_eng_1029.csv |
| california.csv | California_Housing_Dataset.csv |
| shops_density.csv | TR_shops_density_1030.csv |
| tr.csv / thsr.csv / mrt.csv | TR_eng_1028.csv / THSR_eng_1028.csv / MRT_eng_1029.csv |

## Running

```bash
pip install -r requirements.txt
python run_all.py              # everything
python run_all.py 4.6 4.7      # selected sections
python run_all.py S            # rebuild only Tables S15 and S16 (requires the results of 4.2 first)
```

When run in Spyder, error messages from the sub-scripts are printed directly to the console; missing packages or missing raw files are listed before the run starts.

Environment variables: `SEEDS=0,1` (LightGBM seeds, two by default), `N_JOBS=2` (number of folds run in parallel; each fit is single-threaded), `MGWR_DRAWS=10`.
A full recomputation takes about 2–3 hours on a 2-core machine; predictions are cached in `data/predictions/`, so re-generating the tables takes only a few minutes.

## Correspondence with the Manuscript Settings

- Screening: 2012/08–2026/05, unit price ≥ NT$10,000/m², distance to station ≤ 10 km, main building area > 0 → **190,190 records**; the record count and mean unit price for each station area match Table 2 exactly; the five hubs account for 70,016 records.
- Reference points: the station coordinates for Keelung, Yilan, Hualien, Taitung, and Pingtung in the cleaned file are incorrect, and Tainan and Miaoli use the high-speed rail stations instead (`common.REF_OVERRIDE`); the 190,190 records can only be reproduced after this correction.
- LightGBM: 400 trees, learning rate 0.05, 31 leaves, subsample 0.8, colsample 0.9, n_jobs = 1, seeds 0/1 (predictions averaged over the two seeds), fold seed 42.
- Cutoff date 2022-11-09 (the start of the last 20% of the five hubs' time span; the code verifies this automatically).
- Failure criteria: revised version |level bias| ≥ 10% or relative MAPE ≥ 2; original version R² ≤ 0 or MAPE ≥ the training-mean baseline.

## Known Discrepancies (please check before submission)

See `REPRODUCTION_NOTES.md`: lists, table by table, the main differences between the reproduced values and the manuscript values, along with likely causes.

## Correspondence Between Supplementary Tables and This Archive

| Supplementary Materials | This archive |
|---|---|
| Table S1 Design and feature-set definitions | `output/tables/TableS1_design_definitions.csv` (operational definitions used by the code) |
| Table S2 Screening steps | `data/screening_log.csv` |
| Table S3 Distance-to-station distribution | `data/station_distance_summary.csv` (median and 95th percentile) |
| Table S8 SL neighbours (18 station areas) | `output/tables/TableS8_SL_neighbours_5hubs.csv` contains only the five-hub version |
| Table S11 Residual Moran's I | `output/tables/TableS11_residual_morans_I.csv` |
| Table S13 Commercial density | `raw/TR_shops_density_1030.csv`, `data/station_attributes.csv` |
| Table S15 Station-area reference point coordinates | `output/tables/TableS15_station_reference_points.csv` (coordinates identical to `common.REF_OVERRIDE` and `data/station_attributes.csv`) |
| Table S16 Full-period LOSAO by feature set | `output/tables/TableS16_LOSAO_by_feature_set.csv`; in the Supplementary Materials the F0 column uses the values from manuscript Table 9, and the other three columns are the values from this archive |

## Items the Manuscript Refers to as "See the Zenodo Archive" but Not Yet Included in This Archive (add them before uploading to Zenodo, or revise the manuscript text)

- The Google Places API extraction script for commercial density (query radius, categories, pagination) — manuscript Section 3.2; this archive contains only the extraction output `raw/TR_shops_density_1030.csv`.
- Results of the station-area × month panel models (LR, RF, XGBoost, LightGBM, MGWR, persistence) — manuscript Section 3.3.
- The single-feature SHAP summary plot from the original analysis — Figure 3 caption.
- The DI distribution for the five hubs — Section 4.5 (`data/aoa_adversarial.csv` in this archive contains only the AOA share, threshold, and median DI).
- The calibration-method comparison figure from the original analysis — Figure 6 caption.
- The Data Availability statement says the data "include the original transaction identifiers", but `data/transactions_clean.csv` contains only the sequential ID `row_id`.

## Software Versions

Manuscript Section 3.3 states Python 3.12, LightGBM 4.7.0, and scikit-learn 1.8.0; the versions of statsmodels, mgwr, and gpboost are still `[VERSION]` in the manuscript, and they are not pinned in `requirements.txt` either. Please confirm them with `pip freeze` in the execution environment and fill them into both the manuscript and `requirements.txt`.
