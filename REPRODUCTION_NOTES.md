# Comparison of Reproduced Results with Manuscript Values

All values were recomputed by this code from the raw files in `raw/`. The direction of every overall conclusion is the same; the main numerical differences are listed below. Before submission, please decide whether to update the manuscript with the code's results or to revert the code to the original settings.

## Identical or Nearly Identical
| Item | Manuscript | Reproduced |
|---|---|---|
| Cleaned sample / five-hub sample | 190,190 / 70,016 | 190,190 / 70,016 (record count and mean unit price for each station area identical to Table 2) |
| Table 2 ridership, commercial density | — | Identical |
| Table 2 baseline FE | Taipei +1.19 … Taitung −0.34 | +1.20 … −0.39 (differences ≤ 0.05 except Taitung) |
| Table 4 five hubs random / location / block / temporal / rolling | 0.88 / 0.85 / 0.75 / 0.77 / 0.84 | 0.88 / 0.85 / 0.76 / 0.77 / 0.84 |
| Table 5 five-hub LOSAO MAPE / station-level R² | 41.3% / −1.49 | 41.7% / −1.52 |
| Table 6 ablation (five hubs) | Same table | Differences mostly within ±0.05 R² |
| Table 11 node/place regression R² | 0.437 / 0.282 / 0.539 / 0.852 | 0.443 / 0.289 / 0.548 / 0.853 |
| Table 12 gradient, Wald χ²(4) | 149.0 | 151.2 |
| Tables 15/16 calibration (18 station areas, WR30 / WR100 / WR300) | 18.6 / 18.1 / 17.8 | 18.7 / 18.1 / 17.8 |
| Table 16 hedonic + local FE difference | +1.9 [0.9, 2.8] | +1.8 [0.8, 2.7] |
| Table 16 GPBoost (five hubs) | 38.6 | 38.6 |
| Table 20 Taichung random 12-month probe | +8.0% | +7.6% |
| Table 21 spatial baselines | Same table | Differences mostly within ±0.02 R² |
| Table 23 random nominal/deflated R² | 0.913 / 0.911 | 0.913 / 0.911 |

## Main Differences
1. **18-station-area full-period LOSAO (Tables 5, 7, 9, 13, 17, 23, 24)**: station-level mean MAPE 36.8% (manuscript 34.1%), mean R² −0.80 (−0.50), pooled R² 0.08 (0.29). Almost all of the difference comes from **Taipei**: the reproduced bias is −68% (manuscript −31.5%). For the other 17 areas, the bias differs from the manuscript by mostly within 4 percentage points; the number of failures is still 16/18 under the revised criteria and 9/18 under the original criteria. Tests show that the Taipei result depends on how LightGBM routes unseen categories (city/district/station): removing the station identifier (F1) changes the bias to +19%, and switching to integer encoding also gives +19%; neither is −31.5%. The category encoding used in the manuscript's original pipeline needs to be confirmed.
2. **LOSAO + future uncalibrated MAPE**: 33.9% (manuscript 32.0%), for the same reason as above (Taipei, Nangang). This also enlarges the "change" values in Table 14 and the "Never" row of Table 19, but the calibrated values are almost identical.
3. **Table 19**: in the reproduction, ex-post failures are 13/18 (manuscript 14/18); at τ = 20%, there are 3 false alarms (Taichung, Kaohsiung, Yilan; the manuscript has 2). The arguments for the minimum-misclassification cutoff and the 15–25% range still hold. The 95th percentile of the null model is 16.9% (manuscript 14.7%).
4. **California (Table 10)**: the k-means regionalization varies with software version and random seed, so the individual values differ (e.g., F0 with income: LORO pooled R² 0.570 vs. 0.650 in the manuscript), but the direction — "random CV overestimates, region-level bias is large, WR30 improves" — is consistent.
5. **MGWR (Table 22)**: across 10 draws, the median intercept bandwidth is 41 [32–135] (manuscript 38 [35–63]) and the in-sample R² is 0.863 [0.821–0.876] (manuscript 0.872). The range of the distance bandwidth is wider (35–1526); for draws whose bandwidth approaches global, the share of significant coefficients falls at 0% or 100%. The distance coefficients for Banqiao and Taichung are still predominantly negative and Zuoying is not significant, consistent with the manuscript's conclusions, but the values for each hub differ from the manuscript.
6. **Taitung and Keelung reference points**: the code corrects these using the TRA station coordinates. The sign of Keelung's distance gradient differs from the manuscript (−3.8 vs. +7.5; neither is significant); the sample under the 5 km threshold is 179,098 records (manuscript 179,136).
7. **The "original pipeline" in Tables 4/6/21** (n = 70,002) is unavailable, so all values are computed with the re-implemented pipeline (n = 70,016).

8. **Table S16 (Supplementary Materials)**: the F0 − commercial density, F1, and F2 columns are identical to this archive (18-station-area mean R²/MAPE: −1.00/37.9%, −0.89/37.5%, −2.72/57.1%); the corresponding values in manuscript Table 7 are −0.74/36.2%, −0.92/37.5%, −2.76/57.5%. The F0 column uses the values from manuscript Table 9 (original pipeline); this archive's F0 is −0.80/36.8%, and the difference is the same as in item 1 (Taipei).
9. **Table S15 (Supplementary Materials)**: the reference point coordinates and the TWD97 conversion (EPSG:3826) are identical to this archive.

## Implementation Choices (where the manuscript does not specify)
- Metrics are computed after averaging the predictions of the two seeds.
- When the Floor field contains multiple floors (e.g., "6,7"), the lowest floor is used.
- The nearest-neighbour search for AOA uses a random subsample of 40,000 training points (to limit computation).
- Deflator: Banqiao transactions from 2012 are excluded; quarters with fewer than 200 transactions are interpolated; three-quarter moving average; base period 2025Q4.
