# 重現程式：鐵路站區房價模型的空間可轉移性（ijgi-4681472）

<!-- DOI 徽章：取得 Zenodo Concept DOI 後取消註解並把 XXXXXXX 換成數字
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)
-->

依稿件章節順序產出所有表格（Table 1–24）與圖（Figure 1–10）。

## 目錄結構

```
run_all.py                 依章節順序執行全部腳本，最後合併成 All_Tables.xlsx
src/
  common.py                資料清理、特徵組、LightGBM/享樂OLS、指標、驗證設計、預測快取
  s2_3_table1.py           2.3  Table 1
  s3_1_study_area.py       3.1  Table 2、Figure 1（同時產生 data/transactions_clean.csv）
  s3_4_s3_8_design_tables.py 3.4 Table 3；3.8 Figure 2
  s4_1_validation_designs.py 4.1 Table 4、Table 5
  s4_2_attribution_ablation_routing.py 4.2 Figure 3、Table 6、7、8
  s4_3_losao_18_california.py 4.3 Table 9、Table 10
  s4_4_node_place.py       4.4  Table 11、Figure 4、Table 12
  s4_5_applicability.py    4.5  Table 13、Figure 5
  s4_6_local_information.py 4.6 Table 14、15、Figure 6、Table 16、17
  s4_7_probe_threshold.py  4.7  Table 18、Figure 7、Table 19、Figure 8、Table 20
  s4_8_spatial_baselines.py 4.8 Table 21、Figure 9
  s4_9_moran_mgwr.py       4.9  Table 22、Figure 10（附 Table S11 Moran's I）
  s4_10_robustness.py      4.10 Table 23、Table 24
  export_tables.py         合併所有表格至 output/tables/All_Tables.xlsx
raw/                       原始輸入（交易、California、商業密度、TRA/HSR/MRT 運量、稿件）
data/                      清理後資料與中間結果（*.csv）
  transactions_clean.csv   190,190 筆清理後交易（含特徵）
  screening_log.csv        各篩選步驟剩餘/刪除筆數（Table S2）
  station_attributes.csv   18 站區屬性（類型、運量、密度、基準 FE、參考點）
  node_place_indices.csv   節點／場所指數
  california_regions.csv   California 資料＋12 個 k-means 區
  predictions/*.csv        各驗證設計的 out-of-fold 預測快取（刪除即重算）
output/tables/             Table01…Table24（CSV，UTF-8-BOM）＋ *_note.txt 表註＋ All_Tables.xlsx
output/figures/            Figure01…Figure10（PNG，300 dpi）
```

## 原始檔（放入 raw/，未附在壓縮檔內；短檔名或原檔名皆可，含亂碼前綴亦可）

| raw/ 檔名 | 原上傳檔 |
|---|---|
| housing.csv | houseing_price_cleaned_eng_1029.csv |
| california.csv | California_Housing_Dataset.csv |
| shops_density.csv | TR_shops_density_1030.csv |
| tr.csv / thsr.csv / mrt.csv | TR_eng_1028.csv / THSR_eng_1028.csv / MRT_eng_1029.csv |

## 執行

```bash
pip install -r requirements.txt
python run_all.py              # 全部
python run_all.py 4.6 4.7      # 指定章節
```

在 Spyder 執行時，子程式的錯誤訊息會直接印在主控台；若缺套件或缺原始檔，會在開始前列出。

環境變數：`SEEDS=0,1`（LightGBM 種子，預設兩個）、`N_JOBS=2`（平行 fold 數；每次擬合單執行緒）、`MGWR_DRAWS=10`。
全部重算在 2 核心機器約需 2–3 小時；預測已快取在 `data/predictions/`，重跑表格只需數分鐘。

## 與稿件設定的對應

- 篩選：2012/08–2026/05、單價 ≥ 1 萬元/m²、距站 ≤ 10 km、主建物面積 > 0 → **190,190 筆**，各站區筆數與平均單價與 Table 2 完全一致；五樞紐 70,016 筆。
- 參考點：清理檔中 Keelung、Yilan、Hualien、Taitung、Pingtung 的車站座標有誤，Tainan、Miaoli 改用高鐵站（`common.REF_OVERRIDE`）；修正後才能重現 190,190 筆。
- LightGBM：400 棵樹、學習率 0.05、31 葉、subsample 0.8、colsample 0.9、n_jobs = 1、種子 0/1（預測取兩種子平均），fold 種子 42。
- 切分日 2022-11-09（五樞紐時間跨度最後 20% 的起點，程式自動驗證一致）。
- 失效準則：修訂版 |level bias| ≥ 10% 或 relative MAPE ≥ 2；舊版 R² ≤ 0 或 MAPE ≥ 訓練平均基準。

## 已知差異（請在投稿前核對）

見 `REPRODUCTION_NOTES.md`：逐表列出重現值與稿件值的主要差異與可能原因。
