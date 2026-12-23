# 🌍 ERA5-Land Algeria — End-to-End Climate Data Mining Pipeline (2015–2026)

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Dataset](https://img.shields.io/badge/Dataset-ERA5--Land%20(ECMWF)-008080)](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land-monthly-means)
[![Region](https://img.shields.io/badge/Region-Algeria%20(GeoJSON)-006233)](dz.json)
[![Period](https://img.shields.io/badge/Period-Jan.%202015%20%E2%86%92%20Sept.%202026-informational)](Data/data_catalogue.md)
[![GPU](https://img.shields.io/badge/Acceleration-RAPIDS%20cuML%20%2F%20CUDA-76B900?logo=nvidia&logoColor=white)](Predictive_models/supervised.ipynb)
[![Deep Learning](https://img.shields.io/badge/PyTorch-AutoEncoder-EE4C2C?logo=pytorch&logoColor=white)](Predictive_models/unsupervised.ipynb)
[![Optimization](https://img.shields.io/badge/Tuning-Optuna%205.1.0-4B8BBE)](Predictive_models/supervised.ipynb)
[![Reproducibility](https://img.shields.io/badge/Seed-42%20(Deterministic)-brightgreen)](#installation-and-execution-guide)

> **Data Mining Practical Work Project — Master 2 SII / IASD (2026/2027)**  
> **University of Science and Technology Houari Boumediene (USTHB)** — Faculty of Computer Science  
> **Supervision:** Dr. Houacine & Houacine

An **end-to-end framework** for climate data auditing, preprocessing, GPU-accelerated supervised classification, and unsupervised regime clustering applied to **ERA5-Land (ECMWF)** monthly averaged reanalysis data over Algeria (**141 months**, January 2015 – September 2026).

---

## 📌 Table of Contents

1. [Overview and Key Results](#-overview-and-key-results)
2. [Repository Architecture and Global Pipeline](#-repository-architecture-and-global-pipeline)
3. [Dataset and Variable Dictionary](#-dataset-and-variable-dictionary)
4. [Phase 0 — Data Quality Audit (CACTUV Framework)](#-phase-0--data-quality-audit-cactuv-framework)
5. [Phase 1 — ECMWF Data Correction and Territorial Filtering](#-phase-1--ecmwf-data-correction-and-territorial-filtering)
6. [Phase 2 — Exploratory Data Analysis (EDA)](#-phase-2--exploratory-data-analysis-eda)
7. [Phase 3 — Preprocessing and Feature Engineering](#-phase-3--preprocessing-and-feature-engineering)
8. [Phase 4 — Supervised Modeling (GPU / RAPIDS cuML)](#-phase-4--supervised-modeling-gpu--rapids-cuml)
9. [Phase 5 — Unsupervised Modeling (Clustering 2015–2026)](#-phase-5--unsupervised-modeling-clustering-20152026)
10. [Installation and Execution Guide](#-installation-and-execution-guide)
11. [Technical Notes, Known Limitations, and Roadmap](#-technical-notes-known-limitations-and-roadmap)
12. [References](#-references)

---

## 🎯 Overview and Key Results

### Project Objectives

Following the project specification ([`Project-DM-2026-2027.pdf`](Project-DM-2026-2027.pdf)), this repository implements a complete three-phase data mining workflow:

1. **Data Analysis, Correction, and Preprocessing:** CACTUV data quality audit, remediation of an official ECMWF defect spanning 18 months (Sep. 2022 – Feb. 2024), vector masking of Algeria (`dz.json`), multi-scale exploratory analysis, `2×2` spatial downscaling (factor of 4 reduction), unit conversions, and physics-grounded feature engineering.
2. **Supervised Learning:** Multi-class classification of 2-meter temperature discretized into **3 equal-width intervals** (`0 = Cold`, `1 = Temperate`, `2 = Hot`) using a strict chronological **80/20** split, benchmarking **7 models** (base learners, ensembles, and stacking), class-imbalance resampling (`RandomUnderSampler`, `SMOTE`, `SMOTEENN`), and GPU-accelerated hyperparameter optimization with **Optuna**.
3. **Unsupervised Learning:** Discovery of annual climate regimes (2015–2026) from 2-meter temperature (`t2m`) and surface net thermal radiation (`str`) using **4 clustering paradigms** (`K-Means`, `DBSCAN`, `AGNES`, `AutoEncoder-KMeans`), followed by decade-long climate evolution analysis.

### Executive Summary of Results

| Key Metric | Result | Source |
| :--- | :--- | :--- |
| **Global Data Quality Index (CACTUV DQI)** | **98.87%** (100% on 5/6 dimensions; 93.23% completeness due to Mediterranean sea mask) | [`Data_quality.ipynb`](Data_quality/Data_quality.ipynb) |
| **ECMWF Defect Remediation (2022–2024)** | **0.0000%** deviation across 18 healthy overlap months; 2023 `ssr` restored from `7.60` → **`14.45 MJ/m²`** (global) / **`14.38 MJ/m²`** (Algeria) | [`fixing_data.ipynb`](Data_preprocesing/fixing_data.ipynb) |
| **Algeria Territorial Filtering** | **21,359 / 38,064** grid points (`56.1%`) at `0.1°`; **5,446 / 9,464** pixels (`57.5%`) after `2×2` aggregation (`0.2°`) | [`fixing_data.ipynb`](Data_preprocesing/fixing_data.ipynb), [`preprocessing_pipeline.ipynb`](Data_preprocesing/preprocessing_pipeline.ipynb) |
| **Supervised Tabular Dataset** | **767,886** observations (**609,952** train / **157,934** test), **18** clean physical features | [`supervised.ipynb`](Predictive_models/supervised.ipynb) |
| **Best Supervised Model (Baseline)** | **Random Forest (cuML GPU):** Accuracy = **`0.9422`**, Macro F1 = **`0.9347`**, Macro AUC = **`0.9934`** | [`supervised.ipynb`](Predictive_models/supervised.ipynb) |
| **Best Supervised Model (Optuna)** | **Random Forest (Optuna):** Accuracy = **`0.9426`**, Macro F1 = **`0.9350`**, Macro AUC = **`0.9936`** (`+1.34 pp` Macro F1 on KNN) | [`supervised.ipynb`](Predictive_models/supervised.ipynb) |
| **Best Class-Balance Resampling** | **SMOTE:** Balanced Accuracy / Macro Recall = **`0.9381`** (vs. `0.9349` baseline on 100k samples) | [`supervised.ipynb`](Predictive_models/supervised.ipynb) |
| **Clustering Consensus (38-D Space)** | **K-Means (`k=2`) ≡ AGNES Ward (`k=2`)** (`ARI = 1.000`, Silhouette = **`0.1186`**, DBI = **`1.8658`**, CHI = **`2.5145`**) | [`unsupervised.ipynb`](Predictive_models/unsupervised.ipynb) |
| **PyTorch AutoEncoder (3D Latent)** | Final MSE = **`0.000068`** (350 epochs); latent Silhouette = **`0.2410`** (`k=4`) | [`unsupervised.ipynb`](Predictive_models/unsupervised.ipynb) |
| **Decade-Long Climate Signal** | Regime shift around **2020**: **`23.24 °C`** (2015, 2017–2019) vs. **`24.07 °C`** (2016, 2020–2026; peak **`24.58 °C`** in 2024) | [`unsupervised.ipynb`](Predictive_models/unsupervised.ipynb) |

---

## 🏗️ Repository Architecture and Global Pipeline

### Directory Structure

```text
Era5-algeria-mining/
├── README.md                                  # Full project documentation
├── Project-DM-2026-2027.pdf                   # Assignment brief & specifications (USTHB M2 SII)
├── dz.json                                    # Algeria vector boundaries GeoJSON (~6.4 MB)
├── Data/
│   └── data_catalogue.md                      # Detailed ERA5-Land variable dictionary
├── Data_quality/
│   └── Data_quality.ipynb                     # CACTUV data quality audit on raw global data
├── Data_preprocesing/
│   ├── fixing_data.ipynb                      # ECMWF defect fix (2022–2024) + Algeria GeoJSON masking
│   └── preprocessing_pipeline.ipynb           # 2×2 aggregation, unit conversion, FE, export & ML split
├── EDA/
│   ├── EDA.ipynb                              # Comprehensive exploratory data analysis (16 sections)
│   └── output.png                             # Map of coastal missing values inside Algeria
└── Predictive_models/
    ├── supervised.ipynb                       # 7 GPU/CPU models + Resampling + Optuna optimization
    └── unsupervised.ipynb                     # K-Means, DBSCAN, AGNES, AutoEncoder-KMeans (2015–2026)
```

> **Note on data files:** large raw and intermediate artifacts (`data_stream-moda.nc`, `data_stream-moda_CORRIGE.nc`, `data_algeria.nc`, `data_algeria_preprocessed.nc`, `data_algeria_tabular.parquet`, `supervised_train.csv`, `supervised_test.csv`, `unsupervised_climate_trends.csv`, `unsupervised_climate_trends_filled.csv`) are kept locally / on Google Drive and are not committed to Git to keep the repository lightweight.

### End-to-End Pipeline Diagram

```mermaid
flowchart TD
    A["Raw ERA5-Land (data_stream-moda.nc)<br/>141 months × 183 × 208 (0.1°) | 12 variables"] --> B["Data_quality.ipynb<br/>CACTUV Audit → DQI = 98.87%"]
    A --> C["fixing_data.ipynb<br/>Replace 7 accumulated vars (18 months)<br/>via 'by hour of day' 00:00 UTC product"]
    C1["ECMWF CDS Fix File<br/>(2022-01 → 2024-12)"] --> C
    C --> D["data_stream-moda_CORRIGE.nc<br/>Validation: 0.0000% diff on 18 healthy months"]
    D --> E["Algeria Vector Masking<br/>GeoJSON (dz.json) + regionmask<br/>21,359 / 38,064 pts (56.1%)"]
    E --> F["data_algeria.nc"]
    F --> G["EDA.ipynb<br/>Time series, maps, correlations,<br/>distributions, CV & coastal mask"]
    F --> H["preprocessing_pipeline.ipynb<br/>2×2 Aggregation (91×104, 0.2°) | Conversions<br/>Drop slhf & sp | log1p + p99.5 clip | +15 features"]
    H --> I["data_algeria_preprocessed.nc (72.8 MB)<br/>data_algeria_tabular.parquet (97.4 MB)"]
    I --> J["Supervised Branch (Chrono 80/20 Split)<br/>t2m → 3 equal-width classes (0/1/2)<br/>609,952 train / 157,934 test"]
    I --> K["Unsupervised Branch<br/>Annual str & t2m aggregation<br/>unsupervised_climate_trends_filled.csv (12×39)"]
    J --> L["supervised.ipynb (GPU Tesla T4 / cuML)<br/>7 models + Resampling + Optuna (20 trials)"]
    K --> M["unsupervised.ipynb (scikit-learn / PyTorch)<br/>K-Means | DBSCAN | AGNES | AutoEncoder-KMeans"]
```

---

## 📊 Dataset and Variable Dictionary

### Spatio-Temporal Coverage

| Property | Raw Global | After Algeria Mask | After `2×2` Aggregation |
| :--- | :--- | :--- | :--- |
| **Source** | ERA5-Land Monthly Averaged Reanalysis (ECMWF) | Same (ECMWF-corrected) | Same |
| **Format / Conventions** | NetCDF4 (`CF-1.7`) — `122 MB` disk (`~258 MB` RAM) | NetCDF4 | NetCDF4 (`72.8 MB`) / Parquet (`97.4 MB`) |
| **Geographic Domain** | Maghreb (`18.9°N → 37.1°N`, `-8.7°E → 12.0°E`) | Algeria national territory | Algeria national territory |
| **Spatial Resolution** | `0.1°` (`183 × 208` = `38,064` pts/month) | `0.1°` (`21,359` valid pts = `56.1%`) | `0.2°` (`91 × 104`, `5,446` land pixels = `57.5%`) |
| **Time Period** | January 2015 – September 2026 (`141` months) | `141` consecutive months | `141` consecutive months |
| **Total Volume** | `64,404,288` values (`12` variables) | `12` variables (`float32`) | `27` variables (`767,886` tabular rows) |
| **Experiment Version (`expver`)** | `0001` (final ERA5); last 2 months `0005` (ERA5T) | Preserved as metadata | Dropped before ML training |

### Raw ERA5-Land Variables (12 Variables)

For complete metadata (GRIB attributes, raw min/mean/max statistics, and sign conventions), see [`Data/data_catalogue.md`](Data/data_catalogue.md).

| Family | Code | Full Name | Raw Unit | Type | Convention / Role |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **Temperature & Humidity** | `t2m` | 2 metre temperature | `K` | Instantaneous | Target variable (discretized in °C) |
| | `d2m` | 2 metre dewpoint temperature | `K` | Instantaneous | Atmospheric moisture indicator |
| **Wind** | `u10` | 10 metre U wind component | `m/s` | Instantaneous | Zonal component (Eastward+) |
| | `v10` | 10 metre V wind component | `m/s` | Instantaneous | Meridional component (Northward+) |
| **Radiation** | `ssr` | Surface net short-wave radiation | `J/m²` | Accumulated* | Positive = net solar energy absorbed |
| | `str` | Surface net long-wave radiation | `J/m²` | Accumulated* | Negative = net thermal energy loss |
| **Heat Fluxes** | `slhf` | Surface latent heat flux | `J/m²` | Accumulated* | Negative = evaporation (dropped in FE) |
| | `sshf` | Surface sensible heat flux | `J/m²` | Accumulated* | Negative = surface → atmosphere |
| **Water Cycle** | `tp` | Total precipitation | `m` | Accumulated* | Liquid + frozen water equivalent |
| | `e` | Evaporation | `m` w.e. | Accumulated* | Negative = water leaving surface |
| | `ro` | Runoff | `m` | Accumulated* | Surface + subsurface runoff |
| **Pressure** | `sp` | Surface pressure | `Pa` | Instantaneous | Elevation proxy (dropped in FE) |

*\*All 7 accumulated variables were affected by the ECMWF defect between September 2022 and February 2024 and were fully replaced in [`fixing_data.ipynb`](Data_preprocesing/fixing_data.ipynb).*

---

## ✅ Phase 0 — Data Quality Audit (CACTUV Framework)

**Notebook:** [`Data_quality/Data_quality.ipynb`](Data_quality/Data_quality.ipynb)

Data quality was evaluated on all **64,404,288** raw values of the Maghreb / North Africa bounding box using the **CACTUV** framework (inspired by DAMA-DMBOK / ISO 25012):

| Dimension | Definition & Checks | Score | Details |
| :--- | :--- | :---: | :--- |
| **C — Completeness** | Ratio of non-`NaN` land pixels across the bounding box | **93.23%** | `60,044,004` valid land values; `4,360,284` `NaN`s (Mediterranean sea mask, `6.77%`) |
| **A — Accuracy** | Compliance of all 12 variables with regional physical bounds | **100.00%** | e.g., `t2m ∈ [268.81, 314.33] K`, `sp ∈ [72,299, 103,714] Pa`, `tp ≥ 0` |
| **C — Consistency** | 5 physical laws (`d2m ≤ t2m`, `ssr ≥ 0`, `str ≤ 0`, `tp, ro ≥ 0`, regular `0.1°` grid) | **100.00%** | Every rule satisfied on 100% of valid land cells |
| **T — Timeliness** | Strict continuity, monotonicity, and monthly spacing | **100.00%** | `141 / 141` consecutive months (`2015-01-01 → 2026-09-01`) |
| **U — Uniqueness** | Absence of duplicate timestamps, coordinates, or snapshots | **100.00%** | Zero temporal or spatial duplicates detected |
| **V — Validity** | Scientific format compliance (`CF-1.7`), `float32/64` dtypes, units | **100.00%** | Metadata and geographic ranges fully valid |
| **Global Mean DQI** | Arithmetic mean of all 6 CACTUV dimensions | **98.87%** | **Excellent structural data quality** |

> **Key takeaway:** all `NaN` values in the raw dataset are strictly **structural** (ERA5-Land models continental land surfaces only). Land cells achieve **100% temporal completeness**.

---

## 🔧 Phase 1 — ECMWF Data Correction and Territorial Filtering

**Notebook:** [`Data_preprocesing/fixing_data.ipynb`](Data_preprocesing/fixing_data.ipynb)

### 1.1 Remediation of the Documented ECMWF Defect (Sep. 2022 – Feb. 2024)

The ERA5-Land *monthly averaged reanalysis* product exhibits an official ECMWF defect affecting **all 7 accumulated variables** (`ssr`, `str`, `slhf`, `sshf`, `tp`, `e`, `ro`) over **18 consecutive months** (`2022-09-01` → `2024-02-01`). Following ECMWF guidance, those 18 months were replaced **exclusively** using the official CDS *monthly averaged reanalysis by hour of day* product (`00:00 UTC`, spanning `2022-01` → `2024-12`):

- **Validation on the 18 overlapping healthy months** (`2022-01..08` and `2024-03..12`): relative error = **`0.0000%`** (`Max_Abs_Deviation = 0.0`) across **all 7 accumulated variables**.
- **Strict integrity checks:** all 5 instantaneous variables (`t2m`, `d2m`, `u10`, `v10`, `sp`), all 123 healthy months, and the ocean `NaN` mask (`363,357` per variable) are completely unchanged (`max diff = 0.0`).
- **Full traceability:** global attributes (`correction_note`, `correction_source`, `correction_variables`, `correction_period`, `correction_date`) are embedded directly inside `data_stream-moda_CORRIGE.nc`.

| Year | `ssr` Raw (MJ/m²) | **`ssr` Fixed** | `str` Raw (MJ/m²) | **`str` Fixed** | `slhf` Raw (MJ/m²) | **`slhf` Fixed** | `sshf` Raw (MJ/m²) | **`sshf` Fixed** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2021** | 14.41 | **14.41** | −10.26 | **−10.26** | −0.54 | **−0.54** | −3.60 | **−3.60** |
| **2022** | 12.56 | **14.42** | −8.57 | **−10.19** | −0.45 | **−0.51** | −3.28 | **−3.71** |
| **2023** | **7.60** ⚠️ | **14.45** ✅ | **−4.86** ⚠️ | **−10.23** ✅ | **−0.24** ⚠️ | **−0.49** ✅ | **−1.81** ⚠️ | **−3.73** ✅ |
| **2024** | 13.42 | **14.33** | −9.24 | **−10.03** | −0.54 | **−0.58** | −3.54 | **−3.72** |
| **2025** | 14.23 | **14.23** | −9.93 | **−9.93** | −0.61 | **−0.61** | −3.69 | **−3.69** |

### 1.2 Algeria Geographic Masking & 5 Validation Checks

Territorial masking applies `regionmask.mask_geopandas` with Algeria's vector borders (`dz.json` / official GeoJSON), retaining **21,359 / 38,064** grid cells (`56.1%`). All 5 automated verification checks on `data_algeria.nc` pass:

| Verification Check | Observed Result | Status |
| :--- | :--- | :---: |
| 1. ECMWF 2022–2023 fix | Algeria 2023 `ssr` = **`14.38 MJ/m²`** (vs. `7.60` defective) | ✅ |
| 2. Neighboring countries & sea masking | Morocco, Tunisia, Libya, Mali, Niger, Mediterranean Sea = **100% `NaN`** | ✅ |
| 3. Algerian territory preservation | Algiers/Blida, Oran, Constantine, Ouargla, Tindouf, Tamanrasset valid | ✅ |
| 4. Physical plausibility | `t2m ∈ [-0.1, 41.2] °C`, `sp ∈ [787, 1,037] hPa` | ✅ |
| 5. Temporal completeness | `141` complete months (`2015-01 → 2026-09`) | ✅ |

---

## 🔍 Phase 2 — Exploratory Data Analysis (EDA)

**Notebook:** [`EDA/EDA.ipynb`](EDA/EDA.ipynb)

The EDA examines the statistical, temporal, and spatial properties of Algeria's climate across 16 sections:

- **Time series & seasonality:** pronounced annual cycle in `t2m` (summer peaks in July–August, winter troughs in January–February, national mean ~`24 °C`) and inverted rainfall cycle (`tp` concentrated in October–February, near-zero in summer). Wind speed peaks slightly in spring (March–May, Sahara dust storms / sirocco).
- **Spatial mapping (Cartopy / Admin-1 boundaries):**
  - Sharp **North–South temperature gradient** (temperate Mediterranean coast vs. hyper-arid Sahara).
  - Sharp **North–South precipitation gradient** (600–800+ mm/year in the Tell Atlas and Kabylie, 300–450 mm/year in the High Plateaus, < 50 mm/year in the Sahara).
  - Clear elevation imprint in surface pressure (`sp`: Atlas Mountains, Hoggar, Tassili).
- **Distributions (Histograms + KDE, Boxplots):** `t2m` and `d2m` are nearly symmetric; `tp` and `ro` are heavily right-skewed with heavy tails (rare intense rainfall events in arid zones).
- **Correlations & variance screening:** strong collinearity across radiative/heat fluxes (`ssr`, `str`, `sshf`) and between `slhf` and `e`; quasi-constant surface pressure (`CV = 0.32%` at `0.1°`).
- **Coastal mask diagnostics:** a small number of coastal grid cells (bays of Oran, Algiers, Béjaïa, Annaba) fall on the sea side of the ERA5-Land land-sea mask and appear as `NaN` inside the vector border.

![Location of coastal missing values inside Algeria](EDA/output.png)

---

## ⚙️ Phase 3 — Preprocessing and Feature Engineering

**Notebook:** [`Data_preprocesing/preprocessing_pipeline.ipynb`](Data_preprocesing/preprocessing_pipeline.ipynb)

### 3.1 Transformation Pipeline

| Step | Operation | Verified Output |
| :---: | :--- | :--- |
| **1** | **`2×2` Spatial Aggregation** (`coarsen(..., boundary='trim').mean()`) | `183×208` (`0.1°`, `257.6 MB`) → **`91×104`** (`0.2°`, `64.1 MB`), **`5,446` land pixels** (`57.5%`) |
| **2** | **Physical Unit Conversions** | `t2m/d2m`: K → °C; `sp`: Pa → hPa; `tp/ro`: m → mm; `e`: `|e|×1000` (mm); fluxes: divided by seconds in month* |
| **3** | **Correlation & Variance Screening** | Dropped **`slhf`** (`r = -0.9976` with `e`) and **`sp`** (`CV = 0.34%` < 1%). Notable pairs: `ssr↔sshf` (`-0.9885`), `ssr↔str` (`-0.9710`), `str↔sshf` (`+0.9359`), `t2m↔sshf` (`-0.8675`) |
| **4** | **`log1p` & Outlier Clipping** | `log(1 + x)` on `tp`, `ro`, `e` (raw backups kept as `*_raw_mm`) + clipping above **99.5th percentile** (`3,840` values clipped per variable: `tp > 1.4386`, `ro > 0.1435`, `e > 1.2737`) |
| **5** | **Feature Engineering (+15 features)** | Wind (`wind_speed`, `wind_direction`), moisture/psychrometrics (`dew_point_depression`, `relative_humidity` Magnus `[6.6–86.4%]`, `vpd`, `moisture_deficit`), energy balance (`net_radiation`, `surface_energy_balance`), cyclical calendar (`month_sin`, `month_cos`), climatological anomalies (`t2m_anomaly`, `tp_anomaly`, `ssr_anomaly`), and rolling mean (`t2m_roll3`) |
| **6** | **Verification & Export** | **`27` variables**: `data_algeria_preprocessed.nc` (**`72.8 MB`**, zlib level 4) and `data_algeria_tabular.parquet` (**`97.4 MB`**, **`767,886 × 33`**) |

*\*See the technical note on accumulated flux scaling in [Technical Notes, Known Limitations, and Roadmap](#-technical-notes-known-limitations-and-roadmap).*

### 3.2 ML Dataset Construction

#### Supervised Dataset (`supervised_train.csv` / `supervised_test.csv`)

- **Equal-width discretization of `t2m`** over the full domain (`T_min = 0.84 °C`, `T_max = 41.06 °C`, bin width **`w = 13.41 °C`**):
  - **Class 0 (`Cold`):** `t2m < 14.25 °C`
  - **Class 1 (`Temperate`):** `14.25 °C ≤ t2m < 27.65 °C`
  - **Class 2 (`Hot`):** `t2m ≥ 27.65 °C`
- **Strict chronological 80/20 split** (no shuffling, zero temporal leakage):

| Split | Period | Total Rows | Cold (0) | Temperate (1) | Hot (2) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Train (80%)** | `2015-01-01 → 2024-04-01` | **609,952** | 110,854 (`18.17%`) | 268,704 (`44.05%`) | 230,394 (`37.77%`) |
| **Test (20%)** | `2024-05-01 → 2026-09-01` | **157,934** | 21,777 (`13.79%`) | 60,423 (`38.26%`) | 75,734 (`47.95%`) |
| **Total** | `2015-01-01 → 2026-09-01` | **767,886** | 132,631 (`17.27%`) | 329,127 (`42.86%`) | 306,128 (`39.87%`) |

> Note the **temporal distribution shift** between training (dominated by `Temperate`, `44.05%`) and testing (dominated by `Hot`, `47.95%`), reflecting both the summer-heavy `2024-05..2026-09` window and the recent warming signal detected in Phase 5.

#### Unsupervised Dataset (`unsupervised_climate_trends_filled.csv`)

- **Shape:** **`12 years (2015–2026) × 39 columns`** (`year` + **38 continuous climate features**, `0` missing values).
- **Feature breakdown (38 features):**
  - 12 monthly means of surface net thermal radiation (`str_01` → `str_12`)
  - 12 monthly means of 2-meter temperature (`t2m_01` → `t2m_12`)
  - 14 annual & seasonal trend indicators: `*_annual_mean`, `*_annual_std`, `*_annual_range`, `*_annual_mean_change`, `*_summer_mean` (Jun–Aug), `*_winter_mean` (Dec–Feb), `*_seasonal_contrast`

---

## 🤖 Phase 4 — Supervised Modeling (GPU / RAPIDS cuML)

**Notebook:** [`Predictive_models/supervised.ipynb`](Predictive_models/supervised.ipynb)

### 4.1 Feature Selection and Hardware Setup

- **Execution environment:** **NVIDIA Tesla T4** GPU (`15.64 GB` VRAM), **RAPIDS cuML `26.06.00`** with automatic CPU Scikit-Learn fallback; deterministic seeding (`RANDOM_STATE = 42`).
- **Scaling:** `StandardScaler` fitted **strictly on the training split**, cast to `float32` for GPU CUDA kernels.
- **Leakage & redundancy removal** (from the 25 CSV features):
  - **8 metadata columns dropped:** `pixel`, `latitude`, `longitude`, `date`, `year`, `month`, `number`, `expver` (prevents spatial/temporal memorization).
  - **7 redundant / target-derived features dropped:** `t2m_roll3`, `t2m_anomaly`, `vpd`, `relative_humidity`, `tp_raw_mm`, `ro_raw_mm`, `e_raw_mm`.
- **18 independent physical features retained:**
  - *Moisture / Thermal:* `d2m`
  - *Wind Dynamics:* `u10`, `v10`, `wind_speed`, `wind_direction`
  - *Radiative Fluxes:* `ssr`, `str`, `net_radiation`
  - *Energy Balance:* `sshf`, `surface_energy_balance`
  - *Hydrology:* `tp`, `e`, `ro`, `moisture_deficit`
  - *Anomalies:* `tp_anomaly`, `ssr_anomaly`
  - *Cyclical Seasonality:* `month_sin`, `month_cos`

### 4.2 Comparative Benchmark Across All 7 Models (Test Set: 157,934 Rows)

Ranked by descending **Macro F1** (stratified `100,000`-row training subsample for SVM, ensembles, and stacking; full `609,952`-row training set for KNN and Random Forest):

| Rank | Model | Engine | Train Size | Accuracy | **Macro F1** | Weighted F1 | Precision | Recall | Macro AUC | Train (s) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 🥇 | **Random Forest** (`200` trees, `depth=20`, `min_leaf=5`) | 🚀 GPU (cuML) | 609,952 | **0.9422** | **0.9347** | **0.9423** | **0.9301** | **0.9397** | **0.9934** | 11.22 |
| 🥈 | **Stacking** (`KNN+SVM+RF+Ada → LR`, 5-fold OOF) | 🚀 GPU (cuML) | 100,000 | 0.9382 | 0.9305 | 0.9383 | 0.9256 | 0.9358 | 0.9917 | 419.47 |
| 🥉 | **Hard Voting** (`KNN+SVM+RF`) | 🚀 GPU (cuML) | 100,000 | 0.9343 | 0.9262 | 0.9343 | 0.9227 | 0.9299 | N/A | 8.22 |
| 4 | **Soft Voting** (`KNN+SVM+RF`) | 🚀 GPU (cuML) | 100,000 | 0.9340 | 0.9260 | 0.9340 | 0.9222 | 0.9302 | 0.9901 | 8.53 |
| 5 | **SVM** (RBF, `C=10.0`, `gamma='scale'`) | 🚀 GPU (cuML) | 100,000 | 0.9278 | 0.9189 | 0.9279 | 0.9158 | 0.9221 | 0.9775 | 5.84 |
| 6 | **KNN** (`k=7`, `weights='distance'`) | 🚀 GPU (cuML) | 609,952 | 0.8863 | 0.8628 | 0.8866 | 0.8582 | 0.8679 | 0.9476 | **0.02** |
| 7 | **AdaBoost** (`200` trees, `lr=0.1`) | 💻 CPU (sklearn) | 100,000 | 0.8301 | 0.8014 | 0.8302 | 0.8368 | 0.7832 | 0.9276 | 78.05 |

### 4.3 Per-Class Performance Breakdown (F1 / Precision / Recall)

| Model | Cold (0) — `21,777` samples | Temperate (1) — `60,423` samples | Hot (2) — `75,734` samples |
| :--- | :---: | :---: | :---: |
| **Random Forest** | **0.9154** (`P=0.8946 / R=0.9372`) | **0.9244** (`P=0.9258 / R=0.9229`) | **0.9644** (`P=0.9699 / R=0.9591`) |
| **Stacking** | 0.9106 (`P=0.8885 / R=0.9339`) | 0.9190 (`P=0.9208 / R=0.9173`) | 0.9617 (`P=0.9673 / R=0.9561`) |
| **Soft Voting** | 0.9064 (`P=0.8873 / R=0.9263`) | 0.9129 (`P=0.9216 / R=0.9044`) | 0.9587 (`P=0.9577 / R=0.9598`) |
| **Hard Voting** | 0.9061 (`P=0.8896 / R=0.9233`) | 0.9136 (`P=0.9186 / R=0.9086`) | 0.9589 (`P=0.9600 / R=0.9579`) |
| **SVM** | 0.8964 (`P=0.8821 / R=0.9112`) | 0.9052 (`P=0.9091 / R=0.9014`) | 0.9549 (`P=0.9562 / R=0.9537`) |
| **KNN** | 0.7966 (`P=0.7732 / R=0.8215`) | 0.8499 (`P=0.8587 / R=0.8413`) | 0.9417 (`P=0.9425 / R=0.9409`) |
| **AdaBoost** | 0.7181 (`P=0.8528 / R=0.6202`) | 0.7974 (`P=0.7331 / R=0.8741`) | 0.8887 (`P=0.9247 / R=0.8553`) |

> The **`Hot (2)`** class is recognized with high fidelity across all models (`F1 > 0.94` excluding AdaBoost). The minority **`Cold (0)`** class benefits most from high-capacity nonlinear learners (**Random Forest:** `+11.9 pp` F1 over KNN and `+19.7 pp` over AdaBoost).

### 4.4 Class Imbalance Handling (Resampling — Step 10)

Controlled benchmark using **Random Forest (cuML, 100 trees, `depth=20`, `min_leaf=5`)** on a stratified `100,000`-row training sample (`C0: 18,174`, `C1: 44,053`, `C2: 37,773`), evaluated on the **unmodified real test set** (`157,934` rows):

| Strategy | `N_Train` | Accuracy | **Balanced Acc.** | Macro Recall | **Macro F1** | Resampling (s) | GPU Train (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (None)** | 100,000 | **0.9387** | 0.9349 | 0.9349 | **0.9305** | 0.02 | 7.51 |
| **RandomUnderSampler** | 54,522 | 0.9268 | 0.9324 | 0.9324 | 0.9151 | 0.06 | **0.72** |
| **SMOTE** (`k=5`) | 132,159 | 0.9366 | **0.9381** | **0.9381** | 0.9274 | 9.22 | 1.30 |
| **SMOTEENN** | 122,677 | 0.9282 | 0.9336 | 0.9336 | 0.9170 | 112.34 | 1.16 |

- **SMOTE** delivers the highest **Balanced Accuracy** (`0.9349 → 0.9381`), boosting balanced recall across minority classes without discarding majority-class information.
- **Baseline** retains the highest raw Accuracy (`0.9387`) and Macro F1 (`0.9305`), as the class imbalance is moderate (`18% / 44% / 38%`).

### 4.5 Hyperparameter Optimization with Optuna (v5.1.0, cuML GPU)

Each study runs **20 TPE trials** on a `40,000 / 10,000` train/validation split (*random stratified split executed in the saved notebook output*), then refits the best configuration on each model's full baseline training size before evaluating on the held-out test set:

| Model | Accuracy Ref → Optuna (`Δ`) | Macro F1 Ref → Optuna (`Δ`) | AUC Ref → Optuna (`Δ`) | Optuna Val. F1 | Refit (s) | Selected Hyperparameters |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **KNN** | `0.8863 → 0.8973` (**`+1.10 pp`**) | `0.8628 → 0.8762` (**`+1.34 pp`**) | `0.9476 → 0.9564` (**`+0.88 pp`**) | 0.9451 | 0.16 | `n_neighbors=7`, `metric="manhattan"` |
| **SVM** | `0.9278 → 0.9233` (`−0.45 pp`) | `0.9189 → 0.9126` (`−0.63 pp`) | `0.9775 → 0.9768` (`−0.07 pp`) | 0.9499 | 8.91 | `C=24.823`, `gamma=0.0892` |
| **Random Forest** | `0.9422 → 0.9426` (**`+0.04 pp`**) | `0.9347 → 0.9350` (**`+0.03 pp`**) | `0.9934 → 0.9936` (**`+0.02 pp`**) | 0.9604 | 13.95 | `n_estimators=200`, `max_depth=24`, `min_samples_leaf=3`, `max_features=0.3589` |

> **Key takeaway:** switching from Euclidean to **Manhattan** distance yields an immediate boost for **KNN (`+1.34 pp` Macro F1)**. Conversely, higher `C` and `gamma` values selected on random stratified validation slightly overfit **SVM** relative to the future chronological test split (`−0.63 pp`). **Random Forest** remains the strongest and most stable model overall (**`Macro F1 = 0.9350`**, **`AUC = 0.9936`**).

---

## 🧩 Phase 5 — Unsupervised Modeling (Clustering 2015–2026)

**Notebook:** [`Predictive_models/unsupervised.ipynb`](Predictive_models/unsupervised.ipynb)

### 5.1 Standardization & PCA Structure

The standardized matrix `X_scaled` of shape **`(12, 38)`** (max abs. mean `1.07e-14`, std `1.0000`) is projected to 2D strictly for visualization:
- **`PC1 = 23.5%`** explained variance, **`PC2 = 18.3%`** → **`41.8%`** total on 2 components (~6 components required for 80%).
- In a high-dimensional small-sample regime (`N = 12 < D = 38`), pairwise Euclidean distances concentrate in `[6.31, 12.38]`, making multi-paradigm comparison essential.

### 5.2 Architectures & Tuning of the 4 Paradigms

1. **K-Means** (`n_init=50`, `k ∈ {2..6}`): optimal at **`k = 2`** (peak Silhouette = `0.1186`; inertia: `364.38 → 313.35 → 264.45 → 218.52 → 180.01`).
2. **DBSCAN** (grid `eps ∈ [6.0, 9.0]` step `0.25`, `min_samples ∈ {2, 3, 4}`): selected **`eps = 8.25, min_samples = 2`** → **1 dense core (10 years)** + **2 noise/outlier points (`-1`)**.
3. **AGNES (Agglomerative Hierarchical Clustering)** — linkage comparison:

| Linkage | Cophenetic Correlation (`r`) | Silhouette (`k=2`) | Silhouette (`k=3`) | Observation |
| :--- | :---: | :---: | :---: | :--- |
| **`ward`** *(selected)* | 0.5666 | **0.1186** | **0.0940** | Minimizes within-cluster variance; matches K-Means |
| `average` | **0.6424** | **0.1186** | **0.0940** | Highest dendrogrammatic fidelity |
| `single` | 0.5614 | 0.0857 | 0.0666 | Chaining effect (isolates 2016) |
| `complete` | 0.3830 | 0.0445 | 0.0492 | Lowest performance |

4. **AutoEncoder-KMeans (PyTorch):** deterministic symmetric AutoEncoder with a 3D latent bottleneck:
   ```text
   Encoder: 38 → (Linear, ReLU) → 16 → (Linear, ReLU) → 8 → (Linear) → 3
   Decoder:  3 → (Linear, ReLU) →  8 → (Linear, ReLU) → 16 → (Linear) → 38
   ```
   - Training: **Adam** (`lr=1e-2`, `weight_decay=1e-4`), **MSE Loss**, **350 epochs** → **final MSE = `0.000068`**.
   - Latent 3D K-Means: `k=2` (latent Silhouette = `0.2275`), `k=3` (`0.2371`), **`k=4` (`0.2410` — selected)**.

### 5.3 Comparative Evaluation (38-D Standardized Space)

| Model | Clusters | Noise | Silhouette (38-D) | Davies-Bouldin (↓) | Calinski-Harabasz (↑) | Year Assignments (2015–2026) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **K-Means** | 2 | 0 | **0.1186** | 1.8658 | **2.5145** | **C1:** `2015, 2017, 2018, 2019`<br>**C0:** `2016, 2020, 2021, 2022, 2023, 2024, 2025, 2026` |
| **AGNES (Ward)** | 2 | 0 | **0.1186** | 1.8658 | **2.5145** | **C0:** `2015, 2017, 2018, 2019`<br>**C1:** `2016, 2020, 2021, 2022, 2023, 2024, 2025, 2026` *(ARI = 1.000 with K-Means)* |
| **AutoEncoder-KMeans** | 4 | 0 | 0.0173* | **1.7756** | 1.6103 | **C0:** `2021, 2024, 2026` • **C1:** `2017, 2019, 2023`<br>**C2:** `2016, 2020, 2022` • **C3:** `2015, 2018, 2025` |
| **DBSCAN** | 1 | **2** | `N/A` | `N/A` | `N/A` | **Core:** `2016–2017, 2019–2026`<br>**Noise (-1):** `2015, 2018` |

*\*Silhouette computed in the 3D latent space = **`0.2410`**.*

### 5.4 Decade-Long Climate Interpretation (2015–2026)

1. **Regime shift around 2020** (K-Means / AGNES Ward consensus, **`ARI = 1.000`**):
   - **Cooler baseline regime** (`2015, 2017, 2018, 2019`): mean annual temperature **`23.24 °C`** (`[23.09, 23.36] °C`), summer `33.21 °C`, winter `12.48 °C`.
   - **Warmer recent regime** (`2016, 2020–2026`): mean annual temperature **`24.07 °C`** (`[23.80, 24.58] °C`, **`+0.83 °C`** warmer than baseline), summer `33.75 °C`, winter `13.88 °C`, **peaking at `24.58 °C` in 2024**. Year **2016 (`23.84 °C`)** behaves as an early warm-anomaly precursor.
2. **Anomaly detection (DBSCAN):** isolates `2015` (coolest baseline year, `23.09 °C`) and `2018` (atypical positive thermal radiation shift, `str_annual_mean_change = +0.104`) as density outliers.
3. **Nonlinear sub-regime discovery (AutoEncoder-KMeans):** separates the hottest recent years (`2021, 2024, 2026` — all > `24.09 °C` with summer means > `34.1 °C`) from transitional and baseline years.

---

## 💻 Installation and Execution Guide

### Prerequisites & Tech Stack

- **Python** `3.10+`
- **Data & Geospatial:** `xarray`, `netCDF4`, `pandas`, `numpy`, `pyarrow`, `geopandas`, `regionmask`, `cartopy`
- **Visualization:** `matplotlib`, `seaborn`, `tqdm`
- **Machine Learning & Optimization:** `scikit-learn`, `imbalanced-learn`, `scipy`, `optuna`, `torch` (PyTorch)
- **GPU Acceleration (optional, recommended):** CUDA 12 + **RAPIDS cuML** (`cuml-cu12`, `cudf-cu12`) — *automatic CPU fallback built in*.

### Local Setup

```bash
git clone https://github.com/larabiislem/Era5-algeria-mining.git
cd Era5-algeria-mining

python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

pip install --upgrade pip
pip install xarray netCDF4 numpy pandas scipy pyarrow matplotlib seaborn \
            geopandas regionmask cartopy scikit-learn imbalanced-learn \
            optuna torch tqdm
```

*(On Google Colab with an NVIDIA T4 GPU, `supervised.ipynb` automatically installs `cuml-cu12` and `cudf-cu12` if missing.)*

### Recommended Notebook Execution Order

Notebooks automatically resolve paths from **Google Colab Drive** (`/content/drive/MyDrive/Projet DM/`) with local `Data/` workspace fallbacks where configured:

1. [`Data_quality/Data_quality.ipynb`](Data_quality/Data_quality.ipynb) — CACTUV audit on `data_stream-moda.nc`
2. [`Data_preprocesing/fixing_data.ipynb`](Data_preprocesing/fixing_data.ipynb) — ECMWF 2022–2024 fix (requires the CDS correction file) and generation of `data_algeria.nc`
3. [`EDA/EDA.ipynb`](EDA/EDA.ipynb) — Exploratory analysis on `data_algeria.nc`
4. [`Data_preprocesing/preprocessing_pipeline.ipynb`](Data_preprocesing/preprocessing_pipeline.ipynb) — Generates `data_algeria_preprocessed.nc`, `data_algeria_tabular.parquet`, `supervised_train.csv`, `supervised_test.csv`, and `unsupervised_climate_trends.csv`
5. [`Predictive_models/supervised.ipynb`](Predictive_models/supervised.ipynb) — Trains all 7 classifiers, runs the resampling benchmark, and executes Optuna tuning
6. [`Predictive_models/unsupervised.ipynb`](Predictive_models/unsupervised.ipynb) — Runnable **immediately offline/locally** once `Data/unsupervised_climate_trends_filled.csv` is placed in `Data/` (or on Google Drive)

---

## ⚠️ Technical Notes, Known Limitations, and Roadmap

### Methodological Transparency

1. **Feature Importance cell (`supervised.ipynb`, cell 22):** a minor Matplotlib bug (`AttributeError: 'Rectangle' object has no attribute 'get_color'`) triggers inside the bar text-annotation loop after rendering the figure (replace `bar.get_color()` with `bar.get_facecolor()` to print the Top-5 summary).
2. **Accumulated flux conversion (`preprocessing_pipeline.ipynb`, Step 2):** in ERA5-Land monthly averaged products, accumulated fluxes (`ssr`, `str`, `slhf`, `sshf`) and `tp` are already **daily averages** (`J/m²/day`, `m/day`). Dividing by `days_in_month × 86,400` introduces a constant ~`30×` scaling factor—leaving correlations and standardized ML training unaffected, but shifting the absolute `W/m²` magnitude.
3. **Alignment with the specification:**
   - The current target `t2m_class` predicts the **same-month** temperature class from 18 independent atmospheric drivers (`t2m` excluded). Extending the pipeline to **next-month (`t+1`)** forecasting is a straightforward next step.
   - The required factor-of-4 spatial resolution reduction is implemented via **`2×2 = 4` pixel** block averaging (`0.1° → 0.2°`).
   - The last two months (`2026-08` and `2026-09`) come from `expver = '0005'` (preliminary ERA5T). In `unsupervised_climate_trends_filled.csv`, months `2026-10..12` and the 2015 `diff()` entries are imputed to produce 12 complete vectors with zero `NaN`s.
   - In `supervised.ipynb` (Section 6.1), although the markdown describes chronological validation, the recorded execution used a **random stratified** split (`40,000 / 10,000`), which explains the mild SVM overfitting observed on the chronological test set.
4. **Clustering sample size (`N = 12, D = 38`):** with 12 annual observations in 38 dimensions, the curse of dimensionality explains both the modest raw 38-D Silhouette scores (`~0.12`) and DBSCAN's single-core + outlier behavior.

### Future Improvements

- [ ] Fix `bar.get_facecolor()` in the Feature Importance cell of [`supervised.ipynb`](Predictive_models/supervised.ipynb) and add **SHAP** explainability.
- [ ] Add a lagged **`t → t+1`** next-month forecasting task with temporal lags (`t-1`, `t-12`).
- [ ] Replace deprecated `cuSVC(probability=True)` with `CalibratedClassifierCV(SVC(), ensemble=False)` and enforce strict chronological validation (`TimeSeriesSplit`) inside Optuna.
- [ ] Benchmark GPU gradient-boosting frameworks (`XGBoost`, `LightGBM`, `CatBoost`) and spatiotemporal deep learning architectures (`ConvLSTM` / `PatchTST`).
- [ ] Extend the ERA5-Land historical window (e.g., 1990–2026, `N > 35` years) and perform **pixel-level / regional clustering** across the Tell, High Plateaus, and Sahara.
- [ ] Fix accumulated flux scaling (`÷ 86,400` instead of `÷ (days × 86,400)`) for exact physical `W/m²` units.

---

## 📚 References

- **Fayyad, U., Piatetsky-Shapiro, G., & Smyth, P. (1996).** *From Data Mining to Knowledge Discovery in Databases.* AI Magazine, 17(3), 37–54.
- **Ester, M., Kriegel, H.-P., Sander, J., & Xu, X. (1996).** *A Density-Based Algorithm for Discovering Clusters in Large Spatial Databases with Noise (DBSCAN).* KDD-96, 226–231.
- **ECMWF / Copernicus Climate Data Store.** [ERA5-Land Monthly Averaged Reanalysis from 1950 to Present](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land-monthly-means) & [ERA5 Documentation](https://confluence.ecmwf.int/display/CKB/ERA5).
- **CF Conventions.** [Climate and Forecast Metadata Conventions v1.7](https://cfconventions.org/Data/cf-conventions/cf-conventions-1.7/cf-conventions.html).
- **SimpleMaps / Algeria GeoJSON.** [Algeria Geographic Boundaries](https://simplemaps.com/gis/country/dz) (local file [`dz.json`](dz.json)).
- **DAMA International (2017) & ISO/IEC 25012.** Data quality frameworks underlying the **CACTUV** evaluation.
- **RAPIDS cuML.** [GPU-Accelerated Machine Learning](https://docs.rapids.ai/api/cuml/stable/).
- **Optuna.** Akiba, T. et al. (2019). *Optuna: A Next-generation Hyperparameter Optimization Framework.* KDD 2019.
- **PyTorch.** Paszke, A. et al. (2019). *PyTorch: An Imperative Style, High-Performance Deep Learning Library.* NeurIPS 2019.
- **Chawla, N. V. et al. (2002).** *SMOTE: Synthetic Minority Over-sampling Technique.* JAIR, 16, 321–357.
