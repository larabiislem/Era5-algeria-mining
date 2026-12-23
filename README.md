# 🌍 ERA5-Land Algeria — Pipeline Complet de Data Mining Climatique (2015–2026)

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Dataset](https://img.shields.io/badge/Dataset-ERA5--Land%20(ECMWF)-008080)](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land-monthly-means)
[![Zone](https://img.shields.io/badge/Zone-Alg%C3%A9rie%20(GeoJSON)-006233)](dz.json)
[![Période](https://img.shields.io/badge/P%C3%A9riode-Jan.%202015%20%E2%86%92%20Sept.%202026-informational)](Data/data_catalogue.md)
[![GPU](https://img.shields.io/badge/Acc%C3%A9l%C3%A9ration-RAPIDS%20cuML%20%2F%20CUDA-76B900?logo=nvidia&logoColor=white)](Predictive_models/supervised.ipynb)
[![Deep Learning](https://img.shields.io/badge/PyTorch-AutoEncoder-EE4C2C?logo=pytorch&logoColor=white)](Predictive_models/unsupervised.ipynb)
[![Optimization](https://img.shields.io/badge/Tuning-Optuna%205.1.0-4B8BBE)](Predictive_models/supervised.ipynb)
[![Reproducibility](https://img.shields.io/badge/Seed-42%20(D%C3%A9terministe)-brightgreen)](#reproductibilité)

> **Projet pratique de Data Mining — Master 2 SII / IASD (2026/2027)**  
> **Université des Sciences et de la Technologie Houari Boumediene (USTHB)** — Faculté d'Informatique  
> **Encadrement :** Dr. Houacine & Houacine

Framework **end-to-end** d'analyse, de prétraitement, de classification supervisée accélérée par GPU et de clustering non supervisé appliqué aux données climatiques mensuelles de réanalyse **ERA5-Land (ECMWF)** sur le territoire algérien (**141 mois**, janvier 2015 – septembre 2026).

---

## 📌 Table des matières

1. [Vue d'ensemble et résultats clés](#-vue-densemble-et-résultats-clés)
2. [Architecture du dépôt et pipeline global](#-architecture-du-dépôt-et-pipeline-global)
3. [Données et dictionnaire des variables](#-données-et-dictionnaire-des-variables)
4. [Phase 0 — Audit de qualité des données (CACTUV)](#-phase-0--audit-de-qualité-des-données-cactuv)
5. [Phase 1 — Correction ECMWF et filtrage territorial](#-phase-1--correction-ecmwf-et-filtrage-territorial)
6. [Phase 2 — Analyse exploratoire des données (EDA)](#-phase-2--analyse-exploratoire-des-données-eda)
7. [Phase 3 — Prétraitement et Feature Engineering](#-phase-3--prétraitement-et-feature-engineering)
8. [Phase 4 — Modélisation supervisée (GPU / RAPIDS cuML)](#-phase-4--modélisation-supervisée-gpu--rapids-cuml)
9. [Phase 5 — Modélisation non supervisée (Clustering 2015–2026)](#-phase-5--modélisation-non-supervisée-clustering-20152026)
10. [Installation et guide d'exécution](#-installation-et-guide-dexécution)
11. [Notes techniques, limites connues et perspectives](#-notes-techniques-limites-connues-et-perspectives)
12. [Références](#-références)

---

## 🎯 Vue d'ensemble et résultats clés

### Objectifs du projet

Conformément au cahier des charges ([`Project-DM-2026-2027.pdf`](Project-DM-2026-2027.pdf)), le projet suit une démarche complète en trois grandes phases :

1. **Analyse, correction et prétraitement des données** : audit qualité (CACTUV), réparation d'un défaut officiel ECMWF sur 18 mois (sept. 2022 – fév. 2024), masquage vectoriel de l'Algérie (`dz.json`), analyse exploratoire multi-échelles, réduction spatiale 2×2 (facteur 4), conversions physiques et *feature engineering*.
2. **Apprentissage supervisé** : classification multi-classes de la température à 2 m discrétisée en **3 intervalles de largeur égale** (`0 = Froid`, `1 = Tempéré`, `2 = Chaud`) avec découpage chronologique **80/20**, comparaison de **7 modèles** (base, ensembles et stacking), étude de ré-échantillonnage (`RandomUnderSampler`, `SMOTE`, `SMOTEENN`) et optimisation d'hyperparamètres via **Optuna** sur GPU.
3. **Apprentissage non supervisé** : identification de régimes climatiques annuels (2015–2026) à partir de la température (`t2m`) et du rayonnement thermique net (`str`) via **4 paradigmes** (`K-Means`, `DBSCAN`, `AGNES`, `AutoEncoder-KMeans`) et analyse de l'évolution décennale.

### Synthèse exécutive des résultats

| Indicateur clé | Résultat obtenu | Source |
| :--- | :--- | :--- |
| **Indice global de qualité (DQI CACTUV)** | **98,87 %** (100 % sur 5/6 dimensions ; 93,23 % complétude due à la mer) | [`Data_quality.ipynb`](Data_quality/Data_quality.ipynb) |
| **Réparation du défaut ECMWF (2022–2024)** | **0,0000 %** d'écart sur les 18 mois sains ; `ssr` 2023 restauré de `7,60` → **`14,45 MJ/m²`** (global) / **`14,38 MJ/m²`** (Algérie) | [`fixing_data.ipynb`](Data_preprocesing/fixing_data.ipynb) |
| **Filtrage territorial Algérie** | **21 359 / 38 064** points (`56,1 %`) à `0,1°` ; **5 446 / 9 464** pixels (`57,5 %`) après agrégation `2×2` (`0,2°`) | [`fixing_data.ipynb`](Data_preprocesing/fixing_data.ipynb), [`preprocessing_pipeline.ipynb`](Data_preprocesing/preprocessing_pipeline.ipynb) |
| **Dataset tabulaire supervisé** | **767 886** observations (**609 952** train / **157 934** test), **18** features physiques retenues | [`supervised.ipynb`](Predictive_models/supervised.ipynb) |
| **Meilleur modèle supervisé (référence)** | **Random Forest (cuML GPU)** : Accuracy = **`0,9422`**, F1-macro = **`0,9347`**, AUC-macro = **`0,9934`** | [`supervised.ipynb`](Predictive_models/supervised.ipynb) |
| **Meilleur modèle supervisé (Optuna)** | **Random Forest (Optuna)** : Accuracy = **`0,9426`**, F1-macro = **`0,9350`**, AUC-macro = **`0,9936`** (`+1,34 pp` F1-macro pour KNN) | [`supervised.ipynb`](Predictive_models/supervised.ipynb) |
| **Meilleur équilibre des classes (resampling)** | **SMOTE** : Balanced Accuracy / Recall-macro = **`0,9381`** (vs `0,9349` baseline sur 100k exemples) | [`supervised.ipynb`](Predictive_models/supervised.ipynb) |
| **Consensus de clustering (38-D)** | **K-Means (`k=2`) ≡ AGNES Ward (`k=2`)** (`ARI = 1,000`, Silhouette = **`0,1186`**, DBI = **`1,8658`**, CHI = **`2,5145`**) | [`unsupervised.ipynb`](Predictive_models/unsupervised.ipynb) |
| **AutoEncoder PyTorch (3D latent)** | MSE finale = **`0,000068`** (350 époques) ; Silhouette latente = **`0,2410`** (`k=4`) | [`unsupervised.ipynb`](Predictive_models/unsupervised.ipynb) |
| **Signal climatique décennal détecté** | Bascule autour de **2020** : **`23,24 °C`** (2015, 2017–2019) vs **`24,07 °C`** (2016, 2020–2026 ; pic **`24,58 °C`** en 2024) | [`unsupervised.ipynb`](Predictive_models/unsupervised.ipynb) |

---

## 🏗️ Architecture du dépôt et pipeline global

### Arborescence du projet

```text
Projet/
├── README.md                                  # Documentation complète du dépôt
├── Project-DM-2026-2027.pdf                   # Sujet et cahier des charges (USTHB M2 SII)
├── dz.json                                    # Frontières vectorielles GeoJSON de l'Algérie (~6,4 MB)
├── Data/
│   ├── data_catalogue.md                      # Dictionnaire détaillé des variables ERA5-Land
│   ├── data_stream-moda.nc                    # Dataset brut NetCDF4 (141×183×208, 122 MB sur disque)
│   └── unsupervised_climate_trends_filled.csv # Dataset annuel imputé (12 années × 39 colonnes)
├── Data_quality/
│   └── Data_quality.ipynb                     # Audit CACTUV sur les données brutes globales
├── Data_preprocesing/
│   ├── fixing_data.ipynb                      # Correction ECMWF (2022–2024) + filtrage GeoJSON Algérie
│   └── preprocessing_pipeline.ipynb           # Agrégation 2×2, conversions, FE, export & split ML
├── EDA/
│   ├── EDA.ipynb                              # Analyse exploratoire complète (16 sections)
│   └── output.png                             # Carte de localisation des NaN côtiers en Algérie
└── Predictive_models/
    ├── supervised.ipynb                       # 7 modèles GPU/CPU + Resampling + Optimisation Optuna
    └── unsupervised.ipynb                     # K-Means, DBSCAN, AGNES, AutoEncoder-KMeans (2015–2026)
```

> **Note sur les fichiers volumineux intermédiaires** : les artefacts générés en cours de pipeline sur Google Drive (`data_stream-moda_CORRIGE.nc`, `data_algeria.nc`, `data_algeria_preprocessed.nc`, `data_algeria_tabular.parquet`, `supervised_train.csv`, `supervised_test.csv`, `unsupervised_climate_trends.csv`) ne sont pas versionnés dans Git afin de garder le dépôt léger.

### Diagramme de flux end-to-end

```mermaid
flowchart TD
    A["ERA5-Land Brut (data_stream-moda.nc)<br/>141 mois × 183 × 208 (0,1°) | 12 variables"] --> B["Data_quality.ipynb<br/>Audit CACTUV → DQI = 98,87 %"]
    A --> C["fixing_data.ipynb<br/>Remplacement 7 var. accumulées (18 mois)<br/>via produit 'by hour of day' 00:00 UTC"]
    C1["Correctif CDS ECMWF<br/>(2022-01 → 2024-12)"] --> C
    C --> D["data_stream-moda_CORRIGE.nc<br/>Validation : écart 0,0000 % sur 18 mois sains"]
    D --> E["Masquage vectoriel Algérie<br/>GeoJSON (dz.json) + regionmask<br/>21 359 / 38 064 pts (56,1 %)"]
    E --> F["data_algeria.nc"]
    F --> G["EDA.ipynb<br/>Séries temporelles, cartes, corrélations,<br/>distributions, CV & masque côtier"]
    F --> H["preprocessing_pipeline.ipynb<br/>Agrégation 2×2 (91×104, 0,2°) | Conversions<br/>Drop slhf & sp | log1p + clip p99,5 | +15 features"]
    H --> I["data_algeria_preprocessed.nc (72,8 MB)<br/>data_algeria_tabular.parquet (97,4 MB)"]
    I --> J["Branche Supervisée (Split chrono 80/20)<br/>t2m → 3 classes égales (0/1/2)<br/>609 952 train / 157 934 test"]
    I --> K["Branche Non Supervisée<br/>Agrégation annuelle str & t2m<br/>unsupervised_climate_trends_filled.csv (12×39)"]
    J --> L["supervised.ipynb (GPU Tesla T4 / cuML)<br/>7 modèles + Resampling + Optuna (20 essais)"]
    K --> M["unsupervised.ipynb (scikit-learn / PyTorch)<br/>K-Means | DBSCAN | AGNES | AutoEncoder-KMeans"]
```

---

## 📊 Données et dictionnaire des variables

### Couverture spatio-temporelle

| Propriété | Valeur brute | Après filtrage Algérie | Après agrégation `2×2` |
| :--- | :--- | :--- | :--- |
| **Source** | ERA5-Land Monthly Averaged Reanalysis (ECMWF) | Idem (corrigé ECMWF) | Idem |
| **Format / Conventions** | NetCDF4 (`CF-1.7`) — `122 MB` disque (`~258 MB` RAM) | NetCDF4 | NetCDF4 (`72,8 MB`) / Parquet (`97,4 MB`) |
| **Zone géographique** | Maghreb (`18,9°N → 37,1°N`, `-8,7°E → 12,0°E`) | Territoire national algérien | Territoire national algérien |
| **Résolution spatiale** | `0,1°` (`183 × 208` = `38 064` pts/mois) | `0,1°` (`21 359` pts valides = `56,1 %`) | `0,2°` (`91 × 104`, `5 446` pixels = `57,5 %`) |
| **Période temporelle** | Janvier 2015 – Septembre 2026 (`141` mois) | `141` mois consécutifs | `141` mois consécutifs |
| **Volume total** | `64 404 288` valeurs (`12` variables) | `12` variables (`float32`) | `27` variables (`767 886` lignes tabulaires) |
| **Version expérimentale (`expver`)** | `0001` (ERA5 final) ; 2 derniers mois `0005` (ERA5T) | Préservée en métadonnée | Supprimée avant ML |

### Variables brutes ERA5-Land (12 variables)

Pour la documentation exhaustive (attributs globaux GRIB, statistiques min/moyenne/max), consulter [`Data/data_catalogue.md`](Data/data_catalogue.md).

| Famille | Code | Nom complet | Unité brute | Type | Convention / Rôle |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **Température & Humidité** | `t2m` | 2 metre temperature | `K` | Instantanée | Variable cible (discrétisée en °C) |
| | `d2m` | 2 metre dewpoint temperature | `K` | Instantanée | Mesure de l'humidité atmosphérique |
| **Vent** | `u10` | 10 metre U wind component | `m/s` | Instantanée | Composante zonale (Est+) |
| | `v10` | 10 metre V wind component | `m/s` | Instantanée | Composante méridienne (Nord+) |
| **Rayonnement** | `ssr` | Surface net short-wave radiation | `J/m²` | Accumulée* | Positif = énergie solaire reçue |
| | `str` | Surface net long-wave radiation | `J/m²` | Accumulée* | Négatif = perte thermique nette |
| **Flux de chaleur** | `slhf` | Surface latent heat flux | `J/m²` | Accumulée* | Négatif = évaporation (supprimée en FE) |
| | `sshf` | Surface sensible heat flux | `J/m²` | Accumulée* | Négatif = surface → atmosphère |
| **Cycle de l'eau** | `tp` | Total precipitation | `m` | Accumulée* | Cumul liquide + solide |
| | `e` | Evaporation | `m` eq. eau | Accumulée* | Négatif = perte d'eau par la surface |
| | `ro` | Runoff | `m` | Accumulée* | Ruissellement surface + souterrain |
| **Pression** | `sp` | Surface pressure | `Pa` | Instantanée | Proxy d'altitude (supprimée en FE) |

*\*Les 7 variables accumulées étaient affectées par le bug ECMWF entre septembre 2022 et février 2024 et ont été intégralement remplacées dans [`fixing_data.ipynb`](Data_preprocesing/fixing_data.ipynb).*

---

## ✅ Phase 0 — Audit de qualité des données (CACTUV)

**Notebook :** [`Data_quality/Data_quality.ipynb`](Data_quality/Data_quality.ipynb)

L'évaluation repose sur le référentiel **CACTUV** (inspiré de DAMA-DMBOK / ISO 25012) appliqué aux **64 404 288** valeurs brutes de la boîte englobante Maghreb / Afrique du Nord :

| Dimension | Définition & vérifications | Score | Détail |
| :--- | :--- | :---: | :--- |
| **C — Complétude** (*Completeness*) | Ratio de pixels terrestres non-`NaN` sur la bounding box | **93,23 %** | `60 044 004` valides ; `4 360 284` `NaN` (masque mer Méditerranée, `6,77 %`) |
| **A — Exactitude** (*Accuracy*) | Conformité des 12 variables aux bornes physiques régionales | **100,00 %** | ex. `t2m ∈ [268,81 ; 314,33] K`, `sp ∈ [72 299 ; 103 714] Pa`, `tp ≥ 0` |
| **C — Cohérence** (*Consistency*) | 5 lois physiques (`d2m ≤ t2m`, `ssr ≥ 0`, `str ≤ 0`, `tp, ro ≥ 0`, pas `0,1°`) | **100,00 %** | Toutes les règles respectées sur 100 % des points valides |
| **T — Temporalité** (*Timeliness*) | Continuité stricte, monotonie et régularité mensuelle | **100,00 %** | `141 / 141` mois consécutifs (`2015-01-01 → 2026-09-01`) |
| **U — Unicité** (*Uniqueness*) | Absence d'horodatages, coordonnées ou tranches dupliqués | **100,00 %** | Aucun doublon temporel ou spatial détecté |
| **V — Validité** (*Validity*) | Conventions scientifiques `CF-1.7`, types `float32/64`, unités | **100,00 %** | Métadonnées et plages géographiques conformes |
| **Indice global moyen (DQI)** | Moyenne des 6 dimensions CACTUV | **98,87 %** | **Qualité structurelle excellente** |

> **Constat important :** les `NaN` observés dans le brut sont strictement **structurels** (ERA5-Land ne simule que les surfaces continentales). Sur terre, la complétude temporelle est de **100 %**.

---

## 🔧 Phase 1 — Correction ECMWF et filtrage territorial

**Notebook :** [`Data_preprocesing/fixing_data.ipynb`](Data_preprocesing/fixing_data.ipynb)

### 1.1 Réparation du défaut documenté ECMWF (sept. 2022 – fév. 2024)

Le produit ERA5-Land *monthly averaged reanalysis* comporte une anomalie officielle affectant **les 7 variables accumulées** (`ssr`, `str`, `slhf`, `sshf`, `tp`, `e`, `ro`) sur **18 mois consécutifs** (`2022-09-01` → `2024-02-01`). Conformément aux recommandations de l'ECMWF, ces 18 mois ont été remplacés **exclusivement** par le produit officiel CDS *monthly averaged reanalysis by hour of day* (heure `00:00 UTC`, couvrant 2022-01 → 2024-12) :

- **Validation sur les 18 mois sains communs** (`2022-01..08` et `2024-03..12`) : écart relatif = **`0,0000 %`** (`Max_Abs_Deviation = 0,0`) pour **chacune des 7 variables accumulées**.
- **Intégrité absolue** : les 5 variables instantanées (`t2m`, `d2m`, `u10`, `v10`, `sp`), les 123 mois sains et les masques `NaN` (`363 357` par variable) sont rigoureusement inchangés (écart max = `0,0`).
- **Traçabilité** : attributs globaux (`correction_note`, `correction_source`, `correction_variables`, `correction_period`, `correction_date`) injectés dans `data_stream-moda_CORRIGE.nc`.

| Année | `ssr` Orig. (MJ/m²) | **`ssr` Corrigé** | `str` Orig. (MJ/m²) | **`str` Corrigé** | `slhf` Orig. (MJ/m²) | **`slhf` Corrigé** | `sshf` Orig. (MJ/m²) | **`sshf` Corrigé** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2021** | 14,41 | **14,41** | −10,26 | **−10,26** | −0,54 | **−0,54** | −3,60 | **−3,60** |
| **2022** | 12,56 | **14,42** | −8,57 | **−10,19** | −0,45 | **−0,51** | −3,28 | **−3,71** |
| **2023** | **7,60** ⚠️ | **14,45** ✅ | **−4,86** ⚠️ | **−10,23** ✅ | **−0,24** ⚠️ | **−0,49** ✅ | **−1,81** ⚠️ | **−3,73** ✅ |
| **2024** | 13,42 | **14,33** | −9,24 | **−10,03** | −0,54 | **−0,58** | −3,54 | **−3,72** |
| **2025** | 14,23 | **14,23** | −9,93 | **−9,93** | −0,61 | **−0,61** | −3,69 | **−3,69** |

### 1.2 Masquage géographique de l'Algérie & 5 contrôles de validation

Le découpage national est réalisé via `regionmask.mask_geopandas` sur les frontières vectorielles de l'Algérie (`dz.json` / GeoJSON officiel), conservant **21 359 / 38 064** points de grille (`56,1 %`). Les 5 vérifications automatisées sur `data_algeria.nc` passent toutes :

| Contrôle | Résultat observé | Statut |
| :--- | :--- | :---: |
| 1. Correction ECMWF 2022–2023 | `ssr` 2023 Algérie = **`14,38 MJ/m²`** (vs `7,60` buggé) | ✅ |
| 2. Masquage pays voisins & mer | Maroc, Tunisie, Libye, Mali, Niger, Méditerranée = **100 % `NaN`** | ✅ |
| 3. Préservation territoire algérien | Alger/Blida, Oran, Constantine, Ouargla, Tindouf, Tamanrasset valides | ✅ |
| 4. Cohérence physique | `t2m ∈ [-0,1 ; 41,2] °C`, `sp ∈ [787 ; 1 037] hPa` | ✅ |
| 5. Exhaustivité temporelle | `141` mois complets (`2015-01 → 2026-09`) | ✅ |

---

## 🔍 Phase 2 — Analyse exploratoire des données (EDA)

**Notebook :** [`EDA/EDA.ipynb`](EDA/EDA.ipynb)

L'EDA couvre l'ensemble des dimensions statistiques, temporelles et spatiales du climat algérien :

- **Séries temporelles & saisonnalité** : cycle annuel très régulier pour `t2m` (pics juillet–août, creux janvier–février, moyenne nationale ~`24 °C`) et inversé pour les précipitations (`tp` concentrées d'octobre à février, sécheresse estivale quasi totale). Vent (`wind_speed`) plus soutenu au printemps (mars–mai, vents de sable / sirocco).
- **Cartographie spatiale (Cartopy / Admin-1)** :
  - Fort **gradient Nord–Sud de température** (littoral méditerranéen frais vs Sahara central et méridional).
  - Fort **gradient Nord–Sud de précipitations** (600–800+ mm/an sur le Tell et la Kabylie, 300–450 mm/an sur les Hauts Plateaux, < 50 mm/an au Sahara).
  - Relief clairement lisible via la pression de surface (`sp` : Atlas, Hoggar, Tassili).
- **Distributions (Histogrammes + KDE, Boxplots)** : `t2m` et `d2m` quasi-symétriques ; `tp` et `ro` fortement asymétriques à droite (kurtosis élevé, nombreux événements extrêmes en zone aride).
- **Corrélations & variabilité** : très forte colinéarité entre flux énergétiques (`ssr`, `str`, `sshf`) et entre `slhf` et `e` ; variabilité relative quasi-nulle pour `sp` (`CV = 0,32 %` sur données `0,1°`).
- **Diagnostic du masque côtier** : quelques mailles littorales (baies d'Oran, Alger, Béjaïa, Annaba) chevauchent le masque mer d'ERA5-Land et apparaissent en `NaN`.

![Localisation des valeurs manquantes côtières à l'intérieur de l'Algérie](EDA/output.png)

---

## ⚙️ Phase 3 — Prétraitement et Feature Engineering

**Notebook :** [`Data_preprocesing/preprocessing_pipeline.ipynb`](Data_preprocesing/preprocessing_pipeline.ipynb)

### 3.1 Étapes du pipeline de transformation

| Étape | Transformation | Résultat vérifié |
| :---: | :--- | :--- |
| **1** | **Agrégation spatiale `2×2`** (`coarsen(..., boundary='trim').mean()`) | `183×208` (`0,1°`, `257,6 MB`) → **`91×104`** (`0,2°`, `64,1 MB`), **`5 446` pixels terrestres** (`57,5 %`) |
| **2** | **Conversions d'unités** | `t2m/d2m` : K → °C ; `sp` : Pa → hPa ; `tp/ro` : m → mm ; `e` : `|e|×1000` (mm) ; flux : division par secondes du mois* |
| **3** | **Criblage corrélation & variance** | Suppression de **`slhf`** (`r = -0,9976` avec `e`) et **`sp`** (`CV = 0,34 %` < 1 %). Paires notables : `ssr↔sshf` (`-0,9885`), `ssr↔str` (`-0,9710`), `str↔sshf` (`+0,9359`), `t2m↔sshf` (`-0,8675`) |
| **4** | **`log1p` & clipping extrêmes** | `log(1 + x)` sur `tp`, `ro`, `e` (sauvegarde `*_raw_mm`) + clipping au **99,5ᵉ percentile** (`3 840` valeurs clippées par variable : `tp > 1,4386`, `ro > 0,1435`, `e > 1,2737`) |
| **5** | **Feature Engineering (+15 variables)** | Vent (`wind_speed`, `wind_direction`), humidité/psychrométrie (`dew_point_depression`, `relative_humidity` Magnus `[6,6–86,4 %]`, `vpd`, `moisture_deficit`), énergie (`net_radiation`, `surface_energy_balance`), temporalité (`month_sin`, `month_cos`), anomalies (`t2m_anomaly`, `tp_anomaly`, `ssr_anomaly`) et moyenne mobile (`t2m_roll3`) |
| **6** | **Vérification & Export** | **`27` variables** : `data_algeria_preprocessed.nc` (**`72,8 MB`**, zlib level 4) et `data_algeria_tabular.parquet` (**`97,4 MB`**, **`767 886 × 33`**) |

*\*Voir la note technique sur l'unité des flux accumulés dans la section [Notes techniques & limites](#-notes-techniques-limites-connues-et-perspectives).*

### 3.2 Construction des datasets ML

#### Dataset Supervisé (`supervised_train.csv` / `supervised_test.csv`)

- **Discrétisation de la cible `t2m`** en **3 intervalles de largeur égale** sur l'ensemble du domaine (`T_min = 0,84 °C`, `T_max = 41,06 °C`, largeur **`w = 13,41 °C`**) :
  - **Classe 0 (`Froid`)** : `t2m < 14,25 °C`
  - **Classe 1 (`Tempéré`)** : `14,25 °C ≤ t2m < 27,65 °C`
  - **Classe 2 (`Chaud`)** : `t2m ≥ 27,65 °C`
- **Split chronologique strict 80/20** (sans mélange aléatoire, aucune fuite temporelle) :

| Jeu de données | Période | Effectif total | Froid (0) | Tempéré (1) | Chaud (2) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Train (80 %)** | `2015-01-01 → 2024-04-01` | **609 952** | 110 854 (`18,17 %`) | 268 704 (`44,05 %`) | 230 394 (`37,77 %`) |
| **Test (20 %)** | `2024-05-01 → 2026-09-01` | **157 934** | 21 777 (`13,79 %`) | 60 423 (`38,26 %`) | 75 734 (`47,95 %`) |
| **Total** | `2015-01-01 → 2026-09-01` | **767 886** | 132 631 (`17,27 %`) | 329 127 (`42,86 %`) | 306 128 (`39,87 %`) |

> On observe un **glissement de distribution temporel** (*distribution shift*) entre le train (dominé par `Tempéré`, `44,05 %`) et le test (dominé par `Chaud`, `47,95 %`), en cohérence avec les mois estivaux inclus dans `2024-05..2026-09` et le réchauffement récent observé en phase non supervisée.

#### Dataset Non Supervisé (`unsupervised_climate_trends_filled.csv`)

- **Dimensions :** **`12 années (2015–2026) × 39 colonnes`** (`year` + **38 features continues**, `0` valeur manquante).
- **Composition des 38 features :**
  - 12 moyennes mensuelles du rayonnement thermique net (`str_01` → `str_12`)
  - 12 moyennes mensuelles de la température à 2 m (`t2m_01` → `t2m_12`)
  - 14 indicateurs de tendance & saisonnalité : `*_annual_mean`, `*_annual_std`, `*_annual_range`, `*_annual_mean_change`, `*_summer_mean` (juin–août), `*_winter_mean` (déc.–fév.), `*_seasonal_contrast`

---

## 🤖 Phase 4 — Modélisation supervisée (GPU / RAPIDS cuML)

**Notebook :** [`Predictive_models/supervised.ipynb`](Predictive_models/supervised.ipynb)

### 4.1 Sélection des features et environnement matériel

- **Environnement d'exécution :** GPU **NVIDIA Tesla T4** (`15,64 GB` VRAM), **RAPIDS cuML `26.06.00`** avec repli automatique CPU Scikit-Learn ; reproductibilité stricte (`RANDOM_STATE = 42`).
- **Normalisation :** `StandardScaler` ajusté **exclusivement sur le train**, converti en `float32` pour les noyaux CUDA.
- **Élimination des fuites & redondances** (à partir des 25 features initiales du CSV) :
  - **8 colonnes de métadonnées retirées** : `pixel`, `latitude`, `longitude`, `date`, `year`, `month`, `number`, `expver` (empêche la mémorisation spatiale/temporelle).
  - **7 features redondantes/dérivées de `t2m` retirées** : `t2m_roll3`, `t2m_anomaly`, `vpd`, `relative_humidity`, `tp_raw_mm`, `ro_raw_mm`, `e_raw_mm`.
- **18 features physiques indépendantes retenues** :
  - *Humidité / Thermique* : `d2m`
  - *Dynamique éolienne* : `u10`, `v10`, `wind_speed`, `wind_direction`
  - *Flux radiatifs* : `ssr`, `str`, `net_radiation`
  - *Bilan énergétique* : `sshf`, `surface_energy_balance`
  - *Hydrologie* : `tp`, `e`, `ro`, `moisture_deficit`
  - *Anomalies* : `tp_anomaly`, `ssr_anomaly`
  - *Saisonnalité cyclique* : `month_sin`, `month_cos`

### 4.2 Benchmark comparatif des 7 modèles (jeu de test : 157 934 lignes)

Classés par **F1-macro** décroissant (sous-échantillon stratifié de `100 000` lignes pour SVM, ensembles et stacking ; jeu complet `609 952` lignes pour KNN et Random Forest) :

| Rang | Modèle | Moteur | Train size | Accuracy | **F1 (macro)** | F1 (weighted) | Precision | Recall | AUC-macro | Train (s) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 🥇 | **Random Forest** (`200` arbres, `depth=20`, `min_leaf=5`) | 🚀 GPU (cuML) | 609 952 | **0,9422** | **0,9347** | **0,9423** | **0,9301** | **0,9397** | **0,9934** | 11,22 |
| 🥈 | **Stacking** (`KNN+SVM+RF+Ada → LR`, 5-fold OOF) | 🚀 GPU (cuML) | 100 000 | 0,9382 | 0,9305 | 0,9383 | 0,9256 | 0,9358 | 0,9917 | 419,47 |
| 🥉 | **Hard Voting** (`KNN+SVM+RF`) | 🚀 GPU (cuML) | 100 000 | 0,9343 | 0,9262 | 0,9343 | 0,9227 | 0,9299 | N/A | 8,22 |
| 4 | **Soft Voting** (`KNN+SVM+RF`) | 🚀 GPU (cuML) | 100 000 | 0,9340 | 0,9260 | 0,9340 | 0,9222 | 0,9302 | 0,9901 | 8,53 |
| 5 | **SVM** (RBF, `C=10.0`, `gamma='scale'`) | 🚀 GPU (cuML) | 100 000 | 0,9278 | 0,9189 | 0,9279 | 0,9158 | 0,9221 | 0,9775 | 5,84 |
| 6 | **KNN** (`k=7`, `weights='distance'`) | 🚀 GPU (cuML) | 609 952 | 0,8863 | 0,8628 | 0,8866 | 0,8582 | 0,8679 | 0,9476 | **0,02** |
| 7 | **AdaBoost** (`200` arbres, `lr=0.1`) | 💻 CPU (sklearn) | 100 000 | 0,8301 | 0,8014 | 0,8302 | 0,8368 | 0,7832 | 0,9276 | 78,05 |

### 4.3 Détail des performances par classe (F1 / Précision / Rappel)

| Modèle | Froid (0) — `21 777` ex. | Tempéré (1) — `60 423` ex. | Chaud (2) — `75 734` ex. |
| :--- | :---: | :---: | :---: |
| **Random Forest** | **0,9154** (`P=0,8946 / R=0,9372`) | **0,9244** (`P=0,9258 / R=0,9229`) | **0,9644** (`P=0,9699 / R=0,9591`) |
| **Stacking** | 0,9106 (`P=0,8885 / R=0,9339`) | 0,9190 (`P=0,9208 / R=0,9173`) | 0,9617 (`P=0,9673 / R=0,9561`) |
| **Soft Voting** | 0,9064 (`P=0,8873 / R=0,9263`) | 0,9129 (`P=0,9216 / R=0,9044`) | 0,9587 (`P=0,9577 / R=0,9598`) |
| **Hard Voting** | 0,9061 (`P=0,8896 / R=0,9233`) | 0,9136 (`P=0,9186 / R=0,9086`) | 0,9589 (`P=0,9600 / R=0,9579`) |
| **SVM** | 0,8964 (`P=0,8821 / R=0,9112`) | 0,9052 (`P=0,9091 / R=0,9014`) | 0,9549 (`P=0,9562 / R=0,9537`) |
| **KNN** | 0,7966 (`P=0,7732 / R=0,8215`) | 0,8499 (`P=0,8587 / R=0,8413`) | 0,9417 (`P=0,9425 / R=0,9409`) |
| **AdaBoost** | 0,7181 (`P=0,8528 / R=0,6202`) | 0,7974 (`P=0,7331 / R=0,8741`) | 0,8887 (`P=0,9247 / R=0,8553`) |

> La classe **`Chaud (2)`** est la mieux identifiée par tous les modèles (`F1 > 0,94` hors AdaBoost). La classe minoritaire **`Froid (0)`** bénéficie le plus des modèles à forte capacité non linéaire (**Random Forest** : `+11,9 pp` F1 vs KNN et `+19,7 pp` vs AdaBoost).

### 4.4 Traitement du déséquilibre des classes (Resampling — Step 10)

Évaluation homogène sur **Random Forest (cuML, 100 arbres, `depth=20`, `min_leaf=5`)** à partir d'un échantillon stratifié de `100 000` lignes (`C0: 18 174`, `C1: 44 053`, `C2: 37 773`), évalué sur le jeu de test **non ré-échantillonné** (`157 934` lignes) :

| Stratégie | `N_Train` | Accuracy | **Balanced Acc.** | Recall (macro) | **F1 (macro)** | Resampling (s) | Train GPU (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Aucun)** | 100 000 | **0,9387** | 0,9349 | 0,9349 | **0,9305** | 0,02 | 7,51 |
| **RandomUnderSampler** | 54 522 | 0,9268 | 0,9324 | 0,9324 | 0,9151 | 0,06 | **0,72** |
| **SMOTE** (`k=5`) | 132 159 | 0,9366 | **0,9381** | **0,9381** | 0,9274 | 9,22 | 1,30 |
| **SMOTEENN** | 122 677 | 0,9282 | 0,9336 | 0,9336 | 0,9170 | 112,34 | 1,16 |

- **SMOTE** améliore la **Balanced Accuracy** (`0,9349 → 0,9381`), confirmant un meilleur rappel global équilibré sur la classe minoritaire sans sacrifier l'information de la classe majoritaire.
- **Baseline** conserve la meilleure Accuracy (`0,9387`) et le meilleur F1-macro (`0,9305`), le déséquilibre restant modéré (`18 % / 44 % / 38 %`).

### 4.5 Optimisation des hyperparamètres avec Optuna (v5.1.0, cuML GPU)

Chaque étude exécute **20 essais TPE** sur un sous-échantillon train/validation (`40 000 / 10 000` lignes — *split stratifié aléatoire exécuté en sortie*), puis ré-entraîne le meilleur modèle sur son volume d'entraînement de référence avant évaluation finale sur le jeu de test :

| Modèle | Accuracy réf. → Optuna (`Δ`) | F1-macro réf. → Optuna (`Δ`) | AUC réf. → Optuna (`Δ`) | F1 val. Optuna | Refit (s) | Hyperparamètres retenus |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **KNN** | `0,8863 → 0,8973` (**`+1,10 pp`**) | `0,8628 → 0,8762` (**`+1,34 pp`**) | `0,9476 → 0,9564` (**`+0,88 pp`**) | 0,9451 | 0,16 | `n_neighbors=7`, `metric="manhattan"` |
| **SVM** | `0,9278 → 0,9233` (`−0,45 pp`) | `0,9189 → 0,9126` (`−0,63 pp`) | `0,9775 → 0,9768` (`−0,07 pp`) | 0,9499 | 8,91 | `C=24.823`, `gamma=0.0892` |
| **Random Forest** | `0,9422 → 0,9426` (**`+0,04 pp`**) | `0,9347 → 0,9350` (**`+0,03 pp`**) | `0,9934 → 0,9936` (**`+0,02 pp`**) | 0,9604 | 13,95 | `n_estimators=200`, `max_depth=24`, `min_samples_leaf=3`, `max_features=0.3589` |

> **Enseignement clé :** le passage de la distance euclidienne à **Manhattan** offre un gain net et immédiat à **KNN (`+1,34 pp` F1-macro)**. À l'inverse, les valeurs élevées de `C` et `gamma` trouvées par Optuna sur validation stratifiée aléatoire pour **SVM** ont légèrement sur-appris par rapport au test chronologique futur (`−0,63 pp`), tandis que **Random Forest** confirme sa robustesse et atteint le **meilleur score global du projet (`F1-macro = 0,9350`, `AUC = 0,9936`)**.

---

## 🧩 Phase 5 — Modélisation non supervisée (Clustering 2015–2026)

**Notebook :** [`Predictive_models/unsupervised.ipynb`](Predictive_models/unsupervised.ipynb)

### 5.1 Standardisation & structure PCA

La matrice `X_scaled` de dimensions **`(12, 38)`** (moyenne max `1,07e-14`, écart-type `1,0000`) est projetée en 2D uniquement pour la visualisation :
- **`PC1 = 23,5 %`** de variance expliquée, **`PC2 = 18,3 %`** → **`41,8 %`** cumulés sur 2 axes (~6 composantes pour atteindre 80 %).
- En espace de grande dimension à faible effectif (`N = 12 < D = 38`), les distances euclidiennes se concentrent dans `[6,31 ; 12,38]`, ce qui motive la comparaison multi-paradigmes.

### 5.2 Architectures & réglage des 4 modèles

1. **K-Means** (`n_init=50`, `k ∈ {2..6}`) : optimal à **`k = 2`** (Silhouette maximale = `0,1186` ; inertie : `364,38 → 313,35 → 264,45 → 218,52 → 180,01`).
2. **DBSCAN** (grille `eps ∈ [6,0 ; 9,0]` pas `0,25`, `min_samples ∈ {2, 3, 4}`) : sélection **`eps = 8,25, min_samples = 2`** → **1 cœur dense (10 années)** + **2 anomalies/bruit (`-1`)**.
3. **AGNES (Clustering hiérarchique)** — comparaison des 4 critères d'agrégation :

| Linkage | Corrélation cophénétique (`r`) | Silhouette (`k=2`) | Silhouette (`k=3`) | Observation |
| :--- | :---: | :---: | :---: | :--- |
| **`ward`** *(retenu)* | 0,5666 | **0,1186** | **0,0940** | Minimise la variance intra-cluster, identique à K-Means |
| `average` | **0,6424** | **0,1186** | **0,0940** | Meilleure fidélité dendrogrammatique |
| `single` | 0,5614 | 0,0857 | 0,0666 | Effet de chaînage (isole 2016) |
| `complete` | 0,3830 | 0,0445 | 0,0492 | Moins performant |

4. **AutoEncoder-KMeans (PyTorch)** : architecture symétrique déterministe avec goulot d'étranglement 3D :
   ```text
   Encodeur : 38 → (Linear, ReLU) → 16 → (Linear, ReLU) → 8 → (Linear) → 3
   Décodeur :  3 → (Linear, ReLU) →  8 → (Linear, ReLU) → 16 → (Linear) → 38
   ```
   - Entraînement : **Adam** (`lr=1e-2`, `weight_decay=1e-4`), **MSE Loss**, **350 époques** → **MSE finale = `0,000068`**.
   - K-Means dans l'espace latent 3D : `k=2` (`Sil. latent = 0,2275`), `k=3` (`0,2371`), **`k=4` (`0,2410` — retenu)**.

### 5.3 Tableau comparatif (espace standardisé 38-D)

| Modèle | Clusters | Bruit | Silhouette (38-D) | Davies-Bouldin (↓) | Calinski-Harabasz (↑) | Affectation des années (2015–2026) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **K-Means** | 2 | 0 | **0,1186** | 1,8658 | **2,5145** | **C1 :** `2015, 2017, 2018, 2019`<br>**C0 :** `2016, 2020, 2021, 2022, 2023, 2024, 2025, 2026` |
| **AGNES (Ward)** | 2 | 0 | **0,1186** | 1,8658 | **2,5145** | **C0 :** `2015, 2017, 2018, 2019`<br>**C1 :** `2016, 2020, 2021, 2022, 2023, 2024, 2025, 2026` *(ARI = 1,000 avec K-Means)* |
| **AutoEncoder-KMeans** | 4 | 0 | 0,0173* | **1,7756** | 1,6103 | **C0 :** `2021, 2024, 2026` • **C1 :** `2017, 2019, 2023`<br>**C2 :** `2016, 2020, 2022` • **C3 :** `2015, 2018, 2025` |
| **DBSCAN** | 1 | **2** | `N/A` | `N/A` | `N/A` | **Cœur :** `2016–2017, 2019–2026`<br>**Bruit (-1) :** `2015, 2018` |

*\*Silhouette mesurée dans l'espace latent 3D = **`0,2410`**.*

### 5.4 Interprétation climatique décennale (2015–2026)

1. **Bascule de régime autour de 2020** (consensus K-Means / AGNES Ward, **`ARI = 1,000`**) :
   - **Régime de référence plus frais** (`2015, 2017, 2018, 2019`) : température annuelle moyenne **`23,24 °C`** (`[23,09 ; 23,36] °C`), été `33,21 °C`, hiver `12,48 °C`.
   - **Régime récent plus chaud** (`2016, 2020–2026`) : température annuelle moyenne **`24,07 °C`** (`[23,80 ; 24,58] °C`, soit **`+0,83 °C`** par rapport au groupe de référence), été `33,75 °C`, hiver `13,88 °C`, **pic historique en 2024 à `24,58 °C`**. L'année **2016 (`23,84 °C`)** agit comme précurseur chaud.
2. **Détection d'années atypiques (DBSCAN)** : `2015` (année la plus fraîche de la série, `23,09 °C`) et `2018` (variation radiative annuelle positive atypique, `str_annual_mean_change = +0,104`) sont isolées comme anomalies de densité.
3. **Granularité non linéaire (AutoEncoder-KMeans)** : isole les étés/années extrêmes récents (`2021, 2024, 2026` — tous > `24,09 °C` avec étés > `34,1 °C`) des années de transition.

---

## 💻 Installation et guide d'exécution

### Prérequis & stack technique

- **Python** `3.10+`
- **Données & géospatial** : `xarray`, `netCDF4`, `pandas`, `numpy`, `pyarrow`, `geopandas`, `regionmask`, `cartopy`
- **Visualisation** : `matplotlib`, `seaborn`, `tqdm`
- **Machine Learning & Optimisation** : `scikit-learn`, `imbalanced-learn`, `scipy`, `optuna`, `torch` (PyTorch)
- **Accélération GPU (optionnelle, recommandée)** : CUDA 12 + **RAPIDS cuML** (`cuml-cu12`, `cudf-cu12`) — *repli CPU automatique intégré*.

### Installation locale

```bash
git clone <url-du-depot>
cd Projet

python3 -m venv .venv
source .venv/bin/activate  # Sous Windows : .venv\Scripts\activate

pip install --upgrade pip
pip install xarray netCDF4 numpy pandas scipy pyarrow matplotlib seaborn \
            geopandas regionmask cartopy scikit-learn imbalanced-learn \
            optuna torch tqdm
```

*(Sous Google Colab avec GPU NVIDIA T4, `supervised.ipynb` installe automatiquement `cuml-cu12` et `cudf-cu12` si absents.)*

### Ordre d'exécution recommandé des notebooks

Les notebooks gèrent automatiquement la résolution des chemins (**Google Colab Drive** `/content/drive/MyDrive/Projet DM/` avec repli vers le dossier local `Data/` selon le notebook) :

1. [`Data_quality/Data_quality.ipynb`](Data_quality/Data_quality.ipynb) — Audit CACTUV sur `data_stream-moda.nc`
2. [`Data_preprocesing/fixing_data.ipynb`](Data_preprocesing/fixing_data.ipynb) — Correction ECMWF 2022–2024 (nécessite le fichier correctif CDS) et génération de `data_algeria.nc`
3. [`EDA/EDA.ipynb`](EDA/EDA.ipynb) — Analyse exploratoire sur `data_algeria.nc`
4. [`Data_preprocesing/preprocessing_pipeline.ipynb`](Data_preprocesing/preprocessing_pipeline.ipynb) — Génération de `data_algeria_preprocessed.nc`, `data_algeria_tabular.parquet`, `supervised_train.csv`, `supervised_test.csv`, `unsupervised_climate_trends.csv`
5. [`Predictive_models/supervised.ipynb`](Predictive_models/supervised.ipynb) — Entraînement des 7 modèles, benchmark resampling et optimisation Optuna
6. [`Predictive_models/unsupervised.ipynb`](Predictive_models/unsupervised.ipynb) — Exécutable **directement en local** à partir de [`Data/unsupervised_climate_trends_filled.csv`](Data/unsupervised_climate_trends_filled.csv)

---

## ⚠️ Notes techniques, limites connues et perspectives

### Transparence méthodologique

1. **Feature Importance (`supervised.ipynb`, cellule 22)** : une erreur mineure Matplotlib (`AttributeError: 'Rectangle' object has no attribute 'get_color'`) survient dans la boucle d'annotation textuelle après l'affichage du graphique (remplacer `bar.get_color()` par `bar.get_facecolor()` pour afficher le résumé texte du Top 5).
2. **Normalisation des flux accumulés (`preprocessing_pipeline.ipynb`, Step 2)** : dans le produit ERA5-Land mensuel, les flux (`ssr`, `str`, `slhf`, `sshf`) et `tp` sont déjà des moyennes journalières accumulées (`J/m²/jour`, `m/jour`). Diviser par `jours_du_mois × 86 400` induit un facteur d'échelle constant (~30×) sans impacter les corrélations ni les modèles standardisés (`StandardScaler`), mais décale l'amplitude absolue affichée en `W/m²`.
3. **Alignement avec l'énoncé** :
   - La cible actuelle `t2m_class` prédit la classe de température du **même mois** à partir des 18 variables atmosphériques indépendantes (`t2m` exclue). L'extension à la prévision du **mois suivant (`t+1`)** constitue une suite directe naturelle.
   - Le cahier des charges mentionne une réduction de résolution d'un facteur 4 : elle est réalisée par agrégation de blocs **`2×2 = 4` pixels** (`0,1° → 0,2°`).
   - Les 2 derniers mois du dataset (`2026-08` et `2026-09`) proviennent de `expver = '0005'` (ERA5T préliminaire), et les mois `2026-10..12` ainsi que le `diff()` 2015 de `unsupervised_climate_trends_filled.csv` sont imputés pour obtenir 12 vecteurs complets sans `NaN`.
   - Dans `supervised.ipynb` (Section 6.1), bien que la documentation décrive une validation chronologique, l'exécution enregistrée utilise un split **stratifié aléatoire** (`40 000 / 10 000`), ce qui explique le léger surapprentissage observé sur SVM lors du passage au test chronologique.
4. **Effectif du clustering (`N = 12, D = 38`)** : avec 12 observations annuelles dans 38 dimensions, la malédiction de la dimensionnalité explique les faibles silhouettes absolues en 38-D (`~0,12`) et la tendance de DBSCAN à former un unique cœur dense + outliers.

### Perspectives d'amélioration

- [ ] Corriger l'appel `bar.get_facecolor()` dans la cellule *Feature Importance* de [`supervised.ipynb`](Predictive_models/supervised.ipynb) et ajouter une analyse **SHAP**.
- [ ] Ajouter la formulation **décalée `t → t+1`** (prévision du mois suivant) et des features spatiales/lag (`t-1`, `t-12`).
- [ ] Remplacer le `probability=True` déprécié de `cuSVC` par `CalibratedClassifierCV(SVC(), ensemble=False)` et passer Optuna sur une **validation chronologique stricte** (`TimeSeriesSplit`).
- [ ] Intégrer des modèles de *gradient boosting* GPU (`XGBoost`, `LightGBM`, `CatBoost`) et des architectures spatio-temporelles (`ConvLSTM` / `PatchTST`).
- [ ] Étendre la fenêtre historique ERA5-Land (ex. 1990–2026, `N > 35` ans) et appliquer le clustering **par pixel / par région climatique** (Tell, Hauts Plateaux, Sahara).
- [ ] Automatiser la division correcte des flux (`÷ 86 400` au lieu de `÷ (jours × 86 400)`) pour des unités physiques `W/m²` exactes.

---

## 📚 Références

- **Fayyad, U., Piatetsky-Shapiro, G., & Smyth, P. (1996).** *From Data Mining to Knowledge Discovery in Databases.* AI Magazine, 17(3), 37–54.
- **ECMWF / Copernicus Climate Data Store.** [ERA5-Land Monthly Averaged Reanalysis from 1950 to Present](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land-monthly-means) & [Documentation ERA5](https://confluence.ecmwf.int/display/CKB/ERA5).
- **CF Conventions.** [Climate and Forecast Metadata Conventions v1.7](https://cfconventions.org/Data/cf-conventions/cf-conventions-1.7/cf-conventions.html).
- **SimpleMaps / Algeria GeoJSON.** [Frontières géographiques de l'Algérie](https://simplemaps.com/gis/country/dz) (fichier local [`dz.json`](dz.json)).
- **DAMA International (2017) & ISO/IEC 25012.** Référentiels de qualité des données appliqués au framework **CACTUV**.
- **RAPIDS cuML.** [GPU-Accelerated Machine Learning](https://docs.rapids.ai/api/cuml/stable/).
- **Optuna.** Akiba, T. et al. (2019). *Optuna: A Next-generation Hyperparameter Optimization Framework.* KDD 2019.
- **PyTorch.** Paszke, A. et al. (2019). *PyTorch: An Imperative Style, High-Performance Deep Learning Library.* NeurIPS 2019.
- **Chawla, N. V. et al. (2002).** *SMOTE: Synthetic Minority Over-sampling Technique.* JAIR, 16, 321–357.
- **Ester, M. et al. (1996).** *A Density-Based Algorithm for Discovering Clusters in Large Spatial Databases with Noise (DBSCAN).* KDD-96, 226–231.
