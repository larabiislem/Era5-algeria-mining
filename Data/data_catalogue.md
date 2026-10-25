# 📖 Data Catalogue — ERA5 Climate Dataset

**File:** `data_stream-moda.nc`  
**Source:** ERA5 monthly averaged reanalysis — European Centre for Medium-Range Weather Forecasts (ECMWF)  
**Format:** NetCDF4  
**Size:** ~258 MB  

---

## 📍 Spatial & Temporal Coverage

| Property        | Value                                         |
|-----------------|-----------------------------------------------|
| **Region**      | North Africa / Maghreb                        |
| **Latitude**    | 18.9°N → 37.1°N (183 points, 0.1° step)      |
| **Longitude**   | −8.7°E → 12.0°E (208 points, 0.1° step)      |
| **Time**        | January 2015 → September 2026                |
| **Frequency**   | Monthly (1st of each month)                   |
| **Time steps**  | 141                                           |
| **Grid size**   | 183 × 208 = 38 064 points per time step       |

---

## 📐 Coordinates

| Coordinate    | Type          | Shape    | Description                                   |
|---------------|---------------|----------|-----------------------------------------------|
| `valid_time`  | datetime64    | (141,)   | Monthly time stamps (2015-01-01 to 2026-09-01)|
| `latitude`    | float64       | (183,)   | Latitude in degrees North (37.1 → 18.9)       |
| `longitude`   | float64       | (208,)   | Longitude in degrees East (−8.7 → 12.0)       |
| `number`      | int64         | scalar   | Ensemble member number (always 0)              |
| `expver`      | string (U4)   | (141,)   | Experiment version ('0001' = ERA5, '0005' = ERA5T near-real-time) |

---

## 🌡️ Data Variables

All data variables share the same dimensions: **(valid_time: 141, latitude: 183, longitude: 208)** — dtype: float32.

### Temperature & Humidity

| Code  | Full Name                      | Units              | Description                                                                 |
|-------|--------------------------------|--------------------|-----------------------------------------------------------------------------|
| `t2m` | 2 metre temperature            | K (Kelvin)         | Air temperature at 2 m above the surface. Convert to °C by subtracting 273.15. Represents the monthly mean of the thermodynamic temperature of the air near the ground. |
| `d2m` | 2 metre dewpoint temperature   | K (Kelvin)         | Dew-point temperature at 2 m. The temperature to which air must be cooled to become saturated. A measure of atmospheric humidity. |

### Wind

| Code  | Full Name                      | Units    | Description                                                                 |
|-------|--------------------------------|----------|-----------------------------------------------------------------------------|
| `u10` | 10 metre U wind component      | m s⁻¹   | Eastward (zonal) component of wind at 10 m height. Positive = blowing eastward. |
| `v10` | 10 metre V wind component      | m s⁻¹   | Northward (meridional) component of wind at 10 m height. Positive = blowing northward. |

> **Derived variable:** Wind speed can be computed as `wind_speed = √(u10² + v10²)`

### Radiation

| Code  | Full Name                           | Units    | Description                                                                 |
|-------|-------------------------------------|----------|-----------------------------------------------------------------------------|
| `ssr` | Surface net short-wave (solar) radiation | J m⁻²  | Net solar radiation absorbed at the surface (incoming minus reflected). Positive = energy gained by surface. Monthly accumulated values. |
| `str` | Surface net long-wave (thermal) radiation | J m⁻² | Net thermal radiation at the surface (emitted minus received from atmosphere). Typically negative (surface loses more thermal energy than it receives). Monthly accumulated values. |

### Heat Fluxes

| Code   | Full Name                                     | Units    | Description                                                                 |
|--------|-----------------------------------------------|----------|-----------------------------------------------------------------------------|
| `slhf` | Surface latent heat flux (time-integrated)     | J m⁻²   | Energy transferred from the surface to the atmosphere through evaporation/condensation. Negative = surface loses energy (evaporation dominates). Monthly accumulated values. |
| `sshf` | Surface sensible heat flux (time-integrated)   | J m⁻²   | Energy transferred from the surface to the atmosphere through direct heating. Negative = surface loses energy to the atmosphere. Monthly accumulated values. |

### Water Cycle

| Code | Full Name            | Units                  | Description                                                                 |
|------|----------------------|------------------------|-----------------------------------------------------------------------------|
| `tp` | Total precipitation  | m                      | Total liquid and frozen water that falls to the surface in one month. Includes rain, snow, drizzle. Values are in metres of water equivalent. Multiply by 1000 for mm. |
| `e`  | Evaporation          | m of water equivalent  | Water evaporated from the surface into the atmosphere. Negative values indicate net evaporation from the surface (surface loses water). |
| `ro` | Runoff               | m                      | Water that runs off the land surface (surface + subsurface runoff). Depends on precipitation, soil properties, and topography. |

### Pressure

| Code | Full Name         | Units  | Description                                                                 |
|------|-------------------|--------|-----------------------------------------------------------------------------|
| `sp` | Surface pressure  | Pa     | Atmospheric pressure at the surface. Varies with altitude and weather systems. Divide by 100 for hPa (hectopascals). Typical range: ~85 000 to 103 000 Pa in this region. |

---

## 🔢 Statistical Summary (full grid, raw units)

| Variable | Min           | Mean            | Max             | Missing % |
|----------|---------------|-----------------|-----------------|-----------|
| `d2m`    | 235.07 K      | 278.61 K        | 300.97 K        | 0.00%     |
| `t2m`    | 261.50 K      | 296.04 K        | 322.49 K        | 0.00%     |
| `slhf`   | −2 863 584 J  | −648 696 J      | 0 J             | 0.00%     |
| `ssr`    | 1 973 248 J   | 14 507 200 J    | 27 076 096 J    | 0.00%     |
| `str`    | −15 297 024 J | −9 230 528 J    | −4 067 584 J    | 0.00%     |
| `sshf`   | −5 285 504 J  | −1 081 520 J    | 3 021 056 J     | 0.00%     |
| `ro`     | 0.00 m        | 0.00 m          | 0.08 m          | 0.00%     |
| `e`      | −0.01 m       | −0.00 m         | 0.00 m          | 0.00%     |
| `u10`    | −6.90 m/s     | −0.38 m/s       | 6.03 m/s        | 0.00%     |
| `v10`    | −6.41 m/s     | −0.33 m/s       | 6.38 m/s        | 0.00%     |
| `sp`     | 59 802 Pa     | 96 175 Pa       | 103 345 Pa      | 0.00%     |
| `tp`     | 0.00 m        | 0.00 m          | 0.22 m          | 0.00%     |

---

## 📌 Key Notes

1. **Temperature units:** Raw values are in **Kelvin**. Subtract 273.15 to convert to Celsius.
2. **Accumulated variables:** Radiation (`ssr`, `str`) and heat fluxes (`slhf`, `sshf`) are **monthly accumulated** values (Joules per m²), not instantaneous rates.
3. **Sign conventions:**
   - Evaporation (`e`): **Negative** = water leaving the surface
   - Heat fluxes (`slhf`, `sshf`): **Negative** = energy transfer from surface to atmosphere
   - Thermal radiation (`str`): **Negative** = net energy loss by surface
4. **Precipitation & runoff:** Values in **metres of water equivalent**. Multiply by 1000 for millimetres.
5. **Experiment version (`expver`):** Most time steps use `0001` (final ERA5). The last 2 months use `0005` (ERA5T — near-real-time, preliminary data that may be revised).
6. **No missing data:** The dataset is 100% complete across all variables, coordinates, and time steps.

---

## 🏗️ File Metadata (Global Attributes)

| Attribute                | Value                                              |
|--------------------------|----------------------------------------------------|
| `GRIB_centre`            | ecmf                                               |
| `GRIB_centreDescription` | European Centre for Medium-Range Weather Forecasts  |
| `GRIB_subCentre`         | 0                                                  |
| `Conventions`            | CF-1.7                                             |
| `institution`            | European Centre for Medium-Range Weather Forecasts  |
| `history`                | 2026-10-19T19:32 GRIB to CDM+CF via cfgrib-0.9.15.1/ecCodes-2.48.2 |

---

## 🔗 References

- [ERA5 Documentation (ECMWF)](https://confluence.ecmwf.int/display/CKB/ERA5)
- [ERA5 Variable Catalogue](https://cds.climate.copernicus.eu/cdsapp#!/dataset/reanalysis-era5-single-levels-monthly-means)
- [CF Conventions 1.7](https://cfconventions.org/Data/cf-conventions/cf-conventions-1.7/cf-conventions.html)
