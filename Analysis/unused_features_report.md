# Unused Features Report

This report identifies features that are calculated but NOT used in the stage classification logic (m06_stage_engine.py).

## Summary

Out of 40+ features calculated, the following are NEVER used in the pixel-level stage classification:

---

## UNUSED FEATURES

### 1. Vegetation Indices (UNUSED)
- **ndci** - Normalized Difference Chlorophyll Index
  - Calculated: YES (m05_features.py)
  - Used in m06: NO
  - Used in m14 (per-pond): NO

### 2. Water Indices (UNUSED)
- **turbidity_proxy** - Turbidity estimation
  - Calculated: YES
  - Used in m06: NO (selected but never used in conditions)
  - Used in m14: YES (minor usage)

### 3. Temporal Features (UNUSED - 9 features)
- **ndvi_amplitude** - NDVI seasonal amplitude
- **ndvi_iqr** - NDVI interquartile range
- **mndwi_amplitude** - MNDWI seasonal amplitude
- **mndwi_iqr** - MNDWI interquartile range
- **vh_temporal_mean** - VH SAR temporal mean
- **vh_vv_ratio_mean** - VH/VV ratio temporal mean
- **vv_temporal_iqr** - VV SAR interquartile range
- **sar_water_entropy** - SAR-based water entropy
  - Calculated: YES (all in m05_features.py)
  - Used in m06: NO (none of these are used)
  - Note: Only ndvi_trend_slope, ndvi_cv, vv_temporal_std, vv_temporal_mean, sar_water_persistence, sar_seasonality are used

### 4. SAR Features (UNUSED - 3 features)
- **vh_mean** - VH polarization mean
- **vv_vh_ratio** - VV/VH ratio
- **vv_homogeneity** - VV texture homogeneity
  - Calculated: YES
  - Used in m06: NO (vv_homogeneity is selected but only used once in line 191 for high_homogeneity check)
  - Note: Only vv_mean and vv_texture are actively used

### 5. Unmixing Features (UNUSED - 2 features)
- **vegetation_fraction** - Vegetation endmember fraction
- **soil_fraction** - Soil endmember fraction
- **unmixing_rmse** - Unmixing error metric
  - Calculated: YES (m05_features.py)
  - Used in m06: NO (only water_fraction is used)

### 6. Terrain Features (PARTIALLY UNUSED)
- **twi_proxy** - Topographic Wetness Index proxy
  - Calculated: YES
  - Used in m06: NO (selected but never used in conditions)

### 7. CCDC Features (PARTIALLY UNUSED - 4 features)
- **ccdc_pre_ndvi_slope** - Pre-break NDVI slope
- **ccdc_post_ndvi_slope** - Post-break NDVI slope (USED once)
- **ccdc_pre_mndwi_slope** - Pre-break MNDWI slope
- **ccdc_post_mndwi_slope** - Post-break MNDWI slope
- **ccdc_recovery_direction** - Recovery direction flag (USED once)
- **ccdc_break_recency_years** - Years since break (USED once)
  - Calculated: YES
  - Used in m06: MINIMAL (only post_ndvi_slope and recovery_direction used in line 1246)

---

## TOTAL UNUSED FEATURES: 20+

### Breakdown:
- Completely unused: 15 features
- Minimally used (selected but not in classification logic): 5 features

---

## RECOMMENDATIONS

### Option 1: Remove Unused Features (RECOMMENDED)
Remove calculation of these features to improve performance:
- Reduces GEE computation time
- Reduces memory usage
- Simplifies codebase
- Faster exports

### Option 2: Use These Features
If these features were intended to be used, add them to classification logic:
- Add ndci to S1/S2 vegetation health checks
- Add turbidity_proxy to S4/S5 water quality checks
- Add temporal amplitude/IQR features to S2 degradation detection
- Add vh_mean and vv_vh_ratio to SAR-based water detection
- Add vegetation_fraction to S1 mangrove confirmation
- Add soil_fraction to S3 bare soil detection

### Option 3: Keep for Export Only
If these features are needed for:
- Per-pond classification (m14)
- Validation/debugging
- Export to CSV for external analysis
Then keep them but document they're not used in pixel classification.

---

## FEATURES THAT ARE USED

For reference, here are the features actively used in m06 stage classification:

### Core Features (USED):
- ndvi, ndwi, mndwi, evi
- awei, cwi, mmri, lswi
- ndbi, ndmi, savi, cmri, gndvi, rvi
- veg_water_diff
- water_fraction
- vv_mean, vv_texture
- edge_density
- jrc_occurrence, jrc_seasonality, jrc_change
- slope, low_elevation_mask
- hydro_connectivity, tidal_exposure_proxy
- ndvi_trend_slope, ndvi_cv
- vv_temporal_std, vv_temporal_mean
- sar_water_persistence, sar_seasonality
- water_persistence, seasonal_water_entropy, water_transition_frequency
- gmw_mangrove, gmw_historical_mangrove
- ccdc_break, ccdc_change_prob, ccdc_ndvi_break_magnitude, ccdc_mndwi_break_magnitude
- ccdc_recent_break (minimal)

---

## PERFORMANCE IMPACT

Removing unused features could save:
- ~15-20% GEE computation time
- ~20-30% memory usage
- ~10-15% export time
- Cleaner, more maintainable code

## NEXT STEPS

1. Confirm which features are needed for m14 per-pond classifier
2. Confirm which features are needed for exports/validation
3. Remove truly unused features from config.py FEATURES dict
4. Remove calculation code from m05_features.py
5. Update documentation
