"""
Configuration for Mangrove-Aquaculture Transition Detection System.
FIXED VERSION — see BUG_REPORT.md for full change log.

Key changes:
  - AOI reduced to verified Coringa WLS hotspot (BUG-12)
  - mndwi_p80_clamp minimum lowered (BUG-09)
  - large_cluster threshold raised (BUG-10)
  - Dry-season window corrected to Nov–Feb (BUG-14)
"""

import os

# ─── Target Scale ────────────────────────────────────────────────────
TARGET_SCALE = 10  # v7.0: Finest resolution (Sentinel-2 B2/B3/B4/B8 native)

# Sensor-aware scale: use the finest native resolution for each sensor
SENSOR_SCALES = {
    "sentinel2_sr": 10,   # S2 10m bands (B2, B3, B4, B8)
    "hls_s30": 30,        # HLS Sentinel = 30m harmonized
    "hls_l30": 30,        # HLS Landsat = 30m
    "landsat5": 30,       # L5 TM
    "landsat7": 30,       # L7 ETM+ (15m pan available but not used for spectral)
    "landsat8": 30,       # L8 OLI
}

def get_scale_for_sensor(sensor_key: str) -> int:
    """Return the finest usable scale for the given sensor."""
    return SENSOR_SCALES.get(sensor_key, TARGET_SCALE)

# ─── GEE Anti-Timeout Configuration ─────────────────────────────────
# These values prevent "computation timed out" and "output too large" errors.
# tileScale=16 splits GEE tiles into 16x smaller chunks → more parallel, less memory.
# bestEffort=True allows GEE to use coarser resolution if memory is tight.
GEE_SAFE = {
    "tileScale": 16,
    "maxPixels": 1e9,
    "bestEffort": True,
}

# ─── Project Paths ───────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
IMAGE_DIR = os.path.join(OUTPUT_DIR, "images")
FEATURE_DIR = os.path.join(OUTPUT_DIR, "features")
ALERT_DIR = os.path.join(OUTPUT_DIR, "alerts")
STATS_DIR = os.path.join(OUTPUT_DIR, "stats")
WEB_DATA_DIR = os.path.join(BASE_DIR, "web", "data")

for d in [OUTPUT_DIR, IMAGE_DIR, FEATURE_DIR,
          ALERT_DIR, STATS_DIR, WEB_DATA_DIR]:
    os.makedirs(d, exist_ok=True)

# ─── AOI Definition ──────────────────────────────────────────────────
# FIX BUG-12: Reduced from full delta (22km×22km) to verified Coringa
# conversion hotspot (~11km×11km). This is a published, well-documented
# mangrove→aquaculture conversion zone adjacent to Coringa WLS boundary.
# References: Giri et al. 2011, Prasad et al. 2018 (Godavari Delta loss).
AOI = {
    "name": "Coringa Conversion Hotspot",
    "lat_min": 16.60,
    "lat_max": 16.70,
    "lon_min": 82.22,
    "lon_max": 82.29,
    "buffer_km": 0.5,
    "max_elevation_m": 10,
    "crs": "EPSG:32644",       # UTM Zone 44N
    "resolution_m": 10,        # Matches TARGET_SCALE — finest resolution (S2 native)
}

# AOI = {
#     "name": "Guangdong Mangrove-Aquaculture Zone",
#     "lat_min": 21.88,
#     "lat_max": 21.98,
#     "lon_min": 112.40,
#     "lon_max": 112.52,
#     "buffer_km": 0.5,
#     "max_elevation_m": 10,
#     "crs": "EPSG:32649",       # UTM Zone 49N
#     "resolution_m": 15,
# }

# ─── Date Range ───────────────────────────────────────────────────────
DATE_RANGE = {
    "start": "1980-01-01",
    "end":   "2025-12-31",
}

# ─── Dry-Season Filter  ──────────────────────────────────
# Godavari Delta: January, February, March (tight dry season constraint)
# Consistency is critical for preventing natural tidal variation from being
# classified as pond water.
DRY_SEASON_MONTHS = [1, 2, 3,11,12]

# ─── Cloud Thresholds ────────────────────────────────────────────────
CLOUD = {
    "landsat_max_cloud_pct":   30,
    "sentinel2_max_cloud_pct": 20,
    "s2_cloud_prob_max":       30,
}



# ─── Adaptive Thresholds (Per-Image Percentile-Based) ────────────────
# FIX BUG-09: Lower mndwi_p80_clamp minimum from 0.20→0.10.
# In 1988 mangrove-dominated scene, p80 MNDWI can be very negative.
# Forcing it to ≥0.20 caused false S4 detections over transitional land.
ADAPTIVE_THRESHOLDS = {
    "use_adaptive": True,
    "ndvi_percentiles": [30, 70],
    "mndwi_percentile": 80,
    "ndvi_p70_clamp":   (0.35, 0.55),
    "ndvi_p30_clamp":   (0.15, 0.30),
    "mndwi_p80_clamp":  (0.10, 0.50),   # FIXED: was (0.20, 0.50)
    "ndvi_p70_fallback":   0.44,
    "ndvi_p30_fallback":   0.25,
    "mndwi_p80_fallback":  0.25,
}

# ─── Connected-pixel thresholds ──────────────────────────────────────
# v9.1: Reduced max_cluster_pixels to prevent merging separate ponds
# Lower threshold keeps individual ponds separate in dense aquaculture areas
WATER_CLUSTER = {
    "min_pond_pixels":  8,
    "max_cluster_pixels": 100,  # REDUCED from 350 to prevent merging big ponds
    "min_pond_area_m2": 600,
    "max_component_area_m2": 250000,
    "split_large_component_area_m2": 45000,
}

# ─── Natural Water Body Rejection ────────────────────────────────────
# Rivers, tidal channels, and permanent natural water should NOT be
# classified as aquaculture ponds (S4/S5). These parameters gate
# the polygon extraction and per-pond classifier.
NATURAL_WATER_REJECTION = {
    "jrc_occurrence_min": 85,    # JRC > 85% → likely permanent natural water
    "jrc_seasonality_min": 10,   # > 10 months/year → permanent water body
    "compactness_max": 0.04,     # Very elongated = river/channel shape
    "elongation_min": 30.0,      # Very elongated = likely linear water feature
}

# ─── DIP-Based River Masking ─────────────────────────────────────────
# v10.1: Morphological Opening + Connected Component Analysis
# Literature: Allen & Pavelsky 2018 (GRWL), Yang et al. 2020,
#             Pekel et al. 2016 (JRC Global Surface Water)
#
# Principle: Rivers are LARGE CONNECTED water features.
#   Ponds are SMALL ISOLATED water features.
#   Step 1: JRC permanent water → binary mask
#   Step 2: Morphological OPENING (erosion→dilation) removes small features (ponds)
#           while preserving large continuous features (rivers)
#   Step 3: Connected component analysis → rivers form massive networks (1000s of px)
#           while surviving pond fragments are tiny (<50 px)
#   Step 4: Buffer the river skeleton to catch edges/tributaries
#   Result: Clean river mask with ZERO effect on aquaculture ponds
RIVER_MASK = {
    "jrc_permanent_occurrence_min": 70,    # JRC occurrence % for permanent water base
    "jrc_permanent_seasonality_min": 8,    # JRC months/year for permanent water base
    "morphological_open_radius_px": 3,     # LEGACY: kept for reference. Superseded by _m.
    # v12.1: Resolution-adaptive opening in PHYSICAL METERS
    # 90m radius → kills features <180m wide at ANY pixel resolution.
    # At 30m: 90m = 3px.  At 10m: 90m = 9px.  Same physical effect.
    "morphological_open_radius_m": 90,
    "min_river_connected_pixels": 900,     # v11.1: was 400 — GEE max is 1024, use 900 to isolate main channels
    "river_buffer_px": 4,                  # Buffer around river skeleton to catch edges
    "river_edge_buffer_px": 5,             # Extra buffer for S3-suppression near rivers
    # v11.0: Enhanced tributary detection
    "tributary_flood_fill_iterations": 10, # Extended from 7 — covers tributaries up to ~300m at 30m
    "tributary_jrc_occurrence_min": 30,    # JRC anchor for thin persistent tributaries
    "tributary_jrc_occurrence_max": 70,    # Upper bound (above = main river)
    "tributary_semi_thin_max_neighbors": 5, # Wider tributary sections (was 4)
    # v11.0: Pond Protection Mask — guarantees river masking NEVER touches ponds
    "pond_protection_min_neighbors": 4,    # Min water neighbors for pond interior pixel (4 = 2px wide ponds)
    "pond_protection_buffer_px": 2,        # Buffer around pond clusters to protect edges
    "pond_protection_min_pixels": 4,       # Min connected pixels for a pond cluster
    "pond_protection_max_pixels": 500,     # Max pixels (larger = probably not a pond)
    # v12.1: JRC-based exclusion from pond protection (prevents rivers hiding as ponds)
    # Pixels with JRC occurrence > this AND seasonality > this are excluded from
    # pond_protection. ONLY permanent rivers qualify — aquaponds are seasonal.
    "pond_protection_jrc_exclude_occ_min": 85,   # JRC occurrence % (rivers ≥90%, ponds <85%)
    "pond_protection_jrc_exclude_seas_min": 10,  # JRC months/year (rivers 12, ponds <10)
}

# ─── Allowed Stage Transitions ───────────────────────────────────────
# Operational mode: strict sequential, no skipping stages
ALLOWED_TRANSITIONS = {
    "S1": ["S2"],
    "S2": ["S3"],
    "S3": ["S4"],
    "S4": ["S5"],
    "S5": [],
}

# Historical mode: allow jump-transitions (epochs are 10+ years apart;
# ponds may have been built entirely between observation dates)
HISTORICAL_ALLOWED_TRANSITIONS = {
    "S1": ["S2", "S3", "S4", "S5"],
    "S2": ["S3", "S4", "S5"],
    "S3": ["S4", "S5"],
    "S4": ["S5"],
    "S5": [],
}

# ─── Persistence (FIX BUG-11) ─────────────────────────────────────────
# Historical mode: 1 consecutive image sufficient.
# Epochs are already multi-year windows (5–12 years apart).
# Requiring 2 consecutive images means 10–24 years of persistence,
# which is scientifically meaningless.
PERSISTENCE_REQUIRED_COUNT = {
    "historical":   1,   # FIXED: was 2 (meaningless over decade-scale epochs)
    "operational":  3,   # 3 consecutive passes (~18 days each) for operational
}

# ─── Multi-Evidence Validation ───────────────────────────────────────
VALIDATION = {
    "weights": {
        "mangrove":         0.25,
        "water":            0.25,
        "elevation":        0.15,
        "sar":              0.15,
        "multi_evidence":   0.20,
    },
    "confidence_threshold": 0.25,
    "min_polygon_area_ha": 0.1,
}

# ─── False Positive Rules ────────────────────────────────────────────
FALSE_POSITIVE = {
    "jrc_seasonal_reject_pct":  20,
    "ndvi_recovery_reject_years": 1,
    "max_elevation_m":          10,
    "min_area_ha":              0.1,
    "jrc_persistence": {
        "min_water_months_ratio": 0.6,
        "max_tidal_months_ratio": 0.3
    }
}

# ─── GEE Dataset IDs ─────────────────────────────────────────────────
GEE_DATASETS = {
    #Optical
    "landsat5_sr":    "LANDSAT/LT05/C02/T1_L2",
    "landsat7_sr":    "LANDSAT/LE07/C02/T1_L2",
    "hls_l30":        "NASA/HLS/HLSL30/v002",
    "hls_s30":        "NASA/HLS/HLSS30/v002",
    "sentinel2_sr":   "COPERNICUS/S2_SR_HARMONIZED",
    
    #SAR
    "sentinel1_grd":  "COPERNICUS/S1_GRD",
    
    #Water
    "jrc_water":      "JRC/GSW1_4/GlobalSurfaceWater",
    "jrc_monthly":    "JRC/GSW1_4/MonthlyHistory",

    #Elevation/Terrain
    "glo30":          "COPERNICUS/DEM/GLO30", #better over srtm
    
    #Tide
    # "tide_data":      "NOAA/WaterLevel/v1" ,  # Placeholder for tide data
    
    #Mangrove
    "mangrove_watch": "projects/earthengine-legacy/assets/projects/sat-io/open-datasets/GMW/extent/GMW_V3",
    
}

# ─── Band Mappings ───────────────────────────────────────────────────
BAND_MAP = {
    "landsat5": {
        "blue": "SR_B1", "green": "SR_B2", "red": "SR_B3",
        "nir": "SR_B4",  "swir1": "SR_B5", "swir2": "SR_B7",
        "qa": "QA_PIXEL",
    },
    "landsat7": {
        "blue": "SR_B1", "green": "SR_B2", "red": "SR_B3",
        "nir": "SR_B4",  "swir1": "SR_B5", "swir2": "SR_B7",
        "qa": "QA_PIXEL",
        "pan": "SR_B8",
    },
    "hls_l30": {
        "blue": "B2", "green": "B3", "red": "B4",
        "nir": "B5",  "swir1": "B6", "swir2": "B7",
        "qa": "Fmask"
    },
    "hls_s30": {
        "blue": "B2",  "green": "B3",  "red": "B4",
        "nir":  "B8A",  "swir1": "B11", "swir2": "B12",
        "qa": "Fmask",
    },
    "sentinel2_sr": {
        "blue": "B2", "green": "B3", "red": "B4",
        "nir": "B8", "swir1": "B11", "swir2": "B12",
        "qa": "QA60",
        "scl": "SCL",
    },
}

# ─── SAR Config ───────────────────────────────────────────────────────
SAR = {
    "instrument_mode": "IW",
    "polarization":    ["VV", "VH"],
    "speckle_filter":  "refined_lee",
    "speckle_window":  3,
    "water_threshold_db": -14.0, # Adaptive explicit water threshold (avoid -16 as Godavari mudflats have high backscatter mixing)
}

# ─── Feature Engineering ─────────────────────────────────────────────
FEATURES = {
    "vegetation": ["ndvi", "evi", "ndmi", "gndvi", "savi", "cmri", "mmri", "ndbi"],
    "water":      ["ndwi", "mndwi", "awei", "cwi", "ndti", "ndci", "turbidity_proxy"],
    "sar":        ["vv_mean", "vh_mean", "vv_vh_ratio", "vv_texture", "rvi", "vv_homogeneity"],
    "shape":      ["edge_density"],
    "temporal":   [
        "ndvi_trend_slope", "ndvi_cv", "ndvi_amplitude", "ndvi_iqr",
        "mndwi_amplitude", "mndwi_iqr", "water_persistence",
        "seasonal_water_entropy", "water_transition_frequency",
        "vv_temporal_mean", "vv_temporal_std", "vv_temporal_iqr",
        "vh_temporal_mean", "vh_vv_ratio_mean", "sar_water_persistence",
        "sar_water_entropy", "sar_seasonality"
    ],
    "history":    ["jrc_occurrence", "jrc_seasonality", "jrc_change"],
    "terrain":    ["low_elevation_mask", "slope", "twi_proxy", "hydro_connectivity", "tidal_exposure_proxy"],
    "unmixing":   ["water_fraction", "vegetation_fraction", "soil_fraction", "unmixing_rmse"],
    "ccdc":       [
        "ccdc_break", "ccdc_change_prob", "ccdc_ndvi_break_magnitude",
        "ccdc_mndwi_break_magnitude", "ccdc_pre_ndvi_slope",
        "ccdc_post_ndvi_slope", "ccdc_pre_mndwi_slope",
        "ccdc_post_mndwi_slope", "ccdc_recovery_direction",
        "ccdc_recent_break", "ccdc_break_recency_years"
    ],
}

# ─── Spectral Unmixing Endmembers ────────────────────────────────────
# Linear Spectral Unmixing (LSU) endmember spectra for sub-pixel
# water fraction estimation. Tuned for tropical coastal mangrove zones.
# Band order: [blue, green, red, nir, swir1, swir2] (surface reflectance 0-1)
# References: Bahuguna et al. 2008, Adams et al. 1986
SPECTRAL_UNMIXING = {
    "water_endmember":         [0.06, 0.08, 0.05, 0.02, 0.01, 0.01],
    "mangrove_endmember":      [0.03, 0.05, 0.04, 0.28, 0.12, 0.05],
    "bare_soil_endmember":     [0.10, 0.12, 0.16, 0.22, 0.28, 0.24],
    # v3.0: MESMA additional endmembers (Roberts et al. 1998)
    "shade_endmember":         [0.02, 0.02, 0.02, 0.01, 0.01, 0.01],
    "turbid_water_endmember":  [0.08, 0.10, 0.08, 0.05, 0.04, 0.03],
    "water_fraction_threshold": 0.30,
}

# ─── Extensibility Flags ─────────────────────────────────────────────
EXTENSIONS = {
    "use_ccdc":               True,
    "use_hmm":                True,
    "use_gnn":                False,
    "use_ml_classifier":      False,
    "use_tidal_normalization": True,
    "use_modis_fusion":       False,
    "use_soilgrids":          True,
    "use_dip_enhancement":    True,
    "use_temporal_in_pixel_stage": True,  # NEW: Use ndvi_trend/cv in pixel classifier
    "use_natural_water_rejection": True,  # NEW: Reject rivers/tidal channels from S4/S5
    "use_tile_processing":    True,
    "use_snic_segmentation":  True,
    "use_temporal_feature_cube": True,
    "use_hydrodynamic_proxies": True,
    "ml_model_path":          None,
}

TEMPORAL_FEATURES = {
    "use_full_year_temporal_context": True,
    "quarterly_summary": True,
    "water_threshold_mndwi": 0.0,
    "water_threshold_ndwi": 0.0,
    "entropy_epsilon": 1e-4,
    "ccdc_recent_break_years": 2.5,
}

MANGROVE_CONTEXT = {
    "historical_anchor_year": 1996,
    "context_buffer_px": 1,  # v9.1: REDUCED from 4 to 1 to minimize smoothing
}

HYDROLOGY = {
    "persistent_water_occurrence_min": 80,
    "persistent_water_seasonality_min": 8,
    "tidal_seasonality_min": 5,
    "connectivity_radius_m": 150,
    "tidal_exposure_penalty_threshold": 0.55,
    "hydro_connectivity_penalty_threshold": 0.45,
}

# v3.1: Disabled tiling — single GEE reduceRegions call with tileScale=8
# is 10x faster than 16 separate API roundtrips for AOIs < 200 km².
# Re-enable only for very large AOIs (> 0.5° × 0.5°).
TILE_PROCESSING = {
    "enabled": False,
    "max_tile_width_deg": 0.15,
    "max_tile_height_deg": 0.12,
    "coarse_max_tile_width_deg": 0.15,
    "coarse_max_tile_height_deg": 0.12,
    "tile_overlap_deg": 0.002,
    "coarse_tile_overlap_deg": 0.002,
    "max_tiles": 4,
    "coarse_max_tiles": 2,
}

OBJECT_SEGMENTATION = {
    "use_snic": True,
    "snic_seed_spacing_px": 3,
    "snic_compactness": 0.15,
    "snic_connectivity": 8,
    "snic_neighborhood_factor": 2,
    "segment_water_threshold": 0.45,
    "segment_min_area_m2": 450,
}

OBJECT_MATCHING = {
    "distance_threshold_m": 120.0,
    "spatial_bin_m": 180.0,
    "cluster_radius_m": 240.0,
    "max_area_ratio": 6.0,
    "distance_weight": 0.45,
    "area_weight": 0.20,
    "shape_weight": 0.15,
    "bbox_weight": 0.20,
}

HMM = {
    "enabled": True,
    "scene_enabled": True,
    "pond_enabled": True,
    "duration_min_run": {
        "1": 1,
        "2": 1,
        "3": 1,
        "4": 1,
        "5": 1,
    },
    "transition_probs_historical": {
        "1": {"1": 0.62, "2": 0.24, "3": 0.08, "4": 0.04, "5": 0.02},
        "2": {"1": 0.04, "2": 0.48, "3": 0.28, "4": 0.14, "5": 0.06},
        "3": {"1": 0.01, "2": 0.08, "3": 0.42, "4": 0.33, "5": 0.16},
        "4": {"1": 0.00, "2": 0.03, "3": 0.10, "4": 0.49, "5": 0.38},
        "5": {"1": 0.00, "2": 0.00, "3": 0.03, "4": 0.10, "5": 0.87},
    },
    "transition_probs_operational": {
        "1": {"1": 0.82, "2": 0.18},
        "2": {"2": 0.55, "3": 0.35, "1": 0.10},
        "3": {"3": 0.45, "4": 0.45, "2": 0.10},
        "4": {"4": 0.45, "5": 0.45, "3": 0.10},
        "5": {"5": 0.92, "4": 0.08},
    },
}

UNCERTAINTY = {
    "pond_min_probability": 0.55,
    "scene_min_probability": 0.50,
    "min_margin": 0.12,
    "low_confidence_threshold": 0.45,
    "scene_low_confidence_threshold": 0.40,
}

# ─── Web Export Settings ──────────────────────────────────────────────
WEB = {
    "thumbnail_width":   1024,
    "thumbnail_height":  1024,
    "map_center_lat":    16.65,
    "map_center_lon":    82.26,
    "map_zoom":          13,
}

# Runtime tuning: keep pixel classification at full target scale, but
# downshift expensive object/validation/export work that does not change
# the underlying stage raster.
PERFORMANCE = {
    "threshold_scale": 30,
    "min_object_scale": 20,
    "reduce_tile_scale": 16,
    "max_reduce_candidates": 5000,
    "max_reduce_candidates_per_tile": 1500,
    "max_total_reduce_candidates": 3000,
    "max_reduce_candidates_per_tile_coarse": 3000,
    "max_total_reduce_candidates_coarse": 3000,
    "max_reduce_candidates_coarse": 3000,
    "object_extraction_start_year": 2002,
    "use_pixel_stage_summary": True,
    "compute_scene_feature_summary": False,
    "export_core_features_only": False,
    "skip_expensive_validation": False,
    "skip_ground_truth_eval": False,
    "skip_gmw_comparison": False,
    "historical_stage_thumb_size": 768,
    "historical_rgb_thumb_size": 768,
    "historical_feature_thumb_size": 768,
    "modern_stage_export_scale": 15,
    "modern_feature_export_scale": 15,
}

EXPORT_RENDER = {
    "apply_dip_to_rgb": False,
    "apply_dip_to_stage": False,
    "apply_dip_to_features": False,
    "max_overlay_labels": 18,
    "label_collision_padding_px": 6,
    "label_min_confidence": 0.55,
    "detection_fill_alpha": 92,
    "ground_truth_fill_alpha": 104,
    "draw_polygon_outlines": False,  # v9.1: Disable outlines to prevent merged appearance
    "polygon_outline_width": 0,      # v9.1: Set to 0 to remove borders
}
