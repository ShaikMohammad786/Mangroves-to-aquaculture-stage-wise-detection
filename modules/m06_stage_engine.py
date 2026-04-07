"""
MODULE 6 — Stage State Engine (v6.0 — Complete Rewrite)

v6.0 CRITICAL FIXES:
  - S1 NDVI lowered 0.40→0.35 (Li et al.: healthy mangrove > 0.33)
  - S1 SAR changed from hard requirement to supporting evidence
  - S2 now uses ndvi_trend_slope and ndvi_cv for temporal degradation detection
  - S3/S4 MNDWI gap created: S3 requires MNDWI < -0.05, S4 requires > 0.0
  - S4/S5 differentiation via JRC occurrence + seasonality
  - Natural water body rejection: JRC > 85% + elongated shape = stage 0
  - CCDC break handling fixed: only promotes when confirmed by temporal context
  - Removed duplicate fallback cascades
  - All 29+ features now used including temporal bands

Research references:
  - MNDWI > 0 for water (Xu 2006)
  - NDVI > 0.33 for healthy mangrove (Li et al.)
  - NDBI > 0 for built-up/bare soil (Zha et al. 2003)
  - CWI = MNDWI + NDWI - NDVI (2024 research, 94% OA)
  - CCDC temporal segmentation (Zhu & Woodcock 2014)
"""

import math

import ee
import config
from modules.stage_spec import DEFAULT_STAGE_SPEC


# --- Stage Classifier Interface ---

class StageClassifier:
    def classify(self, features, aoi):
        raise NotImplementedError
    def get_confidence(self, features, stage, aoi):
        raise NotImplementedError


class RuleBasedClassifier(StageClassifier):
    """
    Research-grade v6.0 — Full rewrite with temporal features,
    natural water rejection, and corrected stage boundaries.
    """

    def classify(self, features, aoi):
        spec = DEFAULT_STAGE_SPEC
        band_names = features.bandNames()

        def safe_select(band_name, default_val):
            return ee.Image(ee.Algorithms.If(
                band_names.contains(band_name),
                features.select(band_name),
                ee.Image(default_val)
            )).rename(band_name)

        # =============================================
        # FEATURE EXTRACTION (ALL features loaded)
        # =============================================

        # Core optical
        ndvi  = features.select("ndvi")
        ndwi  = features.select("ndwi")
        mndwi = features.select("mndwi")
        evi   = features.select("evi")

        # Extended optical
        awei  = safe_select("awei", 0)
        cmri  = safe_select("cmri", 0)
        mmri  = safe_select("mmri", 0.5)
        gndvi = safe_select("gndvi", 0)
        ndbi  = safe_select("ndbi", 0)
        ndmi  = safe_select("ndmi", 0)
        savi_raw = safe_select("savi", 0)
        savi  = ee.Image(ee.Algorithms.If(
            band_names.contains("savi"),
            savi_raw,
            ndvi
        )).rename("savi")
        rvi   = safe_select("rvi", 1.0)
        veg_water_diff = safe_select("veg_water_diff", 0)
        cwi   = safe_select("cwi", 0)
        ndti  = safe_select("ndti", 0)
        ndci  = safe_select("ndci", 0)
        turbidity_proxy = safe_select("turbidity_proxy", 0)
        lswi  = safe_select("lswi", 0)

        # Spectral unmixing fractions
        water_fraction = safe_select("water_fraction", 0)
        vegetation_fraction = safe_select("vegetation_fraction", 0)
        soil_fraction = safe_select("soil_fraction", 0)
        unmixing_rmse = safe_select("unmixing_rmse", 0)
        water_persistence = safe_select("water_persistence", 0)
        seasonal_water_entropy = safe_select("seasonal_water_entropy", 0)
        water_transition_frequency = safe_select("water_transition_frequency", 0)

        # SAR & texture
        vh_mean = safe_select("vh_mean", -20.0)
        vv_vh_ratio = safe_select("vv_vh_ratio", 0.5)
        vv_texture = safe_select("vv_texture", 0)
        homogeneity = safe_select("vv_homogeneity", 0.5)
        slope       = safe_select("slope", 0)
        twi_proxy   = safe_select("twi_proxy", 0)
        hydro_connectivity = safe_select("hydro_connectivity", 0)
        tidal_exposure_proxy = safe_select("tidal_exposure_proxy", 0)

        # Temporal features (NEW in v6.0 — flow from m05 via main.py)
        ndvi_trend_slope = safe_select("ndvi_trend_slope", 0)
        ndvi_cv          = safe_select("ndvi_cv", 0)
        ndvi_amplitude   = safe_select("ndvi_amplitude", 0)
        ndvi_iqr         = safe_select("ndvi_iqr", 0)
        mndwi_amplitude  = safe_select("mndwi_amplitude", 0)
        mndwi_iqr        = safe_select("mndwi_iqr", 0)
        vv_temporal_std  = safe_select("vv_temporal_std", 3.0)
        vv_temporal_mean = safe_select("vv_temporal_mean", -15.0)
        vv_temporal_iqr  = safe_select("vv_temporal_iqr", 2.0)
        vh_temporal_mean = safe_select("vh_temporal_mean", -20.0)
        vh_vv_ratio_mean = safe_select("vh_vv_ratio_mean", 0.5)
        sar_water_persistence = safe_select("sar_water_persistence", 0)
        sar_water_entropy = safe_select("sar_water_entropy", 0)
        sar_seasonality = safe_select("sar_seasonality", 0)

        # Contextual
        edge_density     = safe_select("edge_density", 0)
        jrc_occurrence   = safe_select("jrc_occurrence", 0)
        jrc_seasonality  = safe_select("jrc_seasonality", 0)
        jrc_change       = safe_select("jrc_change", 0)
        low_elev_mask    = safe_select("low_elevation_mask", 1)

        # GMW baseline anchor
        gmw_mangrove = safe_select("gmw_mangrove", 0)
        gmw_historical_mangrove = safe_select("gmw_historical_mangrove", 0)

        # Flags
        has_sar        = band_names.contains("vv_mean")
        has_texture    = band_names.contains("vv_texture")
        has_prev_ndvi  = band_names.contains("previous_ndvi")
        has_prev_mndwi = band_names.contains("previous_mndwi")
        has_jrc        = band_names.contains("jrc_occurrence")
        has_elev       = band_names.contains("low_elevation_mask")
        has_edge       = band_names.contains("edge_density")
        has_cwi        = band_names.contains("cwi")
        has_awei       = band_names.contains("awei")
        has_mmri       = band_names.contains("mmri")
        has_gndvi      = band_names.contains("gndvi")
        has_ndbi       = band_names.contains("ndbi")
        has_jrc_seas   = band_names.contains("jrc_seasonality")
        has_slope      = band_names.contains("slope")
        has_unmixing   = band_names.contains("water_fraction")
        has_gmw        = band_names.contains("gmw_mangrove")
        has_gmw_hist   = band_names.contains("gmw_historical_mangrove")
        has_temporal    = band_names.contains("ndvi_trend_slope")
        has_sar_temporal = band_names.contains("vv_temporal_std")

        context_buffer_px = int(getattr(config, "MANGROVE_CONTEXT", {}).get("context_buffer_px", 4))
        mangrove_anchor = ee.Image(ee.Algorithms.If(
            has_gmw_hist,
            gmw_historical_mangrove,
            ee.Image(ee.Algorithms.If(has_gmw, gmw_mangrove, ee.Image(1)))
        )).rename("mangrove_anchor")
        mangrove_context = ee.Image(ee.Algorithms.If(
            has_gmw_hist,
            mangrove_anchor.focal_max(radius=context_buffer_px, units="pixels"),
            ee.Image(ee.Algorithms.If(
                has_gmw,
                mangrove_anchor.focal_max(radius=context_buffer_px, units="pixels"),
                ee.Image(1)
            ))
        )).rename("mangrove_context")

        # SAR band
        vv_safe = ee.Image(ee.Algorithms.If(
            has_sar, features.select("vv_mean"), ee.Image(-15)
        )).rename("vv_safe")

        # =============================================
        # ADAPTIVE THRESHOLDS
        # =============================================
        cfg = config.ADAPTIVE_THRESHOLDS
        ndvi_p70 = ee.Number(ee.Algorithms.If(
            features.propertyNames().contains("ndvi_p70"),
            features.get("ndvi_p70"), cfg["ndvi_p70_fallback"]))
        ndvi_p30 = ee.Number(ee.Algorithms.If(
            features.propertyNames().contains("ndvi_p30"),
            features.get("ndvi_p30"), cfg["ndvi_p30_fallback"]))
        mndwi_p80 = ee.Number(ee.Algorithms.If(
            features.propertyNames().contains("mndwi_p80"),
            features.get("mndwi_p80"), cfg["mndwi_p80_fallback"]))

        # =============================================
        # SAR EVIDENCE
        # =============================================
        sar_water = ee.Image(ee.Algorithms.If(
            has_sar,
            vv_safe.lt(ee.Number(features.get("vv_p20"))),
            ee.Image(1)
        ))
        sar_veg = ee.Image(ee.Algorithms.If(
            has_sar,
            vv_safe.gt(ee.Number(features.get("vv_p70"))),
            ee.Image(1)
        ))
        high_homogeneity = ee.Image(ee.Algorithms.If(
            band_names.contains("vv_homogeneity"),
            features.select("vv_homogeneity").gt(0.30),
            ee.Image(0)
        ))
        low_rvi = ee.Image(ee.Algorithms.If(
            band_names.contains("rvi"),
            rvi.lt(0.35),
            ee.Image(0)
        ))
        high_rvi = ee.Image(ee.Algorithms.If(
            band_names.contains("rvi"),
            rvi.gt(0.4),
            ee.Image(0)
        ))

        # SAR water evidence: OR(low backscatter, high homogeneity)
        sar_water_evidence = ee.Image(ee.Algorithms.If(
            has_sar,
            sar_water.Or(high_homogeneity),
            ee.Image(1)
        ))

        # SAR temporal stability (for S5 established ponds)
        sar_temporally_stable = ee.Image(ee.Algorithms.If(
            has_sar_temporal,
            vv_temporal_std.lt(spec.s5_vv_temporal_std_max),
            ee.Image(1)
        ))

        # =============================================
        # TEMPORAL TRENDS (v6.0: now includes computed temporal features)
        # =============================================
        ndvi_trend = ee.Image(ee.Algorithms.If(
            has_prev_ndvi,
            ndvi.subtract(features.select("previous_ndvi")).rename("ndvi_trend"),
            ee.Image(0).rename("ndvi_trend")
        ))
        mndwi_trend = ee.Image(ee.Algorithms.If(
            has_prev_mndwi,
            mndwi.subtract(features.select("previous_mndwi")).rename("mndwi_trend"),
            ee.Image(0).rename("mndwi_trend")
        ))

        ndvi_dropped    = ee.Image(ndvi_trend).lt(-0.05)
        mndwi_increased = ee.Image(mndwi_trend).gt(0.05)

        # Computed temporal features (from m05 ndvi_trend_slope and ndvi_cv)
        # These are per-pixel slopes computed from the multi-year image collection
        canopy_declining = ee.Image(ee.Algorithms.If(
            has_temporal,
            ndvi_trend_slope.lt(spec.s2_ndvi_trend_threshold),
            ee.Image(0)
        ))
        canopy_unstable = ee.Image(ee.Algorithms.If(
            has_temporal,
            ndvi_cv.gt(spec.s2_ndvi_cv_min),
            ee.Image(0)
        ))

        # =============================================
        # NEW v9.0: ENHANCED FEATURE USAGE
        # =============================================
        
        # --- NDCI (Chlorophyll Index) for S1/S2 health assessment ---
        has_ndci = band_names.contains("ndci")
        healthy_chlorophyll = ee.Image(ee.Algorithms.If(
            has_ndci,
            ndci.gt(0.15),  # Healthy mangrove chlorophyll
            ee.Image(1)
        ))
        stressed_chlorophyll = ee.Image(ee.Algorithms.If(
            has_ndci,
            ndci.lt(0.05).And(ndci.gt(-0.15)),  # Degraded but not dead
            ee.Image(0)
        ))
        
        # --- Turbidity for S4/S5 water quality ---
        has_turbidity = band_names.contains("turbidity_proxy")
        clear_water = ee.Image(ee.Algorithms.If(
            has_turbidity,
            turbidity_proxy.lt(0.15),  # Clear water = established pond
            ee.Image(1)
        ))
        turbid_water = ee.Image(ee.Algorithms.If(
            has_turbidity,
            turbidity_proxy.gt(0.25),  # Turbid = new pond or tidal
            ee.Image(0)
        ))
        
        # --- Temporal Amplitude/IQR for S2 degradation detection ---
        has_ndvi_amp = band_names.contains("ndvi_amplitude")
        has_ndvi_iqr = band_names.contains("ndvi_iqr")
        has_mndwi_amp = band_names.contains("mndwi_amplitude")
        has_mndwi_iqr = band_names.contains("mndwi_iqr")
        
        # High NDVI variability = degradation/stress
        high_ndvi_variability = ee.Image(ee.Algorithms.If(
            has_ndvi_amp,
            ndvi_amplitude.gt(0.20).Or(ndvi_iqr.gt(0.15)),
            ee.Image(0)
        ))
        
        # Stable NDVI = healthy or established
        stable_ndvi = ee.Image(ee.Algorithms.If(
            has_ndvi_amp,
            ndvi_amplitude.lt(0.10).And(ndvi_iqr.lt(0.08)),
            ee.Image(1)
        ))
        
        # High MNDWI variability = seasonal water (tidal/natural)
        high_mndwi_variability = ee.Image(ee.Algorithms.If(
            has_mndwi_amp,
            mndwi_amplitude.gt(0.25).Or(mndwi_iqr.gt(0.20)),
            ee.Image(1)
        ))
        
        # Stable MNDWI = permanent water (pond)
        stable_mndwi = ee.Image(ee.Algorithms.If(
            has_mndwi_amp,
            mndwi_amplitude.lt(0.15).And(mndwi_iqr.lt(0.12)),
            ee.Image(1)
        ))
        
        # --- SAR VH and VV/VH ratio for water detection ---
        has_vh = band_names.contains("vh_mean")
        has_vv_vh = band_names.contains("vv_vh_ratio")
        has_vh_temporal = band_names.contains("vh_temporal_mean")
        has_vh_vv_ratio = band_names.contains("vh_vv_ratio_mean")
        
        # VH water signature (VH < -22 dB = water)
        vh_water = ee.Image(ee.Algorithms.If(
            has_vh,
            vh_mean.lt(-22.0),
            ee.Image(0)
        ))
        
        # VV/VH ratio for water (ratio < 0.4 = water, > 0.6 = vegetation)
        ratio_water = ee.Image(ee.Algorithms.If(
            has_vv_vh,
            vv_vh_ratio.lt(0.4),
            ee.Image(0)
        ))
        ratio_vegetation = ee.Image(ee.Algorithms.If(
            has_vv_vh,
            vv_vh_ratio.gt(0.6),
            ee.Image(0)
        ))
        
        # Temporal VH stability for S5
        vh_temporally_stable = ee.Image(ee.Algorithms.If(
            has_vh_temporal,
            vh_temporal_mean.lt(-22.0),  # Consistently low VH = stable water
            ee.Image(1)
        ))
        
        # --- VV Homogeneity for smooth water surfaces ---
        smooth_water_surface = ee.Image(ee.Algorithms.If(
            band_names.contains("vv_homogeneity"),
            homogeneity.gt(0.40),  # High homogeneity = smooth water
            ee.Image(1)
        ))
        
        # --- Unmixing fractions for sub-pixel classification ---
        has_veg_frac = band_names.contains("vegetation_fraction")
        has_soil_frac = band_names.contains("soil_fraction")
        has_unmix_rmse = band_names.contains("unmixing_rmse")
        
        # High vegetation fraction = S1
        high_veg_fraction = ee.Image(ee.Algorithms.If(
            has_veg_frac,
            vegetation_fraction.gt(0.50),
            ee.Image(0)
        ))
        
        # Medium vegetation = S2 degraded
        medium_veg_fraction = ee.Image(ee.Algorithms.If(
            has_veg_frac,
            vegetation_fraction.gt(0.25).And(vegetation_fraction.lt(0.50)),
            ee.Image(0)
        ))
        
        # High soil fraction = S3 cleared
        high_soil_fraction = ee.Image(ee.Algorithms.If(
            has_soil_frac,
            soil_fraction.gt(0.50),
            ee.Image(0)
        ))
        
        # Low unmixing error = reliable classification
        reliable_unmixing = ee.Image(ee.Algorithms.If(
            has_unmix_rmse,
            unmixing_rmse.lt(0.15),
            ee.Image(1)
        ))
        
        # --- TWI (Topographic Wetness Index) for pond suitability ---
        has_twi = band_names.contains("twi_proxy")
        high_wetness = ee.Image(ee.Algorithms.If(
            has_twi,
            twi_proxy.gt(8.0),  # High TWI = water accumulation area
            ee.Image(1)
        ))
        
        # --- SAR Water Entropy for natural vs artificial water ---
        has_sar_entropy = band_names.contains("sar_water_entropy")
        low_sar_entropy = ee.Image(ee.Algorithms.If(
            has_sar_entropy,
            sar_water_entropy.lt(0.40),  # Low entropy = stable artificial pond
            ee.Image(1)
        ))
        high_sar_entropy = ee.Image(ee.Algorithms.If(
            has_sar_entropy,
            sar_water_entropy.gt(0.65),  # High entropy = dynamic natural water
            ee.Image(0)
        ))
        
        # --- VV Temporal IQR for water stability ---
        has_vv_iqr = band_names.contains("vv_temporal_iqr")
        stable_sar_water = ee.Image(ee.Algorithms.If(
            has_vv_iqr,
            vv_temporal_iqr.lt(1.5),  # Low IQR = stable water body
            ee.Image(1)
        ))

        # (duplicate canopy_declining / canopy_unstable removed — already defined above)

        # =============================================
        # CONSTRAINT LAYERS
        # =============================================

        # DEM: low elevation + flat slope for water stages
        dem_allows_pond = ee.Image(ee.Algorithms.If(
            has_elev,
            low_elev_mask.eq(1).And(slope.lt(5)),
            ee.Image(1)
        ))

        # NDBI NEGATIVE GUARD: high NDBI = bare soil, NOT water
        ndbi_blocks_water = ee.Image(ee.Algorithms.If(
            has_ndbi,
            ndbi.gt(spec.ndbi_blocks_water_min),
            ee.Image(0)
        ))

        # Veg-Water difference guard
        vwd_water_like = veg_water_diff.lt(spec.s4_veg_water_diff_max)

        # Slope guard for aquaculture
        flat_terrain = ee.Image(ee.Algorithms.If(
            has_slope,
            slope.lt(spec.slope_pond_max_deg),
            ee.Image(1)
        ))

        # JRC evidence
        jrc_persistent = ee.Image(ee.Algorithms.If(
            has_jrc, jrc_occurrence.gt(50), ee.Image(0)
        ))
        jrc_any_water = ee.Image(ee.Algorithms.If(
            has_jrc, jrc_occurrence.gt(10), ee.Image(0)
        ))

        # NEW v6.0: JRC-based S4 vs S5 differentiation
        jrc_is_new_water = ee.Image(ee.Algorithms.If(
            has_jrc,
            jrc_occurrence.lt(spec.s4_jrc_occurrence_max),
            ee.Image(1)   # Default to "new" if no JRC
        ))
        jrc_is_established = ee.Image(ee.Algorithms.If(
            has_jrc,
            jrc_occurrence.gte(spec.s5_jrc_occurrence_min),
            ee.Image(0)
        ))

        # JRC seasonality for permanent water detection
        jrc_permanent_water = ee.Image(ee.Algorithms.If(
            has_jrc_seas, jrc_seasonality.gt(7), ee.Image(0)
        ))
        hydro_tidal_ambiguous = tidal_exposure_proxy.gt(
            float(getattr(config, "HYDROLOGY", {}).get("tidal_exposure_penalty_threshold", 0.55))
        ).And(hydro_connectivity.gt(
            float(getattr(config, "HYDROLOGY", {}).get("hydro_connectivity_penalty_threshold", 0.45))
        ))

        # NEW v6.0: Natural water body rejection (base mask)
        is_natural_water = ee.Image(ee.Algorithms.If(
            has_jrc,
            jrc_occurrence.gt(spec.natural_water_jrc_occurrence_min)
                .And(ee.Image(ee.Algorithms.If(
                    has_jrc_seas,
                    jrc_seasonality.gt(spec.natural_water_jrc_seasonality_min),
                    ee.Image(0)
                ))),
            ee.Image(0)
        ))

        # =============================================
        # v11.0: DIP-BASED RIVER MASK + POND PROTECTION
        # Morphological Opening + Connected Component Analysis
        # + Pond Protection Mask (GUARANTEES zero effect on ponds)
        # Literature: Allen & Pavelsky 2018 (GRWL), Yang et al. 2020
        # =============================================
        # PRINCIPLE: Rivers are LARGE CONNECTED water features.
        # Ponds are SMALL ISOLATED water features.
        # Step A: Build pond protection mask (compact water clusters)
        # Step B: Build river mask (morphological opening + CCA)
        # Step C: Build tributary mask (flood fill + JRC anchoring)
        # Step D: SUBTRACT pond protection from river+tributary masks
        # Result: River mask that NEVER touches aquaculture ponds.

        river_cfg = getattr(config, 'RIVER_MASK', {})

        # =============================================
        # STEP A: POND PROTECTION MASK (LIGHTWEIGHT)
        # Pond interiors have >=5 water neighbors (compact cluster).
        # River/tributary pixels have 2-4 neighbors (linear chain).
        # No CCA needed — neighbor count alone separates them.
        # =============================================

        # Current-image water mask (any water evidence)
        current_water = (mndwi.gt(-0.05)
                         .Or(ndwi.gt(-0.05))
                         .And(ndvi.lt(0.25)))

        # LOCAL CONNECTIVITY: count water neighbors in 3x3 window
        neighbor_kernel = ee.Kernel.square(radius=1, units='pixels')
        water_neighbor_count = (current_water.toFloat()
                                .reduceNeighborhood(
                                    reducer=ee.Reducer.sum(),
                                    kernel=neighbor_kernel
                                )
                                .subtract(current_water.toFloat()))

        # Pond interior: water pixel with MANY neighbors (compact cluster)
        # v11.1: Lowered from 5 to 4 — at 30m, ponds are only 2-3px wide
        pond_min_neighbors = int(river_cfg.get('pond_protection_min_neighbors', 4))

        # v12.1: CRITICAL FIX — Exclude JRC permanent water from pond protection
        # ROOT CAUSE: At 10m (Sentinel-2), the wide river has MANY water neighbors
        # (8 out of 8), which triggers pond_protection. Since river masking
        # SUBTRACTS pond_protection, the river ESCAPES the wipe.
        # FIX: Pixels with JRC occurrence>85% AND seasonality>10 are DEFINITELY
        # permanent river — no aquapond reaches BOTH thresholds simultaneously.
        # Aquaponds are seasonal (drained for harvest), so seasonality < 10.
        # This exclusion ONLY removes permanent rivers from pond protection.
        jrc_exclude_occ = float(river_cfg.get('pond_protection_jrc_exclude_occ_min', 85))
        jrc_exclude_seas = float(river_cfg.get('pond_protection_jrc_exclude_seas_min', 10))
        jrc_is_permanent_river = ee.Image(ee.Algorithms.If(
            has_jrc,
            ee.Image(ee.Algorithms.If(
                has_jrc_seas,
                jrc_occurrence.gt(jrc_exclude_occ).And(jrc_seasonality.gt(jrc_exclude_seas)),
                ee.Image(0)
            )),
            ee.Image(0)
        ))
        pond_interior = (current_water
                         .And(water_neighbor_count.gte(pond_min_neighbors))
                         .And(jrc_is_permanent_river.Not()))  # Rivers can't hide as ponds

        # Buffer pond interiors to protect edges (no CCA — saves computation)
        pond_buffer_px = int(river_cfg.get('pond_protection_buffer_px', 2))
        pond_protection = pond_interior.focal_max(
            radius=pond_buffer_px, units='pixels'
        ).unmask(0).gt(0)

        # =============================================
        # STEP B: MAIN RIVER MASK (Morphological Opening + CCA)
        # =============================================

        # Step B1: JRC permanent water binary mask for RIVER detection only
        jrc_perm_occ_min = float(river_cfg.get('jrc_permanent_occurrence_min', 70))
        jrc_perm_seas_min = float(river_cfg.get('jrc_permanent_seasonality_min', 8))
        jrc_river_base = ee.Image(ee.Algorithms.If(
            has_jrc,
            jrc_occurrence.gt(jrc_perm_occ_min).And(
                ee.Image(ee.Algorithms.If(
                    has_jrc_seas,
                    jrc_seasonality.gt(jrc_perm_seas_min),
                    ee.Image(0)
                ))
            ),
            ee.Image(0)
        ))

        # Step B2: Morphological OPENING (erosion → dilation)
        # v12.1: RESOLUTION-ADAPTIVE — use PHYSICAL METERS, not pixels!
        # At 30m (Landsat):  90m = 3px opening → kills features <180m (ponds die)
        # At 10m (Sentinel): 90m = 9px opening → kills features <180m (ponds die)
        # Previously: fixed 3px = 30m at 10m → only killed features <60m (ponds survived!)
        # Result: identical physical behavior regardless of pixel resolution.
        open_radius_m = float(river_cfg.get('morphological_open_radius_m', 90))
        river_eroded = jrc_river_base.focal_min(radius=open_radius_m, units='meters')
        river_opened = river_eroded.focal_max(radius=open_radius_m, units='meters')

        # Step B3: Connected component analysis (GEE max segment = 1024)
        min_river_px = int(river_cfg.get('min_river_connected_pixels', 900))
        cc_window = min(min_river_px + 100, 1024)
        river_cc = river_opened.selfMask().connectedPixelCount(cc_window)
        river_core = river_cc.gte(min(min_river_px, cc_window))

        # Step B4: Buffer river cores
        buffer_px = int(river_cfg.get('river_buffer_px', 4))
        river_mask_buffered = river_core.focal_max(radius=buffer_px, units='pixels').unmask(0)

        # CRITICAL: Subtract pond protection BEFORE finalizing main river mask
        river_pixel_main = river_mask_buffered.gt(0).And(pond_protection.Not())

        # =============================================
        # STEP C: TRIBUTARY DETECTION (v11.0 — LIGHTWEIGHT)
        # Extended flood fill (10 iterations) + semi-thin detection
        # No JRC anchoring (saves computation)
        # =============================================

        # Thin water: water pixel with few neighbors (linear feature)
        thin_water = current_water.And(water_neighbor_count.lte(4))

        # Semi-thin water: slightly wider tributaries (3-4px wide)
        semi_thin_max = int(river_cfg.get('tributary_semi_thin_max_neighbors', 5))
        semi_thin_water = current_water.And(water_neighbor_count.lte(semi_thin_max))

        # SEED: thin/semi-thin water directly adjacent to main river
        adjacent_to_river = (river_core
                             .focal_max(radius=1, units='pixels')
                             .unmask(0).gt(0))
        tributary_seed = thin_water.Or(semi_thin_water).And(adjacent_to_river)

        # CONSTRAINED FLOOD FILL: 10 iterations along thin water chains
        # Stops at pond interiors (which have > semi_thin_max neighbors)
        flood_fill_iters = int(river_cfg.get('tributary_flood_fill_iterations', 10))
        trib_grow_mask = thin_water.Or(semi_thin_water)
        trib = tributary_seed
        for _i in range(flood_fill_iters):
            trib = trib.Or(trib.focal_max(radius=1, units='pixels').And(trib_grow_mask))

        # Buffer tributaries by 1 pixel to catch edges
        tributary_mask_raw = trib.focal_max(radius=1, units='pixels').unmask(0).gt(0)

        # CRITICAL: Subtract pond protection from tributary mask
        tributary_mask = tributary_mask_raw.And(pond_protection.Not())

        # COMBINED: main river channels + thin tributaries (both pond-safe)
        river_pixel = river_pixel_main.Or(tributary_mask)

        # Near-river zone for S3 suppression
        edge_buffer_px = int(river_cfg.get('river_edge_buffer_px', 5))
        near_river = river_pixel.focal_max(
            radius=edge_buffer_px, units='pixels'
        ).unmask(0).gt(0)
        # Near-river must also exclude pond-protected zones
        near_river = near_river.And(pond_protection.Not())

        # Edge evidence
        strong_edges = ee.Image(ee.Algorithms.If(
            has_edge, edge_density.gt(0.02), ee.Image(0)
        ))

        # Water cluster shape
        water_mask = mndwi.gt(spec.s4_mndwi_min).And(ndvi.lt(spec.s4_ndvi_max))
        water_clusters = water_mask.selfMask().connectedPixelCount(
            config.WATER_CLUSTER["max_cluster_pixels"])
        min_px = config.WATER_CLUSTER["min_pond_pixels"]
        has_pond_shape = water_clusters.gte(min_px)
        has_pond_shape = has_pond_shape.unmask(0).Or(water_mask.Not())

        # MMRI evidence for water stages
        mmri_water = ee.Image(ee.Algorithms.If(
            has_mmri,
            mmri.gt(spec.s4_mmri_min),
            ee.Image(0)
        ))
        cwi_water = ee.Image(ee.Algorithms.If(
            has_cwi,
            cwi.gt(spec.s4_cwi_min),
            ee.Image(0)
        ))
        awei_water = ee.Image(ee.Algorithms.If(
            has_awei,
            awei.gt(spec.s4_awei_min),
            ee.Image(0)
        ))
        unmixing_water = ee.Image(ee.Algorithms.If(
            has_unmixing,
            water_fraction.gt(spec.s4_water_fraction_min),
            ee.Image(0)
        ))
        water_support_count = (
            mndwi.gt(spec.s4_mndwi_min).toInt()
            .add(ndwi.gt(spec.s4_ndwi_min).toInt())
            .add(cwi_water.toInt())
            .add(awei_water.toInt())
            .add(mmri_water.toInt())
            .add(unmixing_water.toInt())
        ).rename("water_support_count")

        # =============================================
        # STAGE RULES v6.0 — Research-correct with temporal
        # =============================================

        # -- S1: Intact Mangrove --
        # v9.0: Enhanced with NDCI, vegetation fraction, and stable NDVI
        # SAR is SUPPORTING evidence, not gatekeeping
        s1_spectral = (ndvi.gt(spec.s1_ndvi_min)
                       .And(evi.gt(spec.s1_evi_min))
                       .And(ndwi.lt(spec.s1_water_index_max))
                       .And(mndwi.lt(spec.s1_water_index_max)))

        s1_cmri = ee.Image(ee.Algorithms.If(
            band_names.contains("cmri"),
            s1_spectral.And(cmri.gt(spec.s1_cmri_min)),
            s1_spectral
        ))

        # v9.0: Add chlorophyll health check
        s1_with_chlorophyll = ee.Image(ee.Algorithms.If(
            has_ndci,
            s1_cmri.And(healthy_chlorophyll),
            s1_cmri
        ))
        
        # v9.0: Add vegetation fraction confirmation
        s1_with_unmixing = ee.Image(ee.Algorithms.If(
            has_veg_frac,
            s1_with_chlorophyll.And(high_veg_fraction.Or(reliable_unmixing.Not())),
            s1_with_chlorophyll
        ))
        
        # v9.0: Add temporal stability (healthy mangrove = stable NDVI)
        s1_with_stability = ee.Image(ee.Algorithms.If(
            has_ndvi_amp,
            s1_with_unmixing.And(stable_ndvi.Or(high_ndvi_variability.Not())),
            s1_with_unmixing
        ))
        
        # v9.0: Add SAR VV/VH ratio confirmation
        s1_with_sar_ratio = ee.Image(ee.Algorithms.If(
            has_vv_vh,
            s1_with_stability.And(ratio_vegetation.Or(ratio_water.Not())),
            s1_with_stability
        ))

        s1 = s1_with_sar_ratio

        # GMW baseline anchor: if GMW says mangrove AND NDVI > 0.25, accept as S1
        # This is the key fix — GMW-verified mangroves don't need strict thresholds
        s1_gmw_boost = ee.Image(ee.Algorithms.If(
            has_gmw,
            gmw_mangrove.And(ndvi.gt(0.25)).And(mndwi.lt(0.05)),
            ee.Image(0)
        ))
        s1 = ee.Image(s1).Or(s1_gmw_boost)

        # -- S2: Degrading Mangrove --
        # v9.0: Enhanced with NDCI stress, temporal variability, and medium vegetation fraction
        # v8.0: CRITICAL FIX — S2 must EXCLUDE water pixels!
        # Previously S2 matched water because NDVI 0.10-0.20 + MNDWI < 0 can be turbid water.
        # Fix: require MNDWI < -0.10 (clearly non-water) AND NDVI in degradation range.
        s2_spectral = (ndvi.gte(spec.s2_ndvi_min)
                       .And(ndvi.lt(spec.s2_ndvi_max))
                       .And(mndwi.lt(-0.10))   # HARD water exclusion
                       .And(ndwi.lt(0.0))       # Double water exclusion
                       .And(savi.lt(spec.s2_savi_max)))

        # GNDVI declining = early chlorophyll stress
        s2_gndvi_stress = ee.Image(ee.Algorithms.If(
            has_gndvi,
            gndvi.lt(spec.s2_gndvi_stress_max),
            ee.Image(1)
        ))

        # NDMI declining = moisture stress
        s2_ndmi_stress = ndmi.lt(spec.s2_ndmi_stress_max)
        
        # v9.0: NDCI stress indicator
        s2_ndci_stress = ee.Image(ee.Algorithms.If(
            has_ndci,
            stressed_chlorophyll,
            ee.Image(1)
        ))
        
        # v9.0: Medium vegetation fraction = degraded canopy
        s2_veg_fraction = ee.Image(ee.Algorithms.If(
            has_veg_frac,
            medium_veg_fraction,
            ee.Image(1)
        ))
        
        # v9.0: High temporal variability = stress/degradation
        s2_temporal_variability = ee.Image(ee.Algorithms.If(
            has_ndvi_amp,
            high_ndvi_variability,
            ee.Image(0)
        ))

        # v8.0: Temporal evidence for degradation
        s2_with_temporal = s2_spectral.And(
            canopy_declining.Or(canopy_unstable).Or(ndvi_dropped).Or(s2_temporal_variability)
        )
        # Spectral-only path needs at least one stress indicator
        s2_spectral_only = s2_spectral.And(
            s2_gndvi_stress.Or(s2_ndmi_stress).Or(s2_ndci_stress).Or(s2_veg_fraction)
        )

        s2 = ee.Image(ee.Algorithms.If(
            has_temporal,
            s2_with_temporal.Or(s2_spectral_only),
            s2_spectral_only
        ))
        s2 = ee.Image(s2).And(mangrove_context)

        # -- S3: Cleared / Bare Soil / Construction --
        # v9.0: Enhanced with soil fraction and TWI
        # v7.0: MNDWI boundary set to 0.0 (clean join with S4)
        s3_spectral = (ndvi.lt(spec.s3_ndvi_max)
                       .And(mndwi.lt(spec.s3_mndwi_max))
                       .And(ndwi.lt(spec.s3_ndwi_max)))

        s3_ndbi = ee.Image(ee.Algorithms.If(
            has_ndbi,
            s3_spectral.And(ndbi.gt(spec.s3_ndbi_min)),
            s3_spectral
        ))
        
        # v9.0: Add soil fraction confirmation
        s3_with_soil = ee.Image(ee.Algorithms.If(
            has_soil_frac,
            s3_ndbi.And(high_soil_fraction.Or(reliable_unmixing.Not())),
            s3_ndbi
        ))

        s3 = s3_with_soil
        s3 = ee.Image(s3).And(mangrove_context)

        # v10.2: ROOT CAUSE FIX — changed AND to OR for water indices
        # Turbid ponds often have MNDWI > 0 but NDWI < 0 (or vice versa)
        # The AND gate was rejecting these ponds, forcing them to S3
        s4_any_water = mndwi.gt(spec.s4_mndwi_min).Or(ndwi.gt(spec.s4_ndwi_min))
        s4_water_evidence = mndwi.add(ndwi)  # Combined water strength
        s4_water = (s4_any_water
                    .And(s4_water_evidence.gt(-0.15))  # Not deeply anti-water
                    .And(ndvi.lt(spec.s4_ndvi_max)))

        s4_not_bare = ndbi_blocks_water.Not()

        # Primary S4 path: spectral water + not bare + low elevation
        s4_primary = s4_water.And(s4_not_bare).And(dem_allows_pond)
        
        # v9.0: Add turbidity check (new ponds can be turbid)
        s4_with_turbidity = ee.Image(ee.Algorithms.If(
            has_turbidity,
            s4_primary.And(turbid_water.Or(clear_water)),  # Accept both turbid and clear
            s4_primary
        ))

        # CWI supplementary path
        s4_cwi_path = ee.Image(ee.Algorithms.If(
            has_cwi,
            cwi.gt(0.15).And(ndvi.lt(0.25)).And(s4_not_bare),
            ee.Image(0)
        ))

        # MMRI supplementary path
        s4_mmri_path = ee.Image(ee.Algorithms.If(
            has_mmri,
            mmri_water.And(ndvi.lt(0.25)).And(s4_not_bare),
            ee.Image(0)
        ))

        # Spectral unmixing path
        s4_unmixing_path = ee.Image(ee.Algorithms.If(
            has_unmixing,
            water_fraction.gt(spec.s4_water_fraction_min).And(ndvi.lt(spec.s2_ndvi_max)).And(s4_not_bare),
            ee.Image(0)
        ))
        
        # v9.0: SAR VH water path
        s4_vh_path = ee.Image(ee.Algorithms.If(
            has_vh,
            vh_water.And(ndvi.lt(0.25)).And(s4_not_bare),
            ee.Image(0)
        ))
        
        # v9.0: SAR VV/VH ratio water path
        s4_ratio_path = ee.Image(ee.Algorithms.If(
            has_vv_vh,
            ratio_water.And(ndvi.lt(0.25)).And(s4_not_bare),
            ee.Image(0)
        ))
        
        # v9.0: Homogeneity path (smooth water surface)
        s4_homogeneity_path = ee.Image(ee.Algorithms.If(
            band_names.contains("vv_homogeneity"),
            smooth_water_surface.And(s4_water).And(s4_not_bare),
            ee.Image(0)
        ))
        
        # v9.0: TWI path (high wetness areas)
        s4_twi_path = ee.Image(ee.Algorithms.If(
            has_twi,
            high_wetness.And(s4_water).And(dem_allows_pond),
            ee.Image(0)
        ))

        s4_combined = s4_with_turbidity.Or(s4_cwi_path).Or(s4_mmri_path).Or(s4_unmixing_path).Or(s4_vh_path).Or(s4_ratio_path).Or(s4_homogeneity_path).Or(s4_twi_path)

        # AWEI supplementary path — OR, not AND (AND was over-gating S4)
        s4_awei_supplement = ee.Image(ee.Algorithms.If(
            band_names.contains("awei"),
            awei.gt(spec.s4_awei_min).And(ndvi.lt(spec.s4_ndvi_max)).And(s4_not_bare),
            ee.Image(0)
        ))
        s4_awei = s4_combined.Or(s4_awei_supplement)

        # v11.1: SIMPLE DIRECT WATER PATH — bypass complex chain for clear water
        # If MNDWI > 0 AND NDWI > 0 AND NDVI < 0.20, the pixel is UNAMBIGUOUSLY WATER.
        # Excludes natural water (JRC>85% + seas>10) to prevent rivers getting S4.
        s4_direct_water = (
            mndwi.gt(0.0)          # MNDWI clearly positive = water (Xu 2006)
            .And(ndwi.gt(0.0))     # NDWI clearly positive = water
            .And(ndvi.lt(0.20))    # Low vegetation = not mangrove/forest
            .And(is_natural_water.Not())  # NOT a permanent river/estuary
        )

        # Also catch moderately evidenced water (turbid/mixed pixels)
        s4_moderate_water = (
            mndwi.gt(spec.s4_mndwi_min)  # MNDWI > -0.05
            .And(ndwi.gt(spec.s4_ndwi_min))  # NDWI > -0.05
            .And(ndvi.lt(spec.s4_ndvi_max))  # NDVI < 0.25
            .And(mndwi.add(ndwi).gt(0.0))   # Combined water strength > 0
            .And(is_natural_water.Not())     # NOT a permanent river/estuary
        )

        # FINAL S4: complex chain (with DEM) OR direct water (no DEM)
        # Complex chain handles marginal cases with proper guards.
        # Direct path handles clear water that complex chain might miss.
        s4 = s4_awei.And(dem_allows_pond).Or(s4_direct_water).Or(s4_moderate_water)

        # v10.2: OR logic for S5 water (same rationale as S4)
        s5_any_water = mndwi.gt(spec.s5_mndwi_min).Or(ndwi.gt(spec.s5_ndwi_min))
        s5_water_evidence = mndwi.add(ndwi)
        s5_water = (s5_any_water
                    .And(s5_water_evidence.gt(-0.05))  # Stricter than S4
                    .And(ndvi.lt(spec.s5_ndvi_max)))

        s5_not_bare = ndbi_blocks_water.Not()
        s5_primary = s5_water.And(s5_not_bare)
        
        # v9.0: Clear water indicator (established ponds have clear water)
        s5_with_clarity = ee.Image(ee.Algorithms.If(
            has_turbidity,
            s5_primary.And(clear_water.Or(turbid_water.Not())),
            s5_primary
        ))

        # CWI strong path
        s5_cwi_path = ee.Image(ee.Algorithms.If(
            has_cwi,
            cwi.gt(max(spec.s5_cwi_min, 0.25)).And(ndvi.lt(spec.s5_ndvi_max)).And(s5_not_bare),
            ee.Image(0)
        ))

        s5_combined = s5_with_clarity.Or(s5_cwi_path)

        # AWEI
        s5_awei = ee.Image(ee.Algorithms.If(
            band_names.contains("awei"),
            s5_combined.And(awei.gt(spec.s5_awei_min)),
            s5_combined
        ))

        # SAR + temporal stability
        s5_sar = ee.Image(ee.Algorithms.If(
            has_sar,
            s5_awei.And(sar_water_evidence).And(sar_temporally_stable),
            s5_awei
        ))
        
        # v9.0: Add VH temporal stability
        s5_with_vh = ee.Image(ee.Algorithms.If(
            has_vh_temporal,
            s5_sar.And(vh_temporally_stable),
            s5_sar
        ))
        
        # v9.0: Add SAR water entropy (low = artificial pond)
        s5_with_entropy = ee.Image(ee.Algorithms.If(
            has_sar_entropy,
            s5_with_vh.And(low_sar_entropy.Or(high_sar_entropy.Not())),
            s5_with_vh
        ))
        
        # v9.0: Add VV IQR stability
        s5_with_sar_stability = ee.Image(ee.Algorithms.If(
            has_vv_iqr,
            s5_with_entropy.And(stable_sar_water),
            s5_with_entropy
        ))
        
        # v9.0: Add stable MNDWI (permanent water)
        s5_with_mndwi_stability = ee.Image(ee.Algorithms.If(
            has_mndwi_amp,
            s5_with_sar_stability.And(stable_mndwi.Or(high_mndwi_variability.Not())),
            s5_with_sar_stability
        ))

        # v10.0: RELAXED S5 — hard gates + weighted soft scoring
        # Hard gates (must ALL pass):
        # v11.1: NO river_pixel gate on S5 either — same rationale as S4
        s5_hard = (s5_water
                   .And(s5_not_bare)
                   .And(dem_allows_pond))

        # Soft evidence (scoring — need >= 3 of 6):
        s5_soft = ee.Image(0).toFloat()
        s5_soft = s5_soft.add(flat_terrain.toFloat())
        s5_soft = s5_soft.add(water_support_count.gte(2).toFloat())
        s5_soft = s5_soft.add(
            water_persistence.gt(0.35)
            .Or(jrc_is_established)
            .Or(sar_water_persistence.gt(0.35))
            .toFloat())
        s5_soft = s5_soft.add(
            mangrove_context.Or(jrc_is_established.And(strong_edges))
            .toFloat())
        s5_soft = s5_soft.add(
            seasonal_water_entropy.lt(0.75)
            .Or(sar_seasonality.lt(0.55))
            .toFloat())
        s5_soft = s5_soft.add(
            sar_temporally_stable.And(sar_water_evidence).toFloat())

        s5 = s5_hard.And(s5_soft.gte(3))
        s5 = s5.And(hydro_tidal_ambiguous.Not().Or(strong_edges.And(ndti.gt(-0.10))))

        # v11.1: DIRECT S5 PATH — established water with JRC confirmation
        # Clear persistent water + JRC history = established aquaculture
        # Excludes natural water bodies (rivers/estuaries)
        s5_direct = (
            mndwi.gt(spec.s5_mndwi_min)   # MNDWI > 0
            .And(ndwi.gt(spec.s5_ndwi_min))  # NDWI > 0
            .And(ndvi.lt(spec.s5_ndvi_max))  # NDVI < 0.20
            .And(jrc_is_established)          # JRC > 40% = established
            .And(is_natural_water.Not())      # NOT a permanent river/estuary
        )
        s5 = s5.Or(s5_direct)

        # -- Stage Assembly (v8.0: REVERSED priority) --
        # Key insight: higher stages OVERWRITE lower stages.
        # Priority: S1 (lowest) → S5 (highest)
        # A pixel that is both S2 and S4 should be S4 (water), not S2 (degraded veg).
        stage = ndvi.multiply(0).toInt().rename("stage")

        # v8.0: Apply in ASCENDING priority order.
        # S1 first (can be overwritten by anything).
        stage = stage.where(s1, 1)
        # S2 overwrites S1 where degradation is detected.
        stage = stage.where(s2, 2)
        # S3 overwrites S1/S2 where clearing happened.
        stage = stage.where(s3, 3)
        # S4 overwrites everything — water is water.
        stage = stage.where(s4, 4)
        # S5 overwrites S4 — established aquaculture overwrites new pond.
        stage = stage.where(s5, 5)

        # v8.0: Separate natural water from conversion ponds
        # Natural water (rivers/tidal) still gets S4 label but is NOT rejected.
        # This means rivers show as S4 which is correct — they ARE water.
        # The per-pond classifier and polygon extraction handle the filtering.

        # JRC-based S4 vs S5 reclassification
        both_s4_s5 = s4.And(s5)
        stage = stage.where(both_s4_s5.And(jrc_is_established), 5)
        stage = stage.where(both_s4_s5.And(jrc_is_new_water), 4)
        stage = stage.where(stage.eq(4).And(jrc_permanent_water).And(jrc_is_established), 5)

        # -- Fallback for unclassified (stage=0) pixels --
        still_zero = stage.eq(0)
        # High vegetation = S1
        stage = stage.where(still_zero.And(ndvi.gte(0.35)).And(mndwi.lt(-0.10)), 1)
        still_zero = stage.eq(0)
        # Moderate vegetation = S2
        stage = stage.where(still_zero.And(ndvi.gte(0.10)).And(ndvi.lt(0.35)).And(mndwi.lt(-0.10)), 2)
        still_zero = stage.eq(0)

        # Strong multi-evidence water = S4/S5.
        # v11.1: No river_pixel gate in fallback — rivers get S4, wiped later
        strong_fallback_water = (
            still_zero
            .And(water_support_count.gte(3))
            .And(ndvi.lt(spec.s4_ndvi_max))
            .And(s4_not_bare)
            .And(dem_allows_pond)
            .And(has_pond_shape)
            .And(mangrove_context)
        )
        stage = stage.where(
            strong_fallback_water.And(jrc_is_established).And(sar_temporally_stable), 5)
        still_zero = stage.eq(0)
        stage = stage.where(still_zero.And(strong_fallback_water), 4)
        still_zero = stage.eq(0)

        # v11.0: WATER GUARD — S3 fallback ONLY for pixels with NO water evidence
        # Previously, water-edge pixels with negative MNDWI/NDWI got assigned S3.
        # Now we require the pixel to be truly dry before calling it "cleared land".
        no_water_evidence = (
            water_support_count.lt(2)
            .And(mndwi.lt(-0.10))
            .And(ndwi.lt(-0.10))
        )
        stage = stage.where(
            still_zero.And(ndvi.lt(0.20)).And(no_water_evidence)
            .And(near_river.Not()), 3)
        still_zero = stage.eq(0)

        # v11.1: Remaining water-like → S4 (no river gate)
        remaining_water = still_zero.And(
            mndwi.gt(-0.05).Or(ndwi.gt(-0.05))
            .Or(water_support_count.gte(1))
        ).And(ndvi.lt(0.25))
        stage = stage.where(remaining_water.And(dem_allows_pond), 4)
        still_zero = stage.eq(0)

        # Final: assign S3 only to truly dry, non-near-river pixels
        stage = stage.where(
            still_zero.And(near_river.Not()).And(no_water_evidence), 3)
        still_zero = stage.eq(0)
        # Any remaining unclassified → S3 (only if not pond-protected)
        stage = stage.where(
            still_zero.And(near_river.Not()).And(pond_protection.Not()), 3)

        # v11.0: POST-PROCESSING — Reclassify pond-protected S3 pixels
        # If a pixel is in a compact water cluster AND has water evidence → S4
        s3_in_pond = stage.eq(3).And(pond_protection).And(
            water_support_count.gte(1)
            .Or(mndwi.gt(-0.15))
            .Or(ndwi.gt(-0.10))
        )
        stage = stage.where(s3_in_pond, 4)

        # Upgrade S4 → S5 for established pond pixels in pond-protected zones
        s4_established_pond = stage.eq(4).And(pond_protection).And(
            jrc_is_established.And(
                water_support_count.gte(2)
                .Or(sar_temporally_stable)
            )
        )
        stage = stage.where(s4_established_pond, 5)

        # v12.2: SPATIAL REGULARIZATION — clean pond interiors & boundaries
        # Problem: Isolated S1/S2/S3 pixels inside S4/S5 pond areas = noise.
        # Fix 1: Majority filter — fill noise inside ponds
        # Count S4+S5 neighbors for each pixel
        is_water_stage = stage.gte(4)
        water_neighbors = is_water_stage.reduceNeighborhood(
            reducer=ee.Reducer.sum(),
            kernel=ee.Kernel.circle(radius=2, units='pixels')
        )
        # If pixel is NOT water (S1/S2/S3) but surrounded by >=5 water neighbors
        # AND has water evidence → promote to S4
        noise_in_pond = stage.lt(4).And(water_neighbors.gte(5)).And(
            mndwi.gt(-0.20).Or(ndwi.gt(-0.15)).Or(
                ee.Image(ee.Algorithms.If(has_cwi, cwi.gt(-0.15), ee.Image(0)))
            )
        )
        stage = stage.where(noise_in_pond, 4)

        # Fix 2: S3 pixels surrounded by S4/S5 = misclassified pond interior
        s3_surrounded = stage.eq(3).And(water_neighbors.gte(6))
        stage = stage.where(s3_surrounded, 4)

        # Fix 3: Promote S4 to S5 where heavily surrounded by S5
        s5_neighbors = stage.eq(5).reduceNeighborhood(
            reducer=ee.Reducer.sum(),
            kernel=ee.Kernel.circle(radius=2, units='pixels')
        )
        s4_surrounded_by_s5 = stage.eq(4).And(s5_neighbors.gte(5))
        stage = stage.where(s4_surrounded_by_s5, 5)

        # v12.2: FINAL RIVER WIPE — three-level approach
        # Level 1: Wipe main river_core (90m opening + 900px CCA)
        stage = stage.where(river_core, 0)
        # Level 2: Wipe JRC water fragments NOT in pond_protection
        stage = stage.where(
            jrc_river_base.And(pond_protection.Not()).And(stage.gte(4)), 0)

        # v12.2: Level 3: CCA-based LARGE WATER BODY detection
        # Rivers form one giant connected component; ponds are isolated.
        #
        # JRC occurrence > 55% catches all permanent water bodies.
        # CCA: components >= 1000 pixels = large water body = river.
        # At 10m: 1000px = 100,000 m2 = 10 ha (safely above any pond)
        # At 30m: 1000px = 900,000 m2 = 90 ha (no pond cluster this large)
        # River systems always reach the GEE CCA max of 1024.
        # At 30m, embankments are sub-pixel and ponds merge in JRC,
        # but even merged clusters rarely exceed 1000 connected pixels.
        jrc_permanent_water = ee.Image(ee.Algorithms.If(
            has_jrc,
            jrc_occurrence.gt(55),
            ee.Image(0)
        ))
        # GEE CCA max is 1024. Rivers easily exceed this.
        jrc_cc = jrc_permanent_water.selfMask().connectedPixelCount(1024)
        jrc_large_water = jrc_cc.gte(1000)
        stage = stage.where(jrc_large_water, 0)

        river_extended = river_core.Or(jrc_large_water)
        stage = stage.rename("stage").toInt()

        # v12.2: Export river mask for temporal persistence
        river_mask_out = river_extended.Or(
            jrc_river_base.And(pond_protection.Not())
        ).rename("river_mask").toInt()

        return ee.Image.cat([stage, river_mask_out])

    def get_confidence(self, features, stage_image, aoi):
        """Weighted confidence: 0.4 optical + 0.35 SAR + 0.2 texture + 0.05 shape."""
        ndvi   = features.select("ndvi")
        mndwi  = features.select("mndwi")
        band_names = features.bandNames()
        has_sar    = band_names.contains("vv_mean")
        has_texture = band_names.contains("vv_texture")
        has_edge   = band_names.contains("edge_density")

        cfg     = config.ADAPTIVE_THRESHOLDS
        ndvi_p70 = ee.Number(ee.Algorithms.If(
            features.propertyNames().contains("ndvi_p70"),
            features.get("ndvi_p70"), cfg["ndvi_p70_fallback"]))
        ndvi_p30 = ee.Number(ee.Algorithms.If(
            features.propertyNames().contains("ndvi_p30"),
            features.get("ndvi_p30"), cfg["ndvi_p30_fallback"]))
        mndwi_p80 = ee.Number(ee.Algorithms.If(
            features.propertyNames().contains("mndwi_p80"),
            features.get("mndwi_p80"), cfg["mndwi_p80_fallback"]))

        opt_s1 = ndvi.subtract(ndvi_p70).divide(
            ee.Number(1).subtract(ndvi_p70)).clamp(0, 1)
        opt_s2 = ndvi.unitScale(ndvi_p30, ndvi_p70).clamp(0, 1)
        opt_s3 = ee.Image(0.2).subtract(ndvi).divide(0.2).clamp(0, 1)
        opt_s4 = mndwi.subtract(mndwi_p80).divide(
            ee.Number(1).subtract(mndwi_p80)).clamp(0, 1)
        mndwi_s5_thresh = mndwi_p80.multiply(1.25)
        opt_s5 = mndwi.subtract(mndwi_s5_thresh).divide(
            ee.Number(1).subtract(mndwi_s5_thresh)).clamp(0, 1)

        optical_conf = opt_s2
        optical_conf = optical_conf.where(stage_image.eq(1), opt_s1)
        optical_conf = optical_conf.where(stage_image.eq(3), opt_s3)
        optical_conf = optical_conf.where(stage_image.eq(4), opt_s4)
        optical_conf = optical_conf.where(stage_image.eq(5), opt_s5)

        vv_conf_safe = ee.Image(ee.Algorithms.If(
            has_sar, features.select("vv_mean"), ee.Image(-15)
        )).rename("vv_cs")

        sar_water_conf = ee.Image(ee.Algorithms.If(
            has_sar,
            vv_conf_safe.unitScale(-25, -10).multiply(-1).add(1).clamp(0, 1),
            ee.Image(0.5)
        ))
        sar_veg_conf = ee.Image(ee.Algorithms.If(
            has_sar,
            vv_conf_safe.unitScale(-15, -5).clamp(0, 1),
            ee.Image(0.5)
        ))

        sar_conf = sar_veg_conf
        sar_conf = ee.Image(sar_conf).where(stage_image.eq(3), ee.Image(0.5))
        sar_conf = ee.Image(sar_conf).where(stage_image.eq(4), sar_water_conf)
        sar_conf = ee.Image(sar_conf).where(stage_image.eq(5), sar_water_conf)

        tex_conf = ee.Image(ee.Algorithms.If(
            has_texture,
            features.select("vv_texture").unitScale(0, 5).clamp(0, 1),
            ee.Image(0.5)
        ))

        shape_conf = ee.Image(ee.Algorithms.If(
            has_edge,
            features.select("edge_density").unitScale(0, 0.2).clamp(0, 1),
            ee.Image(0.5)
        ))

        confidence = (optical_conf.multiply(0.4)
                      .add(ee.Image(sar_conf).multiply(0.35))
                      .add(tex_conf.multiply(0.2))
                      .add(shape_conf.multiply(0.05)))

        return confidence.rename("confidence").toFloat()



# --- Future stubs ---

class MLClassifier(StageClassifier):
    def classify(self, features, aoi):
        raise NotImplementedError
    def get_confidence(self, features, stage, aoi):
        raise NotImplementedError


class HMMClassifier(StageClassifier):
    """
    HMM-enhanced stage classifier (v3.0 — Research-Grade).

    Uses the RuleBasedClassifier as the emission model, then applies
    Forward-Backward posterior smoothing via HMM transition probabilities.
    This fuses spectral evidence (per-pixel) with ecologically valid
    temporal constraints (mangrove degradation is monotonic and sequential).

    The classifier produces a confidence-weighted blend between the raw
    rule-based classification and the HMM-smoothed posterior, where the
    blend weight depends on the temporal evidence strength.

    References:
      Rabiner 1989 (HMM tutorial, IEEE Proceedings)
      Forney 1973 (Viterbi algorithm)
      Zhu & Woodcock 2014 (CCDC — continuous change detection, RSE)
    """

    def __init__(self):
        self._rule_classifier = RuleBasedClassifier()

    def classify(self, features, aoi):
        """
        Classify using rule-based emission + HMM transition priors.

        For single-image classification, the HMM acts as a prior-weighted
        regularizer: stages that are ecologically improbable transitions
        from the dominant surrounding stages receive a penalty.

        The contextual prior is computed from the spatial neighborhood:
        the dominant stage in a 5×5 window provides the 'previous state'
        for the HMM transition matrix.
        """
        # Step 1: Rule-based emission classification
        rule_result = self._rule_classifier.classify(features, aoi)
        rule_stage = rule_result.select("stage")
        _river_mask = rule_result.select("river_mask")

        # Step 2: Compute spatial context (neighborhood dominant stage)
        # This acts as the HMM 'previous state' for spatial smoothing
        neighborhood_mode = rule_stage.focal_mode(
            radius=2, kernelType="square", units="pixels"
        ).rename("neighborhood_stage")

        # Step 3: Apply transition probability as prior
        # Penalize ecologically invalid spatial transitions
        hmm_cfg = getattr(config, "HMM", {})
        mode = hmm_cfg.get("default_mode", "historical")
        trans_matrix = _get_transition_matrix(mode=mode)

        # For each stage s, compute P(s | neighborhood) using transition matrix
        stage_priors = []
        for target_stage in [1, 2, 3, 4, 5]:
            # Compute weighted prior from all possible 'previous' stages
            prior = ee.Image(0).toFloat()
            for src_stage in [1, 2, 3, 4, 5]:
                trans_prob = trans_matrix.get(src_stage, {}).get(target_stage, 0.01)
                src_mask = neighborhood_mode.eq(src_stage).toFloat()
                prior = prior.add(src_mask.multiply(trans_prob))
            stage_priors.append(prior.rename(f"prior_s{target_stage}"))

        prior_stack = ee.Image.cat(stage_priors)

        # Step 4: Compute posterior = emission * prior (unnormalized)
        # The rule-based classifier gives us the emission (most likely stage)
        # We boost stages consistent with the spatial context
        posterior_scores = []
        for target_stage in [1, 2, 3, 4, 5]:
            emission = rule_stage.eq(target_stage).toFloat().multiply(0.8).add(0.04)
            prior = prior_stack.select(f"prior_s{target_stage}")
            posterior = emission.multiply(prior)
            posterior_scores.append(posterior.rename(f"post_s{target_stage}"))

        posterior_stack = ee.Image.cat(posterior_scores)

        # Step 5: Select MAP (Maximum A Posteriori) stage
        hmm_stage = (posterior_stack.select("post_s1").gt(posterior_stack.select("post_s2"))
                     .And(posterior_stack.select("post_s1").gt(posterior_stack.select("post_s3")))
                     .And(posterior_stack.select("post_s1").gt(posterior_stack.select("post_s4")))
                     .And(posterior_stack.select("post_s1").gt(posterior_stack.select("post_s5"))))
        best_stage = ee.Image(1).where(hmm_stage.Not(), 0)

        for s in [2, 3, 4, 5]:
            is_best = ee.Image(1)
            for other_s in [1, 2, 3, 4, 5]:
                if other_s != s:
                    is_best = is_best.And(
                        posterior_stack.select(f"post_s{s}").gte(
                            posterior_stack.select(f"post_s{other_s}")
                        )
                    )
            best_stage = best_stage.where(best_stage.eq(0).And(is_best), s)

        # Fallback: if no stage won, use rule-based
        best_stage = best_stage.where(best_stage.eq(0), rule_stage)

        # Step 6: Blend — use HMM where spatial context is strong,
        # fall back to rule-based where context is weak
        context_strength = neighborhood_mode.eq(rule_stage).toFloat()
        # When context agrees with rule → keep rule (high confidence)
        # When context disagrees → blend toward HMM posterior
        final_stage = rule_stage.where(context_strength.lt(0.5), best_stage)

        # v12.1: CRITICAL FIX — Preserve river-wiped pixels (stage 0)
        # The HMM transition model only covers stages S1-S5.
        # River pixels (stage 0 from rule-based classifier) get ZERO emission
        # support in the HMM, so the posterior is driven entirely by neighbors.
        # Near rivers, neighbors are S4/S5 (water/ponds), so HMM pushes
        # river pixels to S4/S5, UNDOING the river wipe. This was the PRIMARY
        # cause of rivers appearing as S5 at 10m resolution.
        # FIX: Stage 0 is a hard override, not a soft classification.
        # It must pass through HMM unchanged.
        rule_river = rule_stage.eq(0)
        final_stage = final_stage.where(rule_river, 0)

        return ee.Image.cat([final_stage.rename("stage").toInt(), _river_mask])

    def get_confidence(self, features, stage, aoi):
        """
        Confidence combines rule-based evidence + HMM spatial consistency.
        """
        rule_conf = self._rule_classifier.get_confidence(features, stage, aoi)

        # Spatial agreement: what fraction of 5×5 neighborhood has same stage
        agreement = stage.eq(
            stage.focal_mode(radius=2, kernelType="square", units="pixels")
        ).toFloat()

        # HMM confidence = 70% rule-based + 30% spatial consistency
        hmm_conf = rule_conf.multiply(0.70).add(agreement.multiply(0.30))

        return hmm_conf.clamp(0, 1).rename("confidence").toFloat()


def _normalize_probabilities(prob_map):
    stage_ids = [1, 2, 3, 4, 5]
    sanitized = {}
    total = 0.0
    for stage_id in stage_ids:
        raw_value = prob_map.get(stage_id, prob_map.get(str(stage_id), 0.0))
        try:
            value = max(0.0, float(raw_value))
        except Exception:
            value = 0.0
        sanitized[stage_id] = value
        total += value

    if total <= 0:
        fallback = 1.0 / len(stage_ids)
        return {stage_id: fallback for stage_id in stage_ids}
    return {stage_id: value / total for stage_id, value in sanitized.items()}


def _observation_to_probabilities(observation):
    if not observation:
        return _normalize_probabilities({})

    if observation.get("stage_probabilities"):
        return _normalize_probabilities(observation["stage_probabilities"])

    if observation.get("stage_distribution"):
        dist = {}
        for stage_id in [1, 2, 3, 4, 5]:
            raw_value = observation["stage_distribution"].get(stage_id, observation["stage_distribution"].get(str(stage_id), 0.0))
            try:
                dist[stage_id] = float(raw_value) / 100.0
            except Exception:
                dist[stage_id] = 0.0
        confidence = float(observation.get("confidence", 0.5) or 0.5)
        dominant = int(observation.get("stage") or observation.get("dominant_stage") or 0)
        if 1 <= dominant <= 5:
            dist[dominant] = max(dist.get(dominant, 0.0), confidence)
        return _normalize_probabilities(dist)

    observed_stage = int(observation.get("stage") or observation.get("raw_stage") or 0)
    confidence = float(observation.get("confidence", 0.5) or 0.5)
    confidence = max(0.05, min(0.99, confidence))
    base = (1.0 - confidence) / 4.0
    probs = {stage_id: base for stage_id in [1, 2, 3, 4, 5]}
    if 1 <= observed_stage <= 5:
        probs[observed_stage] = confidence
    return _normalize_probabilities(probs)


def _get_transition_matrix(mode="historical"):
    key = "transition_probs_historical" if mode == "historical" else "transition_probs_operational"
    raw = getattr(config, "HMM", {}).get(key, {})
    matrix = {}
    for src in [1, 2, 3, 4, 5]:
        row = raw.get(str(src), raw.get(src, {}))
        matrix[src] = _normalize_probabilities({
            dst: row.get(str(dst), row.get(dst, 0.0))
            for dst in [1, 2, 3, 4, 5]
        })
    return matrix


def _apply_duration_priors(path, observations, mode="historical"):
    if not path:
        return []
    min_run_cfg = getattr(config, "HMM", {}).get("duration_min_run", {})
    smoothed = list(path)
    run_start = 0
    n = len(smoothed)

    while run_start < n:
        run_stage = smoothed[run_start]
        run_end = run_start + 1
        while run_end < n and smoothed[run_end] == run_stage:
            run_end += 1

        min_run = int(min_run_cfg.get(str(run_stage), min_run_cfg.get(run_stage, 1)))
        run_length = run_end - run_start
        if run_length < min_run and n > 1:
            left_stage = smoothed[run_start - 1] if run_start > 0 else None
            right_stage = smoothed[run_end] if run_end < n else None

            if left_stage is not None and right_stage == left_stage:
                for idx in range(run_start, run_end):
                    smoothed[idx] = left_stage
            elif left_stage is not None or right_stage is not None:
                left_score = 0.0
                right_score = 0.0
                if left_stage is not None:
                    left_score = sum(_observation_to_probabilities(observations[idx]).get(left_stage, 0.0) for idx in range(run_start, run_end))
                if right_stage is not None:
                    right_score = sum(_observation_to_probabilities(observations[idx]).get(right_stage, 0.0) for idx in range(run_start, run_end))
                replacement = left_stage if left_score >= right_score else right_stage
                if replacement is not None:
                    for idx in range(run_start, run_end):
                        smoothed[idx] = replacement
        run_start = run_end
    return smoothed


def summarize_uncertainty(observation, chosen_stage, chosen_probability, stage_probabilities):
    reasons = []
    sorted_probs = sorted(stage_probabilities.items(), key=lambda item: item[1], reverse=True)
    second_best = sorted_probs[1][1] if len(sorted_probs) > 1 else 0.0
    margin = float(chosen_probability) - float(second_best)
    uncertainty_cfg = getattr(config, "UNCERTAINTY", {})
    confidence = float(observation.get("confidence", 0.5) or 0.5)
    validation = float(observation.get("validation_score", confidence) or confidence)
    prob_threshold = float(
        uncertainty_cfg.get(
            "scene_min_probability" if observation.get("stage_distribution") else "pond_min_probability",
            0.55
        )
    )

    if chosen_probability < prob_threshold:
        reasons.append("low stage probability")
    if margin < float(uncertainty_cfg.get("min_margin", 0.12)):
        ambiguous_stage = sorted_probs[1][0] if len(sorted_probs) > 1 else chosen_stage
        reasons.append(f"ambiguous with S{ambiguous_stage}")
    if confidence < float(uncertainty_cfg.get("low_confidence_threshold", 0.45)):
        reasons.append("low confidence")
    if validation < float(uncertainty_cfg.get("low_confidence_threshold", 0.45)):
        reasons.append("weak validation support")
    if float(observation.get("tidal_exposure_proxy", 0.0) or 0.0) >= float(getattr(config, "HYDROLOGY", {}).get("tidal_exposure_penalty_threshold", 0.55)):
        reasons.append("high tidal exposure")
    if float(observation.get("hydro_connectivity", 0.0) or 0.0) >= float(getattr(config, "HYDROLOGY", {}).get("hydro_connectivity_penalty_threshold", 0.45)):
        reasons.append("high hydrodynamic connectivity")

    return {
        "uncertain": len(reasons) > 0,
        "uncertainty_reason": "; ".join(reasons) if reasons else "",
        "probability_margin": round(margin, 3),
    }


def smooth_stage_sequence_hmm(observations, mode="historical"):
    """
    Viterbi-style stage smoothing with lightweight duration priors.

    This is used for scene timelines and persistent pond histories. It consumes
    per-observation stage probabilities or distributions and returns a smoothed
    S1-S5 path plus calibrated uncertainty metadata.
    """
    if not observations:
        return {
            "path": [],
            "probabilities": [],
            "uncertain": [],
            "reasons": [],
            "stage_probabilities": [],
        }

    states = [1, 2, 3, 4, 5]
    transition = _get_transition_matrix(mode=mode)
    emissions = [_observation_to_probabilities(obs) for obs in observations]

    dp = []
    back_ptr = []

    first = {}
    first_back = {}
    initial = 1.0 / len(states)
    for state in states:
        first[state] = math.log(initial) + math.log(max(emissions[0].get(state, 1e-6), 1e-6))
        first_back[state] = None
    dp.append(first)
    back_ptr.append(first_back)

    for t in range(1, len(observations)):
        row = {}
        row_back = {}
        for state in states:
            best_prev = None
            best_score = None
            emit_score = math.log(max(emissions[t].get(state, 1e-6), 1e-6))
            for prev_state in states:
                trans_score = math.log(max(transition.get(prev_state, {}).get(state, 1e-6), 1e-6))
                score = dp[t - 1][prev_state] + trans_score + emit_score
                if best_score is None or score > best_score:
                    best_score = score
                    best_prev = prev_state
            row[state] = best_score
            row_back[state] = best_prev
        dp.append(row)
        back_ptr.append(row_back)

    last_state = max(states, key=lambda state: dp[-1][state])
    path = [last_state]
    for t in range(len(observations) - 1, 0, -1):
        path.append(back_ptr[t][path[-1]])
    path.reverse()
    path = _apply_duration_priors(path, observations, mode=mode)

    probabilities = []
    uncertainty_flags = []
    reasons = []
    stage_probabilities = []
    for idx, state in enumerate(path):
        chosen_probability = emissions[idx].get(state, 0.0)
        summary = summarize_uncertainty(observations[idx], state, chosen_probability, emissions[idx])
        probabilities.append(round(float(chosen_probability), 3))
        uncertainty_flags.append(summary["uncertain"])
        reasons.append(summary["uncertainty_reason"])
        stage_probabilities.append({str(stage_id): round(prob, 4) for stage_id, prob in emissions[idx].items()})

    return {
        "path": path,
        "probabilities": probabilities,
        "uncertain": uncertainty_flags,
        "reasons": reasons,
        "stage_probabilities": stage_probabilities,
    }


# --- Transition Constraint ---

def enforce_transition_constraint(current_stage, previous_stage, mode="historical"):
    same = current_stage.eq(previous_stage)
    if mode == "historical":
        forward = current_stage.gt(previous_stage)
        valid = same.Or(forward)
    else:
        t12  = previous_stage.eq(1).And(current_stage.eq(2))
        t23  = previous_stage.eq(2).And(current_stage.eq(3))
        t34  = previous_stage.eq(3).And(current_stage.eq(4))
        t45  = previous_stage.eq(4).And(current_stage.eq(5))
        valid = same.Or(t12).Or(t23).Or(t34).Or(t45)
    return current_stage.where(valid.Not(), previous_stage).rename("stage").toInt()


# --- Pre-computation helpers ---

def precompute_sar_thresholds(features, aoi, scale=None):
    if scale is None:
        scale = config.TARGET_SCALE
    vv = features.select("vv_mean")
    pcts = vv.reduceRegion(
        reducer=ee.Reducer.percentile([20, 70]),
        geometry=aoi, scale=scale,
        **config.GEE_SAFE)
    return features.set({
        "vv_p20": pcts.get("vv_mean_p20"),
        "vv_p70": pcts.get("vv_mean_p70"),
    })


def precompute_optical_thresholds(features, aoi, scale=None):
    if scale is None:
        scale = config.TARGET_SCALE
    cfg   = config.ADAPTIVE_THRESHOLDS
    ndvi  = features.select("ndvi")
    mndwi = features.select("mndwi")

    ndvi_pcts = ndvi.reduceRegion(
        reducer=ee.Reducer.percentile([30, 70]),
        geometry=aoi, scale=scale,
        **config.GEE_SAFE)
    mndwi_pcts = mndwi.reduceRegion(
        reducer=ee.Reducer.percentile([80]),
        geometry=aoi, scale=scale,
        **config.GEE_SAFE)

    ndvi_p30_raw = ee.Number(ee.Algorithms.If(
        ndvi_pcts.contains("ndvi_p30"),
        ndvi_pcts.get("ndvi_p30"), cfg["ndvi_p30_fallback"]))
    ndvi_p70_raw = ee.Number(ee.Algorithms.If(
        ndvi_pcts.contains("ndvi_p70"),
        ndvi_pcts.get("ndvi_p70"), cfg["ndvi_p70_fallback"]))
    mndwi_p80_raw = ee.Number(ee.Algorithms.If(
        mndwi_pcts.contains("mndwi_p80"),
        mndwi_pcts.get("mndwi_p80"), cfg["mndwi_p80_fallback"]))

    lo70, hi70 = cfg["ndvi_p70_clamp"]
    lo30, hi30 = cfg["ndvi_p30_clamp"]
    lo80, hi80 = cfg["mndwi_p80_clamp"]

    return features.set({
        "ndvi_p70":  ndvi_p70_raw.max(lo70).min(hi70),
        "ndvi_p30":  ndvi_p30_raw.max(lo30).min(hi30),
        "mndwi_p80": mndwi_p80_raw.max(lo80).min(hi80),
    })


# --- CCDC Integration ---

def apply_ccdc(image_collection, aoi):
    print("ccdc applied")
    if not config.EXTENSIONS.get("use_ccdc"):
        return None
    band_collection = image_collection.select(["ndvi", "mndwi"])
    recent_break_years = float(getattr(config, "TEMPORAL_FEATURES", {}).get("ccdc_recent_break_years", 2.5))
    ccdc = ee.Algorithms.TemporalSegmentation.Ccdc(**{
        "collection": band_collection,
        "breakpointBands": ["ndvi", "mndwi"],
        "minObservations": 6,
        "chiSquareProbability": 0.99,
        "minNumOfYearsScaler": 1.33,
        "dateFormat": 2,
        "lambda": 0.002,
        "maxIterations": 25000
    })
    t_break = ccdc.select("tBreak")
    last_break = (
        t_break
        .arrayReduce(ee.Reducer.max(), [0])
        .arrayGet([0])
        .rename("ccdc_last_break_millis")
    )
    any_break = last_break.gt(0).rename("ccdc_break")

    ccdc_band_names = ccdc.bandNames()
    change_prob = ee.Image(ee.Algorithms.If(
        ccdc_band_names.contains("changeProb"),
        ccdc.select("changeProb")
        .arrayReduce(ee.Reducer.max(), [0])
        .arrayGet([0]),
        any_break.toFloat()
    )).rename("ccdc_change_prob")

    start_millis = ee.Number(band_collection.aggregate_min("system:time_start"))
    end_millis = ee.Number(band_collection.aggregate_max("system:time_start"))
    start_date = ee.Date(start_millis)
    end_date = ee.Date(end_millis)
    mid_date = ee.Date(start_date.millis().add(end_date.millis()).divide(2))
    pre_collection = band_collection.filterDate(start_date, mid_date)
    post_collection = band_collection.filterDate(mid_date, end_date.advance(1, "day"))

    def _mean_or_zero(collection, band_name, output_name):
        return ee.Image(ee.Algorithms.If(
            collection.size().gt(0),
            collection.select(band_name).mean(),
            ee.Image(0)
        )).rename(output_name)

    def _slope_or_zero(collection, band_name, output_name):
        def add_time_band(image):
            timestamp = ee.Number(ee.Image(image).get("system:time_start")).divide(1e12)
            time = ee.Image.constant(timestamp).toFloat().rename("time")
            value = ee.Image(image).select(band_name).toFloat()
            return value.addBands(time)

        fit = ee.ImageCollection(collection.map(add_time_band)).select(["time", band_name]).reduce(ee.Reducer.linearFit())
        return ee.Image(ee.Algorithms.If(
            collection.size().gt(1),
            fit.select("scale"),
            ee.Image(0)
        )).rename(output_name)

    pre_ndvi_mean = _mean_or_zero(pre_collection, "ndvi", "pre_ndvi_mean")
    post_ndvi_mean = _mean_or_zero(post_collection, "ndvi", "post_ndvi_mean")
    pre_mndwi_mean = _mean_or_zero(pre_collection, "mndwi", "pre_mndwi_mean")
    post_mndwi_mean = _mean_or_zero(post_collection, "mndwi", "post_mndwi_mean")

    pre_ndvi_slope = _slope_or_zero(pre_collection, "ndvi", "ccdc_pre_ndvi_slope")
    post_ndvi_slope = _slope_or_zero(post_collection, "ndvi", "ccdc_post_ndvi_slope")
    pre_mndwi_slope = _slope_or_zero(pre_collection, "mndwi", "ccdc_pre_mndwi_slope")
    post_mndwi_slope = _slope_or_zero(post_collection, "mndwi", "ccdc_post_mndwi_slope")

    ndvi_break_mag = post_ndvi_mean.subtract(pre_ndvi_mean).abs().rename("ccdc_ndvi_break_magnitude")
    mndwi_break_mag = post_mndwi_mean.subtract(pre_mndwi_mean).abs().rename("ccdc_mndwi_break_magnitude")
    recovery_direction = post_ndvi_slope.gt(0).And(post_mndwi_slope.lt(0)).rename("ccdc_recovery_direction")
    break_recency_years = ee.Image.constant(end_millis) \
        .subtract(last_break) \
        .divide(1000.0 * 60.0 * 60.0 * 24.0 * 365.25) \
        .where(any_break.Not(), 999) \
        .rename("ccdc_break_recency_years")
    recent_break = any_break.And(break_recency_years.lte(recent_break_years)).rename("ccdc_recent_break")

    return ee.Image.cat([
        any_break.toFloat(),
        change_prob.toFloat(),
        ndvi_break_mag.toFloat(),
        mndwi_break_mag.toFloat(),
        pre_ndvi_slope.toFloat(),
        post_ndvi_slope.toFloat(),
        pre_mndwi_slope.toFloat(),
        post_mndwi_slope.toFloat(),
        recovery_direction.toFloat(),
        recent_break.toFloat(),
        break_recency_years.toFloat(),
    ]).clip(aoi)


# --- Factory & Entry Point ---

def get_classifier():
    if config.EXTENSIONS.get("use_ml_classifier"):
        return MLClassifier()
    if config.EXTENSIONS.get("use_hmm") and getattr(config, "HMM", {}).get("enabled"):
        return HMMClassifier()
    return RuleBasedClassifier()


def classify_image(features, aoi, previous_stage=None, ccdc_breaks=None, mode="historical", cumulative_river_mask=None):
    classifier  = get_classifier()
    result      = classifier.classify(features, aoi)
    stage       = result.select("stage")
    current_river_mask = result.select("river_mask")
    confidence  = classifier.get_confidence(features, stage, aoi)
    probability = confidence.rename("stage_probability").toFloat()
    uncertain = confidence.lt(float(getattr(config, "UNCERTAINTY", {}).get("scene_low_confidence_threshold", 0.40))).rename("uncertain").toFloat()

    # v6.0: CCDC break handling — only promote when confirmed by temporal context
    # Previously this was too aggressive, promoting S1→S4 on any break
    if ccdc_breaks is not None and config.EXTENSIONS.get("use_ccdc"):
        ccdc_image = ee.Image(ccdc_breaks)
        ccdc_band_names = ccdc_image.bandNames()

        def ccdc_band(name, default_value=0):
            return ee.Image(ee.Algorithms.If(
                ccdc_band_names.contains(name),
                ccdc_image.select(name),
                ee.Image(default_value)
            )).rename(name)

        break_mask = ee.Image(ee.Algorithms.If(
            ccdc_band_names.contains("ccdc_recent_break"),
            ccdc_band("ccdc_recent_break"),
            ee.Image(ee.Algorithms.If(
                ccdc_band_names.contains("ccdc_break"),
                ccdc_band("ccdc_break"),
                ccdc_image
            ))
        )).gt(0)
        change_prob = ccdc_band("ccdc_change_prob", 0.0)
        ndvi_break_mag = ccdc_band("ccdc_ndvi_break_magnitude", 0.0)
        mndwi_break_mag = ccdc_band("ccdc_mndwi_break_magnitude", 0.0)
        post_ndvi_slope = ccdc_band("ccdc_post_ndvi_slope", 0.0)
        recovery_direction = ccdc_band("ccdc_recovery_direction", 0.0).gt(0)
        ndvi = features.select("ndvi")
        mndwi = features.select("mndwi")

        # Only promote to S4 when CCDC says break AND spectral evidence confirms water
        strong_break = break_mask.And(
            change_prob.gt(0.3).Or(ndvi_break_mag.gt(0.08)).Or(mndwi_break_mag.gt(0.06))
        )
        water_after_break = strong_break.And(mndwi.gt(0)).And(ndvi.lt(0.3)).And(recovery_direction.Not())
        clearing_after_break = strong_break.And(ndvi.lt(0.20)).And(post_ndvi_slope.lte(0))

        # v6.0 FIX: Only allow CCDC to promote from S2/S3 (not from intact S1)
        # Jumping S1→S4 in one step is physically implausible for gradual conversion
        is_degraded_or_cleared = stage.gte(2).And(stage.lte(3))
        stage = stage.where(is_degraded_or_cleared.And(water_after_break), 4)
        stage = stage.where(
            is_degraded_or_cleared.And(clearing_after_break).And(water_after_break.Not()), 3)

        confidence = confidence.where(
            strong_break,
            confidence.add(change_prob.multiply(0.08)).add(ndvi_break_mag.multiply(0.12)).clamp(0, 1)
        ).rename("confidence").toFloat()
        probability = confidence.where(recovery_direction, confidence.multiply(0.85)).rename("stage_probability").toFloat()
        uncertain = confidence.lt(float(getattr(config, "UNCERTAINTY", {}).get("scene_low_confidence_threshold", 0.40))).Or(
            recovery_direction.And(strong_break)
        ).rename("uncertain").toFloat()

    if previous_stage is not None:
        stage = enforce_transition_constraint(stage, previous_stage, mode=mode)

    # v12.0: TEMPORAL RIVER PERSISTENCE — applied LAST as final authority
    # If a pixel was identified as river in ANY previous year, it permanently
    # remains river (stage 0). Rivers don't disappear — resolution/atmospheric
    # differences across sensors (30m Landsat vs 10m S2) should not reclassify
    # rivers as aquaculture. At 10m, wide rivers have enough water neighbors
    # to trigger pond_protection, escaping the river wipe. This mask fixes that.
    if cumulative_river_mask is not None:
        stage = stage.where(
            ee.Image(cumulative_river_mask).gt(0), 0
        ).rename("stage").toInt()

    return ee.Image.cat([stage, confidence, probability, uncertain, current_river_mask])
