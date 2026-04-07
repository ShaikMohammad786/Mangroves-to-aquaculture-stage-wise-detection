"""
MODULE 14 — Per-Pond Classifier (v5.0 — Synced with m06 v6.0)

v5.0 CRITICAL SYNC FIXES:
  - S1 NDVI threshold synced with stage_spec: 0.40→0.35
  - S2 NDVI range synced: [0.12, 0.35] (was [0.15, 0.40])
  - S3 MNDWI ceiling: < -0.05 (was < 0.10) — matches m06 S3/S4 gap
  - S4/S5 differentiation via JRC occurrence + seasonality
  - Natural water body rejection scoring
  - ndvi_trend_slope integrated into S2 scoring
  - JRC seasonality used for S4 vs S5
  - river_penalty now uses config.NATURAL_WATER_REJECTION thresholds

Research-grade thresholds from peer-reviewed mangrove-aquaculture studies:
  - NDVI > 0.33 for mangrove (Li et al., ~83% accuracy)
  - NDWI > 0 / MNDWI > 0 for water (Xu 2006, Wang et al.)
  - SAR VV ~ -20 to -25 dB for water, -10 to -15 dB for vegetation
  - CWI = MNDWI + NDWI - NDVI (2024 research, 94% OA)
"""

import config
from modules.stage_spec import DEFAULT_STAGE_SPEC


def classify_pond_features(pond_features):
    """
    Research-grade multi-evidence stage classifier for pond objects (v5.0).
    Fully synced with m06_stage_engine v6.0 thresholds via stage_spec.
    """
    properties = pond_features.keys()
    has_sar = "vv_mean" in properties
    has_prev_ndvi = "previous_ndvi" in properties
    has_prev_mndwi = "previous_mndwi" in properties

    def safe_get(key, default):
        v = pond_features.get(key)
        if v is None:
            return default
        try:
            return float(v)
        except (TypeError, ValueError):
            return default

    spec = DEFAULT_STAGE_SPEC

    # -- Extract features --
    ndvi = safe_get("ndvi", 0.0)
    ndwi = safe_get("ndwi", 0.0)
    mndwi = safe_get("mndwi", 0.0)
    evi = safe_get("evi", 0.0)
    savi = safe_get("savi", ndvi)
    ndbi = safe_get("ndbi", 0.0)
    rvi = safe_get("rvi", 1.0)
    slope = safe_get("slope", 0.0)
    ndvi_cv = safe_get("ndvi_cv", 0.0)
    awei = safe_get("awei", 0.0)
    lswi = safe_get("lswi", 0.0)

    # Extended indices
    cmri = safe_get("cmri", 0.0)
    mmri = safe_get("mmri", 0.5)
    gndvi = safe_get("gndvi", 0.0)
    veg_water_diff = safe_get("veg_water_diff", 0.0)

    # CWI: Composite Water Index (novel 2024)
    cwi = safe_get("cwi", mndwi + ndwi - ndvi)
    ndti = safe_get("ndti", 0.0)
    ndci = safe_get("ndci", 0.0)
    turbidity_proxy = safe_get("turbidity_proxy", 0.0)

    # Spectral unmixing fractions
    water_fraction = safe_get("water_fraction", 0.0)
    vegetation_fraction = safe_get("vegetation_fraction", 0.0)
    water_persistence = safe_get("water_persistence", 0.0)
    seasonal_water_entropy = safe_get("seasonal_water_entropy", 0.0)
    water_transition_frequency = safe_get("water_transition_frequency", 0.0)

    # Temporal trend features
    ndvi_trend_slope = safe_get("ndvi_trend_slope", 0.0)

    # SAR features
    vv_mean = safe_get("vv_mean", -15.0) if has_sar else -15.0
    vv_texture = safe_get("vv_texture", 1.0) if has_sar else 1.0
    vv_homogeneity = safe_get("vv_homogeneity", 0.5) if has_sar else 0.5
    vv_temporal_std = safe_get("vv_temporal_std", 2.0) if has_sar else 2.0
    sar_water_persistence = safe_get("sar_water_persistence", 0.0) if has_sar else 0.0
    sar_water_entropy = safe_get("sar_water_entropy", 0.0) if has_sar else 0.0
    sar_seasonality = safe_get("sar_seasonality", 0.0) if has_sar else 0.0
    edge_density = safe_get("edge_density", 0.0)

    prev_ndvi = safe_get("previous_ndvi", None) if has_prev_ndvi else None
    prev_mndwi = safe_get("previous_mndwi", None) if has_prev_mndwi else None

    # Contextual features
    jrc_occurrence = safe_get("jrc_occurrence", 0.0)
    jrc_seasonality = safe_get("jrc_seasonality", 0.0)
    low_elevation = safe_get("low_elevation_mask", 1.0)
    gmw_mangrove = safe_get("gmw_mangrove", 0.0)
    gmw_historical_mangrove = safe_get("gmw_historical_mangrove", gmw_mangrove)
    hydro_connectivity = safe_get("hydro_connectivity", 0.0)
    tidal_exposure_proxy = safe_get("tidal_exposure_proxy", 0.0)
    ccdc_break = safe_get("ccdc_break", 0.0)
    ccdc_recent_break = safe_get("ccdc_recent_break", ccdc_break)
    ccdc_break_recency_years = safe_get("ccdc_break_recency_years", 999.0)
    ccdc_ndvi_break_mag = safe_get("ccdc_ndvi_break_magnitude", 0.0)
    ccdc_mndwi_break_mag = safe_get("ccdc_mndwi_break_magnitude", 0.0)
    ccdc_recovery_direction = safe_get("ccdc_recovery_direction", 0.0)
    pixel_stage_mean = safe_get("pixel_stage_mean", 0.0)
    pixel_confidence_mean = safe_get("pixel_confidence_mean", 0.0)
    pixel_s1_fraction = safe_get("pixel_s1_fraction", 0.0)
    pixel_s2_fraction = safe_get("pixel_s2_fraction", 0.0)
    pixel_s3_fraction = safe_get("pixel_s3_fraction", 0.0)
    pixel_s4_fraction = safe_get("pixel_s4_fraction", 0.0)
    pixel_s5_fraction = safe_get("pixel_s5_fraction", 0.0)
    pixel_water_fraction = safe_get("pixel_water_fraction", pixel_s4_fraction + pixel_s5_fraction)
    previous_confirmed_stage = int(round(safe_get("previous_confirmed_stage", 0.0)))
    previous_stage_probability = safe_get("previous_stage_probability", 0.0)
    # Shape metrics (must be before previous_area_m2 which references area_m2)
    rectangularity = safe_get("rectangularity", 0.5)
    compactness = safe_get("compactness", 0.3)
    elongation = safe_get("elongation", 10.0)
    area_m2 = safe_get("area_m2", 5000)
    previous_area_m2 = safe_get("previous_area_m2", area_m2)
    match_score = safe_get("match_score", 0.0)
    match_distance_m = safe_get("match_distance_m", 999.0)
    cluster_neighbor_count = safe_get("cluster_neighbor_count", 0.0)
    cluster_recent_water_ratio = safe_get("cluster_recent_water_ratio", 0.0)
    cluster_recent_conversion_ratio = safe_get("cluster_recent_conversion_ratio", 0.0)
    cluster_modal_stage = int(round(safe_get("cluster_modal_stage", 0.0)))
    if previous_area_m2 <= 0:
        previous_area_m2 = area_m2

    # -- Natural water body check (v5.0) --
    nwr = getattr(config, "NATURAL_WATER_REJECTION", {})
    is_natural_water = (
        jrc_occurrence > nwr.get("jrc_occurrence_min", 85)
        and jrc_seasonality > nwr.get("jrc_seasonality_min", 10)
    )
    is_river_shape = (
        compactness < nwr.get("compactness_max", 0.04)
        or elongation > nwr.get("elongation_min", 30.0)
    )
    # v3.1: Relaxed geometry gates — previous thresholds killed most ponds at 30m
    is_aquaculture_geometry = (
        rectangularity > 0.10
        and compactness > 0.02
        and elongation < 40.0
        and area_m2 > 400
    )
    in_mangrove_context = max(gmw_mangrove, gmw_historical_mangrove) > 0.05
    hydro_cfg = getattr(config, "HYDROLOGY", {})
    tidal_penalty_threshold = hydro_cfg.get("tidal_exposure_penalty_threshold", 0.55)
    hydro_penalty_threshold = hydro_cfg.get("hydro_connectivity_penalty_threshold", 0.45)
    # v10.0: Also reject via hydro_connectivity for river-like water bodies
    high_hydro = hydro_connectivity > hydro_penalty_threshold
    if is_natural_water and is_river_shape and not is_aquaculture_geometry:
        pond_features["stage_scores"] = {str(stage_id): 0.0 for stage_id in range(1, 6)}
        pond_features["stage_probabilities"] = {str(stage_id): 0.0 for stage_id in range(1, 6)}
        pond_features["uncertain"] = True
        pond_features["uncertainty_reason"] = "natural water / tidal channel"
        return 0
    if is_river_shape and rectangularity < 0.08 and compactness < 0.015:
        pond_features["stage_scores"] = {str(stage_id): 0.0 for stage_id in range(1, 6)}
        pond_features["stage_probabilities"] = {str(stage_id): 0.0 for stage_id in range(1, 6)}
        pond_features["uncertain"] = True
        pond_features["uncertainty_reason"] = "river-like geometry"
        return 0
    # v10.0: Reject if high JRC + high hydro connectivity + non-rectangular
    if (is_natural_water and high_hydro
            and rectangularity < 0.15 and not is_aquaculture_geometry):
        pond_features["stage_scores"] = {str(stage_id): 0.0 for stage_id in range(1, 6)}
        pond_features["stage_probabilities"] = {str(stage_id): 0.0 for stage_id in range(1, 6)}
        pond_features["uncertain"] = True
        pond_features["uncertainty_reason"] = "river/channel (high connectivity)"
        return 0

    # -- Scoring helpers --
    def score_above(value, threshold, scale=0.2):
        if value >= threshold:
            return 1.0
        return max(0.0, 1.0 - (threshold - value) / scale)

    def score_below(value, threshold, scale=0.2):
        if value <= threshold:
            return 1.0
        return max(0.0, 1.0 - (value - threshold) / scale)

    def score_range(value, low, high):
        if low <= value <= high:
            return 1.0
        elif value < low:
            return max(0.0, 1.0 - (low - value) / max(abs(low) + 0.01, 0.1))
        else:
            return max(0.0, 1.0 - (value - high) / max(abs(high) + 0.01, 0.1))

    ccdc_recent_years = getattr(config, "TEMPORAL_FEATURES", {}).get("ccdc_recent_break_years", 2.5)
    recent_break_support = max(
        score_above(ccdc_recent_break, 0.5, 0.5),
        score_below(ccdc_break_recency_years, ccdc_recent_years, max(0.5, ccdc_recent_years))
    )

    # ============================================================
    # STAGE SCORES — v5.0 synced with stage_spec
    # ============================================================

    # -- S1: Dense Mangrove --
    # SYNCED: Uses spec.s1_ndvi_min = 0.35 (was 0.40)
    s1_ndvi = score_above(ndvi, spec.s1_ndvi_min, 0.10)
    s1_evi = score_above(evi, spec.s1_evi_min, 0.10)
    s1_ndwi = score_below(ndwi, 0.0, 0.15)
    s1_mndwi = score_below(mndwi, 0.0, 0.15)
    s1_cmri = score_above(cmri, spec.s1_cmri_min, 0.15)
    s1_savi = score_above(savi, spec.s1_savi_min, 0.10)
    s1_spectral = (s1_ndvi * 0.25 + s1_evi * 0.15 + s1_ndwi * 0.15
                   + s1_mndwi * 0.15 + s1_cmri * 0.15 + s1_savi * 0.15)

    s1_sar = 0.5
    if has_sar:
        s1_sar_vv = score_above(vv_mean, -15, 5.0)
        s1_rvi = score_above(rvi, 0.4, 0.15)
        s1_sar = s1_sar_vv * 0.50 + s1_rvi * 0.50

    s1_score = s1_spectral * 0.70 + s1_sar * 0.30  # v5.0: more spectral weight

    # -- S2: Degrading Mangrove --
    # SYNCED: Uses spec.s2_ndvi_min=0.12, spec.s2_ndvi_max=0.35
    s2_ndvi = score_range(ndvi, spec.s2_ndvi_min, spec.s2_ndvi_max)
    s2_savi = score_range(savi, 0.08, spec.s2_savi_max)
    s2_ndwi = score_below(ndwi, -0.02, 0.10)
    s2_mndwi = score_below(mndwi, -0.10, 0.10)
    s2_cmri = score_range(cmri, 0.02, 0.30)
    s2_gndvi = score_range(gndvi, 0.10, spec.s2_gndvi_stress_max)
    s2_ndmi_stress = score_below(safe_get("ndmi", 0.0), spec.s2_ndmi_stress_max, 0.2)
    s2_water_penalty = 0.25 if (ndwi > 0.0 or mndwi > -0.02 or cwi > 0.10) else 1.0
    # v7.0: GNDVI OR NDMI stress (not both required)
    s2_stress = max(s2_gndvi * 0.5 + s2_ndmi_stress * 0.5,
                    max(s2_gndvi, s2_ndmi_stress) * 0.7)
    s2_spectral = (s2_ndvi * 0.25 + s2_savi * 0.10 + s2_ndwi * 0.10
                   + s2_mndwi * 0.10 + s2_cmri * 0.10
                   + s2_stress * 0.35) * s2_water_penalty

    s2_temporal = 0.5
    if prev_ndvi is not None:
        ndvi_change = ndvi - prev_ndvi
        if ndvi_change < -0.05:
            s2_temporal = min(1.0, 0.5 + abs(ndvi_change) * 4.0)
        else:
            s2_temporal = 0.3

    s2_sar = 0.5
    if has_sar:
        s2_rvi = score_range(rvi, 0.30, 0.50)
        s2_sar = s2_rvi

    # v5.0: Use NDVI trend slope — THE strongest indicator of degradation
    s2_trend = 0.5
    if ndvi_trend_slope < spec.s2_ndvi_trend_threshold:
        s2_trend = min(1.0, 0.5 + abs(ndvi_trend_slope) * 25.0)
    elif ndvi_trend_slope < 0:
        s2_trend = 0.4
    else:
        s2_trend = 0.15  # Positive trend = recovery, NOT degradation

    # v7.0: Rebalanced weights — epoch-to-epoch drop is more reliable than trend slope
    # in historical mode where epochs can be 5-12 years apart
    s2_score = (s2_spectral * 0.35 + s2_temporal * 0.25 + s2_sar * 0.10 + s2_trend * 0.30)
    if not in_mangrove_context:
        s2_score *= 0.65   # v3.1: relaxed from 0.40 — GMW often absent

    # -- S3: Clearing / Bare Soil / Construction --
    # SYNCED: spec.s3_mndwi_max = 0.0 (clean boundary with S4)
    s3_ndvi = score_below(ndvi, spec.s3_ndvi_max, 0.10)
    s3_ndwi = score_below(ndwi, spec.s3_ndwi_max, 0.10)
    s3_mndwi = score_below(mndwi, spec.s3_mndwi_max, 0.15)
    s3_ndbi = score_above(ndbi, 0.0, 0.10)
    s3_savi = score_below(savi, 0.15, 0.10)
    s3_slope = score_below(slope, 5.0, 3.0)
    s3_water_penalty = 0.30 if (ndwi > 0.02 or mndwi > 0.0) else 1.0
    s3_spectral = (s3_ndvi * 0.22 + s3_ndwi * 0.18 + s3_mndwi * 0.20 + s3_ndbi * 0.25
                   + s3_savi * 0.05 + s3_slope * 0.10) * s3_water_penalty

    s3_temporal = 0.5
    if prev_ndvi is not None:
        if prev_ndvi - ndvi > 0.10:
            s3_temporal = 1.0
        elif prev_ndvi - ndvi > 0.03:
            s3_temporal = 0.6
    s3_break_support = max(
        recent_break_support,
        score_above(ccdc_ndvi_break_mag, 0.08, 0.12)
    )

    s3_score = s3_spectral * 0.52 + s3_temporal * 0.30 + s3_break_support * 0.18
    if not in_mangrove_context:
        s3_score *= 0.65   # v3.1: relaxed from 0.45

    # -- S4: Pond Formation (Water Filling) --
    # SYNCED thresholds
    s4_ndwi = score_above(ndwi, spec.s4_ndwi_min, 0.15)
    s4_mndwi = score_above(mndwi, spec.s4_mndwi_min, 0.15)
    s4_awei = score_above(awei, spec.s4_awei_min, 0.4)
    s4_ndvi = score_below(ndvi, spec.s4_ndvi_max, 0.10)
    s4_mmri = score_above(mmri, 0.40, 0.15)
    s4_vwd = score_below(veg_water_diff, spec.s4_veg_water_diff_max, 0.3)
    s4_cwi = score_above(cwi, spec.s4_cwi_min, 0.3)
    s4_lswi = score_below(lswi, 0.15, 0.15)
    s4_ndbi_penalty = 1.0 if ndbi < 0.1 else 0.3

    s4_water_frac = score_above(water_fraction, spec.s4_water_fraction_min - 0.05, 0.25)
    s4_ndti = score_above(ndti, -0.05, 0.20)
    s4_turbidity = score_above(turbidity_proxy, 0.0, 0.25)
    s4_water_support = min(
        1.0,
        (
            int(ndwi > spec.s4_ndwi_min)
            + int(mndwi > spec.s4_mndwi_min)
            + int(cwi > 0.05)
            + int(awei > spec.s4_awei_min)
            + int(water_fraction > (spec.s4_water_fraction_min - 0.05))
        ) / 4.0
    )

    # v5.0: JRC should indicate NEW water for S4 (not established)
    s4_jrc_new = score_below(jrc_occurrence, spec.s4_jrc_occurrence_max, 20.0) if jrc_occurrence > 0 else 0.5

    s4_spectral = (s4_ndwi * 0.12 + s4_mndwi * 0.12 + s4_awei * 0.08
                   + s4_ndvi * 0.08 + s4_mmri * 0.06 + s4_vwd * 0.06
                   + s4_cwi * 0.12 + s4_lswi * 0.06
                   + s4_water_frac * 0.18
                   + s4_jrc_new * 0.12) * s4_ndbi_penalty

    # Shape scoring
    s4_compact = score_above(compactness, 0.06, 0.06)
    s4_elong = score_below(elongation, 25.0, 10.0)
    s4_shape = s4_compact * 0.50 + s4_elong * 0.50

    # v3.1: Reduced multiplicative penalty stacking — was destroying S4 scores
    is_river_shaped = (compactness < nwr.get("compactness_max", 0.04)
                       and elongation > nwr.get("elongation_min", 30.0))  # AND not OR
    river_penalty = 0.30 if (is_river_shaped and not is_aquaculture_geometry) else (0.70 if is_river_shaped else 1.0)
    geometry_penalty = 1.0 if is_aquaculture_geometry else 0.65
    terrain_penalty = 1.0 if (low_elevation >= 0.5 and slope <= 5.0) else 0.70

    # Aquaculture geometry bonus
    aquaculture_geom_bonus = 0.0
    if rectangularity > 0.25 and compactness > 0.10:
        aquaculture_geom_bonus = 0.15
    elif rectangularity > 0.15 and compactness > 0.06:
        aquaculture_geom_bonus = 0.08

    # SAR evidence
    s4_sar = 0.5
    if has_sar:
        s4_sar_vv = score_below(vv_mean, -14, 5.0)
        s4_sar_tex = score_below(vv_texture, 3.0, 2.0)
        s4_sar_rvi = score_below(rvi, 0.40, 0.15)
        s4_sar_hom = score_above(vv_homogeneity, 0.20, 0.15)
        s4_sar = (s4_sar_vv * 0.30 + s4_sar_tex * 0.25
                  + s4_sar_rvi * 0.20 + s4_sar_hom * 0.25)

    s4_edge = score_above(edge_density, 0.005, 0.02)

    s4_temporal = 0.5
    if prev_ndvi is not None and prev_mndwi is not None:
        ndvi_drop = prev_ndvi - ndvi
        mndwi_rise = mndwi - prev_mndwi
        if ndvi_drop > 0.05 and mndwi_rise > 0.05:
            s4_temporal = 1.0
        elif ndvi_drop > 0 or mndwi_rise > 0:
            s4_temporal = 0.6
    s4_break_support = max(
        recent_break_support,
        min(
            1.0,
            score_above(ccdc_ndvi_break_mag, 0.08, 0.12) * 0.55
            + score_above(ccdc_mndwi_break_mag, 0.06, 0.10) * 0.45
        )
    )
    s4_hydro_penalty = 0.50 if (
        tidal_exposure_proxy > tidal_penalty_threshold
        and hydro_connectivity > hydro_penalty_threshold
        and not is_aquaculture_geometry
    ) else 1.0

    s4_score = (
        s4_spectral * 0.30
        + s4_water_support * 0.10
        + s4_shape * 0.08
        + s4_sar * 0.15
        + s4_edge * 0.07
        + s4_temporal * 0.12
        + s4_break_support * 0.10
        + s4_ndti * 0.04
        + s4_turbidity * 0.04
    ) * max(0.35, river_penalty * geometry_penalty * terrain_penalty * s4_hydro_penalty) + aquaculture_geom_bonus
    if not in_mangrove_context:
        s4_score *= 0.70   # v3.1: relaxed from 0.55

    # -- S5: Operational Aquaculture Pond --
    # v5.0: JRC seasonality differentiation
    s5_ndwi = score_above(ndwi, spec.s5_ndwi_min, 0.15)
    s5_mndwi = score_above(mndwi, spec.s5_mndwi_min, 0.15)
    s5_ndvi = score_below(ndvi, spec.s5_ndvi_max, 0.10)
    s5_awei = score_above(awei, spec.s5_awei_min, 0.4)
    s5_mmri = score_above(mmri, 0.45, 0.15)
    s5_cwi = score_above(cwi, spec.s5_cwi_min, 0.3)
    s5_ndbi_penalty = 1.0 if ndbi < 0.1 else 0.2

    s5_water_frac = score_above(water_fraction, spec.s5_water_fraction_min, 0.25)
    s5_ndci = score_above(ndci, -0.05, 0.20)
    s5_water_support = min(
        1.0,
        (
            int(ndwi > spec.s5_ndwi_min)
            + int(mndwi > spec.s5_mndwi_min)
            + int(cwi > spec.s5_cwi_min)
            + int(awei > spec.s5_awei_min)
            + int(water_fraction > spec.s5_water_fraction_min)
        ) / 4.0
    )

    # v5.0: JRC should indicate ESTABLISHED water for S5
    s5_jrc_established = score_above(jrc_occurrence, spec.s5_jrc_occurrence_min, 20.0)
    s5_jrc_seasonal = score_above(jrc_seasonality, spec.s5_jrc_seasonality_min, 3.0)

    s5_spectral = (s5_ndwi * 0.10 + s5_mndwi * 0.10 + s5_ndvi * 0.08
                   + s5_awei * 0.08 + s5_mmri * 0.08 + s5_cwi * 0.16
                   + s5_water_frac * 0.15
                   + s5_jrc_established * 0.15
                   + s5_jrc_seasonal * 0.10) * s5_ndbi_penalty

    # SAR evidence with temporal stability
    s5_sar = 0.5
    if has_sar:
        s5_sar_vv = score_below(vv_mean, -16, 5.0)
        s5_homog = score_above(vv_homogeneity, 0.30, 0.15)
        s5_tex = score_below(vv_texture, 2.5, 1.5)
        s5_stable = score_below(vv_temporal_std, spec.s5_vv_temporal_std_max, 1.5)
        s5_rvi = score_below(rvi, 0.35, 0.15)
        s5_sar = (s5_sar_vv * 0.20 + s5_homog * 0.25
                  + s5_tex * 0.20 + s5_stable * 0.20 + s5_rvi * 0.15)
    s5_persistence = min(
        1.0,
        (
            score_above(water_persistence, 0.45, 0.25)
            + score_below(seasonal_water_entropy, 0.65, 0.35)
            + score_above(sar_water_persistence, 0.45, 0.25)
            + score_below(max(sar_seasonality, water_transition_frequency), 0.45, 0.35)
        ) / 4.0
    )
    s5_hydro_penalty = 0.60 if (
        tidal_exposure_proxy > tidal_penalty_threshold
        and rectangularity < 0.25
    ) else 1.0

    # Shape
    s5_rect = score_above(rectangularity, 0.20, 0.15)
    s5_slope = score_below(slope, 3.0, 2.0)
    s5_shape = s5_rect * 0.50 + s4_compact * 0.25 + s5_slope * 0.25

    # v10.0: Dedicated S5 temporal (no longer reuses s4_temporal)
    s5_temporal = 0.5
    if prev_ndvi is not None and prev_mndwi is not None:
        # For established ponds: water should be STABLE (not big changes)
        ndvi_stable = abs(ndvi - prev_ndvi) < 0.08
        mndwi_stable = abs(mndwi - prev_mndwi) < 0.10
        if ndvi_stable and mndwi_stable:
            s5_temporal = 0.85  # Stability = established
        elif prev_mndwi > 0 and mndwi > 0:
            s5_temporal = 0.70  # Persistent water
        else:
            s5_temporal = 0.35  # Unstable

    s5_score = (
        s5_spectral * 0.27
        + s5_water_support * 0.12
        + s5_shape * 0.10
        + s5_sar * 0.22
        + s5_temporal * 0.10
        + s5_persistence * 0.14
        + s5_ndci * 0.05
    ) * max(0.35, river_penalty * geometry_penalty * terrain_penalty * s5_hydro_penalty) + aquaculture_geom_bonus
    if not in_mangrove_context:
        s5_score *= 0.80   # v3.1: relaxed from 0.65
    if ccdc_recovery_direction > 0.5:
        s4_score *= 0.80
        s5_score *= 0.85

    # Strong rectangular water objects in mangrove context should not lose to
    # S1/S2 on tiny score differences. This protects real pond grids where the
    # mangrove prior remains high but the current object is clearly water.
    strong_water_indicator_count = (
        int(ndwi > spec.s4_ndwi_min)
        + int(mndwi > spec.s4_mndwi_min)
        + int(cwi > 0.05)
        + int(awei > spec.s4_awei_min)
        + int(water_fraction > (spec.s4_water_fraction_min - 0.05))
    )
    strong_rect_water = (
        is_aquaculture_geometry
        and not is_river_shape
        and ndvi < spec.s4_ndvi_max
        and strong_water_indicator_count >= 3
    )
    stable_pond_water = (
        water_persistence > 0.35
        or jrc_occurrence > spec.s4_jrc_occurrence_max
        or sar_water_persistence > 0.35
    )
    if strong_rect_water:
        s1_score *= 0.62
        s2_score *= 0.72
        s3_score *= 0.88
        s4_score += 0.12
        if stable_pond_water:
            s5_score += 0.14

    # v11.0: WATER EVIDENCE GUARD — prevent water ponds from getting S3
    # If the object has strong water spectral evidence, S3 is WRONG.
    # Cleared land does NOT have positive MNDWI/NDWI/CWI/AWEI.
    water_evidence_count = (
        int(ndwi > spec.s4_ndwi_min)
        + int(mndwi > spec.s4_mndwi_min)
        + int(cwi > 0.0)
        + int(awei > spec.s4_awei_min)
        + int(water_fraction > 0.20)
    )
    if water_evidence_count >= 2 and ndvi < spec.s4_ndvi_max:
        # This is water, not cleared land — heavy S3 suppression
        s3_score *= 0.35
        s4_score = max(s4_score, 0.55)  # Floor boost
        if jrc_occurrence > spec.s5_jrc_occurrence_min:
            s5_score = max(s5_score, 0.55)
    elif water_evidence_count >= 1 and ndvi < 0.15:
        # Some water evidence with very low vegetation — likely pond
        s3_score *= 0.55
        s4_score = max(s4_score, 0.45)

    # ============================================================
    # SELECT WINNING STAGE
    # ============================================================
    scores = {1: s1_score, 2: s2_score, 3: s3_score, 4: s4_score, 5: s5_score}
    pixel_support = {
        1: max(0.0, pixel_s1_fraction),
        2: max(0.0, pixel_s2_fraction),
        3: max(0.0, pixel_s3_fraction),
        4: max(0.0, pixel_s4_fraction),
        5: max(0.0, pixel_s5_fraction),
    }
    pixel_water_support = max(0.0, pixel_s4_fraction + pixel_s5_fraction)
    pixel_veg_support = max(0.0, pixel_s1_fraction + pixel_s2_fraction)

    if pixel_confidence_mean > 0.15:
        for stage_id in scores:
            scores[stage_id] = (
                scores[stage_id] * (0.78 + 0.32 * pixel_support[stage_id])
                + pixel_support[stage_id] * pixel_confidence_mean * 0.20
            )

        if pixel_water_support > 0.35:
            scores[1] *= 0.52
            scores[2] *= 0.60
            scores[3] *= 0.82
            scores[4] += 0.14 * pixel_s4_fraction * max(0.4, pixel_confidence_mean)
            scores[5] += 0.18 * pixel_s5_fraction * max(0.4, pixel_confidence_mean)

        if pixel_veg_support > 0.45 and pixel_water_support < 0.20:
            scores[4] *= 0.72
            scores[5] *= 0.62

    if cluster_neighbor_count >= 1 and is_aquaculture_geometry:
        scores[2] += 0.05 * cluster_recent_conversion_ratio
        scores[3] += 0.08 * cluster_recent_conversion_ratio
        scores[4] += 0.10 * cluster_recent_water_ratio
        scores[5] += 0.14 * cluster_recent_water_ratio
        if cluster_modal_stage in scores:
            scores[cluster_modal_stage] += 0.04 * min(cluster_neighbor_count, 5) / 5.0

    if previous_confirmed_stage in scores and match_score > 0.10:
        area_similarity = min(area_m2, previous_area_m2) / max(area_m2, previous_area_m2, 1.0)
        continuity_bonus = min(
            0.18,
            match_score * 0.15 + previous_stage_probability * 0.08 + area_similarity * 0.04
        )
        scores[previous_confirmed_stage] += continuity_bonus
        if previous_confirmed_stage < 5:
            scores[previous_confirmed_stage + 1] += continuity_bonus * (0.95 if previous_confirmed_stage >= 3 else 0.70)
        if previous_confirmed_stage == 3 and pixel_water_support > 0.25:
            scores[4] += 0.10
        if previous_confirmed_stage in [4, 5] and pixel_water_support > 0.30:
            scores[5] += 0.10
        if previous_confirmed_stage <= 2 and pixel_water_support < 0.25 and recent_break_support < 0.35:
            scores[4] *= 0.78
            scores[5] *= 0.60

    score_total = sum(max(score, 1e-6) for score in scores.values())
    probabilities = {
        str(stage_id): round(max(score, 1e-6) / score_total, 4)
        for stage_id, score in scores.items()
    }
    best_stage = max(scores, key=scores.get)
    best_score = scores[best_stage]
    sorted_scores = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    second_stage, second_score = sorted_scores[1]
    uncertainty_reasons = []
    if best_score < 0.42:
        uncertainty_reasons.append("low stage score")
    if (best_score - second_score) < getattr(config, "UNCERTAINTY", {}).get("min_margin", 0.12):
        uncertainty_reasons.append(f"close to S{second_stage}")
    if best_stage in [4, 5] and tidal_exposure_proxy > tidal_penalty_threshold:
        uncertainty_reasons.append("tidal ambiguity")
    if best_stage in [4, 5] and hydro_connectivity > hydro_penalty_threshold and not is_aquaculture_geometry:
        uncertainty_reasons.append("channel connectivity")
    pond_features["stage_scores"] = {str(stage_id): round(score, 4) for stage_id, score in scores.items()}
    pond_features["stage_probabilities"] = probabilities
    pond_features["uncertain"] = len(uncertainty_reasons) > 0
    pond_features["uncertainty_reason"] = "; ".join(uncertainty_reasons)
    pond_features["best_stage_score"] = round(best_score, 4)

    if best_score < 0.28:
        strong_object_water = (
            ndwi > spec.s4_ndwi_min
            and mndwi > spec.s4_mndwi_min
            and cwi > 0.05
            and ndvi < spec.s4_ndvi_max
            and ndbi < spec.ndbi_blocks_water_min
            and is_aquaculture_geometry
        )
        strong_pixel_water = (
            pixel_confidence_mean > 0.20
            and pixel_water_support > 0.35
            and ndvi < spec.s4_ndvi_max
            and is_aquaculture_geometry
        )
        if strong_object_water and water_fraction > (spec.s4_water_fraction_min - 0.05):
            return 5 if (
                jrc_occurrence > spec.s5_jrc_occurrence_min
                and jrc_seasonality > spec.s5_jrc_seasonality_min
            ) else 4
        if strong_pixel_water:
            return 5 if (
                pixel_s5_fraction >= pixel_s4_fraction
                and stable_pond_water
            ) else 4
        if ndvi >= spec.s1_ndvi_min and mndwi < -0.05 and cmri > spec.s1_cmri_min:
            return 1
        if (
            spec.s2_ndvi_min <= ndvi < spec.s2_ndvi_max
            and mndwi < -0.10
            and ndwi < 0.0
            and (ndvi_trend_slope < 0 or ndvi_cv > spec.s2_ndvi_cv_min)
        ):
            return 2
        if ndvi < spec.s3_ndvi_max and mndwi < 0.0 and ndwi < 0.0 and ndbi > spec.s3_ndbi_min:
            return 3
        return 0

    return best_stage


def compute_pond_confidence(pond_features, stage):
    """
    Multi-evidence confidence scorer (v5.0 — synced with m06 v6.0).
    JRC used as STABILITY CONFIDENCE LAYER (not stage promotion).
    """
    properties = pond_features.keys()
    has_sar = "vv_mean" in properties

    def safe_get(key, default):
        v = pond_features.get(key)
        if v is None:
            return default
        try:
            return float(v)
        except (TypeError, ValueError):
            return default

    spec = DEFAULT_STAGE_SPEC

    ndvi = safe_get("ndvi", 0.0)
    mndwi = safe_get("mndwi", 0.0)
    ndwi = safe_get("ndwi", 0.0)
    awei = safe_get("awei", 0.0)
    cwi = safe_get("cwi", mndwi + ndwi - ndvi)
    vv_mean = safe_get("vv_mean", -15.0) if has_sar else -15.0
    vv_homogeneity = safe_get("vv_homogeneity", 0.5) if has_sar else 0.5
    rectangularity = safe_get("rectangularity", 0.5)
    jrc_occurrence = safe_get("jrc_occurrence", 0.0)
    jrc_seasonality = safe_get("jrc_seasonality", 0.0)
    water_persistence = safe_get("water_persistence", 0.0)
    seasonal_water_entropy = safe_get("seasonal_water_entropy", 0.0)
    hydro_connectivity = safe_get("hydro_connectivity", 0.0)
    tidal_exposure_proxy = safe_get("tidal_exposure_proxy", 0.0)
    pixel_confidence_mean = safe_get("pixel_confidence_mean", 0.0)
    pixel_support = {
        1: safe_get("pixel_s1_fraction", 0.0),
        2: safe_get("pixel_s2_fraction", 0.0),
        3: safe_get("pixel_s3_fraction", 0.0),
        4: safe_get("pixel_s4_fraction", 0.0),
        5: safe_get("pixel_s5_fraction", 0.0),
    }
    match_score = safe_get("match_score", 0.0)
    is_aquaculture_geometry = rectangularity > 0.10   # v3.1: relaxed from 0.18

    def clamp(v):
        return max(0.0, min(1.0, v))

    # -- Optical confidence per stage --
    if stage == 1:
        opt = clamp((ndvi - 0.15) / 0.4)
    elif stage == 2:
        opt = clamp(1.0 - abs(ndvi - 0.25) / 0.2)
    elif stage == 3:
        opt = clamp((spec.s3_ndvi_max - ndvi) / 0.20) * clamp((spec.s3_mndwi_max - mndwi) / 0.15)
    elif stage == 4:
        opt = clamp((mndwi + 0.1) / 0.4) * clamp((0.30 - ndvi) / 0.30)
        if cwi > 0:
            opt = min(1.0, opt + 0.15)
        if awei > 0:
            opt = min(1.0, opt + 0.1)
    elif stage == 5:
        opt = clamp(mndwi / 0.4) * clamp(ndwi / 0.3)
        if cwi > 0.1:
            opt = min(1.0, opt + 0.15)
        if rectangularity > 0.3:
            opt = min(1.0, opt + 0.1)
    else:
        opt = 0.3

    # -- SAR confidence --
    sar = 0.5
    if has_sar:
        if stage in [4, 5]:
            sar = clamp((-14.0 - vv_mean) / 10.0)
            if vv_homogeneity > 0.3:
                sar = min(1.0, sar + 0.1)
        elif stage in [1, 2]:
            sar = clamp((vv_mean + 15.0) / 10.0)

    # -- Base confidence --
    confidence = opt * 0.55 + sar * 0.45

    # -- JRC stability layer -- CONFIDENCE BOOST ONLY --
    if stage in [4, 5]:
        if jrc_occurrence > 50 and jrc_seasonality > 8:
            confidence = min(1.0, confidence + 0.20)
        elif jrc_occurrence > 30:
            confidence = min(1.0, confidence + 0.10)
        if water_persistence > 0.45:
            confidence = min(1.0, confidence + 0.08)
        if seasonal_water_entropy > 0.70:
            confidence = confidence * 0.80

    # -- JRC false positive filter --
    if stage == 4 and jrc_occurrence < 10 and rectangularity < 0.25:
        confidence = confidence * 0.6

    if stage in [4, 5]:
        if not is_aquaculture_geometry:
            confidence = confidence * 0.75   # v3.1: relaxed from 0.55
        if ndwi < 0 or mndwi < 0:
            confidence = confidence * 0.55   # v3.1: relaxed from 0.35
        if tidal_exposure_proxy > getattr(config, "HYDROLOGY", {}).get("tidal_exposure_penalty_threshold", 0.55) and not is_aquaculture_geometry:
            confidence = confidence * 0.70   # v3.1: relaxed from 0.60
        if hydro_connectivity > getattr(config, "HYDROLOGY", {}).get("hydro_connectivity_penalty_threshold", 0.45) and rectangularity < 0.15:
            confidence = confidence * 0.75   # v3.1: relaxed from 0.70
    elif stage in [1, 2] and (ndwi > 0.0 or mndwi > -0.02):
        confidence = confidence * 0.40

    stage_probability = pond_features.get("stage_probabilities", {}).get(str(stage))
    if stage_probability is not None:
        try:
            confidence = confidence * 0.65 + float(stage_probability) * 0.35
        except Exception:
            pass
    confidence = confidence * 0.75 + pixel_support.get(stage, 0.0) * max(0.0, pixel_confidence_mean) * 0.25
    if match_score > 0.10:
        confidence = min(1.0, confidence + min(0.10, match_score * 0.10))

    # -- Natural water body penalty --
    nwr = getattr(config, "NATURAL_WATER_REJECTION", {})
    if stage in [4, 5]:
        if (jrc_occurrence > nwr.get("jrc_occurrence_min", 85)
                and jrc_seasonality > nwr.get("jrc_seasonality_min", 10)
                and not is_aquaculture_geometry):
            confidence = confidence * 0.50  # v3.1: relaxed from 0.3, only for non-pond shapes

    return confidence


def classify_pond_observation(pond_features):
    """
    Convenience wrapper that returns stage, confidence, probabilities, and
    uncertainty metadata in a single synchronized object.
    """
    stage = classify_pond_features(pond_features)
    confidence = compute_pond_confidence(pond_features, stage)
    pond_features["confidence"] = confidence
    return {
        "stage": stage,
        "confidence": confidence,
        "stage_probabilities": pond_features.get("stage_probabilities", {}),
        "stage_scores": pond_features.get("stage_scores", {}),
        "uncertain": pond_features.get("uncertain", False),
        "uncertainty_reason": pond_features.get("uncertainty_reason", ""),
        "best_stage_score": pond_features.get("best_stage_score"),
    }
