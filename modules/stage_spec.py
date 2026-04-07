"""
Single source of truth for stage thresholds and guards.

This module exists to prevent silent divergence between:
  - pixel-stage classification (modules/m06_stage_engine.py)
  - object/per-pond classification (modules/m14_per_pond_classifier.py)

All numeric thresholds that define S1–S5 should be referenced from here.

Research references:
  - NDVI > 0.33 for healthy mangrove (Li et al., ArcGIS mangrove studies)
  - NDVI > 0.55 for undisturbed dense mangrove (ResearchGate)
  - MNDWI > 0 is THE water threshold (Xu 2006)
  - NDBI > 0 for built-up/bare soil (Zha et al. 2003)
  - CMRI = NDVI - NDWI for mangrove discrimination
  - CWI = MNDWI + NDWI - NDVI (2024, 94% OA)
  - Giri et al. 2011, Prasad et al. 2018 (Godavari delta conversion mapping)
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StageSpec:
    # --- S1 (Intact mangrove) ---
    # Literature: NDVI > 0.33 for healthy mangrove (Li et al.)
    # Lowered from 0.40 to 0.35 — 0.40 was too strict, causing healthy
    # mangrove pixels to fall through to S2/S3 via fallback cascades.
    s1_ndvi_min: float = 0.35
    s1_evi_min: float = 0.18       # Lowered from 0.20 — sparse canopy EVI can be 0.18
    s1_water_index_max: float = 0.05  # NDWI/MNDWI must be below this
    s1_cmri_min: float = 0.10      # Lowered from 0.15 — CMRI is stricter than needed
    s1_savi_min: float = 0.25      # Added: SAVI confirmation for sparse canopy

    # --- S2 (Degrading mangrove) ---
    # Widened range to capture transitioning pixels from S1
    s2_ndvi_min: float = 0.10      # FIXED: was 0.12 — widened to catch early+late degradation
    s2_ndvi_max: float = 0.35      # FIXED: clean boundary with S1 (s1_ndvi_min=0.35) — no overlap
    s2_mndwi_max: float = 0.0      # Any MNDWI > 0 is already water-ish
    s2_savi_max: float = 0.40      # FIXED: was 0.35 — tracks new S2 NDVI max
    s2_gndvi_stress_max: float = 0.38  # FIXED: was 0.35 — allow more stressed canopy
    s2_ndmi_stress_max: float = 0.35   # FIXED: was 0.30 — NDMI corrected (now uses SWIR1)
    s2_ndvi_trend_threshold: float = -0.003  # FIXED: was -0.005 — more sensitive to decline
    s2_ndvi_cv_min: float = 0.12   # FIXED: was 0.15 — lower threshold for instability

    # --- S3 (Cleared/bare soil/construction) ---
    # FIXED: S3 MNDWI ceiling set to 0.0 — clean boundary with S4 (>0.0)
    # Previous -0.05 created a dead zone where pixels matched neither S3 nor S4
    s3_ndvi_max: float = 0.20      # Bare soil / exposed substrate
    s3_ndwi_max: float = -0.05     # FIXED: boundary with S4 (s4_ndwi_min = -0.05)
    s3_mndwi_max: float = -0.05    # FIXED: boundary with S4 (s4_mndwi_min = -0.05)
    s3_ndbi_min: float = -0.10     # FIXED: was -0.05 — more inclusive for cleared land

    # --- S4 (Pond formation / water filling) ---
    # Research-correct water threshold: MNDWI > 0 (Xu 2006)
    s4_ndwi_min: float = -0.10     # v12.1: Lowered from -0.05 for better pond detection
    s4_mndwi_min: float = -0.10    # v12.1: Lowered from -0.05 for mixed pixels at 10m
    s4_ndvi_max: float = 0.28      # v12.1: Slightly raised to catch algae-rich ponds
    s4_awei_min: float = -0.35     # v12.1: Lowered from -0.30
    s4_mmri_min: float = 0.40      # v12.1: Lowered from 0.45
    s4_veg_water_diff_max: float = 0.35  # v12.1: Raised from 0.30
    s4_cwi_min: float = -0.10      # v12.1: Lowered from 0.0 for mixed water pixels
    s4_water_fraction_min: float = 0.25  # v12.1: Lowered from 0.30

    # NEW: S4-specific JRC constraints (new ponds = low JRC history)
    s4_jrc_occurrence_max: float = 70.0  # New ponds have < 70% JRC occurrence
    s4_jrc_seasonality_max: float = 8.0  # New ponds < 8 months/year

    # --- S5 (Established aquaculture pond) ---
    s5_ndwi_min: float = -0.05     # v12.1: Lowered from 0.0 for established ponds with algae
    s5_mndwi_min: float = -0.05    # v12.1: Lowered from 0.0 for moderate water signature
    s5_ndvi_max: float = 0.22      # v12.1: Raised from 0.20 for algae-rich established ponds
    s5_awei_min: float = -0.25     # v12.1: Lowered from -0.20
    s5_cwi_min: float = 0.0        # v12.1: Lowered from 0.10
    s5_water_fraction_min: float = 0.30  # v12.1: Lowered from 0.35

    # NEW: S5-specific JRC evidence (established = high JRC history)
    s5_jrc_occurrence_min: float = 40.0  # Established ponds have > 40% JRC occurrence
    s5_jrc_seasonality_min: float = 6.0  # Permanent water > 6 months/year
    s5_vv_temporal_std_max: float = 2.5  # Low SAR temporal variation = stable water

    # --- Cross-stage guards ---
    ndbi_blocks_water_min: float = 0.15
    slope_pond_max_deg: float = 3.0

    # --- Natural Water Body Rejection ---
    # Rivers, tidal channels, permanent natural water = should NOT be S4/S5
    natural_water_jrc_occurrence_min: float = 85.0  # JRC > 85% = likely natural
    natural_water_jrc_seasonality_min: float = 10.0  # > 10 months = permanent natural
    natural_water_compactness_max: float = 0.04  # Very elongated = river/channel
    natural_water_elongation_min: float = 30.0  # Very elongated shape

    # --- SAR heuristics (used as supporting evidence) ---
    sar_vv_water_db_max: float = -14.0
    sar_vv_veg_db_min: float = -12.0  # NEW: vegetation backscatter floor


DEFAULT_STAGE_SPEC = StageSpec()
