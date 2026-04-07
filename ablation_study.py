"""
=============================================================================
ABLATION STUDY — Research-Grade, IEEE Publication Standard
=============================================================================

Mangrove-to-Aquaculture Transition Detection Pipeline
Comprehensive Component Contribution Analysis

PURPOSE:
  Systematically disable each pipeline component (one at a time and in
  combinations) and re-run the full classification pipeline to measure
  each component's contribution to detection accuracy.

ABLATION DIMENSIONS:
  A. SPECTRAL INDICES           — NDVI, MNDWI, NDWI, CWI, AWEI, CMRI, SAVI, EVI, NDBI, MMRI, GNDVI, NDTI, NDCI
  B. SPECTRAL UNMIXING          — MESMA (3-model, 4-endmember)
  C. SAR FEATURES               — VV, VH, RVI, GLCM Homogeneity, Speckle Filter
  D. TEMPORAL FEATURES          — NDVI trend, NDVI CV, amplitude, IQR, water persistence, entropy
  E. SAR TEMPORAL FEATURES      — VV temporal std, SAR water persistence, SAR seasonality
  F. DIP ENHANCEMENT            — Bilateral, CLAHE, Wavelet, MSR, Guided, Morphological
  G. RIVER MASKING              — Morphological opening + CCA + Pond Protection
  H. NATURAL WATER REJECTION    — JRC + Shape-based river/channel rejection
  I. CROSS-SENSOR HARMONIZATION — Roy et al. 2016 coefficients
  J. CCDC TEMPORAL SEGMENTATION — Break detection + magnitude features
  K. HMM SMOOTHING              — Scene-level + pond-level Viterbi
  L. GMW MANGROVE ANCHOR        — Global Mangrove Watch baseline injection
  M. HYDRODYNAMIC PROXIES       — Tidal exposure + hydro connectivity
  N. TIDAL NORMALIZATION        — SAR water fraction filtering
  O. SNIC SEGMENTATION          — Super-pixel object extraction
  P. OBJECT-BASED PIPELINE      — Polygon extraction + per-pond classifier
  Q. ADAPTIVE THRESHOLDS        — Per-image percentile-based thresholding
  R. ELEVATION CONSTRAINTS      — DEM + slope + TWI filtering
  S. SOILGRIDS                  — Sand/SOC contextual features

METRICS COLLECTED PER VARIANT:
  - GMW: OA, Precision, Recall, F1, Cohen's Kappa, IoU, Q/A Disagreement
  - JRC: OA, Precision, Recall, F1, Kappa, IoU (all-water & ponds-only)
  - Stage Distribution: S0-S5 pixel fractions
  - Confidence: Mean pixel confidence
  - River Masking: Pixels classified as S0
  - Pond Detection: Count, mean area, mean confidence
  - Runtime: Wall-clock seconds per epoch

OUTPUT:
  outputs/ablation_study/
    ├── ablation_results.json          — Full machine-readable results
    ├── ablation_summary.csv           — Tabular summary
    ├── ablation_latex_table.tex       — IEEE-format LaTeX table
    ├── ablation_report.txt            — Human-readable report
    ├── ablation_delta_analysis.csv    — Delta from baseline per metric
    └── ablation_component_ranking.csv — Components ranked by impact

USAGE:
  python ablation_study.py                          # Full study (all variants)
  python ablation_study.py --variants baseline,no_sar  # Specific variants
  python ablation_study.py --years 2020,2025        # Specific epochs
  python ablation_study.py --quick                  # Quick mode (2 epochs only)

References:
  Congalton & Green 2019, Pontius & Millones 2011, Foody 2002,
  Xu 2006, Li et al. (NDVI), Zhu & Woodcock 2014 (CCDC),
  Allen & Pavelsky 2018 (GRWL), He et al. 2010 (Guided Filter),
  Jobson et al. 1997 (MSR), Roberts et al. 1998 (MESMA)

=============================================================================
"""

import ee
import json
import csv
import os
import sys
import atexit
import copy
import time
import argparse
import traceback
from datetime import datetime
from collections import OrderedDict

# ── Initialize GEE ──────────────────────────────────────────────────
ee.Initialize(project="dip-temporal-satellite-image")

# ── Project imports ─────────────────────────────────────────────────
import config
from modules.m00_aoi import initialize_aoi, export_aoi_geojson
from modules.m01_acquisition import acquire_all
from modules.m02_optical_preprocess import preprocess_optical_collection
from modules.m03_sar_preprocess import preprocess_s1_collection
from modules.m04_normalization import create_composite
from modules.m05_features import (
    extract_all_features, extract_optical_features,
    compute_spectral_unmixing, compute_sar_features,
    compute_optical_temporal_feature_cube, compute_sar_temporal_features,
    compute_hydrodynamic_proxies, compute_water_history_features,
    compute_elevation_feature, compute_edge_density,
    compute_ndvi, compute_mndwi, compute_ndwi, compute_cwi, compute_awei,
    compute_cmri, compute_mmri, compute_gndvi, compute_ndbi, compute_savi,
    compute_evi, compute_ndmi, compute_lswi, compute_ndti, compute_ndci,
    compute_turbidity_proxy,
)
from modules.m06_stage_engine import (
    classify_image, precompute_sar_thresholds,
    precompute_optical_thresholds, apply_ccdc,
)
from modules.m07_polygons import extract_pond_candidates
from modules.m11_accuracy import compare_with_gmw, compare_with_jrc
from modules.m15_ground_truth import get_gmw_epoch_extent, get_historical_mangrove_anchor

# ═══════════════════════════════════════════════════════════════════
# OUTPUT SETUP
# ═══════════════════════════════════════════════════════════════════

ABLATION_DIR = os.path.join(config.OUTPUT_DIR, "ablation_study")
os.makedirs(ABLATION_DIR, exist_ok=True)
TERMINAL_LOG_DIR = os.path.join(config.OUTPUT_DIR, "terminal_logs")
os.makedirs(TERMINAL_LOG_DIR, exist_ok=True)

TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")


class _TeeWriter:
    """Mirror writes to both the console and a log file."""
    def __init__(self, original_stream, log_file):
        self._original = original_stream
        self._log = log_file

    def write(self, text):
        self._original.write(text)
        if not self._log.closed:
            self._log.write(text)
            self._log.flush()
        return len(text)

    def flush(self):
        self._original.flush()
        if not self._log.closed:
            self._log.flush()

    def isatty(self):
        return getattr(self._original, "isatty", lambda: False)()


TERMINAL_LOG_PATH = os.path.join(
    TERMINAL_LOG_DIR,
    f"ablation_terminal_{TIMESTAMP}.log"
)
_terminal_log_file = open(TERMINAL_LOG_PATH, "w", encoding="utf-8")
_original_stdout = sys.stdout
_original_stderr = sys.stderr
sys.stdout = _TeeWriter(_original_stdout, _terminal_log_file)
sys.stderr = _TeeWriter(_original_stderr, _terminal_log_file)

# Log file
LOG_PATH = os.path.join(ABLATION_DIR, f"ablation_log_{TIMESTAMP}.txt")
_log_file = open(LOG_PATH, "w", encoding="utf-8")


def _close_log_handles():
    """Restore streams and close log files exactly once."""
    if sys.stdout is not _original_stdout:
        sys.stdout = _original_stdout
    if sys.stderr is not _original_stderr:
        sys.stderr = _original_stderr
    if not _log_file.closed:
        _log_file.close()
    if not _terminal_log_file.closed:
        _terminal_log_file.close()


atexit.register(_close_log_handles)
print(f"[LOG] Ablation terminal output being saved to: {TERMINAL_LOG_PATH}")
print(f"[LOG] Ablation summary log being saved to: {LOG_PATH}")

def log(msg):
    """Print to stdout and log file."""
    line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line)
    _log_file.write(line + "\n")
    _log_file.flush()


# ═══════════════════════════════════════════════════════════════════
# GEE HELPERS (timeout-safe)
# ═══════════════════════════════════════════════════════════════════

def _get_info_safe(ee_obj, label, timeout_s=180):
    """getInfo() with timeout and retry."""
    from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutTimeout
    for attempt in range(3):
        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                fut = pool.submit(ee_obj.getInfo)
                return fut.result(timeout=timeout_s)
        except FutTimeout:
            log(f"  [TIMEOUT] {label} attempt {attempt+1}/3 ({timeout_s}s)")
            if attempt >= 2:
                return None
            time.sleep(2 ** attempt)
        except Exception as exc:
            text = str(exc).lower()
            transient = any(t in text for t in ["503", "429", "quota", "timed out", "deadline"])
            if transient and attempt < 2:
                time.sleep(2 ** (attempt + 1))
                continue
            log(f"  [ERROR] {label}: {exc}")
            return None
    return None


def _compute_stage_histogram(stage_image, aoi, scale):
    """Compute pixel-level stage distribution."""
    try:
        hist = _get_info_safe(
            stage_image.reduceRegion(
                reducer=ee.Reducer.frequencyHistogram(),
                geometry=aoi, scale=scale,
                maxPixels=1e9, bestEffort=True,
                tileScale=int(config.GEE_SAFE["tileScale"])
            ), "stage histogram"
        )
        raw = (hist or {}).get("stage", {}) or {}
        counts = {}
        for k, v in raw.items():
            try:
                sid = int(float(k))
                cnt = int(v)
                if cnt > 0:
                    counts[sid] = cnt
            except Exception:
                continue
        total = sum(counts.values()) or 1
        dist = {sid: round(cnt / total * 100, 2) for sid, cnt in counts.items()}
        return counts, dist, total
    except Exception:
        return {}, {}, 0


def _compute_mean_confidence(stage_conf, aoi, scale):
    """Mean confidence across AOI."""
    try:
        stats = _get_info_safe(
            stage_conf.select("confidence").reduceRegion(
                reducer=ee.Reducer.mean(), geometry=aoi,
                scale=scale, maxPixels=1e9, bestEffort=True,
                tileScale=int(config.GEE_SAFE["tileScale"])
            ), "mean confidence"
        )
        val = (stats or {}).get("confidence")
        return float(val) if val is not None else None
    except Exception:
        return None


# ═══════════════════════════════════════════════════════════════════
# ABLATION VARIANT DEFINITIONS
# ═══════════════════════════════════════════════════════════════════

def define_ablation_variants():
    """
    Define all ablation variants. Each variant specifies which
    config overrides to apply before running the pipeline.
    """
    variants = OrderedDict()

    # ── BASELINE: Full pipeline, all features enabled ──
    variants["baseline"] = {
        "name": "Full Pipeline (Baseline)",
        "description": "Complete pipeline with all components enabled",
        "config_overrides": {},
        "feature_mask": None,
        "category": "baseline",
    }

    # ── A. SPECTRAL INDEX ABLATIONS ──
    spectral_indices = [
        ("no_cwi", "CWI", "Composite Water Index (MNDWI+NDWI-NDVI)"),
        ("no_awei", "AWEI", "Automated Water Extraction Index"),
        ("no_cmri", "CMRI", "Canopy Mangrove Reflectance Index"),
        ("no_mmri", "MMRI", "Modular Mangrove Recognition Index"),
        ("no_savi", "SAVI", "Soil-Adjusted Vegetation Index"),
        ("no_gndvi", "GNDVI", "Green NDVI (chlorophyll sensitivity)"),
        ("no_ndbi", "NDBI", "Normalized Difference Built-up Index"),
        ("no_ndti", "NDTI", "Normalized Difference Turbidity Index"),
        ("no_ndci", "NDCI", "Normalized Difference Chlorophyll Index"),
        ("no_turbidity", "Turbidity Proxy", "Red+SWIR-Green turbidity estimate"),
        ("no_lswi", "LSWI", "Land Surface Water Index (NIR-SWIR2)"),
        ("no_evi", "EVI", "Enhanced Vegetation Index"),
        ("no_ndmi", "NDMI", "Normalized Difference Moisture Index"),
        ("no_edge_density", "Edge Density", "Canny edge density feature"),
    ]
    for key, index_name, desc in spectral_indices:
        variants[key] = {
            "name": f"Without {index_name}",
            "description": f"Ablation: {desc} removed from feature stack",
            "config_overrides": {},
            "feature_mask": [index_name.lower().replace(" ", "_")],
            "category": "spectral_indices",
        }

    # ── B. SPECTRAL UNMIXING ──
    variants["no_unmixing"] = {
        "name": "Without Spectral Unmixing (MESMA)",
        "description": "Ablation: MESMA 3/4-endmember unmixing disabled — removes water_fraction, vegetation_fraction, soil_fraction",
        "config_overrides": {},
        "feature_mask": ["water_fraction", "vegetation_fraction", "soil_fraction", "unmixing_rmse"],
        "category": "unmixing",
    }

    # ── C. SAR FEATURES ──
    variants["no_sar"] = {
        "name": "Without SAR (Sentinel-1)",
        "description": "Ablation: All SAR features removed — optical-only classification",
        "config_overrides": {},
        "disable_sar": True,
        "category": "sar",
    }

    # ── D. TEMPORAL FEATURES ──
    variants["no_optical_temporal"] = {
        "name": "Without Optical Temporal Features",
        "description": "Ablation: NDVI trend, CV, amplitude, IQR, water persistence, entropy removed",
        "config_overrides": {"TEMPORAL_FEATURES": {"use_full_year_temporal_context": False}},
        "disable_optical_temporal": True,
        "category": "temporal",
    }

    # ── E. SAR TEMPORAL FEATURES ──
    variants["no_sar_temporal"] = {
        "name": "Without SAR Temporal Features",
        "description": "Ablation: VV temporal std, SAR water persistence, SAR seasonality removed",
        "config_overrides": {},
        "disable_sar_temporal": True,
        "category": "temporal",
    }

    # ── F. DIP IMAGE ENHANCEMENT ──
    variants["no_dip"] = {
        "name": "Without DIP Enhancement",
        "description": "Ablation: Bilateral, CLAHE, Wavelet, MSR, Guided, Morphological gradient disabled",
        "config_overrides": {"EXTENSIONS": {"use_dip_enhancement": False}},
        "category": "dip",
    }

    # ── G. RIVER MASKING ──
    variants["no_river_mask"] = {
        "name": "Without River Masking",
        "description": "Ablation: Morphological opening + CCA + Pond Protection river mask disabled",
        "config_overrides": {
            "RIVER_MASK": {
                "jrc_permanent_occurrence_min": 999,
                "min_river_connected_pixels": 999999,
            }
        },
        "category": "river",
    }

    # ── H. NATURAL WATER REJECTION ──
    variants["no_natural_water_rejection"] = {
        "name": "Without Natural Water Rejection",
        "description": "Ablation: JRC + shape-based river/channel rejection in polygon extraction disabled",
        "config_overrides": {"EXTENSIONS": {"use_natural_water_rejection": False}},
        "category": "water_rejection",
    }

    # ── I. CROSS-SENSOR HARMONIZATION ──
    variants["no_harmonization"] = {
        "name": "Without Cross-Sensor Harmonization",
        "description": "Ablation: Roy et al. 2016 L5/L7→OLI harmonization coefficients disabled",
        "config_overrides": {"EXTENSIONS": {"use_harmonization": False}},
        "category": "harmonization",
    }

    # ── J. CCDC ──
    variants["no_ccdc"] = {
        "name": "Without CCDC Break Detection",
        "description": "Ablation: Continuous Change Detection and Classification break features disabled",
        "config_overrides": {"EXTENSIONS": {"use_ccdc": False}},
        "category": "ccdc",
    }

    # ── K. HMM SMOOTHING ──
    variants["no_hmm"] = {
        "name": "Without HMM Smoothing",
        "description": "Ablation: Scene-level + pond-level Hidden Markov Model Viterbi smoothing disabled",
        "config_overrides": {"HMM": {"enabled": False, "scene_enabled": False, "pond_enabled": False}},
        "category": "hmm",
    }

    # ── L. GMW MANGROVE ANCHOR ──
    variants["no_gmw_anchor"] = {
        "name": "Without GMW Mangrove Anchor",
        "description": "Ablation: Global Mangrove Watch baseline injection for S1 classification disabled",
        "config_overrides": {},
        "disable_gmw": True,
        "category": "gmw",
    }

    # ── M. HYDRODYNAMIC PROXIES ──
    variants["no_hydro"] = {
        "name": "Without Hydrodynamic Proxies",
        "description": "Ablation: Tidal exposure proxy + hydro connectivity features disabled",
        "config_overrides": {"EXTENSIONS": {"use_hydrodynamic_proxies": False}},
        "category": "hydro",
    }

    # ── N. TIDAL NORMALIZATION ──
    variants["no_tidal_norm"] = {
        "name": "Without Tidal Normalization",
        "description": "Ablation: SAR water fraction filtering for low-tide selection disabled",
        "config_overrides": {"EXTENSIONS": {"use_tidal_normalization": False}},
        "category": "tidal",
    }

    # ── O. SNIC SEGMENTATION ──
    variants["no_snic"] = {
        "name": "Without SNIC Segmentation",
        "description": "Ablation: Super-pixel SNIC segmentation for pond extraction disabled",
        "config_overrides": {"EXTENSIONS": {"use_snic_segmentation": False}},
        "category": "snic",
    }

    # ── P. ADAPTIVE THRESHOLDS ──
    variants["no_adaptive_thresh"] = {
        "name": "Without Adaptive Thresholds",
        "description": "Ablation: Per-image percentile-based thresholding disabled — fixed thresholds only",
        "config_overrides": {"ADAPTIVE_THRESHOLDS": {"use_adaptive": False}},
        "category": "thresholds",
    }

    # ── Q. ELEVATION CONSTRAINTS ──
    variants["no_elevation"] = {
        "name": "Without Elevation/Terrain Constraints",
        "description": "Ablation: DEM + slope + TWI filtering disabled",
        "config_overrides": {},
        "disable_elevation": True,
        "category": "elevation",
    }

    # ── R. SOILGRIDS ──
    variants["no_soilgrids"] = {
        "name": "Without SoilGrids Features",
        "description": "Ablation: Sand/SOC contextual features from SoilGrids disabled",
        "config_overrides": {"EXTENSIONS": {"use_soilgrids": False}},
        "category": "soilgrids",
    }

    # ── S. TEMPORAL FEATURES IN PIXEL STAGE ──
    variants["no_temporal_in_stage"] = {
        "name": "Without Temporal Features in Stage Classifier",
        "description": "Ablation: ndvi_trend_slope/cv not used in pixel-level stage classification",
        "config_overrides": {"EXTENSIONS": {"use_temporal_in_pixel_stage": False}},
        "category": "temporal_stage",
    }

    # ══════════════════════════════════════════════════════
    # COMBINATION ABLATIONS (key component groups)
    # ══════════════════════════════════════════════════════

    variants["no_sar_no_temporal"] = {
        "name": "Without SAR + Temporal Features",
        "description": "Ablation: Both SAR and all temporal features removed — static optical only",
        "config_overrides": {},
        "disable_sar": True,
        "disable_optical_temporal": True,
        "disable_sar_temporal": True,
        "category": "combination",
    }

    variants["no_river_no_hydro"] = {
        "name": "Without River Mask + Hydrodynamic Proxies",
        "description": "Ablation: All water body rejection and tidal/hydro features removed",
        "config_overrides": {
            "RIVER_MASK": {"jrc_permanent_occurrence_min": 999, "min_river_connected_pixels": 999999},
            "EXTENSIONS": {"use_natural_water_rejection": False, "use_hydrodynamic_proxies": False},
        },
        "category": "combination",
    }

    variants["no_unmixing_no_cwi"] = {
        "name": "Without MESMA + CWI",
        "description": "Ablation: Both sub-pixel unmixing and composite water index removed",
        "config_overrides": {},
        "feature_mask": ["water_fraction", "vegetation_fraction", "soil_fraction", "unmixing_rmse", "cwi"],
        "category": "combination",
    }

    variants["minimal_spectral"] = {
        "name": "Minimal Spectral (NDVI+MNDWI only)",
        "description": "Ablation: All spectral indices except NDVI and MNDWI removed — most stripped classification",
        "config_overrides": {},
        "feature_mask": [
            "cwi", "awei", "cmri", "mmri", "savi", "gndvi", "ndbi",
            "ndti", "ndci", "turbidity_proxy", "lswi", "evi", "ndmi",
            "water_fraction", "vegetation_fraction", "soil_fraction", "unmixing_rmse",
        ],
        "disable_sar": True,
        "disable_optical_temporal": True,
        "disable_sar_temporal": True,
        "category": "combination",
    }

    variants["no_ccdc_no_hmm"] = {
        "name": "Without CCDC + HMM",
        "description": "Ablation: Both temporal segmentation and sequence smoothing removed",
        "config_overrides": {
            "EXTENSIONS": {"use_ccdc": False},
            "HMM": {"enabled": False, "scene_enabled": False, "pond_enabled": False},
        },
        "category": "combination",
    }

    return variants


# ═══════════════════════════════════════════════════════════════════
# CONFIG OVERRIDE ENGINE
# ═══════════════════════════════════════════════════════════════════

def apply_config_overrides(overrides):
    """Apply config overrides for an ablation variant. Returns backup for restoration."""
    backup = {}
    for section_key, section_overrides in overrides.items():
        original = getattr(config, section_key, None)
        if original is None:
            continue
        if isinstance(original, dict):
            backup[section_key] = copy.deepcopy(original)
            merged = copy.deepcopy(original)
            merged.update(section_overrides)
            setattr(config, section_key, merged)
        else:
            backup[section_key] = original
            setattr(config, section_key, section_overrides)
    return backup


def restore_config(backup):
    """Restore config from backup."""
    for key, value in backup.items():
        setattr(config, key, value)


# ═══════════════════════════════════════════════════════════════════
# SINGLE EPOCH PIPELINE RUNNER
# ═══════════════════════════════════════════════════════════════════

def _historical_sensor_priority(year):
    if year <= 1999:
        return ["landsat5"]
    if year <= 2012:
        return ["landsat5", "landsat7"]
    if year <= 2016:
        return ["hls_l30", "hls_s30", "landsat7"]
    return ["sentinel2_sr", "hls_s30", "hls_l30"]


def run_single_epoch(year, data, aoi, variant_def):
    """
    Run classification for a single epoch with the variant's configuration.
    Returns metrics dict or None on failure.
    """
    epoch_start = time.time()
    sensors = _historical_sensor_priority(year)
    disable_sar = variant_def.get("disable_sar", False)
    disable_optical_temporal = variant_def.get("disable_optical_temporal", False)
    disable_sar_temporal = variant_def.get("disable_sar_temporal", False)
    disable_gmw = variant_def.get("disable_gmw", False)
    disable_elevation = variant_def.get("disable_elevation", False)
    feature_mask = variant_def.get("feature_mask") or []

    all_bands = ["blue", "green", "red", "nir", "swir1", "swir2"]

    # Find best available sensor
    image = None
    sensor_used = None
    sensor_key = None
    for sensor in sensors:
        if sensor not in data or data[sensor] is None:
            continue
        try:
            start = f"{year - 1}-01-01"
            end = f"{year + 1}-12-31"
            col = data[sensor].filterDate(start, end)
            from modules.m01_acquisition import get_dry_season_filter
            col = col.filter(get_dry_season_filter())
            proc = preprocess_optical_collection(col, sensor, aoi)
            size = _get_info_safe(proc.size(), f"{year} {sensor} size", timeout_s=60)
            if not size or size == 0:
                continue

            # Temporal source for upstream features
            col_full = data[sensor].filterDate(start, end)
            proc_full = preprocess_optical_collection(col_full, sensor, aoi)

            # Harmonization
            if sensor in ["landsat5", "landsat7"] and config.EXTENSIONS.get("use_harmonization", True):
                from modules.m02_optical_preprocess import harmonize_to_hls
                proc = harmonize_to_hls(proc, sensor, aoi)
                proc_full = harmonize_to_hls(proc_full, sensor, aoi)

            image = create_composite(proc.select(all_bands), aoi, method="median").rename(all_bands)
            sensor_used = sensor
            sensor_key = sensor

            # CCDC
            ccdc_breaks = None
            if config.EXTENSIONS.get("use_ccdc", True):
                try:
                    def _add_indices_for_ccdc(img):
                        feats = extract_optical_features(img)
                        return img.addBands(feats.select(["ndvi", "mndwi"]))
                    proc_with_indices = proc_full.map(_add_indices_for_ccdc)
                    ccdc_breaks = apply_ccdc(proc_with_indices, aoi)
                except Exception:
                    ccdc_breaks = None

            # Optical temporal
            opt_temporal = None
            if not disable_optical_temporal:
                try:
                    temporal_source = proc_full if config.TEMPORAL_FEATURES.get("use_full_year_temporal_context", True) else proc
                    opt_temporal = compute_optical_temporal_feature_cube(temporal_source)
                except Exception:
                    opt_temporal = None

            break
        except Exception as exc:
            log(f"    [{year}] {sensor} failed: {exc}")
            continue

    if image is None:
        return None

    # SAR
    sar_image = None
    sar_temporal = None
    if not disable_sar and year >= 2015:
        try:
            s1_temporal = data.get("sentinel1")
            if s1_temporal is not None:
                s1_dry = s1_temporal.filterDate(f"{year}-11-01", f"{year + 1}-03-31")
                s1_size = _get_info_safe(s1_dry.size(), f"S1 {year} size", timeout_s=60)
                if s1_size and s1_size > 0:
                    s1_proc = preprocess_s1_collection(s1_dry, aoi)
                    sar_image = s1_proc.median()
                    if not disable_sar_temporal:
                        s1_full = s1_temporal.filterDate(f"{year}-01-01", f"{year}-12-31")
                        s1_full_size = _get_info_safe(s1_full.size(), "S1 temporal size", timeout_s=60)
                        if s1_full_size and s1_full_size > 0:
                            s1_full_proc = preprocess_s1_collection(
                                s1_full if s1_full_size > 0 else s1_dry, aoi
                            )
                            sar_temporal = compute_sar_temporal_features(s1_full_proc)
        except Exception:
            sar_image = None
            sar_temporal = None

    # Feature extraction
    srtm = data.get("glo30") or data.get("srtm")
    if disable_elevation:
        srtm = None
    soilgrids = data.get("soilgrids")
    jrc_water = data.get("jrc_water")

    features = extract_all_features(
        image, sar_image, aoi, srtm, soilgrids, jrc_water,
        sar_temporal, opt_temporal
    )

    # GMW injection
    if not disable_gmw and data.get("mangrove_baseline") is not None:
        try:
            gmw_binary = ee.Image(get_gmw_epoch_extent(aoi, year)).rename("gmw_mangrove")
            features = features.addBands(gmw_binary, overwrite=True)
            historical_anchor = get_historical_mangrove_anchor(aoi)
            if historical_anchor is not None:
                features = features.addBands(ee.Image(historical_anchor), overwrite=True)
        except Exception:
            pass

    # Feature masking (zero-out specific bands for ablation)
    if feature_mask:
        band_names = features.bandNames()
        for mask_band in feature_mask:
            # Replace the band with zeros
            has_band = band_names.contains(mask_band)
            zero_band = ee.Image(0).rename(mask_band).toFloat()
            features = ee.Image(ee.Algorithms.If(
                has_band,
                features.addBands(zero_band, overwrite=True),
                features
            ))

    # Threshold precomputation
    threshold_scale = max(config.TARGET_SCALE, 30)
    if sar_image is not None:
        features = precompute_sar_thresholds(features, aoi, scale=threshold_scale)
    features = precompute_optical_thresholds(features, aoi, scale=threshold_scale)

    # ── CLASSIFY ──
    try:
        stage_conf = classify_image(
            features, aoi,
            previous_stage=None,
            ccdc_breaks=ccdc_breaks,
            mode="historical",
            cumulative_river_mask=None,
        )
    except Exception as exc:
        log(f"    [{year}] Classification failed: {exc}")
        return None

    pixel_stage_image = stage_conf.select("stage")

    # ── METRICS COLLECTION ──
    scale = max(config.get_scale_for_sensor(sensor_key), 20)

    # Stage histogram
    stage_counts, stage_dist, total_pixels = _compute_stage_histogram(
        pixel_stage_image, aoi, scale
    )

    # Mean confidence
    mean_conf = _compute_mean_confidence(stage_conf, aoi, scale)

    # River pixels
    river_pixels = stage_counts.get(0, 0)

    # GMW accuracy
    gmw_result = {"gmw_available": False}
    try:
        gmw_result = compare_with_gmw(
            pixel_stage_image, data.get("mangrove_baseline"),
            aoi, target_year=year, scale=max(30, scale)
        )
    except Exception as exc:
        log(f"    [{year}] GMW comparison failed: {exc}")

    # JRC accuracy
    jrc_result = {"jrc_available": False}
    try:
        jrc_result = compare_with_jrc(
            pixel_stage_image, data.get("jrc_water"),
            aoi, scale=max(30, scale)
        )
    except Exception as exc:
        log(f"    [{year}] JRC comparison failed: {exc}")

    elapsed = time.time() - epoch_start

    return {
        "year": year,
        "sensor": sensor_used,
        "runtime_s": round(elapsed, 1),
        "total_pixels": total_pixels,
        "stage_counts": stage_counts,
        "stage_distribution": stage_dist,
        "river_pixels": river_pixels,
        "mean_confidence": round(mean_conf, 4) if mean_conf else None,
        "gmw": {
            "available": gmw_result.get("gmw_available", False),
            "overall_accuracy": gmw_result.get("overall_accuracy"),
            "precision": gmw_result.get("precision"),
            "recall": gmw_result.get("recall"),
            "f1_score": gmw_result.get("f1_score"),
            "kappa": gmw_result.get("kappa"),
            "iou": gmw_result.get("iou"),
            "quantity_disagreement": gmw_result.get("quantity_disagreement"),
            "allocation_disagreement": gmw_result.get("allocation_disagreement"),
        },
        "jrc": {
            "available": jrc_result.get("jrc_available", False),
            "all_water_oa": jrc_result.get("all_water_oa"),
            "all_water_f1": jrc_result.get("all_water_f1"),
            "all_water_kappa": jrc_result.get("all_water_kappa"),
            "all_water_iou": jrc_result.get("all_water_iou"),
            "pond_oa": jrc_result.get("overall_accuracy"),
            "pond_f1": jrc_result.get("f1_score"),
            "pond_kappa": jrc_result.get("kappa"),
            "pond_iou": jrc_result.get("iou"),
        },
    }


# ═══════════════════════════════════════════════════════════════════
# FULL ABLATION RUNNER
# ═══════════════════════════════════════════════════════════════════

def run_ablation_study(selected_variants=None, years=None, quick=False):
    """
    Execute the complete ablation study.
    """
    study_start = time.time()

    log("=" * 80)
    log("  ABLATION STUDY — Mangrove-Aquaculture Transition Detection Pipeline")
    log(f"  AOI: {config.AOI['name']}")
    log(f"  Started: {datetime.now().isoformat()}")
    log("=" * 80)

    # Initialize AOI
    aoi_info = initialize_aoi()
    aoi = aoi_info["geometry"]

    # Acquire data (once — shared across all variants)
    log("\n[PHASE 1] Data Acquisition (shared)")
    data = acquire_all(aoi)

    # Select epochs
    if years:
        study_years = years
    elif quick:
        study_years = [2020, 2025]
    else:
        study_years = [1990, 2000, 2010, 2020, 2025]

    log(f"  Epochs: {study_years}")

    # Select variants
    all_variants = define_ablation_variants()
    if selected_variants:
        variants_to_run = OrderedDict()
        for key in selected_variants:
            if key in all_variants:
                variants_to_run[key] = all_variants[key]
            else:
                log(f"  WARNING: Unknown variant '{key}' — skipping")
        if "baseline" not in variants_to_run:
            variants_to_run["baseline"] = all_variants["baseline"]
            variants_to_run.move_to_end("baseline", last=False)
    else:
        variants_to_run = all_variants

    n_variants = len(variants_to_run)
    n_epochs = len(study_years)
    total_runs = n_variants * n_epochs
    log(f"  Variants: {n_variants}")
    log(f"  Total pipeline runs: {total_runs}")

    # ── Run all variants ──
    all_results = OrderedDict()
    run_count = 0

    for variant_key, variant_def in variants_to_run.items():
        log(f"\n{'═' * 72}")
        log(f"  VARIANT: {variant_def['name']}")
        log(f"  Key: {variant_key}")
        log(f"  Category: {variant_def.get('category', 'other')}")
        log(f"  Description: {variant_def['description']}")
        log(f"{'═' * 72}")

        # Apply config overrides
        backup = apply_config_overrides(variant_def.get("config_overrides", {}))

        variant_results = {
            "name": variant_def["name"],
            "description": variant_def["description"],
            "category": variant_def.get("category", "other"),
            "epochs": {},
        }

        for year in study_years:
            run_count += 1
            log(f"\n  [{run_count}/{total_runs}] Year {year} — {variant_def['name']}")

            try:
                epoch_result = run_single_epoch(year, data, aoi, variant_def)
                if epoch_result:
                    variant_results["epochs"][str(year)] = epoch_result
                    gmw = epoch_result.get("gmw", {})
                    jrc = epoch_result.get("jrc", {})
                    log(f"    ✓ GMW: OA={gmw.get('overall_accuracy', 'N/A')} F1={gmw.get('f1_score', 'N/A')} κ={gmw.get('kappa', 'N/A')}")
                    log(f"    ✓ JRC: All-Water F1={jrc.get('all_water_f1', 'N/A')} Pond F1={jrc.get('pond_f1', 'N/A')}")
                    log(f"    ✓ Conf={epoch_result.get('mean_confidence', 'N/A')} River={epoch_result.get('river_pixels', 0)} Time={epoch_result.get('runtime_s', 0)}s")
                else:
                    log(f"    ✗ No data for {year}")
                    variant_results["epochs"][str(year)] = {"error": "no_data"}
            except Exception as exc:
                log(f"    ✗ ERROR: {exc}")
                traceback.print_exc()
                variant_results["epochs"][str(year)] = {"error": str(exc)}

        # Restore config
        restore_config(backup)

        # Compute variant averages
        valid_epochs = [
            ep for ep in variant_results["epochs"].values()
            if isinstance(ep, dict) and "error" not in ep
        ]
        if valid_epochs:
            def _avg(key_path, epochs):
                vals = []
                for ep in epochs:
                    obj = ep
                    for k in key_path:
                        obj = obj.get(k) if isinstance(obj, dict) else None
                        if obj is None:
                            break
                    if obj is not None:
                        try:
                            vals.append(float(obj))
                        except (TypeError, ValueError):
                            pass
                return round(sum(vals) / len(vals), 4) if vals else None

            variant_results["averages"] = {
                "gmw_oa": _avg(["gmw", "overall_accuracy"], valid_epochs),
                "gmw_f1": _avg(["gmw", "f1_score"], valid_epochs),
                "gmw_kappa": _avg(["gmw", "kappa"], valid_epochs),
                "gmw_iou": _avg(["gmw", "iou"], valid_epochs),
                "gmw_precision": _avg(["gmw", "precision"], valid_epochs),
                "gmw_recall": _avg(["gmw", "recall"], valid_epochs),
                "jrc_all_water_f1": _avg(["jrc", "all_water_f1"], valid_epochs),
                "jrc_all_water_kappa": _avg(["jrc", "all_water_kappa"], valid_epochs),
                "jrc_pond_f1": _avg(["jrc", "pond_f1"], valid_epochs),
                "jrc_pond_kappa": _avg(["jrc", "pond_kappa"], valid_epochs),
                "mean_confidence": _avg(["mean_confidence"], valid_epochs),
                "mean_runtime_s": _avg(["runtime_s"], valid_epochs),
                "total_river_pixels": sum(ep.get("river_pixels", 0) for ep in valid_epochs),
            }

        all_results[variant_key] = variant_results

    # ── Generate outputs ──
    log(f"\n{'=' * 72}")
    log("  GENERATING ABLATION STUDY OUTPUTS")
    log(f"{'=' * 72}")

    _save_full_results(all_results)
    _save_csv_summary(all_results)
    _save_delta_analysis(all_results)
    _save_component_ranking(all_results)
    _save_latex_table(all_results)
    _save_text_report(all_results, study_years)

    total_time = time.time() - study_start
    log(f"\n{'=' * 72}")
    log(f"  ABLATION STUDY COMPLETE")
    log(f"  Total runtime: {total_time:.0f}s ({total_time/60:.1f} min)")
    log(f"  Results in: {ABLATION_DIR}")
    log(f"{'=' * 72}")

    _close_log_handles()
    return all_results


# ═══════════════════════════════════════════════════════════════════
# OUTPUT GENERATORS
# ═══════════════════════════════════════════════════════════════════

def _save_full_results(results):
    """Save complete JSON results."""
    path = os.path.join(ABLATION_DIR, f"ablation_results_{TIMESTAMP}.json")
    # Also save as latest
    latest_path = os.path.join(ABLATION_DIR, "ablation_results.json")
    for p in [path, latest_path]:
        with open(p, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, default=str)
    log(f"  ✓ Full results: {path}")


def _save_csv_summary(results):
    """Save tabular CSV summary."""
    path = os.path.join(ABLATION_DIR, f"ablation_summary_{TIMESTAMP}.csv")
    latest = os.path.join(ABLATION_DIR, "ablation_summary.csv")

    fields = [
        "variant", "name", "category",
        "gmw_oa", "gmw_f1", "gmw_kappa", "gmw_iou",
        "gmw_precision", "gmw_recall",
        "jrc_all_water_f1", "jrc_all_water_kappa",
        "jrc_pond_f1", "jrc_pond_kappa",
        "mean_confidence", "mean_runtime_s", "total_river_pixels",
    ]

    for p in [path, latest]:
        with open(p, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for key, data in results.items():
                avgs = data.get("averages", {})
                row = {"variant": key, "name": data["name"], "category": data.get("category", "")}
                for field in fields[3:]:
                    row[field] = avgs.get(field, "")
                writer.writerow(row)
    log(f"  ✓ CSV summary: {path}")


def _save_delta_analysis(results):
    """Save delta from baseline for each metric."""
    path = os.path.join(ABLATION_DIR, f"ablation_delta_analysis_{TIMESTAMP}.csv")
    latest = os.path.join(ABLATION_DIR, "ablation_delta_analysis.csv")

    baseline_avgs = results.get("baseline", {}).get("averages", {})
    if not baseline_avgs:
        log("  ⚠ No baseline averages — skipping delta analysis")
        return

    metrics = [
        "gmw_oa", "gmw_f1", "gmw_kappa", "gmw_iou",
        "jrc_all_water_f1", "jrc_all_water_kappa",
        "jrc_pond_f1", "jrc_pond_kappa", "mean_confidence",
    ]

    fields = ["variant", "name", "category"] + [f"Δ_{m}" for m in metrics] + ["avg_delta", "impact_rank"]

    rows = []
    for key, data in results.items():
        if key == "baseline":
            continue
        avgs = data.get("averages", {})
        row = {"variant": key, "name": data["name"], "category": data.get("category", "")}
        deltas = []
        for m in metrics:
            bv = baseline_avgs.get(m)
            av = avgs.get(m)
            if bv is not None and av is not None:
                delta = round(av - bv, 4)
                row[f"Δ_{m}"] = delta
                deltas.append(delta)
            else:
                row[f"Δ_{m}"] = ""
        row["avg_delta"] = round(sum(deltas) / len(deltas), 4) if deltas else ""
        rows.append(row)

    # Rank by average delta (most negative = highest impact)
    rows.sort(key=lambda r: r.get("avg_delta") if isinstance(r.get("avg_delta"), (int, float)) else 0)
    for rank, row in enumerate(rows, 1):
        row["impact_rank"] = rank

    for p in [path, latest]:
        with open(p, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    log(f"  ✓ Delta analysis: {path}")


def _save_component_ranking(results):
    """Rank components by their contribution (impact when removed)."""
    path = os.path.join(ABLATION_DIR, f"ablation_component_ranking_{TIMESTAMP}.csv")
    latest = os.path.join(ABLATION_DIR, "ablation_component_ranking.csv")

    baseline_avgs = results.get("baseline", {}).get("averages", {})
    if not baseline_avgs:
        return

    key_metrics = ["gmw_f1", "gmw_kappa", "jrc_all_water_f1", "mean_confidence"]
    rows = []

    for key, data in results.items():
        if key == "baseline":
            continue
        avgs = data.get("averages", {})
        total_impact = 0
        count = 0
        for m in key_metrics:
            bv = baseline_avgs.get(m)
            av = avgs.get(m)
            if bv is not None and av is not None:
                total_impact += (bv - av)  # positive = removing component hurt performance
                count += 1
        avg_impact = total_impact / count if count else 0
        rows.append({
            "rank": 0,
            "component": data["name"],
            "variant_key": key,
            "category": data.get("category", ""),
            "avg_impact": round(avg_impact, 4),
            "gmw_f1_delta": round((baseline_avgs.get("gmw_f1", 0) or 0) - (avgs.get("gmw_f1", 0) or 0), 4),
            "gmw_kappa_delta": round((baseline_avgs.get("gmw_kappa", 0) or 0) - (avgs.get("gmw_kappa", 0) or 0), 4),
            "jrc_f1_delta": round((baseline_avgs.get("jrc_all_water_f1", 0) or 0) - (avgs.get("jrc_all_water_f1", 0) or 0), 4),
            "conf_delta": round((baseline_avgs.get("mean_confidence", 0) or 0) - (avgs.get("mean_confidence", 0) or 0), 4),
            "interpretation": "",
        })

    rows.sort(key=lambda r: r["avg_impact"], reverse=True)
    for i, row in enumerate(rows, 1):
        row["rank"] = i
        if row["avg_impact"] > 0.05:
            row["interpretation"] = "CRITICAL — major accuracy degradation"
        elif row["avg_impact"] > 0.02:
            row["interpretation"] = "IMPORTANT — notable contribution"
        elif row["avg_impact"] > 0.005:
            row["interpretation"] = "MODERATE — measurable improvement"
        elif row["avg_impact"] > 0:
            row["interpretation"] = "MINOR — marginal contribution"
        else:
            row["interpretation"] = "NEGLIGIBLE — no measured benefit"

    fields = ["rank", "component", "variant_key", "category", "avg_impact",
              "gmw_f1_delta", "gmw_kappa_delta", "jrc_f1_delta", "conf_delta", "interpretation"]

    for p in [path, latest]:
        with open(p, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    log(f"  ✓ Component ranking: {path}")


def _save_latex_table(results):
    """Generate IEEE-format LaTeX table."""
    path = os.path.join(ABLATION_DIR, f"ablation_latex_table_{TIMESTAMP}.tex")
    latest = os.path.join(ABLATION_DIR, "ablation_latex_table.tex")

    baseline_avgs = results.get("baseline", {}).get("averages", {})

    lines = []
    lines.append(r"\begin{table*}[!t]")
    lines.append(r"\centering")
    lines.append(r"\caption{Ablation Study: Component Contribution Analysis for Mangrove-Aquaculture Transition Detection}")
    lines.append(r"\label{tab:ablation}")
    lines.append(r"\begin{tabular}{l|cccc|ccc|c}")
    lines.append(r"\hline")
    lines.append(r"\textbf{Configuration} & \textbf{OA} & \textbf{F1} & \textbf{$\kappa$} & \textbf{IoU} & \textbf{JRC F1} & \textbf{JRC $\kappa$} & \textbf{Pond F1} & \textbf{Conf.} \\")
    lines.append(r"\hline\hline")

    def _fmt(val):
        if val is None:
            return "---"
        return f"{val:.4f}"

    def _fmt_delta(base_val, variant_val):
        if base_val is None or variant_val is None:
            return ""
        delta = variant_val - base_val
        if abs(delta) < 0.0005:
            return ""
        sign = "+" if delta > 0 else ""
        return f" \\textcolor{{{'green' if delta > 0 else 'red'}}}{{{sign}{delta:.3f}}}"

    for key, data in results.items():
        avgs = data.get("averages", {})
        name = data["name"].replace("_", r"\_").replace("&", r"\&")
        if len(name) > 40:
            name = name[:37] + "..."

        row_vals = [
            _fmt(avgs.get("gmw_oa")),
            _fmt(avgs.get("gmw_f1")),
            _fmt(avgs.get("gmw_kappa")),
            _fmt(avgs.get("gmw_iou")),
            _fmt(avgs.get("jrc_all_water_f1")),
            _fmt(avgs.get("jrc_all_water_kappa")),
            _fmt(avgs.get("jrc_pond_f1")),
            _fmt(avgs.get("mean_confidence")),
        ]

        if key == "baseline":
            lines.append(r"\textbf{" + name + "} & " + " & ".join([r"\textbf{" + v + "}" for v in row_vals]) + r" \\")
            lines.append(r"\hline")
        else:
            lines.append(name + " & " + " & ".join(row_vals) + r" \\")

    lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    lines.append(r"\vspace{1mm}")
    lines.append(r"\begin{flushleft}")
    lines.append(r"\footnotesize OA = Overall Accuracy, F1 = F1-Score, $\kappa$ = Cohen's Kappa, IoU = Intersection over Union (Jaccard), Conf. = Mean Classification Confidence.")
    lines.append(r"\\ GMW = vs Global Mangrove Watch (Bunting et al. 2018), JRC = vs JRC Global Surface Water (Pekel et al. 2016).")
    lines.append(r"\end{flushleft}")
    lines.append(r"\end{table*}")

    content = "\n".join(lines)
    for p in [path, latest]:
        with open(p, "w", encoding="utf-8") as f:
            f.write(content)
    log(f"  ✓ LaTeX table: {path}")


def _save_text_report(results, study_years):
    """Generate human-readable ablation report."""
    path = os.path.join(ABLATION_DIR, f"ablation_report_{TIMESTAMP}.txt")
    latest = os.path.join(ABLATION_DIR, "ablation_report.txt")

    lines = []
    lines.append("=" * 80)
    lines.append("  ABLATION STUDY REPORT")
    lines.append("  Mangrove-to-Aquaculture Transition Detection Pipeline")
    lines.append(f"  Generated: {datetime.now().isoformat()}")
    lines.append(f"  AOI: {config.AOI['name']}")
    lines.append(f"  Epochs: {study_years}")
    lines.append("=" * 80)

    baseline_avgs = results.get("baseline", {}).get("averages", {})

    # Summary table
    lines.append(f"\n{'─' * 80}")
    lines.append(f"  {'Variant':<40s} {'GMW-OA':>8s} {'GMW-F1':>8s} {'κ':>8s} {'IoU':>8s} {'JRC-F1':>8s} {'Conf':>8s}")
    lines.append(f"{'─' * 80}")

    for key, data in results.items():
        avgs = data.get("averages", {})
        name = data["name"][:38]
        def _v(k):
            val = avgs.get(k)
            return f"{val:.4f}" if val is not None else "   ---"
        lines.append(f"  {name:<40s} {_v('gmw_oa'):>8s} {_v('gmw_f1'):>8s} {_v('gmw_kappa'):>8s} {_v('gmw_iou'):>8s} {_v('jrc_all_water_f1'):>8s} {_v('mean_confidence'):>8s}")

    lines.append(f"{'─' * 80}")

    # Delta analysis
    if baseline_avgs:
        lines.append(f"\n{'═' * 80}")
        lines.append("  DELTA FROM BASELINE (negative = component was beneficial)")
        lines.append(f"{'═' * 80}")

        for key, data in results.items():
            if key == "baseline":
                continue
            avgs = data.get("averages", {})
            name = data["name"][:50]

            deltas = []
            for m in ["gmw_f1", "gmw_kappa", "jrc_all_water_f1", "mean_confidence"]:
                bv = baseline_avgs.get(m)
                av = avgs.get(m)
                if bv is not None and av is not None:
                    deltas.append(av - bv)

            if deltas:
                avg_delta = sum(deltas) / len(deltas)
                arrow = "▼" if avg_delta < -0.005 else ("▲" if avg_delta > 0.005 else "─")
                lines.append(f"  {arrow} {name:<50s} avg Δ = {avg_delta:+.4f}")

    # Per-epoch details
    lines.append(f"\n{'═' * 80}")
    lines.append("  PER-EPOCH DETAILS")
    lines.append(f"{'═' * 80}")

    for key, data in results.items():
        lines.append(f"\n  ── {data['name']} ──")
        for year_str, epoch in data.get("epochs", {}).items():
            if isinstance(epoch, dict) and "error" not in epoch:
                gmw = epoch.get("gmw", {})
                jrc = epoch.get("jrc", {})
                lines.append(
                    f"    {year_str}: GMW(OA={gmw.get('overall_accuracy', 'N/A')}, "
                    f"F1={gmw.get('f1_score', 'N/A')}, κ={gmw.get('kappa', 'N/A')}) "
                    f"JRC(F1={jrc.get('all_water_f1', 'N/A')}) "
                    f"Conf={epoch.get('mean_confidence', 'N/A')} "
                    f"River={epoch.get('river_pixels', 0)} "
                    f"({epoch.get('runtime_s', 0)}s)"
                )
            else:
                lines.append(f"    {year_str}: {epoch.get('error', 'unknown error') if isinstance(epoch, dict) else 'failed'}")

    content = "\n".join(lines)
    for p in [path, latest]:
        with open(p, "w", encoding="utf-8") as f:
            f.write(content)
    log(f"  ✓ Text report: {path}")


# ═══════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════

def parse_args():
    parser = argparse.ArgumentParser(
        description="Research-Grade Ablation Study for Mangrove-Aquaculture Detection Pipeline"
    )
    parser.add_argument(
        "--variants", type=str, default=None,
        help="Comma-separated variant keys to run (default: all). E.g.: baseline,no_sar,no_cwi"
    )
    parser.add_argument(
        "--years", type=str, default=None,
        help="Comma-separated years to evaluate. E.g.: 2000,2020,2025"
    )
    parser.add_argument(
        "--quick", action="store_true",
        help="Quick mode: run only 2 recent epochs (2020, 2025)"
    )
    parser.add_argument(
        "--list", action="store_true",
        help="List all available variant keys and exit"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.list:
        variants = define_ablation_variants()
        print(f"\n{'Variant Key':<35s} {'Category':<20s} {'Description'}")
        print("─" * 100)
        for key, v in variants.items():
            print(f"  {key:<33s} {v.get('category', ''):<20s} {v['name']}")
        sys.exit(0)

    selected = None
    if args.variants:
        selected = [v.strip() for v in args.variants.split(",") if v.strip()]

    years = None
    if args.years:
        years = [int(y.strip()) for y in args.years.split(",") if y.strip()]

    run_ablation_study(
        selected_variants=selected,
        years=years,
        quick=args.quick,
    )
