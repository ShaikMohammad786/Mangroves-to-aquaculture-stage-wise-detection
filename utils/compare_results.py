"""
Publication-Quality Comparison Figure Generator  v3.0  —  IEEE Standard
========================================================================
22 research-grade figures for Q1/Q2 IEEE / Elsevier journal submission.

Output : outputs/comparisons/  (600 DPI, Times New Roman, white background)
IEEE Transactions standards:
  • Single column  : 3.5 in (88 mm)
  • Double column  : 7.16 in (180 mm)
  • Minimum font   : 8 pt
  • DPI             ≥ 600 for camera-ready print
  • Sub-figure labels : (a), (b), (c) bold

Figure catalogue (22 figures):
  01 — Full Temporal RGB Matrix               (4×4, all years)
  02 — Full Temporal Stage Matrix             (4×4, all years)
  03 — RGB vs Stage Key Epochs                (2×8)
  04 — Before–After Impact Hero               (1989 vs 2025)
  05 — Ground Truth vs Detection Overlay      (2×8)
  06 — Multi-Layer Comparison                 (4 panels, latest)
  07 — Stage Polygon Overlay Progression      (1×8)
  08 — NDVI Temporal Evolution                (1×8)
  09 — MNDWI Temporal Evolution               (1×8)
  10 — Multi-Index Evidence Panel             (4×6)
  11 — SAR + RVI Evidence                     (2×N)
  12 — Stage Distribution Timeline            (stacked area)
  13 — Pond Count Progression                 (dual-axis)
  14 — Per-Stage Area Quantification          (multi-line)
  15 — Accuracy Assessment Dashboard          (table + bar)
  16 — Ablation Study Full Table              (forest plot)
  17 — Verified Site Transition Proof         (zoom crops)
  18 — High-Res GT vs Classification          (ESRI vs pipeline)
  19 — Stage Change Detection Heatmap         (transition matrix)
  20 — Static Ancillary Evidence              (JRC + DEM)
  21 — Comprehensive 3-Row Summary            (RGB/NDVI/Stage)
  22 — Confidence & Validation Profile        (temporal line)
"""

import os, sys, glob, json, csv, logging, traceback
from collections import defaultdict

import numpy as np
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch, Rectangle, FancyArrowPatch
import matplotlib.ticker as mticker
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.patheffects as pe

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [COMPARE] %(message)s")
log = logging.getLogger("compare")

# ═══════════════════════════════════════════════════════════════════
#  IEEE GLOBAL STYLE
# ═══════════════════════════════════════════════════════════════════
DPI        = 600
FONT_FAM   = "Times New Roman"
BG         = "#FFFFFF"
ACCENT     = "#1B2A4A"
GRID_CLR   = "#D0D0D0"
SINGLE_COL = 3.5          # inches (88 mm)
DOUBLE_COL = 7.16         # inches (180 mm)
MIN_FONT   = 8

plt.rcParams.update({
    "font.family":        "serif",
    "font.serif":         [FONT_FAM, "DejaVu Serif", "Georgia"],
    "font.size":          MIN_FONT,
    "axes.titlesize":     10,
    "axes.titleweight":   "bold",
    "axes.labelsize":     9,
    "xtick.labelsize":    8,
    "ytick.labelsize":    8,
    "legend.fontsize":    7.5,
    "figure.facecolor":   BG,
    "axes.facecolor":     BG,
    "savefig.facecolor":  BG,
    "savefig.dpi":        DPI,
    "savefig.bbox":       "tight",
    "savefig.pad_inches": 0.12,
    "axes.grid":          False,
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.linewidth":     0.6,
    "lines.linewidth":    1.5,
    "patch.linewidth":    0.5,
})

# ═══════════════════════════════════════════════════════════════════
#  COLORBLIND-SAFE STAGE PALETTE  (Okabe-Ito inspired)
# ═══════════════════════════════════════════════════════════════════
SC = {
    1: "#1A7A3A",   # Deep green  — Intact Mangrove
    2: "#C4A820",   # Golden      — Degrading
    3: "#D4762C",   # Burnt orange — Cleared
    4: "#2BA5CC",   # Sky blue    — Pond Formation
    5: "#1A3FA0",   # Navy        — Operational Pond
}
SL = {
    1: "S1: Intact Mangrove",
    2: "S2: Degrading Mangrove",
    3: "S3: Cleared / Bare Soil",
    4: "S4: Pond Formation",
    5: "S5: Operational Pond",
}
# RGB tuples for pixel matching from stage images
STAGE_RGB = {
    1: np.array([26, 94, 42]),
    2: np.array([201, 180, 44]),
    3: np.array([217, 123, 40]),
    4: np.array([40, 181, 217]),
    5: np.array([26, 63, 160]),
}

SENSOR_MAP = {
    "1989": "Landsat 5", "1990": "Landsat 5", "1995": "Landsat 5",
    "2000": "Landsat 7", "2005": "Landsat 5", "2010": "Landsat 5",
    "2013": "HLS L30",   "2015": "HLS S30",   "2016": "HLS S30",
    "2017": "Sentinel-2", "2018": "Sentinel-2", "2019": "Sentinel-2",
    "2020": "Sentinel-2", "2023": "Sentinel-2", "2025": "Sentinel-2",
    "2026": "Sentinel-2",
}

VERIFIED_SITES = [
    {"lon": 82.2550, "lat": 16.6550, "name": "Coringa South"},
    {"lon": 82.2450, "lat": 16.6650, "name": "Coringa Central"},
    {"lon": 82.2350, "lat": 16.6750, "name": "Coringa North"},
]

KEY_EPOCHS = ["1990", "2000", "2005", "2010", "2015", "2020", "2025"]

COMPARE_DIR = os.path.join(config.OUTPUT_DIR, "comparisons")
os.makedirs(COMPARE_DIR, exist_ok=True)

# ═══════════════════════════════════════════════════════════════════
#  HELPERS
# ═══════════════════════════════════════════════════════════════════

def _yr(fp):
    bn = os.path.splitext(os.path.basename(fp))[0]
    for p in bn.split("_")[1:]:
        if p.isdigit() and len(p) == 4:
            return p
    return bn.split("_")[-1]


def _img(fp):
    try:
        return np.array(Image.open(fp).convert("RGB"))
    except Exception:
        return None


def _fmap(pattern):
    """Build {year: filepath} map."""
    return {_yr(f): f for f in sorted(glob.glob(pattern))}


def _stage_map():
    """Build {year: filepath} for stage images, EXCLUDING polygon overlays.
    Must filter BEFORE dict creation because stage_polygons_2005.png would
    overwrite stage_2005.png for key '2005' then get removed by post-filter."""
    all_files = sorted(glob.glob(os.path.join(config.IMAGE_DIR, "stage_*.png")))
    filtered = [f for f in all_files if "polygon" not in os.path.basename(f)]
    return {_yr(f): f for f in filtered}


def _patches():
    return [Patch(facecolor=SC[s], edgecolor="#333", linewidth=0.4,
                  label=SL[s]) for s in range(1, 6)]


def _save(fig, name):
    path = os.path.join(COMPARE_DIR, name)
    fig.savefig(path, dpi=DPI, facecolor=BG)
    plt.close(fig)
    kb = os.path.getsize(path) / 1024
    log.info(f"  ✓ {name} ({kb:.0f} KB)")


def _label(ax, lbl, fs=9):
    ax.text(0.02, 0.96, lbl, transform=ax.transAxes, fontsize=fs,
            fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.15", fc="black", alpha=0.75),
            va="top", ha="left", zorder=10)


def _choose(available, key=None, n=8):
    key = key or KEY_EPOCHS
    picked = [y for y in key if y in available]
    if len(picked) < n:
        remaining = [y for y in available if y not in picked]
        if remaining:
            step = max(1, len(remaining) // (n - len(picked)))
            for i in range(0, len(remaining), step):
                if len(picked) >= n:
                    break
                picked.append(remaining[i])
    return sorted(picked)[:n]


def _aoi():
    return (f"AOI: {config.AOI['name']}  |  "
            f"{config.AOI['lat_min']:.2f}–{config.AOI['lat_max']:.2f}°N, "
            f"{config.AOI['lon_min']:.2f}–{config.AOI['lon_max']:.2f}°E")


def _sensor(yr):
    return SENSOR_MAP.get(yr, "")


def _crop_site(img_arr, site, half=80):
    if img_arr is None:
        return None
    h, w = img_arr.shape[:2]
    aoi = config.AOI
    cx = int((site["lon"] - aoi["lon_min"]) / max(aoi["lon_max"] - aoi["lon_min"], 1e-9) * w)
    cy = int(h - (site["lat"] - aoi["lat_min"]) / max(aoi["lat_max"] - aoi["lat_min"], 1e-9) * h)
    x1, y1 = max(0, cx - half), max(0, cy - half)
    x2, y2 = min(w, cx + half), min(h, cy + half)
    crop = img_arr[y1:y2, x1:x2]
    return crop if crop.size > 0 else None


def _count_stage_pixels(stage_path):
    """Count pixels per stage from a stage classification image."""
    img = _img(stage_path)
    if img is None:
        return {}
    pixels = img.reshape(-1, 3).astype(float)
    counts = {}
    for sid, rgb in STAGE_RGB.items():
        dist = np.sqrt(np.sum((pixels - rgb.astype(float)) ** 2, axis=1))
        counts[sid] = int(np.sum(dist < 60))
    total = sum(counts.values())
    if total == 0:
        return {}
    return {s: round(c / total * 100, 2) for s, c in counts.items() if c > 0}


def _stage_anno(ax, stage_path, fontsize=6):
    """Add stage percentage annotation box to an axes."""
    pcts = _count_stage_pixels(stage_path)
    if not pcts:
        return
    dominant = max(pcts, key=pcts.get) if pcts else 0
    txt = f"S{dominant}: {pcts.get(dominant, 0):.0f}%"
    ax.text(0.98, 0.04, txt, transform=ax.transAxes, fontsize=fontsize,
            fontweight="bold", color=SC.get(dominant, "#333"),
            ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", alpha=0.85,
                      edgecolor=SC.get(dominant, "#333"), linewidth=0.5),
            zorder=10)


# ═══════════════════════════════════════════════════════════════════
#  DATA LOADERS
# ═══════════════════════════════════════════════════════════════════

def _load_stage_history():
    for sub in ["3", "2", "1"]:
        p = os.path.join(config.STATS_DIR, sub, "stage_history.json")
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f).get("aoi", [])
    return []


def _load_accuracy():
    for sub in ["1", "2", "3"]:
        p = os.path.join(config.OUTPUT_DIR, "Summary", sub, "accuracy_summary.txt")
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                return f.read()
    return ""


def _parse_accuracy(text):
    recs = []
    cur = {}
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("--- "):
            if cur:
                recs.append(cur)
            yr = line.split("(")[0].replace("---", "").strip()
            sensor = line.split("(")[1].split(")")[0] if "(" in line else ""
            cur = {"year": yr, "sensor": sensor}
        elif ":" in line and cur:
            k, v = line.split(":", 1)
            k, v = k.strip().lower(), v.strip()
            if k == "stage":
                cur["stage"] = v
            elif k == "confidence":
                try: cur["confidence"] = float(v)
                except: pass
            elif k == "validation":
                try: cur["validation"] = float(v)
                except: pass
            elif k == "ponds":
                try: cur["ponds"] = int(v)
                except: pass
            elif k.startswith("gmw"):
                for part in v.split():
                    if "=" in part:
                        mk, mv = part.split("=")
                        try: cur[f"gmw_{mk.lower()}"] = float(mv)
                        except: pass
            elif k.startswith("jrc"):
                for part in v.split():
                    if "=" in part:
                        mk, mv = part.split("=")
                        try: cur[f"jrc_{mk.lower()}"] = float(mv)
                        except: pass
    if cur:
        recs.append(cur)
    return recs


def _load_ablation():
    p = os.path.join(config.OUTPUT_DIR, "ablation_study_5epochs", "ablation_summary.csv")
    if not os.path.exists(p):
        return None
    rows = []
    with open(p, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return rows


# ═══════════════════════════════════════════════════════════════════
#  FIG 01 — FULL TEMPORAL RGB MATRIX  (4×4)
# ═══════════════════════════════════════════════════════════════════

def fig_01():
    rgb = _fmap(os.path.join(config.IMAGE_DIR, "rgb_*.png"))
    if not rgb:
        return log.warning("Fig 01: no RGB")
    years = sorted(rgb.keys())
    ncols, nrows = 4, (len(years) + 3) // 4

    fig, axes = plt.subplots(nrows, ncols, figsize=(DOUBLE_COL, nrows * 1.75 + 0.6))
    fig.suptitle("Fig. 1  |  Multi-Temporal Satellite RGB Composites (1989–2026)",
                 fontsize=11, fontweight="bold", color=ACCENT, y=0.995)
    axf = np.array(axes).flatten()

    for i, y in enumerate(years):
        im = _img(rgb[y])
        if im is not None:
            axf[i].imshow(im)
        s = _sensor(y)
        axf[i].set_title(f"{y}\n({s})", fontsize=7.5, fontweight="bold",
                         pad=2, linespacing=1.0)
        axf[i].axis("off")
        _label(axf[i], f"({chr(97 + i)})", fs=7)
    for i in range(len(years), len(axf)):
        axf[i].axis("off")

    fig.text(0.5, 0.002, _aoi() + "  |  Dry-season composites  |  "
             "Landsat 5/7 (≤2012), HLS/Sentinel-2 (≥2013)",
             ha="center", fontsize=6, color="#555", style="italic")
    fig.subplots_adjust(wspace=0.02, hspace=0.18, top=0.93, bottom=0.03)
    _save(fig, "Fig_01_Temporal_RGB_Matrix.png")


# ═══════════════════════════════════════════════════════════════════
#  FIG 02 — FULL TEMPORAL STAGE MATRIX  (4×4)
# ═══════════════════════════════════════════════════════════════════

def fig_02():
    stage = _stage_map()
    if not stage:
        return log.warning("Fig 02: no stage")
    years = sorted(stage.keys())
    ncols, nrows = 4, (len(years) + 3) // 4

    fig, axes = plt.subplots(nrows, ncols, figsize=(DOUBLE_COL, nrows * 1.75 + 1.2))
    fig.suptitle("Fig. 2  |  Stage Classification Maps — Temporal Progression (1989–2026)",
                 fontsize=11, fontweight="bold", color=ACCENT, y=0.995)
    axf = np.array(axes).flatten()

    for i, y in enumerate(years):
        im = _img(stage[y])
        if im is not None:
            axf[i].imshow(im)
        axf[i].set_title(y, fontsize=8, fontweight="bold", pad=2)
        axf[i].axis("off")
        _label(axf[i], f"({chr(97 + i)})", fs=7)
        _stage_anno(axf[i], stage[y])
    for i in range(len(years), len(axf)):
        axf[i].axis("off")

    fig.legend(handles=_patches(), loc="lower center", ncol=5, fontsize=7,
               frameon=True, edgecolor="#999", facecolor="#f9f9f9",
               bbox_to_anchor=(0.5, 0.0), handlelength=1.0, handleheight=0.8,
               borderpad=0.3)
    fig.subplots_adjust(wspace=0.02, hspace=0.18, top=0.93, bottom=0.065)
    _save(fig, "Fig_02_Temporal_Stage_Matrix.png")


# ═══════════════════════════════════════════════════════════════════
#  FIG 03 — RGB vs STAGE KEY EPOCHS  (2×8)
# ═══════════════════════════════════════════════════════════════════

def fig_03():
    rgb = _fmap(os.path.join(config.IMAGE_DIR, "rgb_*.png"))
    stage = _stage_map()
    common = sorted(set(rgb) & set(stage))
    epochs = _choose(common, KEY_EPOCHS, 7)
    if not epochs:
        return log.warning("Fig 03: no pairs")

    ncols = len(epochs)
    fig, axes = plt.subplots(2, ncols, figsize=(DOUBLE_COL, 3.6))
    fig.suptitle("Fig. 3  |  Satellite RGB vs. Stage Classification — Key Epochs",
                 fontsize=11, fontweight="bold", color=ACCENT, y=0.99)
    if ncols == 1:
        axes = axes.reshape(2, 1)

    for c, y in enumerate(epochs):
        for r, (src, lbl) in enumerate([(rgb, "RGB"), (stage, "Stage")]):
            ax = axes[r, c]
            im = _img(src[y])
            if im is not None:
                ax.imshow(im)
            if r == 0:
                ax.set_title(f"{y}\n({_sensor(y)})", fontsize=7, fontweight="bold",
                             pad=2, linespacing=1.0)
            ax.axis("off")
            if c == 0:
                ax.set_ylabel(lbl, fontsize=9, fontweight="bold", labelpad=6)
            if r == 1:
                _stage_anno(ax, stage[y], fontsize=5.5)

    fig.legend(handles=_patches(), loc="lower center", ncol=5, fontsize=6.5,
               frameon=True, edgecolor="#999", bbox_to_anchor=(0.5, -0.01))
    fig.text(0.5, 0.03, _aoi(), ha="center", fontsize=5.5, color="#666",
             style="italic")
    fig.subplots_adjust(wspace=0.02, hspace=0.06, top=0.90, bottom=0.09)
    _save(fig, "Fig_03_RGB_vs_Stage_Key_Epochs.png")


# ═══════════════════════════════════════════════════════════════════
#  FIG 04 — BEFORE–AFTER IMPACT HERO FIGURE
# ═══════════════════════════════════════════════════════════════════

def fig_04():
    rgb = _fmap(os.path.join(config.IMAGE_DIR, "rgb_*.png"))
    stage = _stage_map()
    ndvi = _fmap(os.path.join(config.FEATURE_DIR, "ndvi_*.png"))
    mndwi = _fmap(os.path.join(config.FEATURE_DIR, "mndwi_*.png"))

    yr_before, yr_after = "1990", "2025"
    if yr_before not in rgb or yr_after not in rgb:
        avail = sorted(rgb.keys())
        yr_before, yr_after = avail[0], avail[-1]

    layers = []
    for name, src in [("RGB", rgb), ("Stage", stage), ("NDVI", ndvi), ("MNDWI", mndwi)]:
        if yr_before in src and yr_after in src:
            layers.append((name, src))

    if len(layers) < 2:
        return log.warning("Fig 04: insufficient layers")

    nrows = len(layers)
    # Remove center arrow column — use 2-column layout (before | after)
    fig, axes = plt.subplots(nrows, 2, figsize=(DOUBLE_COL, nrows * 1.8 + 1.0))
    fig.suptitle(f"Fig. 4  |  Mangrove-to-Aquaculture Transition: "
                 f"{yr_before} vs. {yr_after}",
                 fontsize=11, fontweight="bold", color=ACCENT, y=0.995)

    # Compute change stats
    pct_before = _count_stage_pixels(stage.get(yr_before, "")) if yr_before in stage else {}
    pct_after = _count_stage_pixels(stage.get(yr_after, "")) if yr_after in stage else {}

    row_labels = [l[0] for l in layers]
    for r, (name, src) in enumerate(layers):
        # Before
        im_b = _img(src[yr_before])
        if im_b is not None:
            axes[r, 0].imshow(im_b)
        axes[r, 0].axis("off")
        if r == 0:
            axes[r, 0].set_title(f"Pre-Conversion ({yr_before})\n{_sensor(yr_before)}",
                                 fontsize=8, fontweight="bold", pad=3)
        _label(axes[r, 0], f"({chr(97 + r * 2)}) {name}", fs=7)

        # After
        im_a = _img(src[yr_after])
        if im_a is not None:
            axes[r, 2 - 1].imshow(im_a)
        axes[r, 1].axis("off")
        if r == 0:
            axes[r, 1].set_title(f"Post-Conversion ({yr_after})\n{_sensor(yr_after)}",
                                 fontsize=8, fontweight="bold", pad=3)
        _label(axes[r, 1], f"({chr(97 + r * 2 + 1)}) {name}", fs=7)

        # Stage row: add delta annotation on right panel
        if name == "Stage" and pct_before and pct_after:
            s1_d = pct_after.get(1, 0) - pct_before.get(1, 0)
            s5_d = pct_after.get(5, 0) - pct_before.get(5, 0)
            axes[r, 1].text(0.98, 0.96,
                f"ΔS1: {s1_d:+.1f}%\nΔS5: {s5_d:+.1f}%",
                transform=axes[r, 1].transAxes, fontsize=6,
                fontweight="bold", color="white", va="top", ha="right",
                bbox=dict(boxstyle="round,pad=0.2", fc="black", alpha=0.7))

    if pct_before or pct_after:
        fig.legend(handles=_patches(), loc="lower center", ncol=5, fontsize=6,
                   frameon=True, edgecolor="#999", bbox_to_anchor=(0.5, -0.01))
    fig.text(0.5, 0.005, _aoi(), ha="center", fontsize=5.5, color="#666",
             style="italic")
    fig.subplots_adjust(wspace=0.04, hspace=0.10, top=0.92, bottom=0.06)
    _save(fig, "Fig_04_BeforeAfter_Impact.png")


# ═══════════════════════════════════════════════════════════════════
#  FIG 05 — GROUND TRUTH vs DETECTION OVERLAY  (2×8)
# ═══════════════════════════════════════════════════════════════════

def fig_05():
    gt = _fmap(os.path.join(config.IMAGE_DIR, "ground_truth_*.png"))
    det = _fmap(os.path.join(config.IMAGE_DIR, "detection_*.png"))
    common = sorted(set(gt) & set(det))
    epochs = _choose(common, KEY_EPOCHS, 8)
    if not epochs:
        return log.warning("Fig 05: no GT/Det pairs")

    ncols = len(epochs)
    fig, axes = plt.subplots(2, ncols, figsize=(DOUBLE_COL, 3.6))
    fig.suptitle("Fig. 5  |  Ground Truth Overlay vs. Detection Overlay — Temporal",
                 fontsize=11, fontweight="bold", color=ACCENT, y=0.99)
    if ncols == 1:
        axes = axes.reshape(2, 1)

    for c, y in enumerate(epochs):
        for r, (src, lbl, clr) in enumerate([
            (gt, "Ground Truth", "#8B0000"),
            (det, "Detection", "#003366"),
        ]):
            ax = axes[r, c]
            im = _img(src[y])
            if im is not None:
                ax.imshow(im)
            if r == 0:
                ax.set_title(y, fontsize=8, fontweight="bold", pad=2)
            ax.axis("off")
            if c == 0:
                ax.set_ylabel(lbl, fontsize=8, fontweight="bold", labelpad=6,
                              color=clr)

    fig.text(0.5, 0.005, _aoi(), ha="center", fontsize=5.5, color="#666",
             style="italic")
    fig.subplots_adjust(wspace=0.02, hspace=0.06, top=0.90, bottom=0.03)
    _save(fig, "Fig_05_GroundTruth_vs_Detection.png")


# ═══════════════════════════════════════════════════════════════════
#  FIG 06 — MULTI-LAYER COMPARISON  (4 panels, latest year)
# ═══════════════════════════════════════════════════════════════════

def fig_06():
    rgb = _fmap(os.path.join(config.IMAGE_DIR, "rgb_*.png"))
    gt = _fmap(os.path.join(config.IMAGE_DIR, "ground_truth_*.png"))
    det = _fmap(os.path.join(config.IMAGE_DIR, "detection_*.png"))
    stage = _stage_map()
    year = "2025"
    if year not in rgb or year not in stage:
        common = sorted(set(rgb) & set(stage))
        if not common:
            return log.warning("Fig 06: no common year")
        year = common[-1]
    sources_all = [
        (rgb, "(a) Satellite RGB"),
        (gt, "(b) Ground Truth Overlay"),
        (det, "(c) Detection Overlay"),
        (stage, "(d) Stage Classification"),
    ]
    sources = [(s, l) for s, l in sources_all if year in s]
    if not sources:
        return log.warning("Fig 06: no layers for year")

    ncols = len(sources)
    fig, axes = plt.subplots(1, ncols, figsize=(DOUBLE_COL, 2.2))
    fig.suptitle(f"Fig. 6  |  Multi-Layer Comparison — {year} ({_sensor(year)})",
                 fontsize=11, fontweight="bold", color=ACCENT, y=0.99)
    if ncols == 1:
        axes = [axes]

    for i, (src, lbl) in enumerate(sources):
        im = _img(src[year])
        if im is not None:
            axes[i].imshow(im)
        axes[i].set_title(lbl, fontsize=7.5, fontweight="bold", pad=3)
        axes[i].axis("off")
    if year in stage:
        _stage_anno(axes[-1], stage[year], fontsize=5.5)

    fig.legend(handles=_patches(), loc="lower center", ncol=5, fontsize=6,
               frameon=True, edgecolor="#999", bbox_to_anchor=(0.5, -0.04))
    fig.text(0.5, 0.02, _aoi(), ha="center", fontsize=5.5, color="#666",
             style="italic")
    fig.subplots_adjust(wspace=0.03, top=0.87, bottom=0.10)
    _save(fig, "Fig_06_MultiLayer_Comparison.png")


# ═══════════════════════════════════════════════════════════════════
#  FIG 07 — STAGE POLYGON OVERLAY PROGRESSION
# ═══════════════════════════════════════════════════════════════════

def fig_07():
    poly = _fmap(os.path.join(config.IMAGE_DIR, "stage_polygons_*.png"))
    if not poly:
        return log.warning("Fig 07: no polygon images")
    years = sorted(poly.keys())
    sel = _choose(years, KEY_EPOCHS, 8)
    if not sel:
        sel = years[:8]

    ncols = len(sel)
    fig, axes = plt.subplots(1, ncols, figsize=(DOUBLE_COL, 2.0))
    fig.suptitle("Fig. 7  |  Detected Pond Polygons — Temporal Progression",
                 fontsize=11, fontweight="bold", color=ACCENT, y=0.99)
    if ncols == 1:
        axes = [axes]

    for i, y in enumerate(sel):
        im = _img(poly[y])
        if im is not None:
            axes[i].imshow(im)
        axes[i].set_title(y, fontsize=8, fontweight="bold", pad=2)
        axes[i].axis("off")
        _label(axes[i], f"({chr(97 + i)})", fs=6)

    fig.legend(handles=_patches(), loc="lower center", ncol=5, fontsize=6,
               frameon=True, edgecolor="#999", bbox_to_anchor=(0.5, -0.04))
    fig.subplots_adjust(wspace=0.02, top=0.86, bottom=0.10)
    _save(fig, "Fig_07_Polygon_Overlay_Progression.png")


# ═══════════════════════════════════════════════════════════════════
#  FIG 08 — NDVI TEMPORAL EVOLUTION  (1×8)
# ═══════════════════════════════════════════════════════════════════

def fig_08():
    ndvi = _fmap(os.path.join(config.FEATURE_DIR, "ndvi_*.png"))
    if not ndvi:
        return log.warning("Fig 08: no NDVI")
    sel = _choose(sorted(ndvi.keys()), KEY_EPOCHS, 8)
    ncols = len(sel)

    fig, axes = plt.subplots(1, ncols, figsize=(DOUBLE_COL, 1.8))
    fig.suptitle("Fig. 8  |  NDVI (Vegetation Vigor) — Temporal Evolution",
                 fontsize=11, fontweight="bold", color=ACCENT, y=0.99)
    if ncols == 1:
        axes = [axes]

    for i, y in enumerate(sel):
        im = _img(ndvi[y])
        if im is not None:
            axes[i].imshow(im)
        axes[i].set_title(y, fontsize=8, fontweight="bold", pad=2)
        axes[i].axis("off")
        _label(axes[i], f"({chr(97 + i)})", fs=6)

    fig.text(0.5, 0.005, "Higher NDVI (green) = denser vegetation  |  "
             "Lower NDVI (brown/red) = cleared or water  |  " + _aoi(),
             ha="center", fontsize=5.5, color="#666", style="italic")
    fig.subplots_adjust(wspace=0.02, top=0.84, bottom=0.06)
    _save(fig, "Fig_08_NDVI_Temporal_Evolution.png")


# ═══════════════════════════════════════════════════════════════════
#  FIG 09 — MNDWI TEMPORAL EVOLUTION  (1×8)
# ═══════════════════════════════════════════════════════════════════

def fig_09():
    mndwi = _fmap(os.path.join(config.FEATURE_DIR, "mndwi_*.png"))
    if not mndwi:
        return log.warning("Fig 09: no MNDWI")
    sel = _choose(sorted(mndwi.keys()), KEY_EPOCHS, 8)
    ncols = len(sel)

    fig, axes = plt.subplots(1, ncols, figsize=(DOUBLE_COL, 1.8))
    fig.suptitle("Fig. 9  |  MNDWI (Modified Water Index) — Temporal Evolution",
                 fontsize=11, fontweight="bold", color=ACCENT, y=0.99)
    if ncols == 1:
        axes = [axes]

    for i, y in enumerate(sel):
        im = _img(mndwi[y])
        if im is not None:
            axes[i].imshow(im)
        axes[i].set_title(y, fontsize=8, fontweight="bold", pad=2)
        axes[i].axis("off")
        _label(axes[i], f"({chr(97 + i)})", fs=6)

    fig.text(0.5, 0.005, "Positive MNDWI (blue) = open water  |  "
             "Negative MNDWI (green/brown) = vegetation/soil  |  " + _aoi(),
             ha="center", fontsize=5.5, color="#666", style="italic")
    fig.subplots_adjust(wspace=0.02, top=0.84, bottom=0.06)
    _save(fig, "Fig_09_MNDWI_Temporal_Evolution.png")


# ═══════════════════════════════════════════════════════════════════
#  FIG 10 — MULTI-INDEX EVIDENCE PANEL  (4 rows × 6 cols)
# ═══════════════════════════════════════════════════════════════════

def fig_10():
    indices = [("ndvi", "NDVI"), ("mndwi", "MNDWI"), ("ndwi", "NDWI"), ("awei", "AWEI")]
    maps = {n: _fmap(os.path.join(config.FEATURE_DIR, f"{n}_*.png")) for n, _ in indices}

    common = sorted(set.intersection(*(set(m) for m in maps.values())) if
                    all(maps.values()) else set())
    sel = _choose(common, KEY_EPOCHS, 6) if common else []
    if not sel:
        return log.warning("Fig 10: no common feature years")

    ncols = len(sel)
    nrows = len(indices)
    fig, axes = plt.subplots(nrows, ncols, figsize=(DOUBLE_COL, nrows * 1.6 + 1.0))
    fig.suptitle("Fig. 10  |  Multi-Spectral Index Evidence Panel",
                 fontsize=11, fontweight="bold", color=ACCENT, y=0.995)

    for r, (name, title) in enumerate(indices):
        for c, y in enumerate(sel):
            ax = axes[r, c]
            im = _img(maps[name][y])
            if im is not None:
                ax.imshow(im)
            if r == 0:
                ax.set_title(y, fontsize=8, fontweight="bold", pad=2)
            ax.axis("off")
            if c == 0:
                ax.set_ylabel(title, fontsize=8, fontweight="bold", labelpad=6)

    fig.text(0.5, 0.003, _aoi() + "  |  Row-wise: NDVI (vegetation), "
             "MNDWI (water), NDWI (water), AWEI (automated water extraction)",
             ha="center", fontsize=5, color="#666", style="italic")
    fig.subplots_adjust(wspace=0.02, hspace=0.06, top=0.94, bottom=0.03)
    _save(fig, "Fig_10_MultiIndex_Evidence_Panel.png")


# ═══════════════════════════════════════════════════════════════════
#  FIG 11 — SAR + RVI EVIDENCE  (2×N)
# ═══════════════════════════════════════════════════════════════════

def fig_11():
    sar = _fmap(os.path.join(config.FEATURE_DIR, "sar_*.png"))
    rvi = _fmap(os.path.join(config.FEATURE_DIR, "rvi_*.png"))
    if not sar and not rvi:
        return log.warning("Fig 11: no SAR")

    all_y = sorted(set(list(sar) + list(rvi)))
    sel = _choose(all_y, n=6)
    ncols = len(sel)
    has_rvi = any(y in rvi for y in sel)
    nrows = 2 if has_rvi else 1

    fig, axes = plt.subplots(nrows, ncols, figsize=(DOUBLE_COL, nrows * 1.6 + 0.8))
    fig.suptitle("Fig. 11  |  SAR Evidence — Sentinel-1 C-band GRD",
                 fontsize=11, fontweight="bold", color=ACCENT, y=0.99)
    axes = np.atleast_2d(axes)
    if axes.shape[0] == 1 and nrows == 2:
        axes = axes.reshape(nrows, ncols)

    for c, y in enumerate(sel):
        if y in sar:
            im = _img(sar[y])
            if im is not None:
                axes[0, c].imshow(im)
        axes[0, c].set_title(y, fontsize=8, fontweight="bold", pad=2)
        axes[0, c].axis("off")
        if c == 0:
            axes[0, c].set_ylabel("SAR VV (σ₀)", fontsize=8, fontweight="bold",
                                  labelpad=6)
        if nrows > 1:
            if y in rvi:
                im = _img(rvi[y])
                if im is not None:
                    axes[1, c].imshow(im)
            axes[1, c].axis("off")
            if c == 0:
                axes[1, c].set_ylabel("RVI", fontsize=8, fontweight="bold",
                                      labelpad=6)

    fig.text(0.5, 0.003, "SAR VV: low backscatter (dark) = smooth water  |  "
             "RVI: Radar Vegetation Index  |  " + _aoi(),
             ha="center", fontsize=5, color="#666", style="italic")
    fig.subplots_adjust(wspace=0.02, hspace=0.06, top=0.88, bottom=0.04)
    _save(fig, "Fig_11_SAR_Evidence_Panel.png")


# ═══════════════════════════════════════════════════════════════════
#  FIG 12 — STAGE DISTRIBUTION TIMELINE  (stacked area)
# ═══════════════════════════════════════════════════════════════════

def fig_12():
    # Use pixel counting from ALL stage images for comprehensive data
    stage_files = _stage_map()
    if not stage_files:
        return log.warning("Fig 12: no stage images")

    years = sorted(stage_files.keys())
    all_pcts = {}
    for y in years:
        pcts = _count_stage_pixels(stage_files[y])
        if pcts:
            all_pcts[y] = pcts

    if not all_pcts:
        return log.warning("Fig 12: no pixel data")

    plot_years = sorted(all_pcts.keys())
    x = np.arange(len(plot_years))

    fig, ax = plt.subplots(figsize=(DOUBLE_COL, 2.8))
    fig.suptitle("Fig. 12  |  Land Cover Stage Distribution Over Time (1989–2026)",
                 fontsize=11, fontweight="bold", color=ACCENT, y=0.99)

    # Stacked area
    bottom = np.zeros(len(plot_years))
    for s in range(1, 6):
        vals = np.array([all_pcts[y].get(s, 0) for y in plot_years])
        ax.fill_between(x, bottom, bottom + vals, color=SC[s], alpha=0.85,
                        label=SL[s], linewidth=0.5, edgecolor="white")
        # Annotate dominant segments
        for j, v in enumerate(vals):
            if v > 12:
                ax.text(x[j], bottom[j] + v / 2, f"{v:.0f}%",
                        ha="center", va="center", fontsize=5.5,
                        fontweight="bold", color="white",
                        path_effects=[pe.withStroke(linewidth=1.5,
                                                    foreground="black")])
        bottom += vals

    ax.set_xticks(x)
    ax.set_xticklabels(plot_years, fontsize=7, rotation=45, ha="right")
    ax.set_ylabel("Area Distribution (%)", fontsize=9, fontweight="bold")
    ax.set_ylim(0, 105)
    ax.set_xlim(-0.5, len(plot_years) - 0.5)
    ax.legend(loc="upper right", fontsize=6, frameon=True, edgecolor="#999",
              ncol=2, borderpad=0.3)
    ax.grid(axis="y", ls="--", alpha=0.25, color=GRID_CLR)
    ax.spines["bottom"].set_color(GRID_CLR)
    fig.text(0.5, 0.003, "Pixel-counted from stage classification maps  |  "
             + _aoi(), ha="center", fontsize=5, color="#666", style="italic")
    fig.subplots_adjust(top=0.90, bottom=0.18, left=0.08, right=0.97)
    _save(fig, "Fig_12_Stage_Distribution_Timeline.png")


# ═══════════════════════════════════════════════════════════════════
#  FIG 13 — POND COUNT & CONFIDENCE PROGRESSION
# ═══════════════════════════════════════════════════════════════════

def fig_13():
    hist = _load_stage_history()
    if not hist:
        return log.warning("Fig 13: no history")

    by = defaultdict(list)
    for r in hist:
        y = r.get("date", "")[:4]
        if y:
            by[y].append(r)
    years = sorted(by)
    ponds, conf, stgs = [], [], []
    for y in years:
        best = max(by[y], key=lambda r: r.get("confidence", 0))
        ponds.append(best.get("polygon_count", 0))
        conf.append(best.get("confidence", 0))
        stgs.append(best.get("stage", 0))

    fig, ax1 = plt.subplots(figsize=(DOUBLE_COL, 2.8))
    fig.suptitle("Fig. 13  |  Aquaculture Pond Detection — Temporal Quantification",
                 fontsize=11, fontweight="bold", color=ACCENT, y=0.99)

    c1, c2 = "#1A3FA0", "#D4762C"
    ax1.bar(range(len(years)), ponds, color=c1, alpha=0.7, edgecolor="white",
            linewidth=0.5, label="Detected Ponds", zorder=3)
    for i, (y, p) in enumerate(zip(years, ponds)):
        if p > 0:
            ax1.text(i, p + max(ponds) * 0.02, f"{p:,}",
                     ha="center", fontsize=6, fontweight="bold", color=c1)
        # Stage badge
        s = stgs[i]
        ax1.text(i, -max(ponds) * 0.06, f"S{s}",
                 ha="center", fontsize=6, fontweight="bold",
                 color=SC.get(s, "#333"),
                 bbox=dict(boxstyle="round,pad=0.1", fc="white",
                           edgecolor=SC.get(s, "#333"), linewidth=0.4))

    ax1.set_ylabel("Detected Ponds", fontsize=9, fontweight="bold", color=c1)
    ax1.set_xlabel("Epoch Year", fontsize=9, fontweight="bold")
    ax1.tick_params(axis="y", labelcolor=c1)
    ax1.set_ylim(-max(ponds) * 0.12, max(ponds) * 1.18)

    ax2 = ax1.twinx()
    ax2.plot(range(len(years)), conf, "o-", color=c2, lw=2, ms=6,
             mec="white", mew=1, zorder=5, label="Confidence")
    ax2.set_ylabel("Scene Confidence", fontsize=9, fontweight="bold", color=c2)
    ax2.tick_params(axis="y", labelcolor=c2)
    ax2.set_ylim(0, 1.05)

    ax1.set_xticks(range(len(years)))
    ax1.set_xticklabels(years, fontsize=7, rotation=45, ha="right")
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=6.5,
               frameon=True, edgecolor="#999")
    ax1.grid(axis="y", ls="--", alpha=0.2, color=GRID_CLR)
    fig.subplots_adjust(top=0.90, bottom=0.18, left=0.08, right=0.92)
    _save(fig, "Fig_13_Pond_Count_Progression.png")


# ═══════════════════════════════════════════════════════════════════
#  FIG 14 — PER-STAGE AREA QUANTIFICATION  (multi-line)
# ═══════════════════════════════════════════════════════════════════

def fig_14():
    stage_files = _stage_map()
    if not stage_files:
        return log.warning("Fig 14: no stage images")

    years = sorted(stage_files.keys())
    all_pcts = {}
    for y in years:
        pcts = _count_stage_pixels(stage_files[y])
        if pcts:
            all_pcts[y] = pcts

    if len(all_pcts) < 3:
        return log.warning("Fig 14: too few years")

    plot_years = sorted(all_pcts.keys())
    x_int = [int(y) for y in plot_years]

    fig, ax = plt.subplots(figsize=(DOUBLE_COL, 2.8))
    fig.suptitle("Fig. 14  |  Per-Stage Area Proportion — Temporal Trends",
                 fontsize=11, fontweight="bold", color=ACCENT, y=0.99)

    markers = {1: "o", 2: "s", 3: "^", 4: "D", 5: "v"}
    for s in range(1, 6):
        vals = [all_pcts[y].get(s, 0) for y in plot_years]
        ax.plot(x_int, vals, marker=markers[s], color=SC[s], lw=2, ms=5,
                mec="white", mew=0.8, label=SL[s], zorder=5)
        # End-point annotation
        if vals[-1] > 2:
            ax.annotate(f"{vals[-1]:.1f}%", (x_int[-1], vals[-1]),
                        xytext=(5, 0), textcoords="offset points",
                        fontsize=5.5, fontweight="bold", color=SC[s])
        if vals[0] > 2:
            ax.annotate(f"{vals[0]:.1f}%", (x_int[0], vals[0]),
                        xytext=(-20, 0), textcoords="offset points",
                        fontsize=5.5, fontweight="bold", color=SC[s])

    ax.set_xlabel("Year", fontsize=9, fontweight="bold")
    ax.set_ylabel("Area Proportion (%)", fontsize=9, fontweight="bold")
    ax.set_ylim(-2, 105)
    ax.legend(loc="center right", fontsize=6, frameon=True, edgecolor="#999",
              borderpad=0.3)
    ax.grid(True, ls="--", alpha=0.2, color=GRID_CLR)
    fig.subplots_adjust(top=0.90, bottom=0.14, left=0.08, right=0.90)
    _save(fig, "Fig_14_PerStage_Area_Trends.png")


# ═══════════════════════════════════════════════════════════════════
#  FIG 15 — ACCURACY ASSESSMENT DASHBOARD
# ═══════════════════════════════════════════════════════════════════

def fig_15():
    text = _load_accuracy()
    if not text:
        return log.warning("Fig 15: no accuracy data")
    recs = _parse_accuracy(text)
    if not recs:
        return

    fig = plt.figure(figsize=(DOUBLE_COL, 3.5))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.3, 1], wspace=0.25)

    # Table
    ax_t = fig.add_subplot(gs[0])
    ax_t.axis("off")
    ax_t.set_title("(a) Per-Epoch Accuracy Metrics", fontsize=9,
                    fontweight="bold", pad=8, loc="left")
    cols = ["Year", "Sensor", "Stage", "Ponds", "Conf.",
            "GMW OA", "GMW F1", "JRC OA", "JRC F1"]
    rows = [[r.get("year", "—"), r.get("sensor", "—")[:8],
             r.get("stage", "—"), str(r.get("ponds", "—")),
             f"{r.get('confidence', 0):.3f}",
             f"{r.get('gmw_oa', 0):.4f}" if "gmw_oa" in r else "—",
             f"{r.get('gmw_f1', 0):.4f}" if "gmw_f1" in r else "—",
             f"{r.get('jrc_oa', 0):.4f}" if "jrc_oa" in r else "—",
             f"{r.get('jrc_f1', 0):.4f}" if "jrc_f1" in r else "—"]
            for r in recs]

    tbl = ax_t.table(cellText=rows, colLabels=cols, cellLoc="center",
                     loc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(6)
    tbl.scale(1.0, 1.3)
    for j in range(len(cols)):
        tbl[0, j].set_facecolor(ACCENT)
        tbl[0, j].set_text_props(color="white", fontweight="bold", fontsize=5.5)
    for i in range(1, len(rows) + 1):
        for j in range(len(cols)):
            tbl[i, j].set_facecolor("#f0f4f8" if i % 2 == 0 else "#ffffff")
            tbl[i, j].set_edgecolor("#ddd")

    # Bar chart
    ax_b = fig.add_subplot(gs[1])
    ax_b.set_title("(b) GMW & JRC Accuracy Comparison", fontsize=9,
                    fontweight="bold", pad=8, loc="left")
    br = [r for r in recs if "gmw_oa" in r]
    if br:
        yrs = [r["year"] for r in br]
        x = np.arange(len(yrs))
        w = 0.18
        metrics = [
            ("gmw_oa", "GMW OA", "#1A3FA0"),
            ("gmw_f1", "GMW F1", "#2BA5CC"),
            ("jrc_oa", "JRC OA", "#D4762C"),
            ("jrc_f1", "JRC F1", "#C4A820"),
        ]
        for i, (key, lbl, clr) in enumerate(metrics):
            vals = [r.get(key, 0) * 100 for r in br]
            bars = ax_b.bar(x + (i - 1.5) * w, vals, w, label=lbl,
                            color=clr, edgecolor="white", linewidth=0.3)
            for bar, v in zip(bars, vals):
                if v > 0:
                    ax_b.text(bar.get_x() + bar.get_width() / 2,
                              bar.get_height() + 0.3, f"{v:.1f}",
                              ha="center", fontsize=4.5, fontweight="bold",
                              color=clr)
        ax_b.set_xticks(x)
        ax_b.set_xticklabels(yrs, fontsize=7)
        ax_b.set_ylabel("Accuracy (%)", fontsize=8, fontweight="bold")
        ax_b.set_ylim(75, 102)
        ax_b.legend(fontsize=5.5, loc="lower right", frameon=True,
                    edgecolor="#999")
        ax_b.grid(axis="y", ls="--", alpha=0.2, color=GRID_CLR)

    fig.suptitle("Fig. 15  |  Classification Accuracy Assessment",
                 fontsize=11, fontweight="bold", color=ACCENT, y=0.99)
    fig.subplots_adjust(top=0.87, bottom=0.08)
    _save(fig, "Fig_15_Accuracy_Dashboard.png")


# ═══════════════════════════════════════════════════════════════════
#  FIG 16 — ABLATION STUDY FULL TABLE  (horizontal forest plot)
# ═══════════════════════════════════════════════════════════════════

def fig_16():
    rows = _load_ablation()
    if not rows:
        return log.warning("Fig 16: no ablation data")

    # Parse baseline
    baseline_oa = baseline_f1 = 0
    comps, delta_oa, delta_f1, cats = [], [], [], []
    for row in rows:
        name = row.get("variant", row.get("name", ""))
        if not name:
            continue
        cat = row.get("category", "other")
        oa_v = f1_v = 0
        for k in row:
            lk = k.lower()
            if "gmw_oa" == lk:
                try: oa_v = float(row[k])
                except: pass
            if "gmw_f1" == lk:
                try: f1_v = float(row[k])
                except: pass
        if name == "baseline" or "baseline" in name.lower():
            baseline_oa, baseline_f1 = oa_v, f1_v
            continue
        comps.append(row.get("name", name)[:45])
        delta_oa.append((oa_v - baseline_oa) * 100 if baseline_oa else 0)
        delta_f1.append((f1_v - baseline_f1) * 100 if baseline_f1 else 0)
        cats.append(cat)

    if not comps:
        return log.warning("Fig 16: no parseable metrics")

    # ── Filter out components with zero impact on BOTH metrics ──
    nonzero = [i for i in range(len(comps))
               if abs(delta_oa[i]) > 0.001 or abs(delta_f1[i]) > 0.001]
    if not nonzero:
        return log.warning("Fig 16: all ablation deltas are zero — nothing to plot")

    comps    = [comps[i] for i in nonzero]
    delta_oa = [delta_oa[i] for i in nonzero]
    delta_f1 = [delta_f1[i] for i in nonzero]
    cats     = [cats[i] for i in nonzero]

    # Sort by absolute impact (largest first)
    order = sorted(range(len(comps)),
                   key=lambda i: abs(delta_oa[i]) + abs(delta_f1[i]),
                   reverse=True)
    comps    = [comps[i] for i in order]
    delta_oa = [delta_oa[i] for i in order]
    delta_f1 = [delta_f1[i] for i in order]
    cats     = [cats[i] for i in order]

    CAT_CLR = {
        "spectral_indices": "#1A7A3A", "temporal": "#C4A820",
        "sar": "#2BA5CC", "dip": "#D4762C", "river": "#1A3FA0",
        "harmonization": "#8B4513", "ccdc": "#6A0DAD", "hmm": "#DC143C",
        "gmw": "#006400", "hydro": "#4682B4", "elevation": "#A0522D",
        "combination": "#555555", "other": "#888888",
        "water_rejection": "#4169E1", "tidal": "#20B2AA",
        "snic": "#9370DB", "thresholds": "#CD853F",
        "soilgrids": "#708090", "temporal_stage": "#B8860B",
        "unmixing": "#FF6347", "baseline": "#333333",
    }

    # ── Single combined VERTICAL grouped bar chart ──
    bar_w   = 0.35
    x_pos   = np.arange(len(comps))
    fig, ax = plt.subplots(1, 1, figsize=(DOUBLE_COL, 4.5))
    fig.suptitle("Fig. 16  |  Ablation Study — Component Impact on Classification",
                 fontsize=11, fontweight="bold", color=ACCENT, y=0.995)

    # Colour helpers
    colors_oa = [CAT_CLR.get(cats[i], "#888") for i in range(len(comps))]
    def _lighten(hex_clr, factor=0.45):
        h = hex_clr.lstrip("#")
        r, g, b = int(h[:2], 16), int(h[2:4], 16), int(h[4:], 16)
        r = int(r + (255 - r) * factor)
        g = int(g + (255 - g) * factor)
        b = int(b + (255 - b) * factor)
        return f"#{r:02x}{g:02x}{b:02x}"
    colors_f1 = [_lighten(CAT_CLR.get(cats[i], "#888")) for i in range(len(comps))]

    # Vertical grouped bars
    bars_oa = ax.bar(x_pos - bar_w / 2, delta_oa, bar_w, color=colors_oa,
                     edgecolor="white", linewidth=0.3, label="Δ OA")
    bars_f1 = ax.bar(x_pos + bar_w / 2, delta_f1, bar_w, color=colors_f1,
                     edgecolor="white", linewidth=0.3, label="Δ F1")

    ax.axhline(0, color="#333", lw=0.8, ls="-", zorder=1)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(comps, fontsize=5, rotation=40, ha="right",
                       rotation_mode="anchor")
    ax.set_ylabel("Performance Change (percentage points)", fontsize=8,
                  fontweight="bold")
    ax.grid(axis="y", ls="--", alpha=0.2, color=GRID_CLR)

    # Value labels on top/bottom of bars
    for bars, vals in [(bars_oa, delta_oa), (bars_f1, delta_f1)]:
        for b, v in zip(bars, vals):
            if abs(v) > 0.001:
                ax.text(b.get_x() + b.get_width() / 2,
                        b.get_height() + (0.04 if v >= 0 else -0.04),
                        f"{v:+.2f}", ha="center", fontsize=4,
                        fontweight="bold",
                        va="bottom" if v >= 0 else "top")

    # Two-part legend: metric type + category
    metric_handles = [
        Patch(facecolor="#555555", edgecolor="white", label="Δ OA (dark)"),
        Patch(facecolor=_lighten("#555555"), edgecolor="white", label="Δ F1 (light)"),
    ]
    seen = set()
    cat_handles = []
    for c in cats:
        if c not in seen:
            seen.add(c)
            cat_handles.append(Patch(facecolor=CAT_CLR.get(c, "#888"),
                                     label=c.replace("_", " ").title()))

    all_handles = metric_handles + cat_handles
    fig.legend(handles=all_handles, loc="upper right",
               ncol=1, fontsize=5,
               frameon=True, edgecolor="#999", bbox_to_anchor=(0.99, 0.92))

    # Baseline reference annotation
    ax.text(0.01, 0.98,
            f"Baseline: OA={baseline_oa*100:.1f}%  F1={baseline_f1*100:.1f}%",
            transform=ax.transAxes, fontsize=5.5, fontweight="bold",
            ha="left", va="top", color="#333",
            bbox=dict(boxstyle="round,pad=0.2", fc="#f0f0f0", alpha=0.9,
                      edgecolor="#999", linewidth=0.4))

    fig.subplots_adjust(top=0.93, bottom=0.30, left=0.08, right=0.78)
    _save(fig, "Fig_16_Ablation_Full_Table.png")


# ═══════════════════════════════════════════════════════════════════
#  FIG 17 — VERIFIED SITE TRANSITION PROOF  (zoom crops)
# ═══════════════════════════════════════════════════════════════════

def fig_17():
    rgb = _fmap(os.path.join(config.IMAGE_DIR, "rgb_*.png"))
    stage = _stage_map()
    common = sorted(set(rgb) & set(stage))
    sel = _choose(common, ["1990", "2005", "2017", "2025"], 4)
    if not sel:
        return log.warning("Fig 17: no data")

    nsites = min(3, len(VERIFIED_SITES))
    ncols = len(sel)
    fig, axes = plt.subplots(nsites * 2, ncols,
                             figsize=(DOUBLE_COL, nsites * 2.4 + 1.0))
    fig.suptitle("Fig. 17  |  Verified Transition Sites — Zoom Crop Analysis",
                 fontsize=11, fontweight="bold", color=ACCENT, y=0.995)

    for si in range(nsites):
        site = VERIFIED_SITES[si]
        for c, y in enumerate(sel):
            for row_off, (src, lbl) in enumerate([(rgb, "RGB"), (stage, "Stage")]):
                r = si * 2 + row_off
                ax = axes[r, c]
                full = _img(src[y])
                crop = _crop_site(full, site, 80)
                if crop is not None:
                    ax.imshow(crop)
                ax.axis("off")
                if row_off == 0 and si == 0:
                    ax.set_title(y, fontsize=8, fontweight="bold", pad=2)
                if c == 0 and row_off == 0:
                    ax.set_ylabel(f"{site['name']}\nRGB",
                                  fontsize=6, fontweight="bold", labelpad=4)
                elif c == 0 and row_off == 1:
                    ax.set_ylabel("Stage", fontsize=6, fontweight="bold",
                                  labelpad=4)

    fig.legend(handles=_patches(), loc="lower center", ncol=5, fontsize=6,
               frameon=True, edgecolor="#999", bbox_to_anchor=(0.5, -0.01))
    fig.subplots_adjust(wspace=0.02, hspace=0.06, top=0.94, bottom=0.06)
    _save(fig, "Fig_17_Verified_Transition_Proof.png")


# ═══════════════════════════════════════════════════════════════════
#  FIG 18 — HIGH-RES GT vs CLASSIFICATION
# ═══════════════════════════════════════════════════════════════════

def fig_18():
    gt_dir = os.path.join(config.OUTPUT_DIR, "ground_truth")
    gt_files = sorted(glob.glob(os.path.join(gt_dir, "esri_z*_*.png")))
    stage = {k: v for k, v in _fmap(os.path.join(config.IMAGE_DIR, "stage_*.png")).items()
             if "polygon" not in os.path.basename(v)}
    rgb = _fmap(os.path.join(config.IMAGE_DIR, "rgb_*.png"))

    if not gt_files:
        return log.warning("Fig 18: no ESRI tiles")

    best_gt = gt_files[-1]
    gt_img = _img(best_gt)
    if gt_img is None:
        return

    latest = sorted(stage.keys())[-1] if stage else None
    if not latest:
        return

    stage_img = _img(stage[latest])
    rgb_img = _img(rgb[latest]) if latest in rgb else None

    ncols = 3 if rgb_img is not None else 2
    fig, axes = plt.subplots(1, ncols, figsize=(DOUBLE_COL, 2.8))
    fig.suptitle(f"Fig. 18  |  High-Resolution Validation — {latest}",
                 fontsize=11, fontweight="bold", color=ACCENT, y=0.99)

    panels = []
    if rgb_img is not None:
        panels = [
            (gt_img, "(a) ESRI World Imagery\n(~0.5 m resolution)"),
            (rgb_img, f"(b) Satellite RGB\n({latest}, {_sensor(latest)})"),
            (stage_img, f"(c) Stage Classification\n({latest})"),
        ]
    else:
        panels = [
            (gt_img, "(a) ESRI World Imagery\n(~0.5 m resolution)"),
            (stage_img, f"(b) Stage Classification\n({latest})"),
        ]

    for i, (im, t) in enumerate(panels):
        axes[i].imshow(im)
        axes[i].set_title(t, fontsize=8, fontweight="bold", linespacing=1.1,
                          pad=4)
        axes[i].axis("off")

    fig.legend(handles=_patches(), loc="lower center", ncol=5, fontsize=6,
               frameon=True, edgecolor="#999", bbox_to_anchor=(0.5, -0.02))
    fig.text(0.5, 0.02, _aoi(), ha="center", fontsize=5.5, color="#666",
             style="italic")
    fig.subplots_adjust(wspace=0.04, top=0.86, bottom=0.08)
    _save(fig, "Fig_18_HighRes_GT_vs_Classification.png")


# ═══════════════════════════════════════════════════════════════════
#  FIG 19 — STAGE CHANGE DETECTION HEATMAP  (transition matrix)
# ═══════════════════════════════════════════════════════════════════

def fig_19():
    stage_files = {k: v for k, v in
                   _fmap(os.path.join(config.IMAGE_DIR, "stage_*.png")).items()
                   if "polygon" not in os.path.basename(v)}
    years = sorted(stage_files.keys())
    if len(years) < 2:
        return log.warning("Fig 19: need ≥2 years")

    yr_from, yr_to = years[0], years[-1]
    img_from = _img(stage_files[yr_from])
    img_to = _img(stage_files[yr_to])
    if img_from is None or img_to is None:
        return

    # Resize to match
    from PIL import Image as PILImage
    h = min(img_from.shape[0], img_to.shape[0])
    w = min(img_from.shape[1], img_to.shape[1])
    img_from = np.array(PILImage.fromarray(img_from).resize((w, h)))
    img_to = np.array(PILImage.fromarray(img_to).resize((w, h)))

    def _classify_pixel(px):
        px = px.astype(float)
        best, best_d = 0, 999
        for sid, rgb in STAGE_RGB.items():
            d = np.sqrt(np.sum((px - rgb.astype(float)) ** 2))
            if d < best_d:
                best_d, best = d, sid
        return best if best_d < 80 else 0

    # Build transition matrix (sampled for speed)
    step = max(1, h * w // 50000)
    trans = np.zeros((6, 6), dtype=int)
    px_from = img_from.reshape(-1, 3)
    px_to = img_to.reshape(-1, 3)
    for i in range(0, len(px_from), step):
        s_from = _classify_pixel(px_from[i])
        s_to = _classify_pixel(px_to[i])
        if s_from > 0 and s_to > 0:
            trans[s_from, s_to] += 1

    matrix = trans[1:6, 1:6].astype(float)
    row_sums = matrix.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    matrix_pct = matrix / row_sums * 100

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(DOUBLE_COL, 3.0),
                                    gridspec_kw={"width_ratios": [1, 1]})
    fig.suptitle(f"Fig. 19  |  Stage Transition Matrix: "
                 f"{yr_from} → {yr_to}",
                 fontsize=11, fontweight="bold", color=ACCENT, y=0.99)

    # Heatmap
    cmap = LinearSegmentedColormap.from_list("trans",
                                             ["#FFFFFF", "#2BA5CC", "#1A3FA0"])
    im = ax1.imshow(matrix_pct, cmap=cmap, vmin=0, vmax=100, aspect="equal")
    labels = ["S1", "S2", "S3", "S4", "S5"]
    ax1.set_xticks(range(5))
    ax1.set_xticklabels([f"{l}\n({yr_to})" for l in labels], fontsize=6)
    ax1.set_yticks(range(5))
    ax1.set_yticklabels([f"{l}\n({yr_from})" for l in labels], fontsize=6)
    ax1.set_xlabel(f"Target Stage ({yr_to})", fontsize=8, fontweight="bold")
    ax1.set_ylabel(f"Source Stage ({yr_from})", fontsize=8, fontweight="bold")
    ax1.set_title("(a) Transition Probability (%)", fontsize=9,
                   fontweight="bold", pad=6)

    for i in range(5):
        for j in range(5):
            v = matrix_pct[i, j]
            clr = "white" if v > 50 else "black"
            ax1.text(j, i, f"{v:.1f}%", ha="center", va="center",
                     fontsize=6, fontweight="bold", color=clr)

    plt.colorbar(im, ax=ax1, shrink=0.8, label="Probability (%)")

    # Summary bar
    changed = {}
    unchanged = {}
    for s in range(5):
        total = matrix[s].sum()
        if total > 0:
            unchanged[s + 1] = matrix[s, s] / total * 100
            changed[s + 1] = 100 - unchanged[s + 1]

    if changed:
        x = np.arange(5)
        unch_vals = [unchanged.get(s, 0) for s in range(1, 6)]
        ch_vals = [changed.get(s, 0) for s in range(1, 6)]
        ax2.bar(x, unch_vals, 0.6, color=[SC[s] for s in range(1, 6)],
                alpha=0.6, label="Unchanged", edgecolor="white")
        ax2.bar(x, ch_vals, 0.6, bottom=unch_vals, color="#D4762C",
                alpha=0.8, label="Transitioned", edgecolor="white")
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels, fontsize=7)
        ax2.set_ylabel("Pixel Proportion (%)", fontsize=8, fontweight="bold")
        ax2.set_title(f"(b) Per-Stage Change ({yr_from}→{yr_to})",
                       fontsize=9, fontweight="bold", pad=6)
        ax2.legend(fontsize=6, loc="upper right", frameon=True, edgecolor="#999")
        ax2.grid(axis="y", ls="--", alpha=0.2, color=GRID_CLR)
        ax2.set_ylim(0, 105)

    fig.subplots_adjust(wspace=0.30, top=0.88, bottom=0.08)
    _save(fig, "Fig_19_Stage_Change_Heatmap.png")


# ═══════════════════════════════════════════════════════════════════
#  FIG 20 — STATIC ANCILLARY EVIDENCE  (JRC + DEM)
# ═══════════════════════════════════════════════════════════════════

def fig_20():
    jrc = os.path.join(config.FEATURE_DIR, "jrc_static.png")
    glo = os.path.join(config.FEATURE_DIR, "glo30_static.png")
    panels, titles = [], []
    if os.path.exists(jrc):
        panels.append(_img(jrc))
        titles.append("(a) JRC Global Surface Water\nOccurrence (%)")
    if os.path.exists(glo):
        panels.append(_img(glo))
        titles.append("(b) Copernicus GLO-30 DEM\nElevation (m)")
    if not panels:
        return log.warning("Fig 20: no ancillary")

    fig, axes = plt.subplots(1, len(panels),
                             figsize=(DOUBLE_COL, 2.8))
    fig.suptitle("Fig. 20  |  Static Ancillary Evidence Layers",
                 fontsize=11, fontweight="bold", color=ACCENT, y=0.99)
    if len(panels) == 1:
        axes = [axes]
    for i, (im, t) in enumerate(zip(panels, titles)):
        if im is not None:
            axes[i].imshow(im)
        axes[i].set_title(t, fontsize=8, fontweight="bold", linespacing=1.1,
                          pad=4)
        axes[i].axis("off")
    fig.text(0.5, 0.005, _aoi() + "  |  Pekel et al. 2016 (JRC GSW)  |  "
             "Copernicus DEM GLO-30",
             ha="center", fontsize=5, color="#666", style="italic")
    fig.subplots_adjust(wspace=0.06, top=0.86, bottom=0.04)
    _save(fig, "Fig_20_Static_Ancillary_Evidence.png")


# ═══════════════════════════════════════════════════════════════════
#  FIG 21 — COMPREHENSIVE 3-ROW SUMMARY  (RGB / NDVI / Stage)
# ═══════════════════════════════════════════════════════════════════

def fig_21():
    rgb = _fmap(os.path.join(config.IMAGE_DIR, "rgb_*.png"))
    stage = {k: v for k, v in _fmap(os.path.join(config.IMAGE_DIR, "stage_*.png")).items()
             if "polygon" not in os.path.basename(v)}
    ndvi = _fmap(os.path.join(config.FEATURE_DIR, "ndvi_*.png"))

    common = sorted(set(rgb) & set(stage) & set(ndvi))
    sel = _choose(common, KEY_EPOCHS, 8)
    if not sel:
        return log.warning("Fig 21: no data")

    ncols = len(sel)
    fig, axes = plt.subplots(3, ncols, figsize=(DOUBLE_COL, 4.8))
    fig.suptitle("Fig. 21  |  Comprehensive Multi-Layer Comparison — Key Epochs",
                 fontsize=11, fontweight="bold", color=ACCENT, y=0.995)

    row_labels = ["Satellite RGB", "NDVI (Vegetation)", "Stage Classification"]
    row_maps = [rgb, ndvi, stage]

    for r, (src, lbl) in enumerate(zip(row_maps, row_labels)):
        for c, y in enumerate(sel):
            ax = axes[r, c]
            im = _img(src[y])
            if im is not None:
                ax.imshow(im)
            if r == 0:
                ax.set_title(f"{y}\n({_sensor(y)})", fontsize=6.5,
                             fontweight="bold", pad=2, linespacing=1.0)
            ax.axis("off")
            if c == 0:
                ax.set_ylabel(lbl, fontsize=7, fontweight="bold", labelpad=6)
            if r == 2:
                _stage_anno(ax, stage[y], fontsize=4.5)

    fig.legend(handles=_patches(), loc="lower center", ncol=5, fontsize=6,
               frameon=True, edgecolor="#999", bbox_to_anchor=(0.5, -0.01))
    fig.text(0.5, 0.015, _aoi(), ha="center", fontsize=5, color="#666",
             style="italic")
    fig.subplots_adjust(wspace=0.02, hspace=0.06, top=0.93, bottom=0.06)
    _save(fig, "Fig_21_Comprehensive_Summary.png")


# ═══════════════════════════════════════════════════════════════════
#  FIG 22 — CONFIDENCE & VALIDATION TEMPORAL PROFILE
# ═══════════════════════════════════════════════════════════════════

def fig_22():
    hist = _load_stage_history()
    if not hist:
        return log.warning("Fig 22: no history")

    by = defaultdict(list)
    for r in hist:
        y = r.get("date", "")[:4]
        if y:
            by[y].append(r)
    years = sorted(by)
    conf, val, man, wat, elev, sar_s = [], [], [], [], [], []
    for y in years:
        best = max(by[y], key=lambda r: r.get("confidence", 0))
        conf.append(best.get("confidence", 0))
        val.append(best.get("validation_score", 0))
        scores = best.get("scores", {})
        man.append(scores.get("mangrove_score", 0))
        wat.append(scores.get("water_score", 0))
        elev.append(scores.get("elevation_score", 0))
        sar_s.append(scores.get("sar_score", 0))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(DOUBLE_COL, 2.8))
    fig.suptitle("Fig. 22  |  Multi-Evidence Validation Score Profile",
                 fontsize=11, fontweight="bold", color=ACCENT, y=0.99)

    # Panel (a) Overall
    ax1.plot(range(len(years)), conf, "o-", color="#1A3FA0", lw=2, ms=5,
             mec="white", label="Confidence", zorder=5)
    ax1.plot(range(len(years)), val, "s-", color="#D4762C", lw=2, ms=5,
             mec="white", label="Validation", zorder=5)
    ax1.set_xticks(range(len(years)))
    ax1.set_xticklabels(years, fontsize=7, rotation=45, ha="right")
    ax1.set_ylabel("Score", fontsize=9, fontweight="bold")
    ax1.set_ylim(0, 1.05)
    ax1.legend(fontsize=6.5, frameon=True, edgecolor="#999")
    ax1.grid(True, ls="--", alpha=0.2, color=GRID_CLR)
    ax1.set_title("(a) Confidence & Validation", fontsize=9,
                   fontweight="bold", pad=6)

    for i, (y, c, v) in enumerate(zip(years, conf, val)):
        ax1.annotate(f"{c:.2f}", (i, c), xytext=(0, 6),
                     textcoords="offset points", fontsize=5, ha="center",
                     color="#1A3FA0", fontweight="bold")

    # Panel (b) Sub-scores
    metrics = [
        ("Mangrove", man, "#1A7A3A", "o"),
        ("Water", wat, "#2BA5CC", "s"),
        ("Elevation", elev, "#A0522D", "^"),
        ("SAR", sar_s, "#6A0DAD", "D"),
    ]
    for lbl, vals, clr, mk in metrics:
        ax2.plot(range(len(years)), vals, f"{mk}-", color=clr, lw=1.5, ms=4,
                 mec="white", label=lbl, zorder=5)
    ax2.set_xticks(range(len(years)))
    ax2.set_xticklabels(years, fontsize=7, rotation=45, ha="right")
    ax2.set_ylabel("Sub-Score", fontsize=9, fontweight="bold")
    ax2.set_ylim(0, 1.1)
    ax2.legend(fontsize=6, frameon=True, edgecolor="#999", ncol=2)
    ax2.grid(True, ls="--", alpha=0.2, color=GRID_CLR)
    ax2.set_title("(b) Component Evidence Scores", fontsize=9,
                   fontweight="bold", pad=6)

    fig.subplots_adjust(wspace=0.25, top=0.88, bottom=0.18, left=0.08,
                        right=0.97)
    _save(fig, "Fig_22_Confidence_Validation_Profile.png")


# ═══════════════════════════════════════════════════════════════════
#  RUNNER
# ═══════════════════════════════════════════════════════════════════

ALL_FIGURES = [
    ("Fig 01: Full Temporal RGB Matrix",              fig_01),
    ("Fig 02: Full Temporal Stage Matrix",             fig_02),
    ("Fig 03: RGB vs Stage Key Epochs",                fig_03),
    ("Fig 04: Before–After Impact Hero",               fig_04),
    ("Fig 05: Ground Truth vs Detection",              fig_05),
    ("Fig 06: Multi-Layer Comparison",                 fig_06),
    ("Fig 07: Polygon Overlay Progression",            fig_07),
    ("Fig 08: NDVI Temporal Evolution",                fig_08),
    ("Fig 09: MNDWI Temporal Evolution",               fig_09),
    ("Fig 10: Multi-Index Evidence Panel",             fig_10),
    ("Fig 11: SAR + RVI Evidence",                     fig_11),
    ("Fig 12: Stage Distribution Timeline",            fig_12),
    ("Fig 13: Pond Count Progression",                 fig_13),
    ("Fig 14: Per-Stage Area Trends",                  fig_14),
    ("Fig 15: Accuracy Dashboard",                     fig_15),
    ("Fig 16: Ablation Study Full Table",              fig_16),
    ("Fig 17: Verified Transition Proof",              fig_17),
    ("Fig 18: High-Res GT vs Classification",          fig_18),
    ("Fig 19: Stage Change Heatmap",                   fig_19),
    ("Fig 20: Static Ancillary Evidence",              fig_20),
    ("Fig 21: Comprehensive 3-Row Summary",            fig_21),
    ("Fig 22: Confidence & Validation Profile",        fig_22),
]


def create_all_comparisons():
    log.info("=" * 70)
    log.info("  IEEE PUBLICATION-QUALITY COMPARISON GENERATOR  v3.0")
    log.info(f"  AOI     : {config.AOI['name']}")
    log.info(f"  Images  : {config.IMAGE_DIR}")
    log.info(f"  Features: {config.FEATURE_DIR}")
    log.info(f"  Output  : {COMPARE_DIR}")
    log.info(f"  DPI={DPI} | Font={FONT_FAM} | Figures={len(ALL_FIGURES)}")
    log.info("=" * 70)

    ok = 0
    for name, func in ALL_FIGURES:
        log.info(f"\n── {name} ──")
        try:
            func()
            ok += 1
        except Exception as e:
            log.error(f"  ✗ FAILED: {e}")
            traceback.print_exc()

    log.info("\n" + "=" * 70)
    log.info(f"  DONE — {ok}/{len(ALL_FIGURES)} figures generated")
    log.info(f"  Output: {COMPARE_DIR}")
    log.info("=" * 70)


# Backward-compatible alias used by main.py
def create_stage_progression_panel():
    create_all_comparisons()


if __name__ == "__main__":
    create_all_comparisons()
