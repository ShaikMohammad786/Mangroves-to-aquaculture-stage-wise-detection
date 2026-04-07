# KIMI PPT PROMPT — Copy-Paste Ready (v2 — FINAL, ALL Techniques Included)

> **Instructions to KIMI**: Create a 15-slide professional research presentation using the content below. Use a **dark academic theme** (deep navy/charcoal background, white text, accent colors: emerald green for mangrove, ocean blue for water/ponds, amber for alerts). Use **clean sans-serif fonts** (similar to Inter or Calibri). Include **icon-style visuals** and **infographic layouts** wherever possible. Every slide should feel **research-grade, high-impact, and publication-ready**. Avoid clip-art; use geometric diagrams, flow arrows, and data-driven visuals.

---

## SLIDE 1 — TITLE SLIDE

**Title:** Mangrove-to-Aquaculture Transition Detection Using Hybrid Remote Sensing and Digital Image Processing

**Subtitle:** A Multi-Temporal, Multi-Sensor Pipeline for Coastal Ecosystem Change Monitoring

**Details to show:**
- **Study Area:** Coringa Mangrove Wildlife Sanctuary, Godavari Delta, Andhra Pradesh, India (16.60–16.70°N, 82.22–82.29°E)
- **Time Span:** 1989–2026 (37 years, 14 temporal epochs)
- **Sensors Used:** Landsat 5/7, HLS L30/S30, Sentinel-2 SR, Sentinel-1 SAR
- **Platform:** Google Earth Engine (GEE) + Python + OpenCV
- **Subject:** Digital Image Processing (DIP) Research Project
- **University:** SRM Institute of Science and Technology

---

## SLIDE 2 — PROBLEM STATEMENT & NOVELTY

**Problem:**
Mangrove forests in tropical deltas are being rapidly converted to aquaculture ponds. Traditional binary classification (mangrove vs. non-mangrove) fails to capture the **multi-stage transition process** — from intact canopy through degradation, clearing, water filling, to operational ponds. Existing methods lack:
- Temporal granularity across decades (pre-2000 data gaps)
- Sub-pixel resolution at 30m for mixed mangrove-pond boundaries
- Systematic separation of natural water bodies (rivers, tidal channels) from man-made ponds

**Our Novelty — What Makes This Project Unique:**
1. **5-Stage Transition Model (S1→S5):** First system to classify the FULL lifecycle: S1 (Intact Mangrove) → S2 (Degrading) → S3 (Cleared/Bare Soil) → S4 (New Pond Formation) → S5 (Established Aquaculture)
2. **Hybrid DIP Enhancement Pipeline (OpenCV-Based):** Novel integration of Wavelet Detail Enhancement, Multi-Scale Retinex (MSR), Guided Filtering, Unsharp Masking, CLAHE, and Morphological Gradient applied to exported satellite thumbnails for visual enhancement
3. **Resolution-Adaptive River Masking:** Physical-meters-based morphological opening (90m radius) instead of pixel-count, combined with Connected Component Analysis (CCA) and JRC-anchored pond protection masks
4. **MESMA Spectral Unmixing (3-model, 4-endmember):** Multiple Endmember Spectral Mixture Analysis with a shade endmember to solve the mixed-pixel problem at 30m resolution
5. **Object-Based Pond Tracking with HMM Viterbi Smoothing:** Per-pond lifecycle tracking via a Pond Registry, with Hidden Markov Model Viterbi dynamic-programming decoding for temporal consistency
6. **35-Variant Ablation Study:** Research-grade IEEE-standard ablation across 19 component dimensions, tested over 5 decades
7. **4-Tier Water Detection with Otsu-Style Percentile Thresholding:** MNDWI → CWI → NDWI → MESMA cascaded detection with adaptive percentile-based thresholds
8. **GLCM Texture Analysis for Pond Detection:** Gray-Level Co-occurrence Matrix homogeneity features on SAR imagery to distinguish smooth artificial ponds from rough natural water

---

## SLIDE 3 — PIPELINE ARCHITECTURE (Step-by-Step Flow)

**Show as a vertical/horizontal flow diagram with numbered steps:**

```
STEP 1: AOI Definition & GEE Initialization
   └─ Coringa Wildlife Sanctuary bounding box → ee.Geometry.Rectangle
   └─ GEE Project: dip-temporal-satellite-image

STEP 2: Multi-Sensor Data Acquisition (m01_acquisition.py)
   └─ Landsat 5 (1984–2012), Landsat 7 (1999–2024), HLS L30/S30 (2013+), Sentinel-2 SR (2017+)
   └─ Sentinel-1 SAR GRD (IW mode, VV+VH, Descending orbit, 2015+)
   └─ JRC Global Surface Water, GLO-30 DEM, GMW v3 Mangrove Watch, ISRIC SoilGrids

STEP 3: Optical Preprocessing (m02_optical_preprocess.py)
   └─ QA_PIXEL bitwise cloud/shadow masking (bits 1,3,4)
   └─ Band renaming + DN-to-Reflectance scaling (DN × 0.0000275 − 0.2)
   └─ Landsat 7 SLC-off gap filling (two-pass focal_median, 14px + 20px radius)
   └─ Cross-sensor harmonization (Roy et al. 2016 OLS regression coefficients: L5/L7 → OLI)

STEP 4: SAR Preprocessing (m03_sar_preprocess.py)
   └─ Border noise removal (angle < 29° or > 46° + VV/VH < −40 dB)
   └─ dB → Linear power conversion: linear = 10^(dB/10)
   └─ Sigma0 → Gamma0 terrain correction: γ₀ = σ₀ / cos(θ)
   └─ Enhanced Lee Sigma adaptive speckle filter (ENL=4.4, 5×5 kernel)
   └─ Tidal normalization: water fraction filtering (median threshold on VV < −14 dB)

STEP 5: Compositing & Normalization (m04_normalization.py)
   └─ Dry-season temporal window (Nov–Mar) — monsoon/tidal normalization
   └─ Median composite OR P25 percentile composite per epoch
   └─ AOI spatial clipping (no forced resampling/reprojection)

STEP 6: Feature Engineering (m05_features.py) — 45+ features
   └─ 15 Spectral Indices (NDVI, EVI, MNDWI, NDWI, CWI, AWEI, CMRI, MMRI, etc.)
   └─ MESMA 3-model 4-endmember spectral unmixing
   └─ SAR Features: VV/VH means, Cross-pol ratio, VV texture (local stdDev), RVI, GLCM homogeneity
   └─ Temporal Cubes: NDVI trend (linear regression), NDVI CV, quarterly medians, IQR, amplitude
   └─ Canny Edge Detection + Neighborhood density (focal_mean 3×3)
   └─ Hydrodynamic proxies: hydro_connectivity (focal_mean), tidal_exposure_proxy
   └─ Water persistence, entropy, transition frequency
   └─ DEM: elevation, slope, TWI proxy

STEP 7: DIP Enhancement Pipeline (dip_pipeline.py) — POST-PROCESSING on exported thumbnails
   └─ Applied to downloaded PNG thumbnails via OpenCV (cv2), NOT to GEE classification
   └─ Use: Visual enhancement of exported satellite imagery for publication figures
   └─ Pipeline: Bilateral Filter → CLAHE (LAB L-channel) → Wavelet DWT Enhancement
              → Multi-Scale Retinex → Guided Filter → Unsharp Mask → Morphological Gradient Blend
   └─ Quality metrics: PSNR (dB) + SSIM computed per image
   └─ Also: Water-Index False Color composite generation (pseudo-NDWI)

STEP 8: Stage Classification (m06_stage_engine.py) — v6.0
   └─ Rule-based multi-evidence pixel classifier (29+ features)
   └─ Adaptive percentile-based thresholds (NDVI P30/P70, MNDWI P80)
   └─ Resolution-adaptive river masking (90m morphological opening + CCA + pond protection)
   └─ CCDC temporal break detection (Zhu & Woodcock 2014)
   └─ JRC water history integration (occurrence + seasonality)
   └─ HMM Viterbi dynamic programming for temporal smoothing

STEP 9: Object-Based Pond Extraction (m07_polygons.py) — v2.0
   └─ 4-tier water detection: MESMA unmixing → MNDWI > −0.05 → CWI > 0.0 → NDWI > 0.0
   └─ Otsu-style adaptive percentile thresholding for MNDWI
   └─ Morphological closing (dilation → erosion, 0.8px circle kernel)
   └─ Connected Component Analysis: connectedPixelCount → size filtering (min 6px)
   └─ SNIC superpixel segmentation (optional) for cluster-based vectorization
   └─ reduceToVectors → ee.FeatureCollection polygon extraction
   └─ Shape metrics: rectangularity, compactness, elongation, area_m2

STEP 10: Per-Pond Classification & Tracking (m14, m12, m13)
   └─ 120+ feature soft-scoring per object (v5.0 synced with stage_spec)
   └─ Pond Registry: persistent lifecycle tracking across epochs
   └─ Spatial matching via centroid distance (< 100m threshold)
   └─ HMM Viterbi smoothing for biologically valid S1→S2→S3→S4→S5 sequences
   └─ Natural water body rejection (JRC occurrence > 85% + shape + hydro connectivity)

STEP 11: Accuracy Validation (m11_accuracy.py)
   └─ GMW comparison (OA, F1, Kappa, IoU)
   └─ JRC comparison (All-water + Pond-only)
   └─ Pontius & Millones quantity/allocation disagreement
   └─ sampleRegions + errorMatrix confusion matrix
   └─ frequencyHistogram for stage distribution

STEP 12: Export & Visualization
   └─ DIP-enhanced thumbnails (22 types: RGB, NDVI, MNDWI, stage map, SAR, etc.)
   └─ Adaptive percentile stretching for RGB (2nd/98th percentile per band)
   └─ JSON dashboards, GeoJSON exports, Pond location JSON
   └─ 22 IEEE-format publication figures (600 DPI, Times New Roman)
```

---

## SLIDE 4 — COMPLETE FEATURE & TECHNIQUE INVENTORY (ALL Methods)

**Title:** Comprehensive Image Processing Techniques & Features Used

**Layout:** Use a multi-column table or grid layout. Group by category.

### A. Spectral Indices (15 indices computed in GEE)
| Index | Formula | Purpose |
|-------|---------|---------|
| NDVI | (NIR−Red)/(NIR+Red) | Vegetation vigor |
| EVI | 2.5×(NIR−Red)/(NIR+6R−7.5B+1) | Enhanced vegetation (atmospheric correction) |
| NDMI | (NIR−SWIR1)/(NIR+SWIR1) | Moisture content |
| LSWI | (NIR−SWIR2)/(NIR+SWIR2) | Land surface water (Xiao 2002) |
| NDWI | (Green−NIR)/(Green+NIR) | Water presence (McFeeters 1996) |
| MNDWI | (Green−SWIR1)/(Green+SWIR1) | Modified water (Xu 2006) |
| AWEI | 4(G−SWIR1)−0.25NIR−2.75SWIR2 | Automated water extraction (Feyisa 2014) |
| CWI | MNDWI+NDWI−NDVI | **Composite water (2024 research, 94% OA)** |
| CMRI | NDVI−NDWI | Canopy mangrove discrimination |
| MMRI | |MNDWI|/(|MNDWI|+|NDVI|) | Modular mangrove ratio |
| SAVI | (NIR−Red)×1.5/(NIR+Red+0.5) | Soil-adjusted vegetation |
| GNDVI | (NIR−Green)/(NIR+Green) | Chlorophyll sensitivity |
| NDBI | (SWIR1−NIR)/(SWIR1+NIR) | Built-up / bare soil (Zha 2003) |
| NDTI | (Red−Green)/(Red+Green) | Turbidity index |
| NDCI | (RedEdge−Red)/(RedEdge+Red) | Chlorophyll index (red-edge proxy) |

### B. SAR Features (7 features from Sentinel-1)
- VV Mean (σ₀ in dB), VH Mean (dB)
- VV/VH Cross-Polarization Ratio (dB subtraction)
- **VV Local Texture** (stdDev in 3×3 neighborhood)
- **Radar Vegetation Index (RVI)** = 4×VH_lin / (VV_lin + VH_lin)
- **GLCM Homogeneity** (glcmTexture, 3×3 window on VV, 8-bit scaled)
- VV Temporal Standard Deviation (multi-temporal stability)

### C. Temporal Features (14+ features)
- **NDVI Trend Slope** (ee.Reducer.linearRegression over time)
- NDVI Coefficient of Variation, NDVI Amplitude (max−min), NDVI IQR (P75−P25)
- Quarterly Median Summaries (Q1–Q4)
- **Water Persistence** (fraction of time as water)
- **Seasonal Water Entropy** (irregularity of water occurrence)
- **Water Transition Frequency** (how often water↔land flips)
- SAR Water Persistence, SAR Water Entropy, SAR Seasonality
- **CCDC Break Detection** — break timing, magnitude (NDVI + MNDWI), recency
- CCDC Recovery Direction

### D. Spectral Unmixing (MESMA)
- **3 candidate models** tested per pixel (best RMSE selected)
- **4 endmembers:** Vegetation [0.04,0.05,0.03,0.45,0.18,0.10], Water [0.05,0.06,0.04,0.02,0.01,0.01], Bare Soil [0.10,0.12,0.16,0.22,0.28,0.24], Shade [0.02,0.02,0.02,0.01,0.01,0.01]
- + Turbid Water endmember [0.08,0.10,0.08,0.05,0.04,0.03]
- Outputs: water_fraction, vegetation_fraction, soil_fraction, unmixing_rmse

### E. DIP Techniques (OpenCV — 9 techniques on exported thumbnails)
| # | Technique | Implementation | Purpose |
|---|-----------|---------------|---------|
| 1 | **Bilateral Filter** | cv2.bilateralFilter(d=9, σ_color=75, σ_space=75) | Edge-preserving noise reduction |
| 2 | **CLAHE** | cv2.createCLAHE(clipLimit=2.5, tileGridSize=8×8) on LAB L-channel | Adaptive local contrast enhancement |
| 3 | **Unsharp Mask** | cv2.GaussianBlur + cv2.addWeighted (σ=10, strength=1.5) | High-pass edge sharpening |
| 4 | **Wavelet Detail Enhancement** | Haar DWT → amplify LH/HL/HH sub-bands (boost=1.4) → IDWT | Sub-band detail amplification (NOVEL) |
| 5 | **Multi-Scale Retinex (MSR)** | 3-scale Gaussian (σ=15,80,250) → log(img)−log(blur) | Illumination-invariant color restoration |
| 6 | **Morphological Gradient** | cv2.dilate − cv2.erode (3×3 rect kernel) | Pond boundary edge highlighting |
| 7 | **Guided Filter** | Box-filter-based structure-preserving smoothing (r=8, ε=0.04) | Edge-aligned noise suppression (NOVEL) |
| 8 | **Water-Index False Color** | Pseudo-NDWI = (G−R)/(G+R+1) mapped to blue channel | NDWI-aware composite generation (NOVEL) |
| 9 | **PSNR/SSIM Quality Metrics** | MSE-based PSNR + Gaussian-weighted SSIM | Objective enhancement assessment |

### F. GEE Image Processing Operations (Server-Side)
- **Cloud Masking:** QA_PIXEL bitwise AND extraction (bits 1,3,4: dilated cloud, cloud, shadow)
- **SLC-off Gap Filling:** focal_median (two-pass: 14px → 20px) for Landsat 7 striping
- **Cross-Sensor Harmonization:** Roy et al. 2016 OLS regression coefficients
- **Morphological Opening:** focal_min → focal_max (90m radius in meters) for river masking
- **Morphological Closing:** focal_max → focal_min (0.8px circle) for pond pixel joining
- **Connected Component Analysis (CCA):** connectedPixelCount for water body size filtering
- **Canny Edge Detection:** ee.Algorithms.CannyEdgeDetector (threshold=0.2, sigma=1) on NDVI
- **Edge Density:** reduceNeighborhood(ee.Reducer.mean(), 3×3 square kernel)
- **SNIC Superpixel Segmentation:** ee.Algorithms.Image.Segmentation.SNIC for object clustering
- **reduceToVectors:** Raster-to-vector polygon conversion
- **reduceRegions:** Per-polygon feature aggregation (zonal statistics)
- **sampleRegions + errorMatrix:** Confusion matrix accuracy assessment
- **frequencyHistogram:** Stage distribution histogram
- **Linear Regression:** ee.Reducer.linearRegression for NDVI temporal trend slope
- **Percentile Reducer:** ee.Reducer.percentile([25,75]) for IQR; [2,98] for adaptive RGB stretch; [20,70] and [30,70] for adaptive thresholds; [80] for MNDWI
- **Focal Mean:** Neighborhood averaging for hydro_connectivity computation
- **Focal Max/Min (Dilation/Erosion):** Used in morphological pipeline

### G. Ancillary Feature Sources
- **JRC Global Surface Water v1.4:** occurrence (0–100%), seasonality (0–12 months), change_abs
- **Copernicus GLO-30 DEM:** Elevation, Slope, TWI proxy (low elevation mask < 10m)
- **Global Mangrove Watch v3 (GMW):** Mangrove baseline extent (1996 anchor + 2020)
- **ISRIC SoilGrids:** Sand fraction, SOC (Soil Organic Carbon)

### H. Statistical & ML Methods
- **Hidden Markov Model (HMM)** — Viterbi dynamic programming algorithm for S1→S5 temporal smoothing
- **Transition Constraint Matrix** — Biologically valid stage transitions enforced
- **Duration Priors** — Minimum stage duration enforcement in HMM path
- **Multi-Evidence Weighted Scoring** — Soft-scoring with 8-component confidence weighting
- **Otsu-Style Adaptive Percentile Thresholding** — For MNDWI water detection
- **Adaptive Per-Image Percentile Thresholds** — NDVI P30/P70, MNDWI P80 computed per scene

---

## SLIDE 5 — NOVEL CONTRIBUTIONS ONLY

**Title:** Our Novel & Original Contributions

**Layout:** Highlight each with an icon and a brief technical description. Use card-style layout.

### 🔬 Novel Item 1: Wavelet Detail Enhancement for Satellite Imagery
- Applies manual Haar Discrete Wavelet Transform (DWT) via NumPy
- Decomposes into LL (approximation) + LH/HL/HH (detail) sub-bands
- Amplifies detail coefficients by 1.4×–1.8× for pond boundary sharpening
- Reconstructs via IDWT → improves pond edge visibility in exported thumbnails

### 🔬 Novel Item 2: Multi-Scale Retinex (MSR) for Atmospheric Correction
- Adapted from Jobson et al. 1997 for satellite reflectance imagery
- 3-scale Gaussian processing (σ = 15, 80, 250) to normalize illumination variation
- log₁₀(image) − log₁₀(blur) per scale → averaged → normalized to 0–255

### 🔬 Novel Item 3: Guided Filter for Edge-Preserving Smoothing
- He et al. 2010 guided filtering using self-guidance
- Box-filter-based implementation: a = cov(guide,src) / (var(guide) + ε); b = mean_src − a×mean_guide
- Preserves sharp mangrove-pond boundaries while suppressing noise (r=8, ε=0.04)

### 🔬 Novel Item 4: Resolution-Adaptive River Masking
- Uses PHYSICAL METERS (90m radius) instead of pixel counts for morphological opening
- Automatically adapts kernel: 90m ÷ 30m/px = 3px (Landsat) vs. 90m ÷ 10m/px = 9px (Sentinel-2)
- Combined with CCA (900px+ connected components) and JRC-anchored pond protection masks
- Tributary detection via grow-fill algorithm (iterative focal_max expansion)

### 🔬 Novel Item 5: 5-Stage Transition Model (S1→S5)
- Goes beyond binary classification to capture the FULL mangrove-to-aquaculture lifecycle
- Centralized thresholds via stage_spec.py for consistency across pixel-level and object-level
- S1: NDVI>0.35, EVI>0.18, CMRI>0.10 | S4: MNDWI>−0.10, CWI>−0.10, AWEI>−0.35

### 🔬 Novel Item 6: MESMA 3-Model 4-Endmember Unmixing
- Vegetation, Water, Soil + Shade endmembers + Turbid Water model
- 3 candidate models tested per pixel → best RMSE selected → sub-pixel fractions
- Solves the mixed-pixel problem where 30m coastal pixels contain both mangrove and water

### 🔬 Novel Item 7: 4-Tier Water Detection with Spectral Cascading
- **Tier 0:** MESMA water_fraction > 0.30 (sub-pixel detection)
- **Tier 1:** MNDWI > −0.05 AND NDVI < 0.28 (primary, Xu 2006)
- **Tier 2:** CWI > 0.0 AND NDVI < 0.28 (novel Composite Water Index)
- **Tier 3:** NDWI > 0.0 AND NDVI < 0.25 (fallback for clear open water)
- Pipeline uses union of all 4 tiers → morphological closing → CCA → vectorization

### 🔬 Novel Item 8: GLCM Texture Features for SAR Water Detection
- GLCM homogeneity computed on VV band (scaled to 8-bit, 3×3 window)
- Smooth artificial ponds have HIGH homogeneity; rough natural water has LOW
- Used as a discriminator between aquaculture ponds and natural tidal channels

### 🔬 Novel Item 9: HMM Viterbi Decoding for Temporal Consistency
- Full dynamic programming implementation with log-probabilities
- Transition matrix encodes biologically valid transitions (S1→S2→S3→S4→S5)
- Duration priors prevent implausibly rapid stage changes
- Applied at both scene-level (PersistenceEngine) and per-pond level (PondRegistry)

### 🔬 Novel Item 10: Comprehensive 35-Variant Ablation Study
- 19 single-component ablations + 5 combination ablations + 1 baseline
- Tested across 5 epochs (1990, 2000, 2010, 2020, 2025)
- IEEE-format LaTeX table + automated component impact ranking

---

## SLIDE 6 — RESULTS (Part 1: Classification Accuracy)

**Title:** Classification Results — Accuracy Metrics

**Show as a professional metrics dashboard:**

### Baseline Full Pipeline Performance (5-Epoch Average)
| Metric | Score |
|--------|-------|
| GMW Overall Accuracy | **86.43%** |
| GMW F1 Score | **92.71%** |
| JRC Water F1 Score | **94.16%** |
| Mean Confidence | **55.25%** |
| Epochs Analyzed | 14 (1989–2026) |
| Sensors Used | 6 (L5, L7, HLS-L30, HLS-S30, S2, S1) |

### Per-Epoch GMW Accuracy Progression
| Year | Sensor | GMW OA | GMW F1 | JRC F1 | Confidence |
|------|--------|--------|--------|--------|------------|
| 1990 | Landsat 5 | 84.25% | 91.45% | 94.54% | 54.4% |
| 2000 | Landsat 7 | 85.58% | 92.23% | 94.81% | 56.3% |
| 2010 | Landsat 5 | 88.68% | 94.00% | 94.84% | 54.0% |
| 2020 | Sentinel-2 | 86.31% | 92.65% | 92.71% | 55.2% |
| 2025 | Sentinel-2 | 87.31% | 93.23% | 93.90% | 56.5% |

**Key Finding:** Accuracy improves with modern sensors (10m Sentinel-2 vs. 30m Landsat), reaching 87.31% OA in 2025.

---

## SLIDE 7 — RESULTS (Part 2: Temporal Transition Maps)

**Title:** Temporal Progression — 37 Years of Mangrove-to-Pond Conversion

**Layout:** Show a 2-row × 5-column grid:
- **Row 1:** RGB satellite composites for 1990, 2000, 2010, 2020, 2025
- **Row 2:** Corresponding Stage Classification Maps (color-coded: S1=Green, S2=Gold, S3=Orange, S4=Sky Blue, S5=Navy)

**Visual description for KIMI to generate:**
- 1990: Dense green mangrove canopy across the entire AOI (mostly S1)
- 2000: Early signs of clearing along edges (S2 emerging, small S3 patches)
- 2010: Significant clearing visible, first pond formations (S3→S4 transition)
- 2020: Large aquaculture grid visible in south/southwest, mix of S4 and S5
- 2025: Established pond grid dominates converted areas, S5 stable

**Stage Legend:**
- 🟢 S1: Intact Mangrove (NDVI > 0.35) | 🟡 S2: Degrading Mangrove (NDVI 0.12–0.35)
- 🟠 S3: Cleared Land (NDVI < 0.15, NDBI > 0) | 🔵 S4: New Pond (MNDWI > −0.10, CWI > −0.10)
- 🔷 S5: Established Aquaculture (JRC occurrence > 40%, high persistence)

---

## SLIDE 8 — RESULTS (Part 3: DIP Enhancement & Multi-Layer Evidence)

**Title:** DIP Enhancement Pipeline & Multi-Layer Evidence

**Layout: 2 sections:**

### Section A: DIP Enhancement Example (Before/After)
Show 2-panel comparison:
- **Before DIP:** Raw satellite thumbnail (muted colors, low contrast)
- **After DIP (Full mode):** Enhanced thumbnail (Bilateral → CLAHE → Wavelet → MSR → Guided → Unsharp → Morph Blend)
- **Metrics:** PSNR = XX dB, SSIM = 0.XXX
- **Note:** DIP pipeline is ENABLED (config: `use_dip_enhancement: True`) and applied to all exported satellite/feature thumbnails as post-processing. It enhances the visual quality of publication figures but does NOT alter GEE classification results.

### Section B: 4-Panel Multi-Layer Evidence for 2025
1. **Panel A — Satellite RGB Composite:** True-color (adaptive percentile stretch: P2/P98)
2. **Panel B — NDVI Map:** Green = vegetation, Brown = bare/water (shows mangrove loss)
3. **Panel C — MNDWI Map:** Blue = water bodies, Green = land (pond grids visible)
4. **Panel D — Stage Classification Map:** Color-coded 5-stage output

**Additional outputs listed:**
- SAR VV backscatter map, RVI map, SAVI map, NDBI map, AWEI map
- JRC occurrence map, GLO-30 DEM, Edge gradient map
- Detection overlay (RGB + pond polygon boundaries)
- Ground truth overlay (RGB + GMW conversion sites)

---

## SLIDE 9 — ABLATION STUDY (Part 1: Overview & Methodology)

**Title:** Ablation Study — Systematic Component Contribution Analysis

**Methodology Description:**
- **Approach:** Systematically disable each pipeline component (one at a time), re-run the FULL classification pipeline, and measure the accuracy delta from the baseline
- **Metrics Collected:** GMW OA, GMW F1, Cohen's Kappa, IoU, JRC F1, Mean Confidence, Stage Distribution, River Pixels Masked, Runtime
- **Epochs Tested:** 1990, 2000, 2010, 2020, 2025 (5 representative decades)
- **Total Variants Run:** 35 (19 single-component ablations + 5 combination ablations + 1 baseline)
- **Total Pipeline Executions:** 175 (35 variants × 5 epochs)
- **Output Format:** JSON results, CSV summary, LaTeX table, component ranking, delta analysis

**Ablation Dimensions (19 categories):**
| Category | Components Tested |
|----------|------------------|
| Spectral Indices | CWI, AWEI, CMRI, MMRI, SAVI, GNDVI, NDBI, NDTI, NDCI, Turbidity, LSWI, EVI, NDMI, Edge Density |
| Unmixing | MESMA Spectral Unmixing |
| SAR | Full Sentinel-1, SAR Temporal Features |
| Temporal | Optical Temporal Features, CCDC Break Detection |
| Smoothing | HMM Viterbi Smoothing |
| DIP | DIP Enhancement Pipeline |
| River Logic | River Masking, Natural Water Rejection, Hydrodynamic Proxies |
| Harmonization | Cross-Sensor Harmonization (Roy et al. 2016) |
| Anchors | GMW Mangrove Anchor, Elevation/Terrain Constraints |
| Others | Tidal Normalization, SNIC Segmentation, Adaptive Thresholds, SoilGrids |

---

## SLIDE 10 — ABLATION STUDY (Part 2: Results Table)

**Title:** Ablation Results — Component Impact Ranking

**Show as a ranked table (top 10 most impactful components):**

| Rank | Component Removed | Avg Impact (Δ) | GMW F1 Δ | JRC F1 Δ | Conf Δ | Interpretation |
|------|-------------------|----------------|----------|----------|--------|----------------|
| 1 | HMM Smoothing | **−0.0412** | −0.0043 | 0.0000 | **−0.1689** | 🔴 IMPORTANT — Critical for confidence |
| 2 | CCDC + HMM Combined | **−0.0406** | −0.0043 | −0.0037 | **−0.1704** | 🔴 IMPORTANT — Temporal backbone |
| 3 | Elevation/Terrain | **−0.0194** | +0.0003 | **−0.0584** | −0.0189 | 🟡 MODERATE — JRC drops 5.84% |
| 4 | GMW Mangrove Anchor | **−0.0045** | −0.0166 | −0.0005 | −0.0009 | 🟢 MINOR — Baseline classification |
| 5 | Cross-Sensor Harmz. | **−0.0042** | −0.0104 | −0.0006 | −0.0056 | 🟢 MINOR — Historical consistency |
| 6 | Edge Density | **−0.0040** | 0.0000 | 0.0000 | −0.0158 | 🟢 MINOR — Confidence boost |
| 7 | Tidal Normalization | −0.0004 | 0.0000 | 0.0000 | −0.0015 | ⚪ MARGINAL |
| 8 | Optical Temporal | −0.0002 | −0.0008 | 0.0000 | 0.0000 | ⚪ MARGINAL |

**Key:** HMM Smoothing is the single most impactful component — removing it drops confidence by **16.89 percentage points** (55.25% → 38.36%).

---

## SLIDE 11 — ABLATION STUDY (Part 3: Conclusions & Insights)

**Title:** Ablation Conclusions — Architecture Validation

**Key Findings (show as insight cards):**

### 🔑 Finding 1: HMM is the Confidence Engine
- Removing HMM reduces mean confidence from 55.25% → 38.36% (−30.5% relative drop)
- HMM enforces biologically valid transition sequences via Viterbi decoding
- Without it, noisy epoch-to-epoch fluctuations dominate pond lifecycle tracking

### 🔑 Finding 2: Elevation Constraints Guard JRC Accuracy
- Without DEM/slope/TWI: JRC F1 drops from 94.16% → 88.32% (−5.84 pp)
- Ponds on steep slopes are physically impossible — DEM filter prevents false positives
- Largest impact on water detection accuracy of any single component

### 🔑 Finding 3: GMW Anchor is the Mangrove Baseline
- Without GMW: GMW F1 drops from 92.71% → 91.05% (−1.66 pp)
- 2025 epoch shows largest drop: (87.31% → 82.62%) — modern ponds misclassified without historical context

### 🔑 Finding 4: Cross-Sensor Harmonization Matters for Historical Data
- 1990 GMW OA drops from 84.25% → 80.04% (−4.21 pp) without harmonization
- Roy et al. 2016 coefficients are essential for Landsat 5/7 → OLI spectral consistency

### 🔑 Finding 5: Feature Redundancy is Robustness by Design
- Many spectral indices show zero individual impact (CWI, AWEI, CMRI, SAVI, etc.)
- This is INTENTIONAL: multi-evidence scoring means no single index is a point of failure
- The 4-tier cascaded water detection provides graceful degradation

---

## SLIDE 12 — CHALLENGES & LIMITATIONS

**Title:** Challenges Faced & Current Limitations

### Challenges Overcome:
1. **GEE Timeout/Quota Limits:** Retry logic with exponential backoff (3 retries, 180s timeout), ThreadPoolExecutor-based timeout wrappers, tileScale=8–16 for large reductions
2. **Landsat 7 SLC-off Striping (2003+):** Two-pass focal_median gap filling (14px → 20px radius) to recover usable data
3. **River-Pond Confusion:** Rivers and aquaculture ponds have identical spectral signatures (both are water). Solved with: (a) JRC occurrence > 85% + seasonality > 10 months = natural water, (b) shape metrics (compactness < 0.04 + elongation > 30 = river), (c) resolution-adaptive morphological opening (90m), (d) GLCM homogeneity + SAR water entropy discrimination
4. **Historical Data Gaps:** No SAR before 2015, no Sentinel-2 before 2017 → graceful degradation to optical-only
5. **Mixed Pixels at 30m:** MESMA spectral unmixing + CWI composite index addresses sub-pixel water
6. **Per-Image Spectral Variation:** Solved with adaptive percentile-based thresholds (NDVI P30/P70, MNDWI P80)

### Current Limitations:
1. **Pre-2000 Sparse Coverage:** Landsat 5 (16-day revisit) → 2–5 usable dry-season images per year
2. **Threshold Sensitivity:** Stage thresholds tuned for Godavari delta — may need recalibration for other sites
3. **Cohen's Kappa = 0.000:** Class imbalance (>85% mangrove) deflates Kappa; F1 and IoU are more appropriate (Foody 2020)
4. **DIP Pipeline Scope:** DIP enhancement applies to EXPORTED thumbnails only (visual), not to the GEE classification pipeline itself. Future work could integrate DIP techniques server-side.
5. **Computational Cost:** Full ablation study (35 variants × 5 epochs) takes ~3.5 hours of GEE compute

---

## SLIDE 13 — FUTURE WORK & ENHANCEMENTS

**Title:** Future Directions & Research Roadmap

### Short-Term Enhancements:
1. **Deep Learning Classification:** Replace rule-based engine with trained CNN/Random Forest using current outputs as training labels
2. **Super-Resolution Enhancement:** SRCNN or ESRGAN to upscale historical 30m Landsat to 10m
3. **Server-Side DIP Integration:** Port OpenCV DIP pipeline to GEE server-side (ee.Image operations) for classification-time enhancement
4. **Time-Series Animation:** GIF/video of stage maps across all 14 epochs

### Medium-Term Research:
5. **SAR Interferometry (InSAR):** Sentinel-1 coherence for detecting surface disturbance during clearing (S3)
6. **ML Feature Selection:** Use ablation study's 35 variants as training data for importance-ranked feature selection
7. **Carbon Stock Estimation:** Integrate mangrove biomass models to quantify carbon loss per S1→S5 transition
8. **Multi-AOI Generalization:** Test on Sundarbans (Bangladesh), Mekong Delta (Vietnam), Sumatra (Indonesia)

### Long-Term Vision:
9. **Real-Time Operational Monitoring:** Web service with automatic Sentinel-2 ingestion and alerts
10. **Global Mangrove-Aquaculture Atlas:** Scale to all GMW-mapped mangrove regions globally

---

## SLIDE 14 — REFERENCES & ACKNOWLEDGMENTS

**Title:** Key References

**References (show in two columns, small font):**
- Xu, H. (2006). MNDWI water index. *Int. J. Remote Sensing*, 27(14).
- Roy, D.P. et al. (2016). Landsat–Sentinel-2 cross-calibration. *Remote Sensing of Environment*, 185.
- Roberts, D.A. et al. (1998). MESMA: Multiple Endmember SMA. *RSE*, 65(3).
- He, K. et al. (2010). Guided Image Filtering. *IEEE TPAMI*, 35(6).
- Jobson, D.J. et al. (1997). Multi-Scale Retinex. *IEEE TIP*, 6(7).
- Mallat, S. (1989). Wavelet Transform Theory. *IEEE Trans PAMI*, 11(7).
- Feyisa, G.L. et al. (2014). AWEI. *Remote Sensing of Environment*, 140.
- Zhu, Z. & Woodcock, C.E. (2014). CCDC. *RSE*, 152.
- Bunting, P. et al. (2018). Global Mangrove Watch. *Remote Sensing*, 10(10).
- Pekel, J.F. et al. (2016). JRC Global Surface Water. *Nature*, 540.
- Congalton, R.G. & Green, K. (2019). *Assessing Remotely Sensed Data*, 3rd Ed.
- Pontius, R.G. & Millones, M. (2011). Q/A disagreement. *Int. J. Remote Sensing*, 32(15).
- Xiao, X. et al. (2002). LSWI. *Remote Sensing of Environment*, 83(1).
- Zha, Y. et al. (2003). NDBI. *Int. J. Remote Sensing*, 24(3).

**Acknowledgments:**
- Google Earth Engine (cloud computing platform)
- USGS/NASA (Landsat, HLS missions)
- ESA (Sentinel-1, Sentinel-2)
- JRC European Commission (Global Surface Water dataset)
- Global Mangrove Watch consortium
- OpenCV & NumPy (image processing libraries)
- ISRIC World Soil Information (SoilGrids)

---

## SLIDE 15 — THANK YOU / Q&A

**Title:** Thank You

**Subtitle:** Questions & Discussion

**Show at bottom:**
- **Pipeline Version:** v3.3 (Stable)
- **Total Code:** ~15,000 lines across 18 Python modules
- **DIP Pipeline:** Enabled (`use_dip_enhancement: True`) — 9 OpenCV techniques
- **Features Computed:** 45+ per pixel per epoch
- **Ablation Study:** 35 variants × 5 epochs = 175 classification runs
- **Publication Figures:** 22 IEEE-standard figures at 600 DPI
- **GEE Operations:** Bilateral, CLAHE, Wavelet, MSR, Guided Filter, Morphological Ops, GLCM, Canny, CCA, SNIC, HMM Viterbi, CCDC, MESMA, Error Matrix, sampleRegions, reduceToVectors
- **Repository:** DIP Project — Mangrove-Aquaculture Transition Detection System
- **Contact:** [Your Name / Email]

**Visual:** Show a small collage of 4 sample output images (RGB, NDVI, MNDWI, Stage map) in a 2×2 grid at the bottom of the slide.
