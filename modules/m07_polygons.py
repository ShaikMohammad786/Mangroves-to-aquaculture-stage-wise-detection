"""
MODULE 7 — Polygon Extraction (v2.0 — Research-Grade Rewrite)

v2.0 IMPROVEMENTS:
  - Adaptive MNDWI thresholding via Otsu-style percentile
  - Morphological closing to join split pond pixels
  - Relaxed area/shape filters for dense aquaculture grids
  - Three-tier detection: MNDWI primary, CWI secondary, NDWI tertiary
  - Actual polygon boundary outlines (not centroid-based)
  - Lower min area: 0.05 ha (was 0.1 ha) for small ponds
"""

import ee
import config


def _build_water_evidence(features):
    band_names = features.bandNames()
    ndvi = features.select("ndvi")
    ndwi = features.select("ndwi")
    mndwi = features.select("mndwi")
    ndbi = ee.Image(ee.Algorithms.If(
        band_names.contains("ndbi"), features.select("ndbi"), ee.Image(0)
    )).rename("ndbi_detect")
    cwi = ee.Image(ee.Algorithms.If(
        band_names.contains("cwi"), features.select("cwi"), mndwi.add(ndwi).subtract(ndvi)
    )).rename("cwi_detect")
    water_fraction = ee.Image(ee.Algorithms.If(
        band_names.contains("water_fraction"), features.select("water_fraction"), ee.Image(0)
    )).rename("water_fraction")
    vv_mean = ee.Image(ee.Algorithms.If(
        band_names.contains("vv_mean"), features.select("vv_mean"), ee.Image(0)
    )).rename("vv_mean_detect")
    pixel_s4 = ee.Image(ee.Algorithms.If(
        band_names.contains("pixel_s4_fraction"), features.select("pixel_s4_fraction"), ee.Image(0)
    )).rename("pixel_s4_fraction")
    pixel_s5 = ee.Image(ee.Algorithms.If(
        band_names.contains("pixel_s5_fraction"), features.select("pixel_s5_fraction"), ee.Image(0)
    )).rename("pixel_s5_fraction")
    pixel_conf = ee.Image(ee.Algorithms.If(
        band_names.contains("pixel_confidence_mean"), features.select("pixel_confidence_mean"), ee.Image(0.5)
    )).rename("pixel_confidence_mean")

    not_bare_soil = ndbi.lt(0.15)
    sar_water = ee.Image(ee.Algorithms.If(
        band_names.contains("vv_mean"),
        vv_mean.lt(config.SAR.get("water_threshold_db", -14.0)),
        ee.Image(0)
    )).rename("sar_water")
    stage_water = pixel_s4.add(pixel_s5).clamp(0, 1).multiply(pixel_conf.gte(0.35))
    evidence = (
        mndwi.gt(0.0).toFloat().multiply(0.22)
        .add(ndwi.gt(0.05).toFloat().multiply(0.14))
        .add(cwi.gt(0.10).toFloat().multiply(0.16))
        .add(water_fraction.gt(config.SPECTRAL_UNMIXING.get("water_fraction_threshold", 0.30)).toFloat().multiply(0.18))
        .add(stage_water.toFloat().multiply(0.22))
        .add(sar_water.toFloat().multiply(0.08))
        .add(ndvi.lt(0.20).toFloat().multiply(0.08))
    ).multiply(not_bare_soil.toFloat()).rename("water_evidence")
    return evidence


def extract_pond_candidates(features, aoi, date_str, scale=None):
    """
    Extract candidate pond polygons from feature stack.

    v2.0: Three-tier water detection + morphological closing + relaxed filters.
    Returns ee.FeatureCollection of candidate polygons with shape metrics.

    Args:
        scale: vectorization and per-polygon reducers scale (meters). Use coarser
               values for older/low-res epochs to avoid GEE memory limits.
    """
    if scale is None:
        scale = config.TARGET_SCALE
    ndvi  = features.select("ndvi")
    mndwi = features.select("mndwi")
    ndwi  = features.select("ndwi")
    band_names = features.bandNames()
    pixel_s4 = ee.Image(ee.Algorithms.If(
        band_names.contains("pixel_s4_fraction"), features.select("pixel_s4_fraction"), ee.Image(0)
    )).rename("pixel_s4_fraction")
    pixel_s5 = ee.Image(ee.Algorithms.If(
        band_names.contains("pixel_s5_fraction"), features.select("pixel_s5_fraction"), ee.Image(0)
    )).rename("pixel_s5_fraction")
    pixel_conf = ee.Image(ee.Algorithms.If(
        band_names.contains("pixel_confidence_mean"), features.select("pixel_confidence_mean"), ee.Image(0.5)
    )).rename("pixel_confidence_mean")

    # -- Tier 1: MNDWI-based water detection (primary) --
    # v5.0: MNDWI > 0 is THE research-correct water threshold (Xu 2006)
    ndbi = ee.Image(ee.Algorithms.If(
        band_names.contains("ndbi"), features.select("ndbi"), ee.Image(0)
    )).rename("ndbi_detect")
    not_bare_soil = ndbi.lt(0.15)    # NDBI guard: reject bare soil

    water_t1 = mndwi.gt(-0.05).And(ndvi.lt(0.28)).And(not_bare_soil)  # v12.1: Lowered from 0.0/0.25

    # -- Tier 2: CWI-based (novel composite index) --
    has_cwi = band_names.contains("cwi")
    cwi = ee.Image(ee.Algorithms.If(
        has_cwi, features.select("cwi"), mndwi.add(ndwi).subtract(ndvi)
    )).rename("cwi_detect")
    water_t2 = cwi.gt(0.0).And(ndvi.lt(0.28)).And(not_bare_soil)  # v12.1: Lowered from 0.1/0.25

    # -- Tier 3: NDWI-based (catches clear open water) --
    water_t3 = ndwi.gt(0.0).And(ndvi.lt(0.25)).And(not_bare_soil)  # v12.1: Lowered from 0.05/0.20
    stage_water = pixel_s4.add(pixel_s5).gt(0.3).And(pixel_conf.gte(0.30))  # v12.1: Loosened from 0.5/0.35

    # Combined water mask (union of all tiers)
    # -- Tier 0: Spectral unmixing (sub-pixel) --
    # If water_fraction exists, use it as an additional candidate source.
    has_unmix = band_names.contains("water_fraction")
    water_fraction = ee.Image(ee.Algorithms.If(
        has_unmix, features.select("water_fraction"), ee.Image(0)
    )).rename("water_fraction")
    water_t0 = ee.Image(ee.Algorithms.If(
        has_unmix,
        water_fraction.gt(config.SPECTRAL_UNMIXING.get("water_fraction_threshold", 0.30))
        .And(ndvi.lt(0.30))
        .And(not_bare_soil),
        ee.Image(0)
    ))

    water_mask = water_t0.Or(water_t1).Or(water_t2).Or(water_t3).Or(stage_water)

    # v11.1: River rejection happens at POLYGON level (JRC + shape filters below),
    # NOT at the pixel water mask level. Pixel-level subtraction was too aggressive
    # and removed valid aquaculture ponds from the candidate set.

    water_evidence = _build_water_evidence(features)

    # -- Morphological closing to join split pond pixels --
    # Closing = dilation THEN erosion. Bridges gaps between adjacent pond
    # pixels separated by thin embankments (~15m wide = 0.5px at 30m).
    # v11.1: Reduced from 1.5 to 0.8 to prevent merging adjacent ponds
    # across 1-pixel embankments while still bridging sub-pixel gaps.
    close_kernel = ee.Kernel.circle(radius=0.8, units="pixels")
    water_closed = water_mask.focal_max(kernel=close_kernel) \
                             .focal_min(kernel=close_kernel)

    # -- Connected component size filtering --
    water_cluster_cfg = getattr(config, "WATER_CLUSTER", {})
    pixel_area_m2 = max(float(scale) * float(scale), 1.0)
    min_area_m2 = float(water_cluster_cfg.get("min_pond_area_m2", 600))
    split_large_area_m2 = float(water_cluster_cfg.get("split_large_component_area_m2", 45000))
    base_min_pixels = int(water_cluster_cfg.get("min_pond_pixels", 6))
    min_pixels = max(2, base_min_pixels, int(round(min_area_m2 / pixel_area_m2)))
    count_window_pixels = max(512, int(round(split_large_area_m2 / pixel_area_m2)) + 64)

    # v10.0: Removed duplicate min_pixels override that was here.
    # The calculation at line 142 is the single source of truth.
    count_window_pixels = max(512, int(round(split_large_area_m2 / pixel_area_m2)) + 64)

    pixel_counts = water_closed.selfMask().connectedPixelCount(count_window_pixels)
    size_filtered = water_closed.selfMask().where(pixel_counts.lt(min_pixels), 0).selfMask()

    use_snic = (
        config.EXTENSIONS.get("use_snic_segmentation", False)
        and getattr(config, "OBJECT_SEGMENTATION", {}).get("use_snic", False)
        and scale <= 20
    )

    # Vectorize
    vectors = None
    if use_snic:
        try:
            seg_cfg = getattr(config, "OBJECT_SEGMENTATION", {})
            seg_inputs = [water_evidence, ndvi.rename("ndvi_seg"), mndwi.rename("mndwi_seg"), ndwi.rename("ndwi_seg")]
            seg_inputs.append(ee.Image(ee.Algorithms.If(
                band_names.contains("vv_mean"),
                features.select("vv_mean"),
                ee.Image(0)
            )).rename("vv_seg"))
            seg_inputs.append(ee.Image(ee.Algorithms.If(
                band_names.contains("water_fraction"),
                features.select("water_fraction"),
                ee.Image(0)
            )).rename("water_frac_seg"))
            seg_inputs.append(ee.Image(ee.Algorithms.If(
                band_names.contains("edge_density"),
                features.select("edge_density"),
                ee.Image(0)
            )).rename("edge_seg"))

            snic_input = ee.Image.cat(seg_inputs).toFloat()
            seed_spacing = max(1, int(seg_cfg.get("snic_seed_spacing_px", 3)))
            neighborhood = max(seed_spacing * int(seg_cfg.get("snic_neighborhood_factor", 2)), seed_spacing + 1)
            snic = ee.Algorithms.Image.Segmentation.SNIC(
                image=snic_input,
                size=seed_spacing,
                compactness=float(seg_cfg.get("snic_compactness", 0.15)),
                connectivity=int(seg_cfg.get("snic_connectivity", 8)),
                neighborhoodSize=neighborhood
            )
            cluster_mask = snic.select("water_evidence_mean").gt(float(seg_cfg.get("segment_water_threshold", 0.45)))
            cluster_mask = cluster_mask.And(snic.select("ndvi_seg_mean").lt(0.30))
            vectors = snic.select("clusters").updateMask(cluster_mask).reduceToVectors(
                geometry=aoi,
                scale=scale,
                geometryType="polygon",
                eightConnected=True,
                maxPixels=1e9,
                tileScale=int(config.GEE_SAFE["tileScale"]),
                bestEffort=True,
            )
        except Exception:
            vectors = None

    if vectors is None:
        try:
            vectors = size_filtered.reduceToVectors(
                geometry=aoi,
                scale=scale,
                geometryType="polygon",
                eightConnected=True,
                maxPixels=1e9,
                tileScale=int(config.GEE_SAFE["tileScale"]),
                bestEffort=True,
            )
        except Exception:
            # Fallback with simpler approach
            vectors = water_closed.selfMask().reduceToVectors(
                geometry=aoi,
                scale=scale,
                geometryType="polygon",
                eightConnected=True,
                maxPixels=1e9,
                tileScale=int(config.GEE_SAFE["tileScale"]),
                bestEffort=True,
            )

    # -- Compute shape metrics for each polygon --
    def add_shape_metrics(feature):
        geom = feature.geometry()
        area = geom.area(maxError=1)
        perimeter = geom.perimeter(maxError=1)
        bounds = geom.bounds(maxError=1)
        bbox_area = bounds.area(maxError=1)

        # Shape metrics
        rectangularity = area.divide(bbox_area.max(1))
        compactness = area.multiply(4 * 3.14159).divide(
            perimeter.multiply(perimeter).max(1))
        elongation = perimeter.divide(area.sqrt().max(0.01))

        # Centroid
        centroid = geom.centroid(maxError=1)
        coords = centroid.coordinates()

        return feature.set({
            "area_m2": area,
            "perimeter_m": perimeter,
            "rectangularity": rectangularity,
            "compactness": compactness,
            "elongation": elongation,
            "needs_split": area.gt(split_large_area_m2),
            "centroid_lon": coords.get(0),
            "centroid_lat": coords.get(1),
            "date": date_str,
        })

    candidates = vectors.map(add_shape_metrics)

    # -- Shape filters --
    # v2.0: Relaxed for dense aquaculture grids at 30m
    min_area = max(
        float(getattr(config, "OBJECT_SEGMENTATION", {}).get("segment_min_area_m2", 450)),
        min_area_m2
    )
    max_area = max(float(water_cluster_cfg.get("max_component_area_m2", 250000)), 2000000.0)
    min_compactness = 0.01    # v12.1: Relaxed from 0.015 — detect more irregular ponds
    max_elongation = 65       # v12.1: Relaxed from 55 — allow longer narrow ponds

    filtered = candidates.filter(
        ee.Filter.And(
            ee.Filter.gte("area_m2", min_area),
            ee.Filter.lte("area_m2", max_area),
            ee.Filter.gte("compactness", min_compactness),
            ee.Filter.lte("elongation", max_elongation),
        )
    )

    # -- NDVI filter: reject dense vegetation polygons --
    # v2.0: Relaxed from 0.25 to 0.30 to include mixed-pixel ponds
    ndvi_water_summary = ee.Image.cat([
        ndvi.rename("ndvi_mean"),
        water_evidence.rename("water_evidence_mean"),
        pixel_s4.rename("pixel_s4_mean"),
        pixel_s5.rename("pixel_s5_mean"),
    ]).reduceRegions(
        collection=filtered,
        reducer=ee.Reducer.mean(),
        scale=scale,
        tileScale=int(config.GEE_SAFE["tileScale"])
    )
    filtered_ndvi = ndvi_water_summary.filter(ee.Filter.Or(
        ee.Filter.lt("ndvi_mean", 0.45),    # v3.1: relaxed from 0.34 — mixed pixels
        ee.Filter.And(
            ee.Filter.gt("water_evidence_mean", 0.25),   # v3.1: relaxed from 0.42
            ee.Filter.gt("rectangularity", 0.08),        # v3.1: relaxed from 0.15
            ee.Filter.gt("compactness", 0.02),           # v3.1: relaxed from 0.04
        ),
        ee.Filter.gt("pixel_s4_mean", 0.05),   # v3.1: relaxed from 0.12
        ee.Filter.gt("pixel_s5_mean", 0.05),   # v3.1: relaxed from 0.12
    ))

    # -- v3.0: JRC-based natural water body rejection --
    # Rivers, tidal channels, and permanent natural water are NOT aquaculture.
    # Reject polygons where JRC occurrence > 85% AND JRC seasonality > 10mo.
    has_jrc = band_names.contains("jrc_occurrence")
    has_jrc_seas = band_names.contains("jrc_seasonality")

    nwr = getattr(config, "NATURAL_WATER_REJECTION", {})

    if config.EXTENSIONS.get("use_natural_water_rejection", True):
        jrc_occ_img = ee.Image(ee.Algorithms.If(
            has_jrc, features.select("jrc_occurrence"), ee.Image(0)
        )).rename("jrc_occ")
        jrc_seas_img = ee.Image(ee.Algorithms.If(
            has_jrc_seas, features.select("jrc_seasonality"), ee.Image(0)
        )).rename("jrc_seas")

        # Sample JRC inside each polygon
        jrc_sampled = jrc_occ_img.addBands(jrc_seas_img).reduceRegions(
            collection=filtered_ndvi,
            reducer=ee.Reducer.mean(),
            scale=scale,
            tileScale=int(config.GEE_SAFE["tileScale"])
        )

        # Rename to avoid collision with existing "mean" from NDVI
        def _rename_jrc_means(f):
            f = ee.Feature(f)
            return f.set({
                "jrc_occ_mean": f.get("jrc_occ"),
                "jrc_seas_mean": f.get("jrc_seas"),
            })
        jrc_sampled = jrc_sampled.map(_rename_jrc_means)

        # Filter: keep only polygons that are NOT natural water
        jrc_occ_thresh = nwr.get("jrc_occurrence_min", 85)
        jrc_seas_thresh = nwr.get("jrc_seasonality_min", 10)

        # Natural water = JRC occ > 85 AND seasonality > 10
        # We KEEP polygons where this is NOT true
        natural_filter = ee.Filter.And(
            ee.Filter.gt("jrc_occ_mean", jrc_occ_thresh),
            ee.Filter.gt("jrc_seas_mean", jrc_seas_thresh),
        )
        # Also reject very elongated shapes that indicate rivers
        river_filter = ee.Filter.And(
            ee.Filter.lt("compactness", nwr.get("compactness_max", 0.04)),
            ee.Filter.gt("elongation", nwr.get("elongation_min", 30.0)),
        )

        # v11.1: Tightened — MUST be genuinely rectangular/compact to override
        # JRC natural water rejection. Rivers have low compactness/rectangularity
        # and should NOT pass this filter.
        aquaculture_geom_filter = ee.Filter.And(
            ee.Filter.gt("rectangularity", 0.15),   # v12.1: Loosened from 0.20
            ee.Filter.gt("compactness", 0.08),       # v12.1: Loosened from 0.12
            ee.Filter.gt("area_m2", 600),             # v12.1: Loosened from 800
        )

        # Keep persistent rectangular pond systems even if JRC marks them as stable water.
        keep_filter = ee.Filter.And(
            ee.Filter.Or(
                natural_filter.Not(),
                aquaculture_geom_filter
            ),
            ee.Filter.Or(
                river_filter.Not(),
                aquaculture_geom_filter
            )
        )
        final = jrc_sampled.filter(keep_filter)
    else:
        final = filtered_ndvi

    return final


def paint_polygon_outlines(candidates_fc, aoi, line_width=2):
    """
    Paint polygon outlines as a raster image for thumbnail overlay.

    v2.0: Uses actual polygon boundaries, not centroid-based points.
    Returns an ee.Image with polygon outlines.
    """
    if candidates_fc is None:
        return ee.Image(0).clip(aoi).rename("outlines").toInt()

    # Paint polygon boundaries as lines
    outline_image = ee.Image(0).paint(
        featureCollection=candidates_fc,
        color=1,      # uniform color for all outlines
        width=line_width
    ).clip(aoi).rename("outlines").toInt()

    return outline_image


def paint_stage_polygons(candidates_fc, aoi, polygon_list=None):
    """
    Paint polygons filled with their stage value.
    Used for the stage classification thumbnail overlay.
    """
    if candidates_fc is None or (polygon_list is not None and len(polygon_list) == 0):
        empty = ee.Image(0).clip(aoi).rename("stage").toInt()
        return empty.updateMask(empty.gt(0))

    # Try painting with stage property
    try:
        painted = ee.Image(0).paint(
            featureCollection=candidates_fc,
            color="stage",
        ).clip(aoi).rename("stage").toInt()
        return painted.updateMask(painted.gt(0))
    except Exception:
        empty = ee.Image(0).clip(aoi).rename("stage").toInt()
        return empty.updateMask(empty.gt(0))
