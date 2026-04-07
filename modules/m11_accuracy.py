"""
MODULE 11 — Accuracy Validation (v4.0 — Research-Grade, Publication-Ready)

Comprehensive accuracy assessment for mangrove-aquaculture detection.
Metrics: OA, Precision, Recall, F1, Cohen's Kappa, IoU (Jaccard).
Includes full confusion matrix, per-stage area breakdown, and class
imbalance diagnostics.

References:
  Congalton & Green 2019 (Assessing the Accuracy of RS Data)
  Foody 2002 (Status of land cover classification accuracy assessment)
  Pontius & Millones 2011 (Death to Kappa — quantity/allocation disagreement)
"""

import ee
import json
import os
import logging
import config
from modules.m15_ground_truth import get_gmw_epoch_extent

accuracy_log = logging.getLogger("ACCURACY")

STAGE_NAMES = {
    0: "River/Water (S0)",
    1: "Dense Mangrove (S1)",
    2: "Degraded Mangrove (S2)",
    3: "Cleared Land (S3)",
    4: "New Aquaculture (S4)",
    5: "Established Pond (S5)",
}


def _safe_getinfo_number(x, default=0, timeout_s=60):
    try:
        from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutTimeout
        with ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(x.getInfo)
            v = fut.result(timeout=timeout_s)
        if v is None:
            return default
        return v
    except Exception:
        return default


def compare_detected_ponds_to_converted_gt(detected_ponds_fc, converted_gt_fc, aoi, buffer_m=60):
    """
    Evaluate object-based pond detections against user ground truth (converted ponds).

    - If GT is polygons: we check whether each GT feature intersects any detected pond.
    - If GT is points: we buffer points by buffer_m and check intersection.

    Returns a dict with recall-like metrics and distances (best effort).
    """
    if converted_gt_fc is None:
        return {"available": False, "reason": "no_ground_truth"}
    if detected_ponds_fc is None:
        return {"available": False, "reason": "no_detections"}

    try:
        gt = ee.FeatureCollection(converted_gt_fc).filterBounds(aoi)
        det = ee.FeatureCollection(detected_ponds_fc).filterBounds(aoi)

        # Normalize GT geometry: if point -> buffer; else keep as is.
        def _geom_buffer_if_point(f):
            f = ee.Feature(f)
            g = f.geometry()
            gtype = g.type()
            buffered = ee.Geometry(g).buffer(buffer_m)
            geom = ee.Geometry(ee.Algorithms.If(gtype.compareTo("Point").eq(0), buffered, g))
            return f.setGeometry(geom)

        gt_norm = gt.map(_geom_buffer_if_point)

        # For each GT feature, mark if any detection intersects.
        def _has_match(f):
            f = ee.Feature(f)
            c = det.filterBounds(f.geometry()).size()
            return f.set("has_detection", c.gt(0))

        gt_scored = gt_norm.map(_has_match)
        matched = gt_scored.filter(ee.Filter.eq("has_detection", True)).size()
        total = gt_scored.size()

        def _det_has_gt(f):
            f = ee.Feature(f)
            c = gt_norm.filterBounds(f.geometry()).size()
            return f.set("has_gt", c.gt(0))

        det_scored = det.map(_det_has_gt)
        matched_det = det_scored.filter(ee.Filter.eq("has_gt", True)).size()
        det_total = det_scored.size()

        matched_n = _safe_getinfo_number(matched, 0)
        total_n = _safe_getinfo_number(total, 0)
        matched_det_n = _safe_getinfo_number(matched_det, 0)
        det_total_n = _safe_getinfo_number(det_total, 0)
        recall = (matched_n / total_n) if total_n else 0.0
        precision = (matched_det_n / det_total_n) if det_total_n else 0.0
        f1 = 0.0
        if precision + recall > 0:
            f1 = 2.0 * precision * recall / (precision + recall)

        return {
            "available": True,
            "buffer_m": buffer_m,
            "gt_total": total_n,
            "gt_matched": matched_n,
            "det_total": det_total_n,
            "det_matched": matched_det_n,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
        }
    except Exception as e:
        return {"available": False, "error": str(e)}

def _compute_kappa(tp, fp, fn, tn):
    """Cohen's Kappa coefficient (Congalton & Green 2019)."""
    total = tp + fp + fn + tn
    if total <= 0:
        return 0.0
    po = (tp + tn) / total  # observed agreement
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (total * total)  # expected
    if pe >= 1.0:
        return 1.0
    return (po - pe) / (1.0 - pe)


def _compute_iou(tp, fp, fn):
    """Intersection over Union (Jaccard Index)."""
    union = tp + fp + fn
    if union <= 0:
        return 0.0
    return tp / union


def _compute_quantity_allocation(tp, fp, fn, tn):
    """Pontius & Millones 2011 quantity/allocation disagreement.
    More informative than Kappa for imbalanced classes."""
    total = tp + fp + fn + tn
    if total <= 0:
        return 0.0, 0.0
    # Quantity disagreement
    q = abs((tp + fp) - (tp + fn)) / total
    # Allocation disagreement
    a = 2 * min(fp, fn) / total
    return round(q, 4), round(a, 4)


def _print_confusion_matrix(tp, fp, fn, tn, label_pos="Positive", label_neg="Negative", title="Confusion Matrix"):
    """Print a publication-quality confusion matrix to terminal."""
    total = tp + fp + fn + tn
    print(f"\n  ┌{'─'*54}┐")
    print(f"  │  {title:^50s}  │")
    print(f"  ├{'─'*54}┤")
    print(f"  │{'':>20s} │ Ref {label_pos:>10s} │ Ref {label_neg:>10s} │")
    print(f"  ├{'─'*54}┤")
    print(f"  │ Det {label_pos:>13s} │ TP = {tp:>10,d} │ FP = {fp:>10,d} │")
    print(f"  │ Det {label_neg:>13s} │ FN = {fn:>10,d} │ TN = {tn:>10,d} │")
    print(f"  └{'─'*54}┘")
    print(f"  Total pixels: {total:,d}")


def compare_with_gmw(stage_image, mangrove_baseline, aoi, target_year=None, scale=30):
    """
    Compare detected mangrove extent (S1) with Global Mangrove Watch.

    v4.0: Publication-ready output with full confusion matrix, per-stage
    area breakdown, class imbalance diagnostics, and Pontius & Millones
    quantity/allocation disagreement (superior to Kappa for imbalanced data).

    Metrics: OA, Precision, Recall, F1, Kappa, IoU, Quantity/Allocation.
    References:
      Congalton & Green 2019, Pontius & Millones 2011, Foody 2020
    """
    if mangrove_baseline is None:
        accuracy_log.warning("Mangrove Watch baseline not available, skipping GMW comparison")
        return {"gmw_available": False}

    our_mangrove = stage_image.select("stage").eq(1)

    try:
        if target_year is not None:
            gmw = get_gmw_epoch_extent(aoi, target_year)
        else:
            gmw = mangrove_baseline.first().select(0).gt(0)

        tp = our_mangrove.And(gmw)
        fp = our_mangrove.And(gmw.Not())
        fn = our_mangrove.Not().And(gmw)
        tn = our_mangrove.Not().And(gmw.Not())

        # Confusion matrix counts at sensor-native scale
        counts = ee.Image.cat([
            tp.rename("tp"), fp.rename("fp"),
            fn.rename("fn"), tn.rename("tn")
        ]).reduceRegion(
            reducer=ee.Reducer.sum(),
            geometry=aoi,
            scale=scale,
            maxPixels=1e9,
            bestEffort=True,
            tileScale=int(config.GEE_SAFE["tileScale"])
        ).getInfo()

        tp_c = int(counts.get("tp") or 0)
        fp_c = int(counts.get("fp") or 0)
        fn_c = int(counts.get("fn") or 0)
        tn_c = int(counts.get("tn") or 0)
        total = tp_c + fp_c + fn_c + tn_c

        accuracy = (tp_c + tn_c) / max(total, 1)
        precision = tp_c / max(tp_c + fp_c, 1)
        recall = tp_c / max(tp_c + fn_c, 1)
        f1 = 2 * precision * recall / max(precision + recall, 0.001)
        kappa = _compute_kappa(tp_c, fp_c, fn_c, tn_c)
        iou = _compute_iou(tp_c, fp_c, fn_c)
        q_disagree, a_disagree = _compute_quantity_allocation(tp_c, fp_c, fn_c, tn_c)

        # Per-stage pixel histogram (non-blocking)
        stage_dist = {}
        per_stage_metrics = {}
        try:
            stage_hist = stage_image.select("stage").reduceRegion(
                reducer=ee.Reducer.frequencyHistogram(),
                geometry=aoi,
                scale=scale,
                maxPixels=1e9,
                bestEffort=True,
                tileScale=int(config.GEE_SAFE["tileScale"])
            ).getInfo()
            stage_dist = stage_hist.get("stage", {})
        except Exception:
            pass
        for stage_id_str, px_count in stage_dist.items():
            try:
                stage_id = int(float(stage_id_str))
                px_count = int(float(px_count))
            except Exception:
                continue
            per_stage_metrics[str(stage_id)] = {
                "pixel_count": px_count,
                "fraction": round(px_count / max(total, 1), 4),
            }

        # ── Publication-quality terminal output ──
        pixel_area_m2 = scale * scale
        ha_factor = pixel_area_m2 / 10000.0

        print(f"\n{'─'*60}")
        print(f"  MANGROVE ACCURACY ASSESSMENT (vs Global Mangrove Watch)")
        print(f"  Year: {target_year}  |  Scale: {scale}m  |  Ref: Bunting et al. 2018")
        print(f"{'─'*60}")

        _print_confusion_matrix(tp_c, fp_c, fn_c, tn_c,
            label_pos="Mangrove", label_neg="Non-Mng",
            title=f"Mangrove Confusion Matrix ({target_year})")

        print(f"\n  ── Classification Metrics ──")
        print(f"    Overall Accuracy (OA)     : {accuracy:.4f}  ({accuracy:.2%})")
        print(f"    Precision (User's Acc.)    : {precision:.4f}  ({precision:.2%})")
        print(f"    Recall (Producer's Acc.)   : {recall:.4f}  ({recall:.2%})")
        print(f"    F1 Score                  : {f1:.4f}  ({f1:.2%})")
        print(f"    Cohen's Kappa             : {kappa:.4f}")
        print(f"    IoU (Jaccard Index)        : {iou:.4f}")
        print(f"    Quantity Disagreement      : {q_disagree:.4f}  (Pontius & Millones 2011)")
        print(f"    Allocation Disagreement    : {a_disagree:.4f}  (Pontius & Millones 2011)")

        # Class imbalance diagnostic
        pos_rate = (tp_c + fn_c) / max(total, 1)
        if pos_rate > 0.8 or pos_rate < 0.2:
            print(f"    ⚠ Class imbalance: {pos_rate:.1%} positive — Kappa deflated")
            print(f"      (Foody 2020: Use F1 + IoU for imbalanced data)")

        print(f"\n  ── Area Statistics ──")
        print(f"    Our Mangrove (S1)         : {(tp_c + fp_c):,d} px = {(tp_c + fp_c) * ha_factor:.1f} ha")
        print(f"    GMW Reference Mangrove    : {(tp_c + fn_c):,d} px = {(tp_c + fn_c) * ha_factor:.1f} ha")
        print(f"    Overlap (TP)              : {tp_c:,d} px = {tp_c * ha_factor:.1f} ha")
        print(f"    Commission Error (FP)     : {fp_c:,d} px = {fp_c * ha_factor:.1f} ha")
        print(f"    Omission Error (FN)       : {fn_c:,d} px = {fn_c * ha_factor:.1f} ha")

        if stage_dist:
            print(f"\n  ── Per-Stage Pixel Distribution ──")
            sorted_stages = sorted(stage_dist.items(), key=lambda x: int(float(x[0])))
            for sid_str, count_val in sorted_stages:
                try:
                    sid = int(float(sid_str))
                    cnt = int(float(count_val))
                    pct = cnt / max(total, 1) * 100
                    name = STAGE_NAMES.get(sid, f"Stage {sid}")
                    bar = '█' * int(pct / 2) + '░' * (50 - int(pct / 2))
                    print(f"    S{sid} {name:<24s} {bar} {pct:5.1f}% ({cnt:,d} px, {cnt * ha_factor:.1f} ha)")
                except Exception:
                    continue

        print(f"{'─'*60}")

        result = {
            "gmw_available": True,
            "target_year": target_year,
            "scale_m": scale,
            "true_positive": tp_c,
            "false_positive": fp_c,
            "false_negative": fn_c,
            "true_negative": tn_c,
            "total_pixels": total,
            "overall_accuracy": round(accuracy, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
            "kappa": round(kappa, 4),
            "iou": round(iou, 4),
            "quantity_disagreement": q_disagree,
            "allocation_disagreement": a_disagree,
            "producers_accuracy": round(recall, 4),
            "users_accuracy": round(precision, 4),
            "our_mangrove_ha": round((tp_c + fp_c) * ha_factor, 2),
            "gmw_mangrove_ha": round((tp_c + fn_c) * ha_factor, 2),
            "stage_distribution": stage_dist,
            "per_stage_metrics": per_stage_metrics,
        }

        accuracy_log.info(
            f"GMW (year={target_year}): OA={accuracy:.2%}, F1={f1:.2%}, "
            f"Kappa={kappa:.4f}, IoU={iou:.4f}, P={precision:.2%}, R={recall:.2%}"
        )
        return result

    except Exception as e:
        accuracy_log.error(f"GMW comparison error: {e}")
        return {"gmw_available": False, "error": str(e)}



def compare_with_jrc(stage_image, jrc_water, aoi, scale=30):
    """
    Compare detected water areas with JRC Global Surface Water.
    v4.0: Publication-ready. Two comparisons:
      1. Aquaculture water (S4+S5) vs JRC
      2. All water (S0+S4+S5) vs JRC (includes river mask)
    """
    if jrc_water is None:
        accuracy_log.warning("JRC water data not available, skipping JRC comparison")
        return {"jrc_available": False}

    stage = stage_image.select("stage")
    jrc_mask = jrc_water.select("occurrence").gt(50)
    pixel_area_m2 = scale * scale
    ha_factor = pixel_area_m2 / 10000.0

    try:
        # ── Comparison A: ALL water (S0 river + S4 new pond + S5 established) vs JRC ──
        our_all_water = stage.eq(0).Or(stage.gte(4))
        tp_a = our_all_water.And(jrc_mask)
        fp_a = our_all_water.And(jrc_mask.Not())
        fn_a = our_all_water.Not().And(jrc_mask)
        tn_a = our_all_water.Not().And(jrc_mask.Not())

        counts_all = ee.Image.cat([
            tp_a.rename("tp"), fp_a.rename("fp"),
            fn_a.rename("fn"), tn_a.rename("tn")
        ]).reduceRegion(
            reducer=ee.Reducer.sum(),
            geometry=aoi,
            scale=scale,
            maxPixels=1e9,
            bestEffort=True,
            tileScale=int(config.GEE_SAFE["tileScale"])
        ).getInfo()

        tp_all = int(counts_all.get("tp") or 0)
        fp_all = int(counts_all.get("fp") or 0)
        fn_all = int(counts_all.get("fn") or 0)
        tn_all = int(counts_all.get("tn") or 0)
        total = tp_all + fp_all + fn_all + tn_all

        acc_all = (tp_all + tn_all) / max(total, 1)
        prec_all = tp_all / max(tp_all + fp_all, 1)
        rec_all = tp_all / max(tp_all + fn_all, 1)
        f1_all = 2 * prec_all * rec_all / max(prec_all + rec_all, 0.001)
        kappa_all = _compute_kappa(tp_all, fp_all, fn_all, tn_all)
        iou_all = _compute_iou(tp_all, fp_all, fn_all)
        q_all, a_all = _compute_quantity_allocation(tp_all, fp_all, fn_all, tn_all)

        # ── Comparison B: Aquaculture ponds only (S4+S5) vs JRC ──
        our_ponds = stage.gte(4)
        tp_p = our_ponds.And(jrc_mask)
        fp_p = our_ponds.And(jrc_mask.Not())
        fn_p = our_ponds.Not().And(jrc_mask)
        tn_p = our_ponds.Not().And(jrc_mask.Not())

        counts_pond = ee.Image.cat([
            tp_p.rename("tp"), fp_p.rename("fp"),
            fn_p.rename("fn"), tn_p.rename("tn")
        ]).reduceRegion(
            reducer=ee.Reducer.sum(),
            geometry=aoi,
            scale=scale,
            maxPixels=1e9,
            bestEffort=True,
            tileScale=int(config.GEE_SAFE["tileScale"])
        ).getInfo()

        tp_pond = int(counts_pond.get("tp") or 0)
        fp_pond = int(counts_pond.get("fp") or 0)
        fn_pond = int(counts_pond.get("fn") or 0)
        tn_pond = int(counts_pond.get("tn") or 0)

        acc_pond = (tp_pond + tn_pond) / max(total, 1)
        prec_pond = tp_pond / max(tp_pond + fp_pond, 1)
        rec_pond = tp_pond / max(tp_pond + fn_pond, 1)
        f1_pond = 2 * prec_pond * rec_pond / max(prec_pond + rec_pond, 0.001)
        kappa_pond = _compute_kappa(tp_pond, fp_pond, fn_pond, tn_pond)
        iou_pond = _compute_iou(tp_pond, fp_pond, fn_pond)

        # ── Publication-quality terminal output ──
        print(f"\n{'─'*60}")
        print(f"  WATER DETECTION ACCURACY (vs JRC Global Surface Water)")
        print(f"  Scale: {scale}m  |  JRC threshold: >50% occurrence")
        print(f"  Ref: Pekel et al. 2016 (Nature)")
        print(f"{'─'*60}")

        print(f"\n  ── A. All Water (S0 rivers + S4/S5 ponds) vs JRC ──")
        _print_confusion_matrix(tp_all, fp_all, fn_all, tn_all,
            label_pos="Water", label_neg="Land",
            title="All Water vs JRC")
        print(f"    OA={acc_all:.2%}  P={prec_all:.2%}  R={rec_all:.2%}  F1={f1_all:.2%}")
        print(f"    Kappa={kappa_all:.4f}  IoU={iou_all:.4f}")
        print(f"    Our water: {(tp_all + fp_all):,d} px ({(tp_all + fp_all) * ha_factor:.1f} ha)")
        print(f"    JRC water: {(tp_all + fn_all):,d} px ({(tp_all + fn_all) * ha_factor:.1f} ha)")

        has_ponds = (tp_pond + fp_pond) > 0
        if has_ponds:
            print(f"\n  ── B. Aquaculture Ponds (S4+S5 only) vs JRC ──")
            _print_confusion_matrix(tp_pond, fp_pond, fn_pond, tn_pond,
                label_pos="Pond", label_neg="Non-Pond",
                title="Aquaculture vs JRC")
            print(f"    OA={acc_pond:.2%}  P={prec_pond:.2%}  R={rec_pond:.2%}  F1={f1_pond:.2%}")
            print(f"    Kappa={kappa_pond:.4f}  IoU={iou_pond:.4f}")
        else:
            print(f"\n  ── B. Aquaculture Ponds (S4+S5): NONE DETECTED ──")
            print(f"    No S4/S5 pixels in this epoch (pre-conversion baseline expected)")

        print(f"{'─'*60}")

        result = {
            "jrc_available": True,
            "scale_m": scale,
            # All water (S0+S4+S5)
            "all_water_tp": tp_all,
            "all_water_fp": fp_all,
            "all_water_fn": fn_all,
            "all_water_tn": tn_all,
            "all_water_oa": round(acc_all, 4),
            "all_water_precision": round(prec_all, 4),
            "all_water_recall": round(rec_all, 4),
            "all_water_f1": round(f1_all, 4),
            "all_water_kappa": round(kappa_all, 4),
            "all_water_iou": round(iou_all, 4),
            # Aquaculture ponds only (S4+S5) — legacy keys
            "true_positive": tp_pond,
            "false_positive": fp_pond,
            "false_negative": fn_pond,
            "true_negative": tn_pond,
            "overall_accuracy": round(acc_pond, 4),
            "precision": round(prec_pond, 4),
            "recall": round(rec_pond, 4),
            "f1_score": round(f1_pond, 4),
            "kappa": round(kappa_pond, 4),
            "iou": round(iou_pond, 4),
            "ponds_detected": has_ponds,
        }

        accuracy_log.info(
            f"JRC All-Water: OA={acc_all:.2%}, F1={f1_all:.2%}, "
            f"Kappa={kappa_all:.4f}, IoU={iou_all:.4f}"
        )
        return result

    except Exception as e:
        accuracy_log.error(f"JRC comparison error: {e}")
        return {"jrc_available": False, "error": str(e)}


def generate_confusion_matrix(stage_image, reference_points, aoi):
    """
    Generate confusion matrix from reference points (manual validation).
    reference_points: ee.FeatureCollection with 'class' property (1-5).

    FUTURE: Can accept ML model predictions for comparison.
    """
    if reference_points is None:
        print("[M11] No reference points provided, skipping confusion matrix")
        return {"available": False}

    try:
        # Sample our classification at reference points
        sampled = stage_image.select("stage").sampleRegions(
            collection=reference_points,
            properties=["class"],
            scale=config.TARGET_SCALE
        )

        # Confusion matrix
        matrix = sampled.errorMatrix("class", "stage")
        accuracy = matrix.accuracy().getInfo()
        kappa = matrix.kappa().getInfo()
        matrix_array = matrix.getInfo()

        result = {
            "available": True,
            "overall_accuracy": round(accuracy, 4),
            "kappa": round(kappa, 4),
            "matrix": matrix_array,
        }
        print(f"[M11] Confusion Matrix: OA={accuracy:.2%}, Kappa={kappa:.4f}")
        return result

    except Exception as e:
        print(f"[M11] Confusion matrix error: {e}")
        return {"available": False, "error": str(e)}


def run_validation(stage_image, data, aoi):
    """
    Run full accuracy validation suite.
    Returns dict with all metrics.
    """
    print("\n" + "=" * 60)
    print("[M11] ACCURACY VALIDATION")
    print("=" * 60)

    results = {
        "gmw": compare_with_gmw(
            stage_image,
            data.get("mangrove_baseline"),
            aoi
        ),
        "jrc": compare_with_jrc(
            stage_image,
            data.get("jrc_water"),
            aoi
        ),
        "confusion_matrix": {"available": False, "note": "Requires manual reference points"},
    }

    # Save results
    path = os.path.join(config.STATS_DIR, "accuracy_report.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[M11] Accuracy report saved to {path}")

    # Also copy to web data
    web_path = os.path.join(config.WEB_DATA_DIR, "accuracy.json")
    with open(web_path, "w") as f:
        json.dump(results, f, indent=2)

    return results
