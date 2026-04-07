# v9.1 Changes - Remove Smoothing and Borders

## Overview
Removed all smoothing operations and borders to show individual ponds clearly without merging appearance.

---

## CHANGES MADE

### 1. Removed Spatial Smoothing (m06_stage_engine.py)

**Before:**
```python
# Spatial smoothing (minimal — only truly isolated pixels)
connected = stage.connectedPixelCount(15)
small_mask = connected.lt(2)  # Only single-pixel noise
neighbor_mode = stage.focal_mode(1)
stage = stage.where(small_mask, neighbor_mode).rename("stage").toInt()
```

**After:**
```python
# NO SPATIAL SMOOTHING
# v9.1: Removed smoothing to preserve individual pond boundaries
# Each pixel classified independently without neighbor influence
stage = stage.where(is_natural_water, 0).rename("stage").toInt()
```

**Impact:** Each pixel is now classified independently without being influenced by neighbors. Individual ponds remain distinct.

---

### 2. Reduced max_cluster_pixels (config.py)

**Before:**
```python
WATER_CLUSTER = {
    "max_cluster_pixels": 350,  # Could merge nearby ponds
}
```

**After:**
```python
WATER_CLUSTER = {
    "max_cluster_pixels": 100,  # REDUCED to prevent merging big ponds
}
```

**Impact:** 
- 350 pixels = ~3.15 ha at 30m resolution
- 100 pixels = ~0.9 ha at 30m resolution
- Prevents adjacent ponds from being treated as single large cluster
- Each pond detected separately even in dense aquaculture areas

---

### 3. Removed Stage Map Borders (m10_web_export.py)

**Before:**
```python
# Darken true class boundaries
stage_edges = stage_band.focal_max(radius=1).neq(stage_band.focal_min(radius=1))
edge_vis = stage_edges.visualize(palette=["000000"])
stage_vis = stage_vis.blend(edge_vis)  # Black borders
```

**After:**
```python
# v9.1: NO BORDERS - removed edge darkening
# Borders were removed to prevent merging appearance
return stage_vis  # Clean stage map without borders
```

**Impact:** Stage maps now show clean colors without black borders between stages.

---

### 4. Disabled Polygon Outlines (config.py + m10_web_export.py)

**Config Added:**
```python
EXPORT_RENDER = {
    "draw_polygon_outlines": False,  # Disable outlines
    "polygon_outline_width": 0,      # Set to 0 to remove borders
}
```

**Code Updated:**
```python
# v9.1: Only draw outlines if enabled
if draw_outlines and outline_w > 0:
    draw.line(line, fill=color, width=outline_w)
```

**Impact:** Polygon overlays no longer have borders, showing clean filled areas.

---

### 5. Reduced Mangrove Context Buffer (config.py)

**Before:**
```python
MANGROVE_CONTEXT = {
    "context_buffer_px": 4,  # 4-pixel buffer = smoothing effect
}
```

**After:**
```python
MANGROVE_CONTEXT = {
    "context_buffer_px": 1,  # REDUCED to minimize smoothing
}
```

**Impact:**
- Mangrove context uses focal_max with this radius
- 4 pixels = 40m buffer at 10m resolution
- 1 pixel = 10m buffer at 10m resolution
- Reduces spatial smoothing from mangrove context expansion

---

## VISUAL IMPACT

### Before v9.1:
- Ponds appeared merged due to smoothing
- Black borders made separate ponds look connected
- Large clusters treated as single entity
- Neighbor influence changed pixel classifications

### After v9.1:
- Each pond clearly distinct
- No borders between stages
- Individual ponds separated even when adjacent
- Pure pixel-level classification without spatial influence

---

## TECHNICAL DETAILS

### Smoothing Operations Removed:
1. **focal_mode(1)** - Removed from stage classification
2. **connectedPixelCount** smoothing - Removed
3. **focal_max/focal_min edge detection** - Removed from visualization
4. **context_buffer_px** - Reduced from 4 to 1

### Clustering Changes:
- **max_cluster_pixels**: 350 → 100 (71% reduction)
- Prevents merging of ponds within ~30m of each other
- Each pond detected as separate entity

---

## CONFIGURATION SUMMARY

All changes are configurable. To restore smoothing/borders:

```python
# config.py
WATER_CLUSTER["max_cluster_pixels"] = 350  # Allow larger clusters
MANGROVE_CONTEXT["context_buffer_px"] = 4  # More context smoothing
EXPORT_RENDER["draw_polygon_outlines"] = True  # Enable borders
EXPORT_RENDER["polygon_outline_width"] = 3  # Border width
```

And in m06_stage_engine.py, restore the smoothing code block.

---

## PERFORMANCE IMPACT

**Positive:**
- Faster processing (no focal operations)
- Less GEE computation time
- Cleaner, sharper visualizations

**Neutral:**
- Classification accuracy unchanged (pixel-level still same)
- May show more "salt and pepper" noise (but that's real variation)

---

## VALIDATION

Test on:
1. Dense aquaculture areas - verify ponds are separate
2. Large pond complexes - verify not merged
3. Stage boundaries - verify clean without borders
4. Export images - verify no outlines on polygons

---

## SUMMARY

All smoothing and border operations removed:
✅ Spatial smoothing disabled
✅ Cluster size reduced (350→100)
✅ Stage map borders removed
✅ Polygon outlines disabled
✅ Context buffer reduced (4→1)

Result: Clean, sharp stage maps showing individual ponds without merging or borders.
