"""TerraLens AI — environmental insights (v2.1).

Three additive, fully offline analyses that sit on top of the existing
land-cover and change pipeline. Every number is measured from pixels; every
interpretation is labelled INFERRED and carries its basis.

* :func:`vegetation_health` — stress zones inside vegetated land + a 4x4 grid
  of "watch cells" (field-level view).
* :func:`change_insights`  — deforestation / vegetation-loss, inundation,
  water recession and urban-expansion candidates from a bi-temporal pair.
* :func:`to_geojson`       — hotspots, event regions and detections as GeoJSON.

Honesty rules: RGB-only scenes use a relative (z-score) vegetation basis, not
calibrated NDVI. Events are *candidates* derived from classified changes, not
ground-truth validated. GeoJSON coordinates are image-space pixels unless the
caller states otherwise.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from . import config
from .landcover import CLASSES, CLASS_LABELS, LandCover

VEG = ("dense_vegetation", "sparse_vegetation")
GRID = 4

# Colours (RGB) for overlays
_ZONE_COL = {"healthy": (34, 197, 94), "moderate": (250, 204, 21), "stressed": (239, 68, 68)}
_EVENT_COL = {"vegetation_loss": (255, 90, 40), "inundation": (40, 200, 255),
              "water_recession": (255, 220, 60), "urban_expansion": (220, 70, 220)}


def _idx(name: str) -> int:
    return CLASSES.index(name)


def _level(fraction: float) -> str:
    if fraction < config.INSIGHT_LEVEL_LOW:
        return "LOW"
    return "MEDIUM" if fraction < config.INSIGHT_LEVEL_HIGH else "HIGH"


def _components(mask: np.ndarray, px_km2: float, top: int = 3) -> List[dict]:
    num, _lab, stats, cent = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    out = []
    for i in range(1, num):
        a = int(stats[i, cv2.CC_STAT_AREA])
        if a < 30:
            continue
        out.append({"bbox": [int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP]),
                             int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT])],
                    "centroid": [round(float(cent[i][0]), 1), round(float(cent[i][1]), 1)],
                    "area_px": a, "area_km2": round(a * px_km2, 4)})
    out.sort(key=lambda d: -d["area_px"])
    return out[:top]


def _tint(rgb: np.ndarray, masks: Dict[Any, np.ndarray], cols: Dict[Any, tuple],
          alpha: float = 0.62) -> np.ndarray:
    out = (rgb.astype(np.float32) * 0.55).astype(np.uint8)
    for k, m in masks.items():
        if m.any():
            layer = np.zeros_like(rgb)
            layer[:] = cols[k]
            blended = cv2.addWeighted(rgb, 1 - alpha, layer, alpha, 0)
            out[m] = blended[m]
    return out


# --------------------------------------------------------------------------- #
# Vegetation health
# --------------------------------------------------------------------------- #
def vegetation_health(scene, fs, lc: LandCover) -> Dict[str, Any]:
    """Stress zones within vegetated pixels (relative, not crop-calibrated)."""
    veg = np.zeros(lc.label_map.shape, bool)
    for n in VEG:
        veg |= lc.label_map == _idx(n)
    px_km2 = scene.px_area_m2() / 1e6
    n_veg = int(veg.sum())
    if n_veg < 80:
        return {"available": False,
                "reason": "Too little vegetation detected (<80 px) to assess health.",
                "tag": "UNAVAILABLE"}

    v = fs.veg_index.astype(np.float32)
    # Pixels the classifier called vegetation but that are not green (e.g. dark water,
    # shadow, bare fields) must not be scored as "stressed crops" -> reported separately.
    floor = config.NDVI_GREEN_FLOOR if fs.nir is not None else config.RGB_GREEN_FLOOR
    green = veg & (v >= floor)
    non_green = veg & ~green
    n_green = int(green.sum())
    if n_green < 80:
        return {"available": False, "tag": "UNAVAILABLE",
                "reason": "Too few green vegetation pixels (<80) to assess health."}
    vals = v[green]
    if fs.nir is not None:  # true NDVI -> absolute thresholds
        stressed = v < config.NDVI_STRESSED
        healthy = v >= config.NDVI_HEALTHY
        basis = (f"Absolute {fs.veg_index_name} thresholds: stressed < {config.NDVI_STRESSED}, "
                 f"healthy ≥ {config.NDVI_HEALTHY}.")
    else:  # RGB proxy -> relative z-score inside green vegetation
        mu, sd = float(vals.mean()), float(vals.std()) + 1e-6
        z = (v - mu) / sd
        stressed, healthy = z < -0.75, z >= 0.25
        basis = (f"Relative basis: {fs.veg_index_name} z-score within green vegetation pixels "
                 f"(stressed z < -0.75, healthy z ≥ 0.25). RGB-only input has no NIR, so "
                 f"this ranks vegetation against itself and is not absolute plant health.")
    calibrated = False  # never validated against crop records
    stressed &= green
    healthy &= green & ~stressed
    moderate = green & ~stressed & ~healthy
    zones = {"healthy": healthy, "moderate": moderate, "stressed": stressed}
    n_veg = n_green

    zone_rows = [{"zone": k, "area_km2": round(float(m.sum()) * px_km2, 4),
                  "share_of_vegetation": round(float(m.sum()) / n_veg, 4)}
                 for k, m in zones.items()]

    H, W = veg.shape
    cells = []
    for gy in range(GRID):
        for gx in range(GRID):
            y0, y1 = gy * H // GRID, (gy + 1) * H // GRID
            x0, x1 = gx * W // GRID, (gx + 1) * W // GRID
            vm = green[y0:y1, x0:x1]
            nv = int(vm.sum())
            if nv < 30:
                continue
            sf = float(stressed[y0:y1, x0:x1].sum()) / nv
            cells.append({"cell": f"{chr(65 + gy)}{gx + 1}", "bbox": [x0, y0, x1 - x0, y1 - y0],
                          "vegetation_km2": round(nv * px_km2, 4),
                          "mean_index": round(float(v[y0:y1, x0:x1][vm].mean()), 3),
                          "stressed_fraction": round(sf, 3)})
    watch = sorted(cells, key=lambda c: -c["stressed_fraction"])[:3]
    return {"available": True, "tag": "INFERRED", "index": fs.veg_index_name,
            "vegetation_km2": round(n_green * px_km2, 4),
            "vegetation_fraction": round(n_green / veg.size, 4),
            "non_green_km2": round(float(non_green.sum()) * px_km2, 4),
            "non_green_share_of_class": round(float(non_green.sum()) / max(1, int(veg.sum())), 4),
            "zones": zone_rows, "watch_cells": watch, "grid": f"{GRID}x{GRID}",
            "basis": basis, "calibrated": calibrated,
            "note": "Stress zones are an index-based screening aid. Validate against "
                    "field or crop records before agronomic decisions. Pixels labelled vegetation "
                    f"that are not green ({round(float(non_green.sum()) / max(1, int(veg.sum())) * 100)}% of "
                    "the vegetation class) are excluded and may be misclassified water, shadow or bare ground.",
            "_masks": zones}


def vegetation_overlay(scene, result: Dict[str, Any]) -> Optional[np.ndarray]:
    if not result.get("available"):
        return None
    return _tint(scene.rgb, result["_masks"], _ZONE_COL, 0.65)


# --------------------------------------------------------------------------- #
# Change insights (needs a T1/T2 pair)
# --------------------------------------------------------------------------- #
def change_insights(cr, scene1, scene2_rgb: np.ndarray) -> Dict[str, Any]:
    l1, l2, cm = cr.lc1.label_map, cr.lc2.label_map, cr.change_mask
    px_km2 = scene1.px_area_m2() / 1e6
    total = float(l1.size)
    veg1 = np.isin(l1, [_idx(n) for n in VEG])
    veg2 = np.isin(l2, [_idx(n) for n in VEG])
    w1, w2 = l1 == _idx("water"), l2 == _idx("water")
    built1, built2 = l1 == _idx("built_up"), l2 == _idx("built_up")
    artefact2 = np.isin(l2, [_idx("cloud_snow"), _idx("shadow")])
    artefact1 = np.isin(l1, [_idx("cloud_snow"), _idx("shadow")])
    ok = ~artefact1 & ~artefact2  # clouds/shadows are not land change

    defs = [
        ("vegetation_loss", "Vegetation loss (possible deforestation / clearing)",
         cm & veg1 & ~veg2 & ~w2 & ok,
         "was vegetation in T1 and is bare ground or built-up in T2"),
        ("inundation", "Inundation candidates (possible flooding / new water)",
         cm & ~w1 & w2 & ok, "was land in T1 and is water in T2"),
        ("water_recession", "Water recession (possible drying / drawdown)",
         cm & w1 & ~w2 & ok, "was water in T1 and is land in T2"),
        ("urban_expansion", "Built-up expansion (possible construction)",
         cm & ~built1 & built2 & ok, "was not built-up in T1 and is built-up in T2"),
    ]
    events, masks = [], {}
    for kind, title, m, phrase in defs:
        n = int(m.sum())
        frac = n / total
        masks[kind] = m
        if n * px_km2 < 1e-4 or n < 40:
            continue
        km2 = round(n * px_km2, 4)
        base = float(veg1.sum()) if kind == "vegetation_loss" else (
            float(w1.sum()) if kind == "water_recession" else total)
        extra = ""
        if kind in ("vegetation_loss", "water_recession") and base > 0:
            extra = f" ({n / base * 100:.1f}% of the T1 {'vegetation' if kind == 'vegetation_loss' else 'water'})"
        events.append({
            "id": kind, "title": title, "area_km2": km2,
            "scene_fraction": round(frac, 4), "level": _level(frac),
            "hotspots": _components(m, px_km2),
            "message": f"{km2:g} km² ({frac * 100:.2f}% of the scene){extra} {phrase}.",
            "basis": "Classified change: CVA change mask ∩ land-cover transition "
                     "(clouds and shadows excluded).",
            "tag": "INFERRED"})
    events.sort(key=lambda e: -e["area_km2"])
    summary = (f"{len(events)} change event type(s) flagged; changed area "
               f"{cr.changed_fraction * 100:.2f}% (severity {getattr(cr, 'severity', 'n/a')})."
               if events else "No land-cover change events above the reporting thresholds.")
    return {"available": True, "events": events, "summary": summary,
            "veg_t1_km2": round(float(veg1.sum()) * px_km2, 4),
            "veg_t2_km2": round(float(veg2.sum()) * px_km2, 4),
            "note": "Events are candidates derived from classified change, "
                    "not ground-truth validated. Review the overlay before acting.",
            "_masks": {k: v for k, v in masks.items() if k in {e["id"] for e in events}},
            "_t2": scene2_rgb}


def change_event_overlay(result: Dict[str, Any]) -> Optional[np.ndarray]:
    if not result.get("available") or not result["_masks"]:
        return None
    return _tint(result["_t2"], result["_masks"], _EVENT_COL, 0.7)


def public(result: Dict[str, Any]) -> Dict[str, Any]:
    """Strip private numpy fields so a result is JSON-safe."""
    return {k: v for k, v in result.items() if not k.startswith("_")}


# --------------------------------------------------------------------------- #
# GeoJSON
# --------------------------------------------------------------------------- #
def _box(b: List[int]) -> List[List[List[float]]]:
    x, y, w, h = b
    return [[[x, y], [x + w, y], [x + w, y + h], [x, y + h], [x, y]]]


def to_geojson(layer: str, hotspots: Optional[list], events: Optional[list],
               dets: Optional[list], scene_meta: Dict[str, Any]) -> Dict[str, Any]:
    feats: List[dict] = []
    if layer in ("hotspots", "all"):
        for i, h in enumerate(hotspots or []):
            feats.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": _box(h["bbox"])},
                          "properties": {"layer": "change_hotspot", "id": f"H{i + 1}",
                                         "area_km2": h["area_km2"], "severity": h["severity"]}})
    if layer in ("events", "all"):
        for e in events or []:
            for j, h in enumerate(e.get("hotspots", [])):
                feats.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": _box(h["bbox"])},
                              "properties": {"layer": "event", "event": e["id"], "id": f"{e['id']}-{j + 1}",
                                             "area_km2": h["area_km2"], "level": e["level"],
                                             "interpretation": "INFERRED"}})
    if layer in ("objects", "all"):
        for d in dets or []:
            feats.append({"type": "Feature",
                          "geometry": {"type": "Point", "coordinates": [d.centroid[0], d.centroid[1]]},
                          "properties": {"layer": "object", "kind": d.kind, "label": d.label,
                                         "area_m2": d.area_m2, "heuristic_score": d.score}})
    return {"type": "FeatureCollection",
            "terralens": {"coordinate_space": "image-space pixels (analysis raster); "
                                              "origin top-left, y down — not geographic",
                          "georeferenced": False, **scene_meta},
            "features": feats}
