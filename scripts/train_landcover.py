"""Train or cross-validate an experimental supervised RGB classifier.

The archive's official validation and test rows have no masks. The default
mode uses fixed image-level splits from labeled train rows; cross-validation
uses scene-level folds and reports internal estimates, not official test scores.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split


CLASS_NAMES = (
    "water",
    "sparse_vegetation",
    "dense_vegetation",
    "built_up",
    "bare_soil",
)
SOURCE_TO_CLASS = {
    "water": "water",
    "agriculture_land": "sparse_vegetation",
    "rangeland": "sparse_vegetation",
    "forest_land": "dense_vegetation",
    "urban_land": "built_up",
    "barren_land": "bare_soil",
}
IMAGE_SIZE = (64, 64)
IGNORE = -1


def _read_manifest(archive: Path) -> Tuple[List[dict], Dict[Tuple[int, int, int], str]]:
    with (archive / "metadata.csv").open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    with (archive / "class_dict.csv").open(newline="", encoding="utf-8-sig") as file:
        palette_rows = list(csv.DictReader(file))
    palette = {
        tuple(int(row[channel]) for channel in ("r", "g", "b")): row["name"]
        for row in palette_rows
    }

    train_rows = [row for row in rows if row.get("split") == "train"]
    if not train_rows:
        raise ValueError("archive metadata has no train rows")
    missing = [
        row["image_id"] for row in train_rows
        if not row.get("mask_path")
        or not (archive / row["sat_image_path"]).is_file()
        or not (archive / row["mask_path"]).is_file()
    ]
    if missing:
        raise ValueError(f"training images or masks are missing: {missing[:10]}")
    return train_rows, palette


def _mask_labels(mask: np.ndarray, palette: Dict[Tuple[int, int, int], str]) -> np.ndarray:
    labels = np.full(mask.shape[:2], IGNORE, dtype=np.int8)
    for rgb, source_name in palette.items():
        target_name = SOURCE_TO_CLASS.get(source_name)
        if target_name is None:
            continue
        class_id = CLASS_NAMES.index(target_name)
        labels[np.all(mask == rgb, axis=2)] = class_id
    return labels


def _features(rgb: np.ndarray) -> np.ndarray:
    values = rgb.astype(np.float32) / 255.0
    red, green, blue = values[..., 0], values[..., 1], values[..., 2]
    exg = 2.0 * green - red - blue
    vari = (green - red) / (green + red - blue + 1e-6)
    blue_red = (blue - red) / (blue + red + 1e-6)
    brightness = values.max(axis=2)
    saturation = (values.max(axis=2) - values.min(axis=2)) / (brightness + 1e-6)
    return np.stack(
        (red, green, blue, exg, vari, blue_red, brightness, saturation),
        axis=-1,
    ).astype(np.float32)


def _load_scenes(rows: List[dict], archive: Path,
                 palette: Dict[Tuple[int, int, int], str]) -> Tuple[List[dict], Counter]:
    scenes = []
    mapped_source_counts = Counter()
    for row in rows:
        with Image.open(archive / row["sat_image_path"]) as image:
            rgb = np.asarray(image.convert("RGB").resize(
                IMAGE_SIZE, Image.Resampling.BILINEAR))
        with Image.open(archive / row["mask_path"]) as mask:
            raw_mask = np.asarray(mask.convert("RGB").resize(
                IMAGE_SIZE, Image.Resampling.NEAREST))
        labels = _mask_labels(raw_mask, palette)
        valid = labels != IGNORE
        if not valid.any():
            raise ValueError(f"no mapped labels in mask for image {row['image_id']}")
        values, counts = np.unique(raw_mask.reshape(-1, 3), axis=0, return_counts=True)
        for color, count in zip(values, counts):
            source_name = palette.get(tuple(int(channel) for channel in color))
            if source_name in SOURCE_TO_CLASS:
                mapped_source_counts[source_name] += int(count)
        histogram = np.bincount(labels[valid], minlength=len(CLASS_NAMES))
        dominant = CLASS_NAMES[int(np.argmax(histogram))]
        scenes.append({
            "image_id": str(row["image_id"]),
            "features": _features(rgb).reshape(-1, 8),
            "labels": labels.reshape(-1),
            "dominant": dominant,
        })
    return scenes, mapped_source_counts


def _sample_training(scenes: List[dict], per_class: int,
                     rng: np.random.RandomState) -> Tuple[np.ndarray, np.ndarray]:
    all_x, all_y = [], []
    for scene in scenes:
        labels = scene["labels"]
        for class_id in range(len(CLASS_NAMES)):
            positions = np.flatnonzero(labels == class_id)
            if positions.size > per_class:
                positions = rng.choice(positions, size=per_class, replace=False)
            if positions.size:
                all_x.append(scene["features"][positions])
                all_y.append(np.full(positions.size, class_id, dtype=np.int8))
    if not all_x:
        raise ValueError("no training pixels found after applying the class mapping")
    return np.concatenate(all_x), np.concatenate(all_y)


def _evaluation_data(scenes: List[dict]) -> Tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for scene in scenes:
        valid = scene["labels"] != IGNORE
        xs.append(scene["features"][valid])
        ys.append(scene["labels"][valid])
    return np.concatenate(xs), np.concatenate(ys)


def _score(model, x: np.ndarray, y: np.ndarray) -> dict:
    started = time.perf_counter()
    prediction = model.predict(x)
    prediction_ms = (time.perf_counter() - started) * 1000
    return {
        "accuracy": float(accuracy_score(y, prediction)),
        "macro_f1": float(f1_score(y, prediction, labels=range(len(CLASS_NAMES)),
                                   average="macro", zero_division=0)),
        "per_class_f1": {
            name: float(value) for name, value in zip(
                CLASS_NAMES,
                f1_score(y, prediction, labels=range(len(CLASS_NAMES)),
                         average=None, zero_division=0),
            )
        },
        "support": {
            name: int(count) for name, count in zip(
                CLASS_NAMES, np.bincount(y, minlength=len(CLASS_NAMES)))
        },
        "confusion_matrix": confusion_matrix(
            y, prediction, labels=range(len(CLASS_NAMES))).tolist(),
        "prediction_ms_for_evaluation_set": round(prediction_ms, 2),
    }


def _split_scenes(scenes: List[dict], seed: int) -> Tuple[List[dict], List[dict], List[dict]]:
    ids = np.arange(len(scenes))
    strata = [scene["dominant"] for scene in scenes]
    train_val_ids, test_ids = train_test_split(
        ids, test_size=0.10, random_state=seed, stratify=strata)
    train_val_strata = [strata[i] for i in train_val_ids]
    train_ids, val_ids = train_test_split(
        train_val_ids, test_size=(1 / 9), random_state=seed,
        stratify=train_val_strata)
    return (
        [scenes[i] for i in train_ids],
        [scenes[i] for i in val_ids],
        [scenes[i] for i in test_ids],
    )


def _scene_folds(scenes: List[dict], seed: int, folds: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    if folds < 2:
        raise ValueError("cross-validation requires at least two folds")
    strata = [scene["dominant"] for scene in scenes]
    if min(Counter(strata).values()) < folds:
        raise ValueError("each dominant class needs at least one scene per fold")
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(scenes)), strata))


def _class_weights(labels: np.ndarray) -> np.ndarray:
    counts = np.bincount(labels, minlength=len(CLASS_NAMES))
    if np.any(counts == 0):
        raise ValueError("every mapped class must appear in each training fold")
    weights = labels.size / (len(CLASS_NAMES) * counts)
    return weights[labels]


def train_cross_validated(
    archive: Path,
    output: Path,
    seed: int = 42,
    folds: int = 5,
    samples_per_class_per_scene: int = 256,
) -> dict:
    rows, palette = _read_manifest(archive)
    scenes, source_counts = _load_scenes(rows, archive, palette)
    scene_folds = _scene_folds(scenes, seed, folds)
    candidate_names = ("hist_gradient_boosting", "hist_gradient_boosting_balanced")
    fold_results = {name: [] for name in candidate_names}
    fold_manifest = []

    for fold_number, (train_ids, validation_ids) in enumerate(scene_folds, start=1):
        train_scenes = [scenes[index] for index in train_ids]
        validation_scenes = [scenes[index] for index in validation_ids]
        rng = np.random.RandomState(seed + fold_number)
        train_x, train_y = _sample_training(
            train_scenes, samples_per_class_per_scene, rng)
        validation_x, validation_y = _evaluation_data(validation_scenes)

        for name in candidate_names:
            model = HistGradientBoostingClassifier(
                max_iter=100, max_leaf_nodes=31, learning_rate=0.1,
                l2_regularization=1.0, random_state=seed,
            )
            sample_weight = _class_weights(train_y) if name.endswith("_balanced") else None
            model.fit(train_x, train_y, sample_weight=sample_weight)
            fold_results[name].append(_score(model, validation_x, validation_y))

        fold_manifest.append({
            "fold": fold_number,
            "train_scene_count": len(train_scenes),
            "validation_scene_count": len(validation_scenes),
            "validation_scene_ids": [
                scene["image_id"] for scene in validation_scenes
            ],
        })

    candidate_summary = {}
    for name, results in fold_results.items():
        candidate_summary[name] = {
            "fold_results": results,
            "mean_accuracy": float(np.mean([item["accuracy"] for item in results])),
            "std_accuracy": float(np.std([item["accuracy"] for item in results], ddof=1)),
            "mean_macro_f1": float(np.mean([item["macro_f1"] for item in results])),
            "std_macro_f1": float(np.std([item["macro_f1"] for item in results], ddof=1)),
            "mean_per_class_f1": {
                class_name: float(np.mean([
                    item["per_class_f1"][class_name] for item in results
                ]))
                for class_name in CLASS_NAMES
            },
        }

    selected_name = max(
        candidate_summary,
        key=lambda name: candidate_summary[name]["mean_macro_f1"],
    )
    train_x, train_y = _sample_training(
        scenes, samples_per_class_per_scene, np.random.RandomState(seed))
    selected = HistGradientBoostingClassifier(
        max_iter=100, max_leaf_nodes=31, learning_rate=0.1,
        l2_regularization=1.0, random_state=seed,
    )
    sample_weight = _class_weights(train_y) if selected_name.endswith("_balanced") else None
    selected.fit(train_x, train_y, sample_weight=sample_weight)

    output.mkdir(parents=True, exist_ok=True)
    model_path = output / "terralens_landcover_cv_experimental.joblib"
    joblib.dump({
        "model": selected,
        "class_names": CLASS_NAMES,
        "feature_names": ["red", "green", "blue", "exg", "vari",
                          "blue_red", "brightness", "saturation"],
        "class_mapping": SOURCE_TO_CLASS,
        "image_size": IMAGE_SIZE,
        "seed": seed,
        "model_type": selected_name,
        "trained_on_scene_count": len(scenes),
    }, model_path, compress=3)

    report = {
        "status": "cross_validated_experimental_not_integrated",
        "selected_model": selected_name,
        "classes": list(CLASS_NAMES),
        "source_class_mapping": SOURCE_TO_CLASS,
        "ignored_source_class": "unknown",
        "seed": seed,
        "dataset": {
            "labeled_training_scenes": len(scenes),
            "official_validation_scenes_without_masks": 171,
            "official_test_scenes_without_masks": 172,
            "mapped_training_mask_pixel_counts_at_sampling_resolution":
                dict(source_counts),
            "samples_per_class_per_training_scene_cap": samples_per_class_per_scene,
        },
        "cross_validation": {
            "folds": folds,
            "scene_level_splits": True,
            "folds_manifest": fold_manifest,
            "candidates": candidate_summary,
        },
        "artifact": model_path.name,
        "caveats": [
            "Cross-validation folds are internal estimates from the labeled train scenes, not scores on the archive's unlabeled official validation or test splits.",
            "The selected model was refit on all labeled train scenes; no independent labeled test set is available for this refitted artifact.",
            "Agriculture and rangeland are combined into sparse vegetation; cloud/snow and shadow classes are not learned.",
            "The classifier is RGB-only and has not been validated across other sensors or regions.",
            "This experimental artifact is not connected to the production analysis pipeline.",
        ],
    }
    (output / "evaluation.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    return report


def train(archive: Path, output: Path, seed: int = 42,
          samples_per_class_per_scene: int = 256) -> dict:
    rows, palette = _read_manifest(archive)
    scenes, source_counts = _load_scenes(rows, archive, palette)
    train_scenes, val_scenes, test_scenes = _split_scenes(scenes, seed)

    rng = np.random.RandomState(seed)
    train_x, train_y = _sample_training(
        train_scenes, samples_per_class_per_scene, rng)
    val_x, val_y = _evaluation_data(val_scenes)
    test_x, test_y = _evaluation_data(test_scenes)

    candidates = {
        "random_forest": RandomForestClassifier(
            n_estimators=80, max_depth=18, min_samples_leaf=2,
            max_features="sqrt", n_jobs=-1, random_state=seed,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=100, max_leaf_nodes=31, learning_rate=0.1,
            l2_regularization=1.0, random_state=seed,
        ),
    }
    results = {}
    trained = {}
    for name, model in candidates.items():
        started = time.perf_counter()
        model.fit(train_x, train_y)
        fit_seconds = time.perf_counter() - started
        trained[name] = model
        results[name] = {
            "fit_seconds": round(fit_seconds, 2),
            "validation": _score(model, val_x, val_y),
        }

    selected_name = max(
        results,
        key=lambda name: (results[name]["validation"]["macro_f1"],
                          -results[name]["validation"]["prediction_ms_for_evaluation_set"]),
    )
    selected = trained[selected_name]
    test_scores = _score(selected, test_x, test_y)

    output.mkdir(parents=True, exist_ok=True)
    model_path = output / "terralens_landcover_experimental.joblib"
    joblib.dump({
        "model": selected,
        "class_names": CLASS_NAMES,
        "feature_names": ["red", "green", "blue", "exg", "vari",
                          "blue_red", "brightness", "saturation"],
        "class_mapping": SOURCE_TO_CLASS,
        "image_size": IMAGE_SIZE,
        "seed": seed,
        "model_type": selected_name,
    }, model_path, compress=3)

    report = {
        "status": "experimental_not_integrated",
        "selected_model": selected_name,
        "classes": list(CLASS_NAMES),
        "source_class_mapping": SOURCE_TO_CLASS,
        "ignored_source_class": "unknown",
        "input_features": ["RGB", "ExG", "VARI", "blue-red index",
                           "brightness", "saturation"],
        "image_sampling_size": list(IMAGE_SIZE),
        "seed": seed,
        "dataset": {
            "labeled_training_scenes": len(scenes),
            "official_validation_scenes_without_masks": 171,
            "official_test_scenes_without_masks": 172,
            "mapped_training_mask_pixel_counts_at_sampling_resolution":
                dict(source_counts),
            "train_pixel_samples": int(train_y.size),
            "validation_pixel_samples": int(val_y.size),
            "test_pixel_samples": int(test_y.size),
            "samples_per_class_per_training_scene_cap": samples_per_class_per_scene,
        },
        "scene_splits": {
            "train": [scene["image_id"] for scene in train_scenes],
            "validation": [scene["image_id"] for scene in val_scenes],
            "test": [scene["image_id"] for scene in test_scenes],
        },
        "validation_candidates": results,
        "final_test": test_scores,
        "artifact": model_path.name,
        "caveats": [
            "Official archive validation and test images are unlabeled; reported validation and test metrics use held-out scenes from the labeled train split.",
            "Agriculture and rangeland are combined into sparse vegetation; cloud/snow and shadow classes are not learned.",
            "The classifier is RGB-only and has not been validated across other sensors or regions.",
            "This experimental artifact is not connected to the production analysis pipeline.",
        ],
    }
    report_path = output / "evaluation.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    default_root = Path(__file__).resolve().parents[1]
    parser.add_argument("--archive", type=Path, default=default_root / "archive")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--samples-per-class-per-scene", type=int, default=256)
    parser.add_argument("--cross-validation", action="store_true")
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()
    output = args.output or default_root / "models" / (
        "experimental_landcover_cv" if args.cross_validation
        else "experimental_landcover"
    )
    if args.cross_validation:
        report = train_cross_validated(
            args.archive, output, args.seed, args.folds,
            args.samples_per_class_per_scene)
    else:
        report = train(args.archive, output, args.seed,
                       args.samples_per_class_per_scene)
    summary = {
        "selected_model": report["selected_model"],
        "artifact": report["artifact"],
        "evaluation": "evaluation.json",
    }
    if args.cross_validation:
        summary["cross_validation_mean_macro_f1"] = {
            name: result["mean_macro_f1"]
            for name, result in report.get("cross_validation", {}).get(
                "candidates", {}).items()
        }
    else:
        summary["validation_macro_f1"] = {
            name: result["validation"]["macro_f1"]
            for name, result in report["validation_candidates"].items()
        }
        summary["final_test"] = report["final_test"]
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
