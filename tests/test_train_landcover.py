import numpy as np

from scripts.train_landcover import (
    CLASS_NAMES,
    IGNORE,
    _mask_labels,
    _scene_folds,
    _split_scenes,
)


def test_archive_mask_mapping_combines_and_ignores_classes():
    palette = {
        (0, 0, 255): "water",
        (255, 255, 0): "agriculture_land",
        (255, 0, 255): "rangeland",
        (0, 0, 0): "unknown",
    }
    mask = np.array([[
        [0, 0, 255],
        [255, 255, 0],
        [255, 0, 255],
        [0, 0, 0],
    ]], dtype=np.uint8)

    labels = _mask_labels(mask, palette)

    assert labels.tolist() == [[
        CLASS_NAMES.index("water"),
        CLASS_NAMES.index("sparse_vegetation"),
        CLASS_NAMES.index("sparse_vegetation"),
        IGNORE,
    ]]


def test_scene_splits_are_disjoint_and_reproducible():
    scenes = [
        {"image_id": str(i), "dominant": CLASS_NAMES[i % len(CLASS_NAMES)]}
        for i in range(100)
    ]

    train, validation, test = _split_scenes(scenes, seed=42)
    ids = [{scene["image_id"] for scene in group}
           for group in (train, validation, test)]

    assert len(train) == 80
    assert len(validation) == 10
    assert len(test) == 10
    assert ids[0].isdisjoint(ids[1])
    assert ids[0].isdisjoint(ids[2])
    assert ids[1].isdisjoint(ids[2])
    assert _split_scenes(scenes, seed=42) == (train, validation, test)


def test_cross_validation_folds_are_disjoint_and_cover_every_scene():
    scenes = [
        {"image_id": str(i), "dominant": CLASS_NAMES[i % len(CLASS_NAMES)]}
        for i in range(100)
    ]

    folds = _scene_folds(scenes, seed=42, folds=5)
    validation_ids = []
    for train_indices, validation_indices in folds:
        train_ids = {scenes[index]["image_id"] for index in train_indices}
        fold_validation_ids = {
            scenes[index]["image_id"] for index in validation_indices
        }
        assert train_ids.isdisjoint(fold_validation_ids)
        validation_ids.extend(fold_validation_ids)

    assert len(validation_ids) == len(scenes)
    assert len(set(validation_ids)) == len(scenes)
    repeated_folds = _scene_folds(scenes, seed=42, folds=5)
    assert all(
        np.array_equal(train, repeated_train)
        and np.array_equal(validation, repeated_validation)
        for (train, validation), (repeated_train, repeated_validation)
        in zip(folds, repeated_folds)
    )
