"""Smoke tests for the optional archive satellite land-cover dataset."""
import csv
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import app as app_mod


ARCHIVE = Path(__file__).resolve().parents[1] / "archive"
client = TestClient(app_mod.app)

pytestmark = pytest.mark.skipif(
    not (ARCHIVE / "metadata.csv").is_file(),
    reason="optional archive dataset is not present",
)


def _metadata():
    with (ARCHIVE / "metadata.csv").open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def test_archive_manifest_and_label_dictionary():
    rows = _metadata()
    assert {row["split"] for row in rows} == {"train", "valid", "test"}
    assert all(row["sat_image_path"] for row in rows)

    with (ARCHIVE / "class_dict.csv").open(newline="", encoding="utf-8") as file:
        class_names = {row["name"] for row in csv.DictReader(file)}
    assert class_names == {
        "urban_land", "agriculture_land", "rangeland", "forest_land",
        "water", "barren_land", "unknown",
    }

    train_rows = [row for row in rows if row["split"] == "train"]
    held_out_rows = [row for row in rows if row["split"] in ("valid", "test")]
    assert train_rows and all(row["mask_path"] for row in train_rows)
    assert held_out_rows and all(not row["mask_path"] for row in held_out_rows)


def test_archive_scene_browser_paginates_and_filters_splits():
    rows = _metadata()
    first_page = client.get("/api/archive/scenes", params={"limit": 2})
    assert first_page.status_code == 200
    result = first_page.json()
    assert result["total"] == len(rows)
    assert len(result["scenes"]) == 2
    assert client.get(result["scenes"][0]["url"]).status_code == 200

    next_page = client.get(
        "/api/archive/scenes", params={"limit": 2, "offset": 2}
    ).json()
    assert {scene["image_id"] for scene in result["scenes"]}.isdisjoint(
        scene["image_id"] for scene in next_page["scenes"]
    )

    for split in ("train", "valid", "test"):
        response = client.get(
            "/api/archive/scenes", params={"split": split, "limit": 1}
        )
        assert response.status_code == 200
        data = response.json()
        assert data["total"] == sum(row["split"] == split for row in rows)
        assert data["scenes"][0]["split"] == split


@pytest.mark.parametrize(
    ("split", "image_id", "has_mask"),
    [
        ("train", "100694", True),
        ("valid", "105036", False),
        ("test", "353620", False),
    ],
)
def test_archive_images_analyze_through_upload(split, image_id, has_mask):
    rows = [
        row for row in _metadata()
        if row["split"] == split and row["image_id"] == image_id
    ]
    assert len(rows) == 1
    row = rows[0]
    image_path = ARCHIVE / row["sat_image_path"]
    assert image_path.is_file()
    with Image.open(image_path) as image:
        width, height = image.size
        assert image.format == "JPEG"

    if has_mask:
        assert row["mask_path"]
        mask_path = ARCHIVE / row["mask_path"]
        assert mask_path.is_file()
        with Image.open(mask_path) as mask:
            assert mask.format == "PNG"
            assert mask.size == (width, height)
    else:
        assert not row["mask_path"]

    app_mod._RATE.clear()
    response = client.post(
        "/api/analyze",
        files={"image": (image_path.name, image_path.read_bytes(), "image/jpeg")},
        data={"gsd": "10", "k": "5"},
    )
    assert response.status_code == 200, response.text[:300]
    result = response.json()
    assert result["scene"]["width"] == width
    assert result["scene"]["height"] == height
    assert result["images"]["original"].startswith("data:image/jpeg;base64,")
