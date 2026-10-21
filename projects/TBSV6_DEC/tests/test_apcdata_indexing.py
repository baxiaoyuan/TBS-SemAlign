from __future__ import annotations

import csv
from pathlib import Path

import pytest
from PIL import Image

from tbsv6.data.indexing import index_apcdata


def test_apcdata_matches_numeric_csv_to_official_image_name(tmp_path: Path) -> None:
    point_images = tmp_path / "APCData cervical cytology cells" / "APCData_points" / "images"
    point_labels = (
        tmp_path
        / "APCData cervical cytology cells"
        / "APCData_points"
        / "labels"
        / "csv"
    )
    yolo_images = tmp_path / "APCData cervical cytology cells" / "APCData_YOLO" / "images"
    point_images.mkdir(parents=True)
    point_labels.mkdir(parents=True)
    yolo_images.mkdir(parents=True)

    official_name = "0011 SCC C494 19 (6).jpg"
    Image.new("RGB", (2048, 1532), "white").save(point_images / official_name)
    Image.new("RGB", (2048, 1532), "black").save(yolo_images / official_name)
    with (point_labels / "0011.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "image_id",
                "image_filename",
                "image_doi",
                "cell_id",
                "bethesda_system",
                "nucleus_x",
                "nucleus_y",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "image_id": "409",
                "image_filename": "published-name.png",
                "image_doi": "null",
                "cell_id": "11575",
                "bethesda_system": "SCC",
                "nucleus_x": "50",
                "nucleus_y": "80",
            }
        )

    records = index_apcdata(tmp_path)

    assert len(records) == 1
    assert records[0].diagnosis == "SCC"
    assert records[0].image_path == str((point_images / official_name).resolve())
    assert records[0].cells[0].point_xy == (50.0, 80.0)
    assert records[0].group_id == "apcdata:specimen-inferred:494"
    assert records[0].provenance["coordinate_mode"] == "pixel"


def test_apcdata_prefers_published_full_cell_boxes(tmp_path: Path) -> None:
    yolo_root = tmp_path / "APCData cervical cytology cells" / "APCData_YOLO"
    images = yolo_root / "images"
    labels = yolo_root / "labels"
    images.mkdir(parents=True)
    labels.mkdir()
    (yolo_root / "classes.txt").write_text(
        "NILM\nASCUS\nASCH\nLSIL\nHSIL\nSCC\n", encoding="utf-8"
    )
    stem = "0442-Carcinoma-Escamoso-C-345-21--1-_jpg.rf.abcdef1234"
    Image.new("RGB", (2048, 1532), "white").save(images / f"{stem}.jpg")
    (labels / f"{stem}.txt").write_text(
        "0 0.25 0.25 0.10 0.20\n5 0.60 0.50 0.05 0.10\n",
        encoding="utf-8",
    )

    records = index_apcdata(tmp_path)

    assert len(records) == 1
    assert records[0].annotation_level == "box"
    assert records[0].diagnosis == "SCC"
    assert records[0].group_id == "apcdata:specimen-inferred:345"
    assert records[0].cells[1].label == "SCC"
    assert records[0].cells[1].box_xyxy == pytest.approx((1177.6, 689.4, 1280.0, 842.6))
