import csv
from pathlib import Path

import pytest

pytest.importorskip("PIL")
from PIL import Image

from tbsv6.data.indexing import _best_riva_csv, _riva_label, index_riva


def test_riva_ca_maps_to_scc() -> None:
    label, phenotype, confounder = _riva_label(
        {"class_annotated": "CA", "class_bethesda": "CA"}
    )
    assert label == "SCC"
    assert phenotype == "squamous_carcinoma"
    assert confounder is None


def test_riva_processed_consensus_file_has_priority(tmp_path: Path) -> None:
    fields = [
        "image_filename",
        "nucleus_x",
        "nucleus_y",
        "class_annotated",
        "class_bethesda",
        "cluster_idx",
    ]
    for filename in ("curated_clusters.csv", "processed.csv"):
        with (tmp_path / filename).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerow(
                {
                    "image_filename": "SCC_1_1.png",
                    "nucleus_x": "512",
                    "nucleus_y": "512",
                    "class_annotated": "CA",
                    "class_bethesda": "CA",
                    "cluster_idx": "1",
                }
            )
    assert _best_riva_csv(tmp_path).name == "processed.csv"


def test_riva_processed_coordinates_remain_pixels(tmp_path: Path) -> None:
    Image.new("RGB", (1024, 1024), "white").save(tmp_path / "SCC_1_1.png")
    fields = [
        "image_filename",
        "nucleus_x",
        "nucleus_y",
        "class_annotated",
        "class_bethesda",
        "cluster_idx",
    ]
    with (tmp_path / "processed.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow(
            {
                "image_filename": "SCC_1_1.png",
                "nucleus_x": "50",
                "nucleus_y": "75",
                "class_annotated": "CA",
                "class_bethesda": "CA",
                "cluster_idx": "1",
            }
        )
        writer.writerow(
            {
                "image_filename": "SCC_1_1.png",
                "nucleus_x": "900",
                "nucleus_y": "800",
                "class_annotated": "HSIL",
                "class_bethesda": "HSIL",
                "cluster_idx": "2",
            }
        )
    records = index_riva(tmp_path)
    assert len(records) == 1
    assert records[0].provenance["coordinate_mode"] == "pixel"
    assert records[0].cells[0].point_xy == (50.0, 75.0)
    assert records[0].cells[0].label == "SCC"
