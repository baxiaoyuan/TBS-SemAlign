from __future__ import annotations

import json
from pathlib import Path

from tbsv6.data.datasets import ROIBagDataset


def _row(record_id: str, group_id: str, diagnosis: str) -> dict[str, object]:
    return {
        "record_id": record_id,
        "group_id": group_id,
        "diagnosis": diagnosis,
        "dataset": "synthetic",
        "split": "train",
        "crop_path": "/does/not/need/to/exist-for-construction.png",
    }


def test_roi_bag_can_exclude_source_groups_with_conflicting_labels(tmp_path: Path) -> None:
    manifest = tmp_path / "roi.jsonl"
    rows = [
        _row("keep", "group-keep", "NILM"),
        _row("conflict-a", "group-conflict", "LSIL"),
        _row("conflict-b", "group-conflict", "HSIL"),
    ]
    manifest.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )

    unfiltered = ROIBagDataset(manifest, "train", roi_count=1)
    filtered = ROIBagDataset(
        manifest,
        "train",
        roi_count=1,
        exclude_conflict_groups=True,
    )

    assert len(unfiltered) == 3
    assert len(filtered) == 1
    assert filtered.groups[0][0] == "keep"
