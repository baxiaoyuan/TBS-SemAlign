import json
from pathlib import Path

import pytest

from scripts.summarize_generic_semantic_alignment import prediction_identity


def _write_predictions(
    path: Path, checkpoint_sha256: str, rows: list[tuple[str, int]]
) -> None:
    payloads = [
        {
            "group_id": group_id,
            "target": target,
            "checkpoint_sha256": checkpoint_sha256,
        }
        for group_id, target in rows
    ]
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in payloads), encoding="utf-8"
    )


def test_prediction_identity_excludes_entire_conflicting_group(tmp_path: Path) -> None:
    path = tmp_path / "predictions.jsonl"
    _write_predictions(
        path,
        "checkpoint",
        [("stable-a", 0), ("conflict", 1), ("conflict", 2), ("stable-b", 3)],
    )
    identity, conflicts = prediction_identity(path, "checkpoint")
    assert identity == {"stable-a": 0, "stable-b": 3}
    assert conflicts == ["conflict"]


def test_prediction_identity_rejects_checkpoint_mismatch(tmp_path: Path) -> None:
    path = tmp_path / "predictions.jsonl"
    _write_predictions(path, "wrong", [("stable", 0)])
    with pytest.raises(RuntimeError, match="Prediction/checkpoint SHA mismatch"):
        prediction_identity(path, "expected")


def test_prediction_identity_rejects_all_conflicting_groups(tmp_path: Path) -> None:
    path = tmp_path / "predictions.jsonl"
    _write_predictions(path, "checkpoint", [("conflict", 0), ("conflict", 1)])
    with pytest.raises(RuntimeError, match="No unambiguous groups remain"):
        prediction_identity(path, "checkpoint")
