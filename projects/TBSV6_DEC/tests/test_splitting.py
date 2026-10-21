from collections import Counter, defaultdict

from tbsv6.constants import DIAGNOSES
from tbsv6.data.schema import CellAnnotation, CytologyRecord
from tbsv6.data.splitting import reserve_review_pool, stratified_group_split


def _records(per_class: int = 90) -> list[CytologyRecord]:
    output = []
    for label in DIAGNOSES:
        for index in range(per_class):
            output.append(
                CytologyRecord(
                    record_id=f"{label}:{index}",
                    dataset="synthetic",
                    image_path=f"/synthetic/{label}/{index}.png",
                    diagnosis=label,
                    source_case_id=f"{label}:{index}",
                    group_id=f"group:{label}:{index}",
                    annotation_level="field",
                    quality_eligible=True,
                )
            )
    return output


def test_review_quota_and_group_isolation() -> None:
    reserved, quota = reserve_review_pool(
        _records(),
        per_class=10,
        seed=17,
        buffer_multiplier=3,
        minimum_model_groups_per_class=24,
    )
    assert quota == {label: 30 for label in DIAGNOSES}
    split = stratified_group_split(
        reserved,
        train_fraction=0.70,
        val_fraction=0.15,
        seed=17,
        minimum_per_class_per_split=8,
    )
    group_splits: dict[str, set[str]] = defaultdict(set)
    for record in split:
        group_splits[record.group_id].add(record.split)
    assert all(len(values) == 1 for values in group_splits.values())
    counts = Counter((record.diagnosis, record.split) for record in split)
    for label in DIAGNOSES:
        assert counts[label, "review"] == 30
        assert counts[label, "train"] >= 8
        assert counts[label, "val"] >= 8
        assert counts[label, "test"] >= 8


def test_review_reservation_reports_shortfall() -> None:
    try:
        reserve_review_pool(
            _records(per_class=20),
            per_class=10,
            seed=1,
            minimum_model_groups_per_class=24,
        )
    except RuntimeError as exc:
        assert "model-development groups" in str(exc)
    else:
        raise AssertionError("Expected a review/training quota shortfall")


def test_review_reservation_preserves_direct_localization_groups() -> None:
    records = _records(per_class=40)
    for label in DIAGNOSES:
        for index in range(8):
            records.append(
                CytologyRecord(
                    record_id=f"{label}:point:{index}",
                    dataset="annotated",
                    image_path=f"/annotated/{label}/{index}.png",
                    diagnosis=label,
                    source_case_id=f"{label}:point:{index}",
                    group_id=f"point-group:{label}:{index}",
                    annotation_level="point",
                    cells=[
                        CellAnnotation(
                            annotation_id=f"cell:{index}",
                            label=label,
                            point_xy=(100.0, 100.0),
                        )
                    ],
                    quality_eligible=True,
                )
            )
    reserved, quota = reserve_review_pool(
        records,
        per_class=10,
        seed=17,
        buffer_multiplier=2,
        minimum_model_groups_per_class=8,
        max_reports_per_source_group=1,
        minimum_localization_groups_per_class=3,
    )
    assert quota == {label: 20 for label in DIAGNOSES}
    assert all(
        record.split != "review"
        for record in reserved
        if record.annotation_level == "point"
    )
    split = stratified_group_split(
        reserved,
        train_fraction=0.70,
        val_fraction=0.15,
        seed=17,
        minimum_per_class_per_split=2,
    )
    for label in DIAGNOSES:
        localization_splits = {
            record.split
            for record in split
            if record.diagnosis == label and record.annotation_level == "point"
        }
        assert localization_splits == {"train", "val", "test"}
