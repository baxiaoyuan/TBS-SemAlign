import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("torch")

from tbsv6.models.roi_selection import ROICandidate, select_distinct_rois


def _candidate(
    name: str,
    box: tuple[float, float, float, float],
    score: float = 1.0,
    embedding: tuple[float, float] = (1.0, 0.0),
):
    return ROICandidate(
        roi_id=name,
        source_image_id="field-1",
        box_xyxy=box,
        score=score,
        diagnosis="LSIL",
        clinical_quality=1.0,
        confounder_probability=0.0,
        embedding=np.asarray(embedding, dtype=np.float32),
    )


def test_coordinate_duplicates_are_removed() -> None:
    candidates = [
        _candidate("R1", (20, 20, 100, 100), 0.99),
        _candidate("R2", (22, 22, 102, 102), 0.98),
        _candidate("R3", (250, 250, 330, 330), 0.80, (0.0, 1.0)),
    ]
    selected = select_distinct_rois(
        candidates,
        count=2,
        image_size=(512, 512),
        min_center_distance_fraction=0.08,
    )
    assert [item.roi_id for item in selected] == ["R1", "R3"]
