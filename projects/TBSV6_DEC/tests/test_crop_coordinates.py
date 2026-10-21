import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")
pytest.importorskip("torch")

from tbsv6.data.datasets import square_crop
from tbsv6.inference.materialize import _extract_candidate_crop
from tbsv6.models.roi_selection import ROICandidate


def test_edge_crop_preserves_source_coordinate_frame() -> None:
    image = np.zeros((100, 120, 3), dtype=np.uint8)
    crop, source_box = square_crop(image, center=(5.0, 7.0), side=40)
    assert crop.shape == (40, 40, 3)
    assert source_box == (-15, -13, 25, 27)
    source_point = (5.0, 7.0)
    local_point = (source_point[0] - source_box[0], source_point[1] - source_box[1])
    assert local_point == (20.0, 20.0)


def test_complete_cell_field_preserves_full_source_extent() -> None:
    image = np.zeros((100, 120, 3), dtype=np.uint8)
    candidate = ROICandidate(
        roi_id="C0000",
        source_image_id="case-1",
        box_xyxy=(0.0, 0.0, 120.0, 100.0),
        score=1.0,
        diagnosis="HSIL",
        clinical_quality=1.0,
        confounder_probability=0.0,
    )

    crop, source_box = _extract_candidate_crop(image, candidate, "multifocus_cell")

    assert crop.shape == image.shape
    assert source_box == (0, 0, 120, 100)
    np.testing.assert_array_equal(crop, image)
