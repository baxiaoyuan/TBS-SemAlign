from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

from tbsv6.constants import DIAGNOSES
from tbsv6.io import atomic_write_jsonl, read_jsonl


@dataclass(slots=True)
class CellAnnotation:
    annotation_id: str
    label: str
    point_xy: tuple[float, float] | None = None
    box_xyxy: tuple[float, float, float, float] | None = None
    nucleus_mask_path: str | None = None
    cell_mask_path: str | None = None
    reader_count: int = 1
    agreement: float | None = None
    phenotype: str | None = None
    evidence: dict[str, int | None] = field(default_factory=dict)
    confounders: dict[str, int | None] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "CellAnnotation":
        item = dict(value)
        if item.get("point_xy") is not None:
            item["point_xy"] = tuple(float(v) for v in item["point_xy"])
        if item.get("box_xyxy") is not None:
            item["box_xyxy"] = tuple(float(v) for v in item["box_xyxy"])
        return cls(**item)


@dataclass(slots=True)
class CytologyRecord:
    record_id: str
    dataset: str
    image_path: str
    diagnosis: str | None
    source_case_id: str
    group_id: str
    annotation_level: str
    patient_id: str | None = None
    slide_id: str | None = None
    specimen_id: str | None = None
    parent_image_id: str | None = None
    z_stack_paths: list[str] = field(default_factory=list)
    cells: list[CellAnnotation] = field(default_factory=list)
    phenotype_label: str | None = None
    confounder_label: str | None = None
    quality_label: str | None = None
    quality_metrics: dict[str, float | int | bool] = field(default_factory=dict)
    quality_eligible: bool | None = None
    split: str = "unassigned"
    training_roles: list[str] = field(default_factory=list)
    provenance: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.diagnosis is not None and self.diagnosis not in DIAGNOSES:
            raise ValueError(f"Unsupported diagnosis {self.diagnosis!r} in {self.record_id}")
        if not self.record_id or not self.dataset or not self.image_path:
            raise ValueError("record_id, dataset, and image_path are required")
        if not self.group_id:
            raise ValueError(f"group_id is required for leakage-safe splitting: {self.record_id}")
        if self.annotation_level not in {
            "field",
            "point",
            "box",
            "mask",
            "cell_crop",
            "multifocus_cell",
            "phenotype_crop",
        }:
            raise ValueError(f"Unsupported annotation level: {self.annotation_level}")
        for cell in self.cells:
            if cell.point_xy is None and cell.box_xyxy is None and cell.nucleus_mask_path is None:
                raise ValueError(f"Cell {cell.annotation_id} has no spatial annotation")

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        return value

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "CytologyRecord":
        item = dict(value)
        item["cells"] = [CellAnnotation.from_dict(v) for v in item.get("cells", [])]
        record = cls(**item)
        record.validate()
        return record


def load_records(path: str | Path) -> list[CytologyRecord]:
    return [CytologyRecord.from_dict(row) for row in read_jsonl(path)]


def save_records(path: str | Path, records: Iterable[CytologyRecord]) -> int:
    rows = []
    seen: set[str] = set()
    for record in records:
        record.validate()
        if record.record_id in seen:
            raise ValueError(f"Duplicate record_id: {record.record_id}")
        seen.add(record.record_id)
        rows.append(record.to_dict())
    return atomic_write_jsonl(path, rows)
