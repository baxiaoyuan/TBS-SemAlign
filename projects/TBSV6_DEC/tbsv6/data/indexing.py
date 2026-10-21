from __future__ import annotations

import csv
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from PIL import Image

from tbsv6.constants import DIAGNOSES, normalize_diagnosis
from tbsv6.data.schema import CellAnnotation, CytologyRecord
from tbsv6.io import read_jsonl, stable_id

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
SEVERITY = {"NILM": 0, "LSIL": 1, "HSIL": 2, "SCC": 3}


def image_files(root: Path) -> list[Path]:
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_SUFFIXES
        and not any(part.startswith(".") for part in path.relative_to(root).parts)
    )


def _label_from_text(text: str) -> str | None:
    normalized = re.sub(r"[^A-Za-z]+", " ", text).upper()
    for label in ("SCC", "HSIL", "LSIL", "NILM"):
        if re.search(rf"\b{label}\b", normalized):
            return label
    aliases = (
        ("NEGATIVE FOR INTRAEPITHELIAL", "NILM"),
        ("NEGATIVE", "NILM"),
        ("HIGH SQUAMOUS", "HSIL"),
        ("HIGH GRADE", "HSIL"),
        ("LOW SQUAMOUS", "LSIL"),
        ("LOW GRADE", "LSIL"),
        ("SQUAMOUS CELL CARCINOMA", "SCC"),
    )
    for phrase, label in aliases:
        if phrase in normalized:
            return label
    return None


def _phenotype_from_text(text: str) -> str | None:
    value = text.lower()
    mapping = {
        "superficial": "superficial_intermediate",
        "intermediate": "superficial_intermediate",
        "parabasal": "parabasal_basal",
        "basal": "parabasal_basal",
        "glandular": "glandular",
        "endo": "glandular",
        "metaplast": "metaplastic",
        "repair": "repair",
        "atroph": "atrophic",
        "koilo": "koilocyte",
        "dysker": "low_grade_dysplastic",
        "deep-layer dysplastic": "high_grade_dysplastic",
        "carcinoma in situ": "high_grade_dysplastic",
        "squamous cell carcinoma": "squamous_carcinoma",
        "neutroph": "inflammatory",
        "macroph": "inflammatory",
        "infl": "inflammatory",
    }
    for token, phenotype in mapping.items():
        if token in value:
            return phenotype
    return None


def _image_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as image:
        return image.size


def _find_image(images: dict[str, Path], stem: str) -> Path | None:
    exact = images.get(stem.lower())
    if exact:
        return exact
    compact = re.sub(r"\W+", "", stem).lower()
    for key, path in images.items():
        if re.sub(r"\W+", "", key).lower() == compact:
            return path
    return None


def _coordinate(value: Any, extent: int) -> float:
    number = float(value)
    if 0.0 <= number <= 100.0:
        return number * extent / 100.0
    return number


def _apc_group(stem: str, dataset: str = "apcdata") -> tuple[str, str]:
    numbers = re.findall(r"\d+", stem)
    if len(numbers) >= 2:
        specimen = numbers[1]
        return f"{dataset}:specimen-inferred:{specimen}", "filename_numeric_token"
    return f"{dataset}:image:{stable_id(stem)}", "image_id"


def _apc_image_number(stem: str) -> str | None:
    match = re.match(r"^\s*(\d+)(?:\D|$)", stem)
    if match is None:
        return None
    return str(int(match.group(1)))


def _apc_source_stem(stem: str) -> str:
    """Remove the Roboflow content hash while preserving the source field name."""
    return re.sub(r"_jpg\.rf\.[0-9a-f]+$", "", stem, flags=re.IGNORECASE)


def _apc_yolo_records(root: Path) -> list[CytologyRecord]:
    """Index APCData full-cell boxes from the clean 2048 x 1532 source fields."""
    yolo_roots = [path for path in root.rglob("APCData_YOLO") if path.is_dir()]
    if not yolo_roots:
        return []
    yolo_root = yolo_roots[0]
    image_root = yolo_root / "images"
    label_root = yolo_root / "labels"
    class_path = yolo_root / "classes.txt"
    if not image_root.is_dir() or not label_root.is_dir() or not class_path.exists():
        return []
    class_names = [line.strip() for line in class_path.read_text(encoding="utf-8").splitlines()]
    expected = ["NILM", "ASCUS", "ASCH", "LSIL", "HSIL", "SCC"]
    normalized_names = [name.upper().replace("-", "").replace("_", "") for name in class_names]
    if normalized_names != expected:
        raise RuntimeError(
            f"Unexpected APCData YOLO class order: {class_names}; expected {expected}"
        )

    records: list[CytologyRecord] = []
    for image_path in image_files(image_root):
        label_path = label_root / f"{image_path.stem}.txt"
        if not label_path.exists():
            raise FileNotFoundError(f"APCData full-cell annotation is missing: {label_path}")
        width, height = _image_size(image_path)
        cells: list[CellAnnotation] = []
        for row_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines()):
            fields = line.split()
            if not fields:
                continue
            if len(fields) != 5:
                raise RuntimeError(f"Invalid APCData YOLO row: {label_path}:{row_number + 1}")
            class_index = int(fields[0])
            if not 0 <= class_index < len(class_names):
                raise RuntimeError(
                    f"Invalid APCData class index {class_index}: {label_path}:{row_number + 1}"
                )
            raw_label = class_names[class_index]
            label = {"ASCUS": "ASC-US", "ASCH": "ASC-H"}.get(raw_label, raw_label)
            cx, cy, box_width, box_height = (float(value) for value in fields[1:])
            x1 = max(0.0, (cx - box_width / 2.0) * width)
            y1 = max(0.0, (cy - box_height / 2.0) * height)
            x2 = min(float(width), (cx + box_width / 2.0) * width)
            y2 = min(float(height), (cy + box_height / 2.0) * height)
            cells.append(
                CellAnnotation(
                    annotation_id=f"apcdata:{image_path.stem}:{row_number}",
                    label=label,
                    point_xy=(cx * width, cy * height),
                    box_xyxy=(x1, y1, x2, y2),
                    reader_count=1,
                    metadata={"annotation_format": "published_full_cell_yolo_box"},
                )
            )
        direct_labels = [cell.label for cell in cells if cell.label in DIAGNOSES]
        field_label = max(direct_labels, key=lambda item: SEVERITY[item]) if direct_labels else None
        source_stem = _apc_source_stem(image_path.stem)
        group_id, group_source = _apc_group(source_stem, "apcdata")
        records.append(
            CytologyRecord(
                record_id=f"apcdata:{stable_id(source_stem)}",
                dataset="apcdata",
                image_path=str(image_path.resolve()),
                diagnosis=field_label,
                source_case_id=source_stem,
                group_id=group_id,
                annotation_level="box",
                specimen_id=group_id.split(":")[-1],
                parent_image_id=source_stem,
                cells=cells,
                training_roles=[
                    "cell_localization",
                    "full_cell_box",
                    "cell_classification",
                    "roi_ranking",
                ],
                provenance={
                    "annotation_file": str(label_path.resolve()),
                    "coordinate_mode": "normalized_yolo_full_cell_box",
                    "label_source": "published_cytopathologist_full_cell_boxes",
                    "field_label_source": "maximum_direct_four_class_cell_label",
                    "group_source": group_source,
                    "report_pool_eligible": field_label in DIAGNOSES,
                },
            )
        )
    return records


def index_cccid(root: Path) -> list[CytologyRecord]:
    stacks: dict[tuple[str, str], list[tuple[int, Path]]] = defaultdict(list)
    for path in image_files(root):
        label = _label_from_text(str(path.relative_to(root)))
        if label is None:
            continue
        if label == "SCC":
            filename_scc = bool(re.match(r"(?i)^scc(?:[_ -]|$)", path.stem))
            path_squamous = "squamous" in str(path).lower()
            if not (filename_scc or path_squamous):
                continue
        match = re.search(r"(?i)(NILM|LSIL|HSIL|SCC)[_ -]?(\d+)[_ -](\d+)$", path.stem)
        if match:
            specimen, focus = match.group(2), int(match.group(3))
        else:
            numbers = re.findall(r"\d+", path.stem)
            specimen = numbers[-2] if len(numbers) >= 2 else stable_id(path.stem)
            focus = int(numbers[-1]) if numbers else 0
        stacks[(label, specimen)].append((focus, path))

    records: list[CytologyRecord] = []
    for (label, specimen), items in sorted(stacks.items()):
        items.sort(key=lambda item: item[0])
        primary_index = min(range(len(items)), key=lambda idx: abs(idx - (len(items) - 1) / 2))
        primary = items[primary_index][1]
        phenotype = _phenotype_from_text(str(primary.relative_to(root)))
        records.append(
            CytologyRecord(
                record_id=f"cccid_v2:{label}:{specimen}",
                dataset="cccid_v2",
                image_path=str(primary.resolve()),
                diagnosis=label,
                source_case_id=f"{label}:{specimen}",
                group_id=f"cccid_v2:cell:{label}:{specimen}",
                annotation_level="multifocus_cell",
                specimen_id=f"{label}:{specimen}",
                z_stack_paths=[str(path.resolve()) for _, path in items],
                phenotype_label=phenotype,
                training_roles=["cell_classification", "multifocus_morphology", "prototype"],
                provenance={
                    "label_source": "dataset_directory",
                    "scc_subtype_filter": "filename_or_path_verified_squamous",
                    "focus_indices": [focus for focus, _ in items],
                    "report_pool_eligible": False,
                },
            )
        )
    return records


def index_class_folders(root: Path, dataset: str, roles: list[str]) -> list[CytologyRecord]:
    records: list[CytologyRecord] = []
    for path in image_files(root):
        label = _label_from_text(str(path.relative_to(root)))
        if label is None:
            continue
        case = path.stem
        records.append(
            CytologyRecord(
                record_id=f"{dataset}:{stable_id(path.relative_to(root))}",
                dataset=dataset,
                image_path=str(path.resolve()),
                diagnosis=label,
                source_case_id=case,
                group_id=f"{dataset}:image:{stable_id(case)}",
                annotation_level="field",
                parent_image_id=case,
                training_roles=roles,
                provenance={
                    "label_source": "dataset_directory",
                    "group_source": "image_id",
                    "group_limitation": "source patient map required for independent patient-level evaluation",
                    "report_pool_eligible": True,
                },
            )
        )
    return records


def _riva_label(row: dict[str, str]) -> tuple[str, str | None, str | None]:
    annotated = str(row.get("class_annotated") or row.get("label") or "").strip()
    upper = annotated.upper().replace("-", "").replace("_", "")
    diagnosis = normalize_diagnosis(annotated)
    if diagnosis:
        return diagnosis, _phenotype_from_text(annotated), None
    if upper in {"CA", "CARCINOMA"}:
        return "SCC", "squamous_carcinoma", None
    if upper in {"SIN LESION", "SINLESION", "NEGATIVE"}:
        return "NILM", "superficial_intermediate", None
    if "INFL" in upper or "INFLAM" in upper:
        return "INFL", "inflammatory", "inflammation"
    if "ENDO" in upper:
        return "ENDO", "glandular", "non_epithelial_dominant"
    bethesda = normalize_diagnosis(row.get("class_bethesda"))
    return bethesda or annotated or "UNKNOWN", _phenotype_from_text(annotated), None


def _best_riva_csv(root: Path) -> Path:
    candidates: list[tuple[int, int, Path]] = []
    for path in root.rglob("*.csv"):
        try:
            with path.open("r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                fields = set(reader.fieldnames or [])
                if {"image_filename", "nucleus_x", "nucleus_y"} <= fields:
                    filename = path.name.lower()
                    preference = (
                        int(filename == "processed.csv") * 6
                        + int(filename == "preprocessed_annotations.csv") * 5
                        + int(filename == "curated_clusters.csv") * 4
                        + int(filename == "unified_clusters.csv") * 3
                        + int(filename == "all_annotations.csv")
                    )
                    row_count = sum(1 for _ in reader)
                    candidates.append((preference, row_count, path))
        except (OSError, UnicodeDecodeError):
            continue
    if not candidates:
        raise FileNotFoundError("RIVA annotation CSV with image_filename/nucleus_x/nucleus_y was not found")
    return max(candidates)[2]


def index_riva(root: Path) -> list[CytologyRecord]:
    images = {path.stem.lower(): path for path in image_files(root)}
    annotation_path = _best_riva_csv(root)
    grouped_rows: dict[str, list[dict[str, str]]] = defaultdict(list)
    with annotation_path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            grouped_rows[Path(str(row["image_filename"])).stem].append(row)
    all_rows = [row for rows in grouped_rows.values() for row in rows]
    coordinate_mode = (
        "pixel"
        if max(
            max(float(row["nucleus_x"]), float(row["nucleus_y"]))
            for row in all_rows
        )
        > 100.0
        else "percent"
    )

    records: list[CytologyRecord] = []
    for image_stem, rows in sorted(grouped_rows.items()):
        image_path = _find_image(images, image_stem)
        if image_path is None:
            continue
        width, height = _image_size(image_path)
        clusters: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row_number, row in enumerate(rows):
            key = str(row.get("cluster_idx") or f"single-{row_number}")
            clusters[key].append(row)
        cells: list[CellAnnotation] = []
        for cluster_id, annotations in sorted(clusters.items()):
            votes = [_riva_label(row) for row in annotations]
            labels = Counter(value[0] for value in votes)
            label, vote_count = labels.most_common(1)[0]
            selected = [row for row, vote in zip(annotations, votes) if vote[0] == label]
            if coordinate_mode == "pixel":
                x = sum(float(row["nucleus_x"]) for row in selected) / len(selected)
                y = sum(float(row["nucleus_y"]) for row in selected) / len(selected)
            else:
                x = sum(_coordinate(row["nucleus_x"], width) for row in selected) / len(selected)
                y = sum(_coordinate(row["nucleus_y"], height) for row in selected) / len(selected)
            phenotype = Counter(vote[1] for vote in votes if vote[1]).most_common(1)
            confounder = Counter(vote[2] for vote in votes if vote[2]).most_common(1)
            cells.append(
                CellAnnotation(
                    annotation_id=f"riva:{image_stem}:{cluster_id}",
                    label=label,
                    point_xy=(x, y),
                    reader_count=len(annotations),
                    agreement=vote_count / len(annotations),
                    phenotype=phenotype[0][0] if phenotype else None,
                    confounders={confounder[0][0]: 1} if confounder else {},
                    metadata={"votes": dict(labels)},
                )
            )
        parts = image_stem.split("_")
        slide_id = "_".join(parts[:2]) if len(parts) >= 2 else image_stem
        field_label = normalize_diagnosis(parts[0])
        records.append(
            CytologyRecord(
                record_id=f"riva:{image_stem}",
                dataset="riva",
                image_path=str(image_path.resolve()),
                diagnosis=field_label,
                source_case_id=image_stem,
                group_id=f"riva:slide:{slide_id}",
                annotation_level="point",
                slide_id=slide_id,
                parent_image_id=image_stem,
                cells=cells,
                training_roles=[
                    "cell_localization",
                    "cell_classification",
                    "confounder",
                    "quality",
                    "roi_ranking",
                ],
                provenance={
                    "annotation_file": str(annotation_path.resolve()),
                    "coordinate_mode": coordinate_mode,
                    "label_source": "expert_cluster_consensus",
                    "report_pool_eligible": field_label in DIAGNOSES,
                },
            )
        )
    return records


def _apc_label(value: str) -> str:
    direct = normalize_diagnosis(value)
    if direct:
        return direct
    key = value.upper().replace("_", "-").replace(" ", "-")
    if "ASC-US" in key or "ASCUS" in key:
        return "ASC-US"
    if "ASC-H" in key or "ASCH" in key:
        return "ASC-H"
    return value.strip()


def index_apcdata(root: Path) -> list[CytologyRecord]:
    yolo_records = _apc_yolo_records(root)
    if yolo_records:
        return yolo_records
    all_images = image_files(root)
    point_images = [
        path
        for path in all_images
        if "apcdata_points" in str(path).lower()
        and "images" in {part.lower() for part in path.parts}
    ]
    candidate_images = point_images or all_images
    images = {path.stem.lower(): path for path in candidate_images}
    images_by_number: dict[str, list[Path]] = defaultdict(list)
    for path in candidate_images:
        image_number = _apc_image_number(path.stem)
        if image_number is not None:
            images_by_number[image_number].append(path)
    label_files = []
    for path in root.rglob("*.csv"):
        try:
            with path.open("r", encoding="utf-8-sig", newline="") as handle:
                fields = set(csv.DictReader(handle).fieldnames or [])
            if {"bethesda_system", "nucleus_x", "nucleus_y"} <= fields:
                label_files.append(path)
        except (OSError, UnicodeDecodeError):
            continue
    if not label_files:
        raise FileNotFoundError("APCData point CSV files were not found")
    records: list[CytologyRecord] = []
    for label_path in sorted(label_files):
        image_path = _find_image(images, label_path.stem)
        if image_path is None:
            image_number = _apc_image_number(label_path.stem)
            numbered_matches = images_by_number.get(image_number or "", [])
            if len(numbered_matches) == 1:
                image_path = numbered_matches[0]
            elif len(numbered_matches) > 1:
                raise RuntimeError(
                    f"APCData image number {label_path.stem} maps to multiple point images: "
                    f"{[str(path) for path in numbered_matches]}"
                )
        if image_path is None:
            continue
        width, height = _image_size(image_path)
        cells: list[CellAnnotation] = []
        with label_path.open("r", encoding="utf-8-sig", newline="") as handle:
            for row_number, row in enumerate(csv.DictReader(handle)):
                label = _apc_label(str(row["bethesda_system"]))
                nucleus_x = float(row["nucleus_x"])
                nucleus_y = float(row["nucleus_y"])
                if not (0.0 <= nucleus_x < width and 0.0 <= nucleus_y < height):
                    raise RuntimeError(
                        f"APCData point lies outside image bounds: {label_path}:{row_number + 2} "
                        f"point=({nucleus_x}, {nucleus_y}) image_size=({width}, {height})"
                    )
                cells.append(
                    CellAnnotation(
                        annotation_id=f"apcdata:{label_path.stem}:{row_number}",
                        label=label,
                        point_xy=(nucleus_x, nucleus_y),
                        reader_count=1,
                    )
                )
        direct_labels = [cell.label for cell in cells if cell.label in DIAGNOSES]
        field_label = max(direct_labels, key=lambda item: SEVERITY[item]) if direct_labels else None
        group_id, group_source = _apc_group(image_path.stem, "apcdata")
        records.append(
            CytologyRecord(
                record_id=f"apcdata:{stable_id(label_path.stem)}",
                dataset="apcdata",
                image_path=str(image_path.resolve()),
                diagnosis=field_label,
                source_case_id=image_path.stem,
                group_id=group_id,
                annotation_level="point",
                specimen_id=group_id.split(":")[-1],
                parent_image_id=label_path.stem,
                cells=cells,
                training_roles=["cell_localization", "cell_classification", "roi_ranking"],
                provenance={
                    "annotation_file": str(label_path.resolve()),
                    "image_number": label_path.stem,
                    "coordinate_mode": "pixel",
                    "label_source": "published_nucleus_points",
                    "field_label_source": "maximum_direct_four_class_cell_label",
                    "group_source": group_source,
                    "report_pool_eligible": field_label in DIAGNOSES,
                },
            )
        )
    return records


def _read_polygon(path: Path) -> list[tuple[float, float]]:
    points: list[tuple[float, float]] = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            fields = line.strip().split(",")
            if len(fields) >= 2:
                points.append((float(fields[0]), float(fields[1])))
    return points


def index_sipakmed(root: Path) -> list[CytologyRecord]:
    records: list[CytologyRecord] = []
    phenotype_map = {
        "superficial": "superficial_intermediate",
        "parabasal": "parabasal_basal",
        "koilocytotic": "koilocyte",
        "dyskeratotic": "low_grade_dysplastic",
        "metaplastic": "metaplastic",
    }
    for path in image_files(root):
        if "cropped" in {part.lower() for part in path.relative_to(root).parts}:
            continue
        relative_text = str(path.relative_to(root)).lower()
        phenotype = next((value for key, value in phenotype_map.items() if key in relative_text), None)
        if phenotype is None:
            continue
        cells: list[CellAnnotation] = []
        nucleus_files = sorted(path.parent.glob(f"{path.stem}_nuc*.dat"))
        for nucleus_path in nucleus_files:
            suffix = nucleus_path.stem.split("_nuc", 1)[-1]
            cytoplasm_path = path.parent / f"{path.stem}_cyt{suffix}.dat"
            nucleus_points = _read_polygon(nucleus_path)
            cytoplasm_points = _read_polygon(cytoplasm_path) if cytoplasm_path.exists() else []
            all_points = cytoplasm_points or nucleus_points
            if len(nucleus_points) < 3 or len(all_points) < 3:
                continue
            xs, ys = zip(*all_points)
            nucleus_x = sum(point[0] for point in nucleus_points) / len(nucleus_points)
            nucleus_y = sum(point[1] for point in nucleus_points) / len(nucleus_points)
            cells.append(
                CellAnnotation(
                    annotation_id=f"sipakmed:{path.stem}:{suffix}",
                    label=phenotype,
                    point_xy=(nucleus_x, nucleus_y),
                    box_xyxy=(min(xs), min(ys), max(xs), max(ys)),
                    phenotype=phenotype,
                    metadata={
                        "nucleus_polygon": str(nucleus_path.resolve()),
                        "cytoplasm_polygon": str(cytoplasm_path.resolve())
                        if cytoplasm_path.exists()
                        else None,
                    },
                )
            )
        records.append(
            CytologyRecord(
                record_id=f"sipakmed:{stable_id(path.relative_to(root))}",
                dataset="sipakmed",
                image_path=str(path.resolve()),
                diagnosis=None,
                source_case_id=path.stem,
                group_id=f"sipakmed:cluster:{phenotype}:{re.split(r'[_-]', path.stem)[0]}",
                annotation_level="mask" if cells else "phenotype_crop",
                parent_image_id=path.stem,
                cells=cells,
                phenotype_label=phenotype,
                training_roles=["phenotype_pretraining", "instance_segmentation"],
                provenance={
                    "label_source": "published_phenotype_directory",
                    "segmentation_source": "published_nucleus_and_cytoplasm_polygons",
                    "source_variant": "original_high_resolution_field",
                    "excluded_derivative": "CROPPED low-resolution duplicate",
                    "diagnosis_training": False,
                    "report_pool_eligible": False,
                },
            )
        )
    return records


def index_normalized(root: Path, dataset: str) -> list[CytologyRecord]:
    path = root / "annotations_normalized.jsonl"
    records = []
    for row in read_jsonl(path):
        row["dataset"] = dataset
        records.append(CytologyRecord.from_dict(row))
    return records


def index_dataset(dataset: str, root: str | Path) -> list[CytologyRecord]:
    root = Path(root)
    normalized = root / "annotations_normalized.jsonl"
    if normalized.exists():
        return index_normalized(root, dataset)
    if dataset == "cccid_v2":
        return index_cccid(root)
    if dataset == "riva":
        return index_riva(root)
    if dataset == "apcdata":
        return index_apcdata(root)
    if dataset == "lbc":
        return index_class_folders(root, dataset, ["field_diagnosis", "mil"])
    if dataset == "bmt":
        return index_class_folders(root, dataset, ["clean_morphology", "external_domain"])
    if dataset == "sipakmed":
        return index_sipakmed(root)
    if dataset == "cric":
        raise FileNotFoundError(
            "CRIC requires data/raw/cric/extracted/annotations_normalized.jsonl; "
            "use scripts/register_manual_dataset.py after exporting its official annotations "
            "to the TBSV6 normalized schema"
        )
    raise KeyError(f"No indexer for dataset {dataset}")


def summarize(records: Iterable[CytologyRecord]) -> dict[str, Any]:
    records = list(records)
    return {
        "records": len(records),
        "datasets": dict(sorted(Counter(r.dataset for r in records).items())),
        "diagnoses": dict(sorted(Counter(r.diagnosis or "auxiliary" for r in records).items())),
        "annotation_levels": dict(sorted(Counter(r.annotation_level for r in records).items())),
        "groups": len({r.group_id for r in records}),
        "cells": sum(len(r.cells) for r in records),
    }
