from __future__ import annotations

import json
import os
import shutil
import subprocess
import tarfile
import zipfile
from pathlib import Path
from typing import Any, Iterable

import requests
from tqdm import tqdm

from tbsv6.io import file_digest


class DatasetDownloader:
    def __init__(self, raw_root: str | Path, chunk_size: int = 8 << 20) -> None:
        self.raw_root = Path(raw_root)
        self.chunk_size = chunk_size
        self.raw_root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def zenodo_record(record_id: int) -> dict[str, Any]:
        response = requests.get(f"https://zenodo.org/api/records/{record_id}", timeout=60)
        response.raise_for_status()
        return response.json()

    def download_zenodo(
        self,
        dataset: str,
        record_id: int,
        selected_files: Iterable[str],
        connections: int = 8,
    ) -> list[Path]:
        metadata = self.zenodo_record(record_id)
        available = {item["key"]: item for item in metadata.get("files", [])}
        requested = list(selected_files)
        missing = sorted(set(requested) - set(available))
        if missing:
            raise KeyError(f"Zenodo record {record_id} lacks requested files: {missing}")
        destination = self.raw_root / dataset / "archives"
        destination.mkdir(parents=True, exist_ok=True)
        paths: list[Path] = []
        for filename in requested:
            item = available[filename]
            url = item["links"]["self"]
            checksum = str(item.get("checksum", ""))
            target = destination / filename
            self.download_file(url, target, expected_size=int(item["size"]), connections=connections)
            if checksum:
                algorithm, expected = checksum.split(":", 1)
                observed = file_digest(target, algorithm)
                if observed.lower() != expected.lower():
                    raise RuntimeError(
                        f"Checksum mismatch for {target}: expected {expected}, observed {observed}"
                    )
            paths.append(target)
        (destination / "zenodo_record.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return paths

    def download_file(
        self,
        url: str,
        target: Path,
        expected_size: int | None = None,
        connections: int = 8,
    ) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        aria2_control = target.with_name(target.name + ".aria2")
        if target.exists():
            size_matches = expected_size is not None and target.stat().st_size == expected_size
            completed_without_size = expected_size is None and not aria2_control.exists()
            if size_matches or completed_without_size:
                return
        aria2 = shutil.which("aria2c")
        if aria2:
            command = [
                aria2,
                "--continue=true",
                f"--max-connection-per-server={max(1, connections)}",
                "--split=8",
                "--min-split-size=8M",
                "--max-tries=8",
                "--retry-wait=5",
                "--file-allocation=none",
                "--dir",
                str(target.parent),
                "--out",
                target.name,
                url,
            ]
            subprocess.run(command, check=True)
        else:
            partial = target.with_suffix(target.suffix + ".partial")
            headers: dict[str, str] = {}
            mode = "wb"
            initial = 0
            if partial.exists():
                initial = partial.stat().st_size
                headers["Range"] = f"bytes={initial}-"
                mode = "ab"
            with requests.get(url, headers=headers, stream=True, timeout=(30, 300)) as response:
                if initial and response.status_code == 200:
                    initial = 0
                    mode = "wb"
                response.raise_for_status()
                total = expected_size or int(response.headers.get("content-length", 0)) + initial
                with partial.open(mode) as handle, tqdm(
                    total=total,
                    initial=initial,
                    unit="B",
                    unit_scale=True,
                    desc=target.name,
                ) as progress:
                    for chunk in response.iter_content(self.chunk_size):
                        if chunk:
                            handle.write(chunk)
                            progress.update(len(chunk))
            os.replace(partial, target)
        if expected_size is not None and target.stat().st_size != expected_size:
            raise RuntimeError(
                f"Size mismatch for {target}: expected {expected_size}, got {target.stat().st_size}"
            )

    def download_mendeley_public_zip(
        self,
        dataset: str,
        dataset_id: str,
        version: int,
        connections: int = 8,
    ) -> Path:
        target = self.raw_root / dataset / "archives" / f"{dataset_id}_v{version}.zip"
        url = f"https://data.mendeley.com/public-api/zip/{dataset_id}/download/{version}"
        self.download_file(url, target, connections=connections)
        return target

    def download_kaggle_public_zip(
        self,
        dataset: str,
        owner: str,
        slug: str,
        version: int,
        connections: int = 8,
    ) -> Path:
        target = self.raw_root / dataset / "archives" / f"{owner}_{slug}_v{version}.zip"
        url = (
            f"https://www.kaggle.com/api/v1/datasets/download/{owner}/{slug}"
            f"?datasetVersionNumber={version}"
        )
        self.download_file(url, target, connections=connections)
        return target


def _safe_destination(root: Path, member_name: str) -> Path:
    destination = (root / member_name).resolve()
    root_resolved = root.resolve()
    if root_resolved != destination and root_resolved not in destination.parents:
        raise RuntimeError(f"Archive member escapes extraction root: {member_name}")
    return destination


def extract_archive(archive: str | Path, output_dir: str | Path) -> int:
    archive = Path(archive)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    count = 0
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as handle:
            for member in handle.infolist():
                _safe_destination(output, member.filename)
                handle.extract(member, output)
                count += int(not member.is_dir())
    elif tarfile.is_tarfile(archive):
        with tarfile.open(archive) as handle:
            for member in handle.getmembers():
                _safe_destination(output, member.name)
            handle.extractall(output, filter="data")
            count = sum(member.isfile() for member in handle.getmembers())
    else:
        raise ValueError(f"Unsupported archive: {archive}")
    marker = output / ".extraction_complete.json"
    marker.write_text(
        json.dumps(
            {"archive": str(archive.resolve()), "sha256": file_digest(archive), "files": count},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return count
