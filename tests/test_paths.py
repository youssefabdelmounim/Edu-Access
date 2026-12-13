"""Dataset paths must resolve relative to the project root, from any CWD."""

from __future__ import annotations

import os

from src.config import DATASET_DIR, DATASET_FILES, PROJECT_ROOT, dataset_path


def test_project_root_contains_dataset():
    assert (PROJECT_ROOT / "dataset").is_dir()


def test_all_oulad_files_present():
    for logical_name in DATASET_FILES:
        path = dataset_path(logical_name)
        assert path.exists(), path
        assert path.stat().st_size > 0


def test_paths_work_from_another_working_directory(monkeypatch):
    monkeypatch.chdir(os.environ.get("TEMP", "C:\\"))
    for logical_name in DATASET_FILES:
        assert dataset_path(logical_name).exists()


def test_unknown_file_raises():
    try:
        dataset_path("does_not_exist.csv")
    except FileNotFoundError as exc:
        assert "does_not_exist.csv" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected FileNotFoundError")


def test_dataset_dir_points_to_original_folder():
    assert DATASET_DIR.name == "dataset"
