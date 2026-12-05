from pathlib import Path

from terminal_bench_benchmark_service.dataset_snapshot import dataset_snapshot_id


def test_snapshot_changes_with_grading_assets(tmp_path: Path) -> None:
    tasks = tmp_path / "tasks"
    tasks.mkdir()
    grader = tasks / "grader"
    grader.write_bytes(b"original")
    initial = dataset_snapshot_id({"tasks": tasks}, {})

    assert dataset_snapshot_id({"tasks": tasks}, {}) == initial
    grader.write_bytes(b"updated")
    assert dataset_snapshot_id({"tasks": tasks}, {}) != initial
