"""Smoke tests that the supported Terminal-Bench datasets load from disk."""

import asyncio
import json
from pathlib import Path

import pytest
from benchmark_service import ComposeSource
from benchmark_service.sandbox.daytona_v2 import DaytonaV2ProviderConfig, DaytonaV2SandboxProvider
from benchmark_service.schemas import EvaluateResponseRequest
from benchmark_service.v1_schemas import V1Task
from fastapi import HTTPException

from scripts.import_tbench4_release import ECR_REPOSITORY, build_manifest
import terminal_bench_benchmark_service.benchmark_service as service_module
from terminal_bench_benchmark_service.benchmark_service import (
    TerminalBenchBenchmark,
)


def test_load_terminal_bench_datasets() -> None:
    benchmark = asyncio.run(TerminalBenchBenchmark.create())
    datasets = benchmark.datasets

    assert set(datasets.keys()) == {
        "default",
        "terminal-bench-2.0",
        "terminal-bench-2.1",
        "terminal-bench-4.0",
        "terminal-bench-4.1",
    }
    assert datasets["default"] is datasets["terminal-bench-4.0"], "`default` must alias terminal-bench-4.0"
    assert len(datasets["default"]) == 66

    for name in ("terminal-bench-2.0", "terminal-bench-2.1", "terminal-bench-4.0", "terminal-bench-4.1"):
        tasks = datasets[name]
        assert len(tasks) > 0, f"{name} loaded zero tasks"
        sample = next(iter(tasks.values()))
        assert "problem_statement" in sample
        assert "task_definition" in sample

    assert len(datasets["terminal-bench-4.0"]) == 66
    assert len(datasets["terminal-bench-4.1"]) == 66
    assert set(datasets["terminal-bench-4.1"]) == set(datasets["terminal-bench-4.0"])
    assert datasets["terminal-bench-4.1"]["fp8-rmsnorm-gemm"]["task_definition"]["agent"]["user"] == "agent"


def test_tbench4_instruction_lists_the_tasks_mcp_servers_as_harbor_does() -> None:
    tasks = asyncio.run(TerminalBenchBenchmark.create()).datasets["terminal-bench-4.0"]

    assert tasks["medical-claims-processing"]["problem_statement"].endswith(
        "\n\nMCP Servers:\nThe following MCP servers are available for this task.\n"
        "- playwright: sse transport, url: http://playwright-mcp:3080/sse\n"
    )
    with_note = [t for t, task in tasks.items() if "MCP Servers:" in task["problem_statement"]]
    assert with_note == ["medical-claims-processing"]


def test_terminal_bench_4_uses_pinned_images_and_preserves_resources() -> None:
    benchmark = asyncio.run(TerminalBenchBenchmark.create())

    default_task = asyncio.run(benchmark.retrieve_task("atrx-vep-crispr"))
    assert isinstance(default_task.source, ComposeSource)
    assert benchmark._task_image("atrx-vep-crispr", "terminal-bench-4.0").startswith(  # type: ignore[reportPrivateUsage]
        f"{ECR_REPOSITORY}:"
    )
    assert default_task.cwd == "/app"
    assert "*.dkr.ecr.us-east-1.amazonaws.com" in default_task.egress.setup_task
    assert not any("docker.io" in host for host in default_task.egress.setup_task)
    assert "model-gateway.vals.ai" in default_task.egress.run
    assert {"*.cursor.sh", "*.cursorapi.com", "downloads.cursor.com"} <= set(default_task.egress.run)
    assert default_task.egress.evaluation == []

    task = asyncio.run(benchmark.retrieve_task("atrx-vep-crispr", dataset="terminal-bench-4.0"))
    assert isinstance(task.source, ComposeSource)
    task_image = benchmark._task_image("atrx-vep-crispr", "terminal-bench-4.0")  # type: ignore[reportPrivateUsage]
    assert task_image.startswith(f"{ECR_REPOSITORY}:")
    assert "@sha256:" in task_image
    assert task.cwd == "/app"
    assert task.resources.gpu == 0

    gpu_task = asyncio.run(benchmark.retrieve_task("fp8-rmsnorm-gemm", dataset="terminal-bench-4.0"))
    assert gpu_task.resources.gpu == 1
    assert gpu_task.resources.gpu_type == "H100"

    manifest = benchmark._image_manifest("terminal-bench-4.0")  # pyright: ignore[reportPrivateUsage]
    assert manifest["release_tag"] == "v4.0.0"
    assert len(manifest["tasks"]) == 66
    assert manifest["unsupported_tasks"] == []
    pulled = [
        image
        for entry in manifest["tasks"].values()
        for image in (entry["image"], *(sidecar["image"] for sidecar in entry.get("sidecars", [])))
    ]
    assert all(image.startswith(f"{ECR_REPOSITORY}:") and "@sha256:" in image for image in pulled)
    assert all(
        entry["verifier_image"].startswith("harborframework/terminal-bench:") and "@sha256:" in entry["verifier_image"]
        for entry in manifest["tasks"].values()
    )


def test_tbench4_does_not_silently_cap_non_daytona_resources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    benchmark = asyncio.run(TerminalBenchBenchmark.create())
    monkeypatch.setattr(service_module, "_request_sandbox_provider", lambda: object())

    with pytest.raises(ValueError, match="bound provider"):
        benchmark._sandbox_resources(  # pyright: ignore[reportPrivateUsage]
            "jax-speedrun-gpu",
            "terminal-bench-4.0",
            {"cpus": 1, "memory_mb": 1024, "storage_mb": 4000 * 1024},
        )


def test_tbench4_caps_daytona_v2_resources_like_daytona(monkeypatch: pytest.MonkeyPatch) -> None:
    request = EvaluateResponseRequest.model_validate(
        {
            "task_id": "jax-speedrun-gpu",
            "dataset": "terminal-bench-4.0",
            "response": "",
            "sandbox_provider": {"type": "daytona_v2", "DAYTONA_V2_API_KEY": "x"},
        }
    )
    assert isinstance(request.sandbox_provider, DaytonaV2ProviderConfig)

    benchmark = asyncio.run(TerminalBenchBenchmark.create())
    provider = object.__new__(DaytonaV2SandboxProvider)
    monkeypatch.setattr(service_module, "_request_sandbox_provider", lambda: provider)

    resources = benchmark._sandbox_resources(  # pyright: ignore[reportPrivateUsage]
        "jax-speedrun-gpu",
        "terminal-bench-4.0",
        {"cpus": 32, "memory_mb": 1024, "storage_mb": 4000 * 1024},
    )
    assert (resources.vcpu, resources.disk) == (service_module.MAX_DAYTONA_VCPU, service_module.MAX_DAYTONA_DISK_GB)


@pytest.mark.parametrize("dataset", ["terminal-bench-4.0", "terminal-bench-4.1"])
def test_terminal_bench_4_retrieves_every_task_and_preserves_runtime_features(dataset: str) -> None:
    benchmark = asyncio.run(TerminalBenchBenchmark.create())

    task_ids = sorted(benchmark.datasets[dataset])
    responses = [asyncio.run(benchmark.retrieve_task(task_id, dataset=dataset)) for task_id in task_ids]
    assert len(responses) == 66
    assert all(isinstance(response.source, ComposeSource) for response in responses)
    manifest = benchmark._image_manifest(dataset)  # pyright: ignore[reportPrivateUsage]
    assert manifest["dataset"] == dataset
    assert all(
        benchmark._task_image(task_id, dataset).startswith(f"{ECR_REPOSITORY}:")  # pyright: ignore[reportPrivateUsage]
        for task_id in task_ids
    )

    compose_response = asyncio.run(benchmark.retrieve_task("ctr-optimization", dataset="terminal-bench-4.0"))
    assert isinstance(compose_response.source, ComposeSource)
    assert "runtime.json" in compose_response.source.compose_command

    image_response = asyncio.run(benchmark.retrieve_task("atrx-vep-crispr", dataset="terminal-bench-4.0"))
    assert isinstance(image_response.source, ComposeSource)

    assert benchmark._gradeable_artifacts("shadow-relay", "terminal-bench-4.0")  # pyright: ignore[reportPrivateUsage]
    artifacts = benchmark._gradeable_artifacts("vba-userform-port", "terminal-bench-4.0")  # pyright: ignore[reportPrivateUsage]
    assert artifacts[0].exclude == (
        "node_modules",
        ".venv",
        ".vite",
        ".git",
        "__pycache__",
        "*.pyc",
        ".pytest_cache",
        ".npm",
        ".cache",
    )


def test_list_tasks_exposes_all_tbench4_tasks_through_the_v1_contract() -> None:
    benchmark = asyncio.run(TerminalBenchBenchmark.create())

    tasks = asyncio.run(benchmark.list_tasks(dataset="terminal-bench-4.0"))

    assert len(tasks) == 66
    assert [task.id for task in tasks] == sorted(benchmark.datasets["terminal-bench-4.0"])
    assert all(isinstance(task, V1Task) for task in tasks)
    assert all(task.question and task.timeout is not None for task in tasks)
    assert all(set(task.model_dump()) == {"id", "question", "timeout"} for task in tasks)


@pytest.mark.parametrize(
    ("dataset", "source", "tasks_root", "generated"),
    [
        ("terminal-bench-4.0", "terminal-bench-4-prebuilt.json", "terminal-bench-4", "terminal-bench-4.json"),
        ("terminal-bench-4.1", "terminal-bench-4.1-prebuilt.json", "terminal-bench-4.1", "terminal-bench-4.1.json"),
    ],
)
def test_terminal_bench_4_manifest_is_reproducible(dataset: str, source: str, tasks_root: str, generated: str) -> None:
    images = Path("datasets/images")

    assert build_manifest(images / source, Path("datasets") / tasks_root / "tasks", dataset) == json.loads(
        (images / generated).read_text()
    )


@pytest.mark.parametrize("dataset", ["terminal-bench-2.0", "terminal-bench-2.1"])
def test_legacy_task_policies_preserve_download_requirements(dataset: str) -> None:
    benchmark = asyncio.run(TerminalBenchBenchmark.create())
    package_task = asyncio.run(benchmark.retrieve_task("pytorch-model-cli", dataset=dataset))
    archive_task = asyncio.run(benchmark.retrieve_task("build-pov-ray", dataset=dataset))
    assert package_task.egress.setup_task == []
    assert "*" not in package_task.egress.run
    assert {"*.cursor.sh", "*.cursorapi.com", "downloads.cursor.com"} <= set(package_task.egress.run)
    assert "download.pytorch.org" in package_task.egress.evaluation
    assert "www.povray.org" in archive_task.egress.run
    assert "*" not in archive_task.egress.run
    assert "astral.sh" in archive_task.egress.evaluation


def test_dataset_version_resolves_without_a_selector() -> None:
    async def check() -> None:
        benchmark = await TerminalBenchBenchmark.create()
        assert benchmark.supports_dataset_version_selection("terminal-bench-4.0")
        async with benchmark.open_dataset_version("terminal-bench-4.0", None) as default:
            assert default.id.startswith("sha256:")
            async with benchmark.open_dataset_version("default", default.id) as alias:
                assert alias.id == default.id
        with pytest.raises(HTTPException) as error:
            async with benchmark.open_dataset_version("terminal-bench-4.0", "stale-release"):
                pytest.fail("An unavailable revision was accepted")
        assert error.value.status_code == 404

    asyncio.run(check())
