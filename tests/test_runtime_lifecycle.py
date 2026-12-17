"""Unit coverage for TBench4 compose setup, collection, and cleanup ordering."""

import asyncio
from collections.abc import AsyncGenerator, Mapping
from pathlib import Path
from typing import Any

import pytest
from benchmark_service import ComposeSandbox, ComposeSource, ExecResult, Sandbox
from benchmark_service.schemas import StreamResultChunk

import terminal_bench_benchmark_service.benchmark_service as service_module
from terminal_bench_benchmark_service import eval_resume, isolated_verifier
from terminal_bench_benchmark_service.benchmark_service import TerminalBenchBenchmark


class FakeSandbox(Sandbox):
    def __init__(self, sandbox_id: str = "agent") -> None:
        self._id = sandbox_id
        self.commands: list[str] = []
        self.uploads: dict[str, bytes] = {}

    @property
    def id(self) -> str:
        return self._id

    @property
    def name(self) -> str:
        return self._id

    @property
    def state(self) -> str:
        return "started"

    async def exec(self, command: str, *, cwd: str | None = None, timeout: float | None = None) -> ExecResult:
        self.commands.append(command)
        return ExecResult(exit_code=0, output="PRESENT\n")

    async def command(
        self,
        command: str,
        *,
        cwd: str | None = None,
        timeout: float | None = None,
        env_vars: Mapping[str, str] | None = None,
    ) -> AsyncGenerator[str, None]:
        self.commands.append(command)
        yield ""

    async def upload_file(self, remote_path: str, content: bytes) -> None:
        self.uploads[remote_path] = content

    async def download_file(self, remote_path: str) -> bytes:
        return b"archive"


class StreamingSandbox(FakeSandbox):
    def __init__(self, chunks: list[bytes]) -> None:
        super().__init__("streaming")
        self.chunks = chunks

    async def stream_download(self, remote_path: str) -> AsyncGenerator[bytes, None]:
        for chunk in self.chunks:
            yield chunk


@pytest.fixture
def benchmark() -> TerminalBenchBenchmark:
    return asyncio.run(TerminalBenchBenchmark.create())


def test_compose_setup_starts_runtime_before_using_main_service(
    benchmark: TerminalBenchBenchmark, monkeypatch: pytest.MonkeyPatch
) -> None:
    asyncio.run(_test_compose_setup_starts_runtime_before_using_main_service(benchmark, monkeypatch))


async def _test_compose_setup_starts_runtime_before_using_main_service(
    benchmark: TerminalBenchBenchmark, monkeypatch: pytest.MonkeyPatch
) -> None:
    outer = FakeSandbox()
    started: dict[str, Any] = {}

    async def fake_start(*args: Any) -> None:
        started["args"] = args

    monkeypatch.setattr(service_module, "start_compose_runtime", fake_start)

    chunks = [chunk async for chunk in benchmark.setup_task("ctr-optimization", outer, dataset="terminal-bench-4.0")]

    assert isinstance(started["args"][5], FakeSandbox)
    assert isinstance(started["args"][4], dict)
    assert started["args"][6] is None
    assert any(isinstance(chunk, StreamResultChunk) for chunk in chunks)
    assert any("docker compose" in command and "main" in command for command in outer.commands)


def test_compose_setup_passes_the_task_agent_user_to_the_runtime(
    benchmark: TerminalBenchBenchmark, monkeypatch: pytest.MonkeyPatch
) -> None:
    users: dict[str, Any] = {}

    async def fake_start(*args: Any) -> None:
        users[args[1]] = args[6]

    monkeypatch.setattr(service_module, "start_compose_runtime", fake_start)
    for dataset in ("terminal-bench-4.0", "terminal-bench-4.1"):
        users.clear()
        flat_sandbox = FakeSandbox()
        _ = asyncio.run(_drain(benchmark.setup_task("fp8-rmsnorm-gemm", flat_sandbox, dataset=dataset)))
        _ = asyncio.run(_drain(benchmark.setup_task("ctr-optimization", FakeSandbox(), dataset=dataset)))
        if dataset == "terminal-bench-4.1":
            assert users == {"fp8-rmsnorm-gemm": "agent", "ctr-optimization": None}
        else:
            assert users == {"fp8-rmsnorm-gemm": None, "ctr-optimization": None}

    direct_sandbox = FakeSandbox()
    _ = asyncio.run(_drain(benchmark.setup_task("coq-block-bound", direct_sandbox, dataset="terminal-bench-4.1")))
    assert any("mkdir -p /bundle /logs/agent" in cmd for cmd in direct_sandbox.commands)
    assert any("OMP_NUM_THREADS" in cmd for cmd in direct_sandbox.commands)


def test_non_root_dockerfile_tasks_keep_compose_source(benchmark: TerminalBenchBenchmark) -> None:
    for task_id in ("rs-archive-clone", "risk-scorer-replay"):
        response = asyncio.run(benchmark.retrieve_task(task_id, dataset="terminal-bench-4.1"))
        assert isinstance(response.source, ComposeSource)


def test_list_cache_images_includes_flat_tasks_verifiers_and_dind() -> None:
    from scripts.list_cache_images import collect_cache_images
    from terminal_bench_benchmark_service.compose_runtime import DIND_IMAGE

    images = collect_cache_images("terminal-bench-4.1", ecr_registry="123456789012.dkr.ecr.us-east-1.amazonaws.com")
    assert DIND_IMAGE in images
    assert all("@sha256:" in image for image in images)
    ecr_images = [img for img in images if img.startswith("123456789012.dkr.ecr.us-east-1.amazonaws.com/")]
    verifier_images = [img for img in images if img.startswith("harborframework/terminal-bench:")]
    assert len(ecr_images) == 52
    assert len(verifier_images) == 66


async def _drain(stream: AsyncGenerator[Any, None]) -> list[Any]:
    return [chunk async for chunk in stream]


def test_failed_compose_setup_cleans_up_runtime(
    benchmark: TerminalBenchBenchmark, monkeypatch: pytest.MonkeyPatch
) -> None:
    asyncio.run(_test_failed_compose_setup_cleans_up_runtime(benchmark, monkeypatch))


async def _test_failed_compose_setup_cleans_up_runtime(
    benchmark: TerminalBenchBenchmark, monkeypatch: pytest.MonkeyPatch
) -> None:
    outer = FakeSandbox()
    stopped: list[tuple[str, Sandbox]] = []

    async def fake_start(*args: Any) -> None:
        raise RuntimeError("compose startup failed")

    async def fake_stop(task_id: str, sandbox: Sandbox) -> None:
        stopped.append((task_id, sandbox))

    monkeypatch.setattr(service_module, "start_compose_runtime", fake_start)
    monkeypatch.setattr(service_module, "stop_compose_runtime", fake_stop)

    with pytest.raises(RuntimeError, match="compose startup failed"):
        _ = [chunk async for chunk in benchmark.setup_task("ctr-optimization", outer, dataset="terminal-bench-4.0")]

    assert stopped == [("ctr-optimization", outer)]


def test_artifact_download_is_bounded_and_preserves_streamed_bytes(
    benchmark: TerminalBenchBenchmark, monkeypatch: pytest.MonkeyPatch
) -> None:
    asyncio.run(_test_artifact_download_is_bounded_and_preserves_streamed_bytes(benchmark, monkeypatch))


async def _test_artifact_download_is_bounded_and_preserves_streamed_bytes(
    benchmark: TerminalBenchBenchmark, monkeypatch: pytest.MonkeyPatch
) -> None:
    chunks = [b"first", b"second"]
    sandbox = StreamingSandbox(chunks)

    result = await benchmark._download_bounded(sandbox, "/tmp/archive", "/app/output")  # pyright: ignore[reportPrivateUsage]

    assert result == b"firstsecond"
    monkeypatch.setattr(isolated_verifier, "MAX_ARTIFACT_BYTES", 5)
    with pytest.raises(isolated_verifier.VerifierEnvironmentError, match="transfer limit"):
        await benchmark._download_bounded(sandbox, "/tmp/archive", "/app/output")  # pyright: ignore[reportPrivateUsage]


def test_compose_evaluation_preserves_outer_and_tears_down(
    benchmark: TerminalBenchBenchmark, monkeypatch: pytest.MonkeyPatch
) -> None:
    asyncio.run(_test_compose_evaluation_preserves_outer_and_tears_down(benchmark, monkeypatch))


async def _test_compose_evaluation_preserves_outer_and_tears_down(
    benchmark: TerminalBenchBenchmark, monkeypatch: pytest.MonkeyPatch
) -> None:
    outer = FakeSandbox()
    observed: dict[str, Any] = {}

    async def fake_evaluate(
        task_id: str,
        sandbox: Sandbox,
        dataset: str | None = None,
        *,
        outer_sandbox: Sandbox | None,
        runtime_source: ComposeSource | None,
    ) -> AsyncGenerator[StreamResultChunk, None]:
        observed.update(sandbox=sandbox, outer=outer_sandbox, source=runtime_source)
        yield StreamResultChunk(type="result", data={"ok": True})

    async def fake_stop(task_id: str, sandbox: Sandbox) -> None:
        observed.update(stopped_task=task_id, stopped_sandbox=sandbox)

    monkeypatch.setattr(benchmark, "_evaluate_in_isolated_verifier", fake_evaluate)
    monkeypatch.setattr(service_module, "stop_compose_runtime", fake_stop)

    _ = [chunk async for chunk in benchmark.evaluate_instance("ctr-optimization", outer, dataset="terminal-bench-4.0")]

    assert isinstance(observed["sandbox"], ComposeSandbox)
    assert observed["outer"] is outer
    assert isinstance(observed["source"], ComposeSource)
    assert observed["stopped_task"] == "ctr-optimization"
    assert observed["stopped_sandbox"] is outer


def test_sidecar_collect_and_artifact_use_the_declared_service(
    benchmark: TerminalBenchBenchmark, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(eval_resume.LOCAL_DIR_ENV, str(tmp_path))
    asyncio.run(_test_sidecar_collect_and_artifact_use_the_declared_service(benchmark, monkeypatch))


async def _test_sidecar_collect_and_artifact_use_the_declared_service(
    benchmark: TerminalBenchBenchmark, monkeypatch: pytest.MonkeyPatch
) -> None:
    outer = FakeSandbox("outer")
    main = FakeSandbox("main")
    source = benchmark._compose_source("ctr-optimization", "terminal-bench-4.0")  # pyright: ignore[reportPrivateUsage]
    assert source is not None

    collect_chunks = [
        chunk
        async for chunk in benchmark._run_collect_hooks(  # pyright: ignore[reportPrivateUsage]
            "ctr-optimization",
            "terminal-bench-4.0",
            main,
            outer_sandbox=outer,
            runtime_source=source,
            services={"api"},
        )
    ]
    assert collect_chunks
    assert any(" api " in command and "healthz" in command for command in outer.commands)

    sidecar = FakeSandbox("sidecar")
    monkeypatch.setattr(service_module, "compose_service_sandbox", lambda *_args: sidecar)

    artifact = isolated_verifier.parse_artifacts([{"source": "/shared/verify_snapshot.json", "service": "api"}])[0]
    staged = await benchmark._stage_artifact(  # pyright: ignore[reportPrivateUsage]
        artifact,
        main,
        run_id="run",
        task_id="ctr-optimization",
        outer_sandbox=outer,
        runtime_source=source,
    )

    assert staged.present
    assert sidecar.commands
    assert sidecar.commands[0].startswith("if [ -e")
    assert not main.commands
