"""List digest-pinned Terminal-Bench images eligible for Daytona cache prewarming."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from benchmark_service import ImageSource

from terminal_bench_benchmark_service.benchmark_service import TerminalBenchBenchmark
from terminal_bench_benchmark_service.compose_runtime import DIND_IMAGE


def collect_cache_images(dataset: str, *, ecr_registry: str) -> list[str]:
    benchmark = asyncio.run(TerminalBenchBenchmark.create())
    registry = ecr_registry.strip().rstrip("/")
    seen: set[str] = set()
    ordered: list[str] = []

    def add(image: str) -> None:
        if "@sha256:" in image and image not in seen:
            seen.add(image)
            ordered.append(image)

    manifest = benchmark._image_manifest(dataset)  # pyright: ignore[reportPrivateUsage]
    has_compose = False
    for task_id in sorted(benchmark.datasets[dataset]):
        entry = manifest["tasks"].get(task_id, {})
        if entry.get("unsupported_reason"):
            continue
        if benchmark._compose_source(task_id, dataset) is None:  # pyright: ignore[reportPrivateUsage]
            image = entry.get("image")
            if isinstance(image, str) and image:
                add(f"{registry}/{image}")
        else:
            has_compose = True
        verifier_image = entry.get("verifier_image")
        if isinstance(verifier_image, str) and verifier_image:
            add(verifier_image)

    if has_compose:
        add(DIND_IMAGE)

    # Also validate that every non-compose task resolves to an ImageSource.
    for task_id in sorted(benchmark.datasets[dataset]):
        if benchmark._compose_source(task_id, dataset) is None:  # pyright: ignore[reportPrivateUsage]
            assert isinstance(benchmark._direct_image_source(task_id, dataset), ImageSource)  # pyright: ignore[reportPrivateUsage]

    return ordered


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="terminal-bench-4.1")
    parser.add_argument("--ecr-registry", required=True)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    images = collect_cache_images(args.dataset, ecr_registry=args.ecr_registry)
    text = "\n".join(images) + ("\n" if images else "")
    if args.output is not None:
        args.output.write_text(text)
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
