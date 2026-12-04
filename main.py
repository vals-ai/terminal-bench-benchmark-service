"""Benchmark service entry point."""

from vals_benchmark_service import ValsBenchmarkServiceApp

from terminal_bench_benchmark_service.benchmark_service import TerminalBenchBenchmark

app = ValsBenchmarkServiceApp(TerminalBenchBenchmark)
