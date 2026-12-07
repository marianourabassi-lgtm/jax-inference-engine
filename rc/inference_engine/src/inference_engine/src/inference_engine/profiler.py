from dataclasses import dataclass, asdict
from typing import Callable, Any, Dict, List
import time
import numpy as np
import psutil


@dataclass
class BenchmarkReport:
    backend: str
    quantization: str
    batch_size: int
    iterations: int
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float
    throughput_req_per_sec: float
    peak_rss_mb: float
    compression_ratio: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class LatencyProfiler:
    """Measures warmup-adjusted percentiles (P50/P95/P99), throughput, and RSS memory."""

    def __init__(self, warmup_runs: int = 5) -> None:
        self.warmup_runs = warmup_runs
        self._process = psutil.Process()

    def profile(
        self,
        fn: Callable[[Any], Any],
        sample_input: Any,
        iterations: int = 50,
        backend: str = "numpy",
        quantization: str = "fp32",
        batch_size: int = 1,
        compression_ratio: float = 1.0,
    ) -> BenchmarkReport:
        for _ in range(self.warmup_runs):
            _ = fn(sample_input)

        latencies_ms: List[float] = []
        for _ in range(iterations):
            start = time.perf_counter()
            _ = fn(sample_input)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            latencies_ms.append(elapsed_ms)

        arr = np.array(latencies_ms, dtype=np.float64)
        p50 = float(np.percentile(arr, 50))
        p95 = float(np.percentile(arr, 95))
        p99 = float(np.percentile(arr, 99))
        mean_sec = max(float(np.mean(arr)) / 1000.0, 1e-9)
        throughput = round((batch_size / mean_sec), 2)
        rss_mb = round(self._process.memory_info().rss / (1024 * 1024), 2)

        return BenchmarkReport(
            backend=backend,
            quantization=quantization,
            batch_size=batch_size,
            iterations=iterations,
            latency_p50_ms=round(p50, 4),
            latency_p95_ms=round(p95, 4),
            latency_p99_ms=round(p99, 4),
            throughput_req_per_sec=throughput,
            peak_rss_mb=rss_mb,
            compression_ratio=compression_ratio,
        )
