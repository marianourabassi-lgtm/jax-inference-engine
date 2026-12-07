from dataclasses import dataclass
from typing import Optional
import numpy as np

from .backends import resolve_backend, BaseBackend
from .quantizer import DynamicQuantizer, QuantizationMode
from .profiler import LatencyProfiler, BenchmarkReport


@dataclass
class EngineConfig:
    input_dim: int = 512
    hidden_dim: int = 512
    backend: str = "auto"
    quantization: QuantizationMode = QuantizationMode.INT8_DYNAMIC
    warmup_runs: int = 5
    seed: int = 42


@dataclass
class InferenceResult:
    output: np.ndarray
    active_backend: str
    quantization: str
    compression_ratio: float


class InferenceEngine:
    """Unified inference engine supporting quantized weights and latency profiling."""

    def __init__(self, config: Optional[EngineConfig] = None) -> None:
        self.config = config or EngineConfig()
        rng = np.random.default_rng(self.config.seed)

        self._raw_weights = rng.standard_normal(
            (self.config.input_dim, self.config.hidden_dim)
        ).astype(np.float32) * 0.02
        self._bias = np.zeros((self.config.hidden_dim,), dtype=np.float32)

        self._backend: BaseBackend = resolve_backend(self.config.backend)
        self._q_weights, self._scales = DynamicQuantizer.quantize_weights(
            self._raw_weights, self.config.quantization
        )
        self._compression_ratio = DynamicQuantizer.compression_ratio(
            self._raw_weights, self._q_weights
        )
        self._profiler = LatencyProfiler(warmup_runs=self.config.warmup_runs)

    @property
    def active_backend_name(self) -> str:
        return self._backend.name

    def predict(self, inputs: np.ndarray) -> InferenceResult:
        if inputs.shape[-1] != self.config.input_dim:
            raise ValueError(
                f"Expected last dimension {self.config.input_dim}, got {inputs.shape[-1]}"
            )
        effective_weights = DynamicQuantizer.dequantize_weights(
            self._q_weights, self._scales, self.config.quantization
        )
        out = self._backend.forward(inputs, effective_weights, self._bias)
        return InferenceResult(
            output=out,
            active_backend=self._backend.name,
            quantization=self.config.quantization.value,
            compression_ratio=self._compression_ratio,
        )

    def benchmark(self, batch_size: int = 32, iterations: int = 50) -> BenchmarkReport:
        rng = np.random.default_rng(self.config.seed + 1)
        sample = rng.standard_normal((batch_size, self.config.input_dim)).astype(np.float32)

        def _run_step(x: np.ndarray) -> np.ndarray:
            return self.predict(x).output

        return self._profiler.profile(
            fn=_run_step,
            sample_input=sample,
            iterations=iterations,
            backend=self._backend.name,
            quantization=self.config.quantization.value,
            batch_size=batch_size,
            compression_ratio=self._compression_ratio,
        )
