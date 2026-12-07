# jax-inference-engine

A modular AI inference and weight-quantization benchmarking engine designed to evaluate execution backends (**JAX / XLA**, **PyTorch**, and **NumPy**) with percentile latency telemetry (`P50`, `P95`, `P99`), throughput metrics, and memory profiling.

## Architecture Overview

- **`src/inference_engine/core.py`**: Unified `InferenceEngine` orchestrating model weights, quantization lifecycle, backend execution, and benchmark reporting.
- **`src/inference_engine/backends.py`**: Pluggable backend abstraction (`BaseBackend`) with JIT-compiled **JAX (XLA)** execution, **PyTorch** inference mode, and a deterministic **NumPy** fallback.
- **`src/inference_engine/quantizer.py`**: Per-channel symmetric dynamic quantization (`FP32`, `FP16`, `INT8_DYNAMIC`) with weight dequantization and compression ratio calculation.
- **`src/inference_engine/profiler.py`**: Warmup-aware latency percentile profiler (`P50`, `P95`, `P99`), request throughput estimator, and RSS memory tracker (`psutil`).
- **`benchmark.py`**: CLI runner for comparing quantization modes across batch sizes and iteration counts.
- **`tests/test_engine.py`**: Automated unit and benchmark verification suite integrated with GitHub Actions CI.

## Quick Start

```bash
pip install -r requirements.txt
pip install -e .
pytest -v
python benchmark.py --backend auto --batch-size 32 --iterations 50
