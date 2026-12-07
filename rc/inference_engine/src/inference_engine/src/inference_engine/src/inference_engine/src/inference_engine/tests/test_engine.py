import numpy as np
import pytest
from inference_engine import (
    EngineConfig,
    InferenceEngine,
    QuantizationMode,
    DynamicQuantizer,
)


def test_predict_output_shape_and_non_negativity():
    cfg = EngineConfig(input_dim=128, hidden_dim=64, backend="numpy", quantization=QuantizationMode.FP32)
    engine = InferenceEngine(cfg)
    x = np.random.default_rng(0).standard_normal((8, 128)).astype(np.float32)
    res = engine.predict(x)

    assert res.output.shape == (8, 64)
    assert np.all(res.output >= 0.0)
    assert res.active_backend == "numpy"


def test_invalid_input_dim_raises():
    cfg = EngineConfig(input_dim=128, hidden_dim=64, backend="numpy")
    engine = InferenceEngine(cfg)
    bad_x = np.ones((4, 32), dtype=np.float32)

    with pytest.raises(ValueError):
        engine.predict(bad_x)


def test_int8_quantization_compression_ratio():
    weights = np.random.default_rng(7).standard_normal((256, 256)).astype(np.float32)
    q_w, scales = DynamicQuantizer.quantize_weights(weights, QuantizationMode.INT8_DYNAMIC)
    ratio = DynamicQuantizer.compression_ratio(weights, q_w)

    assert q_w.dtype == np.int8
    assert scales.shape == (1, 256)
    assert ratio == 4.0


def test_benchmark_report_metrics():
    cfg = EngineConfig(input_dim=64, hidden_dim=64, backend="numpy", quantization=QuantizationMode.INT8_DYNAMIC)
    engine = InferenceEngine(cfg)
    report = engine.benchmark(batch_size=16, iterations=10)

    assert report.latency_p50_ms >= 0.0
    assert report.latency_p95_ms >= report.latency_p50_ms
    assert report.throughput_req_per_sec > 0.0
    assert report.compression_ratio == 4.0
