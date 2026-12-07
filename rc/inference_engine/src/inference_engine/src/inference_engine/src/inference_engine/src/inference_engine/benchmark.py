import argparse
import json
from typing import List
from inference_engine import EngineConfig, InferenceEngine, QuantizationMode


def run_suite(backend: str, batch_size: int, iterations: int) -> List[dict]:
    modes = [
        QuantizationMode.FP32,
        QuantizationMode.FP16,
        QuantizationMode.INT8_DYNAMIC,
    ]
    results = []
    for mode in modes:
        cfg = EngineConfig(
            input_dim=512,
            hidden_dim=512,
            backend=backend,
            quantization=mode,
            warmup_runs=5,
        )
        engine = InferenceEngine(cfg)
        report = engine.benchmark(batch_size=batch_size, iterations=iterations)
        results.append(report.to_dict())
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run inference & quantization benchmarks.")
    parser.add_argument("--backend", type=str, default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--iterations", type=int, default=50)
    args = parser.parse_args()

    rows = run_suite(
        backend=args.backend,
        batch_size=args.batch_size,
        iterations=args.iterations,
    )
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
