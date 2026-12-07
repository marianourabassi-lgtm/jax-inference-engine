from enum import Enum
from typing import Tuple
import numpy as np


class QuantizationMode(str, Enum):
    FP32 = "fp32"
    FP16 = "fp16"
    INT8_DYNAMIC = "int8_dynamic"


class DynamicQuantizer:
    """Symmetric per-channel dynamic weight quantizer with scale calibration."""

    @staticmethod
    def quantize_weights(
        weights: np.ndarray, mode: QuantizationMode
    ) -> Tuple[np.ndarray, np.ndarray]:
        if mode == QuantizationMode.FP32:
            return weights.astype(np.float32), np.ones((1,), dtype=np.float32)

        if mode == QuantizationMode.FP16:
            return weights.astype(np.float16), np.ones((1,), dtype=np.float32)

        if mode == QuantizationMode.INT8_DYNAMIC:
            max_val = np.max(np.abs(weights), axis=0, keepdims=True)
            scales = np.where(max_val == 0, 1.0, max_val / 127.0).astype(np.float32)
            quantized = np.clip(np.round(weights / scales), -127, 127).astype(np.int8)
            return quantized, scales

        raise ValueError(f"Unsupported quantization mode: {mode}")

    @staticmethod
    def dequantize_weights(
        quantized: np.ndarray, scales: np.ndarray, mode: QuantizationMode
    ) -> np.ndarray:
        if mode in (QuantizationMode.FP32, QuantizationMode.FP16):
            return quantized.astype(np.float32)
        if mode == QuantizationMode.INT8_DYNAMIC:
            return quantized.astype(np.float32) * scales
        raise ValueError(f"Unsupported quantization mode: {mode}")

    @staticmethod
    def compression_ratio(original: np.ndarray, quantized: np.ndarray) -> float:
        return round(original.nbytes / max(quantized.nbytes, 1), 2)
