from abc import ABC, abstractmethod
import numpy as np

try:
    import jax
    import jax.numpy as jnp

    HAS_JAX = True
except ImportError:
    HAS_JAX = False

try:
    import torch

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class BaseBackend(ABC):
    name: str

    @abstractmethod
    def forward(self, x: np.ndarray, weights: np.ndarray, bias: np.ndarray) -> np.ndarray:
        """Runs a single linear projection + non-linearity pass."""


class NumPyBackend(BaseBackend):
    name = "numpy"

    def forward(self, x: np.ndarray, weights: np.ndarray, bias: np.ndarray) -> np.ndarray:
        out = x.astype(np.float32) @ weights.astype(np.float32) + bias.astype(np.float32)
        return np.maximum(out, 0.0)


class PyTorchBackend(BaseBackend):
    name = "pytorch"

    def __init__(self, device: str = "cpu") -> None:
        if not HAS_TORCH:
            raise RuntimeError("PyTorch is not installed in the current environment.")
        self.device = torch.device(device)

    def forward(self, x: np.ndarray, weights: np.ndarray, bias: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            tx = torch.from_numpy(x.astype(np.float32)).to(self.device)
            tw = torch.from_numpy(weights.astype(np.float32)).to(self.device)
            tb = torch.from_numpy(bias.astype(np.float32)).to(self.device)
            out = torch.relu(tx @ tw + tb)
            return out.cpu().numpy()


class JaxBackend(BaseBackend):
    name = "jax-xla"

    def __init__(self) -> None:
        if not HAS_JAX:
            raise RuntimeError("JAX is not installed in the current environment.")
        self._compiled_step = jax.jit(self._step)

    @staticmethod
    def _step(x: "jnp.ndarray", w: "jnp.ndarray", b: "jnp.ndarray") -> "jnp.ndarray":
        return jax.nn.relu(x @ w + b)

    def forward(self, x: np.ndarray, weights: np.ndarray, bias: np.ndarray) -> np.ndarray:
        res = self._compiled_step(
            jnp.asarray(x, dtype=jnp.float32),
            jnp.asarray(weights, dtype=jnp.float32),
            jnp.asarray(bias, dtype=jnp.float32),
        )
        return np.asarray(res)


def resolve_backend(preferred: str = "auto") -> BaseBackend:
    choice = preferred.lower()
    if choice == "jax":
        return JaxBackend()
    if choice == "pytorch":
        return PyTorchBackend()
    if choice == "numpy":
        return NumPyBackend()
    if choice == "auto":
        if HAS_JAX:
            return JaxBackend()
        if HAS_TORCH:
            return PyTorchBackend()
        return NumPyBackend()
    raise ValueError(f"Unknown backend: {preferred}")
