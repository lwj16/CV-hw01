from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .autograd import Tensor


def _xavier_uniform(in_dim: int, out_dim: int, rng: np.random.Generator) -> np.ndarray:
    limit = np.sqrt(6.0 / (in_dim + out_dim))
    return rng.uniform(-limit, limit, size=(in_dim, out_dim)).astype(np.float32)


class Module:
    def parameters(self) -> list[Tensor]:
        params: list[Tensor] = []
        for value in self.__dict__.values():
            if isinstance(value, Tensor):
                params.append(value)
            elif isinstance(value, Module):
                params.extend(value.parameters())
            elif isinstance(value, list):
                for item in value:
                    if isinstance(item, Module):
                        params.extend(item.parameters())
        return params

    def zero_grad(self) -> None:
        for parameter in self.parameters():
            parameter.zero_grad()


class Linear(Module):
    def __init__(self, in_dim: int, out_dim: int, rng: np.random.Generator) -> None:
        self.weight = Tensor(_xavier_uniform(in_dim, out_dim, rng), requires_grad=True)
        self.bias = Tensor(np.zeros((1, out_dim), dtype=np.float32), requires_grad=True)

    def __call__(self, inputs: Tensor) -> Tensor:
        return inputs @ self.weight + self.bias


@dataclass
class MLPConfig:
    input_dim: int = 784
    hidden_dims: tuple[int, int] = (256, 128)
    output_dim: int = 10
    activation: str = "relu"
    seed: int = 42


class MLPClassifier(Module):
    def __init__(self, config: MLPConfig) -> None:
        self.config = config
        rng = np.random.default_rng(config.seed)
        h1, h2 = config.hidden_dims
        self.layers = [
            Linear(config.input_dim, h1, rng),
            Linear(h1, h2, rng),
            Linear(h2, config.output_dim, rng),
        ]

    def _activate(self, tensor: Tensor) -> Tensor:
        activation = self.config.activation.lower()
        if activation == "relu":
            return tensor.relu()
        if activation == "sigmoid":
            return tensor.sigmoid()
        if activation == "tanh":
            return tensor.tanh()
        raise ValueError(f"Unsupported activation: {self.config.activation}")

    def __call__(self, inputs: np.ndarray | Tensor) -> Tensor:
        x = inputs if isinstance(inputs, Tensor) else Tensor(inputs)
        x = self._activate(self.layers[0](x))
        x = self._activate(self.layers[1](x))
        return self.layers[2](x)

    def state_dict(self) -> dict[str, np.ndarray]:
        return {
            "layer0.weight": self.layers[0].weight.data.copy(),
            "layer0.bias": self.layers[0].bias.data.copy(),
            "layer1.weight": self.layers[1].weight.data.copy(),
            "layer1.bias": self.layers[1].bias.data.copy(),
            "layer2.weight": self.layers[2].weight.data.copy(),
            "layer2.bias": self.layers[2].bias.data.copy(),
        }

    def load_state_dict(self, state_dict: dict[str, np.ndarray]) -> None:
        self.layers[0].weight.data[...] = state_dict["layer0.weight"]
        self.layers[0].bias.data[...] = state_dict["layer0.bias"]
        self.layers[1].weight.data[...] = state_dict["layer1.weight"]
        self.layers[1].bias.data[...] = state_dict["layer1.bias"]
        self.layers[2].weight.data[...] = state_dict["layer2.weight"]
        self.layers[2].bias.data[...] = state_dict["layer2.bias"]
