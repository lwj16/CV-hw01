from __future__ import annotations

from typing import Callable, Iterable

import numpy as np


def _ensure_array(data: np.ndarray | float | int) -> np.ndarray:
    return np.asarray(data, dtype=np.float32)


def _sum_to_shape(grad: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    if grad.shape == shape:
        return grad

    while len(grad.shape) > len(shape):
        grad = grad.sum(axis=0)

    for axis, size in enumerate(shape):
        if size == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad


class Tensor:
    def __init__(
        self,
        data: np.ndarray | float | int,
        requires_grad: bool = False,
        _children: Iterable[Tensor] = (),
        _op: str = "",
    ) -> None:
        self.data = _ensure_array(data)
        self.requires_grad = requires_grad
        self.grad = np.zeros_like(self.data, dtype=np.float32) if requires_grad else None
        self._backward: Callable[[], None] = lambda: None
        self._prev = set(_children)
        self._op = _op

    def __repr__(self) -> str:
        return f"Tensor(shape={self.data.shape}, requires_grad={self.requires_grad})"

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    @property
    def T(self) -> Tensor:
        return self.transpose()

    def zero_grad(self) -> None:
        if self.grad is not None:
            self.grad.fill(0.0)

    def transpose(self) -> Tensor:
        out = Tensor(self.data.T, self.requires_grad, (self,), "transpose")

        def _backward() -> None:
            if self.requires_grad:
                self.grad += out.grad.T

        out._backward = _backward
        return out

    def reshape(self, *shape: int) -> Tensor:
        out = Tensor(self.data.reshape(*shape), self.requires_grad, (self,), "reshape")

        def _backward() -> None:
            if self.requires_grad:
                self.grad += out.grad.reshape(self.data.shape)

        out._backward = _backward
        return out

    def sum(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> Tensor:
        out = Tensor(self.data.sum(axis=axis, keepdims=keepdims), self.requires_grad, (self,), "sum")

        def _backward() -> None:
            if not self.requires_grad:
                return
            grad = out.grad
            if axis is None:
                grad = np.broadcast_to(grad, self.data.shape)
            else:
                axes = (axis,) if isinstance(axis, int) else axis
                expanded = grad
                if not keepdims:
                    for ax in sorted(axes):
                        expanded = np.expand_dims(expanded, ax)
                grad = np.broadcast_to(expanded, self.data.shape)
            self.grad += grad

        out._backward = _backward
        return out

    def mean(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> Tensor:
        if axis is None:
            denom = self.data.size
        elif isinstance(axis, int):
            denom = self.data.shape[axis]
        else:
            denom = np.prod([self.data.shape[ax] for ax in axis])
        return self.sum(axis=axis, keepdims=keepdims) / float(denom)

    def relu(self) -> Tensor:
        out = Tensor(np.maximum(self.data, 0.0), self.requires_grad, (self,), "relu")

        def _backward() -> None:
            if self.requires_grad:
                self.grad += (self.data > 0.0).astype(np.float32) * out.grad

        out._backward = _backward
        return out

    def sigmoid(self) -> Tensor:
        sig = 1.0 / (1.0 + np.exp(-self.data))
        out = Tensor(sig, self.requires_grad, (self,), "sigmoid")

        def _backward() -> None:
            if self.requires_grad:
                self.grad += sig * (1.0 - sig) * out.grad

        out._backward = _backward
        return out

    def tanh(self) -> Tensor:
        tanh_val = np.tanh(self.data)
        out = Tensor(tanh_val, self.requires_grad, (self,), "tanh")

        def _backward() -> None:
            if self.requires_grad:
                self.grad += (1.0 - tanh_val**2) * out.grad

        out._backward = _backward
        return out

    def log(self) -> Tensor:
        out = Tensor(np.log(self.data), self.requires_grad, (self,), "log")

        def _backward() -> None:
            if self.requires_grad:
                self.grad += out.grad / self.data

        out._backward = _backward
        return out

    def exp(self) -> Tensor:
        exp_val = np.exp(self.data)
        out = Tensor(exp_val, self.requires_grad, (self,), "exp")

        def _backward() -> None:
            if self.requires_grad:
                self.grad += exp_val * out.grad

        out._backward = _backward
        return out

    def __neg__(self) -> Tensor:
        return self * -1.0

    def __add__(self, other: Tensor | np.ndarray | float | int) -> Tensor:
        other = other if isinstance(other, Tensor) else Tensor(other)
        requires_grad = self.requires_grad or other.requires_grad
        out = Tensor(self.data + other.data, requires_grad, (self, other), "add")

        def _backward() -> None:
            if self.requires_grad:
                self.grad += _sum_to_shape(out.grad, self.data.shape)
            if other.requires_grad:
                other.grad += _sum_to_shape(out.grad, other.data.shape)

        out._backward = _backward
        return out

    def __radd__(self, other: Tensor | np.ndarray | float | int) -> Tensor:
        return self + other

    def __sub__(self, other: Tensor | np.ndarray | float | int) -> Tensor:
        return self + (-other if isinstance(other, Tensor) else -float(other))

    def __rsub__(self, other: Tensor | np.ndarray | float | int) -> Tensor:
        return (-self) + other

    def __mul__(self, other: Tensor | np.ndarray | float | int) -> Tensor:
        other = other if isinstance(other, Tensor) else Tensor(other)
        requires_grad = self.requires_grad or other.requires_grad
        out = Tensor(self.data * other.data, requires_grad, (self, other), "mul")

        def _backward() -> None:
            if self.requires_grad:
                self.grad += _sum_to_shape(other.data * out.grad, self.data.shape)
            if other.requires_grad:
                other.grad += _sum_to_shape(self.data * out.grad, other.data.shape)

        out._backward = _backward
        return out

    def __rmul__(self, other: Tensor | np.ndarray | float | int) -> Tensor:
        return self * other

    def __truediv__(self, other: Tensor | np.ndarray | float | int) -> Tensor:
        other = other if isinstance(other, Tensor) else Tensor(other)
        return self * other.pow(-1.0)

    def __rtruediv__(self, other: Tensor | np.ndarray | float | int) -> Tensor:
        other = other if isinstance(other, Tensor) else Tensor(other)
        return other / self

    def __matmul__(self, other: Tensor | np.ndarray) -> Tensor:
        other = other if isinstance(other, Tensor) else Tensor(other)
        requires_grad = self.requires_grad or other.requires_grad
        out = Tensor(self.data @ other.data, requires_grad, (self, other), "matmul")

        def _backward() -> None:
            if self.requires_grad:
                self.grad += out.grad @ other.data.T
            if other.requires_grad:
                other.grad += self.data.T @ out.grad

        out._backward = _backward
        return out

    def pow(self, exponent: float) -> Tensor:
        out = Tensor(np.power(self.data, exponent), self.requires_grad, (self,), "pow")

        def _backward() -> None:
            if self.requires_grad:
                self.grad += exponent * np.power(self.data, exponent - 1.0) * out.grad

        out._backward = _backward
        return out

    def backward(self, grad: np.ndarray | None = None) -> None:
        if not self.requires_grad:
            raise RuntimeError("Cannot call backward on a tensor that does not require gradients.")

        if grad is None:
            if self.data.size != 1:
                raise RuntimeError("grad must be specified for non-scalar outputs.")
            grad = np.ones_like(self.data, dtype=np.float32)

        topo: list[Tensor] = []
        visited: set[Tensor] = set()

        def build(node: Tensor) -> None:
            if node in visited:
                return
            visited.add(node)
            for child in node._prev:
                build(child)
            topo.append(node)

        build(self)
        self.grad = grad.astype(np.float32)

        for node in reversed(topo):
            node._backward()


def cross_entropy(logits: Tensor, targets: np.ndarray) -> Tensor:
    shifted = logits.data - logits.data.max(axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
    batch_size = targets.shape[0]
    loss_value = -np.log(probs[np.arange(batch_size), targets] + 1e-12).mean()
    out = Tensor(loss_value, logits.requires_grad, (logits,), "cross_entropy")

    def _backward() -> None:
        if not logits.requires_grad:
            return
        grad_logits = probs.copy()
        grad_logits[np.arange(batch_size), targets] -= 1.0
        grad_logits /= batch_size
        logits.grad += grad_logits * out.grad

    out._backward = _backward
    return out


def l2_penalty(parameters: Iterable[Tensor], weight_decay: float) -> Tensor:
    penalty = None
    for parameter in parameters:
        term = (parameter * parameter).sum()
        penalty = term if penalty is None else penalty + term
    if penalty is None:
        return Tensor(0.0)
    return penalty * (0.5 * weight_decay)
