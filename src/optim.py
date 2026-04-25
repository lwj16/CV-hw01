from __future__ import annotations

from .autograd import Tensor


class SGD:
    def __init__(self, parameters: list[Tensor], lr: float) -> None:
        self.parameters = parameters
        self.lr = lr

    def step(self) -> None:
        for parameter in self.parameters:
            if parameter.grad is None:
                continue
            parameter.data -= self.lr * parameter.grad

    def zero_grad(self) -> None:
        for parameter in self.parameters:
            parameter.zero_grad()


class InverseLRScheduler:
    def __init__(self, optimizer: SGD, initial_lr: float, decay: float) -> None:
        self.optimizer = optimizer
        self.initial_lr = initial_lr
        self.decay = decay

    def step(self, epoch: int) -> float:
        self.optimizer.lr = self.initial_lr / (1.0 + self.decay * epoch)
        return self.optimizer.lr
