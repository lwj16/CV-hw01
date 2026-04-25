from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .autograd import Tensor, cross_entropy, l2_penalty
from .data import BatchIterator, FashionMNISTDataModule
from .evaluate import confusion_matrix, evaluate_loss_and_accuracy
from .model import MLPClassifier, MLPConfig
from .optim import InverseLRScheduler, SGD


@dataclass
class TrainConfig:
    hidden_dims: tuple[int, int] = (256, 128)
    activation: str = "relu"
    batch_size: int = 128
    epochs: int = 20
    learning_rate: float = 0.05
    lr_decay: float = 0.02
    weight_decay: float = 1e-4
    validation_ratio: float = 0.1
    seed: int = 42
    data_dir: str = "data"
    checkpoint_dir: str = "checkpoints"


class Trainer:
    def __init__(self, config: TrainConfig) -> None:
        self.config = config
        self.data = FashionMNISTDataModule(
            data_dir=config.data_dir,
            validation_ratio=config.validation_ratio,
            seed=config.seed,
        )
        self.data.setup()
        model_config = MLPConfig(hidden_dims=config.hidden_dims, activation=config.activation, seed=config.seed)
        self.model = MLPClassifier(model_config)
        self.optimizer = SGD(self.model.parameters(), lr=config.learning_rate)
        self.scheduler = InverseLRScheduler(self.optimizer, config.learning_rate, config.lr_decay)
        run_name = self._build_run_name()
        self.best_checkpoint = Path(config.checkpoint_dir) / run_name / "best_model.npz"
        self.best_meta_path = Path(config.checkpoint_dir) / run_name / "best_model.json"
        self.best_checkpoint.parent.mkdir(parents=True, exist_ok=True)

    def _build_run_name(self) -> str:
        hidden = "x".join(str(dim) for dim in self.config.hidden_dims)
        lr = str(self.config.learning_rate).replace(".", "p")
        wd = str(self.config.weight_decay).replace(".", "p")
        decay = str(self.config.lr_decay).replace(".", "p")
        return (
            f"h{hidden}_{self.config.activation}_lr{lr}_wd{wd}_decay{decay}_seed{self.config.seed}"
        )

    def _run_epoch(self, data_loader: BatchIterator) -> float:
        losses: list[float] = []
        for batch_x, batch_y in data_loader:
            self.optimizer.zero_grad()
            logits = self.model(batch_x)
            data_loss = cross_entropy(logits, batch_y)
            reg_loss = l2_penalty(self.model.parameters(), self.config.weight_decay)
            loss = data_loss + reg_loss
            loss.backward()
            self.optimizer.step()
            losses.append(float(loss.data))
        return float(np.mean(losses))

    def evaluate_split(self, data_loader: BatchIterator) -> tuple[float, float, np.ndarray]:
        loss, accuracy, predictions, labels = evaluate_loss_and_accuracy(self.model, data_loader)
        return loss, accuracy, confusion_matrix(predictions, labels)

    def save_checkpoint(self, validation_accuracy: float, epoch: int) -> None:
        np.savez(self.best_checkpoint, **self.model.state_dict())
        metadata = {
            "epoch": epoch,
            "validation_accuracy": validation_accuracy,
            "train_config": self._serialize_config(),
        }
        self.best_meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    def _serialize_config(self) -> dict[str, object]:
        config_dict = asdict(self.config)
        config_dict["hidden_dims"] = list(self.config.hidden_dims)
        return config_dict

    def train(self) -> dict[str, list[float] | float | str]:
        history = {
            "train_loss": [],
            "val_loss": [],
            "val_accuracy": [],
            "learning_rate": [],
            "best_val_accuracy": 0.0,
            "best_checkpoint": str(self.best_checkpoint),
            "train_config": self._serialize_config(),
        }
        best_val_accuracy = -np.inf

        for epoch in range(1, self.config.epochs + 1):
            current_lr = self.scheduler.step(epoch - 1)
            train_loss = self._run_epoch(self.data.train_loader(self.config.batch_size))
            val_loss, val_accuracy, _ = self.evaluate_split(self.data.validation_loader(self.config.batch_size))

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["val_accuracy"].append(val_accuracy)
            history["learning_rate"].append(current_lr)

            if val_accuracy > best_val_accuracy:
                best_val_accuracy = val_accuracy
                history["best_val_accuracy"] = val_accuracy
                self.save_checkpoint(val_accuracy, epoch)

            print(
                f"Epoch {epoch:02d}/{self.config.epochs} | "
                f"lr={current_lr:.5f} | train_loss={train_loss:.4f} | "
                f"val_loss={val_loss:.4f} | val_acc={val_accuracy:.4f}"
            )

        return history

    def load_best_model(self) -> None:
        state_dict = np.load(self.best_checkpoint, allow_pickle=False)
        self.model.load_state_dict({key: state_dict[key] for key in state_dict.files})

    def test_best_model(self) -> tuple[float, np.ndarray]:
        self.load_best_model()
        _, accuracy, matrix = self.evaluate_split(self.data.test_loader(self.config.batch_size))
        return accuracy, matrix
