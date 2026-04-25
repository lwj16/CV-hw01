from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.evaluate import format_confusion_matrix
from src.trainer import TrainConfig, Trainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a NumPy MLP on Fashion-MNIST.")
    parser.add_argument("--hidden-dims", type=int, nargs=2, default=[256, 128])
    parser.add_argument("--activation", type=str, choices=["relu", "sigmoid", "tanh"], default="relu")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--lr-decay", type=float, default=0.02)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--history-path", type=str, default="training_history.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = TrainConfig(
        hidden_dims=tuple(args.hidden_dims),
        activation=args.activation,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        lr_decay=args.lr_decay,
        weight_decay=args.weight_decay,
        validation_ratio=args.validation_ratio,
        seed=args.seed,
        data_dir=args.data_dir,
        checkpoint_dir=args.checkpoint_dir,
    )
    trainer = Trainer(config)
    history = trainer.train()
    test_accuracy, matrix = trainer.test_best_model()
    history["test_accuracy"] = test_accuracy
    history["test_confusion_matrix"] = matrix.tolist()
    Path(args.history_path).write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Best checkpoint: {history['best_checkpoint']}")
    print(f"Test accuracy: {test_accuracy:.4f}")
    print("Confusion matrix:")
    print(format_confusion_matrix(matrix))


if __name__ == "__main__":
    main()
