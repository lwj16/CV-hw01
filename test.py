from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data import FashionMNISTDataModule
from src.evaluate import format_confusion_matrix, load_checkpoint, predict, accuracy_score, confusion_matrix
from src.model import MLPClassifier, MLPConfig


def resolve_model_config(
    checkpoint_path: str,
    hidden_dims: list[int] | None,
    activation: str | None,
    seed: int,
) -> MLPConfig:
    if hidden_dims is not None and activation is not None:
        return MLPConfig(hidden_dims=tuple(hidden_dims), activation=activation, seed=seed)

    metadata_path = Path(checkpoint_path).with_suffix(".json")
    if not metadata_path.exists():
        raise ValueError("Missing model metadata. Provide --hidden-dims and --activation explicitly.")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    train_config = metadata["train_config"]
    return MLPConfig(
        hidden_dims=tuple(train_config["hidden_dims"]),
        activation=train_config["activation"],
        seed=train_config.get("seed", seed),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained Fashion-MNIST MLP.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--hidden-dims", type=int, nargs=2)
    parser.add_argument("--activation", type=str, choices=["relu", "sigmoid", "tanh"])
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=str, default="data")
    args = parser.parse_args()

    data = FashionMNISTDataModule(
        data_dir=args.data_dir,
        validation_ratio=args.validation_ratio,
        seed=args.seed,
    )
    data.setup()
    model_config = resolve_model_config(args.checkpoint, args.hidden_dims, args.activation, args.seed)
    model = MLPClassifier(model_config)
    model.load_state_dict(load_checkpoint(args.checkpoint))

    predictions, labels = predict(model, data.test_loader(args.batch_size))
    accuracy = accuracy_score(predictions, labels)
    matrix = confusion_matrix(predictions, labels)
    print(f"Test accuracy: {accuracy:.4f}")
    print("Confusion matrix:")
    print(format_confusion_matrix(matrix))


if __name__ == "__main__":
    main()
