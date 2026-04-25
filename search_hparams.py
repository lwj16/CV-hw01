from __future__ import annotations

import argparse

from src.search import grid_search, random_search


def parse_hidden_pairs(values: list[int]) -> list[tuple[int, int]]:
    if len(values) % 2 != 0:
        raise ValueError("Hidden dims must be provided in pairs, e.g. --hidden-dims 256 128 512 256")
    return [(values[index], values[index + 1]) for index in range(0, len(values), 2)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Hyperparameter search for Fashion-MNIST MLP.")
    parser.add_argument("--mode", choices=["grid", "random"], default="grid")
    parser.add_argument("--learning-rates", type=float, nargs="+", default=[0.05, 0.02])
    parser.add_argument("--weight-decays", type=float, nargs="+", default=[1e-4, 5e-4])
    parser.add_argument("--activations", type=str, nargs="+", default=["relu", "tanh"])
    parser.add_argument("--hidden-dims", type=int, nargs="+", default=[256, 128, 512, 256])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr-decay", type=float, default=0.02)
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints/search")
    parser.add_argument("--trials", type=int, default=4)
    parser.add_argument("--output-path", type=str, default="search_results.json")
    args = parser.parse_args()

    hidden_options = parse_hidden_pairs(args.hidden_dims)
    space = {
        "hidden_dims": hidden_options,
        "activation": args.activations,
        "learning_rate": args.learning_rates,
        "weight_decay": args.weight_decays,
        "epochs": [args.epochs],
        "batch_size": [args.batch_size],
        "lr_decay": [args.lr_decay],
        "validation_ratio": [args.validation_ratio],
        "seed": [args.seed],
        "data_dir": [args.data_dir],
        "checkpoint_dir": [args.checkpoint_dir],
    }

    if args.mode == "grid":
        results = grid_search(space, output_path=args.output_path)
    else:
        random_space = {key: list(value) for key, value in space.items()}
        results = random_search(random_space, trials=args.trials, output_path=args.output_path, seed=args.seed)

    print("Top configurations:")
    for result in results[: min(5, len(results))]:
        print(result)


if __name__ == "__main__":
    main()
