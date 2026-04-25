from __future__ import annotations

import itertools
import json
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

import numpy as np

from .trainer import TrainConfig, Trainer


def grid_search(space: dict[str, Iterable], output_path: str = "search_results.json") -> list[dict[str, object]]:
    keys = list(space.keys())
    results: list[dict[str, object]] = []

    for values in itertools.product(*(space[key] for key in keys)):
        overrides = dict(zip(keys, values, strict=True))
        config = TrainConfig(**overrides)
        print(f"Running config: {overrides}")
        trainer = Trainer(config)
        history = trainer.train()
        results.append(
            {
                "config": {**asdict(config), "hidden_dims": list(config.hidden_dims)},
                "best_val_accuracy": history["best_val_accuracy"],
                "checkpoint": history["best_checkpoint"],
            }
        )

    results.sort(key=lambda item: item["best_val_accuracy"], reverse=True)
    Path(output_path).write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def random_search(
    space: dict[str, list],
    trials: int,
    output_path: str = "search_results.json",
    seed: int = 42,
) -> list[dict[str, object]]:
    rng = np.random.default_rng(seed)
    results: list[dict[str, object]] = []

    for _ in range(trials):
        overrides = {key: values[int(rng.integers(0, len(values)))] for key, values in space.items()}
        config = TrainConfig(**overrides)
        print(f"Running config: {overrides}")
        trainer = Trainer(config)
        history = trainer.train()
        results.append(
            {
                "config": {**asdict(config), "hidden_dims": list(config.hidden_dims)},
                "best_val_accuracy": history["best_val_accuracy"],
                "checkpoint": history["best_checkpoint"],
            }
        )

    results.sort(key=lambda item: item["best_val_accuracy"], reverse=True)
    Path(output_path).write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results
