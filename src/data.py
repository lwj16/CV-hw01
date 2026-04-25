from __future__ import annotations

import gzip
import struct
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from urllib.error import URLError

import numpy as np


BASE_URLS = [
    "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/",
    "https://fashion-mnist.s3-website.eu-central-1.amazonaws.com/",
    "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
    "https://cdn.jsdelivr.net/gh/zalandoresearch/fashion-mnist@master/data/fashion/",
    "https://fastly.jsdelivr.net/gh/zalandoresearch/fashion-mnist@master/data/fashion/",
]
NPZ_URLS = [
    "https://storage.googleapis.com/tensorflow/tf-keras-datasets/",
]
NPZ_FILE = "fashion-mnist.npz"
FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}


def _download(filename: str, destination: Path, timeout: int = 30) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    headers = {"User-Agent": "Mozilla/5.0"}

    for base_url in BASE_URLS:
        url = base_url + filename
        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response, destination.open("wb") as file:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    file.write(chunk)
            return
        except (URLError, TimeoutError, OSError) as error:
            errors.append(f"{url} -> {error}")
            if destination.exists():
                destination.unlink()

    raise RuntimeError(
        "Failed to download Fashion-MNIST automatically. "
        f"Tried mirrors for {filename}: {'; '.join(errors)}. "
        "You can also manually place the four *.gz files under the data directory."
    )


def _download_npz(destination: Path, timeout: int = 30) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "Mozilla/5.0"}
    errors: list[str] = []

    for base_url in NPZ_URLS:
        url = base_url + NPZ_FILE
        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response, destination.open("wb") as file:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    file.write(chunk)
            return
        except (URLError, TimeoutError, OSError) as error:
            errors.append(f"{url} -> {error}")
            if destination.exists():
                destination.unlink()

    raise RuntimeError(
        "Failed to download Fashion-MNIST NPZ fallback. "
        f"Tried mirrors: {'; '.join(errors)}."
    )


def _read_idx_images(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as file:
        _, count, rows, cols = struct.unpack(">IIII", file.read(16))
        data = np.frombuffer(file.read(), dtype=np.uint8)
    return data.reshape(count, rows * cols)


def _read_idx_labels(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as file:
        _, count = struct.unpack(">II", file.read(8))
        data = np.frombuffer(file.read(), dtype=np.uint8)
    return data.reshape(count)


def _load_with_retry(path: Path, filename: str, reader) -> np.ndarray:
    try:
        return reader(path)
    except (OSError, EOFError, ValueError):
        if path.exists():
            path.unlink()
        _download(filename, path)
        return reader(path)


def _load_npz_dataset(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        train_images = data["x_train"].reshape(-1, 28 * 28)
        train_labels = data["y_train"]
        test_images = data["x_test"].reshape(-1, 28 * 28)
        test_labels = data["y_test"]
    return train_images, train_labels, test_images, test_labels


def _train_validation_split(
    images: np.ndarray,
    labels: np.ndarray,
    validation_ratio: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    indices = np.arange(images.shape[0])
    rng.shuffle(indices)
    split_index = int(images.shape[0] * (1.0 - validation_ratio))
    train_idx = indices[:split_index]
    val_idx = indices[split_index:]
    return images[train_idx], labels[train_idx], images[val_idx], labels[val_idx]


@dataclass
class DatasetSplit:
    images: np.ndarray
    labels: np.ndarray


class BatchIterator:
    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        batch_size: int,
        shuffle: bool = True,
        seed: int = 42,
    ) -> None:
        self.images = images
        self.labels = labels
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed

    def __iter__(self):
        indices = np.arange(self.images.shape[0])
        if self.shuffle:
            rng = np.random.default_rng(self.seed)
            rng.shuffle(indices)
            self.seed += 1
        for start in range(0, len(indices), self.batch_size):
            batch_idx = indices[start : start + self.batch_size]
            yield self.images[batch_idx], self.labels[batch_idx]


class FashionMNISTDataModule:
    def __init__(
        self,
        data_dir: str = "data",
        validation_ratio: float = 0.1,
        normalize: bool = True,
        seed: int = 42,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.validation_ratio = validation_ratio
        self.normalize = normalize
        self.seed = seed
        self.train: DatasetSplit | None = None
        self.validation: DatasetSplit | None = None
        self.test: DatasetSplit | None = None
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None

    def prepare_data(self) -> None:
        for filename in FILES.values():
            target = self.data_dir / filename
            if not target.exists():
                _download(filename, target)

    def setup(self) -> None:
        npz_path = self.data_dir / NPZ_FILE
        try:
            if npz_path.exists():
                train_images, train_labels, test_images, test_labels = _load_npz_dataset(npz_path)
            else:
                self.prepare_data()
                train_images = _load_with_retry(
                    self.data_dir / FILES["train_images"],
                    FILES["train_images"],
                    _read_idx_images,
                )
                train_labels = _load_with_retry(
                    self.data_dir / FILES["train_labels"],
                    FILES["train_labels"],
                    _read_idx_labels,
                )
                test_images = _load_with_retry(
                    self.data_dir / FILES["test_images"],
                    FILES["test_images"],
                    _read_idx_images,
                )
                test_labels = _load_with_retry(
                    self.data_dir / FILES["test_labels"],
                    FILES["test_labels"],
                    _read_idx_labels,
                )
        except RuntimeError:
            _download_npz(npz_path)
            train_images, train_labels, test_images, test_labels = _load_npz_dataset(npz_path)

        train_images = train_images.astype(np.float32) / 255.0
        train_labels = train_labels.astype(np.int64)
        test_images = test_images.astype(np.float32) / 255.0
        test_labels = test_labels.astype(np.int64)

        train_x, train_y, val_x, val_y = _train_validation_split(
            train_images,
            train_labels,
            self.validation_ratio,
            self.seed,
        )

        if self.normalize:
            self.mean = train_x.mean(axis=0, keepdims=True)
            self.std = train_x.std(axis=0, keepdims=True) + 1e-6
            train_x = (train_x - self.mean) / self.std
            val_x = (val_x - self.mean) / self.std
            test_images = (test_images - self.mean) / self.std

        self.train = DatasetSplit(train_x, train_y)
        self.validation = DatasetSplit(val_x, val_y)
        self.test = DatasetSplit(test_images, test_labels)

    def train_loader(self, batch_size: int) -> BatchIterator:
        if self.train is None:
            raise RuntimeError("Call setup() before requesting data loaders.")
        return BatchIterator(self.train.images, self.train.labels, batch_size, shuffle=True, seed=self.seed)

    def validation_loader(self, batch_size: int) -> BatchIterator:
        if self.validation is None:
            raise RuntimeError("Call setup() before requesting data loaders.")
        return BatchIterator(self.validation.images, self.validation.labels, batch_size, shuffle=False)

    def test_loader(self, batch_size: int) -> BatchIterator:
        if self.test is None:
            raise RuntimeError("Call setup() before requesting data loaders.")
        return BatchIterator(self.test.images, self.test.labels, batch_size, shuffle=False)
