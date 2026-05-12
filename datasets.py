"""三种目标函数的数据生成：训练 / 测试划分。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DatasetBundle:
    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    input_dim: int
    name: str


def _make_split(
    x: np.ndarray,
    y: np.ndarray,
    train_ratio: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = x.shape[0]
    idx = rng.permutation(n)
    n_train = int(n * train_ratio)
    tr, te = idx[:n_train], idx[n_train:]
    return x[tr], y[tr], x[te], y[te]


def dataset_sum(
    n_samples: int,
    train_ratio: float,
    x_range: tuple[float, float],
    rng: np.random.Generator,
) -> DatasetBundle:
    """y = x1 + x2"""
    x1 = rng.uniform(x_range[0], x_range[1], size=(n_samples, 1))
    x2 = rng.uniform(x_range[0], x_range[1], size=(n_samples, 1))
    x = np.hstack([x1, x2])
    y = x1 + x2
    xt, yt, xe, ye = _make_split(x, y, train_ratio, rng)
    return DatasetBundle(xt, yt, xe, ye, 2, "y = x1 + x2")


def dataset_sin(
    n_samples: int,
    train_ratio: float,
    x_range: tuple[float, float],
    rng: np.random.Generator,
) -> DatasetBundle:
    """y = sin(x)"""
    x = rng.uniform(x_range[0], x_range[1], size=(n_samples, 1))
    y = np.sin(x)
    xt, yt, xe, ye = _make_split(x, y, train_ratio, rng)
    return DatasetBundle(xt, yt, xe, ye, 1, "y = sin(x)")


def dataset_square(
    n_samples: int,
    train_ratio: float,
    x_range: tuple[float, float],
    rng: np.random.Generator,
) -> DatasetBundle:
    """y = x^2"""
    x = rng.uniform(x_range[0], x_range[1], size=(n_samples, 1))
    y = x**2
    xt, yt, xe, ye = _make_split(x, y, train_ratio, rng)
    return DatasetBundle(xt, yt, xe, ye, 1, "y = x^2")
