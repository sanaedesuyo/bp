"""
通用多层感知机（单隐层或多隐层），多输入单输出，反向传播训练。
隐藏层默认 tanh，输出层线性，损失为均方误差（MSE）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


def _tanh(z: np.ndarray) -> np.ndarray:
    return np.tanh(z)


def _tanh_grad(a: np.ndarray) -> np.ndarray:
    return 1.0 - a**2


@dataclass
class TrainHistory:
    """记录每个 epoch 的训练 / 测试损失，供绘图使用。"""

    train_loss: list[float]
    test_loss: list[float]


class MLP:
    """
    全连接 MLP：结构由 layer_sizes 指定，例如 [2, 16, 8, 1] 表示 2 输入、两层隐层 16/8、1 输出。
    """

    def __init__(
        self,
        layer_sizes: list[int],
        rng: np.random.Generator | None = None,
    ) -> None:
        if len(layer_sizes) < 2:
            raise ValueError("至少需要输入层与输出层两层。")
        self.layer_sizes = list(layer_sizes)
        self.rng = rng or np.random.default_rng()
        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        self._init_parameters()

    def _init_parameters(self) -> None:
        self.weights.clear()
        self.biases.clear()
        for i in range(len(self.layer_sizes) - 1):
            n_in, n_out = self.layer_sizes[i], self.layer_sizes[i + 1]
            # Xavier 风格缩放，利于 tanh
            limit = np.sqrt(6.0 / (n_in + n_out))
            w = self.rng.uniform(-limit, limit, size=(n_out, n_in)).astype(np.float64)
            b = np.zeros((n_out, 1), dtype=np.float64)
            self.weights.append(w)
            self.biases.append(b)

    def forward(self, x_batch: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """
        x_batch: (n_features, batch)
        返回每层的激活 a（含输入层）与预激活 z（z[0] 未使用，占位与索引对齐）。
        """
        activations: list[np.ndarray] = [x_batch]
        zs: list[np.ndarray] = [np.zeros_like(x_batch)]  # 占位
        a = x_batch
        L = len(self.weights)
        for layer in range(L):
            z = self.weights[layer] @ a + self.biases[layer]
            zs.append(z)
            if layer < L - 1:
                a = _tanh(z)
            else:
                a = z  # 线性输出
            activations.append(a)
        return activations, zs

    def predict(self, x: np.ndarray) -> np.ndarray:
        """
        x: (n_features,) 或 (n_features, batch)
        返回 (1,) 或 (1, batch)
        """
        x = np.atleast_2d(x)
        if x.shape[0] != self.layer_sizes[0]:
            if x.shape[1] == self.layer_sizes[0]:
                x = x.T
            else:
                raise ValueError(
                    f"输入维数应为 {self.layer_sizes[0]}，收到形状 {x.shape}。"
                )
        activations, _ = self.forward(x)
        return activations[-1].flatten()

    def _mse_grad_output(self, y_hat: np.ndarray, y: np.ndarray) -> np.ndarray:
        batch = y_hat.shape[1]
        return (y_hat - y) / max(batch, 1)

    def train_epoch(
        self,
        x: np.ndarray,
        y: np.ndarray,
        learning_rate: float,
    ) -> float:
        """单轮全批量梯度下降，x: (n_in, n_samples), y: (1, n_samples)。返回该轮 MSE。"""
        activations, zs = self.forward(x)
        y_hat = activations[-1]
        loss = float(np.mean(0.5 * (y_hat - y) ** 2))

        batch = y.shape[1]
        deltas: list[np.ndarray | None] = [None] * len(self.weights)
        # 输出层 delta
        deltas[-1] = self._mse_grad_output(y_hat, y)
        for layer in range(len(self.weights) - 2, -1, -1):
            sp = _tanh_grad(activations[layer + 1])
            deltas[layer] = (self.weights[layer + 1].T @ deltas[layer + 1]) * sp

        for layer in range(len(self.weights)):
            d_w = deltas[layer] @ activations[layer].T
            d_b = np.sum(deltas[layer], axis=1, keepdims=True)
            self.weights[layer] -= learning_rate * d_w
            self.biases[layer] -= learning_rate * d_b

        return loss

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_test: np.ndarray,
        y_test: np.ndarray,
        epochs: int,
        learning_rate: float,
        on_epoch: Callable[[int, float, float], None] | None = None,
    ) -> TrainHistory:
        """
        x_train / x_test: (n_samples, n_in)
        y_train / y_test: (n_samples,) 或 (n_samples, 1)
        """
        x_train = np.asarray(x_train, dtype=np.float64)
        y_train = np.asarray(y_train, dtype=np.float64).reshape(-1, 1)
        x_test = np.asarray(x_test, dtype=np.float64)
        y_test = np.asarray(y_test, dtype=np.float64).reshape(-1, 1)

        x_t = x_train.T
        y_t = y_train.T
        x_te = x_test.T
        y_te = y_test.T

        train_losses: list[float] = []
        test_losses: list[float] = []

        for ep in range(epochs):
            tr = self.train_epoch(x_t, y_t, learning_rate)
            activations_te, _ = self.forward(x_te)
            y_hat_te = activations_te[-1]
            te = float(np.mean(0.5 * (y_hat_te - y_te) ** 2))
            train_losses.append(tr)
            test_losses.append(te)
            if on_epoch is not None:
                on_epoch(ep, tr, te)

        return TrainHistory(train_loss=train_losses, test_loss=test_losses)
