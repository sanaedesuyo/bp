"""训练 / 回想 / 泛化三张图，保存到 pics/<YYYYMMDDHHmmSS>/。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np

from mlp import MLP


def _configure_matplotlib_fonts() -> None:
    """在 macOS / Windows 上尽量选用可显示中文的无衬线字体。"""
    candidates = (
        "PingFang SC",
        "Hiragino Sans GB",
        "Songti SC",
        "Heiti SC",
        "STHeiti",
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "Arial Unicode MS",
    )
    available = {f.name for f in fm.fontManager.ttflist}
    chosen = next((c for c in candidates if c in available), None)
    if chosen:
        plt.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def _stamp_dir(root: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d%H%M%S")
    out = root / "pics" / stamp
    out.mkdir(parents=True, exist_ok=True)
    return out


def save_training_plots(
    project_root: Path,
    history_train: list[float],
    history_test: list[float],
    model: MLP,
    x_train: np.ndarray,
    y_train: np.ndarray,
    target_name: str,
) -> Path:
    """
    三张图：
    1. 训练曲线：训练集 MSE 随 epoch
    2. 回想曲线：训练集上真值 vs 预测
    3. 泛化曲线：测试集 MSE 随 epoch（与训练对照）
    """
    out_dir = _stamp_dir(project_root)
    epochs = np.arange(1, len(history_train) + 1)

    _configure_matplotlib_fonts()
    plt.rcParams.update(
        {
            "figure.facecolor": "#f8f9fb",
            "axes.facecolor": "#ffffff",
            "axes.edgecolor": "#cfd8e3",
            "axes.labelcolor": "#334155",
            "text.color": "#1e293b",
            "xtick.color": "#475569",
            "ytick.color": "#475569",
            "grid.color": "#e2e8f0",
            "grid.linestyle": "--",
            "font.size": 11,
        }
    )

    # 1. 训练曲线
    fig1, ax1 = plt.subplots(figsize=(7, 4.2), dpi=120)
    ax1.plot(epochs, history_train, color="#2563eb", linewidth=2, label="训练 MSE")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("MSE")
    ax1.set_title("训练曲线")
    ax1.legend(frameon=False)
    ax1.grid(True)
    fig1.tight_layout()
    fig1.savefig(out_dir / "training_curve.png")
    plt.close(fig1)

    # 2. 回想：训练集真值 vs 预测
    y_pred_tr = model.predict(x_train.T)
    if y_pred_tr.ndim == 0:
        y_pred_tr = np.array([float(y_pred_tr)])
    y_train_flat = y_train.reshape(-1)

    fig2, ax2 = plt.subplots(figsize=(6, 6), dpi=120)
    lim_min = float(min(y_train_flat.min(), y_pred_tr.min()))
    lim_max = float(max(y_train_flat.max(), y_pred_tr.max()))
    pad = 0.05 * (lim_max - lim_min + 1e-9)
    ax2.plot(
        [lim_min - pad, lim_max + pad],
        [lim_min - pad, lim_max + pad],
        color="#94a3b8",
        linestyle="--",
        linewidth=1.5,
        label="理想 y = 预测",
    )
    ax2.scatter(
        y_train_flat,
        y_pred_tr,
        s=22,
        alpha=0.75,
        color="#0d9488",
        edgecolors="#0f766e",
        linewidths=0.4,
        label="训练样本",
    )
    ax2.set_xlabel("真值 y")
    ax2.set_ylabel("预测值")
    ax2.set_title(f"回想曲线（训练集）\n{target_name}")
    ax2.legend(frameon=False)
    ax2.set_aspect("equal", adjustable="box")
    ax2.grid(True)
    fig2.tight_layout()
    fig2.savefig(out_dir / "recall_curve.png")
    plt.close(fig2)

    # 3. 泛化：测试损失曲线 + 可选散点（测试集真值 vs 预测）
    fig3, ax3 = plt.subplots(figsize=(7, 4.2), dpi=120)
    ax3.plot(epochs, history_test, color="#c026d3", linewidth=2, label="测试 MSE")
    ax3.plot(
        epochs,
        history_train,
        color="#64748b",
        linewidth=1.2,
        alpha=0.85,
        label="训练 MSE（对照）",
    )
    ax3.set_xlabel("Epoch")
    ax3.set_ylabel("MSE")
    ax3.set_title("泛化曲线（测试集损失随训练进程）")
    ax3.legend(frameon=False)
    ax3.grid(True)
    fig3.tight_layout()
    fig3.savefig(out_dir / "generalization_curve.png")
    plt.close(fig3)

    return out_dir
