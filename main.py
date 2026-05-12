"""
BP 神经网络演示：三选一目标函数、可配置隐层、Tkinter 界面、训练后无限次验证、曲线图保存。
"""

from __future__ import annotations

import threading
import tkinter as tk
from tkinter import messagebox, ttk
from pathlib import Path

import numpy as np

from datasets import DatasetBundle, dataset_sin, dataset_square, dataset_sum
from mlp import MLP
from plotting import save_training_plots

ROOT = Path(__file__).resolve().parent


def parse_hidden(s: str) -> list[int]:
    s = s.strip()
    if not s:
        return [12]
    parts = [p.strip() for p in s.replace("，", ",").split(",") if p.strip()]
    sizes = [int(p) for p in parts]
    if any(n <= 0 for n in sizes):
        raise ValueError("隐层神经元个数必须为正整数。")
    return sizes


class BPApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("BP 神经网络 · 函数拟合")
        self.geometry("560x720")
        self.minsize(520, 640)
        self.configure(bg="#eef2f7")

        self._model: MLP | None = None
        self._input_dim: int = 1
        self._target_label: str = ""
        self._plots_dir: Path | None = None
        self._train_busy = False

        self._build_style()
        self._build_ui()

    def _build_style(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TFrame", background="#eef2f7")
        style.configure("Card.TFrame", background="#ffffff")
        style.configure("TLabel", background="#eef2f7", foreground="#1e293b", font=("SF Pro Text", 11))
        style.configure("Card.TLabel", background="#ffffff", foreground="#334155", font=("SF Pro Text", 11))
        style.configure("Title.TLabel", font=("SF Pro Text", 16, "bold"), foreground="#0f172a")
        style.configure("Sub.TLabel", foreground="#64748b", font=("SF Pro Text", 10))
        style.configure("TButton", padding=8, font=("SF Pro Text", 11))
        style.configure("Accent.TButton", font=("SF Pro Text", 11, "bold"))
        style.map("Accent.TButton", background=[("active", "#1d4ed8")])

    def _card(self, parent: tk.Widget, title: str) -> ttk.Frame:
        """返回内容区 Frame；标题单独 pack 在外层，避免与内容区的 grid/pack 混用。"""
        outer = ttk.Frame(parent, style="TFrame")
        outer.pack(fill=tk.BOTH, expand=True, pady=(0, 12))
        inner = ttk.Frame(outer, style="Card.TFrame", padding=14)
        inner.pack(fill=tk.BOTH, expand=True)
        ttk.Label(inner, text=title, style="Title.TLabel").pack(anchor=tk.W)
        content = ttk.Frame(inner, style="Card.TFrame")
        content.pack(fill=tk.BOTH, expand=True, pady=(6, 0))
        return content

    def _build_ui(self) -> None:
        canvas = tk.Canvas(self, bg="#eef2f7", highlightthickness=0)
        scroll = ttk.Scrollbar(self, orient=tk.VERTICAL, command=canvas.yview)
        body = ttk.Frame(canvas, style="TFrame", padding=16)
        body.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        self._canvas_window = canvas.create_window((0, 0), window=body, anchor=tk.NW)

        def _on_canvas_configure(event: tk.Event) -> None:
            canvas.itemconfigure(self._canvas_window, width=event.width)

        canvas.bind("<Configure>", _on_canvas_configure)
        canvas.configure(yscrollcommand=scroll.set)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)

        def _wheel(event: tk.Event) -> None:
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        canvas.bind_all("<MouseWheel>", _wheel)

        ttk.Label(
            body,
            text="多输入单输出 · 反向传播（MSE）",
            style="Sub.TLabel",
        ).pack(anchor=tk.W)

        # 目标函数
        f_card = self._card(body, "目标函数")
        self.fn_var = tk.StringVar(value="sin")
        for val, text in (
            ("sum", "y₁ = x₁ + x₂（2 维输入）"),
            ("sin", "y₂ = sin(x)"),
            ("square", "y₃ = x²"),
        ):
            ttk.Radiobutton(f_card, text=text, value=val, variable=self.fn_var, command=self._sync_inputs_hint).pack(
                anchor=tk.W, pady=2
            )

        # 网络与数据
        p_card = self._card(body, "网络与数据")
        row = 0
        ttk.Label(p_card, text="隐层结构（逗号分隔，如 16,8）", style="Card.TLabel").grid(
            row=row, column=0, sticky=tk.W, pady=(8, 2)
        )
        self.hidden_var = tk.StringVar(value="16,12")
        ttk.Entry(p_card, textvariable=self.hidden_var, width=28).grid(row=row, column=1, sticky=tk.EW, pady=(8, 2))
        row += 1

        ttk.Label(p_card, text="学习率", style="Card.TLabel").grid(row=row, column=0, sticky=tk.W, pady=2)
        self.lr_var = tk.StringVar(value="0.05")
        ttk.Entry(p_card, textvariable=self.lr_var, width=12).grid(row=row, column=1, sticky=tk.W, pady=2)
        row += 1

        ttk.Label(p_card, text="训练轮数", style="Card.TLabel").grid(row=row, column=0, sticky=tk.W, pady=2)
        self.epochs_var = tk.StringVar(value="2000")
        ttk.Entry(p_card, textvariable=self.epochs_var, width=12).grid(row=row, column=1, sticky=tk.W, pady=2)
        row += 1

        ttk.Label(p_card, text="样本总数", style="Card.TLabel").grid(row=row, column=0, sticky=tk.W, pady=2)
        self.samples_var = tk.StringVar(value="800")
        ttk.Entry(p_card, textvariable=self.samples_var, width=12).grid(row=row, column=1, sticky=tk.W, pady=2)
        row += 1

        ttk.Label(p_card, text="训练集比例", style="Card.TLabel").grid(row=row, column=0, sticky=tk.W, pady=2)
        self.ratio_var = tk.StringVar(value="0.8")
        ttk.Entry(p_card, textvariable=self.ratio_var, width=12).grid(row=row, column=1, sticky=tk.W, pady=2)
        row += 1

        ttk.Label(p_card, text="采样区间 [a,b]（单输入）", style="Card.TLabel").grid(row=row, column=0, sticky=tk.W, pady=2)
        self.range_var = tk.StringVar(value="-3,3")
        ttk.Entry(p_card, textvariable=self.range_var, width=12).grid(row=row, column=1, sticky=tk.W, pady=2)
        row += 1

        ttk.Label(p_card, text="随机种子", style="Card.TLabel").grid(row=row, column=0, sticky=tk.W, pady=2)
        self.seed_var = tk.StringVar(value="42")
        ttk.Entry(p_card, textvariable=self.seed_var, width=12).grid(row=row, column=1, sticky=tk.W, pady=2)
        row += 1
        p_card.columnconfigure(1, weight=1)

        btn_row = ttk.Frame(body, style="TFrame")
        btn_row.pack(fill=tk.X, pady=(0, 4))
        self.train_btn = ttk.Button(btn_row, text="开始训练", style="Accent.TButton", command=self._on_train)
        self.train_btn.pack(side=tk.LEFT)

        self.status_var = tk.StringVar(value="就绪")
        ttk.Label(body, textvariable=self.status_var, style="Sub.TLabel").pack(anchor=tk.W, pady=(8, 0))

        # 验证
        v_card = self._card(body, "训练后验证（可重复任意次）")
        self.hint_var = tk.StringVar()
        self._sync_inputs_hint()
        ttk.Label(v_card, textvariable=self.hint_var, style="Card.TLabel", wraplength=480).pack(anchor=tk.W, pady=(4, 8))

        self.val_var = tk.StringVar()
        ttk.Entry(v_card, textvariable=self.val_var, width=36).pack(fill=tk.X)
        self.predict_btn = ttk.Button(v_card, text="预测", command=self._on_predict, state=tk.DISABLED)
        self.predict_btn.pack(anchor=tk.W, pady=(10, 0))
        self.out_var = tk.StringVar(value="—")
        ttk.Label(v_card, textvariable=self.out_var, style="Card.TLabel", font=("Menlo", 12)).pack(anchor=tk.W, pady=(8, 0))

        self.plots_var = tk.StringVar(value="")
        ttk.Label(body, textvariable=self.plots_var, style="Sub.TLabel", wraplength=500).pack(anchor=tk.W, pady=(12, 0))

    def _sync_inputs_hint(self) -> None:
        if self.fn_var.get() == "sum":
            self.hint_var.set("输入两个数，用英文逗号分隔，例如：1.2, -0.5")
        else:
            self.hint_var.set("输入一个数，例如：0.785")

    def _parse_range(self) -> tuple[float, float]:
        parts = self.range_var.get().replace("，", ",").split(",")
        if len(parts) != 2:
            raise ValueError("采样区间格式应为 a,b")
        return float(parts[0].strip()), float(parts[1].strip())

    def _make_dataset(self, rng: np.random.Generator) -> DatasetBundle:
        n = int(self.samples_var.get())
        ratio = float(self.ratio_var.get())
        lo, hi = self._parse_range()
        kind = self.fn_var.get()
        if kind == "sum":
            return dataset_sum(n, ratio, (lo, hi), rng)
        if kind == "sin":
            return dataset_sin(n, ratio, (lo, hi), rng)
        if kind == "square":
            return dataset_square(n, ratio, (lo, hi), rng)
        raise RuntimeError("未知目标函数")

    def _on_train(self) -> None:
        if self._train_busy:
            return
        try:
            hidden = parse_hidden(self.hidden_var.get())
            lr = float(self.lr_var.get())
            epochs = int(self.epochs_var.get())
            seed = int(self.seed_var.get())
        except ValueError as e:
            messagebox.showerror("参数错误", str(e))
            return

        self._train_busy = True
        self.train_btn.configure(state=tk.DISABLED)
        self.predict_btn.configure(state=tk.DISABLED)
        self.status_var.set("训练中…")

        def work() -> None:
            err: str | None = None
            plots_path: Path | None = None
            hist = None
            try:
                rng = np.random.default_rng(seed)
                data = self._make_dataset(rng)
                layer_sizes = [data.input_dim, *hidden, 1]
                model = MLP(layer_sizes, rng=rng)

                def on_epoch(ep: int, tr: float, te: float) -> None:
                    if ep % max(1, epochs // 20) == 0 or ep == epochs - 1:
                        msg = f"训练中… epoch {ep + 1}/{epochs}  训练MSE={tr:.6f}  测试MSE={te:.6f}"
                        self.after(0, lambda m=msg: self.status_var.set(m))

                hist = model.fit(
                    data.x_train,
                    data.y_train,
                    data.x_test,
                    data.y_test,
                    epochs=epochs,
                    learning_rate=lr,
                    on_epoch=on_epoch,
                )
                plots_path = save_training_plots(
                    ROOT,
                    hist.train_loss,
                    hist.test_loss,
                    model,
                    data.x_train,
                    data.y_train,
                    data.name,
                )
                self._model = model
                self._input_dim = data.input_dim
                self._target_label = data.name
                self._plots_dir = plots_path
            except Exception as e:  # noqa: BLE001 — 展示给用户
                err = str(e)

            def done() -> None:
                self._train_busy = False
                self.train_btn.configure(state=tk.NORMAL)
                if err:
                    self.status_var.set("训练失败")
                    messagebox.showerror("错误", err)
                elif hist is not None:
                    self.status_var.set(
                        f"完成。最终训练MSE={hist.train_loss[-1]:.6f}  测试MSE={hist.test_loss[-1]:.6f}"
                    )
                    self.predict_btn.configure(state=tk.NORMAL)
                    if plots_path is not None:
                        self.plots_var.set(f"图像已保存：{plots_path}")

            self.after(0, done)

        threading.Thread(target=work, daemon=True).start()

    def _on_predict(self) -> None:
        if self._model is None:
            messagebox.showinfo("提示", "请先完成训练。")
            return
        raw = self.val_var.get().strip()
        try:
            if self._input_dim == 2:
                parts = [p.strip() for p in raw.replace("，", ",").split(",")]
                if len(parts) != 2:
                    raise ValueError("需要两个数：x1,x2")
                vec = np.array([[float(parts[0])], [float(parts[1])]], dtype=np.float64)
            else:
                x = float(raw)
                vec = np.array([[x]], dtype=np.float64)
            raw_y = self._model.predict(vec)
            y_arr = np.asarray(raw_y, dtype=np.float64).reshape(-1)
            if y_arr.size != 1:
                raise ValueError(f"期望单点输出，得到长度 {y_arr.size}。")
            y = y_arr.item()
            self.out_var.set(f"预测值 = {y:.8f}  （目标：{self._target_label}）")
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("输入错误", str(e))


def main() -> None:
    app = BPApp()
    app.mainloop()


if __name__ == "__main__":
    main()
