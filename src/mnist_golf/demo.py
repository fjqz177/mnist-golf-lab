"""Interactive single-file Tkinter demo for the three original byte-golf models.

Run from the repository root:
    uv run python -m mnist_golf.demo

Draw a digit with the mouse, then click the recognize button or press Enter.
The same 28x28, 0-255 input is passed to the released 154-byte and 147-byte
Python+NumPy programs and to the released 130-byte Jelly program.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

try:
    import tkinter as tk
    import tkinter.font as tkfont
    from PIL import ImageTk
except ImportError:  # Pure preprocessing/classification tests still work without Tk.
    tk = None
    tkfont = None
    ImageTk = None

from .features import extract_features_one
from .jelly import predict_one as predict_jelly
from .models import KEY_147, KEY_154, byte_weight_matrix, predict_from_features

CANVAS_SIZE = 280
MODEL_INPUT_SIZE = 28
FIT_SIZE = 20
BRUSH_SIZE = 18

# Background keeps the black backdrop of the input at zero; PIL draws in white.
CANVAS_BG = "#020617"
CANVAS_FG = 255

BG = "#080f1c"
CARD = "#111c2e"
BORDER = "#243047"
TEXT = "#f1f5f9"
MUTED = "#94a3b8"
SUBTLE = "#cbd5e1"

_W154 = byte_weight_matrix(KEY_154)
_W147 = byte_weight_matrix(KEY_147)


def _predict_numpy(image: np.ndarray, variant: str, weights: np.ndarray) -> int:
    features = extract_features_one(image, variant)
    return int(predict_from_features(features[None, :], weights)[0])


def _predict_154(image: np.ndarray) -> int:
    return _predict_numpy(image, "154", _W154)


def _predict_147(image: np.ndarray) -> int:
    return _predict_numpy(image, "147", _W147)


@dataclass(frozen=True)
class ModelSpec:
    key: str
    bytes_label: str
    runtime_label: str
    accent: str
    predict: Callable[[np.ndarray], int]


MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        key="cranmer_154",
        bytes_label="154 字节",
        runtime_label="Python + NumPy",
        accent="#38bdf8",
        predict=_predict_154,
    ),
    ModelSpec(
        key="challenger_147",
        bytes_label="147 字节",
        runtime_label="Python + NumPy",
        accent="#c084fc",
        predict=_predict_147,
    ),
    ModelSpec(
        key="jelly_130",
        bytes_label="130 码表字节",
        runtime_label="Jelly · UTF-8 为 242 字节",
        accent="#34d399",
        predict=predict_jelly,
    ),
)


@dataclass(frozen=True)
class Prediction:
    key: str
    digit: int
    elapsed_ms: float


def classify_all(image: np.ndarray) -> list[Prediction]:
    """Run all three original models on one 28x28 uint8 image."""
    image = np.asarray(image)
    if image.shape != (MODEL_INPUT_SIZE, MODEL_INPUT_SIZE):
        raise ValueError(f"Expected a 28x28 image, got {image.shape}")
    results: list[Prediction] = []
    for spec in MODELS:
        started = time.perf_counter()
        digit = int(spec.predict(image))
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        results.append(Prediction(key=spec.key, digit=digit, elapsed_ms=elapsed_ms))
    return results


def preprocess_canvas(image: Image.Image) -> np.ndarray:
    """Convert a white-on-black drawing to a centered, MNIST-like 28x28 array.

    The stroke bounding box is cropped, scaled to fit a 20x20 box while keeping
    aspect ratio, and placed in a 28x28 black frame so its center of mass lands
    near the frame center. This mirrors the layout the models were trained on.
    """
    gray = image.convert("L")
    bbox = gray.getbbox()
    if bbox is None:
        raise ValueError("画布还是空的，请先写一个数字。")

    digit = gray.crop(bbox)
    width, height = digit.size
    scale = FIT_SIZE / max(width, height)
    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))
    digit = digit.resize((new_width, new_height), Image.Resampling.LANCZOS)

    pixels = np.asarray(digit, dtype=np.float64)
    mass = float(pixels.sum())
    if mass > 0:
        ys, xs = np.indices(pixels.shape, dtype=np.float64)
        center_x = float((xs * pixels).sum() / mass)
        center_y = float((ys * pixels).sum() / mass)
    else:
        center_x = (new_width - 1) / 2.0
        center_y = (new_height - 1) / 2.0

    target = (MODEL_INPUT_SIZE - 1) / 2.0
    offset_x = max(
        0, min(MODEL_INPUT_SIZE - new_width, round(target - center_x))
    )
    offset_y = max(
        0, min(MODEL_INPUT_SIZE - new_height, round(target - center_y))
    )

    framed = Image.new("L", (MODEL_INPUT_SIZE, MODEL_INPUT_SIZE), 0)
    framed.paste(digit, (offset_x, offset_y))
    return np.asarray(framed, dtype=np.uint8).copy()


def _pick_font(
    root: tk.Tk,
    candidates: tuple[str, ...],
    size: int,
    *,
    weight: str = "normal",
) -> tkfont.Font:
    families = set(tkfont.families(root))
    for family in candidates:
        if family in families:
            return tkfont.Font(root=root, family=family, size=size, weight=weight)
    return tkfont.Font(root=root, size=size, weight=weight)


class DemoApp:
    """Canvas, preview, and the three prediction cards."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 0)
        self._last_point: tuple[int, int] | None = None
        self._empty_photo = ImageTk.PhotoImage(
            Image.new("RGB", (112, 112), CANVAS_BG)
        )
        self._preview_photo = self._empty_photo
        self._digit_labels: dict[str, tk.Label] = {}
        self._meta_labels: dict[str, tk.Label] = {}

        root.title("MNIST 三模型手写板 · 154 / 147 / 130 字节")
        root.configure(bg=BG)
        root.geometry("1120x760")
        root.minsize(1120, 760)

        ui = _pick_font(
            root,
            ("Microsoft YaHei UI", "PingFang SC", "Noto Sans CJK SC", "Segoe UI"),
            10,
        )
        ui_bold = _pick_font(
            root,
            ("Microsoft YaHei UI", "PingFang SC", "Noto Sans CJK SC", "Segoe UI"),
            10,
            weight="bold",
        )
        title_font = _pick_font(
            root,
            ("Microsoft YaHei UI", "PingFang SC", "Noto Sans CJK SC", "Segoe UI"),
            22,
            weight="bold",
        )
        section_font = _pick_font(
            root,
            ("Microsoft YaHei UI", "PingFang SC", "Noto Sans CJK SC", "Segoe UI"),
            12,
            weight="bold",
        )
        note_font = _pick_font(
            root,
            ("Microsoft YaHei UI", "PingFang SC", "Noto Sans CJK SC", "Segoe UI"),
            10,
        )
        digit_font = _pick_font(
            root,
            ("Segoe UI Black", "Segoe UI", "Arial", "Helvetica"),
            64,
            weight="bold",
        )
        self._ui = ui
        self._ui_bold = ui_bold

        self.status_var = tk.StringVar(
            value="在左侧写一个数字，然后点击「识别」或按 Enter。"
        )

        self._build_header(title_font, ui)
        body = tk.Frame(root, bg=BG)
        body.pack(fill="both", expand=True, padx=32, pady=(8, 8))
        body.grid_columnconfigure(0, weight=0)
        body.grid_columnconfigure(1, weight=1)
        body.grid_rowconfigure(0, weight=1)
        self._build_left(body)
        self._build_right(body, section_font, note_font, digit_font)

        status = tk.Label(
            root,
            textvariable=self.status_var,
            bg=BG,
            fg=MUTED,
            font=ui,
            anchor="w",
        )
        status.pack(fill="x", padx=32, pady=(0, 16))

        root.bind("<Return>", self._on_recognize_key)
        root.bind("<KP_Enter>", self._on_recognize_key)
        root.bind("<Escape>", self._on_clear_key)
        root.focus_set()

    def _build_header(self, title_font: tkfont.Font, ui: tkfont.Font) -> None:
        header = tk.Frame(self.root, bg=BG)
        header.pack(fill="x", padx=32, pady=(24, 10))
        tk.Label(
            header,
            text="MNIST 三模型手写板",
            bg=BG,
            fg=TEXT,
            font=title_font,
            anchor="w",
        ).pack(anchor="w")
        tk.Label(
            header,
            text="154 / 147 字节 Python 程序 + 130 字节 Jelly 程序 · 同一个输入，同时预测",
            bg=BG,
            fg=MUTED,
            font=ui,
            anchor="w",
        ).pack(anchor="w", pady=(4, 0))

    def _build_left(self, parent: tk.Frame) -> None:
        left = tk.Frame(
            parent, bg=CARD, highlightbackground=BORDER, highlightthickness=1
        )
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 24))
        inner = tk.Frame(left, bg=CARD)
        inner.pack(fill="both", expand=True, padx=18, pady=16)

        tk.Label(
            inner,
            text="手写区 · 0–9",
            bg=CARD,
            fg=TEXT,
            font=self._ui_bold,
            anchor="w",
        ).pack(anchor="w", pady=(0, 10))

        self.canvas = tk.Canvas(
            inner,
            width=CANVAS_SIZE,
            height=CANVAS_SIZE,
            bg=CANVAS_BG,
            highlightthickness=1,
            highlightbackground="#334155",
            cursor="crosshair",
        )
        self.canvas.pack()
        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)

        row = tk.Frame(inner, bg=CARD)
        row.pack(fill="x", pady=(14, 0))
        self.preview_label = tk.Label(
            row,
            image=self._empty_photo,
            bg=CANVAS_BG,
            width=112,
            height=112,
            highlightthickness=1,
            highlightbackground="#334155",
        )
        self.preview_label.pack(side="left")

        side = tk.Frame(row, bg=CARD)
        side.pack(side="left", fill="both", expand=True, padx=(16, 0))
        tk.Label(
            side,
            text="模型看到的 28×28 灰度图\n白字黑底 · 自动居中缩放",
            bg=CARD,
            fg=MUTED,
            font=self._ui,
            justify="left",
            anchor="w",
        ).pack(anchor="w", pady=(0, 10))

        self._recognize_button = tk.Button(
            side,
            text="识别  (Enter)",
            command=self.recognize,
            bg="#38bdf8",
            fg="#08111f",
            activebackground="#7dd3fc",
            activeforeground="#08111f",
            relief="flat",
            bd=0,
            highlightthickness=0,
            cursor="hand2",
            takefocus=False,
            font=self._ui_bold,
            padx=12,
            pady=8,
        )
        self._recognize_button.pack(fill="x")
        tk.Button(
            side,
            text="清空  (Esc)",
            command=self.clear,
            bg="#1e293b",
            fg="#e2e8f0",
            activebackground="#334155",
            activeforeground=TEXT,
            relief="flat",
            bd=0,
            highlightthickness=0,
            cursor="hand2",
            takefocus=False,
            font=self._ui,
            padx=12,
            pady=8,
        ).pack(fill="x", pady=(8, 0))

    def _build_right(
        self,
        parent: tk.Frame,
        section_font: tkfont.Font,
        note_font: tkfont.Font,
        digit_font: tkfont.Font,
    ) -> None:
        right = tk.Frame(parent, bg=BG)
        right.grid(row=0, column=1, sticky="nsew")

        tk.Label(
            right,
            text="三个原始模型的预测",
            bg=BG,
            fg=TEXT,
            font=section_font,
            anchor="w",
        ).pack(anchor="w", pady=(0, 10))

        cards = tk.Frame(right, bg=BG)
        cards.pack(fill="x")
        for column, spec in enumerate(MODELS):
            cards.grid_columnconfigure(column, weight=1, uniform="model-card")
            card = tk.Frame(
                cards,
                bg=CARD,
                highlightbackground=BORDER,
                highlightthickness=1,
            )
            card.grid(
                row=0,
                column=column,
                sticky="nsew",
                padx=(0 if column == 0 else 12, 0),
            )
            inner = tk.Frame(card, bg=CARD)
            inner.pack(fill="both", expand=True, padx=16, pady=16)

            tk.Label(
                inner,
                text=spec.bytes_label,
                bg=CARD,
                fg=spec.accent,
                font=section_font,
                anchor="w",
            ).pack(anchor="w")
            tk.Label(
                inner,
                text=spec.runtime_label,
                bg=CARD,
                fg=MUTED,
                font=self._ui,
                anchor="w",
                justify="left",
                wraplength=168,
            ).pack(anchor="w", pady=(2, 14))

            digit_label = tk.Label(
                inner,
                text="?",
                bg=CARD,
                fg=spec.accent,
                font=digit_font,
            )
            digit_label.pack(pady=(4, 4))
            meta_label = tk.Label(
                inner,
                text="等待输入",
                bg=CARD,
                fg=MUTED,
                font=self._ui,
            )
            meta_label.pack(pady=(0, 4))
            self._digit_labels[spec.key] = digit_label
            self._meta_labels[spec.key] = meta_label

        note = tk.Frame(
            right, bg=CARD, highlightbackground=BORDER, highlightthickness=1
        )
        note.pack(fill="both", expand=True, pady=(16, 0))
        note_inner = tk.Frame(note, bg=CARD)
        note_inner.pack(fill="both", expand=True, padx=18, pady=16)
        tk.Label(
            note_inner,
            text="口径说明",
            bg=CARD,
            fg=TEXT,
            font=self._ui_bold,
            anchor="w",
        ).pack(anchor="w")
        tk.Label(
            note_inner,
            text=(
                "154 / 147 是原始 Python + NumPy 三行程序，分别使用 57 / 54 字节 key。\n"
                "130 是单独的 Jelly 码表程序，特征、权重生成方式和语言都与前两者不同；"
                "它的 130 字节是码表字节，UTF-8 文本为 242 字节。\n"
                "三个模型共享同一张 28×28、0–255 的输入，本页不会修改任何原始程序。"
            ),
            bg=CARD,
            fg=SUBTLE,
            font=note_font,
            justify="left",
            anchor="w",
            wraplength=560,
        ).pack(anchor="w", pady=(8, 0))

    # ------------------------------------------------------------------ drawing
    def _clamp(self, value: int) -> int:
        return max(0, min(CANVAS_SIZE - 1, value))

    def _event_point(self, event: tk.Event) -> tuple[int, int]:
        return self._clamp(int(event.x)), self._clamp(int(event.y))

    def _reset_results(self) -> None:
        for spec in MODELS:
            self._digit_labels[spec.key].configure(text="?")
            self._meta_labels[spec.key].configure(text="等待识别")

    def _on_press(self, event: tk.Event) -> None:
        point = self._event_point(event)
        radius = BRUSH_SIZE / 2.0
        self.canvas.create_oval(
            point[0] - radius,
            point[1] - radius,
            point[0] + radius,
            point[1] + radius,
            fill="white",
            outline="white",
        )
        ImageDraw.Draw(self.image).ellipse(
            (
                point[0] - radius,
                point[1] - radius,
                point[0] + radius,
                point[1] + radius,
            ),
            fill=CANVAS_FG,
        )
        self._last_point = point
        self._reset_results()
        self.status_var.set("正在书写…… 松开鼠标后点击「识别」或按 Enter。")

    def _on_drag(self, event: tk.Event) -> None:
        point = self._event_point(event)
        if self._last_point is None:
            self._on_press(event)
            return
        self.canvas.create_line(
            self._last_point[0],
            self._last_point[1],
            point[0],
            point[1],
            fill="white",
            width=BRUSH_SIZE,
            capstyle=tk.ROUND,
            joinstyle=tk.ROUND,
        )
        ImageDraw.Draw(self.image).line(
            [self._last_point, point],
            fill=CANVAS_FG,
            width=BRUSH_SIZE,
            joint="curve",
        )
        self._last_point = point
        self._reset_results()

    def _on_release(self, event: tk.Event) -> None:
        self._last_point = None
        self._update_preview()
        self.status_var.set("输入已更新；点击「识别」或按 Enter 查看三个模型的预测。")

    def _update_preview(self) -> None:
        try:
            model_input = preprocess_canvas(self.image)
        except ValueError:
            self._preview_photo = self._empty_photo
            self.preview_label.configure(image=self._preview_photo)
            return
        preview = Image.fromarray(model_input, mode="L").resize(
            (112, 112), Image.Resampling.NEAREST
        )
        self._preview_photo = ImageTk.PhotoImage(preview)
        self.preview_label.configure(image=self._preview_photo)

    # ------------------------------------------------------------------ actions
    def clear(self) -> None:
        self.canvas.delete("all")
        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 0)
        self._last_point = None
        self._preview_photo = self._empty_photo
        self.preview_label.configure(image=self._preview_photo)
        self._reset_results()
        self.status_var.set("已清空。请在左侧写一个数字，然后点击「识别」或按 Enter。")
        self.root.focus_set()

    def recognize(self) -> None:
        try:
            model_input = preprocess_canvas(self.image)
        except ValueError as exc:
            self._reset_results()
            self.status_var.set(str(exc))
            return

        self._update_preview()
        try:
            predictions = classify_all(model_input)
        except Exception as exc:  # Keep the window usable if a model errors.
            self._reset_results()
            self.status_var.set(f"识别出错：{exc}")
            return

        by_key = {prediction.key: prediction for prediction in predictions}
        for spec in MODELS:
            prediction = by_key[spec.key]
            self._digit_labels[spec.key].configure(text=str(prediction.digit))
            self._meta_labels[spec.key].configure(
                text=f"{prediction.elapsed_ms:.1f} ms"
            )
        digits = [by_key[spec.key].digit for spec in MODELS]
        summary = " · ".join(
            f"{spec.bytes_label.split()[0]} → {by_key[spec.key].digit}"
            for spec in MODELS
        )
        if len(set(digits)) == 1:
            self.status_var.set(f"识别完成：三个模型一致预测 {digits[0]}（{summary}）")
        else:
            self.status_var.set(f"识别完成：{summary}")

    def _on_recognize_key(self, event: tk.Event) -> str:
        self.recognize()
        return "break"

    def _on_clear_key(self, event: tk.Event) -> str:
        self.clear()
        return "break"


def main() -> None:
    if tk is None or tkfont is None or ImageTk is None:
        raise SystemExit("无法启动图形界面：当前 Python 未包含 tkinter。")
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise SystemExit(
            "无法启动图形界面：请在带桌面环境的系统中运行，并确认 Python 包含 tkinter。"
        ) from exc
    DemoApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
