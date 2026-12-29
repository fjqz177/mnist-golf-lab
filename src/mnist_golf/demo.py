"""Live single-file Tkinter demo for the three original byte-golf models.

Run from the repository root:
    uv run python -m mnist_golf.demo

Draw a digit with the mouse; while the stroke is still being drawn, a worker
thread continuously refreshes the 28x28 preview, the three predictions, and
their ten-class probability bars. The same 28x28, 0-255 input is passed to the
released 154-byte and 147-byte Python+NumPy programs and to the released
130-byte Jelly program.
"""

from __future__ import annotations

import threading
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
from .jelly import scores_one as jelly_scores
from .models import KEY_147, KEY_154, byte_weight_matrix, scores_from_features

CANVAS_SIZE = 280
MODEL_INPUT_SIZE = 28
FIT_SIZE = 20
BRUSH_SIZE = 18
DIGIT_COUNT = 10
# Target ~25 live updates per second while the user is drawing.
FRAME_INTERVAL_MS = 40
POLL_INTERVAL_MS = 16
# Display-only temperature after per-input score standardization. The original
# programs only define argmin/argmax, so these bars are not calibrated
# probabilities native to the models.
PROBABILITY_TEMPERATURE = 0.3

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


def distribution_from_scores(
    scores: np.ndarray, *, higher_is_better: bool
) -> tuple[float, ...]:
    """Turn ten raw class scores into a display-only probability distribution.

    ``154``/``147`` use ``argmin(scores)`` while Jelly uses ``argmax(scores)``.
    The scores have wildly different magnitudes between models, so each input's
    ten scores are standardized before applying softmax with a fixed
    temperature. This keeps the bars responsive and comparable across models;
    it is not a calibrated likelihood from the original programs.
    """
    scores = np.asarray(scores, dtype=np.float64)
    if scores.shape != (DIGIT_COUNT,):
        raise ValueError(f"Expected {DIGIT_COUNT} class scores, got {scores.shape}")
    if not np.all(np.isfinite(scores)):
        raise ValueError("Class scores must be finite")
    logits = scores if higher_is_better else -scores
    spread = float(logits.std())
    if spread == 0.0:
        return tuple(1.0 / DIGIT_COUNT for _ in range(DIGIT_COUNT))
    scaled = (logits - float(logits.mean())) / (
        spread * PROBABILITY_TEMPERATURE
    )
    scaled = scaled - float(scaled.max())
    weights = np.exp(scaled)
    probabilities = weights / float(weights.sum())
    return tuple(float(value) for value in probabilities)


def _infer_numpy(
    image: np.ndarray, variant: str, weights: np.ndarray
) -> tuple[int, tuple[float, ...]]:
    features = extract_features_one(image, variant)
    scores = scores_from_features(features[None, :], weights)[0]
    probabilities = distribution_from_scores(scores, higher_is_better=False)
    return int(np.argmin(scores)), probabilities


def _infer_154(image: np.ndarray) -> tuple[int, tuple[float, ...]]:
    return _infer_numpy(image, "154", _W154)


def _infer_147(image: np.ndarray) -> tuple[int, tuple[float, ...]]:
    return _infer_numpy(image, "147", _W147)


def _infer_jelly(image: np.ndarray) -> tuple[int, tuple[float, ...]]:
    scores = jelly_scores(image)
    probabilities = distribution_from_scores(scores, higher_is_better=True)
    return int(np.argmax(scores)), probabilities


@dataclass(frozen=True)
class ModelSpec:
    key: str
    bytes_label: str
    runtime_label: str
    accent: str
    infer: Callable[[np.ndarray], tuple[int, tuple[float, ...]]]


MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        key="cranmer_154",
        bytes_label="154 字节",
        runtime_label="Python + NumPy",
        accent="#38bdf8",
        infer=_infer_154,
    ),
    ModelSpec(
        key="challenger_147",
        bytes_label="147 字节",
        runtime_label="Python + NumPy",
        accent="#c084fc",
        infer=_infer_147,
    ),
    ModelSpec(
        key="jelly_130",
        bytes_label="130 码表字节",
        runtime_label="Jelly · UTF-8 为 242 字节",
        accent="#34d399",
        infer=_infer_jelly,
    ),
)


@dataclass(frozen=True)
class Prediction:
    key: str
    digit: int
    elapsed_ms: float
    probabilities: tuple[float, ...]


def classify_all(image: np.ndarray) -> list[Prediction]:
    """Run all three original models on one 28x28 uint8 image."""
    image = np.asarray(image)
    if image.shape != (MODEL_INPUT_SIZE, MODEL_INPUT_SIZE):
        raise ValueError(f"Expected a 28x28 image, got {image.shape}")
    results: list[Prediction] = []
    for spec in MODELS:
        started = time.perf_counter()
        digit, probabilities = spec.infer(image)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        results.append(
            Prediction(
                key=spec.key,
                digit=digit,
                elapsed_ms=elapsed_ms,
                probabilities=probabilities,
            )
        )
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


def _mix_color(color_a: str, color_b: str, weight_a: float) -> str:
    a = tuple(int(color_a[index : index + 2], 16) for index in (1, 3, 5))
    b = tuple(int(color_b[index : index + 2], 16) for index in (1, 3, 5))
    return "#" + "".join(
        f"{round(x * weight_a + y * (1.0 - weight_a)):02x}"
        for x, y in zip(a, b)
    )


class DistributionChart:
    """Ten horizontal probability bars for one model card."""

    WIDTH = 200
    HEIGHT = 150
    ROW_HEIGHT = 15
    BAR_LEFT = 14
    BAR_RIGHT = 144
    BAR_HEIGHT = 8

    def __init__(
        self,
        parent: tk.Frame,
        accent: str,
        chart_font: tkfont.Font,
    ) -> None:
        self.accent = accent
        self.accent_dim = _mix_color(accent, CARD, 0.55)
        self.canvas = tk.Canvas(
            parent,
            width=self.WIDTH,
            height=self.HEIGHT,
            bg=CARD,
            highlightthickness=0,
            bd=0,
        )
        self._rows: list[tuple[int, int, int, float]] = []
        for digit in range(DIGIT_COUNT):
            y = 8 + digit * self.ROW_HEIGHT
            label_item = self.canvas.create_text(
                0,
                y,
                text=str(digit),
                anchor="w",
                fill=MUTED,
                font=chart_font,
            )
            self.canvas.create_rectangle(
                self.BAR_LEFT,
                y - self.BAR_HEIGHT / 2,
                self.BAR_RIGHT,
                y + self.BAR_HEIGHT / 2,
                fill="#1e293b",
                outline="",
            )
            bar_item = self.canvas.create_rectangle(
                self.BAR_LEFT,
                y - self.BAR_HEIGHT / 2,
                self.BAR_LEFT,
                y + self.BAR_HEIGHT / 2,
                fill=self.accent_dim,
                outline="",
            )
            percent_item = self.canvas.create_text(
                self.WIDTH,
                y,
                text="—",
                anchor="e",
                fill=MUTED,
                font=chart_font,
            )
            self._rows.append((label_item, bar_item, percent_item, y))
        self.last_probabilities: tuple[float, ...] | None = None
        self.last_predicted: int | None = None

    def set_probabilities(
        self, probabilities: tuple[float, ...], predicted: int
    ) -> None:
        self.last_probabilities = probabilities
        self.last_predicted = predicted
        for digit, (label_item, bar_item, percent_item, y) in enumerate(
            self._rows
        ):
            probability = min(1.0, max(0.0, float(probabilities[digit])))
            x2 = self.BAR_LEFT + probability * (
                self.BAR_RIGHT - self.BAR_LEFT
            )
            is_prediction = digit == predicted
            fill = self.accent if is_prediction else self.accent_dim
            text_fill = self.accent if is_prediction else MUTED
            self.canvas.coords(
                bar_item,
                self.BAR_LEFT,
                y - self.BAR_HEIGHT / 2,
                x2,
                y + self.BAR_HEIGHT / 2,
            )
            self.canvas.itemconfigure(bar_item, fill=fill)
            self.canvas.itemconfigure(label_item, fill=text_fill)
            self.canvas.itemconfigure(
                percent_item,
                text=f"{probability * 100:.1f}%",
                fill=text_fill,
            )

    def reset(self) -> None:
        self.last_probabilities = None
        self.last_predicted = None
        for label_item, bar_item, percent_item, y in self._rows:
            self.canvas.coords(
                bar_item,
                self.BAR_LEFT,
                y - self.BAR_HEIGHT / 2,
                self.BAR_LEFT,
                y + self.BAR_HEIGHT / 2,
            )
            self.canvas.itemconfigure(bar_item, fill=self.accent_dim)
            self.canvas.itemconfigure(label_item, fill=MUTED)
            self.canvas.itemconfigure(percent_item, text="—", fill=MUTED)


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
        self._charts: dict[str, DistributionChart] = {}
        self._latest_predictions: dict[str, Prediction] = {}

        self._worker_cv = threading.Condition()
        self._pending_input: np.ndarray | None = None
        self._pending_seq = 0
        self._worker_result: (
            tuple[int, list[Prediction] | Exception] | None
        ) = None
        self._next_seq = 0
        self._shown_seq = 0
        self._worker_stop = False
        self._closed = False
        self._canvas_dirty = False
        self._last_submit_time = 0.0
        self._submitted_signature: bytes | None = None
        self._tick_job: str | None = None
        self._worker: threading.Thread | None = None

        root.title("MNIST 实时三模型手写板 · 154 / 147 / 130 字节")
        root.configure(bg=BG)
        root.geometry("1200x820")
        root.minsize(1200, 820)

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
        chart_font = _pick_font(
            root,
            ("Microsoft YaHei UI", "PingFang SC", "Noto Sans CJK SC", "Segoe UI"),
            8,
        )
        self._ui = ui
        self._ui_bold = ui_bold

        self.status_var = tk.StringVar(
            value="在左侧写一个数字：识别结果与 0–9 概率分布会随书写实时刷新。"
        )

        self._build_header(title_font, ui)
        body = tk.Frame(root, bg=BG)
        body.pack(fill="both", expand=True, padx=32, pady=(8, 8))
        body.grid_columnconfigure(0, weight=0)
        body.grid_columnconfigure(1, weight=1)
        body.grid_rowconfigure(0, weight=1)
        self._build_left(body)
        self._build_right(body, section_font, note_font, digit_font, chart_font)

        status = tk.Label(
            root,
            textvariable=self.status_var,
            bg=BG,
            fg=MUTED,
            font=ui,
            anchor="w",
        )
        status.pack(fill="x", padx=32, pady=(0, 16))

        root.bind("<Escape>", self._on_clear_key)
        root.focus_set()
        root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._worker = threading.Thread(
            target=self._worker_loop,
            name="mnist-demo-inference",
            daemon=True,
        )
        self._worker.start()
        self._tick_job = root.after(POLL_INTERVAL_MS, self._tick)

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
            text="154 / 147 字节 Python 程序 + 130 字节 Jelly 程序 · 实时预测与概率分布",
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
            text="● 实时识别中",
            bg=CARD,
            fg="#34d399",
            font=self._ui_bold,
            anchor="w",
        ).pack(anchor="w")
        tk.Label(
            side,
            text="0–9 概率条随书写刷新\n无需点击识别按钮",
            bg=CARD,
            fg=MUTED,
            font=self._ui,
            justify="left",
            anchor="w",
        ).pack(anchor="w", pady=(0, 10))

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
        chart_font: tkfont.Font,
    ) -> None:
        right = tk.Frame(parent, bg=BG)
        right.grid(row=0, column=1, sticky="nsew")

        tk.Label(
            right,
            text="三个原始模型的预测与概率分布",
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
                text="等待书写",
                bg=CARD,
                fg=MUTED,
                font=self._ui,
            )
            meta_label.pack(pady=(0, 6))
            chart = DistributionChart(inner, spec.accent, chart_font)
            chart.canvas.pack()
            self._digit_labels[spec.key] = digit_label
            self._meta_labels[spec.key] = meta_label
            self._charts[spec.key] = chart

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
                "154 / 147 是原始 Python + NumPy 三行程序，分别使用 57 / 54 字节 key；"
                "130 是单独的 Jelly 码表程序，130 字节是码表字节，UTF-8 文本为 242 字节。\n"
                "概率条为展示用 softmax：154 / 147 对 -score、130 对同一 Jelly 程序 "
                "argmax 前的原始 score 做类别内标准化，再取 T=0.3 的 softmax。"
                "原程序只定义 argmin/argmax，因此这不是经校准的模型原生概率。\n"
                "三个模型共享同一张 28×28、0–255 的输入，推理在后台线程持续运行，"
                "不会修改任何原始程序。"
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
        self._latest_predictions.clear()
        for spec in MODELS:
            self._digit_labels[spec.key].configure(text="?")
            self._meta_labels[spec.key].configure(text="等待书写")
            self._charts[spec.key].reset()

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
        self._canvas_dirty = True
        self.status_var.set("正在实时识别…… 概率分布会随书写动态刷新。")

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
        self._canvas_dirty = True

    def _on_release(self, event: tk.Event) -> None:
        self._last_point = None
        self._canvas_dirty = True
        self._submit_current_frame(time.monotonic())

    def _update_preview(self, model_input: np.ndarray | None = None) -> None:
        if model_input is None:
            self._preview_photo = self._empty_photo
            self.preview_label.configure(image=self._preview_photo)
            return
        preview = Image.fromarray(model_input, mode="L").resize(
            (112, 112), Image.Resampling.NEAREST
        )
        self._preview_photo = ImageTk.PhotoImage(preview)
        self.preview_label.configure(image=self._preview_photo)

    # ------------------------------------------------------------ live inference
    def _submit_current_frame(self, now: float) -> None:
        """Preprocess the canvas and hand the newest frame to the worker."""
        self._canvas_dirty = False
        try:
            model_input = preprocess_canvas(self.image)
        except ValueError:
            return
        signature = model_input.tobytes()
        if signature == self._submitted_signature:
            return
        self._submitted_signature = signature
        self._update_preview(model_input)
        with self._worker_cv:
            if self._worker_stop:
                return
            self._next_seq += 1
            seq = self._next_seq
            self._pending_seq = seq
            self._pending_input = model_input
            self._worker_cv.notify()
        self._last_submit_time = now

    def _worker_loop(self) -> None:
        """Run inference off the UI thread, always taking the newest frame."""
        while True:
            with self._worker_cv:
                while not self._worker_stop and self._pending_input is None:
                    self._worker_cv.wait()
                if self._worker_stop:
                    return
                image = self._pending_input
                seq = self._pending_seq
                self._pending_input = None
            try:
                payload: list[Prediction] | Exception = classify_all(image)
            except Exception as exc:  # Report model errors in the status line.
                payload = exc
            with self._worker_cv:
                if self._worker_stop:
                    return
                self._worker_result = (seq, payload)

    def _apply_worker_result(self) -> None:
        with self._worker_cv:
            result = self._worker_result
            self._worker_result = None
        if result is None:
            return
        seq, payload = result
        if seq <= self._shown_seq:
            return
        self._shown_seq = seq
        if isinstance(payload, Exception):
            self._reset_results()
            self.status_var.set(f"识别出错：{payload}")
            return
        self._show_predictions(payload)

    def _show_predictions(self, predictions: list[Prediction]) -> None:
        by_key = {prediction.key: prediction for prediction in predictions}
        self._latest_predictions = by_key
        for spec in MODELS:
            prediction = by_key[spec.key]
            confidence = max(prediction.probabilities) * 100.0
            self._digit_labels[spec.key].configure(text=str(prediction.digit))
            self._meta_labels[spec.key].configure(
                text=f"置信度 {confidence:.1f}% · {prediction.elapsed_ms:.1f} ms"
            )
            self._charts[spec.key].set_probabilities(
                prediction.probabilities, prediction.digit
            )
        digits = [by_key[spec.key].digit for spec in MODELS]
        summary = " · ".join(
            f"{spec.bytes_label.split()[0]} → {by_key[spec.key].digit}"
            for spec in MODELS
        )
        if len(set(digits)) == 1:
            self.status_var.set(
                f"实时识别：三个模型一致预测 {digits[0]}（{summary}）"
            )
        else:
            self.status_var.set(f"实时识别：{summary}")

    def _tick(self) -> None:
        self._tick_job = None
        if self._closed:
            return
        now = time.monotonic()
        if (
            self._canvas_dirty
            and (now - self._last_submit_time) * 1000.0 >= FRAME_INTERVAL_MS
        ):
            self._submit_current_frame(now)
        self._apply_worker_result()
        self._tick_job = self.root.after(POLL_INTERVAL_MS, self._tick)

    # ------------------------------------------------------------------ actions
    def clear(self) -> None:
        with self._worker_cv:
            self._pending_input = None
            self._worker_result = None
            self._next_seq += 1
            self._shown_seq = self._next_seq
        self._canvas_dirty = False
        self._submitted_signature = None
        self._last_submit_time = 0.0
        self.canvas.delete("all")
        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 0)
        self._last_point = None
        self._update_preview()
        self._reset_results()
        self.status_var.set("已清空。直接书写即可，识别结果与概率分布会实时刷新。")
        self.root.focus_set()

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._tick_job is not None:
            try:
                self.root.after_cancel(self._tick_job)
            except tk.TclError:
                pass
            self._tick_job = None
        with self._worker_cv:
            self._worker_stop = True
            self._pending_input = None
            self._worker_cv.notify_all()
        worker = self._worker
        if (
            worker is not None
            and worker.is_alive()
            and worker is not threading.current_thread()
        ):
            worker.join(timeout=1.0)

    def _on_close(self) -> None:
        self.shutdown()
        self.root.destroy()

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
