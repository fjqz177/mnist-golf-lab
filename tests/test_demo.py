from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw

from mnist_golf.demo import (
    MODELS,
    DemoApp,
    classify_all,
    distribution_from_scores,
    preprocess_canvas,
)
from mnist_golf.jelly import predict_one as predict_jelly
from mnist_golf.models import predict_147, predict_154


def test_preprocess_rejects_blank_canvas() -> None:
    with pytest.raises(ValueError, match="画布还是空的"):
        preprocess_canvas(Image.new("L", (280, 280), 0))


def test_preprocess_centers_and_fits_strokes() -> None:
    image = Image.new("L", (280, 280), 0)
    ImageDraw.Draw(image).rectangle((40, 30, 110, 230), fill=255)

    result = preprocess_canvas(image)

    assert result.shape == (28, 28)
    assert result.dtype == np.uint8
    assert result.min() == 0
    assert result.max() > 200
    ys, xs = np.nonzero(result)
    assert xs.max() - xs.min() + 1 <= 9
    assert ys.max() - ys.min() + 1 == 20
    assert ys.max() - ys.min() + 1 >= 18

    pixels = result.astype(np.float64)
    total = pixels.sum()
    center_y = (np.arange(28)[:, None] * pixels).sum() / total
    center_x = (np.arange(28)[None, :] * pixels).sum() / total
    assert abs(center_x - 13.5) < 1.5
    assert abs(center_y - 13.5) < 1.5


def test_classify_all_matches_original_models() -> None:
    image = np.zeros((28, 28), dtype=np.uint8)
    image[4:24, 12:16] = 255

    predictions = classify_all(image)

    assert [item.key for item in predictions] == [spec.key for spec in MODELS]
    assert [item.digit for item in predictions] == [
        int(predict_154(image[None, :, :])[0]),
        int(predict_147(image[None, :, :])[0]),
        int(predict_jelly(image)),
    ]
    assert all(0 <= item.digit <= 9 for item in predictions)
    assert all(item.elapsed_ms >= 0 for item in predictions)
    for item in predictions:
        assert len(item.probabilities) == 10
        assert sum(item.probabilities) == pytest.approx(1.0)
        assert all(0.0 <= probability <= 1.0 for probability in item.probabilities)
        assert int(np.argmax(item.probabilities)) == item.digit


def test_classify_all_rejects_wrong_shape() -> None:
    with pytest.raises(ValueError, match="28x28"):
        classify_all(np.zeros((28, 28, 1), dtype=np.uint8))


def test_distribution_from_scores_respects_score_direction() -> None:
    scores = np.arange(10, dtype=np.float64)

    lower_wins = distribution_from_scores(scores, higher_is_better=False)
    higher_wins = distribution_from_scores(scores, higher_is_better=True)

    assert sum(lower_wins) == pytest.approx(1.0)
    assert sum(higher_wins) == pytest.approx(1.0)
    assert int(np.argmax(lower_wins)) == 0
    assert int(np.argmax(higher_wins)) == 9
    assert distribution_from_scores(
        np.full(10, 5.0), higher_is_better=True
    ) == pytest.approx((0.1,) * 10)
    with pytest.raises(ValueError, match="10 class scores"):
        distribution_from_scores(np.zeros(9), higher_is_better=True)
    with pytest.raises(ValueError, match="finite"):
        distribution_from_scores(
            np.array([0.0] * 9 + [np.nan]), higher_is_better=True
        )


def _create_app():
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("需要图形桌面环境才能测试 Tkinter 界面")
    root.withdraw()
    return root, DemoApp(root)


def _pump_until(root, predicate, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        root.update()
        if predicate():
            return True
        time.sleep(0.01)
    root.update()
    return predicate()


def _has_predictions(app: DemoApp) -> bool:
    return all(label.cget("text") != "?" for label in app._digit_labels.values())


def _close_app(root, app: DemoApp) -> None:
    app.shutdown()
    root.destroy()


def test_demo_updates_live_while_still_drawing() -> None:
    root, app = _create_app()
    try:
        assert not hasattr(app, "_recognize_button")

        app._on_press(SimpleNamespace(x=120, y=60))
        for y in range(80, 221, 15):
            app._on_drag(SimpleNamespace(x=140, y=y))

        # 还没有松开鼠标，书写过程中就应自动出现预测与概率条。
        assert _pump_until(root, lambda: _has_predictions(app))
        assert all(
            "置信度" in label.cget("text") and "ms" in label.cget("text")
            for label in app._meta_labels.values()
        )
        assert app.status_var.get().startswith("实时识别")
        for spec in MODELS:
            chart = app._charts[spec.key]
            assert chart.last_probabilities is not None
            assert chart.last_predicted == int(
                app._digit_labels[spec.key].cget("text")
            )
            assert sum(chart.last_probabilities) == pytest.approx(1.0)

        # 继续划线应持续提交新帧并刷新结果，而不是只识别一次。
        shown_before = app._shown_seq
        for y in range(230, 261, 10):
            app._on_drag(SimpleNamespace(x=160, y=y))
        assert _pump_until(root, lambda: app._shown_seq > shown_before)
    finally:
        _close_app(root, app)


def test_release_submits_the_final_frame_immediately() -> None:
    root, app = _create_app()
    try:
        app._on_press(SimpleNamespace(x=140, y=100))
        app._on_drag(SimpleNamespace(x=145, y=150))
        seq_before = app._next_seq

        app._on_release(SimpleNamespace(x=145, y=150))

        assert app._next_seq > seq_before
        assert app._canvas_dirty is False
        assert _pump_until(root, lambda: _has_predictions(app))
    finally:
        _close_app(root, app)


def test_clear_discards_inflight_results() -> None:
    root, app = _create_app()
    try:
        app._on_press(SimpleNamespace(x=140, y=100))
        for y in range(110, 221, 10):
            app._on_drag(SimpleNamespace(x=140, y=y))
        assert _pump_until(root, lambda: _has_predictions(app))

        app.clear()

        time.sleep(0.25)
        root.update()

        assert not _has_predictions(app)
        assert all(
            chart.last_probabilities is None for chart in app._charts.values()
        )
        assert app.status_var.get().startswith("已清空")
    finally:
        _close_app(root, app)


def test_shutdown_stops_worker_thread() -> None:
    root, app = _create_app()
    worker = app._worker
    assert worker is not None
    assert worker.is_alive()
    try:
        app.shutdown()
        assert not worker.is_alive()
    finally:
        root.destroy()
