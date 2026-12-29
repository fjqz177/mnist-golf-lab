"""Independent discrete search for 57 printable bytes.

Adapted from paul-tian/mnist-154 (MIT), itself adapted from ajanraj/mnist (MIT).
See LICENSE in this directory. The search fixes the 57-feature map, exponents
11..20, printable-ASCII codebook, and argmin readout. It searches only the
bytes, using a continuous multinomial teacher and quadratic surrogate, then
simulated annealing and block moves on training data. It does not reproduce
Astra/PySR formula discovery.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import time
from pathlib import Path

from .. import thread_env as _thread_env  # noqa: F401 - sets BLAS env before NumPy

import numpy as np

from ..cli import non_negative_int, positive_int
from ..paths import default_own_train_dir, resolve_cli_path
from ..storage import save_npy
from .blocks import *  # noqa: F401,F403 - shared search engine and Dataset


def train(x, y, trial: int, outdir: Path) -> tuple[float, bytes]:
    start = time.time()
    engine = build_engine()
    t = Dataset(x, y.astype("i"), reg=0.083)
    op = Search(t)

    def score(q):
        return ((t.X @ op.C[q]).argmax(1) == y).mean()

    def init(i):
        rng = np.random.default_rng(19557 + i + trial * 10000)
        cfg = [(0.65, 0.06, 0.06), (0.85, 0.1, 0.018), (0.85, 0.25, 0.03)][i % 3]
        scale = t.teacher.std() * rng.uniform(1.55, 2.4)
        return anneal(engine, t, op.C, *cfg, scale, i + 1001 + trial * 10000, 2400, 3)

    def report(label, qs):
        acc = [round(100 * float(score(q)), 4) for q in qs]
        print(label, round(time.time() - start, 1), acc, flush=True)
        save_npy(outdir / "current.npy", np.stack(qs))

    with cf.ThreadPoolExecutor(8) as pool:
        pop = np.vstack(list(pool.map(init, range(40))))
        pop = sorted(pop, key=lambda q: smooth_loss(t, op.C[q]))[:8]
        report("init", pop)
        for i in range(40):
            def refine(j):
                candidates = adapt(
                    engine, op, pop[j], 779971 + trial * 10000 + i * 100 + j, prog=i / 40
                )
                qs = np.vstack((pop[j], candidates))
                return qs[op.loss(qs).argmin()].copy()

            pop = list(pool.map(refine, range(8)))
            pop = sorted(pop, key=lambda q: op.loss([q])[0])
            report(i, pop)
            if (i + 1) % 10 == 0:
                pop = pop[:6] + pop[:2]
    return float(op.loss([pop[0]])[0]), op.encode(pop[0])


def load_training_npz(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load and validate the train-only NPZ supplied to the search."""
    with np.load(path, allow_pickle=False) as archive:
        missing = [key for key in ("x", "y") if key not in archive.files]
        if missing:
            raise ValueError(f"Training NPZ {path} is missing arrays: {missing}")
        if "split" in archive.files:
            split = archive["split"]
            value = split.item() if split.ndim == 0 else None
            if isinstance(value, bytes):
                value = value.decode("utf-8")
            if value != "train":
                raise ValueError(
                    f"Training NPZ {path} must contain only the train split"
                )
        x = np.asarray(archive["x"])
        y = np.asarray(archive["y"])
    if x.ndim != 2 or x.shape[1] != 57:
        raise ValueError(f"Training features must have shape (N, 57), got {x.shape}")
    if y.shape != (len(x),):
        raise ValueError(f"Training labels must have shape ({len(x)},), got {y.shape}")
    if not np.issubdtype(x.dtype, np.number):
        raise ValueError(f"Training features must be numeric, got dtype {x.dtype}")
    if not np.issubdtype(y.dtype, np.integer):
        raise ValueError(f"Training labels must be integers, got dtype {y.dtype}")
    if len(y) == 0:
        raise ValueError("Training NPZ must contain at least one row")
    if int(y.min()) < 0 or int(y.max()) > 9:
        raise ValueError("Training labels must be digits in 0..9")
    if not np.all(np.isfinite(x)):
        raise ValueError("Training features must be finite")
    return x, y.astype(np.int64)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", help="NPZ with x (N,57) features and y labels")
    parser.add_argument("--outdir", default=None, help="default: local/runs/own_train")
    parser.add_argument("--trials", type=positive_int, default=4)
    parser.add_argument("--seed-offset", type=non_negative_int, default=0)
    args = parser.parse_args(argv)
    outdir = resolve_cli_path(args.outdir, default_own_train_dir())
    data_x, data_y = load_training_npz(args.data)
    outdir.mkdir(parents=True, exist_ok=True)
    trials: list[tuple[float, bytes, int]] = []
    for index in range(args.trials):
        trial = args.seed_offset + index
        loss, key = train(data_x, data_y, trial, outdir)
        print("trial", trial, loss, key, flush=True)
        (outdir / f"trial{trial}.bin").write_bytes(key)
        trials.append((loss, key, trial))
    loss, key, trial = min(trials)
    print("Selected by training margin loss:", loss, key, flush=True)
    (outdir / "key.bin").write_bytes(key)
    summary = {
        "selected_trial": trial,
        "training_margin_loss": loss,
        "key_utf8": key.decode("ascii"),
        "key_bytes": len(key),
        "trials": [{"trial": t, "loss": l, "key": k.decode("ascii")} for l, k, t in trials],
        "note": "Selected on training data only; test split is never loaded by the trainer.",
    }
    (outdir / "training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
