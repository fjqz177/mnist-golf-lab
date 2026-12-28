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

import numpy as np

from ..paths import resolve_cli_path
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
        np.save(outdir / "current.npy", np.stack(qs))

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


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", help="NPZ with x (N,57) features and y labels")
    parser.add_argument("--outdir", default=None, help="default: artifacts/runs/own_train")
    parser.add_argument("--trials", type=int, default=4)
    parser.add_argument("--seed-offset", type=int, default=0)
    args = parser.parse_args(argv)
    outdir = resolve_cli_path(args.outdir, "artifacts", "runs", "own_train")
    outdir.mkdir(parents=True, exist_ok=True)
    data = np.load(args.data)
    trials: list[tuple[float, bytes, int]] = []
    for index in range(args.trials):
        trial = args.seed_offset + index
        loss, key = train(data["x"], data["y"], trial, outdir)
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
