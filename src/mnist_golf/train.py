"""One-command independent 57-byte training wrapper.

Usage:
    uv run python -m mnist_golf.train --outdir artifacts/own_train --trials 4
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .independent_search.prepare import write_training_npz
from .independent_search.search import main as run_search


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", default="artifacts/own_train")
    parser.add_argument("--trials", type=int, default=4)
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--train-npz", default=None)
    args = parser.parse_args(argv)
    train_npz = Path(args.train_npz) if args.train_npz else Path("artifacts/train.npz")
    if not train_npz.exists():
        write_training_npz(train_npz)
    run_search(
        [
            str(train_npz),
            "--outdir",
            args.outdir,
            "--trials",
            str(args.trials),
            "--seed-offset",
            str(args.seed_offset),
        ]
    )


if __name__ == "__main__":
    main()
