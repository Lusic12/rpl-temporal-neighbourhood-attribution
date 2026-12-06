#!/usr/bin/env python3
"""Print every split of the given pools.

    python -m iotj_data.report data/pools/*.pt
"""
from __future__ import annotations

import sys

from .loader import make_split
from .pool import Pool
from .splits import LevelUnavailable


def smallest_class(split) -> str:
    out = []
    for part, support in split.meta["class_support_by_split"].items():
        name = min(support, key=support.get)
        out.append(f"{part} {support[name]} ({name})")
    return "  smallest class: " + ", ".join(out)


def main(paths: list[str]) -> None:
    for path in paths:
        pool = Pool.load(path)
        print("=" * 100)
        print(pool.describe())
        for level in (1, 2):
            split = make_split(pool, level=level)
            print(split.summary())
            print(smallest_class(split))
        try:
            n_folds = make_split(pool, level=3).meta["n_folds"]
        except LevelUnavailable as exc:
            print(f"{pool.dataset} | level 3: not available ({exc})")
            continue
        for fold in range(n_folds):
            split = make_split(pool, level=3, fold=fold)
            print(split.summary())
            print(smallest_class(split))


if __name__ == "__main__":
    main(sys.argv[1:])
