"""How often does the detector name credit, over the persistence of the planted source and of the other markets?

The same simulated markets and the same detector as the planted-source runs in layer_test.py, on a grid. Used by one
figure. Run: python analysis/layer_map.py   (about five minutes). Writes results/layer_map.csv.
"""
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).parents[1]
sys.path[:0] = [str(ROOT / "analysis")]
import layer_test  # noqa: E402

OTHERS = (0.3, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)
SOURCE = (0.5, 0.7, 0.8, 0.9, 0.95, 0.97, 0.99)


def main(samples=200):
    rows = []
    for i, base in enumerate(OTHERS):
        for j, source in enumerate(SOURCE):
            rng = np.random.default_rng([20261223, i, j])
            hit = [layer_test.label(*layer_test.simulated(base, source, rng), seed=s) for s in range(samples)]
            rows.append({"others": base, "source": source, "samples": samples,
                         "credit_named": hit.count("credit_to_equity") / samples})
    pd.DataFrame(rows).to_csv(ROOT / "results" / "layer_map.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
