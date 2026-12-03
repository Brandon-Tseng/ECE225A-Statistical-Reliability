"""Run independently with: python -m src.simulation (from project root)."""
from pathlib import Path

import numpy as np
import pandas as pd

from .confidence_intervals import METHODS

SAMPLE_SIZES = [10, 25, 50, 100, 500]
PROBABILITIES = [0.05, 0.10, 0.50, 0.70, 0.95]
REPETITIONS = 10000
ALPHA = 0.05
RANDOM_SEED = 42


def run_simulation():
    rng = np.random.default_rng(RANDOM_SEED)
    rows = []
    for n in SAMPLE_SIZES:
        for p in PROBABILITIES:
            successes = rng.binomial(n, p, size=REPETITIONS)
            for method, interval in METHODS.items():
                lower, upper = interval(successes, n, ALPHA)
                covered = (lower <= p) & (p <= upper)
                rows.append(dict(method=method, n=n, p=p, repetitions=REPETITIONS,
                                 coverage=np.mean(covered), average_width=np.mean(upper - lower)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    results_dir = Path(__file__).resolve().parents[1] / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    run_simulation().to_csv(results_dir / "simulation_results.csv", index=False)
    print("Saved 75 simulation rows to results/simulation_results.csv")
