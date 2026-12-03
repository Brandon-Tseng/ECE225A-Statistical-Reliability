"""Execute the proposal's simulation and one fixed-classifier experiment."""
from pathlib import Path
import pandas as pd

from src.preprocessing import load_data, explore_data, split_data, DATA_PATH
from src.baseline import prepare_features, build_model, evaluate_model
from src.confidence_intervals import classification_intervals, pairwise_comparisons
from src.simulation import run_simulation
from src.visualization import plot_simulation, plot_classification, plot_pairwise

ROOT = Path(__file__).resolve().parent


def main():
    results_dir = ROOT / "results"
    figures_dir = results_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    print("Running 25 binomial conditions (250,000 draws; 750,000 intervals)...", flush=True)
    simulation = run_simulation()
    simulation.to_csv(results_dir / "simulation_results.csv", index=False)
    plot_simulation(simulation, figures_dir)
    if not DATA_PATH.exists():
        print("Simulation completed. Real-data analysis blocked: missing data/bank-full.csv.")
        print("See README.md for the official UCI download instructions.")
        return 1

    data = load_data()
    train, test = split_data(data)
    summaries = []
    for split, frame in [("full", data), ("train", train), ("test", test)]:
        summary = explore_data(frame)
        summary.insert(0, "split", split)
        summaries.append(summary)
    pd.concat(summaries, ignore_index=True).to_csv(results_dir / "dataset_summary.csv", index=False)
    print(f"Loaded {len(data):,} rows; training {len(train):,}, testing {len(test):,}.")
    print(explore_data(data).to_string(index=False))
    x_train, y_train, _ = prepare_features(train)
    x_test, y_test, groups = prepare_features(test)
    print("Fitting one legacy logistic regression pipeline on training data only...", flush=True)
    model = build_model(x_train)
    model.fit(x_train, y_train)
    predictions = (model.predict_proba(x_test)[:, 1] >= 0.5).astype(int)
    counts = evaluate_model(y_test, predictions, groups)
    intervals = classification_intervals(counts)
    comparisons = pairwise_comparisons(counts)
    counts.to_csv(results_dir / "group_counts.csv", index=False)
    intervals.to_csv(results_dir / "classification_intervals.csv", index=False)
    comparisons.to_csv(results_dir / "pairwise_comparisons.csv", index=False)
    plot_classification(intervals, figures_dir)
    plot_pairwise(comparisons, figures_dir)
    print(counts.to_string(index=False))
    print("Saved 75 simulation rows, 18 classification intervals, six comparisons and five PNGs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
