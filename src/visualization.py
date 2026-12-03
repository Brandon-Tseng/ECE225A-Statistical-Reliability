"""Five report figures, saved as 300-dpi PNGs without an interactive window."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from .confidence_intervals import METHODS
from .preprocessing import AGE_GROUPS
from .simulation import PROBABILITIES, SAMPLE_SIZES

COLORS = {"Wald": "#0072B2", "Wilson": "#D55E00", "Clopper–Pearson": "#009E73"}


def plot_simulation(results, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    for column, ylabel, filename in [
        ("coverage", "Empirical coverage", "01_coverage.png"),
        ("average_width", "Average interval width", "02_width.png"),
    ]:
        fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
        for ax, p in zip(axes.flat, PROBABILITIES):
            for method in METHODS:
                subset = results[(results["p"] == p) & (results["method"] == method)]
                ax.plot(subset["n"], subset[column], "o-", label=method, color=COLORS[method])
            if column == "coverage":
                ax.axhline(0.95, color="black", linestyle="--", linewidth=1, label="Nominal 95%")
                ax.set_ylim(0.3, 1.01)
            else:
                ax.set_ylim(bottom=0)
            ax.set_xscale("log")
            ax.set_xticks(SAMPLE_SIZES, [str(n) for n in SAMPLE_SIZES])
            ax.set(title=f"True p = {p:.2f}", xlabel="Sample size n (log scale)", ylabel=ylabel)
            ax.grid(alpha=0.2)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        axes.flat[-1].axis("off")
        axes.flat[-1].legend(handles, labels, loc="center", frameon=False)
        fig.suptitle(f"{ylabel}: 10,000 binomial draws per condition")
        fig.savefig(output_dir / filename, dpi=300)
        plt.close(fig)


def plot_classification(intervals, output_dir):
    for metric, filename in [("TPR", "03_tpr.png"), ("FPR", "04_fpr.png")]:
        fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
        subset = intervals[intervals["metric"] == metric]
        for offset, method in zip([-0.18, 0, 0.18], METHODS):
            values = subset[subset["method"] == method].set_index("age_group").reindex(AGE_GROUPS)
            estimate = values["estimate"].to_numpy()
            error = np.vstack([estimate - values["lower_bound"], values["upper_bound"] - estimate])
            ax.errorbar(np.arange(3) + offset, estimate, yerr=error, fmt="o",
                        capsize=4, color=COLORS[method], label=method)
        denominators = subset.drop_duplicates("age_group").set_index("age_group")["trials"]
        ax.set_xticks(range(3), [f"{group}\nn = {denominators[group]}" for group in AGE_GROUPS])
        population = "actual positives" if metric == "TPR" else "actual negatives"
        ax.set(xlabel=f"Age group; n = held-out {population}", ylabel=metric,
               title=f"Age-group {metric}: estimates and 95% confidence intervals")
        ax.grid(axis="y", alpha=0.2)
        ax.legend()
        fig.savefig(output_dir / filename, dpi=300)
        plt.close(fig)


def plot_pairwise(comparisons, output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for ax, metric in zip(axes, ["TPR", "FPR"]):
        subset = comparisons[comparisons["metric"] == metric]
        difference = subset["difference"].to_numpy()
        error = np.vstack([difference - subset["lower_bound"], subset["upper_bound"] - difference])
        ax.errorbar(difference, range(3), xerr=error, fmt="o", capsize=4, color="#0072B2")
        ax.axvline(0, color="black", linestyle="--", linewidth=1)
        ax.set_yticks(range(3), [f"{a} minus {b}" for a, b in zip(subset["group_A"], subset["group_B"])])
        ax.invert_yaxis()
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.set(title=metric, xlabel="Signed difference (A − B)")
        ax.grid(axis="x", alpha=0.2)
    fig.suptitle("Exploratory Newcombe intervals: 95% each, no multiplicity adjustment")
    fig.savefig(output_dir / "05_pairwise.png", dpi=300)
    plt.close(fig)

