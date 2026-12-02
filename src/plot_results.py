import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


RESULTS_DIR = Path("results/final_experiments_v1")
FIGURES_DIR = RESULTS_DIR / "figures"

ALGORITHMS = ["FedAvg", "TERM", "AFL"]

ALGORITHM_LABELS = {
    "fedavg": "FedAvg",
    "term": "TERM",
    "afl": "AFL"
}

# ColorBrewer Set1 palette
COLORS = {
    "FedAvg": "#377eb8",
    "TERM": "#4daf4a",
    "AFL": "#e41a1c"
}

# varied alphas
DISTRIBUTIONS = [
    "IID",
    "Alpha 1.0",
    "Alpha 0.5",
    "Alpha 0.1"
]

METRICS = [
    "Global Accuracy",
    "Mean Client Accuracy",
    "Worst Client Accuracy",
    "Best Client Accuracy",
    "Standard Deviation",
    "Variance",
    "Accuracy Gap",
    "Runtime Minutes"
]


def distribution_label(distribution, alpha):

    if distribution == "iid":
        return "IID"

    return f"Alpha {alpha}"


def load_results():

    experiment_records = []
    training_records = []
    client_records = []

    seen = set()

    with open(RESULTS_DIR / "config.json") as file:
        config = json.load(file)

    expected = {
        (algorithm, distribution, alpha, seed)
        for algorithm in ALGORITHM_LABELS
        for distribution, alpha in config["configurations"]
        for seed in config["seeds"]
    }

    for metadata_path in sorted(
        RESULTS_DIR.glob("*/completed.json")
    ):

        run_directory = metadata_path.parent

        with open(metadata_path) as file:
            metadata = json.load(file)

        rounds = pd.read_csv(
            run_directory / "rounds.csv"
        )

        clients = pd.read_csv(
            run_directory / "clients.csv"
        )

        key = (
            metadata["algorithm"],
            metadata["distribution"],
            metadata["alpha"],
            metadata["seed"]
        )

        if key not in expected or key in seen:
            raise ValueError(
                f"Unexpected or duplicate experiment: {key}"
            )

        seen.add(key)

        # Validate training rounds
        if sorted(rounds["round"].tolist()) != list(
            range(1, config["rounds"] + 1)
        ):
            raise ValueError(
                f"Invalid training rounds: {run_directory}"
            )

        # Validate client IDs
        if sorted(clients["client_id"].tolist()) != list(
            range(config["num_clients"])
        ):
            raise ValueError(
                f"Invalid client IDs: {run_directory}"
            )

        accuracies = clients["accuracy"].to_numpy(
            dtype=float
        )

        round_accuracies = rounds[
            "test_accuracy"
        ].to_numpy(dtype=float)

        losses = rounds[
            "training_loss"
        ].to_numpy(dtype=float)

        for values in [accuracies, round_accuracies]:

            if (
                not np.isfinite(values).all()
                or (values < 0).any()
                or (values > 100).any()
            ):
                raise ValueError(
                    f"Invalid accuracy: {run_directory}"
                )

        if not np.isfinite(losses).all() or (losses < 0).any():
            raise ValueError(
                f"Invalid training loss: {run_directory}"
            )

        algorithm = ALGORITHM_LABELS[
            metadata["algorithm"]
        ]

        distribution = distribution_label(
            metadata["distribution"],
            metadata["alpha"]
        )

        seed = metadata["seed"]

        rounds = rounds.sort_values("round")

        experiment_records.append({
            "Algorithm": algorithm,
            "Distribution": distribution,
            "Alpha": metadata["alpha"],
            "Seed": seed,
            "Global Accuracy": rounds[
                "test_accuracy"
            ].iloc[-1],
            "Mean Client Accuracy": np.mean(accuracies),
            "Worst Client Accuracy": np.min(accuracies),
            "Best Client Accuracy": np.max(accuracies),
            "Standard Deviation": np.std(accuracies),
            "Variance": np.var(accuracies),
            "Accuracy Gap": (
                np.max(accuracies) - np.min(accuracies)
            ),
            "Runtime Minutes": (
                metadata["runtime_seconds"] / 60
            )
        })

        for _, row in rounds.iterrows():

            training_records.append({
                "Algorithm": algorithm,
                "Distribution": distribution,
                "Seed": seed,
                "Round": int(row["round"]),
                "Training Loss": row["training_loss"],
                "Test Accuracy": row["test_accuracy"]
            })

        for _, row in clients.iterrows():

            client_id = int(row["client_id"])

            client_records.append({
                "Algorithm": algorithm,
                "Distribution": distribution,
                "Seed": seed,
                "Client": client_id,
                "Accuracy": row["accuracy"],
                "Train Samples": metadata[
                    "client_train_sizes"
                ][client_id],
                "Test Samples": metadata[
                    "client_test_sizes"
                ][client_id]
            })

    if seen != expected:
        raise ValueError(
            f"Missing experiments: {expected - seen}"
        )

    experiments = pd.DataFrame(experiment_records)
    training = pd.DataFrame(training_records)
    clients = pd.DataFrame(client_records)

    print(f"Loaded {len(experiments)} experiments")
    print(f"Loaded {len(training)} training records")
    print(f"Loaded {len(clients)} client records")

    return experiments, training, clients


def generate_summary(experiments):

    records = []

    for distribution in DISTRIBUTIONS:

        for algorithm in ALGORITHMS:

            subset = experiments[
                (experiments["Distribution"] == distribution)
                & (experiments["Algorithm"] == algorithm)
            ]

            record = {
                "Algorithm": algorithm,
                "Distribution": distribution,
                "Runs": len(subset)
            }

            for metric in METRICS:

                record[f"{metric} Mean"] = (
                    subset[metric].mean()
                )

                record[f"{metric} Std"] = (
                    subset[metric].std(ddof=1)
                )

            records.append(record)

    summary = pd.DataFrame(records)

    summary.to_csv(
        RESULTS_DIR / "summary.csv",
        index=False
    )

    return summary


def save_figure(filename):

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved {filename}")


def plot_metric(summary, metric, ylabel, filename):

    plt.figure(figsize=(10, 6))

    x = np.arange(len(DISTRIBUTIONS))
    width = 0.24

    for i, algorithm in enumerate(ALGORITHMS):

        subset = (
            summary[
                summary["Algorithm"] == algorithm
            ]
            .set_index("Distribution")
            .reindex(DISTRIBUTIONS)
        )

        means = subset[f"{metric} Mean"]
        errors = subset[f"{metric} Std"]

        plt.bar(
            x + (i - 1) * width,
            means,
            width,
            yerr=errors,
            capsize=4,
            label=algorithm,
            color=COLORS[algorithm],
            alpha=0.9
        )

    plt.xticks(x, DISTRIBUTIONS)
    plt.xlabel("Data Distribution")
    plt.ylabel(ylabel)
    plt.title(f"{metric} Across Data Distributions")

    plt.ylim(bottom=0)

    if metric in [
        "Global Accuracy",
        "Mean Client Accuracy",
        "Worst Client Accuracy",
        "Best Client Accuracy"
    ]:
        plt.ylim(
            0,
            max(
                100,
                (
                    summary[f"{metric} Mean"]
                    + summary[f"{metric} Std"]
                ).max() * 1.03
            )
        )

    plt.legend()
    plt.grid(axis="y", alpha=0.25)

    save_figure(filename)


def plot_training_accuracy(training):

    for distribution in DISTRIBUTIONS:

        plt.figure(figsize=(10, 6))

        for algorithm in ALGORITHMS:

            subset = training[
                (training["Distribution"] == distribution)
                & (training["Algorithm"] == algorithm)
            ]

            stats = subset.groupby("Round")[
                "Test Accuracy"
            ].agg(["mean", "std"])

            rounds = stats.index.to_numpy()
            means = stats["mean"].to_numpy()
            errors = stats["std"].to_numpy()

            plt.plot(
                rounds,
                means,
                marker="o",
                label=algorithm,
                color=COLORS[algorithm]
            )

            plt.fill_between(
                rounds,
                means - errors,
                means + errors,
                color=COLORS[algorithm],
                alpha=0.15
            )

        plt.title(
            f"Training Accuracy — {distribution}"
        )

        plt.xlabel("Communication Round")
        plt.ylabel("Global Test Accuracy (%)")
        plt.xticks(rounds)
        plt.ylim(0, 100)
        plt.legend()
        plt.grid(alpha=0.25)

        filename = distribution.lower().replace(" ", "_")

        save_figure(
            f"training_accuracy_{filename}.png"
        )


def plot_client_accuracy(clients):

    for distribution in DISTRIBUTIONS:

        subset = clients[
            clients["Distribution"] == distribution
        ]

        seeds = sorted(subset["Seed"].unique())

        fig, axes = plt.subplots(
            1,
            len(seeds),
            figsize=(15, 5),
            sharey=True
        )

        axes = np.atleast_1d(axes)

        for ax, seed in zip(axes, seeds):

            seed_data = subset[
                subset["Seed"] == seed
            ]

            x = np.arange(
                seed_data["Client"].nunique()
            )

            width = 0.24

            for i, algorithm in enumerate(ALGORITHMS):

                values = seed_data[
                    seed_data["Algorithm"] == algorithm
                ].sort_values("Client")

                ax.bar(
                    x + (i - 1) * width,
                    values["Accuracy"],
                    width,
                    color=COLORS[algorithm],
                    label=algorithm
                )

            ax.set_title(f"Seed {seed}")
            ax.set_xlabel("Client ID")
            ax.set_xticks(x)
            ax.set_ylim(0, 100)
            ax.grid(axis="y", alpha=0.25)

        axes[0].set_ylabel("Client Accuracy (%)")
        axes[-1].legend()

        fig.suptitle(
            f"Per-Client Accuracy — {distribution}"
        )

        filename = distribution.lower().replace(" ", "_")

        save_figure(
            f"client_accuracy_{filename}.png"
        )


def plot_tradeoff(summary):

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12, 10)
    )

    for ax, distribution in zip(
        axes.flat,
        DISTRIBUTIONS
    ):

        subset = summary[
            summary["Distribution"] == distribution
        ]

        for _, row in subset.iterrows():

            algorithm = row["Algorithm"]

            ax.errorbar(
                row["Global Accuracy Mean"],
                row["Worst Client Accuracy Mean"],
                xerr=row["Global Accuracy Std"],
                yerr=row["Worst Client Accuracy Std"],
                fmt="o",
                markersize=9,
                capsize=4,
                color=COLORS[algorithm],
                label=algorithm
            )

        ax.set_title(distribution)
        ax.set_xlabel("Global Accuracy (%)")
        ax.set_ylabel("Worst Client Accuracy (%)")
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.grid(alpha=0.25)
        ax.legend()

    fig.suptitle(
        "Global Accuracy vs. Worst-Client Accuracy"
    )

    save_figure("accuracy_fairness_tradeoff.png")


def main():

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    experiments, training, clients = load_results()

    experiments.to_csv(
        RESULTS_DIR / "all_experiments.csv",
        index=False
    )

    training.to_csv(
        RESULTS_DIR / "all_training_results.csv",
        index=False
    )

    clients.to_csv(
        RESULTS_DIR / "all_client_results.csv",
        index=False
    )

    summary = generate_summary(experiments)

    plot_metric(
        summary,
        "Global Accuracy",
        "Global Accuracy (%)",
        "global_accuracy_comparison.png"
    )

    plot_metric(
        summary,
        "Mean Client Accuracy",
        "Mean Client Accuracy (%)",
        "mean_accuracy_comparison.png"
    )

    plot_metric(
        summary,
        "Worst Client Accuracy",
        "Worst Client Accuracy (%)",
        "worst_client_comparison.png"
    )

    plot_metric(
        summary,
        "Standard Deviation",
        "Standard Deviation (percentage points)",
        "standard_deviation_comparison.png"
    )

    plot_metric(
        summary,
        "Variance",
        "Variance (percentage points squared)",
        "variance_comparison.png"
    )

    plot_metric(
        summary,
        "Accuracy Gap",
        "Accuracy Gap (percentage points)",
        "accuracy_gap_comparison.png"
    )

    plot_metric(
        summary,
        "Runtime Minutes",
        "Runtime (minutes)",
        "runtime_comparison.png"
    )

    plot_training_accuracy(training)
    plot_client_accuracy(clients)
    plot_tradeoff(summary)

    display_columns = [
        "Algorithm",
        "Distribution",
        "Global Accuracy Mean",
        "Worst Client Accuracy Mean",
        "Standard Deviation Mean",
        "Variance Mean",
        "Accuracy Gap Mean"
    ]

    print("\nFINAL EXPERIMENT SUMMARY\n")

    print(
        summary[display_columns]
        .round(2)
        .to_string(index=False)
    )

    print(
        f"\nTotal experiment runtime: "
        f"{experiments['Runtime Minutes'].sum():.2f} minutes"
    )

    print(f"\nResults saved to: {RESULTS_DIR}")
    print(f"Figures saved to: {FIGURES_DIR}")

    print("\nAll final graphs generated successfully!")


if __name__ == "__main__":
    main()