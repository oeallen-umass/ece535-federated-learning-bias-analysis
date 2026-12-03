import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from data import load_data
from partition import (
    partition_iid,
    partition_non_iid,
    partition_test_like_train
)


RESULTS_DIR = Path("results/final_experiments_v1")
FIGURES_DIR = RESULTS_DIR / "figures"

CLASS_NAMES = [
    "T-shirt",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot"
]

# Matplotlib tab10 palette
COLORS = plt.get_cmap("tab10").colors


def distribution_label(distribution, alpha):
    if distribution == "iid":
        return "IID"

    return f"Alpha {alpha}"


# Recreate client training partitions
def get_partitions(dataset, distribution, alpha, seed, num_clients):
    if distribution == "iid":
        return partition_iid(
            dataset,
            num_clients=num_clients,
            seed=seed
        )

    return partition_non_iid(
        dataset,
        num_clients=num_clients,
        alpha=alpha,
        seed=seed
    )


# Count samples from each class for every client
def get_class_counts(dataset, partitions):
    labels = np.asarray(dataset.targets)
    counts = []

    for indices in partitions:
        client_counts = np.bincount(labels[indices], minlength=10)
        counts.append(client_counts)

    return np.asarray(counts)


# Compare partition sizes with the saved experiment metadata
def validate_partitions(distribution, alpha, seed, train_sizes, test_sizes):
    for algorithm in ["fedavg", "term", "afl"]:
        if distribution == "iid":
            folder = f"{algorithm}_iid_seed{seed}"
        else:
            folder = f"{algorithm}_non_iid_alpha{alpha}_seed{seed}"

        metadata_path = RESULTS_DIR / folder / "completed.json"

        with open(metadata_path) as file:
            metadata = json.load(file)

        if train_sizes != metadata["client_train_sizes"]:
            raise ValueError(f"Training partition mismatch: {folder}")

        if test_sizes != metadata["client_test_sizes"]:
            raise ValueError(f"Test partition mismatch: {folder}")


def save_figure(filename):
    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()
    print(f"Saved {filename}")


# Plot the number of training samples per class and client
def plot_class_heatmaps(distributions, seed):
    fig, axes = plt.subplots(
        2, 2,
        figsize=(14, 11),
        constrained_layout=True
    )

    # Use the same color scale across distributions
    max_count = max(counts.max() for counts in distributions.values())

    for ax, (label, counts) in zip(axes.flat, distributions.items()):
        image = ax.imshow(
            counts,
            cmap="Blues",
            aspect="auto",
            vmin=0,
            vmax=max_count
        )

        ax.set_title(label)
        ax.set_xlabel("FashionMNIST Class")
        ax.set_ylabel("Client ID")

        ax.set_xticks(range(10))
        ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right")
        ax.set_yticks(range(len(counts)))

    fig.colorbar(
        image,
        ax=axes.ravel().tolist(),
        label="Number of Training Images",
        shrink=0.8
    )

    fig.suptitle(
        f"Client Class Distributions — Seed {seed}",
        fontsize=16
    )

    filename = f"class_heatmap_seed{seed}.png"

    plt.savefig(
        FIGURES_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()
    print(f"Saved {filename}")


# Plot the percentage of each class within a client's dataset
def plot_class_proportions(distributions, seed):
    fig, axes = plt.subplots(
        2, 2,
        figsize=(14, 10),
        sharex=True
    )

    for ax, (label, counts) in zip(axes.flat, distributions.items()):
        proportions = (
            counts / counts.sum(axis=1, keepdims=True)
        ) * 100

        clients = np.arange(len(counts))
        left = np.zeros(len(counts))

        for class_id, class_name in enumerate(CLASS_NAMES):
            values = proportions[:, class_id]

            ax.barh(
                clients,
                values,
                left=left,
                color=COLORS[class_id],
                label=class_name
            )

            left += values

        ax.set_title(label)
        ax.set_xlabel("Class Proportion (%)")
        ax.set_ylabel("Client ID")
        ax.set_yticks(clients)
        ax.set_xlim(0, 100)
        ax.invert_yaxis()

    handles, labels = axes[0, 0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=5
    )

    fig.suptitle(
        f"Client Class Proportions — Seed {seed}",
        fontsize=16
    )

    fig.tight_layout(rect=[0, 0.09, 1, 0.95])

    filename = f"class_proportions_seed{seed}.png"

    plt.savefig(
        FIGURES_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()
    print(f"Saved {filename}")


# Compare client dataset sizes across distributions
def plot_dataset_sizes(distributions, seed):
    plt.figure(figsize=(12, 6))

    num_clients = len(next(iter(distributions.values())))
    x = np.arange(num_clients)
    width = 0.2

    for i, (label, counts) in enumerate(distributions.items()):
        sizes = counts.sum(axis=1)

        plt.bar(
            x + (i - 1.5) * width,
            sizes,
            width,
            label=label
        )

    plt.xlabel("Client ID")
    plt.ylabel("Number of Training Images")
    plt.title(f"Client Dataset Sizes — Seed {seed}")

    plt.xticks(x)
    plt.legend()
    plt.grid(axis="y", alpha=0.25)

    save_figure(f"dataset_sizes_seed{seed}.png")


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    with open(RESULTS_DIR / "config.json") as file:
        config = json.load(file)

    train_data, test_data = load_data()

    records = []
    statistics = []

    # Recreate partitions for each seed and distribution
    for seed in config["seeds"]:
        distributions = {}

        for distribution, alpha in config["configurations"]:
            label = distribution_label(distribution, alpha)

            partitions = get_partitions(
                train_data,
                distribution,
                alpha,
                seed,
                config["num_clients"]
            )

            test_partitions = partition_test_like_train(
                train_data,
                test_data,
                partitions,
                seed=seed
            )

            train_sizes = [len(indices) for indices in partitions]
            test_sizes = [len(indices) for indices in test_partitions]

            validate_partitions(
                distribution,
                alpha,
                seed,
                train_sizes,
                test_sizes
            )

            counts = get_class_counts(train_data, partitions)
            distributions[label] = counts
            sizes = counts.sum(axis=1)

            # Record dataset size statistics
            statistics.append({
                "Distribution": label,
                "Seed": seed,
                "Minimum Train Size": min(train_sizes),
                "Maximum Train Size": max(train_sizes),
                "Mean Train Size": np.mean(train_sizes),
                "Train Size Std": np.std(train_sizes),
                "Minimum Test Size": min(test_sizes),
                "Maximum Test Size": max(test_sizes)
            })

            # Record individual client sizes and class counts
            for client_id, class_counts in enumerate(counts):
                record = {
                    "Distribution": label,
                    "Seed": seed,
                    "Client": client_id,
                    "Train Samples": int(sizes[client_id]),
                    "Test Samples": test_sizes[client_id]
                }

                for class_id, class_name in enumerate(CLASS_NAMES):
                    record[class_name] = int(class_counts[class_id])

                records.append(record)

            print(
                f"Validated {label} | Seed {seed} | "
                f"Min train: {min(train_sizes)} | "
                f"Max train: {max(train_sizes)} | "
                f"Min test: {min(test_sizes)}"
            )

        plot_class_heatmaps(distributions, seed)
        plot_class_proportions(distributions, seed)
        plot_dataset_sizes(distributions, seed)

    pd.DataFrame(records).to_csv(
        RESULTS_DIR / "client_distributions.csv",
        index=False
    )

    stats = pd.DataFrame(statistics)

    stats.to_csv(
        RESULTS_DIR / "partition_statistics.csv",
        index=False
    )

    print("\nPartition statistics\n")
    print(stats.round(2).to_string(index=False))

    print("\nPartition size checks passed")
    print(f"Results saved to: {RESULTS_DIR}")
    print(f"Figures saved to: {FIGURES_DIR}")


if __name__ == "__main__":
    main()