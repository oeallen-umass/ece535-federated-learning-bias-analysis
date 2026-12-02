import time
import shutil
import json
from pathlib import Path

from fedavg import train_fedavg
from term import train_term
from afl import train_afl

from data import load_data
from partition import (
    partition_iid,
    partition_non_iid,
    partition_test_like_train
)


# Experiment configuration
ROUNDS = 10
NUM_CLIENTS = 10
SEEDS = [42, 43, 44]

TILT = 1.0
MIXTURE_LR = 0.1

CONFIGURATIONS = [
    ("iid", None),
    ("non_iid", 1.0),
    ("non_iid", 0.5),
    ("non_iid", 0.1)
]

RESULTS_DIR = Path("results")

EXPERIMENT_DIR = RESULTS_DIR / "final_experiments_v1"


ALGORITHMS = [
    ("fedavg", train_fedavg, {}),
    ("term", train_term, {"tilt": TILT}),
    ("afl", train_afl, {"mixture_lr": MIXTURE_LR})
]


def get_run_directory(algorithm, distribution, alpha, seed):

    if distribution == "iid":
        name = f"{algorithm}_iid_seed{seed}"
    else:
        name = (
            f"{algorithm}_non_iid_"
            f"alpha{alpha}_seed{seed}"
        )

    return EXPERIMENT_DIR / name


def validate_partitions(
    train_data,
    test_data,
    distribution,
    alpha,
    seed
):

    if distribution == "iid":

        clients = partition_iid(
            train_data,
            num_clients=NUM_CLIENTS,
            seed=seed
        )

    else:

        clients = partition_non_iid(
            train_data,
            num_clients=NUM_CLIENTS,
            alpha=alpha,
            seed=seed
        )

    test_clients = partition_test_like_train(
        train_data,
        test_data,
        clients,
        seed=seed
    )

    train_sizes = [len(indices) for indices in clients]
    test_sizes = [len(indices) for indices in test_clients]

    if min(train_sizes) == 0 or min(test_sizes) == 0:

        raise ValueError(
            f"Empty client detected: "
            f"{distribution}, alpha={alpha}, seed={seed}"
        )

    return train_sizes, test_sizes


def archive_results(
    algorithm,
    distribution,
    run_directory
):

    run_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    for suffix in ["rounds", "clients"]:

        filename = (
            f"{algorithm}_{distribution}_{suffix}.csv"
        )

        source = RESULTS_DIR / filename

        destination = run_directory / f"{suffix}.csv"

        shutil.copy2(source, destination)


def run_experiments():

    start_time = time.time()

    EXPERIMENT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    config = {
        "rounds": ROUNDS,
        "num_clients": NUM_CLIENTS,
        "seeds": SEEDS,
        "term_tilt": TILT,
        "afl_mixture_lr": MIXTURE_LR,
        "configurations": CONFIGURATIONS,
        "local_epochs": 1,
        "batch_size": 64,
        "local_learning_rate": 0.01,
        "dataset": "FashionMNIST",
        "loss_weighting": "global_model_loss"
    }

    config_path = EXPERIMENT_DIR / "config.json"

    if config_path.exists():

        with open(config_path, "r") as file:
            previous_config = json.load(file)

        if previous_config != json.loads(json.dumps(config)):
            raise ValueError(
                "Experiment settings have changed. "
                "Use a new experiment directory."
            )

    else:

        with open(config_path, "w") as file:
            json.dump(config, file, indent=4)

    train_data, test_data = load_data()

    # Validate all partitions before training
    print("\nValidating experiment configurations...")

    partition_info = {}

    for distribution, alpha in CONFIGURATIONS:

        for seed in SEEDS:

            train_sizes, test_sizes = validate_partitions(
                train_data,
                test_data,
                distribution,
                alpha,
                seed
            )

            partition_info[
                (distribution, alpha, seed)
            ] = (train_sizes, test_sizes)

            print(
                f"{distribution} | "
                f"alpha={alpha} | seed={seed} | "
                f"Minimum train size={min(train_sizes)} | "
                f"Minimum test size={min(test_sizes)}"
            )

    total_experiments = (
        len(CONFIGURATIONS)
        * len(SEEDS)
        * len(ALGORITHMS)
    )

    experiment_number = 0
    completed = 0
    skipped = 0

    for distribution, alpha in CONFIGURATIONS:

        for seed in SEEDS:

            for name, train_function, extra_args in ALGORITHMS:

                experiment_number += 1

                run_directory = get_run_directory(
                    name,
                    distribution,
                    alpha,
                    seed
                )

                completed_file = (
                    run_directory / "completed.json"
                )

                if (
                    completed_file.exists()
                    and (run_directory / "rounds.csv").exists()
                    and (run_directory / "clients.csv").exists()
                ):

                    print(
                        f"Skipping completed experiment: "
                        f"{run_directory.name}"
                    )

                    skipped += 1
                    continue

                print("\n" + "=" * 60)

                print(
                    f"EXPERIMENT {experiment_number}/"
                    f"{total_experiments}"
                )

                print(f"Algorithm: {name.upper()}")
                print(f"Distribution: {distribution}")
                print(f"Alpha: {alpha}")
                print(f"Seed: {seed}")

                print("=" * 60)

                experiment_start = time.time()

                train_function(
                    rounds=ROUNDS,
                    num_clients=NUM_CLIENTS,
                    distribution=distribution,
                    alpha=alpha if alpha is not None else 0.5,
                    seed=seed,
                    **extra_args
                )

                archive_results(
                    name,
                    distribution,
                    run_directory
                )

                elapsed = time.time() - experiment_start

                train_sizes, test_sizes = partition_info[
                    (distribution, alpha, seed)
                ]

                metadata = {
                    "algorithm": name,
                    "distribution": distribution,
                    "alpha": alpha,
                    "seed": seed,
                    "rounds": ROUNDS,
                    "runtime_seconds": elapsed,
                    "client_train_sizes": train_sizes,
                    "client_test_sizes": test_sizes
                }

                with open(completed_file, "w") as file:
                    json.dump(metadata, file, indent=4)

                completed += 1

                print(
                    f"\nExperiment completed in "
                    f"{elapsed / 60:.2f} minutes"
                )

                print(
                    f"Results saved to: {run_directory}"
                )

    total_time = time.time() - start_time

    print("\n" + "=" * 60)
    print("ALL EXPERIMENTS COMPLETE")
    print(f"New experiments completed: {completed}")
    print(f"Previously completed: {skipped}")
    print(f"Total time: {total_time / 60:.2f} minutes")
    print(f"Results directory: {EXPERIMENT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    run_experiments()