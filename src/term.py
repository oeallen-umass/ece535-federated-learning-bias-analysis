import copy
import random

import numpy as np
import torch

from data import load_data
from model import FashionCNN
from partition import (
    partition_iid,
    partition_non_iid,
    partition_test_like_train
)
from client import train_client
from evaluate import (
    evaluate_model,
    evaluate_clients,
    evaluate_loss
)
from results import save_round_results, save_client_results

# Client-level TERM approximation
# Give higher weights to clients with higher losses
def term_average(client_weights, client_sizes, client_losses, tilt=1.0):
    sizes = np.asarray(client_sizes, dtype=float)
    losses = np.asarray(client_losses, dtype=float)

    base_weights = sizes / sizes.sum()

    # Subtract maximum score for numerical stability
    scores = tilt * losses
    scores = scores - np.max(scores)

    # Adjust sample weights based on client losses
    weights = base_weights * np.exp(scores)
    weights = weights / weights.sum()

    averaged_weights = copy.deepcopy(client_weights[0])

    for key in averaged_weights:
        averaged_weights[key] = sum(
            state[key] * float(weight)
            for state, weight in zip(client_weights, weights)
        )

    return averaged_weights, weights


def train_term(
    rounds=2,
    num_clients=10,
    distribution="non_iid",
    alpha=0.5,
    tilt=1.0,
    seed=42
):
    # Set random seeds for reproducibility
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    train_data, test_data = load_data()

    # Partition training data across clients
    if distribution == "iid":
        clients = partition_iid(
            train_data,
            num_clients=num_clients,
            seed=seed
        )

    elif distribution == "non_iid":
        clients = partition_non_iid(
            train_data,
            num_clients=num_clients,
            alpha=alpha,
            seed=seed
        )

    else:
        raise ValueError("Distribution must be 'iid' or 'non_iid'")

    global_model = FashionCNN()
    round_results = []

    print("Algorithm: TERM")
    print(f"Distribution: {distribution}")
    print(f"Number of clients: {num_clients}")
    print(f"Training rounds: {rounds}")
    print(f"Tilt: {tilt}")

    if distribution == "non_iid":
        print(f"Dirichlet alpha: {alpha}")

    # Federated training rounds
    for round_num in range(rounds):
        print(f"\nRound {round_num + 1}/{rounds}", flush=True)

        client_weights = []
        client_sizes = []
        client_losses = []
        local_training_losses = []

        for client_id, indices in enumerate(clients):
            # Measure global model loss before local training
            global_loss = evaluate_loss(
                global_model,
                train_data,
                indices
            )

            print(
                f"Training client {client_id} "
                f"({len(indices)} images) | "
                f"Global loss: {global_loss:.4f}",
                flush=True
            )

            weights, local_loss = train_client(
                global_model,
                train_data,
                indices
            )

            client_weights.append(weights)
            client_sizes.append(len(indices))
            client_losses.append(global_loss)
            local_training_losses.append(local_loss)

        # Aggregate client models using global model losses
        new_weights, aggregation_weights = term_average(
            client_weights,
            client_sizes,
            client_losses,
            tilt=tilt
        )

        global_model.load_state_dict(new_weights)

        # Sample-weighted average training loss
        avg_loss = sum(
            loss * size
            for loss, size in zip(local_training_losses, client_sizes)
        ) / sum(client_sizes)

        accuracy = evaluate_model(global_model, test_data)

        print(f"Round {round_num + 1} average loss: {avg_loss:.4f}")
        print(f"Round {round_num + 1} test accuracy: {accuracy:.2f}%")
        print("Aggregation weights:", np.round(aggregation_weights, 3).tolist())

        round_results.append((round_num + 1, avg_loss, accuracy))

    # Create test partitions based on client training distributions
    client_test_partitions = partition_test_like_train(
        train_data,
        test_data,
        clients,
        seed=seed
    )

    print("\nPer-client fairness evaluation")

    client_accuracies = evaluate_clients(
        global_model,
        test_data,
        client_test_partitions
    )

    save_round_results("term", distribution, round_results)
    save_client_results("term", distribution, client_accuracies)

    print("\nTERM training complete")

    return global_model

if __name__ == "__main__":
    model = train_term(
        rounds=2,
        num_clients=10,
        distribution="non_iid",
        alpha=0.5,
        tilt=1.0,
        seed=42
    )