import numpy as np
from data import load_data

# Randomly divide data equally among clients
def partition_iid(dataset, num_clients=10, seed=42):
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(dataset))

    return [
        split.tolist()
        for split in np.array_split(indices, num_clients)
    ]


# Dirichlet partitioning, lower alpha produces more heterogeneous data
def partition_non_iid(dataset, num_clients=10, alpha=0.5, seed=42):
    rng = np.random.default_rng(seed)
    labels = np.asarray(dataset.targets)
    num_classes = len(np.unique(labels))

    client_indices = [[] for _ in range(num_clients)]

    # Distribute each class separately
    for class_id in range(num_classes):
        class_indices = np.where(labels == class_id)[0]
        rng.shuffle(class_indices)

        # Determine the proportion of this class assigned to each client
        proportions = rng.dirichlet(
            np.full(num_clients, alpha)
        )

        split_points = (
            np.cumsum(proportions)[:-1] * len(class_indices)
        ).astype(int)

        splits = np.split(class_indices, split_points)

        for client_id, split in enumerate(splits):
            client_indices[client_id].extend(split.tolist())

    # Shuffle each client's dataset
    for indices in client_indices:
        rng.shuffle(indices)

    return client_indices


# Display dataset size and class counts for each client
def print_client_distribution(dataset, partitions):
    labels = np.asarray(dataset.targets)

    print("\nClient data distributions:")
    print("Client | Total | Class counts (0-9)")
    print("-" * 70)

    for client_id, indices in enumerate(partitions):
        counts = np.bincount(
            labels[indices],
            minlength=10
        )

        print(
            f"{client_id:6d} | "
            f"{len(indices):5d} | "
            f"{counts.tolist()}"
        )


# Match each client's test distribution to its training distribution
def partition_test_like_train(
    train_data,
    test_data,
    train_partitions,
    seed=42
):
    rng = np.random.default_rng(seed)

    train_labels = np.asarray(train_data.targets)
    test_labels = np.asarray(test_data.targets)

    num_clients = len(train_partitions)
    num_classes = 10

    client_test_indices = [[] for _ in range(num_clients)]

    for class_id in range(num_classes):
        # Count training samples of this class for each client
        counts = np.array([
            np.sum(train_labels[indices] == class_id)
            for indices in train_partitions
        ], dtype=float)

        # Assign test samples using the training class proportions
        proportions = counts / counts.sum()

        class_indices = np.where(test_labels == class_id)[0]
        rng.shuffle(class_indices)

        # Multinomial sampling assigns all test images
        split_sizes = rng.multinomial(
            len(class_indices),
            proportions
        )

        start = 0
        for client_id, size in enumerate(split_sizes):
            client_test_indices[client_id].extend(
                class_indices[start:start + size].tolist()
            )
            start += size

    for indices in client_test_indices:
        rng.shuffle(indices)

    return client_test_indices


# Compare IID and non-IID partitions
if __name__ == "__main__":
    train_data, _ = load_data()

    print("IID partition")
    iid_clients = partition_iid(train_data)
    print_client_distribution(train_data, iid_clients)

    print("\nNon-IID partition")
    non_iid_clients = partition_non_iid(train_data)
    print_client_distribution(train_data, non_iid_clients)