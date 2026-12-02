import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from data import load_data
from model import FashionCNN

# Evaluate global model loss on a client's data before local training
def evaluate_loss(model, dataset, indices, batch_size=128):
    previous_mode = model.training
    model.eval()

    client_data = Subset(dataset, indices)

    if len(client_data) == 0:
        raise ValueError("Cannot evaluate an empty client")

    # Separate generator to preserve the training random state
    generator = torch.Generator()
    generator.manual_seed(0)

    loader = DataLoader(
        client_data,
        batch_size=batch_size,
        shuffle=False,
        generator=generator
    )

    criterion = nn.CrossEntropyLoss(reduction="sum")

    total_loss = 0
    total_samples = 0

    with torch.no_grad():
        for images, labels in loader:
            predictions = model(images)
            loss = criterion(predictions, labels)

            total_loss += loss.item()
            total_samples += labels.size(0)

    model.train(previous_mode)

    return total_loss / total_samples

# Evaluate model accuracy on test data
def evaluate_model(model, test_data, batch_size=128):
    model.eval()

    loader = DataLoader(
        test_data,
        batch_size=batch_size,
        shuffle=False
    )

    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            predictions = model(images)
            predicted_classes = predictions.argmax(dim=1)

            correct += (predicted_classes == labels).sum().item()
            total += labels.size(0)

    return 100 * correct / total


# Evaluate individual client accuracy and fairness metrics
def evaluate_clients(model, test_data, client_partitions):
    accuracies = []

    for client_id, indices in enumerate(client_partitions):
        client_test_data = Subset(test_data, indices)
        accuracy = evaluate_model(model, client_test_data)

        accuracies.append(accuracy)

        print(f"Client {client_id} test accuracy: {accuracy:.2f}%")

    print("\nFairness metrics:")
    print(f"Mean client accuracy: {np.mean(accuracies):.2f}%")
    print(f"Worst client accuracy: {np.min(accuracies):.2f}%")
    print(f"Accuracy standard deviation: {np.std(accuracies):.2f}")

    return accuracies


# Test evaluation functions on an untrained model
if __name__ == "__main__":
    train_data, test_data = load_data()
    model = FashionCNN()

    accuracy = evaluate_model(model, test_data)
    loss = evaluate_loss(model, train_data, list(range(1000)))

    print(f"Untrained model accuracy: {accuracy:.2f}%")
    print(f"Untrained model loss: {loss:.4f}")