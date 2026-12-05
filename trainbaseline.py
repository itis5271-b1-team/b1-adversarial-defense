
import argparse
import pickle
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, TensorDataset

from model import Net

"""Baseline training for Blue Team B1 (CIFAR-10)

Settings:
    optimizer Adam, lr 0.001, batch size 128, 30 epochs, seed 0,
    no data augmentation, no Normalize in the data pipeline
    (mean/std normalization happens inside the model).

Output: baseline_public.pt (state_dict of model.Net).
Train on Public, then evaluate the final checkpoint once on Blue.
"""

seed = 0
lr = 0.001
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
epochs = 30
batch_size = 128

def load_batch(data_dir, batch_number):
    with (data_dir / f"data_batch_{batch_number}").open("rb") as file:
        batch = pickle.load(file, encoding="bytes")
    pixels = batch[b"data"].reshape(10_000, 3, 32, 32).transpose(0, 2, 3, 1)
    images = torch.tensor(pixels.astype(np.float32) / 255.0).permute(0, 3, 1, 2)
    labels = torch.tensor(batch[b"labels"], dtype=torch.long)
    return TensorDataset(images, labels)


def get_public_loader(data_dir):
    # only train on public data
    public = ConcatDataset([load_batch(data_dir, number) for number in (1, 2, 3)])
    return DataLoader(public, batch_size=batch_size, shuffle=True)


def get_blue_loader(data_dir):
    return DataLoader(load_batch(data_dir, 5), batch_size=500, shuffle=False)

def accuracy(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():

        for data in loader:
            images, labels = data
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        return correct / total

def main():
    parser = argparse.ArgumentParser(description="Train the baseline on Public CIFAR-10.")
    parser.add_argument("data_dir", type=Path, help="Path to the official cifar-10-batches-py folder")
    args = parser.parse_args()

    torch.manual_seed(seed)
    train_loader = get_public_loader(args.data_dir)

    model = Net().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        running_loss = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            loss = criterion(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f"epoch {epoch + 1:2d}/{epochs} | train loss {running_loss / len(train_loader):.4f}")

    checkpoint = Path("baseline_public.pt")
    torch.save(model.state_dict(), checkpoint)
    print(f"saved checkpoint: {checkpoint.resolve()}")
    # open the blue split after saving the final checkpoint
    blue_loader = get_blue_loader(args.data_dir)
    print(f"final Blue clean accuracy: {accuracy(model, blue_loader, device):.4%}")

if __name__ == '__main__':
    main()

