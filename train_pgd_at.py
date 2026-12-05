"""Train a fresh Net on clean and PGD-perturbed Public CIFAR-10 images."""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from model import Net
from trainbaseline import accuracy, device, epochs, get_blue_loader, get_public_loader, lr, seed

EPSILON = 8 / 255
PGD_STEP_SIZE = 2 / 255
PGD_STEPS = 7


@torch.enable_grad()
def pgd_batch(model, x_clean, labels):
    """Generate detached L-infinity adversarial inputs in raw pixel space."""
    clean = x_clean.detach()
    # start with a random perturbation
    x_adv = (clean + torch.empty_like(clean).uniform_(-EPSILON, EPSILON)).clamp(0, 1)
    was_training = model.training
    # keep batchnorm stats unchanged during pgd
    model.eval()
    try:
        for _ in range(PGD_STEPS):
            x_adv.requires_grad_(True)
            loss = F.cross_entropy(model(x_adv), labels)
            # get gradients for the input only
            (gradient,) = torch.autograd.grad(loss, x_adv)
            with torch.no_grad():
                delta = x_adv + PGD_STEP_SIZE * gradient.sign() - clean
                # keep the perturbation within epsilon and clip pixels to [0, 1]
                x_adv = (clean + delta.clamp(-EPSILON, EPSILON)).clamp(0, 1)
    finally:
        model.train(was_training)
    return x_adv.detach()


def train_batch(model, optimizer, x_clean, labels):
    x_adv = pgd_batch(model, x_clean, labels)
    # switch back to training mode for the optimizer step
    model.train()
    # combine clean and adversarial images with the original labels
    combined_x = torch.cat([x_clean, x_adv], dim=0)
    combined_y = torch.cat([labels, labels], dim=0)
    optimizer.zero_grad()
    loss = F.cross_entropy(model(combined_x), combined_y)
    loss.backward()
    optimizer.step()
    return loss.item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path, help="Path to the official cifar-10-batches-py folder")
    args = parser.parse_args()

    torch.manual_seed(seed)
    train_loader = get_public_loader(args.data_dir)
    model = Net().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        running_loss = 0.0
        for images, labels in train_loader:
            running_loss += train_batch(model, optimizer, images.to(device), labels.to(device))
        print(f"epoch {epoch + 1:2d}/{epochs} | train loss {running_loss / len(train_loader):.4f}")

    checkpoint = Path("defended_pgd_at.pt")
    torch.save(model.state_dict(), checkpoint)
    print(f"saved checkpoint: {checkpoint.resolve()}")
    # open the blue split after saving the final checkpoint
    blue_loader = get_blue_loader(args.data_dir)
    print(f"final Blue clean accuracy: {accuracy(model, blue_loader, device):.4%}")


if __name__ == "__main__":
    main()
