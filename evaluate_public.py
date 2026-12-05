"""Measure clean Public training-set accuracy of both frozen comparison models."""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from model import Net
from trainbaseline import device, get_public_loader


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.no_grad()
def evaluate(model, loader, target_device):
    model.eval()
    before = {name: value.clone() for name, value in model.named_buffers()}
    correct = 0
    total = 0
    for images, labels in loader:
        predictions = model(images.to(target_device)).argmax(dim=1)
        correct += (predictions == labels.to(target_device)).sum().item()
        total += labels.numel()
    assert all(torch.equal(value, before[name]) for name, value in model.named_buffers())
    assert all(parameter.grad is None for parameter in model.parameters())
    return correct, total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path, help="Official cifar-10-batches-py folder")
    parser.add_argument("--output", required=True, type=Path, help="New JSON result file")
    parser.add_argument("--device", choices=("cpu", "cuda"), default=device.type)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; preserve the recorded evaluation artifact")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment")

    target_device = torch.device(args.device)
    # reuse the public dataset in the same order for both checkpoints
    public = get_public_loader(args.data_dir).dataset
    assert len(public) == 30000
    loader = DataLoader(public, batch_size=500, shuffle=False)
    repo = Path(__file__).resolve().parent
    results = []
    for name in ("baseline_public.pt", "defended_pgd_at.pt"):
        checkpoint = repo / name
        digest = sha256(checkpoint)
        model = Net().to(target_device)
        model.load_state_dict(torch.load(checkpoint, map_location=target_device, weights_only=True), strict=True)
        model.requires_grad_(False)
        correct, total = evaluate(model, loader, target_device)
        assert total == 30000 and sha256(checkpoint) == digest
        row = {"checkpoint": name, "sha256": digest, "correct": correct, "total": total,
               "accuracy_percent": 100 * correct / total}
        results.append(row)
        print(f"{name}: Public clean {correct}/{total} = {row['accuracy_percent']:.6f}%", flush=True)
        del model

    record = {
        "split": "Public X[:30000], data_batch_1 through data_batch_3",
        "interpretation": "Training-set performance; excluded from model selection and tuning",
        "mode": "eval, no gradients or optimizer, frozen parameters, unchanged buffers",
        "evaluation_batch_size": 500,
        "python": platform.python_version(), "pytorch": torch.__version__, "numpy": np.__version__,
        "device": torch.cuda.get_device_name() if target_device.type == "cuda" else "CPU",
        "results": results,
    }
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(record, file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
