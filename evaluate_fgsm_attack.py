import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import Net

EPSILON = 8 / 255
EPS_SWEEP = [2 / 255, 4 / 255, 8 / 255, 16 / 255]
BATCH = 200
CHECKPOINTS = {"baseline": "baseline_public.pt", "defended": "defended_pgd_at.pt"}
SPLITS = {"blue": [5], "red": [4], "public": [1, 2, 3]}


def load_split(data_dir, split):
    images, labels = [], []
    for n in SPLITS[split]:
        with open(data_dir / f"data_batch_{n}", "rb") as f:
            batch = pickle.load(f, encoding="bytes")
        x = batch[b"data"].reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
        images.append(torch.tensor(x))
        labels.append(torch.tensor(batch[b"labels"], dtype=torch.long))
    return torch.cat(images), torch.cat(labels)


def load_model(path, device):
    model = Net()
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    model.requires_grad_(False)
    return model


def fgsm(model, x, y, eps):
    x = x.clone().requires_grad_(True)
    loss = F.cross_entropy(model(x), y, reduction="sum")
    (grad,) = torch.autograd.grad(loss, x)
    x_adv = x + eps * grad.sign()
    return x_adv.clamp(0, 1).detach()


def accuracy(model, images, labels, device, eps=None, source=None):
    # the transfer test generates examples with a separate source model
    if source is None:
        source = model
    correct = 0
    for i in range(0, len(labels), BATCH):
        x = images[i : i + BATCH].to(device)
        y = labels[i : i + BATCH].to(device)
        if eps is not None:
            x = fgsm(source, x, y, eps)
        with torch.no_grad():
            correct += (model(x).argmax(dim=1) == y).sum().item()
    return correct


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description="FGSM evaluation (Red P1)")
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--split", choices=list(SPLITS), default="blue")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output file already exists, pick a new name")

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    images, labels = load_split(args.data_dir, args.split)
    if args.limit:
        images, labels = images[: args.limit], labels[: args.limit]
    total = len(labels)
    print(f"device={device}  split={args.split}  examples={total}")

    models = {name: load_model(path, device) for name, path in CHECKPOINTS.items()}
    results = {
        "attack": {
            "name": "FGSM", "norm": "L-infinity", "epsilon_main": "8/255",
            "epsilon_sweep": ["2/255", "4/255", "8/255", "16/255"],
            "steps": 1, "random_start": False, "targeted": False,
            "loss": "cross-entropy (sum)", "mode": "white-box, eval mode, frozen weights",
            "library": "plain PyTorch", "pytorch": torch.__version__, "device": str(device),
        },
        "split": args.split,
        "total": total,
        "models": {},
    }

    for name, model in models.items():
        row = {"checkpoint": CHECKPOINTS[name], "sha256": sha256(CHECKPOINTS[name])}
        clean = accuracy(model, images, labels, device)
        row["clean"] = {"correct": clean, "accuracy": clean / total}
        print(f"\n{name}: clean {clean}/{total} = {clean / total:.2%}")
        for eps in EPS_SWEEP:
            correct = accuracy(model, images, labels, device, eps=eps)
            key = f"fgsm_{round(eps * 255)}"
            row[key] = {"correct": correct, "accuracy": correct / total}
            print(f"  FGSM eps {round(eps * 255):>2}/255: {correct}/{total} = {correct / total:.2%}")
        results["models"][name] = row

    transfer = accuracy(models["defended"], images, labels, device, eps=EPSILON, source=models["baseline"])
    results["transfer_baseline_to_defended_fgsm_8"] = {"correct": transfer, "accuracy": transfer / total}
    print(f"\nTransfer (crafted on baseline, tested on defended): {transfer}/{total} = {transfer / total:.2%}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "x") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()