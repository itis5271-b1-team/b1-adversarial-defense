"""Red P3 PGD attack evaluation against baseline_public.pt and defended_pgd_at.pt.

Runs white-box untargeted PGD (L-infinity) on the Blue split (data_batch_5)
and writes results to results/pgd_attack_results.json.

Attack configuration (documented per ATTACK_HANDOFF.md requirements):
  Norm:         L-infinity
  Epsilon:      8/255
  PGD alpha:    2/255
  PGD steps:    20
  Random start: yes (uniform within epsilon ball, then clamped to [0,1])
  Restarts:     1
  Targeted:     no (untargeted, maximize cross-entropy)
  Attack mode:  white-box (each model attacked with its own gradients)
  Data:         Blue split, data_batch_5, 10,000 examples, eval mode, no optimizer
"""

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import Net
from trainbaseline import device

EPSILON = 8 / 255
PGD_ALPHA = 2 / 255
PGD_STEPS = 20
EVAL_BATCH = 200


def load_blue(data_dir: Path):
    with (data_dir / "data_batch_5").open("rb") as f:
        batch = pickle.load(f, encoding="bytes")
    pixels = batch[b"data"].reshape(10_000, 3, 32, 32).transpose(0, 2, 3, 1)
    images = torch.tensor(pixels.astype(np.float32) / 255.0).permute(0, 3, 1, 2)
    labels = torch.tensor(batch[b"labels"], dtype=torch.long)
    return images, labels


def load_model(checkpoint: Path) -> torch.nn.Module:
    model = Net()
    model.load_state_dict(
        torch.load(checkpoint, map_location="cpu", weights_only=True),
        strict=True,
    )
    # hold batchnorm stats fixed during evaluation
    model.to(device).eval()
    return model


@torch.enable_grad()
def pgd_batch(model, x_clean, labels):
    clean = x_clean.detach()
    x_adv = (clean + torch.empty_like(clean).uniform_(-EPSILON, EPSILON)).clamp(0, 1)
    for _ in range(PGD_STEPS):
        x_adv.requires_grad_(True)
        loss = F.cross_entropy(model(x_adv), labels)
        (grad,) = torch.autograd.grad(loss, x_adv)
        with torch.no_grad():
            delta = (x_adv + PGD_ALPHA * grad.sign() - clean).clamp(-EPSILON, EPSILON)
            x_adv = (clean + delta).clamp(0, 1)
    return x_adv.detach()


def evaluate(model, images, labels, attack_fn=None):
    correct = 0
    total = len(labels)
    for start in range(0, total, EVAL_BATCH):
        x = images[start : start + EVAL_BATCH].to(device)
        y = labels[start : start + EVAL_BATCH].to(device)
        if attack_fn is not None:
            x = attack_fn(model, x, y)
        with torch.no_grad():
            preds = model(x).argmax(dim=1)
        correct += (preds == y).sum().item()
    return correct, total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path, help="Path to cifar-10-batches-py folder")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/pgd_attack_results.json"),
        help="Output JSON path (default: results/pgd_attack_results.json)",
    )
    args = parser.parse_args()

    print(f"Device: {device}")
    print("Loading Blue split (data_batch_5)...")
    images, labels = load_blue(args.data_dir)
    print(f"Loaded {len(labels)} examples.")

    checkpoints = {
        "baseline": Path("baseline_public.pt"),
        "defended": Path("defended_pgd_at.pt"),
    }

    results = {
        "attack_config": {
            "norm": "L-infinity",
            "epsilon": float(EPSILON),
            "pgd_alpha": float(PGD_ALPHA),
            "pgd_steps": PGD_STEPS,
            "random_start": True,
            "restarts": 1,
            "targeted": False,
            "attack_mode": "white-box",
            "data_split": "Blue (data_batch_5)",
            "total_examples": len(labels),
        },
        "models": {},
    }

    for name, ckpt in checkpoints.items():
        print(f"\n=== {name} ({ckpt}) ===")
        model = load_model(ckpt)

        t0 = time.time()
        clean_correct, total = evaluate(model, images, labels)
        print(f"  Clean:  {clean_correct}/{total} = {clean_correct/total:.4%}  ({time.time()-t0:.1f}s)")

        t0 = time.time()
        pgd_correct, _ = evaluate(model, images, labels, pgd_batch)
        print(f"  PGD:    {pgd_correct}/{total} = {pgd_correct/total:.4%}  ({time.time()-t0:.1f}s)")

        results["models"][name] = {
            "checkpoint": str(ckpt),
            "clean": {"correct": clean_correct, "total": total, "accuracy": clean_correct / total},
            "pgd":   {"correct": pgd_correct,   "total": total, "accuracy": pgd_correct   / total},
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults written to {args.output}")

    print("\n=== Summary Table ===")
    print(f"{'Model':<12} {'Clean':>22} {'PGD':>22}")
    for name, m in results["models"].items():
        c = f"{m['clean']['correct']}/{m['clean']['total']} ({m['clean']['accuracy']:.2%})"
        p = f"{m['pgd']['correct']}/{m['pgd']['total']} ({m['pgd']['accuracy']:.2%})"
        print(f"{name:<12} {c:>22} {p:>22}")


if __name__ == "__main__":
    main()
