"""Red P2 I-FGSM / BIM attack evaluation against baseline_public.pt and defended_pgd_at.pt.

I-FGSM, also called the Basic Iterative Method (BIM; Kurakin, Goodfellow, and Bengio, 2016),
repeats small FGSM steps and projects back into the L-infinity epsilon ball after each step:

    x_0     = x
    x_{n+1} = clip_[0,1]( clip_{x, eps}( x_n + alpha * sign(grad_x CE(f(x_n), y)) ) )

It differs from PGD (evaluate_pgd_attack.py) only by starting at the clean image instead of a
random point in the epsilon ball, so it is deterministic.

Attack configuration (documented per ATTACK_HANDOFF.md requirements):
  Norm:          L-infinity
  Epsilon:       8/255 (main result); optional sweep via --epsilons
  Step (alpha):  2/255
  Iterations:    20
  Random start:  no (starts at the clean image)
  Restarts:      none (deterministic, single run)
  Targeted:      no (untargeted, maximize true-label cross-entropy)
  Attack mode:   white-box (each model attacked with its own gradients)
  Model mode:    eval(); weights and BatchNorm buffers frozen, no optimizer
  Data:          Blue split X[40000:50000] from art.utils.load_dataset("cifar10"),
                 identical to data_batch_5; 10,000 examples, same for both models

Epsilon, alpha, and iterations match the Red P3 PGD evaluation, so BIM and PGD results are
directly comparable. The implementation is cross-checked against ART's BasicIterativeMethod on
the first --art-check examples.
"""

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import Net
from trainbaseline import device

REPO = Path(__file__).resolve().parent
CHECKPOINTS = {"baseline": "baseline_public.pt", "defended": "defended_pgd_at.pt"}
CLEAN_REFERENCE = {"baseline": 8236, "defended": 7365}  # recorded Blue clean counts
EVAL_BATCH = 200


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def recorded_checksums():
    rows = (REPO / "results" / "checksums.txt").read_text().split("\n")
    return {name: digest for digest, name in (row.split() for row in rows if row.strip())}


def load_blue():
    """Blue split exactly as the course's ART snippet defines it, as NCHW float tensors in [0,1]."""
    from art.utils import load_dataset

    (X, y), _, min_, max_ = load_dataset(str("cifar10"))
    assert (float(min_), float(max_)) == (0.0, 1.0)
    x_blue, y_blue = X[40000:50000], y[40000:50000]
    images = torch.from_numpy(np.ascontiguousarray(x_blue, dtype=np.float32)).permute(0, 3, 1, 2).contiguous()
    labels = torch.from_numpy(np.argmax(y_blue, axis=1)).long()
    assert images.shape == (10000, 3, 32, 32) and labels.shape == (10000,)
    assert images.min().item() >= 0 and images.max().item() <= 1
    # recover the original byte values for the data hash
    pixels_uint8 = (images * 255).round().to(torch.uint8).numpy()
    identity = {
        "source": 'art.utils.load_dataset("cifar10"), X[40000:50000] (equals data_batch_5)',
        "count": len(labels),
        "pixels_uint8_nchw_sha256": sha256_bytes(pixels_uint8.tobytes()),
        "labels_int64_sha256": sha256_bytes(labels.numpy().tobytes()),
    }
    return images, labels, identity


def load_model(name, expected_digest):
    path = REPO / CHECKPOINTS[name]
    digest = sha256_bytes(path.read_bytes())
    assert digest == expected_digest, f"{path.name} does not match results/checksums.txt"
    model = Net()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    model.to(device).eval()
    model.requires_grad_(False)  # input gradients only; parameters stay frozen
    return model, digest


@torch.enable_grad()
def bim_batch(model, x_clean, labels, epsilon, alpha, steps):
    """Untargeted L-infinity I-FGSM/BIM in raw [0,1] pixel space, starting at the clean image."""
    clean = x_clean.detach()
    x_adv = clean.clone()
    for _ in range(steps):
        x_adv.requires_grad_(True)
        loss = F.cross_entropy(model(x_adv), labels)
        (grad,) = torch.autograd.grad(loss, x_adv)
        with torch.no_grad():
            delta = (x_adv + alpha * grad.sign() - clean).clamp(-epsilon, epsilon)
            x_adv = (clean + delta).clamp(0, 1)
    return x_adv.detach()


def evaluate(model, images, labels, attack=None):
    """Return (correct, total, max L-inf perturbation); checks frozen buffers and bounds."""
    buffers_before = {k: v.clone() for k, v in model.named_buffers()}
    correct, max_pert = 0, 0.0
    for start in range(0, len(labels), EVAL_BATCH):
        x = images[start : start + EVAL_BATCH].to(device)
        y = labels[start : start + EVAL_BATCH].to(device)
        if attack is not None:
            x_adv = attack(model, x, y)
            assert x_adv.min().item() >= 0 and x_adv.max().item() <= 1
            max_pert = max(max_pert, (x_adv - x).abs().max().item())
            x = x_adv
        with torch.no_grad():
            correct += (model(x).argmax(dim=1) == y).sum().item()
    assert all(torch.equal(v, buffers_before[k]) for k, v in model.named_buffers())
    assert all(p.grad is None for p in model.parameters())
    return correct, len(labels), max_pert


def art_cross_check(model, images, labels, epsilon, alpha, steps, count):
    """Compare this BIM with ART's BasicIterativeMethod on the first `count` Blue examples."""
    from art.attacks.evasion import BasicIterativeMethod
    from art.estimators.classification import PyTorchClassifier

    classifier = PyTorchClassifier(
        model=model, loss=torch.nn.CrossEntropyLoss(), input_shape=(3, 32, 32), nb_classes=10,
        clip_values=(0.0, 1.0), device_type="gpu" if device.type == "cuda" else "cpu",
    )
    attack = BasicIterativeMethod(classifier, eps=epsilon, eps_step=alpha, max_iter=steps,
                                  targeted=False, batch_size=EVAL_BATCH, verbose=False)
    x = images[:count]
    y = labels[:count]
    x_art = torch.from_numpy(attack.generate(x=x.numpy(), y=np.eye(10, dtype=np.float32)[y.numpy()]))
    x_ours = torch.cat([bim_batch(model, x[i : i + EVAL_BATCH].to(device), y[i : i + EVAL_BATCH].to(device),
                                  epsilon, alpha, steps).cpu() for i in range(0, count, EVAL_BATCH)])
    model.eval()
    with torch.no_grad():
        pred_art = model(x_art.to(device)).argmax(1).cpu()
        pred_ours = model(x_ours.to(device)).argmax(1).cpu()
    return {
        "examples": count,
        "art_correct": int((pred_art == y).sum()),
        "ours_correct": int((pred_ours == y).sum()),
        "prediction_agreement": float((pred_art == pred_ours).float().mean()),
        "max_abs_pixel_difference": float((x_art - x_ours).abs().max()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=REPO / "results" / "bim_attack_results.json",
                        help="New JSON result file (refuses to overwrite)")
    parser.add_argument("--epsilons", type=float, nargs="+", default=[8.0],
                        help="Epsilon values in /255 units; the first is the main result (default: 8)")
    parser.add_argument("--alpha", type=float, default=2.0, help="Step size in /255 units (default: 2)")
    parser.add_argument("--steps", type=int, default=20, help="BIM iterations (default: 20)")
    parser.add_argument("--art-check", type=int, default=500,
                        help="Examples for the ART BasicIterativeMethod cross-check at the main epsilon (0 skips)")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} already exists; preserve the recorded evaluation artifact")

    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True, warn_only=True)
    alpha = args.alpha / 255
    print(f"Device: {device}; torch {torch.__version__}")
    print("Loading Blue split via art.utils.load_dataset('cifar10') ...", flush=True)
    images, labels, data_identity = load_blue()
    print(f"Loaded {data_identity['count']} Blue examples.", flush=True)

    checksums = recorded_checksums()
    import art

    results = {
        "attack": "I-FGSM / BIM (Basic Iterative Method)",
        "attack_config": {
            "norm": "L-infinity",
            "epsilon_main": args.epsilons[0] / 255,
            "epsilon_main_over_255": args.epsilons[0],
            "step_size_alpha": alpha,
            "step_size_alpha_over_255": args.alpha,
            "iterations": args.steps,
            "random_start": False,
            "restarts": 0,
            "targeted": False,
            "loss": "cross-entropy on true label",
            "attack_mode": "white-box, each model attacked with its own gradients",
            "model_mode": "eval(), frozen parameters and BatchNorm buffers, no optimizer",
            "pixel_space": "raw [0,1], normalization inside Net.forward()",
            "implementation": "evaluate_bim_attack.py (PyTorch), cross-checked with ART BasicIterativeMethod",
        },
        "data": data_identity,
        "environment": {
            "python": platform.python_version(), "pytorch": torch.__version__, "numpy": np.__version__,
            "adversarial_robustness_toolbox": art.__version__,
            "device": torch.cuda.get_device_name() if device.type == "cuda" else f"CPU ({platform.processor()})",
        },
        "models": {},
    }

    for name in CHECKPOINTS:
        print(f"\n=== {name} ({CHECKPOINTS[name]}) ===", flush=True)
        model, digest = load_model(name, checksums[CHECKPOINTS[name]])
        entry = {"checkpoint": CHECKPOINTS[name], "sha256": digest}

        clean_correct, total, _ = evaluate(model, images, labels)
        entry["clean"] = {"correct": clean_correct, "total": total, "accuracy": clean_correct / total,
                          "matches_recorded_reference": clean_correct == CLEAN_REFERENCE[name]}
        print(f"  Clean: {clean_correct}/{total} = {clean_correct / total:.2%}"
              f" (recorded reference {CLEAN_REFERENCE[name]})", flush=True)

        entry["bim"] = []
        for eps_255 in args.epsilons:
            eps = eps_255 / 255
            t0 = time.time()
            attack = lambda m, x, y, eps=eps: bim_batch(m, x, y, eps, alpha, args.steps)  # noqa: E731
            correct, total, max_pert = evaluate(model, images, labels, attack)
            assert max_pert <= eps + 1e-6
            entry["bim"].append({"epsilon": eps, "epsilon_over_255": eps_255, "correct": correct, "total": total,
                                 "accuracy": correct / total, "max_linf_perturbation": max_pert,
                                 "seconds": round(time.time() - t0, 1)})
            print(f"  BIM eps={eps_255:g}/255: {correct}/{total} = {correct / total:.2%}"
                  f"  (max pert {max_pert:.6f}, {time.time() - t0:.0f}s)", flush=True)

        if args.art_check > 0:
            check = art_cross_check(model, images, labels, args.epsilons[0] / 255, alpha, args.steps, args.art_check)
            entry["art_cross_check"] = check
            print(f"  ART cross-check ({check['examples']} ex): ART {check['art_correct']} vs ours "
                  f"{check['ours_correct']} correct; agreement {check['prediction_agreement']:.2%}; "
                  f"max pixel diff {check['max_abs_pixel_difference']:.2e}", flush=True)

        results["models"][name] = entry
        del model

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
        f.write("\n")
    print(f"\nResults written to {args.output}")

    print("\n=== Summary (Blue, 10,000 examples) ===")
    print(f"{'Model':<10} {'Clean':>20} " + " ".join(f"{f'BIM {e:g}/255':>20}" for e in args.epsilons))
    for name, m in results["models"].items():
        cells = [f"{m['clean']['correct']}/{m['clean']['total']} ({m['clean']['accuracy']:.2%})"]
        cells += [f"{r['correct']}/{r['total']} ({r['accuracy']:.2%})" for r in m["bim"]]
        print(f"{name:<10} " + " ".join(f"{c:>20}" for c in cells))


if __name__ == "__main__":
    main()
