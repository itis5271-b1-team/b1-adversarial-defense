"""Verify PGD generation and one defended optimizer step with synthetic data."""

import argparse
import math

import torch

from model import Net
from train_pgd_at import EPSILON, pgd_batch, train_batch
from trainbaseline import batch_size, device, lr, seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default=device.type)
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment")
    test_device = torch.device(args.device)

    torch.manual_seed(seed)
    model = Net().to(test_device).train()
    x_clean = torch.rand(batch_size, 3, 32, 32, device=test_device)
    # include images at both ends of the pixel range
    x_clean[0].zero_()
    x_clean[1].fill_(1)
    labels = torch.randint(10, (batch_size,), device=test_device)
    original = x_clean.clone()

    batch_norms = [block.bn for block in model.features]
    bn_state = [tuple(buffer.clone() for buffer in bn.buffers()) for bn in batch_norms]
    with torch.no_grad():
        x_adv = pgd_batch(model, x_clean, labels)
    max_perturbation = (x_adv - original).abs().max().item()
    assert x_adv.device == x_clean.device and x_adv.shape == original.shape
    assert x_adv.min().item() >= 0 and x_adv.max().item() <= 1
    assert 0 < max_perturbation <= EPSILON + 1e-6
    assert torch.equal(x_clean, original)
    assert not x_adv.requires_grad and x_adv.grad_fn is None
    assert all(parameter.grad is None for parameter in model.parameters())
    assert model.training and all(bn.training for bn in batch_norms)
    for bn, before in zip(batch_norms, bn_state):
        assert all(torch.equal(current, old) for current, old in zip(bn.buffers(), before))

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    initial_weight = model.fc.weight.detach().clone()
    loss = train_batch(model, optimizer, x_clean, labels)
    assert math.isfinite(loss)
    assert not torch.equal(model.fc.weight, initial_weight)
    # batchnorm should update once for the combined training batch
    assert all(bn.num_batches_tracked.item() == 1 for bn in batch_norms)

    device_name = torch.cuda.get_device_name() if test_device.type == "cuda" else "CPU"
    print(f"{device_name}: {batch_size} clean + {batch_size} adversarial inputs")
    print(f"PGD bounds passed; max L-infinity perturbation = {max_perturbation:.10f}")
    print("Clean input unchanged; adversarial output detached; parameter grads unset after PGD")
    print("PGD preserved all BatchNorm buffers and restored training mode")
    print(f"Optimizer step passed; BatchNorm updated once; combined loss = {loss:.6f}")


if __name__ == "__main__":
    main()
