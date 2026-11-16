# Red P2 — I-FGSM / BIM attack results

Owner: Kartheek J. Run date 2026-11-16. Script: [`evaluate_bim_attack.py`](../evaluate_bim_attack.py).
Raw outputs: [`bim_attack_results.json`](bim_attack_results.json), [`bim_attack_output.txt`](bim_attack_output.txt), and the epsilon sweep in [`bim_epsilon_sweep.json`](bim_epsilon_sweep.json) / [`bim_epsilon_sweep_output.txt`](bim_epsilon_sweep_output.txt).

## Main result (Blue, 10,000 examples)

| Model | Checkpoint SHA-256 (prefix) | Blue clean | I-FGSM / BIM, ε = 8/255 |
|---|---|---:|---:|
| Baseline (`baseline_public.pt`) | `adcc5e54…` | 82.36% (8,236/10,000) | **0.00% (0/10,000)** |
| PGD-AT defended (`defended_pgd_at.pt`) | `60e37798…` | 73.65% (7,365/10,000) | **19.26% (1,926/10,000)** |

Under the same BIM attack, the defense raises adversarial accuracy from 0.00% to 19.26% (+19.26 percentage points). The cost is 8.71 percentage points of clean accuracy.

## Epsilon sweep (same α = 2/255, 20 iterations, Blue 10,000)

| ε | Baseline | PGD-AT defended | Gain |
|---|---:|---:|---:|
| 0 (clean) | 82.36% (8,236) | 73.65% (7,365) | −8.71 pp |
| 2/255 | 17.09% (1,709) | 59.15% (5,915) | +42.06 pp |
| 4/255 | 0.51% (51) | 43.79% (4,379) | +43.28 pp |
| 8/255 (main) | 0.00% (0) | 19.26% (1,926) | +19.26 pp |
| 16/255 | 0.00% (0) | 1.81% (181) | +1.81 pp |

The defense helps most at small and medium perturbations (ε ≤ 4/255). Its benefit shrinks at the 8/255 training budget and almost disappears at 16/255, twice that budget. Accuracy falls smoothly toward zero as ε grows, which is the expected pattern when gradients are informative, not masked.

## Attack method

I-FGSM, also called the Basic Iterative Method (BIM), comes from Kurakin, Goodfellow, and Bengio, "Adversarial Examples in the Physical World" (2016). It repeats FGSM in small steps. After each step, the image is clipped back into the ε-ball around the original and into the valid pixel range:

```
x_0     = x
x_{n+1} = clip_[0,1]( clip_{x,ε}( x_n + α · sign(∇_x CE(f(x_n), y)) ) )
```

BIM differs from the Red P3 PGD attack only in its starting point. BIM starts at the clean image, while PGD starts at a random point inside the ε-ball. BIM is therefore deterministic and needs no seed or restarts.

## Configuration

| Setting | Value |
|---|---|
| Norm | L-infinity |
| Epsilon (main) | 8/255 ≈ 0.031373 |
| Step size α | 2/255 |
| Iterations | 20 |
| Random start / restarts | None / none (deterministic) |
| Objective | Untargeted: maximize true-label cross-entropy |
| Access | White-box: each model is attacked with its own gradients |
| Model mode | `eval()`. Parameters and BatchNorm buffers are frozen (checked by assertions) and no optimizer is used |
| Pixel space | Raw [0,1]. Normalization happens inside `Net.forward()` |
| Data | Blue `X[40000:50000]` from `art.utils.load_dataset("cifar10")`, the same 10,000 examples for both models |
| Data identity | Verified bit-identical to `data_batch_5`. Pixel SHA-256 `58e3bbf7…`, label SHA-256 `a3a7f0cf…` |
| Library | Our own PyTorch implementation, cross-checked against ART 1.20.1 `BasicIterativeMethod` |
| Environment | Python 3.14.3, PyTorch 2.15.0+cpu, NumPy 2.5.5, CPU |

ε, α and the iteration count match the Red P3 PGD evaluation, so the BIM and PGD numbers compare directly.

## Validation

- **Clean accuracy reproduces exactly.** 8,236 and 7,365 correct, the same counts as the Blue P1/P2 records.
- **Checkpoints match.** Both SHA-256 hashes match `results/checksums.txt`, and both checkpoints loaded with `strict=True`.
- **Perturbation bounds hold.** The maximum L∞ perturbation is 0.031373, which is within ε, and all adversarial pixels lie in [0,1].
- **The models were not changed.** BatchNorm buffers were unchanged after each evaluation, and no parameter gradients were created.
- **ART cross-check.** On the first 500 Blue examples, ART's `BasicIterativeMethod` with the same settings produced bit-identical adversarial images (maximum pixel difference 0) and the same predictions (100% agreement). Both versions left 0/500 baseline and 94/500 defended images correctly classified.

## Interpretation

1. **The baseline is completely broken.** Perturbations of at most 8/255 per pixel, invisible to people, cause every Blue image to be misclassified.
2. **PGD-AT gives partial robustness.** The defended model keeps 19.26% accuracy, compared with 0% for the baseline. The defense works, but it is far from complete.
3. **BIM and PGD agree closely.** BIM gives 19.26% and Red P3 PGD gives 19.31% (1,931/10,000), a 5-image difference with the same ε, α and steps. Removing the random start barely changes attack strength, so this doesn't look like gradient masking. That would be expected because PGD-AT was trained against attacks like these.
4. **Robust accuracy is low compared with the literature.** Madry et al. report about 45% PGD accuracy at ε=8/255. The likely reasons are:
   - The CNN is small (1.56M parameters) and was trained on only 30k images with no data augmentation.
   - Half of each training batch is clean images.
   - The final epoch was kept, while training accuracy reached 99.77% against 73.65% on Blue, which points to overfitting.

   These are Blue-side observations, not attack problems.
5. **Threat-model caveat.** This is a white-box stress test. The real attacker described in PR1 has only black-box query and transfer access, so these numbers are a worst-case lower bound on robustness, not a measure of that attacker.

## Reproduce

```bash
python -m pip install -r requirements.txt    # plus `packaging`, which ART 1.20.1 needs but does not declare
python evaluate_bim_attack.py                 # main result -> results/bim_attack_results.json
python evaluate_bim_attack.py --epsilons 2 4 16 --art-check 0 --output results/bim_epsilon_sweep.json
```

The script downloads CIFAR-10 through ART into `~/.art/data` on first use. It refuses to overwrite an existing results file. The CPU runtime is about 7 minutes per model per ε.
