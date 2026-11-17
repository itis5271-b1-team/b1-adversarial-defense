# Progress Report 2 evidence notes

Factual evidence sheet for the November 17, 2026 submission. The Blue comparison below uses the completed merged evaluations and the seed-0 PGD rerun.

PR2 is methodology/implementation focused, worth 10 points, and due November 17, 2026 at 11:59 PM according to the supplied Canvas excerpts. The preserved working overview expands the outline. These notes are evidence for team integration, not a completed Canvas submission. See `blue_p2_final_compliance.md` and README's PR1 changes table.

## Dataset Setup

Public `X[:30000]` maps to CIFAR Python batches 1–3 and is the only training/development split. Red `X[30000:40000]` maps to the attacker-only batch 4 and has a separate FGSM result. Blue `X[40000:50000]` maps to the defender-only batch 5 and is used for evaluation after saving each final model. The instructor controls the shared final hold-out, whose identity and protocol remain unresolved.

CIFAR-10 has 60,000 RGB images, 10 classes, and 32×32 pixels per image. The course slices the 50,000 standard training examples and discards the second ART return, the 10,000-image standard test set. [Dataset and report](https://www.cs.toronto.edu/~kriz/cifar.html)

## Baseline CNN

The shared `Net` has four convolution/BatchNorm/SiLU/max-pool blocks (3→64→128→256→512), global average pooling, and a 10-logit linear head. It has 1,557,066 trainable parameters and normalizes raw `[0,1]` inputs internally.

The comparison baseline uses a fresh model, Public 30k, Adam at 0.001, loader/optimizer batch up to 128, 30 epochs, seed 0, and no augmentation. `baseline_public.pt` achieved 82.36% Blue clean accuracy (8,236/10,000). Historical `baseline.pt` used Public+Blue and remains a P1 artifact.

## Threat model

The assumed real attacker performs black-box, query-based, inference-time evasion, knows the CIFAR-10/CNN task, and may use public surrogate transfer. Exact learned weights, Blue data, and exact defense internals are unavailable to that attacker.

PR1 also excludes direct changes to model weights, the training algorithm, and training data. The goal is untargeted misclassification while preserving visual similarity.

## Internal evaluation distinction

The internal FGSM, I-FGSM/BIM, and PGD evaluations are untargeted white-box stress tests. They use each target model's own input gradients on identical Blue samples. All three use true-label cross-entropy, raw `[0,1]` pixels, norm bound L-infinity 8/255, evaluation mode, and fixed model weights with no optimizer. Normalization occurs inside `Net`. The assumed real attacker has only the query and transfer capabilities described above.

FGSM and PGD read the selected batches directly. The historical BIM run loaded the full CIFAR-10 dataset through ART before slicing Blue. Its artifact hashes match the pixels and labels of official batch 5, and only Blue entered its computations. The BIM evaluator and the instrumentation used to record the seeded PGD artifact checked evaluation bounds and model buffers. FGSM's single signed step plus pixel clamp enforces the bound by construction, and eval mode freezes BatchNorm statistics.

### FGSM (Red P1)

FGSM takes one signed input-gradient step to increase true-label CE, with epsilon 8/255 for the main result, and clamps the result to valid pixels. Blue CPU results were **153/10,000 baseline** and **2,610/10,000 defended**. [Method paper](https://arxiv.org/abs/1412.6572) · [CPU artifact](../results/fgsm_blue.json)

### I-FGSM/BIM (Red P2)

BIM starts at the clean image. It uses 20 signed-gradient updates of 2/255, projecting back into the 8/255 ball around the clean image and clamping to `[0,1]` at each step. Blue results were **0/10,000 baseline** and **1,926/10,000 defended**. The author recorded pixel-identical agreement with ART BasicIterativeMethod on the first 500 Blue images for each model. [BIM evidence and sweep](../results/red_p2_bim_results.md)

### PGD (Red P3)

PGD uses the same projection and 20 steps at 2/255, with one random start in the 8/255 budget. The canonical run uses seed 0 and records PyTorch, device, sample counts, checkpoint hashes, and verified bounds. It produced **0/10,000 baseline** and **1,932/10,000 defended**. The original unseeded run's 1,931/10,000 remains archived. [Seeded result](../results/pgd_blue_seed0.json) · [Original run](../results/pgd_attack_results.json)

To reproduce the counts, seed PyTorch before launching the original evaluator. Run from the repository root with the extracted CIFAR-10 Python batches and an unused output path. The original evaluator writes its standard JSON, while the canonical artifact also includes the runtime and bounds captured during its evaluation. The counts were verified on the recorded PyTorch/ROCm backend.

```bash
python -c "import runpy, torch; torch.manual_seed(0); runpy.run_path('evaluate_pgd_attack.py', run_name='__main__')" cifar-10-batches-py --output results/pgd_blue_repeat.json
```

## PGD-AT Implementation

`train_pgd_at.py` at `7c8f769` produced the defense using a fresh `Net`. Each Public batch gets a uniform random start in the L-infinity 8/255 ball. The seven training steps use 2/255 true-label CE gradient-ascent updates, projection around the clean image, and a `[0,1]` clamp. Normalization remains inside the model. The separate PGD evaluation used 20 steps.

PGD temporarily uses eval mode, keeps gradients enabled, obtains only input gradients through `torch.autograd.grad`, and returns detached inputs. BatchNorm buffers remain fixed in the inner loop. The optimizer uses train mode, concatenates the clean and adversarial inputs with duplicate labels, and minimizes one mean CE. Clean and adversarial groups have equal weight. BatchNorm updates once per optimizer batch.

A temporary reporting wrapper measured detached clean/adversarial CE from the same combined forward. Its original source is preserved in `results/provenance/run_pgd_with_reporting.py.txt`. It added reporting and data-access logging around the committed trainer. The trainer itself reports combined CE. There were 235 optimizer batches per epoch and 7,050 total.

## Important Hyperparameters

| Setting | Baseline | PGD-AT |
|---|---|---|
| Initialization | Fresh Net | Fresh Net |
| Training data | Public 30k | Public 30k |
| Optimizer / learning rate | Adam / 0.001 | Adam / 0.001 |
| Epochs / seed | 30 / 0 | 30 / 0 |
| Augmentation | None | None |
| Loader batch | 128 clean | 128 clean |
| Optimizer batch | Up to 128 | Up to 256 (128 clean + 128 adversarial) |
| Final partial optimizer batch | 48 | 96 |
| PGD norm / epsilon | N/A | L-infinity / 8/255 |
| PGD step size / training steps | N/A | 2/255 / 7 |
| PGD initialization | N/A | Random within budget, then pixel clamp |
| Input bounds / normalization | Raw [0,1], internal mean/std | Raw [0,1], internal mean/std |
| Checkpoint choice | Epoch 30 | Epoch 30 |
| Blue evaluation | Once after save | Once after save |

## Results

### Canonical Blue comparison

| Model | Blue clean | FGSM 8/255 | I-FGSM/BIM 8/255 | PGD 8/255 |
|---|---:|---:|---:|---:|
| Baseline | 82.36% (8,236/10,000) | 1.53% (153/10,000) | 0.00% (0/10,000) | 0.00% (0/10,000) |
| PGD-AT | 73.65% (7,365/10,000) | 26.10% (2,610/10,000) | 19.26% (1,926/10,000) | 19.32% (1,932/10,000) |

Regular training reached **82.36%** Blue clean accuracy and PGD-AT reached **73.65%**, a **−8.71 percentage-point** clean cost. PGD-AT improves empirical adversarial accuracy by **24.57 points for FGSM**, **19.26 for BIM**, and **19.32 for PGD** under the tested settings. These finite white-box evaluations provide empirical evidence rather than a robustness certificate.

Final PGD-AT combined CE is 0.24668955, clean component CE is 0.03808266, and adversarial component CE is 0.45529644. Epoch losses are means of batch means, including the smaller final batch. Final baseline training CE is approximately 0.0002 at recorded precision.

This addresses the supplied PR1 instructor feedback to check the regular-vs-defense accuracy difference. PR1's 10/10 and feedback are user-supplied Canvas facts rather than independently retrieved grade records.

### Separate FGSM evidence

| Split and interpretation | Baseline clean | Baseline FGSM 8/255 | PGD-AT clean | PGD-AT FGSM 8/255 |
|---|---:|---:|---:|---:|
| Red attacker-only | 81.37% (8,137/10,000) | 1.49% (149/10,000) | 72.45% (7,245/10,000) | 25.20% (2,520/10,000) |
| Public training set | 100.00% (30,000/30,000) | 1.66% (497/30,000) | 99.77% (29,930/30,000) | 91.76% (27,529/30,000) |

This Red evidence is FGSM only. Public accuracy measures the training set. The baseline's small training CE and higher Public than Blue accuracy suggest a generalization gap and possible overfitting. [Red artifact](../results/fgsm_red.json) · [Public artifact](../results/fgsm_public.json)

The GPU Blue FGSM cross-check returned 8,237 vs 8,236 baseline clean and the same 7,365 defended clean. FGSM counts were 156 and 2,611. The one-image clean discrepancy is consistent with backend floating-point differences. The CPU run is canonical because its clean counts reproduce both original references exactly. [GPU artifact](../results/fgsm_blue_gpu.json)

The separate baseline-crafted FGSM transfer proxy at 8/255 left **6,906/10,000** Blue, **6,819/10,000** Red, and **29,896/30,000** Public inputs correctly classified by the defense. It uses gradients from the baseline only and approximates surrogate-to-target transfer. It is separate from the primary white-box comparison and from a live query benchmark. [Blue proxy artifact](../results/fgsm_blue.json)

## Remaining work

- Obtain instructor direction for the identity and protocol of the shared final hold-out.
- Integrate the evidence into the submitted report and final presentation, with the black-box threat/white-box benchmark distinction and all splits labeled.

## Methodology Decisions / Limitations

Public-only training preserves the course's public/private split roles. Blue is defender-only evaluation, and matching architecture and training data make the two comparison checkpoints comparable. The intended intervention is clean-plus-PGD training with the documented larger combined optimizer batch.

Both models use final-epoch checkpoints. Blue did not drive hyperparameter tuning or epoch selection in the recorded workflow. The evidence supports improved empirical robustness for the specified attacks on Blue. Hardware/backend variation, a single seeded PGD run, and retrospectively captured training environment details limit exact numerical reproduction.

PR1 proposed epsilon-spread training and Blue validation/final evaluation. The later locked protocol intentionally used fixed epsilon 8/255 and Blue evaluation only. Epsilon-spread was not executed. Explain these decisions in PR2/final reporting while preserving PR1 as submitted. The earlier Public+Blue P1 baseline was corrected to Public-only training. The shared Net architecture and clean-plus-adversarial commitment were retained.

Madry et al., “Towards Deep Learning Models Resistant to Adversarial Attacks,” ICLR 2018, supports the PGD/robust-optimization rationale. [Paper](https://arxiv.org/abs/1706.06083)
