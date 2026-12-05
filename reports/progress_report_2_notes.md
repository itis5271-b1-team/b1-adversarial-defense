# Progress Report 2 evidence notes

> Historical notes prepared for Progress Report 2. Statuses below describe that stage of the project. See the [final comparison and remaining work](../README.md).

Factual evidence sheet for team integration. Source artifacts are in `results/`.

PR2 is methodology/implementation focused, worth 10 points, and due November 17, 2026 at 11:59 PM according to the supplied Canvas excerpts. The preserved working overview expands the outline. These notes are evidence for team integration, not a completed Canvas submission. See `blue_p2_final_compliance.md` and README's PR1 changes table.

## Dataset Setup

Public `X[:30000]` maps to CIFAR Python batches 1–3 and is the only training/development split. Red `X[30000:40000]` maps to batch 4 and is excluded from Blue. Blue `X[40000:50000]` maps to batch 5 and is reserved for evaluation after saving each final model. The standard `test_batch` remains reserved pending instructor/final hold-out direction under the corrected protocol.

## Baseline CNN

CIFAR-10 has 60,000 32x32 RGB images in 10 classes, split into 50,000 normal training and 10,000 normal test images. Canvas's supplied example discards the second return. Neither Blue nor test_batch is confirmed as the course's shared hold-out. Alex Krizhevsky, “Learning Multiple Layers of Features from Tiny Images,” Technical Report, 2009. [Dataset and report](https://www.cs.toronto.edu/~kriz/cifar.html)

The shared `Net` has four convolution/BatchNorm/SiLU/max-pool blocks (3→64→128→256→512), global average pooling, and a 10-logit linear head. It has 1,557,066 trainable parameters and normalizes raw `[0,1]` inputs internally.

The comparison baseline uses a fresh model, Public 30k, Adam at 0.001, loader/optimizer batch up to 128, 30 epochs, seed 0, and no augmentation. `baseline_public.pt` achieved 82.36% Blue clean accuracy (8,236/10,000). Historical `baseline.pt` used Public+Blue and remains a P1 artifact.

## Attack Methodology

The assumed real attacker performs black-box, query-based, inference-time evasion, knows the CIFAR-10/CNN task, and may use public surrogate transfer. Exact learned weights, Blue data, and exact defense internals are unavailable to that attacker.

PR1 also excludes direct changes to model weights, the training algorithm, and training data. The goal is untargeted misclassification while preserving visual similarity.

Attack Testing will benchmark untargeted white-box FGSM/PGD against each comparison model, with identical Blue examples and documented shared attack settings. Eval mode must preserve BatchNorm buffers while attack generation enables input gradients. This internal stress-test access is distinct from real-attacker knowledge. Final epsilon, step size, iteration/restart counts, and implementation remain an Attack Testing decision. Actual FGSM/PGD results are **PENDING**.

FGSM takes one input-gradient sign step to increase true-label CE, followed by a valid-pixel clamp. PGD repeats ascent steps while projecting into a specified perturbation ball and clamping pixels, optionally with random starts/restarts. These are planned evaluation concepts. The chosen configuration must be documented identically for both models. [Goodfellow, Shlens, and Szegedy, “Explaining and Harnessing Adversarial Examples,” 2015](https://arxiv.org/abs/1412.6572)

## PGD-AT Implementation

`train_pgd_at.py` at `7c8f769` produced the defense using a fresh `Net`. Each Public batch gets a uniform random start in the L-infinity epsilon ball. Seven true-label CE gradient-ascent updates project around the original clean image and clamp pixels to `[0,1]`. Normalization remains inside the model.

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

## Preliminary Results

| Model | Blue clean | FGSM | PGD |
|---|---:|---:|---:|
| Baseline | 82.36% | Pending | Pending |
| PGD-AT | 73.65% | Pending | Pending |

Clean tradeoff is **-8.71 percentage points**. Final PGD-AT combined CE is 0.24668955, clean component CE is 0.03808266, and adversarial component CE is 0.45529644. Epoch losses are means of batch means, including the smaller final batch. Final baseline training CE is available only to the log's four-decimal precision, 0.0002.

This addresses the supplied PR1 instructor feedback to check the regular-vs-defense accuracy difference. PR1's 10/10 and feedback are user-supplied Canvas facts rather than independently retrieved grade records.

The November 8 frozen-model Public evaluation measured 30,000/30,000 (100.00%) for baseline and 29,930/30,000 (99.7667%) for PGD-AT. These are training-set accuracies, excluded from tuning. The baseline's very small training loss and higher Public than Blue accuracy suggest a generalization gap/potential overfitting. The clean accuracy cost alone does not establish robustness benefit.

## Pending / Unfinished

- FGSM evaluation and results.
- PGD evaluation and results with an explicitly selected configuration.
- Final clean/FGSM/PGD comparison and robustness interpretation.
- Instructor/final hold-out evaluation if applicable.
- Attacker-only performance by the authorized Red/Attack stage.
- Integration into Progress Report 2 and the presentation.
- Presentation captions must distinguish the assumed black-box query attacker from internal white-box FGSM/PGD benchmarking.

## Methodology Decisions / Limitations

Public-only training preserves the course's public/private split roles. Blue is defender-only evaluation, and matching architecture and training data make the two comparison checkpoints comparable. The intended intervention is clean-plus-PGD training with the documented larger combined optimizer batch.

Both models use final-epoch checkpoints. Blue did not drive hyperparameter tuning or epoch selection in the recorded workflow. Clean accuracy alone does not establish robustness improvement. The final hold-out protocol remains instructor-controlled. Red-only performance belongs to the Red/Attack team. Hardware/backend variation, a single seed, and retrospectively captured environment details limit exact numerical reproduction.

PR1 proposed epsilon-spread training and Blue validation/final evaluation. The later locked protocol intentionally used fixed epsilon 8/255 and Blue evaluation only. Epsilon-spread was not executed. Explain these decisions in PR2/final reporting while preserving PR1 as submitted. The earlier Public+Blue P1 baseline was corrected to Public-only training. The shared Net architecture and clean-plus-adversarial commitment were retained.

Madry et al., “Towards Deep Learning Models Resistant to Adversarial Attacks,” ICLR 2018, supports the PGD/robust-optimization rationale. [Paper](https://arxiv.org/abs/1706.06083)
