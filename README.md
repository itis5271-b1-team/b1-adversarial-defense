# B1 Blue Team — CIFAR-10 Adversarial Example Defense

ITIS 5271 Team B1 compares standard CNN training with PGD adversarial training on CIFAR-10. Both models have completed training, and FGSM, BIM and PGD have been evaluated on Blue. FGSM was also evaluated on Public and Red. The instructor-defined shared hold-out remains pending.

## Changes since Progress Report 1

| Area | PR1 or earlier work | Final experiment |
|---|---|---|
| Baseline training | PR1 planned Public training. The original run used Public and Blue, then evaluated on the standard test set. | The corrected baseline uses 30,000 Public images and evaluates once on Blue after saving. |
| Defense training | PR1 proposed training across multiple epsilon values. | PGD-AT uses a fixed epsilon of 8/255 for all 30 epochs. The separate BIM evaluation sweeps epsilon. |
| Blue split | PR1 described Blue as a private validation and evaluation split. | Blue is used after training and checkpoint selection. The instructor's shared hold-out remains separate and its identity is unconfirmed. |
| Attack coverage | PR1 discussed black-box queries and surrogate transfer, with FGSM/I-FGSM, JSMA, and PGD as examples. | The team ran white-box FGSM, BIM, and PGD on Blue and a separate FGSM transfer test. |

The [source notes](reports/sources/SOURCE_NOTES.md) record the original documents and the instructor's request to compare clean accuracy. The [November 8 compliance matrix](reports/blue_p2_final_compliance.md) captures the earlier Blue handoff.

## Data split

The source ordering matches ART's CIFAR-10 Python loader.

| Split | ART indices | Python batch files | Corrected experiment usage |
|---|---|---|---|
| Public | `X[:30000]` | `data_batch_1`–`data_batch_3` | 30,000 training/development examples |
| Red | `X[30000:40000]` | `data_batch_4` | Excluded from training; FGSM evaluation only |
| Blue | `X[40000:50000]` | `data_batch_5` | 10,000 defender-only evaluation examples after training |
| Standard CIFAR-10 test | Separate test set | `test_batch` | Reserved pending instructor/final hold-out direction |

Both trainers load only batches 1–3 for gradient updates, finish all 30 epochs, save the final state dict, and then open batch 5 for one clean evaluation. Blue is excluded from epoch selection and hyperparameter tuning. See the [data audit](results/blue_p2_results.md).

## Threat model

The assumed attacker is the Red Team performing black-box inference-time evasion. The attacker can query the classifier and observe predictions, knows the CIFAR-10/CNN task, and may use public data and surrogate-model transfer attacks. Exact learned weights, Blue private data, and exact defense internals are unavailable to the assumed attacker. The goal is untargeted misclassification through small, visually similar perturbations.

Under PR1's evasion assumptions, the attacker cannot directly modify model weights, the training algorithm, or Blue's training dataset.

### White-box evaluation distinction

The team's internal FGSM/BIM/PGD benchmarking uses each model's own gradients for untargeted white-box evaluation. This access is distinct from the assumed attacker's black-box query access. A separate baseline-to-defense FGSM transfer test approximates one surrogate-transfer scenario. PGD stress tests provide empirical evidence rather than a certified worst-case guarantee. [Madry et al.](https://arxiv.org/abs/1706.06083)

## Model

`model.py` defines the same `Net` for both comparison checkpoints. Four blocks use convolution, BatchNorm, SiLU, and max pooling with channels 3→64→128→256→512, followed by global average pooling and a linear 10-logit head. There are 1,557,066 trainable parameters.

Inputs are float tensors `[N,3,32,32]` with raw values in `[0,1]`. CIFAR-10 mean/std normalization happens inside `Net.forward()`. Pass raw pixels to the model and construct perturbations in that same pixel space. Output shape is `[N,10]`.

## Baseline methodology

`trainbaseline.py` trains a fresh `Net` with standard cross-entropy on Public 30k. It saves epoch 30 as `baseline_public.pt` and evaluates Blue once. The historical `baseline.pt` used the earlier Public+Blue protocol and is retained for P1 provenance.

## PGD-AT methodology

`train_pgd_at.py` starts from a fresh `Net`. For each Public batch, it adds a uniform random perturbation within the L-infinity budget and clamps pixels to `[0,1]`. Seven CE gradient-ascent steps project around the original clean image and clamp valid pixels after every update.

During PGD generation, `model.eval()` holds BatchNorm buffers fixed while input gradients remain enabled through `torch.autograd.grad`. Parameter gradients do not accumulate during this inner loop. The helper restores the prior mode and returns detached adversarial inputs. Eval mode and autograd gradient recording are independent controls. [PyTorch autograd documentation](https://docs.pytorch.org/docs/stable/notes/autograd.html)

The optimizer update uses `model.train()` and a single mean cross-entropy over the concatenated clean and adversarial versions with duplicated true labels. Each group has equal weight. BatchNorm updates once for that combined forward. This is the project's clean-plus-adversarial objective. The robust optimization framing and use of PGD adversarial examples are supported by Madry et al. [Madry et al.](https://arxiv.org/abs/1706.06083)

## Hyperparameters

| Setting | Standard baseline | PGD-AT |
|---|---|---|
| Initialization | Fresh `Net()` | Fresh `Net()` |
| Training data | Public 30k | Public 30k |
| Optimizer / LR | Adam / 0.001 | Adam / 0.001 |
| Epochs / seed | 30 / 0 | 30 / 0 |
| Augmentation | None | None |
| Loader batch | 128 clean | 128 clean |
| Optimizer batch | Up to 128 | Up to 256, clean + adversarial |
| Last optimizer batch | 48 clean | 96, clean + adversarial |
| Training objective | Mean clean CE | Mean CE over concatenated clean + PGD |
| Training norm / budget | N/A | L-infinity / 8/255 |
| PGD training step size | N/A | 2/255 |
| PGD training steps | N/A | 7 |
| PGD random start | N/A | Uniform within budget, followed by pixel clamp |
| Checkpoint choice | Final epoch | Final epoch |

**Seven PGD steps describe defense training.** Evaluation uses 20 steps for BIM and PGD, and one step for FGSM.

## Blue evaluation results (epsilon 8/255)

| Model | Training method | Blue clean accuracy | FGSM | I-FGSM / BIM | PGD |
|---|---|---:|---:|---:|---:|
| `baseline_public.pt` | Standard | 82.36% (8,236/10,000) | 1.53% (153/10,000) | 0.00% (0/10,000) | 0.00% (0/10,000) |
| `defended_pgd_at.pt` | PGD-AT | 73.65% (7,365/10,000) | 26.10% (2,610/10,000) | 19.26% (1,926/10,000) | 19.32% (1,932/10,000) |

The defense costs **8.71 percentage points** of clean accuracy and improves accuracy under all three tested attacks. At ε = 8/255, BIM and PGD used 20 steps of size 2/255. BIM starts at the clean image, and PGD uses one random start. The table uses the [CPU FGSM run](results/fgsm_blue.json), the [main BIM run](results/bim_attack_results.json), and the [seed-0 PGD run](results/pgd_blue_seed0.json) from `report2` commit `7fbad2d`. The [original PGD run](results/pgd_attack_results.json) recorded 19.31% (1,931/10,000) on the defended model and did not record a seed. The [GPU FGSM run](results/fgsm_blue_gpu.json) is also retained as a separate run.

In the [BIM sweep](results/bim_epsilon_sweep.json), defended accuracy was 59.15% at ε = 2/255, 43.79% at 4/255, 19.26% at 8/255 (main run), and 1.81% at 16/255. BIM and seed-0 PGD yielded 1,926 and 1,932 correct predictions at 8/255. Those totals measure aggregate accuracy. The comparison and the decrease in BIM accuracy at larger budgets provide preliminary evidence against obvious gradient masking.

### FGSM across data splits (epsilon 8/255)

| Split | Images | Baseline clean | PGD-AT clean | Baseline FGSM | PGD-AT FGSM |
|---|---:|---:|---:|---:|---:|
| [Public](results/fgsm_public.json) | 30,000 | 100.00% | 99.77% | 1.66% | 91.76% |
| [Red](results/fgsm_red.json) | 10,000 | 81.37% | 72.45% | 1.49% | 25.20% |
| [Blue](results/fgsm_blue.json) | 10,000 | 82.36% | 73.65% | 1.53% | 26.10% |
| Shared hold-out | Pending | Pending | Pending | Pending | Pending |

Public measures training-set performance. The defended model scored 91.76% on Public and 26.10% on Blue under direct white-box FGSM. This is a robust generalization gap measured at the final checkpoint. In the separate baseline-to-defense FGSM transfer test on Blue, the defended model retained 69.06% accuracy (6,906/10,000). That result describes the single transfer setting tested.

| Frozen model | Public clean training-set performance | Unseen Blue clean performance |
|---|---:|---:|
| baseline_public.pt | 100.00% (30,000/30,000) | 82.36% (8,236/10,000) |
| defended_pgd_at.pt | 99.7667% (29,930/30,000) | 73.65% (7,365/10,000) |

The separate evaluation-only utility uses the same Public images in deterministic order for both frozen models, eval mode, and no gradients/optimizer. Results and checkpoint identities are in [public_clean_results.json](results/public_clean_results.json). Public accuracy is training-set performance and was excluded from selection/tuning.

Both models have a clean generalization gap between Public and Blue. The baseline's final training CE was approximately 0.0002.

Final PGD-AT epoch combined CE is `0.24668955`, clean CE is `0.03808266`, and adversarial CE is `0.45529644`. These are averages of batch means. Component metrics came from temporary reporting instrumentation on the existing combined forward. The exact wrapper, logs, and explanation are preserved in [the evidence record](results/blue_p2_results.md).

## Checkpoints

| File | Role |
|---|---|
| `baseline.pt` | Historical P1 only, trained on Public+Blue, with reported 83.51% standard-test clean accuracy under the old protocol |
| `baseline_public.pt` | Final comparison baseline, Public-only standard training |
| `defended_pgd_at.pt` | Current final PGD-AT defense, Public-only training |

Both final comparison checkpoints strictly reload into `Net` and produce finite `[N,10]` logits. Use [SHA-256 checksums](results/checksums.txt) to identify the exact evaluated models.

```python
import torch
from model import Net

model = Net()
state = torch.load("defended_pgd_at.pt", map_location="cpu", weights_only=True)
model.load_state_dict(state, strict=True)
model.eval()
```

## Setup and commands

Use a Python and PyTorch build compatible with your device. [requirements.txt](requirements.txt) lists the portable dependencies. The smoke script and direct-load scripts use PyTorch and NumPy. BIM also uses ART and its `packaging` dependency. The file is a dependency list rather than a version lock. The recorded versions are in [environment.txt](results/environment.txt) and the evaluation JSON files.

```bash
python -m pip install -r requirements.txt
python smoke_pgd_at.py --device cpu
```

For a new evaluation-only Public result file, run from the repository root. The utility preserves existing result files and checkpoints.

~~~bash
python evaluate_public.py cifar-10-batches-py --output results/public_clean_repeat.json
~~~

For a compatible GPU build, use `python smoke_pgd_at.py --device cuda`. PyTorch exposes the documented ROCm device through the same `cuda` option.

The [official CIFAR-10 Python archive](https://www.cs.toronto.edu/~kriz/cifar.html) has SHA-256 `6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce`. Extract batches 1–5 for the direct-load scripts. The standard test batch is outside the final comparison.

```bash
tar -xf cifar-10-python.tar.gz cifar-10-batches-py/data_batch_1 cifar-10-batches-py/data_batch_2 cifar-10-batches-py/data_batch_3 cifar-10-batches-py/data_batch_4 cifar-10-batches-py/data_batch_5
```

The trainers write fixed checkpoint names into the current working directory. Run this from the repository root in Bash. It creates a new directory before starting either trainer, which protects the archived checkpoints from an overwrite.

```bash
mkdir -p runs && mkdir runs/reproduction && (
  cd runs/reproduction &&
  python ../../trainbaseline.py ../../cifar-10-batches-py &&
  python ../../train_pgd_at.py ../../cifar-10-batches-py
)
```

Choose a new directory name for each repeat. The evaluation commands below use the archived checkpoints at the repository root.

### Repeat the attack evaluations

Run from the repository root with new output filenames. The PGD evaluator can overwrite an existing output. BIM loads CIFAR-10 through ART and evaluates only Blue.

```bash
python evaluate_fgsm_attack.py cifar-10-batches-py --split blue --output results/fgsm_blue_repeat.json
python evaluate_fgsm_attack.py cifar-10-batches-py --split red --output results/fgsm_red_repeat.json
python evaluate_fgsm_attack.py cifar-10-batches-py --split public --output results/fgsm_public_repeat.json
python evaluate_bim_attack.py --output results/bim_repeat.json
python evaluate_bim_attack.py --epsilons 2 4 16 --art-check 0 --output results/bim_epsilon_sweep_repeat.json
python -c "import runpy, torch; torch.manual_seed(0); runpy.run_path('evaluate_pgd_attack.py', run_name='__main__')" cifar-10-batches-py --output results/pgd_repeat.json
```

The command sets the evaluation seed to 0. The saved run used PyTorch `2.9.1+rocm7.2.1` on an AMD Radeon RX 7900 XTX. Counts can vary across environments. The evaluator writes its standard JSON, so record the seed, device, and checkpoint hashes separately for a new run.

## Files

- `model.py` — shared CNN and internal normalization.
- `trainbaseline.py` — Public training and final Blue clean evaluation.
- `train_pgd_at.py` — Public PGD-AT and final Blue clean evaluation.
- `smoke_pgd_at.py` — synthetic PGD/optimizer checks on CPU or GPU.
- `evaluate_public.py` — evaluation-only Public clean accuracy for both frozen comparison models.
- `evaluate_fgsm_attack.py` — Red P1 FGSM, epsilon sweeps and baseline-to-defense transfer on Public, Red or Blue.
- `evaluate_pgd_attack.py` — Red P3 white-box PGD evaluation on Blue.
- `evaluate_bim_attack.py` — Red P2 white-box I-FGSM/BIM evaluation on Blue, cross-checked against ART.
- `baseline.pt` — historical P1 checkpoint.
- `baseline_public.pt` — final comparison baseline.
- `defended_pgd_at.pt` — final current defense checkpoint.
- `requirements.txt` — portable dependency list.
- `ATTACK_HANDOFF.md` — model/input contract and completed evaluation summary.
- `results/` — run logs, epoch CSV, provenance, checksums, environment, and audit outputs.
- [Progress Report 2 notes](reports/progress_report_2_notes.md) and [Blue handoff matrix](reports/blue_p2_final_compliance.md) — historical snapshots written before attack evaluation was complete.
- [Blue training evidence](results/blue_p2_results.md) and [original Red P2 notes](results/red_p2_bim_results.md) — archived run notes. Use the current figures and reproduction commands above.
- `reports/sources/` — identities and notes for the actual B1 PR1 and working class overview, whose original PDFs remain local.

## Limitations and pending work

- BIM and PGD have only been evaluated on Blue. Additional splits and stronger/multi-restart evaluation remain future work.
- The corrected experiment used no Blue-based hyperparameter tuning.
- Final hold-out evaluation remains pending and instructor-controlled. Red FGSM results are recorded above; the shared hold-out is not confirmed.
- Both comparison checkpoints use the final epoch rather than validation-based selection.
- Single-seed results do not quantify run-to-run uncertainty. Exact numbers can vary with hardware and PyTorch versions.
- Saved files contain state dicts without optimizer/RNG state or embedded training manifests. Provenance is established by the preserved code, logs, and hashes.
- The full-run log records the PyTorch build and device. Other environment versions were captured retrospectively from the preserved environment.

## References

- Madry, A., Makelov, A., Schmidt, L., Tsipras, D., and Vladu, A. “Towards Deep Learning Models Resistant to Adversarial Attacks.” ICLR 2018. Robust optimization, first-order adversaries, and PGD adversarial training. [Paper](https://arxiv.org/abs/1706.06083)
- Krizhevsky, A. “Learning Multiple Layers of Features from Tiny Images.” Technical Report, 2009. CIFAR-10 has 60,000 32x32 RGB images in 10 classes, with 50,000 normal training and 10,000 normal test examples. [Dataset and report](https://www.cs.toronto.edu/~kriz/cifar.html)
- PyTorch. “Autograd mechanics.” Eval mode, BatchNorm behavior, and gradient recording. [Documentation](https://docs.pytorch.org/docs/stable/notes/autograd.html)
