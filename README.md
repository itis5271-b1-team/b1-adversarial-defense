# B1 Blue Team — CIFAR-10 Adversarial Example Defense

ITIS 5271 Blue P2 implements PGD adversarial training for the existing baseline CNN. Both comparison models have completed training. Attack Testing and the final hold-out evaluation remain pending.

## Changes against submitted Progress Report 1

The actual submitted B1 PR1 and working class overview were inspected. Their filenames, SHA-256 identities, and source notes are recorded in [reports/sources](reports/sources); original PDFs remain local. The full [compliance matrix](reports/blue_p2_final_compliance.md) separates completed Blue work from Attack Testing and instructor-controlled items.

| Area | Submitted PR1 / earlier work | Actual final experiment | Report wording to update |
|---|---|---|---|
| Blue P1 training data | PR1 planned Public training. Original P1 instead used Public+Blue and evaluated the standard test set. | Corrected baseline uses Public 30k, then one Blue clean evaluation. | Describe the correction to align with PR1. Use baseline_public.pt for final comparisons. Retain baseline.pt only as historical P1 evidence. |
| Blue P1 architecture | PR1 selected a CNN without specifying channel counts or optimizer settings. | The same existing four-block Net is used by both comparison models. | Add actual architecture/training settings as implementation details. Architecture was preserved across corrected baseline and defense. |
| Blue P2 epsilon-spread | PR1 explicitly proposed “epsilon-spread training” across strengths. | The later approved/locked run used one budget, epsilon 8/255, for all 30 epochs. Epsilon-spread was not implemented. | State this intentional scope change. Fixed settings provide a simple, reproducible comparison. Remove claims that our run trained across epsilon values or prevented overfitting across strengths. |
| Blue private data | PR1 described Blue as held-out data for validation and final defense evaluation. | Blue is evaluation-only after epoch 30 and saving. | Explain the narrower use. Blue did not choose hyperparameters, architecture, epochs, or checkpoints in the corrected workflow. |
| Meaning of hold-out | PR1's “held-out” Blue wording describes a private defender split. | The course's shared final hold-out identity/protocol remains unresolved. The standard test batch is reserved. | Distinguish Blue private evaluation from the instructor's shared hold-out. Neither Blue nor test_batch is confirmed as that official hold-out. |
| Attacker vs benchmark | PR1 assumes black-box queries and possible surrogate transfer. | Same threat model retained; planned internal FGSM/PGD use white-box gradients. | Explain the internal defensive stress test separately from real-attacker knowledge. |
| Clean + adversarial defense | PR1 promised a mixture of clean and adversarial examples. | One mean CE over concatenated clean+PGD copies, equal weights, loader batch 128 and combined optimizer batch up to 256. | Mark this commitment fulfilled and document both batch sizes. |
| Robustness goal / example attacks | PR1 sought resistance to multiple attacks and mentioned FGSM/I-FGSM, JSMA, and PGD surrogate attacks. | FGSM/PGD testing is pending. PR1 examples describe attacker possibilities. | Keep robustness claims pending. Attack Testing owns FGSM/PGD and should clarify whether I-FGSM is separate in the class plan. JSMA remains optional unless scope is expanded. |

**Report action for the team** — update PR2/final-report narrative to match this table while preserving PR1 as submitted. The instructor's regular-vs-defense comparison is 82.36% vs 73.65% on Blue, a **-8.71 percentage-point** difference. Adversarial results remain pending.

## Data split

The source ordering matches ART's CIFAR-10 Python loader.

| Split | ART indices | Python batch files | Corrected experiment usage |
|---|---|---|---|
| Public | `X[:30000]` | `data_batch_1`–`data_batch_3` | 30,000 training/development examples |
| Red | `X[30000:40000]` | `data_batch_4` | Excluded from Blue training and evaluation |
| Blue | `X[40000:50000]` | `data_batch_5` | 10,000 defender-only evaluation examples after training |
| Standard CIFAR-10 test | Separate test set | `test_batch` | Reserved pending instructor/final hold-out direction |

Both trainers load only batches 1–3 for gradient updates, finish all 30 epochs, save the final state dict, and then open batch 5 for one clean evaluation. Blue is excluded from epoch selection and hyperparameter tuning. See the [data audit](results/blue_p2_results.md).

## Threat model

The assumed attacker is the Red Team performing black-box inference-time evasion. The attacker can query the classifier and observe predictions, knows the CIFAR-10/CNN task, and may use public data and surrogate-model transfer attacks. Exact learned weights, Blue private data, and exact defense internals are unavailable to the assumed attacker. The goal is untargeted misclassification through small, visually similar perturbations.

Under PR1's evasion assumptions, the attacker cannot directly modify model weights, the training algorithm, or Blue's training dataset.

### White-box evaluation distinction

The team's planned internal FGSM/PGD benchmarking uses model gradients as white-box stress tests of strong first-order robustness. This evaluation access is distinct from the real attacker's black-box query access. These are planned untargeted evasion tests. Their final configuration and results belong to Attack Testing. PGD stress tests provide empirical evidence rather than a certified worst-case guarantee. [Madry et al.](https://arxiv.org/abs/1706.06083)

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

**Seven PGD steps describe defense training.** Attack Testing chooses and documents the separate evaluation attack settings.

## Preliminary Blue P2 results

| Model | Training method | Blue clean accuracy | FGSM | I-FGSM / BIM | PGD |
|---|---|---:|---:|---:|---:|
| `baseline_public.pt` | Standard | 82.36% (8,236/10,000) | Pending | 0.00% (0/10,000) | 0.00% (0/10,000) |
| `defended_pgd_at.pt` | PGD-AT | 73.65% (7,365/10,000) | Pending | 19.26% (1,926/10,000) | 19.31% (1,931/10,000) |

The clean accuracy tradeoff is **-8.71 percentage points**. BIM and PGD are white-box L-infinity attacks with ε 8/255, α 2/255, and 20 steps. BIM starts at the clean image; PGD uses one random start. See [results/red_p2_bim_results.md](results/red_p2_bim_results.md) and [results/pgd_attack_results.json](results/pgd_attack_results.json). FGSM results are pending in this repository.

This directly addresses the PR1 instructor feedback, “Check the accuracy difference between regular training and defense training,” supplied with the final audit request.

| Frozen model | Public clean training-set performance | Unseen Blue clean performance |
|---|---:|---:|
| baseline_public.pt | 100.00% (30,000/30,000) | 82.36% (8,236/10,000) |
| defended_pgd_at.pt | 99.7667% (29,930/30,000) | 73.65% (7,365/10,000) |

The separate evaluation-only utility uses the same Public images in deterministic order for both frozen models, eval mode, and no gradients/optimizer. Results and checkpoint identities are in [public_clean_results.json](results/public_clean_results.json). Public accuracy is training-set performance and was excluded from selection/tuning.

The baseline's final training CE of approximately 0.0002, perfect Public accuracy, and lower unseen Blue accuracy suggest a generalization gap/potential overfitting. PGD-AT also fits Public clean data strongly while sacrificing Blue clean accuracy. Whether that cost buys robustness remains an Attack Testing question.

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

Use a Python/PyTorch environment supported by your device. `requirements.txt` lists portable dependencies. ART provides the course's original indexing reference, while the corrected trainers read the selected official batches directly.

```bash
python -m pip install -r requirements.txt
python smoke_pgd_at.py --device cpu
python smoke_pgd_at.py --device cuda
```

For a new evaluation-only Public result file, run from the repository root. The utility preserves existing result files and checkpoints.

~~~bash
python evaluate_public.py cifar-10-batches-py --output results/public_clean_repeat.json
~~~

The CUDA command requires a compatible GPU PyTorch build, including supported ROCm builds. Actual completed-run versions are recorded in [environment.txt](results/environment.txt).

The [official CIFAR-10 Python archive](https://www.cs.toronto.edu/~kriz/cifar.html) has SHA-256 `6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce`. Extract only the selected files.

```bash
tar -xf cifar-10-python.tar.gz cifar-10-batches-py/data_batch_1 cifar-10-batches-py/data_batch_2 cifar-10-batches-py/data_batch_3 cifar-10-batches-py/data_batch_5
```

The trainers write fixed checkpoint names into the current working directory and will overwrite an existing file of that name. For an explicitly authorized future reproduction, use a new empty run directory and supply the data folder path.

```bash
mkdir -p runs/reproduction
cd runs/reproduction
python ../../trainbaseline.py ../../cifar-10-batches-py
python ../../train_pgd_at.py ../../cifar-10-batches-py
```

Run each trainer once in that directory and retain the existing root comparison checkpoints for Attack Testing.

## Files

- `model.py` — shared CNN and internal normalization.
- `trainbaseline.py` — Public training and final Blue clean evaluation.
- `train_pgd_at.py` — Public PGD-AT and final Blue clean evaluation.
- `smoke_pgd_at.py` — synthetic PGD/optimizer checks on CPU or GPU.
- `evaluate_public.py` — evaluation-only Public clean accuracy for both frozen comparison models.
- `evaluate_pgd_attack.py` — Red P3 white-box PGD evaluation on Blue.
- `evaluate_bim_attack.py` — Red P2 white-box I-FGSM/BIM evaluation on Blue, cross-checked against ART.
- `baseline.pt` — historical P1 checkpoint.
- `baseline_public.pt` — final comparison baseline.
- `defended_pgd_at.pt` — final current defense checkpoint.
- `requirements.txt` — portable dependency list.
- `ATTACK_HANDOFF.md` — model/input contract and pending evaluation responsibilities.
- `results/` — run logs, epoch CSV, provenance, checksums, environment, and audit outputs.
- `reports/progress_report_2_notes.md` — factual report evidence sheet.
- `reports/blue_p2_final_compliance.md` — grading, PR1, PR2, split-performance, and ownership crosswalk.
- `reports/sources/` — identities and notes for the actual B1 PR1 and working class overview, whose original PDFs remain local.

## Limitations and pending work

- FGSM and PGD evaluation results and the final adversarial comparison are pending.
- The corrected experiment used no Blue-based hyperparameter tuning.
- Final hold-out evaluation remains pending and instructor-controlled. Red-only performance belongs to the Red/Attack team.
- Both comparison checkpoints use the final epoch rather than validation-based selection.
- Single-seed results do not quantify run-to-run uncertainty. Exact numbers can vary with hardware and PyTorch versions.
- Saved files contain state dicts without optimizer/RNG state or embedded training manifests. Provenance is established by the preserved code, logs, and hashes.
- The full-run log records the PyTorch build and device. Other environment versions were captured retrospectively from the preserved environment.

## References

- Madry, A., Makelov, A., Schmidt, L., Tsipras, D., and Vladu, A. “Towards Deep Learning Models Resistant to Adversarial Attacks.” ICLR 2018. Robust optimization, first-order adversaries, and PGD adversarial training. [Paper](https://arxiv.org/abs/1706.06083)
- Krizhevsky, A. “Learning Multiple Layers of Features from Tiny Images.” Technical Report, 2009. CIFAR-10 has 60,000 32x32 RGB images in 10 classes, with 50,000 normal training and 10,000 normal test examples. [Dataset and report](https://www.cs.toronto.edu/~kriz/cifar.html)
- PyTorch. “Autograd mechanics.” Eval mode, BatchNorm behavior, and gradient recording. [Documentation](https://docs.pytorch.org/docs/stable/notes/autograd.html)
