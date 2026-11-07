# B1 Blue Team — CIFAR-10 Adversarial Example Defense

ITIS 5271 Blue P2 implements PGD adversarial training for the existing baseline CNN. Both comparison models have completed training. Attack Testing and the final hold-out evaluation remain pending.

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

| Model | Training method | Blue clean accuracy | FGSM | PGD |
|---|---|---:|---:|---:|
| `baseline_public.pt` | Standard | 82.36% (8,236/10,000) | Pending | Pending |
| `defended_pgd_at.pt` | PGD-AT | 73.65% (7,365/10,000) | Pending | Pending |

The clean accuracy tradeoff is **-8.71 percentage points**. Robustness improvement remains unestablished until Attack Testing reports adversarial results.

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
- `baseline.pt` — historical P1 checkpoint.
- `baseline_public.pt` — final comparison baseline.
- `defended_pgd_at.pt` — final current defense checkpoint.
- `requirements.txt` — portable dependency list.
- `ATTACK_HANDOFF.md` — model/input contract and pending evaluation responsibilities.
- `results/` — run logs, epoch CSV, provenance, checksums, environment, and audit outputs.
- `reports/progress_report_2_notes.md` — factual report evidence sheet.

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
- PyTorch. “Autograd mechanics.” Eval mode, BatchNorm behavior, and gradient recording. [Documentation](https://docs.pytorch.org/docs/stable/notes/autograd.html)
