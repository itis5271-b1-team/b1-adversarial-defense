# Attack Testing handoff

Evaluate `baseline_public.pt` and `defended_pgd_at.pt`, each loaded strictly into the same `model.Net`. The historical `baseline.pt` is retained for P1 provenance. Match each final comparison file to `results/checksums.txt` and record its SHA-256 with your results.

Use these two comparison models for final results. README's PR1 change table explains the corrected P1 data protocol and fixed-epsilon P2 replacing the earlier epsilon-spread proposal.

## Input and evaluation contract

- Inputs are float tensors `[N,3,32,32]`, raw values `[0,1]`.
- Normalization happens inside `Net.forward()`. Pass raw pixels without external normalization.
- Both models emit 10 logits.
- Use exactly the same Blue examples (`data_batch_5`) for both models and preserve the checkpoints.
- Use `model.eval()`. Attack generation still needs input gradients. Keep weights and BatchNorm buffers fixed and omit optimizer updates.
- Keep Red and the standard test set outside this Blue evaluation. Final hold-out access requires instructor direction.

```python
import torch
from model import Net

model = Net()
model.load_state_dict(
    torch.load("defended_pgd_at.pt", map_location="cpu", weights_only=True),
    strict=True,
)
model.eval()
```

## Evaluation and results

The main Blue comparison covers 10,000 images per model and setting. The clean references are 8,236/10,000 (82.36%) for the baseline and 7,365/10,000 (73.65%) for PGD-AT.

Document norm, epsilon, PGD step size, iterations, random start, restart count, targeted/untargeted objective, attack library/version, and data identities. Apply the same configuration to both models, generating attacks against each model separately.

Record model mode and evaluated sample count for any additional run.

| Model | Blue clean | FGSM | I-FGSM / BIM | PGD |
|---|---:|---:|---:|---:|
| Baseline | 82.36% | 1.53% (153/10,000) | 0.00% (0/10,000) | 0.00% (0/10,000) |
| PGD-AT | 73.65% | 26.10% (2,610/10,000) | 19.26% (1,926/10,000) | 19.32% (1,932/10,000) |

FGSM (Red P1) results are in `results/fgsm_blue.json`, `results/fgsm_red.json`, and `results/fgsm_public.json`. I-FGSM/BIM (Red P2) results and settings are in `results/red_p2_bim_results.md`. The PGD (Red P3) column uses `results/pgd_blue_seed0.json`. The earlier run in `results/pgd_attack_results.json` recorded 19.31% for PGD-AT.

The assumed attacker has black-box query access and may use public surrogate transfer. Internal FGSM, BIM, and PGD are untargeted white-box stress tests. The separate FGSM transfer result covers one baseline-to-defense setting.

**Seven PGD steps are the defense TRAINING configuration.** The recorded evaluation used FGSM at epsilon 8/255 and BIM/PGD at epsilon 8/255, alpha 2/255, and 20 steps. BIM starts clean; PGD uses one random start.

## Remaining evaluation

The instructor's shared hold-out needs an identified dataset and access protocol. BIM and PGD on additional splits are future work. The [README](README.md) lists the completed evaluations and their limitations.

Red P1 FGSM: Nikhith Kesa; Red P2 BIM: Kartheek Jonnalagadda; Red P3 PGD: Hannah Wilson. PR1's JSMA example describes an attacker possibility rather than a committed Blue implementation.

Public clean and FGSM results measure training-set performance. Red FGSM uses the separate Red split.
