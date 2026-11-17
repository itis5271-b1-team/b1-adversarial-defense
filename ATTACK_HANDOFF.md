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

## Required comparison

Record baseline clean, FGSM, and PGD accuracies and defended clean, FGSM, and PGD accuracies, each with correct/total counts. Existing clean references are 8,236/10,000 (82.36%) and 7,365/10,000 (73.65%).

Document norm, epsilon, PGD step size, iterations, random start, restart count, targeted/untargeted objective, attack library/version, and data identities. Apply the same configuration to both models, generating attacks against each model separately.

Also record model mode and evaluated sample count. Return at least this table, with correct/total counts for measured entries.

| Model | Blue clean | FGSM | I-FGSM / BIM | PGD |
|---|---:|---:|---:|---:|
| Baseline | 82.36% | 1.53% (153/10,000) | 0.00% (0/10,000) | 0.00% (0/10,000) |
| PGD-AT | 73.65% | 26.10% (2,610/10,000) | 19.26% (1,926/10,000) | 19.32% (1,932/10,000) |

Blue results at ε 8/255 are recorded in [CPU FGSM](results/fgsm_blue.json), [I-FGSM/BIM](results/red_p2_bim_results.md), and [seed-0 PGD](results/pgd_blue_seed0.json).

The assumed real attacker has black-box query access and may use public surrogate transfer. Internal gradient-based FGSM/PGD are white-box, untargeted evasion stress tests. Their results measure that evaluation setting and do not imply real-attacker access to model weights or Blue data.

**Seven PGD steps are the defense TRAINING configuration. Evaluation settings are an Attack Testing decision.** The completed PGD evaluation used epsilon 8/255, alpha 2/255, 20 iterations, and one random start with seed 0.

## Pending deliverables

FGSM, BIM, and PGD evaluations are complete. Report and presentation integration remain.

The working overview assigns FGSM/I-FGSM to Nikhith Kesa and PGD to Hannah Wilson, with planned completion November 16. Kartheek Reddy contributed the completed BIM evaluation. PR1's JSMA example describes an attacker possibility rather than a committed Blue implementation.

Public clean training-set results are in `results/public_clean_results.json`. Additional Public attack metrics should carry that training-set label. Red-only evaluation belongs to the authorized Red/Attack stage. Shared hold-out identity/protocol require instructor clarification.
