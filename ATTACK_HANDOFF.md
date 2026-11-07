# Attack Testing handoff

Evaluate `baseline_public.pt` and `defended_pgd_at.pt`, each loaded strictly into the same `model.Net`. The historical `baseline.pt` is retained for P1 provenance. Match each final comparison file to `results/checksums.txt` and record its SHA-256 with your results.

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

The assumed real attacker has black-box query access and may use public surrogate transfer. Internal gradient-based FGSM/PGD are white-box, untargeted evasion stress tests. Their results measure that evaluation setting and do not imply real-attacker access to model weights or Blue data.

**Seven PGD steps are the defense TRAINING configuration. Evaluation settings are an Attack Testing decision.** Prior student-project settings of epsilon 8/255, alpha 2/255, and 20 PGD test iterations are reference values only. The team must explicitly select and report the final evaluation configuration.

## Pending deliverables

FGSM and PGD evaluation implementations/results, the clean/FGSM/PGD comparison table, and interpretation for the report and presentation remain with Attack Testing. No robustness improvement claim is supported by the current clean results alone.
