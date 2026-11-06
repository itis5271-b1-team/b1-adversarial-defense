# B1 Adversarial Defense (Blue Team): Baseline CNN

Baseline CNN for CIFAR-10 (standard training). PGD adversarial training is added on top of this next.

## Data
Loaded with `art.utils.load_dataset("cifar10")`.
- Train on public `X[0:30000]` + blue `X[40000:50000]` (40,000 images).
- Red split `X[30000:40000]` is never used by blue.
- Original test set is the hold-out, used only for final evaluation.

## Model
`model.py`: 4 conv blocks (conv, BatchNorm, SiLU, max-pool), global average pool, linear layer. About 1.56M parameters.

- Input: float tensor `(N, 3, 32, 32)`, values in `[0, 1]`.
- Output: logits `(N, 10)`.
- Normalization (mean/std) happens inside the model. Do not normalize inputs yourself.

## Load the model
```python
import torch
from model import Net

model = Net()
model.load_state_dict(torch.load("baseline.pt", map_location="cpu"))
model.eval()
```

## Training
Adam, lr 0.001, batch size 128, 30 epochs, seed 0, no augmentation.

```bash
python train_baseline.py
```

## Result
| Model | Clean accuracy (hold-out) |
|---|---|
| Baseline | 83.5% |

## Files
- `model.py`: network
- `train_baseline.py`: training and evaluation