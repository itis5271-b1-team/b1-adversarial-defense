# B1 Adversarial Defense (Blue Team): Baseline CNN

Baseline CNN for CIFAR-10 (standard training). PGD adversarial training is added on top of this next.

## Data
Loaded with `art.utils.load_dataset("cifar10")`.
- Train on public `X[0:30000]` + blue `X[40000:50000]` (40,000 images).
- Red split `X[30000:40000]` is never used by blue.
- The baseline script evaluates on the standard CIFAR-10 test set once, after the last epoch. The course's final hold-out protocol should be confirmed before P2. Keep the standard test set out of PGD-AT tuning and checkpoint selection.

## Model
`model.py`: 4 conv blocks (conv, BatchNorm, SiLU, max-pool), global average pool, linear layer. About 1.56M parameters.

- Input: float tensor `(N, 3, 32, 32)`, values in `[0, 1]`.
- Output: logits `(N, 10)`.
- Normalization (mean/std) happens inside the model. Do not normalize inputs yourself.

## Setup

Use a Python environment supported by PyTorch and ART. From the repository root:

```bash
python -m pip install -r requirements.txt
```

## Load the model
```python
import torch
from model import Net

model = Net()
model.load_state_dict(torch.load("baseline.pt", map_location="cpu", weights_only=True))
model.eval()
```

## Training
Adam, lr 0.001, batch size 128, 30 epochs, seed 0, no augmentation.
The script sets the PyTorch seed and selects CUDA when available, falling back to CPU. Exact reproducibility across hardware and PyTorch versions is not guaranteed.

```bash
python trainbaseline.py
```

Running this command from the repository root overwrites `baseline.pt`.

## Result
| Model | Reported clean accuracy (standard CIFAR-10 test set) |
|---|---|
| Baseline | 83.5% |

## Files
- `model.py`: network
- `trainbaseline.py`: training and evaluation
- `baseline.pt`: baseline model state dict
- `requirements.txt`: Python dependencies
