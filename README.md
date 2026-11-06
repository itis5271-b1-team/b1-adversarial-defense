# B1 Adversarial Defense (Blue Team): Baseline CNN

Baseline CNN for CIFAR-10 (standard training). PGD adversarial training is added on top of this next.

## Data
The baseline trainer uses the official CIFAR-10 Python batches in the same order as ART.

| Split | ART indices | Source | Use |
|---|---|---|---|
| Public | `X[:30000]` | `data_batch_1` through `data_batch_3` | Training and development |
| Red | `X[30000:40000]` | `data_batch_4` | Excluded |
| Blue | `X[40000:50000]` | `data_batch_5` | Defender-only evaluation after training |
| Standard CIFAR-10 test | Separate test set | `test_batch` | Reserved pending instructor direction |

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

- `baseline.pt` is the original P1 checkpoint trained on Public and Blue. Its reported 83.51% clean accuracy was measured on the standard CIFAR-10 test set under the P1 protocol.
- `baseline_public.pt` is the checkpoint produced by the public-only trainer for the final baseline-vs-defense comparison.

```python
import torch
from model import Net

model = Net()
model.load_state_dict(torch.load("baseline_public.pt", map_location="cpu", weights_only=True))
model.eval()
```

## Training
Adam, lr 0.001, batch size 128, 30 epochs, seed 0, no augmentation.
The script sets the PyTorch seed and selects CUDA when available, falling back to CPU. Exact reproducibility across hardware and PyTorch versions is not guaranteed.

Use the official Python archive linked from the [CIFAR-10 dataset page](https://www.cs.toronto.edu/~kriz/cifar.html). Extract the Public and Blue files and pass the resulting folder to the trainer.

```bash
tar -xf cifar-10-python.tar.gz cifar-10-batches-py/data_batch_1 cifar-10-batches-py/data_batch_2 cifar-10-batches-py/data_batch_3 cifar-10-batches-py/data_batch_5
python trainbaseline.py cifar-10-batches-py
```

The trainer saves the final epoch to `baseline_public.pt` in the working directory, then opens the Blue batch and reports clean accuracy once.

## Files
- `model.py`: network
- `trainbaseline.py`: Public training and Blue evaluation
- `baseline.pt`: historical P1 state dict
- `baseline_public.pt`: Public-only baseline state dict produced by training
- `requirements.txt`: Python dependencies
