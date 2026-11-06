import torch
import torch.nn as nn
import torch.nn.functional as F

"""
Input:  float tensor (N, 3, 32, 32), values in [0, 1]. Do NOT normalize outside the model; mean/std normalization happens inside forward().
Output: logits (N, 10), not softmax probabilities.
Architecture: 4 x (conv3x3 -> BN -> SiLU -> maxpool2), then global average pool and a linear layer. About 1.56M parameters.
"""

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=kernel_size // 2, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU()
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        return self.pool(self.act(self.bn(self.conv(x))))


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.2471, 0.2435, 0.2616]).view(1, 3, 1, 1))
        self.features = nn.Sequential(Block(3,64), Block(64,128), Block(128,256), Block(256,512))
        self.fc = nn.Linear(512,10)


    def forward(self, x):
        x = (x - self.mean) / self.std
        x = self.features(x)                                        # (N, 512, 2, 2)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)        # (N, 512)
        x = self.fc(x)                                              # (N, 10)
        return x


m = Net().to("cuda")
print(m(torch.randn(2, 3, 32, 32, device="cuda")).shape)

if __name__ == "__main__":
    m = Net()
    print(m(torch.randn(2, 3, 32, 32)).shape)             # torch.Size([2, 10])
    print(sum(p.numel() for p in m.parameters()) / 1e6)   # about 1.55 million
