
from torch.utils.data import DataLoader
import numpy as np
from art.utils import load_dataset                      #pip install adversarial-robustness-toolbox
from model import *
from torch.utils.data import TensorDataset

"""Baseline training for Blue Team B1 (CIFAR-10)

Settings:
    optimizer Adam, lr 0.001, batch size 128, 30 epochs, seed 0,
    no data augmentation, no Normalize in the data pipeline
    (mean/std normalization happens inside the model).

Output: baseline.pt (state_dict of model.Net).
Result: hold-out clean accuracy 0.8351 (final epoch).
"""

seed = 0
lr = 0.001
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
epochs = 30
batch_size = 128

(X, y), (x_test, y_test), min_, max_ = load_dataset("cifar10")
print(X.shape, y.shape, min_, max_)

def to_tensors(x, y):
    x = torch.tensor(x, dtype=torch.float32).permute(0, 3, 1, 2)
    y = torch.tensor(np.argmax(y, axis=1), dtype=torch.long)
    return x, y

x_train = np.concatenate([X[:30000], X[40000:50000]])   #public + blue only
y_train = np.concatenate([y[:30000], y[40000:50000]])
xt, yt = to_tensors(x_train, y_train)
xh, yh = to_tensors(x_test, y_test)                      #hold-out

def get_loaders():
    train_loader = DataLoader(TensorDataset(xt, yt), batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(TensorDataset(xh, yh), batch_size=500, shuffle=False)
    return train_loader, test_loader

def accuracy(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():

        for data in loader:
            images, labels = data
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        return correct / total

def main():
    torch.manual_seed(seed)
    train_loader, test_loader = get_loaders()

    model = Net().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        running_loss = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            loss = criterion(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f"epoch {epoch + 1:2d}/{epochs} | train loss {running_loss / len(train_loader):.4f}")

    torch.save(model.state_dict(), 'baseline.pt')
    print(f"final hold-out clean accuracy: {accuracy(model, test_loader,device):.4f}")

if __name__ == '__main__':
    main()

