"""Ünite 19 · Aynı ağırlıklardan başlayan düz CNN ve residual CNN."""
import argparse
import copy
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset


# %% Konvolüsyon blokları ve model
class BasicBlock(nn.Module):
    """İki konvolüsyonlu ana dal. Boyut değişirse 1×1 skip projection."""

    def __init__(self, in_channels, out_channels, stride=1, residual=True):
        super().__init__()
        self.residual = residual
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.skip = nn.Identity()
        if residual and (in_channels != out_channels or stride != 1):
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        y = self.conv(x)
        return F.relu(y + self.skip(x)) if self.residual else F.relu(y)


class SmallCNN(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.stem = nn.Conv2d(3, 16, 3, padding=1, bias=False)
        # Ortak downsample sayesinde iki model aynı parametre bütçesini kullanır.
        self.features = nn.Sequential(
            BasicBlock(16, 16),
            BasicBlock(16, 16),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            BasicBlock(32, 32),
            BasicBlock(32, 32),
        )
        self.classifier = nn.Linear(32, classes)

    def forward(self, x):
        x = self.features(F.relu(self.stem(x)))
        return self.classifier(x.mean(dim=(-2, -1)))


# %% Veri ve parite kontrolü
def make_stripes(size, seed):
    g = torch.Generator().manual_seed(seed)
    labels = torch.randperm(size, generator=g) % 4
    coordinates = torch.arange(24)
    row, col = torch.meshgrid(coordinates, coordinates, indexing="ij")
    directions = torch.stack((row, col, row + col, row - col))
    offset = torch.randint(0, 8, (size, 1, 1), generator=g)
    pattern = ((directions[labels] + offset).remainder(8) < 2).float()
    noise = torch.randn(size, 3, 24, 24, generator=g) * 0.25
    return TensorDataset(pattern[:, None] + noise, labels)


def get_data(cifar_root, seed, train_size, validation_size):
    if cifar_root is None:
        return make_stripes(train_size, seed), make_stripes(validation_size, seed + 1), 4
    try:
        from torchvision.datasets import CIFAR10
        from torchvision.transforms import ToTensor
    except ImportError as error:
        raise SystemExit("CIFAR-10 modu için torch ile uyumlu torchvision kur.") from error
    data = CIFAR10(cifar_root, train=True, transform=ToTensor(), download=False)
    if train_size + validation_size > len(data):
        raise SystemExit("--train-size + --validation-size ≤ 50000 olmalı.")
    indices = torch.randperm(len(data), generator=torch.Generator().manual_seed(seed)).tolist()
    train = Subset(data, indices[:train_size])
    validation = Subset(data, indices[train_size:train_size + validation_size])
    return train, validation, 10


def check_implementation():
    torch.manual_seed(0)
    x = torch.randn(2, 8, 13, 19, requires_grad=True)
    block = BasicBlock(8, 12, stride=2)
    y = block(x)
    assert y.shape == (2, 12, 7, 10)
    y.square().mean().backward()
    assert torch.isfinite(x.grad).all()

    # Residual ana dal sıfırsa pozitif giriş identity boyunca aynen taşınır.
    identity = BasicBlock(8, 8).eval()
    with torch.no_grad():
        for parameter in identity.conv.parameters():
            parameter.zero_()
        assert torch.equal(identity(x.abs()), x.abs())


@torch.inference_mode()
def validate(model, batches):
    model.eval()
    correct = count = 0
    total_loss = 0.0
    for x, y in batches:
        logits = model(x)
        correct += (logits.argmax(dim=1) == y).sum().item()
        count += y.numel()
        total_loss += F.cross_entropy(logits, y, reduction="sum").item()
    return {"validation_accuracy": correct / count, "validation_loss": total_loss / count}


# %% Eğitim ve deney raporu
def train(model, train_data, validation_data, epochs, seed, batch_size):
    generator = torch.Generator().manual_seed(seed)
    train_batches = DataLoader(train_data, batch_size=batch_size, shuffle=True, generator=generator)
    validation_batches = DataLoader(validation_data, batch_size=batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = stem_grad = 0.0
        examples = 0
        started = perf_counter()
        for x, y in train_batches:
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            stem_grad += model.stem.weight.grad.norm().item()
            optimizer.step()
            total_loss += loss.item() * y.numel()
            examples += y.numel()
        seconds = perf_counter() - started
        history.append({
            "epoch": epoch,
            "train_loss": total_loss / examples,
            "mean_stem_gradient_norm": stem_grad / len(train_batches),
            "train_examples_per_second": examples / seconds,
            **validate(model, validation_batches),
        })
    return history


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--train-size", type=int, default=192)
    parser.add_argument("--validation-size", type=int, default=64)
    parser.add_argument("--cifar-root", type=Path, help="Önceden hazırlanmış torchvision CIFAR-10 dizini")
    parser.add_argument("--output", type=Path, help="JSON rapor yolu")
    args = parser.parse_args(argv)
    if min(args.epochs, args.batch_size, args.train_size, args.validation_size) < 1:
        parser.error("Epoch, batch ve veri boyutları pozitif olmalı.")
    torch.set_num_threads(1)
    check_implementation()
    train_data, validation_data, classes = get_data(
        args.cifar_root, args.seed + 100, args.train_size, args.validation_size
    )
    torch.manual_seed(args.seed)
    residual = SmallCNN(classes)
    plain = copy.deepcopy(residual)
    for layer in plain.modules():
        if isinstance(layer, BasicBlock):
            layer.residual = False
    assert sum(p.numel() for p in residual.parameters()) == sum(p.numel() for p in plain.parameters())
    report = {
        "seed": args.seed,
        "dataset": "CIFAR-10 train split" if args.cifar_root else "sentetik çizgiler",
        "device": "cpu",
        "torch": torch.__version__,
        "train_examples": len(train_data),
        "validation_examples": len(validation_data),
        "parameters_per_model": sum(p.numel() for p in residual.parameters()),
        "batch_size": args.batch_size,
        "models": {
            name: train(model, train_data, validation_data, args.epochs, args.seed + 200, args.batch_size)
            for name, model in (("plain", plain), ("residual", residual))
        },
    }
    payload = json.dumps(report, ensure_ascii=False, indent=2)
    print(payload)
    if args.output:
        args.output.write_text(payload + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
