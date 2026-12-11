"""Ünite 20 · U-Net ile piksel düzeyinde BCE, Dice ve birleşik kayıp deneyi."""
import argparse
import copy
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset


# %% U-Net ve piksel kayıpları
def conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1),
        nn.GroupNorm(4, out_channels),
        nn.ReLU(),
        nn.Conv2d(out_channels, out_channels, 3, padding=1),
        nn.GroupNorm(4, out_channels),
        nn.ReLU(),
    )


def merge_skip(x, skip):
    resized = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
    return torch.cat((skip, resized), dim=1)


class TinyUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.ModuleList([conv_block(3, 8), conv_block(8, 16)])
        self.bridge = conv_block(16, 24)
        self.decoder = nn.ModuleList([conv_block(40, 16), conv_block(24, 8)])
        self.output = nn.Conv2d(8, 2, 1)

    def forward(self, x):
        skips = []
        for block in self.encoder:
            x = block(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.bridge(x)
        for block, skip in zip(self.decoder, reversed(skips)):
            x = block(merge_skip(x, skip))
        return self.output(x)


def foreground_logit(logits):
    # İki sınıflı softmax'ın foreground olasılığı sigmoid(l_fg − l_bg) ile aynıdır.
    return logits[:, 1] - logits[:, 0]


def loss_value(logits, mask, mode):
    valid = mask >= 0
    target = mask.clamp_min(0).float()
    score = foreground_logit(logits)
    zero = score.sum() * 0.0
    if not valid.any():
        return zero
    if mode == "ce":
        return F.cross_entropy(logits, mask, ignore_index=-1)
    if mode in ("bce", "combined"):
        bce = F.binary_cross_entropy_with_logits(score[valid], target[valid])
        if mode == "bce":
            return bce
    real_samples = valid.flatten(1).any(dim=1)
    p = (score.sigmoid() * valid).flatten(1)
    t = (target * valid).flatten(1)
    dice = (2 * (p * t).sum(dim=1) + 1e-6) / (p.sum(dim=1) + t.sum(dim=1) + 1e-6)
    soft_dice_loss = 1 - dice[real_samples].mean()
    return soft_dice_loss if mode == "dice" else bce + soft_dice_loss


# %% Görüntü, maske ve ölçüm
def make_shapes(size, seed):
    g = torch.Generator().manual_seed(seed)
    height, width = 29, 35
    y, x = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    cx = torch.randint(6, width - 6, (size, 1, 1), generator=g)
    cy = torch.randint(6, height - 6, (size, 1, 1), generator=g)
    r = torch.randint(3, 8, (size, 1, 1), generator=g)
    circle = (x - cx).square() + (y - cy).square() <= r.square()
    square = (x - cx).abs().maximum((y - cy).abs()) <= r
    masks = torch.where((torch.arange(size) % 2 == 0)[:, None, None], circle, square)
    masks[::7] = False  # Foreground içermeyen gerçek örnekler.
    color = torch.tensor([0.8, 0.45, 0.2])[None, :, None, None]
    images = (color * masks[:, None] + torch.rand(size, 3, height, width, generator=g) * 0.45).clamp(0, 1)
    return TensorDataset(images, masks.long())


def pet_data(root, train_size, validation_size, seed):
    try:
        from torchvision.datasets import OxfordIIITPet
        from torchvision.transforms import InterpolationMode
        from torchvision.transforms import functional as TF
    except ImportError as error:
        raise SystemExit("Oxford-IIIT Pet modu için torch ile uyumlu torchvision kur.") from error

    def transform(image, trimap):
        image = TF.to_tensor(TF.resize(image, [64, 64], interpolation=InterpolationMode.BILINEAR))
        labels = TF.pil_to_tensor(TF.resize(trimap, [64, 64], interpolation=InterpolationMode.NEAREST))[0].long()
        # Orijinal trimap: 1 foreground, 2 background, 3 sınır/belirsiz.
        mask = torch.where(labels == 3, -1, (labels == 1).long())
        return image, mask

    data = OxfordIIITPet(root, split="trainval", target_types="segmentation", transforms=transform, download=False)
    if train_size + validation_size > len(data):
        raise SystemExit("İstenen split boyutları veri kümesinin boyutunu aşıyor.")
    indices = torch.randperm(len(data), generator=torch.Generator().manual_seed(seed)).tolist()
    return Subset(data, indices[:train_size]), Subset(data, indices[train_size:train_size + validation_size])


@torch.inference_mode()
def evaluate(model, batches):
    model.eval()
    confusion = torch.zeros(2, 2, dtype=torch.long)
    for images, masks in batches:
        prediction = model(images).argmax(dim=1)
        valid = masks >= 0
        encoded = masks[valid] * 2 + prediction[valid]
        confusion += torch.bincount(encoded, minlength=4).reshape(2, 2)
    tp = confusion.diag()
    union = confusion.sum(dim=0) + confusion.sum(dim=1) - tp
    foreground_total = confusion.sum(0)[1] + confusion.sum(1)[1]
    ious = tp[union > 0] / union[union > 0]
    return {
        "foreground_iou": float(tp[1] / union[1]) if union[1] else None,
        "foreground_dice": float(2 * tp[1] / foreground_total) if foreground_total else None,
        "mean_iou": float(ious.mean()) if ious.numel() else None,
        "confusion": confusion.tolist(),
    }


def check_implementation():
    x = torch.randn(2, 3, 25, 31, requires_grad=True)
    model = TinyUNet()
    logits = model(x)
    assert logits.shape == (2, 2, 25, 31)
    labels = torch.randint(0, 2, (2, 25, 31))
    labels[0, 0] = -1
    assert torch.allclose(loss_value(logits, labels, "ce"), loss_value(logits, labels, "bce"), atol=1e-6)
    assert loss_value(logits, torch.full_like(labels, -1), "dice").item() == 0.0
    loss_value(logits, labels, "combined").backward()
    assert torch.isfinite(x.grad).all()


# %% Kayıp karşılaştırması ve rapor
def train(model, data, validation, mode, epochs, batch_size, seed):
    batches = DataLoader(data, batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed))
    validation_batches = DataLoader(validation, batch_size=batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for images, masks in batches:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_value(model(images), masks, mode)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        history.append({
            "epoch": epoch,
            "mean_batch_loss": running_loss / len(batches),
            **evaluate(model, validation_batches),
        })
    return history


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--train-size", type=int, default=96)
    parser.add_argument("--validation-size", type=int, default=32)
    parser.add_argument("--oxford-root", type=Path, help="Önceden hazırlanmış torchvision Oxford-IIIT Pet dizini")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if min(args.epochs, args.batch_size, args.train_size, args.validation_size) < 1:
        parser.error("Epoch, batch ve veri boyutları pozitif olmalı.")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    check_implementation()
    if args.oxford_root:
        train_data, validation = pet_data(args.oxford_root, args.train_size, args.validation_size, args.seed + 100)
    else:
        train_data = make_shapes(args.train_size, args.seed + 100)
        validation = make_shapes(args.validation_size, args.seed + 101)
    torch.manual_seed(args.seed)
    initial = TinyUNet()
    report = {
        "seed": args.seed,
        "dataset": "Oxford-IIIT Pet trainval" if args.oxford_root else "sentetik şekil maskeleri",
        "device": "cpu",
        "torch": torch.__version__,
        "train_examples": len(train_data),
        "validation_examples": len(validation),
        "threshold": "argmax",
        "ignore_index": -1,
        "parameters": sum(p.numel() for p in initial.parameters()),
        "losses": {
            mode: train(copy.deepcopy(initial), train_data, validation, mode, args.epochs, args.batch_size, args.seed + 200)
            for mode in ("bce", "ce", "dice", "combined")
        },
    }
    payload = json.dumps(report, ensure_ascii=False, indent=2)
    print(payload)
    if args.output:
        args.output.write_text(payload + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
