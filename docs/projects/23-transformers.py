"""Ünite 23 · PyTorch bileşenlerinden ViT ve KV cache'li decoder."""
import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset


# %% Attention, ViT ve decoder blokları
class SelfAttention(nn.Module):
    def __init__(self, width, heads, causal):
        super().__init__()
        if width % heads:
            raise ValueError("Model genişliği head sayısına bölünmeli.")
        self.heads = heads
        self.causal = causal
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)

    def forward(self, x, past=None, return_cache=False):
        batch, length, width = x.shape
        q, k, v = self.qkv(x).reshape(batch, length, 3, self.heads, width // self.heads).permute(2, 0, 3, 1, 4)
        if past is None:
            update = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        else:
            if not self.causal:
                raise ValueError("Cache yalnızca causal attention için bu örneğe dahil.")
            past_length = past[0].shape[-2]
            k = torch.cat((past[0], k), dim=-2)
            v = torch.cat((past[1], v), dim=-2)
            query_position = torch.arange(length, device=x.device) + past_length
            key_position = torch.arange(k.shape[-2], device=x.device)
            allowed = key_position[None, :] <= query_position[:, None]
            update = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
        y = self.out(update.transpose(1, 2).reshape(batch, length, width))
        return y, (k, v) if return_cache else None


class Block(nn.Module):
    def __init__(self, width, heads, causal):
        super().__init__()
        self.attention_norm = nn.LayerNorm(width)
        self.attention = SelfAttention(width, heads, causal)
        self.ffn_norm = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width, 3 * width), nn.GELU(), nn.Linear(3 * width, width))

    def forward(self, x, past=None, return_cache=False):
        update, cache = self.attention(self.attention_norm(x), past, return_cache)
        x = x + update
        return x + self.ffn(self.ffn_norm(x)), cache


class TinyViT(nn.Module):
    def __init__(self, image_size, patch, classes, width=32):
        super().__init__()
        if image_size % patch:
            raise ValueError("Görüntü kenarı patch boyutuna bölünmeli.")
        self.image_size = image_size
        self.patch = nn.Conv2d(3, width, kernel_size=patch, stride=patch)
        token_count = (image_size // patch) ** 2 + 1
        self.cls = nn.Parameter(torch.zeros(1, 1, width))
        self.position = nn.Parameter(torch.randn(1, token_count, width) * 0.02)
        self.blocks = nn.ModuleList(Block(width, 4, causal=False) for _ in range(2))
        self.norm = nn.LayerNorm(width)
        self.classify = nn.Linear(width, classes)

    def forward(self, image):
        if image.shape[-2:] != (self.image_size, self.image_size):
            raise ValueError("ViT girdi çözünürlüğü konum tablosuyla eşleşmeli.")
        x = self.patch(image).flatten(2).transpose(1, 2)
        x = torch.cat((self.cls.expand(x.shape[0], -1, -1), x), dim=1) + self.position
        for block in self.blocks:
            x, _ = block(x)
        return self.classify(self.norm(x[:, 0]))


class TinyDecoder(nn.Module):
    def __init__(self, vocab, context, width=48):
        super().__init__()
        self.context = context
        self.token = nn.Embedding(vocab, width)
        self.position = nn.Embedding(context, width)
        self.blocks = nn.ModuleList(Block(width, 4, causal=True) for _ in range(2))
        self.norm = nn.LayerNorm(width)
        self.readout = nn.Linear(width, vocab, bias=False)

    def forward(self, ids, cache=None, return_cache=False):
        if cache is not None and len(cache) != len(self.blocks):
            raise ValueError("Her decoder katmanı bir cache çifti bekler.")
        start = 0 if cache is None else cache[0][0].shape[-2]
        end = start + ids.shape[1]
        if end > self.context:
            raise ValueError("Decoder context sınırı aşıldı.")
        position = torch.arange(start, end, device=ids.device)
        x = self.token(ids) + self.position(position)
        layers = []
        for index, block in enumerate(self.blocks):
            past = None if cache is None else cache[index]
            x, layer = block(x, past, return_cache)
            if return_cache:
                layers.append(layer)
        return self.readout(self.norm(x)), tuple(layers) if return_cache else None


# %% Parite ve görüntü deneyi
def check_implementation():
    decoder = TinyDecoder(20, 24).eval()
    ids = torch.randint(0, 20, (2, 9))
    with torch.inference_mode():
        full, _ = decoder(ids)
        early, cache = decoder(ids[:, :4], return_cache=True)
        chunk, cache = decoder(ids[:, 4:8], cache, return_cache=True)
        last, _ = decoder(ids[:, 8:], cache, return_cache=True)
        torch.testing.assert_close(torch.cat((early, chunk, last), dim=1), full, atol=1e-6, rtol=1e-5)
        altered_suffix = ids.clone()
        altered_suffix[:, 4:] = (altered_suffix[:, 4:] + 1) % 20
        altered, _ = decoder(altered_suffix)
        torch.testing.assert_close(altered[:, :4], full[:, :4], atol=1e-6, rtol=1e-5)
    vit = TinyViT(24, 6, 4)
    x = torch.randn(2, 3, 24, 24, requires_grad=True)
    y = vit(x)
    assert y.shape == (2, 4)
    y.square().mean().backward()
    assert torch.isfinite(x.grad).all()


def make_quadrants(count, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(count, 3, 24, 24, generator=g) * 0.4
    y = torch.randperm(count, generator=g) % 4
    deltas = torch.randint(1, 4, (count, 2), generator=g)
    for index, label in enumerate(y.tolist()):
        top = label // 2 * 12 + int(deltas[index, 0])
        left = label % 2 * 12 + int(deltas[index, 1])
        x[index, :, top:top + 6, left:left + 6] += 0.6
    return TensorDataset(x, y)


def image_data(root, seed):
    if root is None:
        return make_quadrants(112, seed), make_quadrants(40, seed + 1), 24, 4
    try:
        from torchvision.datasets import CIFAR10
        from torchvision.transforms import ToTensor
    except ImportError as error:
        raise SystemExit("CIFAR-10 modu için torch ile uyumlu torchvision kur.") from error
    data = CIFAR10(root, train=True, transform=ToTensor(), download=False)
    ids = torch.randperm(len(data), generator=torch.Generator().manual_seed(seed)).tolist()
    return Subset(data, ids[:1024]), Subset(data, ids[1024:1280]), 32, 10


def fit_vit(args, train_data, validation, size, classes, patch):
    torch.manual_seed(args.seed)
    model = TinyViT(size, patch, classes)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    order = torch.Generator().manual_seed(args.seed + 200)
    train_batches = DataLoader(train_data, batch_size=16, shuffle=True, generator=order)
    for _ in range(args.epochs):
        model.train()
        for images, labels in train_batches:
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(model(images), labels).backward()
            opt.step()
    correct = 0
    model.eval()
    with torch.inference_mode():
        for images, labels in DataLoader(validation, batch_size=16):
            correct += (model(images).argmax(dim=-1) == labels).sum().item()
    return {
        "tokens_with_cls": model.position.shape[1],
        "parameters": sum(p.numel() for p in model.parameters()),
        "validation_accuracy": correct / len(validation),
    }


# %% Dil modeli ve KV cache ile üretim
def text_data(path):
    if path is None:
        return "".join(
            f"Bir gün {name} {place} gitti. Orada {thing} buldu. "
            for name in ("Ada", "Ela", "Ece", "Duru")
            for place in ("parka", "bahçeye", "okula")
            for thing in ("bir taş", "bir kalem", "bir mektup")
        ) * 4
    with path.open(encoding="utf-8") as file:
        return file.read(100_000)


def text_batches(ids, starts, length):
    sequence = ids[starts[:, None] + torch.arange(length + 1)]
    return sequence[:, :-1], sequence[:, 1:]


def sample_token(logits, generator, top_k=None):
    if top_k is None:
        return logits.argmax(dim=-1, keepdim=True)
    values, indices = logits.topk(min(top_k, logits.shape[-1]), dim=-1)
    draw = torch.multinomial(values.softmax(dim=-1), 1, generator=generator)
    return indices.gather(-1, draw)


@torch.inference_mode()
def decode(model, prefix, count, seed, top_k, use_cache):
    generator = torch.Generator().manual_seed(seed)
    started = perf_counter()
    logits, cache = model(prefix, return_cache=use_cache)
    prefill = perf_counter() - started
    context = prefix
    tokens = []
    started = perf_counter()
    for _ in range(count):
        token = sample_token(logits[:, -1], generator, top_k)
        tokens.append(token)
        if use_cache:
            logits, cache = model(token, cache, return_cache=True)
        else:
            context = torch.cat((context, token), dim=1)
            logits, _ = model(context)
    elapsed = perf_counter() - started
    return torch.cat(tokens, dim=1), {
        "prefill_ms": prefill * 1000,
        "decode_tokens_per_second": count / elapsed,
        "persistent_kv_bytes": sum(value.numel() * value.element_size() for layer in (cache or ()) for value in layer),
    }


def fit_decoder(args, text):
    boundary = int(len(text) * 0.9)
    train, validation = text[:boundary], text[boundary:]
    alphabet = ["�"] + [char for char in sorted(set(train)) if char != "�"]
    lookup = {c: i for i, c in enumerate(alphabet)}
    train_ids = torch.tensor([lookup[c] for c in train], dtype=torch.long)
    validation_ids = torch.tensor([lookup.get(c, 0) for c in validation], dtype=torch.long)
    length = 32
    if min(train_ids.numel(), validation_ids.numel()) <= length:
        raise SystemExit("Decoder için iki veri bölümünün de 32 karakterden uzun olması gerekir.")
    torch.manual_seed(args.seed)
    model = TinyDecoder(len(alphabet), 64)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004)
    generator = torch.Generator().manual_seed(args.seed + 300)
    for _ in range(args.steps):
        starts = torch.randint(0, len(train_ids) - length, (12,), generator=generator)
        x, y = text_batches(train_ids, starts, length)
        optimizer.zero_grad(set_to_none=True)
        logits, _ = model(x)
        F.cross_entropy(logits.flatten(0, 1), y.flatten()).backward()
        optimizer.step()
    model.eval()
    total = tokens = 0
    with torch.inference_mode():
        for starts in torch.arange(0, len(validation_ids) - length, length).split(16):
            x, y = text_batches(validation_ids, starts, length)
            logits, _ = model(x)
            total += F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="sum").item()
            tokens += y.numel()
    prefix = validation_ids[:12][None]
    output = {}
    for name, top_k in (("greedy", None), ("top_k_5", 5)):
        new, cached = decode(model, prefix, count=16, seed=args.seed + 400, top_k=top_k, use_cache=True)
        baseline, full = decode(model, prefix, count=16, seed=args.seed + 400, top_k=top_k, use_cache=False)
        output[name] = {
            "completion": "".join(alphabet[i] for i in new[0].tolist()),
            "same_generated_tokens": torch.equal(new, baseline),
            "cached": cached,
            "full_prefix": full,
        }
    return {
        "parameters": sum(p.numel() for p in model.parameters()),
        "vocabulary_size": len(alphabet),
        "validation_nll": total / tokens,
        "validation_perplexity": math.exp(total / tokens),
        "validation_tokens": tokens,
        "prompt": "".join(alphabet[i] for i in prefix[0].tolist()),
        "generation": output,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--epochs", type=int, default=18, help="ViT epoch sayısı")
    parser.add_argument("--steps", type=int, default=30, help="Decoder eğitim adımı")
    parser.add_argument("--patches", type=int, nargs="+", default=[4, 8])
    parser.add_argument("--cifar-root", type=Path, help="Önceden hazırlanmış torchvision CIFAR-10 dizini")
    parser.add_argument("--stories", type=Path, help="Yerel UTF-8 hikâye metni")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if min(args.epochs, args.steps, *args.patches) < 1:
        parser.error("Epoch, adım ve patch boyutları pozitif olmalı.")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    check_implementation()
    train, validation, size, classes = image_data(args.cifar_root, args.seed + 100)
    if any(size % patch for patch in args.patches):
        parser.error(f"Her patch boyutu {size} değerini kalansız bölmeli.")
    report = {
        "seed": args.seed,
        "torch": torch.__version__,
        "device": "cpu",
        "vision_dataset": "CIFAR-10 train split" if args.cifar_root else "sentetik konum sınıflandırma",
        "vision_models": {patch: fit_vit(args, train, validation, size, classes, patch) for patch in args.patches},
        "text_dataset": "yerel UTF-8 metin" if args.stories else "sentetik kısa hikâyeler",
        "decoder": fit_decoder(args, text_data(args.stories)),
    }
    payload = json.dumps(report, ensure_ascii=False, indent=2)
    print(payload)
    if args.output:
        args.output.write_text(payload + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
