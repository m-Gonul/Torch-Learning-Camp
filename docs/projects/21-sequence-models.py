"""Ünite 21 · Sıfırdan RNN, GRU ve LSTM ile karakter düzeyinde dil modeli."""
import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F


# %% Recurrent hücreler ve dil modeli
GATES = {"rnn": 1, "gru": 3, "lstm": 4}


class RecurrentCell(nn.Module):
    def __init__(self, kind, input_dim, hidden_dim):
        super().__init__()
        self.kind = kind
        self.hidden_dim = hidden_dim
        self.input_projection = nn.Linear(input_dim, GATES[kind] * hidden_dim)
        self.state_projection = nn.Linear(hidden_dim, GATES[kind] * hidden_dim)

    def initial(self, x):
        h = x.new_zeros(x.shape[0], self.hidden_dim)
        return (h, h.clone()) if self.kind == "lstm" else (h,)

    def forward(self, x, state):
        h = state[0]
        xg = self.input_projection(x)
        hg = self.state_projection(h)
        if self.kind == "rnn":
            return ((xg + hg).tanh(),)
        if self.kind == "gru":
            xr, xz, xn = xg.chunk(3, dim=-1)
            hr, hz, hn = hg.chunk(3, dim=-1)
            reset = (xr + hr).sigmoid()
            update = (xz + hz).sigmoid()
            candidate = (xn + reset * hn).tanh()
            return ((1 - update) * candidate + update * h,)
        i, f, g, o = (xg + hg).chunk(4, dim=-1)
        c = f.sigmoid() * state[1] + i.sigmoid() * g.tanh()
        return (o.sigmoid() * c.tanh(), c)


class CharacterModel(nn.Module):
    def __init__(self, kind, vocabulary, hidden_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary, 24)
        self.cell = RecurrentCell(kind, 24, hidden_dim)
        self.output = nn.Linear(hidden_dim, vocabulary)

    def forward(self, ids, state=None):
        x = self.embedding(ids)
        if state is None:
            state = self.cell.initial(x)
        states = []
        for token in x.unbind(dim=1):
            state = self.cell(token, state)
            states.append(state[0])
        return self.output(torch.stack(states, dim=1)), state


# %% Metin, pencere ve parite
def tiny_text(seed, count):
    g = torch.Generator().manual_seed(seed)
    words = ("mor", "mavi", "sarı", "yeşil")
    picks = torch.randint(0, len(words), (count,), generator=g)
    return "".join(f"renk {words[i]} sonra {words[(i + 1) % len(words)]}. " for i in picks.tolist())


def load_text(path, validation_path, seed):
    if not path:
        return tiny_text(seed, 384), tiny_text(seed + 1, 96), "sentetik renk dizileri"
    text = path.read_text(encoding="utf-8")
    if validation_path:
        return text, validation_path.read_text(encoding="utf-8"), "ayrı metin dosyaları"
    boundary = int(len(text) * 0.9)
    return text[:boundary], text[boundary:], "tek metinde kronolojik yüzde 90/10"


def encode(train, validation):
    mapping = {character: i for i, character in enumerate(sorted(set(train)), start=1)}
    # 0, eğitim sözlüğünde bulunmayan karakterler için ayrılır.
    train_ids = torch.tensor([mapping[character] for character in train], dtype=torch.long)
    validation_ids = torch.tensor([mapping.get(character, 0) for character in validation], dtype=torch.long)
    return train_ids, validation_ids, len(mapping) + 1


def windows(ids, starts, length):
    tokens = ids[starts[:, None] + torch.arange(length + 1)]
    return tokens[:, :-1], tokens[:, 1:]


def check_implementation():
    for kind, implementation in (("rnn", nn.RNNCell), ("gru", nn.GRUCell), ("lstm", nn.LSTMCell)):
        native = implementation(3, 5).double()
        ours = RecurrentCell(kind, 3, 5).double()
        with torch.no_grad():
            ours.input_projection.weight.copy_(native.weight_ih)
            ours.input_projection.bias.copy_(native.bias_ih)
            ours.state_projection.weight.copy_(native.weight_hh)
            ours.state_projection.bias.copy_(native.bias_hh)
        x = torch.randn(2, 3, dtype=torch.double, requires_grad=True)
        h = torch.randn(2, 5, dtype=torch.double)
        c = torch.randn_like(h)
        native_state = (h, c) if kind == "lstm" else h
        state = (h, c) if kind == "lstm" else (h,)
        for _ in range(3):
            native_state = native(x, native_state)
            state = ours(x, state)
        native_outputs = native_state if isinstance(native_state, tuple) else (native_state,)
        for actual, expected in zip(state, native_outputs):
            assert torch.allclose(actual, expected, atol=1e-10)
        actual_grad = torch.autograd.grad(sum(value.square().sum() for value in state), x)[0]
        expected_grad = torch.autograd.grad(sum(value.square().sum() for value in native_outputs), x)[0]
        assert torch.allclose(actual_grad, expected_grad, atol=1e-10)


@torch.inference_mode()
def evaluate(model, ids, length, batch_size):
    model.eval()
    starts = torch.arange(0, len(ids) - length, length)
    total_nll = tokens = 0
    for group in starts.split(batch_size):
        x, y = windows(ids, group, length)
        logits, _ = model(x)
        total_nll += F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="sum").item()
        tokens += y.numel()
    mean_nll = total_nll / tokens
    return {"validation_nll": mean_nll, "validation_perplexity": math.exp(mean_nll), "validation_tokens": tokens}


# %% Truncated BPTT ve deney raporu
def train(kind, train_ids, validation_ids, vocab_size, args):
    torch.manual_seed(args.seed)
    model = CharacterModel(kind, vocab_size, args.hidden)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.006)
    g = torch.Generator().manual_seed(args.seed + 200)
    state_elements = args.hidden * (2 if kind == "lstm" else 1)
    samples = []
    total_nll = gradient_norm = 0.0
    started = perf_counter()
    model.train()
    for step in range(1, args.steps + 1):
        starts = torch.randint(0, len(train_ids) - args.length, (args.batch_size,), generator=g)
        x, y = windows(train_ids, starts, args.length)
        state = None
        optimizer.zero_grad(set_to_none=True)
        for x_chunk, y_chunk in zip(x.split(args.bptt, dim=1), y.split(args.bptt, dim=1)):
            logits, state = model(x_chunk, state)
            nll = F.cross_entropy(logits.flatten(0, 1), y_chunk.flatten(), reduction="sum")
            (nll / y.numel()).backward()
            # State değerleri ileri taşınır. Bir sonraki chunk önceki grafı açmaz.
            state = tuple(value.detach() for value in state)
            total_nll += nll.item()
        gradient_norm += nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0).item()
        optimizer.step()
        if step == 1 or step == args.steps:
            samples.append({"step": step, "running_train_nll": total_nll / (step * y.numel())})
    seconds = perf_counter() - started
    train_tokens = args.steps * args.batch_size * args.length
    return {
        "parameters": sum(p.numel() for p in model.parameters()),
        "state_bytes_per_sequence": state_elements * next(model.parameters()).element_size(),
        "train_tokens": train_tokens,
        "train_tokens_per_second": train_tokens / seconds,
        "mean_preclip_gradient_norm": gradient_norm / args.steps,
        "training_trace": samples,
        **evaluate(model, validation_ids, args.length, args.batch_size),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--length", type=int, default=24)
    parser.add_argument("--bptt", type=int, default=12)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--text", type=Path, help="Yerel UTF-8 metin dosyası")
    parser.add_argument("--validation-text", type=Path, help="İsteğe bağlı ayrı validation dosyası")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if min(args.steps, args.batch_size, args.length, args.bptt, args.hidden) < 1:
        parser.error("Boyutlar ve adım sayısı pozitif olmalı.")
    if args.validation_text and not args.text:
        parser.error("--validation-text seçeneği --text ile birlikte kullanılır.")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    check_implementation()
    train_text, validation_text, name = load_text(args.text, args.validation_text, args.seed + 100)
    train_ids, validation_ids, vocab_size = encode(train_text, validation_text)
    if min(len(train_ids), len(validation_ids)) <= args.length:
        parser.error("Her veri bölümünde --length değerinden fazla karakter olmalı.")
    report = {
        "seed": args.seed,
        "dataset": name,
        "torch": torch.__version__,
        "device": "cpu",
        "vocabulary_size": vocab_size,
        "unknown_validation_characters": int((validation_ids == 0).sum()),
        "length": args.length,
        "bptt": args.bptt,
        "models": {
            kind: train(kind, train_ids, validation_ids, vocab_size, args)
            for kind in GATES
        },
    }
    payload = json.dumps(report, ensure_ascii=False, indent=2)
    print(payload)
    if args.output:
        args.output.write_text(payload + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
