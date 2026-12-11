"""Ünite 24 · Selective SSM, causal attention ve grafik ağı deneyleri."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F


# %% Scan ve selective SSM
def serial_scan(a, b, state):
    states = []
    for t in range(a.shape[1]):
        state = a[:, t] * state + b[:, t]
        states.append(state)
    return torch.stack(states, dim=1)


def associative_scan(a, b, state):
    """Her zaman adımı (a,b) biçiminde affine dönüşümdür."""
    step = 1
    while step < a.shape[1]:
        # Soldaki önceki zamanı, sağdaki sonraki zamanı temsil eder.
        a_next = torch.cat((a[:, :step], a[:, step:] * a[:, :-step]), dim=1)
        b_next = torch.cat((b[:, :step], b[:, step:] + a[:, step:] * b[:, :-step]), dim=1)
        a, b = a_next, b_next
        step *= 2
    return a * state[:, None] + b


class SelectiveBlock(nn.Module):
    """Öğretici Mamba benzeri blok. Seri referans ve PyTorch prefix scan."""

    def __init__(self, width, states):
        super().__init__()
        self.states = states
        self.input = nn.Linear(width, 2 * width)
        self.local = nn.Conv1d(width, width, kernel_size=3, groups=width)
        self.mix = nn.Linear(width, width + 2 * states)
        self.log_decay = nn.Parameter(torch.linspace(-4.0, 0.0, states).expand(width, -1).clone())
        self.direct = nn.Parameter(torch.ones(width))
        self.output = nn.Linear(width, width)

    def forward(self, x, scan=associative_scan):
        signal, gate = self.input(x).chunk(2, dim=-1)
        signal = F.silu(self.local(F.pad(signal.transpose(1, 2), (2, 0))).transpose(1, 2))
        width = signal.shape[-1]
        delta, b, c = self.mix(signal).split((width, self.states, self.states), dim=-1)
        delta = F.softplus(delta)
        a = (delta[..., None] * -self.log_decay.exp()).exp()
        # ZOH'nun tam B katsayısı yerine öğretici ΔB güncellemesi.
        drive = (delta * signal)[..., None] * b[:, :, None, :]
        initial = x.new_zeros(x.shape[0], width, self.states)
        h = scan(a, drive, initial)
        read = (h * c[:, :, None, :]).sum(dim=-1) + signal * self.direct
        return x + self.output(read * F.silu(gate))


class CausalBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.qkv = nn.Linear(width, 3 * width)
        self.output = nn.Linear(width, width)

    def forward(self, x):
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        y = F.scaled_dot_product_attention(q[:, None], k[:, None], v[:, None], is_causal=True)
        return x + self.output(y[:, 0])


class CopyModel(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.embed = nn.Linear(10, 32)
        self.block = SelectiveBlock(32, 6) if kind == "ssm" else CausalBlock(32)
        self.head = nn.Linear(32, 8)

    def forward(self, x):
        return self.head(self.block(self.embed(x))[:, -1])


def make_copy_batch(batch, length, generator):
    values = torch.randint(0, 8, (batch, length - 1), generator=generator)
    marker = torch.randint(0, max(1, length // 2), (batch,), generator=generator)
    rows = torch.arange(batch)
    target = values[rows, marker]
    x = torch.zeros(batch, length, 10)
    x[:, :-1, :8] = F.one_hot(values, 8).float()
    x[rows, marker, 8] = 1.0
    x[:, -1, 9] = 1.0
    return x, target


def fit_copy(kind, steps, train_length, lengths, seed):
    torch.manual_seed(seed)
    model = CopyModel(kind)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004)
    g = torch.Generator().manual_seed(seed + 100)
    started = perf_counter()
    for _ in range(steps):
        x, y = make_copy_batch(32, train_length, g)
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    seconds = perf_counter() - started
    model.eval()
    results = []
    with torch.inference_mode():
        for length in lengths:
            test_generator = torch.Generator().manual_seed(seed + 200 + length)
            x, y = make_copy_batch(128, length, test_generator)
            logits = model(x)
            model(x)
            start = perf_counter()
            for _ in range(5):
                model(x)
            elapsed = perf_counter() - start
            results.append({
                "length": length,
                "accuracy": (logits.argmax(dim=-1) == y).float().mean().item(),
                "inference_tokens_per_second": x.shape[0] * length * 5 / elapsed,
            })
    return {
        "parameters": sum(p.numel() for p in model.parameters()),
        "train_tokens_per_second": steps * train_length * 32 / seconds,
        "validation": results,
    }


# %% GCN, GAT ve grafik verisi
def symmetric_edges(source, target, count):
    # Yönsüz kenarlar, tekil self-loop ve duplicate kenar temizliği.
    self_ids = torch.arange(count)
    i = torch.cat((source, target, self_ids))
    j = torch.cat((target, source, self_ids))
    keys = (i * count + j).unique()
    return torch.stack((keys // count, keys % count))


def gcn_aggregate(x, edges):
    src, dst = edges
    degree = torch.bincount(dst, minlength=x.shape[0]).clamp_min(1).to(x.dtype)
    weights = degree[src].rsqrt() * degree[dst].rsqrt()
    return torch.index_add(torch.zeros_like(x), 0, dst, x[src] * weights[:, None])


def edge_softmax(logits, dst, nodes):
    max_per_node = logits.new_full((nodes,), -torch.inf).scatter_reduce(
        0, dst, logits, reduce="amax", include_self=True
    )
    numerator = (logits - max_per_node[dst]).exp()
    denominator = torch.index_add(logits.new_zeros(nodes), 0, dst, numerator)
    return numerator / denominator[dst]


class GraphLayer(nn.Module):
    def __init__(self, in_features, out_features, mode):
        super().__init__()
        self.mode = mode
        self.project = nn.Linear(in_features, out_features, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_features))
        if mode == "gat":
            self.source_score = nn.Linear(out_features, 1, bias=False)
            self.target_score = nn.Linear(out_features, 1, bias=False)

    def forward(self, x, edges):
        z = self.project(x)
        if self.mode == "gcn":
            return gcn_aggregate(z, edges) + self.bias
        src, dst = edges
        edge_score = self.source_score(z)[src, 0] + self.target_score(z)[dst, 0]
        alpha = edge_softmax(F.leaky_relu(edge_score, negative_slope=0.2), dst, len(x))
        return torch.index_add(torch.zeros_like(z), 0, dst, alpha[:, None] * z[src]) + self.bias


def batch_graphs(node_and_edges):
    graphs = []
    edges = []
    group = []
    offset = 0
    for batch_index, (x, edge_index) in enumerate(node_and_edges):
        graphs.append(x)
        edges.append(edge_index + offset)
        group.append(torch.full((len(x),), batch_index, dtype=torch.long, device=x.device))
        offset += len(x)
    return torch.cat(graphs), torch.cat(edges, dim=1), torch.cat(group)


def synthetic_graph(seed):
    g = torch.Generator().manual_seed(seed)
    nodes_per_class = 28
    labels = torch.arange(3).repeat_interleave(nodes_per_class)
    count = len(labels)
    centers = torch.randn(3, 12, generator=g) * 0.45
    features = centers[labels] + torch.randn(count, 12, generator=g)
    source = torch.arange(count).repeat_interleave(4)
    random_neighbors = torch.randint(0, nodes_per_class, (len(source),), generator=g)
    target = labels[source] * nodes_per_class + random_neighbors
    cross_source = torch.arange(0, count, 5)
    cross_target = (cross_source + nodes_per_class) % count
    edges = symmetric_edges(torch.cat((source, cross_source)), torch.cat((target, cross_target)), count)
    return features, labels, edges, "sentetik topluluk grafı"


def read_cora(directory):
    with (directory / "cora.content").open(encoding="utf-8") as file:
        rows = [line.split() for line in file if line.strip()]
    with (directory / "cora.cites").open(encoding="utf-8") as file:
        citations = [line.split() for line in file if line.strip()]
    nodes = {row[0]: i for i, row in enumerate(rows)}
    names = {name: i for i, name in enumerate(sorted({row[-1] for row in rows}))}
    features = torch.tensor([[float(value) for value in row[1:-1]] for row in rows])
    features = features / features.sum(dim=1, keepdim=True).clamp_min(1)
    labels = torch.tensor([names[row[-1]] for row in rows])
    indexed = torch.tensor([(nodes[u], nodes[v]) for u, v in citations], dtype=torch.long).reshape(-1, 2)
    edges = symmetric_edges(indexed[:, 0], indexed[:, 1], len(nodes))
    return features, labels, edges, "Cora ham dosyaları, tabakalı yerel split"


def stratified_split(labels, seed):
    g = torch.Generator().manual_seed(seed)
    train, valid, test = [], [], []
    for label in labels.unique():
        indices = (labels == label).nonzero().flatten()
        if len(indices) < 3:
            raise ValueError("Her sınıf en az üç düğüm içermeli.")
        indices = indices[torch.randperm(len(indices), generator=g)]
        n_train = max(1, min(20, len(indices) // 4))
        n_valid = max(1, min(30, len(indices) // 4))
        train.append(indices[:n_train])
        valid.append(indices[n_train:n_train + n_valid])
        test.append(indices[n_train + n_valid:])
    return torch.cat(train), torch.cat(valid), torch.cat(test)


def fit_graph(mode, features, labels, edges, split, steps, seed):
    torch.manual_seed(seed)
    train, validation, test = split
    first = GraphLayer(features.shape[-1], 24, mode)
    second = GraphLayer(24, int(labels.max()) + 1, mode)
    parameters = list(first.parameters()) + list(second.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=0.02)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        logits = second(first(features, edges).relu(), edges)
        F.cross_entropy(logits[train], labels[train]).backward()
        optimizer.step()
    with torch.inference_mode():
        prediction = second(first(features, edges).relu(), edges).argmax(dim=-1)

    def accuracy(indices):
        return (prediction[indices] == labels[indices]).float().mean().item()

    return {
        "parameters": sum(p.numel() for p in parameters),
        "train_accuracy": accuracy(train),
        "validation_accuracy": accuracy(validation),
        "test_accuracy": accuracy(test),
    }


# %% Parite testleri ve deney raporu
def check_implementation():
    a = torch.rand(2, 7, 4, dtype=torch.double, requires_grad=True)
    b = torch.randn_like(a, requires_grad=True)
    initial = torch.randn(2, 4, dtype=torch.double)
    expected = serial_scan(a, b, initial)
    reference = associative_scan(a, b, initial)
    torch.testing.assert_close(reference, expected)
    gradients = torch.autograd.grad(reference.square().sum(), (a, b))
    expected_gradients = torch.autograd.grad(expected.square().sum(), (a, b))
    for actual, target in zip(gradients, expected_gradients):
        torch.testing.assert_close(actual, target)
    block = SelectiveBlock(8, 3)
    sequence = torch.randn(2, 7, 8)
    torch.testing.assert_close(block(sequence), block(sequence, serial_scan), atol=1e-6, rtol=1e-5)
    changed = sequence.clone()
    changed[:, 4:] += 5
    torch.testing.assert_close(block(sequence)[:, :4], block(changed)[:, :4], atol=1e-6, rtol=1e-5)

    x = torch.randn(3, 5)
    edges = symmetric_edges(torch.tensor([0, 1]), torch.tensor([1, 2]), len(x))
    adjacency = torch.zeros(3, 3)
    adjacency[edges[1], edges[0]] = 1
    degree = adjacency.sum(1).rsqrt()
    torch.testing.assert_close(gcn_aggregate(x, edges), (degree[:, None] * adjacency * degree[None, :]) @ x)
    scores = torch.randn(edges.shape[1], requires_grad=True)
    src, dst = edges
    probabilities = edge_softmax(scores, dst, len(x))
    column_totals = torch.index_add(torch.zeros(3), 0, dst, probabilities)
    torch.testing.assert_close(column_totals, torch.ones_like(column_totals))
    probabilities.square().sum().backward()
    assert torch.isfinite(scores.grad).all()
    batched, joint_edges, batches = batch_graphs([(x, edges), (2 * x, edges)])
    assert torch.equal(batches[joint_edges[0]], batches[joint_edges[1]])
    torch.testing.assert_close(gcn_aggregate(batched, joint_edges), torch.cat((gcn_aggregate(x, edges), gcn_aggregate(2 * x, edges))))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=24)
    parser.add_argument("--steps", type=int, default=180)
    parser.add_argument("--graph-steps", type=int, default=40)
    parser.add_argument("--train-length", type=int, default=24)
    parser.add_argument("--lengths", type=int, nargs="+", default=[24, 48, 96])
    parser.add_argument("--cora-root", type=Path, help="cora.content ve cora.cites içeren dizin")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if min(args.steps, args.graph_steps) < 1 or min(args.train_length, *args.lengths) < 2:
        parser.error("Adım sayıları pozitif ve dizi uzunlukları en az 2 olmalı.")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    check_implementation()
    if args.cora_root:
        features, labels, edges, dataset = read_cora(args.cora_root)
    else:
        features, labels, edges, dataset = synthetic_graph(args.seed + 300)
    split = stratified_split(labels, args.seed + 400)
    report = {
        "seed": args.seed,
        "device": "cpu",
        "torch": torch.__version__,
        "copy_training_length": args.train_length,
        "selective_copy": {
            kind: fit_copy(kind, args.steps, args.train_length, args.lengths, args.seed)
            for kind in ("ssm", "attention")
        },
        "graph_dataset": dataset,
        "graph_split_sizes": [len(indices) for indices in split],
        "graphs": {
            mode: fit_graph(mode, features, labels, edges, split, args.graph_steps, args.seed)
            for mode in ("gcn", "gat")
        },
    }
    payload = json.dumps(report, ensure_ascii=False, indent=2)
    print(payload)
    if args.output:
        args.output.write_text(payload + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
