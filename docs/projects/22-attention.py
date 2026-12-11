"""Ünite 22 · Attention referansı, PyTorch SDPA paritesi ve gecikme deneyi."""
import argparse
import json
import statistics
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F
from torch.utils.benchmark import Timer


# %% Maske, head grupları ve attention
def permission_mask(key_valid, query_length, causal=False, query_start=0):
    """True, key konumunun attention'a katılabileceğini belirtir."""
    allowed = key_valid[:, None, None, :]
    if not causal:
        return allowed
    key_position = torch.arange(key_valid.shape[-1], device=key_valid.device)
    query_position = torch.arange(query_length, device=key_valid.device) + query_start
    return allowed & (key_position[None, :] <= query_position[:, None])


def expand_groups(q, k, v):
    query_heads, key_heads = q.shape[-3], k.shape[-3]
    if query_heads % key_heads:
        raise ValueError("Query head sayısı KV head sayısının katı olmalı.")
    group_size = query_heads // key_heads
    if group_size == 1:
        return k, v
    return k.repeat_interleave(group_size, dim=-3), v.repeat_interleave(group_size, dim=-3)


def reference(q, k, v, allowed=None):
    k, v = expand_groups(q, k, v)
    score = (q @ k.transpose(-2, -1)) / q.shape[-1] ** 0.5
    if allowed is None:
        return score.softmax(dim=-1) @ v
    nonempty = allowed.any(dim=-1, keepdim=True)
    score = score.masked_fill(~allowed, -torch.inf)
    score = torch.where(nonempty, score, 0.0)
    probability = score.softmax(dim=-1).masked_fill(~allowed, 0.0)
    return probability @ v


def pytorch_attention(q, k, v, allowed=None):
    # Açık genişletmenin byte ve süre maliyetini ayrı ölçebilmek için.
    k, v = expand_groups(q, k, v)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, dropout_p=0.0)


def pytorch_grouped(q, k, v, allowed=None):
    return F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, dropout_p=0.0, enable_gqa=True)


def inputs(batch, query_heads, kv_heads, lq, lk, head_dim, dtype, device, seed):
    generator = torch.Generator(device=device).manual_seed(seed)

    def sample(heads, length):
        return torch.randn(batch, heads, length, head_dim, generator=generator, dtype=dtype, device=device)

    return sample(query_heads, lq), sample(kv_heads, lk), sample(kv_heads, lk)


# %% İleri ve geri parite
def check_implementation():
    checks = []
    for q_heads, k_heads, lq, lk, causal, offset in (
        (4, 4, 6, 6, True, 0),     # MHA self-attention
        (4, 1, 3, 8, False, 0),    # MQA cross-attention
        (4, 2, 2, 7, True, 5),     # GQA ile cache chunk
    ):
        tensors = inputs(2, q_heads, k_heads, lq, lk, 8, torch.float64, "cpu", 22)
        tensors = tuple(tensor.requires_grad_() for tensor in tensors)
        valid = torch.ones(2, lk, dtype=torch.bool)
        valid[0, -1] = False
        valid[1] = False  # Tamamen maskeli örnek.
        allowed = permission_mask(valid, lq, causal=causal, query_start=offset)
        ref = reference(*tensors, allowed)
        assert torch.count_nonzero(ref[1]) == 0
        # Her iki yola aynı upstream ağırlığı ver.
        upstream = torch.arange(ref.numel(), dtype=ref.dtype).reshape_as(ref) / ref.numel()
        ref_grads = torch.autograd.grad((ref * upstream).sum(), tensors)
        routes = {"sdpa_expanded_kv": pytorch_attention}
        if q_heads != k_heads:
            routes["sdpa_native_gqa"] = pytorch_grouped
        errors = {}
        for name, operation in routes.items():
            native = operation(*tensors, allowed)
            torch.testing.assert_close(ref, native, rtol=1e-8, atol=1e-10)
            native_grads = torch.autograd.grad((native * upstream).sum(), tensors)
            for actual, expected in zip(ref_grads, native_grads):
                torch.testing.assert_close(actual, expected, rtol=1e-8, atol=1e-10)
                assert torch.isfinite(actual).all()
            errors[name] = {
                "max_output_error": (ref - native).abs().max().item(),
                "max_gradient_error": max((a - b).abs().max().item() for a, b in zip(ref_grads, native_grads)),
            }
        checks.append({
            "query_heads": q_heads,
            "kv_heads": k_heads,
            "query_length": lq,
            "key_length": lk,
            "errors": errors,
        })
    return checks


# %% Zamanlama ve deney raporu
def cpu_time(function, repeats):
    timer = Timer(stmt="fn()", globals={"fn": function}, num_threads=1)
    measurement = timer.blocked_autorange(min_run_time=repeats / 1000)
    return {"median_ms": measurement.median * 1000, "peak_extra_device_bytes": None}


def cuda_time(function, device, repeats):
    for _ in range(4):
        function()
    torch.cuda.synchronize(device)
    before = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    times = []
    for _ in range(repeats):
        started = perf_counter()
        function()
        torch.cuda.synchronize(device)
        times.append(perf_counter() - started)
    return {
        "median_ms": statistics.median(times) * 1000,
        "peak_extra_device_bytes": torch.cuda.max_memory_allocated(device) - before,
    }


def benchmark(device, lengths, repeats, seed, backward):
    def measure(function):
        return cuda_time(function, device, repeats) if device.type == "cuda" else cpu_time(function, repeats)

    results = []
    for length in lengths:
        for name, kv_heads, lq in (("mha", 4, length), ("mqa", 1, length), ("gqa-cross", 2, max(1, length // 2))):
            q, k, v = inputs(2, 4, kv_heads, lq, length, 16, torch.float32, device, seed)
            valid = torch.ones(2, length, device=device, dtype=torch.bool)
            allowed = permission_mask(valid, lq, causal=name != "gqa-cross")
            gradient_inputs = tuple(x.detach().requires_grad_() for x in (q, k, v))
            routes = {"reference": reference, "sdpa_expanded_kv": pytorch_attention}
            if kv_heads != q.shape[1]:
                routes["sdpa_native_gqa"] = pytorch_grouped
            forward = {}
            forward_backward = {}
            for route, operation in routes.items():
                @torch.inference_mode()
                def run():
                    return operation(q, k, v, allowed)

                forward[route] = measure(run)
                if backward:
                    def run_with_gradient():
                        result = operation(*gradient_inputs, allowed)
                        return torch.autograd.grad(result.square().mean(), gradient_inputs)

                    forward_backward[route] = measure(run_with_gradient)
            results.append({
                "variant": name,
                "lq": lq,
                "lk": length,
                "kv_heads": kv_heads,
                "one_score_tensor_bytes": q.shape[0] * q.shape[1] * lq * length * q.element_size(),
                "unexpanded_kv_bytes": (k.numel() + v.numel()) * k.element_size(),
                "forward": forward,
                "forward_backward": forward_backward,
            })
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=22)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--lengths", type=int, nargs="+", default=[32, 128, 256])
    parser.add_argument("--repeats", type=int, default=20, help="CUDA tekrar sayısı veya CPU alt ölçüm süresi (ms)")
    parser.add_argument("--backward", action="store_true", help="İleri ve gradyan hesaplama süresini de ölç")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if min(*args.lengths, args.repeats) < 1:
        parser.error("Dizi boyu ve tekrar değeri pozitif olmalı.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA cihazı bulunamadı.")
    torch.set_num_threads(1)
    device = torch.device(args.device)
    report = {
        "seed": args.seed,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
        "parity_dtype": "float64",
        "benchmark_dtype": "float32",
        "parity": check_implementation(),
        "timings": benchmark(device, args.lengths, args.repeats, args.seed, args.backward),
    }
    payload = json.dumps(report, ensure_ascii=False, indent=2)
    print(payload)
    if args.output:
        args.output.write_text(payload + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
