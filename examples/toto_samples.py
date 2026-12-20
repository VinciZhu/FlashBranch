"""Toto 1.0 sample paths with one shared history prefill.

Branch type: sample paths. Toto decodes one 64-step patch at a time. Its official sampler
(TotoForecaster.forecast) repeats every series once per sample and prefills each copy, so every
causal time layer computes and stores the same history K/V once per sample.

Why the history is shareable: time attention is causal, so the history K/V never reads a sample.
Here the history is prefilled once per series. Each new patch of each sample then reads the shared
history K/V and its own sample's K/V in one FlashBranch.shared call. Toto's causal patch scaler
(running Welford statistics, clamped by statistics of the history) is computed once for the
history and continued over each sample's own patches.

Sharing is exact. The check feeds the same continuation to both paths (teacher forcing) and
compares the predicted means with Toto's official KV-cache decoding in FP32. With --dtype float32
and the reference backend they agree to ~2e-7 (FP32 roundoff). Under BF16 autocast with fused FA-4
the difference is ~3e-3, the same size as Toto's own BF16 decoding.

    python examples/toto_samples.py                     # BF16 autocast, fused FA-4
    python examples/toto_samples.py --dtype float32     # FP32, reference backend
"""

import argparse
import math
import os
import time

import torch
from huggingface_hub import snapshot_download
from toto.data.util.dataset import MaskedTimeseries, replace_extreme_values
from toto.inference.forecaster import TotoForecaster
from toto.model.attention import AttentionAxis, BaseMultiheadAttention, TimeWiseMultiheadAttention
from toto.model.toto import Toto

from flash_branch import FlashBranch


class SharedCache:
    """Toto's KVCache interface: one history K/V per time layer, plus each sample's own K/V."""

    def __init__(self, model, rows, samples, steps, dtype, fb):
        layers = model.transformer.layers
        times = [
            i
            for i, layer in enumerate(layers)
            if isinstance(layer.attention, TimeWiseMultiheadAttention)
        ]
        self.index = {layer: c for c, layer in enumerate(times)}
        h, d = layers[times[0]].attention.num_heads, layers[times[0]].attention.head_dim
        self.rows, self.samples, self.dtype, self.fb = rows, samples, dtype, fb
        self.history = [None] * len(times)  # (k, v) as [rows, P, H, D]
        # Each sample's own K/V, step-major: the decoded steps form one dense region, read in place.
        shape = (steps, rows, samples, h, d)
        self.k = [torch.zeros(shape, device="cuda", dtype=dtype) for _ in times]
        self.v = [torch.zeros(shape, device="cuda", dtype=dtype) for _ in times]
        self.length = [0] * len(times)  # decoded patches per time layer
        self.decoding = False

    def current_len(self, c):
        return (0 if self.history[c] is None else self.history[c][0].shape[1]) + self.length[c]

    def seq_len(self, layer_idx):
        return self.current_len(self.index[layer_idx])

    def append(self, layer_idx, kv):  # history prefill: [rows, H, P, D]
        k, v = (x.transpose(1, 2).to(self.dtype).contiguous() for x in kv)
        self.history[self.index[layer_idx]] = k, v

    def __getitem__(self, layer_idx):
        return [x.transpose(1, 2) for x in self.history[self.index[layer_idx]]]

    def attend(self, layer_idx, q, k, v):
        """New-patch q/k/v [S*rows, H, 1, D], sample-major, over shared history + own sample."""
        c, s, r = self.index[layer_idx], self.samples, self.rows
        n, h, d = self.length[c], q.shape[1], q.shape[-1]
        self.k[c][n] = k.view(s, r, h, d).transpose(0, 1)
        self.v[c][n] = v.view(s, r, h, d).transpose(0, 1)
        self.length[c] = n + 1
        q = q.view(s, r, h, 1, d).permute(1, 0, 3, 2, 4).contiguous()  # [rows, S, 1, H, D]
        hk, hv = self.history[c]
        bk, bv = (x[: n + 1].permute(1, 2, 0, 3, 4) for x in (self.k[c], self.v[c]))
        out = self.fb.shared(q, hk, hv, bk, bv, branch_causal=True)
        return out.permute(1, 0, 3, 2, 4).reshape(s * r, h, 1, d)


official_forward = BaseMultiheadAttention.forward


def attention_forward(self, layer_idx, inputs, attention_mask=None, kv_cache=None):
    """Toto's attention, except time layers read a SharedCache while decoding."""
    decoding = isinstance(kv_cache, SharedCache) and kv_cache.decoding
    if not (decoding and self.attention_axis == AttentionAxis.TIME):
        return official_forward(self, layer_idx, inputs, attention_mask, kv_cache)
    batch, variate, seq_len, _ = inputs.shape
    q, k, v = self.get_qkv(self.rearrange_inputs(inputs))
    q, k = self.rotary_emb.rotate_queries_and_keys(q, k, seq_pos_offset=kv_cache.seq_len(layer_idx))
    out = kv_cache.attend(layer_idx, *(x.to(kv_cache.dtype).contiguous() for x in (q, k, v)))
    return self.wO(self.rearrange_output(out, batch, variate, seq_len))


BaseMultiheadAttention.forward = attention_forward


class SharedScaler:
    """CausalPatchStdMeanScaler while decoding: history statistics once, continued per sample."""

    def __init__(self, scaler, history, samples):
        x = history.double()  # Toto computes the statistics in float64
        self.scaler, self.t = scaler, x.shape[-1]
        mean = x.mean(-1, keepdim=True)
        m2 = (x - mean).square().sum(-1, keepdim=True)
        self.mean, self.m2 = mean.repeat(samples, 1, 1), m2.repeat(samples, 1, 1)
        g = (self.m2 / self.t + scaler.minimum_scale).sqrt()  # global scale of the history
        e = 10.0**scaler.scale_factor_exponent
        self.low, self.high = (g / e).clamp_min(scaler.minimum_scale), g * e

    def __call__(self, data, padding_mask, weights, prefix_length=None):
        g = data[..., self.t :].double()  # each sample's generated values
        count = self.t + torch.arange(1, g.shape[-1] + 1, device=g.device, dtype=g.dtype)
        means = (self.mean * self.t + g.cumsum(-1)) / count
        shifted = torch.cat([self.mean, means[..., :-1]], -1)
        m2 = self.m2[..., 0] + ((g - shifted) * (g - means)).sum(-1)
        scale = (m2[..., None] / (count[-1] - 1) + self.scaler.minimum_scale).sqrt()
        scale = scale.clamp(self.low, self.high).to(data.dtype)
        mean = means[..., -1:].to(data.dtype)
        return (data - mean) / scale, mean.expand_as(data), scale.expand_as(data)


def masks(x):
    return torch.ones_like(x, dtype=torch.bool), torch.zeros_like(x, dtype=torch.int)


@torch.no_grad()
def shared_forecast(model, series, horizon, samples, fb, forced=None):
    """Samples [B, V, horizon, S], or with forced continuations [S*B, V, horizon] their means."""
    patch, (b, var, t) = model.patch_embed.stride, series.shape
    steps = math.ceil(horizon / patch)
    dtype = torch.bfloat16 if torch.is_autocast_enabled() else series.dtype
    cache = SharedCache(model, b * var, samples, steps, dtype, fb)
    flat, loc, scale = model.backbone(series, *masks(series), cache, t)  # the shared prefill
    out = model.output_distribution(flat[:, :, -patch:]), loc[..., -patch:], scale[..., -patch:]
    cache.decoding = True
    official_scaler, model.scaler = model.scaler, SharedScaler(model.scaler, series, samples)
    inputs, means = series.repeat(samples, 1, 1), []  # sample-major rows, as Toto's sampler
    for step in range(steps):
        distr = TotoForecaster.create_affine_transformed(*out)
        if forced is None:
            draw = distr.sample((samples,)) if step == 0 else distr.sample()
            new = replace_extreme_values(draw.reshape(-1, var, patch))
        else:
            means.append(distr.mean.repeat(samples, 1, 1) if step == 0 else distr.mean)
            new = forced[..., step * patch : (step + 1) * patch]
        inputs = torch.cat([inputs, new], -1)
        if step + 1 < steps:
            out = model(inputs, *masks(inputs), kv_cache=cache, scaling_prefix_length=t)
    model.scaler = official_scaler
    if forced is not None:
        return torch.cat(means, -1)
    return inputs[..., t : t + horizon].view(samples, b, var, horizon).permute(1, 2, 3, 0)


@torch.no_grad()
def official_forecast(model, series, horizon, samples):
    pad, ids = masks(series)
    interval = torch.full(series.shape[:2], 3600, device="cuda", dtype=torch.int)
    data = MaskedTimeseries(series, pad, ids, ids, interval)
    forecast = TotoForecaster(model).forecast(
        data, prediction_length=horizon, num_samples=samples, samples_per_batch=samples
    )
    return forecast.samples


@torch.no_grad()
def toto_means(model, history, forced):
    """Toto's official KV-cache decoding of every sample copy, teacher-forced: predicted means."""
    patch, t = model.patch_embed.stride, history.shape[-1]
    x = history.repeat(forced.shape[0] // history.shape[0], 1, 1)
    cache = model.allocate_kv_cache(x.shape[0], x.shape[1], t + forced.shape[-1], "cuda", x.dtype)
    means = []
    for new in forced.split(patch, -1):
        out = model(x, *masks(x), kv_cache=cache, scaling_prefix_length=t)
        means.append(TotoForecaster.create_affine_transformed(*out).mean[..., -patch:])
        x = torch.cat([x, new], -1)
    return torch.cat(means, -1)


def make_series(rows, length, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    t = torch.arange(length, device="cuda")
    level = torch.randn(rows, 1, length, device="cuda", generator=g).cumsum(-1) * 0.1
    noise = 0.2 * torch.randn(rows, 1, length, device="cuda", generator=g)
    return level + torch.sin(2 * math.pi * t / 24) + noise


def rel(x, ref):
    return ((x.double() - ref.double()).norm() / ref.double().norm()).item()


def wall(fn, repeats=3):
    fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / repeats * 1e3


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Datadog/Toto-Open-Base-1.0")
    p.add_argument("--series", type=int, default=8)
    p.add_argument("--context", type=int, default=2048)
    p.add_argument("--horizon", type=int, default=256)
    p.add_argument("--samples", type=int, default=256)
    p.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    args = p.parse_args()
    bf16 = args.dtype == "bfloat16"
    fb = FlashBranch() if bf16 else FlashBranch("reference")
    path = args.model if os.path.isdir(args.model) else snapshot_download(args.model)
    model = Toto.load_from_checkpoint(path).cuda().eval().model
    patch = model.patch_embed.stride
    autocast = lambda: torch.autocast("cuda", torch.bfloat16, enabled=bf16)

    # Exactness: teacher-force one continuation per sample through both paths.
    b, s = 2, 8
    history = make_series(b, args.context)
    forced = make_series(s * b, 4 * patch, seed=1) + history[..., -1:].repeat(s, 1, 1)
    ref = toto_means(model, history, forced)  # FP32
    with autocast():
        got = shared_forecast(model, history, forced.shape[-1], s, fb, forced)
        print(f"teacher-forced means, shared {args.dtype} vs Toto FP32: {rel(got, ref):.2e}")
        if bf16:
            toto_bf16 = toto_means(model, history, forced)
            print(f"teacher-forced means, Toto BF16 vs Toto FP32:   {rel(toto_bf16, ref):.2e}")

    # Sample paths and wall time of complete forecasts.
    x = make_series(args.series, args.context)
    k, h = args.samples, args.horizon
    with autocast():
        draws = {
            "official": official_forecast(model, x, h, k),
            "official, new draws": official_forecast(model, x, h, k),
            "shared": shared_forecast(model, x, h, k, fb),
        }
        levels = torch.tensor([0.1, 0.5, 0.9], device="cuda")
        q = {name: y.float().quantile(levels, dim=-1) for name, y in draws.items()}
        print(f"sample paths {tuple(draws['shared'].shape)}, q10/q50/q90 vs official:")
        for name in ("official, new draws", "shared"):
            print(f"  {name:20s} {rel(q[name], q['official']):.2e}")
        t_official = wall(lambda: official_forecast(model, x, h, k))
        t_shared = wall(lambda: shared_forecast(model, x, h, k, fb))
    print(f"{args.series} series, context {args.context}, horizon {h}, {k} samples")
    print(f"official TotoForecaster.forecast {t_official:8.1f} ms")
    print(f"shared history + FlashBranch     {t_shared:8.1f} ms")
    print(f"speedup {t_official / t_shared:.2f}x")


if __name__ == "__main__":
    main()
