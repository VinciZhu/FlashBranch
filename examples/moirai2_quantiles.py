"""Moirai 2.0 quantile paths over one shared history.

Moirai 2.0 is a decoder-only model over 16-step patches with causal attention. Each step
predicts four patches at 9 quantile levels. For a longer horizon, the official
implementation (uni2ts Moirai2Forecast) feeds each quantile back as its own path, reruns the
whole sequence once per path at every step, and pools the 9 x 9 predictions into 9
quantiles again. Its scaler also takes the mean and standard deviation over the context
and every patch generated so far, so the scaled history differs across paths and steps,
and no history state is shareable exactly.

Fixing the scale at the context statistics, as in the first step, makes the history
identical for every quantile path. The shared version computes it once per series, and
each new patch reads the shared history K/V together with its own path's K/V in one
FlashBranch.shared call. With the same fixed scale this is exact: it matches the official
loop up to floating-point error (relative L2 about 3e-7 in FP32, 2e-3 in BF16). Fixing the
scale changes the forecast itself slightly (about 4e-3 at horizon 512).

    python examples/moirai2_quantiles.py --model Salesforce/moirai-2.0-R-small
    python examples/moirai2_quantiles.py --model DIR --dtype float32   # FlashBranch("reference")
"""

import argparse
import contextlib
import time
import types

import torch
import uni2ts.module.attention
from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module

from flash_branch import FlashBranch

PATCH = 16


class SharedHistory:
    """Replaces uni2ts's scaled_dot_product_attention. The first forward runs the official
    attention over context and masked horizon and keeps the context K/V [B, P, H, D] of each
    layer. Later forwards take the new patches of every path, q/k/v [B, R, G, Hg, n, D],
    append their K/V to that path's own K/V and read it together with the shared history."""

    def __init__(self, layers, context_tokens, flash):
        self.layers, self.p, self.flash = layers, context_tokens, flash
        self.calls, self.history, self.k, self.v = 0, {}, {}, {}

    def __call__(self, q, k, v, attn_mask=None, dropout_p=0.0, scale=None):
        i = self.calls % self.layers  # uni2ts runs its layers in order
        self.calls += 1
        dtype = torch.float32 if self.flash.backend == "reference" else torch.bfloat16
        heads = lambda x: x.to(dtype).flatten(-4, -3).transpose(-3, -2)  # [..., L, H, D]
        if i not in self.history:  # prefill: the official attention over the full sequence
            self.history[i] = tuple(heads(x)[:, : self.p].contiguous() for x in (k, v))
            return torch.nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, scale=scale
            )
        groups = q.shape[-4:-2]
        q, k, v = (heads(x) for x in (q, k, v))  # [B, R, n, H, D]
        if i in self.k:
            k, v = torch.cat([self.k[i], k], 2), torch.cat([self.v[i], v], 2)
        self.k[i], self.v[i] = k, v
        out = self.flash.shared(q.contiguous(), *self.history[i], k, v, branch_causal=True)
        return out.transpose(-3, -2).unflatten(-3, groups)


def inputs(f, series):
    ones = torch.ones_like(series, dtype=torch.bool)
    return f._convert(PATCH, series[..., None], ones[..., None], ~ones)


@contextlib.contextmanager
def context_scale(f, series):
    """Fix the scaler at the context statistics [B] of each series for every later call."""
    m = f.module
    target, observed, sid, _, vid, pmask = inputs(f, series)
    loc, scale = (x[:, 0, 0] for x in m.scaler(target, observed * ~pmask[..., None], sid, vid))

    def fixed(target, *_):
        shape, size = (len(loc),) + (1,) * (target.dim() - 1), (*target.shape[:-1], 1)
        return loc.view(shape).expand(size), scale.view(shape).expand(size)

    m.scaler.forward = fixed
    try:
        yield
    finally:
        del m.scaler.forward


@torch.no_grad()
def official(f, series, fixed=False):
    ones = torch.ones_like(series, dtype=torch.bool)
    with context_scale(f, series) if fixed else contextlib.nullcontext():
        return f(series[..., None], ones[..., None], ~ones)


@torch.no_grad()
def shared(f, series, flash):
    """Quantiles [B, Q, horizon]: the official recursion with the context scale, one shared
    history per series and an append-only K/V per quantile path."""
    m, b = f.module, series.shape[0]
    k, nq = m.num_predict_token, m.num_quantiles
    p, n = f.context_token_length(PATCH), f.prediction_token_length(PATCH)
    levels = torch.tensor(m.quantile_levels, device=series.device)
    target, observed, sid, tid, vid, pmask = inputs(f, series)
    cache = SharedHistory(len(m.encoder.layers), p, flash)
    out = torch.empty(b, n, nq, PATCH, device=series.device)
    attention, uni2ts.module.attention.F = (
        uni2ts.module.attention.F,
        types.SimpleNamespace(scaled_dot_product_attention=cache),
    )
    try:
        with context_scale(f, series):
            y = m(target, observed, sid, tid, vid, pmask, training_mode=False)
            y = y[:, p - 1].unflatten(-1, (k, nq, PATCH))  # [B, k, Q, 16]
            out[:, :k] = y[:, : min(k, n)]
            new, done = y.transpose(1, 2), k  # [B, R, k, 16]: path r follows quantile r
            while done < n:
                ids = (
                    x[:, None, p + done - k : p + done].expand(b, nq, k) for x in (sid, tid, vid)
                )
                visible = torch.ones_like(new, dtype=torch.bool)
                y = m(new, visible, *ids, ~visible[..., 0], training_mode=False)
                count = min(k, n - done)
                y = y[:, :, -1].unflatten(-1, (k, nq, PATCH))[:, :, :count]  # [B, R, t, Q, 16]
                pooled = y.permute(0, 2, 1, 3, 4).flatten(2, 3).float()  # [B, t, R*Q, 16]
                q = torch.quantile(pooled, levels, dim=2)  # [Q, B, t, 16]
                out[:, done : done + count] = q.permute(1, 2, 0, 3)
                new, done = q.transpose(0, 1), done + count
    finally:
        uni2ts.module.attention.F = attention
    return out.permute(0, 2, 1, 3).flatten(2)[..., : f.hparams.prediction_length]


def synthetic(rows, length, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    t = torch.arange(length, device="cuda")
    walk = torch.randn(rows, length, device="cuda", generator=g).cumsum(-1) * 0.1
    noise = 0.2 * torch.randn(rows, length, device="cuda", generator=g)
    return walk + torch.sin(2 * torch.pi * t / 24) + noise


def wall_ms(fn, repeats=5):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / repeats * 1e3


def relative(x, reference):
    return float((x.float() - reference.float()).norm() / reference.float().norm())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Salesforce/moirai-2.0-R-small")
    parser.add_argument("--series", type=int, default=8)
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--horizon", type=int, default=512)
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    args = parser.parse_args()

    module = Moirai2Module.from_pretrained(args.model).cuda().eval()
    f = Moirai2Forecast(
        prediction_length=args.horizon,
        context_length=args.context,
        target_dim=1,
        feat_dynamic_real_dim=0,
        past_feat_dynamic_real_dim=0,
        module=module,
    ).cuda()
    x = synthetic(args.series, args.context)
    bf16 = args.dtype == "bfloat16"
    flash = FlashBranch("fa4" if bf16 else "reference")
    with torch.autocast("cuda", torch.bfloat16, enabled=bf16):
        ours = shared(f, x, flash)
        exact, default = official(f, x, fixed=True), official(f, x)
        print(f"{args.series} series, context {args.context}, horizon {args.horizon}, {args.dtype}")
        print(f"shared vs official with the context scale  {relative(ours, exact):.2e}")
        print(f"shared vs official Moirai2Forecast         {relative(ours, default):.2e}")
        if bf16:
            t_official = wall_ms(lambda: official(f, x))
            t_shared = wall_ms(lambda: shared(f, x, flash))
            print(
                f"official {t_official:.1f} ms   shared {t_shared:.1f} ms   "
                f"speedup {t_official / t_shared:.2f}x"
            )


if __name__ == "__main__":
    main()
