"""Timestral (timestral a534bdb): future-covariate scenarios with a shared history.

Branches: K scenarios of a known covariate's future (here a temperature-like series) for one
target. In the official implementation the covariate's history tokens attend to its horizon
tokens and the covariate is normalized over the whole window, so every scenario changes the
whole history and nothing can be shared.

Decoupling with a recent window (dual:W): the history is computed once under prefix isolation,
with covariate statistics of the context alone. Each scenario recomputes only the last W history
patches, which read the shared history before them, themselves and the scenario's horizon. The
forecast queries read the shared history and the scenario's window. All scenario reads are
FlashBranch shared reads.

Sharing is approximate against the official model and exact against the same visibility
computed densely with the official masks (the masked reference). With `--dtype float32` and the
reference backend the shared forecast matches the masked reference to a relative L2 of about
2e-6. In BF16 the difference is about 1e-2, the size of the BF16 rounding of the official model.

    python examples/timestral_scenarios.py --model /path/to/timestral-209m [--dtype float32]
"""

import argparse
import time
from unittest.mock import patch

import timestral.model as tm
import torch
from timestral.layers import _apply_rotary, _sdpa
from timestral.loading import load_model
from timestral.scaler import apply_affine_asinh_masked, denormalize_quantiles, instance_norm_stats

from flash_branch import FlashBranch


def official_inputs(target, cov, futures, patch_size):
    """K copies of [target | covariate] rows over the window, as TimestralForecaster packs them."""
    k, hs = futures.shape
    t = target.numel()
    rows = torch.stack([torch.cat([target, target.new_zeros(hs)]).expand(k, -1),
                        torch.cat([cov.expand(k, -1), futures], 1)], 1).flatten(0, 1)  # fmt: skip
    observed = torch.ones_like(rows, dtype=torch.bool)
    observed[0::2, t:] = False  # the target's future is unknown
    ids = torch.arange(k, device=rows.device).repeat_interleave(2)
    roles = torch.tensor([tm.ROLE_TARGET, tm.ROLE_KNOWN_COV], device=rows.device).repeat(k)
    return rows, observed, ids, hs // patch_size, roles


def official(model, target, cov, futures):
    """Target quantiles [K, Hs, Q] of the official implementation (full attention)."""
    out = model._predict_window(*official_inputs(target, cov, futures, model.config.patch_size))
    return out.view(futures.shape[0], 2, *out.shape[1:])[:, 0]


def masked_reference(model, target, cov, futures, window):
    """dual:window computed densely: the official forward with context-only covariate
    statistics and its masks edited to append a copy of the last `window` history patches."""
    t = target.numel()
    end = t // model.config.patch_size
    cut = end - window
    run = model._run_two_stream

    def edited(enc, dec, time_mask, variate_mask, positions):
        slots = torch.arange(time_mask.shape[-1], device=enc.device)
        order = torch.cat([slots[:end], slots[cut:]])  # copies keep their original positions
        mask = time_mask[:, :, order][:, :, :, order]
        mask[..., :end, end:] = False  # the shared history reads only the history
        mask[..., end:, cut:end] = False  # scenario tokens read the copies instead
        enc = torch.cat([enc[:, :end], enc[:, cut:]], 1)
        return run(enc, dec, mask, variate_mask[order], positions[:, order])

    stats = lambda v, m, minimum_scale: instance_norm_stats(v[:, :t], m[:, :t], minimum_scale)
    with (
        patch.object(tm, "instance_norm_stats", stats),
        patch.object(model, "_run_two_stream", edited),
    ):
        return official(model, target, cov, futures)


def shared(model, target, cov, futures, window, fan):
    """dual:window target quantiles [K, Hs, Q] with the history computed once."""
    c, rep, tf = model.config, model.representation, model.transformer
    k, hs = futures.shape
    ll, h, w = target.numel() // c.patch_size, hs // c.patch_size, window
    cut, wh = ll - w, w + h  # each scenario row holds [window copy | horizon | forecast queries]

    # Target: the official causal patch statistics. Covariate: statistics of its context alone.
    context = torch.stack([target, cov])
    seen = torch.ones_like(context, dtype=torch.bool)
    scaled, loc, scale = model.scale(context, seen)
    loc_c, scale_c, _ = instance_norm_stats(cov[None], seen[:1], c.minimum_scale)
    norm_cov = lambda v: apply_affine_asinh_masked(v, loc_c, scale_c, v == v, c.use_asinh)
    x = rep(torch.cat([scaled[:1], norm_cov(cov[None])]), seen)  # shared history [2, ll, dm]
    dm = x.shape[-1]
    horizon = torch.stack([rep(torch.zeros_like(futures), futures != futures), rep(norm_cov(futures), futures == futures)])  # fmt: skip
    queries = rep.forecast_query.to(x.dtype).expand(2, k, h, dm)
    y = torch.cat([x[:, None, cut:].expand(2, k, w, dm), horizon, queries], 2).reshape(2, -1, dm)

    rope_x = tf.rope(x, torch.arange(ll, device=x.device)[None])
    pos = torch.cat([torch.arange(cut, ll + h), torch.arange(ll, ll + h)]).to(x.device)
    rope_y = tf.rope(x, pos.repeat(k)[None])
    vmask = torch.tensor(
        [[True, True], [False, True]], device=x.device
    )  # covariates read no target

    def project(attn, o, u):
        o = o.reshape(*u.shape[:-1], -1)
        return attn.wO(o * attn._gate(u).sigmoid())

    def time_attention(attn, u, uy):
        q, kk, v = attn._qkv(u)
        q, kk = _apply_rotary(q, kk, *rope_x)
        # Prefix isolation on the history: the target causal, the covariate bidirectional.
        o = torch.cat([_sdpa(q[:1], kk[:1], v[:1], None, True), _sdpa(q[1:], kk[1:], v[1:], None)])
        pk, pv = kk[:, :cut].contiguous(), v[:, :cut].contiguous()  # history before the window
        qy, ky, vy = attn._qkv(uy)
        qy, ky = _apply_rotary(qy, ky, *rope_y)
        qy, ky, vy = (a.view(2, k, -1, *a.shape[2:]) for a in (qy, ky, vy))
        skip_horizon = lambda a, r: torch.cat([a[r : r + 1, :, :w], a[r : r + 1, :, wh:]], 2)
        part = lambda a, r, s: a[r : r + 1, :, s].contiguous()
        # Target window and queries: causal (its horizon tokens are read by nothing).
        tgt = fan.shared(
            skip_horizon(qy, 0), pk[:1], pv[:1], skip_horizon(ky, 0), skip_horizon(vy, 0)
        )
        # Covariate window and horizon: bidirectional. Its queries: causal over window and queries.
        enc = slice(0, wh)
        cov_enc = fan.shared(part(qy, 1, enc), pk[1:], pv[1:], part(ky, 1, enc), part(vy, 1, enc), branch_causal=False)  # fmt: skip
        cov_q = fan.shared(part(qy, 1, slice(wh, None)), pk[1:], pv[1:], skip_horizon(ky, 1), skip_horizon(vy, 1))  # fmt: skip
        oy = torch.zeros_like(qy)
        oy[0, :, :w], oy[0, :, wh:] = tgt[0, :, :w], tgt[0, :, w:]
        oy[1, :, :wh], oy[1, :, wh:] = cov_enc[0], cov_q[0]
        return project(attn, o, u), project(attn, oy, uy)

    for layer in tf.layers:
        for norm, attn in zip(layer.attn_norms, layer.attns):
            u, uy = norm(x), norm(y)
            if attn.is_time:
                dx, dy = time_attention(attn, u, uy)
            else:
                dx, dy = attn(u, vmask, None, None), attn(uy, vmask, None, None)
            x, y = x + dx, y + dy
        x, y = x + layer.mlp(layer.mlp_norm(x)), y + layer.mlp(layer.mlp_norm(y))
    preds = model.head(tf.out_norm(y.view(2, k, -1, dm)[0, :, wh:]))
    anchor = lambda a: a[0, (ll - 1) * c.patch_size].view(1, 1, 1)
    return denormalize_quantiles(preds, anchor(loc), anchor(scale), c.use_asinh)


def series(context, horizon, scenarios):
    """Hourly temperature-like covariate and a load-like target, with shifted future scenarios."""
    g = torch.Generator().manual_seed(0)
    hour = torch.arange(context + horizon, dtype=torch.float32)
    wave = lambda period: torch.sin(2 * torch.pi * hour / period)
    temp = 15 + 7 * wave(24) + 4 * wave(24 * 21) + 0.5 * torch.randn(hour.shape, generator=g)
    load = 50 + 0.6 * (temp - 15) ** 2 + 5 * wave(168) + torch.randn(hour.shape, generator=g)
    futures = temp[context:] + torch.linspace(-8, 8, scenarios)[:, None]
    return load[:context].cuda(), temp[:context].cuda(), futures.cuda()


def wall_ms(fn, repeats=5):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / repeats * 1e3


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--model", required=True, help="timestral-209m checkpoint directory")
    p.add_argument("--branches", type=int, default=64, help="covariate scenarios")
    p.add_argument("--context", type=int, default=4096)
    p.add_argument("--horizon", type=int, default=64)
    p.add_argument("--window", type=int, default=16, help="recent window W in patches")
    p.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    args = p.parse_args()

    dtype = getattr(torch, args.dtype)
    model = load_model(args.model, device="cuda", dtype=dtype)
    fan = FlashBranch("fa4" if dtype == torch.bfloat16 else "reference")
    target, cov, futures = series(args.context, args.horizon, args.branches)

    full = lambda: official(model, target, cov, futures)
    ours = lambda: shared(model, target, cov, futures, args.window, fan)
    out, ref, base = ours(), masked_reference(model, target, cov, futures, args.window), full()
    rel = lambda a, b: ((a - b).norm() / b.norm()).item()
    # Response kept: the official cross-scenario change of the median, projected on ours.
    delta = lambda q: q[..., q.shape[-1] // 2] - q[..., q.shape[-1] // 2].mean(0)
    kept = ((delta(out) * delta(base)).sum() / delta(base).square().sum()).item()

    print(
        f"{args.branches} scenarios, context {args.context}, horizon {args.horizon}, W={args.window}, {args.dtype}"
    )
    print(f"shared vs masked reference: relative L2 {rel(out, ref):.2e}")
    print(f"shared vs official:         relative L2 {rel(out, base):.2e}, scenario response kept {kept:.1%}")  # fmt: skip
    t_full, t_ours = wall_ms(full), wall_ms(ours)
    print(f"official {t_full:.1f} ms, shared {t_ours:.1f} ms, speedup {t_full / t_ours:.2f}x")


if __name__ == "__main__":
    main()
