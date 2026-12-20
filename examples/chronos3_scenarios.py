"""Chronos-3 under K future-covariate scenarios, sharing the history with a recent window.

Branches: K scenarios of a known future covariate for one target history. The official
implementation (Chronos3Model.forward) copies the history into every scenario, one group per
scenario.

Chronos-3 encodes [text tokens | context patches | REG | future patches] with bidirectional
time attention, and group attention across the series of a task at every position. Group
attention turns its queries and keys by a series phase that each layer pools from the states
of the context patches. The history attends to the future covariate tokens, so no history
state is shareable as is.

Recent window (dual:W): the whole history is computed once without reading the future, as
under prefix isolation. Each scenario recomputes its own copy of the last W history tokens at
their positions. The copies and the future tokens read the earlier shared history, each other
and the future, all in one FlashBranch.shared call per layer. A scenario's series phase pools
the shared patches before the window and its own window patches. The default W=64 tokens
(63 patches and REG) is the paper's setting. The history must be unpadded.

Sharing is exact for the dual:W mask: the output matches a dense reference under the same
mask, in which every scenario reads its own copy of the shared keys and values (relative L2
about 1e-6 with --dtype float32 and FlashBranch("reference"), about 1e-2 in BF16 with FA-4).
The mask itself approximates full attention, so the script also reports the difference from
the official forecast and the cross-scenario response kept: the slope of the shared forecast's
deviations from its scenario mean on those of the official forecast (1 keeps all of it).

    python examples/chronos3_scenarios.py --model PATH/chronos-3-small [--branches 64] [--window 64]
"""

import argparse
import math
import time

import torch
import torch.nn.functional as F
from chronos.chronos3 import Chronos3Model
from chronos.chronos3.kernels import qk_finish
from chronos.chronos3.layers import LocScale, query_logn

from flash_branch import FlashBranch


def project(attn, x, position, logn):
    """Time attention's queries, keys and values [..., n, heads, d_kv] for x [..., n, d],
    as Chronos-3's MHA computes them on the GPU: QK-norm, the length factor of the queries and
    the rotary embedding in one fused kernel."""
    mha = attn.self_attention
    y = attn.layer_norm(x)
    q, k, v = (p(y).unflatten(-1, (mha.n_heads, mha.kv_proj_dim)) for p in (mha.q, mha.k, mha.v))
    cos, sin = (a.unsqueeze(-2) for a in mha.rope(v, position))
    factor = (logn * mha.logn_gain.float()).expand(q.shape[:-1])
    q = qk_finish(q, mha.q_norm.weight, mha.q_norm.variance_epsilon, factor, cos, sin)
    return q, qk_finish(k, mha.k_norm.weight, mha.k_norm.variance_epsilon, None, cos, sin), v


def attend(fb, q, prefix_k, prefix_v, branch_k=None, branch_v=None):
    """Queries [B, R, n, H, D] read the shared keys and values [B, T, H, D] and their own
    branch's [B, R, m, H, D], bidirectionally. fb None is the dense reference, in which every
    branch reads its own copy of the shared keys and values."""
    if fb is not None:  # FA-4 takes contiguous queries and shared keys and values
        q, prefix_k, prefix_v = (t.contiguous() for t in (q, prefix_k, prefix_v))
        return fb.shared(q, prefix_k, prefix_v, branch_k, branch_v, branch_causal=False)
    b, r = q.shape[:2]
    k, v = (t[:, None].expand(b, r, *t.shape[1:]) for t in (prefix_k, prefix_v))
    if branch_k is not None:
        k, v = torch.cat([k, branch_k], 2), torch.cat([v, branch_v], 2)
    q, k, v = (t.flatten(0, 1).transpose(1, 2) for t in (q, k, v))
    out = F.scaled_dot_product_attention(q, k, v, scale=1.0)
    return out.transpose(1, 2).unflatten(0, (b, r))


def pooled(phase, x, start, n):
    """SeriesPhase's sums [..., heads, d_kv] over the states x [..., m, d] of context patches
    start, ..., start + m - 1 of n (all observed), before they are averaged."""
    x = x.float()
    u = (x @ phase.signal.float().T) * torch.rsqrt(x.pow(2).mean(-1, True) + phase.variance_epsilon)
    clock = torch.arange(start - n, start - n + x.shape[-2], device=x.device)
    clock = clock[:, None] * phase.speeds.float()
    return u.transpose(-1, -2) @ torch.cat((clock.cos(), clock.sin()), -1)


def angles(phase, sums, n):
    """SeriesPhase's cos and sin [..., heads, d_kv] from the sums over n patches."""
    m = phase.speeds.shape[0]
    re, im = 1 + sums[..., :m] / n, -sums[..., m:] / n
    r2 = re * re + im * im
    inv = torch.rsqrt(r2.clamp_min(torch.finfo(r2.dtype).tiny))
    cos, sin = torch.where(r2 > 0, re * inv, 1.0), im * inv
    cos, sin = torch.where(phase.turned, cos, 1.0), torch.where(phase.turned, sin, 0.0)
    return torch.cat((cos, cos), -1), torch.cat((sin, sin), -1)


def forecast(model, fb, context, cov, k, w, n_out):
    """Quantiles [K*D, Q, n_out*16] of the D series of context [D, C] (one group) under K
    scenarios of future covariates cov [K*D, H] (rows scenario-major, NaN where unknown),
    with the dual:W mask."""
    d = context.shape[0]
    ids = torch.zeros(d, dtype=torch.long, device=context.device)
    e = model._embed(context, group_ids=ids, num_output_patches=n_out)
    x, keep, position, text = model._prepend_text_tokens(e, context, None, ids, None)
    time_logn, group_logn = query_logn(
        ids, keep, n_out, model.config.logn_ref_time, model.config.logn_ref_group
    )
    p = x.shape[1] - n_out  # history tokens: text, context patches, REG
    cut, position, time_logn = p - w, position[0], time_logn[0, 0]
    x = x[:, :p]
    loc = LocScale(*(t.repeat(k, 1) for t in e.loc_scale[:2]))
    future = model._prepare_patched_future(cov, None, loc, n_out, k * d)[0]
    future = model.input_patch_embedding(future).unflatten(0, (k, d)).transpose(0, 1)
    # Each scenario's tokens [D, K, W + F, d]: its copy of the window, then its future.
    y = torch.cat([x[:, None, cut:].expand(-1, k, -1, -1), future], 2)

    # Group attention: the D series of one scenario form a group (rows series-major).
    low = torch.finfo(x.dtype).min
    scenario = torch.arange(d * k, device=x.device) % k
    mask_x = x.new_zeros(1, 1, d, d)
    mask_y = torch.where(scenario[:, None] == scenario, 0.0, low).to(x.dtype)[None, None]
    logn_x, logn_y = group_logn[:, :p], group_logn[:, cut:].repeat_interleave(k, 0)
    observed = e.patched_context_mask
    nc = observed.shape[1]  # context patches

    blocks = model.encoder.block
    for i, block in enumerate(blocks):
        time_attn, group_attn, feed_forward = block.layer
        last = i == len(blocks) - 1
        qx, kx, vx = project(time_attn, x, position[:p], time_logn)
        qy, ky, vy = project(time_attn, y, position[cut:], time_logn)
        if last:  # only the future queries are needed
            qy = qy[:, :, w:]
        out = attend(fb, qy, kx[:, :cut], vx[:, :cut], ky, vy)
        source_x, source_y = x, y  # the last block pools the series phase from its input
        y = (y[:, :, w:] if last else y) + time_attn.self_attention.o(out.flatten(-2))
        if not last:
            out = attend(fb, qx[:, None], kx, vx)[:, 0]  # the shared history reads only itself
            x = x + time_attn.self_attention.o(out.flatten(-2))
            source_x, source_y = x, y
            phase = group_attn.series_rope(x, observed, text)
            x = feed_forward(group_attn(x, mask_x, logn_x, phase, text))
        # A scenario's series phase pools the shared patches before the window (computed once)
        # and its own window patches (the window's last token is REG, not a patch).
        rope = group_attn.series_rope
        sums = pooled(rope, source_x[:, text:cut], 0, nc)[:, None]
        sums = sums + pooled(rope, source_y[:, :, : w - 1], cut - text, nc)
        phase = angles(rope, sums.flatten(0, 1), nc)
        z = y.flatten(0, 1)
        z = group_attn(z, mask_y, logn_y[:, -z.shape[1] :], phase)
        y = feed_forward(z).unflatten(0, (d, k))
    states = model.encoder.final_layer_norm(y).transpose(0, 1).flatten(0, 1)
    q = model._normalized_quantiles(states)
    return model.instance_norm.inverse(q.flatten(1), loc).view_as(q).cummax(1).values


def scenarios(context, horizon, k, seed=0):
    """A target that responds to one known covariate, and K future paths of the covariate:
    history [2, C] and covariates [K*2, H] (target rows NaN)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    walk = lambda *shape: torch.randn(*shape, device="cuda", generator=g).cumsum(-1) * 0.1
    covariate = walk(context)
    t = torch.arange(context, device="cuda")
    noise = torch.randn(context, device="cuda", generator=g)
    target = torch.sin(2 * math.pi * t / 24) + 2 * covariate + 0.1 * noise
    cov = torch.full((k, 2, horizon), float("nan"), device="cuda")
    cov[:, 1] = covariate[-1] + walk(k, horizon) * 4
    return torch.stack([target, covariate]), cov.flatten(0, 1)


def timed(fn, repeats=5):
    fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / repeats * 1e3


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--branches", type=int, default=64)
    p.add_argument("--context", type=int, default=8192)
    p.add_argument("--horizon", type=int, default=64)
    p.add_argument("--window", type=int, default=64)
    p.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    args = p.parse_args()

    bf16 = args.dtype == "bfloat16"
    model = Chronos3Model.from_pretrained(args.model, dtype=getattr(torch, args.dtype)).cuda()
    fb = FlashBranch("fa4" if bf16 else "reference", softmax_scale=1.0)
    k, h = args.branches, args.horizon
    n_out = -(-h // model.chronos_config.output_patch_size)
    history, cov = scenarios(args.context, h, k)
    ids = torch.arange(k, device="cuda").repeat_interleave(2)  # one group per scenario

    def official():
        return model(
            history.repeat(k, 1), group_ids=ids, future_covariates=cov, num_output_patches=n_out
        ).quantile_preds

    target = lambda q: q.view(k, 2, *q.shape[1:])[:, 0, :, :h].float()  # [K, Q, H]
    shared = lambda: forecast(model, fb, history, cov, k, args.window, n_out)
    ref = target(forecast(model, None, history, cov, k, args.window, n_out))
    full, out = target(official()), target(shared())
    rel = lambda a, b: ((a - b).norm() / b.norm()).item()
    # Cross-scenario response: the forecast minus its mean over scenarios.
    r_full, r_out = full - full.mean(0), out - out.mean(0)
    kept = ((r_out * r_full).sum() / (r_full * r_full).sum()).item()
    print(f"K={k} scenarios, history {args.context}, horizon {h}, dual:{args.window}, {args.dtype}")
    print(f"relative L2 vs dense dual:{args.window} reference: {rel(out, ref):.2e}")
    print(
        f"relative L2 vs official full attention: {rel(out, full):.2e}   "
        f"cross-scenario response kept: {kept:.3f}"
    )
    t_official, t_shared = timed(official), timed(shared)
    print(
        f"official {t_official:.1f} ms   shared {t_shared:.1f} ms   "
        f"speedup {t_official / t_shared:.1f}x"
    )


if __name__ == "__main__":
    main()
