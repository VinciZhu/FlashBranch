"""TimesFM 3.0 under K future-covariate scenarios, sharing the history by partition.

Branches: K scenarios of the future covariates for one target history.

Why the history is shareable: TimesFM 3.0 attends causally along time, and every 32-step
input patch also carries the next 64 values of each covariate. A scenario's covariate path
therefore enters only the last two history patches. All earlier patches, and their K/V in
every layer, are the same in every scenario. We compute those patches once. Each scenario's
last two history patches and its horizon read the shared history K/V through
FlashBranch.shared. TimesFM's own decode (detrending, RevIN, CPM refinement, stitching) is
unchanged, since only the model's forward is replaced.

Sharing is exact: with --dtype float32 and FlashBranch("reference") the forecasts match the
official decode up to float rounding (relative L2 6e-7). BF16 runs fused FA-4 and is
compared with the official decode in BF16 autocast (relative L2 about 3e-3).

    python examples/timesfm3_scenarios.py --model PATH/timesfm-3.0 [--branches 64] [--context 8192]
"""

import argparse
import math
import time

import torch
import torch.nn.functional as F
from timesfm3.torch import TimesFM3Forecaster, cpm_revin_refine, util

from flash_branch import FlashBranch


def project(attn, x, position):
    """TimesFM's query, key and value [B, n, H, D] before the attention product."""
    b, n, _ = x.shape
    q, k, v = (
        p(x).view(b, n, attn.num_heads, attn.head_dim)
        for p in (attn.query_proj, attn.key_proj, attn.value_proj)
    )
    q = attn.rotary_position_embedding(q, position)
    k = attn.rotary_position_embedding(k, position)
    return attn.per_dim_scale(attn.query_ln(q)), attn.key_ln(k), v


def widen(x, width):
    """Zero-pad the head size to one FA-4 takes. Zero columns change no score or output."""
    return F.pad(x, (0, width - x.shape[-1]))


def mix(layer, x):
    """Variate attention and feed-forward block on x [V, B, n, d]."""
    v, b, n, d = x.shape
    z = layer.pre_var_attn_ln(x).permute(1, 2, 0, 3).reshape(b * n, v, d)
    z = layer.var_attn(z)[0].view(b, n, v, d).permute(2, 0, 1, 3)
    x = layer.post_var_attn_ln(z) + x
    return layer.post_ff_ln(layer.ff1(layer.activation(layer.ff0(layer.pre_ff_ln(x))))) + x


def transformer(model, fb, history, rest):
    """The transformer stack on history [V, 1, P, d], shared by all scenarios, and rest
    [V, K, S, d], each scenario's last history patches and horizon."""
    v, k, s, _ = rest.shape
    p = history.shape[2]
    position = torch.arange(p + s, device=rest.device)[None]
    dtype = torch.bfloat16 if torch.is_autocast_enabled("cuda") else torch.float32
    for layer in model.transformer_stack.layers:
        attn, d = layer.seq_attn, layer.seq_attn.head_dim
        width = 128 if dtype == torch.bfloat16 else d
        scale = 1.0 if attn.rescale_logits else math.sqrt(d)
        qh, kh, vh = (
            x.to(dtype)
            for x in project(attn, layer.pre_seq_attn_ln(history[:, 0]), position[:, :p])
        )
        qr, kr, vr = (
            x.to(dtype)
            for x in project(attn, layer.pre_seq_attn_ln(rest).flatten(0, 1), position[:, p:])
        )
        # Shared history: ordinary causal attention, once for all scenarios.
        out = F.scaled_dot_product_attention(
            *(x.transpose(1, 2) for x in (qh, kh, vh)), is_causal=True, scale=scale
        )
        out = attn.out_proj(out.transpose(1, 2).flatten(2))
        history = layer.post_seq_attn_ln(out)[:, None] + history
        # Scenario patches: read the shared history K/V and their own K/V causally.
        q, bk, bv = (widen(x, width).unflatten(0, (v, k)) for x in (qr, kr, vr))
        fb.softmax_scale = scale
        out = fb.shared(q, widen(kh, width), widen(vh, width), bk, bv, branch_causal=True)
        rest = layer.post_seq_attn_ln(attn.out_proj(out[..., :d].flatten(3))) + rest
        history, rest = mix(layer, history), mix(layer, rest)
    return history, rest


def shared_forward(model, fb, cut, inputs, patch_cpm_mask, **_):
    """TimesFM3Torch.forward for K scenarios with one history: the first `cut` patches are
    computed once, from the first scenario. (TimesFM 3.0 uses unfrozen running statistics,
    so freeze_after is None.)"""
    values = torch.clamp(torch.nan_to_num(inputs["values"]), -model.value_clip, model.value_clip)
    masks, target = inputs["masks"].bool(), inputs["patch_is_target"]
    k, v, n, _ = values.shape
    running_n, mean, std = util.get_running_stats(values, masks)
    masks = masks | (patch_cpm_mask[:, None, :, None] & target[..., None])
    own = torch.where(masks, 0.0, util.revin(values, mean, std))
    future, wrap = util.get_output_patch_via_roll(values, model.rolls)
    future_masks = util.get_output_patch_via_roll(masks, model.rolls)[0] | target[..., None] | wrap
    future = torch.where(future_masks, 0.0, util.revin(future, mean, std))
    embedded = torch.cat([own, future, masks.float(), future_masks.float()], -1)
    block = model.pre_transformer_resblock
    history = block(embedded[:1, :, :cut]).transpose(0, 1)
    rest = block(embedded[:, :, cut:]).transpose(0, 1).contiguous()
    history, rest = transformer(model, fb, history, rest)
    head = model.output_head
    raw = torch.cat([head(history).expand(-1, k, -1, -1), head(rest)], 2).transpose(0, 1)
    mu, sigma = cpm_revin_refine.cpm_iterative_revin_refine(
        raw,
        revin_n=running_n,
        revin_mu=mean,
        revin_sigma=std,
        patch_cpm_mask=patch_cpm_mask,
        median_q_idx=model.num_quantiles // 2,
        rolls=model.rolls,
        patch_len=model.input_patch_len,
        num_quantiles=model.num_quantiles,
        value_clip=model.value_clip,
    )
    horizon = patch_cpm_mask[:, None]
    mean, std = torch.where(horizon, mu, mean), torch.where(horizon, sigma, std)
    logits = torch.clamp(
        util.revin(raw, mean, std, reverse=True), -model.value_clip, model.value_clip
    )
    return {"logits": logits.view(k, v, n, model.output_patch_len, model.num_quantiles)}


def scenarios(context, horizon, covariates, k, seed=0):
    """One target history and K future paths of its covariates (target [K, 1, T])."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    walk = lambda *shape: torch.randn(*shape, device="cuda", generator=g).cumsum(-1) * 0.1
    paths = walk(1, covariates, context + horizon).repeat(k, 1, 1)
    paths[..., context:] += walk(k, covariates, horizon)
    t = torch.arange(context, device="cuda")
    target = torch.sin(2 * math.pi * t / 24) + paths[:1, :, :context].sum(1, True)
    target = target + 0.2 * torch.randn(target.shape, device="cuda", generator=g)
    return target.expand(k, 1, context).contiguous(), paths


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
    p.add_argument("--covariates", type=int, default=2)
    p.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    args = p.parse_args()

    model = TimesFM3Forecaster.from_pretrained(args.model, device="cuda").model
    target, paths = scenarios(args.context, args.horizon, args.covariates, args.branches)
    official = lambda: model.decode(target, args.horizon, past_future_covariates=paths)

    bf16 = args.dtype == "bfloat16"
    fb = FlashBranch("fa4" if bf16 else "reference")
    # Each scenario recomputes the history patches its covariate path reaches (model.rolls).
    cut = args.context // model.input_patch_len - model.rolls

    def shared():
        model.forward = lambda inputs, **kw: shared_forward(model, fb, cut, inputs, **kw)
        try:
            return official()
        finally:
            del model.forward

    with torch.autocast("cuda", torch.bfloat16, enabled=bf16):
        ref, out = official().float(), shared().float()
        print(
            f"K={args.branches} scenarios, history {args.context}, horizon {args.horizon}, "
            f"{args.covariates} covariates, {args.dtype}, forecasts {tuple(out.shape)}"
        )
        print(f"relative L2 vs official decode: {((out - ref).norm() / ref.norm()).item():.2e}")
        t_official, t_shared = timed(official), timed(shared)
    print(
        f"official {t_official:.1f} ms   shared {t_shared:.1f} ms   "
        f"speedup {t_official / t_shared:.1f}x"
    )


if __name__ == "__main__":
    main()
