"""Traceable FA-4 calls for validated packed trees and shared reads."""

import torch

from ._tree import _fa4_backward_schedule, _patched_fa4
from .backends import DenseAttention
from .layout import FlashBranchLayout


def packed(q, k, v, layout, scale, execution):
    meta = (
        layout.prefix_length,
        layout.branch_length,
        layout.branches,
        layout.prefix_causal,
        layout.branch_causal,
        scale,
        execution,
    )
    tensors = (q.contiguous(), k.contiguous(), v.contiguous())
    if not torch.is_grad_enabled():
        return _packed_inference(*tensors, *meta)
    if (
        not layout.prefix_length
        and layout.branches > 1
        and (
            execution == "split"
            or (q.shape[0] * layout.branches <= 65535 and q.shape[-1] in (64, 128))
        )
    ):
        tensors = tuple(x.view(-1, layout.branch_length, *x.shape[2:]) for x in tensors)
        meta = (*meta[:2], 1, *meta[3:])
    return _train(*tensors, *meta)[0].view_as(q)


@torch.library.custom_op("flash_branch::packed_inference", mutates_args=())
def _packed_inference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    prefix: int,
    length: int,
    branches: int,
    pc: bool,
    bc: bool,
    scale: float,
    execution: str,
) -> torch.Tensor:
    from .attention import FlashBranch

    layout = FlashBranchLayout(prefix, length, branches, pc, bc)
    return FlashBranch("fa4", softmax_scale=scale, execution=execution)(
        q, k, v, layout
    ).contiguous()


def shared(q, pk, pv, bk, bv, causal, scale, execution):
    return _shared_inference(
        q.contiguous(),
        pk.contiguous(),
        pv.contiguous(),
        None if bk is None else bk.contiguous(),
        None if bv is None else bv.contiguous(),
        causal,
        scale,
        execution,
    )


@torch.library.custom_op("flash_branch::shared_inference", mutates_args=())
def _shared_inference(
    q: torch.Tensor,
    pk: torch.Tensor,
    pv: torch.Tensor,
    bk: torch.Tensor | None,
    bv: torch.Tensor | None,
    causal: bool,
    scale: float,
    execution: str,
) -> torch.Tensor:
    from .attention import FlashBranch

    fan = FlashBranch("fa4", softmax_scale=scale, execution=execution)
    return fan.shared(q, pk, pv, bk, bv, branch_causal=causal).contiguous()


@_shared_inference.register_fake
@_packed_inference.register_fake
def _fake_inference(q, *args):
    return torch.empty_like(q, memory_format=torch.contiguous_format)


def _backend(execution):
    backend = DenseAttention("fa4")
    if execution == "fused" and _patched_fa4(backend) is None:
        raise ValueError("Compiled training requires FlashBranch's FA-4 patch")
    return backend


def _native(layout):
    return (layout.prefix_length, layout.branch_length, layout.prefix_causal, layout.branch_causal)


@torch.library.custom_op("flash_branch::packed_train", mutates_args=())
def _train(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    p: int,
    n: int,
    r: int,
    pc: bool,
    bc: bool,
    scale: float,
    execution: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    layout = FlashBranchLayout(p, n, r, pc, bc)
    backend = _backend(execution)
    if execution == "split":
        from .attention import _split_forward

        if not (p and r):
            out, lse = backend.forward(q, k, v, pc if p else bc, scale)
            return out, lse, lse.new_empty(0), lse.new_empty(0)
        prefix, lse, branch, pl, bl = _split_forward(q, k, v, layout, scale, backend)
        return torch.cat((prefix, branch.flatten(1, 2)), 1), lse, pl, bl
    out, lse = backend.module._flash_attn_fwd(
        q,
        k,
        v,
        softmax_scale=scale,
        causal=False,
        return_lse=True,
        num_splits=1,
        flash_branch_layout=_native(layout),
    )[:2]
    return out, lse, lse.new_empty(0), lse.new_empty(0)


@_train.register_fake
def _fake_train(q, k, v, p, n, r, pc, bc, scale, execution):
    b, t, h, _ = q.shape
    stats = lambda *shape: q.new_empty(shape, dtype=torch.float32)
    if execution == "split" and p and r:
        return torch.empty_like(q), stats(b, h, p), stats(b, h, r * n), stats(b * r, h, n)
    return torch.empty_like(q), stats(b, h, t), stats(0), stats(0)


@torch.library.custom_op("flash_branch::packed_backward", mutates_args=())
def _backward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    pl: torch.Tensor,
    bl: torch.Tensor,
    grad: torch.Tensor,
    p: int,
    n: int,
    r: int,
    pc: bool,
    bc: bool,
    scale: float,
    execution: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    layout = FlashBranchLayout(p, n, r, pc, bc)
    backend = _backend(execution)
    if execution == "split":
        from .attention import _split_backward

        backend.load()
        if not (p and r):
            return backend.backward(q, k, v, out, grad, lse, pc if p else bc, scale)
        branch = out[:, p:].unflatten(1, (r, n))
        return _split_backward(
            q, k, v, out[:, :p], lse, branch, pl, bl, grad, layout, scale, backend
        )
    options = _fa4_backward_schedule(q, k, v, layout) if p and r else None
    return backend.module._flash_attn_bwd(
        q,
        k,
        v,
        out=out,
        dout=grad.contiguous(),
        lse=lse,
        dq=None,
        dk=None,
        dv=None,
        softmax_scale=scale,
        causal=False,
        flash_branch_layout=_native(layout),
        **(options or {}),
    )


@_backward.register_fake
def _fake_backward(q, k, v, *args):
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)


def _save(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:3], *output)
    ctx.meta = inputs[3:]
    ctx.mark_non_differentiable(*output[1:])
    ctx.set_materialize_grads(False)


def _grad(ctx, grad, *unused):
    return (*_backward(*ctx.saved_tensors, grad, *ctx.meta), *((None,) * len(ctx.meta)))


_train.register_autograd(_grad, setup_context=_save)
