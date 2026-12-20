"""One layout and one operator for full trees and shared-prefix reads.

    prefix queries -> prefix only, causal or bidirectional
    branch queries -> prefix + own branch, causal or bidirectional

FA-4 runs native fused kernels by default. The split path instead combines
disjoint key regions with an exact softmax merge; it also runs on the CPU reference.
"""

import math

import torch
from torch.autograd.function import once_differentiable

from . import _compiled
from .backends import DenseAttention
from .layout import FlashBranchLayout


def _validate(q, k, v, *, shared_prefix=False):
    q_shape = q.shape
    if shared_prefix:
        q_shape = q_shape[:1] + q_shape[2:]
    k_shape = k.shape
    if len(q_shape) != len(k_shape) or v.shape != k_shape or len(q_shape) not in (4, 5):
        raise ValueError("Expected Q/K/V in B,N,H,D or B,R,N,H,D, with matching K/V")
    if q_shape[:-3] != k_shape[:-3] or q_shape[-1] != k_shape[-1]:
        raise ValueError("Q/K batch, branch and head dimensions must match")
    q_heads, kv_heads = q_shape[-2], k_shape[-2]
    if not q_heads or not kv_heads or q_heads % kv_heads:
        raise ValueError("Query heads must be a positive multiple of KV heads")
    if not q_shape[0] or not q_shape[-1]:
        raise ValueError("Batch and head dimensions must be positive")
    if not q.is_floating_point() or not (
        q.dtype == k.dtype == v.dtype and q.device == k.device == v.device
    ):
        raise ValueError("Q/K/V must have matching floating dtype and device")
    if q.stride(-1) != 1 or k.stride(-1) != 1 or v.stride(-1) != 1:
        raise ValueError("The last dimension must be contiguous")


def _validate_shared(q, prefix_k, prefix_v, branch_k, branch_v, branch_causal):
    if q.ndim != 5 or prefix_k.ndim != 4 or prefix_v.shape != prefix_k.shape:
        raise ValueError("Expected Q[B,R,Q,H,D] and prefix K/V[B,T,Hkv,D]")
    if not isinstance(branch_causal, bool):
        raise ValueError("branch_causal must be a boolean")
    if not q.shape[1] or not q.shape[2]:
        raise ValueError("Shared reads require positive branch and query counts")
    if (branch_k is None) != (branch_v is None):
        raise ValueError("Supply both branch_k and branch_v, or neither")
    if branch_k is not None:
        _validate(q, branch_k, branch_v)
        if prefix_k.shape[-2] != branch_k.shape[-2]:
            raise ValueError("Prefix and branch KV heads must match")
    _validate(q, prefix_k, prefix_v, shared_prefix=True)
    branch_length = 0 if branch_k is None else branch_k.shape[2]
    if branch_causal and branch_length and q.shape[2] > branch_length:
        raise ValueError("Causal branch queries require Q<=K")
    return branch_length


class FlashBranch:
    """Shared-prefix attention.

    backend="fa4" runs fused native kernels on SM90 CUDA tensors.
    backend="reference" runs exact split attention on any device.
    execution="split" computes the prefix and branch attention separately and
    merges them by log-sum-exp; it is the default for the reference backend.
    Repeated inference calls with the same shapes and strides reuse the
    recorded native launch.
    """

    def __init__(self, backend="fa4", *, softmax_scale=None, execution=None):
        self._dense = DenseAttention(backend)
        if softmax_scale is not None and (not math.isfinite(softmax_scale) or softmax_scale <= 0):
            raise ValueError("softmax_scale must be finite and positive")
        self.backend = backend
        self.softmax_scale = softmax_scale
        if execution is None:
            execution = "split" if backend == "reference" else "fused"
        if execution not in ("split", "fused"):
            raise ValueError("execution must be 'fused' or 'split'")
        if execution == "fused" and backend != "fa4":
            raise ValueError("Fused execution requires the fa4 backend")
        self.execution = execution
        self._launches = {}  # Inference signature -> bound native launch.

    def _signature(self, layout, tensors, *, shared=False):
        # Both launches bind the scale. Only shared reads bind storage offsets.
        return (
            layout,
            self.softmax_scale,
            *(
                (t.shape, t.stride(), t.dtype, t.device, t.storage_offset() if shared else None)
                for t in tensors
            ),
        )

    def _keep(self, signature, launch):
        if len(self._launches) >= 64:
            self._launches.clear()
        self._launches[signature] = launch

    def _scale(self, q):
        return q.shape[-1] ** -0.5 if self.softmax_scale is None else self.softmax_scale

    def _can_compile(self):
        return self.backend == "fa4"

    def __call__(self, q, k, v, layout):
        """Full packed tree: tensors[B, prefix + branches*length, heads, D]."""
        if not isinstance(layout, FlashBranchLayout):
            raise TypeError("layout must be a FlashBranchLayout")
        compiled = torch.compiler.is_compiling() and self._can_compile()
        signature = None
        inference = (
            not compiled
            and not torch.is_grad_enabled()
            and not (q.requires_grad or k.requires_grad or v.requires_grad)
        )
        if inference and self._launches:
            signature = self._signature(layout, (q, k, v))
            launch = self._launches.get(signature)
            if launch is not None:
                out = launch(q, k, v)
                if out is not None:
                    return out
        _validate(q, k, v)
        if q.ndim != 4 or q.shape[1] != layout.total_length or k.shape[1] != layout.total_length:
            raise ValueError("Full-tree Q/K/V lengths must equal layout.total_length")
        scale = self._scale(q)
        if compiled:
            return _compiled.packed(q, k, v, layout, scale, self.execution)
        if self.execution == "fused":
            from ._tree import fused

            remember = None
            if inference:
                remember = lambda launch: self._keep(
                    signature or self._signature(layout, (q, k, v)), launch
                )
            result = fused(q, k, v, layout, self._dense, scale, remember=remember)
            if result is not None:
                return result
            raise ValueError("No fused tree kernel supports this backend, device and layout")
        if not layout.branches:
            return _Dense.apply(q, k, v, layout.prefix_causal, scale, self._dense)
        if not layout.prefix_length:
            b, _, h, d = q.shape
            branches = b * layout.branches
            n, hk = layout.branch_length, k.shape[2]
            return _Dense.apply(
                q.reshape(branches, n, h, d),
                k.reshape(branches, n, hk, d),
                v.reshape(branches, n, hk, d),
                layout.branch_causal,
                scale,
                self._dense,
            ).reshape_as(q)
        return _Full.apply(q, k, v, layout, scale, self._dense)

    def shared(self, q, prefix_k, prefix_v, branch_k=None, branch_v=None, *, branch_causal=True):
        """Read one physical prefix[B,T,Hkv,D] from branch queries[B,R,Q,Hq,D].

        Branch K/V, if supplied, are [B,R,K,Hkv,D]. Causal queries align to the
        last Q branch positions (Q<=K), so append-only decoding passes only the
        newest queries. Bidirectional queries see the whole supplied branch.
        Omit branch K/V for cross-attention to the prefix alone.
        """
        compiled = (
            torch.compiler.is_compiling() and self._can_compile() and not torch.is_grad_enabled()
        )
        tensors = (q, prefix_k, prefix_v) + (() if branch_k is None else (branch_k, branch_v))
        replay = (
            not compiled
            and self.execution == "fused"
            and not torch.is_grad_enabled()
            and isinstance(branch_causal, bool)
            and (branch_k is None) == (branch_v is None)
            and not any(t.requires_grad for t in tensors)
        )
        if replay:
            signature = self._signature(branch_causal, tensors, shared=True)
            launch = self._launches.get(signature, False)
            if launch:
                return launch(*tensors)
            repeated = launch is None  # Bind a layout once it repeats.
        branch_length = _validate_shared(q, prefix_k, prefix_v, branch_k, branch_v, branch_causal)
        if not branch_length and not prefix_k.shape[1]:
            raise ValueError("At least one visible key is required")
        scale = self._scale(q)
        if compiled:
            return _compiled.shared(
                q, prefix_k, prefix_v, branch_k, branch_v, branch_causal, scale, self.execution
            )
        if self.execution == "fused":
            from ._tree import fused_shared

            if replay and not repeated:
                self._keep(signature, None)
            elif replay and prefix_k.shape[1] and (branch_k is None or branch_length):
                launch = fused_shared(
                    q,
                    prefix_k,
                    prefix_v,
                    branch_k,
                    branch_v,
                    branch_causal,
                    self._dense,
                    scale,
                    bind_forward_launch=True,
                    defer_warmup=True,
                )
                if launch is not None:
                    self._keep(signature, launch)
                    return launch(*tensors)
            result = fused_shared(
                q, prefix_k, prefix_v, branch_k, branch_v, branch_causal, self._dense, scale
            )
            if result is not None:
                return result
            raise ValueError("No fused shared-read kernel supports this backend, device and layout")
        if branch_k is not None:
            return _Shared.apply(
                q, prefix_k, prefix_v, branch_k, branch_v, branch_causal, scale, self._dense
            )
        flat_q = q.flatten(1, 2)
        if torch.is_grad_enabled():
            out = _Dense.apply(flat_q, prefix_k, prefix_v, False, scale, self._dense)
        else:
            out = self._dense.forward(flat_q, prefix_k, prefix_v, False, scale)[0]
        return out.reshape_as(q)


class _Dense(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, causal, scale, backend):
        out, lse = backend.forward(q, k, v, causal, scale)
        ctx.save_for_backward(q, k, v, out, lse)
        ctx.backend, ctx.causal, ctx.scale = backend, causal, scale
        # Dynamo can drop gradients when the returned tensor is also saved for backward.
        return out.view_as(out) if torch.compiler.is_compiling() else out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        q, k, v, out, lse = ctx.saved_tensors
        grads = ctx.backend.backward(q, k, v, out, grad, lse, ctx.causal, ctx.scale)
        return *grads, None, None, None


def _shared_forward(q, pk, pv, bk, bv, causal, scale, backend):
    b, r, n, h, d = q.shape
    hk, length = bk.shape[-2], bk.shape[2]
    flat_q = q.reshape(b, r * n, h, d)
    prefix_lse = branch_global_lse = None
    if pk.shape[1]:
        prefix_out, prefix_lse = backend.forward(flat_q, pk, pv, False, scale)
    if length:
        branch_out, branch_lse = backend.forward(
            q.reshape(b * r, n, h, d),
            bk.reshape(b * r, length, hk, d),
            bv.reshape(b * r, length, hk, d),
            causal,
            scale,
        )
    if not pk.shape[1]:
        out = branch_out
        branch_global_lse = branch_lse
    elif not length:
        out = prefix_out
    elif q.is_cuda and backend.name != "reference":
        from ._merge import merge

        out, prefix_lse, branch_global_lse = merge(prefix_out, prefix_lse, branch_out, branch_lse)
    else:
        branch_out = branch_out.reshape(b, r * n, h, d)
        branch_lse = branch_lse.reshape(b, r, h, n).transpose(1, 2).reshape(b, h, r * n)
        dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
        lse = torch.logaddexp(prefix_lse.to(dtype), branch_lse.to(dtype))
        wp = (prefix_lse - lse).exp().transpose(1, 2)[..., None]
        wb = (branch_lse - lse).exp().transpose(1, 2)[..., None]
        out = (prefix_out.to(dtype) * wp + branch_out.to(dtype) * wb).to(q.dtype)
        prefix_lse = lse
        branch_global_lse = lse.reshape(b, h, r, n).transpose(1, 2).reshape(b * r, h, n)
    out = out.reshape_as(q)
    return out, prefix_lse, branch_global_lse


def _shared_backward(q, pk, pv, bk, bv, out, grad, prefix_lse, branch_lse, causal, scale, backend):
    b, r, n, h, d = q.shape
    length, hk = bk.shape[2], bk.shape[-2]
    dq = None
    if pk.shape[1]:
        delta_q, dpk, dpv = backend.backward(
            q.reshape(b, r * n, h, d),
            pk,
            pv,
            out.reshape(b, r * n, h, d),
            grad.reshape(b, r * n, h, d),
            prefix_lse,
            False,
            scale,
        )
        dq = delta_q.reshape_as(q)
    else:
        dpk, dpv = torch.empty_like(pk), torch.empty_like(pv)
    if length:
        delta_q, dbk, dbv = backend.backward(
            q.reshape(b * r, n, h, d),
            bk.reshape(b * r, length, hk, d),
            bv.reshape(b * r, length, hk, d),
            out.reshape(b * r, n, h, d),
            grad.reshape(b * r, n, h, d),
            branch_lse,
            causal,
            scale,
        )
        dq = delta_q.reshape_as(q) if dq is None else dq.add_(delta_q.reshape_as(q))
        dbk, dbv = dbk.reshape_as(bk), dbv.reshape_as(bv)
    else:
        dbk, dbv = torch.empty_like(bk), torch.empty_like(bv)
    return dq, dpk, dpv, dbk, dbv


class _Shared(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, pk, pv, bk, bv, causal, scale, backend):
        out, pl, bl = _shared_forward(q, pk, pv, bk, bv, causal, scale, backend)
        ctx.save_for_backward(q, pk, pv, bk, bv, out, pl, bl)
        ctx.backend, ctx.causal, ctx.scale = backend, causal, scale
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        q, pk, pv, bk, bv, out, pl, bl = ctx.saved_tensors
        grads = _shared_backward(
            q, pk, pv, bk, bv, out, grad, pl, bl, ctx.causal, ctx.scale, ctx.backend
        )
        return *grads, None, None, None


def _parts(q, k, v, layout):
    p = layout.prefix_length
    shape = (layout.branches, layout.branch_length)
    return (
        q[:, p:].unflatten(1, shape),
        k[:, :p],
        v[:, :p],
        k[:, p:].unflatten(1, shape),
        v[:, p:].unflatten(1, shape),
    )


def _split_forward(q, k, v, layout, scale, backend):
    p = layout.prefix_length
    prefix, lse = backend.forward(q[:, :p], k[:, :p], v[:, :p], layout.prefix_causal, scale)
    branch, pl, bl = _shared_forward(*_parts(q, k, v, layout), layout.branch_causal, scale, backend)
    return prefix, lse, branch, pl, bl


def _split_backward(q, k, v, prefix, lse, branch, pl, bl, grad, layout, scale, backend):
    p = layout.prefix_length
    dpq, dpk, dpv = backend.backward(
        q[:, :p],
        k[:, :p],
        v[:, :p],
        prefix,
        grad[:, :p],
        lse,
        layout.prefix_causal,
        scale,
    )
    branch_grad = grad[:, p:].contiguous().unflatten(1, (layout.branches, layout.branch_length))
    dq, dk, dv, dbk, dbv = _shared_backward(
        *_parts(q, k, v, layout),
        branch,
        branch_grad,
        pl,
        bl,
        layout.branch_causal,
        scale,
        backend,
    )
    # Release K/V partials before allocating the complete Q gradient.
    dpk.add_(dk)
    del dk
    full_dk = torch.cat((dpk, dbk.flatten(1, 2)), dim=1)
    del dpk, dbk
    dpv.add_(dv)
    del dv
    full_dv = torch.cat((dpv, dbv.flatten(1, 2)), dim=1)
    del dpv, dbv
    full_dq = torch.cat((dpq, dq.flatten(1, 2)), dim=1)
    return full_dq, full_dk, full_dv


class _Full(torch.autograd.Function):
    """Assemble packed gradients once, without autograd's slice scatter/adds."""

    @staticmethod
    def forward(ctx, q, k, v, layout, scale, backend):
        prefix, lse, branch, pl, bl = _split_forward(q, k, v, layout, scale, backend)
        ctx.save_for_backward(q, k, v, prefix, lse, branch, pl, bl)
        ctx.layout, ctx.scale, ctx.backend = layout, scale, backend
        return torch.cat((prefix, branch.flatten(1, 2)), dim=1)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        grads = _split_backward(*ctx.saved_tensors, grad, ctx.layout, ctx.scale, ctx.backend)
        return *grads, None, None, None
