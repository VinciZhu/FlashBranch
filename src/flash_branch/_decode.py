"""Differentiable D64 decoding reads: one query per branch over a shared prefix.

The forward is one native FA-4 call with the decoding tile. Backward splits the keys:
FA-4's dense backward covers the shared prefix with the global output and LSE, and the
fork's decoding backward covers each branch's few private keys, packing many branches
per CTA and adding their share of dQ in place. The native separate-region backward
would instead run one 128-key tile per branch.
"""

import torch
from torch.autograd.function import once_differentiable


class DecodeRead(torch.autograd.Function):
    """q[B,R,1,H,D] over prefix K/V[B,P,H,D] and private K/V[B,R,L,H,D], MHA, contiguous.

    A query at the last branch position sees every private key, so causal and
    bidirectional branches coincide.
    """

    @staticmethod
    def forward(ctx, q, pk, pv, bk, bv, module, scale, tile):
        b, r, _, h, d = q.shape
        length = bk.shape[2]
        out, lse = module._flash_attn_fwd(
            q.view(b, r, h, d),
            pk,
            pv,
            softmax_scale=scale,
            causal=False,
            return_lse=True,
            num_splits=1,
            flash_branch_layout=(pk.shape[1], length, False, True, 1),
            private_k=bk.view(b * r, length, h, d),
            private_v=bv.view(b * r, length, h, d),
            tile_mn=tile,
        )[:2]
        ctx.save_for_backward(q, pk, pv, bk, bv, out, lse)
        ctx.module, ctx.scale = module, scale
        return out.view_as(q)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        q, pk, pv, bk, bv, out, lse = ctx.saved_tensors
        b, r, _, h, d = q.shape
        module, scale = ctx.module, ctx.scale
        query, dout = q.view(b, r, h, d), grad.contiguous().view(b, r, h, d)
        dq, dpk, dpv = module._flash_attn_bwd(query, pk, pv, out, dout, lse, scale, False)
        private = (x.view(b * r, -1, h, d) for x in (bk, bv))
        dbk, dbv = module.flash_branch_decode_private_bwd(
            query, out, dout, lse, *private, dq, scale
        )
        return dq.view_as(q), dpk, dpv, dbk.view_as(bk), dbv.view_as(bv), None, None, None
