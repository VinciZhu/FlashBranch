"""Dense-mask attention, independent of FlashBranch's split."""

import torch


def dense(q, k, v, visible, scale=None):
    group = q.shape[-2] // k.shape[-2]
    k = k.transpose(1, 2).repeat_interleave(group, dim=1)
    v = v.transpose(1, 2).repeat_interleave(group, dim=1)
    logits = q.transpose(1, 2) @ k.transpose(-1, -2)
    logits = logits * (q.shape[-1] ** -0.5 if scale is None else scale)
    return (logits.masked_fill(~visible, -torch.inf).softmax(-1) @ v).transpose(1, 2)


def tree_mask(layout):
    """Prefix rows see the prefix. Branch rows see the prefix and their own branch."""
    n, p, length = layout.total_length, layout.prefix_length, layout.branch_length
    row, col = torch.arange(n)[:, None], torch.arange(n)[None, :]
    prefix = (col < p) & (row < p)
    if layout.prefix_causal:
        prefix &= col <= row
    branch_row = (row - p).div(length, rounding_mode="floor") if length else row
    branch_col = (col - p).div(length, rounding_mode="floor") if length else col
    own = (row >= p) & (col >= p) & (branch_row == branch_col)
    if layout.branch_causal:
        own &= col <= row
    return prefix | ((row >= p) & (col < p)) | own


def shared(q, pk, pv, bk, bv, causal, scale=None):
    """Branch queries q[B,R,Q,H,D] over prefix K/V and their own branch K/V."""
    b, r, nq = q.shape[:3]
    p, nk = pk.shape[1], 0 if bk is None else bk.shape[2]
    keys = pk if bk is None else torch.cat((pk, bk.flatten(1, 2)), 1)
    values = pv if bv is None else torch.cat((pv, bv.flatten(1, 2)), 1)
    row = torch.arange(r * nq, device=q.device)[:, None]
    col = torch.arange(p + r * nk, device=q.device)[None, :]
    branch, pos = row // nq, row % nq + nk - nq
    own = (col >= p) & ((col - p) // max(nk, 1) == branch)
    if causal:
        own &= (col - p) % max(nk, 1) <= pos
    return dense(q.flatten(1, 2), keys, values, (col < p) | own, scale).reshape_as(q)
