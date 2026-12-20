"""One CUDA launch for output merging and both backward LSE layouts.

Imported only by native CUDA attention. The CPU reference keeps its FP64 path.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _merge(
    P,
    B,
    LP,
    LB,
    O,
    L,
    BL,
    PB: tl.constexpr,
    PM: tl.constexpr,
    PH: tl.constexpr,
    BB: tl.constexpr,
    BN: tl.constexpr,
    BH: tl.constexpr,
    LPB: tl.constexpr,
    LPH: tl.constexpr,
    LPM: tl.constexpr,
    LBB: tl.constexpr,
    LBH: tl.constexpr,
    LBN: tl.constexpr,
    ROWS: tl.constexpr,
    M: tl.constexpr,
    H: tl.constexpr,
    N: tl.constexpr,
    R: tl.constexpr,
    D: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    d = tl.arange(0, BLOCK_D)
    batch, token, head = row // (M * H), row // H % M, row % H
    branch, position = token // N, token % N
    lp = tl.load(LP + batch * LPB + head * LPH + token * LPM, row < ROWS, other=0.0)
    lb = tl.load(
        LB + (batch * R + branch) * LBB + head * LBH + position * LBN, row < ROWS, other=0.0
    )
    maximum = tl.maximum(lp, lb)
    ep, eb = tl.exp(lp - maximum), tl.exp(lb - maximum)
    denominator = ep + eb
    mask = (row[:, None] < ROWS) & (d[None, :] < D)
    prefix = tl.load(
        P + (batch * PB + token * PM + head * PH)[:, None] + d[None, :], mask, other=0.0
    ).to(tl.float32)
    local = tl.load(
        B + ((batch * R + branch) * BB + position * BN + head * BH)[:, None] + d[None, :],
        mask,
        other=0.0,
    ).to(tl.float32)
    out = (prefix * ep[:, None] + local * eb[:, None]) / denominator[:, None]
    tl.store(O + row[:, None] * D + d[None, :], out, mask)
    combined = maximum + tl.log(denominator)
    tl.store(L + (batch * H + head) * M + token, combined, row < ROWS)
    tl.store(BL + ((batch * R + branch) * H + head) * N + position, combined, row < ROWS)


def _span(tensor):
    return 1 + sum(
        (size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride()) if size
    )


def merge(prefix, prefix_lse, branch, branch_lse):
    """Merge [B,R*Q,H,D] and [B*R,Q,H,D], preserving global softmax."""
    # The kernel computes element offsets in int32.
    if max(map(_span, (prefix, prefix_lse, branch, branch_lse))) >= 2**31:
        raise ValueError("merge supports tensors spanning fewer than 2**31 elements")
    b, m, h, d = prefix.shape
    n = branch.shape[1]
    r = m // n
    out = torch.empty((b, m, h, d), device=prefix.device, dtype=prefix.dtype)
    lse = torch.empty((b, h, m), device=prefix.device, dtype=torch.float32)
    branch_global_lse = torch.empty((b * r, h, n), device=prefix.device, dtype=torch.float32)
    rows = b * m * h
    _merge[(triton.cdiv(rows, 16),)](
        prefix,
        branch,
        prefix_lse,
        branch_lse,
        out,
        lse,
        branch_global_lse,
        *prefix.stride()[:3],
        *branch.stride()[:3],
        *prefix_lse.stride(),
        *branch_lse.stride(),
        rows,
        m,
        h,
        n,
        r,
        d,
        BLOCK_ROWS=16,
        BLOCK_D=triton.next_power_of_2(d),
        num_warps=4,
    )
    return out, lse, branch_global_lse
