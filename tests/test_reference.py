"""The reference backend against one dense masked softmax, in FP64 on any device."""

import itertools

import oracle
import pytest
import torch

from flash_branch import FlashBranch, FlashBranchLayout


def compare(inputs, operation, expected_fn, tol=1e-10):
    leaves = tuple(x.detach().requires_grad_() for x in inputs)
    expected = expected_fn(*leaves)
    actual = operation(*inputs)
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
    grad = torch.randn_like(actual)
    for a, b in zip(
        torch.autograd.grad(actual, inputs, grad), torch.autograd.grad(expected, leaves, grad)
    ):
        torch.testing.assert_close(a, b, atol=tol, rtol=tol)


def randn(*shape):
    return torch.randn(*shape, dtype=torch.float64, requires_grad=True)


@pytest.mark.parametrize("pc,bc", list(itertools.product((False, True), repeat=2)))
@pytest.mark.parametrize(
    "b,p,length,r,h,hk,d",
    [(2, 7, 3, 5, 4, 2, 8), (2, 0, 5, 3, 4, 1, 8), (1, 3, 1, 7, 2, 2, 64), (2, 5, 0, 0, 2, 1, 16)],
)
def test_packed_tree(pc, bc, b, p, length, r, h, hk, d):
    torch.manual_seed(p + r)
    layout = FlashBranchLayout(p, length, r, pc, bc)
    n = layout.total_length
    compare(
        (randn(b, n, h, d), randn(b, n, hk, d), randn(b, n, hk, d)),
        lambda *x: FlashBranch("reference")(*x, layout),
        lambda *x: oracle.dense(*x, oracle.tree_mask(layout)),
    )


@pytest.mark.parametrize(
    "p,nq,nk,r,causal",
    [
        (9, 1, 11, 5, True),
        (5, 3, 7, 3, True),
        (7, 6, 3, 4, False),
        (0, 5, 5, 2, False),
        (6, 4, 0, 3, False),
    ],
)
def test_shared_read(p, nq, nk, r, causal):
    torch.manual_seed(p + nk)
    b, h, hk, d = 2, 4, 2, 8
    inputs = (randn(b, r, nq, h, d), randn(b, p, hk, d), randn(b, p, hk, d))
    if nk:
        inputs += (randn(b, r, nk, hk, d), randn(b, r, nk, hk, d))
    compare(
        inputs,
        lambda *x: FlashBranch("reference", softmax_scale=0.37).shared(*x, branch_causal=causal),
        lambda q, pk, pv, bk=None, bv=None: oracle.shared(q, pk, pv, bk, bv, causal, 0.37),
    )


def test_packed_equals_shared():
    layout = FlashBranchLayout(12, 4, 3, prefix_causal=False, branch_causal=True)
    q, k, v = (torch.randn(2, layout.total_length, 2, 8, dtype=torch.float64) for _ in range(3))
    p, split = layout.prefix_length, (layout.branches, layout.branch_length)
    attention = FlashBranch("reference")
    out = attention(q, k, v, layout)
    branches = attention.shared(
        q[:, p:].unflatten(1, split), k[:, :p], v[:, :p],
        k[:, p:].unflatten(1, split), v[:, p:].unflatten(1, split),
    )  # fmt: skip
    torch.testing.assert_close(branches, out[:, p:].unflatten(1, split))


def test_position_ids_restart_each_branch():
    layout = FlashBranchLayout(3, 2, 2)
    assert layout.position_ids().tolist() == [0, 1, 2, 3, 4, 3, 4]


@pytest.mark.parametrize("args", [(-1, 1, 1), (0, 0, 1), (0, 0, 0), (1.0, 1, 1)])
def test_invalid_layout(args):
    with pytest.raises(ValueError):
        FlashBranchLayout(*args)


def test_fa4_rejects_cpu_tensors():
    layout = FlashBranchLayout(4, 2, 2)
    q = torch.randn(1, layout.total_length, 2, 8)
    with pytest.raises(ValueError):
        FlashBranch("fa4", execution="split")(q, q, q, layout)
