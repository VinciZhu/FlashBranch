"""Fused FA-4 kernels against an FP32 dense oracle on SM90 (H100)."""

import itertools

import oracle
import pytest
import torch

from flash_branch import FlashBranch, FlashBranchLayout

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="Needs an SM90 GPU with the patched FA-4",
)


def check(actual, expected, tol=2e-2):
    err = (actual.float() - expected).norm() / expected.norm().clamp_min(1e-12)
    assert err < tol, float(err)


def run(operation, expected_fn, shapes, execution):
    inputs = [
        torch.randn(*s, device="cuda", dtype=torch.bfloat16, requires_grad=True) for s in shapes
    ]
    leaves = [x.detach().float().requires_grad_() for x in inputs]
    expected = expected_fn(*leaves)
    actual = operation(FlashBranch(execution=execution), *inputs)
    check(actual, expected)
    grad = torch.randn_like(expected)
    for a, b in zip(
        torch.autograd.grad(actual, inputs, grad.bfloat16()),
        torch.autograd.grad(expected, leaves, grad),
    ):
        check(a, b)
    with torch.no_grad():  # Inference, then a repeated call that replays the recorded launch.
        attention = FlashBranch(execution=execution)
        for _ in range(2):
            check(operation(attention, *inputs), expected)


@pytest.mark.parametrize("execution", ["fused", "split"])
@pytest.mark.parametrize("pc,bc", list(itertools.product((False, True), repeat=2)))
@pytest.mark.parametrize(
    "b,p,length,r,h,hk,d",
    [
        (2, 513, 64, 8, 4, 4, 64),
        (1, 1024, 128, 16, 16, 4, 128),
        (2, 300, 33, 5, 8, 8, 128),
        (1, 200, 16, 4, 8, 1, 256),
    ],
)
def test_packed_tree(execution, pc, bc, b, p, length, r, h, hk, d):
    torch.manual_seed(0)
    layout = FlashBranchLayout(p, length, r, pc, bc)
    n = layout.total_length
    run(
        lambda attention, *x: attention(*x, layout),
        lambda *x: oracle.dense(*x, oracle.tree_mask(layout).cuda()),
        [(b, n, h, d), (b, n, hk, d), (b, n, hk, d)],
        execution,
    )


@pytest.mark.parametrize("execution", ["fused", "split"])
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize(
    "b,p,r,nq,nk,h,hk,d",
    [
        (4, 512, 64, 1, 4, 8, 8, 64),  # one query per branch: decoding
        (2, 1000, 32, 16, 16, 8, 8, 64),
        (1, 2048, 16, 64, 64, 16, 4, 128),
        (2, 333, 8, 7, 9, 4, 4, 128),
    ],
)
def test_shared_read(execution, causal, b, p, r, nq, nk, h, hk, d):
    torch.manual_seed(0)
    run(
        lambda attention, q, pk, pv, bk, bv: attention.shared(
            q, pk, pv, bk, bv, branch_causal=causal
        ),
        lambda q, pk, pv, bk, bv: oracle.shared(q, pk, pv, bk, bv, causal),
        [(b, r, nq, h, d), (b, p, hk, d), (b, p, hk, d), (b, r, nk, hk, d), (b, r, nk, hk, d)],
        execution,
    )


def test_prefix_only_read():
    torch.manual_seed(0)
    run(
        lambda attention, q, pk, pv: attention.shared(q, pk, pv),
        lambda q, pk, pv: oracle.shared(q, pk, pv, None, None, False),
        [(2, 8, 4, 8, 128), (2, 700, 8, 128), (2, 700, 8, 128)],
        "fused",
    )
