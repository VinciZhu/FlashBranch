"""Optional native kernels for full trees and shared-prefix branch reads."""

import torch
from torch.autograd.function import once_differentiable


def _patched_fa4(backend):
    """Load FA-4 and return it if it carries the FlashBranch patch, else None."""
    backend.load()
    module = backend.module
    return module if getattr(module, "FLASH_BRANCH_VERSION", None) == 1 else None


def shared_tile(batch, branches, private_length, query_heads, kv_heads, head_dim, sms):
    """Select the SM90 tile for one query per branch.

    A query tile visits every private key in its branches. Use more rows only
    for very short branches when 64-row tiles would need at least four waves.
    """
    if head_dim != 64 or query_heads != kv_heads or not sms:
        return None
    blocks = batch * query_heads * -(-branches // 64)
    return (128, 128) if private_length <= 2 and blocks >= 4 * sms else (64, 128)


def fused_shared(
    q,
    prefix_k,
    prefix_v,
    branch_k,
    branch_v,
    branch_causal,
    backend,
    scale,
    *,
    bind_forward_launch=False,
    defer_warmup=False,
):
    """One native FA4 call over branch Q and an unrepeated prefix KV."""
    if backend.name != "fa4":
        return None
    long_query = branch_k is not None and branch_k.shape[-3] and q.shape[-3] > branch_k.shape[-3]
    # The public separate-region API also accepts dense private views.
    tensors = (q, prefix_k, prefix_v) + (() if branch_k is None else (branch_k, branch_v))
    if (
        not q.is_cuda
        or q.dtype != torch.bfloat16
        or q.shape[-1] not in (64, 128, 256)
        or any(not x.is_contiguous() for x in (q, prefix_k, prefix_v))
        or (branch_causal and long_query)
        or torch.cuda.get_device_capability(q.device)[0] != 9
    ):
        return None
    module = _patched_fa4(backend)
    if module is None:
        return None
    tile = None
    if branch_k is None:
        flat_q = q.view(q.shape[0], -1, *q.shape[-2:]) if q.ndim == 5 else q
        private_k = private_v = layout = None
        if not bind_forward_launch:
            # Prefix-only reads use the ordinary rectangular generator. Keep
            # the layout for a differentiable singleton to select exact gradients.
            if (
                prefix_k.shape[1] == 1
                and torch.is_grad_enabled()
                and any(x.requires_grad for x in (flat_q, prefix_k, prefix_v))
            ):
                layout = (1, 0, False, False, flat_q.shape[1])
            result = module.flash_attn_func(
                flat_q,
                prefix_k,
                prefix_v,
                softmax_scale=scale,
                causal=False,
                num_splits=1,
                flash_branch_layout=layout,
            )
    else:
        b, r, nq, hq, d = q.shape
        hk, length = prefix_k.shape[2], branch_k.shape[-3]
        if not (branch_k.is_contiguous() and branch_v.is_contiguous()):
            validator = module._validate_flash_branch_region_strides
            if any(t.requires_grad for t in tensors) or (
                b > 1
                and r > 1
                and any(t.stride(0) != r * t.stride(1) for t in (branch_k, branch_v))
            ):
                return None
        else:
            validator = None
        # Replay uses these physical views directly. A logical unflatten
        # and view round trip can change strides on singleton dimensions.
        private_k = branch_k.view(b * r, length, hk, d)
        private_v = branch_v.view(b * r, length, hk, d)
        if validator is not None:
            try:
                validator(private_k)
                validator(private_v)
            except NotImplementedError:
                return None
        native_batch, native_queries = b, r * nq
        # With no shared keys, each branch is an ordinary rectangular
        # batch item. Preserve the empty prefix gradient edges as views.
        if (
            prefix_k.shape[1] == 0
            and r > 1
            and b * r <= 65535
            and d in (64, 128)
            and validator is None
        ):
            native_batch, native_queries = b * r, nq
            prefix_k = prefix_k.view(native_batch, 0, hk, d)
            prefix_v = prefix_v.view(native_batch, 0, hk, d)
        layout = (prefix_k.shape[1], length, False, branch_causal, nq)
        # Empty private K/V need the ordinary path to preserve both gradient edges.
        if d == 64 and nq == 1 and prefix_k.shape[1] and length:
            tile = shared_tile(b, r, length, hq, hk, d, _sm_count(q.device))
        if tile is not None and torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
            from ._decode import DecodeRead

            return DecodeRead.apply(q, prefix_k, prefix_v, branch_k, branch_v, module, scale, tile)
        if not bind_forward_launch and tile is not None:
            result = module._flash_attn_fwd(
                q.view(native_batch, native_queries, hq, d),
                prefix_k,
                prefix_v,
                softmax_scale=scale,
                causal=False,
                num_splits=1,
                flash_branch_layout=layout,
                private_k=private_k,
                private_v=private_v,
                tile_mn=tile,
            )
        elif not bind_forward_launch:
            result = module.flash_attn_func(
                q.view(native_batch, native_queries, hq, d),
                prefix_k,
                prefix_v,
                softmax_scale=scale,
                causal=False,
                num_splits=1,
                flash_branch_layout=layout,
                private_k=private_k,
                private_v=private_v,
            )
    if bind_forward_launch:
        prepare = module.prepare_flash_branch_shared_launch
        if defer_warmup:
            # Auto-binding immediately calls the returned function with the current tensors.
            prepare = getattr(module, "bind_flash_branch_shared_launch", prepare)
        launch_q = flat_q if branch_k is None else q.view(b, r * nq, hq, d)
        tile_option = {} if tile is None else {"tile_mn": tile}
        launch = prepare(
            launch_q, prefix_k, prefix_v, private_k, private_v, layout, scale, **tile_option
        )
        if launch is None:
            return None
        if branch_k is None:
            if q.ndim == 4:
                return launch
            query_shape, flat_shape = q.shape, flat_q.shape

            def apply(query, pk, pv):
                if query.requires_grad:
                    raise ValueError("Prepared shared launch requires tensors without gradients")
                if query.shape != query_shape:
                    raise ValueError("Prepared shared launch requires the original logical layout")
                return launch(query.view(flat_shape), pk, pv).view(query_shape)

            return apply
        query_shape, private_shape = q.shape, branch_k.shape

        def apply(query, pk, pv, bk, bv):
            if query.requires_grad or bk.requires_grad or bv.requires_grad:
                raise ValueError("Prepared shared launch requires tensors without gradients")
            if query.shape != query_shape or bk.shape != private_shape or bv.shape != private_shape:
                raise ValueError("Prepared shared launch requires the original logical layout")
            return launch(
                query.view(b, r * nq, hq, d),
                pk,
                pv,
                bk.view(b * r, length, hk, d),
                bv.view(b * r, length, hk, d),
            ).view(query_shape)

        return apply
    return result[0].view_as(q)


def _sm_count(device):
    if getattr(device, "type", None) != "cuda":
        return None
    return torch.cuda.get_device_properties(device).multi_processor_count


def fulltree_tile(batch, length, query_heads, kv_heads, head_dim, sms):
    """Forward tile for SM90 full-tree inference, or None for FA-4's default.

    FA-4 defaults to 192-by-128 tiles at head dimension 64. Short packed branches waste
    part of each 128-column key tile, so 64 columns are faster; and when 192-row query
    tiles would fill between one and 1.7 waves of SMs, 128-row tiles spread the same work
    more evenly. Both choices were faster than the default at all 14 measured TSFM shapes.
    """
    if head_dim != 64 or query_heads != kv_heads or not sms:
        return None
    waves = batch * query_heads * -(-length // 192) / sms
    return (128, 64) if 1 < waves <= 1.7 else (192, 64)


def _fa4_backward_schedule(q, k, v, layout):
    """Choose a backward schedule for an eligible full tree, or None."""
    schedule = _fa4_measured_schedule(q, k, v, layout)
    if schedule is None:
        schedule = _fa4_planned_schedule(q, k, v, layout)
    return schedule


def _fa4_planned_schedule(q, k, v, layout):
    """Visibility-based plan for D128 GQA trees outside the measured rule.

    On 31 matched H100 conditions outside the measured rule, the plan ran
    1.062x as fast as the native default by geometric mean (0.974-1.269x).
    """
    from ._planner import _SMS, plan_h100_backward

    batch, _, heads, dim = q.shape
    kv_heads = k.shape[2]
    # A single causal branch dispatches to ordinary causal attention, which
    # does not accept these assignments.
    if (
        layout.branches < 2
        or q.dtype != torch.bfloat16
        or dim != 128
        or any(type(x) is not int for x in (batch, heads, kv_heads))
        or not (q.is_contiguous() and k.is_contiguous() and v.is_contiguous())
        or k.stride() != v.stride()
        or _sm_count(q.device) != _SMS
    ):
        return None
    return plan_h100_backward(
        layout, batch=batch, kv_heads=kv_heads, query_heads=heads, head_dim=dim
    )


def _fa4_measured_schedule(q, k, v, layout):
    """Select the measured H100 assignment from full-tree geometry."""
    batch, _, heads, dim = q.shape
    kv_heads = k.shape[2]
    prefix, branches, length = layout.prefix_length, layout.branches, layout.branch_length
    if (
        q.dtype == torch.bfloat16
        and dim == 64
        and heads == kv_heads
        and type(batch) is int
        and type(heads) is int
        and branches > 1
        and q.is_contiguous()
        and k.is_contiguous()
        and v.is_contiguous()
    ):
        # MHA D64 backward runs one block per 128-key tile in grid order, so the prefix
        # tiles of later heads, which visit every query tile, start last. When all of
        # them fit in one wave, starting them first removes that tail: 1.07-1.40x
        # faster backward kernels at the TSFM scenario shapes (B2, P513, L4).
        # Larger grids keep grid order, which shares query reads in L2.
        sms = _sm_count(q.device)
        if sms and batch * heads * -(-prefix // 128) <= sms:
            return dict(prefix_tiles_first=True)
        return None
    if (
        q.dtype != torch.bfloat16
        or type(batch) is not int
        or type(heads) is not int
        or type(dim) is not int
        or type(kv_heads) is not int
        or dim not in (64, 128)
        or heads != 16
        or kv_heads not in (4, 8)
        or not 1 <= batch <= 32
        or not 1024 <= prefix <= 2048
        or not 4 <= branches <= 64
        or not 32 <= length <= 128
        or not (q.is_contiguous() and k.is_contiguous() and v.is_contiguous())
        or k.stride() != v.stride()
    ):
        return None

    if dim == 64:
        return dict(
            prefix_bwd_shards=2 if batch == 1 else 1, fuse_dkv_zero=True, pair_dkv_postprocess=True
        )

    # SM90 D128 uses 64 query rows and 128 key columns in backward.
    group = heads // kv_heads
    total = prefix + branches * length
    key_tiles = (total + 127) // 128
    prefix_tiles = (prefix + 127) // 128
    private_tiles = key_tiles - prefix_tiles
    longest = group * ((total + 63) // 64)
    blocks = batch * kv_heads * key_tiles
    prefix_blocks = batch * kv_heads * prefix_tiles
    from ._planner import _SMS as sms  # One resident backward block per SM.

    if _sm_count(q.device) not in (None, sms):
        return None
    if group == 2 and batch == 1 and blocks - key_tiles <= sms:
        # At most one K/V head's tasks extend beyond the first wave.
        if layout.prefix_causal:
            return dict(
                private_gradient_owner=True,
                prefix_bwd_shards=2,
                fuse_dkv_zero=True,
                pair_dkv_postprocess=True,
            )
        return dict(private_gradient_owner=True, prefix_head_group_size=group)
    if group == 2 and (blocks >= 4 * sms or (longest <= 64 and prefix_blocks <= sms)):
        return dict(private_gradient_owner=True, prefix_head_group_size=group)
    if group == 2 and prefix_tiles >= private_tiles:
        # Fusing two clears into preprocessing helps small prefix scratch grids.
        return dict(
            private_gradient_owner=True,
            prefix_bwd_shards=2,
            prefix_head_group_size=group,
            fuse_dkv_zero=batch <= 2,
            pair_dkv_postprocess=True,
        )
    # Two prefix shards fit if private ownership frees at least one prefix grid.
    shards = 2 if (group - 1) * private_tiles >= group * prefix_tiles else 1
    return dict(
        private_gradient_owner=True,
        prefix_bwd_shards=shards,
        fuse_dkv_zero=True,
        pair_dkv_postprocess=True,
    )


def fused(
    q,
    k,
    v,
    layout,
    backend,
    scale,
    remember=None,
):
    """Native FA-4 full tree, or None if unsupported.

    remember(launch) receives a bound native launch for repeated inference calls.
    """
    restore_shape = None
    if not q.is_cuda or backend.name != "fa4" or q.dtype not in (torch.bfloat16, torch.float16):
        return None
    cc = layout.prefix_causal and layout.branch_causal
    if torch.cuda.get_device_capability(q.device)[0] != 9:
        return None
    if _patched_fa4(backend) is None:
        return None
    # P=0 is a batch of independent ordinary sequences. Keep physical LSE
    # coordinates in the native context and restore only the public O view.
    # Explicit policies and noncontiguous inputs retain native validation.
    # Ordinary SM90 backward maps batch to grid.z, whose limit is 65535.
    if (
        layout.prefix_length == 0
        and layout.branches > 1
        and q.shape[0] * layout.branches <= 65535
        and q.shape[-1] in (64, 128)
        and all(x.is_contiguous() for x in (q, k, v))
    ):
        restore_shape = q.shape
        b, r, n = q.shape[0], layout.branches, layout.branch_length
        q, k, v = (x.view(b * r, n, x.shape[2], x.shape[3]) for x in (q, k, v))
    prefix_causal, branch_causal = layout.prefix_causal, layout.branch_causal
    # A singleton region cannot see a later token. If each region is
    # causal or a singleton, one branch is ordinary causal attention.
    if (
        not cc
        and layout.branches == 1
        and layout.prefix_length > 0
        and (prefix_causal or layout.prefix_length == 1)
        and (branch_causal or layout.branch_length == 1)
    ):
        prefix_causal = branch_causal = True
    native_layout = (layout.prefix_length, layout.branch_length, prefix_causal, branch_causal)
    grad_enabled = torch.is_grad_enabled()
    if not grad_enabled and not (q.requires_grad or k.requires_grad or v.requires_grad):
        # Whole private K/V tiles avoid crossing an unaligned prefix.
        # Shorter calls benefit when host launch planning is reused.
        forward_options = {}
        if (
            prefix_causal
            and not branch_causal
            and q.dtype == torch.bfloat16
            and q.shape[0] == 1
            and q.shape[-1] == 128
            and q.shape[2] == 4 * k.shape[2]
            and layout.branch_length == 128
            and layout.prefix_length % 128
            and 1024 <= layout.prefix_length <= 2048
            and 16 <= layout.branches <= 32
            and all(t.is_contiguous() for t in (q, k, v))
        ):
            forward_options["fulltree_region_aligned"] = True
        tile = None
        if q.shape[-1] == 64:  # Only D64 departs from FA-4's default tile.
            tile = fulltree_tile(
                q.shape[0], q.shape[1], q.shape[2], k.shape[2], 64, _sm_count(q.device)
            )
        if tile is not None:
            forward_options["tile_mn"] = tile
        if tile is not None:
            result = backend.module._flash_attn_fwd(
                q,
                k,
                v,
                softmax_scale=scale,
                causal=False,
                num_splits=1,
                flash_branch_layout=native_layout,
                **forward_options,
            )
        else:
            result = backend.module.flash_attn_func(
                q,
                k,
                v,
                softmax_scale=scale,
                causal=False,
                num_splits=1,
                flash_branch_layout=native_layout,
                **forward_options,
            )
        # Only a positive prefix and a surviving tree mask can record a plan.
        # Asking the launcher to bind an ordinary layout would rerun the forward.
        if (
            remember is not None
            and layout.prefix_length
            and layout.branches
            and not (layout.branches == 1 and prefix_causal and branch_causal)
        ):
            launch = backend.module.flash_branch_fulltree_launcher(
                q, k, v, native_layout, scale, **forward_options
            )
            if launch is not None:
                remember(launch)
        return result[0] if restore_shape is None else result[0].view(restore_shape)
    schedule = None
    if (
        layout.prefix_length > 0
        and layout.branches > 0
        and grad_enabled
        and (q.requires_grad or k.requires_grad or v.requires_grad)
    ):
        schedule = _fa4_backward_schedule(q, k, v, layout)
    result = _Fused.apply(q, k, v, backend, native_layout, scale, schedule or {})
    return result if restore_shape is None else result.view(restore_shape)


class _Fused(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, backend, layout, scale, schedule):
        out, lse = backend.module._flash_attn_fwd(
            q,
            k,
            v,
            softmax_scale=scale,
            causal=False,
            return_lse=True,
            num_splits=1,
            flash_branch_layout=layout,
        )[:2]
        ctx.save_for_backward(q, k, v, out, lse)
        ctx.backend, ctx.layout, ctx.scale, ctx.schedule = backend, layout, scale, schedule
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        q, k, v, out, lse = ctx.saved_tensors
        dq, dk, dv = ctx.backend.module._flash_attn_bwd(
            q,
            k,
            v,
            out=out,
            dout=grad.contiguous(),
            lse=lse,
            dq=None,
            dk=None,
            dv=None,
            softmax_scale=ctx.scale,
            causal=False,
            flash_branch_layout=ctx.layout,
            **ctx.schedule,
        )
        return dq, dk, dv, None, None, None, None
