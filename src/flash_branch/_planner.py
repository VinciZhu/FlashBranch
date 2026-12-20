"""Plan contiguous BF16 FA-4 backward on a 132-SM H100."""

from functools import lru_cache
from heapq import heapify, heapreplace
from itertools import islice, repeat

from .layout import FlashBranchLayout

_SMS = 132
_TILE_M, _TILE_N = 64, 128
_FULL_COST, _MASK_COST = 4, 5
_TASK_SETUP = 2 * _FULL_COST
# Existing H100 estimates for one full visit and the dK/dV scratch pass.
_VISIT_US = 1.827480771772157
_SCRATCH_US_PER_MIB = 1.179090872215928
_REDUCTION_SETUP_US = 3.916745374032083


def _ceil_div(n, d):
    return (n + d - 1) // d


def _query_tile_counts(layout):
    """Count the partial and full query tile visits of each physical K/V tile."""
    prefix, length, total = layout.prefix_length, layout.branch_length, layout.total_length
    for k0 in range(0, total, _TILE_N):
        k1 = min(total, k0 + _TILE_N)
        if k0 < prefix:
            lo, hi = (k0 if layout.prefix_causal else 0), total
        else:
            first = (k0 - prefix) // length
            last = (k1 - 1 - prefix) // length
            lo = k0 if layout.branch_causal else prefix + first * length
            hi = prefix + (last + 1) * length
        common_lo = common_hi = 0
        if k1 <= prefix:
            common_lo, common_hi = (k1 - 1 if layout.prefix_causal else 0), total
        else:
            first = (max(k0, prefix) - prefix) // length
            last = (k1 - 1 - prefix) // length
            if first == last:
                common_lo = k1 - 1 if layout.branch_causal else prefix + first * length
                common_hi = prefix + (first + 1) * length
        full = max(0, common_hi // _TILE_M - _ceil_div(common_lo, _TILE_M))
        if k0 + _TILE_N > total:
            full = 0
        yield _ceil_div(hi, _TILE_M) - lo // _TILE_M - full, full


def _split_cost(partial, full):
    """Cost of the two nonempty intervals in the native partial-then-full traversal."""
    work = _MASK_COST * partial + _FULL_COST * full
    if partial + full < 2:
        return None
    twice_partial_cost = 2 * _MASK_COST * partial
    if work <= twice_partial_cost:
        middle = (work + _MASK_COST) // (2 * _MASK_COST)
    else:
        middle = partial + (work - twice_partial_cost + _FULL_COST) // (2 * _FULL_COST)
    middle = max(1, min(partial + full - 1, middle))
    first = _MASK_COST * min(middle, partial) + _FULL_COST * max(0, middle - partial)
    return first, work - first


def _split_windows(whole, halves):
    """For each task cap, find the smallest feasible contiguous reduction window."""
    spans = set()
    # The set of tiles above the cap changes immediately below each
    # distinct whole-tile cost. Test the most permissive cap for each set.
    for cost in sorted(set(whole), reverse=True):
        cap = cost - 1
        heavy = [j for j, work in enumerate(whole) if work > cap]
        start, stop = heavy[0], heavy[-1] + 1
        if (start, stop) in spans:
            continue
        if all(part is not None and max(part) <= cap for part in halves[start:stop]):
            spans.add((start, stop))
            yield start, stop


def _queue_finish(work, copies):
    """One resident block per SM in native K/V tile order."""
    tasks = (duration for _ in repeat(None, copies) for duration in work)
    finish = list(islice(tasks, _SMS))
    heapify(finish)
    for duration in tasks:
        heapreplace(finish, finish[0] + duration)
    return max(finish)


@lru_cache(maxsize=512)
def _h100_window(layout, batch, kv_heads, group):
    counts = tuple(_query_tile_counts(layout))
    whole = tuple(p * _MASK_COST + f * _FULL_COST for p, f in counts)
    halves = tuple(_split_cost(p, f) for p, f in counts)
    copies = batch * kv_heads
    direct_work = [_TASK_SETUP + group * w for w in whole]
    cycle_us = _VISIT_US / _FULL_COST
    best = (_queue_finish(direct_work, copies) * cycle_us, 0)
    choice = None
    for start, stop in _split_windows(whole, halves):
        buffered_tiles = stop - start
        scratch_mib = buffered_tiles * copies / 8  # Two FP32 [128, 128] tiles.
        reduction_us = _REDUCTION_SETUP_US + scratch_mib * _SCRATCH_US_PER_MIB
        work = direct_work[:start]
        work.extend(
            _TASK_SETUP + group * halves[i][half] for half in range(2) for i in range(start, stop)
        )
        work.extend(direct_work[stop:])
        lower_bound = max(max(work), _ceil_div(copies * sum(work), _SMS))
        if (lower_bound * cycle_us + reduction_us, buffered_tiles) >= best:
            continue
        score = (_queue_finish(work, copies) * cycle_us + reduction_us, buffered_tiles)
        if score < best:
            best, choice = score, (start, stop)
    return choice


def plan_h100_backward(layout, *, batch, kv_heads, query_heads=16, head_dim=128):
    """Return a backward schedule for a fixed, contiguous BF16 full tree on H100.

    The planner uses only visibility and geometry. Returns None outside the
    supported shape range.
    """
    if not isinstance(layout, FlashBranchLayout):
        raise TypeError("layout must be a FlashBranchLayout")
    if (
        any(type(x) is not int for x in (batch, kv_heads, query_heads, head_dim))
        or head_dim != 128
        or not 0 < kv_heads < query_heads
        or query_heads % kv_heads
        or not 1 <= batch <= 32
        or not layout.prefix_length >= 1
        or not layout.branches >= 1
        or layout.total_length > 32768
    ):
        return None
    group = query_heads // kv_heads
    window = _h100_window(layout, batch, kv_heads, group)
    options = dict(private_gradient_owner=True, prefix_head_group_size=group)
    if window is not None:
        options.update(
            prefix_bwd_shards=2,
            backward_split_window=window,
            fuse_dkv_zero=True,
            pair_dkv_postprocess=True,
        )
    return options
