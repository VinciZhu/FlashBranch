"""Storage order and visibility for one shared prefix and uniform branches."""

from dataclasses import dataclass


@dataclass(frozen=True)
class FlashBranchLayout:
    prefix_length: int
    branch_length: int
    branches: int
    prefix_causal: bool = True
    branch_causal: bool = True

    def __post_init__(self):
        for name in ("prefix_length", "branch_length", "branches"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.branches and not self.branch_length:
            raise ValueError("Nonempty branches require branch_length > 0")
        if self.total_length == 0:
            raise ValueError("A tree must contain at least one token")
        if not isinstance(self.prefix_causal, bool) or not isinstance(self.branch_causal, bool):
            raise ValueError("prefix_causal and branch_causal must be booleans")

    @property
    def total_length(self):
        return self.prefix_length + self.branches * self.branch_length

    def position_ids(self, device=None):
        """Logical path positions; caller applies RoPE/positional embeddings."""
        import torch

        p, n = self.prefix_length, self.branch_length
        return torch.cat(
            (
                torch.arange(p, device=device),
                torch.arange(p, p + n, device=device).repeat(self.branches),
            )
        )
