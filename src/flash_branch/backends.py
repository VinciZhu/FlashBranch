"""Dense attention backends: FlashAttention-4 on CUDA and an exact reference on any device."""

import contextlib
import importlib
import importlib.machinery
import importlib.metadata
import os

_DISTRIBUTIONS = ("torch", "flash-attn-4", "nvidia-cutlass-dsl")
BACKENDS = ("fa4", "reference")


def _fa4_module():
    return os.environ.get("FLASH_BRANCH_FA4_MODULE", "flash_attn.cute.interface")


class BackendUnavailableError(RuntimeError):
    """An explicitly selected optional backend cannot be loaded."""


def _module_spec(name):
    # Resolve nested modules without executing parent __init__ or importing CUDA.
    path = None
    pieces = name.split(".")
    for i in range(len(pieces)):
        spec = importlib.machinery.PathFinder.find_spec(".".join(pieces[: i + 1]), path)
        if spec is None:
            return None
        path = spec.submodule_search_locations
        if path is None and i < len(pieces) - 1:
            return None
    return spec


def backend_info():
    """Locate the FA-4 entry point and package versions without importing Torch or CUDA.

    `installed` means the entry point was found; ABI and device support need a GPU run.
    """
    versions = {}
    for distribution in _DISTRIBUTIONS:
        with contextlib.suppress(importlib.metadata.PackageNotFoundError):
            versions[distribution] = importlib.metadata.version(distribution)
    spec = _module_spec(_fa4_module())
    return {
        "module": _fa4_module(),
        "installed": spec is not None,
        "origin": getattr(spec, "origin", None),
        "distribution_versions": versions,
    }


class DenseAttention:
    """Dense forward and backward that return and accept the global output and LSE.

    Global statistics let backward accumulate exact contributions from disjoint key
    sets, including the common prefix.
    """

    def __init__(self, name):
        if name not in BACKENDS:
            raise ValueError(f"Unknown backend {name!r}; choose fa4 or reference")
        self.name = name
        self.module = None

    def load(self):
        if self.module is not None or self.name == "reference":
            return
        try:
            import torch  # noqa: F401  Torch must load its libraries before the extension.

            self.module = importlib.import_module(_fa4_module())
        except (ImportError, OSError, RuntimeError) as exc:
            raise BackendUnavailableError(
                f"Cannot load FA-4: {exc}. Install a FlashAttention-4 build for this runtime; "
                "see flash_branch.backend_info(). No fallback was used."
            ) from exc

    def forward(self, q, k, v, causal, scale):
        import torch

        if self.name == "reference":
            scores, values = self._scores(q, k, v, causal, scale)
            lse = scores.logsumexp(-1)
            out = (scores.softmax(-1) @ values).transpose(1, 2).to(q.dtype)
            return out, lse
        if not q.is_cuda or q.dtype not in (torch.bfloat16, torch.float16):
            raise ValueError("FA-4 requires CUDA FP16/BF16; use backend='reference' on CPU")
        self.load()
        out, lse = self.module._flash_attn_fwd(
            q, k, v, softmax_scale=scale, causal=causal, return_lse=True, num_splits=1,
            pack_gqa=False,
        )[:2]  # fmt: skip
        return out, lse

    def backward(self, q, k, v, out, grad, lse, causal, scale):
        import torch

        if self.name == "reference":
            scores, values = self._scores(q, k, v, causal, scale)
            dtype = scores.dtype
            query = q.transpose(1, 2).to(dtype)
            keys = k.transpose(1, 2).to(dtype).repeat_interleave(q.shape[2] // k.shape[2], 1)
            g = grad.transpose(1, 2).to(dtype)
            p = (scores - lse[..., None]).exp()
            delta = (g * out.transpose(1, 2).to(dtype)).sum(-1, keepdim=True)
            ds = p * (g @ values.transpose(-1, -2) - delta)
            dq = (ds @ keys * scale).transpose(1, 2)
            dk = (ds.transpose(-1, -2) @ query * scale).transpose(1, 2)
            dv = (p.transpose(-1, -2) @ g).transpose(1, 2)
            b, n, h, d = k.shape
            group = q.shape[2] // h
            dk = dk.reshape(b, n, h, group, d).sum(3)
            dv = dv.reshape(b, n, h, group, d).sum(3)
            return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype)
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        self.module._flash_attn_bwd(
            q, k, v, out=out.contiguous(), dout=grad.contiguous(), lse=lse.contiguous(),
            dq=dq, dk=dk, dv=dv, softmax_scale=scale, causal=causal,
        )  # fmt: skip
        return dq, dk, dv

    @staticmethod
    def _scores(q, k, v, causal, scale):
        import torch

        dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
        group = q.shape[2] // k.shape[2]
        keys = k.transpose(1, 2).to(dtype).repeat_interleave(group, 1)
        values = v.transpose(1, 2).to(dtype).repeat_interleave(group, 1)
        scores = q.transpose(1, 2).to(dtype) @ keys.transpose(-1, -2) * scale
        if causal:
            rows = torch.arange(q.shape[1], device=q.device)[:, None]
            cols = torch.arange(k.shape[1], device=q.device)[None, :]
            scores = scores.masked_fill(cols > rows + k.shape[1] - q.shape[1], -float("inf"))
        return scores, values


if __name__ == "__main__":
    import json

    print(json.dumps(backend_info(), indent=2))
