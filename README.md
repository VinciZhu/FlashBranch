# FlashBranch

**Prefix sharing for time series foundation models.**

A forecaster often asks one model for many forecasts from the same history:
sample paths, quantile levels or future-covariate scenarios.
When the history states do not depend on the branch, FlashBranch computes them once.
Each branch then reads the shared history and its own tokens in one fused FlashAttention-4 call.
In training, gradients from every branch flow back to the same history.

This repository accompanies [*Unlocking Prefix Sharing in Time Series Foundation Models*](https://arxiv.org/abs/2612.34053).
It contains the PyTorch operator, the FlashAttention-4 patch and examples for five models.

## Examples

| Example | Branches | How the history becomes shareable |
|---|---|---|
| [`toto_samples.py`](examples/toto_samples.py) | Sample paths (Toto 1.0) | Already independent of the samples |
| [`moirai2_quantiles.py`](examples/moirai2_quantiles.py) | Quantile levels (Moirai 2.0) | Fix normalization at the history statistics |
| [`timesfm3_scenarios.py`](examples/timesfm3_scenarios.py) | Covariate scenarios (TimesFM 3.0) | Partition: share all but the last two patches |
| [`chronos3_scenarios.py`](examples/chronos3_scenarios.py) | Covariate scenarios (Chronos-3) | Recent window: recompute the last W history tokens |
| [`timestral_scenarios.py`](examples/timestral_scenarios.py) | Covariate scenarios (Timestral) | Recent window: recompute the last W history patches |

Each example runs the official implementation, then the shared version.
It prints the difference between them and both wall times.
Sharing is exact in the first three examples.
With a recent window it matches the same attention mask computed densely, and it differs from full attention as described in the paper.

## Install

FlashBranch needs Python 3.10+ and PyTorch 2.6+.
The fused kernels need an SM90 GPU (H100) and the patched FlashAttention-4.
Without them, `FlashBranch("reference")` runs the same attention on any device.

```bash
python -m pip install -e .
```

To build the patched FlashAttention-4 (CUDA 13; for CUDA 12, omit `[cu13]`):

```bash
FA4=$(mktemp -d)
git clone https://github.com/Dao-AILab/flash-attention.git "$FA4"
git -C "$FA4" checkout --detach 10b74d98fb26113b014b33d947c8bbe4e83fbf7a
git -C "$FA4" apply --directory=flash_attn/cute "$PWD/kernels/fa4.patch"
python -m pip install "$FA4/flash_attn/cute[cu13]"
```

Each example also needs its model's official code and weights.
The examples were tested with these versions:

| Model | Code | Weights | Revision |
|---|---|---|---|
| Toto 1.0 | [DataDog/toto](https://github.com/DataDog/toto) `1d3e1c9` | `Datadog/Toto-Open-Base-1.0` | `0411ceb` |
| Moirai 2.0 | [SalesforceAIResearch/uni2ts](https://github.com/SalesforceAIResearch/uni2ts) `cfd46d4` | `Salesforce/moirai-2.0-R-small` | `30f43ff` |
| TimesFM 3.0 | [google-research/timesfm](https://github.com/google-research/timesfm) `918df02` | `google/timesfm-3.0-pytorch` | `297aa8f` |
| Chronos-3 | `chronos-forecasting==3.0.0` | `amazon/chronos-3-small` | `970fce7` |
| Timestral | [mistralai/timestral](https://github.com/mistralai/timestral) `a534bdb` | `mistralai/Timestral-209M` | `9874d25` |

The model packages pin older PyTorch and NumPy versions that break FlashAttention-4.
Install them without their dependencies, then add what the examples import:

```bash
python -m pip install --no-deps \
  "toto-ts @ git+https://github.com/DataDog/toto@1d3e1c97ccf615016d38fe910602c905ae31fbb7" \
  "uni2ts @ git+https://github.com/SalesforceAIResearch/uni2ts@cfd46d4510ed8896f263116f32928eede05b0a75" \
  "timesfm @ git+https://github.com/google-research/timesfm@918df02c9d366b2145bc5876135fa2131d3ed2a6" \
  "chronos-forecasting==3.0.0" \
  "timestral @ git+https://github.com/mistralai/timestral@a534bdbd244d64f3d9d743f46c7bf6fc330ed4ff"
python -m pip install huggingface_hub numpy scipy safetensors transformers \
  gluonts lightning jaxtyping rotary_embedding_torch
```

Download the weights at the same revisions and run an example:

```bash
hf download Datadog/Toto-Open-Base-1.0 --revision 0411ceb27bdf7fc3e4892e99edc8ad08192dc3c5 --local-dir models/toto-1.0
hf download Salesforce/moirai-2.0-R-small --revision 30f43ff08c8494f4943ae1521e9d4e94a0fbb389 --local-dir models/moirai-2.0-R-small
hf download google/timesfm-3.0-pytorch --revision 297aa8f81ab7e152fa70c00de64e2da596d50572 --local-dir models/timesfm-3.0
hf download amazon/chronos-3-small --revision 970fce788f2d59b637d65c748afc6e6ee580a14c --local-dir models/chronos-3-small
hf download mistralai/Timestral-209M --revision 9874d252ab0aae16f7f7c999f98f98d6ad7d8365 --local-dir models/timestral-209m
python examples/timesfm3_scenarios.py --model models/timesfm-3.0
```

Every example takes `--model` and `--dtype float32` (exact check on the reference backend).

## Usage

Store one shared history (the prefix) and its branches along the sequence dimension.
Prefix tokens attend only to the prefix.
Branch tokens attend to the prefix and their own branch.
Each region can be causal or bidirectional.

```python
import torch
from flash_branch import FlashBranch, FlashBranchLayout

layout = FlashBranchLayout(prefix_length=512, branch_length=64, branches=16,
                           prefix_causal=False, branch_causal=True)
attention = FlashBranch()  # FlashBranch("reference") on CPU

# [batch, prefix + all branches, heads, head dimension]
q = torch.randn(2, layout.total_length, 8, 128, device="cuda", dtype=torch.bfloat16)
k = torch.randn(2, layout.total_length, 8, 128, device="cuda", dtype=torch.bfloat16)
v = torch.randn_like(k)
out = attention(q, k, v, layout)
```

Apply positional embeddings before attention.
`layout.position_ids()` starts every branch directly after the prefix.

If the history K/V is already cached, read it once for all branches:

```python
# q [B, R, Q, H, D], prefix_k/v [B, P, Hkv, D], branch_k/v [B, R, K, Hkv, D]
out = attention.shared(q, prefix_k, prefix_v, branch_k, branch_v, branch_causal=True)
```

Causal branch queries align with the last positions of their branch, so decoding passes only the newest queries.
Omit the branch K/V to read the prefix alone.

The operator supports equal-length branches, grouped-query attention and first-order gradients.
It does not support dropout or arbitrary masks.

## Tests

```bash
python -m pip install -e '.[test]'
python -m pytest
```

The CPU tests check the reference backend against a dense masked softmax.
On an H100 the tests also check the fused kernels.

## Citation

```bibtex
@misc{zhu2026unlockingprefixsharingtime,
  title={Unlocking Prefix Sharing in Time Series Foundation Models},
  author={Yunqin Zhu and Feng Qiu and Yao Xie},
  year={2026},
  eprint={2612.34053},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/abs/2612.34053},
}
```

## License

[BSD-3-Clause](LICENSE). The kernel patch keeps its [upstream notice](kernels/THIRD_PARTY_NOTICES.md).
