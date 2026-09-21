# Vendored: nvSubquadratic

- Source: https://github.com/Dafidofff/nvSubquadratic (Apache-2.0, see LICENSE and THIRD_PARTY_NOTICES.txt)
- Commit: 96be19710a743e1d9a0539b36d7ecca6eff09638 (2026-06-15), version 0.1.0
- Paper: "Native Multi-Dimensional Subquadratic Operators via Input Dependent Long Convolutions" (arXiv 2607.19378)
- Only the `nvsubquadratic/` package was copied (no experiments, examples, benchmarks or docs).

## Local modification (Python 3.10 compatibility, nothing else changed)
`nvsubquadratic/modules/kernels_nd.py`, 3 places: `self.grid_cache[:, *slices]` (star-unpacking in an index, Python 3.11+)
was replaced by `self.grid_cache[(slice(None), *slices)]`, which is equivalent and valid on Python 3.10.

## Usage
Put this directory on `sys.path` (see models/hyena_model.py for how the vendored Mamba-YOLO directory is added) and
`import nvsubquadratic`. The `torch_fft` backend is pure PyTorch; the optional `subquadratic_ops` CUDA backend is not used.
