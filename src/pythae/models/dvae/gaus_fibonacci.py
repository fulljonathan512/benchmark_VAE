"""Torch-based Gaussian sampling on deterministic grids.

This module mirrors the public API of :mod:`sample_gaus` but implements
all numerical operations with :mod:`torch` tensors so it can run on
GPU.  
!! It works only for diagonal covariance matrices (general implementation in fcdvae model)

The high‑level logic (grid generation, variance normalisation,
mean-correction) follows the original NumPy implementation as closely
as possible.
"""

from __future__ import annotations

from typing import Iterable

import torch
import numpy as np
from scipy.stats import norm
from functools import lru_cache
from importlib import resources
import h5py

"""
Get a uniform grid within [0,1]^dim of given sample_count and type.

Args:
	dim: Dimension of the grid.
	sample_count: Number of samples to generate.
	type: Type of sequence ('Fibonacci', 'ClassicalFrolov', or 'ImprovedFrolov').
Returns:
	Grid points of shape (sample_count, dim) as a numpy array.
"""
def get_uniform_grid(dim: int, sample_count: int, type: str) -> np.ndarray:
	# as a sideeffect, grids with size < sample_count are also cached
	LVols = [100, 1000, 10_000, 100_000, 1_000_000]

	for LVol in LVols:
		try:
			grid = _load_data(dim, LVol, type)
			if grid.shape[0] >= sample_count:
				break
		except RuntimeError:
			continue
	else:
		raise RuntimeError(f"{type} Samples for dim={dim} and sample_count={sample_count} are not available. please check the docuentation for supported dimensions and sample counts.")
	

	grid = grid[np.argsort(grid[:,0])]  # sort by first dimension

	intervall = [0, sample_count] # exlusive end
	start, end = intervall
	shifted_grid = grid[start:end, :]


	# shift 0th dim to middle for rescaling
	max_0 = shifted_grid[-1,0]
	min_0 = shifted_grid[0,0]
	shifted_grid[:,0] = shifted_grid[:,0] - (min_0 + max_0)/2
	
	border_wanted = 1/2 - 1/(2*sample_count)
	fac = np.max(shifted_grid, axis=0) / border_wanted
	if np.all(np.isfinite(fac)):
		shifted_grid = shifted_grid / fac
	
	shifted_grid = shifted_grid + 0.5

	return  shifted_grid




"""returns np array of shape (N, dim)"""
@lru_cache
def _load_data(dim, LVol, type='Fibonacci'):
	filename = f"dim={dim:02d}_LVol={LVol}_{type}.mat"
	mat_res = resources.files("deterministic_gaussian_sampling_fibonacci.data") / filename
	try:
		with resources.as_file(mat_res) as mat_path:
			with h5py.File(mat_path, "r") as f:
				data = f.get('X')
				data = np.array(data)
	except Exception as e:
		raise RuntimeError(f"{type} Samples for dim={dim} and LVol={LVol} are not available. please check the docuentation for supported dimensions and LVol values.")
	return data



def sample_standard_gaussian_fibonacci(
    dim: int = 1,
    sample_count: int = 100,
    type: str = 'Fibonacci'
) -> torch.Tensor:
    if sample_count <= 0:
        raise ValueError("sample_count must be greater zero")
    if sample_count == 0:
        return torch.zeros(dim)

    # get deterministic uniform grid in [0,1]^dim
    grid = get_uniform_grid(dim, sample_count, type)
    eps = 1e-9
    grid = np.clip(grid, eps, 1 - eps)  # avoid inf in ppf

    # Convert grid to torch tensor in the SAME dtype/device as mu/chol to
    # avoid mixed float/double operations later on.
    grid = torch.tensor(norm.ppf(grid))
    x_std = grid
    x_std = x_std - torch.mean(x_std, dim=0, keepdim=True)
    
    # variance correction
    L = x_std.shape[0]
    v_d = 1 / L  * (x_std ** 2).sum(dim=0)
    X_stdD = x_std / torch.sqrt(v_d)
    
    # samples = _transform_with_fast_cholesky_covariance_correction_torch(grid, chol)
    return X_stdD


__all__ = [
    "sample_gaussian_fibonacci_torch",
]
