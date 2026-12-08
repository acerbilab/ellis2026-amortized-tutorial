"""The GP prior and simulator shared by Parts 1, 2 and 4, the bins of y, and the tokens of observed points and queries."""

import torch

# Uniform prior on 3 lengthscales x 3 output scales.
LENGTHS = torch.tensor([0.15, 0.3, 0.6])
OUTPUT_SCALES = torch.tensor([0.5, 1.0, 2.0])
# Small fixed noise: predictive intervals narrow to almost nothing at each observation.
NOISE = 0.05
# The bins cover three times the largest output scale.
# Each of the 256 bins is narrower than the noise.
BIN_EDGES = torch.linspace(-6, 6, 257)
BIN_CENTERS = (BIN_EDGES[1:] + BIN_EDGES[:-1]) / 2


def gp_covariance(x, length, scale, noise=NOISE):
    """Batched RBF covariance; the diagonal includes observation noise."""
    distance = x[:, :, None] - x[:, None, :]
    kernel = torch.exp(-0.5 * (distance / length[:, None, None]) ** 2)
    return scale[:, None, None] ** 2 * kernel + (noise ** 2 + 1e-5) * torch.eye(x.shape[1])


def simulate(batch=32, points=32, *, grid=None, parameters=None, noise=NOISE):
    """Draws theta from the prior, then a dataset from the GP with fixed observation noise.

    Part 2 fixes the inputs to a grid, theta to the indices (lengthscale, output scale) and the noise.
    """
    if parameters is None:
        parameters = torch.randint(3, (batch, 2))
    else:
        parameters = torch.as_tensor(parameters, dtype=torch.long).expand(batch, 2)
        if ((parameters < 0) | (parameters >= 3)).any():
            raise ValueError("Parameter indices must be between 0 and 2.")
    length = LENGTHS[parameters[:, 0]]
    scale = OUTPUT_SCALES[parameters[:, 1]]
    if grid is None:
        x = 2 * torch.rand(batch, points) - 1
    else:
        grid = torch.as_tensor(grid, dtype=LENGTHS.dtype)
        if grid.ndim != 1 or len(grid) == 0:
            raise ValueError("grid must be a nonempty one-dimensional tensor.")
        x = grid.expand(batch, -1)
        points = len(grid)
    chol = torch.linalg.cholesky(gp_covariance(x, length, scale, noise=0))
    f = (chol @ torch.randn(batch, points, 1)).squeeze(-1)
    y = f + noise * torch.randn(batch, points)
    return x, y, parameters


def observation_tokens(x, y):
    """Columns: location, value, observed flag."""
    return torch.stack((x, y, torch.ones_like(x)), dim=-1)


def query_tokens(x):
    return torch.stack((x, torch.zeros_like(x), torch.zeros_like(x)), dim=-1)
