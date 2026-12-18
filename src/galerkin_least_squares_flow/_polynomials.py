"""Polynomial bases orthonormal for normalized volume on the unit ball."""

from itertools import combinations_with_replacement
from math import comb

import numpy as np
import torch
from scipy.linalg import solve_triangular

from ._validation import positive_integer

# A complete basis this large would need a triangular factor of tens of gigabytes.
_MAXIMUM_SIZE = 100_000
_CHRISTOFFEL_GRID = 4097


def _monomial_tree(dimension, degree):
    """Graded exponents and, for each degree k >= 2, the factorization x^a = x_i x^parent.

    A monomial of degree k is a nondecreasing word (i_1, ..., i_k). Its parent drops
    i_1, so every monomial is one coordinate times a monomial of the previous degree.
    """
    exponents = [np.zeros((1, dimension), dtype=np.int64), np.eye(dimension, dtype=np.int64)]
    levels = []
    previous = {(i,): i for i in range(dimension)}
    for degree_k in range(2, degree + 1):
        words = list(combinations_with_replacement(range(dimension), degree_k))
        variables = [word[0] for word in words]
        parents = [previous[word[1:]] for word in words]
        level = np.zeros((len(words), dimension), dtype=np.int64)
        np.add.at(level, (np.repeat(np.arange(len(words)), degree_k), np.ravel(words)), 1)
        exponents.append(level)
        levels.append((variables, parents))
        previous = {word: index for index, word in enumerate(words)}
    return np.concatenate(exponents), levels


def _ball_moments(exponents, dimension):
    """Return the normalized-volume moments of x^a on the unit ball for even exponents."""
    # E[x^(2b)] = prod_i (2 b_i - 1)!! / ((N + 2)(N + 4) ... (N + 2|b|)).
    double_factorial = np.ones(int(exponents.max()) + 1)
    for power in range(2, len(double_factorial), 2):
        double_factorial[power] = double_factorial[power - 2] * (power - 1)
    half = exponents.sum(axis=-1) // 2
    steps = dimension + 2.0 * np.arange(1, int(half.max()) + 1)
    denominator = np.concatenate(([1.0], np.cumprod(steps)))
    return np.prod(double_factorial[exponents], axis=-1) / denominator[half]


class _BallPolynomials:
    """Orthonormal basis of polynomials of total degree at most ``degree`` on the unit ball.

    The monomial Gram matrix is exact and block diagonal by exponent parity. A Cholesky
    factorization in graded order gives an orthonormal basis whose first
    ``sizes[k]`` functions span the polynomials of degree at most k.
    """

    def __init__(self, dimension, degree, *, device, dtype):
        self.dimension = positive_integer(dimension, "dimension")
        self.degree = positive_integer(degree, "degree")
        self.sizes = tuple(comb(self.dimension + k, k) for k in range(self.degree + 1))
        self.size = self.sizes[-1]
        if self.size > _MAXIMUM_SIZE:
            gigabytes = 8 * self.size**2 / 2**30
            raise ValueError(
                f"Degree {self.degree} in dimension {self.dimension} needs {self.size} functions "
                f"and a {gigabytes:.0f} GiB triangular factor. Reduce the degree."
            )
        exponents, levels = _monomial_tree(self.dimension, self.degree)
        self._levels = tuple(
            (
                torch.tensor(variables, dtype=torch.long, device=device),
                torch.tensor(parents, dtype=torch.long, device=device),
            )
            for variables, parents in levels
        )

        blocks = np.unique(exponents % 2, axis=0, return_inverse=True)[1].reshape(-1)
        members = np.argsort(blocks, kind="stable")
        groups = {}
        christoffel = np.zeros(_CHRISTOFFEL_GRID)
        radii = np.linspace(0.0, 1.0, _CHRISTOFFEL_GRID)
        for positions in np.split(members, np.cumsum(np.bincount(blocks))[:-1]):
            block = exponents[positions]
            gram = _ball_moments(block[:, None, :] + block[None, :, :], self.dimension)
            try:
                lower = np.linalg.cholesky(gram)
            except np.linalg.LinAlgError as error:
                raise ValueError(
                    "The monomial Gram matrix is not numerically positive definite. "
                    "Reduce the degree."
                ) from error
            inverse = solve_triangular(lower, np.eye(len(positions)), lower=True)
            group = groups.setdefault(len(positions), ([], []))
            group[0].append(positions)
            group[1].append(inverse)
            # The kernel sum is radial, so it suffices to evaluate it at r e_1.
            pure = block[:, 1:].sum(axis=-1) == 0
            if pure.any():
                values = radii[:, None] ** block[pure, 0] @ inverse[:, pure].T
                christoffel += np.square(values).sum(axis=-1)
        self.christoffel_bound = float(christoffel.max())

        self._groups = tuple(
            (
                torch.tensor(np.stack(positions), dtype=torch.long, device=device),
                torch.tensor(np.stack(inverses), dtype=dtype, device=device),
            )
            for positions, inverses in groups.values()
        )
        flat = torch.cat([positions.reshape(-1) for positions, _ in self._groups])
        self._order = torch.argsort(flat)

    def monomials(self, states):
        """Return the graded monomials of degrees one to ``degree``, shape [..., size - 1]."""
        values = [states]
        for variables, parents in self._levels:
            values.append(states.index_select(-1, variables) * values[-1].index_select(-1, parents))
        return torch.cat(values, dim=-1)

    def __call__(self, states):
        monomials = torch.cat((torch.ones_like(states[..., :1]), self.monomials(states)), dim=-1)
        values = [
            torch.einsum("...bj,bij->...bi", monomials[..., positions], inverse).flatten(-2)
            for positions, inverse in self._groups
        ]
        return torch.cat(values, dim=-1).index_select(-1, self._order)

    def monomial_coefficients(self, coefficients):
        """Convert fitted coefficients once, preserving the polynomial in unit coordinates."""
        values = [
            torch.einsum("bij,bio->bjo", inverse, coefficients[positions]).flatten(0, 1)
            for positions, inverse in self._groups
        ]
        weights = torch.cat(values).index_select(0, self._order)
        return weights[0].contiguous(), weights[1:].T.contiguous()
