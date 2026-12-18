"""Fit a polynomial reduced field and integrate its local flow."""

from dataclasses import dataclass
from math import ceil, log

import numpy as np
import torch
from ngfield import FunctionalFlow, GalerkinField, integrate_field
from scipy.linalg.lapack import get_lapack_funcs
from torch.nn.functional import linear

from ._polynomials import _BallPolynomials
from ._sampling import sample_unit_ball
from ._validation import compute_device, floating_dtype, positive_integer, positive_real

# Cohen, Davenport and Leviatan (2013): if K <= kappa n / ln n with
# kappa = (3 ln(3/2) - 1) / (2 + 2 r), the sampled Gram matrix G satisfies
# P(||G - I|| > 1/2) <= 2 n^(-r). The recommended sample count uses r = 1.
_STABILITY_CONSTANT = (3 * log(1.5) - 1) / 4


def _stable_sample_count(christoffel_bound, size):
    """Return the least n >= size with n / ln n >= K / kappa."""
    target = christoffel_bound / _STABILITY_CONSTANT
    count = max(size, 3)
    if count / log(count) >= target:
        return count
    estimate = float(max(count, target))
    for _ in range(100):
        estimate = target * log(estimate)
    count = max(count, ceil(estimate) - 2)
    while count / log(count) < target:
        count += 1
    return count


def _compress(blocks):
    """Compress each block with QR, keeping the squared norm of the discarded residual."""
    triangular = transformed = residual = None
    count = 0
    for features, targets in blocks:
        count += len(features)
        if (
            triangular is not None
            and triangular.device.type == "cpu"
            and triangular.shape[0] == triangular.shape[1] >= 512
        ):
            merged = _merge_cpu_qr(triangular, transformed, features, targets)
            if merged is not None:
                triangular, transformed, tail = merged
                residual = residual + tail.square().sum()
                continue
        if triangular is not None:
            features = torch.cat((triangular, features), dim=0)
            targets = torch.cat((transformed, targets), dim=0)
        reflectors, factors = torch.geqrf(features)
        rows = len(factors)
        projected = torch.ormqr(reflectors, factors, targets, transpose=True)
        triangular = reflectors[:rows].triu()
        transformed = projected[:rows]
        tail = projected[rows:].square().sum()
        residual = tail if residual is None else residual + tail
    if triangular is None:
        raise ValueError("Provide at least one sample.")
    return triangular, transformed, residual, count


def _least_squares(blocks):
    """Compress each block with QR before solving the remaining small system."""
    triangular, transformed, _, _ = _compress(blocks)
    return _solution(triangular, transformed)


def _solution(triangular, transformed):
    solution = _solve_reduced(triangular, transformed)
    if not bool(torch.isfinite(solution).all()):
        raise FloatingPointError("The least-squares coefficients must be finite.")
    return solution


def _merge_cpu_qr(triangular, transformed, features, targets):
    """Update a square triangular factor without refactorizing its zero entries."""
    try:
        factor, apply = get_lapack_funcs(("tpqrt", "tpmqrt"), (triangular.numpy(),))
    except ValueError:
        return None
    upper = np.asfortranarray(triangular.numpy())
    top = np.asfortranarray(transformed.numpy())
    bottom = np.array(features.numpy(), order="F", copy=True)
    rhs = np.array(targets.numpy(), order="F", copy=True)
    upper, reflectors, factors, info = factor(0, 64, upper, bottom, overwrite_a=1, overwrite_b=1)
    if info:
        raise RuntimeError(f"The block QR update failed with LAPACK status {info}.")
    top, rhs, info = apply(
        0, reflectors, factors, top, rhs, trans="T", overwrite_a=1, overwrite_b=1
    )
    if info:
        raise RuntimeError(f"The block QR transform failed with LAPACK status {info}.")
    return torch.from_numpy(upper), torch.from_numpy(top), torch.from_numpy(rhs)


def _norm_bound(absolute):
    return absolute.sum(dim=0).amax().sqrt() * absolute.sum(dim=1).amax().sqrt()


def _verified_inverse_bound(triangular):
    # If ||I - R X|| < 1, then R^-1 = X (R X)^-1 and the Neumann bound applies.
    identity = torch.eye(len(triangular), dtype=triangular.dtype, device=triangular.device)
    inverse = torch.linalg.solve_triangular(triangular, identity, upper=True)
    residual = _norm_bound((identity - triangular @ inverse).abs())
    return _norm_bound(inverse.abs()) / torch.where(residual < 0.5, 1 - residual, torch.nan)


def _solve_reduced(triangular, targets):
    # The triangular comparison matrix bounds |R^-1| entrywise by its inverse.
    # Row and column sums give a conservative lower bound for 1/cond_2(R).
    absolute = triangular.abs()
    comparison = -absolute
    comparison.diagonal().neg_()
    ones = torch.ones_like(triangular[:, :1])
    inverse_inf = torch.linalg.solve_triangular(comparison, ones, upper=True).abs().amax()
    inverse_one = torch.linalg.solve_triangular(comparison.T, ones, upper=False).abs().amax()
    norm = _norm_bound(absolute)
    condition_bound = norm * inverse_inf.sqrt() * inverse_one.sqrt()
    margin = 32 * torch.finfo(triangular.dtype).eps * len(triangular)
    if bool(condition_bound * margin < 1):
        return torch.linalg.solve_triangular(triangular, targets, upper=True)
    if triangular.device.type == "cpu" and len(triangular) >= 512:
        condition_bound = norm * _verified_inverse_bound(triangular)
        if bool(condition_bound * margin < 1):
            return torch.linalg.solve_triangular(triangular, targets, upper=True)
    result = torch.linalg.lstsq(triangular.cpu(), targets.cpu(), driver="gelsd")
    if result.rank.item() < triangular.shape[-1]:
        raise ValueError("The sampled polynomial basis is rank deficient. Increase samples.")
    return result.solution.to(triangular.device)


@dataclass(frozen=True)
class Samples:
    """Reduced states and reference Galerkin velocities, both of shape [K, N].

    The states lie in the open ball of the system radius. They may come from
    ``System.sample`` or from any other source, such as reference trajectories.
    """

    states: torch.Tensor
    velocities: torch.Tensor

    def __post_init__(self):
        for name in ("states", "velocities"):
            value = getattr(self, name)
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"{name} must be a torch tensor.")
            if value.ndim != 2 or len(value) < 1:
                raise ValueError(f"{name} must have shape [K,N] with K >= 1.")
            if value.dtype not in (torch.float32, torch.float64):
                raise ValueError(f"{name} must use torch.float32 or torch.float64.")
            if not bool(torch.isfinite(value).all()):
                raise ValueError(f"{name} must be finite.")
        if self.states.shape != self.velocities.shape:
            raise ValueError("states and velocities must have the same shape.")
        if self.states.dtype != self.velocities.dtype:
            raise ValueError("states and velocities must share dtype.")
        if self.states.device != self.velocities.device:
            raise ValueError("states and velocities must share device.")

    def __len__(self):
        return len(self.states)

    @property
    def dimension(self):
        return self.states.shape[-1]

    @property
    def dtype(self):
        return self.states.dtype

    @property
    def device(self):
        return self.states.device


class _PolynomialField:
    def __init__(self, features, coefficients, radius, *, training_rmse=None, sample_count=None):
        self.features = features
        self.dimension = features.dimension
        self.radius = radius
        self.device = coefficients.device
        self.dtype = coefficients.dtype
        self.training_rmse = training_rmse
        self.sample_count = sample_count
        self._bias, self._weight = features.monomial_coefficients(coefficients)
        self._orthogonal_coefficients = None
        if not bool(torch.isfinite(self._bias).all() & torch.isfinite(self._weight).all()):
            self._orthogonal_coefficients = coefficients
            self._bias = self._weight = None

    def _states(self, states):
        if not isinstance(states, torch.Tensor):
            raise TypeError("states must be a torch tensor.")
        if states.ndim < 1 or states.shape[-1] != self.dimension:
            raise ValueError(f"states must have shape [...,{self.dimension}].")
        if states.dtype != self.dtype or states.device != self.device:
            raise ValueError("states and field must share dtype and device.")
        if not bool(torch.isfinite(states).all()):
            raise ValueError("states must be finite.")
        if not bool((torch.linalg.vector_norm(states, dim=-1) < self.radius).all()):
            raise ValueError("states must lie strictly inside the open ball.")

    def __call__(self, states):
        self._states(states)
        return self.radius * self._unit_velocity(states / self.radius)

    def _unit_velocity(self, state):
        if self._orthogonal_coefficients is not None:
            return self.features(state) @ self._orthogonal_coefficients
        return linear(self.features.monomials(state), self._weight, self._bias)

    def _taylor_jets(self, states, highest):
        """Compute derivatives in time by Taylor-series arithmetic on the monomials."""
        if self._orthogonal_coefficients is None:
            return self._polynomial_jets(states, highest)
        return None

    def _polynomial_jets(self, states, highest):
        self._states(states)
        unit = states / self.radius
        # series[l][j] is the j-th Taylor coefficient in time of the degree-(l+1) monomials.
        series = [[unit]]
        for variables, parents in self.features._levels:
            values = unit.index_select(-1, variables) * series[-1][0].index_select(-1, parents)
            series.append([values])
        scale = self.radius
        for order in range(1, highest + 1):
            features = torch.cat([level[-1] for level in series], dim=-1)
            # Coefficient order-1 of the velocity; the derivative is (order-1)! times it.
            velocity = linear(features, self._weight, self._bias if order == 1 else None)
            yield scale * velocity
            if order == highest:
                return
            scale = scale * order
            series[0].append(velocity / order)
            for level, (variables, parents) in enumerate(self.features._levels, start=1):
                previous = series[level - 1]
                # Cauchy product of x_i(t) and the parent monomial.
                values = series[0][0].index_select(-1, variables) * previous[order].index_select(
                    -1, parents
                )
                for index in range(1, order + 1):
                    values = values + series[0][index].index_select(-1, variables) * previous[
                        order - index
                    ].index_select(-1, parents)
                series[level].append(values)


class Flow(FunctionalFlow):
    """Fitted field in Galerkin coordinates and its local function-valued flow."""

    @property
    def feature_count(self):
        return self._dynamics.features.size

    @property
    def degree(self):
        return self._dynamics.features.degree

    @property
    def christoffel_bound(self):
        """Supremum on the unit ball of the sum of squared orthonormal basis functions."""
        return self._dynamics.features.christoffel_bound

    @property
    def training_rmse(self):
        """RMS Euclidean field error on the fitting states, from the QR residual."""
        return self._dynamics.training_rmse

    @property
    def sample_count(self):
        return self._dynamics.sample_count

    def velocity(self, states):
        """Return the fitted velocity at reduced coordinates of shape [...,N]."""
        return self._dynamics(states)

    def solve(self, initial, times, *, step=None, tolerance=None, order=4):
        """Integrate reduced coordinates with the shared NGF Taylor method."""
        return integrate_field(
            self._dynamics,
            initial,
            times,
            step=step,
            tolerance=tolerance,
            order=order,
            radius=self.radius,
        )

    @torch.no_grad()
    def field_rmse(self, states):
        """Return the RMS Euclidean field error on held-out reduced coordinates."""
        predicted = self.velocity(states)
        if states.numel() == 0:
            raise ValueError("Provide at least one held-out state.")
        return ((predicted - self._field(states)).square().sum(dim=-1).mean()).sqrt()


class System:
    """Fix a Galerkin problem and the radius used for fitting and local evolution."""

    def __init__(self, *, basis, weak, radius, quadrature=None):
        self.basis = basis
        self.weak = weak
        self.radius = positive_real(radius, "radius")
        self.quadrature = quadrature

    def recommended_samples(self, degree):
        """Sample count with a stable sampled Gram matrix with probability at least 1 - 2/n."""
        features = _BallPolynomials(
            self.basis.dimension, degree, device=torch.device("cpu"), dtype=torch.float64
        )
        return _stable_sample_count(features.christoffel_bound, features.size)

    def _reference(self, device, dtype):
        typed_radius = torch.tensor(self.radius, dtype=dtype, device="cpu")
        if not bool(torch.isfinite(typed_radius) & (typed_radius > 0)):
            raise ValueError("radius must be representable as a positive finite number in dtype.")
        return GalerkinField(
            basis=self.basis, weak=self.weak, quadrature=self.quadrature, device=device, dtype=dtype
        )

    def _sampled_blocks(self, reference, samples, batch_size, seed):
        generator = torch.Generator(device=reference.device).manual_seed(seed)
        for start in range(0, samples, batch_size):
            unit_states = sample_unit_ball(
                min(batch_size, samples - start),
                reference.dimension,
                generator=generator,
                device=reference.device,
                dtype=reference.dtype,
                radius=self.radius,
            )
            velocities = reference(self.radius * unit_states)
            if not bool(torch.isfinite(velocities).all()):
                raise FloatingPointError("The reference field returned nonfinite targets.")
            yield unit_states, velocities

    @torch.no_grad()
    def sample(self, samples, *, batch_size=4096, seed=0, device="cpu", dtype=None):
        """Draw uniform states in the open ball and their reference Galerkin velocities."""
        samples = positive_integer(samples, "samples")
        batch_size = positive_integer(batch_size, "batch_size")
        seed = positive_integer(seed, "seed", minimum=0)
        reference = self._reference(compute_device(device), floating_dtype(dtype))
        blocks = list(self._sampled_blocks(reference, samples, batch_size, seed))
        states = self.radius * torch.cat([states for states, _ in blocks])
        return Samples(states, torch.cat([velocities for _, velocities in blocks]))

    @torch.no_grad()
    def fit(
        self,
        *,
        degree=2,
        data=None,
        samples=None,
        batch_size=4096,
        seed=None,
        device=None,
        dtype=None,
    ):
        """Fit NGF velocities at sampled states by blockwise least squares."""
        degree = positive_integer(degree, "degree")
        return self._fit((degree,), data, samples, batch_size, seed, device, dtype)[degree]

    @torch.no_grad()
    def fit_degrees(
        self,
        degrees,
        *,
        data=None,
        samples=None,
        batch_size=4096,
        seed=None,
        device=None,
        dtype=None,
    ):
        """Fit every degree from one factorization at the largest degree."""
        degrees = tuple(degrees)
        if not degrees:
            raise ValueError("Provide at least one degree.")
        degrees = tuple(positive_integer(degree, "degree") for degree in degrees)
        return self._fit(degrees, data, samples, batch_size, seed, device, dtype)

    def _fit(self, degrees, data, samples, batch_size, seed, device, dtype):
        degrees = sorted(set(degrees))
        batch_size = positive_integer(batch_size, "batch_size")
        if data is None:
            seed = 0 if seed is None else positive_integer(seed, "seed", minimum=0)
            device = compute_device("cpu" if device is None else device)
            dtype = floating_dtype(dtype)
        else:
            if not isinstance(data, Samples):
                raise TypeError("data must be a Samples instance.")
            if any(value is not None for value in (samples, seed, device, dtype)):
                raise ValueError("With data, samples, seed, device and dtype come from data.")
            device, dtype = data.device, data.dtype
        reference = self._reference(device, dtype)
        features = _BallPolynomials(
            reference.dimension, degrees[-1], device=reference.device, dtype=dtype
        )
        if data is None:
            if samples is None:
                samples = _stable_sample_count(features.christoffel_bound, features.size)
            samples = positive_integer(samples, "samples")
            blocks = (
                (features(unit_states), velocities / self.radius)
                for unit_states, velocities in self._sampled_blocks(
                    reference, samples, batch_size, seed
                )
            )
        else:
            if data.dimension != reference.dimension:
                raise ValueError(f"data must have {reference.dimension} reduced coordinates.")
            norms = torch.linalg.vector_norm(data.states, dim=-1)
            if not bool((norms < self.radius).all()):
                raise ValueError("data states must lie strictly inside the open ball.")
            samples = len(data)
            blocks = (
                (features(states / self.radius), velocities / self.radius)
                for states, velocities in zip(
                    data.states.split(batch_size), data.velocities.split(batch_size)
                )
            )
        if samples < features.size:
            raise ValueError(f"Use at least {features.size} samples for this polynomial basis.")

        triangular, transformed, residual, count = _compress(blocks)
        flows = {}
        for degree in degrees:
            size = features.sizes[degree]
            coefficients = _solution(triangular[:size, :size], transformed[:size])
            # The leading columns are the nested basis of degree at most `degree`.
            square = residual + transformed[size:].square().sum()
            rmse = self.radius * (square / count).sqrt()
            basis = features
            if degree != degrees[-1]:
                basis = _BallPolynomials(
                    reference.dimension, degree, device=reference.device, dtype=dtype
                )
            field = _PolynomialField(
                basis, coefficients, self.radius, training_rmse=rmse, sample_count=count
            )
            flows[degree] = Flow(reference, field, radius=self.radius)
        return flows
