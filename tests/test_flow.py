from math import comb, log

import numpy as np
import pytest
import torch
from ngfield import DomainExitError, GalerkinField, integrate_field
from ngfield.evolution import _autodiff_taylor_jets

from galerkin_least_squares_flow import Geometry, Samples, Space, System, sin
from galerkin_least_squares_flow._polynomials import _BallPolynomials
from galerkin_least_squares_flow.flow import (
    _STABILITY_CONSTANT,
    _compress,
    _least_squares,
    _PolynomialField,
    _stable_sample_count,
)


def _ball_cubature(dimension, degree):
    """Product rule for normalized volume, exact for polynomials of degree 2 * degree."""
    nodes, weights = np.polynomial.legendre.leggauss(degree + 2)
    if dimension == 1:
        return nodes[:, None], weights / 2
    angles = 2 * np.pi * np.arange(2 * degree + 2) / (2 * degree + 2)
    circle = np.stack((np.cos(angles), np.sin(angles)), axis=-1)
    if dimension == 2:
        # On the disk, s = r^2 turns normalized area into ds dtheta / (2 pi).
        squared_radii, radial = (nodes + 1) / 2, weights / 2
        points = np.sqrt(squared_radii)[:, None, None] * circle
        point_weights = radial[:, None] / len(angles) * np.ones(len(angles))
        return points.reshape(-1, 2), point_weights.reshape(-1)
    radii, radial = (nodes + 1) / 2, 3 * ((nodes + 1) / 2) ** 2 * weights / 2
    heights, polar = nodes, weights / 2
    sphere = np.concatenate(
        (
            np.sqrt(1 - heights**2)[:, None, None] * circle,
            np.broadcast_to(heights[:, None, None], (len(heights), len(angles), 1)),
        ),
        axis=-1,
    )
    points = radii[:, None, None, None] * sphere
    point_weights = radial[:, None, None] * polar[None, :, None] / len(angles)
    point_weights = point_weights * np.ones((1, 1, len(angles)))
    return points.reshape(-1, 3), point_weights.reshape(-1)


@pytest.mark.parametrize("dimension, degree", [(1, 8), (2, 5), (3, 4)])
def test_features_are_orthonormal_on_the_unit_ball(dimension, degree):
    dtype = torch.float64
    points, weights = (torch.tensor(a, dtype=dtype) for a in _ball_cubature(dimension, degree))
    basis = _BallPolynomials(dimension, degree, device="cpu", dtype=dtype)
    values = basis(points)
    assert basis.size == comb(dimension + degree, degree)
    torch.testing.assert_close(
        values.T @ (weights[:, None] * values), torch.eye(basis.size, dtype=dtype)
    )


def test_lower_degrees_are_the_leading_features():
    generator = torch.Generator().manual_seed(5)
    states = 0.3 * torch.randn(7, 4, dtype=torch.float64, generator=generator)
    highest = _BallPolynomials(4, 4, device="cpu", dtype=torch.float64)
    for degree in range(1, 4):
        lower = _BallPolynomials(4, degree, device="cpu", dtype=torch.float64)
        assert highest.sizes[degree] == lower.size
        torch.testing.assert_close(highest(states)[..., : lower.size], lower(states))


def test_christoffel_bound_is_the_radial_supremum():
    for degree in range(1, 7):
        legendre = _BallPolynomials(1, degree, device="cpu", dtype=torch.float64)
        assert legendre.christoffel_bound == pytest.approx((degree + 1) ** 2, rel=1e-12)
    basis = _BallPolynomials(3, 4, device="cpu", dtype=torch.float64)
    generator = torch.Generator().manual_seed(9)
    directions = torch.randn(16, 3, dtype=torch.float64, generator=generator)
    directions = directions / torch.linalg.vector_norm(directions, dim=-1, keepdim=True)
    torch.testing.assert_close(
        basis(directions).square().sum(dim=-1),
        torch.full((16,), basis.christoffel_bound, dtype=torch.float64),
    )
    interior = directions * torch.rand(16, 1, dtype=torch.float64, generator=generator)
    assert bool((basis(interior).square().sum(dim=-1) <= basis.christoffel_bound).all())


@pytest.mark.parametrize("bound, size", [(1.0, 3), (49.0, 7), (190.0, 153), (1308.0, 969)])
def test_recommended_sample_count_is_the_least_stable_count(bound, size):
    count = _stable_sample_count(bound, size)
    target = bound / _STABILITY_CONSTANT
    assert count >= size
    assert count / log(count) >= target
    assert count == max(size, 3) or (count - 1) / log(count - 1) < target


def test_blockwise_least_squares_matches_one_dense_fit():
    generator = torch.Generator().manual_seed(7)
    features = torch.randn(41, 9, generator=generator, dtype=torch.float64)
    targets = torch.randn(41, 3, generator=generator, dtype=torch.float64)
    fitted = _least_squares(zip(features.split(5), targets.split(5)))
    expected = torch.linalg.lstsq(features, targets, driver="gelsd").solution
    torch.testing.assert_close(fitted, expected, atol=1e-12, rtol=1e-12)


def test_blockwise_fit_rejects_a_rank_deficient_design():
    features = torch.ones(12, 3, dtype=torch.float64)
    with pytest.raises(ValueError, match="rank deficient"):
        _least_squares([(features, features[:, :1])])


@pytest.mark.parametrize("columns, split", [(9, 5), (512, 520)])
def test_compressed_residual_and_leading_solves_match_dense_fits(columns, split):
    generator = torch.Generator().manual_seed(71)
    rows = columns + 133
    features = torch.randn(rows, columns, generator=generator, dtype=torch.float64)
    targets = torch.randn(rows, 4, generator=generator, dtype=torch.float64)
    triangular, transformed, residual, count = _compress(
        zip(features.split(split), targets.split(split))
    )
    assert count == rows
    for size in (columns // 3, columns):
        solution = torch.linalg.solve_triangular(
            triangular[:size, :size], transformed[:size], upper=True
        )
        expected = torch.linalg.lstsq(features[:, :size], targets, driver="gelsd").solution
        torch.testing.assert_close(solution, expected, atol=2e-12, rtol=2e-12)
        square = residual + transformed[size:].square().sum()
        direct = (features[:, :size] @ expected - targets).square().sum()
        torch.testing.assert_close(square, direct, atol=1e-9, rtol=1e-11)


@pytest.mark.parametrize("degree", [1, 2, 3, 4])
def test_monomial_velocity_and_taylor_jets_match_original_field(degree):
    generator = torch.Generator().manual_seed(27)
    features = _BallPolynomials(3, degree, device="cpu", dtype=torch.float64)
    coefficients = torch.randn(features.size, 3, dtype=torch.float64, generator=generator)
    field = _PolynomialField(features, coefficients, radius=1.7)
    states = torch.randn(2, 2, 3, dtype=torch.float64, generator=generator) * 0.12
    states.requires_grad_()

    def original(z):
        return field.radius * (features(z / field.radius) @ coefficients)

    torch.testing.assert_close(field(states), original(states))
    actual = tuple(field._taylor_jets(states, 5))
    expected = tuple(_autodiff_taylor_jets(original, states, 5))
    for computed, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(computed, reference, atol=2e-10, rtol=2e-12)
    actual_grad = torch.autograd.grad(actual[-1].sum(), states)[0]
    expected_grad = torch.autograd.grad(expected[-1].sum(), states)[0]
    torch.testing.assert_close(actual_grad, expected_grad)


def test_specialized_taylor_path_preserves_boundary_contact():
    features = _BallPolynomials(1, 1, device="cpu", dtype=torch.float64)
    field = _PolynomialField(features, torch.tensor([[1.0], [0.0]], dtype=torch.float64), 1.0)
    initial = torch.tensor([0.9], dtype=torch.float64)
    times = torch.tensor([0.0, 0.05, 0.2], dtype=torch.float64)
    with pytest.raises(DomainExitError) as caught:
        integrate_field(field, initial, times, step=0.2, radius=field.radius)
    assert caught.value.exit_time == pytest.approx(0.1)
    torch.testing.assert_close(caught.value.completed_times, times[:2])


def _interval_problem(weak):
    geometry = Geometry(vertices=[[0.0], [0.5], [1.0]], simplices=[[0, 1], [1, 2]])
    basis = Space(geometry=geometry, components=1).basis("polynomial", size=2)
    return basis, System(basis=basis, weak=weak, radius=2.5, quadrature=8)


@pytest.mark.parametrize("degree, power", [(1, 1), (2, 2), (3, 3), (4, 4)])
def test_fit_matches_galerkin_field_and_flow(degree, power):
    def weak(u, v, dx, ds):
        return -(u[0] ** power) * v[0] * dx

    basis, problem = _interval_problem(weak)
    flow = problem.fit(degree=degree, samples=40, batch_size=7, seed=12)
    reference = GalerkinField(basis=basis, weak=weak, quadrature=8)
    z = torch.tensor([[[0.2, -0.1], [-0.4, 0.3]]], dtype=flow.dtype)
    torch.testing.assert_close(flow.velocity(z), reference(z), atol=2e-11, rtol=2e-12)
    torch.testing.assert_close(
        torch.func.jacrev(flow.velocity)(z[0, 0]),
        torch.func.jacrev(reference)(z[0, 0]),
        atol=2e-11,
        rtol=2e-12,
    )
    times = torch.tensor([0.0, 0.03, 0.07], dtype=flow.dtype)
    path = flow.evolve(flow.from_coefficients(z), times, step=0.02)
    expected = reference.solve(z, times, step=0.02, radius=flow.radius)
    torch.testing.assert_close(path.coefficients(), expected, atol=2e-11, rtol=2e-12)
    assert flow.field_rmse(z).item() < 2e-11
    assert flow.training_rmse.item() < 2e-10
    assert flow.sample_count == 40
    with pytest.raises(ValueError, match="open ball"):
        flow.velocity(torch.tensor([2.5, 0.0], dtype=flow.dtype))
    with pytest.raises(ValueError, match="samples"):
        problem.fit(degree=degree, samples=2)


def test_nested_fits_reuse_one_factorization_and_report_training_error():
    def weak(u, v, dx, ds):
        return -sin(u[0]) * v[0] * dx

    _, problem = _interval_problem(weak)
    data = problem.sample(600, batch_size=128, seed=3)
    assert isinstance(data, Samples) and len(data) == 600
    flows = problem.fit_degrees([5, 1, 3, 7], data=data, batch_size=97)
    assert tuple(flows) == (1, 3, 5, 7)
    held_out = torch.tensor([[0.4, -1.1], [1.5, 0.2], [-0.3, 0.9]], dtype=torch.float64)
    errors = []
    for degree, flow in flows.items():
        single = problem.fit(degree=degree, data=data)
        torch.testing.assert_close(flow.velocity(held_out), single.velocity(held_out))
        residual = flow.velocity(data.states) - data.velocities
        torch.testing.assert_close(flow.training_rmse, residual.square().sum(dim=-1).mean().sqrt())
        errors.append(flow.field_rmse(held_out).item())
    assert all(later < 0.3 * earlier for earlier, later in zip(errors, errors[1:]))


def test_fitting_from_samples_matches_streamed_sampling():
    def weak(u, v, dx, ds):
        return -(u[0] ** 3) * v[0] * dx

    _, problem = _interval_problem(weak)
    data = problem.sample(50, batch_size=16, seed=4)
    streamed = problem.fit(degree=2, samples=50, batch_size=16, seed=4)
    stored = problem.fit(degree=2, data=data)
    torch.testing.assert_close(stored.velocity(data.states), streamed.velocity(data.states))
    with pytest.raises(ValueError, match="come from data"):
        problem.fit(degree=2, data=data, seed=4)
    with pytest.raises(ValueError, match="reduced coordinates"):
        problem.fit(degree=1, data=Samples(data.states[:, :1], data.velocities[:, :1]))
    with pytest.raises(ValueError, match="open ball"):
        problem.fit(degree=1, data=Samples(2 * data.states, data.velocities))


def test_default_sample_count_follows_the_stability_rule():
    def weak(u, v, dx, ds):
        return -u[0] * v[0] * dx

    _, problem = _interval_problem(weak)
    count = problem.recommended_samples(1)
    basis = _BallPolynomials(2, 1, device="cpu", dtype=torch.float64)
    assert count == _stable_sample_count(basis.christoffel_bound, basis.size)
    flow = problem.fit(degree=1, batch_size=1024)
    assert flow.sample_count == count
    assert flow.christoffel_bound == pytest.approx(basis.christoffel_bound)
