"""Fit several degrees of a reduced sine-Gordon field from one sample set."""

import argparse

import torch
from ngfield import GalerkinField

from galerkin_least_squares_flow import Geometry, Space, System, ZeroTrace, grad, inner, sin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", type=int, default=4, help="Laplacian modes per component")
    parser.add_argument("--samples", type=int, default=20_000)
    arguments = parser.parse_args()
    modes = arguments.modes
    cells = max(64, 16 * modes)
    vertices = [[i / cells] for i in range(cells + 1)]
    simplices = [[i, i + 1] for i in range(cells)]
    geometry = Geometry(vertices=vertices, simplices=simplices)
    restrictions = [ZeroTrace(component=k, boundary="all") for k in (0, 1)]
    space = Space(geometry=geometry, components=2, restrictions=restrictions)
    basis = space.basis("laplacian", size=2 * modes, component_sizes=(modes, modes))

    # u_tt = u_xx - sin(u) on (0, 1) as the first-order system (u, u_t).
    def weak(u, v, dx, ds):
        return (u[1] * v[0] - inner(grad(u[0]), grad(v[1])) - sin(u[0]) * v[1]) * dx

    problem = System(basis=basis, weak=weak, radius=3.0, quadrature=6)
    data = problem.sample(arguments.samples, seed=7)
    flows = problem.fit_degrees((1, 3, 5), data=data)
    held_out = problem.sample(512, seed=11)

    def initial_profile(x):
        u = torch.exp(-(((x[:, :1] - 0.4) / 0.15) ** 2)) * torch.sin(torch.pi * x[:, :1])
        return torch.cat((u, torch.zeros_like(u)), dim=1)

    z0 = flows[1].state(initial_profile).coefficients()
    times = torch.linspace(0, 1, 11, dtype=data.dtype)
    reference = GalerkinField(basis=basis, weak=weak, quadrature=6, dtype=data.dtype)
    reference_path = reference.solve(z0, times, step=0.01, radius=problem.radius)
    scale = torch.linalg.vector_norm(reference_path, dim=-1).max()
    velocity_scale = held_out.velocities.square().sum(dim=-1).mean().sqrt()

    print(f"Reduced dimension: {2 * modes}")
    print(f"Samples: {len(data)} (stability rule at degree 5: {problem.recommended_samples(5)})")
    print(
        f"Christoffel ratio K/m at degree 5: {flows[5].christoffel_bound / flows[5].feature_count:.3f}"
    )
    print("degree  features  relative field error  relative trajectory error")
    for degree, flow in flows.items():
        path = flow.solve(z0, times, step=0.01)
        error = torch.linalg.vector_norm(path - reference_path, dim=-1).max() / scale
        field_error = flow.field_rmse(held_out.states) / velocity_scale
        print(f"{degree:6d}  {flow.feature_count:8d}  {field_error:20.3e}  {error:25.3e}")


if __name__ == "__main__":
    main()
