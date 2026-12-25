# Galerkin Least-Squares Flow

GLSF fits a reduced Galerkin vector field from evaluations at sampled states and
integrates the fitted field to obtain a local flow. Numerical Galerkin Field
(NGF) supplies the reference velocities, the physical basis and the Taylor
integrator.

## Reproducibilidad de la tesis de grado de 2026

El capítulo 6 de *Aproximación de operadores de evolución lineales mediante flujos neuronales*
usa estas revisiones. El desarrollo posterior continúa en `main`.

| Referencia | Código original | Revisión |
| --- | --- | --- |
| [39] | GLSF 0.1.0 | [`d9bb1cb`](https://github.com/cmurillos/Galerkin-Least-Squares-Flow/tree/d9bb1cbc9747d45a25ef4ff73836487c4e8817fe) |
| [40] | [Cuaderno del capítulo 6](https://github.com/cmurillos/Galerkin-Least-Squares-Flow/blob/dd2dbd7230957e6398d2f695d540ed3b21f7fa55/experiments/tesis_cap6/GLSF_experimentos_cap6.ipynb) y módulos | [`dd2dbd7`](https://github.com/cmurillos/Galerkin-Least-Squares-Flow/tree/dd2dbd7230957e6398d2f695d540ed3b21f7fa55/experiments/tesis_cap6) |
| [41] | Numerical Galerkin Field | [`9bc9fc5`](https://github.com/cmurillos/Numerical-Galerkin-Field/tree/9bc9fc5cd05fd6d61659d2abe0ad8c1ef7c08936) |

La publicación [Tesis de grado 2026](https://github.com/cmurillos/Galerkin-Least-Squares-Flow/releases/tag/tesis-2026-cap6) incluye el
[ZIP de verificación](https://github.com/cmurillos/Galerkin-Least-Squares-Flow/releases/download/tesis-2026-cap6/tesis-2026-verificacion.zip).
Para verificar los resultados, consulta la [guía de reproducción](reproducibility/tesis-2026/README.md).
El entorno de la tesis instala los dos paquetes desde sus revisiones originales.
La versión del paquete por sí sola no identifica el código de NGF.

## Installation

```bash
python -m pip install -e '.[dev]'
python examples/burgers.py
python examples/burgers.py --dimension 32
python examples/sine_gordon.py
python -m pytest
```

The [Burgers example](examples/burgers.py) builds a weak form, fits a quadratic
field, and compares its held-out velocities and trajectories with NGF. The
[sine-Gordon example](examples/sine_gordon.py) fits degrees one, three and five
of a non-polynomial field from one sample set and reports field and trajectory
errors for each degree.

## Method

For a reduced state \(z\) in the open ball of radius \(R\), let \(x=z/R\).
The reference target is \(G_{N,Q}(Rx)/R\). GLSF fits its components in a common
basis of polynomials of total degree at most \(d\), for any \(d\ge 1\). Each
scalar basis function multiplied by a coordinate vector gives one vector-valued
basis function. The fitted velocity in the original coordinates is scaled by
\(R\). Training requires state and velocity pairs.

The basis is orthonormal for normalized volume on the unit ball. The moments of
that measure are exact,

\[
\frac{1}{|B_N|}\int_{B_N} x^{2\beta}
=\frac{\prod_i (2\beta_i-1)!!}{(N+2)(N+4)\cdots(N+2|\beta|)},
\]

and vanish when an exponent is odd, so the monomial Gram matrix is block
diagonal by exponent parity. A Cholesky factorization of each block, with the
monomials in graded order, gives the orthonormal basis. Its first
\(\binom{N+k}{k}\) functions span the polynomials of degree at most \(k\). The
factorization is computed once in double precision.

The sampled problem is solved by blockwise QR with a shared design for all
output components. The QR transforms the targets using Householder reflectors.
Large CPU blocks can update the existing triangular factor directly.
A triangular solve is used when a condition bound supports it, with a
rank-revealing solve for the other cases. The squared norm of the discarded
residual is accumulated, so each fit reports its training error.

Because the basis is nested, the leading columns of the triangular factor are
the factorization for every lower degree. One factorization at the largest
degree therefore gives the least-squares fits and training errors of all lower
degrees.

## Usage

`System(basis=..., weak=..., radius=...)` fixes the Galerkin problem.
`System.fit(degree=..., samples=..., batch_size=..., seed=...)` returns a fitted
`Flow`. `System.fit_degrees(degrees, ...)` returns a dictionary of flows, one
per degree, from one factorization. Use `velocity(z)` or `solve(z, times)` for
reduced coordinates and `state(u0)` with `evolve(state, times)` for physical
functions. `Flow.training_rmse` is the RMS Euclidean field error on the fitting
states and `Flow.field_rmse(z)` the error on held-out states.

Reference velocities are the expensive part of a fit. `System.sample(samples,
seed=...)` returns `Samples(states, velocities)`, and
`fit(data=samples)` or `fit_degrees(degrees, data=samples)` reuses them for any
degree. `Samples` can also hold states from another source, such as reference
trajectories, provided they lie in the open ball. With data, the sample count,
device and dtype come from the data.

The weak-form functions `sin`, `cos`, `exp`, `tanh`, `log` and `sqrt` are
re-exported from NGF together with `grad` and `inner`.

## Sample count

Let \(K=\sup_{|x|\le 1}\sum_j \varphi_j(x)^2\) for the orthonormal basis
\(\varphi_j\). The sum is radial, so \(K\) is evaluated on a fine radial grid
and reported as `Flow.christoffel_bound`. Following Cohen, Davenport and
Leviatan (2013), \(K\le \kappa\, n/\ln n\) with
\(\kappa=(3\ln(3/2)-1)/(2+2r)\) gives a sampled Gram matrix within \(1/2\) of
the identity with probability at least \(1-2n^{-r}\). When `samples` is
omitted, `fit` uses the least such \(n\) for \(r=1\), which
`System.recommended_samples(degree)` also returns. This is a conservative
sufficient condition; smaller explicit counts are often accurate.

For uniform volume sampling, \(K/m\) stays between about 1.2 and 2.6 for
\(N\ge 4\) and moderate degrees, while it equals \(d+1\) for \(N=1\).

## Size

A fit of degree \(d\) in dimension \(N\) uses \(m=\binom{N+d}{d}\) functions per
output component, and the triangular factor stores \(8m^2\) bytes. Blockwise QR
stores that factor and the current block of `batch_size` rows of \(m\)
features.

| \(N\) | \(d=2\) | \(d=3\) | \(d=4\) | \(d=5\) |
|---|---|---|---|---|
| 8 | 45 | 165 | 495 (2 MB) | 1287 (13 MB) |
| 16 | 153 | 969 (7 MB) | 4845 (179 MB) | 20349 (3.2 GB) |
| 32 | 561 (2 MB) | 6545 (327 MB) | 58905 (26 GB) | — |

The basis includes a constant term. The fitted field defines an autonomous
local flow within the open ball. Its derivatives in time are computed by
Taylor-series arithmetic on the monomials and supplied to the shared NGF Taylor
integrator. NGF controls step acceptance and reports numerical contact with the
boundary. CPU is the default device.

## Provenance

Version 0.1.0 (commit `d9bb1cb`), cited by the thesis, fits degrees one and two.
The unit-ball sampler and project layout are adapted from [Galerkin Neural
Semigroup](https://github.com/cmurillos/Galerkin-Neural-Semigroup/tree/225018362787e12a0d5bafbcd49c145682721991).
GLSF uses the [Apache 2.0 license](LICENSE). Adapted GNS material retains its
[BSD 3-Clause notice](LICENSE-GNS).
