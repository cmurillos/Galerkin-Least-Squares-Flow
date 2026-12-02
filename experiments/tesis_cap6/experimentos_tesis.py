"""Experimentos del capítulo 6 del trabajo de grado: GLSF frente a NGF.

Ecuaciones
    lineales    : calor 1D y onda 1D            (grado 1 reproduce el campo)
    no lineales : KdV 1D y Navier--Stokes 2D    (grado 2 reproduce el campo)

Código de referencia
    GLSF  github.com/cmurillos/Galerkin-Least-Squares-Flow   @ d9bb1cb
    NGF   github.com/cmurillos/Numerical-Galerkin-Field      @ 9bc9fc5 (fijado por GLSF)

Cada experimento es una "unidad" con nombre propio que se guarda en disco apenas
termina (archivo .pkl). Si el archivo ya existe, la unidad no se recalcula: así el
cuaderno puede interrumpirse y retomarse sin perder lo hecho.
"""

import json
import math
import os
import pickle
import time

import numpy as np
import torch
from ngfield import (
    CallableBasis,
    DomainExitError,
    GalerkinField,
    SimplicialDomain,
    Space,
    ZeroTrace,
    grad,
    inner,
)
from galerkin_least_squares_flow import System
from galerkin_least_squares_flow._sampling import sample_unit_ball

DTYPE = torch.float64
torch.set_default_dtype(DTYPE)
TOLERANCE = 1e-8  # tolerancia del integrador de Taylor (la misma para NGF y GLSF)


# ---------------------------------------------------------------------------
# Almacenamiento incremental
# ---------------------------------------------------------------------------

class Store:
    """Guarda cada unidad en <raiz>/datos/<nombre>.pkl y lleva un registro."""

    def __init__(self, root):
        self.root = root
        self.data = os.path.join(root, "datos")
        self.figures = os.path.join(root, "figuras")
        os.makedirs(self.data, exist_ok=True)
        os.makedirs(self.figures, exist_ok=True)

    def path(self, name):
        return os.path.join(self.data, f"{name}.pkl")

    def has(self, name):
        return os.path.exists(self.path(name))

    def load(self, name):
        with open(self.path(name), "rb") as handle:
            return pickle.load(handle)

    def save(self, name, value):
        temporary = self.path(name) + ".tmp"
        with open(temporary, "wb") as handle:
            pickle.dump(value, handle)
        os.replace(temporary, self.path(name))  # escritura atómica
        with open(os.path.join(self.root, "registro.txt"), "a") as log:
            log.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {name}\n")

    def run(self, name, function):
        """Devuelve la unidad guardada o la calcula, la guarda y la devuelve."""
        if self.has(name):
            print(f"  [guardado] {name}")
            return self.load(name)
        start = time.perf_counter()
        value = function()
        self.save(name, value)
        print(f"  [nuevo]    {name}  ({time.perf_counter() - start:.1f} s)")
        return value

    def summary(self, name, value):
        with open(os.path.join(self.root, f"{name}.json"), "w") as handle:
            json.dump(value, handle, indent=2, default=float)


# ---------------------------------------------------------------------------
# Mallas
# ---------------------------------------------------------------------------

def interval_mesh(length, cells):
    vertices = np.linspace(0.0, length, cells + 1)[:, None]
    simplices = np.column_stack((np.arange(cells), np.arange(1, cells + 1)))
    return SimplicialDomain(vertices, simplices)


def rectangle_mesh(lx, ly, nx, ny):
    xs, ys = np.linspace(0.0, lx, nx + 1), np.linspace(0.0, ly, ny + 1)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    vertices = np.column_stack((X.ravel(), Y.ravel()))
    index = lambda i, j: i * (ny + 1) + j
    simplices = []
    for i in range(nx):
        for j in range(ny):
            a, b, c, d = index(i, j), index(i + 1, j), index(i + 1, j + 1), index(i, j + 1)
            simplices += [[a, b, c], [a, c, d]]
    return SimplicialDomain(vertices, np.asarray(simplices))


# ---------------------------------------------------------------------------
# Bases de Fourier: sin modo constante (KdV) y de divergencia nula (Navier--Stokes)
# ---------------------------------------------------------------------------

def fourier_1d_source(length, modes):
    """cos(kx), sin(kx) para k = 1..modes; dimensión 2*modes; forma de valor (1,).
    Las derivadas (orden 1 y 2) se dan en forma cerrada."""
    k = torch.arange(1, modes + 1, dtype=DTYPE) * (2 * math.pi / length)

    def table(x, order):
        kk = k.to(dtype=x.dtype)
        phase = x[:, :1] * kk[None, :]
        c, s = torch.cos(phase), torch.sin(phase)
        if order == 0:
            pair = (c, s)
        elif order == 1:
            pair = (-kk * s, kk * c)
        else:
            pair = (-kk ** 2 * c, -kk ** 2 * s)
        columns = torch.stack(pair, dim=-1).reshape(len(x), -1)  # [Q, N]
        return columns.reshape(len(x), -1, 1, *([1] * order))   # [Q, N, 1, (1,)*order]

    return CallableBasis(lambda x: table(x, 0), dimension=2 * modes, value_shape=(1,),
                         derivatives={1: lambda x: table(x, 1), 2: lambda x: table(x, 2)})


def divergence_free_wavevectors(lx, ly, count):
    """Los primeros `count` vectores de onda de un semiplano, ordenados por |k|."""
    candidates = []
    span = int(math.ceil(math.sqrt(count))) + 3
    for p in range(-span, span + 1):
        for q in range(-span, span + 1):
            if (p, q) == (0, 0) or p < 0 or (p == 0 and q < 0):
                continue
            kx, ky = 2 * math.pi * p / lx, 2 * math.pi * q / ly
            candidates.append((round(kx * kx + ky * ky, 12), p, q, kx, ky))
    candidates.sort()
    return np.asarray([(c[3], c[4]) for c in candidates[:count]])


def divergence_free_source(lx, ly, dimension):
    """a_k cos(k.x) y a_k sin(k.x) con a_k = (-k_y, k_x)/|k|; forma de valor (2,).
    Las derivadas (orden 1 y 2) se dan en forma cerrada."""
    if dimension % 2:
        raise ValueError("La dimensión de la base de Navier--Stokes debe ser par.")
    kvec = torch.as_tensor(divergence_free_wavevectors(lx, ly, dimension // 2), dtype=DTYPE)
    norms = torch.linalg.vector_norm(kvec, dim=1)
    direction = torch.stack((-kvec[:, 1], kvec[:, 0]), dim=1) / norms[:, None]
    K = kvec.repeat_interleave(2, dim=0)        # [N, 2] vector de onda de cada modo
    A = direction.repeat_interleave(2, dim=0)   # [N, 2] dirección de cada modo

    def table(x, order):
        KK, AA = K.to(dtype=x.dtype), A.to(dtype=x.dtype)
        phase = x @ kvec.to(dtype=x.dtype).T
        c, s = torch.cos(phase), torch.sin(phase)
        if order == 0:
            pair = (c, s)
        elif order == 1:
            pair = (-s, c)
        else:
            pair = (-c, -s)
        trig = torch.stack(pair, dim=-1).reshape(len(x), -1)    # [Q, N]
        out = trig[:, :, None] * AA[None, :, :]                 # [Q, N, 2]
        for _ in range(order):                                  # un factor k_j por derivada
            out = out[..., None] * KK.reshape(1, -1, *([1] * (out.ndim - 2)), 2)
        return out

    return CallableBasis(lambda x: table(x, 0), dimension=dimension, value_shape=(2,),
                         derivatives={1: lambda x: table(x, 1), 2: lambda x: table(x, 2)})


# ---------------------------------------------------------------------------
# Problemas
# ---------------------------------------------------------------------------

class Problem:
    """Base, forma débil, datos iniciales y parámetros de una ecuación."""

    def __init__(self, name, label, basis, weak, final_time, initial_data, quadrature,
                 plot_points, norm_nonincreasing, batch_size):
        self.name, self.label, self.basis, self.weak = name, label, basis, weak
        self.final_time, self.initial_data = final_time, initial_data
        self.quadrature, self.plot_points = quadrature, plot_points
        self.norm_nonincreasing = norm_nonincreasing  # ||z(t)|| <= ||z(0)|| (calor, KdV, NS)
        self.batch_size = batch_size
        start = time.perf_counter()
        self.field = GalerkinField(basis=basis, weak=weak, quadrature=quadrature, dtype=DTYPE)
        self.build_seconds = time.perf_counter() - start
        self.grid_shape = None

    @property
    def dimension(self):
        return self.basis.dimension

    def coordinates(self):
        """Coordenadas de Galerkin de los datos iniciales, apiladas [casos, N]."""
        return torch.stack([self.field.project(f, quadrature=self.quadrature)
                            for f in self.initial_data])

    def system(self, radius):
        return System(basis=self.basis, weak=self.weak, radius=radius, quadrature=self.quadrature)


def heat_problem(dimension, cells=256, kappa=0.02):
    """u_t = kappa u_xx en (0,1), u = 0 en los extremos."""
    geometry = interval_mesh(1.0, cells)
    V = Space(geometry=geometry, components=1, restrictions=[ZeroTrace(component=0, boundary="all")])
    basis = V.basis("laplacian", size=dimension, degree=2)

    def weak(u, v, dx, ds):
        return -kappa * inner(grad(u[0]), grad(v[0])) * dx

    def bump(center, width, amplitude):
        return lambda x: (amplitude * torch.exp(-((x[:, :1] - center) / width) ** 2)
                          * torch.sin(math.pi * x[:, :1]))

    data = [bump(0.30, 0.08, 1.0), bump(0.55, 0.12, 0.8), bump(0.70, 0.06, 1.2)]
    points = torch.linspace(0, 1, 401)[:, None]
    return Problem("calor", "Calor 1D", basis, weak, 0.5, data, 6, points, True, 2048)


def wave_problem(dimension, cells=256, speed=1.0):
    """u_tt = c^2 u_xx en (0,1) como sistema (u, u_t), ambos nulos en los extremos."""
    if dimension % 2:
        raise ValueError("La onda usa dos componentes: la dimensión debe ser par.")
    geometry = interval_mesh(1.0, cells)
    V = Space(geometry=geometry, components=2, restrictions=[
        ZeroTrace(component=0, boundary="all"), ZeroTrace(component=1, boundary="all")])
    basis = V.basis("laplacian", size=dimension, component_sizes=(dimension // 2, dimension // 2),
                    degree=2)

    def weak(u, v, dx, ds):
        return (u[1] * v[0] - speed ** 2 * inner(grad(u[0]), grad(v[1]))) * dx

    def pulse(center, width, amplitude):
        def f(x):
            u = (amplitude * torch.exp(-((x[:, :1] - center) / width) ** 2)
                 * torch.sin(math.pi * x[:, :1]))
            return torch.cat((u, torch.zeros_like(u)), dim=1)
        return f

    data = [pulse(0.30, 0.08, 1.0), pulse(0.50, 0.12, 0.8), pulse(0.65, 0.10, 1.2)]
    points = torch.linspace(0, 1, 401)[:, None]
    return Problem("onda", "Onda 1D", basis, weak, 2.0, data, 6, points, False, 2048)


def kdv_problem(dimension, cells=512, dispersion=0.008):
    """u_t + 6 u u_x + delta u_xxx = 0 en el toro [0, 2pi). Forma débil:
    d/dt <u, v> = <3 u^2, v_x> - delta <u_x, v_xx>."""
    if dimension % 2:
        raise ValueError("KdV usa pares coseno/seno: la dimensión debe ser par.")
    length = 2 * math.pi
    geometry = interval_mesh(length, cells)
    V = Space(geometry=geometry, components=1)
    basis = V.basis("custom", source=fourier_1d_source(length, dimension // 2),
                    quadrature_order=8, validation_order=8)

    def weak(u, v, dx, ds):
        ux, vx = grad(u[0])[0], grad(v[0])[0]
        vxx = grad(grad(v[0])[0])[0]
        return (3 * u[0] ** 2 * vx - dispersion * ux * vxx) * dx

    def pulse(center, width, amplitude):
        def f(x):
            s = 0.0
            for shift in (-length, 0.0, length):
                s = s + amplitude / torch.cosh((x[:, :1] - center - shift) / width) ** 2
            return s - 2 * amplitude * width / length  # media nula
        return f

    data = [pulse(2.0, 0.30, 0.20), pulse(3.2, 0.40, 0.12), pulse(4.5, 0.25, 0.25)]
    points = torch.linspace(0, length, 513)[:-1, None]
    return Problem("kdv", "KdV", basis, weak, 4.0, data, 8, points, True, 2048)


def navier_stokes_problem(dimension, nx=32, ny=24, viscosity=0.004):
    """Navier--Stokes incompresible 2D en velocidad, toro [0,2pi) x [0,3pi/2).
    Con base de divergencia nula la presión no aparece:
    d/dt <u, v> = -<(u . grad) u, v> - nu <grad u, grad v>."""
    lx, ly = 2 * math.pi, 1.5 * math.pi
    geometry = rectangle_mesh(lx, ly, nx, ny)
    V = Space(geometry=geometry, components=2)
    basis = V.basis("custom", source=divergence_free_source(lx, ly, dimension),
                    quadrature_order=8, validation_order=8)

    def weak(u, v, dx, ds):
        g0, g1 = grad(u[0]), grad(u[1])
        advection0 = u[0] * g0[0] + u[1] * g0[1]
        advection1 = u[0] * g1[0] + u[1] * g1[1]
        diffusion = inner(g0, grad(v[0])) + inner(g1, grad(v[1]))
        return (-(advection0 * v[0] + advection1 * v[1]) - viscosity * diffusion) * dx

    def vortex_pair(c1, c2, strength, sigma):
        """u = (d_y psi, -d_x psi), psi = suma periódica de dos gaussianas de signo opuesto."""
        def f(x):
            ux = torch.zeros(len(x), dtype=x.dtype)
            uy = torch.zeros(len(x), dtype=x.dtype)
            for (cx, cy), s in ((c1, 1.0), (c2, -1.0)):
                for sx in (-lx, 0.0, lx):
                    for sy in (-ly, 0.0, ly):
                        rx, ry = x[:, 0] - cx - sx, x[:, 1] - cy - sy
                        g = s * strength * torch.exp(-(rx ** 2 + ry ** 2) / sigma ** 2)
                        ux = ux - 2 * ry / sigma ** 2 * g
                        uy = uy + 2 * rx / sigma ** 2 * g
            return torch.stack((ux, uy), dim=1)
        return f

    data = [vortex_pair((2.6, 2.4), (3.7, 2.4), 1.6, 0.65),
            vortex_pair((2.8, 2.0), (3.5, 2.9), 1.6, 0.65),
            vortex_pair((3.1, 1.9), (3.1, 3.0), 1.8, 0.60)]
    gx, gy = torch.linspace(0, lx, 97)[:-1], torch.linspace(0, ly, 73)[:-1]
    X, Y = torch.meshgrid(gx, gy, indexing="ij")
    points = torch.stack((X.ravel(), Y.ravel()), dim=1)
    problem = Problem("ns", "Navier--Stokes 2D", basis, weak, 8.0, data, 8, points, True, 128)
    problem.grid_shape = (len(gx), len(gy))
    problem.extent = (0.0, lx, 0.0, ly)
    return problem


BUILDERS = {"calor": heat_problem, "onda": wave_problem, "kdv": kdv_problem,
            "ns": navier_stokes_problem}
LINEAR = ("calor", "onda")


# ---------------------------------------------------------------------------
# Utilidades numéricas
# ---------------------------------------------------------------------------

def in_chunks(function, states, chunk):
    with torch.no_grad():
        return torch.cat([function(states[i:i + chunk]) for i in range(0, len(states), chunk)])


def held_out_states(dimension, radius, count, seed):
    generator = torch.Generator().manual_seed(seed)
    unit = sample_unit_ball(count, dimension, generator=generator, device=torch.device("cpu"),
                            dtype=DTYPE, radius=radius)
    return radius * unit


def timed(function, repeats=1):
    times, result = [], None
    for _ in range(repeats):
        start = time.perf_counter()
        result = function()
        times.append(time.perf_counter() - start)
    return result, float(np.median(times))


def solve_partial(solver, z0, times):
    """Resuelve y, si la trayectoria toca la frontera de la bola, conserva lo completado
    y rellena con NaN. Devuelve (trayectoria [T, N], tiempo de salida o None)."""
    try:
        return solver(z0, times), None
    except DomainExitError as error:
        done = error.completed_states
        padded = torch.full((len(times), len(z0)), float("nan"), dtype=z0.dtype)
        padded[: len(done)] = done
        return padded, float(times[len(done) - 1])


def initial_radius(problem, factor=1.5):
    """R = factor * max ||z(0)||. Se usa en el barrido en N, donde no hay trayectorias."""
    return float(factor * torch.linalg.vector_norm(problem.coordinates(), dim=1).max())


def fit(problem, radius, degree, samples, seed=0):
    system = problem.system(radius)
    flow, seconds = timed(lambda: system.fit(degree=degree, samples=samples,
                                             batch_size=min(samples, problem.batch_size),
                                             seed=seed, dtype=DTYPE))
    return flow, seconds


def feature_count(dimension, degree):
    return math.comb(dimension + degree, degree)


def field_errors(flow, problem, test):
    chunk = problem.batch_size
    predicted = in_chunks(flow.velocity, test, 4096)
    reference = in_chunks(flow._field, test, chunk)
    error = (predicted - reference).square().sum(dim=-1).mean().sqrt()
    scale = reference.square().sum(dim=-1).mean().sqrt()
    return float(error / scale), float(error), float(scale)


# ---------------------------------------------------------------------------
# Unidades de experimento
# ---------------------------------------------------------------------------

def unit_base(problem, outputs=81, factor=1.5):
    """Trayectorias de referencia NGF de los datos iniciales (con su tiempo de cálculo)
    y radio de la bola R = factor * max ||z(t)|| sobre todas ellas."""
    times = torch.linspace(0, problem.final_time, outputs)
    z0s = problem.coordinates()
    Z, seconds = [], []
    for z0 in z0s:
        trajectory, elapsed = timed(lambda: problem.field.solve(z0, times, tolerance=TOLERANCE))
        Z.append(trajectory.numpy())
        seconds.append(elapsed)
    Z = np.stack(Z)
    radius = float(factor * np.linalg.norm(Z, axis=2).max())
    return {"radius": radius, "times": times.numpy(), "Z": Z, "ngf_seconds": np.asarray(seconds),
            "z0_norms": torch.linalg.vector_norm(z0s, dim=1).numpy(),
            "dimension": problem.dimension, "build_seconds": problem.build_seconds,
            "quadrature_points": problem.field.quadrature_size, "label": problem.label}


def unit_samples(problem, radius, degree, factors, seed=0, test_count=512):
    """Error relativo del campo frente al número de estados n >= número de funciones."""
    features = feature_count(problem.dimension, degree)
    test = held_out_states(problem.dimension, radius, test_count, seed + 1000)
    rows = []
    for factor in factors:
        n = int(math.ceil(factor * features))
        flow, seconds = fit(problem, radius, degree, n, seed)
        relative, absolute, scale = field_errors(flow, problem, test)
        rows.append((n, relative, absolute, seconds))
    rows = np.asarray(rows)
    return {"n": rows[:, 0], "relative_error": rows[:, 1], "absolute_error": rows[:, 2],
            "fit_seconds": rows[:, 3], "features": features, "factors": np.asarray(factors),
            "radius": radius, "dimension": problem.dimension, "degree": degree}


def unit_radial(flow, problem, levels=34, directions=128, seed=7, test_count=512):
    """Error medio del campo sobre esferas de radio r = s R, s en [0, 0.99],
    dividido por la escala RMS del campo en toda la bola."""
    radius = flow.radius
    test = held_out_states(problem.dimension, radius, test_count, seed + 2000)
    _, _, scale = field_errors(flow, problem, test)
    generator = torch.Generator().manual_seed(seed)
    xi = torch.randn(directions, problem.dimension, generator=generator)
    xi = xi / torch.linalg.vector_norm(xi, dim=1, keepdim=True)
    fractions = np.linspace(0.0, 0.99, levels)
    absolute = []
    for s in fractions:
        states = s * radius * xi
        predicted = in_chunks(flow.velocity, states, 4096)
        reference = in_chunks(flow._field, states, problem.batch_size)
        absolute.append(float(torch.linalg.vector_norm(predicted - reference, dim=1).mean()))
    absolute = np.asarray(absolute)
    return {"fraction": fractions, "absolute_error": absolute, "relative_error": absolute / scale,
            "scale": scale, "radius": radius}


def unit_trajectories(flow, problem, base, snapshot_times=(0.0, 0.25, 0.5, 1.0)):
    """Trayectorias GLSF, error temporal frente a NGF y perfiles para las figuras."""
    times = torch.as_tensor(base["times"])
    Z = torch.as_tensor(base["Z"])
    z0s = Z[:, 0]
    Ys, exits = [], []
    for z0 in z0s:
        Y, exit_time = solve_partial(lambda z, t: flow.solve(z, t, tolerance=TOLERANCE), z0, times)
        Ys.append(Y)
        exits.append(exit_time)
    Y = torch.stack(Ys)
    error = (torch.linalg.vector_norm(Y - Z, dim=2)
             / torch.linalg.vector_norm(z0s, dim=1)[:, None]).numpy()
    index = [int(round(s * (len(times) - 1))) for s in snapshot_times]
    frames = {"times": base["times"][index]}
    for key, coordinates in (("ngf", Z[0]), ("glsf", Y[0])):
        frames[key] = snapshots(problem, coordinates, index)
    return {"times": base["times"], "Y": Y.numpy(), "error": error, "exit_times": exits,
            "frames": frames, "points": problem.plot_points.numpy(),
            "grid_shape": problem.grid_shape, "extent": getattr(problem, "extent", None)}


def snapshots(problem, coordinates, index):
    """Perfil u (problemas 1D) o vorticidad (Navier--Stokes) en los índices pedidos."""
    with torch.no_grad():
        Z = torch.as_tensor(coordinates)[list(index)]
        if torch.isnan(Z).any():
            Z = torch.nan_to_num(Z, nan=0.0)
        if problem.name != "ns":
            return problem.field.reconstruct(Z, problem.plot_points)[..., 0].numpy()
        frames = []
        for z in Z:
            g = problem.field.grad(z, problem.plot_points)  # [P, componente, derivada]
            frames.append((g[:, 1, 0] - g[:, 0, 1]).reshape(problem.grid_shape).numpy())
        return np.stack(frames)


def unit_cost(flow, problem, base, fit_seconds, build_seconds, repeats=3, batch=256):
    """Preparación p, tiempo por trayectoria tau, umbral q* y coste por evaluación.
    tau_NGF es el tiempo medio de las trayectorias de referencia (misma tolerancia)."""
    times = torch.as_tensor(base["times"])
    z0s = torch.as_tensor(base["Z"])[:, 0]
    tau_glsf = []
    for z0 in z0s:
        _, elapsed = timed(lambda: solve_partial(
            lambda z, t: flow.solve(z, t, tolerance=TOLERANCE), z0, times), repeats)
        tau_glsf.append(elapsed)
    tau_ngf, tau_glsf = float(np.mean(base["ngf_seconds"])), float(np.mean(tau_glsf))
    # El ajuste reconstruye internamente las tablas del campo NGF; ese coste lo paga
    # también NGF, así que la preparación propia de GLSF es el ajuste menos la construcción.
    preparation = max(fit_seconds - build_seconds, 0.0)
    q_star = (max(1, math.ceil(preparation / (tau_ngf - tau_glsf))) if tau_glsf < tau_ngf
              else math.inf)
    states = held_out_states(problem.dimension, flow.radius, batch, 99)
    _, eval_ngf = timed(lambda: in_chunks(flow._field, states, problem.batch_size), repeats)
    _, eval_glsf = timed(lambda: in_chunks(flow.velocity, states, 4096), repeats)
    return {"fit_seconds": fit_seconds, "build_seconds": build_seconds,
            "preparation_seconds": preparation, "tau_ngf": tau_ngf, "tau_glsf": tau_glsf,
            "q_star": q_star, "eval_ngf": eval_ngf / batch, "eval_glsf": eval_glsf / batch}


def unit_dimension(problem, degree, factor, seed=0, test_count=512, repeats=3, batch=256):
    """Para un N dado: error relativo del campo, error radial y tiempo por evaluación."""
    radius = initial_radius(problem)
    features = feature_count(problem.dimension, degree)
    samples = int(math.ceil(factor * features))
    flow, seconds = fit(problem, radius, degree, samples, seed)
    test = held_out_states(problem.dimension, radius, test_count, seed + 1000)
    relative, absolute, scale = field_errors(flow, problem, test)
    states = held_out_states(problem.dimension, radius, batch, 99)
    _, eval_ngf = timed(lambda: in_chunks(flow._field, states, problem.batch_size), repeats)
    _, eval_glsf = timed(lambda: in_chunks(flow.velocity, states, 4096), repeats)
    return {"dimension": problem.dimension, "degree": degree, "features": features,
            "samples": samples, "relative_error": relative, "absolute_error": absolute,
            "fit_seconds": seconds, "build_seconds": problem.build_seconds,
            "eval_ngf": eval_ngf / batch, "eval_glsf": eval_glsf / batch, "radius": radius,
            "radial": unit_radial(flow, problem)}


# ---------------------------------------------------------------------------
# Bloques completos
# ---------------------------------------------------------------------------

def run_principal(store, name, dimension, degrees, sample_factors, main_factor):
    """Bloque principal de una ecuación con N fijo: base, error vs n,
    trayectorias y coste para cada grado."""
    print(f"{name}  N={dimension}")
    problem = BUILDERS[name](dimension)
    tag = f"{name}_N{dimension}"
    base = store.run(f"{tag}_base", lambda: unit_base(problem))
    radius = base["radius"]
    for degree in degrees:
        dtag = f"{tag}_d{degree}"
        store.run(f"{dtag}_muestras",
                  lambda: unit_samples(problem, radius, degree, sample_factors))
        pending = [s for s in ("trayectorias", "coste") if not store.has(f"{dtag}_{s}")]
        if not pending:
            print(f"  [guardado] {dtag}_trayectorias / _coste")
            continue
        samples = int(math.ceil(main_factor * feature_count(dimension, degree)))
        # Tiempo de construir el campo NGF justo antes del ajuste (System.fit lo vuelve a
        # construir por dentro): se descuenta de la preparación de GLSF.
        _, build = timed(lambda: GalerkinField(basis=problem.basis, weak=problem.weak,
                                               quadrature=problem.quadrature, dtype=DTYPE))
        flow, seconds = fit(problem, radius, degree, samples)
        store.run(f"{dtag}_trayectorias", lambda: unit_trajectories(flow, problem, base))
        store.run(f"{dtag}_coste", lambda: unit_cost(flow, problem, base, seconds, build))


def run_dimensions(store, name, dimensions, degrees, factor):
    """Barrido en N: error del campo, error radial y tiempo por evaluación."""
    print(f"{name}  barrido N={list(dimensions)}")
    for dimension in dimensions:
        missing = [d for d in degrees if not store.has(f"{name}_N{dimension}_d{d}_dimension")]
        if not missing:
            print(f"  [guardado] {name}_N{dimension}_d*_dimension")
            continue
        problem = BUILDERS[name](dimension)
        for degree in missing:
            store.run(f"{name}_N{dimension}_d{degree}_dimension",
                      lambda: unit_dimension(problem, degree, factor))


# ---------------------------------------------------------------------------
# Superficies de coste: (N, malla) y (N, tamaño del lote)
# ---------------------------------------------------------------------------

EXACT_DEGREE = {"calor": 1, "onda": 1, "kdv": 2, "ns": 2}  # grado que reproduce el campo

SURFACE_GRIDS = {
    "calor": {"N": [4, 8, 12, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128],
              "mallas": [64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048],
              "lotes": [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]},
    "onda": {"N": [4, 8, 12, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128],
             "mallas": [64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048],
             "lotes": [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]},
    "kdv": {"N": [4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64, 72, 80],
            "mallas": [128, 192, 256, 384, 512, 768, 1024, 1536, 2048],
            "lotes": [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]},
    # NS: mallas hasta 28x21 para que NGF conserve su evaluación factorizada hasta N = 56
    "ns": {"N": [4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56],
           "mallas": [(12, 9), (16, 12), (20, 15), (24, 18), (28, 21)],
           "lotes": [1, 2, 4, 8, 16, 32, 64, 128, 256],
           "malla_lote": (28, 21)},
}


def mesh_label(mesh):
    return f"{mesh[0]}x{mesh[1]}" if isinstance(mesh, tuple) else str(mesh)


def build_on_mesh(name, dimension, mesh):
    if name == "ns":
        return navier_stokes_problem(dimension, nx=mesh[0], ny=mesh[1])
    return BUILDERS[name](dimension, cells=mesh)


def glsf_bytes(flow):
    """Bytes de los coeficientes que guarda el flujo ajustado."""
    d = flow._dynamics
    tensors = [t for t in (d._bias, d._weight, d._orthogonal_coefficients) if t is not None]
    return sum(t.numel() * t.element_size() for t in tensors)


def evaluation_time(function, states, repeats):
    with torch.no_grad():
        function(states)  # calentamiento
        _, seconds = timed(lambda: function(states), repeats)
    return seconds / len(states)


def unit_batch(name, dimension, batches, factor, mesh=None, repeats=5):
    """Segundos por estado de NGF y GLSF según el tamaño del lote (malla por defecto o `mesh`)."""
    problem = BUILDERS[name](dimension) if mesh is None else build_on_mesh(name, dimension, mesh)
    degree = EXACT_DEGREE[name]
    radius = initial_radius(problem)
    features = feature_count(dimension, degree)
    flow, _ = fit(problem, radius, degree, int(math.ceil(factor * features)))
    ngf, glsf = [], []
    for batch in batches:
        states = held_out_states(dimension, radius, batch, 99)
        ngf.append(evaluation_time(problem.field, states, repeats))
        glsf.append(evaluation_time(flow.velocity, states, repeats))
    return {"dimension": dimension, "degree": degree, "features": features,
            "batches": np.asarray(batches), "eval_ngf": np.asarray(ngf),
            "eval_glsf": np.asarray(glsf), "glsf_bytes": glsf_bytes(flow),
            "Q": problem.field.quadrature_size,
            "factored": problem.field._factored_action_plan is not None}


def unit_mesh(name, dimension, mesh, factor, repeats=3):
    """Un punto (N, malla): tiempo por evaluación de NGF, memoria de sus tablas y, si NGF
    usa su evaluación factorizada, preparación p de GLSF (ajuste menos construcción)."""
    try:
        problem = build_on_mesh(name, dimension, mesh)
    except (ValueError, RuntimeError) as error:
        return {"dimension": dimension, "mesh": mesh_label(mesh), "error": str(error)}
    field = problem.field
    factored = field._factored_action_plan is not None
    radius = initial_radius(problem)
    batch = 256 if factored else 16  # sin factorizar, NGF evalúa por bloques de todos modos
    states = held_out_states(dimension, radius, batch, 99)
    result = {"dimension": dimension, "mesh": mesh_label(mesh), "Q": field.quadrature_size,
              "factored": factored, "eval_ngf": evaluation_time(field, states, repeats),
              "ngf_bytes": field.table_bytes, "build_seconds": problem.build_seconds,
              "preparation_seconds": float("nan"), "fit_seconds": float("nan"),
              "relative_error": float("nan")}
    if factored:
        degree = EXACT_DEGREE[name]
        samples = int(math.ceil(factor * feature_count(dimension, degree)))
        _, build = timed(lambda: GalerkinField(basis=problem.basis, weak=problem.weak,
                                               quadrature=problem.quadrature, dtype=DTYPE))
        flow, seconds = fit(problem, radius, degree, samples)
        test = held_out_states(dimension, radius, 128, 1000)
        relative, _, _ = field_errors(flow, problem, test)
        result.update(preparation_seconds=max(seconds - build, 0.0), fit_seconds=seconds,
                      relative_error=relative)
    return result


def run_surfaces(store, name, grid, factor):
    """Barrido denso en N, malla y tamaño del lote para una ecuación."""
    print(f"{name}  superficies: {len(grid['N'])} valores de N x {len(grid['mallas'])} mallas")
    for dimension in grid["N"]:
        store.run(f"{name}_lote_N{dimension}",
                  lambda: unit_batch(name, dimension, grid["lotes"], factor,
                                     grid.get("malla_lote")))
        for mesh in grid["mallas"]:
            store.run(f"{name}_malla_N{dimension}_M{mesh_label(mesh)}",
                      lambda: unit_mesh(name, dimension, mesh, factor))
