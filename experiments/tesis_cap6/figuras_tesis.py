"""Figuras y tablas del capítulo 6 a partir de las unidades guardadas."""

import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import Bbox
from mpl_toolkits.mplot3d import proj3d
from scipy.signal import resample

COLORS = {"ngf": "#191919", 1: "#f47230", 2: "#257de0"}
MARKERS = {1: "s", 2: "o"}
LABELS = {"calor": "Calor 1D", "onda": "Onda 1D", "kdv": "KdV", "ns": "Navier--Stokes 2D"}
WIDTH = 6.2  # pulgadas, ancho de texto aproximado

plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm", "font.size": 9,
    "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "lines.linewidth": 1.4,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#d9d9d9", "grid.linewidth": 0.5,
    "savefig.bbox": "tight", "savefig.dpi": 300,
})


def _save(store, figure, name):
    for extension in ("pdf", "png"):
        figure.savefig(os.path.join(store.figures, f"{name}.{extension}"))
    plt.close(figure)
    print(f"  figura {name}")


def _load(store, name):
    return store.load(name) if store.has(name) else None


def _degree_label(degree):
    return f"GLSF, grado {degree}"


# ---------------------------------------------------------------------------
# Error del campo
# ---------------------------------------------------------------------------

def field_figure(store, names, dimensions, sweeps, degrees, filename):
    """Fila superior: error vs n/m con N fijo. Fila inferior: error vs N con n/m fijo."""
    figure, axes = plt.subplots(2, len(names), figsize=(WIDTH, 4.6), squeeze=False)
    for column, name in enumerate(names):
        top, bottom = axes[0, column], axes[1, column]
        for degree in degrees:
            data = _load(store, f"{name}_N{dimensions[name]}_d{degree}_muestras")
            if data is not None:
                top.loglog(data["n"] / data["features"], data["relative_error"],  # = nN/m_d
                           marker=MARKERS[degree], markersize=4, color=COLORS[degree],
                           label=_degree_label(degree))
            rows = [_load(store, f"{name}_N{N}_d{degree}_dimension") for N in sweeps[name]]
            rows = [r for r in rows if r is not None]
            if rows:
                bottom.semilogy([r["dimension"] for r in rows], [r["relative_error"] for r in rows],
                                marker=MARKERS[degree], markersize=4, color=COLORS[degree],
                                label=_degree_label(degree))
        top.set_title(f"{LABELS[name]}, $N={dimensions[name]}$")
        top.set_xlabel("$nN/m_d$  (ecuaciones por incógnita)")
        bottom.set_xlabel("$N$")
        if column == 0:
            top.set_ylabel("error relativo del campo")
            bottom.set_ylabel("error relativo del campo")
        top.legend(frameon=False)
    figure.tight_layout()
    _save(store, figure, filename)


# ---------------------------------------------------------------------------
# Error radial
# ---------------------------------------------------------------------------

RAMPS = {1: "Oranges", 2: "Blues"}


def radial_figure(store, names, sweeps, filename="fig6_radial"):
    """Error radial relativo frente a r/R. Fila superior: grado 1; fila inferior: grado 2.
    Una curva por N; el tono más oscuro corresponde al N mayor."""
    figure, axes = plt.subplots(2, len(names), figsize=(WIDTH, 4.6), squeeze=False)
    for column, name in enumerate(names):
        for row, degree in enumerate((1, 2)):
            ax = axes[row, column]
            rows = [_load(store, f"{name}_N{N}_d{degree}_dimension") for N in sweeps[name]]
            rows = [r for r in rows if r is not None and "radial" in r]
            ramp = plt.get_cmap(RAMPS[degree])
            for k, r in enumerate(rows):
                shade = ramp(0.35 + 0.6 * k / max(len(rows) - 1, 1))
                data = r["radial"]
                ax.semilogy(data["fraction"], np.maximum(data["relative_error"], 1e-17),
                            color=shade, linewidth=1.3, label=f"$N={r['dimension']}$")
            ax.set_title(f"{LABELS[name]}, {_degree_label(degree)}")
            ax.set_xlabel(r"$\rho/R$")
            if column == 0:
                ax.set_ylabel("error radial relativo")
            ax.legend(frameon=False, fontsize=6.5, ncol=2, loc="lower right" if degree == 1 else "upper left")
    figure.tight_layout()
    _save(store, figure, filename)


# ---------------------------------------------------------------------------
# Evolución
# ---------------------------------------------------------------------------

def profiles_figure(store, names, dimensions, degree_of, filename):
    """Perfiles u(x, t) del primer dato inicial: NGF continuo, GLSF discontinuo."""
    figure, axes = plt.subplots(1, len(names), figsize=(WIDTH, 2.5), squeeze=False)
    shades = ["#bdbdbd", "#8c8c8c", "#525252", "#191919"]
    for column, name in enumerate(names):
        ax = axes[0, column]
        degree = degree_of[name]
        data = _load(store, f"{name}_N{dimensions[name]}_d{degree}_trayectorias")
        if data is None:
            continue
        x = data["points"][:, 0]
        frames = data["frames"]
        for k, t in enumerate(frames["times"]):
            ax.plot(x, frames["ngf"][k], color=shades[k], linewidth=1.6, label=f"$t={t:.2g}$")
            ax.plot(x, frames["glsf"][k], color=COLORS[degree], linewidth=1.0, linestyle="--")
        ax.plot([], [], color=COLORS[degree], linestyle="--", label=_degree_label(degree))
        ax.set_title(f"{LABELS[name]}, $N={dimensions[name]}$")
        ax.set_xlabel("$x$")
        if column == 0:
            ax.set_ylabel("$u(x,t)$")
        ax.legend(frameon=False, fontsize=7)
    figure.tight_layout()
    _save(store, figure, filename)


def vorticity_figure(store, dimension, degree=2, filename="fig6_evolucion_ns"):
    data = _load(store, f"ns_N{dimension}_d{degree}_trayectorias")
    if data is None:
        return
    frames = data["frames"]
    ngf, glsf = frames["ngf"], frames["glsf"]
    difference = glsf - ngf
    limit = np.nanmax(np.abs(ngf))
    diff_limit = max(np.nanmax(np.abs(difference)), 1e-300)
    columns = len(frames["times"])
    figure, axes = plt.subplots(3, columns, figsize=(WIDTH, 4.2), squeeze=False)
    extent = data["extent"]
    rows = (("NGF", ngf, limit), (_degree_label(degree), glsf, limit),
            ("GLSF $-$ NGF", difference, diff_limit))
    for row, (title, values, scale) in enumerate(rows):
        for k in range(columns):
            ax = axes[row, k]
            image = ax.imshow(values[k].T, origin="lower", extent=extent, cmap="RdBu_r",
                              vmin=-scale, vmax=scale, aspect="equal")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            if row == 0:
                ax.set_title(f"$t={frames['times'][k]:.2g}$")
            if k == 0:
                ax.set_ylabel(title, fontsize=8)
        figure.colorbar(image, ax=axes[row, :].tolist(), shrink=0.85, pad=0.01,
                        format="%.0e" if row == 2 else "%.2f")
    _save(store, figure, filename)


def torus_figure(store, dimension, degree=2, filename="fig6_evolucion_ns_toro",
                 major=2.2, minor=1.0, elevation=34, azimuth=180, center=60, upsample=3):
    """La vorticidad GLSF de vorticity_figure dibujada sobre un toro de revolución en R^3.

    El rectángulo periódico [0, Lx) x [0, Ly) se pega por lados opuestos: x da la vuelta
    alrededor del hueco y y alrededor del tubo. El centro del rectángulo queda en la parte
    de arriba y de frente del tubo (ángulo `center` en grados). La superficie estira y
    encoge distancias, así que la figura muestra cómo se pegan los bordes, no longitudes
    ni áreas. La escala de color es la de las dos primeras filas de vorticity_figure.
    """
    data = _load(store, f"ns_N{dimension}_d{degree}_trayectorias")
    if data is None:
        return
    frames = data["frames"]
    limit = np.nanmax(np.abs(frames["ngf"]))
    # Interpolación trigonométrica (FFT) a una malla más fina para que la superficie no se
    # vea facetada. La vorticidad es una suma finita de senos y cosenos que la malla
    # original resuelve, así que la interpolación no altera el campo.
    values = frames["glsf"]
    values = resample(resample(values, upsample * values.shape[1], axis=1),
                      upsample * values.shape[2], axis=2)
    x0, x1, y0, y1 = data["extent"]
    nx, ny = values.shape[1:]
    # Cierra la malla periódica repitiendo la primera fila y columna.
    x = np.linspace(x0, x1, nx + 1)
    y = np.linspace(y0, y1, ny + 1)
    phi = 2 * np.pi * (x - x0) / (x1 - x0)
    theta = 2 * np.pi * (y - (y0 + y1) / 2) / (y1 - y0) + np.radians(center)
    P, T = np.meshgrid(phi, theta, indexing="ij")
    X = (major + minor * np.cos(T)) * np.cos(P)
    Y = (major + minor * np.cos(T)) * np.sin(P)
    Z = minor * np.sin(T)
    # Sombreado suave para que se lea el volumen sin alterar mucho los colores.
    normal = np.stack((np.cos(T) * np.cos(P), np.cos(T) * np.sin(P), np.sin(T)), axis=-1)
    light = np.array([np.cos(np.radians(azimuth)), np.sin(np.radians(azimuth)), 1.2])
    brightness = 0.78 + 0.22 * np.clip(normal @ (light / np.linalg.norm(light)), 0, 1)
    norm = Normalize(-limit, limit)
    cmap = plt.get_cmap("RdBu_r")
    columns = len(frames["times"])
    figure = plt.figure(figsize=(WIDTH, 1.75))
    axes = []
    for k in range(columns):
        ax = figure.add_subplot(1, columns, k + 1, projection="3d")
        colors = cmap(norm(np.pad(values[k], ((0, 1), (0, 1)), mode="wrap")))
        colors[..., :3] *= brightness[..., None]
        ax.plot_surface(X, Y, Z, facecolors=colors, rstride=1, cstride=1, linewidth=0,
                        antialiased=False, shade=False, rasterized=True)
        ax.view_init(elev=elevation, azim=azimuth)
        ax.set_box_aspect((1, 1, minor / (major + minor)), zoom=1.45)
        ax.set_axis_off()
        ax.set_title(f"$t={frames['times'][k]:.2g}$", y=0.92)
        axes.append(ax)
    figure.subplots_adjust(left=0, right=0.9, bottom=-0.12, top=1.0, wspace=0)
    cax = figure.add_axes([0.915, 0.22, 0.012, 0.56])
    figure.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, format="%.2f")
    # Los ejes 3D reservan un margen vacío; se recorta a lo que realmente se dibuja.
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    boxes = [cax.get_tightbbox(renderer)]
    for ax in axes:
        px, py, _ = proj3d.proj_transform(X.ravel(), Y.ravel(), Z.ravel(), ax.get_proj())
        corners = ax.transData.transform(np.column_stack((px, py)))
        boxes += [Bbox([corners.min(axis=0), corners.max(axis=0)]),
                  ax.title.get_window_extent(renderer)]
    box = Bbox.union(boxes).transformed(figure.dpi_scale_trans.inverted()).padded(0.02)
    for extension in ("pdf", "png"):
        figure.savefig(os.path.join(store.figures, f"{filename}.{extension}"), bbox_inches=box)
    plt.close(figure)
    print(f"  figura {filename}")


# ---------------------------------------------------------------------------
# Error temporal
# ---------------------------------------------------------------------------

def temporal_figure(store, names, dimensions, degrees, filename):
    figure, axes = plt.subplots(1, len(names), figsize=(WIDTH, 2.4), squeeze=False)
    for column, name in enumerate(names):
        ax = axes[0, column]
        for degree in degrees:
            data = _load(store, f"{name}_N{dimensions[name]}_d{degree}_trayectorias")
            if data is None:
                continue
            for case, error in enumerate(data["error"]):
                ax.semilogy(data["times"][1:], np.maximum(error[1:], 1e-17), color=COLORS[degree],
                            linewidth=1.0, alpha=0.9,
                            label=_degree_label(degree) if case == 0 else None)
        ax.set_title(f"{LABELS[name]}, $N={dimensions[name]}$")
        ax.set_xlabel("$t$")
        if column == 0:
            ax.set_ylabel(r"$\|y(t)-z(t)\| \,/\, \|z(0)\|$")
        ax.legend(frameon=False)
    figure.tight_layout()
    _save(store, figure, filename)


# ---------------------------------------------------------------------------
# Coste y amortización
# ---------------------------------------------------------------------------

def cost_figure(store, names, dimensions, degree_of, filename="fig6_coste"):
    """Coste acumulado de q trayectorias: NGF q tau_NGF frente a GLSF p + q tau_GLSF."""
    figure, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.4), squeeze=False)
    axes = axes.reshape(1, -1)
    q = np.unique(np.round(np.logspace(0, 3, 200)).astype(int))
    for column, name in enumerate(names):
        ax = axes[0, column]
        degree = degree_of[name]
        data = _load(store, f"{name}_N{dimensions[name]}_d{degree}_coste")
        if data is None:
            continue
        ax.loglog(q, q * data["tau_ngf"], color=COLORS["ngf"], linestyle="--", label="NGF")
        ax.loglog(q, data["preparation_seconds"] + q * data["tau_glsf"], color=COLORS[degree],
                  label=_degree_label(degree))
        q_star = data["q_star"]
        if math.isfinite(q_star):
            if q_star > 1:
                ax.axvline(q_star, color="#8c8c8c", linewidth=0.8)
            ax.text(0.96, 0.04, f"$q^\\star={q_star}$", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=8)
        else:
            ax.text(0.96, 0.04, "$q^\\star=\\infty$", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=8)
        ax.set_title(LABELS[name])
        ax.set_xlabel("trayectorias $q$")
        if column % 2 == 0:
            ax.set_ylabel("coste acumulado [s]")
        ax.legend(frameon=False, fontsize=7, loc="upper left")
    figure.tight_layout()
    _save(store, figure, filename)


def evaluation_figure(store, names, sweeps, degrees_of, filename="fig6_tiempo_evaluacion"):
    figure, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.4), squeeze=False)
    axes = axes.reshape(1, -1)
    for column, name in enumerate(names):
        ax = axes[0, column]
        reference = {}
        for degree in degrees_of[name]:
            rows = [_load(store, f"{name}_N{N}_d{degree}_dimension") for N in sweeps[name]]
            rows = [r for r in rows if r is not None]
            if not rows:
                continue
            for r in rows:
                reference[r["dimension"]] = r["eval_ngf"]
            ax.semilogy([r["dimension"] for r in rows], [r["eval_glsf"] for r in rows],
                        marker=MARKERS[degree], markersize=4, color=COLORS[degree],
                        label=_degree_label(degree))
        if reference:
            Ns = sorted(reference)
            ax.semilogy(Ns, [reference[N] for N in Ns], marker="^", markersize=4,
                        color=COLORS["ngf"], linestyle="--", label="NGF")
        ax.set_title(LABELS[name])
        ax.set_xlabel("$N$")
        if column % 2 == 0:
            ax.set_ylabel("segundos por evaluación")
        ax.legend(frameon=False, fontsize=7)
    figure.tight_layout()
    _save(store, figure, filename)


# ---------------------------------------------------------------------------
# Tabla resumen
# ---------------------------------------------------------------------------

def summary_table(store, names, dimensions, degrees_of):
    rows = []
    for name in names:
        N = dimensions[name]
        for degree in degrees_of[name]:
            cost = _load(store, f"{name}_N{N}_d{degree}_coste")
            traj = _load(store, f"{name}_N{N}_d{degree}_trayectorias")
            samples = _load(store, f"{name}_N{N}_d{degree}_muestras")
            if cost is None or traj is None or samples is None:
                continue
            final = traj["error"][:, -1]
            rows.append({
                "ecuacion": LABELS[name], "N": N, "grado": degree,
                "m": int(samples["features"]) * N,  # m_d = N binom(N+d, d) campos base
                "error_campo": float(samples["relative_error"][-1]),
                "error_final_max": float(np.nanmax(final)) if np.isfinite(final).any() else None,
                "salidas_bola": sum(e is not None for e in traj["exit_times"]),
                "p": cost["preparation_seconds"], "tau_ngf": cost["tau_ngf"],
                "tau_glsf": cost["tau_glsf"], "q_star": cost["q_star"],
                "eval_ngf": cost["eval_ngf"], "eval_glsf": cost["eval_glsf"],
            })
    store.summary("resumen", rows)
    lines = [r"\begin{tabular}{lrrrrrrrr}", r"\hline",
             r"Ecuación & $N$ & $d$ & $m_d$ & $p$ [s] & $\tau_{\mathrm{NGF}}$ [s] & "
             r"$\tau_{\mathrm{GLSF}}$ [s] & $q^\star$ & error final \\", r"\hline"]
    for r in rows:
        q = "$\\infty$" if not math.isfinite(r["q_star"]) else str(r["q_star"])
        e = "--" if r["error_final_max"] is None else f"{r['error_final_max']:.1e}"
        lines.append(f"{r['ecuacion']} & {r['N']} & {r['grado']} & {r['m']} & {r['p']:.3g} & "
                     f"{r['tau_ngf']:.3g} & {r['tau_glsf']:.3g} & {q} & {e} \\\\")
    lines += [r"\hline", r"\end{tabular}"]
    with open(os.path.join(store.root, "tabla_resumen.tex"), "w") as handle:
        handle.write("\n".join(lines) + "\n")
    return rows


def all_figures(store, dimensions, sweeps):
    print("Figuras")
    degree_of = {"calor": 1, "onda": 1, "kdv": 2, "ns": 2}
    degrees_of = {"calor": (1,), "onda": (1,), "kdv": (1, 2), "ns": (1, 2)}
    field_figure(store, ("calor", "onda"), dimensions, sweeps, (1,), "fig6_campo_lineal")
    profiles_figure(store, ("calor", "onda"), dimensions, degree_of, "fig6_evolucion_lineal")
    temporal_figure(store, ("calor", "onda"), dimensions, (1,), "fig6_temporal_lineal")
    field_figure(store, ("kdv", "ns"), dimensions, sweeps, (1, 2), "fig6_campo_no_lineal")
    radial_figure(store, ("kdv", "ns"), sweeps)
    profiles_figure(store, ("kdv",), dimensions, degree_of, "fig6_evolucion_kdv")
    vorticity_figure(store, dimensions["ns"])
    torus_figure(store, dimensions["ns"])
    temporal_figure(store, ("kdv", "ns"), dimensions, (1, 2), "fig6_temporal_no_lineal")
    cost_figure(store, ("calor", "onda", "kdv", "ns"), dimensions, degree_of)
    evaluation_figure(store, ("calor", "onda", "kdv", "ns"), sweeps, degrees_of)
    return summary_table(store, ("calor", "onda", "kdv", "ns"), dimensions, degrees_of)


# ---------------------------------------------------------------------------
# Superficies (mapas de color con curvas de nivel)
# ---------------------------------------------------------------------------

SURFACE_NAMES = ("calor", "onda", "kdv", "ns")
EXACT = {"calor": 1, "onda": 1, "kdv": 2, "ns": 2}


def _mesh_label(mesh):
    return f"{mesh[0]}x{mesh[1]}" if isinstance(mesh, (tuple, list)) else str(mesh)


def _edges(values, log):
    v = np.log10(values) if log else np.asarray(values, dtype=float)
    middle = (v[1:] + v[:-1]) / 2
    e = np.concatenate(([v[0] - (middle[0] - v[0])], middle, [v[-1] + (v[-1] - middle[-1])]))
    return 10 ** e if log else e


def _mesh_table(store, name, grid):
    """Matrices [mallas, N] con lo medido en cada punto de la grilla."""
    Ns, meshes = grid["N"], grid["mallas"]
    keys = ("Q", "eval_ngf", "ngf_bytes", "preparation_seconds", "fit_seconds", "factored")
    table = {k: np.full((len(meshes), len(Ns)), np.nan) for k in keys}
    for j, N in enumerate(Ns):
        for i, mesh in enumerate(meshes):
            r = _load(store, f"{name}_malla_N{N}_M{_mesh_label(mesh)}")
            if r is None or "error" in r:
                continue
            for k in keys:
                table[k][i, j] = float(r[k])
    batch = {N: _load(store, f"{name}_lote_N{N}") for N in Ns}
    return table, batch


def _q_axis(table):
    """Q de cada malla (todas las N comparten la malla, se toma la mediana por fila)."""
    return np.nanmedian(table["Q"], axis=1)


def _draw_map(ax, x, y, values, norm, cmap, ylog):
    X, Y = _edges(x, False), _edges(y, ylog)
    image = ax.pcolormesh(X, Y, np.ma.masked_invalid(values), cmap=cmap, norm=norm,
                          shading="flat", edgecolors="face", linewidth=0)
    if ylog:
        ax.set_yscale("log")
    ax.set_xlim(X[0], X[-1])
    ax.set_ylim(Y[0], Y[-1])
    ax.set_facecolor("#e6e6e6")  # puntos sin dato (no calculados) en gris claro
    ax.grid(False)
    return image


def _mark_unfactored(ax, x, y, factored):
    rows, cols = np.where(factored == 0)
    if len(rows):
        ax.scatter(np.asarray(x)[cols], np.asarray(y)[rows], marker="x", s=10,
                   color="#191919", linewidths=0.7, label="NGF sin evaluación factorizada")
        ax.legend(frameon=False, fontsize=6, loc="lower right")


def _decade_colorbar(figure, image, ax, vmin, vmax):
    """Barra de color de un panel: una marca por década (10^k) y marcas menores en 2..9 x 10^k."""
    bar = figure.colorbar(image, ax=ax, fraction=0.06, pad=0.03, aspect=22)
    major = list(range(math.ceil(vmin), math.floor(vmax) + 1))
    if len(major) < 2:  # rango menor que una década: marcas en 1, 2 y 5 x 10^k
        major = [k + math.log10(m) for k in range(math.floor(vmin), math.ceil(vmax) + 1)
                 for m in (1, 2, 5) if vmin <= k + math.log10(m) <= vmax]
    bar.set_ticks(major)
    bar.set_ticklabels([_power_label(v) for v in major])
    minor = [k + math.log10(m) for k in range(math.floor(vmin), math.ceil(vmax) + 1)
             for m in range(2, 10) if vmin <= k + math.log10(m) <= vmax]
    bar.ax.yaxis.set_ticks(minor, minor=True)
    bar.ax.tick_params(which="minor", length=2, width=0.5)
    bar.ax.tick_params(which="major", length=3.5, labelsize=7)
    bar.outline.set_linewidth(0.5)
    return bar


def _power_label(value):
    k = math.floor(value + 1e-9)
    mantissa = round(10 ** (value - k))
    return f"$10^{{{k}}}$" if mantissa == 1 else f"${mantissa}\\times10^{{{k}}}$"


def _panel_scale(values, palette):
    finite = values[np.isfinite(values)]
    vmin, vmax = (float(finite.min()), float(finite.max())) if len(finite) else (0.0, 1.0)
    if vmax - vmin < 0.2:
        vmin, vmax = vmin - 0.1, vmax + 0.1
    if palette in DIVERGING:
        # Divergente centrada en 10^0 = 1 y simétrica en décadas; se recorta al rango del panel,
        # así el color neutro siempre significa "igual" y la intensidad, el mismo factor a cada lado.
        limit = max(abs(vmin), abs(vmax))
        positions = np.linspace((vmin + limit) / (2 * limit), (vmax + limit) / (2 * limit), 256)
        cmap = ListedColormap(plt.get_cmap(palette)(positions))
    else:
        cmap = plt.get_cmap(palette)
    return plt.Normalize(vmin=vmin, vmax=vmax), cmap, vmin, vmax


DIVERGING = ("RdBu", "PuOr", "BrBG")


def _surface_figure(store, grids, filename, quantity, title, palette, bar_label,
                    ylabel="puntos de cuadratura $|Q|$"):
    figure, axes = plt.subplots(2, 2, figsize=(WIDTH, 5.2), constrained_layout=True)
    for ax, name in zip(axes.ravel(), SURFACE_NAMES):
        if name not in grids:
            ax.set_visible(False)
            continue
        x, y, values, factored, ylog = quantity(store, name, grids[name])
        norm, cmap, vmin, vmax = _panel_scale(values, palette)
        image = _draw_map(ax, x, y, values, norm, cmap, ylog)
        if factored is not None:
            _mark_unfactored(ax, x, y, factored)
        bar = _decade_colorbar(figure, image, ax, vmin, vmax)
        bar.set_label(bar_label, fontsize=8)
        ax.set_title(f"{LABELS[name]} (grado {EXACT[name]})")
        ax.set_xlabel("$N$")
        ax.set_ylabel(ylabel)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True, min_n_ticks=4))
    _save(store, figure, filename)


def _speedup_mesh(store, name, grid):
    table, batch = _mesh_table(store, name, grid)
    glsf = np.array([batch[N]["eval_glsf"][list(batch[N]["batches"]).index(256)]
                     if batch[N] is not None and 256 in list(batch[N]["batches"]) else np.nan
                     for N in grid["N"]])
    values = np.log10(table["eval_ngf"] / glsf[None, :])
    return np.asarray(grid["N"]), _q_axis(table), values, table["factored"], True


def _preparation_mesh(store, name, grid):
    """Tiempo total de System.fit (incluye construir el campo NGF de referencia)."""
    table, _ = _mesh_table(store, name, grid)
    values = np.log10(table["fit_seconds"])
    return np.asarray(grid["N"]), _q_axis(table), values, table["factored"], True


def _memory_mesh(store, name, grid):
    table, batch = _mesh_table(store, name, grid)
    glsf = np.array([batch[N]["glsf_bytes"] if batch[N] is not None else np.nan for N in grid["N"]])
    values = np.log10(table["ngf_bytes"] / glsf[None, :])
    return np.asarray(grid["N"]), _q_axis(table), values, None, True


def _speedup_batch(store, name, grid):
    Ns, lotes = grid["N"], grid["lotes"]
    values = np.full((len(lotes), len(Ns)), np.nan)
    for j, N in enumerate(Ns):
        r = _load(store, f"{name}_lote_N{N}")
        if r is None:
            continue
        for i, b in enumerate(lotes):
            if b in list(r["batches"]):
                k = list(r["batches"]).index(b)
                values[i, j] = np.log10(r["eval_ngf"][k] / r["eval_glsf"][k])
    return np.asarray(Ns), np.asarray(lotes, dtype=float), values, None, True


def surface_figures(store, grids):
    """Cuatro figuras, cada una con su propia paleta y el mismo estilo de barra:
    título = qué se mide y contra qué; barra = símbolo de la magnitud (y unidad si la tiene).
    En las razones, mayor que 1 es ventaja de GLSF y el color neutro marca la igualdad."""
    print("Superficies")
    speed = r"$e_{\mathrm{NGF}}\,/\,e_{\mathrm{GLSF}}$"
    _surface_figure(store, grids, "fig6_sup_aceleracion", _speedup_mesh,
                    "Aceleración por evaluación según $N$ y la malla (mayor que 1: ventaja de GLSF)",
                    "RdBu", speed)
    _surface_figure(store, grids, "fig6_sup_lote", _speedup_batch,
                    "Aceleración por evaluación según $N$ y el lote (mayor que 1: ventaja de GLSF)",
                    "PuOr", speed, ylabel="estados por lote")
    _surface_figure(store, grids, "fig6_sup_memoria", _memory_mesh,
                    "Memoria según $N$ y la malla (mayor que 1: ventaja de GLSF)",
                    "BrBG", r"$\mathrm{mem}_{\mathrm{NGF}}\,/\,\mathrm{mem}_{\mathrm{GLSF}}$")
    _surface_figure(store, grids, "fig6_sup_preparacion", _preparation_mesh,
                    "Tiempo de ajuste de GLSF según $N$ y la malla",
                    "magma_r", r"$t_{\mathrm{ajuste}}$ [s]")
