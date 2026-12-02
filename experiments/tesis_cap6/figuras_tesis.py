"""Figuras y tablas del capítulo 6 a partir de las unidades guardadas."""

import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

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
                top.loglog(data["n"] / data["features"], data["relative_error"],
                           marker=MARKERS[degree], markersize=4, color=COLORS[degree],
                           label=_degree_label(degree))
            rows = [_load(store, f"{name}_N{N}_d{degree}_dimension") for N in sweeps[name]]
            rows = [r for r in rows if r is not None]
            if rows:
                bottom.semilogy([r["dimension"] for r in rows], [r["relative_error"] for r in rows],
                                marker=MARKERS[degree], markersize=4, color=COLORS[degree],
                                label=_degree_label(degree))
        top.set_title(f"{LABELS[name]}, $N={dimensions[name]}$")
        top.set_xlabel("$n/m$  (estados / funciones de ajuste)")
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
            ax.set_xlabel("$r/R$")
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
    figure.suptitle(f"Vorticidad, Navier--Stokes 2D, $N={dimension}$", fontsize=9)
    _save(store, figure, filename)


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
                "m": int(samples["features"]),
                "error_campo": float(samples["relative_error"][-1]),
                "error_final_max": float(np.nanmax(final)) if np.isfinite(final).any() else None,
                "salidas_bola": sum(e is not None for e in traj["exit_times"]),
                "p": cost["preparation_seconds"], "tau_ngf": cost["tau_ngf"],
                "tau_glsf": cost["tau_glsf"], "q_star": cost["q_star"],
                "eval_ngf": cost["eval_ngf"], "eval_glsf": cost["eval_glsf"],
            })
    store.summary("resumen", rows)
    lines = [r"\begin{tabular}{lrrrrrrrr}", r"\hline",
             r"Ecuación & $N$ & $d$ & $m$ & $p$ [s] & $\tau_{\mathrm{NGF}}$ [s] & "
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
    temporal_figure(store, ("kdv", "ns"), dimensions, (1, 2), "fig6_temporal_no_lineal")
    cost_figure(store, ("calor", "onda", "kdv", "ns"), dimensions, degree_of)
    evaluation_figure(store, ("calor", "onda", "kdv", "ns"), sweeps, degrees_of)
    return summary_table(store, ("calor", "onda", "kdv", "ns"), dimensions, degrees_of)
